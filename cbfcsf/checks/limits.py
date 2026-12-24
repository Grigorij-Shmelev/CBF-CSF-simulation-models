"""Limits of validity of the new model (spec 7.23): one input swept at a time, every run classified, thresholds by bisection.

    python run.py new --limits          # stand-alone, not part of the default run or of --all (a few min, 8 processes)
    python run.py new --limits-extra    # second part (spec 7.25): epidural pressure, respiration, occlusion combined
                                        # with MAP or CO2, MAP x CO2; stand-alone as well

The model is not changed: every diagnostic is computed here from the states and outputs that NewModel.observe() returns,
and from NewModel._wall() on the output grid.
Classes of events (spec 7.23):
    1  the model breaks (numerical): solver failure or stall, NaN/inf, T2/T3/T7 outside their bounds, a switch branch
       that contradicts its own solution;
    2  an assumption is violated: compliance floor active, a volume at its floor, a flow against its assumed direction,
       switch chatter;
    3  outside physiology, information only.
Run it as a script (python run.py ...): the worker processes of Python 3.14 re-import __main__.
"""
import copy
import os
import time

import numpy as np
from scipy.integrate import Radau

from cbfcsf.common.physics import wall_volume
from cbfcsf.common.report import Report
from cbfcsf.common.signals import ramp
from cbfcsf.fit_lit import _one_thread_per_worker
from cbfcsf.models.new_model import Inputs, NewModel
from cbfcsf.paths import out_dir

# ---- protocol (spec 7.23) ----------------------------------------------------------------------------------------------
T_ON, RISE, HOLD = 120.0, 10.0, 1800.0       # rest, ramp, hold [s]
T_END = T_ON + RISE + HOLD
NFEV_MAX = 150_000                           # more right-hand-side evaluations than this = stalled (class 1);
#                                              normal runs need 3 000-14 000 (spec 7.24)
WALL = 120.0                                 # wall-clock safety net per run [s] (also "stalled")
FLIP_MAX = 4                                 # more switch changes than this during the hold = chatter (class 2)
FLOW_TOL = 1e-9                              # a flow below -FLOW_TOL [mL/s] runs against its assumed direction
WORKERS = 8

# laws = kinds of CSF production. PaCO2, P_vs and the whole second part run with constant production only, which is not the
# default of NewModel any more (filtration-driven since 23 Dec 2026, spec 7.34).
SWEEPS = {   # key: (Inputs field, label, unit, resting value, grid, laws, bisection tolerance)
    "Pa": ("Pa", "mean arterial pressure P_a", "mmHg", 100.0, np.arange(20.0, 301.0, 20.0), ("constant", "ursino"), 1.0),
    "PaCO2": ("PaCO2", "arterial CO2 pressure P_aCO2", "mmHg", 40.0, np.arange(15.0, 101.0, 5.0), ("constant",), 1.0),
    "infusion": ("infusion", "infusion rate into the lumbar compartment", "mL/min", 0.0,
                 np.array([0.0, 1.5, 3.0, 5.0, 10.0, 15.0, 20.0]), ("constant", "ursino"), 0.5),
    "Pvs": ("Pvs", "dural sinus pressure P_vs", "mmHg", 6.0, np.arange(0.0, 41.0, 5.0), ("constant",), 1.0),
}
# filtration-driven CSF production: q_f = max(0, (P_c - P_1) / R_f), adapted from Ursino & Giannessi (2010, Eq. 2)
LAW_LABEL = {"constant": "constant CSF production", "ursino": "filtration-driven CSF production"}

# ---- second part (spec 7.25) ---------------------------------------------------------------------------------------------
F_RESP = 0.25                                # respiration frequency [Hz]
HOLD_R = 300.0                               # hold of the respiration runs [s]
T_END_R = T_ON + RISE + HOLD_R
EXTRA = {    # key: (unused, label, unit, anchor value of the bisection, grid, laws, bisection tolerance)
    "E": (None, "mean epidural pressure P_C = P_T = P_L", "mmHg", 2.0,
          np.array([0.0, 2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0]), ("constant",), 1.0),
    "R": (None, "respiration amplitude A (P_vs and epidural pressures, 0.25 Hz)", "mmHg", 0.0,
          np.array([0.0, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0]), ("constant",), 0.5),
    "O1": (None, "mean arterial pressure, left MCA occluded", "mmHg", 100.0, np.arange(40.0, 201.0, 20.0),
           ("constant",), 1.0),
    "O2": (None, "arterial CO2 pressure, left MCA occluded", "mmHg", 40.0, np.arange(20.0, 81.0, 5.0),
           ("constant",), 1.0),
}
G_MAP, G_CO2 = np.arange(40.0, 201.0, 20.0), np.arange(20.0, 81.0, 10.0)    # MAP x PaCO2 grid (no bisection)
ALL = {**SWEEPS, **EXTRA}
HOLD_E = 21_600.0                            # hold of the epidural runs [s] (spec 7.27: the spinal relaxation needs hours)
PROTOCOL = {"R": (T_END_R, 0.2, 0.1),        # kind: (end of the run [s], max_step [s], output spacing [s]); default below
            "E": (T_ON + RISE + HOLD_E, 5.0, 1.0)}
OPTIONS = {"R": dict(period=1.0 / F_RESP), "O1": dict(symmetric=False, occluded=0),
           "O2": dict(symmetric=False, occluded=0)}


def grid(kind):
    """The grid of a sweep, with its resting value added if it is not on it (P_vs = 6)."""
    g = ALL[kind][4]
    return np.unique(np.append(g, ALL[kind][3]))


def _to(base, value, t_end=T_END):
    """Rest at `base` for T_ON, a linear ramp of RISE seconds to `value`, then `value`."""
    return lambda t: ramp(t, [(0.0, base), (T_ON, base), (T_ON + RISE, value), (t_end, value)])


def make_inputs_extra(kind, value):
    """Inputs of the second part (spec 7.25)."""
    if kind == "E":
        prof = _to(2.0, value)
        return Inputs(PC=prof, PT=prof, PL=prof)
    if kind == "R":
        amp, w = _to(0.0, value, T_END_R), 2.0 * np.pi * F_RESP
        osc = lambda t: amp(t) * np.sin(w * (t - T_ON))
        epi = lambda t: 2.0 + osc(t)
        return Inputs(Pvs=lambda t: 6.0 + osc(t), PC=epi, PT=epi, PL=epi)
    if kind == "G":
        return Inputs(Pa=_to(100.0, value[0]), PaCO2=_to(40.0, value[1]))
    occ_l = _to(1.0, 1000.0)
    occ = lambda t: np.array([occ_l(t), 1.0, 1.0, 1.0])
    if kind == "O1":
        return Inputs(Pa=_to(100.0, value), occlusion=occ)
    return Inputs(PaCO2=_to(40.0, value), occlusion=occ)


def make_inputs(kind, value):
    """Rest for T_ON, a linear ramp of RISE seconds from the resting value to `value`, then `value` to the end."""
    base = SWEEPS[kind][3]
    prof = lambda t: ramp(t, [(0.0, base), (T_ON, base), (T_ON + RISE, value), (T_END, value)])
    if kind == "infusion":
        return Inputs(infusion=lambda t: np.array([0.0, 0.0, 0.0, 0.0, prof(t) / 60.0]))
    return Inputs(**{SWEEPS[kind][0]: prof})


def jacobian(m, inp):
    """Forward-difference Jacobian of the right-hand side with a fixed relative step, for the implicit solver. The adaptive
    one of SciPy shrinks the steps of this model's states down to 1e-13 (relative), where rounding errors dominate the
    difference; the Newton iteration then converges badly and a run can cost up to 100 times more evaluations.
    The Jacobian only steers the Newton iteration; the error control is unchanged."""
    def jac(t, y):
        f0 = m.rhs(t, y, inp)
        J = np.empty((len(y), len(y)))
        for i, yi in enumerate(y):
            z = y.copy()
            z[i] += 1e-6 * max(abs(yi), 1e-2)
            J[:, i] = (m.rhs(t, z, inp) - f0) / (z[i] - yi)
        return J
    return jac


def integrate(m, inp, t_eval, max_step=5.0, nfev_max=NFEV_MAX, wall=WALL):
    """Radau with the settings of NewModel.simulate() in the scenarios (max_step 5 s, rtol 1e-7, atol 1e-9), stepped by
    hand as solve_ivp() does, so that the output up to the last accepted step survives a failure or a stall. The Jacobian
    is jacobian(), not the numerical one of SciPy.
    Returns (t, Y, message or None, time reached, number of right-hand-side evaluations)."""
    t0 = time.time()
    s = Radau(lambda t, y: m.rhs(t, y, inp), 0.0, m.initial_state(), t_eval[-1], max_step=max_step, rtol=1e-7,
              atol=1e-9, jac=jacobian(m, inp))
    ts, ys, k, msg = [], [], 0, None
    while s.status == "running":
        try:
            step = s.step()
        except Exception as e:                                 # an error inside the model
            msg = f"{type(e).__name__} in the right-hand side: {e}"
            break
        if s.status == "failed":
            msg = f"solver failed: {step}"
            break
        j = int(np.searchsorted(t_eval, s.t, side="right"))
        if j > k:
            ys.append(s.dense_output()(t_eval[k:j]))
            ts.append(t_eval[k:j])
            k = j
        if s.nfev > nfev_max:
            msg = f"stalled: more than {nfev_max} right-hand-side evaluations"
            break
        if time.time() - t0 > wall:
            msg = f"stalled: wall-clock limit of {wall:g} s"
            break
    if not ts:
        return np.empty(0), np.empty((len(s.y), 0)), msg or "no output", s.t, s.nfev
    return np.concatenate(ts), np.concatenate(ys, axis=1).reshape(len(s.y), -1), msg, s.t, s.nfev


# ---- one run, in a worker process --------------------------------------------------------------------------------------
def run_point(kind, value, law):
    """Simulate one point and classify it. Errors of the model or the solver become class-1 events; the function itself
    does not raise for them."""
    t0 = time.time()
    res = dict(kind=kind, value=value if isinstance(value, tuple) else float(value), law=law, events=[], wall=0.0)
    m = NewModel(csf_production=law)
    inp = make_inputs(kind, value) if kind in SWEEPS else make_inputs_extra(kind, value)
    t_end, max_step, dt = PROTOCOL.get(kind, (T_END, 5.0, 1.0))
    scale = max(1.0, t_end / T_END)          # runs longer than the standard one get a proportional budget (spec 7.28)
    out = integrate(m, inp, np.arange(0.0, t_end + 0.5 * dt, dt), max_step, int(round(NFEV_MAX * scale)), WALL * scale)
    t, Y, msg, res["t_reached"], res["nfev"] = out
    if msg is not None:
        res["events"].append((1, msg, res["t_reached"] - T_ON))
    r = None
    if len(t) >= 2:
        if not np.all(np.isfinite(Y)):
            i = int(np.argmax(~np.all(np.isfinite(Y), axis=0)))
            res["events"].append((1, "NaN or inf in a state", t[i] - T_ON))
        else:
            try:
                r = m.observe(t, Y, inp)
            except Exception as e:
                res["events"].append((1, f"observe: {type(e).__name__}: {e}", np.nan))
    if r is not None:
        classify(m, inp, r, res, **OPTIONS.get(kind, {}))
    res["wall"] = time.time() - t0
    res["cls"] = min((e[0] for e in res["events"] if e[0] in (1, 2)), default=0)
    key = lambda e: (np.inf if np.isnan(e[2]) else e[2], e[0])
    ev = sorted((e for e in res["events"] if e[0] in (1, 2)), key=key)
    res["first"] = ev[0] if ev else None
    for c in (1, 2):
        evc = [e for e in ev if e[0] == c]
        res[f"first{c}"] = evc[0] if evc else None
    return res


def spinal_volume(m, u, C0):
    """Volume of a spinal compartment relative to u = 0 (u = P - P_epidural), closed form (spec 7.26, 7.27)."""
    return wall_volume(C0, m.r_sp, m.a_sp, u)


def _first(t, mask):
    """Time (s after the start of the ramp) of the first True in mask, or None."""
    return float(t[int(np.argmax(mask))] - T_ON) if np.any(mask) else None


def classify(m, inp, r, res, symmetric=True, occluded=None, period=None):
    """Spec 7.23 (7.25): criteria of classes 1-3 on the output grid, and the summary numbers of one run.
    symmetric: apply T4; occluded: index of an occluded arterial branch whose inflow may reverse by design;
    period: of an oscillating input [s] (chatter allows 2 switch changes per period; settled compares per-period means)."""
    t = r["t"]
    ev = res["events"]

    def add(cls, name, mask):
        tm = _first(t, mask)
        if tm is not None:
            ev.append((cls, name, tm))
    # class 1
    add(1, "T2 rigid skull > 1e-3 mL", np.abs(r["Vcranial"] - r["Vcranial"][0]) > 1e-3)
    add(1, "T3 algebraic residual > 1e-8 mL/s", r["res"] > 1e-8)
    epi = np.column_stack([[f(ti) for ti in t] for f in (inp.PC, inp.PT, inp.PL)])
    tm_spinal = np.column_stack([r["P3"], r["P4"], r["P5"]]) - epi
    dv_spinal = sum(spinal_volume(m, tm_spinal[:, i], C0) - spinal_volume(m, tm_spinal[0, i], C0)
                    for i, C0 in enumerate((m.C3C0, m.C4T0, m.C5L0)))
    dv_csf = r["V1"] + r["V2"] - r["V1"][0] - r["V2"][0] + dv_spinal
    add(1, "T7 CSF bookkeeping > 0.05 mL", np.abs(dv_csf - r["csf_net_in"]) > 0.05)
    if symmetric:
        add(1, "T4 left-right asymmetry > 1e-6 (symmetric input)",
            np.max(np.abs(r["Va"][:, 0:2] - r["Va"][:, 2:4]) / np.maximum(np.abs(r["Va"][:, 0:2]), 1e-12), axis=1) > 1e-6)
    pvs = np.array([inp.Pvs(ti) for ti in t])
    pout_v = m.phi_v * r["P2"] + (1 - m.phi_v) * r["P1"]
    used_c = np.abs(r["q_vs"] * m.R_vs1 - (r["Pv"] - pout_v)) <= np.abs(r["q_vs"] * m.R_vs1 - (r["Pv"] - pvs))
    cond_c = pout_v >= pvs
    used_r = r["F_out"] != 0.0
    cond_r = r["P2"] > pvs
    edge = np.abs(pout_v - pvs) < 1e-9
    bad = ((used_c != cond_c) | (used_r != cond_r)) & ~edge
    conds = {"venous collapse": cond_c, "resorption": cond_r}
    if "q_f" in r:
        used_p = r["q_f"] != 0.0
        cond_p = r["Pc"] > r["P1"]
        bad |= (used_p != cond_p) & ~(np.abs(r["Pc"] - r["P1"]) < 1e-9)
        conds["production"] = cond_p
    add(1, "switch branch contradicts its solution", bad)
    # class 2
    cmin = m.C_min_frac * m.C_n
    add(2, "compliance floor C = C_min active", np.any(r["C"] <= cmin * (1 + 1e-12), axis=1))
    add(2, "arterial volume at its floor (1e-6 mL)", np.any(r["Va"] <= 1e-6, axis=1))
    add(2, "cranial CSF volume V1 or V2 <= 0", (r["V1"] <= 0) | (r["V2"] <= 0))
    q_pv = (r["Pc"] - r["Pv"]) / m.R_pv
    q_in = np.array(r["q_in"], copy=True)
    if occluded is not None:
        q_in[:, occluded] = 0.0                                      # backflow into the occluded artery: by design
    add(2, "spinal transmural pressure < 0 (dural sac squeezed)", np.any(tm_spinal < 0, axis=1))
    for name, q in (("q_in < 0 (arterial inflow reversed)", q_in), ("q_k < 0 (arteriolar flow reversed)", r["q_k"]),
                    ("q_ICA < 0 (inlet flow reversed)", r["q_ICA"]), ("q_pv < 0 (capillary-venous flow reversed)", q_pv),
                    ("q_vs < 0 (venous outflow reversed)", r["q_vs"])):
        q = np.asarray(q)
        add(2, name, np.any(q.reshape(len(t), -1) < -FLOW_TOL, axis=1))
    hold = t >= T_ON
    flips = {}
    nmax = FLIP_MAX if period is None else FLIP_MAX + 2 * int(round((t[-1] - T_ON) / period))
    for name, c in conds.items():
        ch = np.flatnonzero(np.diff(c[hold].astype(int)) != 0)
        flips[name] = len(ch)
        if len(ch) > nmax:
            ev.append((2, f"{name} switch chatter (> {nmax} changes)", float(t[hold][ch[nmax] + 1] - T_ON)))
    # raw (unclamped) compliance from the model's own formula: a copy without the floor
    raw = copy.copy(m)
    raw.C_min_frac = -np.inf
    craw = np.array([raw._wall(r["y"][:, i])[0] for i in range(len(t))]) / m.C_n
    # summary numbers
    i0 = int(np.searchsorted(t, T_ON - 1.0))
    i600 = int(np.searchsorted(t, T_ON + 600.0))
    last60 = t >= t[-1] - 60.0
    cbf0 = r["CBF"][i0]
    res.update(
        CBF_end=float(r["CBF"][-1] / cbf0 - 1),
        CBF_600=float(r["CBF"][i600] / cbf0 - 1) if i600 < len(t) else np.nan, t_end=float(t[-1] - T_ON),
        ICP_end=float(r["ICP"][-1]), ICP_max=float(np.max(r["ICP"])), ICP_min=float(np.min(r["ICP"])),
        dCBV=float(r["Vblood"][-1] - r["Vblood"][i0]), CPP_end=float(inp.Pa(t[-1]) - r["ICP"][-1]),
        Vv_min=float(np.min(r["Vv"])), Va_min=float(np.min(r["Va"])), C_min_rel=float(np.min(r["C"] / m.C_n)),
        C_raw_min=float(np.min(craw)), floor_s=int(np.sum(np.any(r["C"] <= cmin * (1 + 1e-12), axis=1))),
        flips=flips, end_off=[n for n, c in conds.items() if not c[-1]],
        settled=bool(np.ptp(r["CBF"][last60]) <= 0.005 * cbf0 and abs(r["ICP"][-1] - r["ICP"][last60][0]) <= 0.05),
        ICP_mean60=float(np.mean(r["ICP"][last60]) - r["ICP"][i0]), ICP_pp60=float(np.ptp(r["ICP"][last60])),
        CBF_mean60=float(np.mean(r["CBF"][last60]) / cbf0 - 1), CBF_pp60=float(np.ptp(r["CBF"][last60]) / cbf0),
        q_mca=float(r["q_k"][-1, 0] / r["q_k"][i0, 0]), dVspinal=float(dv_spinal[-1] - dv_spinal[i0]),
        tm_spinal_min=float(np.min(tm_spinal)))
    if period is not None:                     # oscillating input: per-period means, second half of the hold
        h2 = t >= T_ON + RISE + 0.5 * (t[-1] - T_ON - RISE)
        w1, w2 = h2 & (t <= t[h2][0] + 60.0), last60
        res["settled"] = bool(abs(np.mean(r["ICP"][w2]) - np.mean(r["ICP"][w1])) <= 0.05
                              and abs(np.mean(r["CBF"][w2]) - np.mean(r["CBF"][w1])) <= 0.005 * cbf0)
    # class 3 (information only)
    info = []
    if abs(res["CBF_end"]) > 0.10:
        info.append("CBF off +-10 %")
    if res["ICP_max"] > 40.0:
        info.append("ICP > 40")
    if res["CPP_end"] < 50.0:
        info.append("CPP < 50")
    if res["Vv_min"] < 0.0:
        info.append("V_v < 0")
    res["info"] = info


# ---- sweeps and bisection ----------------------------------------------------------------------------------------------
def _pool_map(ex, keys):
    """Run the keys (kind, value, law) in the pool. A worker that raises gives cls = -1 (unclassified, check L0)."""
    futs = {k: ex.submit(run_point, *k) for k in keys}
    out = {}
    for k, f in futs.items():
        try:
            out[k] = f.result()
        except Exception as e:
            ev = (-1, f"unclassified: {e!r}", np.nan)
            out[k] = dict(kind=k[0], value=k[1], law=k[2], cls=-1, events=[ev], first=ev, first1=ev, first2=None)
    return out


def brackets(points, default, fails):
    """For each side of the resting value: (last passing value, first failing value) along the evaluated points, or None."""
    vals = sorted(points)
    out = {}
    for side, seq in (("low", [v for v in reversed(vals) if v <= default]), ("high", [v for v in vals if v >= default])):
        prev, out[side] = None, None
        for v in seq:
            if fails(points[v]):
                out[side] = (prev, v) if prev is not None else None
                break
            prev = v
    return out


def run_all(sweeps=SWEEPS, extra_keys=(), workers=WORKERS):
    """Grid runs of every sweep (and extra_keys), then bisection of every boundary of the sweeps ('valid': no class 1
    or 2; 'runs': no class 1)."""
    from concurrent.futures import ProcessPoolExecutor
    _one_thread_per_worker()
    results = {}
    keys = [(kind, float(v), law) for kind, s in sweeps.items() for law in s[5] for v in grid(kind)] + list(extra_keys)
    preds = {"valid": lambda r: r["cls"] != 0, "runs": lambda r: r["cls"] in (1, -1)}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results.update(_pool_map(ex, keys))
        open_ = {}
        for kind, s in sweeps.items():
            for law in s[5]:
                pts = {v: res for (k, v, lw), res in results.items() if k == kind and lw == law}
                for pname, pred in preds.items():
                    for side, br in brackets(pts, s[3], pred).items():
                        if br is not None:
                            open_[(kind, law, pname, side)] = list(br)
        thresholds = {}
        while open_:
            todo = {}
            for key, (a, b) in open_.items():
                kind, law = key[0], key[1]
                if abs(b - a) <= 2 * ALL[kind][6]:
                    thresholds[key] = (a, b)
                else:
                    todo[key] = (kind, round(0.5 * (a + b), 6), law)
            for key in thresholds:
                open_.pop(key, None)
            new = [k for k in set(todo.values()) if k not in results]
            results.update(_pool_map(ex, new))
            for key, k in todo.items():
                pred = preds[key[2]]
                a, b = open_[key]
                if pred(results[k]):
                    open_[key] = [a, k[1]]
                else:
                    open_[key] = [k[1], b]
    return results, thresholds


# ---- output ------------------------------------------------------------------------------------------------------------
def _fmt_event(e, cls=True):
    if e is None:
        return "-"
    t = "" if np.isnan(e[2]) else f" @ {e[2]:.0f} s"
    return f"{e[0]}: {e[1]}{t}" if cls else f"{e[1]}{t}"


SHORT = {"stalled": "stalled (solver effort)", "T4 left-right": "T4 symmetry broken", "venous collapse switch": "collapse chatter",
         "resorption switch": "resorption chatter", "production switch": "production chatter", "q_in < 0": "q_in < 0",
         "q_ICA < 0": "q_ICA < 0", "q_k < 0": "q_k < 0", "q_pv < 0": "q_pv < 0", "q_vs < 0": "q_vs < 0",
         "compliance floor": "C at its floor", "arterial volume at": "V_a at its floor", "cranial CSF volume": "V1/V2 <= 0",
         "T2": "T2 rigid skull", "T3": "T3 residual", "T7": "T7 bookkeeping", "switch branch": "switch inconsistent",
         "NaN": "NaN/inf", "solver failed": "solver failed"}


def _short(e):
    """Short label of an event for the tables: 'name @ t s'."""
    if e is None:
        return "-"
    name = next((v for k, v in SHORT.items() if e[1].startswith(k)), e[1][:28])
    return name + ("" if np.isnan(e[2]) else f" @ {e[2]:.0f} s")


def print_sweep(kind, law, results, thresholds):
    s = SWEEPS[kind]
    rows = sorted((v, r) for (k, v, lw), r in results.items() if k == kind and lw == law)
    print(f"\n=== {s[1]} [{s[2]}], {LAW_LABEL[law]} ===")
    print("status: ok / 2 = assumption violated / 1 = model breaks; first event and its time after the start of the ramp. "
          "CBF, ICP, CBV at the end of\nthe 1800-s hold. flips: changes of the switches venous collapse / resorption"
          f"{' / production' if law == 'ursino' else ''} during the hold. C/Cn min: smallest compliance (raw curve). "
          "* = not settled.")
    print("Values at the end of the run; for a run that stopped (class 1) at the time it stopped, given in 'end'.")
    print(f"{'value':>7} {'st':>3}  {'first class-2 event':<26}{'first class-1 event':<32}{'end':>6}{'CBF %':>8}{'ICP':>8}"
          f"{'ICP max':>8}{'dCBV':>7}  {'flips':<10}{'C/Cn min':>15}  class 3")
    for v, r in rows:
        st = {-1: "err", 0: "ok"}.get(r["cls"], str(r["cls"]))
        if "CBF_end" not in r:
            print(f"{v:>7g} {st:>3}  {_short(r['first2']):<26}{_short(r['first1']):<32}")
            continue
        fl = "/".join(str(n) for n in r["flips"].values())
        print(f"{v:>7g} {st:>3}  {_short(r['first2']):<26}{_short(r['first1']):<32}{r['t_end']:>6.0f}"
              f"{100 * r['CBF_end']:>+8.1f}{r['ICP_end']:>8.2f}{r['ICP_max']:>8.2f}{r['dCBV']:>+7.2f}  {fl:<10}"
              f"{r['C_min_rel']:>7.3f} ({r['C_raw_min']:>+6.2f})  {', '.join(r['info']) or '-'}{'' if r['settled'] else ' *'}")
    if kind == "Pvs":
        dev = [(v, r["ICP_end"] - (v + 3.4722)) for v, r in rows if "ICP_end" in r]
        print("ICP at the end - (P_vs + S1/alpha): " + ", ".join(f"{v:g}: {d:+.2f}" for v, d in dev))


def summary_rows(results, thresholds, sweeps=SWEEPS):
    """Valid range (no class 1 or 2) and the range in which the model runs (no class 1), with what fails first."""
    out = []
    for kind, s in sweeps.items():
        for law in s[5]:
            pts = {v: r for (k, v, lw), r in results.items() if k == kind and lw == law}
            g = grid(kind)
            row = dict(kind=kind, law=law)
            for pname in ("valid", "runs"):
                for side in ("low", "high"):
                    th = thresholds.get((kind, law, pname, side))
                    if th is None:
                        row[(pname, side)] = (None, None)
                    else:
                        a, b = th
                        ev = pts[b]["first" if pname == "valid" else "first1"] if pts.get(b) else None
                        row[(pname, side)] = (0.5 * (a + b), ev, abs(b - a) / 2)
            row["grid"] = (g.min(), g.max())
            out.append(row)
    return out


def print_summary(rows, spec="7.23"):
    print(f"\n=== Summary: limits of validity (spec {spec}) ===")
    print("valid = no class-1 or class-2 event; runs = no class-1 event. A threshold is the middle of the last bisection "
          "interval (+- half its width);\n'none' = nothing failed up to the end of the grid.")
    for row in rows:
        s = ALL[row["kind"]]
        print(f"\n{s[1]} [{s[2]}], {LAW_LABEL[row['law']]}: grid {row['grid'][0]:g} to {row['grid'][1]:g}")
        for pname in ("valid", "runs"):
            parts = []
            for side in ("low", "high"):
                th = row[(pname, side)]
                if th[0] is None:
                    parts.append(f"{side} end: none")
                else:
                    parts.append(f"{side} end: {th[0]:.2f} +- {th[2]:.2f} (first: {_fmt_event(th[1])})")
            print(f"  {pname:<6} " + ";  ".join(parts))


def checks(rep, results, thresholds, n_requested):
    """L0-L3, L5 (spec 7.23)."""
    unclassified = sum(1 for r in results.values() if r["cls"] == -1) + n_requested - len(results)
    rep.check("L0 runs without a classified result", float(unclassified), 0, 0, "")
    for kind, s in SWEEPS.items():
        for law in s[5]:
            r = results[(kind, float(s[3]), law)]
            rep.check(f"L1 {kind}, {law}: class-1/2 events at rest value", float(sum(1 for e in r["events"] if e[0] in (1, 2))),
                      0, 0, "")
    r = results[("Pa", 80.0, "constant")]
    rep.check("L2 CBF change at P_a = 80, 600 s after the ramp", r.get("CBF_600", np.nan), -0.117, -0.107, "rel")
    m = NewModel()
    dev = [abs(r["ICP_end"] - (m.Pvs_n + (m.S1 + v / 60.0) / m.alpha))
           for (k, v, lw), r in results.items() if k == "infusion" and lw == "constant" and r["cls"] == 0]
    rep.check(f"L3 infusion plateau vs formula, max over {len(dev)} valid runs", float(max(dev)) if dev else np.nan,
              0, 0.1, "mmHg")
    dv = [abs(r["ICP_end"] - (v + m.S1 / m.alpha)) for (k, v, lw), r in results.items()
          if k == "Pvs" and v >= 10 and "ICP_end" in r]
    rep.info("L5 P_vs >= 10: max |ICP_end - (P_vs + S1/alpha)|", float(max(dv)) if dv else np.nan, 0, 0.1, "mmHg")


def figure(results, thresholds, path):
    from cbfcsf.plots import plot_limits
    m = NewModel()
    refs = {"infusion": lambda x: m.Pvs_n + (m.S1 + x / 60.0) / m.alpha, "Pvs": lambda x: x + m.S1 / m.alpha}
    ref_label = {"infusion": "steady ICP, constant production: P_vs + (S1 + I)/alpha",
                 "Pvs": "steady ICP: P_vs + S1/alpha"}
    panels = []
    for kind, out_key, ylabel, scale in (("Pa", "CBF_end", "CBF at the end of the hold [% change from rest]", 100.0),
                                         ("PaCO2", "CBF_end", "CBF at the end of the hold [% change from rest]", 100.0),
                                         ("infusion", "ICP_end", "ICP at the end of the hold [mmHg]", 1.0),
                                         ("Pvs", "ICP_end", "ICP at the end of the hold [mmHg]", 1.0)):
        s = SWEEPS[kind]
        series = []
        for law, style in (("constant", dict(color="tab:blue", ls="-", marker="o", ms=3)),
                           ("ursino", dict(color="tab:orange", ls="--", marker="s", ms=3))):
            if law not in s[5]:
                continue
            rows = sorted((v, r) for (k, v, lw), r in results.items() if k == kind and lw == law)
            x = np.array([v for v, _ in rows])
            y = np.array([scale * r[out_key] if out_key in r else np.nan for _, r in rows])
            st = np.array([r["cls"] for _, r in rows])
            settled = np.array([r.get("settled", False) for _, r in rows])
            series.append((LAW_LABEL[law], x, y, st, settled, style))
        ref = None
        if kind in refs:
            xr = np.linspace(grid(kind).min(), grid(kind).max(), 200)
            ref = (xr, refs[kind](xr), ref_label[kind])
        panels.append((s[1], f"{s[1]} [{s[2]}]", ylabel, series, ref))
    plot_limits(panels, path, "New model: one input changed at a time (120 s rest, 10-s ramp, 1800-s hold). Shaded: not valid "
                              "(an assumption of the model violated, or the model breaks)")


def step_limits():
    """python run.py new --limits (spec 7.23)."""
    t0 = time.time()
    print("=== Limits of validity of the new model (spec 7.23). Opt-in: not part of the default run, not part of --all ===")
    print(f"Protocol: {T_ON:g} s rest, a {RISE:g}-s ramp from the resting value, the value held for {HOLD:g} s; one input at a "
          f"time. Every run is\nchecked on its 1-s output grid (shorter events can be missed). Wall-clock limit per run "
          f"{WALL:g} s. Chatter = more than {FLIP_MAX} switch changes in the hold.")
    results, thresholds = run_all()
    n_req = len(results)
    rep = Report()
    checks(rep, results, thresholds, n_req)
    n_fail = rep.show()
    for kind, s in SWEEPS.items():
        for law in s[5]:
            print_sweep(kind, law, results, thresholds)
    print_summary(summary_rows(results, thresholds))
    path = os.path.join(out_dir("new"), "new_model_limits.png")
    figure(results, thresholds, path)
    print(f"\nFigure saved: {path}")
    print(f"{len(results)} runs; limits stage took {time.time() - t0:.0f} s")
    return n_fail


# ---- second part (spec 7.25) ---------------------------------------------------------------------------------------------
def extra_keys():
    """The MAP x PaCO2 grid G and the one-input reference runs of check LE2."""
    keys = [("G", (float(a), float(c)), "constant") for c in G_CO2 for a in G_MAP]
    keys += [("Pa", float(a), "constant") for a in G_MAP] + [("PaCO2", float(c), "constant") for c in G_CO2]
    return keys


def checks_extra(rep, results):
    """LE0-LE4 (spec 7.25)."""
    rep.check("LE0 runs without a classified result", float(sum(1 for r in results.values() if r["cls"] == -1)), 0, 0, "")
    for key in (("E", 2.0, "constant"), ("R", 0.0, "constant"), ("G", (100.0, 40.0), "constant")):
        r = results[key]
        rep.check(f"LE1 {key[0]} {key[1]}: class-1/2 events at rest", float(sum(1 for e in r["events"] if e[0] in (1, 2))),
                  0, 0, "")
    dev = []
    for a in G_MAP:
        g, ref = results[("G", (float(a), 40.0), "constant")], results[("Pa", float(a), "constant")]
        if "CBF_end" in g and "CBF_end" in ref:
            dev.append(abs(g["CBF_end"] - ref["CBF_end"]))
    for c in G_CO2:
        g, ref = results[("G", (100.0, float(c)), "constant")], results[("PaCO2", float(c), "constant")]
        if "CBF_end" in g and "CBF_end" in ref:
            dev.append(abs(g["CBF_end"] - ref["CBF_end"]))
    rep.check(f"LE2 G vs one-input runs, max CBF difference ({len(dev)} pts)", float(max(dev)), 0, 1e-4, "rel")
    rep.check("LE3 O1 at MAP 100: residual MCA_L tissue flow", results[("O1", 100.0, "constant")].get("q_mca", np.nan),
              0.116, 0.126, "rel")
    ok = [(v, r) for (k, v, lw), r in results.items() if k == "E" and r["cls"] != 1 and "ICP_end" in r]
    dev = [abs(r["ICP_end"] - 9.4722) for v, r in ok if r["settled"]]
    rep.check(f"LE4 E: |ICP_end - 9.47|, settled runs ({len(dev)})", float(max(dev)) if dev else np.nan, 0, 0.1, "mmHg")
    dev = [abs(r["ICP_end"] - 9.4722) for v, r in ok if not r["settled"]]
    if dev:
        rep.info(f"LE4 E: |ICP_end - 9.47|, not settled runs ({len(dev)})", float(max(dev)), 0, 0.1, "mmHg")


EXTRA_COLS = {   # kind: (header, function of a result -> formatted cells)
    "E": (f"{'ICP':>8}{'dV spinal':>10}{'min tm':>8}{'CBF %':>8}",
          lambda r: f"{r['ICP_end']:>8.2f}{r['dVspinal']:>+10.2f}{r['tm_spinal_min']:>8.2f}{100 * r['CBF_end']:>+8.1f}"),
    "R": (f"{'dICP mean':>10}{'ICP p-p':>8}{'CBF mean %':>11}{'CBF p-p %':>10}",
          lambda r: f"{r['ICP_mean60']:>+10.2f}{r['ICP_pp60']:>8.2f}{100 * r['CBF_mean60']:>+11.1f}{100 * r['CBF_pp60']:>10.1f}"),
    "O1": (f"{'MCA_L %':>8}{'CBF %':>8}{'ICP':>8}",
           lambda r: f"{100 * r['q_mca']:>8.1f}{100 * r['CBF_end']:>+8.1f}{r['ICP_end']:>8.2f}"),
}
EXTRA_COLS["O2"] = EXTRA_COLS["O1"]


def print_extra_sweep(kind, results):
    s = EXTRA[kind]
    rows = sorted((v, r) for (k, v, lw), r in results.items() if k == kind)
    head, cells = EXTRA_COLS[kind]
    print(f"\n=== {s[1]} [{s[2]}] ===")
    note = {"E": "min tm: smallest spinal transmural pressure (P_spinal - P_epidural) [mmHg]; dV spinal [mL].",
            "R": "Over the last 60 s: dICP mean = mean ICP - rest, p-p = peak-to-peak; chatter allows 2 changes per breath.",
            "O1": "MCA_L %: tissue flow of the occluded territory in % of rest (collateral flow).",
            "O2": "MCA_L %: tissue flow of the occluded territory in % of rest (collateral flow)."}[kind]
    print(note + " * = not settled; 'end': time the run stopped (s after the start of the ramp).")
    print(f"{'value':>7} {'st':>3}  {'first class-2 event':<26}{'first class-1 event':<32}{'end':>6}{head}  {'flips':<10}class 3")
    for v, r in rows:
        st = {-1: "err", 0: "ok"}.get(r["cls"], str(r["cls"]))
        if "CBF_end" not in r:
            print(f"{v:>7g} {st:>3}  {_short(r['first2']):<26}{_short(r['first1']):<32}")
            continue
        fl = "/".join(str(n) for n in r["flips"].values())
        print(f"{v:>7g} {st:>3}  {_short(r['first2']):<26}{_short(r['first1']):<32}{r['t_end']:>6.0f}{cells(r)}  {fl:<10}"
              f"{', '.join(r['info']) or '-'}{'' if r['settled'] else ' *'}")


def print_map(results):
    """G: class of every point and its CBF change at the end."""
    print("\n=== MAP x PaCO2 (spec 7.25): status and CBF change at the end [%] ===")
    print("ok = valid; 2 = an assumption violated; 1 = the model breaks (first class-1 cause listed below). Rows: PaCO2 "
          "[mmHg]; columns: MAP [mmHg].")
    print(f"{'':>7}" + "".join(f"{a:>10g}" for a in G_MAP))
    causes = {}
    for c in G_CO2[::-1]:
        cells = []
        for a in G_MAP:
            r = results[("G", (float(a), float(c)), "constant")]
            st = {-1: "err", 0: "ok"}.get(r["cls"], str(r["cls"]))
            cbf = f"{100 * r['CBF_end']:+.0f}" if "CBF_end" in r else "-"
            cells.append(f"{st:>3} {cbf:>5}")
            if r["cls"] in (1, 2):
                causes[(a, c)] = _short(r["first1"] if r["cls"] == 1 else r["first2"])
        print(f"{c:>7g}" + "".join(f"{x:>10}" for x in cells))
    for (a, c), why in causes.items():
        print(f"  MAP {a:g}, PaCO2 {c:g}: {why}")


def figure_extra(results, path):
    from cbfcsf.plots import plot_limits_extra
    style = dict(color="tab:blue", ls="-", marker="o", ms=3)
    style2 = dict(color="tab:green", ls="--", marker="s", ms=3)

    def series(kind, key, scale, label, st_, shade=True):
        rows = sorted((v, r) for (k, v, lw), r in results.items() if k == kind)
        x = np.array([v for v, _ in rows])
        y = np.array([scale * r[key] if key in r else np.nan for _, r in rows])
        return (label, x, y, np.array([r["cls"] for _, r in rows]),
                np.array([r.get("settled", False) for _, r in rows]), st_, shade)
    xe = np.linspace(0, 40, 50)
    panels = [
        (EXTRA["E"][1], "mean epidural pressure [mmHg]", "ICP at the end of the hold [mmHg]",
         [series("E", "ICP_end", 1.0, "ICP", style)], (xe, 9.4722 + 0 * xe, "steady ICP P_vs + S1/alpha")),
        (EXTRA["R"][1], "respiration amplitude A [mmHg]", "ICP over the last 60 s [mmHg]",
         [series("R", "ICP_mean60", 1.0, "mean ICP - rest", style),
          series("R", "ICP_pp60", 1.0, "ICP peak-to-peak", style2, shade=False)], None),
        (EXTRA["O1"][1], "mean arterial pressure [mmHg]", "flow at the end [% of rest]",
         [series("O1", "q_mca", 100.0, "occluded MCA_L territory", style),
          series("O1", "CBF_end", 100.0, "total CBF change", style2, shade=False)], None),
        (EXTRA["O2"][1], "arterial CO2 pressure [mmHg]", "flow at the end [% of rest]",
         [series("O2", "q_mca", 100.0, "occluded MCA_L territory", style),
          series("O2", "CBF_end", 100.0, "total CBF change", style2, shade=False)], None),
    ]
    st = np.array([[results[("G", (float(a), float(c)), "constant")]["cls"] for a in G_MAP] for c in G_CO2])
    cbf = np.array([[100 * results[("G", (float(a), float(c)), "constant")].get("CBF_end", np.nan) for a in G_MAP]
                    for c in G_CO2])
    plot_limits_extra(panels, (G_MAP, G_CO2, st, cbf), path,
                      "New model, limits of validity, second part (120 s rest, 10-s ramp, hold 1800 s; epidural 6 h; "
                      "respiration 300 s). "
                      "Shaded: not valid; x: the model breaks")


def step_limits_extra():
    """python run.py new --limits-extra (spec 7.25)."""
    t0 = time.time()
    print("=== Limits of validity, second part (spec 7.25). Opt-in: not part of the default run, not part of --all ===")
    print(f"Protocol as --limits (spec 7.23): {T_ON:g} s rest, {RISE:g}-s ramp, hold {HOLD:g} s (epidural pressure: "
          f"{HOLD_E:g} s, spec 7.27); respiration: oscillation of "
          f"P_vs and the epidural pressures,\n{F_RESP:g} Hz, hold {HOLD_R:g} s, output every 0.1 s, max_step 0.2 s. The left "
          f"MCA is occluded by R_MCA,L x 1000. Same classes and criteria;\nadded: spinal transmural pressure < 0 (class 2).")
    results, thresholds = run_all(EXTRA, extra_keys=extra_keys())
    rep = Report()
    checks_extra(rep, results)
    n_fail = rep.show()
    for kind in EXTRA:
        print_extra_sweep(kind, results)
    print_map(results)
    print_summary(summary_rows(results, thresholds, EXTRA), spec="7.25")
    path = os.path.join(out_dir("new"), "new_model_limits_extra.png")
    figure_extra(results, path)
    print(f"\nFigure saved: {path}")
    print(f"{len(results)} runs; limits-extra stage took {time.time() - t0:.0f} s")
    return n_fail


def main_limits_extra(argv, parts=None):
    """--limits-extra: stand-alone (spec 7.25). Combined with any other flag of `new` it stops with an error."""
    other = [a for a in argv if a.startswith("--") and a != "--limits-extra"] + [f"--{q.replace('_', '-')}"
                                                                                  for q in (parts or [])]
    if other:
        raise SystemExit(f"run.py new: --limits-extra runs on its own (spec 7.25); run the other parts separately. "
                         f"Also given: {' '.join(other)}")
    return step_limits_extra()


def main_limits(argv, parts=None):
    """--limits: stand-alone (spec 7.23). Combined with any other flag of `new` it stops with an error."""
    other = [a for a in argv if a.startswith("--") and a != "--limits"] + [f"--{q.replace('_', '-')}" for q in (parts or [])]
    if other:
        raise SystemExit(f"run.py new: --limits runs on its own (spec 7.23); run the other parts separately. "
                         f"Also given: {' '.join(other)}")
    return step_limits()
