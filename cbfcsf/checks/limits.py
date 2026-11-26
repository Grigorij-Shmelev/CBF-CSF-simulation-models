"""Limits of validity of the new model (spec 7.23): one input swept at a time, every run classified, thresholds by bisection.

    python run.py new --limits          # stand-alone, not part of the default run or of --all (a few min, 8 processes)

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

from cbfcsf.common.report import Report
from cbfcsf.common.signals import ramp
from cbfcsf.fit_lit import _one_thread_per_worker
from cbfcsf.models.new_model import Inputs, NewModel
from cbfcsf.paths import out_dir

# ---- protocol (spec 7.23) ----------------------------------------------------------------------------------------------
T_ON, RISE, HOLD = 120.0, 10.0, 1800.0       # rest, ramp, hold [s]
T_END = T_ON + RISE + HOLD
NFEV_MAX = 150_000                           # more right-hand-side evaluations than this = stalled (class 1);
#                                              normal runs need 5 000-55 000 (spec 7.24)
WALL = 120.0                                 # wall-clock safety net per run [s] (also "stalled")
FLIP_MAX = 4                                 # more switch changes than this during the hold = chatter (class 2)
FLOW_TOL = 1e-9                              # a flow below -FLOW_TOL [mL/s] runs against its assumed direction
WORKERS = 8

SWEEPS = {   # key: (Inputs field, label, unit, resting value, grid, laws, bisection tolerance)
    "Pa": ("Pa", "mean arterial pressure P_a", "mmHg", 100.0, np.arange(20.0, 301.0, 20.0), ("constant", "ursino"), 1.0),
    "PaCO2": ("PaCO2", "arterial CO2 pressure P_aCO2", "mmHg", 40.0, np.arange(15.0, 101.0, 5.0), ("constant",), 1.0),
    "infusion": ("infusion", "infusion rate into the lumbar compartment", "mL/min", 0.0,
                 np.array([0.0, 1.5, 3.0, 5.0, 10.0, 15.0, 20.0]), ("constant", "ursino"), 0.5),
    "Pvs": ("Pvs", "dural sinus pressure P_vs", "mmHg", 6.0, np.arange(0.0, 41.0, 5.0), ("constant",), 1.0),
}
LAW_LABEL = {"constant": "constant CSF production", "ursino": "Ursino's CSF production law"}


def grid(kind):
    """The grid of a sweep, with its resting value added if it is not on it (P_vs = 6)."""
    g = SWEEPS[kind][4]
    return np.unique(np.append(g, SWEEPS[kind][3]))


def make_inputs(kind, value):
    """Rest for T_ON, a linear ramp of RISE seconds from the resting value to `value`, then `value` to the end."""
    base = SWEEPS[kind][3]
    prof = lambda t: ramp(t, [(0.0, base), (T_ON, base), (T_ON + RISE, value), (T_END, value)])
    if kind == "infusion":
        return Inputs(infusion=lambda t: np.array([0.0, 0.0, 0.0, 0.0, prof(t) / 60.0]))
    return Inputs(**{SWEEPS[kind][0]: prof})


def integrate(m, inp, t_eval):
    """Radau with the settings of NewModel.simulate() in the scenarios (max_step 5 s, rtol 1e-7, atol 1e-9), stepped by
    hand as solve_ivp() does, so that the output up to the last accepted step survives a failure or a stall.
    Returns (t, Y, message or None, time reached, number of right-hand-side evaluations)."""
    t0 = time.time()
    s = Radau(lambda t, y: m.rhs(t, y, inp), 0.0, m.initial_state(), t_eval[-1], max_step=5.0, rtol=1e-7, atol=1e-9)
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
        if s.nfev > NFEV_MAX:
            msg = f"stalled: more than {NFEV_MAX} right-hand-side evaluations"
            break
        if time.time() - t0 > WALL:
            msg = f"stalled: wall-clock limit of {WALL:g} s"
            break
    if not ts:
        return np.empty(0), np.empty((len(s.y), 0)), msg or "no output", s.t, s.nfev
    return np.concatenate(ts), np.concatenate(ys, axis=1).reshape(len(s.y), -1), msg, s.t, s.nfev


# ---- one run, in a worker process --------------------------------------------------------------------------------------
def run_point(kind, value, law):
    """Simulate one point and classify it. Errors of the model or the solver become class-1 events; the function itself
    does not raise for them."""
    t0 = time.time()
    res = dict(kind=kind, value=float(value), law=law, events=[], wall=0.0)
    m = NewModel(csf_production=law)
    inp = make_inputs(kind, value)
    out = integrate(m, inp, np.arange(0.0, T_END + 0.5, 1.0))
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
        classify(m, inp, r, res)
    res["wall"] = time.time() - t0
    res["cls"] = min((e[0] for e in res["events"] if e[0] in (1, 2)), default=0)
    key = lambda e: (np.inf if np.isnan(e[2]) else e[2], e[0])
    ev = sorted((e for e in res["events"] if e[0] in (1, 2)), key=key)
    res["first"] = ev[0] if ev else None
    for c in (1, 2):
        evc = [e for e in ev if e[0] == c]
        res[f"first{c}"] = evc[0] if evc else None
    return res


def _first(t, mask):
    """Time (s after the start of the ramp) of the first True in mask, or None."""
    return float(t[int(np.argmax(mask))] - T_ON) if np.any(mask) else None


def classify(m, inp, r, res):
    """Spec 7.23: criteria of classes 1-3 on the 1-s output grid, and the summary numbers of one run."""
    t = r["t"]
    ev = res["events"]

    def add(cls, name, mask):
        tm = _first(t, mask)
        if tm is not None:
            ev.append((cls, name, tm))
    # class 1
    add(1, "T2 rigid skull > 1e-3 mL", np.abs(r["Vcranial"] - r["Vcranial"][0]) > 1e-3)
    add(1, "T3 algebraic residual > 1e-8 mL/s", r["res"] > 1e-8)
    add(1, "T7 CSF bookkeeping > 0.05 mL", np.abs(r["dVcsf"] - r["csf_net_in"]) > 0.05)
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
    for name, q in (("q_in < 0 (arterial inflow reversed)", r["q_in"]), ("q_k < 0 (arteriolar flow reversed)", r["q_k"]),
                    ("q_ICA < 0 (inlet flow reversed)", r["q_ICA"]), ("q_pv < 0 (capillary-venous flow reversed)", q_pv),
                    ("q_vs < 0 (venous outflow reversed)", r["q_vs"])):
        q = np.asarray(q)
        add(2, name, np.any(q.reshape(len(t), -1) < -FLOW_TOL, axis=1))
    hold = t >= T_ON
    flips = {}
    for name, c in conds.items():
        ch = np.flatnonzero(np.diff(c[hold].astype(int)) != 0)
        flips[name] = len(ch)
        if len(ch) > FLIP_MAX:
            ev.append((2, f"{name} switch chatter (> {FLIP_MAX} changes)", float(t[hold][ch[FLIP_MAX] + 1] - T_ON)))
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
        settled=bool(np.ptp(r["CBF"][last60]) <= 0.005 * cbf0 and abs(r["ICP"][-1] - r["ICP"][last60][0]) <= 0.05))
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


def run_all(workers=WORKERS):
    """Grid runs of every sweep, then bisection of every boundary ('valid': no class 1 or 2; 'runs': no class 1)."""
    from concurrent.futures import ProcessPoolExecutor
    _one_thread_per_worker()
    results = {}
    keys = [(kind, float(v), law) for kind, s in SWEEPS.items() for law in s[5] for v in grid(kind)]
    preds = {"valid": lambda r: r["cls"] != 0, "runs": lambda r: r["cls"] in (1, -1)}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results.update(_pool_map(ex, keys))
        open_ = {}
        for kind, s in SWEEPS.items():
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
                if abs(b - a) <= 2 * SWEEPS[kind][6]:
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


def summary_rows(results, thresholds):
    """Valid range (no class 1 or 2) and the range in which the model runs (no class 1), with what fails first."""
    out = []
    for kind, s in SWEEPS.items():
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


def print_summary(rows):
    print("\n=== Summary: limits of validity (spec 7.23) ===")
    print("valid = no class-1 or class-2 event; runs = no class-1 event. A threshold is the middle of the last bisection "
          "interval (+- half its width);\n'none' = nothing failed up to the end of the grid.")
    for row in rows:
        s = SWEEPS[row["kind"]]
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


def main_limits(argv, parts=None):
    """--limits: stand-alone (spec 7.23). Combined with any other flag of `new` it stops with an error."""
    other = [a for a in argv if a.startswith("--") and a != "--limits"] + [f"--{q.replace('_', '-')}" for q in (parts or [])]
    if other:
        raise SystemExit(f"run.py new: --limits runs on its own (spec 7.23); run the other parts separately. "
                         f"Also given: {' '.join(other)}")
    return step_limits()
