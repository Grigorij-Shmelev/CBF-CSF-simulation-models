"""Sweeps of CSF production in the new model (spec 7.29): what does it depend on?

    python run.py new --production-sweeps   # stand-alone, not part of the default run or of --all (8 processes)

One quantity is changed at a time, everything else stays at its resting value: arterial pressure, ICP (through a constant
infusion or withdrawal) and four resistances. Every point is run with the autoregulation working and blocked (G_aut = 0).
Production law: option csf_production="ursino", here called filtration-driven CSF production (Ursino & Giannessi 2010,
Eq. 2): q_f = (P_c - P_1) / R_f. Constant production is a horizontal line and is not swept.

The steady state is computed twice: by simulation (NewModel, not changed) and by solving the steady-state equations
directly (steady_state()). The second method also gives the infusion rate for a wanted ICP.
Run it as a script (python run.py ...): the worker processes of Python 3.14 re-import __main__.
"""
import os
import time

import numpy as np
from scipy.optimize import root
from scipy.special import expit

from cbfcsf.checks.limits import NFEV_MAX, RISE, T_END, T_ON, WALL, classify, integrate
from cbfcsf.common.report import Report
from cbfcsf.common.signals import ramp
from cbfcsf.fit_lit import _one_thread_per_worker
from cbfcsf.models.new_model import Inputs, NewModel
from cbfcsf.paths import out_dir

# ---- protocol (spec 7.29) ----------------------------------------------------------------------------------------------
HOLD, HOLD_LOW = 7200.0, 43_200.0            # hold [s]; HOLD_LOW where ICP < P_vs (time constant about 7800 s)
MAX_STEP, DT = 60.0, 5.0                     # solver step limit and output spacing [s]
WORKERS = 8
FLAG = "--production-sweeps"
NAME = "filtration-driven CSF production"
SOURCE = "Ursino & Giannessi 2010, Eq. 2"

STATES = {"working": 0.9, "blocked": 0.0}    # autoregulation gain G_aut (0.9 = Ursino's value, the model's default)
FACTORS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
RESISTANCES = {  # key: (label, {attribute: power of the factor}); alpha is a conductance, so R_out x f = alpha / f
    "art": ("arteriolar resistance", {"R_n": 1}),
    "ven": ("venous resistance (R_pv, R_vs1)", {"R_pv": 1, "R_vs1": 1}),
    "form": ("CSF formation resistance R_f", {"R_f": 1}),
    "out": ("CSF outflow resistance R_out", {"alpha": -1}),
}
KINDS = {"Pa": ("mean arterial pressure P_a", "mmHg"), "ICP": ("ICP, set by infusion or withdrawal", "mmHg"),
         **{k: (v[0], "x rest") for k, v in RESISTANCES.items()}}


def model(state):
    return NewModel(csf_production="ursino", G_aut=STATES[state])


def grid(kind, m):
    if kind == "Pa":
        return [float(v) for v in range(60, 141, 5)]
    if kind == "ICP":
        return sorted([float(v) for v in range(5, 51, 5)] + [float(m.P2_n)])
    return list(FACTORS)


def rest_value(kind, m):
    return {"Pa": m.Pa_n, "ICP": float(m.P2_n)}.get(kind, 1.0)


# ---- steady state without time integration -------------------------------------------------------------------------------
def steady_state(m, Pa=100.0, ICP=None, z0=None, art=1.0, ven=1.0, form=1.0, out=1.0):
    """Steady state of the new model for symmetric sides (spec 3.5 with every derivative = 0), no infusion unless ICP is
    given: then the infusion rate that holds this ICP is returned as I [mL/s]. art, ven, form, out: resistance factors.
    Unknowns z = [P_N, CBF, P_2, V_mca, V_rest, q_mca, q_rest] (one side)."""
    Rv, Rf, alpha = ven * (m.R_pv + m.R_vs1), form * m.R_f, m.alpha / out
    Cn, qn, Rn, Vn = m.C_n[:2], m.q_n[:2], art * m.R_n[:2], m.V_n[:2]
    R_feed = np.array([m.R_MCA, m.R_rest])

    def equations(z):
        PN, cbf, P2, V, q = z[0], z[1], z[2], z[3:5], z[5:7]
        Pc = max(P2, m.Pvs_n) + Rv * cbf                              # Starling outlet, then both venous resistances
        x = -m.G_aut * (q - qn) / qn                                  # x_CO2 = 0 at P_aCO2 = 40
        sat = np.where(x < 0, m.sat1, m.sat2)
        C = Cn * np.maximum((1.0 - sat) + 2.0 * sat * expit(x / (Cn * sat / 2.0 * m.kC_scale)), m.C_min_frac)
        e = V / C
        Pk, R = P2 + e, Rn * (Vn / V) ** 2
        q_in, q_k = (PN - Pk) / (R_feed + R / 2.0), (Pk - Pc) / (R / 2.0)
        q_c = (e[1] - e[0]) / m.R_c * np.array([1.0, -1.0])
        q_f = max(0.0, (Pc - P2) / (Rf + m.R12))
        F_out = alpha * max(P2 - m.Pvs_n, 0.0)
        last = P2 - ICP if ICP is not None else 1e3 * (F_out - q_f)
        res = np.array([(Pa - PN) / m.R_ICA - q_in.sum(), cbf - 2.0 * q_k.sum(), last, *(q_in - q_k + q_c), *(q_k - q)])
        return res, dict(ICP=P2, CBF=cbf / m.q_n_total, prod=q_f / m.S1, Pc=Pc, I=F_out - q_f)

    if z0 is None:
        z0 = np.array([m.PN_n, m.q_n_total, m.P2_n, *Vn, *qn])
    s = root(lambda z: equations(z)[0], z0, method="hybr", tol=1e-12)
    res, o = equations(s.x)
    if np.max(np.abs(res)) > 1e-7:
        raise RuntimeError(f"steady_state: no solution (residual {np.max(np.abs(res)):.1e}) at Pa {Pa}, ICP {ICP}, "
                           f"factors {art}, {ven}, {form}, {out}")
    o["z"] = s.x
    return o


def steady_sweep(m, kind):
    """steady_state() over the grid of a sweep, followed from the resting value outwards in small steps."""
    rest, vals, res = rest_value(kind, m), grid(kind, m), {}
    for seq in (sorted(v for v in vals if v >= rest), sorted((v for v in vals if v < rest), reverse=True)):
        z, cur = None, rest
        for v in seq:
            for w in (np.linspace(cur, v, 6)[1:] if v != cur else [v]):
                o = steady_state(m, z0=z, **{kind: float(w)})
                z = o["z"]
            cur, res[v] = v, o
    if kind == "ICP":
        res[rest]["I"] = 0.0
    return res


def rigid(m, kind, v):
    """Production (1 = rest) if no vessel changed its diameter: all resistances constant, so it is proportional to
    CPP = P_a - ICP (spec 7.29; ICP > P_vs only)."""
    cpp_n = m.Pa_n - m.P2_n
    if kind == "ICP":
        return (m.Pa_n - v) / cpp_n if v >= m.Pvs_n else np.nan
    return (v - m.Pvs_n) / (cpp_n + m.S1 / m.alpha)                    # with ICP = P_vs + S1 * production / alpha


# ---- one run, in a worker process ----------------------------------------------------------------------------------------
class SweptModel(NewModel):
    """NewModel whose attributes in `powers` follow (resting value) * f(t)**power. They change after the calibration, so
    the resting state is the usual one and the change is a disturbance. The equations are those of NewModel."""

    def set_sweep(self, powers, f):
        self._base = {n: (getattr(self, n), p) for n, p in powers.items()}
        self._f = f
        return self

    def solve_algebraic(self, t, y, inp):
        f = self._f(t)
        for n, (v, p) in self._base.items():
            setattr(self, n, v * f ** p)
        return super().solve_algebraic(t, y, inp)


def run_point(kind, value, state, rate):
    """Simulate one point; rate: infusion [mL/s] of the ICP sweep. Returns the end values, the events of spec 7.23 and the
    production over time."""
    t0 = time.time()
    m = model(state)                                                   # resting parameters, for classify()
    hold = HOLD_LOW if kind == "ICP" and value < m.Pvs_n else HOLD
    t_end = T_ON + RISE + hold
    to = lambda a, b: (lambda t: ramp(t, [(0.0, a), (T_ON, a), (T_ON + RISE, b), (t_end, b)]))
    run, inp, f = m, Inputs(), None
    if kind == "Pa":
        inp = Inputs(Pa=to(m.Pa_n, value))
    elif kind == "ICP":
        prof = to(0.0, rate)
        inp = Inputs(infusion=lambda t: np.array([0.0, 0.0, 0.0, 0.0, prof(t)]))
    else:
        f = to(1.0, value)
        run = SweptModel(csf_production="ursino", G_aut=STATES[state]).set_sweep(RESISTANCES[kind][1], f)
    scale = t_end / T_END
    t, Y, msg, t_reached, nfev = integrate(run, inp, np.arange(0.0, t_end + 0.5 * DT, DT), MAX_STEP,
                                           int(NFEV_MAX * scale), WALL * scale)
    res = dict(kind=kind, value=value, state=state, rate=rate, events=[], nfev=nfev)
    if msg is not None:
        res["events"].append((1, msg, t_reached - T_ON))
    r = run.observe(t, Y, inp)
    # classify() reads the venous branch in use from q_vs * R_vs1 with one R_vs1: give it q_vs scaled to the resting R_vs1
    seen = dict(r, q_vs=r["q_vs"] * np.array([f(ti) for ti in t])) if kind == "ven" else r
    classify(m, inp, seen, res)
    keep = t <= T_ON + 3600.0
    res.update(prod=float(r["q_f"][-1] / m.S1), CBF=float(r["CBF"][-1] / m.q_n_total), ICP=float(r["ICP"][-1]),
               Pc=float(r["Pc"][-1]), grad=float(r["Pc"][-1] - r["P1"][-1]), Pa=float(inp.Pa(t[-1])),
               t=t[keep] - T_ON, q=r["q_f"][keep] / m.S1, wall=time.time() - t0)
    res["CPP"] = res["Pa"] - res["ICP"]
    return res


def run_all(workers=WORKERS):
    """All points of all sweeps in both states. Returns (steady, results), both keyed by (kind, value, state)."""
    from concurrent.futures import ProcessPoolExecutor
    _one_thread_per_worker()
    steady = {(kind, v, st): o for st in STATES for kind in KINDS for v, o in steady_sweep(model(st), kind).items()}
    order = sorted(steady, key=lambda k: not (k[0] == "ICP" and k[1] < 6.0))                 # the long runs first
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {k: ex.submit(run_point, *k, steady[k]["I"] if k[0] == "ICP" else 0.0) for k in order}
        results = {k: futs[k].result() for k in steady}
    return steady, results


# ---- output ----------------------------------------------------------------------------------------------------------------
def formula(m, r):
    """General steady-state production (1 = rest) from CBF, ICP and the resistances (spec 7.29, prediction 3)."""
    ven = r["value"] if r["kind"] == "ven" else 1.0
    form = r["value"] if r["kind"] == "form" else 1.0
    grad = max(r["ICP"], m.Pvs_n) - r["ICP"] + ven * (m.R_vs1 + m.R_pv) * r["CBF"] * m.q_n_total
    return grad / (form * m.R_f + m.R12) / m.S1


def is_low(k):
    return k[0] == "ICP" and k[1] < 6.0


def checks(rep, steady, results):
    """W1-W7, W9 (spec 7.29). W8 is the regression test."""
    m = model("working")
    main = [k for k in results if not is_low(k)]
    d_prod = lambda k: 100.0 * abs(results[k]["prod"] - steady[k]["prod"])
    d_icp = lambda k: abs(results[k]["ICP"] - steady[k]["ICP"])
    rep.check(f"W1 simulation vs steady state, {len(main)} runs: prod.", max(map(d_prod, main)), 0, 0.5, "points")
    rep.check("W1 same: ICP", max(map(d_icp, main)), 0, 0.05, "mmHg")
    ven = [results[("ven", f, "working")] for f in FACTORS]
    rep.check("W2 venous R, working: max |production/factor - 1|", max(abs(r["prod"] / r["value"] - 1) for r in ven), 0,
              0.01, "rel")
    rep.check("W2 venous R, working: max |CBF change|", max(abs(r["CBF"] - 1) for r in ven), 0, 0.005, "rel")
    w3 = [100.0 * (results[("ICP", v, "working")]["prod"] - 1) for v in (10.0, 15.0, 20.0, 25.0)]
    rep.check("W3 ICP 10-25, working: lowest production", min(w3), -3.5, 0, "%")
    rep.check("W3 ICP 10-25, working: highest production", max(w3), -3.5, 0, "%")
    blocked = [results[("ICP", float(v), "blocked")]["prod"] for v in range(10, 51, 5)]
    rep.check("W4 ICP 20, blocked: production change", 100.0 * (blocked[2] - 1), -29.1, -27.1, "%")
    rep.check("W4 ICP 10-50, blocked: largest step (falls if < 0)", 100.0 * max(np.diff(blocked)), -100, -1e-9, "points")
    rep.check(f"W5 general formula, {len(results)} runs: production", 100.0 * max(abs(r["prod"] - formula(m, r))
                                                                             for r in results.values()), 0, 0.5, "points")
    rest = [r for (k, v, s), r in results.items() if v == rest_value(k, m)]
    rep.check(f"W6 {len(rest)} rest points: max rel. drift", max(max(abs(r["prod"] - 1), abs(r["ICP"] / m.P2_n - 1))
                                                              for r in rest), 0, 1e-6, "rel")
    rep.check("W7 class-1/2 events in all runs", float(sum(1 for r in results.values() for e in r["events"] if e[0] in (1, 2))),
              0, 0, "")
    low = [k for k in results if is_low(k)]
    rep.info("W9 ICP 5: simulation vs steady state, production", max(map(d_prod, low)), 0, 0.5, "points")
    rep.info("W9 ICP 5: same, ICP", max(map(d_icp, low)), 0, 0.05, "mmHg")


def print_sweep(kind, steady, results, m):
    """One table: production from the simulation [mL/day, % of rest] and from steady_state() [%], CBF, ICP, P_c - P_1."""
    label, unit = KINDS[kind]
    cols = ("mL/day", "%", "calc %", "CBF %", "ICP", "Pc-P1") + (("I",) if kind == "ICP" else ())
    head = "".join(f"{c:>8}" for c in cols)
    print(f"\n=== {label} [{unit}] ===\n{str():>8} |{' autoregulation working':<{len(head)}} |{' autoregulation blocked':<{len(head)}}\n"
          f"{'value':>8} |{head} |{head}")
    for v in grid(kind, m):
        cells = []
        for st in STATES:
            r, o = results[(kind, v, st)], steady[(kind, v, st)]
            row = (f"{r['prod'] * m.S1 * 86400:8.1f}{100 * r['prod']:8.1f}{100 * o['prod']:8.1f}{100 * r['CBF']:8.1f}"
                   f"{r['ICP']:8.2f}{r['grad']:8.2f}" + (f"{60 * o['I']:8.2f}" if kind == "ICP" else ""))
            cells.append(row + (" " if r["settled"] else "*"))
        print(f"{v:8.2f} |{'|'.join(cells)}")


GROUPS = {"P_a and ICP sweeps": ("Pa", "ICP"), "arteriolar, venous, outflow R": ("art", "ven", "out"),
          "formation resistance R_f": ("form",)}
AGAINST = {"Pa": "P_a [mmHg]", "ICP": "ICP [mmHg]", "CPP": "CPP = P_a - ICP [mmHg]", "CBF": "CBF [% of rest]",
           "grad": "P_c - P_1 [mmHg]"}


def r2(rows, key):
    return float(np.corrcoef([r[key] for r in rows], [r["prod"] for r in rows])[0, 1] ** 2)


def r2_table(results):
    """r^2 of production against each quantity, for the point sets of spec 7.29."""
    sets = {"P_a + ICP, working": lambda r: r["kind"] in ("Pa", "ICP") and r["state"] == "working",
            "P_a + ICP, blocked": lambda r: r["kind"] in ("Pa", "ICP") and r["state"] == "blocked",
            "all but R_f": lambda r: r["kind"] != "form", "all": lambda r: True}
    out = {}
    for name, sel in sets.items():
        rows = [r for r in results.values() if sel(r)]
        out[name] = (len(rows), {k: r2(rows, k) for k in AGAINST})
    return out


def step_production_sweeps():
    """python run.py new --production-sweeps (spec 7.29)."""
    t0 = time.time()
    from cbfcsf.plots import plot_production_correlation, plot_production_sweeps, plot_production_time
    print("=== What does CSF production depend on? Sweeps of the new model (spec 7.29). Opt-in: not part of the default run "
          "or of --all ===")
    print(f"Production: {NAME} ({SOURCE}), q_f = (P_c - P_1)/R_f. One quantity at a time: {T_ON:g} s rest, "
          f"{RISE:g}-s ramp, hold {HOLD:g} s\n(ICP below the sinus pressure: {HOLD_LOW:g} s). Blocked = G_aut 0: the vessels "
          f"still distend passively. The result describes the model, not physiology.")
    steady, results = run_all()
    m = model("working")
    rep = Report()
    checks(rep, steady, results)
    n_fail = rep.show()
    for kind in KINDS:
        print_sweep(kind, steady, results, m)
    print("\nPressures in mmHg; I = infusion in mL/min that gives the ICP (negative: withdrawal); * = not settled at the end.")
    table = r2_table(results)
    print("\n=== r^2 of production (linear) against ... ===\n" + f"{'points':<24}{'n':>5}" + "".join(f"{k:>9}" for k in AGAINST))
    for name, (n, row) in table.items():
        print(f"{name:<24}{n:>5}" + "".join(f"{row[k]:9.3f}" for k in AGAINST))
    print("grad = P_c - P_1. r^2 = 1 for it is the production equation itself (R_f constant), not a discovery; the other values\n"
          "depend on the chosen grid.")

    day = m.S1 * 86400
    curves = {(kind, st): (np.array(grid(kind, m)), day * np.array([results[(kind, v, st)]["prod"] for v in grid(kind, m)]))
              for kind in KINDS for st in STATES}
    fine = {"Pa": np.linspace(60, 140, 81), "ICP": np.linspace(m.Pvs_n, 50, 89)}
    lines = {k: (x, day * np.array([rigid(m, k, v) for v in x])) for k, x in fine.items()}
    d = out_dir("new")
    paths = [os.path.join(d, f"new_model_production_{n}.png") for n in ("sweeps", "sweeps_time", "correlation")]
    plot_production_sweeps(curves, lines, {k: KINDS[k] for k in KINDS}, {"Pa": m.Pa_n, "ICP": m.P2_n}, day, m.Pvs_n, paths[0],
                           f"New model, {NAME} ({SOURCE}): steady production when one quantity is changed")
    plot_production_time({(kind, st): [(v, results[(kind, v, st)]["t"], day * results[(kind, v, st)]["q"])
                                       for v in grid(kind, m)] for kind in ("Pa", "art", "ICP") for st in STATES},
                         {k: (KINDS[k], rest_value(k, m)) for k in ("Pa", "art", "ICP")}, paths[1],
                         f"New model, {NAME}: production over time, one curve per step (the change starts at 0 min; at ICP 5 mmHg the steady "
                         "state takes hours)")
    pts = {g: [r for r in results.values() if r["kind"] in kinds] for g, kinds in GROUPS.items()}
    plot_production_correlation(pts, AGAINST, {"all": table["all"][1], "without R_f": table["all but R_f"][1]}, day, paths[2],
                                f"New model, {NAME}: steady production of all {len(results)} runs against five quantities")
    for p in paths:
        print(f"Figure saved: {p}")
    print(f"{len(results)} runs; production-sweeps stage took {time.time() - t0:.0f} s")
    return n_fail


def main_production_sweeps(argv, parts=None):
    """--production-sweeps: stand-alone (spec 7.29). Combined with any other flag of `new` it stops with an error."""
    other = [a for a in argv if a.startswith("--") and a != FLAG] + [f"--{q.replace('_', '-')}" for q in (parts or [])]
    if other:
        raise SystemExit(f"run.py new: {FLAG} runs on its own (spec 7.29); run the other parts separately. "
                         f"Also given: {' '.join(other)}")
    return step_production_sweeps()
