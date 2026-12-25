"""Checks U0-U6 of the interactive window (spec 7.31), without a display: python run.py ui --selftest

Is the window the same model? run_case() is compared with NewModel().simulate() (U0), with the resting state (U1), with results
that other commands have already recorded (U2-U4), and the buttons are pressed on a canvas without a display (U5).
The expected values are the recorded ones, written here as constants; they are not recomputed.
The runs are shared among up to 8 processes. Run it as a script (python run.py ...): the worker processes of Python 3.14
re-import __main__.
"""
import csv
import os
import tempfile

import numpy as np

from cbfcsf.checks.production_sweeps import model, steady_state
from cbfcsf.common.report import Report
from cbfcsf.fit_lit import _one_thread_per_worker
from cbfcsf.models.new_model import NewModel
from cbfcsf.ui import MAX_STEP, NORMAL, SCENARIOS, SOMETIMES, Settings, Window, describe, run_case

WORKERS = min(8, os.cpu_count() or 1)
PCT, MMHG, ML = 0.06, 0.006, 0.006      # half a unit of the last recorded digit, plus 20 %
# U0: 1e-5 for the start-up settings. The other scenarios had the same bound before the first run; the infusion test missed it
# (2.0e-5) with several BLAS threads and keeps it (3.8e-6) with one, so the size depends on round-off and on the computer. The
# error was in simulate(): 2.0e-5 after the end of the infusion, run_case() 1.9e-6, both against a solution with 1000 times
# smaller tolerances. Widened after that run (spec 7.31).
U0_START, U0_OTHER = 1e-5, 5e-5


def expected_results():
    """U2-U4: (check, settings, quantity of run_one(), recorded value, tolerance, unit)."""
    co2, co2_60 = dict(scenario="co2"), dict(scenario="co2", PaCO2=60.0)
    lit, mca = dict(scenario="lit"), dict(scenario="mca")
    pvs15 = dict(scenario="rest", Pvs=15.0, production="constant")
    rows = [   # spec 7.34; U2e spec 7.30; U2f spec 7.24
        ("U2a CO2 47.5: CBF change", co2, "CBF", 31.6, PCT, "%"),
        ("U2a CO2 47.5: stressed CBV change", co2, "CBV", 3.54, ML, "mL"),
        ("U2a CO2 47.5: highest ICP", co2, "ICP_max", 12.35, MMHG, "mmHg"),
        ("U2a CO2 47.5: ICP at its end", co2, "ICP_change", 11.27, MMHG, "mmHg"),
        ("U2b CO2 60: CBF change", co2_60, "CBF", 51.0, PCT, "%"),
        ("U2b CO2 60: stressed CBV change", co2_60, "CBV", 5.78, ML, "mL"),
        ("U2b CO2 60: highest ICP", co2_60, "ICP_max", 14.66, MMHG, "mmHg"),
        ("U2c LIT 10 min: ICP at its end", lit, "ICP_change", 22.26, MMHG, "mmHg"),
        ("U2c LIT 10 min: stressed CBV change", lit, "CBV", 0.88, ML, "mL"),
        ("U2d MCA occlusion: territory flow", mca, "MCA", 12.2, PCT, "%"),
        ("U2d MCA occlusion: CBF change", mca, "CBF", -26.4, PCT, "%"),
        ("U2d MCA occlusion: CBV change", mca, "CBV", -2.49, ML, "mL"),
        ("U2d MCA occlusion: ICP at its end", mca, "ICP_change", 8.46, MMHG, "mmHg"),
        ("U2e MAP 60, 2 h: CBF, % of rest", dict(scenario="rest", MAP=60.0, duration=120.0), "CBF_pct", 40.9, 0.1, "%"),
        ("U2e MAP 80, 2 h: CBF, % of rest", dict(scenario="rest", MAP=80.0, duration=120.0), "CBF_pct", 90.4, 0.1, "%"),
        ("U2f sinus pressure 15, 30 min: ICP", pvs15, "ICP_change", 18.45, 0.02, "mmHg"),
        ("U2f sinus pressure 15, 30 min: CBF change", pvs15, "CBF", -1.1, 0.1, "%"),
    ]
    for law, icp, day, plateau, low, fall in (("constant", 9.50, 550.0, 23.11, 8.45, -0.18),
                                              ("ursino", 10.58, 724.5, 23.04, 8.80, -1.01)):     # spec 7.20
        long = dict(scenario="co2", duration=50.0, production=law)
        rows += [
            (f"U3 {law}: 5 % CO2 50 min, ICP", long, "ICP_change", icp, 0.01, "mmHg"),
            (f"U3 {law}: 5 % CO2 50 min, production", long, "prod_day", day, 0.5, "mL/day"),
            (f"U3 {law}: LIT plateau, 83 min", dict(scenario="lit", duration=83.0, production=law), "ICP_change", plateau, 0.01,
             "mmHg"),
            (f"U3 {law}: 3 x CO2, lowest ICP afterwards", dict(scenario="etco2", production=law), "ICP_low", low, 0.01, "mmHg"),
            (f"U3 {law}: MCA occlusion, ICP change", dict(scenario="mca", production=law), "ICP_shift", fall, 0.01, "mmHg"),
        ]
    rows.append(("U3 constant: MCA occlusion, territory flow", dict(scenario="mca", production="constant"), "MCA", 12.1, 0.1,
                 "%"))                                                                           # spec 7.26
    rate = 60.0 * steady_state(model("blocked"), ICP=20.0)["I"]                                  # spec 7.30
    icp20 = dict(scenario="lit", infusion=rate, duration=120.0, aut=0.0)
    rows += [("U4 blocked, ICP raised to 20: ICP", icp20, "ICP_change", 20.0, 0.05, "mmHg"),
             ("U4 blocked, ICP raised to 20: production", icp20, "prod_pct", 71.9, 0.5, "%")]
    for aut, name, value in ((0.0, "blocked", 158.3), (1.0, "working", 101.5)):
        rows.append((f"U4 {name}, MAP 120: production", dict(scenario="rest", MAP=120.0, duration=120.0, aut=aut), "prod_pct",
                     value, 0.5, "%"))
    return rows


def run_one(s):
    """One run in a worker process: the key numbers and a few more, the validity events, the number of evaluations."""
    c = run_case(s)
    k = c["key"]
    k.update(CBF_pct=100.0 + k["CBF"], ICP_shift=k["ICP_change"] - k["ICP_rest"], prod_day=1440.0 * k["prod"],
             ICP_low=float(np.min(c["ICP"][c["marks"][1]:])), ICP_dev=float(np.max(np.abs(c["ICP"] - c["m"].P2_n))),
             CBF_dev=float(np.max(np.abs(c["CBF"]))))
    return dict(key=k, events=c["events"], nfev=c["nfev"])


def compare_simulate(name):
    """U0, in a worker process: the window's integration (fixed-step Jacobian) against NewModel().simulate() (SciPy's) with the
    same inputs; largest difference of ICP [mmHg], CBF [mL/s] and stressed CBV [mL] over the run."""
    c = run_case(Settings(scenario=name))
    r = NewModel().simulate(c["inp"], c["t"][-1], t_eval=c["t"], max_step=MAX_STEP)
    return max(float(np.max(np.abs(r[k] - c["r"][k]))) for k in ("ICP", "CBF", "Vblood"))


def grey_lines(w):
    """The reference curves in the panels CBF, v_MCA, CBV, ICP."""
    return [ln.get_ydata() for ax in w.axes[1:5] for ln in ax.get_lines()[:-1]]


def check_window():
    """U5, in a worker process: the buttons, pressed through their callbacks on a canvas without a display. Returns the failed
    expectations and the largest difference between a saved CSV and the plotted series."""
    import matplotlib
    matplotlib.use("Agg")
    first, second = run_case(Settings()), run_case(Settings(MAP=80.0))
    keys = ("CBF", "vMCA", "CBV", "ICP")
    same = lambda lines, c: len(lines) == 4 and all(np.array_equal(a, c[k]) for a, k in zip(lines, keys))
    bad = []

    def expect(name, ok):
        if not ok:
            bad.append(name)
    with tempfile.TemporaryDirectory() as folder:
        w = Window(folder=folder, show_time=False)
        expect("Save without a run writes nothing", w.on_save() == [] and not os.listdir(folder))
        w.on_run()
        current = lambda: [ax.get_lines()[-1].get_ydata() for ax in w.axes[1:5]]
        expect("Run plots what run_case() returns", same(current(), first) and not grey_lines(w))
        w.on_keep()
        w.sliders["MAP"].set_val(80.0)
        expect("a moved slider asks for Run", "press Run" in w.status.get_text())
        w.on_run()
        expect("the new run is plotted", same(current(), second))
        expect("the reference is the first run, unchanged", same(grey_lines(w), first))
        expect("title lines", describe(second["settings"]) in w.title_run.get_text() and describe(first["settings"])
               in w.title_ref.get_text() and "MAP 80 mmHg" in w.title_run.get_text())
        paths = w.on_save(stem="ui_selftest")
        expect("Save writes the PNG and two CSV files", len(paths) == 3 and all(os.path.getsize(p) > 1000 for p in paths))
        err = 0.0
        for p, c in zip(paths[1:], (second, first)):
            with open(p, encoding="utf-8") as fh:
                rows = list(csv.DictReader(ln for ln in fh if not ln.startswith("#")))
            for col, key in (("time_s", "t"), ("ICP_mmHg", "ICP"), ("CBF_change_pct", "CBF"),
                             ("CSF_resorption_mL_min", "resorption")):
                err = max(err, float(np.max(np.abs(np.array([float(row[col]) for row in rows]) - c[key]))))
        w.on_clear()
        expect("Clear reference removes the grey curves", not grey_lines(w) and w.title_ref.get_text() == "")
        for i, (name, sc) in enumerate(SCENARIOS.items()):
            w.radio_scenario.set_active(i)
            expect(f"scenario {name}: default duration", w.sliders["duration"].val == sc.minutes)
            expect(f"scenario {name}: unused sliders locked",
                   all(w.sliders[q].get_active() == (q in sc.uses) for q in SOMETIMES))
        w.busy = True
        before = w.result
        w.on_run()
        expect("a click during a run is ignored", w.result is before)
    return bad, err


def selftest():
    """python run.py ui --selftest. Returns the number of failed checks."""
    from concurrent.futures import ProcessPoolExecutor
    print("=== Interactive window: checks without a display (spec 7.31) ===")
    rows, rest = expected_results(), Settings(scenario="rest")
    cases = list(dict.fromkeys([rest] + [Settings(**kw) for _n, kw, *_ in rows]))       # every case once, fixed order
    names = [NORMAL.scenario] + [k for k in SCENARIOS if k != NORMAL.scenario]
    _one_thread_per_worker()
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        window = ex.submit(check_window)
        diffs = [ex.submit(compare_simulate, n) for n in names]
        futures = {s: ex.submit(run_one, s) for s in cases}
        diffs, done = [f.result() for f in diffs], {s: f.result() for s, f in futures.items()}
        bad, csv_diff = window.result()
    rep = Report()
    for n, d in zip(names, diffs):
        start = n == NORMAL.scenario
        rep.check(f"U0 {n}{' (start-up)' if start else ''}: vs simulate(), max diff", d, 0, U0_START if start else U0_OTHER,
                  "mmHg|mL")
    k = done[rest]["key"]
    rep.check("U1 rest: resting ICP", k["ICP_rest"], 9.4715, 9.4725, "mmHg")
    rep.check("U1 rest: max |ICP - 9.472|", k["ICP_dev"], 0, 1e-4, "mmHg")
    rep.check("U1 rest: max |CBF change|", k["CBF_dev"], 0, 1e-3, "%")
    for name, kw, key, value, tol, unit in rows:
        rep.check(f"{name} = {value:g}", done[Settings(**kw)]["key"][key], value - tol, value + tol, unit)
    rep.check("U5 window: failed expectations", float(len(bad)), 0, 0, "")
    rep.check("U5 saved CSV vs plotted series, max diff", csv_diff, 0, 1e-6, "")
    events = [(describe(s), e) for s, c in done.items() for e in c["events"]]
    rep.check(f"U6 class-1/2 events in {len(done)} runs", float(len(events)), 0, 0, "")
    n_fail = rep.show()
    for name in bad:
        print(f"U5 failed: {name}")
    for name, e in events:
        print(f"U6 event: {name}: class {e[0]}, {e[1]}")
    n = [c["nfev"] for c in done.values()]
    print(f"Right-hand-side evaluations per run: {min(n)} to {max(n)}")
    return n_fail
