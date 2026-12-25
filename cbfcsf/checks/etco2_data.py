"""End-tidal CO2 from measurements: population values as presets (spec 7.37) and recordings of the capnometer (spec 7.36).

    python run.py new --etco2-preset all           # the three presets side by side, one table and two figures (about 25 s)
    python run.py new --etco2-preset smid_median   # one preset, with the table of every cycle
    python run.py new --etco2-capno synthetic      # checks of the reader on synthetic files; no data needed (about 40 s)
    python run.py new --etco2-capno PATH [--etco2-events FILE]
                                                   # the model driven by one recording. PATH = raw export (.xlsx; list of events:
                                                   # FILE, or capno-events.csv in the same folder), or the common beginning of the
                                                   # phase files (.../sub-XXX for .../sub-XXX_baseline.csv, .../sub-XXX_co2-0.csv, ...)

Stand-alone: not part of the default run or of --all. The default input of every scenario stays the placeholder.
Figures of recordings show a person's data: they go to outputs/new/measured/, which is not tracked by git.
"""
import csv
import os
import tempfile
import zipfile
from dataclasses import astuple, replace
from datetime import datetime, timedelta

import numpy as np

from cbfcsf.checks.new import (ETCO2_DT, ETCO2_PAD, ETCO2_RISING, _etco2_panels, _etco2_volumes, _f, common_checks, etco2_case,
                               etco2_metrics, etco2_signals, icp_min_after_last, print_etco2_table, print_volume_table, run_etco2)
from cbfcsf.common.report import Report
from cbfcsf.common.signals import (CAPNO_END_GAP, CAPNO_MAX_GAP, CAPNO_RANGE, CAPNO_TIME, ETCO2_PRESETS, PROTOCOL_A, EtCO2Protocol,
                                   etco2_curve, read_capno_phases, read_capno_xlsx)
from cbfcsf.models.new_model import NewModel
from cbfcsf.paths import out_dir
from cbfcsf.plots import plot_etco2, plot_etco2_onset

FLAGS = ("--etco2-preset", "--etco2-capno", "--etco2-events")
SOURCE = "measured by J. Smid, CVUT, unpublished: 12 volunteers, 45 inhalations"

# ----------------------------------------------------------------------------------------------------------------------
# Presets (spec 7.37)
# ----------------------------------------------------------------------------------------------------------------------
PLACEHOLDER_A = "placeholder, prot. A"       # the placeholder values on the measured schedule: separates schedule from values
# Bounds fixed before the code existed, from a hand model (spec 7.37): t90 of CBF in cycle 1 [s], CBF rise at the end of
# inhalation 1 [rel], highest ICP and undershoot [mmHg]; `end` = input at the end of inhalation 1 [mmHg], analytic
BOUNDS = {
    "smid_median": dict(t90=(117.7, 123.7), rise=(0.387, 0.407), icp=(13.26, 13.56), under=(0.77, 0.97), end=51.662),
    "smid_lmem": dict(t90=(128.6, 134.6), rise=(0.340, 0.360), icp=(12.70, 13.00), under=(0.64, 0.84), end=50.290),
}
DEFAULT_FIELDS = (40.0, 7.5, 20.0, 20.0, 0.0, 0.0, 120.0, 3, 180.0, 90.0, 1200.0)     # the placeholder, field by field
STYLES = {PLACEHOLDER_A: dict(color="0.45", lw=1.2, ls="--"), "smid_median": dict(color="tab:blue", lw=1.4),
          "smid_lmem": dict(color="tab:red", lw=1.4)}
NAMES = {PLACEHOLDER_A: "placeholder values", "smid_median": "measured, medians", "smid_lmem": "measured, mixed model"}


def switch_values(proto):
    """Input at every switch of the gas, (time [s], P [mmHg]), in closed form per cycle (written separately from the recursion of
    etco2_curve()): P - P0 rises from x to dP + (x - dP) exp(-t_inhale / tau_on), then falls by the factor exp(-t_air / tau_off)."""
    x, out = 0.0, []
    for on, off in zip(proto.onsets, proto.offsets):
        top = proto.dP + (x - proto.dP) * np.exp(-proto.t_inhale / proto.tau_on)
        out += [(on, proto.P0 + x), (off, proto.P0 + top)]
        x = top * np.exp(-proto.t_air / proto.tau_off)
    return out


def t90_by_hand(proto, m):
    """t90 of CBF in inhalation 1 [s] without running the model (spec 7.37). Three time constants: the input follows the gas with
    a = tau_on, the CO2 state follows the input with b = tau_CO2, and CBF goes with x_CO2 + tau_aut dx_CO2/dt, c = tau_aut (linear, no
    saturation). Share of the final rise, a != b:
    y(t) = 1 - (a - c) / (a - b) exp(-t / a) + (b - c) / (a - b) exp(-t / b);  t90 is where y = 0.9 y(end of the inhalation)."""
    a, b, c = proto.tau_on, m.tau_CO2, m.tau_aut
    t = np.linspace(0.0, proto.t_inhale, 18001)
    y = 1 - (a - c) / (a - b) * np.exp(-t / a) + (b - c) / (a - b) * np.exp(-t / b)
    return float(np.interp(0.9 * y[-1], y, t))


def preset_case(rep, name, proto):
    """One preset through the model: conservation and sanity (PR2), recovery (PR7), and the numbers of the comparison table."""
    curve, m = etco2_curve(proto), NewModel(PaCO2_n=proto.P0 + proto.gap)
    case = etco2_case(rep, m, name, proto, curve)
    r, t, met = case["r"], case["r"]["t"], case["met"]
    rest = {k: met[k][0]["y_rest"] for k in met}
    cbf, i = met["CBF"][0], int(np.argmax(r["ICP"]))
    low, t_low = icp_min_after_last(case)
    case["sum"] = dict(
        in_t90=met["PaCO2"][0]["rest"]["t90"], in_end=float(curve(proto.offsets[0])), t50=cbf["rest"]["t50"], t90=cbf["rest"]["t90"],
        by_hand=t90_by_hand(proto, m),
        rise=float(np.interp(proto.offsets[0] - 1.0, t, r["CBF"]) / rest["CBF"] - 1), cbv=met["CBV"][0]["rest"]["rise"],
        resid=met["CBF"][1]["residual"], icp_rest=float(r["ICP"][0]), icp_max=float(r["ICP"][i]),
        max_cycle=int(np.searchsorted(proto.onsets, t[i], side="right")), icp_min=low, t_min=t_low - proto.offsets[-1],
        under=float(r["ICP"][0]) - low, icp_end=float(r["ICP"][-1]))
    rep.check(f"PR1 {name}: input at the switches, |P - closed form|", max(abs(curve(a) - p) for a, p in switch_values(proto)), 0, 1e-9,
              "mmHg")
    rep.check(f"PR7 {name}: recovery of CBF", float(r["CBF"][-1] / rest["CBF"] - 1), -0.02, 0.02, "rel")
    rep.check(f"PR7 {name}: recovery of CBV", float(r["Vblood"][-1] / rest["CBV"] - 1), -0.02, 0.02, "rel")
    s = case["sum"]
    if name == "placeholder":                 # PR0: the default has not changed (recorded values of --etco2)
        rep.check("PR0 placeholder = EtCO2Protocol(): fields that differ",
                  float(sum(a != b for p in (proto, EtCO2Protocol()) for a, b in zip(astuple(p), DEFAULT_FIELDS))), 0, 0, "")
        rep.check("PR0 placeholder: CBF t90, as recorded", s["t90"], 88.462, 88.464, "s")
        rep.check("PR0 placeholder: lowest ICP, as recorded", low, 8.795, 8.805, "mmHg")
    if name in BOUNDS:
        b = BOUNDS[name]
        rep.check(f"PR1 {name}: input at the end of inhalation 1", s["in_end"], b["end"] - 1e-3, b["end"] + 1e-3, "mmHg")
        rep.check(f"PR3 {name}: CBF t90 in cycle 1", s["t90"], *b["t90"], "s")
        rep.check(f"PR4 {name}: CBF rise at the end of inhalation 1", s["rise"], *b["rise"], "rel")
        rep.check(f"PR5 {name}: highest ICP", s["icp_max"], *b["icp"], "mmHg")
        rep.check(f"PR6 {name}: ICP undershoot", s["under"], *b["under"], "mmHg")
    return case


def print_comparison(cases):
    """One column per preset (spec 7.37)."""
    print("\n=== Presets side by side ===" if len(cases) > 1 else "\n=== Summary ===")
    print("Times in s after the start of inhalation 1 (switch of the gas). Undershoot = ICP at rest minus the lowest ICP after the last "
          "inhalation.")
    rows = (
        ("INPUT  resting etCO2 [mmHg]", lambda c: f"{c['proto'].P0:.2f}"),
        ("  plateau [mmHg]", lambda c: f"{c['proto'].P0 + c['proto'].dP:.2f}"),
        ("  time constant, rise / fall [s]", lambda c: f"{c['proto'].tau_on:.1f} / {c['proto'].tau_off:.1f}"),
        ("  inhalations x (CO2 + air) [s]",
         lambda c: f"{c['proto'].n_cycles} x ({c['proto'].t_inhale:g} + {c['proto'].t_air:g})"),
        ("  etCO2 at the end of inhalation 1", lambda c: f"{c['sum']['in_end']:.2f}"),
        ("  t90 of the input [s]", lambda c: f"{c['sum']['in_t90']:.1f}"),
        ("CBF    t50 [s]", lambda c: f"{c['sum']['t50']:.1f}"),
        ("  t90 [s]", lambda c: f"{c['sum']['t90']:.1f}"),
        ("  t90 by hand, from three time constants [s]", lambda c: f"{c['sum']['by_hand']:.1f}"),
        ("  rise at the end of inhalation 1 [%]", lambda c: f"{100 * c['sum']['rise']:+.1f}"),
        ("  left at the start of inhalation 2 [% of rise]", lambda c: f"{100 * c['sum']['resid']:.1f}"),
        ("CBV    rise in cycle 1 [mL]", lambda c: f"{c['sum']['cbv']:+.2f}"),
        ("ICP    at rest [mmHg]", lambda c: f"{c['sum']['icp_rest']:.2f}"),
        ("  highest [mmHg] (in cycle)", lambda c: f"{c['sum']['icp_max']:.2f} ({c['sum']['max_cycle']})"),
        ("  lowest after the last inhalation [mmHg]", lambda c: f"{c['sum']['icp_min']:.2f}"),
        ("  time of the lowest, after its end [s]", lambda c: f"{c['sum']['t_min']:.1f}"),
        ("  undershoot [mmHg]", lambda c: f"{c['sum']['under']:.2f}"),
        ("  at the end of the run [mmHg]", lambda c: f"{c['sum']['icp_end']:.2f}"),
    )
    print(f"{'':<48}" + "".join(f"{k:>22}" for k in cases))
    for name, f in rows:
        print(f"{name:<48}" + "".join(f"{f(c):>22}" for c in cases.values()))


def step_preset(which):
    """python run.py new --etco2-preset NAME | all (spec 7.37): checks PR0-PR7."""
    protos = dict(ETCO2_PRESETS)
    if which == "all":
        protos = {"placeholder": protos["placeholder"], PLACEHOLDER_A: replace(EtCO2Protocol(), **PROTOCOL_A),
                  "smid_median": protos["smid_median"], "smid_lmem": protos["smid_lmem"]}
    else:
        protos = {which: protos[which]}
    print("=== 5 % CO2 with measured population values (spec 7.37). Opt-in: the default input stays the placeholder ===")
    print(f"placeholder: values from no source. smid_median, smid_lmem: {SOURCE}; medians or a linear\nmixed-effects model of "
          f"exponential fits. Schedule 'protocol A': 2 min of air, then 5 x (3 min CO2 + 3 min air). The curve is the\nfirst-order lag of "
          f"spec 7.17. Not included: drift of the resting level, spread between people, the delay after each switch of the gas.")
    rep = Report()
    cases = {name: preset_case(rep, name, proto) for name, proto in protos.items()}
    n_fail = rep.show()
    print_comparison(cases)
    if which != "all":
        case = cases[which]
        print_etco2_table(f"Preset {which}", case, NewModel())
        print_volume_table(f"Volume balance, preset {which}", case)
        path = os.path.join(out_dir("new"), f"new_model_etco2_{which}.png")
        tk, met = case["onsets"][0], case["met"]
        plot_etco2([(which, case["r"]["t"], _etco2_panels(case), dict(color="tab:blue", lw=1.3))],
                   list(zip(case["proto"].onsets, case["proto"].offsets)),
                   {i: (tk + met[k][0]["rest"]["t50"], tk + met[k][0]["rest"]["t90"]) for i, k in enumerate(ETCO2_RISING)}, path,
                   f"New model: 5 % CO2, preset {which}. Inhalations shaded; t50, t90 of cycle 1 marked. Pa = 100 mmHg.\n"
                   + ("" if which == "placeholder" else "Input values measured by J. Smid, CVUT, unpublished. ")
                   + "Bottom panel: volume changes from rest.", volumes=[(which, case["r"]["t"], _etco2_volumes(case), "-")])
        print(f"Figure saved: {path}")
        return n_fail
    shown = {k: cases[k] for k in STYLES}                                 # one schedule only: comparable by eye
    proto = shown["smid_median"]["proto"]
    path = os.path.join(out_dir("new"), "new_model_etco2_presets.png")
    plot_etco2([(NAMES[k], c["r"]["t"], _etco2_panels(c), STYLES[k]) for k, c in shown.items()],
               list(zip(proto.onsets, proto.offsets)), {}, path,
               "New model: 5 x 3 min of 5 % CO2 with 3 min of air between them (shaded: CO2). Measured population values\n"
               "(J. Smid, CVUT, unpublished) against the placeholder values on the same schedule. Pa = 100 mmHg.")
    print(f"\nFigure saved: {path}")
    path = os.path.join(out_dir("new"), "new_model_etco2_presets_cycle1.png")
    plot_etco2_onset([(f"{NAMES[k]}: CBF t90 {c['sum']['t90']:.0f} s", c["r"]["t"], _etco2_panels(c), STYLES[k],
                       {i: c["met"][s][0]["rest"]["t90"] for i, s in enumerate(ETCO2_RISING)}) for k, c in shown.items()],
                     proto.onsets[0], proto.offsets[0], proto.onsets[1], path,
                     "New model: the first inhalation of 5 % CO2, close-up. Dots: t90 of each curve; dotted line: 60 s after the start;\n"
                     "shaded: CO2. Measured values: J. Smid, CVUT, unpublished. Pa = 100 mmHg.", legend=dict(loc="upper right"))
    print(f"Figure saved: {path}")
    return n_fail


# ----------------------------------------------------------------------------------------------------------------------
# Recordings (spec 7.36)
# ----------------------------------------------------------------------------------------------------------------------
def recording_case(rep, d, label):
    """The model driven by a CapnoRecording d: resting PaCO2 = baseline of the recording, 120 s of rest before the first sample, the run
    ends with the last sample. Reference of the metric = the resting state (first output sample); window = the shortest inhalation."""
    f = d.function(pad=ETCO2_PAD)
    r = run_etco2(NewModel(PaCO2_n=d.baseline), f, float(d.to_model_time(d.t[-1], pad=ETCO2_PAD)))
    common_checks(rep, label, r)
    onsets = d.to_model_time(d.onsets, pad=ETCO2_PAD)
    window = min(b - a for a, b in zip(d.onsets, d.offsets))
    sig = etco2_signals(r, f)
    met = {k: etco2_metrics(r["t"], v, onsets, window, y_rest=float(v[0])) for k, v in sig.items()}
    return dict(r=r, sig=sig, met=met, onsets=onsets, window=window, t=r["t"] - float(d.to_model_time(0.0, pad=ETCO2_PAD)))


def print_recording(d, case):
    """One row per inhalation, then the highest and the lowest ICP. All times on the clock of the recording (0 = start of the baseline)."""
    met, r, t, marked = case["met"], case["r"], case["t"], d.marked_cycles()
    print(f"\n=== The model driven by this recording ===\nRises from the resting state (etCO2 = {d.baseline:.2f} mmHg), largest value in "
          f"the first {case['window']:g} s of the inhalation; t50, t90 in s after the switch of the gas.")
    print(f"{'inhalation':<12}{'start':>7}{'length':>8}{'etCO2':>9}{'CBF':>9}{'t50':>7}{'t90':>7}{'CBV':>9}{'highest ICP':>13}")
    print(f"{'':<12}{'[s]':>7}{'[s]':>8}{'[mmHg]':>9}{'[%]':>9}{'[s]':>7}{'[s]':>7}{'[mL]':>9}{'[mmHg]':>13}")
    for k, (on, off) in enumerate(zip(d.onsets, d.offsets)):
        c = met["CBF"][k]
        print(f"{k + 1:<12}{on:>7.0f}{off - on:>8.0f}{met['PaCO2'][k]['rest']['rise']:>+9.2f}{100 * c['rest']['rise'] / c['y_rest']:>+9.1f}"
              f"{_f(c['rest']['t50'])}{_f(c['rest']['t90'])}{met['CBV'][k]['rest']['rise']:>+9.2f}{met['ICP'][k]['peak']:>13.2f}"
              + ("   long gap: do not use t50, t90" if k + 1 in marked else ""))
    before = float(np.interp(d.onsets[0] - 1.0, t, r["CBF"]) / r["CBF"][0] - 1)
    i, after = int(np.argmax(r["ICP"])), np.flatnonzero(t >= d.offsets[-1])
    j = after[np.argmin(r["ICP"][after])]
    print(f"CBF 1 s before the first inhalation: {100 * before:+.1f} % of rest.")
    print(f"ICP: at rest {r['ICP'][0]:.2f} mmHg; highest {r['ICP'][i]:.2f} at {t[i]:.0f} s; lowest after the last inhalation "
          f"{r['ICP'][j]:.2f}, {t[j] - d.offsets[-1]:.0f} s after its end (recorded: {t[-1] - d.offsets[-1]:.0f} s).")


def step_capno(path, events=None):
    """python run.py new --etco2-capno PATH (spec 7.36): one recording through the model."""
    raw = path.lower().endswith(".xlsx")
    try:
        d = read_capno_xlsx(path, events) if raw else read_capno_phases(path)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
        raise SystemExit(f"run.py new --etco2-capno: {e}")
    label = "_".join(os.path.abspath(path).split(os.sep)[-3:-1]) + "_raw" if raw else os.path.basename(path) + "_phases"
    print("=== Recording of the capnometer (spec 7.36). Opt-in: not part of the default run, not part of --all ===")
    print(f"{path}\n{'raw export with list of events' if raw else 'phase files joined end to end'}; {len(d.t)} valid samples every {d.dt:g} s "
          f"up to {d.t[-1]:g} s, {d.dropped} missing (0, empty or outside {CAPNO_RANGE[0]:g}-{CAPNO_RANGE[1]:g} mmHg)")
    print(f"resting level (mean of the baseline) {d.baseline:.2f} mmHg, SD {d.baseline_sd:.2f}; inhalations of CO2 at "
          f"{', '.join(f'{x:g}' for x in d.onsets)} s")
    print(f"gaps longer than {CAPNO_MAX_GAP:g} s: " + (", ".join(f"{length:g} s from {t:g} s" for t, length in d.gaps) or "none")
          + "; marked inhalations: " + (", ".join(map(str, d.marked_cycles())) or "none"))
    rep = Report()
    case = recording_case(rep, d, "recording")
    n_fail = rep.show()
    print_recording(d, case)
    out = os.path.join(out_dir(os.path.join("new", "measured")), f"new_model_etco2_{label}.png")
    marks = {} if 1 in d.marked_cycles() else {
        i: (d.onsets[0] + case["met"][k][0]["rest"]["t50"], d.onsets[0] + case["met"][k][0]["rest"]["t90"])
        for i, k in enumerate(ETCO2_RISING)}
    plot_etco2([(f"recording {label}", case["t"], _etco2_panels(case), dict(color="tab:blue", lw=1.1))], list(zip(d.onsets, d.offsets)),
               marks, out, f"New model driven by the recording {label}. Shaded: inhalation of CO2"
               + ("; t50, t90 of the first one marked.\n" if marks else ".\n") +
               f"Changes from the resting state (etCO2 {d.baseline:.1f} mmHg). Pa = 100 mmHg. Bottom panel: volume changes from rest.",
               xlabel="time from the start of the baseline [s]", volumes=[(label, case["t"], _etco2_volumes(case), "-")])
    print(f"Figure saved (not tracked by git): {out}")
    return n_fail


# ---- synthetic recording and the checks RD1-RD10 --------------------------------------------------------------------------
SYN = replace(ETCO2_PRESETS["smid_median"], t_rest=240.0, n_cycles=3, t_after=180.0)      # 120 s of baseline, breath-hold, pause
SYN_DAY = datetime(2026, 1, 1, 12, 0, 0)          # clock time of t = 0
SYN_BEFORE = 60.0                                 # recorded before the start of the protocol [s]
STEP = 0.73                                       # display step of the device: 0.1 % CO2 [mmHg]


def synthetic(faults=False, steps=False, noisy_rest=False):
    """A made-up recording on the schedule SYN: dict with t, p (nan = empty cell), pulse, events [(name, t)], and what a correct reader
    must return: keep (valid samples from the start on), gaps, marked. faults: the planted faults of spec 7.36."""
    t = np.arange(-SYN_BEFORE, SYN.t_end + 1.0, 4.0)
    p = etco2_curve(SYN)(t)
    if noisy_rest:                              # mean, median and the mean of the first minute are all different
        rest = (t >= 0) & (t < 120)
        k = np.arange(rest.sum())
        p[rest] += STEP * (k ** 2 % 5 + (k >= 20))
    p = np.round(np.round(p / STEP) * STEP if steps else p, 2)
    pulse = 60.0 + np.arange(len(t)) % 7
    (on1, on2, on3), (off1, _, off3) = SYN.onsets, SYN.offsets
    for x in (0.0, *SYN.onsets, *SYN.offsets, on2 + 60.0):                 # the last one: the sensor slips, no event
        pulse[(t >= x) & (t < x + 12)] = 0
    bad = np.zeros(len(t), bool)
    if faults:
        for x, n, v in ((on1 + 108, 1, 0.0), (off1 + 100, 6, 0.0), (on2 + 16, 14, 0.0), (on3 - 20, 1, 75.0), (on3 + 100, 1, 12.0),
                        (off3 + 100, 1, np.nan)):
            i = int(np.flatnonzero(t == x)[0])
            p[i:i + n], bad[i:i + n] = v, True
        t, p = np.r_[t, SYN.t_end + 5000.0, SYN.t_end + 5004.0], np.r_[p, 40.0, 40.0]       # the device is switched on again
        pulse, bad = np.r_[pulse, 61.0, 62.0], np.r_[bad, False, False]
    events = [("start", 0.0), ("CO2", on3), ("air", off3)]                 # not in order of time, as in the real lists
    events += [e for on, off in zip(SYN.onsets[:2], SYN.offsets[:2]) for e in (("CO2", on), ("air", off))]
    events += [("zadrz", 120.0), ("konec zadrze", 150.0)]
    return dict(t=t, p=p, pulse=pulse, events=events, keep=(t >= 0) & (t <= SYN.t_end) & ~bad, n_bad=int(bad.sum()),
                gaps=((on2 + 12.0, 60.0),) if faults else (), marked=[2] if faults else [])


def write_xlsx(path, s, header="EtCO2(mmHg)", typed=False):
    """The synthetic recording s as an .xlsx export. typed: numbers marked t="n" and empty rows at the end, the second way in which the
    real files are written."""
    names = ["ID", "Time", header, "Respiratory Rate(bmp)", "SpO2(%)", "Pulse(bmp)", "UNNAMED"]
    day = (SYN_DAY - datetime(1899, 12, 30)).total_seconds() / 86400.0
    kind = ' t="n"' if typed else ""
    rows = ["".join(f'<c r="{c}1" t="s"><v>{i}</v></c>' for i, c in enumerate("ABCDEF"))]
    for k, (t, p, pulse) in enumerate(zip(s["t"], s["p"], s["pulse"]), start=2):
        value = "" if np.isnan(p) else f"<v>{p:.2f}</v>"
        rows.append(f'<c r="A{k}" t="s"><v>6</v></c><c r="B{k}"{kind}><v>{day + t / 86400.0:.12f}</v></c><c r="C{k}"{kind}>{value}</c>'
                    f'<c r="D{k}"{kind}><v>12</v></c><c r="E{k}"{kind}><v>98</v></c><c r="F{k}"{kind}><v>{pulse:g}</v></c>')
    rows += [""] * (3 if typed else 0)
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/sharedStrings.xml", f"<sst {ns}>" + "".join(f"<si><t>{n}</t></si>" for n in names) + "</sst>")
        z.writestr("xl/worksheets/sheet1.xml", f"<worksheet {ns}><sheetData>"
                   + "".join(f'<row r="{k}">{r}</row>' for k, r in enumerate(rows, start=1)) + "</sheetData></worksheet>")


def write_events(path, events, shift=0.0):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Event", "Time"])
        w.writerows([name, (SYN_DAY + timedelta(seconds=t + shift)).strftime(CAPNO_TIME)] for name, t in events)


def write_phases(prefix, s, header="time,etco2_mmhg,respiration_rate"):
    """The same recording cut into phase files; the pause between baseline and the first inhalation is left out."""
    cuts = [("baseline", 0.0, 120.0)]
    ends = [*SYN.onsets[1:], SYN.t_end + 4.0]
    for k, (on, off, end) in enumerate(zip(SYN.onsets, SYN.offsets, ends)):
        cuts += [(f"co2-{k}", on, off), (f"air-{k}", off, end)]
    for name, a, b in cuts:
        w = (s["t"] >= a) & (s["t"] < b)
        with open(f"{prefix}_{name}.csv", "w") as fh:
            fh.write(header + "\n" + "".join(f"{t - a:.1f},{'' if np.isnan(p) else f'{p:.2f}'},12\n" for t, p in zip(s["t"][w], s["p"][w])))


def refused(read, *args):
    """1.0 if the reader stops with a ValueError, else 0.0."""
    try:
        read(*args)
    except ValueError:
        return 1.0
    return 0.0


def check_read(rep, tag, d, s, shift=0.0):
    """RD1-RD4 (raw export) and RD7 (phase files, shift = length of the pause that was cut out) against what was written."""
    t, p, k = s["t"][s["keep"]], s["p"][s["keep"]], "RD7" if shift else "RD1"
    if shift:                                                              # the pause is not in the phase files
        w = (t < 120.0) | (t >= SYN.onsets[0])
        t, p = np.where(t[w] < 120.0, t[w], t[w] - shift), p[w]
    rep.check(f"{k} {tag}: samples read - written", float(len(d.t) - len(t)), 0, 0, "")
    if len(d.t) != len(t):
        return
    rep.check(f"{k} {tag}: times, largest difference", float(np.max(np.abs(d.t - t))), 0, 1e-3, "s")
    rep.check(f"{k} {tag}: values, largest difference", float(np.max(np.abs(d.p - p))), 0, 1e-9, "mmHg")
    switches = np.abs(np.r_[d.onsets, d.offsets] - (np.r_[SYN.onsets, SYN.offsets] - shift))
    rep.check(f"{'RD7' if shift else 'RD4'} {tag}: switch times, largest difference", float(np.max(switches)), 0, 1e-3, "s")
    if not shift:
        rep.check(f"RD2 {tag}: missing samples found - planted", float(d.dropped - s["n_bad"]), 0, 0, "")
        rep.check(f"RD2 {tag}: smallest value kept", float(d.p.min()), *CAPNO_RANGE, "mmHg")
        rep.check(f"RD2 {tag}: largest value kept", float(d.p.max()), *CAPNO_RANGE, "mmHg")
    ok = np.allclose(np.ravel(d.gaps), np.ravel(s["gaps"]) - np.array([shift, 0.0]), atol=1e-3) if len(d.gaps) == len(s["gaps"]) else False
    rep.check(f"RD3 {tag}: long gaps and marked cycles as planted", float(ok and d.marked_cycles() == s["marked"]), 1, 1, "")


def test_capno_reader(rep):
    """RD1-RD8 (spec 7.36) on synthetic files in a temporary folder. Returns the clean recording and the one with every fault."""
    with tempfile.TemporaryDirectory() as folder:
        def at(name):
            return os.path.join(folder, name)
        s = synthetic(faults=True, steps=True)
        write_events(at("capno-events.csv"), s["events"])
        for tag, typed in (("export", False), ("export, 2nd style", True)):
            write_xlsx(at("a.xlsx"), s, typed=typed)
            faulty = read_capno_xlsx(at("a.xlsx"))
            check_read(rep, tag, faulty, s)
        rep.check("RD3 export: last sample used - end of the protocol", faulty.t[-1] - SYN.t_end, 0, 0, "s")
        write_phases(at("sub"), s)
        check_read(rep, "phase files", read_capno_phases(at("sub")), s, shift=SYN.onsets[0] - 120.0)

        write_events(at("late.csv"), s["events"], shift=12.0)
        rep.check("RD5 events 12 s off: refused", refused(read_capno_xlsx, at("a.xlsx"), at("late.csv")), 1, 1, "")
        write_events(at("near.csv"), s["events"], shift=4.0)
        rep.check("RD5 events 4 s off: refused", refused(read_capno_xlsx, at("a.xlsx"), at("near.csv")), 0, 0, "")
        no_mark = dict(s, pulse=np.where(np.abs(s["t"] - SYN.offsets[1] - 4.0) <= 4.0, 60.0, s["pulse"]))
        write_xlsx(at("b.xlsx"), no_mark)
        rep.check("RD5 a switch without zero pulse: refused", refused(read_capno_xlsx, at("b.xlsx")), 1, 1, "")
        for name, header in (("export in %", "EtCO2(%)"), ("no CO2 column", "Temperature")):
            write_xlsx(at("c.xlsx"), s, header=header)
            rep.check(f"RD6 {name}: refused", refused(read_capno_xlsx, at("c.xlsx")), 1, 1, "")
        write_phases(at("bad"), s, header="time,etco2_pct,respiration_rate")
        rep.check("RD6 phase file with another header: refused", refused(read_capno_phases, at("bad")), 1, 1, "")

        noisy = synthetic(noisy_rest=True)
        write_xlsx(at("d.xlsx"), noisy)
        rest = noisy["p"][(noisy["t"] >= 0) & (noisy["t"] < 120.0)]
        rep.check("RD8 resting level - mean of the baseline", abs(read_capno_xlsx(at("d.xlsx")).baseline - rest.mean()), 0, 1e-9, "mmHg")
        write_xlsx(at("e.xlsx"), synthetic())
        return read_capno_xlsx(at("e.xlsx")), faulty


def step_synthetic():
    """python run.py new --etco2-capno synthetic (spec 7.36): checks RD1-RD10, no data needed."""
    print("=== Checks of the capnometer reader on SYNTHETIC files (spec 7.36). Opt-in ===")
    print(f"Made-up recording: preset smid_median, {SYN.n_cycles} inhalations, one sample every 4 s; faults planted on purpose (24 missing "
          f"samples, a {60:g}-s gap in\ninhalation 2, a break of 5000 s at the end, extra marks). Rules: gap up to {CAPNO_MAX_GAP:g} s "
          f"bridged, longer: marked, over {CAPNO_END_GAP:g} s: end of the recording.")
    rep = Report()
    clean, faulty = test_capno_reader(rep)
    exact = etco2_case(rep, NewModel(PaCO2_n=SYN.P0), "exact curve", SYN, etco2_curve(SYN))
    n_pad = int(round(ETCO2_PAD / ETCO2_DT))

    def difference(case):
        """Largest difference of CBF [fraction of rest] and of ICP [mmHg] from the run with the exact curve."""
        a, b = case["r"], exact["r"]
        return (float(np.max(np.abs(a["CBF"][n_pad:] / a["CBF"][0] - b["CBF"] / b["CBF"][0]))),
                float(np.max(np.abs(a["ICP"][n_pad:] - b["ICP"]))))
    # RD9b: faults and display steps alone, so the model starts from the TRUE resting level; RD9c: the resting level read from the file
    for tag, d, tol, tol_t, cycles in (("RD9a clean", clean, 0.005, 1.0, (0,)),
                                       ("RD9b faults", replace(faulty, baseline=SYN.P0), 0.02, 5.0, (0, 2))):
        case = recording_case(rep, d, tag.replace("RD9a", "RD10").replace("RD9b", "RD10"))
        cbf, icp = difference(case)
        rep.check(f"{tag}: CBF against the exact curve", cbf, 0, tol, "of rest")
        for k in cycles:
            t90 = [c["met"]["CBF"][k]["rest"]["t90"] for c in (case, exact)]
            rep.check(f"{tag}: CBF t90, inhalation {k + 1}, difference", t90[0] - t90[1], -tol_t, tol_t, "s")
        if tag == "RD9b faults":
            rep.check(f"{tag}: ICP against the exact curve", icp, 0, 0.25, "mmHg")
    rep.check("RD9c resting level read - true, display steps", abs(faulty.baseline - SYN.P0), 0, STEP / 2, "mmHg")
    cbf, _ = difference(recording_case(rep, faulty, "RD10 resting level read"))
    rep.info("RD9b with the resting level read: CBF", cbf, 0, 0.02, "of rest")
    n_fail = rep.show()
    print("The last row is not a fault of the reader: this made-up person has a perfectly constant resting value, so every sample is rounded "
          "the same way\nand the mean of the baseline is wrong by up to half a display step (RD9c). A resting value that varies averages it "
          "out (spec 7.36).")
    return n_fail


def main_etco2_data(argv, parts=None):
    """--etco2-preset, --etco2-capno: stand-alone (spec 7.36, 7.37). Combined with any other flag of `new` they stop with an error."""
    argv = list(argv)
    other = [a for a in argv if a.startswith("--") and a not in FLAGS] + [f"--{q.replace('_', '-')}" for q in (parts or [])]
    if other or ("--etco2-preset" in argv) == ("--etco2-capno" in argv):
        raise SystemExit("run.py new: --etco2-preset NAME and --etco2-capno PATH run on their own (spec 7.36, 7.37); give one of them"
                         + (f". Also given: {' '.join(other)}" if other else ""))
    events = argv[argv.index("--etco2-events") + 1] if "--etco2-events" in argv else None
    if "--etco2-preset" in argv:
        if events:
            raise SystemExit("run.py new: --etco2-events only goes with --etco2-capno")
        return step_preset(argv[argv.index("--etco2-preset") + 1])
    path = argv[argv.index("--etco2-capno") + 1]
    if events and not path.lower().endswith(".xlsx"):
        raise SystemExit("run.py new: --etco2-events only goes with a raw export (.xlsx)")
    return step_synthetic() if path == "synthetic" else step_capno(path, events)
