"""Interactive window for the new model (spec 7.31, user guide: docs/ui_guide.md).

    python run.py ui                  # the window: set the parameters, Run, keep as reference, change one thing, Run again
    python run.py ui --selftest       # checks U0-U6 without a display (cbfcsf/checks/ui.py)
    python run.py ui --screenshot     # writes docs/ui_screenshot.png without a display

Two parts. run_case(Settings(...)) computes one run and knows nothing about the window. Window draws the controls and the
panels and only calls run_case().

Every run starts from the same calibrated resting state. A control either disturbs this one person (arterial pressure, CO2,
infusion, sinus pressure, occlusion) or changes how strongly the person reacts (the two gains, the kind of CSF production). No
control creates a person with another resting state. The equations are those of NewModel; nothing is changed here.
"""
import os
import textwrap
import time
from dataclasses import asdict, dataclass

import numpy as np

from cbfcsf.checks.limits import T_ON, classify, integrate, make_inputs
from cbfcsf.checks.new import co2_input, lit_input, marks, occlusion_input, production
from cbfcsf.common.signals import EtCO2Protocol, etco2_curve
from cbfcsf.models.new_model import Inputs, NewModel
from cbfcsf.paths import ROOT, out_dir

MAX_STEP = 5.0                        # solver step limit [s], as in the scenario checks
DT, DT_LONG, T_LONG = 1.0, 5.0, 3600.0     # output spacing [s]; DT_LONG for runs longer than T_LONG
NFEV_UI, WALL_UI = (12_000, 2.5), 60.0     # budget of one run: right-hand-side evaluations (fixed part, part per simulated
#                                       second), wall-clock seconds. Normal runs need 3 000-20 500, less than 60 % of it


# ---- one run, without the window ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Scenario:
    label: str
    minutes: float          # default duration of the intervention [min]
    recovery: float         # time shown after it [s]
    uses: tuple             # the controls that only some scenarios use


SCENARIOS = {
    "rest": Scenario("Rest (only MAP, sinus pressure)", 30.0, 0.0, ("duration",)),
    "co2": Scenario("CO2 step", 10.0, 1200.0, ("PaCO2", "duration", "co2")),
    "etco2": Scenario("3 x CO2, end-tidal shape", 3.0, 1200.0, ("PaCO2", "co2")),     # 3 x 3 min, fixed (EtCO2Protocol)
    "lit": Scenario("Lumbar infusion test", 10.0, 2400.0, ("infusion", "duration")),
    "mca": Scenario("Left MCA occlusion", 30.0, 1200.0, ("duration",)),
}
SOMETIMES = ("PaCO2", "infusion", "duration", "co2")      # the controls named in Scenario.uses; the others always act
PRODUCTION = {"ursino": "filtration-driven", "constant": "constant"}     # option value of NewModel: label


@dataclass(frozen=True)
class Settings:
    """The controls of the window; the defaults are the normal values."""
    scenario: str = "co2"           # key of SCENARIOS
    MAP: float = 100.0              # mean arterial pressure P_a from 2 min to the end of the run [mmHg]
    PaCO2: float = 47.5             # arterial CO2 pressure during the CO2 scenarios [mmHg]
    infusion: float = 1.5           # infusion rate of the lumbar infusion test [mL/min]
    Pvs: float = 6.0                # dural sinus pressure from 2 min to the end of the run [mmHg]
    duration: float = None          # length of the intervention [min]; None = default of the scenario
    aut: float = 1.0                # autoregulation gain, multiple of G_aut (0 = blocked)
    co2: float = 1.0                # CO2 gain, multiple of G_CO2
    production: str = "ursino"      # CSF production: key of PRODUCTION

    @property
    def minutes(self):
        sc = SCENARIOS[self.scenario]
        return sc.minutes if self.duration is None or "duration" not in sc.uses else float(self.duration)


NORMAL = Settings()


def build(s):
    """Model and inputs of one run: (m, inp, t_off, t_end, spans). t_off: end of the intervention [s] (at rest: past the end
    of the run); spans: the intervention, for the shading [s]."""
    base = NewModel()
    m = NewModel(G_aut=base.G_aut * s.aut, G_CO2=base.G_CO2 * s.co2, csf_production=s.production)
    # arterial and sinus pressure: the step of the sweeps, held to the end of the run
    pressures = dict(Pa=make_inputs("Pa", s.MAP).Pa, Pvs=make_inputs("Pvs", s.Pvs).Pvs)
    t_off = T_ON + 60.0 * s.minutes
    t_end = t_off + SCENARIOS[s.scenario].recovery
    spans = [(T_ON, t_off)]
    if s.scenario == "rest":
        return m, Inputs(**pressures), t_end + 1.0, t_end, []
    if s.scenario == "co2":
        inp = Inputs(PaCO2=co2_input(s.PaCO2, T_ON, t_off, t_end), **pressures)
    elif s.scenario == "etco2":
        proto = EtCO2Protocol(dP=s.PaCO2 - EtCO2Protocol().P0)
        inp = Inputs(PaCO2=etco2_curve(proto), **pressures)
        t_off, t_end, spans = proto.offsets[-1], proto.t_end, list(zip(proto.onsets, proto.offsets))
    elif s.scenario == "lit":
        inp = Inputs(infusion=lit_input(s.infusion / 60.0, T_ON, t_off, t_end), **pressures)
    else:
        inp = Inputs(occlusion=occlusion_input(T_ON, t_off, t_end), **pressures)
    return m, inp, t_off, t_end, spans


def scenario_input(s, inp, t):
    """The curves of the input panel: (quantity, y label, [(legend, y), ...])."""
    if s.scenario == "rest":
        return "pressures", "pressure [mmHg]", [("arterial $P_a$", np.array([inp.Pa(x) for x in t])),
                                                ("sinus $P_{vs}$", np.array([inp.Pvs(x) for x in t]))]
    if s.scenario in ("co2", "etco2"):
        return "arterial CO$_2$ pressure", "$P_{aCO_2}$ [mmHg]", [("", np.array([inp.PaCO2(x) for x in t]))]
    if s.scenario == "lit":
        return "lumbar infusion rate", "$I_5$ [mL/min]", [("", 60.0 * np.array([inp.infusion(x)[4] for x in t]))]
    return "resistance of the left MCA", "$R_{MCA,L}$ [x rest]", [("", np.array([inp.occlusion(x)[0] for x in t]))]


KEY = (    # key numbers: (name, label, unit, decimals)
    ("ICP_rest", "ICP before the change", "mmHg", 2),
    ("ICP_max", "ICP highest", "mmHg", 2),
    ("ICP_min", "ICP lowest", "mmHg", 2),
    ("ICP_change", "ICP at the end of the change", "mmHg", 2),
    ("ICP_end", "ICP at the end of the run", "mmHg", 2),
    ("CBF", "CBF change *", "%", 1),
    ("MCA", "flow, left MCA territory *", "% of rest", 1),
    ("vMCA", "velocity change, left MCA *", "%", 1),
    ("CBV", "stressed CBV change *", "mL", 2),
    ("prod", "CSF production *", "mL/min", 3),
    ("prod_pct", "CSF production *", "% of rest", 1),
    ("resorption", "CSF resorption *", "mL/min", 3),
)


def run_case(s=NORMAL):
    """One run of the new model for the Settings s, from rest. Returns a dict: t [s], ICP [mmHg], CBF [%], vMCA [%] and CBV [mL] as
    changes from rest, production and resorption [mL/min], key (numbers of KEY), events (validity classes of spec 7.23),
    message (None, or why the run stopped early), and the raw model output r."""
    t0 = time.time()
    m, inp, t_off, t_end, spans = build(s)
    dt = DT if t_end <= T_LONG else DT_LONG
    t, Y, msg, t_reached, nfev = integrate(m, inp, np.arange(0.0, t_end + 0.5 * dt, dt), MAX_STEP,
                                           int(NFEV_UI[0] + NFEV_UI[1] * t_end), WALL_UI)
    if len(t) == 0 or t[-1] < T_ON or not np.all(np.isfinite(Y)):
        raise RuntimeError(f"no usable result: {msg or 'NaN or inf in a state'} (at {t_reached / 60:.1f} min)")
    r = m.observe(t, Y, inp)
    occluded = dict(symmetric=False, occluded=0) if s.scenario == "mca" else {}
    res = dict(events=[] if msg is None else [(1, msg, t_reached - T_ON)])
    classify(m, inp, r, res, **occluded)
    i0, i1, i2 = (min(int(i), len(t) - 1) for i in marks(t, T_ON, t_off))
    pct = lambda x: 100.0 * (x / x[i0] - 1.0)
    out = dict(settings=s, t=t, ICP=r["ICP"], CBF=pct(r["CBF"]), vMCA=pct(r["v_MCA"][:, 0]), CBV=r["Vblood"] - r["Vblood"][i0],
               production=60.0 * production(r, m), resorption=60.0 * r["F_out"], input=scenario_input(s, inp, t), spans=spans,
               marks=(i0, i1, i2), events=sorted((e for e in res["events"] if e[0] in (1, 2)), key=lambda e: e[2]),
               message=msg, nfev=nfev, r=r, m=m, inp=inp)
    out["key"] = dict(ICP_rest=r["ICP"][i0], ICP_max=np.max(r["ICP"]), ICP_min=np.min(r["ICP"]), ICP_change=r["ICP"][i1],
                      ICP_end=r["ICP"][i2], CBF=out["CBF"][i1], MCA=100.0 * r["q_k"][i1, 0] / r["q_k"][i0, 0], vMCA=out["vMCA"][i1],
                      CBV=out["CBV"][i1], prod=out["production"][i1],
                      prod_pct=100.0 * out["production"][i1] / out["production"][i0], resorption=out["resorption"][i1])
    out["key"] = {k: float(v) for k, v in out["key"].items()}
    out["wall"] = time.time() - t0
    return out


def conditions(s):
    """The controls that differ from normal and act in this scenario, except its own settings, in words."""
    c = []
    if s.MAP != NORMAL.MAP:
        c.append(f"MAP {s.MAP:g} mmHg")
    if s.Pvs != NORMAL.Pvs:
        c.append(f"sinus pressure {s.Pvs:g} mmHg")
    if s.aut != NORMAL.aut:
        c.append("autoregulation blocked" if s.aut == 0 else f"autoregulation gain x {s.aut:g}")
    if s.co2 != NORMAL.co2 and "co2" in SCENARIOS[s.scenario].uses:
        c.append(f"CO2 gain x {s.co2:g}")
    if s.production != NORMAL.production:
        c.append(f"{PRODUCTION[s.production]} CSF production")
    return c


def describe(s):
    """One line that identifies a run: the scenario with its own settings, then everything that is not normal."""
    head = {"rest": f"rest, {s.minutes:g} min", "co2": f"CO2 step to {s.PaCO2:g} mmHg, {s.minutes:g} min",
            "etco2": f"3 x CO2 to {s.PaCO2:g} mmHg, 3 min each",
            "lit": f"lumbar infusion {s.infusion:g} mL/min, {s.minutes:g} min",
            "mca": f"left MCA occluded, {s.minutes:g} min"}[s.scenario]
    return "; ".join([head] + conditions(s))


def warning(res):
    """The first event that takes the run outside the validity range of the model (spec 7.23), in words; None if there is none."""
    if not res["events"]:
        return None
    cls, name, t = min(res["events"], key=lambda e: (e[0], e[2]))
    what = "THE MODEL BREAKS" if cls == 1 else "OUTSIDE THE VALID RANGE, an assumption is violated"
    more = f" (+{len(res['events']) - 1} more)" if len(res["events"]) > 1 else ""
    return f"{what} at {(t + T_ON) / 60:.1f} min: {name}{more}{'. Do not use this run.' if cls == 1 else ''}"


def write_csv(path, res):
    """The plotted series of one run; settings and key numbers in lines that start with #."""
    s, inp, t = res["settings"], res["inp"], res["t"]
    cols = {"time_s": t, "Pa_mmHg": [inp.Pa(x) for x in t], "PaCO2_mmHg": [inp.PaCO2(x) for x in t],
            "Pvs_mmHg": [inp.Pvs(x) for x in t], "infusion_mL_min": [60.0 * inp.infusion(x)[4] for x in t],
            "R_MCA_left_x_rest": [inp.occlusion(x)[0] for x in t], "ICP_mmHg": res["ICP"], "CBF_change_pct": res["CBF"],
            "vMCA_left_change_pct": res["vMCA"], "stressed_CBV_change_mL": res["CBV"],
            "CSF_production_mL_min": res["production"], "CSF_resorption_mL_min": res["resorption"]}
    with open(path, "w", newline="", encoding="utf-8") as fh:
        fh.write(f"# {describe(s)}\n# settings: {', '.join(f'{k}={v}' for k, v in dict(asdict(s), duration=s.minutes).items())}\n")
        fh.write(f"# valid: {warning(res) or 'no assumption of the model violated'}\n")
        for name, label, unit, d in KEY:
            fh.write(f"# {label.replace(' *', ', end of the change')}: {res['key'][name]:.{d}f} {unit}\n")
        fh.write(",".join(cols) + "\n")
        for row in zip(*cols.values()):
            fh.write(",".join(f"{v:.9g}" for v in row) + "\n")


# ---- the window --------------------------------------------------------------------------------------------------------
BLUE, ORANGE, GREY, INK, MUTED, OFF = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666", "#c4c4c4"
RED = "#b3261e"
SLIDERS = (    # field of Settings: (label, min, max, step, format)
    ("MAP", "MAP during the run, $P_a$", 40, 200, 1, "%.0f mmHg"),
    ("PaCO2", "arterial CO$_2$ pressure, $P_{aCO_2}$", 40, 70, 0.5, "%.1f mmHg"),
    ("infusion", "lumbar infusion rate, $I_5$", 0, 5, 0.05, "%.2f mL/min"),
    ("Pvs", "sinus pressure during the run, $P_{vs}$", 0, 20, 0.5, "%.1f mmHg"),
    ("duration", "duration of the change", 1, 120, 1, "%.0f min"),
    ("aut", "autoregulation gain (0 = blocked)", 0, 2, 0.05, "x %.2f"),
    ("co2", "CO$_2$ gain", 0, 2, 0.05, "x %.2f"),
)
PANELS = (     # series: (title, y label, smallest height of the y axis)
    ("CBF", "Cerebral blood flow, change from rest", "$\\Delta$CBF [%]", 10.0),
    ("vMCA", "Blood velocity in the left MCA, change", "$\\Delta v_{MCA,L}$ [%]", 10.0),
    ("CBV", "Stressed blood volume, change from rest", "$\\Delta$CBV [mL]", 1.0),
    ("ICP", "Intracranial pressure, $P_2$", "ICP [mmHg]", 2.0),
    ("production", "CSF production $q_f$ and resorption $F_{out}$", "CSF flow [mL/min]", 0.4),
)


SIZE = (13.4, 7.7)      # window size the text sizes are chosen for [inch]


class Window:
    """The controls and the six panels. Works on any matplotlib canvas, so it can be tested without a display."""

    def __init__(self, folder=None, show_time=True):
        import matplotlib.pyplot as plt
        from matplotlib.text import Text
        from matplotlib.widgets import Button, RadioButtons, Slider
        self.folder = folder                       # where Save writes; None = outputs/ui/, created at the first save
        self.show_time = show_time                 # False: no run time in the status line (reproducible figures)
        self.result = self.reference = None
        self.busy = False
        self.fig = fig = plt.figure(figsize=SIZE, num="New model: cerebral blood flow, blood volume and CSF")
        self.scenario, self.law = NORMAL.scenario, NORMAL.production

        def radio(rect, title, labels, active, callback):
            ax = fig.add_axes(rect)
            ax.set_title(title, fontsize=9, loc="left", color=INK, fontweight="bold", pad=3)
            for sp in ax.spines.values():
                sp.set_color("#d9d9d9")
            w = RadioButtons(ax, labels, active=active, radio_props={"s": 38, "facecolor": BLUE},
                             label_props={"fontsize": [9] * len(labels)})
            w.on_clicked(callback)
            return w

        self.radio_scenario = radio((0.012, 0.785, 0.232, 0.175), "Scenario", [sc.label for sc in SCENARIOS.values()],
                                    list(SCENARIOS).index(self.scenario), self.on_scenario)
        self.sliders = {}
        for k, (name, label, lo, hi, step, fmt) in enumerate(SLIDERS):
            ax = fig.add_axes((0.018, 0.722 - 0.054 * k, 0.168, 0.016))
            value = NORMAL.minutes if name == "duration" else getattr(NORMAL, name)
            w = Slider(ax, label, lo, hi, valinit=value, valstep=step, valfmt=fmt, color=BLUE,
                       initcolor="none" if name == "duration" else "#d62728")          # red mark = normal value
            w.label.set(position=(0.0, 1.25), ha="left", va="bottom", fontsize=9, color=INK)
            w.valtext.set(fontsize=9, color=INK)
            w.on_changed(self.on_slider)
            self.sliders[name] = w
        self.radio_law = radio((0.012, 0.262, 0.232, 0.075), "CSF production", list(PRODUCTION.values()),
                               list(PRODUCTION).index(self.law), self.on_law)
        self.buttons = {}
        for name, rect, callback in (("Run", (0.012, 0.175, 0.232, 0.052), self.on_run),
                                     ("Keep as reference", (0.012, 0.115, 0.113, 0.048), self.on_keep),
                                     ("Clear reference", (0.131, 0.115, 0.113, 0.048), self.on_clear),
                                     ("Save (PNG + CSV)", (0.012, 0.057, 0.232, 0.048), self.on_save)):
            b = Button(fig.add_axes(rect), name, color="#d6e6fa" if name == "Run" else "#efefef", hovercolor="#c3dbf8")
            b.label.set_fontsize(11 if name == "Run" else 9)
            b.on_clicked(callback)
            self.buttons[name] = b
        self.title_run = fig.text(0.295, 0.972, "", fontsize=10, color=INK, va="center", fontweight="bold")
        self.title_ref = fig.text(0.295, 0.945, "", fontsize=9, color=MUTED, va="center")
        controls = list(fig.axes)
        rects = [(0.295 + 0.243 * (k % 3), 0.655 - 0.315 * (k // 3), 0.195, 0.235) for k in range(6)]
        self.axes = [fig.add_axes(rc) for rc in rects]
        self.table = fig.text(0.295, 0.272, "", fontsize=8.0, family="monospace", color=INK, va="top", linespacing=1.2)
        self.note = fig.text(0.79, 0.272, "", fontsize=8.2, color=MUTED, va="top", linespacing=1.35)
        self.status = fig.text(0.012, 0.016, "", fontsize=9, color=INK, va="center")
        self.scale = 1.0
        fixed = [t for ax in controls for t in ax.findobj(Text)] + list(fig.texts)
        self.fixed_text = [(t, t.get_fontsize()) for t in fixed]
        fig.canvas.mpl_connect("resize_event", self.on_resize)
        self.lock_sliders()

    def on_resize(self, _event=None):
        """Text grows and shrinks with the window, so that nothing overlaps on a small screen."""
        w, h = self.fig.get_size_inches()
        self.scale = float(np.clip(min(w / SIZE[0], h / SIZE[1]), 0.5, 2.0))
        for t, size in self.fixed_text:
            t.set_fontsize(size * self.scale)
        if self.result is not None:
            self.draw()

    # ---- controls ------------------------------------------------------------------------------------------------------
    def settings(self):
        return Settings(scenario=self.scenario, production=self.law, **{k: float(w.val) for k, w in self.sliders.items()})

    def lock_sliders(self):
        """Grey and locked: the sliders without effect in the chosen scenario."""
        uses = SCENARIOS[self.scenario].uses
        for name, w in self.sliders.items():
            on = name not in SOMETIMES or name in uses
            w.set_active(on)
            w.poly.set_color(BLUE if on else OFF)
            w.label.set_color(INK if on else OFF)
            w.valtext.set_color(INK if on else OFF)

    def on_scenario(self, label):
        self.scenario = next(k for k, sc in SCENARIOS.items() if sc.label == label)
        self.sliders["duration"].set_val(SCENARIOS[self.scenario].minutes)
        self.lock_sliders()
        self.changed()

    def on_law(self, label):
        self.law = next(k for k, v in PRODUCTION.items() if v == label)
        self.changed()

    def on_slider(self, _value):
        self.changed()

    def changed(self):
        if self.result is not None and not self.busy:
            same = self.settings() == self.result["settings"]
            self.say("" if same else "Settings changed: press Run.")

    def say(self, text, color=INK):
        self.status.set(text=text, color=color)
        self.fig.canvas.draw_idle()

    def refresh(self):
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    # ---- buttons -------------------------------------------------------------------------------------------------------
    def on_run(self, _event=None):
        if self.busy:                              # clicks made while a run is computed
            return
        self.busy = True
        try:
            self.say("running ...", BLUE)
            self.refresh()
            self.result = run_case(self.settings())
            self.draw()
            w = warning(self.result)
            took = f" in {self.result['wall']:.1f} s" if self.show_time else ""
            self.say(w or f"Done{took}. Valid: no assumption of the model is violated.", RED if w else INK)
        except Exception as e:                     # the window must survive any error of a run
            self.say(f"The run failed: {e}. The panels still show the previous run.", RED)
        finally:
            self.refresh()
            self.busy = False

    def on_keep(self, _event=None):
        if self.result is not None:
            self.reference = self.result
            self.draw()
            self.say("Kept as reference (grey, dashed). Change one thing and press Run.")

    def on_clear(self, _event=None):
        self.reference = None
        if self.result is not None:
            self.draw()
        self.say("Reference removed.")

    def on_save(self, _event=None, stem=None):
        """PNG of the window and one CSV per run shown. Returns the paths."""
        if self.result is None:
            return []
        folder = self.folder or out_dir("ui")
        stem = stem or f"ui_{time.strftime('%Y%m%d_%H%M%S')}_{self.result['settings'].scenario}"
        paths = [os.path.join(folder, stem + end) for end in (".png", ".csv", "_reference.csv")]
        try:
            self.fig.savefig(paths[0], dpi=150)
            write_csv(paths[1], self.result)
            if self.reference is None:
                paths.pop()
            else:
                write_csv(paths[2], self.reference)
        except OSError as e:
            self.say(f"Not saved: {e}", RED)
            return []
        self.say(f"Saved in {self.folder or 'outputs/ui'}: {', '.join(os.path.basename(p) for p in paths)}")
        return paths

    # ---- figure --------------------------------------------------------------------------------------------------------
    def draw(self):
        """All panels, the table and the title lines from the current run and the reference."""
        res, ref = self.result, self.reference
        self.title_run.set_text("Current run: " + describe(res["settings"]))
        self.title_ref.set_text("Reference (grey, dashed): " + describe(ref["settings"]) if ref else "")
        self.draw_input(self.axes[0], res, ref)
        for ax, (key, title, ylabel, height) in zip(self.axes[1:], PANELS):
            ax.clear()
            keys = [("production", BLUE, "production"), ("resorption", ORANGE, "resorption")] if key == "production" else [(key, BLUE, "")]
            if ref:
                for (name, _c, label), ls in zip(keys, ("--", (0, (1.5, 1.5)))):
                    ax.plot(ref["t"] / 60.0, ref[name], color=GREY, lw=1.6, ls=ls, label=f"{label}, reference" if label else "")
            for name, color, label in keys:
                ax.plot(res["t"] / 60.0, res[name], color=color, lw=1.8, label=label)
            self.finish(ax, title, ylabel, height)
            if len(keys) > 1:
                ax.legend(fontsize=7 * self.scale, frameon=False, ncol=2, loc="upper right", handlelength=2.2, columnspacing=1.0)
                lo, hi = ax.get_ylim()
                ax.set_ylim(lo, hi + 0.22 * (hi - lo))       # room for the legend
        self.write_table()
        self.fig.canvas.draw_idle()

    def draw_input(self, ax, res, ref):
        ax.clear()
        quantity, ylabel, curves = res["input"]
        if ref and ref["input"][0] == quantity:
            for _label, y in ref["input"][2]:
                ax.plot(ref["t"] / 60.0, y, color=GREY, lw=1.6, ls="--")
        for (label, y), color in zip(curves, (BLUE, ORANGE)):
            ax.plot(res["t"] / 60.0, y, color=color, lw=1.8, label=label)
        self.finish(ax, "Input: " + quantity, ylabel, 1.0)
        if len(curves) > 1:
            ax.legend(fontsize=7 * self.scale, frameon=False, loc="center right")
        s = res["settings"]
        also = [f"MAP {NORMAL.MAP:g} to {s.MAP:g} mmHg"] * (s.MAP != NORMAL.MAP) + \
               [f"$P_{{vs}}$ {NORMAL.Pvs:g} to {s.Pvs:g} mmHg"] * (s.Pvs != NORMAL.Pvs)
        if also and s.scenario != "rest":
            ax.text(0.98, 0.95, "also from 2 min on:\n" + "\n".join(also), transform=ax.transAxes, ha="right", va="top",
                    fontsize=7.5 * self.scale, color=INK)

    def finish(self, ax, title, ylabel, height):
        """Axis labels, the shaded intervention, and a smallest axis height, so that round-off is not blown up at rest."""
        for a, b in self.result["spans"]:
            ax.axvspan(a / 60.0, b / 60.0, color="#e9eef5", zorder=0, lw=0)
        lo, hi = ax.get_ylim()
        if hi - lo < height:
            mid = 0.5 * (lo + hi)
            ax.set_ylim(mid - 0.5 * height, mid + 0.5 * height)
        ax.set_xlim(0.0, max(x["t"][-1] for x in (self.result, self.reference) if x) / 60.0)
        ax.set_title(title, fontsize=9 * self.scale, loc="left", color=INK)
        ax.set_xlabel("time $t$ [min]", fontsize=8 * self.scale, color=MUTED, labelpad=1)
        ax.set_ylabel(ylabel, fontsize=8.5 * self.scale, color=INK, labelpad=2)
        ax.tick_params(labelsize=8 * self.scale, colors=MUTED)
        ax.grid(True, color="#ececec", lw=0.7)
        ax.set_axisbelow(True)
        for side, sp in ax.spines.items():
            sp.set_visible(side in ("left", "bottom"))
            sp.set_color("#bdbdbd")

    def write_table(self):
        res, ref = self.result, self.reference
        lines = [f"{'':<30}{'current':>10}{'reference':>11}{'difference':>12}"]
        for name, label, unit, d in KEY:
            a = res["key"][name]
            row = f"{label:<30}{a:>10.{d}f}"
            row += f"{ref['key'][name]:>11.{d}f}{a - ref['key'][name]:>+12.{d}f}" if ref else f"{'-':>11}{'-':>12}"
            lines.append(f"{row}  {unit}")
        self.table.set_text("\n".join(lines))
        t_change = res["t"][res["marks"][1]] / 60.0
        self.note.set_text(textwrap.fill(f"* at the end of the change ({t_change:.0f} min)", 40) + "\n\n" + textwrap.fill(
            "Every run starts from the same resting state; everything that differs from normal starts at 2 min. Shaded: CO2, "
            "infusion or occlusion. MAP and sinus pressure stay changed to the end.", 40)
            + ("\n\n" + textwrap.fill("Stopped early: " + res["message"], 40) if res["message"] else ""))


# ---- command line ------------------------------------------------------------------------------------------------------
SCREENSHOT = os.path.join(ROOT, "docs", "ui_screenshot.png")
NO_WINDOW = """python run.py ui: matplotlib found no backend that can open a window (it chose '{backend}').
The window needs Tk, which belongs to Python but is sometimes left out:
  Debian, Ubuntu:  sudo apt install python3-tk       (then use this Python, or create the virtual environment again)
  Fedora:          sudo dnf install python3-tkinter
  Windows:         run the Python installer again, Modify, tick 'tcl/tk and IDLE'
  macOS:           nothing to install, use the Python from python.org
Also check that a display is available (not a remote shell) and that the variable MPLBACKEND is not set to Agg.
Without a window: python run.py ui --selftest, and run_case() in cbfcsf/ui.py."""


def screenshot(path=SCREENSHOT):
    """The figure of the user guide: the 3-cycle CO2 run with constant production as reference, then filtration-driven."""
    w = Window(show_time=False)
    w.radio_scenario.set_active(list(SCENARIOS).index("etco2"))
    w.radio_law.set_active(list(PRODUCTION).index("constant"))
    w.on_run()
    w.on_keep()
    w.radio_law.set_active(list(PRODUCTION).index("ursino"))
    w.on_run()
    w.fig.savefig(path, dpi=110)
    print(f"Figure saved: {path}")
    return 0


def main(selftest=False, shot=False):
    """python run.py ui [--selftest | --screenshot]."""
    import matplotlib
    if selftest or shot:
        matplotlib.use("Agg")
        if shot:
            return screenshot()
        from cbfcsf.checks.ui import selftest as run_selftest
        return run_selftest()
    import matplotlib.pyplot as plt
    backend = matplotlib.get_backend()
    if backend.lower() in ("agg", "cairo", "pdf", "pgf", "ps", "svg", "template"):
        raise SystemExit(NO_WINDOW.format(backend=backend))
    w = Window()
    print("The window is open; close it to end the program. Saved figures and tables go to outputs/ui/. Guide: docs/ui_guide.md")
    w.on_run()                                     # start with the normal CO2 run instead of empty panels
    plt.show()
    return 0
