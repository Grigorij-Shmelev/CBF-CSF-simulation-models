"""Figures of the checks. pyplot is imported inside the functions (as in the original new_model.py): importing it
resets Python's record of warnings already shown, so importing it earlier would change what the runs print on stderr."""
from cbfcsf.fit_lit import LIT_TRUTH, lit_curve, lit_protocol
from cbfcsf.models.new_model import NAMES


def plot_lit_figure(model, t, p1, p2, p5, formation, resorption, infusion_i5, flows, volumes, compliances, title,
                    plot_path):
    """6-panel figure of a lumbar infusion test in a 5-compartment CSF model (Vanek or Stepanik).
    flows = (F12, F23, F34, F45), volumes = (V1..V5), compliances = [(array, label), ...] (5 curves);
    formation = S1 on the time grid [mL/s]."""
    import matplotlib.pyplot as plt
    F12, F23, F34, F45 = flows
    V1, V2, V3, V4, V5 = volumes
    # Generate plot figure
    fig, axes = plt.subplots(3, 2, figsize=(14, 11))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    # Panel 1: Craniospinal Pressures
    ax = axes[0, 0]
    ax.plot(t, p1, label='P1 (Ventricles)', alpha=0.8)
    ax.plot(t, p2, label='P2 (Intracranial SAS / ICP)', linewidth=1.5, color='crimson')
    ax.plot(t, p5, label='P5 (Lumbar SAS)', linewidth=1.5, color='darkblue', linestyle='--')
    ax.axvspan(60, 360, color='orange', alpha=0.15, label='Infusion Phase (1.5 mL/min)')
    ax.set_title("Craniospinal Pressures During Infusion [mmHg]")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Pressure [mmHg]")
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='upper right', fontsize=8)

    # Panel 2: Fluid Mass Balance
    ax = axes[0, 1]
    ax.plot(t, formation * 60, label='Formation (S1)', color='green')
    ax.plot(t, resorption * 60, label='Resorption (F_res)', color='red')
    ax.plot(t, infusion_i5 * 60, label='Lumbar Infusion (I5)', color='orange', linewidth=2)
    ax.set_title("Fluid Mass Balance [mL/min]")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Rate [mL/min]")
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='center right', fontsize=8)

    # Panel 3: Inter-compartmental Flows
    ax = axes[1, 0]
    ax.plot(t, F12 * 60, label='F12 (Ventr -> Cranial SAS)', alpha=0.7)
    ax.plot(t, F23 * 60, label='F23 (Cranial -> Cervical SAS)', alpha=0.7)
    ax.plot(t, F34 * 60, label='F34 (Cervical -> Thoracic SAS)', alpha=0.7)
    ax.plot(t, F45 * 60, label='F45 (Thoracic -> Lumbar SAS)', alpha=0.7)
    ax.set_title("Inter-compartmental CSF Flows [mL/min]")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Flow [mL/min]")
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='upper right', fontsize=8)

    # Panel 4: Compartmental Volumes
    ax = axes[1, 1]
    ax.plot(t, V1, label='V1 (Ventricles)')
    ax.plot(t, V2, label='V2 (Intracranial SAS)')
    ax.plot(t, V3, label='V3 (Cervical)')
    ax.plot(t, V4, label='V4 (Thoracic)')
    ax.plot(t, V5, label='V5 (Lumbar)')
    ax.set_title("Compartmental Volumes [mL]")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Volume [mL]")
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='upper right', fontsize=8)

    # Panel 5: Non-linear Compliances
    ax = axes[2, 0]
    for c, label in compliances:
        ax.plot(t, c, label=label, alpha=0.7)
    ax.set_title("Non-linear Compliances [mL/mmHg]")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Compliance [mL/mmHg]")
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='upper right', fontsize=8)

    # Panel 6: Dynamic Pressure-Volume Curve
    ax = axes[2, 1]
    dV_total = (V1 + V2 + V3 + V4 + V5) - (model.V10 + model.V20 + model.V30 + model.V40 + model.V50)
    ax.plot(dV_total, p2, color='purple', label='Global P-V Curve')
    ax.set_title("Dynamic Pressure-Volume (P-V) Curve")
    ax.set_xlabel("Total CSF Volume Change ΔV [mL]")
    ax.set_ylabel("ICP P2 [mmHg]")
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='upper left', fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Plot successfully saved to {plot_path}")


def plot_run(r, m, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = r["t"] / 60.0
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.5), sharex=True)
    ax[0, 0].plot(t, r["CBF"], "k", label="total")
    for j, n in enumerate(NAMES):
        ax[0, 0].plot(t, r["q_k"][:, j], label=n, ls="-" if j < 2 else "--")
    ax[0, 0].set_title("Flow [mL/s]"); ax[0, 0].legend(fontsize=8, ncol=2)
    for j, n in enumerate(NAMES):
        ax[0, 1].plot(t, r["Va"][:, j], label=n, ls="-" if j < 2 else "--")
    ax[0, 1].plot(t, r["Vv"], color="tab:purple", label="venous")
    ax[0, 1].set_title("Stressed blood volume per compartment [mL]"); ax[0, 1].legend(fontsize=8, ncol=2)
    ax[0, 2].plot(t, r["ICP"], label="ICP = P2"); ax[0, 2].plot(t, r["P5"], "--", label="P5 lumbar")
    ax[0, 2].axhline(m.Pvs_n, color="gray", lw=0.8, ls=":"); ax[0, 2].set_title("CSF pressure [mmHg]")
    ax[0, 2].legend(fontsize=8)
    ax[1, 0].plot(t, r["Vblood"] - r["Vblood"][0], label="blood (stressed CBV)")
    ax[1, 0].plot(t, r["V1"] + r["V2"] - (r["V1"][0] + r["V2"][0]), label="cranial CSF")
    ax[1, 0].plot(t, r["dVspinal"], label="spinal CSF")
    ax[1, 0].set_title("Volume change [mL]"); ax[1, 0].legend(fontsize=8)
    ax[1, 1].plot(t, r["x_CO2"][:, 0] - r["x_aut"][:, 0], label="mL"); ax[1, 1].plot(t, r["x_CO2"][:, 1] - r["x_aut"][:, 1], label="rL")
    ax[1, 1].plot(t, r["x_CO2"][:, 2] - r["x_aut"][:, 2], "--", label="mR")
    ax[1, 1].set_title("Control x = x_CO2 - x_aut (> 0: dilation)"); ax[1, 1].legend(fontsize=8)
    ax[1, 2].plot(t, r["Pk"][:, 0], label="P arterial mL"); ax[1, 2].plot(t, r["Pk"][:, 1], label="P arterial rL")
    ax[1, 2].plot(t, r["Pc"], label="P capillary"); ax[1, 2].plot(t, r["Pv"], label="P venous")
    ax[1, 2].set_title("Blood pressures [mmHg]"); ax[1, 2].legend(fontsize=8)
    for a in ax.ravel():
        a.axvspan(r["span"][0] / 60.0, r["span"][1] / 60.0, color="tab:orange", alpha=0.10); a.grid(alpha=0.3)
    for a in ax[1]:
        a.set_xlabel("time [min]")
    fig.suptitle(title)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_fit(f, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(f["t"], f["y"], ".", ms=3, color="0.6", label="synthetic data (truth + 0.3 mmHg noise)")
    ax.plot(f["t"], lit_curve(LIT_TRUTH, f["t"], lit_protocol()), "k", lw=1.2, label="truth")
    ax.plot(f["t"], f["fit"], "r--", lw=1.4, label="fit")
    R, sc, P0 = f["theta"]
    ax.set_title(f"LIT fit on synthetic data: R_out {R:.1f} (truth {LIT_TRUTH[0]}) mmHg min/mL, "
                 f"scale {sc:.2f} ({LIT_TRUTH[1]}), P0 {P0:.2f} ({LIT_TRUTH[2]}) mmHg", fontsize=9)
    ax.set_xlabel("time [s]"); ax.set_ylabel("lumbar pressure P5 [mmHg]"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_recording(vc, vb, path):
    """K2: ICP pulse of the model (default and Vanek values) driven by the data file, vs the ICP of the data file."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 4))
    w = (vc["tr"] >= 20) & (vc["tr"] <= 30)
    ax.plot(vc["tr"][w], vc["icp_rec"][w] - vc["icp_rec_mean"], "k", label="Stepanik data file (one beat repeated)")
    for v, lab in ((vc, "model, default (storage calibrated)"), (vb, "model, Vanek values")):
        w2 = (v["t"] >= 20) & (v["t"] <= 30)
        ax.plot(v["t"][w2], v["icp_mod"][w2] - v["icp_mod_mean"], label=lab)
    ax.set_xlabel("time [s]"); ax.set_ylabel("ICP - mean [mmHg]"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title("ICP pulse: model driven by the arterial pressure of the data file vs its ICP")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


# Volume panel of the end-tidal figures (spec 7.22): key of the curves, legend label, colour
# (colours not used by the runs of the other panels: blue, red, orange, green)
# net CSF in = cumulative production - resorption + infusion
VOLUME_CURVES = (("arterial", "arterial (sum of V_a)", "tab:brown"), ("venous", "venous (V_v)", "tab:purple"),
                 ("cranial", "cranial CSF (V1 + V2)", "tab:cyan"), ("spinal", "spinal CSF", "tab:olive"),
                 ("net_in", "net CSF in (cumulative)", "k"))


def _volume_panel(a, volumes, shift=0.0, window=None):
    """Spec 7.22: volume changes from rest. volumes: list of (label, x, curves, linestyle), curves = {key of
    VOLUME_CURVES: array on x}. One colour per quantity; with more than one entry, each entry gets its line style and
    a grey legend line. shift: subtracted from x; window: (lo, hi) on the shifted axis, or None."""
    import numpy as np
    for i, (label, x, curves, ls) in enumerate(volumes):
        xs = np.asarray(x) - shift
        w = np.ones(len(xs), bool) if window is None else (xs >= window[0]) & (xs <= window[1])
        for key, name, color in VOLUME_CURVES:
            a.plot(xs[w], np.asarray(curves[key])[w], color=color, ls=ls, lw=1.2, label=name if i == 0 else None)
    if len(volumes) > 1:
        for label, _, _, ls in volumes:
            a.plot([], [], color="0.4", ls=ls, label=label)
    a.axhline(0.0, color="0.3", lw=0.6)
    lo, hi = a.get_ylim()
    a.set_ylim(lo, hi + 0.4 * (hi - lo))          # headroom: the legend sits above the curves
    a.legend(fontsize=7, ncol=3, loc="upper right")


def plot_etco2(series, spans, marks, path, title, xlabel="time [s]", volumes=None):
    """Spec 7.17 figure (a new function; plot_run() is not used).
    series: list of (label, x, panels, style), panels = the five arrays (input PaCO2 [mmHg], CBF change [%],
    v_MCA (left) change [%], stressed CBV change [mL], ICP [mmHg]) on the x grid; style: keyword arguments of plot().
    spans: inhalations (start, end) on the x axis, shaded. marks: {panel index: (t50, t90)} on the x axis (cycle 1).
    volumes (spec 7.22): a 6th panel of volume changes, see _volume_panel(); None = five panels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ylabels = ("PaCO2 input [mmHg]", "CBF change [%]", "v_MCA (left) change [%]", "stressed CBV change [mL]",
               "ICP [mmHg]") + (("volume change [mL]",) if volumes else ())
    fig, ax = plt.subplots(len(ylabels), 1, figsize=(11, 15.5 if volumes else 13), sharex=True)
    for label, x, panels, style in series:
        for a, y in zip(ax, panels):
            a.plot(x, y, label=label, **style)
    if volumes:
        _volume_panel(ax[5], volumes)
    for i, (t50, t90) in marks.items():
        for tm, name in ((t50, "t50"), (t90, "t90")):
            ax[i].axvline(tm, color="0.3", lw=0.8, ls=":")
            ax[i].annotate(name, (tm, 0.04), xycoords=("data", "axes fraction"), fontsize=7, color="0.3",
                           rotation=90, ha="right", va="bottom")
    for a, yl in zip(ax, ylabels):
        for a0, a1 in spans:
            a.axvspan(a0, a1, color="0.5", alpha=0.12, lw=0)
        a.set_ylabel(yl); a.grid(alpha=0.3)
    ax[0].legend(fontsize=8, loc="upper right")
    ax[-1].set_xlabel(xlabel)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_etco2_onset(series, t_on, t_off, t_next, path, title, volumes=None, legend=None):
    """Spec 7.17: close-up of cycle 1 on a time axis that starts at its onset (a new function).
    series: list of (label, x, panels, style, t90) with x, panels and style as in plot_etco2() and t90 = {panel index:
    t90 in s after the onset}, drawn as a dot on the curve. Shown: 20 s before the onset to the next onset (t_next);
    the inhalation is shaded and a dotted line marks 60 s after the onset.
    volumes (spec 7.22): a 6th panel of volume changes, as in plot_etco2(); None = five panels.
    legend: place of the legend, keywords of Axes.legend(); None = bottom centre of the first panel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    ylabels = ("PaCO2 input [mmHg]", "CBF change [%]", "v_MCA (left) change [%]", "stressed CBV change [mL]",
               "ICP [mmHg]") + (("volume change [mL]",) if volumes else ())
    lo, hi = -20.0, t_next - t_on
    fig, ax = plt.subplots(len(ylabels), 1, figsize=(9, 15.5 if volumes else 13), sharex=True)
    for label, x, panels, style, t90 in series:
        xs = np.asarray(x) - t_on
        w = (xs >= lo) & (xs <= hi)
        for i, (a, y) in enumerate(zip(ax, panels)):
            line, = a.plot(xs[w], np.asarray(y)[w], label=label, **style)
            if i in t90:
                a.plot(t90[i], np.interp(t90[i], xs, y), "o", color=line.get_color(), ms=5)
    if volumes:
        _volume_panel(ax[5], volumes, shift=t_on, window=(lo, hi))
    for a, yl in zip(ax, ylabels):
        a.axvspan(0.0, t_off - t_on, color="0.5", alpha=0.12, lw=0)
        a.axvline(60.0, color="0.3", lw=0.9, ls=":")
        a.set_ylabel(yl); a.grid(alpha=0.3)
    ax[1].annotate("60 s", (60.0, 0.04), xycoords=("data", "axes fraction"), fontsize=8, color="0.3", ha="left",
                   va="bottom", xytext=(3, 0), textcoords="offset points")
    ax[0].legend(fontsize=8, **(legend or dict(loc="lower center", bbox_to_anchor=(0.45, 0.02))))
    ax[-1].set_xlabel("time after the onset of inhalation 1 [s]")
    ax[-1].set_xlim(lo, hi)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_csf_production(cols, path, title):
    """Spec 7.19: ICP and CSF production over time, one column per scenario, constant and filtration-driven.
    cols: list of (scenario title, (start, end) of the intervention [s] or None, lines), lines = list of
    (label, t [s], ICP [mmHg], production [mL/day], style)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, len(cols), figsize=(5.0 * len(cols), 7.0), sharex="col")
    for j, (name, span, lines) in enumerate(cols):
        for label, t, icp, q, style in lines:
            ax[0, j].plot(t / 60.0, icp, label=label, **style)
            ax[1, j].plot(t / 60.0, q, label=label, **style)
        ax[0, j].set_title(name, fontsize=10)
        for a in ax[:, j]:
            if span is not None:
                a.axvspan(span[0] / 60.0, span[1] / 60.0, color="0.5", alpha=0.12, lw=0)
            a.grid(alpha=0.3)
        ax[1, j].set_xlabel("time [min]")
    ax[0, 0].set_ylabel("ICP [mmHg]")
    ax[1, 0].set_ylabel("CSF production [mL/day]")
    ax[0, 0].legend(fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_limits(panels, path, title):
    """Spec 7.23: steady output against the swept input, one panel per sweep.
    panels: list of (panel title, x label, y label, series, reference), series = list of (label, x, y, status, settled,
    style) with status per point: 0 valid, 2 an assumption violated, 1 or -1 the model breaks; reference = None or
    (x, y, label) of an analytic steady line. Points that are not valid are shaded (in the colour of their series, halfway
    to the neighbouring evaluated points); class 1 is marked x (at the value where the run stopped); open circles: not
    settled at the end of the hold."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for a, (name, xlabel, ylabel, series, ref) in zip(axes.ravel(), panels):
        if ref is not None:
            a.plot(ref[0], ref[1], color="0.4", ls=":", lw=1.2, label=ref[2])
        marked = set()
        for label, x, y, st, settled, style in series:
            x, y, st, settled = np.asarray(x, float), np.asarray(y, float), np.asarray(st), np.asarray(settled, bool)
            a.plot(x, y, label=label, **style)
            edges = np.concatenate([[x[0]], 0.5 * (x[1:] + x[:-1]), [x[-1]]])
            bad = np.flatnonzero(st != 0)
            for n, i in enumerate(bad):
                a.axvspan(edges[i], edges[i + 1], color=style.get("color", "0.5"), alpha=0.13, lw=0,
                          label=f"not valid ({label})" if n == 0 else None)
            br = np.flatnonzero((st == 1) | (st == -1))
            if len(br):
                yb = np.where(np.isfinite(y[br]), y[br], np.nanmin(y) if np.any(np.isfinite(y)) else 0.0)
                a.plot(x[br], yb, "x", color="tab:red", ms=9, mew=2, label=None if "x" in marked else "model breaks (class 1)")
                marked.add("x")
            ns = np.flatnonzero(~settled & (st == 0))
            if len(ns):
                a.plot(x[ns], y[ns], "o", mfc="none", mec="k", ms=8, label=None if "o" in marked else "not settled at the end")
                marked.add("o")
        a.set_title(name, fontsize=10)
        a.set_xlabel(xlabel); a.set_ylabel(ylabel); a.grid(alpha=0.3); a.legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_limits_extra(panels, gmap, path, title):
    """Spec 7.25: four one-input panels and the MAP x PaCO2 map.
    panels: list of (title, x label, y label, series, reference) with series = list of (label, x, y, status, settled,
    style, shade): status 0 valid, 2 an assumption violated, 1 or -1 the model breaks; shade = draw the not-valid spans of
    this series. gmap = (MAP values, PaCO2 values, status [n_CO2 x n_MAP], CBF change in %)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import ListedColormap
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    for a, (name, xlabel, ylabel, series, ref) in zip(axes.ravel()[:4], panels):
        if ref is not None:
            a.plot(ref[0], ref[1], color="0.4", ls=":", lw=1.2, label=ref[2])
        marked = set()
        for label, x, y, st, settled, style, shade in series:
            x, y, st, settled = np.asarray(x, float), np.asarray(y, float), np.asarray(st), np.asarray(settled, bool)
            a.plot(x, y, label=label, **style)
            if shade:
                edges = np.concatenate([[x[0]], 0.5 * (x[1:] + x[:-1]), [x[-1]]])
                for n, i in enumerate(np.flatnonzero(st != 0)):
                    a.axvspan(edges[i], edges[i + 1], color="tab:red", alpha=0.10, lw=0, label="not valid" if n == 0 else None)
            br = np.flatnonzero((st == 1) | (st == -1))
            if len(br):
                yb = np.where(np.isfinite(y[br]), y[br], np.nanmin(y) if np.any(np.isfinite(y)) else 0.0)
                a.plot(x[br], yb, "x", color="tab:red", ms=9, mew=2, label=None if "x" in marked else "model breaks (class 1)")
                marked.add("x")
            ns = np.flatnonzero(~settled & (st == 0))
            if len(ns):
                a.plot(x[ns], y[ns], "o", mfc="none", mec="k", ms=8, label=None if "o" in marked else "not settled at the end")
                marked.add("o")
        a.set_title(name, fontsize=10)
        a.set_xlabel(xlabel); a.set_ylabel(ylabel); a.grid(alpha=0.3); a.legend(fontsize=7)
    xg, yg, st, cbf = gmap
    a = axes.ravel()[4]
    code = np.where(st == 0, 0, np.where(st == 2, 1, 2))
    a.imshow(code, origin="lower", aspect="auto", cmap=ListedColormap(["#d9f0d3", "#fde0b2", "#f4a6a6"]), vmin=0, vmax=2,
             extent=(xg[0] - 10, xg[-1] + 10, yg[0] - 5, yg[-1] + 5))
    for i, c in enumerate(yg):
        for j, m in enumerate(xg):
            a.text(m, c, "x" if code[i, j] == 2 else (f"{cbf[i, j]:+.0f}" if np.isfinite(cbf[i, j]) else "-"),
                   ha="center", va="center", fontsize=7)
    a.set_xlabel("mean arterial pressure [mmHg]"); a.set_ylabel("arterial CO2 pressure [mmHg]")
    a.set_title("MAP x PaCO2: CBF change at the end [%]. Green valid, orange assumption violated, red model breaks",
                fontsize=9)
    axes.ravel()[5].axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


# ---- sweeps of CSF production (spec 7.29) ------------------------------------------------------------------------------------
_INK, _INK2, _GRID = "#191919", "#666666", "#e4e4e4"
_BLUE, _ORANGE, _AQUA = "#257de0", "#f47230", "#00b894"          # palette validated for colour-vision deficiency
_STATE_STYLE = {"working": dict(color=_BLUE, marker="o", label="autoregulation working"),
                "blocked": dict(color=_ORANGE, marker="s", label="autoregulation blocked")}


def _clean(a):
    a.grid(color=_GRID, lw=0.8)
    a.set_axisbelow(True)
    for side in ("top", "right"):
        a.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        a.spines[side].set_color("#b0b0b0")
    a.tick_params(colors=_INK2, labelsize=8)


def plot_production_sweeps(curves, rigid, kinds, rest, day, pvs, path, title):
    """Spec 7.29, the three graphs: P_a, ICP, resistances (four small panels). curves: {(kind, state): (x, mL/day)};
    rigid: {kind: (x, mL/day)} for vessels that do not react; kinds: {kind: (label, unit)}; rest: resting x of P_a and ICP;
    day: resting production [mL/day]; pvs: sinus pressure [mmHg]."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(16, 6.4))
    outer = fig.add_gridspec(1, 3, width_ratios=(1, 1, 1.25), left=0.05, right=0.99, top=0.80, bottom=0.10, wspace=0.17)
    small = outer[2].subgridspec(2, 2, wspace=0.08, hspace=0.42)
    axes = {"Pa": fig.add_subplot(outer[0]), "ICP": fig.add_subplot(outer[1])}
    for i, k in enumerate(("art", "ven", "form", "out")):
        axes[k] = fig.add_subplot(small[i // 2, i % 2])
    for k, a in axes.items():
        big = k in rigid
        _clean(a)
        a.axhline(day, color="#b0b0b0", lw=1.0, zorder=1)
        a.axvline(rest.get(k, 1.0), color="#b0b0b0", lw=1.0, zorder=1)
        if big:
            a.plot(*rigid[k], color=_INK2, ls=(0, (6, 4)), lw=1.5, label="vessels rigid (formula, proportional to CPP)", zorder=2)
        for st, style in _STATE_STYLE.items():
            a.plot(*curves[(k, st)], lw=2, ms=6 if big else 5, mec="white", mew=0.8, zorder=3, **style)
        a.set_ylim(0, 1300)
        label, unit = kinds[k]
        a.set_title(label, fontsize=11 if big else 9, color=_INK, loc="left")
        a.set_xlabel(f"[{unit}]", fontsize=9 if big else 8, color=_INK2)
        if not big and k in ("ven", "out"):
            a.tick_params(labelleft=False)
    axes["Pa"].set_ylabel("CSF production [mL/day]", color=_INK2)
    axes["ICP"].axvspan(3.0, pvs, color="#efefef", lw=0, zorder=0)
    axes["ICP"].set_xlim(3.0, 52.0)
    axes["ICP"].annotate("ICP below the\nsinus pressure", (pvs - 0.4, 900), (10, 1050), fontsize=8, color=_INK2,
                         arrowprops=dict(arrowstyle="-", color="#b0b0b0"))
    axes["Pa"].annotate(f"rest: {day:.0f} mL/day", (62, day), (0, 4), textcoords="offset points", fontsize=8, color=_INK2)
    h, lab = axes["Pa"].get_legend_handles_labels()
    fig.legend(h[1:] + h[:1], lab[1:] + lab[:1], loc="upper left", bbox_to_anchor=(0.045, 0.93), ncol=3, frameon=False, fontsize=10)
    fig.suptitle(title, x=0.05, ha="left", fontsize=12, color=_INK)
    fig.savefig(path, dpi=140); plt.close(fig)


def plot_production_time(runs, kinds, path, title):
    """Spec 7.29: production over time, one curve per step. runs: {(kind, state): [(value, t [s], mL/day), ...]};
    kinds: {kind: ((label, unit), resting value)}. Blue: below the resting value, red: above, grey: rest."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
    below = LinearSegmentedColormap.from_list("below", ("#9dc8f7", "#0f4a96"))
    above = LinearSegmentedColormap.from_list("above", ("#f3b0b0", "#a01f20"))
    fig, axes = plt.subplots(2, len(kinds), figsize=(15, 8), sharex=True, sharey=True, layout="constrained")
    for j, (kind, ((label, unit), rest)) in enumerate(kinds.items()):
        vals = [v for v, _, _ in runs[(kind, "working")]]
        n_lo, n_hi = sum(v < rest for v in vals), sum(v > rest for v in vals)
        col = ([below(1.0 - i / max(n_lo - 1, 1)) for i in range(n_lo)] + [_INK2]
               + [above(i / max(n_hi - 1, 1)) for i in range(n_hi)])
        for i, st in enumerate(("working", "blocked")):
            a = axes[i, j]
            _clean(a)
            for c, (v, t, q) in zip(col, runs[(kind, st)]):
                a.plot(t / 60.0, q, color=c, lw=2.0 if v == rest else 1.6, zorder=3 if v == rest else 2)
            a.set_xlim(-2, 60)
            a.set_ylim(0, 1300)
            a.set_title(f"{label}\nautoregulation {st}", fontsize=10, color=_INK, loc="left")
            if i == 1:
                a.set_xlabel("time after the start of the change [min]", fontsize=9, color=_INK2)
            if j == 0:
                a.set_ylabel("CSF production [mL/day]", fontsize=9, color=_INK2)
        sm = ScalarMappable(BoundaryNorm(range(len(vals) + 1), len(vals)), ListedColormap(col))
        cb = fig.colorbar(sm, ax=axes[:, j], shrink=0.7, pad=0.01, aspect=35, ticks=[i + 0.5 for i in range(len(vals))])
        cb.ax.set_yticklabels([f"{v:g}" if v != rest else f"{v:.4g} (rest)" for v in vals], fontsize=7, color=_INK2)
        cb.ax.tick_params(length=0)
        cb.outline.set_visible(False)
        cb.ax.set_title(f"[{unit}]", fontsize=8, color=_INK2)
    fig.suptitle(title, fontsize=12, color=_INK, x=0.01, ha="left")
    fig.savefig(path, dpi=140); plt.close(fig)


def plot_production_correlation(points, against, r2, day, path, title):
    """Spec 7.29: production of every run against each quantity. points: {group: [run, ...]} (at most three groups);
    against: {key of the run: axis label}; r2: {point set: {key: r^2}}. Filled: autoregulation working, open: blocked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.4), sharey=True, layout="constrained")
    marks = dict(zip(points, ((_BLUE, "o"), (_ORANGE, "s"), (_AQUA, "^"))))
    for a, (key, label) in zip(axes.ravel(), against.items()):
        _clean(a)
        for g, rows in points.items():
            c, mk = marks[g]
            for st in ("working", "blocked"):
                sel = [r for r in rows if r["state"] == st]
                a.plot([r[key] * (100.0 if key == "CBF" else 1.0) for r in sel], [day * r["prod"] for r in sel], ls="", marker=mk,
                       ms=7, mew=1.3 if st == "blocked" else 0.8, mec=c if st == "blocked" else "white",
                       mfc="white" if st == "blocked" else c, zorder=3)
        a.set_xlabel(label, fontsize=10, color=_INK2)
        a.set_title("   ".join(f"r\u00b2 = {v[key]:.2f} ({name})" for name, v in r2.items()), fontsize=9, color=_INK, loc="left")
        a.set_ylim(0, 1300)
    for a in axes[:, 0]:
        a.set_ylabel("CSF production [mL/day]", fontsize=10, color=_INK2)
    a = axes[1, 2]
    a.axis("off")
    handles = [Line2D([], [], ls="", marker=mk, color=c, ms=8, label=g) for g, (c, mk) in marks.items()]
    handles += [Line2D([], [], ls="", marker="o", color=_INK2, ms=8, label="filled: autoregulation working"),
                Line2D([], [], ls="", marker="o", mec=_INK2, mfc="white", mew=1.3, ms=8, label="open: autoregulation blocked")]
    a.legend(handles=handles, loc="upper left", frameon=False, fontsize=10)
    a.text(0.03, 0.42, "Every point is one run in which a single quantity was changed.\nP_c - P_1 over R_f is the production equation "
                       "itself, so its\nr\u00b2 = 1 without the R_f points is built in, not a finding.\nThe other r\u00b2 values depend on "
                       "the chosen grid.\nThis describes the model, not physiology.", transform=a.transAxes, va="top", fontsize=9, color=_INK2)
    fig.suptitle(title, fontsize=12, color=_INK, x=0.01, ha="left")
    fig.savefig(path, dpi=140); plt.close(fig)
