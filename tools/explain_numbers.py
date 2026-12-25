"""Prints every number that the model guide (docs/model_explained.md) quotes, section by section (spec 7.35).

    python tools/explain_numbers.py                    sections 2-8 of the guide, about 20 s
    python tools/explain_numbers.py --section 5,6      only these sections
    python tools/explain_numbers.py --all              also the long studies the guide quotes: production sweeps (7.6), limits of
                                                       validity (7.7), sigmoid width and infusion fit (8.long), sensitivity and
                                                       pulse (9); each can be run alone with --section
    python tools/explain_numbers.py --all --check docs/model_explained.md
                                                       also: names of the code that the glossary of the guide does not explain,
                                                       and numbers of the guide that were not printed
    python tools/explain_numbers.py --check docs/model_explained.md --numbers saved.txt [more.txt ...]
                                                       the same check with output saved before (no simulation)

The runs are those of `python run.py new ...` (functions of cbfcsf/checks). No file is written and the model is not changed.
Two things are computed here a second time, with the formulas written out as a reader would use them, and compared with the
model: the chain of the resting state (section 5) and one evaluation of the right-hand side (section 6).

Units: mmHg, mL, s; resistance mmHg s/mL, compliance mL/mmHg, flow mL/s.
"""
import argparse
import contextlib
import io
import os
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cbfcsf.checks import limits, production_sweeps as sweeps  # noqa: E402
from cbfcsf.checks import new as chk  # noqa: E402
from cbfcsf.common.physics import wall_compliance  # noqa: E402
from cbfcsf.common.report import Report  # noqa: E402
from cbfcsf.common.signals import EtCO2Protocol, etco2_curve  # noqa: E402
from cbfcsf.fit_lit import _one_thread_per_worker  # noqa: E402
from cbfcsf.models import new_model  # noqa: E402
from cbfcsf.models.new_model import Inputs, NewModel  # noqa: E402

DAY = 86400.0
WORKERS = 8
rep = Report()                      # the checks G1-G6 of spec 7.35
# SciPy's numerical Jacobian overflows harmlessly for V_1 and V_2, which nothing depends on (guide, section 4)
warnings.filterwarnings("ignore", message="overflow encountered in multiply", category=RuntimeWarning)


# ---- printing ----------------------------------------------------------------------------------------------------------
def head(title):
    print(f"\n{'=' * 118}\n{title}\n{'=' * 118}")


def sub(title):
    print(f"\n--- {title} ---")


def out(name, value, unit="", d=4):
    """One line: name, value(s) with d decimals, unit."""
    v = ", ".join(f"{x:.{d}f}" for x in np.atleast_1d(value))
    print(f"{name:<66} {v:>16}  {unit}")


def table(cols, rows, widths=None, digits=None):
    """A table; numbers with `digits` decimals per column (None = text)."""
    widths = widths or [max(9, len(c) + 2) for c in cols]
    print("".join(f"{c:>{w}}" for c, w in zip(cols, widths)))
    for row in rows:
        cells = [v if isinstance(v, str) else f"{v:.{d}f}" for v, d in zip(row, digits)]
        print("".join(f"{c:>{w}}" for c, w in zip(cells, widths)))


# ---- the runs ----------------------------------------------------------------------------------------------------------------
def _etco2(m):
    proto = EtCO2Protocol()
    return chk.etco2_case(Report(), m, "shaped", proto, etco2_curve(proto))


RUNS = {                            # the scenario runs of `python run.py new`, `--etco2` and `--csf-production`
    "rest": lambda m: chk.test_rest(Report(), m),
    "co2_5": lambda m: chk.test_co2_5pct(Report(), m),
    "co2_60": lambda m: chk.test_co2(Report(), m),
    "co2_held": chk.run_sustained_co2,
    "etco2": _etco2,
    "lit": lambda m: chk.test_lit(Report(), m),
    "mca": lambda m: chk.test_stroke(Report(), m),
    "ica": lambda m: chk.test_ica(Report(), m),
}
CONSTANT = ("co2_held", "etco2", "lit", "mca")      # also made with constant CSF production, name + "_const"
HELD_PCO2 = (42.5, 45.0, 47.5, 50.0, 52.5, 55.0, 60.0, 70.0)      # held for 30 min (runs of the limits study), name "pco2_..."


def _run(name):
    if name.startswith("pco2_"):
        return limits.run_point("PaCO2", float(name[5:]), "ursino")
    law = "constant" if name.endswith("_const") else "ursino"
    return RUNS[name.removesuffix("_const")](NewModel(csf_production=law))


def scenario_runs(names):
    """{name: result} of independent runs, made at the same time, one process each."""
    _one_thread_per_worker()
    with ProcessPoolExecutor(WORKERS) as pool:
        return dict(zip(names, pool.map(_run, names)))


# ---- section 2: every name of the code with its value at rest ------------------------------------------------------------
def names_of_the_code(m):
    """{where: {name: value at rest}} for everything the model code calls by a name that can be read from outside."""
    inp, y0 = Inputs(), m.initial_state()
    r = m.observe(np.array([0.0, 1.0]), np.column_stack([y0, y0]), inp)
    first = {k: (v[0] if isinstance(v, np.ndarray) and k != "y" else v) for k, v in r.items()}
    first["y"] = y0
    return {
        "NewModel: parameters, options, resting state": dict(vars(m)),
        "Inputs: functions of time, value at rest": {k: f(0.0) for k, f in vars(inp).items()},
        "solve_algebraic(): pressures and flows at one instant": m.solve_algebraic(0.0, y0, inp),
        "observe(): outputs of a run": first,
        "new_model.py: constants": {k: getattr(new_model, k) for k in ("NAMES", "CSF_PRODUCTION", "URSINO_R_F", "SIDE", "IS_MCA")},
    }


def show_value(v):
    if isinstance(v, (tuple, list)):
        return ", ".join(show_value(x) for x in v)
    if isinstance(v, np.ndarray):
        return ", ".join(show_value(x) for x in v)
    if isinstance(v, (bool, np.bool_, str)):
        return str(v)
    return f"{0.0 if abs(v) < 1e-9 else v:.6g}"                       # round-off of a zero is printed as 0


def section2(m, runs):
    head("Section 2. Glossary: every name of the code with its value at rest")
    for where, names in names_of_the_code(m).items():
        sub(where)
        for k, v in names.items():
            print(f"{k:<16} {show_value(v)}")


# ---- section 3: the parts ------------------------------------------------------------------------------------------------
def compliance(m, x, k=0):
    """C(x)/C_n of compartment k without and with the floor (Ursino Eq. 24-25)."""
    sat = m.sat1 if x < 0 else m.sat2
    raw = 1.0 - sat + 2.0 * sat / (1.0 + np.exp(-x / (m.C_n[k] * sat / 2.0)))
    return raw, max(raw, m.C_min_frac)


def section3(m, runs):
    head("Section 3. The parts of the model at rest")
    sub("3.1 arterial compartments: MCA territory (m), rest of the hemisphere (r)")
    e_n = m.Pk_n - m.P2_n
    out("flow q_n (m, r)", m.q_n[:2], "mL/s")
    out("compliance C_n (m, r)", m.C_n[:2], "mL/mmHg")
    out("pressure in the compartment P_k", m.Pk_n, "mmHg")
    out("transmural pressure P_k - P_2", e_n, "mmHg")
    out("stressed volume V_n = C_n (P_k - P_2) (m, r)", m.V_n[:2], "mL")
    out("all four compartments", m.V_n.sum(), "mL")
    out("arterial + venous stressed volume", m.V_n.sum() + m.V_vn, "mL")
    out("resistance R_n (m, r)", m.R_n[:2], "mmHg s/mL")
    out("volume x 1.1: resistance falls by", 100 * (1 - 1 / 1.1**2), "%", 1)
    out("compliance x 1.4 at the same transmural pressure: R / R_n", 1 / 1.4**2, "", 3)
    G = 1.0 / (m.R_MCA + m.R_n[0] / 2) + 2.0 / m.R_n[0]
    out("time to fill the MCA compartment, C_n / (sum of conductances)", m.C_n[0] / G, "s", 2)

    sub("3.2 the two control loops and the S-curve C(x)")
    out("half-width k_C = C_n sat / 2, dilation (m, r)", m.C_n[:2] * m.sat2 / 2, "")
    out("half-width k_C = C_n sat / 2, constriction (m, r)", m.C_n[:2] * m.sat1 / 2, "")
    table(["x", "C/C_n raw (m)", "C/C_n (m)", "C/C_n raw (r)", "C/C_n (r)"],
          [(x, *compliance(m, x, 0), *compliance(m, x, 1)) for x in (-0.10, -0.05, -0.02, -0.01, 0.0, 0.01, 0.02, 0.05, 0.10)],
          [9, 16, 12, 16, 12], [2, 3, 3, 3, 3])
    kc = m.C_n[0] * m.sat1 / 2
    out("limits of the S-curve: 1 + sat2, 1 - sat1", [1 + m.sat2, 1 - m.sat1], "x C_n", 1)
    out("x at which C would be 0 (m)", kc * np.log((m.sat1 - 1) / (m.sat1 + 1)), "")
    s = (m.C_min_frac - 1 + m.sat1) / (2 * m.sat1)
    out("x at which the floor C_min_frac is reached (m)", kc * np.log(s / (1 - s)), "")
    out("floor C_min_frac x C_n (m, r)", m.C_min_frac * m.C_n[:2], "mL/mmHg")
    A = lambda rel: 1.0 / (1.0 + np.exp(-m.k_CO2 * (rel - m.b_CO2)))
    out("ischemia factor A at rest, at flow -30 %, -50 %, -70 %", [A(0), A(-0.3), A(-0.5), A(-0.7)], "", 3)
    out("A at rest with the equation as printed in the paper", 1 / (1 + np.exp(-0.5)), "", 2)
    for p in (47.5, 50.0, 60.0):
        out(f"steady x_CO2 at PaCO2 {p:g} mmHg, G_CO2 log10(P/40)", m.G_CO2 * np.log10(p / m.PaCO2_n), "")

    sub("3.3 veins")
    wv = lambda V: m.P_v1 + m.u_n * np.exp(m.k_ven * (V - m.V_vn))
    out("P_v - P_2 at rest = R_vs1 CBF", m.Pv_n - m.P2_n, "mmHg")
    out("u_n = P_v - P_2 - P_v1", m.u_n, "mmHg")
    out("slope of the law, venous compliance 1 / (k_ven u_n)", 1 / (m.k_ven * m.u_n), "mL/mmHg", 3)
    table(["V_v", "P_v - P_2"], [(V, wv(V)) for V in (3.0, 4.0, 4.5, 5.0, 6.0)], None, [1, 2])
    Vv = lambda c: m.V_vn + np.log((c * m.q_n_total * m.R_vs1 - m.P_v1) / m.u_n) / m.k_ven
    out("steady V_v if CBF is 0.7, 1, 1.3 times normal", [Vv(0.7), Vv(1.0), Vv(1.3)], "mL", 2)
    out("switch: P_2 - P_vs at rest (outlet collapsed if > 0)", m.P2_n - m.Pvs_n, "mmHg", 2)

    sub("3.4 CSF")
    out("production S_1", [m.S1 * 1e3, m.S1 * 60, m.S1 * DAY], "10^-3 mL/s, mL/min, mL/day", 3)
    out("driving pressure P_c - P_1", m.Pc_n - m.P1_n, "mmHg", 3)
    out("formation resistance R_f (Ursino: 2380)", m.R_f, "mmHg s/mL", 1)
    out("production with Ursino's R_f", (m.Pc_n - m.P1_n) / new_model.URSINO_R_F * DAY, "mL/day", 1)
    out("resorption conductance alpha", [m.alpha * 1e3, m.alpha * 60], "10^-3 mL/(s mmHg), mL/(min mmHg)", 3)
    out("outflow resistance 1 / alpha (Ursino's R_o: 526.3)", [1 / m.alpha, 1 / m.alpha / 60], "mmHg s/mL, mmHg min/mL", 2)
    out("P_1 - P_2 = R_12 S_1", m.P1_n - m.P2_n, "mmHg", 3)
    u = m.P2_n - m.P_epi_n
    C = [wall_compliance(C0, m.r_sp, m.a_sp, u) for C0 in (m.C3C0, m.C4T0, m.C5L0)]
    out("spinal transmural pressure P_i - P_epidural", u, "mmHg")
    out("spinal wall factor exp(-r u^a)", np.exp(-m.r_sp * u**m.a_sp), "")
    out("spinal compliances at rest (cervical, thoracic, lumbar)", C, "mL/mmHg", 3)
    out("sum = storage at rest", sum(C), "mL/mmHg")
    out("share of the three segments", 100 * np.array(C) / sum(C), "%", 0)
    out("Vanek's three spinal compliances before scaling", [m.C3C0 / m.c_sp_scale, m.C4T0 / m.c_sp_scale, m.C5L0 / m.c_sp_scale], "mL/mmHg", 3)
    P = 22.26                                                          # ICP at the end of the infusion test (section 7.3)
    out(f"storage at {P} mmHg: this model, Ursino 1/(k_E P)",
        [wall_compliance(m.C3C0 + m.C4T0 + m.C5L0, m.r_sp, m.a_sp, P - m.P_epi_n), 1 / (m.k_E * P)], "mL/mmHg", 2)
    out("refill time constant storage / alpha", [sum(C) / m.alpha, sum(C) / m.alpha / 60], "s, min", 1)
    mv = NewModel.vanek_values()
    out("the same with Vanek's raw compliances: storage, time", [mv.storage_at_rest(), mv.storage_at_rest() / mv.alpha / 60],
        "mL/mmHg, min", 2)
    out("mL of CSF per mmHg of ICP: 1 mL more in the spine raises ICP by", 1 / sum(C), "mmHg", 2)

    sub("3.5 circle of Willis")
    eta = 0.04 / 1333.22
    out("viscosity 0.04 Poise", eta * 1e5, "10^-5 mmHg s", 3)
    out("radius, length: ICA; MCA (Ursino Table 1, as in __init__())", [0.205, 13.15, 0.14, 7.25], "cm", 3)
    out("R_ICA, R_MCA (Hagen-Poiseuille)", [m.R_ICA, m.R_MCA], "mmHg s/mL")
    out("R_rest", m.R_rest, "mmHg s/mL")
    out("R_c = 105 parallel 120", m.R_c, "mmHg s/mL", 1)
    out("R_com", m.R_com, "mmHg s/mL", 1)
    out("ACoA by Hagen-Poiseuille", new_model.hagen_poiseuille(0.040, 0.50, eta), "mmHg s/mL", 1)
    aca = sum(new_model.hagen_poiseuille(r, l, eta) for r, l in ((0.075, 1.57), (0.075, 0.672)))
    pca = sum(new_model.hagen_poiseuille(r, l, eta) for r, l in ((0.10, 1.00), (0.10, 4.72)))
    out("ACA path parallel PCA path (compare R_rest)", 1 / (1 / aca + 1 / pca), "mmHg s/mL", 2)
    out("node pressure P_N", m.PN_n, "mmHg", 2)
    out("flow per side q_ICA", m.q_n[:2].sum(), "mL/s", 2)

    sub("3.6 rigid skull and time scales")
    out("volumes at rest: blood, V_1, V_2", [m.V_n.sum() + m.V_vn, m.V10, m.V20], "mL", 2)
    out("ICP - P_3 if blood volume grows by 0.1 mL/s, R_23 x 0.1", m.R23 * 0.1, "mmHg", 2)
    lam = np.linalg.eigvals(limits.jacobian(m, Inputs())(0.0, m.initial_state()))
    tau = np.sort([-1.0 / l.real for l in lam if l.real < -1e-6])
    out("time constants of the model at rest (from the eigenvalues)", tau, "s", 3)
    out("number of zero eigenvalues (volumes that nothing depends on)", float(np.sum(np.abs(lam) < 1e-6)), "", 0)
    out("slowest / fastest", tau[-1] / tau[0], "", 0)


# ---- section 4: the algebraic equations --------------------------------------------------------------------------------
def linear_system(m, y, inp, t=0.0):
    """Matrix J and constant r0 of the five equations J z + r0 = 0, built as solve_algebraic() builds them."""
    C, e, R, wv = m._wall(y)
    at = dict(Pa=inp.Pa(t), Pvs=inp.Pvs(t), I=np.asarray(inp.infusion(t), float), occ=np.asarray(inp.occlusion(t), float))
    f = lambda z: m._flows(z, y, e, R, wv, at, True, True, True)[0]
    r0 = f(np.zeros(5))
    return np.column_stack([f(np.eye(5)[j]) - r0 for j in range(5)]), r0


def section4(m, runs):
    head("Section 4. The five algebraic equations at rest, J z = -r0")
    J, r0 = linear_system(m, m.initial_state(), Inputs())
    z = np.linalg.solve(J, -r0)
    names = ("node left", "node right", "capillary node", "ventricular walls", "SAS walls")
    table(["equation", "P_1", "P_2", "P_c", "P_N,L", "P_N,R", "= -r0"], [(n, *row, -c) for n, row, c in zip(names, J, r0)],
          [20, 12, 12, 12, 12, 12, 12], [None, 5, 5, 5, 5, 5, 5])
    out("solution P_1, P_2, P_c, P_N,L, P_N,R", z, "mmHg", 4)
    out("largest residual", np.max(np.abs(J @ z + r0)) * 1e12, "10^-12 mL/s", 2)
    sub("ICP as a weighted mean (equal sides): weights of P_3, of the arterial side, of the sinus")
    h = by_hand(m, m.initial_state(), 100.0, 40.0)
    out("1/R_23, 2 g G/(g + G), alpha", h["weights"], "mL/(s mmHg)", 5)
    out("in % of their sum", 100 * np.array(h["weights"]) / sum(h["weights"]), "%", 2)
    out("g, G", [h["g"], h["G"]], "mL/(s mmHg)", 5)
    out("E/G (mean P_k - P_2), P_a - E/G", [h["E"] / h["G"], 100 - h["E"] / h["G"]], "mmHg", 2)
    terms = [9.4722222 * h["weights"][0], h["weights"][1] * (100 - h["E"] / h["G"]), -h["q_vs"], h["q_f"], m.alpha * m.Pvs_n]
    out("numerator: spine, arteries, -outflow, production, sinus", terms, "mL/s", 3)
    out("its sum, sum of the weights, ICP", [sum(terms), sum(h["weights"]), sum(terms) / sum(h["weights"])], "mL/s, mL/(s mmHg), mmHg", 3)


# ---- section 5: the resting state ----------------------------------------------------------------------------------------
def section5(m, runs):
    """The chain of NewModel._calibrate() with the formulas written out again; G2 compares it with the model."""
    head("Section 5. The resting state, step by step (G2: compared with NewModel._calibrate())")
    Pa, Pvs, CBF, S1, alpha = 100.0, 6.0, 12.5, 550.0 / 86400.0, 0.11 / 60.0
    R12, Rvs1, Rpv, Pv1, kE = 160.0, 0.366, 0.880, -2.5, 0.077
    eta = 0.04 / 1333.22
    RICA, RMCA = 8 * eta * 13.15 / (np.pi * 0.205**4), 8 * eta * 7.25 / (np.pi * 0.14**4)
    d = {}

    def step(n, name, attr, formula, value, unit, digits=4):
        d[attr] = value
        v = ", ".join(f"{x:.{digits}f}" for x in np.atleast_1d(value))
        print(f"{n:>3}. {name:<34} {formula:<46} {v:>16}  {unit}")
        return value
    qm, qr = step(1, "flows q_n (MCA, rest)", "q_n", "0.30, 0.20 x 12.5", np.array([0.30, 0.20]) * CBF, "mL/s", 2)
    Cm, Cr = step(2, "compliances C_n", "C_n", "0.30, 0.20 x 0.200", np.array([0.30, 0.20]) * 0.200, "mL/mmHg", 3)
    P2 = step(3, "ICP = P_2", "P2_n", "P_vs + S_1/alpha", Pvs + S1 / alpha, "mmHg")
    P1 = step(4, "ventricles P_1", "P1_n", "P_2 + R_12 S_1", P2 + R12 * S1, "mmHg")
    Pv = step(5, "veins P_v", "Pv_n", "P_2 + R_vs1 CBF", P2 + Rvs1 * CBF, "mmHg")
    Pc = step(6, "capillaries P_c", "Pc_n", "P_v + R_pv CBF", Pv + Rpv * CBF, "mmHg")
    PN = step(7, "circle of Willis P_N", "PN_n", "P_a - R_ICA (q_m + q_r)", Pa - RICA * (qm + qr), "mmHg")
    Rm = step(8, "R_n of the MCA territory", ("R_n", 0), "(P_N - P_c)/q_m - R_MCA", (PN - Pc) / qm - RMCA, "mmHg s/mL")
    Pk = step(9, "arterioles P_k", "Pk_n", "P_c + q_m R_n,m / 2", Pc + qm * Rm / 2, "mmHg")
    Rr = step(10, "R_n of the rest", ("R_n", 1), "2 (P_k - P_c)/q_r", 2 * (Pk - Pc) / qr, "mmHg s/mL")
    step(11, "feeding resistance R_rest", "R_rest", "(P_N - P_k)/q_r - R_n,r / 2", (PN - Pk) / qr - Rr / 2, "mmHg s/mL")
    step(12, "arterial volumes V_n", "V_n", "C_n (P_k - P_2)", np.array([Cm, Cr]) * (Pk - P2), "mL")
    step(13, "venous law u_n", "u_n", "P_v - P_2 - P_v1", Pv - P2 - Pv1, "mmHg")
    Rf = step(14, "formation resistance R_f", "R_f", "(P_c - P_1)/S_1", (Pc - P1) / S1, "mmHg s/mL", 2)
    raw = (1.125 + 1.5 + 2.25) * np.exp(-0.6 * (P2 - 2.0)**0.6)
    step(15, "spinal scale s", "c_sp_scale", "1/(k_E P_2) / raw storage", 1 / (kE * P2) / raw, "")
    out("     raw storage, wanted storage 1/(k_E P_2)", [raw, 1 / (kE * P2)], "mL/mmHg")
    out("     R_ICA, R_MCA", [RICA, RMCA], "mmHg s/mL", 5)
    out("     production (P_c - P_1)/R_f", (Pc - P1) / Rf * DAY, "mL/day", 3)
    out("     short form (R_vs1 + R_pv) CBF / (R_f + R_12)", (Rvs1 + Rpv) * CBF / (Rf + R12) * DAY, "mL/day", 3)
    out("     Ursino's basal values: P_2, P_v, P_c, P_k", [9.5, 14.0, 25.0, 58.5], "mmHg", 1)
    worst = 0.0
    for attr, v in d.items():
        name, i = attr if isinstance(attr, tuple) else (attr, slice(0, 2))
        a = getattr(m, name)
        a = a[i] if np.ndim(a) else a
        worst = max(worst, float(np.max(np.abs(np.asarray(v) / a - 1))))
    rep.check("G2 resting chain by hand vs model, max rel. diff", worst, 0, 1e-12, "rel")
    y0 = m.initial_state()
    rep.check("G3 rest: max |dy/dt|", float(np.max(np.abs(m.rhs(0.0, y0, Inputs())))), 0, 1e-9, "")
    rep.check("G3 rest: residual of the 5 equations", m.solve_algebraic(0.0, y0, Inputs())["res"], 0, 1e-10, "mL/s")


# ---- section 6: one evaluation of the right-hand side ----------------------------------------------------------------------
def by_hand(m, y, Pa, PaCO2, Pvs=6.0, P_epi=2.0):
    """One evaluation of the right-hand side as a reader would do it (spec 3.5), for equal sides, no infusion, open arteries,
    walls that face the SAS only and the three switches in their normal position (veins collapsed, resorption and production on).
    Pairs are (MCA territory, rest). NewModel solves the same equations as one 5 x 5 system. Returns every intermediate value."""
    Cn, qn, Rn, Vn = m.C_n[:2], m.q_n[:2], m.R_n[:2], m.V_n[:2]
    V, Vv, (P3, P4, P5), x_aut, x_CO2 = y[0:2], y[4], y[7:10], y[10:12], y[14:16]
    # 1. walls: volumes -> compliance, transmural pressure, resistance
    x = x_CO2 - x_aut
    sat = np.where(x < 0, m.sat1, m.sat2)
    C = Cn * np.maximum(1 - sat + 2 * sat / (1 + np.exp(-x / (Cn * sat / 2))), m.C_min_frac)
    e, R = V / C, Rn * (Vn / V)**2
    wv = m.P_v1 + m.u_n * np.exp(m.k_ven * (Vv - m.V_vn))
    # 2. capillary pressure above ICP: mean of its neighbours, weighted by the conductances (two sides)
    pc = (2 * np.sum(e * 2 / R) + wv / m.R_pv) / (2 * np.sum(2 / R) + 1 / m.R_pv)
    # 3. all flows behind the arterioles; none of them needs ICP
    q, q_pv, q_vs, q_f = (e - pc) * 2 / R, (pc - wv) / m.R_pv, wv / m.R_vs1, pc / (m.R_f + m.R12)
    # 4. rigid skull: blood in - blood out + CSF produced - resorbed = CSF through the foramen magnum: one equation for ICP
    Gk, g = 1 / (np.array([m.R_MCA, m.R_rest]) + R / 2), 1 / m.R_ICA
    G, E = Gk.sum(), np.sum(Gk * e)
    weights = (1 / m.R23, 2 * g * G / (g + G), m.alpha)
    P2 = (P3 / m.R23 + 2 * g * (G * Pa - E) / (g + G) - q_vs + q_f + m.alpha * Pvs) / sum(weights)
    # 5. pressures and inflow
    P1, Pc, Pk, Pv = P2 + m.R12 * q_f, P2 + pc, P2 + e, P2 + wv
    PN = (g * Pa + G * P2 + E) / (g + G)
    q_in, q_ICA, q_c = (PN - Pk) * Gk, g * (Pa - PN), (e[1] - e[0]) / m.R_c
    F12, F23, F34, F45, F_out = q_f, (P2 - P3) / m.R23, (P3 - P4) / m.R34, (P4 - P5) / m.R45, m.alpha * (P2 - Pvs)
    # 6. derivatives
    Csp = [C0 * np.exp(-m.r_sp * abs(P - P_epi)**m.a_sp) for C0, P in ((m.C3C0, P3), (m.C4T0, P4), (m.C5L0, P5))]
    rel = q / qn - 1
    A = 1 / (1 + np.exp(-m.k_CO2 * (rel - m.b_CO2)))
    dV = q_in - q + q_c * np.array([1.0, -1.0])
    dx_aut = (-x_aut + m.G_aut * rel) / m.tau_aut
    dx_CO2 = (-x_CO2 + m.G_CO2 * A * np.log10(PaCO2 / m.PaCO2_n)) / m.tau_CO2
    dy = np.concatenate([dV, dV, [q_pv - q_vs, 0.0, F12 - F23 - F_out],
                         [(F23 - F34) / Csp[0], (F34 - F45) / Csp[1], F45 / Csp[2]], dx_aut, dx_aut, dx_CO2, dx_CO2])
    assert P2 >= Pvs and Pc > P1, "a switch is not in its normal position"
    return dict(x=x, C=C, e=e, R=R, wv=wv, pc=pc, q=q, q_pv=q_pv, q_vs=q_vs, q_f=q_f, G=G, E=E, g=g, weights=weights, P2=P2, P1=P1,
                Pc=Pc, Pk=Pk, Pv=Pv, PN=PN, q_in=q_in, q_ICA=q_ICA, q_c=q_c, F23=F23, F34=F34, F45=F45, F_out=F_out, rel=rel, A=A,
                Csp=Csp, Gk=Gk, dy=dy)


def section6(m, runs):
    head("Section 6. One evaluation of the right-hand side, three states (G4: compared with NewModel.rhs())")
    y0 = m.initial_state()
    r = runs["co2_5"]
    yc = r["y"][:, int(np.searchsorted(r["t"], 180.0))].copy()
    yc[2:4], yc[12:14], yc[16:18] = yc[0:2], yc[10:12], yc[14:16]         # the two sides of a run differ by about 1e-9 (solver tolerance)
    cases = [("(a) rest", y0, 100.0, 40.0, Inputs()), ("(b) P_a = 110", y0, 110.0, 40.0, Inputs(Pa=110.0)),
             ("(c) CO2, 60 s", yc, 100.0, 47.5, Inputs(PaCO2=47.5))]
    h = [by_hand(m, y, Pa, P) for _, y, Pa, P, _ in cases]
    f = [m.rhs(0.0, y, inp) for _, y, _, _, inp in cases]
    ys = [c[1] for c in cases]
    rows = [("state", None, None), ("V_mL", lambda k: ys[k][0], "mL"), ("V_rL", lambda k: ys[k][1], "mL"),
            ("V_v", lambda k: ys[k][4], "mL"), ("V_1", lambda k: ys[k][5], "mL"), ("V_2", lambda k: ys[k][6], "mL"),
            ("P_3", lambda k: ys[k][7], "mmHg"), ("P_4", lambda k: ys[k][8], "mmHg"), ("P_5", lambda k: ys[k][9], "mmHg"),
            ("x_aut (m)", lambda k: ys[k][10], ""), ("x_aut (r)", lambda k: ys[k][11], ""),
            ("x_CO2 (m)", lambda k: ys[k][14], ""), ("x_CO2 (r)", lambda k: ys[k][15], ""),
            ("1 walls", None, None)]
    two = lambda name, key, unit: [(f"{name} (m)", lambda k: h[k][key][0], unit), (f"{name} (r)", lambda k: h[k][key][1], unit)]
    one = lambda name, key, unit: [(name, lambda k: h[k][key], unit)]
    rows += two("x", "x", "") + two("C", "C", "mL/mmHg") + two("P_k - P_2", "e", "mmHg") + two("R", "R", "mmHg s/mL")
    rows += one("P_v - P_2", "wv", "mmHg") + [("2 capillary node", None, None)] + one("P_c - P_2", "pc", "mmHg")
    rows += [("3 flows behind the arterioles", None, None)] + two("q", "q", "mL/s") + one("q_pv", "q_pv", "mL/s")
    rows += one("q_vs", "q_vs", "mL/s") + [("q_f x 1000", lambda k: 1e3 * h[k]["q_f"], "mL/s"), ("4 rigid skull", None, None)]
    rows += two("G_k", "Gk", "mL/(s mmHg)") + one("G", "G", "mL/(s mmHg)") + one("E", "E", "mL/s")
    rows += [("W_a = 2 g G/(g + G)", lambda k: h[k]["weights"][1], "mL/(s mmHg)"), ("P_3/R_23", lambda k: ys[k][7] / m.R23, "mL/s"),
             ("W_a (P_a - E/G)", lambda k: h[k]["weights"][1] * (cases[k][2] - h[k]["E"] / h[k]["G"]), "mL/s"),
             ("numerator of ICP", lambda k: h[k]["P2"] * sum(h[k]["weights"]), "mL/s"),
             ("1/R_23 + W_a + alpha", lambda k: sum(h[k]["weights"]), "mL/(s mmHg)")] + one("ICP = P_2", "P2", "mmHg")
    rows += [("5 pressures and inflow", None, None)] + one("P_1", "P1", "mmHg") + one("P_c", "Pc", "mmHg") + two("P_k", "Pk", "mmHg")
    rows += one("P_v", "Pv", "mmHg") + one("P_N", "PN", "mmHg") + one("q_ICA (one side)", "q_ICA", "mL/s") + two("q_in", "q_in", "mL/s")
    rows += one("q_c", "q_c", "mL/s") + one("F_23", "F23", "mL/s") + one("F_34", "F34", "mL/s") + one("F_45", "F45", "mL/s")
    rows += [("F_out x 1000", lambda k: 1e3 * h[k]["F_out"], "mL/s"), ("6 derivatives (from rhs())", None, None)]
    names = ("dV_mL/dt", "dV_rL/dt", "dV_mR/dt", "dV_rR/dt", "dV_v/dt", "dV_1/dt", "dV_2/dt", "dP_3/dt", "dP_4/dt", "dP_5/dt",
             "dx_aut/dt (mL)", "dx_aut/dt (rL)", "dx_aut/dt (mR)", "dx_aut/dt (rR)", "dx_CO2/dt (mL)", "dx_CO2/dt (rL)",
             "dx_CO2/dt (mR)", "dx_CO2/dt (rR)")
    units = ["mL/s"] * 7 + ["mmHg/s"] * 3 + ["1/s"] * 8
    rows += [(n, (lambda k, j=j: f[k][j]), u) for j, (n, u) in enumerate(zip(names, units))]
    print(f"{'':<32}" + "".join(f"{c[0]:>18}" for c in cases))
    for name, fn, unit in rows:
        if fn is None:
            print(f"  {name}")
        else:
            v = [fn(k) for k in range(3)]
            print(f"{name:<32}" + "".join(f"{0.0 if abs(a) < 5e-10 else a:>18.6f}" for a in v) + f"  {unit}")
    out("blood entering the four arterial compartments, state (b)", 2 * (h[1]["q_in"].sum() - h[1]["q"].sum()), "mL/s", 3)
    out("ICP (b) - (a)", h[1]["P2"] - h[0]["P2"], "mmHg", 3)
    out("P_N (b) - (a)", h[1]["PN"] - h[0]["PN"], "mmHg", 3)
    out("largest change of a tissue flow q_k, (b) - (a)", float(np.max(np.abs(h[1]["q"] - h[0]["q"]))) * 1e9, "10^-9 mL/s", 3)
    out("ischemia factor A in state (c) (m)", h[2]["A"][0], "", 4)
    out("flow in state (c), q/q_n - 1 (m, r)", 100 * h[2]["rel"], "%", 2)
    out("C/C_n in state (c) (m, r)", h[2]["C"] / m.C_n[:2], "", 3)
    diff = max(float(np.max(np.abs(a["dy"] - b))) for a, b in zip(h, f))
    diffP = max(abs(a["P2"] - m.solve_algebraic(0.0, c[1], c[4])["P2"]) for a, c in zip(h, cases))
    rep.check("G4 evaluation by hand vs rhs(), 3 states, max |diff|", diff, 0, 1e-9, "")
    rep.check("G4 same: ICP", diffP, 0, 1e-9, "mmHg")

    sub("one small step from state (b): explicit Euler against the solver")
    rows = []
    for dt in (0.01, 0.1, 1.0):
        s = m.simulate(Inputs(Pa=110.0), dt, t_eval=[dt])
        y1 = y0 + dt * f[1]
        rows.append((dt, y1[0], s["Va"][0, 0], y1[7], s["P3"][0], s["ICP"][0]))
    table(["step [s]", "V_mL Euler", "V_mL solver", "P_3 Euler", "P_3 solver", "ICP solver"], rows, [10, 14, 14, 14, 14, 14], [2, 4, 4, 3, 3, 3])
    times = (0.1, 1.0, 3.0, 5.0, 10.0, 60.0, 600.0)
    s = m.simulate(Inputs(Pa=110.0), 600.0, t_eval=times)
    print("P_a = 110 held:")
    table(["t [s]", "CBF %", "x_aut (m)", "C/C_n (m)", "ICP"],
          [(t, 100 * (s["CBF"][j] / 12.5 - 1), s["x_aut"][j, 0], s["C"][j, 0] / m.C_n[0], s["ICP"][j]) for j, t in enumerate(times)],
          [8, 9, 11, 11, 9], [1, 1, 4, 3, 2])


# ---- section 7: the scenarios --------------------------------------------------------------------------------------------
def course(r, m, t_on, times, k=0):
    """The chain of one compartment and of the whole model at `times` [s] after t_on; changes against 1 s before t_on."""
    i0 = int(np.searchsorted(r["t"], t_on - 1.0))
    q = r["q_f"] if "q_f" in r else np.full(len(r["t"]), m.S1)
    print(f"{'t [s]':>7}{'x_CO2':>8}{'x_aut':>8}{'x':>9}{'C/Cn':>7}{'V/Vn':>7}{'R/Rn':>7}{'q/qn':>7} |{'CBF %':>7}{'art mL':>8}{'ven mL':>8}"
          f"{'CBV mL':>8}{'spine':>7}{'net CSF':>8}{'ICP':>7}{'prod %':>8}{'resorb %':>9}")
    for s in times:
        i = int(np.searchsorted(r["t"], t_on + s))
        v = r["Va"][i, k] / m.V_n[k]
        x1, x2 = r["x_CO2"][i, k], r["x_aut"][i, k]
        d = lambda key: r[key][i] - r[key][i0]
        print(f"{s:>7g}{x1:>8.4f}{x2:>8.4f}{x1 - x2:>+9.4f}{r['C'][i, k] / m.C_n[k]:>7.3f}{v:>7.3f}{v**-2:>7.3f}{r['q_k'][i, k] / m.q_n[k]:>7.3f} |"
              f"{100 * (r['CBF'][i] / r['CBF'][i0] - 1):>+7.1f}{d('Va_total'):>+8.2f}{d('Vv'):>+8.2f}{d('Vblood'):>+8.2f}{d('dVspinal'):>+7.2f}"
              f"{d('csf_net_in'):>+8.2f}{r['ICP'][i]:>7.2f}{100 * q[i] / m.S1:>8.1f}{100 * r['F_out'][i] / m.S1:>9.1f}")


def ends(name, r):
    """CBF, CBV and ICP at the end of an intervention, and the extremes of ICP."""
    i0, i1, i2 = r["marks"]
    q = lambda k: 100 * (r["q_k"][i1, k] / r["q_k"][i0, k] - 1)
    print(f"{name}: end of the intervention: CBF {100 * (r['CBF'][i1] / r['CBF'][i0] - 1):+.1f} %; flows mL, rL, mR, rR "
          f"{q(0):+.1f}, {q(1):+.1f}, {q(2):+.1f}, {q(3):+.1f} %;\n   CBV {chk.dcbv(r):+.2f} mL (arterial {r['Va_total'][i1] - r['Va_total'][i0]:+.2f}, "
          f"venous {r['Vv'][i1] - r['Vv'][i0]:+.2f}) = {r['CBV_pct'][i1]:+.1f} % of the placeholder 56 mL; spinal CSF "
          f"{r['dVspinal'][i1] - r['dVspinal'][i0]:+.2f} mL; v_MCA,L {100 * (r['v_MCA'][i1, 0] / r['v_MCA'][i0, 0] - 1):+.1f} %;\n   ICP max "
          f"{r['ICP'].max():.2f} (at {r['t'][np.argmax(r['ICP'])]:.0f} s), end of intervention {r['ICP'][i1]:.2f}, min {r['ICP'].min():.2f} "
          f"(at {r['t'][np.argmin(r['ICP'])]:.0f} s), end of run {r['ICP'][i2]:.2f} mmHg")


def section7(m, runs):
    mc = NewModel(csf_production="constant")
    head("Section 7. The scenarios (starts at 120 s; times after the start)")
    sub("7.1 CO2 step, 5 % CO2 = PaCO2 47.5 mmHg for 10 min (python run.py new --co2-5pct); compartment mL")
    r = runs["co2_5"]
    course(r, m, 120.0, (-1, 5, 10, 20, 30, 60, 120, 300, 599, 620, 660, 900, 1200, 1800))
    ends("5 % CO2", r)
    i1 = r["marks"][1]
    out("balance at the end: x_CO2, x_aut (m)", [r["x_CO2"][i1, 0], r["x_aut"][i1, 0]], "")
    out("CBF rise of the MCA territory (x_CO2 - x)/G_aut, and if x were 0", 100 * np.array([r["x_aut"][i1, 0], r["x_CO2"][i1, 0]]) / m.G_aut,
        "%", 1)
    r6 = runs["co2_60"]
    sub("CO2 60 mmHg for 10 min (python run.py new --co2)")
    course(r6, m, 120.0, (10, 60, 599))
    ends("60 mmHg", r6)
    print("PaCO2 held for 30 min:")
    table(["PaCO2", "CBF %", "CBV mL", "ICP"], [(p, 100 * h["CBF_end"], h["dCBV"], h["ICP_end"])
                                                for p, h in ((p, runs[f"pco2_{p:g}"]) for p in HELD_PCO2)], [10, 10, 10, 10], [1, 1, 2, 2])
    sub("5 % CO2 held for 50 min, filtration-driven and constant production (python run.py new --csf-production)")
    for name, rr, mm in (("filtration-driven", runs["co2_held"], m), ("constant", runs["co2_held_const"], mc)):
        print(name)
        course(rr, mm, 120.0, (600, 1800, 3000))
        out("   ICP max", rr["ICP"].max(), "mmHg", 2)
        out("   production at the end", chk.production(rr, mm)[-1] * DAY, "mL/day", 1)
        out("   steady ICP by the formula P_vs + S_1 c / alpha", m.Pvs_n + chk.steady_production(mm, rr["CBF"][-1]) / m.alpha, "mmHg", 2)
    out("steady ICP per 100 % of CBF, S_1/alpha", m.S1 / m.alpha, "mmHg", 2)

    sub("7.2 three inhalations of 3 min, 90 s of air, end-tidal shape (python run.py new --etco2)")
    for name, case, mm in (("filtration-driven", runs["etco2"], m), ("constant", runs["etco2_const"], mc)):
        e, t = case["r"], case["r"]["t"]
        v, on, off = chk._etco2_volumes(case), case["proto"].onsets, case["proto"].offsets
        imin = int(np.flatnonzero(t >= off[-1])[np.argmin(e["ICP"][t >= off[-1]])])
        print(name)
        rows = [(n, t[i], e["ICP"][i], 100 * (e["CBF"][i] / 12.5 - 1), v["arterial"][i] + v["venous"][i], v["cranial"][i], v["spinal"][i],
                 v["net_in"][i], 100 * chk.production(e, mm)[i] / mm.S1, 100 * e["F_out"][i] / mm.S1)
                for n, i in [(f"end of inhalation {k + 1}", int(np.searchsorted(t, x))) for k, x in enumerate(off)]
                + [("lowest ICP afterwards", imin), ("end of the run", len(t) - 1)]]
        table(["", "t [s]", "ICP", "CBF %", "blood", "cranial CSF", "spinal CSF", "net CSF", "prod %", "resorb %"], rows,
              [24, 9, 8, 8, 8, 13, 12, 9, 9, 10], [None, 1, 2, 1, 2, 2, 2, 2, 1, 1])
    met = runs["etco2"]["met"]
    out("CBF: time to 90 % of the rise, cycle 1", met["CBF"][0]["rest"]["t90"], "s", 1)
    out("CBF left over from cycle 1 when inhalation 2 starts", 100 * met["CBF"][1]["residual"], "% of the rise", 1)
    out("shortest possible: tau_CO2 ln 5", m.tau_CO2 * np.log(5), "s", 0)

    sub("7.3 lumbar infusion test, 1.5 mL/min for 10 min (python run.py new --lit)")
    r = runs["lit"]
    course(r, m, 120.0, (-1, 10, 60, 120, 300, 599, 660, 900, 1800, 3000))
    ends("LIT", r)
    i0, i1 = r["marks"][0], r["marks"][1]
    out("infused during 10 min", np.trapezoid(r["I_total"][:i1 + 1], r["t"][:i1 + 1]), "mL", 2)
    out("resorbed above production", -(r["csf_net_in"][i1] - r["csf_net_in"][i0]) + np.trapezoid(r["I_total"][:i1 + 1], r["t"][:i1 + 1]), "mL", 2)
    out("plateau: simulated, formula P_vs + (S_1 c + I)/alpha", [r["plateau_sim"], r["plateau"]], "mmHg", 2)
    out("plateau with constant production", runs["lit_const"]["plateau_sim"], "mmHg", 2)
    out("lumbar - cranial pressure P_5 - P_2 at the end of the infusion", r["P5"][i1] - r["P2"][i1], "mmHg", 3)
    out("perfusion pressure P_a - ICP: rest, end of the infusion", [100 - r["ICP"][i0], 100 - r["ICP"][i1]], "mmHg", 1)

    sub("7.4 left MCA occluded for 30 min (python run.py new --stroke)")
    r = runs["mca"]
    course(r, m, 120.0, (-1, 5, 10, 30, 60, 300, 1799, 1810, 1830, 1860, 2100, 2999))
    ends("MCA occlusion", r)
    i0, i1 = r["marks"][0], r["marks"][1]
    out("pressures P_mL, P_rL, P_c at the end", [r["Pk"][i1, 0], r["Pk"][i1, 1], r["Pc"][i1]], "mmHg", 2)
    out("inflow through the MCA, through R_c, tissue flow (mL)", [r["q_in"][i1, 0], r["q_c"][i1, 0], r["q_k"][i1, 0]], "mL/s", 3)
    out("resistance R_mL at the end: R/R_n, value", [(m.V_n[0] / r["Va"][i1, 0])**2, m.R_n[0] * (m.V_n[0] / r["Va"][i1, 0])**2], "-, mmHg s/mL", 2)
    out("tissue flow of the territory", 100 * r["q_k"][i1, 0] / r["q_k"][i0, 0], "% of rest", 1)
    out("steady ICP P_vs + S_1 c / alpha", m.Pvs_n + chk.steady_production(m, r["CBF"][i1]) / m.alpha, "mmHg", 2)
    i2 = int(np.argmax(r["q_k"][:, 0]))
    out("after reopening: largest flow of the territory, at (after reopening)", [r["q_k"][i2, 0] / m.q_n[0], r["t"][i2] - 1920.0], "x rest, s", 2)
    out("ICP at the end with constant production", runs["mca_const"]["ICP"][runs["mca_const"]["marks"][1]], "mmHg", 2)

    low = min(float(np.min(x["C"] / m.C_n)) for x in (runs["co2_5"], runs["co2_60"], runs["lit"], runs["mca"], runs["ica"], runs["etco2"]["r"]))
    out("smallest C/C_n in all scenario runs (floor: C_min_frac)", [low, m.C_min_frac], "", 3)

    sub("7.5 left ICA occluded for 30 min, NOT validated (python run.py new --ica --cross)")
    r = runs["ica"]
    ends("ICA occlusion", r)
    i0, i1 = r["marks"][0], r["marks"][1]
    out("node pressures P_N,L, P_N,R", r["PN"][i1], "mmHg", 2)
    out("flow through R_com from right to left", (r["PN"][i1, 1] - r["PN"][i1, 0]) / m.R_com, "mL/s", 2)
    out("flow in the left hemisphere", 100 * r["q_k"][i1, :2].sum() / m.q_n[:2].sum(), "% of rest", 1)

    sub("cross-checks with the source codes (python run.py new --cross): new model, source code")
    q = Report()
    urs, new = chk.test_cross_stroke(q, runs["mca"])
    van = chk.test_cross_lit(q, runs["lit"])
    more = chk.test_cross_more(q, m, runs["co2_5"], runs["lit"], runs["ica"], van)
    out("MCA occlusion: flow of the territory", [100 * new["res"], 100 * urs["res"]], "% of rest", 1)
    out("MCA occlusion: total CBF", [100 * new["dCBF"], 100 * urs["dCBF"]], "%", 1)
    out("MCA occlusion: Ursino's ICP before, after", urs["icp"], "mmHg", 2)
    out("5 % CO2: total CBF", 100 * np.array(more["co2"][:2]), "%", 1)
    out("P_a 100 -> 80: total CBF", 100 * np.array(more["pa"][:2]), "%", 1)
    out("60 mmHg: MCA flow", [100 * runs["co2_60"]["rise_new"], 100 * runs["co2_60"]["rise_ursino"]], "%", 1)
    ica = more["ica"]
    out("ICA occlusion: total CBF", 100 * np.array(ica["dq"]), "%", 1)
    out("ICA occlusion: MCA_L territory", 100 * np.array(ica["mca"]), "%", 1)
    out("ICA occlusion: rest_L", 100 * np.array(ica["rest"]), "%", 1)
    out("ICA occlusion, Ursino: ACA_L, PCA_L", 100 * ica["urs_districts"][1:], "%", 1)
    out("LIT plateau (Vanek code)", [runs["lit"]["plateau_sim"], van["plateau"]], "mmHg", 2)
    out("LIT rise after 10 min (Vanek code)", [van["rise_new"], van["rise"]], "mmHg", 2)
    out("LIT rise after 5 min (Vanek code, its P_b = 10)", more["lit"][:2], "mmHg", 2)


def section8(m, runs):
    head("Section 8. Outputs and options")
    r = runs["co2_5"]
    i0, i1, _ = r["marks"]
    out("v_MCA at rest", runs["rest"]["v_MCA"][0, 0], "cm/s", 1)
    out("r_MCA at rest, at 5 % CO2", [r["r_MCA"][i0, 0], r["r_MCA"][i1, 0]], "cm", 5)
    out("5 % CO2: v_MCA, flow of the MCA territory", [100 * (r["v_MCA"][i1, 0] / r["v_MCA"][i0, 0] - 1), 100 * (r["q_k"][i1, 0] / m.q_n[0] - 1)], "%", 1)
    out("placeholder for the total CBV: 4 mL per 100 g x 1400 g of brain", m.CBV_total_n, "mL", 0)
    out("5 % CO2: CBV_pct", r["CBV_pct"][i1], "% of 56 mL", 1)
    out("the same change in % of 40 mL and of 70 mL", [100 * chk.dcbv(r) / 40, 100 * chk.dcbv(r) / 70], "%", 1)


# ---- the long studies (--all) --------------------------------------------------------------------------------------------
def section_sweeps(m, runs):
    head("Section 7.6 What the CSF production depends on (python run.py new --production-sweeps)")
    _, res = sweeps.run_all()
    print("in % of rest; autoregulation working | blocked")
    print(f"{'':<38}{'value':>8} |" + 2 * f"{'prod %':>8}{'CBF %':>8}{'ICP':>8}{'':>2}")
    for kind in sweeps.KINDS:
        for v in sweeps.grid(kind, m):
            print(f"{sweeps.KINDS[kind][0]:<38}{v:>8.2f} |" + " |".join(
                f"{100 * r['prod']:>8.1f}{100 * r['CBF']:>8.1f}{r['ICP']:>8.2f}" for r in (res[(kind, v, s)] for s in ("working", "blocked"))))
    out("largest error of the general formula, all runs", max(100 * abs(r["prod"] - sweeps.formula(m, r)) for r in res.values()), "points", 3)
    out("number of runs", len(res), "", 0)

    sub("Where dilation is exhausted: steady state, one of P_a and ICP changed (C in the MCA territory, ceiling 1.4 C_n)")
    rows = []
    for kind, values in (("Pa", (100, 95, 90, 85, 80, 75, 70)), ("ICP", (15, 20, 25, 30, 35, 40))):
        z = None
        for v in values:
            o = sweeps.steady_state(m, z0=z, **{kind: float(v)})
            z = o["z"]
            x = -m.G_aut * (z[5] / m.q_n[0] - 1)                                            # Eq. 5 in a steady state
            c = (1 - m.sat2) + 2 * m.sat2 / (1 + np.exp(-x / (m.C_n[0] * m.sat2 / 2)))        # Eq. 7, x > 0
            pa = v if kind == "Pa" else m.Pa_n
            rows.append((float(pa), o["ICP"], pa - o["ICP"], c, 100 * (o["CBF"] - 1)))
    table(("P_a", "ICP", "P_a - ICP", "C/C_n", "CBF [%]"), rows, digits=(0, 2, 2, 3, 1))


def section_limits(m, runs):
    head("Section 7.7 Limits of validity (python run.py new --limits)")
    results, thresholds = limits.run_all()
    for kind, sw in limits.SWEEPS.items():
        for law in sw[5]:
            limits.print_sweep(kind, law, results, thresholds)
    limits.print_summary(limits.summary_rows(results, thresholds))
    out("number of runs", len(results), "", 0)
    head("Section 7.7 Limits, second part (python run.py new --limits-extra)")
    results, thresholds = limits.run_all(limits.EXTRA, extra_keys=limits.extra_keys())
    for kind in limits.EXTRA:
        limits.print_extra_sweep(kind, results)
    limits.print_summary(limits.summary_rows(results, thresholds, limits.EXTRA), spec="7.25")
    out("number of runs", len(results), "", 0)


def _onset(k):
    return chk.onset_metrics(NewModel(kC_scale=k))


def _outputs(parameter):
    return chk.quick_outputs(NewModel(**parameter))


def section8_long(m, runs):
    head("Section 8. Width of the S-curve (python run.py new --options) and fit of an infusion test (python run.py new --fit)")
    _one_thread_per_worker()
    scales = (1.0, 3.0, 10.0, 30.0)
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = [(k, *(100 * np.array(r))) for k, r in zip(scales, pool.map(_onset, scales))]
    table(["kC_scale", "onset at 10 s %", "CBF rise 60 mmHg %", "CBF fall P_a 80 %"], rows, [10, 18, 21, 20], [0, 0, 1, 1])
    f1, noisy, _ = chk.test_fit(Report())
    names = "R_out [mmHg min/mL], spinal scale, P_0 [mmHg]"
    err = lambda f: [100 * (f["theta"][0] / chk.LIT_TRUTH[0] - 1), 100 * (f["theta"][1] / chk.LIT_TRUTH[1] - 1), f["theta"][2] - chk.LIT_TRUTH[2]]
    out("synthetic infusion test, truth", chk.LIT_TRUTH, names, 1)
    out("fit without noise", f1["theta"], names, 3)
    out("fit without noise, error", err(f1), "%, %, mmHg", 2)
    out(f"noise 0.3 mmHg, {len(noisy)} seeds: largest error", np.max(np.abs([err(f) for f in noisy]), axis=0), "%, %, mmHg", 2)


def section9(m, runs):
    head("Section 9. Sensitivity (python run.py new --params) and the cardiac pulse of ICP (python run.py new --calibrate)")
    print("S = relative change of the CBV change / relative change of the parameter (+-20 %, the model re-calibrates its rest)")
    names, step = chk.SA_PARAMS, 0.2
    _one_thread_per_worker()
    with ProcessPoolExecutor(WORKERS) as pool:
        base, *res = pool.map(_outputs, [{}] + [{n: getattr(m, n) * (1 + s * step)} for n in names for s in (-1, 1)])
    keys = ("CO2", "LIT", "stroke")
    out("CBV change: 5 % CO2, LIT, MCA occlusion (15 min)", [base[k] for k in keys], "mL", 2)
    table(["parameter", "5 % CO2", "LIT", "MCA occlusion"],
          [(n, *((res[2 * i + 1][k] - res[2 * i][k]) / (2 * step * base[k]) for k in keys)) for i, n in enumerate(names)], [14, 10, 9, 16],
          [None, 2, 2, 2])
    if os.path.exists(chk.ZBYSEK_DATA):
        v = chk.run_recording(m, chk.ZBYSEK_DATA)
        out("peak-to-peak: arterial pressure, ICP model, ICP data file", [v["Pa_pp"], v["icp_mod_pp"], v["icp_rec_pp"]], "mmHg", 2)
    else:
        print("the data file for the pulse is not part of the repository")


# ---- checks of the guide -----------------------------------------------------------------------------------------------
def check_guide(path, printed, m):
    """G1: names of the code that the glossary (section 2) does not mention in `code` style. G6: numbers of the guide that no printed
    number rounds to. Not compared: code, references (sections, equations, tables, pages, dates, labels of sources), indices, powers of ten."""
    text = Path(path).read_text(encoding="utf-8")
    gloss = text[text.index("\n## 2."):text.index("\n## 3.")]
    known = {w for span in re.findall(r"`([^`]+)`", gloss) for w in re.findall(r"[A-Za-z_]\w*", span)}
    missing = sorted({k for names in names_of_the_code(m).values() for k in names} - known)
    rep.check("G1 names of the code missing in the glossary", float(len(missing)), 0, 0, "")
    body = re.sub(r"```.*?```", " ", text, flags=re.S)
    for pat in (r"`[^`]*`", r"\]\([^)]*\)", r"(?m)^#+ [\d.]+", r"(?m)^\s*\d+\. ", r"§+\s*[\d.]+(?:[–-]§?[\d.]+)?(?:, [\d.]+\d)*", r"\\tag\{[^}]*\}",
                r"(?:[Ss]ections?|Eqs?\.|Equations?|Tables?|Tab\.|pp?\.|Fig\.|Step|step|Question|chapter|Check)\s*\(?[\d.]+[a-z]?\)?(?:(?:–|-|, | and | or )\(?[\d.]+\d*\)?)*",
                r"\bT[A-Z]?\d{2}\s+\d[\d–, ]*", r"\d{1,2}\s(?:Oct|Nov|Dec|Jan|Apr|April)\w*(?:\s20\d\d)?", r"\b(?:19|20)\d\d\b",
                r"[_^]\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", r"[_^][0-9A-Za-z]", r"\\[a-zA-Z]+", r"\b[A-Z][A-Za-z]*\d+\b", r"CO2|\(\d\)|\b\d×\d\b"):
        body = re.sub(pat, " ", body)
    number = r"(?<![\w.])\d+(?:[  ,]\d{3})*(?:\.\d+)?"
    clean = lambda s: re.sub(r"[  ,]", "", s)
    values = np.array(sorted({float(x) for x in re.findall(r"\d+(?:\.\d+)?(?:e[-+]?\d+)?", printed)}))
    lost = []
    for n, line in enumerate(body.split("\n"), start=1):
        for tok in re.findall(number, line):
            s = clean(tok)
            d = len(s.split(".")[1]) if "." in s else 0
            if np.min(np.abs(values - float(s))) > 0.5 * 10.0**-d * (1 + 1e-6):
                lost.append((n, tok))
    rep.check("G6 numbers of the guide that were not printed", float(len(lost)), 0, 0, "")
    if missing:
        print("\nG1 missing in the glossary: " + ", ".join(missing))
    if lost:
        print("\nG6 not printed (number, near line): " + ", ".join(f"{t} ({n})" for n, t in lost))


class Tee(io.StringIO):
    """Collects what is printed and passes it on."""

    def write(self, s):
        sys.__stdout__.write(s)
        return super().write(s)


FAST = {"2": section2, "3": section3, "4": section4, "5": section5, "6": section6, "7": section7, "8": section8}
LONG = {"7.6": section_sweeps, "7.7": section_limits, "8.long": section8_long, "9": section9}
NEEDS = {"6": ["co2_5"], "7": [*RUNS, *(f"{n}_const" for n in CONSTANT), *(f"pco2_{p:g}" for p in HELD_PCO2)], "8": ["rest", "co2_5"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--section", help="comma-separated: " + ", ".join([*FAST, *LONG]))
    ap.add_argument("--all", action="store_true", help="also the long studies")
    ap.add_argument("--check", metavar="GUIDE", help="compare the guide with the code and with the printed numbers")
    ap.add_argument("--numbers", metavar="FILE", nargs="+", help="with --check: output saved before, instead of running")
    a = ap.parse_args()
    t0, m, tee = time.time(), NewModel(), Tee()
    if a.numbers:
        printed = "\n".join(Path(f).read_text(encoding="utf-8") for f in a.numbers)
    else:
        parts = a.section.split(",") if a.section else [*FAST, *(LONG if a.all else ())]
        with contextlib.redirect_stdout(tee):
            runs = scenario_runs(sorted({n for p in parts for n in NEEDS.get(p, ())}))
            for p in parts:
                {**FAST, **LONG}[p](m, runs)
        printed = tee.getvalue()
    if a.check:
        check_guide(a.check, printed, m)
    n_fail = rep.show() if rep.rows else 0
    print(f"run time {time.time() - t0:.0f} s")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
