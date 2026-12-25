"""
new_model.py -- the new 0D (lumped-parameter) model of cerebral blood volume and CSF dynamics.

In words: blood enters through a lumped circle of Willis, passes 4 arterial compartments that regulate their own width, and leaves
through 1 shared venous compartment. CSF is produced in the ventricles, flows to the cranial subarachnoid space (SAS) and is
resorbed there or pushed into the elastic spinal canal. The skull is rigid: every mL of additional blood displaces one mL of
cranial CSF, and the intracranial pressure (ICP = P_2) takes, at every instant, the value that makes this balance hold.

Description: NEW_MODEL.md (variables: section 2, equations: section 3, parameters with sources: section 3.7).
Specification: docs/specification.md (equations: section 3.5, parameters: section 4, tests and results: section 7).
Sources of the physics: Ursino & Giannessi 2010 (blood walls, autoregulation, CO2, collapsible veins, form of the CSF production),
Vanek 2015 / Stepanik (CSF chain, resorption, spinal walls).

Structure
    4 arterial compartments: mL, rL, mR, rR  (m = MCA territory, r = rest of brain; L/R = side)
    1 shared venous compartment
    5 CSF compartments: 1 ventricles, 2 cranial SAS, 3 cervical, 4 thoracic, 5 lumbar
    brain volume constant (it does not appear in the equations), skull rigid

States (18)
    y[0:4]   V_a   arterial stressed volumes [mL]      (mL, rL, mR, rR)
    y[4]     V_v   venous stressed volume [mL]
    y[5:7]   V_1, V_2  cranial CSF volumes [mL]
    y[7:10]  P_3, P_4, P_5  spinal CSF pressures [mmHg]
    y[10:14] x_aut  autoregulation state
    y[14:18] x_CO2  CO2 reactivity state

Algebraic unknowns, solved at every call (spec 3.5.6)
    z = [P_1, P_2, P_c, P_N,L, P_N,R]

One evaluation of the right-hand side
    _wall()             volumes and control states -> compliance, transmural pressure and resistance of the blood walls
    solve_algebraic()   5 linear equations (nodes L and R, capillaries, two rigid-skull conditions) -> z
    _flows()            pressures -> flows -> volume rates
    rhs()               volume rates, spinal pressures and control states -> dy/dt
simulate() integrates rhs(); observe() computes all outputs from the states.

CSF production (spec 7.19, 7.34): filtration-driven by default (csf_production="ursino"), q_f = max(0, (P_c - P_1) / R_f),
adapted from Ursino & Giannessi (2010, Eq. 2): P_1 instead of their P_ic, and R_f calibrated so that q_f = S_1 at rest.
csf_production="constant" gives the constant rate S_1. Both have the same resting state.

Units: mmHg, mL, s.
"""

import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.special import expit

from cbfcsf.common.physics import hagen_poiseuille, wall_compliance, wall_volume


NAMES = ("mL", "rL", "mR", "rR")             # order of the arterial compartments everywhere
CSF_PRODUCTION = ("constant", "ursino")     # laws of the option csf_production (spec 7.19)
URSINO_R_F = 2.38e3                          # Ursino & Giannessi 2010, Table 1: CSF formation resistance [mmHg s/mL]
# The next two describe the order of NAMES; no code uses them.
SIDE = np.array([0, 0, 1, 1])        # node index of each arterial compartment (0 = left, 1 = right)
IS_MCA = np.array([True, False, True, False])     # True = MCA territory


# ----------------------------------------------------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------------------------------------------------
class Inputs:
    """What acts on the model from outside (spec 5). A number means a constant, a function is evaluated at time t [s].
    Defaults = resting values. Units: see the comments below.
    Note: the model's resting state is computed for its own parameter Pvs_n (6 mmHg). A model built with another
    Pvs_n must be run with Inputs(Pvs=m.Pvs_n), otherwise it does not start in equilibrium (lit_curve() does this)."""

    def __init__(self, Pa=100.0, PaCO2=40.0, Pvs=6.0, PC=2.0, PT=2.0, PL=2.0, infusion=None, occlusion=None):
        self.Pa = self._fn(Pa)            # arterial input pressure (AIF) [mmHg]
        self.PaCO2 = self._fn(PaCO2)      # arterial CO2 pressure [mmHg]
        self.Pvs = self._fn(Pvs)          # dural sinus pressure [mmHg]
        self.PC = self._fn(PC)            # cervical epidural pressure [mmHg]
        self.PT = self._fn(PT)            # thoracic epidural pressure [mmHg]
        self.PL = self._fn(PL)            # lumbar epidural pressure [mmHg]
        # infusion(t) -> 5 rates [mL/s] into CSF compartments 1..5
        self.infusion = infusion if infusion is not None else (lambda t: np.zeros(5))
        # occlusion(t) -> multipliers of (R_MCA,L, R_MCA,R, R_ICA,L, R_ICA,R); 1 = open
        self.occlusion = occlusion if occlusion is not None else (lambda t: np.ones(4))

    @staticmethod
    def _fn(v):
        """A number becomes a constant function of time; a function stays as it is."""
        return v if callable(v) else (lambda t, _v=float(v): _v)

    @staticmethod
    def ddt(f, t, h=1e-4):
        """df/dt by a central difference over 2h [s]: (f(t + h) - f(t - h)) / 2h. For the epidural pressures in rhs()."""
        return (f(t + h) - f(t - h)) / (2.0 * h)


# ----------------------------------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------------------------------
class NewModel:
    """The new 0D model (spec 3.5). Parameters: spec 4, with unit and source next to each value in __init__().

        m = NewModel()                              default
        m = NewModel(csf_production="constant")     every attribute set in __init__() can be overridden by name; the resting
                                                    state is computed afterwards from the new values
        m = NewModel.vanek_values()                 Vanek's raw spinal compliances
        r = m.simulate(Inputs(PaCO2=47.5), 600.0)   one run; r is the dict described in observe()

    phi_a, phi_v: share of an arterial / venous wall that faces the SAS (the rest faces the ventricles).
    R_com: resistance between the left and the right node of the circle of Willis [mmHg s/mL].
    c_sp_scale: factor on the three spinal compliances; None = computed, so that the storage at rest is 1 / (k_E ICP).
    k_E: elastance coefficient of Ursino & Giannessi [1/mL], used only for that factor."""

    def __init__(self, phi_a=1.0, phi_v=1.0, R_com=15.0, c_sp_scale=None, k_E=0.077, **overrides):
        # ---- Known: Ursino & Giannessi 2010, Table 1 -------------------------------------------------------------
        self.tau_aut, self.G_aut = 20.0, 0.9                    # autoregulation: time constant [s], gain
        self.tau_CO2, self.G_CO2 = 40.0, 4.0                    # CO2 reactivity: time constant [s], gain
        self.sat1, self.sat2 = 7.0, 0.4                         # limits of C(x): constriction, dilation (C <= 1.4 C_n)
        self.k_CO2, self.b_CO2, self.PaCO2_n = 15.0, -0.5, 40.0     # loss of CO2 reactivity in ischemia; normal PaCO2 [mmHg]
        #                                                         (the paper prints b_CO2 = +0.5 outside the bracket, spec 4.1)
        self.R_pv, self.R_vs1 = 0.880, 0.366                    # capillaries -> veins, veins -> sinus [mmHg s/mL]
        self.k_ven, self.P_v1 = 0.155, -2.5                     # venous wall: exponent [1/mL], offset [mmHg]
        self.Pvs_n = 6.0                                        # dural sinus pressure at rest [mmHg]
        self.q_n_total = 12.5                                   # CBF at rest [mL/s]
        self.C_n_total = 0.200                                  # arterial compliance at rest, whole brain [mL/mmHg]
        self.w = np.array([0.30, 0.20, 0.30, 0.20])          # territory weights (MCA; ACA2 + PCA2)
        eta = 0.04 / 1333.22                                    # blood viscosity, Poise -> mmHg s
        self.R_ICA = hagen_poiseuille(0.205, 13.15, eta)        # 0.569 mmHg s/mL (r = 0.205 cm, l = 13.15 cm)
        self.R_MCA = hagen_poiseuille(0.14, 7.25, eta)          # 1.44 mmHg s/mL (r = 0.14 cm, l = 7.25 cm)
        self.Pc_target = 25.0                                   # basal capillary pressure (Ursino p. 962), for comparison; not used
        self.R_c = 1.0 / (1.0 / 105.0 + 1.0 / 120.0)            # MCA <-> rest anastomosis: R_c,am || R_c,pm = 56

        # ---- Known: Vanek 2015 Tab. 6.2.1 / Stepanik MATLAB CSF_defSettings.m ------------------------------------
        self.R12, self.R23, self.R34, self.R45 = 160.0, 0.30, 0.40, 0.30     # between the CSF compartments [mmHg s/mL]
        self.C3C0, self.C4T0, self.C5L0 = 1.125, 1.500, 2.250   # spinal walls at zero pressure difference [mL/mmHg]
        self.a_sp, self.r_sp = 0.6, 0.6                         # spinal wall exponents (MATLAB only, spec 4.4)
        self.S1 = 550.0 / 86400.0                               # CSF production [mL/s]
        self.alpha = 0.11 / 60.0                                # resorption conductance [mL/(s mmHg)]
        self.V10, self.V20 = 30.0, 90.0                         # initial cranial CSF volumes [mL]
        self.P_epi_n = 2.0                                      # mean epidural pressure [mmHg]

        # ---- Unknown, start values (spec 4.4) --------------------------------------------------------------------
        self.phi_a, self.phi_v = phi_a, phi_v                   # share of a blood wall that faces the SAS. Fixed
        #                                                         at 1 (decision 10 Nov, spec 7.6); kept as a test knob
        self.R_com = R_com                                      # left-right communicating resistance (ACoA: 14.9)
        self.V_vn = 4.5                                         # venous stressed volume at rest [mL] (Ursino: 4-5)
        self.C_min_frac = 0.05                                  # bound C_k >= C_min_frac * C_n,k (default P11)
        self.Pa_n = 100.0                                       # arterial pressure at rest [mmHg] (Ursino p. 962)
        self.k_E = k_E                                          # Ursino's elastance coefficient [1/mL], storage target only

        # Switchable options (spec 7.10, 7.19)
        self.kC_scale = 1.0        # width of the C(x) sigmoid relative to Ursino's. 1 = Ursino
        self.csf_production = "ursino"     # CSF production: "ursino" = filtration-driven (default since 23 Dec 2026,
        #                                    provisional, spec 7.34), "constant" = S1
        # Outputs (spec 7.10)
        self.CBV_total_n = 56.0    # total CBV at rest [mL]. PLACEHOLDER: 4 mL/100 g x 1400 g, not from the project sources
        self.r_MCA_n, self.k_MCA = 0.14, 12.0   # MCA radius at rest [cm] and rigidity (Ursino Table 1, Eq. 20)

        # Parameter overrides for sensitivity studies (spec 7.8), applied before the resting state is computed
        for name, value in overrides.items():
            if not hasattr(self, name):
                raise AttributeError(f"unknown parameter {name}")
            setattr(self, name, value)
        if self.csf_production not in CSF_PRODUCTION:
            raise ValueError(f"csf_production must be one of {CSF_PRODUCTION}, not {self.csf_production!r}")

        self._calibrate()

        # Spinal compliance scale (spec 7.5, 7.6). Default: scale Vanek's three values by one factor so that the
        # storage at rest equals Ursino's 1/(k_E * ICP) (Table 1, k_E = 0.077 /mL). Vanek's own model had extra
        # storage in its venous walls (C1b, C2b), which do not exist here. c_sp_scale=1 gives Vanek's raw values.
        if c_sp_scale is None:
            c_sp_scale = 1.0 / (k_E * self.P2_n) / self.storage_at_rest()
        self.c_sp_scale = c_sp_scale
        self.C3C0, self.C4T0, self.C5L0 = (c_sp_scale * c for c in (self.C3C0, self.C4T0, self.C5L0))

    # ------------------------------------------------------------------------------------------------------------------
    def _calibrate(self):
        """Resting state (spec 4.2). Four conditions fix every pressure, resistance and volume at rest: P_a = Pa_n, each compartment
        carries its basal flow, no blood crosses between compartments (P_m = P_r), CSF production = resorption. For phi = 1:
            q_n = w CBF_n                         C_n = w C_n,total
            P_2 = P_vs + S1 / alpha               P_1 = P_2 + R12 S1
            P_v = P_2 + R_vs1 CBF_n               P_c = P_v + R_pv CBF_n              P_N = P_a - R_ICA (q_m + q_r)
            R_n,m = (P_N - P_c) / q_m - R_MCA     P_k = P_c + q_m R_n,m / 2
            R_n,r = 2 (P_k - P_c) / q_r           R_rest = (P_N - P_k) / q_r - R_n,r / 2
            V_n = C_n (P_k - P_2)                 u_n = P_v - P_2 - P_v1              R_f = (P_c - P_1) / S1
        Pressures [mmHg], flows [mL/s], resistances [mmHg s/mL], compliances [mL/mmHg], volumes [mL]."""
        self.q_n = self.w * self.q_n_total
        self.C_n = self.w * self.C_n_total
        q_side = self.q_n[0] + self.q_n[1]

        self.P2_n = self.Pvs_n + self.S1 / self.alpha                    # production = resorption
        self.P1_n = self.P2_n + self.R12 * self.S1                       # F12 = S1
        self.Pout_a_n = self.phi_a * self.P2_n + (1 - self.phi_a) * self.P1_n
        self.Pout_v_n = self.phi_v * self.P2_n + (1 - self.phi_v) * self.P1_n
        self.Pv_n = max(self.Pout_v_n, self.Pvs_n) + self.q_n_total * self.R_vs1
        self.Pc_n = self.Pv_n + self.q_n_total * self.R_pv
        self.PN_n = self.Pa_n - self.R_ICA * q_side

        R_n_m = (self.PN_n - self.Pc_n) / self.q_n[0] - self.R_MCA       # MCA branch: P_N -> P_c at q_n,m
        self.Pk_n = self.Pc_n + self.q_n[0] * R_n_m / 2.0                # arterial compartment pressure
        R_n_r = 2.0 * (self.Pk_n - self.Pc_n) / self.q_n[1]              # P_r = P_m at rest
        self.R_rest = (self.PN_n - self.Pk_n) / self.q_n[1] - R_n_r / 2.0
        self.R_n = np.array([R_n_m, R_n_r, R_n_m, R_n_r])

        self.V_n = self.C_n * (self.Pk_n - self.Pout_a_n)                # arterial stressed volumes at rest
        self.u_n = self.Pv_n - self.Pout_v_n - self.P_v1                 # venous law reference
        if self.csf_production == "ursino":
            # Filtration-driven production with the ventricular pressure P_1 (Ursino: P_ic); q_f = S1 at rest, resting state
            # unchanged.
            # The produced CSF is not taken from the capillary node (spec 7.19, choice b), as for constant production.
            self.R_f = (self.Pc_n - self.P1_n) / self.S1

    def storage_at_rest(self):
        """Storage at rest [mL/mmHg], the sum of the three spinal wall compliances at rest (spec 7.6-7.7):
        (C_3C0 + C_4T0 + C_5L0) exp(-r_sp |P_2 - P_epi|^a_sp). It is the only place where displaced CSF can go quickly."""
        u = self.P2_n - self.P_epi_n
        return wall_compliance(self.C3C0 + self.C4T0 + self.C5L0, self.r_sp, self.a_sp, u)

    @classmethod
    def vanek_values(cls, **kw):
        """Variant with Vanek's raw spinal compliances (no scaling)."""
        return cls(c_sp_scale=1.0, **kw)

    def initial_state(self):
        """State vector at rest (spec 3.5.2): V_n, V_vn, V10, V20 [mL], spinal pressures = ICP [mmHg], control states 0."""
        y0 = np.zeros(18)
        y0[0:4] = self.V_n
        y0[4] = self.V_vn
        y0[5], y0[6] = self.V10, self.V20
        y0[7:10] = self.P2_n          # no CSF flow along the spine at rest
        return y0

    # ------------------------------------------------------------------------------------------------------------------
    def _wall(self, y):
        """Blood walls for the state y (spec 3.5.3; Ursino & Giannessi 2010, Eq. 11-12 integrated, 24-26). Returns C, e, R, wv:
            C  = C_n [(1 - sat) + 2 sat / (1 + exp(-x / k_C))]     compliance [mL/mmHg], >= C_min_frac C_n
                 x = x_CO2 - x_aut (> 0 dilates, < 0 constricts), sat = sat1 for x < 0, sat2 for x > 0,
                 k_C = C_n sat / 2 * kC_scale (for kC_scale = 1 the slope dC/dx at x = 0 is 1)
            e  = P_k - P_out,a = V_k / C                           transmural pressure of the arteries [mmHg]
            R  = R_n (V_n / V_k)^2                                 resistance [mmHg s/mL] (Poiseuille: R ~ 1/r^4 ~ 1/V^2)
            wv = P_v - P_out,v = P_v1 + u_n exp(k_ven (V_v - V_vn))    transmural pressure of the veins [mmHg]
        Arterial volumes below 1e-6 mL are replaced by 1e-6 mL, to protect the divisions."""
        Va = np.maximum(y[0:4], 1e-6)
        x = y[14:18] - y[10:14]                                          # x_CO2 - x_aut
        sat = np.where(x < 0, self.sat1, self.sat2)
        kC = self.C_n * sat / 2.0 * self.kC_scale
        C = self.C_n * np.maximum((1.0 - sat) + 2.0 * sat * expit(x / kC), self.C_min_frac)
        e = Va / C                                                       # P_k - P_out,a
        R = self.R_n * (self.V_n / Va) ** 2
        wv = self.P_v1 + self.u_n * np.exp(self.k_ven * (y[4] - self.V_vn))   # P_v - P_out,v
        return C, e, R, wv

    def _flows(self, z, y, e, R, wv, inp_t, collapse, resorb, produce=True):
        """Flows [mL/s] for trial values z = (P_1, P_2, P_c, P_N,L, P_N,R) [mmHg], and the residuals of the 5 algebraic equations
        (spec 3.5.4-3.5.6). Returns (residuals, dict of pressures, flows and volume rates).
            P_out = phi P_2 + (1 - phi) P_1       P_k = P_out,a + e                    P_v = P_out,v + wv
            q_in = (P_N - P_k) / (R_feed + R/2)   R_feed = R_MCA (m) or R_rest (r)     q_k = (P_k - P_c) / (R/2)
            q_c = +-(P_r - P_m) / R_c             q_pv = (P_c - P_v) / R_pv            q_ICA = (P_a - P_N) / R_ICA
            q_vs = (P_v - P_out,v) / R_vs1        (veins collapsed at their end; if not: P_vs instead of P_out,v)
            F12 = (P_1 - P_2) / R12               F23 = (P_2 - P_3) / R23              F_out = alpha (P_2 - P_vs) or 0
            q_f = (P_c - P_1) / R_f or 0          (constant production: S1)
            dV_k = q_in - q_k + q_c               dV_v = q_pv - q_vs
            dV_1 = q_f - F12 + I_1                dV_2 = F12 - F23 - F_out + I_2
        Residuals: blood balance of node L, node R and the capillary node; rigid skull at the ventricular and at the SAS walls
        (the CSF volume gained behind a wall = the blood volume lost in front of it). collapse, resorb and produce choose the
        branch of q_vs, F_out and q_f; for fixed choices everything is affine in z. occ multiplies R_MCA and R_ICA."""
        P1, P2, Pc, PNL, PNR = z
        Pa, Pvs, I, occ = inp_t["Pa"], inp_t["Pvs"], inp_t["I"], inp_t["occ"]
        Pout_a = self.phi_a * P2 + (1 - self.phi_a) * P1
        Pout_v = self.phi_v * P2 + (1 - self.phi_v) * P1
        Pk = Pout_a + e
        Pv = Pout_v + wv
        PN = np.array([PNL, PNL, PNR, PNR])
        R_feed = np.array([self.R_MCA * occ[0], self.R_rest, self.R_MCA * occ[1], self.R_rest])
        q_in = (PN - Pk) / (R_feed + R / 2.0)
        q_k = (Pk - Pc) / (R / 2.0)
        q_cL = (e[1] - e[0]) / self.R_c                                  # rest -> MCA, left
        q_cR = (e[3] - e[2]) / self.R_c
        q_c = np.array([q_cL, -q_cL, q_cR, -q_cR])
        q_pv = (Pc - Pv) / self.R_pv
        q_vs = (Pv - (Pout_v if collapse else Pvs)) / self.R_vs1          # Starling resistor (Ursino Eq. 10)
        F12 = (P1 - P2) / self.R12
        F23 = (P2 - y[7]) / self.R23
        F_out = self.alpha * (P2 - Pvs) if resorb else 0.0
        if self.csf_production == "ursino":                              # spec 7.19
            q_f = (Pc - P1) / self.R_f if produce else 0.0
        else:
            q_f = self.S1
        q_ICA = np.array([(Pa - PNL) / (self.R_ICA * occ[2]), (Pa - PNR) / (self.R_ICA * occ[3])])

        dVa = q_in - q_k + q_c
        dVv = q_pv - q_vs
        dV1 = -F12 + q_f + I[0]
        dV2 = F12 - F23 - F_out + I[1]
        res = np.array([
            q_ICA[0] + (PNR - PNL) / self.R_com - q_in[0] - q_in[1],     # node L
            q_ICA[1] + (PNL - PNR) / self.R_com - q_in[2] - q_in[3],     # node R
            q_k.sum() - q_pv,                                            # capillary node
            dV1 + (1 - self.phi_a) * dVa.sum() + (1 - self.phi_v) * dVv,  # rigid skull, ventricular walls
            dV2 + self.phi_a * dVa.sum() + self.phi_v * dVv,             # rigid skull, SAS walls
        ])
        out = dict(P1=P1, P2=P2, Pc=Pc, PNL=PNL, PNR=PNR, Pk=Pk, Pv=Pv, Pout_v=Pout_v, q_in=q_in, q_k=q_k, q_c=q_c,
                   q_pv=q_pv, q_vs=q_vs, q_ICA=q_ICA, F12=F12, F23=F23, F_out=F_out, q_f=q_f,
                   dVa=dVa, dVv=dVv, dV1=dV1, dV2=dV2)
        return res, out

    def solve_algebraic(self, t, y, inp):
        """Pressures and flows at one instant from the state y (spec 3.5.6).
        For fixed switches the residuals of _flows() are r(z) = J z + r(0). Column j of J is r(unit vector j) - r(0), and
        z = -J^-1 r(0). The first solve assumes the normal case: veins collapsed at their end (P_out,v >= P_vs), resorption on
        (P_2 > P_vs), production on (P_c > P_1). If the solution contradicts one of the three, that switch is changed and the
        system solved again, at most 4 solves in all; if the switches still change then, the last solution is returned.
        Returns the dict of _flows() plus C [mL/mmHg], R [mmHg s/mL] and res, the largest residual [mL/s]."""
        C, e, R, wv = self._wall(y)
        inp_t = dict(Pa=inp.Pa(t), Pvs=inp.Pvs(t), I=np.asarray(inp.infusion(t), float),
                     occ=np.asarray(inp.occlusion(t), float))
        collapse, resorb, produce = True, True, True
        ursino = self.csf_production == "ursino"
        zero = np.zeros(5)
        for _ in range(4):
            r0, _o = self._flows(zero, y, e, R, wv, inp_t, collapse, resorb, produce)
            J = np.empty((5, 5))
            for j in range(5):
                ej = zero.copy(); ej[j] = 1.0
                J[:, j] = self._flows(ej, y, e, R, wv, inp_t, collapse, resorb, produce)[0] - r0
            z = np.linalg.solve(J, -r0)
            res, out = self._flows(z, y, e, R, wv, inp_t, collapse, resorb, produce)
            c_new = out["Pout_v"] >= inp_t["Pvs"]
            r_new = out["P2"] > inp_t["Pvs"]
            p_new = out["Pc"] > out["P1"] if ursino else True                # production switch (spec 7.19)
            if c_new == collapse and r_new == resorb and p_new == produce:
                break
            collapse, resorb, produce = c_new, r_new, p_new
        out["C"] = C
        out["R"] = R
        out["res"] = float(np.max(np.abs(res)))
        return out

    # ------------------------------------------------------------------------------------------------------------------
    def rhs(self, t, y, inp):
        """dy/dt of the 18 states (spec 3.5.5).
            blood and cranial CSF volumes [mL/s]: the rates dV of solve_algebraic()
            spinal pressures [mmHg/s] (Vanek Eq. 5.2.7), i = 3, 4, 5:
                dP_i/dt = dP_epi,i/dt + (inflow - outflow + I_i) / C_i,   C_i = C_i0 exp(-r_sp |P_i - P_epi,i|^a_sp)
            control states [1/s] (Ursino & Giannessi 2010, Eq. 21-23), rel = (q_k - q_n) / q_n:
                dx_aut/dt = (-x_aut + G_aut rel) / tau_aut
                dx_CO2/dt = (-x_CO2 + G_CO2 A log10(PaCO2 / PaCO2_n)) / tau_CO2,   A = 1 / (1 + exp(-k_CO2 (rel - b_CO2)))
        V_1 and V_2 are carried along for the volume balance; nothing on the right-hand side depends on them."""
        o = self.solve_algebraic(t, y, inp)
        I = np.asarray(inp.infusion(t), float)
        dy = np.zeros(18)
        dy[0:4] = o["dVa"]
        dy[4] = o["dVv"]
        dy[5], dy[6] = o["dV1"], o["dV2"]

        # spinal CSF (Vanek Eq. 5.2.7), walls C = C0 exp(-r |dP|^a)
        P3, P4, P5 = y[7], y[8], y[9]
        F34 = (P3 - P4) / self.R34
        F45 = (P4 - P5) / self.R45
        for i, (P, C0, f, net) in enumerate((
                (P3, self.C3C0, inp.PC, o["F23"] - F34 + I[2]),
                (P4, self.C4T0, inp.PT, F34 - F45 + I[3]),
                (P5, self.C5L0, inp.PL, F45 + I[4]))):
            C = wall_compliance(C0, self.r_sp, self.a_sp, P - f(t))
            dy[7 + i] = Inputs.ddt(f, t) + net / C

        # control (Ursino Eq. 21-23)
        rel = (o["q_k"] - self.q_n) / self.q_n
        dy[10:14] = (-y[10:14] + self.G_aut * rel) / self.tau_aut
        A = expit(self.k_CO2 * (rel - self.b_CO2))
        dy[14:18] = (-y[14:18] + self.G_CO2 * A * np.log10(max(inp.PaCO2(t), 1e-3) / self.PaCO2_n)) / self.tau_CO2
        return dy

    def simulate(self, inp, t_end, y0=None, t_eval=None, max_step=np.inf, rtol=1e-7, atol=1e-9):
        """One run from t = 0 to t_end [s]; returns the outputs of observe().
        inp: Inputs. y0: start state (default: rest). t_eval: output times [s] (default: the steps of the solver).
        Solver: Radau (implicit), because the time constants reach from 0.05 s to 12 min at rest. max_step [s] must stay below
        the length of the shortest event of the input, otherwise the solver can step over it."""
        y0 = self.initial_state() if y0 is None else y0
        sol = solve_ivp(lambda t, y: self.rhs(t, y, inp), (0.0, t_end), y0, method="Radau",
                        t_eval=t_eval, max_step=max_step, rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(sol.message)
        return self.observe(sol.t, sol.y, inp)

    def observe(self, t, Y, inp):
        """Outputs of a run from its states Y (18 x len(t)) at the times t [s] (spec 3.5.7, 7.10, 7.27).
        The algebraic unknowns are solved again at every time. Returns a dict of arrays with time along the first axis (except
        y, the states, 18 x len(t), and Vblood0, one number). Columns of compartments: mL, rL, mR, rR; of sides: L, R.
            pressures [mmHg]   ICP = P2, P1, P3, P4, P5, Pc, Pv, Pk (4), PN (2)
            flows [mL/s]       CBF = sum of q_k, q_k (4), q_in (4), q_c (4), q_ICA (2), q_vs, F23, F_out, I_total (infusion),
                               q_f (only with filtration-driven production)
            volumes [mL]       Va (4), Va_total, Vv, Vblood = Va_total + Vv (stressed blood volume), Vblood0 (at rest), V1, V2,
                               Vcranial = Vblood + V1 + V2 (must stay constant), dVspinal (change of the spinal CSF volume),
                               dVcsf (change of all CSF) and csf_net_in (integral of production + infusion - resorption),
                               which must agree
            others             CBV_pct [%] of the placeholder CBV_total_n; r_MCA (2) [cm] and v_MCA (2) [cm/s] (Ursino &
                               Giannessi 2010, Eq. 19-20); C (4) [mL/mmHg]; x_aut (4), x_CO2 (4); res [mL/s]; t [s]; y"""
        ursino = self.csf_production == "ursino"
        keys = ("P1", "P2", "Pc", "Pv", "q_vs", "F_out", "F23", "res") + (("q_f",) if ursino else ())
        r = {k: np.empty(len(t)) for k in keys}
        r.update(Pk=np.empty((len(t), 4)), q_k=np.empty((len(t), 4)), C=np.empty((len(t), 4)),
                 q_ICA=np.empty((len(t), 2)), q_c=np.empty((len(t), 4)), q_in=np.empty((len(t), 4)),
                 PN=np.empty((len(t), 2)))
        for i, ti in enumerate(t):
            o = self.solve_algebraic(ti, Y[:, i], inp)
            for k in keys:
                r[k][i] = o[k]
            for k in ("Pk", "q_k", "C", "q_ICA", "q_c", "q_in"):
                r[k][i] = o[k]
            r["PN"][i] = (o["PNL"], o["PNR"])
        r.update(t=t, y=Y, Va=Y[0:4].T, Vv=Y[4], V1=Y[5], V2=Y[6], P3=Y[7], P4=Y[8], P5=Y[9],
                 x_aut=Y[10:14].T, x_CO2=Y[14:18].T)
        r["ICP"] = r["P2"]
        r["CBF"] = r["q_k"].sum(axis=1)
        r["Va_total"] = r["Va"].sum(axis=1)
        r["Vblood"] = r["Va_total"] + r["Vv"]                # stressed blood volume (CBV minus unstressed part)
        r["Vcranial"] = r["Vblood"] + r["V1"] + r["V2"]      # must stay constant (rigid skull)
        # Outputs of spec 7.10. CBV in percent of the (placeholder) total CBV at rest.
        r["Vblood0"] = self.V_n.sum() + self.V_vn
        r["CBV_pct"] = 100.0 * (r["Vblood"] - r["Vblood0"]) / self.CBV_total_n
        # MCA velocity, Ursino Eq. 19-20 with the transmural pressure (P_N - ICP) of the MCA inlet
        x_p = np.clip((r["PN"] - r["P2"][:, None]) / (self.PN_n - self.P2_n), 1e-6, None)
        r["r_MCA"] = self.r_MCA_n * (np.log(x_p) / self.k_MCA + 1.0)
        r["v_MCA"] = r["q_in"][:, [0, 2]] / (np.pi * r["r_MCA"] ** 2)      # [cm/s], columns: left, right
        # Spinal CSF volume: dV = C(u) du with u = P_i - P_epidural, so the volume is a function of u alone.
        # Integrate the wall law (Gauss-Legendre) instead of integrating flows on the output grid, which loses volume at
        # abrupt events. The rule is exact to round-off away from u = 0, but |u|^a has a cusp at 0: where the interval
        # [u_0, u] reaches within 0.5 mmHg of 0 (or crosses it) the closed-form volume is used instead (spec 7.27).
        xi, wi = np.polynomial.legendre.leggauss(32)
        r["dVspinal"] = np.zeros(len(t))
        for P, C0, f in ((r["P3"], self.C3C0, inp.PC), (r["P4"], self.C4T0, inp.PT), (r["P5"], self.C5L0, inp.PL)):
            u = P - np.array([f(ti) for ti in t])
            half = (u - u[0]) / 2.0
            nodes = u[0] + half[:, None] * (xi[None, :] + 1.0)
            dv = half * (wall_compliance(C0, self.r_sp, self.a_sp, nodes) @ wi)
            near = (u * u[0] <= 0.0) | (np.minimum(np.abs(u), abs(u[0])) < 0.5)
            if np.any(near):
                dv[near] = (wall_volume(C0, self.r_sp, self.a_sp, u[near])
                            - wall_volume(C0, self.r_sp, self.a_sp, u[0]))
            r["dVspinal"] += dv
        I = np.array([np.asarray(inp.infusion(ti), float) for ti in t])
        r["I_total"] = I.sum(axis=1)
        r["dVcsf"] = (r["V1"] + r["V2"]) - (r["V1"][0] + r["V2"][0]) + r["dVspinal"]
        production = r["q_f"] if ursino else self.S1                     # spec 7.19
        r["csf_net_in"] = cumulative_trapezoid(production + r["I_total"] - r["F_out"], t, initial=0.0)
        return r
