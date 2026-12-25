"""Physical laws used by more than one model: vessel resistance and the non-linear wall between two spaces."""
import numpy as np


def hagen_poiseuille(r, l, eta):
    """Hagen-Poiseuille: R = 8 eta l / (pi r^4) [mmHg s/mL], the resistance of a rigid tube to laminar flow.
    r, l: radius and length [cm]; eta: viscosity [mmHg s] (blood: 0.04 Poise / 1333.22 = 3.0e-5 mmHg s).
    New model: R_ICA and R_MCA (spec 3.4, P8)."""
    return 8.0 * eta * l / (np.pi * r**4)


def wall_compliance(C0, r, a, dP):
    """Non-linear wall between two spaces: C = C0 exp(-r |dP|^a) [mL/mmHg] (Vanek 2015, Eq. 5.2.2; Stepanik; spec 3.2.3).
    dP: pressure difference across the wall [mmHg]; C0: compliance at dP = 0 [mL/mmHg]; r [mmHg^-a] and a [-]: the wall gets
    stiffer the further it is pushed out of its middle position. New model: the three spinal walls."""
    return C0 * np.exp(-r * (abs(dP)**a))


def wall_volume(C0, r, a, dP):
    """Volume [mL] behind the wall law C = C0 exp(-r |dP|^a) relative to dP = 0, in closed form (spec 7.27):
    V(dP) = integral of C from 0 to dP = sign(dP) C0/a r^(-1/a) Gamma(1/a) P(1/a, r |dP|^a),
    P = regularized lower incomplete gamma function; units as in wall_compliance();
    dV/d(dP) = C. Exact also where dP crosses 0, where |dP|^a has a cusp and a quadrature rule loses accuracy."""
    import numpy as np
    from scipy.special import gamma, gammainc
    return np.sign(dP) * C0 / a * r ** (-1.0 / a) * gamma(1.0 / a) * gammainc(1.0 / a, r * np.abs(dP) ** a)
