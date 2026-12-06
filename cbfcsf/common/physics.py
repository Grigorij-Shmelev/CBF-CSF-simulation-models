"""Physical laws used by more than one model."""
import numpy as np


def hagen_poiseuille(r, l, eta):
    """Hagen-Poiseuille resistance [mmHg s/mL] of a vessel of radius r and length l [cm]; eta: viscosity [mmHg s]."""
    return 8.0 * eta * l / (np.pi * r**4)


def wall_compliance(C0, r, a, dP):
    """Non-linear compliance of a wall between two spaces (Vanek, Stepanik): C0 exp(-r |dP|^a); dP: pressure difference."""
    return C0 * np.exp(-r * (abs(dP)**a))


def wall_volume(C0, r, a, dP):
    """Volume of the wall law C = C0 exp(-r |dP|^a) relative to dP = 0, in closed form (spec 7.27):
    V(dP) = sign(dP) C0/a r^(-1/a) Gamma(1/a) P(1/a, r |dP|^a), P = regularized lower incomplete gamma function;
    dV/d(dP) = C. Exact also where dP crosses 0, where |dP|^a has a cusp and a quadrature rule loses accuracy."""
    import numpy as np
    from scipy.special import gamma, gammainc
    return np.sign(dP) * C0 / a * r ** (-1.0 / a) * gamma(1.0 / a) * gammainc(1.0 / a, r * np.abs(dP) ** a)
