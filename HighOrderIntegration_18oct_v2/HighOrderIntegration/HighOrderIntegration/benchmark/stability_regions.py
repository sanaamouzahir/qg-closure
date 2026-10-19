"""benchmark/stability_regions.py — linear stability of every figure scheme on the split test equation
        u' = lambda_L u + lambda_N u,   z_L = h lambda_L,  z_N = h lambda_N,   the scheme told L = lambda_L, N(u) = lambda_N u,
computed from the COEFFICIENTS (no runs): rho(z_L, z_N) = max_i |zeta_i| of the characteristic polynomial (multistep) or
|R(z_L, z_N)| (one-step). Stable where rho <= 1. The tableaus are read from the integrator classes, so a change there
changes the figure; tests/test_campaign.py checks each function against ONE STEP of the actual class on Linear2.

Conventions (PLOT_CONVENTIONS_TEST.md §1): ARK3-NI is not a row of F-S — on this test equation the split is exact, so
Newton on the stiff term changes nothing and its region is ARK3's. EXPRB43 uses the exact Jacobian: exact on a linear
problem, so its region is the half-plane Re(z_L + z_N) <= 0 by construction."""
import numpy as np
from ..integrators.sanaa.coefficients import HEM3
from ..integrators.competitors import ARK3, ROS3P, SDIRK3

def _pv(c, x): return sum(ci * x ** i for i, ci in enumerate(c))

def maxroot_poly(coefs):
    """coefs: list of arrays (highest degree first, broadcastable) -> max |root| per point (batched companion matrices)"""
    a = np.stack([np.broadcast_to(c, np.broadcast(*coefs).shape) for c in coefs], -1).astype(complex); d = a.shape[-1] - 1
    C = np.zeros(a.shape[:-1] + (d, d), complex); C[..., 1:, :-1] = np.eye(d - 1)
    C[..., 0, :] = -a[..., 1:] / a[..., :1]
    return np.abs(np.linalg.eigvals(C)).max(-1)

# ---------------- the schemes ----------------
def sanaa5(x, s):
    """three-step order-5 member (theory/stability_scan_hem3.py): [E - s EW1 - s (x + s) EWd] z^3 - [P + s EW0] z^2 - s EWm1 z - s EWm2"""
    E, P, EW1, EW0, EWd = (np.array(HEM3[k]) for k in ('E', 'P', 'EW1', 'EW0', 'EWd')); EWm1, EWm2 = HEM3['EWm1'][0], HEM3['EWm2'][0]
    o = np.ones_like(s)
    return maxroot_poly([_pv(E, x) - s * _pv(EW1, x) - s * (x + s) * _pv(EWd, x), -(_pv(P, x) + s * _pv(EW0, x)), -s * EWm1 * o, -s * EWm2 * o])

def ark3(x, s):
    """ARS(3,4,3), implicit in z_L (frozen), explicit in z_N; tableau from the class"""
    g, AI, AE, b = ARK3.g, ARK3.AI, ARK3.AE, ARK3.b; U = [np.ones_like(s)]
    for i in range(1, 4):
        rhs = 1 + sum(AE[i][j] * s * U[j] for j in range(i)) + sum(AI[i][j] * x * U[j] for j in range(1, i)); U.append(rhs / (1 - g * x))
    return np.abs(1 + sum(b[i] * (s + x) * U[i] for i in range(4)))

def _phis(z):
    ez = np.exp(z); p1 = (ez - 1) / z; p2 = (ez - 1 - z) / z ** 2; p3 = (ez - 1 - z - z ** 2 / 2) / z ** 3; return ez, p1, p2, p3

def etdrk4(x, s):
    """Krogstad ETDRK4-B as in competitors/exponential.py, exact phi, N = z_N u"""
    e0h, p1h, p2h, _ = _phis(x / 2); e0, p1, p2, p3 = _phis(x); Nn = s * np.ones_like(x)
    a = e0h + 0.5 * p1h * Nn; Na = s * a; b = a + p2h * (Na - Nn); Nb = s * b
    c = e0 + p1 * Nn + 2 * p2 * (Nb - Nn); Nc = s * c
    return np.abs(e0 + (p1 - 3 * p2 + 4 * p3) * Nn + 2 * (p2 - 2 * p3) * (Na + Nb) + (4 * p3 - p2) * Nc)

def exprb43(x, s):
    """exact Jacobian -> exact on the linear test: rho = |exp(z_L + z_N)|"""
    with np.errstate(over="ignore"): return np.abs(np.exp(x + s))

def ros3p(x, s):
    """Lang–Verwer ROS3P on u' = z u (no split: full Jacobian); tableau from the class"""
    z = x + s; g, a, cc, b = ROS3P.g, ROS3P.a, ROS3P.cc, ROS3P.b; K = []
    for i in range(3):
        Ui = 1 + sum(a[i][j] * K[j] for j in range(i)); rhs = z * Ui + sum(cc[i][j] * K[j] for j in range(i)); K.append(rhs / (1 / g - z))
    return np.abs(1 + sum(b[i] * K[i] for i in range(3)))

def sdirk3(x, s):
    """Alexander SDIRK3 on u' = z u (no split); tableau from the class"""
    z = x + s; g = SDIRK3.g; b1 = -(6 * g * g - 16 * g + 1) / 4; b2 = (6 * g * g - 20 * g + 5) / 4
    A = [[g, 0, 0], [(1 - g) / 2, g, 0], [b1, b2, g]]; F = []
    for i in range(3):
        base = 1 + sum(A[i][j] * F[j] for j in range(i)); U = base / (1 - g * z); F.append(z * U)
    return np.abs(1 + b1 * F[0] + b2 * F[1] + g * F[2])

def bdf4(x, s):
    """BDF4 on u' = z u: (25/12 - z) zeta^4 - 4 zeta^3 + 3 zeta^2 - 4/3 zeta + 1/4 (Hairer–Wanner, Vol. II, §V.1)"""
    z = x + s; o = np.ones_like(z); return maxroot_poly([25 / 12 - z, -4 * o, 3 * o, -4 / 3 * o, 0.25 * o])

def ssprk3(x, s):
    """SSPRK3 on u' = z u: R(z) = 1 + z + z^2/2 + z^3/6"""
    z = x + s; return np.abs(1 + z + z ** 2 / 2 + z ** 3 / 6)

REGION = {'SANAA5-ML': sanaa5, 'ARK3': ark3, 'ETDRK4': etdrk4, 'EXPRB43': exprb43, 'ROS3P': ros3p, 'SDIRK3': sdirk3, 'BDF4': bdf4, 'SSPRK3': ssprk3}
ALIASES = {'ARK3-NI': 'ARK3', 'rHEM3': 'SANAA5-ML', 'SANAA5-ML-clean': 'SANAA5-ML', 'SANAA5-VS': 'SANAA5-ML'}

def rho(name, zL, zN):
    """max |zeta| on arrays of z_N for one z_L (real or complex); name may be an alias"""
    f = REGION[ALIASES.get(name, name)]; zN = np.asarray(zN, complex); x = np.full_like(zN, zL, dtype=complex)
    return f(x, zN)

def window(zL, n_re=401, n_im=802, re_fac=2.0, im_fac=4.0):
    """the F-S window of a column: Re z_N in [-2|z_L|, 2|z_L|], Im z_N in [-4|z_L|, 4|z_L|] (absolute ticks)"""
    a = abs(zL); re = np.linspace(-re_fac * a, re_fac * a, n_re); im = np.linspace(-im_fac * a, im_fac * a, n_im)
    R, I = np.meshgrid(re, im); return re, im, R + 1j * I

def axis_extents(name, zL, n=4000):
    """companion-table numbers: the largest |z_N| = t such that every scanned point of [0, t] on the negative real axis
    (resp. the imaginary axis) is stable, scanning t in [0, 8|z_L|] (z_N = 0 included). 0.0 when the scheme is already
    unstable at z_N = 0; inf when the whole scan is stable (read: stable at least up to 8|z_L|). NaN rho counts as
    unstable (as in the F-S fill)."""
    a = abs(zL); t = np.linspace(0, 8 * a, n)
    r_neg = rho(name, zL, -t + 0j); r_im = rho(name, zL, 1j * t)
    def largest_stable(r):
        bad = np.nonzero(~(r <= 1 + 1e-9))[0]                    # ~(<=) puts NaN with the unstable points
        if not bad.size: return float('inf')
        return float(t[bad[0] - 1]) if bad[0] > 0 else 0.0
    return largest_stable(r_neg), largest_stable(r_im)
