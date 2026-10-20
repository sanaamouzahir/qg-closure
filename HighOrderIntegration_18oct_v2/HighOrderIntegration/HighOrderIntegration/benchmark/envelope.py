"""benchmark/envelope.py — the convective contraction envelope of SANAA-5's functional corrections (R13 additions, Sanaa
19 Oct night; theory: scratchpad INVESTIGATION_cfl_envelope.md section 1).
Correction map u <- E(X)^-1 [ r + h EW1(X) N(u) + h^2 EWd(X) Ndot(u) ] (HEM3 coefficients, integrators/sanaa/coefficients.py).
Frozen-coefficient Fourier symbols: diff2 z_L = -4 D sin^2(th/2), D = h kappa/dx^2; upw5 z_N = -C F(th)(1 - e^{-i th}),
C = h |a|/dx (a = u for Burgers F3/F4, the prescribed a(x, t) for F6). Contraction factor
    q(C, D) = max_th |z_N| |W1(z_L) + Wd(z_L) (z_L + z_N)|,   W1 = EW1/E, Wd = EWd/E;
    q_loc = max over the reference trajectory (NSAMPLE times in [0, T]) and over x of q(C(x), D(x)).
q_loc >= 1: the corrections cannot contract (explicit convection outside the envelope). dt_cap: the step at which q_loc = 1
(bisection in log h; the dashed cap line on the F-D figure for F3/F4/F6). Defined only for diff2 + upw5 (the symbols
above); any other discretisation returns None (never guessed)."""
import math, numpy as np
from ..integrators.sanaa.coefficients import HEM3

NSAMPLE = 17
TH = np.linspace(1e-4, np.pi, 513)
_F = (2 * np.exp(-2j * TH) - 13 * np.exp(-1j * TH) + 47 + 27 * np.exp(1j * TH) - 3 * np.exp(2j * TH)) / 60
S_UP = _F * (1 - np.exp(-1j * TH))            # z_N = -C S_UP (upw5)
S_DF = -4 * np.sin(TH / 2) ** 2               # z_L = D S_DF (diff2)
def _pv(c, x): return sum(ci * x ** i for i, ci in enumerate(c))
_E, _EW1, _EWd = HEM3['E'], HEM3['EW1'], HEM3['EWd']
CONVECTIVE = ('F3', 'F4', 'F6')

def q_points(C, D):
    """q for arrays C, D (one value per point: max over th)"""
    C = np.asarray(C, float)[:, None]; D = np.asarray(D, float)[:, None]
    x = D * S_DF[None, :]; zN = -C * S_UP[None, :]; Ex = _pv(_E, x)
    return np.abs(zN * (_pv(_EW1, x) / Ex + _pv(_EWd, x) / Ex * (x + zN))).max(axis=1)

def applies(eq):
    return getattr(eq, 'family', None) in CONVECTIVE and getattr(eq, 'diff_order', None) == 2 and getattr(eq, 'conv', None) == 'upw5'

def _speed(eq, u, t):
    if eq.family == 'F6': return np.abs(eq.a_face(t))
    return np.abs(u)

def _fields(eq):
    """per sampled reference time: (|a|/dx, kappa/dx^2) arrays (cached on the equation; h-independent)"""
    key = ('_qloc_fields', float(eq.T))
    cache = eq.__dict__.setdefault('_envelope_cache', {})
    if key not in cache:
        out = []
        for t in np.linspace(0.0, eq.T, NSAMPLE):
            u = np.real(eq.ref_at(t)); out.append((_speed(eq, u, t) / eq.dx, np.real(eq.diffusivity(u)) / eq.dx ** 2))
        cache[key] = out
    return cache[key]

def q_loc(eq, h):
    """max over the sampled reference and x of q(h |a|/dx, h kappa/dx^2); None when the theory does not apply"""
    if not applies(eq): return None
    return float(max(q_points(h * s, h * k).max() for s, k in _fields(eq)))

def dt_cap(eq, hi=None):
    """the step h with q_loc(h) = 1 (bisection on log h, 30 halvings of the bracket); None when the theory does not apply"""
    if not applies(eq): return None
    key = ('_dt_cap', float(eq.T)); cache = eq.__dict__.setdefault('_envelope_cache', {})
    if key in cache: return cache[key]
    lo, hi = 1e-12, (eq.T if hi is None else hi)
    if q_loc(eq, hi) < 1.0: cache[key] = hi; return hi
    for _ in range(30):
        mid = math.sqrt(lo * hi)
        if q_loc(eq, mid) < 1.0: lo = mid
        else: hi = mid
    cache[key] = lo; return lo
