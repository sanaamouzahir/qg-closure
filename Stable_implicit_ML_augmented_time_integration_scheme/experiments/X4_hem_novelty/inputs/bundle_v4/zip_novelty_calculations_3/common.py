"""Shared tools: polynomials with float/Fraction coefficients, phi functions, the locked coefficients."""
from fractions import Fraction as Fr
import numpy as np
import math

# ---------------------------------------------------------------- locked pe_pfloor coefficients (ascending powers of x)
E_C  = [1, -0.70061, 0.232401, -0.047439, 0.0063571, -0.00047864]
P_C  = [1, 0.29939, 0.031793, 0.0013247, 1.7327e-5]
W1_C = [0.604167, -0.210632, 0.045786, -0.0063571, 0.00047864]   # EW_{n+1}
W0_C = [0.416667, 0.0078768, 0.0032220, 1.73e-5]                  # EW_n
WM_C = [-0.0208333, 0.0021468, -0.00024365]                       # EW_{n-1}
WD_C = [-0.125, 0.029141, -0.0049299, 0.00047864]                 # EW_d


def pev(c, x):
    """Evaluate polynomial with ascending coefficients c at (scalar or array) x."""
    r = 0
    for ci in reversed(c):
        r = r * x + ci
    return r


def pmul(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            out[i + j] += ai * bj
    return out


def padd(a, b):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)]


def pscale(a, s):
    return [s * ai for ai in a]


# ---------------------------------------------------------------- phi functions (stable for all real x, complex ok)
def phi(k, x):
    """phi_0 = e^x, phi_{k}(x) = (phi_{k-1}(x) - 1/(k-1)!)/x, with series near 0."""
    x = np.asarray(x, dtype=complex)
    out = np.empty_like(x)
    small = np.abs(x) < 1e-2
    # series for small x: phi_k(x) = sum_{j>=0} x^j/(j+k)!
    xs = x[small]
    s = np.zeros_like(xs)
    for j in range(0, 25):
        s += xs ** j / math.factorial(j + k)
    out[small] = s
    xl = x[~small]
    v = np.exp(xl)
    for m in range(1, k + 1):
        v = (v - 1.0 / math.factorial(m - 1)) / xl
    out[~small] = v
    return out


# ---------------------------------------------------------------- cubic Hermite basis on s in [-1,1]: nodes s=-1,0,1 (values), s=1 (derivative)
def hermite_basis():
    """Return the four basis polynomials (ascending coeffs in s) l_m1, l_0, l_1, l_d such that
    p(s) = l_m1 N_{n-1} + l_0 N_n + l_1 N_{n+1} + l_d * (h Ndot_{n+1}), with p(-1)=N_{n-1}, p(0)=N_n, p(1)=N_{n+1}, p'(1)=h Ndot."""
    # solve for cubic coefficients a0..a3 with conditions; do it exactly
    import itertools
    conds = []  # rows: [p(-1), p(0), p(1), p'(1)] as linear functionals of (a0,a1,a2,a3)
    conds.append([Fr(1), Fr(-1), Fr(1), Fr(-1)])
    conds.append([Fr(1), Fr(0), Fr(0), Fr(0)])
    conds.append([Fr(1), Fr(1), Fr(1), Fr(1)])
    conds.append([Fr(0), Fr(1), Fr(2), Fr(3)])
    # invert 4x4 exactly
    M = [row[:] + [Fr(int(i == j)) for j in range(4)] for i, row in enumerate(conds)]
    for i in range(4):
        p = next(r for r in range(i, 4) if M[r][i] != 0); M[i], M[p] = M[p], M[i]
        piv = M[i][i]; M[i] = [v / piv for v in M[i]]
        for r in range(4):
            if r != i and M[r][i] != 0:
                f = M[r][i]; M[r] = [a - f * b for a, b in zip(M[r], M[i])]
    inv = [row[4:] for row in M]   # inv maps condition values -> coefficients
    basis = []
    for j in range(4):
        e = [Fr(int(i == j)) for i in range(4)]
        coeffs = [sum(inv[i][k] * e[k] for k in range(4)) for i in range(4)]
        basis.append(coeffs)
    return basis  # [l_m1, l_0, l_1, l_d]


def exact_weights(x):
    """Exact variation-of-constants weights: W_j(x) = int_0^1 e^{x(1-s)} l_j(s) ds = sum_k c_jk k! phi_{k+1}(x).
    Returns dict with e^x, W_m1, W_0, W_1, W_d (so u_{n+1} = e^x u_n + h[W_m1 N_{n-1} + W_0 N_n + W_1 N_{n+1}] + h^2 W_d Ndot_{n+1})."""
    basis = hermite_basis()
    out = {'exp': phi(0, x)}
    for name, b in zip(['W_m1', 'W_0', 'W_1', 'W_d'], basis):
        w = 0
        for k, c in enumerate(b):
            w = w + float(c) * math.factorial(k) * phi(k + 1, x)
        out[name] = w
    return out


_NUM = None
def numerators(E=None):
    """Exact-to-double numerators for the given E (default: locked E) from c3_strict.solve_numerators_full."""
    global _NUM
    if E is None:
        if _NUM is None:
            import os
            if os.path.exists(os.path.join(os.path.dirname(__file__), 'numerators_exact.npy')):
                _NUM = np.load(os.path.join(os.path.dirname(__file__), 'numerators_exact.npy'), allow_pickle=True).item()
            else:
                from c3_strict import solve_numerators_full
                _NUM = solve_numerators_full(E_C)[0]
        return _NUM
    from c3_strict import solve_numerators_full
    return solve_numerators_full(list(E))[0]


def rational_weights(x, E=None, num=None):
    x = np.asarray(x, dtype=complex)
    Ec = E_C if E is None else list(E)
    nm = numerators(E) if num is None else num
    Ev = pev(Ec, x)
    return {'exp': pev(nm['P'], x) / Ev, 'W_m1': pev(nm['Wm'], x) / Ev, 'W_0': pev(nm['W0'], x) / Ev,
            'W_1': pev(nm['W1'], x) / Ev, 'W_d': pev(nm['Wd'], x) / Ev}
