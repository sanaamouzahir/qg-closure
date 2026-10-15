"""C1: exact weights at x=0, and the stiff-limit (x -> -inf) structure of exact and rational weights.
Target (two-term slow manifold): u_{n+1} -> -N/lam - Ndot/lam^2 - Nddot/lam^3 ...  with x = h*lam.
We expand each weight in powers of 1/x and collect the contribution to u_{n+1} in terms of N_{n+1}, Ndot_{n+1}, Nddot_{n+1}
using N_n = N - h Ndot + h^2/2 Nddot - ..., N_{n-1} = N - 2h Ndot + 2 h^2 Nddot - ...
"""
import numpy as np, math
from fractions import Fraction as Fr
from common import *

b = hermite_basis()
print("Hermite basis (ascending in s):")
for nm, c in zip(['l_m1', 'l_0', 'l_1', 'l_d'], b):
    print(f"  {nm}: {[str(v) for v in c]}")
# x=0 weights: int_0^1 l_j(s) ds
print("x=0 weights (should be -1/48, 5/12, 29/48, -1/8):",
      [str(sum(c[k] / (k + 1) for k in range(4))) for c in b])

# Laplace-type expansion of W_j(x) = int_0^1 e^{x(1-s)} l_j(s) ds for x -> -inf:
#   = sum_m (-1)^{m+1} l_j^{(m)}(1) / x^{m+1}  + exponentially small
def derivs_at_1(c):
    out = []
    cc = [Fr(v) for v in c]
    for m in range(4):
        out.append(sum(cc[k] for k in range(len(cc))))  # value at s=1
        cc = [k * cc[k] for k in range(1, len(cc))]      # differentiate
    return out
print("\nDerivatives of the basis at s=1 (orders 0..3):")
D = {}
for nm, c in zip(['l_m1', 'l_0', 'l_1', 'l_d'], b):
    D[nm] = derivs_at_1(c); print(f"  {nm}: {[str(v) for v in D[nm]]}")
# Contribution to u_{n+1} at order 1/x^{m+1}, times h (weights W_j) or h^2 (W_d):
#   h * sum_j W_j N_j + h^2 W_d Ndot  ->  sum_m (-1)^{m+1}/x^{m+1} [ h sum_j l_j^{(m)}(1) N_j + h^2 l_d^{(m)}(1) Ndot ]
#   = sum_m (-1)^{m+1}/x^{m+1} * h * p^{(m)}(1)       (p = Hermite interpolant, in s)
# and p^{(m)}(1) = h^m N^{(m)}(t_{n+1}) exactly for m<=1 (interpolation + derivative condition); for m>=2 only approximately.
# So u_{n+1} -> -(h/x) N - (h^2/x^2) Ndot - (h/x^3) p''(1) ... = -N/lam - Ndot/lam^2 - p''(1)/(lam^3 h^2) ...
print("\nExact weights: stiff-limit term m (coefficient of -(-1)^m h p^(m)(1)/x^(m+1)) is exactly p^(m)(1).")
print("  p(1) = N_{n+1}, p'(1) = h Ndot_{n+1} by the Hermite conditions -> first two slow-manifold terms exact.")
print("  p''(1) vs h^2 Nddot: p''(1) = sum_j l_j''(1) N_j + l_d''(1) h Ndot; with N_j Taylor-expanded:")
# p''(1) in terms of N, Ndot, Nddot, Nddd (h-scaled): N_{n-1} = N -2hNd + 2h^2 Ndd - (8/6) h^3 Nddd ; N_n = N - hNd + h^2/2 Ndd - h^3/6 Nddd
coef = {'N': 0, 'Nd': 0, 'Ndd': 0, 'Nddd': 0}
taylor = {'l_m1': [1, -2, 2, Fr(-8, 6)], 'l_0': [1, -1, Fr(1, 2), Fr(-1, 6)], 'l_1': [1, 0, 0, 0]}
for nm in ['l_m1', 'l_0', 'l_1']:
    for key, t in zip(['N', 'Nd', 'Ndd', 'Nddd'], taylor[nm]):
        coef[key] += D[nm][2] * t
coef['Nd'] += D['l_d'][2]
print("  p''(1) =", {k: str(v) for k, v in coef.items()}, " (h^k scaling implied)  -> exact Nddot coefficient would be 1")

# ---------------------------------------------------------------- rational weights: Laurent expansion at infinity
def laurent(num, den, nterms=4):
    """Coefficients c_1..c_nterms of num/den = sum_m c_m / x^m as x->inf (num deg < den deg)."""
    n = len(den) - 1
    # write num/den = (sum a_i x^i)/(x^n * sum e_{n-j} x^{-j}); do series in y=1/x
    a = [0.0] * (n + 1)
    for i, v in enumerate(num): a[i] = v
    # numerator in y: sum a_i x^i = x^n * sum a_i y^{n-i}; den = x^n * sum e_{n-j} y^j
    An = [a[n - k] for k in range(n + 1)]           # coefficients of y^k
    De = [den[n - k] for k in range(n + 1)]
    # series division An/De in y
    q = []
    rem = An[:] + [0.0] * (nterms + 2)
    for k in range(nterms + 2):
        qk = rem[k] / De[0]; q.append(qk)
        for j in range(len(De)):
            if k + j < len(rem): rem[k + j] -= qk * De[j]
    return q[:nterms + 1]  # q[m] = coefficient of y^m = 1/x^m, m=0..nterms

print("\nRational pe_pfloor: Laurent coefficients at x -> -inf (c_m of 1/x^m):")
L = {}
for nm, c in [('exp', P_C), ('W_m1', WM_C), ('W_0', W0_C), ('W_1', W1_C), ('W_d', WD_C)]:
    L[nm] = laurent(c, E_C, 4); print(f"  {nm}: {['%.5g' % v for v in L[nm]]}")
# collect u_{n+1} = (P/E) u_n + h[...]N_j + h^2 W_d Ndot. Orders:
# 1/x: h*(W_m1+W_0+W_1)_1 N  -> should be -h/x N = -N/lam  => sum of c_1 = -1
# 1/x^2: h*(sum c_2) N / x^2 = (sum c_2) N/(lam^2 h): must be 0 ;  h*(-2 c_1(W_m1) - c_1(W_0)) h Ndot / x  ... wait these are order h^2/x = h/lam: must vanish
#        h^2 * c_1(W_d) Ndot / x = (c_1(W_d)) h Ndot/lam : must vanish too -> condition: -2c1(Wm1) - c1(W0) + c1(Wd) = 0
#        then 1/lam^2 terms: [ (-2 c_2(Wm1) - c_2(W0)) + c_2(W_d) ] Ndot/lam^2 should be -1
s1 = L['W_m1'][1] + L['W_0'][1] + L['W_1'][1]
s2 = L['W_m1'][2] + L['W_0'][2] + L['W_1'][2]
hNd_over_lam = -2 * L['W_m1'][1] - L['W_0'][1] + L['W_d'][1]
Nd_over_lam2 = -2 * L['W_m1'][2] - L['W_0'][2] + L['W_d'][2]
print(f"\n  coefficient of N/lam        : {s1:.6f}   (target -1)")
print(f"  coefficient of N/(lam^2 h)  : {s2:.3e}   (target 0)")
print(f"  coefficient of h*Ndot/lam   : {hNd_over_lam:.3e}   (target 0; this is the O(h) defect a first-derivative method would have)")
print(f"  coefficient of Ndot/lam^2   : {Nd_over_lam2:.6f}   (target -1)")
print(f"  P/E -> {L['exp'][0]:.3e} + {L['exp'][1]:.4f}/x : transient damped (L-stable-like) iff c_0 = 0")
# third term check
Ndd = (2 * L['W_m1'][2] + 0.5 * L['W_0'][2])  # h^2 Nddot /lam^2 * h^... -> order h/lam^2: must vanish
print(f"  coefficient of h*Nddot/lam^2: {Ndd:.3e} (target 0)")
Ndd3 = (2 * L['W_m1'][3] + 0.5 * L['W_0'][3]) - (2 * L['W_m1'][3] * 0)  # Nddot/lam^3 from values
# Nddot/lam^3 also gets W_d's c_2 * (-h Ndot...)? W_d multiplies Ndot_{n+1} exactly (no Taylor) -> no Nddot from W_d
print(f"  coefficient of Nddot/lam^3  : {Ndd3:.4f}   (target -1 for third-order stiff accuracy; exact-weights value = {float(coef['Ndd']):.4f})")
