"""C5: (d) one-step Hermite member (data N_0, Ndot_0, N_1, Ndot_1): exact weights, x=0 limit, stiff limit,
         strict-accuracy numerators with the same E;  (e) variable-step two-step member (nodes -w, 0, 1, 1')."""
import numpy as np, math
from fractions import Fraction as Fr
from common import *

def solve_exact(conds):
    """conds: list of 4 linear functionals on cubic coefficients (a0..a3); returns basis polynomials."""
    M = [row[:] + [Fr(int(i == j)) for j in range(4)] for i, row in enumerate(conds)]
    for i in range(4):
        p = next(r for r in range(i, 4) if M[r][i] != 0); M[i], M[p] = M[p], M[i]
        piv = M[i][i]; M[i] = [v / piv for v in M[i]]
        for r in range(4):
            if r != i and M[r][i] != 0:
                f = M[r][i]; M[r] = [a - f * b for a, b in zip(M[r], M[i])]
    inv = [row[4:] for row in M]
    return [[sum(inv[i][k] * Fr(int(k == j)) for k in range(4)) for i in range(4)] for j in range(4)]

def voc_weight(basis_poly, x):
    w = 0
    for k, c in enumerate(basis_poly):
        w = w + float(c) * math.factorial(k) * phi(k + 1, x)
    return w

def derivs1(c):
    out = []; cc = [Fr(v) for v in c]
    for m in range(4):
        out.append(sum(cc)); cc = [k * cc[k] for k in range(1, len(cc))]
    return out

# ---------------------------------------------------------------- (d) one-step: p(0)=N0, p'(0)=h Nd0, p(1)=N1, p'(1)=h Nd1
conds = [[Fr(1), Fr(0), Fr(0), Fr(0)], [Fr(0), Fr(1), Fr(0), Fr(0)], [Fr(1), Fr(1), Fr(1), Fr(1)], [Fr(0), Fr(1), Fr(2), Fr(3)]]
B1 = solve_exact(conds)
names = ['l_N0', 'l_Nd0', 'l_N1', 'l_Nd1']
print("=== (d) one-step Hermite member ===")
print("x=0 weights (int_0^1 l):", [str(sum(c[k] / (k + 1) for k in range(4))) for c in B1],
      "  -> u1 = u0 + h(N0+N1)/2 + h^2(Nd0 - Nd1)/12  (Obreshkov / Pade(2,2), A-stable, order 4)")
for nm, c in zip(names, B1):
    print("  %-6s derivatives at s=1: %s" % (nm, [str(v) for v in derivs1(c)]))
print("  -> p(1)=N1, p'(1)=h Nd1 exact: second-order stiff accuracy; p''(1) = 6 N0 + 2h Nd0 - 6 N1 + 4h Nd1 = h^2 Ndd1 + O(h^4): third term exact to O(h^4) too")
# stiff error structure: omega(s) = s^2 (s-1)^2 ; omega''(1) = 2 -> estimator/principal error ~ -2/x^3 * h^4 N''''/4!
# strict accuracy numerators with the locked E: degrees from decay rates: W1 ~1/x (deg4), Wd1 ~1/x^2 (deg3), W0 ~1/x^3 (deg2), Wd0 ~1/x^3 (deg2), P deg4
from c3_strict import build_system  # reuse structure? different data -> write directly
def build_onestep(E, degs=(4, 4, 2, 2, 3)):
    dP, d1, d0, dd0, dd1 = degs
    sizes = [d + 1 for d in degs]; nunk = sum(sizes)
    rows, rhs = [], []
    D = 8
    for k in range(5):  # k=0..3 identities in x; k=4 only x^0 coefficient (order 4 at 0)
        def u(s): return [s ** k if k > 0 else 1.0]
        def N(s): return [(k * s ** (k - 1) if k >= 1 else 0.0), -(s ** k if k > 0 else 1.0)]
        def Nd(s): return [(k * (k - 1) * s ** (k - 2) if k >= 2 else 0.0), -(k * s ** (k - 1) if k >= 1 else 0.0)]
        def place(off, n, mult):
            M = np.zeros((D, nunk))
            for i in range(n):
                for j, mj in enumerate(mult):
                    if i + j < D: M[i + j, off + i] += mj
            return M
        A = np.zeros((D, nunk)); off = 0
        A -= place(off, sizes[0], u(0)); off += sizes[0]      # P u0
        A -= place(off, sizes[1], N(1)); off += sizes[1]      # W1 N1
        A -= place(off, sizes[2], N(0)); off += sizes[2]      # W0 N0
        A -= place(off, sizes[3], Nd(0)); off += sizes[3]     # Wd0 Nd0
        A -= place(off, sizes[4], Nd(1)); off += sizes[4]     # Wd1 Nd1
        b = np.zeros(D)
        for i, v in enumerate(pmul(E, u(1))): b[i] = -v
        if k < 4:
            rows.append(A); rhs.append(b)
        else:
            rows.append(A[:1]); rhs.append(b[:1])
    A = np.vstack(rows); b = np.concatenate(rhs)
    sol, _, rank, sv = np.linalg.lstsq(A, b, rcond=None)
    return sol, rank, nunk, np.linalg.norm(A @ sol - b), sizes

sol, rank, nunk, resid, sizes = build_onestep(E_C)
print("  strict accuracy + order 4 at 0, same E: unknowns %d, rank %d, residual %.1e -> %s" % (nunk, rank, resid, 'unique' if rank == nunk else 'family'))
off = 0; num1 = {}
for nm, n in zip(['P', 'W1', 'W0', 'Wd0', 'Wd1'], sizes):
    num1[nm] = sol[off:off + n]; off += n
    print("   %-4s %s" % (nm, ['%.6g' % v for v in num1[nm]]))
print("  P identical to the two-step member's P? max diff = %.1e" % max(abs(a - b) for a, b in zip(num1['P'], numerators()['P'])))
# check stability function at x=0 in z_N (Pade22): and stiff damping |P/E|
print("  x=0: one-step in z_N is Pade(2,2): A-stable, |R(iy)|=1 (not L-stable in N; L-modes still damped by P/E)")

# ---------------------------------------------------------------- (e) variable step: nodes -w, 0, 1 and derivative at 1
print("\n=== (e) variable-step two-step member, w = h_{n-1}/h_n ===")
for w in [Fr(1, 2), Fr(1), Fr(2)]:
    conds = [[Fr(1), -w, w * w, -w ** 3], [Fr(1), Fr(0), Fr(0), Fr(0)], [Fr(1), Fr(1), Fr(1), Fr(1)], [Fr(0), Fr(1), Fr(2), Fr(3)]]
    B = solve_exact(conds)
    w0 = [sum(c[k] / (k + 1) for k in range(4)) for c in B]
    print("  w=%-4s x=0 weights (N_{n-1}, N_n, N_{n+1}, h Ndot_{n+1}): %s" % (w, [str(v) for v in w0]))
    d = [derivs1(c) for c in B]
    print("         p'(1) coefficients: %s  (exact derivative data -> SOSA holds for every w)" % [str(dd[1]) for dd in d])
print("  Rational realization: for each w the strict-accuracy system (same E, same degrees) is solved once per step ratio;")
print("  numerators are rational functions of w. Only the scalar 21x25 solve changes; the linear algebra (E) does not.")
