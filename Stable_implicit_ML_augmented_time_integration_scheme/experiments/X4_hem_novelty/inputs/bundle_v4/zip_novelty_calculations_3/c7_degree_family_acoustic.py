"""C7: (1) minimal denominator degree admitting strict accuracy of order 4 with the stiff-decay pattern;
     (2) k-step Hermite family at x=0 vs Enright's Table 1 (k=1..4);
     (3) acoustic modes: |zeta(iy; z_L)| and phase error of the two-step scheme vs trapezoidal/BDF2/Enright."""
import numpy as np, math
from fractions import Fraction as Fr
from common import *

# ---------------------------------------------------------------- (1) minimal degree of E
def system_general(E, degs):
    """Same as c3.build_system but for arbitrary deg(E); plus order-4-at-0 row. Returns (A, b)."""
    dP, d1, d0, dm, dd = degs
    sizes = [dP + 1, d1 + 1, d0 + 1, dm + 1, dd + 1]; nunk = sum(sizes)
    D = len(E) + 2
    rows, rhs = [], []
    for k in range(5):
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
        A -= place(off, sizes[0], u(0)); off += sizes[0]
        A -= place(off, sizes[1], N(1)); off += sizes[1]
        A -= place(off, sizes[2], N(0)); off += sizes[2]
        A -= place(off, sizes[3], N(-1)); off += sizes[3]
        A -= place(off, sizes[4], Nd(1)); off += sizes[4]
        b = np.zeros(D)
        for i, v in enumerate(pmul(E, u(1))): b[i] = -v
        if k < 4: rows.append(A); rhs.append(b)
        else: rows.append(A[:1]); rhs.append(b[:1])
    return np.vstack(rows), np.concatenate(rhs), sizes

def try_degree(E, degs):
    A, b, sizes = system_general(E, degs)
    sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    return rank, A.shape[1], np.linalg.norm(A @ sol - b), sol, sizes

print("=== (1) minimal denominator degree for strict accuracy of order 4 (+ order 4 at x=0) ===")
for m in [2, 3, 4, 5, 6]:
    g = 0.3
    E = [1.0]
    for _ in range(m): E = pmul(E, [1.0, -g])
    # stiff-decay pattern: P ~ 1/x (deg m-1), W1 ~ 1/x (m-1), W0 ~ 1/x^2 (m-2), Wm ~ 1/x^3 (m-3), Wd ~ 1/x^2 (m-2)
    degs = (m - 1, m - 1, m - 2, max(m - 3, 0), m - 2)
    rank, nunk, resid, sol, sizes = try_degree(E, degs)
    tag = 'feasible, unique' if (resid < 1e-10 and rank == nunk) else ('feasible, family %d' % (nunk - rank) if resid < 1e-10 else 'INFEASIBLE')
    print("  deg E = %d, pattern %s: unknowns %d rank %d residual %.1e -> %s" % (m, degs, nunk, rank, resid, tag))
    if m == 4 and resid < 1e-10:
        # report the degree-4 restricted scheme's properties
        off = 0; num = {}
        for nm, n in zip(['P', 'W1', 'W0', 'Wm', 'Wd'], sizes):
            num[nm] = list(sol[off:off + n]); off += n
        xs = -np.geomspace(1e-3, 1e4, 300); yy = np.linspace(0, 40, 20001)
        R = pev(num['P'], xs) / pev(E, xs); Ri = np.abs(pev(num['P'], 1j * yy) / pev(E, 1j * yy))
        print("     deg-4 (1-0.3x)^4: sup|P/E-e^x| = %.2e, max|P/E| neg axis %.4f, max|P/E(iy)| %.4f" % (np.max(np.abs(R - np.exp(xs))), np.max(np.abs(R)), Ri.max()))
# also: with a general (non-restricted) degree-4 E, is the family larger? use the pe_pfloor E truncated? no: random E with poles in right half plane
E4 = pmul(pmul([1.0, -0.25], [1.0, -0.25]), [1.0, -0.6, 0.13])   # poles 4, 4, and complex pair of 1/(0.13) ...
rank, nunk, resid, sol, sizes = try_degree(E4, (3, 3, 2, 1, 2))
print("  general deg-4 E (one double real pole + complex pair): unknowns %d rank %d residual %.1e" % (nunk, rank, resid))

# ---------------------------------------------------------------- (2) k-step family at x=0 vs Enright Table 1
print("\n=== (2) k-step Hermite family (nodes -k+1..1, derivative at 1): x=0 weights vs Enright 1974 Table 1 ===")
enright = {1: {'g0': Fr(-1, 6), 'b': [Fr(2, 3), Fr(1, 3)]},
           2: {'g0': Fr(-1, 8), 'b': [Fr(29, 48), Fr(5, 12), Fr(-1, 48)]},
           3: {'g0': Fr(-19, 180), 'b': [Fr(307, 540), Fr(19, 40), Fr(-1, 20), Fr(7, 1080)]},
           4: {'g0': Fr(-3, 32), 'b': [Fr(3133, 5760), Fr(47, 90), Fr(-41, 480), Fr(1, 45), Fr(-17, 5760)]}}
def solve_frac(A, b):
    n = len(A); M = [row[:] + [bb] for row, bb in zip(A, b)]
    for i in range(n):
        p = next(r for r in range(i, n) if M[r][i] != 0); M[i], M[p] = M[p], M[i]
        for r in range(n):
            if r != i and M[r][i] != 0:
                f = M[r][i] / M[i][i]; M[r] = [x - f * y for x, y in zip(M[r], M[i])]
    return [M[i][n] / M[i][i] for i in range(n)]
for k in range(1, 5):
    nodes = [Fr(1 - j) for j in range(k + 1)]          # 1, 0, -1, ..., -k+1
    deg = k + 1                                         # polynomial degree: k+1 values + 1 derivative = k+2 conditions
    # basis: p(s) = sum a_i s^i, conditions p(node_j) = data_j, p'(1) = d
    conds = [[Fr(node) ** i if i > 0 else Fr(1) for i in range(deg + 1)] for node in nodes]
    conds.append([Fr(i) if i >= 1 else Fr(0) for i in range(deg + 1)])   # p'(1) = sum i a_i
    ws = []
    for j in range(k + 2):
        e = [Fr(int(i == j)) for i in range(k + 2)]
        a = solve_frac([row[:] for row in conds], e)
        ws.append(sum(a[i] / (i + 1) for i in range(deg + 1)))     # int_0^1 of basis j
    print("  k=%d: beta_0..beta_k = %s, gamma_0 = %s" % (k, [str(w) for w in ws[:k + 1]], ws[k + 1]),
          "  Enright: beta =", [str(v) for v in enright[k]['b']], " gamma_0 =", enright[k]['g0'],
          " MATCH" if (ws[:k + 1] == enright[k]['b'] and ws[k + 1] == enright[k]['g0']) else " MISMATCH")

# ---------------------------------------------------------------- (3) acoustic modes on the imaginary z_N axis
print("\n=== (3) |zeta| and phase error on z_N = i y (acoustic modes), various z_L ===")
num = numerators()
def roots(zL, zN):
    E = pev(E_C, zL); P = pev(num['P'], zL); W1 = pev(num['W1'], zL); W0 = pev(num['W0'], zL)
    Wm = pev(num['Wm'], zL); Wd = pev(num['Wd'], zL)
    a = E - zN * W1 - zN * (zL + zN) * Wd; b = -(P + zN * W0); c = -zN * Wm
    disc = np.sqrt(b * b - 4 * a * c + 0j)
    return (-b + disc) / (2 * a), (-b - disc) / (2 * a)
print("  y (= acoustic CFL-like):   " + "  ".join("%8.3g" % y for y in [0.1, 0.5, 1, 2, 5, 10, 50, 100]))
for zL in [0.0, -1.0, -10.0, -100.0]:
    line = []
    for y in [0.1, 0.5, 1, 2, 5, 10, 50, 100]:
        r1, r2 = roots(zL, 1j * y)
        # principal root = the one closest to e^{iy} in argument for small y; take max modulus and phase of principal
        pr = r1 if abs(r1 - np.exp(1j * y)) < abs(r2 - np.exp(1j * y)) else r2
        line.append("%8.3f" % abs(pr))
    print("  z_L=%-6.0f |zeta_principal| :" % zL + "  ".join(line))
for zL in [0.0, -10.0]:
    line = []
    for y in [0.1, 0.5, 1, 2, 5, 10, 50, 100]:
        r1, r2 = roots(zL, 1j * y)
        pr = r1 if abs(r1 - np.exp(1j * y)) < abs(r2 - np.exp(1j * y)) else r2
        ph = np.angle(pr) - y
        ph = (ph + np.pi) % (2 * np.pi) - np.pi
        line.append("%8.3f" % (ph / y if y else 0))
    print("  z_L=%-6.0f relative phase error:" % zL + "  ".join(line))
# comparators at z_L = 0: trapezoidal |R|=1, phase err; BDF2; Enright is ours at z_L=0
print("  reference: trapezoidal |R(iy)| = 1 for all y; BDF2 |R(iy)| =", "  ".join("%8.3f" % (abs(np.roots([1 - 2j * y / 3, -4 / 3, 1 / 3])).max()) for y in [0.1, 0.5, 1, 2, 5, 10, 50, 100]))
