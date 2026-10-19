#!/usr/bin/env python3
"""
hem_coefficients.py — coefficient generators for the rational Hermite exponential multistep scheme (rHEM).

Everything is scalar linear algebra on the polynomial coefficients; numpy only. All polynomials are given in
ASCENDING powers of x = dt*L.  Convention of the step (two-step member):

    E(x) u_{n+1} - dt*EW1(x) N(u_{n+1}) - dt^2*EWd(x) Ndot(u_{n+1})
        = P(x) u_n + dt*EW0(x) N_n + dt*EWm(x) N_{n-1}

Functions
    two_step(E, omega=1.0)   -> dict P, EW1, EW0, EWm, EWd     (omega = h_{n-1}/h_n, nodes -omega, 0, 1 and derivative at 1)
    one_step(E)              -> dict P, EW1, EW0, EWd0, EWd1    (HEM_1 start: data N_0, Ndot_0, N_1, Ndot_1)
    estimator(E, num)        -> EW_omega (degree 2)             (embedded error estimator weight, see notes)
    predictor_coeffs()       -> the explicit Hermite predictor formulas (constants)
Run the file to self-test against the locked pe_pfloor coefficients.
"""
import numpy as np

E_LOCKED = [1.0, -0.70061, 0.232401, -0.047439, 0.0063571, -0.00047864]
# Degree-3 denominators admitting a strictly accurate order-4 realisation form the LINE
#     E_e(x) = 1 - x/2 + x^2/12 + e*(6x - 4x^2 + x^3)   (= lambda*Q22 + (1-lambda)*Q13, lambda = 1 + 24e),
# with all numerators affine in e (deg3_family below). Properties (SUM_STABILITY_PROOF.md):
#   A-stable in L for every e < 0 (|E(iy)|^2 - |P(iy)|^2 = e^2 y^6 exactly), stiff decay P/E ~ 2/x,
#   sum-stable on the real z_L axis iff e <= -1/48, numerically for the whole complex half-plane.
# E_DEG3 is the lane's point (e = -0.0327613, 16-digit floats, on the line to 4e-15).
E_DEG3 = [1.0, -0.6965676083457748, 0.2143784055638511, -0.032761268057629855]
# E_DEG3_RATIONAL is the recommended point e = -1/32 (lambda = 1/4): best transient fit on the line
# (sup|P/E - e^x| = 9.9e-3), poles 2.886, 1.890 +/- 2.741i, all coefficients small rationals.
E_DEG3_RATIONAL = [1.0, -11/16, 5/24, -1/32]
DEG_PATTERNS = {5: (4, 4, 3, 2, 3), 4: (3, 3, 2, 1, 2), 3: (2, 2, 1, 0, 1)}


def deg3_family(e=-1/32):
    """Closed-form denominator and numerators of the degree-3 two-step member, parameter e = E_3 (e <= -1/48 required
    for sum-stability; e = -1/32 recommended). Returns dict E, P, EW1, EW0, EWm, EWd, EW_omega (ascending powers of x).
        E   = [1, 6e - 1/2, 1/12 - 4e, e]          P   = [1, 1/2 + 6e, 1/12 + 2e]
        EW1 = [29/48, -(1/12 - 4e), -e]            EW0 = [5/12, 1/12 + 2e]
        EWm = [-1/48]                               EWd = [-1/8, -e]        EW_omega = [1/12 - 2e]
    e = -1/32: E = [1, -11/16, 5/24, -1/32], P = [1, 5/16, 1/48], EW1 = [29/48, -5/24, 1/32], EW0 = [5/12, 1/48],
               EWm = [-1/48], EWd = [-1/8, 1/32], EW_omega = [7/48]."""
    return {'E': [1.0, 6*e - 0.5, 1/12 - 4*e, e], 'P': [1.0, 0.5 + 6*e, 1/12 + 2*e],
            'EW1': [29/48, -(1/12 - 4*e), -e], 'EW0': [5/12, 1/12 + 2*e], 'EWm': [-1/48],
            'EWd': [-1/8, -e], 'EW_omega': [1/12 - 2*e]}


# HEM_3 (three-step, order 5) has a UNIQUE cubic denominator, the Pade(2,3) one; exact numerators (nodes -2,-1,0,1,1'):
HEM3_Q23 = {'E': [1.0, -3/5, 3/20, -1/60], 'P': [1.0, 2/5, 1/20], 'EW1': [307/540, -3/20, 1/60], 'EW0': [19/40, 1/20],
            'EWm1': [-1/20], 'EWm2': [7/1080], 'EWd': [-19/180, 1/60]}   # stability not yet analysed
DOC = {  # documented 6-digit set, for the self-test only
    'P': [1, 0.29939, 0.031793, 0.0013247, 1.7327e-5],
    'EW1': [0.604167, -0.210632, 0.045786, -0.0063571, 0.00047864],
    'EW0': [0.416667, 0.0078768, 0.0032220, 1.73e-5],
    'EWm': [-0.0208333, 0.0021468, -0.00024365],
    'EWd': [-0.125, 0.029141, -0.0049299, 0.00047864],
}


def _pmul(a, b):
    out = [0.0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            out[i + j] += ai * bj
    return out


def _solve_strict(E, blocks, order, extra_order_at_zero=True):
    """
    Generic strict-accuracy solver.
    blocks: list of (name, degree, node_s, kind) with kind in {'u','N','Nd'}; the unknown numerator multiplies
            the data u(node), N(node) or Ndot(node) evaluated on u = t^k (t_n = 0, h = 1, scalar lambda = x).
            The left-hand side is E*u(1) minus all blocks (so sign conventions are absorbed: every block is "- num*data").
    Conditions: exact for u = t^k, k = 0..order-1, identically in x; plus (optional) exactness on t^order at x = 0.
    """
    sizes = [d + 1 for _, d, _, _ in blocks]
    nunk = sum(sizes)
    D = len(E) + 2
    rows, rhs = [], []
    kmax = order + 1 if extra_order_at_zero else order
    for k in range(kmax):
        def u(s): return [s ** k if k > 0 else 1.0]
        def N(s): return [(k * s ** (k - 1) if k >= 1 else 0.0), -(s ** k if k > 0 else 1.0)]
        def Nd(s): return [(k * (k - 1) * s ** (k - 2) if k >= 2 else 0.0), -(k * s ** (k - 1) if k >= 1 else 0.0)]
        A = np.zeros((D, nunk)); off = 0
        for (name, d, s, kind), n in zip(blocks, sizes):
            mult = {'u': u, 'N': N, 'Nd': Nd}[kind](s)
            for i in range(n):
                for j, mj in enumerate(mult):
                    if i + j < D: A[i + j, off + i] -= mj
            off += n
        b = np.zeros(D)
        for i, v in enumerate(_pmul(list(E), u(1))): b[i] = -v
        if k < order:
            rows.append(A); rhs.append(b)
        else:
            rows.append(A[:1]); rhs.append(b[:1])
    A = np.vstack(rows); b = np.concatenate(rhs)
    sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    resid = np.linalg.norm(A @ sol - b)
    if rank < nunk or resid > 1e-9:
        raise ValueError(f"strict-accuracy system not uniquely solvable (rank {rank}/{nunk}, residual {resid:.1e})")
    out, off = {}, 0
    for (name, d, s, kind), n in zip(blocks, sizes):
        out[name] = [float(v) for v in sol[off:off + n]]; off += n
    return out


def two_step(E=E_LOCKED, omega=1.0):
    """Numerators of the two-step member. omega = h_{n-1}/h_n (1.0 = constant step).
    Degree pattern follows deg(E): (4,4,3,2,3) for degree 5, (3,3,2,1,2) for degree 4, (2,2,1,0,1) for degree 3."""
    dP, d1, d0, dm, dd = DEG_PATTERNS[len(E) - 1]
    blocks = [('P', dP, 0.0, 'u'), ('EW1', d1, 1.0, 'N'), ('EW0', d0, 0.0, 'N'), ('EWm', dm, -float(omega), 'N'), ('EWd', dd, 1.0, 'Nd')]
    return _solve_strict(E, blocks, order=4)


def one_step(E=E_LOCKED):
    """Numerators of the one-step member HEM_1 (start): data N_0, Ndot_0, N_1, Ndot_1. Degree pattern (4,4,3,2,3)."""
    blocks = [('P', 4, 0.0, 'u'), ('EW1', 4, 1.0, 'N'), ('EW0', 3, 0.0, 'N'), ('EWd0', 2, 0.0, 'Nd'), ('EWd1', 3, 1.0, 'Nd')]
    return _solve_strict(E, blocks, order=4)


def estimator(E=E_LOCKED, num=None):
    """
    Embedded estimator weight EW_omega (degree 2), with W_omega = EW_omega/E.
    e_est = h * || E(x)^{-1} EW_omega(x) alpha ||,
    alpha = dt*Ndot_n + (1/4) N_{n-1} + N_n - (5/4) N_{n+1} + (1/2) dt*Ndot_{n+1}
    Bound form (no solve): e_est <= EW_omega[0] * h * ||alpha||.
    Derivation: EW_omega = -(step residual on u = t^4, h = 1)/x.
    """
    num = num or two_step(E)
    r = list(E)
    def add(p, mult, sign):
        q = _pmul(p, mult)
        for i, v in enumerate(q):
            if i >= len(r): r.append(0.0)
            r[i] += sign * v
    add(num['EW1'], [4.0, -1.0], -1.0)      # - EW1 * N(1),  N(1) = 4 - x
    add(num['EWd'], [12.0, -4.0], -1.0)     # - EWd * Ndot(1), Ndot(1) = 12 - 4x
    add(num['EWm'], [-4.0, -1.0], -1.0)     # - EWm * N(-1), N(-1) = -4 - x
    assert abs(r[0]) < 1e-12, "order-4-at-zero condition violated"
    ew = [-v for v in r[1:]]
    while len(ew) > 1 and abs(ew[-1]) < 1e-12: ew.pop()
    return ew


def predictor_coeffs():
    """
    Explicit Hermite predictor (replaces the SBDF2 solve):
        N^P      = N_{n-1} + 2 h Ndot_n
        h Ndot^P = 2 N_{n-1} - 2 N_n + 3 h Ndot_n
        u^P      = E^{-1} [ F + h EW1 N^P + h^2 EWd Ndot^P ],   F = P u_n + h EW0 N_n + h EWm N_{n-1}
    One partial-fraction application; Ndot_n is the previous step's accepted tangent.
    """
    return {'NP': {'N_{n-1}': 1.0, 'h*Ndot_n': 2.0}, 'hNdotP': {'N_{n-1}': 2.0, 'N_n': -2.0, 'h*Ndot_n': 3.0}}


if __name__ == '__main__':
    num = two_step()
    print("two-step numerators (locked E):")
    worst = 0.0
    for k in ['P', 'EW1', 'EW0', 'EWm', 'EWd']:
        d = max(abs(a - b) for a, b in zip(num[k], DOC[k])); worst = max(worst, d)
        print(f"  {k:4s} {['%.10g' % v for v in num[k]]}   max|diff vs documented| = {d:.1e}")
    print(f"  self-test: {'PASS' if worst < 1e-5 else 'FAIL'} (documented set is rounded to 6 digits)")
    one = one_step()
    print("one-step (HEM_1) numerators:")
    for k in ['P', 'EW1', 'EW0', 'EWd0', 'EWd1']:
        print(f"  {k:4s} {['%.10g' % v for v in one[k]]}")
    print(f"  x=0 check: EW1(0)={one['EW1'][0]:.6f} (1/2), EW0(0)={one['EW0'][0]:.6f} (1/2), EWd0(0)={one['EWd0'][0]:.6f} (1/12), EWd1(0)={one['EWd1'][0]:.6f} (-1/12)")
    ew = estimator()
    print("estimator numerator EW_omega:", ['%.10g' % v for v in ew], f"  (EW_omega(0)={ew[0]:.6f}, 7/60={7/60:.6f})")
    for w in [0.5, 2.0]:
        nw = two_step(omega=w)
        print(f"variable step omega={w}: x=0 weights EW1,EW0,EWm,EWd = {['%.6f' % nw[k][0] for k in ['EW1','EW0','EWm','EWd']]}")
    print("expected omega=0.5: 31/54=%.6f, 1/2, -2/27=%.6f, -1/9=%.6f ; omega=2: 17/27=%.6f, 3/8, -1/216=%.6f, -5/36=%.6f"
          % (31/54, -2/27, -1/9, 17/27, -1/216, -5/36))
    print("predictor:", predictor_coeffs())
    n3 = two_step(E_DEG3)
    print("degree-3 option: numerators", {k: [round(v, 6) for v in n3[k]] for k in n3}, " (x=0 weights must be 29/48, 5/12, -1/48, -1/8)")
    fam = deg3_family(-1/32); n3r = two_step(fam['E'])
    worst3 = max(max(abs(a - b) for a, b in zip(n3r[k], fam[k])) for k in ['P', 'EW1', 'EW0', 'EWm', 'EWd'])
    ew3 = estimator(fam['E'], n3r)
    print(f"degree-3 closed form (e=-1/32) vs solver: max diff {worst3:.1e}; EW_omega {ew3} vs 7/48={7/48:.10f}  -> {'PASS' if worst3 < 1e-12 and abs(ew3[0]-7/48) < 1e-12 else 'FAIL'}")

# ---------------- the three-step order-5 member (HEM3 / SANAA-5): constants used by rhem3.py ----------------
HEM3 = {'E': [1.0, -3/5, 3/20, -1/60], 'P': [1.0, 2/5, 1/20], 'EW1': [307/540, -3/20, 1/60], 'EW0': [19/40, 1/20],
        'EWm1': [-1/20], 'EWm2': [7/1080], 'EWd': [-19/180, 1/60], 'EWom': [0.3]}
# alpha3 = -1/36 N_{n-2} + 1/4 N_{n-1} + 1/4 N_n + 1/2 h Ndot_n - 17/36 N_{n+1} + 1/6 h Ndot_{n+1}  (= h^5 N^(5) on polynomials)
ALPHA3 = (-1/36, 1/4, 1/4, 1/2, -17/36, 1/6)
# explicit predictor data (cubic through N_{n-2}, N_{n-1}, N_n, Ndot_n):  N^P = -1/2 N_{n-2} + 3 N_{n-1} - 3/2 N_n + 3 h Ndot_n,
#                                                                         h Ndot^P = -5/4 N_{n-2} + 7 N_{n-1} - 23/4 N_n + 11/2 h Ndot_n
PRED3_N = (-1/2, 3.0, -3/2, 3.0); PRED3_ND = (-5/4, 7.0, -23/4, 11/2)
# action-free quintic Hermite extrapolation of u through three levels (values and f): weights on (u_{n-2}, h f_{n-2}, u_{n-1}, h f_{n-1}, u_n, h f_n)
QUINTIC = (10.0, 3.0, 9.0, 18.0, -18.0, 9.0)

