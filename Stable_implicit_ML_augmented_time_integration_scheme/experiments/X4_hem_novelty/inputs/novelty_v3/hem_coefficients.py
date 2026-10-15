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
# Stable degree-3 alternative (one real pole 2.8415, one complex pair 1.8511 +/- 2.7048i): 3 factor solves per step.
# Same strict accuracy and order 4 at 0; A-stable in L; sum-stable; transient fit sup|P/E-e^x| = 1.2e-2 (vs 1.5e-4).
E_DEG3 = [1.0, -0.6965676083457748, 0.2143784055638511, -0.032761268057629855]
DEG_PATTERNS = {5: (4, 4, 3, 2, 3), 4: (3, 3, 2, 1, 2), 3: (2, 2, 1, 0, 1)}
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
