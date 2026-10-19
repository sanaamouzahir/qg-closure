"""hem3_varstep.py — the three-step member SANAA-5 (HEM3) at VARIABLE step: all node-dependent weights from the strict order
conditions, for the step ratios w1 = h_{n-1}/h_n, w2 = h_{n-2}/h_n (nodes, in units of h_n: -(w1+w2), -w1, 0, 1, 1').
Fact (18 Oct, numerical, any ratios tried): the strict system is uniquely solvable and E, P stay the Padé (2,3) pair —
only the N-weights move with the nodes; so the shifted solves, the A-/L-stability in L and the whole machinery are
unchanged, and a step change costs nothing but a 16 x 16 solve. Cached by rounded ratios."""
import numpy as np
from functools import lru_cache

def _solve_free_E(blocks, order, degE=3):
    sizes = [d + 1 for _, d, _, _ in blocks]; nunk = degE + 1 + sum(sizes); D = degE + 3
    rows, rhs = [], []
    for k in range(order + 1):
        u = lambda s: [s ** k if k > 0 else 1.0]
        N = lambda s: [(k * s ** (k - 1) if k >= 1 else 0.0), -(s ** k if k > 0 else 1.0)]
        Nd = lambda s: [(k * (k - 1) * s ** (k - 2) if k >= 2 else 0.0), -(k * s ** (k - 1) if k >= 1 else 0.0)]
        A = np.zeros((D, nunk))
        for i in range(degE + 1): A[i, i] += 1.0           # + E(x) u(1), u(1) = 1
        off = degE + 1
        for (name, d, s, kind), n in zip(blocks, sizes):
            mult = {'u': u, 'N': N, 'Nd': Nd}[kind](s)
            for i in range(n):
                for j, mj in enumerate(mult):
                    if i + j < D: A[i + j, off + i] -= mj
            off += n
        if k < order: rows.append(A); rhs.append(np.zeros(D))
        else: rows.append(A[:1]); rhs.append(np.zeros(1))
    r = np.zeros((1, nunk)); r[0, 0] = 1.0; rows.append(r); rhs.append(np.ones(1))
    A = np.vstack(rows); b = np.concatenate(rhs)
    sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if rank < nunk or np.linalg.norm(A @ sol - b) > 1e-9: raise ValueError('variable-step strict system not solvable')
    out = {'E': sol[:degE + 1].tolist()}; off = degE + 1
    for (name, d, s, kind), n in zip(blocks, sizes): out[name] = sol[off:off + n].tolist(); off += n
    return out

def _data_rows(nodes_N, nodes_Nd, kmax):
    """rows k = 0..kmax of (N(s_j) for s_j in nodes_N) + (N'(s_j) for s_j in nodes_Nd) on N = s^k"""
    R = []
    for k in range(kmax + 1):
        R.append([(s ** k if k > 0 else 1.0) for s in nodes_N] + [(k * s ** (k - 1) if k >= 1 else 0.0) for s in nodes_Nd])
    return np.array(R)

@lru_cache(maxsize=4096)
def coeffs(w1, w2):
    """weights of the three-step member for the ratios (w1, w2), rounded by the caller. Returns a dict with
    E, P, EW1, EW0, EWm1, EWm2, EWd (polynomials in x), ALPHA (6 weights on N_{n-2}, N_{n-1}, N_n, h Ndot_n, N_{n+1}, h Ndot_{n+1}
    annihilating P4 and = 1 on s^5), EWom (scalar: -(formula residual on u = s^5)/x), PRED_N / PRED_ND (cubic through
    N_{n-2}, N_{n-1}, N_n, h Ndot_n: value and h x derivative at s = 1), QUINTIC (quintic Hermite through (u, h f) at the
    three old levels, value at s = 1)."""
    s2, s1 = -(w1 + w2), -w1
    blocks = [('P', 2, 0.0, 'u'), ('EW1', 2, 1.0, 'N'), ('EW0', 1, 0.0, 'N'), ('EWm1', 0, s1, 'N'), ('EWm2', 0, s2, 'N'), ('EWd', 1, 1.0, 'Nd')]
    out = _solve_free_E(blocks, order=5)
    # embedded estimate: alpha annihilates N in P4, alpha(s^5) = 1
    R = _data_rows([s2, s1, 0.0, 1.0], [0.0, 1.0], 5)            # 6 x 6: rows k, columns (N_{n-2}, N_{n-1}, N_n, N_{n+1}, Ndot_n, Ndot_{n+1})
    a = np.linalg.solve(R, np.array([0, 0, 0, 0, 0, 1.0]))
    out['ALPHA'] = [a[0], a[1], a[2], a[4], a[3], a[5]]          # reorder to (N_{n-2}, N_{n-1}, N_n, h Ndot_n, N_{n+1}, h Ndot_{n+1})
    # EW_omega: residual of the formula on u = s^5 (N = 5 s^4 - x s^5, Ndot = 20 s^3 - 5 x s^4), as a polynomial in x: E*1 - P*0 - sum weights*data
    def poly_mul(p, q):
        r = [0.0] * (len(p) + len(q) - 1)
        for i, pi in enumerate(p):
            for j, qj in enumerate(q): r[i + j] += pi * qj
        return r
    def padd(p, q):
        n = max(len(p), len(q)); return [(p[i] if i < len(p) else 0.0) + (q[i] if i < len(q) else 0.0) for i in range(n)]
    res = list(out['E'])                                          # E(x) * u(1), u(1) = 1
    res = padd(res, [-c for c in out['P']]) if False else res      # P(x) * u(0) = 0 for s^5
    for name, s, kind in (('EW1', 1.0, 'N'), ('EW0', 0.0, 'N'), ('EWm1', s1, 'N'), ('EWm2', s2, 'N'), ('EWd', 1.0, 'Nd')):
        data = [5 * s ** 4, -(s ** 5)] if kind == 'N' else [20 * s ** 3, -5 * s ** 4]     # [const, x] coefficients
        res = padd(res, [-c for c in poly_mul(out[name], data)])
    # res should be ~ r1 x (+ smaller higher terms); EW_omega = -r1
    out['EWom'] = -res[1] if len(res) > 1 else 0.0; out['_res'] = res
    # rational predictor: cubic through N at (s2, s1, 0) and Ndot at 0, evaluated at s = 1 (value and derivative)
    V = _data_rows([s2, s1, 0.0], [0.0], 3)                        # 4 x 4 rows k, columns (N_{n-2}, N_{n-1}, N_n, Ndot_n)
    out['PRED_N'] = np.linalg.solve(V, np.array([1.0, 1.0, 1.0, 1.0])).tolist()           # value at s=1: sum_k s^k = 1 for all k
    out['PRED_ND'] = np.linalg.solve(V, np.array([0.0, 1.0, 2.0, 3.0])).tolist()          # derivative at s=1: k s^(k-1) = k
    # quintic Hermite extrapolation of u through (u, h f) at s2, s1, 0, value at s = 1: columns (u_{n-2}, h f_{n-2}, u_{n-1}, h f_{n-1}, u_n, h f_n)
    Q = np.zeros((6, 6))
    for k in range(6):
        Q[k] = [s2 ** k if k > 0 else 1.0, k * s2 ** (k - 1) if k >= 1 else 0.0, s1 ** k if k > 0 else 1.0, k * s1 ** (k - 1) if k >= 1 else 0.0, 1.0 if k == 0 else 0.0, 1.0 if k == 1 else 0.0]
    out['QUINTIC'] = np.linalg.solve(Q, np.ones(6)).tolist()
    return out

def ratios_key(w1, w2, digits=6): return (round(float(w1), digits), round(float(w2), digits))

if __name__ == '__main__':
    from .coefficients import HEM3, ALPHA3, PRED3_N, PRED3_ND, QUINTIC
    c = coeffs(1.0, 1.0)
    for k in ('E', 'P', 'EW1', 'EW0', 'EWm1', 'EWm2', 'EWd'): print(f"{k:5s} {np.round(c[k], 10)}  ref {HEM3[k]}")
    print('ALPHA', np.round(c['ALPHA'], 10), ' ref', ALPHA3)
    print('EWom', c['EWom'], ' residual poly', np.round(c['_res'], 10), ' ref 0.3')
    print('PRED_N', np.round(c['PRED_N'], 10), ' ref', PRED3_N); print('PRED_ND', np.round(c['PRED_ND'], 10), ' ref', PRED3_ND)
    print('QUINTIC', np.round(c['QUINTIC'], 10), ' ref', QUINTIC)
    for w in ((0.5, 0.5), (2.0, 2.0), (1.5, 0.8)):
        c = coeffs(*w); print(w, 'EWom', round(c['EWom'], 6), 'res', np.round(c['_res'], 6), 'EW1', np.round(c['EW1'], 4))
