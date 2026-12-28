"""test_s8.py -- light tests of the Section-8 1-D package, against the REAL modules (no mocks).
  cd ml/section8_1d_20261228; PYTHONPATH=<.../HighOrderIntegration_18oct_v2/HighOrderIntegration> HOI_BACKEND=banded python -s test_s8.py
Order conditions (ARK: all bicoloured rooted trees to order 4 / 5 and the embedded order; SBDF: the split order conditions, exact;
Adams-Pade: the paper's Example 3.1, consistency gt_k = gamma_k + O(z^(q-k)), the partial fractions), the new HERM(3,1) copy check,
the shared start-up, and one short run of every new scheme on the real heated-rod case."""
import os, sys, math, inspect, itertools
from fractions import Fraction as Fr
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import s8_coeffs as K

RESULTS = {}


# ------------------------------------------------------------------ bicoloured rooted trees (ARK order conditions)
def _trees(pmax):
    """{order: [tree]}, tree = (colour, (child, ...)) with children sorted; colour 0 = explicit, 1 = implicit"""
    T = {1: [(0, ()), (1, ())]}
    order_of = {t: 1 for t in T[1]}
    for n in range(2, pmax + 1):
        out = set()
        pool = [t for m in range(1, n) for t in T[m]]
        def multisets(rem, start):
            if rem == 0: yield (); return
            for i in range(start, len(pool)):
                o = order_of[pool[i]]
                if o <= rem:
                    for rest in multisets(rem - o, i): yield (pool[i],) + rest
        for ch in multisets(n - 1, 0):
            for col in (0, 1): out.add((col, tuple(sorted(ch))))
        T[n] = sorted(out); order_of.update({t: n for t in T[n]})
    return T, order_of


def _gamma(t, order_of):
    g = order_of[t]
    for c in t[1]: g *= _gamma(c, order_of)
    return g


def ark_residuals(tab, b, pmax):
    A = {0: np.array([[float(x) for x in r] for r in tab['AE']]), 1: np.array([[float(x) for x in r] for r in tab['AI']])}
    b = np.array([float(x) for x in b]); s = b.size
    T, oo = _trees(pmax); memo = {}
    def phi(t):
        if t in memo: return memo[t]
        v = np.ones(s)
        for c in t[1]: v = v * (A[c[0]] @ phi(c))
        memo[t] = v; return v
    worst = {}
    for n in range(1, pmax + 1):
        worst[n] = max(abs(b @ phi(t) - 1.0 / _gamma(t, oo)) for t in T[n])
    return worst, {n: len(T[n]) for n in T}


def test_ark_order_conditions():
    for key, tab in K.ARK_TABLES.items():
        s = len(tab['b'])
        AE = tab['AE']; AI = tab['AI']; c = tab['c']
        assert all(AE[i][j] == 0 for i in range(s) for j in range(i, s)), 'ERK part not strictly lower triangular'
        assert all(AI[i][j] == 0 for i in range(s) for j in range(i + 1, s)) and AI[0][0] == 0, 'implicit part not ESDIRK'
        g = AI[1][1]; assert all(AI[i][i] == g for i in range(1, s)), 'ESDIRK diagonal not constant'
        assert all(AI[s - 1][j] == tab['b'][j] for j in range(s)), 'not stiffly accurate (last row of A_I != b)'
        for i in range(s):                                   # row sums = c (both parts): float check (rational approximations)
            assert abs(float(sum(AE[i])) - float(c[i])) < 1e-12 and abs(float(sum(AI[i])) - float(c[i])) < 1e-12, (key, i)
        w, nt = ark_residuals(tab, tab['b'], tab['order']); we, _ = ark_residuals(tab, tab['bhat'], tab['order_emb'])
        assert max(w.values()) < 1e-11, (key, w)
        assert max(we.values()) < 1e-11, (key, 'embedded', we)
        w_next, _ = ark_residuals(tab, tab['b'], tab['order'] + 1)
        RESULTS[key] = dict(trees_per_order=nt, max_residual_by_order={n: float(v) for n, v in w.items()},
                            embedded_max_residual_by_order={n: float(v) for n, v in we.items()},
                            next_order_max_residual=float(w_next[tab['order'] + 1]))
        assert w_next[tab['order'] + 1] > 1e-6, (key, 'satisfies the next order too?')     # sanity: the conditions bite
        print(f"{key} ({tab['name']}): order conditions to order {tab['order']} over {sum(nt[n] for n in range(1, tab['order'] + 1))} "
              f"bicoloured trees, worst residual {max(w.values()):.1e}; embedded order {tab['order_emb']} worst {max(we.values()):.1e}; "
              f"order {tab['order'] + 1} violated (worst {w_next[tab['order'] + 1]:.1e}) PASS")


def test_ark_sanity_ars343():
    """the tree machinery on the lab's ARS(3,4,3) (ARK3): order 3 holds, order 4 fails"""
    from HighOrderIntegration.integrators.competitors import ARK3
    tab = dict(AE=ARK3.AE, AI=ARK3.AI)
    w, _ = ark_residuals(tab, ARK3.b, 4)
    assert max(w[n] for n in (1, 2, 3)) < 1e-8 and w[4] > 1e-4, w
    print(f'ARK3 (ARS(3,4,3), lab tableau): order 3 residual {max(w[n] for n in (1, 2, 3)):.1e}, order 4 {w[4]:.1e} PASS')


# ------------------------------------------------------------------ SBDF
def test_sbdf():
    a4, b4 = K.sbdf_coeffs(4)
    assert a4 == [Fr(1, 4), Fr(-4, 3), Fr(3), Fr(-4), Fr(25, 12)] and b4 == [Fr(-1), Fr(4), Fr(-6), Fr(4)], (a4, b4)   # ARW 1995 SBDF4
    a2, b2 = K.sbdf_coeffs(2); assert a2 == [Fr(1, 2), Fr(-2), Fr(3, 2)] and b2 == [Fr(-1), Fr(2)]                     # SSZ SBDF2
    a5, b5 = K.sbdf_coeffs(5)
    assert a5 == [Fr(-1, 5), Fr(5, 4), Fr(-10, 3), Fr(5), Fr(-5), Fr(137, 60)] and b5 == [Fr(1), Fr(-5), Fr(10), Fr(-10), Fr(5)], (a5, b5)
    for r in (4, 5):
        a, b = K.sbdf_coeffs(r)
        for m in range(0, r + 1):          # sum_j a_j j^m = m r^(m-1)  (implicit side c(z) = z^r);  sum_j b_j j^(m-1) = r^(m-1)
            assert sum(a[j] * Fr(j) ** m for j in range(r + 1)) == (m * Fr(r) ** (m - 1) if m else 0), (r, m)
            if m >= 1: assert sum(b[j] * Fr(j) ** (m - 1) for j in range(r)) == Fr(r) ** (m - 1), (r, m)
        assert sum(a[j] * Fr(j) ** (r + 1) for j in range(r + 1)) != (r + 1) * Fr(r) ** r          # order exactly r
    print('SBDF4 = ARW 1995 (25/12, -4, 3, -4/3, 1/4 | 4, -6, 4, -1); SBDF5 = BDF5 + 5th-order extrapolation; split order conditions exact PASS')


# ------------------------------------------------------------------ Adams-Pade
def _series_exp_gamma(p, nterms):
    """Taylor coefficients (in z) of gamma_k(z) (exponential Adams, (2.4)-(2.5)), k < p, to nterms terms (exact)"""
    from math import factorial
    g0 = [Fr(1, factorial(m + 1)) for m in range(nterms + p)]       # (e^z - 1)/z
    G = [g0]
    for k in range(1, p):
        acc = [Fr(0)] * (nterms + p)
        for j in range(k):
            for m in range(len(acc)): acc[m] += G[j][m] / (k - j)
        acc[0] -= 1
        assert acc[0] == 0
        G.append(acc[1:] + [Fr(0)])
    return G


def _series_ratio(num, den, nterms):
    out = []; den = list(den) + [Fr(0)] * nterms; num = list(num) + [Fr(0)] * nterms
    for m in range(nterms):
        v = num[m] - sum(out[i] * den[m - i] for i in range(m))
        out.append(v / den[0])
    return out


def test_adams_pade():
    P, Q, Pk, mn = K.adams_pade_polys(3, 'i')                  # the paper's Example 3.1
    assert mn == (1, 2) and P == [1, Fr(1, 3)] and Q == [1, Fr(-2, 3), Fr(1, 6)]
    assert Pk[0] == [1, Fr(-1, 6)] and Pk[1] == [Fr(1, 2), Fr(-1, 6)] and Pk[2] == [Fr(5, 12), Fr(-1, 6)], Pk
    for case, (mu, nu), q in (('i', (3, 4), 7), ('ii', (4, 5), 9)):
        P, Q, Pk, mn = K.adams_pade_polys(5, case); assert mn == (mu, nu)
        G = _series_exp_gamma(5, q + 2)
        for k in range(5):
            gt = _series_ratio(Pk[k], Q, q + 2)
            first = next(m for m in range(q + 2) if gt[m] != G[k][m])
            assert first == q - k, (case, k, first)          # gt_k - gamma_k = O(z^(q-k)) exactly (Lemma 3.1), not better
        Rs = _series_ratio(P, Q, q + 3)                     # R - e^z = O(z^(q+1))
        from math import factorial
        assert all(Rs[m] == Fr(1, factorial(m)) for m in range(q + 1)) and Rs[q + 1] != Fr(1, factorial(q + 1))
        # Lagrange form == backward-difference form, partial fractions == P/Q, N_j/Q
        import s8_methods as M
        P2, Q2, N, _ = K.adams_pade_lagrange(5, case)
        poles, rho, cij = M.pf_coefficients(P2, Q2, N)
        for zf in (Fr(-1, 640), Fr(-1, 10), Fr(-3), Fr(-1000), Fr(-10 ** 6)):
            ev = lambda a: sum(x * zf ** k for k, x in enumerate(a)); z = float(zf)
            pf = lambda w: sum((2 * (c / (1 - z / p)).real if cpx else (c / (1 - z / p)).real) for (p, cpx), c in zip(poles, w))
            assert abs(pf(rho) - float(ev(P2) / ev(Q2))) <= 1e-13 * max(1.0, abs(float(ev(P2) / ev(Q2)))), (case, zf)
            for j in range(5):
                ex = float(ev(N[j]) / ev(Q2)); assert abs(pf([c[j] for c in cij]) - ex) <= 1e-13 * max(1.0, abs(ex)), (case, zf, j)
            bd = [sum(((-1) ** j) * math.comb(k, j) * ev(Pk[k]) for k in range(j, 5)) for j in range(5)]
            assert all(bd[j] == ev(N[j]) for j in range(5))
        RESULTS[f'AdamsPade5_{case}'] = dict(pade=(mu, nu), classical_order_q=q, poles=[(complex(p).real, complex(p).imag, cpx) for p, cpx in poles],
                                              solves_per_step=sum(2 if cpx else 1 for _, cpx in poles))
    print('Adams-Pade: Example 3.1 reproduced; Pade(3,4) / (4,5): R - e^z = O(z^(q+1)), gt_k - gamma_k = O(z^(q-k)) exactly; '
          'Lagrange form = (3.2); partial fractions match to 1e-13 at z = -1/640 ... -1e6 PASS')


# ------------------------------------------------------------------ the new HERM(3,1): copy check + switch
def test_herm31new_copy():
    from HighOrderIntegration.integrators.sanaa import hermlocked as H
    import s8_herm31new as S
    lk = inspect.getsource(H).split('\n')[S.COPIED_FROM[1] - 1:S.COPIED_FROM[2]]
    mine = inspect.getsource(S.RHEM3HermLockedS8._one_step_solve).split('\n')
    mine = [l for l in mine if '# s8[piece_exit]' not in l and l.strip() != '']
    lk = [l for l in lk if l.strip() != '']
    assert len(mine) == len(lk), (len(mine), len(lk))
    for a, b in zip(mine, lk):
        if '# s8[import]' in a:
            assert b.strip() == 'from ..linear.solvers import KrylovRational' and 'from HighOrderIntegration.integrators.linear.solvers import KrylovRational' in a
        else: assert a == b, (a, b)
    assert inspect.signature(S.RHEM3HermLockedS8.__init__).parameters['piece_exit'].default is False
    print(f'new HERM(3,1): _one_step_solve = hermlocked.py lines {S.COPIED_FROM[1]}-{S.COPIED_FROM[2]} verbatim except the 2 marked lines; switch default off PASS')


# ------------------------------------------------------------------ real case: start-up shared, start work outside C, one run each
def _heat(M=256, T=0.3):
    for p in ('hermes_1d_rerun', 'hermlocked_1d'):
        q = os.path.join(os.path.dirname(HERE), p)
        if q not in sys.path: sys.path.insert(0, q)
    import hermes_cases as HC
    row = [r for r in HC.PART1 if r[0] == 'F1_n1'][0]
    return HC.make_eq(dict(case_id='t', key='F1_n1', family=row[2], kw=dict(row[3], M=M, T=T), M=M))


def test_start_and_runs():
    import s8_methods as M
    from HighOrderIntegration.benchmark import protocols as PR, ledger as LG
    eq = _heat(); N = 80; dt = eq.T / N          # dt 3.75e-3: below the ARK5 stability limit on this case (~4.2e-3)
    lev = {}
    for name in ('SBDF4', 'SBDF5', 'AdamsPade5'):
        s = M.NEW_SCHEMES[name](eq, backend=PR.BACKEND)
        with LG.activate(s.c.led):
            with s.c.led.component('start'): L = s.practical_start(0.0, eq.u0(), dt)
        assert [round(t / dt) for t, _ in L] == list(range(1, s.nhist + 2)), [t for t, _ in L]
        lev[name] = L
    for name, L in lev.items():
        for (t, u), (t2, u2) in zip(L, lev['SBDF5']):
            assert t == t2 and np.array_equal(u, u2), (name, t)
    for name in M.NEW_SCHEMES:
        s = M.NEW_SCHEMES[name](eq, backend=PR.BACKEND)
        u = s.advance(eq.u0(), dt, eq.T, start=PR.START)
        assert u is not None and np.all(np.isfinite(u)), name
        st = dict(s.c.led_start or {}); tot = s.c.led.counts
        assert all(tot.get(k, 0) >= n for k, n in st.items())
        if name in ('SBDF4', 'SBDF5', 'AdamsPade5', 'AdamsPade5-ii'):
            assert s.start_info['start_values'] == 'herm_ramp' and s.c.start_counts['nf'] > 0 and s.c.start_counts['nS'] > 0
            assert all(c == 'start' for (c, k) in st), 'start work outside the start component'
            nsteps = N - (s.nhist + 1); assert s.c.nsteps == nsteps, (name, s.c.nsteps)
        print(f"  {name}: N {N} ok, steps {s.c.nsteps}, n_f {s.c.nf} (start {s.c.start_counts['nf']}), n_S {s.c.nS} (start {s.c.start_counts['nS']})")
    s = M.NEW_SCHEMES['SBDF4'](eq, backend=PR.BACKEND, start_values='reference'); eq.reference()
    u = s.advance(eq.u0(), dt, eq.T, start=PR.START); assert s.start_info['start_values'] == 'reference' and s.c.start_counts['nf'] == 0
    print('start-up: SBDF4 / SBDF5 / AdamsPade5 get bit-identical HERM(1,2) ramp levels; start work booked in the start (outside C); '
          'reference switch works; every new scheme runs on the real heated rod PASS')


if __name__ == '__main__':
    test_ark_order_conditions(); test_ark_sanity_ars343(); test_sbdf(); test_adams_pade(); test_herm31new_copy(); test_start_and_runs()
    import json
    out = os.environ.get('S8_TEST_JSON')
    if out:
        with open(out, 'w') as fh: json.dump(RESULTS, fh, indent=1, default=str)
    print('ALL PASS')
