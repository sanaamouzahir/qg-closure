"""cost lane B2 (21 Oct): exact ledger counts of the linear-algebra primitives (integrators/linear/solvers.py, banded.py,
equations/banded_operator.py). Tiny synthetic operators only. Checks: (1) bit-identical results with the ledger active vs
inactive; (2) the banded / dense factor keys; (3) the phi-action count formulas; (4) the GMRES counts decoded from the
event log == an instrumented pure-python COPY of scipy 1.13.1's gmres (_isolve/iterative.py), full and restarted, with
and without a preconditioner; (5) the partial-fraction combination counts; (6) the scipy-version guard."""
import numpy as np, pytest, scipy, scipy.linalg as sla
from scipy.linalg import get_lapack_funcs
from scipy.sparse.linalg import LinearOperator
from HighOrderIntegration.benchmark import ledger as LG
from HighOrderIntegration.equations.banded_operator import BandedOperator
from HighOrderIntegration.integrators.base import Counters
from HighOrderIntegration.integrators.linear import solvers as SV
from HighOrderIntegration.integrators.linear.solvers import KrylovRational, gmres_charges
from HighOrderIntegration.integrators.linear.banded import Banded, CyclicBandedFactor, shifted

N = 24

def periodic_L(n=N, scale=1.0):
    """periodic tridiagonal (bw = 1, 2 corner entries) and an advective-diffusive variant"""
    d = {-1: np.full(n, 1.2), 0: np.full(n, -2.0), 1: np.full(n, 0.8)}
    return BandedOperator(n, d, {(0, n - 1): 1.2, (n - 1, 0): 0.8}) * scale

@pytest.fixture
def scipy_ok(monkeypatch):
    monkeypatch.setattr(SV, 'GMRES_COUNTS_SCIPY', scipy.__version__)

def comp(led, c): return led.totals_by_comp().get(c, {})

# ---------------- factors and matvecs ----------------
def test_banded_factor_keys_and_bit_identity():
    L = periodic_L(); rng = np.random.default_rng(0); b = rng.standard_normal(N)
    x0 = CyclicBandedFactor(shifted(1.0, L, -0.3)).apply(b)
    xc0 = CyclicBandedFactor(shifted(1.0, L, -(0.2 + 0.1j))).apply(b.astype(complex))
    led = LG.Ledger()
    with LG.activate(led):
        F = CyclicBandedFactor(shifted(1.0, L, -0.3)); x1 = F.apply(b); F.apply(b)
        Fc = CyclicBandedFactor(shifted(1.0, L, -(0.2 + 0.1j))); xc1 = Fc.apply(b.astype(complex))
        y = L @ b; Y = L @ np.stack([b, b], 1)
        Fd = CyclicBandedFactor(shifted(1.0, L, -0.3), dense_fallback_bw=0); xd = Fd.apply(b)
    assert np.array_equal(x0, x1) and np.array_equal(xc0, xc1) and np.array_equal(y, L._matmul(b))
    assert np.allclose(xd, x0, atol=1e-12)
    S = F.S.size; assert S == 2
    assert led.totals_by_key() == {'gbtrf[bw=1,r]': 1, f'wood_setup[bw=1,s={S},r]': 1, 'gbtrs[bw=1,r]': 2, f'wood_apply[bw=1,s={S},r]': 2,
                                   'gbtrf[bw=1,c]': 1, f'wood_setup[bw=1,s={S},c]': 1, 'gbtrs[bw=1,c]': 1, f'wood_apply[bw=1,s={S},c]': 1,
                                   'bmatvec[bw=1,r]': 3, f'dense_lu[n={N},r]': 1, f'dense_solve[n={N},r]': 1}

def test_bmatvec_suppressed_inside_atomic():
    L = periodic_L(); led = LG.Ledger(); v = np.ones(N)
    with LG.activate(led):
        with LG.atomic('L_apply'): L @ v
    assert led.totals_by_key() == {'L_apply': 1}

# ---------------- partial fractions / E^-1 ----------------
DEN3 = [1.0, -1.2, 0.55, -0.08]       # cubic: one real pole + one complex pair (rHEM3-like shared denominator)

def test_inv_op_pf_counts_and_bit_identity():
    rng = np.random.default_rng(1); v = rng.standard_normal(N); dtL = periodic_L(scale=0.1)
    ref = {}
    for be in ('banded', 'krylov'):
        lin = Banded(Counters()) if be == 'banded' else KrylovRational(Counters())
        ref[be] = (lin.inv_op(DEN3, dtL).apply(v), lin.rational_op([0.3, 0.1], DEN3, dtL).apply(v))
    for be in ('banded', 'krylov'):
        c = Counters(); lin = Banded(c) if be == 'banded' else KrylovRational(c); led = LG.Ledger()
        with LG.activate(led):
            op = lin.inv_op(DEN3, dtL); a = op.apply(v); r = lin.rational_op([0.3, 0.1], DEN3, dtL).apply(v)
        assert np.array_equal(a, ref[be][0]) and np.array_equal(r, ref[be][1])
        assert c.nS == 6                                               # the old record counter, unchanged (3 + 3)
        e = comp(led, 'einv'); assert set(led.totals_by_comp()) == {'einv'}
        if be == 'banded':
            assert e == {'gbtrf[bw=1,r]': 2, 'wood_setup[bw=1,s=2,r]': 2, 'gbtrf[bw=1,c]': 2, 'wood_setup[bw=1,s=2,c]': 2,
                         'gbtrs[bw=1,r]': 2, 'wood_apply[bw=1,s=2,r]': 2, 'gbtrs[bw=1,c]': 2, 'wood_apply[bw=1,s=2,c]': 2,
                         f'axpy[n={N}]': 2, f'caxpy[n={N}]': 2}
        else:
            assert e == {f'dense_lu[n={N},r]': 2, f'dense_lu[n={N},c]': 2, f'dense_solve[n={N},r]': 2, f'dense_solve[n={N},c]': 2,
                         f'axpy[n={N}]': 2, f'caxpy[n={N}]': 2}

def test_inv_op_power_form_counts():
    g = 0.4; den = [1.0, -3 * g, 3 * g * g, -g ** 3]; v = np.arange(N, dtype=float); dtL = periodic_L(scale=0.1)
    base = Banded(Counters()).inv_op(den, dtL).apply(v); led = LG.Ledger()
    with LG.activate(led): out = Banded(Counters()).inv_op(den, dtL).apply(v)
    assert np.array_equal(base, out)
    assert comp(led, 'einv') == {'gbtrf[bw=1,r]': 1, 'wood_setup[bw=1,s=2,r]': 1, 'gbtrs[bw=1,r]': 3, 'wood_apply[bw=1,s=2,r]': 3, f'scale[n={N}]': 1}

# ---------------- phi-actions ----------------
def _phi_expected(J, kmax, n, invariant, fact_keys, solve_keys, first=True):
    checks, nc = [], 3
    for m in range(1, J + 1):
        if not (invariant and m == J) and (m == nc):
            checks.append(m); nc = m + max(3, m // 6)
    e = {}
    def add(k, c):
        if c: e[k] = e.get(k, 0) + c
    if first:
        for k in fact_keys: add(k, 1)
    add(f'norm[n={n}]', 1 + J); add(f'scale[n={n}]', 1 + (J - 1 if invariant else J) + 1)
    add(f'dot[n={n}]', J * (J + 1)); add(f'axpy[n={n}]', J * (J + 1) + J)
    for m in checks: add(f'expm_phi[m={m},k={kmax}]', 1)
    add(f'expm_phi[m={J},k={kmax}]', 1)
    for k in solve_keys: add(k, J)
    return e

@pytest.mark.parametrize('be', ['banded', 'krylov'])
def test_phi_counts_and_bit_identity(be):
    rng = np.random.default_rng(2); v = rng.standard_normal(N); dtL = periodic_L(scale=0.05); kmax = 3
    mk = (lambda c: Banded(c)) if be == 'banded' else (lambda c: KrylovRational(c))
    lin0 = mk(Counters()); ph0 = lin0.phi_matrices(dtL, kmax)
    r0 = (lin0.phi_apply(ph0, {0: 1.0, 2: 0.5}, v), lin0.phi_apply(ph0, {1: 1.0}, v))
    c = Counters(); lin = mk(c); ph = lin.phi_matrices(dtL, kmax); led = LG.Ledger()
    with LG.activate(led):
        a = lin.phi_apply(ph, {0: 1.0, 2: 0.5}, v); J = c.nkryphi; snap = dict(comp(led, 'phi'))
        b = lin.phi_apply(ph, {1: 1.0}, v)                     # cache hit: same v
    assert np.array_equal(a, r0[0]) and np.array_equal(b, r0[1])
    assert c.nkryphi == J and c.nphi == 2 and 3 <= J < N
    if be == 'banded':
        fk = ['gbtrf[bw=1,r]', 'wood_setup[bw=1,s=2,r]']; sk = ['gbtrs[bw=1,r]', 'wood_apply[bw=1,s=2,r]']
    else:
        fk = [f'dense_lu[n={N},r]']; sk = [f'dense_solve[n={N},r]']
    assert snap == _phi_expected(J, kmax, N, False, fk, sk)
    hit = {k: comp(led, 'phi')[k] - snap.get(k, 0) for k in comp(led, 'phi') if comp(led, 'phi')[k] != snap.get(k, 0)}
    assert hit == {f'expm_phi[m={J},k={kmax}]': 1, f'axpy[n={N}]': J, f'scale[n={N}]': 1}
    assert set(led.totals_by_comp()) == {'phi'}

# ---------------- GMRES: instrumented copy of scipy 1.13.1 gmres (pure python; counts only) ----------------
def gmres_1131_counted(Amv, b, Mpsolve=None, rtol=1e-9, atol=0.0, restart=None, maxiter=None):
    """scipy 1.13.1 _isolve/iterative.py gmres, x0 = None, callback_type = 'pr_norm', real dtype: the routine's logic
    verbatim with op counters (back-substitution not counted, as in solvers.gmres_charges)"""
    n = len(b); c = {}
    def add(k, m=1):
        if m: c[k] = c.get(k, 0) + m
    matvec = Amv
    def psolve(x):
        if Mpsolve is None: return x
        add('ps_all'); return Mpsolve(x)
    x = np.zeros(n); bnrm2 = np.linalg.norm(b); add('norm')
    atol = max(float(atol), float(rtol) * float(bnrm2))
    if bnrm2 == 0: return b, 0, c
    eps = np.finfo(x.dtype.char).eps; dotprod = np.dot
    if maxiter is None: maxiter = n * 10
    if restart is None: restart = 20
    restart = min(restart, n)
    Mb_nrm2 = np.linalg.norm(psolve(b)); add('norm')
    ptol_max_factor = 1.; ptol = Mb_nrm2 * min(ptol_max_factor, atol / bnrm2); presid = 0.
    lartg = get_lapack_funcs('lartg', dtype=x.dtype)
    v = np.empty([restart + 1, n]); h = np.zeros([restart, restart + 1]); givens = np.zeros([restart, 2])
    for iteration in range(maxiter):
        if iteration == 0:
            r = b.copy(); add('norm')
            if np.linalg.norm(r) < atol: return x, 0, c
        v[0, :] = psolve(r); tmp = np.linalg.norm(v[0, :]); add('norm'); v[0, :] *= (1 / tmp); add('scale')
        S = np.zeros(restart + 1); S[0] = tmp; breakdown = False
        for col in range(restart):
            av = matvec(v[col, :]); add('matvec'); w = psolve(av); add('psolve')
            h0 = np.linalg.norm(w); add('norm')
            for k in range(col + 1):
                tmp = dotprod(v[k, :], w); add('dot'); h[col, k] = tmp; w -= tmp * v[k, :]; add('axpy')
            h1 = np.linalg.norm(w); add('norm'); h[col, col + 1] = h1; v[col + 1, :] = w[:]
            if h1 <= eps * h0: h[col, col + 1] = 0; breakdown = True
            else: v[col + 1, :] *= (1 / h1); add('scale')
            for k in range(col):
                cc, s = givens[k, 0], givens[k, 1]; n0, n1 = h[col, [k, k + 1]]
                h[col, [k, k + 1]] = [cc * n0 + s * n1, -s.conj() * n0 + cc * n1]
            cc, s, mag = lartg(h[col, col], h[col, col + 1]); givens[col, :] = [cc, s]; h[col, [col, col + 1]] = mag, 0
            add(f'small{col + 1}')
            tmp = -np.conjugate(s) * S[col]; S[[col, col + 1]] = [cc * S[col], tmp]; presid = np.abs(tmp)
            if presid <= ptol or breakdown: break
        if h[col, col] == 0: S[col] = 0
        y = np.zeros([col + 1]); y[:] = S[:col + 1]
        for k in range(col, 0, -1):
            if y[k] != 0:
                y[k] /= h[k, k]; tmp = y[k]; y[:k] -= tmp * h[k, :k]
        if y[0] != 0: y[0] /= h[0, 0]
        x += y @ v[:col + 1, :]; add('axpy', col + 1)
        r = b - matvec(x); add('matvec'); add('axpy'); rnorm = np.linalg.norm(r); add('norm')
        if rnorm <= atol: break
        elif breakdown: break
        elif presid <= ptol: ptol_max_factor = max(eps, 0.25 * ptol_max_factor)
        else: ptol_max_factor = min(1.0, 1.5 * ptol_max_factor)
        ptol = presid * min(ptol_max_factor, atol / rnorm)
    info = 0 if (rnorm <= atol) else maxiter
    return x, info, c

def _ref_to_keys(c, n):
    out = {}
    for k, m in c.items():
        if k in ('matvec', 'psolve', 'ps_all'): continue
        key = f'gmres_small[m={k[5:]}]' if k.startswith('small') else f'{k}[n={n}]'
        out[key] = out.get(key, 0) + m
    return out

def _system(n, seed, shift):
    rng = np.random.default_rng(seed); A = np.eye(n) * shift + rng.standard_normal((n, n)) / np.sqrt(n); b = rng.standard_normal(n)
    P = np.diag(np.diag(A)) + np.diag(np.diag(A, 1), 1)
    return A, b, P

@pytest.mark.parametrize('restart,maxiter,withM', [(None, 4, False), (None, 4, True), (3, 30, False), (3, 30, True), (2, 4, True)])
def test_gmres_counts_match_instrumented_scipy_1131(scipy_ok, restart, maxiter, withM):
    n = 30; A, b, P = _system(n, 3, 1.5); Plu = sla.lu_factor(P)
    psolve = (lambda r: sla.lu_solve(Plu, r)) if withM else None
    xr, info_r, cref = gmres_1131_counted(lambda v: A @ v, b, psolve, rtol=1e-9, restart=restart or n, maxiter=maxiter)
    lin = KrylovRational(Counters(), rtol=1e-9, restart=restart, maxiter=maxiter)
    op = LinearOperator((n, n), matvec=lambda v: A @ v, dtype=float)
    M = LinearOperator((n, n), matvec=psolve, dtype=float) if withM else None
    try: x0 = lin._gmres(op, b, M); err0 = None
    except RuntimeError as e: x0, err0 = None, str(e)
    led = LG.Ledger()
    with LG.activate(led):
        try: x1 = lin._gmres(op, b, M); err1 = None
        except RuntimeError as e: x1, err1 = None, str(e)
    assert err0 == err1 and ((x0 is None and info_r != 0) or (np.array_equal(x0, x1) and info_r == 0))
    if x0 is not None: assert np.allclose(x0, xr, rtol=0, atol=1e-12)
    assert comp(led, 'gmres') == _ref_to_keys(cref, n)
    assert set(led.totals_by_comp()) == {'gmres'}
    if restart == 3: assert cref['matvec'] > 2 * 3                 # several restart cycles really ran

def test_gmres_newton_banded_precond_counts(scipy_ok):
    """Newton-GMRES with the exact tangent and the banded shiftL preconditioner: psolves = gbtrs in 'gmres', the factor in
    'precond_build', vector ops == the instrumented copy, solution bit-identical"""
    L = periodic_L(scale=0.2); Ad = L.toarray(); J = np.eye(N) - 0.5 * Ad + 0.05 * np.random.default_rng(4).standard_normal((N, N))
    u = np.zeros(N); g = np.random.default_rng(5).standard_normal(N); jmv = lambda uc, v: J @ v; pre = ('shiftL', 0.5, L)
    lin = Banded(Counters()); x0 = lin.newton_solve(None, None, u, g, pre, jmv)
    c = Counters(); lin = Banded(c); led = LG.Ledger()
    with LG.activate(led): x1 = lin.newton_solve(None, None, u, g, pre, jmv)
    assert np.array_equal(x0, x1)
    F = CyclicBandedFactor(shifted(1.0, L, -0.5))
    _, _, cref = gmres_1131_counted(lambda v: J @ v, -g, F.apply, rtol=lin.rtol, restart=N, maxiter=lin.maxiter)
    gm = dict(comp(led, 'gmres'))
    assert gm.pop('gbtrs[bw=1,r]') == cref['ps_all'] and gm.pop('wood_apply[bw=1,s=2,r]') == cref['ps_all']
    assert gm == _ref_to_keys(cref, N)
    assert comp(led, 'precond_build') == {'gbtrf[bw=1,r]': 1, 'wood_setup[bw=1,s=2,r]': 1}
    assert c.nkry == sum(v for k, v in cref.items() if k.startswith('small'))

def test_gmres_charges_zero_rhs():
    assert gmres_charges([], 7, b_nonzero=False) == {'norm[n=7]': 1}

def test_gmres_scipy_version_guard(monkeypatch):
    """another scipy: the solve is unchanged, an unpriceable sentinel key is charged, price_run fails naming it"""
    monkeypatch.setattr(SV, 'GMRES_COUNTS_SCIPY', '0.0.0')
    n = 5; op = LinearOperator((n, n), matvec=lambda v: 2 * v, dtype=float); lin = KrylovRational(Counters())
    x0 = lin._gmres(op, np.ones(n), None); led = LG.Ledger()
    with LG.activate(led): x1 = lin._gmres(op, np.ones(n), None)
    assert np.array_equal(x0, x1)
    key = f'GMRES_COUNTS_UNVERIFIED[scipy={scipy.__version__},derived=0.0.0]'
    assert led.totals_by_key()[key] == 1
    prices = {k: 1.0 for k in led.totals_by_key() if k != key}; prices['f'] = 1.0
    with pytest.raises(ValueError, match='GMRES_COUNTS_UNVERIFIED'): LG.price_run(led, prices)

# ---------------- newton() vector algebra (component 'newton') ----------------
def test_newton_vector_ops_and_bit_identity():
    n = 12; rng = np.random.default_rng(6); A = 3 * np.eye(n) + 0.3 * rng.standard_normal((n, n)); b = 5 * rng.standard_normal(n)
    G = lambda u: A @ u + 0.5 * u ** 3 - b; jac = lambda u: A + np.diag(1.5 * u ** 2)
    from HighOrderIntegration.integrators.linear.solvers import newton, DenseExact
    u0, it0 = newton(G, jac, np.zeros(n), DenseExact(Counters()), counters=Counters())
    c = Counters(); led = LG.Ledger()
    with LG.activate(led): u1, it1 = newton(G, jac, np.zeros(n), DenseExact(c), counters=c)
    assert np.array_equal(u0, u1) and it0 == it1 and it1 >= 2
    nb = getattr(c, 'nbacktrack', 0)
    assert comp(led, 'newton') == {f'vop[n={n}]': 1, f'norm[n={n}]': 2 + it1 + (it1 - 1) + nb, f'axpy[n={n}]': 2 * (it1 - 1) + nb + 1}
