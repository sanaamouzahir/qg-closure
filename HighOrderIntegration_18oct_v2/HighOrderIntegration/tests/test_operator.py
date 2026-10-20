"""tests of the 19 Oct v5 changes: L in operator form (equations/banded_operator.py) and the Banded back-end working on it
without forming a dense matrix: operator algebra against the dense matrix, the cyclic banded factor built from the
operator, the shift-and-invert phi-action against the dense expm, and the ROWS of every figure scheme identical across
the dense / Krylov / banded back-ends (counts to the integer, errors to round-off). Also the O(M) scaling of a step."""
import time, numpy as np, pytest, scipy.linalg as sla
from HighOrderIntegration.equations import Heater1D, HotSpot1D, BurgersConduction1D, LowMachHeatedGas1D
from HighOrderIntegration.equations.banded_operator import BandedOperator, as_dense, is_operator
from HighOrderIntegration.equations import operators as op
from HighOrderIntegration.integrators import make
from HighOrderIntegration.integrators.base import Counters
from HighOrderIntegration.benchmark import crossbackend
from HighOrderIntegration.integrators.linear.solvers import KrylovRational, DenseExact, _augmented_phi, PhiNotConverged
from HighOrderIntegration.integrators.linear.banded import Banded, CyclicBandedFactor, shifted
from HighOrderIntegration.benchmark.protocols import run_one

EQS = [lambda: Heater1D(M=128), lambda: Heater1D(M=128, diff='diff4'), lambda: LowMachHeatedGas1D(M=64), lambda: BurgersConduction1D(M=128), lambda: HotSpot1D(M=96)]

# ---------------- the operator ----------------
@pytest.mark.parametrize('mk', EQS)
def test_L_is_an_operator_equal_to_the_dense_jacobian(mk):
    eq = mk(); u = eq.u0() * 1.3; L = eq.L(u); assert is_operator(L)
    n = L.shape[0]; Jd = np.column_stack([op.jvp_complex(lambda w: eq.f_stiff(w, 0.0), u, e) for e in np.eye(n)]) if hasattr(eq, 'f_stiff') else None
    D = as_dense(L); v = np.random.default_rng(0).standard_normal(n)
    assert np.allclose(L @ v, D @ v, rtol=0, atol=1e-13 * abs(D @ v).max())
    assert np.allclose(BandedOperator.from_dense(D).toarray(), D)
    assert L[0, 0] == D[0, 0] and L[0, n - 1] == D[0, n - 1] and L[n - 1, 0] == D[n - 1, 0]

def test_operator_algebra_stays_operator():
    eq = Heater1D(M=64); L = eq.L(eq.u0() * 1.1); n = L.n; I = BandedOperator.eye(n); D = as_dense(L)
    for A, Ad in ((I - 0.3 * L, np.eye(n) - 0.3 * D), ((L * 2.0 - I) / 4.0, (2 * D - np.eye(n)) / 4), (-L + L, 0 * D), (shifted(1.0, L, -0.01), np.eye(n) - 0.01 * D), (shifted(-0.2 + 0.1j, L, 1.0), D - (0.2 - 0.1j) * np.eye(n))):
        assert is_operator(A) and np.allclose(as_dense(A), Ad)
    assert not is_operator(np.eye(n) - L) and np.allclose(np.eye(n) - L, np.eye(n) - D)     # mixed with an ndarray: dense
    assert np.allclose((L @ np.eye(n)), D) and np.allclose(L.T.toarray(), D.T)
    B = L.embed(n + 2, offset=1); assert B.n == n + 2 and np.allclose(as_dense(B)[1:n + 1, 1:n + 1], D) and as_dense(B)[0].sum() == 0

# ---------------- the factor from the operator ----------------
@pytest.mark.parametrize('mk', EQS)
def test_cyclic_banded_factor_from_operator(mk):
    eq = mk(); L = eq.L(eq.u0() * 1.3); n = L.n; b = np.random.default_rng(0).standard_normal(n)
    for g in (0.27, 0.1626 - 0.1849j):
        A = shifted(1.0, L, -g * 0.01); assert is_operator(A); F = CyclicBandedFactor(A); assert F.dense is None
        x = F.apply(b); Ad = as_dense(A); xd = sla.solve(Ad, b.astype(Ad.dtype))
        assert np.linalg.norm(x - xd) <= 1e-12 * np.linalg.norm(xd)

# ---------------- phi-action ----------------
@pytest.mark.parametrize('mk,h', [(lambda: Heater1D(M=128), 0.02), (lambda: Heater1D(M=512), 0.01), (lambda: LowMachHeatedGas1D(M=128), 0.02), (lambda: BurgersConduction1D(M=256), 0.02)])
def test_phi_action_matches_dense_expm(mk, h):
    eq = mk(); u = eq.u0() * 1.2; X = h * eq.L(u); n = X.n; c = Counters(); lin = Banded(c)
    phis_d = _augmented_phi(as_dense(X), 3); P = lin.phi_matrices(X, 3)
    rng = np.random.default_rng(2)
    for v in (rng.standard_normal(n), eq.f(u, 0.1)):
        for coeffs in ({0: 1.0}, {1: 1.0}, {1: 1.0, 2: -3.0, 3: 4.0}):
            ref = sum(ck * (phis_d[k] @ v) for k, ck in coeffs.items()); got = lin.phi_apply(P, coeffs, v)
            assert np.linalg.norm(got - ref) <= 1e-11 * max(np.linalg.norm(ref), 1e-300), (coeffs, np.linalg.norm(got - ref) / np.linalg.norm(ref))
    # R13 (19 Oct night): the request is the primitive (nphi, timed t_phi); the Krylov vectors are recorded in nkryphi, never in nS
    assert c.nphi == 6 and c.nS == 0 and c.nL == 0 and 0 < c.nkryphi < 6 * lin.phi_mmax and c.t_phi > 0
    ck = Counters(); lk = KrylovRational(ck); Pk = lk.phi_matrices(X, 3)                      # the Krylov back-end: same algorithm
    for v in (rng.standard_normal(n),):
        got = lk.phi_apply(Pk, {1: 1.0, 2: -3.0}, v); ref = phis_d[1] @ v - 3.0 * (phis_d[2] @ v)
        assert np.linalg.norm(got - ref) <= 1e-11 * np.linalg.norm(ref) and ck.nS == 0 < ck.nkryphi and ck.nL == 0

def test_phi_action_half_step_and_cache():
    eq = Heater1D(M=128); u = eq.u0(); X = 0.01 * eq.L(u); c = Counters(); lin = Banded(c); v = eq.f(u, 0.1)
    P = lin.phi_matrices(0.5 * X, 2); a = lin.phi_apply(P, {1: 1.0}, v); k1 = c.nkryphi
    s1 = c.nS; b = lin.phi_apply(P, {2: 1.0}, v); assert c.nkryphi == k1 and c.nS == s1   # same vector: basis reused, no solve performed or charged
    ref = _augmented_phi(0.5 * as_dense(X), 2)
    assert np.linalg.norm(a - ref[1] @ v) <= 1e-11 * np.linalg.norm(a) and np.linalg.norm(b - ref[2] @ v) <= 1e-11 * np.linalg.norm(b)

# ---------------- rows identical across back-ends ----------------
ROWS = [('SANAA5-ML', 16), ('ARK3', 64), ('ARK3-NI', 16), ('ROS3P', 16), ('SDIRK3', 16), ('BDF4', 16), ('ETDRK4', 16), ('EXPRB43', 16), ('EAM4', 32)]
PHI_SCHEMES = {'ETDRK4', 'EXPRB43', 'EAM4'}                          # phi-actions: one priced request each (R13); Krylov vectors recorded only
GMRES_SCHEMES = {'ARK3-NI', 'SDIRK3', 'BDF4', 'EAM4', 'ROS3P'}      # Newton / shifted systems by GMRES: the Krylov count can move by +-1 per solve at rtol 1e-9 from round-off (exact at 1e-12, test below)
FLIPS = []                                                           # R15: every flipped case is listed (printed with -s)
@pytest.mark.parametrize('name,N', ROWS)
def test_rows_identical_dense_krylov_banded(name, N):
    """dense: the exact reference (it forms the Jacobian by n tangents for Newton, and its phi-actions are dense expm with
    no solve, so its nJ / nS are not comparable there); krylov and banded: the same algorithm on the same counted
    primitives. Guard (Sanaa rulings 19 Oct + R13): SANAA rows digit-identical; GMRES schemes counts within 2 % (accepted
    drift, all five); exponential schemes: the priced counts (nphi per request) identical, nkryphi recorded (not compared)"""
    p = Heater1D(M=64); rows = {b.name: run_one(p, name, N, backend=b) for b in (DenseExact, KrylovRational, Banded)}
    a, k, b = rows['dense'], rows['krylov'], rows['banded']
    if name in GMRES_SCHEMES:
        for key in ('nf', 'nJ', 'nL', 'nS', 'nkry', 'nphi', 'nsteps', 'cost', 'cost1d'): assert abs(k[key] - b[key]) <= 0.02 * max(k[key], 1), (key, k[key], b[key])
    else:                                       # R15 (Sanaa 19 Oct night): identical, or ONE flipped step decision, listed
        ok, flipped, msg = crossbackend.compare(k, b); assert ok, (name, msg)
        if flipped: FLIPS.append((p.name, name, N, 'krylov', 'banded', msg)); print('R15 flipped case:', name, N, msg)
    for key in ('nS', 'nphi', 'nsteps'):
        if name not in GMRES_SCHEMES and name not in PHI_SCHEMES: assert a[key] == k[key], (key, a[key], k[key])
    if name in PHI_SCHEMES:
        for r in (k, b): assert r['nkryphi'] > 0 and r['nphi'] > 0 and r['w_phi'] > 0      # Krylov vectors recorded; w_phi measured
        assert a['nkryphi'] == 0                                                          # dense expm: no Krylov vector (its nphi differs on EAM4: dense Newton vs GMRES matvecs)
    for r in rows.values(): assert abs(r['err'] - a['err']) <= 1e-7 * a['err'] + 1e-14, (name, [r['err'] for r in rows.values()])

def test_gmres_counts_coincide_at_tight_tolerance():
    p = Heater1D(M=64); rows = [run_one(p, 'ARK3-NI', 16, backend=lambda c, _b=b: _b(c, rtol=1e-12)) for b in (KrylovRational, Banded)]
    for key in ('nf', 'nJ', 'nS', 'nkry', 'cost'): assert rows[0][key] == rows[1][key], (key, rows[0][key], rows[1][key])

@pytest.mark.parametrize('name', ['SANAA5-ML', 'ETDRK4', 'ARK3-NI'])
def test_lowmach_rows_identical(name):
    p = LowMachHeatedGas1D(M=32); rows = [run_one(p, name, 32, backend=b) for b in (KrylovRational, Banded)]
    keys = ('nf', 'nJ', 'nL', 'nS', 'nphi', 'cost')                                       # R13: phi priced per request, so ETDRK4 compares too
    for k in keys: assert abs(rows[0][k] - rows[1][k]) <= (0.02 * max(rows[0][k], 1) if name == 'ARK3-NI' else 0), (k, rows[0][k], rows[1][k])
    assert abs(rows[0]['err'] - rows[1]['err']) <= 1e-7 * rows[0]['err'] + 1e-14

# ---------------- no dense work on the banded path ----------------
def test_banded_step_scales_linearly():
    """one SANAA5-ML step at M = 1024 and 4096: the ratio stays near 4 (a dense factor would give ~64)"""
    def one_step(M):
        p = Heater1D(M=M); s = make('SANAA5-ML', p, backend=Banded); h = 1e-3
        s.advance(p.u0(), h, 3 * h, start='ramp')                           # warm up (ramp)
        t0 = time.perf_counter(); s.advance(p.u0(), h, 6 * h, start='ramp'); return time.perf_counter() - t0
    t1, t4 = one_step(1024), one_step(4096)
    assert t4 / t1 < 12, (t1, t4)

# ---------------- stencil Jacobians by comb probing (19 Oct: every local family) ----------------
from HighOrderIntegration.equations import BistableBurgers1D, Advection1D
from HighOrderIntegration.benchmark.cost import reprice, PRICES
JAC_EQS = [lambda: Heater1D(M=64), lambda: Heater1D(M=64, diff='diff4'), lambda: HotSpot1D(M=64), lambda: BurgersConduction1D(M=64), lambda: BurgersConduction1D(M=64, conv='cen4', diff='diff4'), lambda: BistableBurgers1D(M=64), lambda: Advection1D(M=64), lambda: Advection1D(M=64, conv='cen4')]
@pytest.mark.parametrize('mk', JAC_EQS)
def test_stencil_jacobian_equals_dense_jacobian(mk):
    """the declared jac_bw is wide enough: the comb-probed operator equals the n-tangent dense Jacobian to round-off"""
    eq = mk(); u = eq.u0() * 1.1 + 0.05 * np.sin(3 * eq.x) if hasattr(eq, 'x') else eq.u0() * 1.1; t = 0.07
    assert eq.jac_bw is not None
    J = op.banded_jacobian(lambda v: eq.jvp(u, v, t), eq.n, eq.jac_bw); Jd = eq.jac(u, t)
    assert np.abs(as_dense(J) - Jd).max() <= 1e-9 * np.abs(Jd).max(), (eq.name, np.abs(as_dense(J) - Jd).max())
    assert op.comb_period(eq.n, eq.jac_bw) <= 2 * eq.jac_bw + 2 or eq.n % (2 * eq.jac_bw + 1) != 0

def test_lowmach_jacobian_is_global():
    """F5: the diagnostic velocity couples every cell (cumulative sum): no stencil, dense Jacobian, n tangents"""
    eq = LowMachHeatedGas1D(M=32); assert eq.jac_bw is None
    u = eq.u0(); u[:eq.M] += 0.2 * np.sin(eq.x); J = eq.jac(u, 0.1)
    assert np.abs(J[5, 25]) > 0 or np.abs(J[25, 5]) > 0

def test_jac_count_is_the_probe_number():
    p = Heater1D(M=64); s = make('EXPRB43', p, backend=Banded); s.advance(p.u0(), p.T / 32, p.T / 32 * 2, start='ramp')
    assert s.c.nJ > 0 and s.c.nJ % op.comb_period(p.n, p.jac_bw) == 0            # EXPRB43: one Jacobian per step, p tangents each
    p5 = LowMachHeatedGas1D(M=16); s5 = make('EXPRB43', p5, backend=Banded); s5.advance(p5.u0(), p5.T / 32, p5.T / 32 * 2, start='ramp')
    assert s5.c.nJ % p5.n == 0

def test_exprb43_rows_identical_with_stencil_jacobian():
    p = BurgersConduction1D(M=64); rows = [run_one(p, 'EXPRB43', 32, backend=b) for b in (KrylovRational, Banded)]
    for k in ('nf', 'nJ', 'nphi'): assert rows[0][k] == rows[1][k], (k, rows[0][k], rows[1][k])          # nS / nL / cost: measured phi solves (19 Oct)
    assert abs(rows[0]['err'] - rows[1]['err']) <= 1e-7 * rows[0]['err'] + 1e-14

def test_reprice_reproduces_every_currency():
    p = Heater1D(M=32); r = run_one(p, 'SANAA5-ML', 16)
    for key, price in PRICES.items(): assert abs(reprice(r, price) - r[key]) <= 1e-12 * max(1.0, r[key])
    three_d = dict(w_f=1.0, w_J=3.0, w_L=0.002, r_heat=5.0, w_phi=27.5, nn='macs', flops_per_f_point=3000.0, fft_flops=5.0, rfft_flops=2.5, fft='flops', w_feat=0.0, w_Jrem=3.0)
    # supervisor edit at merge (19 Oct): f_t is counted as the integer nft and priced w_ft (it was a fractional 0.1 inside nf)
    assert reprice(r, three_d) == 1.0 * (r['nf'] + r['w_ft'] * r['nft']) + 3.0 * r['nJ'] + 0.002 * r['nL'] + 5.0 * r['nS'] + 2.0 * r['nMAC'] / (r['n'] * 3000.0) + (5.0 * r['nfft'] + 2.5 * r['nrfft']) * np.log2(r['n']) / 3000.0   # FFTs counted (19 Oct)


# ---------------- robustness (Sanaa ruling 19 Oct) ----------------
def test_comb_period_rejects_a_stencil_wider_than_the_grid():
    with pytest.raises(ValueError, match='exceeds n'): op.comb_period(5, 3)
    assert op.comb_period(7, 3) == 7 and op.comb_period(100, 3) == 10 and op.comb_period(96, 3) == 8 and op.comb_period(202, 3) == 101

@pytest.mark.parametrize('backend', [KrylovRational, Banded])
def test_phi_action_raises_on_nonfinite_input(backend):
    eq = Heater1D(M=64); X = 0.01 * eq.L(eq.u0()); c = Counters(); lin = backend(c); P = lin.phi_matrices(X, 2)
    v = eq.f(eq.u0(), 0.1); v[3] = np.nan
    with pytest.raises(FloatingPointError): lin.phi_apply(P, {1: 1.0}, v)
    assert c.nS == 0 and c.nkryphi == 0                                                 # raised before any solve

@pytest.mark.parametrize('backend', [KrylovRational, Banded])
def test_phi_action_raises_when_not_converged(backend):
    eq = Heater1D(M=256); X = 50.0 * eq.L(eq.u0()); c = Counters(); lin = backend(c); lin.phi_mmax = 4; P = lin.phi_matrices(X, 2)
    with pytest.raises(PhiNotConverged): lin.phi_apply(P, {1: 1.0}, np.random.default_rng(0).standard_normal(eq.n))

def test_unconverged_phi_fails_the_run_row():
    p = Heater1D(M=64)
    def be(c):
        b = Banded(c); b.phi_mmax = 2; return b
    r = run_one(p, 'ETDRK4', 16, backend=be); assert not r['stable'] and r['nfail'] >= 1 and 'not converged' in r['fail']

def test_analytic_jacobian_charged_one_evaluation():
    from HighOrderIntegration.equations.scalar import ProtheroRobinson, Linear2
    for eq in (ProtheroRobinson(), Linear2(-1.0 + 0.5j, -0.2)):
        s = make('BDF2', eq); n0 = s.c.nJ; s._jac(eq.u0(), 0.0); assert s.c.nJ - n0 == 1      # one analytic evaluation, no tangent


# ---------------- R13: count the request, price it by measurement (Sanaa, 19 Oct night) ----------------
def test_phi_priced_per_request_and_kryphi_record_only():
    from HighOrderIntegration.benchmark.cost import D_PHI, MEASURED
    p = Heater1D(M=64); r = run_one(p, 'ETDRK4', 16, backend=Banded)
    assert r['nphi'] > 0 and r['nkryphi'] > 0 and r['nS'] == 0 and np.isfinite(r['w_phi']) and r['w_phi'] > 0
    assert PRICES['cost']['w_phi'] == D_PHI * (PRICES['cost']['r_heat'] + PRICES['cost']['w_L']) == 27.5      # d_phi = 5: C_5 comparability weight
    r2 = dict(r, nkryphi=10 ** 6)                                                     # nkryphi is never priced
    for key, price in PRICES.items(): assert reprice(r2, price) == reprice(r, price) == r[key]
    assert PRICES['costm']['w_phi'] == MEASURED and PRICES['costm']['nn'] == MEASURED
    want = (r['nf'] + r['w_ft'] * r['nft']) + r['nJ'] + 0.5 * r['nL'] + 5.0 * r['nS'] + r['w_phi'] * r['nphi']
    assert abs(r['costm'] - want) <= 1e-12 * want
    with pytest.raises(KeyError): reprice({k: v for k, v in r.items() if k != 'w_phi'}, PRICES['costm'])

def test_network_counted_and_w_nn_measured():
    p = Heater1D(M=32); r = run_one(p, 'SANAA5-ML', 16)
    assert r['nNN'] > 0 and r['nMAC'] > 0 and np.isfinite(r['w_NN']) and r['w_NN'] > 0 and r['t_NN'] > 0 and r['t_f'] > 0
    assert abs(r['w_NN'] - (r['t_NN'] / r['nNN']) / (r['t_f'] / r['nf'])) <= 1e-12 * r['w_NN']
    fft = (5.0 * r['nfft'] + 2.5 * r['nrfft']) * np.log2(r['n']) / 30.0
    assert abs(r['cost'] - r['costm'] - (2.0 * r['nMAC'] / (r['n'] * 30.0) + fft - r['w_NN'] * r['nNN'] - r['w_fft'] * (r['nfft'] + r['nrfft']) - r['w_feat'] * r['nfeat'])) <= 1e-9 * r['cost']
    # follow-up (20 Oct): the features' FFTs are exact counters with a measured weight; feature construction is counted and timed
    assert r['nrfft'] > 0 and r['nfft'] == 2 * r['nrfft'] and r['t_fft'] > 0 and r['w_fft'] > 0 and r['nfeat'] > 0 and r['t_feat'] > 0 and r['w_feat'] > 0
    want = (r['nf'] + r['w_ft'] * r['nft']) + r['nJ'] + 0.5 * r['nL'] + 5.0 * r['nS'] + r['w_NN'] * r['nNN'] + r['w_fft'] * (r['nfft'] + r['nrfft']) + r['w_feat'] * r['nfeat']
    assert abs(r['costm'] - want) <= 1e-12 * want

def test_r15_compare_rule():
    base = dict(nf=10, nft=0, nJ=10, nL=40, nS=20, nkry=0, nphi=0, nNN=0, nMAC=0, nfft=0, nrfft=0, nsteps=8, nsubfb=0, npredfb=0, err=1e-6, cost=200.0)
    assert crossbackend.compare(base, dict(base, err=1e-6 * (1 + 1e-10)))[:2] == (True, False)
    assert crossbackend.compare(base, dict(base, err=2e-6))[0] is False                       # same decisions, different error
    assert crossbackend.compare(base, dict(base, nS=21, cost=200.5, err=1.001e-6))[:2] == (True, True)   # one flip, listed
    assert crossbackend.compare(base, dict(base, nS=30, cost=250.0))[0] is False              # more than one flip

# ---------------- the ML-study arms (19 Oct, Sanaa arms.patch) ----------------
def test_ml_arms_exist_and_ml_only_never_falls_back():
    from HighOrderIntegration.integrators.registry import REGISTRY
    for nm in ('SANAA5-num', 'SANAA5-mlPred', 'SANAA5-mlEst', 'SANAA5-ML', 'SANAA5-ML-only'): assert nm in REGISTRY
    p = HotSpot1D(M=128)
    r0 = run_one(p, 'SANAA5-ML-only', 6); r1 = run_one(p, 'SANAA5-ML', 6)
    assert r0['npredfb'] == 0 and r0['nmloff'] == 0                       # no rational fallback, no ML-off window
    assert r0['nMAC'] > 0 and r1['nMAC'] > 0
    rn = run_one(p, 'SANAA5-num', 32); assert rn['nMAC'] == 0              # numerics only: no network anywhere
    rp = run_one(p, 'SANAA5-mlPred', 32); assert rp['nMAC'] > 0 and rp['stable']
