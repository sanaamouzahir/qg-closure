"""tests of the 10 Nov L-form speed-up (equations/operators.py LFORM_MODE; cost items 1 + 2 of
herm_1d_g7_cost_optimizations_20261110.md). Baseline = the production probe path, run through the SAME functions with the
switch at 'legacy' (never re-implemented here).

  item 1 ('vec' vs 'legacy'): BIT-IDENTICAL operators (every diagonal byte for byte, the corner dict equal INCLUDING its
         insertion order, so the matvec's np.add.at order is the same) on random states, every family F1-F11 (+ F5, the
         deferred acoustics block), variants diff2/diff4 x arith/harm x exact/frozen, M = 256, 512, 1024, 2048; also the full
         banded Jacobian of f (Integrator._jac's banded_jacobian(eq.jvp)) and the dense=True path.
  item 2 ('analytic' vs 'legacy'): max |L_new - L_probe| / max |L_probe| <= TOL_REL = 1e-12 on the states of every case of
         the 1-D HERMES rerun (hermes_cases.all_cases(): 52 (setting, M) cells, built by the real case code): u0, u0 + a
         smooth perturbation, a random admissible state, and at M = 256 a developed state from the production SSPRK3.
Run one file at a time (laptop RAM): python -m pytest -q tests/test_lform_speed.py"""
import os, sys, json, numpy as np, pytest
from HighOrderIntegration.equations import operators as op
from HighOrderIntegration.equations import FAMILIES, LowMachHeatedGas1D
from HighOrderIntegration.equations.acoustics import Acoustics1D
from HighOrderIntegration.equations.banded_operator import BandedOperator

MS = (256, 512, 1024, 2048)
TOL_REL = 1e-12
HERE = os.path.dirname(os.path.abspath(__file__))
RERUN = os.path.join(HERE, '..', 'HighOrderIntegration', 'ml', 'hermes_1d_rerun')


class mode:
    """context: LFORM_MODE set inside, restored after"""
    def __init__(self, m): self.m = m
    def __enter__(self): self.old = op.set_lform_mode(self.m)
    def __exit__(self, *a): op.set_lform_mode(self.old)


def _state(eq, rng):
    """a random admissible state (smooth + noise) inside the family's physical range"""
    M = eq.M; x = eq.x
    lo, hi = getattr(eq, 'BOX', (0.4, 2.5))
    if type(eq).__name__ == 'CubicFlux1D': lo, hi = -1.2, 1.2
    lo, hi = max(lo, -1.2) + 0.1, min(hi, 2.5) - 0.1
    mid, amp = 0.5 * (lo + hi), 0.4 * (hi - lo)
    u = mid + amp * (0.6 * np.sin(x + rng.uniform(0, 6)) + 0.3 * np.sin(3 * x) + 0.1 * rng.uniform(-1, 1, M))
    if isinstance(eq, LowMachHeatedGas1D): return np.concatenate([u, [1.3]])
    return u


def _same_operator(A, B):
    assert type(A) is BandedOperator and type(B) is BandedOperator
    assert A.n == B.n and A.dtype == B.dtype and list(A.diags) == list(B.diags)
    for d in A.diags: assert A.diags[d].tobytes() == B.diags[d].tobytes(), f'diagonal {d} differs'
    assert list(A.corners.items()) == list(B.corners.items()), 'corners differ (value or insertion order)'
    assert A._ci.tobytes() == B._ci.tobytes() and A._cj.tobytes() == B._cj.tobytes() and A._cv.tobytes() == B._cv.tobytes()


def _entries(A):
    """{(i, j): value} of a BandedOperator (valid diagonal positions + corners)"""
    n = A.n; out = {}
    for d, a in A.diags.items():
        i = np.arange(max(0, -d), min(n, n - d)); out.update(zip(zip(i.tolist(), (i + d).tolist()), a[i].tolist()))
    for k, v in A.corners.items(): out[k] = out.get(k, 0.0) + complex(v).real
    return out


def _rel_diff(A, B):
    ea, eb = _entries(A), _entries(B); keys = set(ea) | set(eb)
    diff = max(abs(ea.get(k, 0.0) - eb.get(k, 0.0)) for k in keys); scale = max(abs(v) for v in eb.values())
    return diff / scale


def _families():
    """(id, constructor(M)) for every family and the variants that change the operator (stencil, face mean, L variant)"""
    out = []
    for fid, cls in FAMILIES.items():
        out.append((f'{fid}', lambda M, c=cls: c(M=M)))
    out += [('F1_diff4', lambda M: FAMILIES['F1'](M=M, diff='diff4')),
            ('F1_harm', lambda M: FAMILIES['F1'](M=M, kmode='harm')),
            ('F2_diff4_harm', lambda M: FAMILIES['F2'](M=M, diff='diff4', kmode='harm')),
            ('F1_frozen', lambda M: FAMILIES['F1'](M=M, Lvar='frozen')),
            ('F3_n3_cen4', lambda M: FAMILIES['F3'](M=M, conv='cen4')),
            ('F5_diff4', lambda M: LowMachHeatedGas1D(M=M, diff='diff4')),
            ('F5_frozen', lambda M: LowMachHeatedGas1D(M=M, Lvar='frozen')),
            ('F8_n1_harm', lambda M: FAMILIES['F8'](M=M, n_exp=1.0, kmode='harm'))]
    return out

FAMS = _families()


# ------------------------------------------------------------------------------------------------ item 1: bit identity
@pytest.mark.parametrize('M', MS)
@pytest.mark.parametrize('fid,mk', FAMS, ids=[f for f, _ in FAMS])
def test_vec_assembly_bit_identical(fid, mk, M):
    rng = np.random.default_rng(1000 + M)
    for rep in range(2):
        eq = mk(M); u = _state(eq, rng)
        with mode('legacy'): A = eq.L(u)
        with mode('vec'): B = eq.L(u)
        _same_operator(A, B)
        bw = getattr(eq, 'jac_bw', None)
        if bw is not None:                               # the full banded Jacobian of f (Integrator._jac_body: Newton / Rosenbrock / exponential schemes)
            t = 0.37 * eq.T
            with mode('legacy'): Ja = op.banded_jacobian(lambda v: eq.jvp(u, v, t), eq.n, bw)
            with mode('vec'): Jb = op.banded_jacobian(lambda v: eq.jvp(u, v, t), eq.n, bw)
            _same_operator(Ja, Jb)
            if rep == 0 and M == 256:
                with mode('legacy'): Da = op.banded_jacobian(lambda v: eq.jvp(u, v, t), eq.n, bw, dense=True)
                with mode('vec'): Db = op.banded_jacobian(lambda v: eq.jvp(u, v, t), eq.n, bw, dense=True)
                assert Da.tobytes() == Db.tobytes()


@pytest.mark.parametrize('M', MS)
def test_vec_assembly_bit_identical_acoustics(M):
    eq = Acoustics1D(M=M); w = np.random.default_rng(M).standard_normal(2 * M)
    with mode('legacy'): A = eq.L(w)
    with mode('vec'): B = eq.L(w)
    _same_operator(A, B)


@pytest.mark.parametrize('n,bw', [(8, 1), (12, 1), (16, 3), (9, 2), (30, 3), (7, 3)])
def test_vec_assembly_bit_identical_small_and_odd_n(n, bw):
    """small / non-power-of-two n (p = 2 bw + 1 or the next divisor; heavy wrap): the general case of the scatter"""
    rng = np.random.default_rng(n * 10 + bw); A0 = np.zeros((n, n))
    for i in range(n):
        for d in range(-bw, bw + 1): A0[i, (i + d) % n] = rng.standard_normal()
    jvp = lambda e: A0 @ e
    with mode('legacy'): A = op.banded_jacobian(jvp, n, bw)
    with mode('vec'): B = op.banded_jacobian(jvp, n, bw)
    _same_operator(A, B)
    assert np.array_equal(B.toarray(), A0)


def test_vec_matvec_bit_identical():
    eq = FAMILIES['F4'](M=1024); u = _state(eq, np.random.default_rng(3)); v = np.random.default_rng(4).standard_normal(eq.n)
    with mode('legacy'): A = eq.L(u)
    with mode('vec'): B = eq.L(u)
    assert (A @ v).tobytes() == (B @ v).tobytes()


# ------------------------------------------------------------------------------------------------ item 2: analytic == probe
@pytest.mark.parametrize('M', MS)
@pytest.mark.parametrize('fid,mk', FAMS, ids=[f for f, _ in FAMS])
def test_analytic_matches_probe_random(fid, mk, M):
    rng = np.random.default_rng(2000 + M)
    for _ in range(2):
        eq = mk(M); u = _state(eq, rng)
        with mode('legacy'): A = eq.L(u)
        with mode('analytic'): B = eq.L(u)
        r = _rel_diff(B, A); assert r <= TOL_REL, f'{fid} M={M}: max|L_an - L_probe|/max|L_probe| = {r:.3e}'
        assert list(A.diags) == list(B.diags) and A.bw == B.bw


def _rerun_cases():
    if RERUN not in sys.path: sys.path.insert(0, RERUN)
    import hermes_cases as HC
    return HC, HC.all_cases()


def _developed(eq, nsteps=60):
    """a developed state from the production SSPRK3 (registry): dt = c x the explicit limit at u0, c = 0.5, 0.25, 0.1, 0.05 until
    the run stays finite (the limit tightens as kappa(u) grows); M = 256 only"""
    from HighOrderIntegration.integrators.registry import REGISTRY
    from HighOrderIntegration.benchmark import protocols as PR
    dt0 = eq.dt_explicit(eq.u0())
    for c in (0.5, 0.25, 0.1, 0.05):
        s = REGISTRY['SSPRK3'](eq, backend=PR.BACKEND)
        with np.errstate(all='ignore'): u = s.advance(eq.u0(), c * dt0, nsteps * c * dt0, start='ramp')
        if u is not None and np.all(np.isfinite(u)) and eq.admissible(u): return u
    raise AssertionError('no stable SSPRK3 developed state')


def test_analytic_matches_probe_on_rerun_cases():
    """every (setting, M) of the HERMES rerun (52 cells): u0, smooth-perturbed u0, a random admissible state; developed state at M=256"""
    HC, cases = _rerun_cases(); rng = np.random.default_rng(7); rows = []; worst = 0.0
    for c in cases:
        eq = HC.make_eq(c); u0 = eq.u0()
        states = {'u0': u0}
        pert = 0.05 * np.sin(2 * eq.x + 0.3) + 0.03 * np.cos(5 * eq.x)
        up = u0.copy(); up[:eq.M] = u0[:eq.M] * (1.0 + pert) if np.all(u0[:eq.M] > 0) else u0[:eq.M] + pert
        states['u0_perturbed'] = up
        states['random'] = _state(eq, rng)
        if c['M'] == 256: states['ssprk3_developed'] = _developed(eq)
        for name, u in states.items():
            with mode('legacy'): A = eq.L(u)
            with mode('analytic'): B = eq.L(u)
            r = _rel_diff(B, A); worst = max(worst, r)
            rows.append(dict(case_id=c['case_id'], state=name, rel_maxdiff=r))
            assert r <= TOL_REL, f"{c['case_id']} {name}: {r:.3e}"
    print(f'analytic vs probe: {len(rows)} (case, state) pairs, worst max|dL|/max|L| = {worst:.3e}')


def test_default_mode_and_switch():
    assert op.lform_mode() in op.LFORM_MODES
    with pytest.raises(ValueError): op.set_lform_mode('fast')
