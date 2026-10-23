"""tests for the never-seen local families F7-F11 (equations/reaction_transport.py) and the generalisation campaign module
(benchmark/generalisation.py). Construction and operator checks only: no time integration (laptop rule)."""
import json, os
import numpy as np
import pytest
from HighOrderIntegration.equations import FAMILIES
from HighOrderIntegration.equations.reaction_transport import NEW_FAMILIES
from HighOrderIntegration.integrators.sanaa.remainder import ndot_mode, remainder_tangent

NEW = tuple(NEW_FAMILIES)


def _state(eq, seed=0):
    """a non-trivial admissible state: u0 plus a small smooth perturbation"""
    rng = np.random.default_rng(seed); x = eq.x
    return eq.u0() + 0.02 * np.sin(3 * x + rng.uniform(0, 6)) + 0.01 * np.cos(5 * x)


@pytest.mark.parametrize('fam', NEW)
def test_registered_and_labelled(fam):
    eq = FAMILIES[fam](M=64)
    assert FAMILIES[fam] is NEW_FAMILIES[fam] and eq.family == fam and '_' not in eq.name
    from HighOrderIntegration.io.naming import run_label, parse_label
    d = parse_label(run_label(eq, Nt=8)); assert d['family'] == fam and d['name'] == eq.name and d['N'] == 64 and d['Nt'] == 8


@pytest.mark.parametrize('fam', NEW)
def test_jvp_matches_finite_difference(fam):
    eq = FAMILIES[fam](M=64); u = _state(eq); v = np.random.default_rng(1).standard_normal(eq.n); t = 0.1
    Jv = eq.jvp(u, v, t); e = 1e-6; fd = (eq.f(u + e * v, t) - eq.f(u - e * v, t)) / (2 * e)
    assert np.abs(Jv - fd).max() <= 1e-7 * np.abs(Jv).max()


@pytest.mark.parametrize('fam', NEW)
def test_remainder_is_J_minus_L(fam):
    """(J - L) f from the declared stencil == complex-step jvp(u, f) - L f (L exact at the iterate)"""
    eq = FAMILIES[fam](M=64); u = _state(eq); t = 0.1; fu = eq.f(u, t)
    assert ndot_mode(eq) == 'stencil'
    r = remainder_tangent(eq, u, fu, t); ref = eq.jvp(u, fu, t) - eq.L(u) @ fu
    assert np.abs(r - ref).max() <= 1e-12 * max(np.abs(ref).max(), 1.0)
    eq2 = FAMILIES[fam](M=64, Lvar='frozen'); assert ndot_mode(eq2) == 'exact'     # an inexact L is never 'stencil'


@pytest.mark.parametrize('fam', NEW)
def test_L_is_the_conduction_jacobian_banded_symmetric(fam):
    eq = FAMILIES[fam](M=64); u = _state(eq); L = eq.L(u); A = L.toarray() if hasattr(L, 'toarray') else np.asarray(L)
    assert L.bw == 1                                                    # diff2: tridiagonal + periodic corners
    i, j = np.indices(A.shape); d = np.minimum(np.abs(i - j), eq.n - np.abs(i - j))
    assert np.all(A[d > 1] == 0)
    assert np.allclose(A, A.T, rtol=0, atol=1e-12 * np.abs(A).max())  # constant kappa (n = 0): symmetric
    v = np.random.default_rng(2).standard_normal(eq.n)
    assert np.allclose(L @ v, eq.jvp_stiff(u, v, 0.0), rtol=0, atol=1e-10 * np.abs(L @ v).max())
    assert np.allclose(A.sum(axis=0), 0.0, atol=1e-9 * np.abs(A).max())   # conservative: columns sum to 0


@pytest.mark.parametrize('fam', NEW)
def test_full_jacobian_bandwidth(fam):
    """jac_bw (refcache / rhem3 comb probing) covers the full Jacobian: reactions 1, upw5 transport 3"""
    eq = FAMILIES[fam](M=64); u = _state(eq); J = eq.jac(u, 0.1)
    i, j = np.indices(J.shape); d = np.minimum(np.abs(i - j), eq.n - np.abs(i - j))
    assert np.all(J[d > eq.jac_bw] == 0) and eq.jac_bw == (1 if fam in ('F7', 'F9') else 3)


@pytest.mark.parametrize('fam', ('F8', 'F10', 'F11'))
def test_transport_conserves_mass(fam):
    eq = FAMILIES[fam](M=128); u = _state(eq)
    assert abs(np.sum(eq.f(u, 0.0))) * eq.dx <= 1e-12 * np.abs(eq.f(u, 0.0)).max()


@pytest.mark.parametrize('fam', ('F7', 'F9'))
def test_reaction_invariant_region(fam):
    """R(0) = R(1) = 0 and R >= 0 on [0, 1]: [0, 1] is invariant (positivity); u0 lies in it"""
    eq = FAMILIES[fam](M=64); s = np.linspace(0, 1, 101)
    assert eq.R(np.array([0.0]))[0] == 0 and eq.R(np.array([1.0]))[0] == 0 and np.all(eq.R(s) >= 0)
    u0 = eq.u0(); assert np.all(u0 >= 0) and np.all(u0 <= 1) and eq.admissible(u0)
    lo, hi = eq.growth_bounds(); assert lo == pytest.approx(-eq.r) and hi > 0


def test_traffic_upwind_side_follows_the_state():
    eq = FAMILIES['F10'](M=64); u = np.full(64, 0.3); assert np.all(eq.direction(u) > 0)
    u = np.full(64, 0.7); assert np.all(eq.direction(u) < 0)


def test_buckley_leverett_flux():
    eq = FAMILIES['F8'](M=64); s = np.linspace(0.0, 1.0, 1001)
    assert eq.phi(np.array([0.0]))[0] == 0 and eq.phi(np.array([1.0]))[0] == 1 and np.all(eq.dphi(s) >= 0)
    e = 1e-6; assert np.allclose(eq.dphi(s[1:-1]), (eq.phi(s[1:-1] + e) - eq.phi(s[1:-1] - e)) / (2 * e), atol=1e-7)


@pytest.mark.parametrize('fam', NEW)
@pytest.mark.parametrize('M', (256, 1024))
def test_construction_smoke(fam, M):
    eq = FAMILIES[fam](M=M); u = eq.u0()
    assert eq.n == M and u.shape == (M,) and eq.admissible(u) and np.all(np.isfinite(eq.f(u, 0.0)))
    assert eq.diffusivity(u).shape == (M,) and not hasattr(eq, 'a_face')


def test_reference_machinery_uses_the_banded_jacobian():
    from HighOrderIntegration.benchmark import refcache
    eq = FAMILIES['F8'](M=64); J, solver = refcache.jac_fun(eq); assert 'banded' in solver
    u = _state(eq); assert np.allclose(J(0.1, u).toarray(), eq.jac(u, 0.1), atol=1e-12)


def test_not_in_training_or_validation():
    from HighOrderIntegration.ml.training import splits
    for split in ('train', 'val'):
        assert not any(f in NEW for f, _, _ in splits.settings(split))


def test_groups_and_cells_file():
    from HighOrderIntegration.ml.training import splits
    from HighOrderIntegration.benchmark import generalisation as G
    T = splits.test_settings()
    for fam, lo, hi in G.groups():
        assert [(f, kw['M']) for f, kw, _ in T[lo]] == [(fam, 256)] and [(f, kw['M']) for f, kw, _ in T[hi]] == [(fam, 1024)]
    p = os.path.join(os.path.dirname(G.__file__), G.CELLS_FILE)
    with open(p, encoding='utf-8') as fh: stored = json.load(fh)
    assert stored == json.loads(json.dumps(G.cells()))                 # the shipped list is the current definition (no drift)
    assert len(stored) == 70 and len({(c['group'], c['label']) for c in stored}) == 70


def test_q_symbol_reaction_closed_form():
    """theta = 0 mode, no transport: lambda = z (EW1(0) + EWd(0) z) / E(0) = z (307/540 - 19/180 z), coefficients typed here"""
    from HighOrderIntegration.benchmark.generalisation import q_symbol
    for z in (-1.5, -1.0, -0.6, 0.4, 1.0):
        assert q_symbol(0.0, 3.0, z) == pytest.approx(abs(z * (307 / 540 - 19 / 180 * z)), rel=1e-12)


def test_install_is_process_local_and_idempotent():
    from HighOrderIntegration.benchmark import generalisation as G, arm_tree as AT
    E = G.install(); G.install()
    assert 'GFKPP' in E.GROUPS and 'GFKPPhiM' in E.GROUPS and set(E.CHECK256_GROUPS) == {lo for _, lo, _ in G.groups()}
    assert E.GROUPS.count('GFKPP') == 1 and 'T1hiM' in E.GROUPS
    assert AT.group_words('GBLhiM', 1024) == 'buckley_leverett_high_resolution_M1024'
    for fam, lo, _ in G.groups(): assert FAMILIES[fam].TITLE and '\\left' not in FAMILIES[fam].TITLE


def test_input_audit_clean():
    """every NN2 channel of every new equation has its training meaning (state-dependent flux -> zero velocity, the Burgers
    convention; prescribed velocity -> a_face): no FLAG row"""
    from HighOrderIntegration.benchmark import generalisation as G
    lines = []; n = G.input_audit(echo=lines.append)
    assert n == 0, [l for l in lines if 'FLAG' in l]
    assert len(lines) == 2 + 9 * len(G.groups())


def test_existing_family_channels_untouched():
    """F1-F6 build exactly as before: no velocity_input / remainder hooks on them, F6 still through a_face, ndot modes unchanged"""
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import features as FV
    want = {'F1': 'zero', 'F2': 'zero', 'F3': 'stencil', 'F4': 'stencil', 'F5': 'exact', 'F6': 'stencil'}
    for fam, m in want.items():
        eq = FAMILIES[fam](M=64); assert ndot_mode(eq) == m and not hasattr(type(eq), 'NDOT_MODE')
        v = FV.velocity_field(eq, 0.1, eq.n)
        assert (v is None) == (fam != 'F6')


def _fixture_tables(d):
    """SYNTHETIC tables (test fixture only, never a result): one setting of the Buckley-Leverett case at M = 256, arms base and N2,
    in the columns the full-T job writes (rows / compare cells / order / stability limits / equal error)"""
    import csv
    from HighOrderIntegration.ml.training import splits
    fam, kw, lad = splits.settings('GBL')[0]; st = json.dumps(kw)
    def w(name, rows):
        with open(os.path.join(d, name), 'w', newline='') as fh:
            c = csv.DictWriter(fh, fieldnames=list(rows[0])); c.writeheader(); c.writerows(rows)
    rows, cells = [], []
    for arm, s in (('base', 1.0), ('N2', 0.8)):
        for N in (8, 16, 32, 128):
            dt = 0.25 / N; err = 3.0 * dt ** 5; cm = s * 40.0 * N
            rows.append(dict(arm=arm, label=f'x_Nt{N}', family=fam, setting=st, M=256, Nt=N, dt=dt, err=err, stable=True, rejected_regime=False,
                             Cmeas=cm, C_pass=0.75 * cm, T_pass=1.0, C_main=0.25 * cm, T_main=1.0, C_bookkeeping_excluded=0.1 * cm,
                             passes_per_step=2.0 * s, nsubfb=0, nNN=(0 if arm == 'base' else 2 * N), nsteps=N - 3,
                             cost_convention='nofeat_nobk_arith_v1', scheme_rules='g6_20261023'))
            cells.append(dict(family=fam, setting=st, M=256, Nt=N, dt=dt, method=arm, kind='v3_arm', err=err, stable=True, rejected_regime=False, Cmeas=cm))
    w('rows_GBL_M256.csv', rows); w('compare_GBL_M256_cells.csv', cells)
    w('compare_GBL_M256_order.csv', [dict(family=fam, setting=st, method=a, order=5.0, rungs=4) for a in ('base', 'N2')])
    w('compare_GBL_M256_stability_limits.csv', [dict(family=fam, setting=st, method=a, dt_max_stable=0.25 / 8, unstable=0) for a in ('base', 'N2')])
    w('compare_GBL_M256_equal_error.csv', [dict(family=fam, setting=st, M=256, arm='N2', comparator='none')])


def test_case_plots_on_fixture(tmp_path):
    """the per-case plot driver writes PNGs for base (base alone) and the ML arm (vs base), the README note, the outputs json"""
    from HighOrderIntegration.benchmark import generalisation as G, arm_tree as AT, arm_plots as AP
    tabs = tmp_path / 'tables'; tabs.mkdir(); _fixture_tables(str(tabs)); root = tmp_path / 'testing'
    lines = []; titles = []; hook = lambda fig, path: titles.append((path, fig._suptitle.get_text() if fig._suptitle else ''))
    AP._SAVE_HOOKS.append(hook)
    try:
        rc = G.plots(str(tabs), 'buckley_leverett_local_never_seen', str(root), 'J1', '2026-10-23', '1530',
                     'base=rHEM3-base;N2=rHEM3-base:pass_net=n2_v3', echo=lambda s, **k: lines.append(s))
    finally: AP._SAVE_HOOKS.remove(hook)
    assert rc == 0, lines
    for path, t in titles:                     # every canvas title opens with the arm's plain-English name
        k = 'base' if 'base_picard_no_net' in path else 'N2'
        if 'title' in AT.ARMS[k]: assert t.startswith(AT.ARMS[k]['title']), (path, t)   # arm_plots versions with arm titles
    camp = G.campaign_path('buckley_leverett_local_never_seen'); run = G.run_folder('2026-10-23', 'g6_20261023', '1530')
    assert camp == 'Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only/NN2_generalisation_high_q_test_cases/buckley_leverett_local_never_seen', camp
    for k, kinds in (('base', G.EXTRA_BASE), ('N2', G.EXTRA_ML + ('cost_vs_error_vs_base', 'passes_per_step_vs_base', 'net_calls_per_step', 'cost_breakdown'))):
        d = AT.arm_dir(str(root), 'png', camp, k, run)
        for kd in kinds:
            pngs = [f for _, _, fs in os.walk(AP.lp(os.path.join(d, kd))) for f in fs if f.endswith('.png')]
            assert pngs, (k, kd)
        rd = open(AP.lp(os.path.join(AT.arm_dir(str(root), 'png', camp, k), 'README.txt')), encoding='utf-8').read()
        assert G.NOTE in rd
        doc = json.load(open(AP.lp(AT.manifest_path(str(root), camp, k, 'J1', run)), encoding='utf-8'))
        assert doc['png_total'] > 0 and all(os.path.isfile(AP.lp(p)) for p in doc['files'])
