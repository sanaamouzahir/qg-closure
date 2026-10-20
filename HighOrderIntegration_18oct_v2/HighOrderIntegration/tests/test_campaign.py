"""tests of the 18 Oct 18:55 additions: ARK3-NI (order, stability, identity to ARK3 on a linear split), the Banded back-end
(same rows as KrylovRational to round-off, factor exact on every stencil type), the stability functions of figures F-S
against one step of the actual integrator classes, cost1d / sigma / spec on every row, and the figure script on a tiny
synthetic group."""
import os, json, tempfile, numpy as np, pytest
from HighOrderIntegration.equations import Heater1D, HotSpot1D, BurgersConduction1D, LowMachHeatedGas1D, Linear2
from HighOrderIntegration.equations.base import rel_err
from HighOrderIntegration.integrators import make
from HighOrderIntegration.integrators.linear.solvers import KrylovRational, DenseExact
from HighOrderIntegration.integrators.linear.banded import Banded, CyclicBandedFactor
from HighOrderIntegration.benchmark import stability_regions as SR
from HighOrderIntegration.benchmark.protocols import run_one, equation_spec, stiffness_number
from HighOrderIntegration.benchmark.run import parse_spec
import scipy.linalg as sla

# ---------------- ARK3-NI ----------------
def test_ark3ni_order_and_stability_on_heater():
    p = Heater1D(); errs = {}
    for N in (16, 32, 64):
        s = make('ARK3-NI', p); u = s.advance(p.u0(), p.T / N, p.T, start='ramp'); assert u is not None
        errs[N] = rel_err(u, p.ref_at(p.T))
    assert errs[16] < 2e-4 and np.log2(errs[32] / errs[64]) > 2.5        # third order, no stability limit at T/16 (ARK3 fails there)
    s = make('ARK3', p); assert s.advance(p.u0(), p.T / 16, p.T, start='ramp') is None

def test_ark3ni_equals_ark3_when_the_split_is_exact():
    """on a LINEAR stiff term the implicit stage equation is the same linear system: identical steps"""
    p = Linear2(-5.0, 0.5 + 1j, T=1.0)
    a = make('ARK3', p, backend=DenseExact); b = make('ARK3-NI', p, backend=DenseExact, newton_tol=1e-14)
    ua = a.advance(p.u0(), 0.1, 1.0, start='exact'); ub = b.advance(p.u0(), 0.1, 1.0, start='exact')
    assert abs(ua - ub).max() < 1e-8 * abs(ua).max()

def test_f_stiff_contract():
    for eq in (Heater1D(M=64), BurgersConduction1D(M=64), LowMachHeatedGas1D(M=32)):
        u = eq.u0() * 1.2; t = 0.01
        assert np.allclose(eq.f_stiff(u, t) + (eq.f(u, t) - eq.f_stiff(u, t)), eq.f(u, t))
        v = np.random.default_rng(1).standard_normal(u.size); assert np.isfinite(eq.jvp_stiff(u, v, t)).all()
    eq = Heater1D(M=64); u = eq.u0() * 1.2; assert np.allclose(eq.f_stiff(u, 0.0), eq.cond(u))

# ---------------- Banded back-end ----------------
@pytest.mark.parametrize('mk', [lambda: Heater1D(M=128), lambda: Heater1D(M=128, diff='diff4'), lambda: LowMachHeatedGas1D(M=64), lambda: LowMachHeatedGas1D(M=64, diff='diff4'), lambda: BurgersConduction1D(M=128)])
def test_cyclic_banded_factor_is_exact(mk):
    eq = mk(); u = eq.u0() * 1.3; L = eq.L(u); n = L.shape[0]; b = np.random.default_rng(0).standard_normal(n)
    for g in (0.27, 0.1626 - 0.1849j):
        A = np.eye(n) - g * 0.01 * L; F = CyclicBandedFactor(A); assert F.dense is None
        x = F.apply(b); xd = sla.solve(A, b.astype(A.dtype)); assert np.linalg.norm(x - xd) <= 1e-12 * np.linalg.norm(xd)

@pytest.mark.parametrize('name,N', [('SANAA5-ML', 16), ('ARK3', 64), ('ROS3P', 16), ('BDF4', 16), ('ETDRK4', 16)])
def test_banded_rows_equal_krylov_rows(name, N):
    p = Heater1D(); a = run_one(p, name, N, backend=KrylovRational); b = run_one(p, name, N, backend=Banded)
    for k in ('nf', 'nJ', 'nL', 'nS', 'nkry', 'nsteps', 'cost', 'cost1d'): assert a[k] == b[k], (k, a[k], b[k])
    assert abs(a['err'] - b['err']) <= 1e-8 * a['err']
    assert b['backend'] == 'banded' and a['backend'] == 'krylov'

# ---------------- row fields of the campaign ----------------
def test_row_has_cost1d_sigma_spec():
    p = HotSpot1D(M=64); r = run_one(p, 'ARK3', 32)
    assert r['cost1d'] < r['cost'] and r['cost1d'] == r['nf'] + r['nJ'] + 0.5 * r['nL'] + 1.0 * r['nS']
    assert r['sigma'] > 0 and abs(r['sigma'] - stiffness_number(p)) < 1e-9
    eq2 = parse_spec(r['spec']); assert eq2.label(Nt=32) == p.label(Nt=32)

def test_equation_spec_roundtrip():
    for eq in (Heater1D(M=256, S=55.0, tau=0.055, width=0.45, kappa0=1.1, n_exp=0.7, diff='diff4', Lvar='frozen'), BurgersConduction1D(case='steep', kappa0=0.2, conv='cen4'), LowMachHeatedGas1D(S=5.0, kappa0=0.02, n_exp=0.7)):
        assert parse_spec(equation_spec(eq)).label(Nt=8) == eq.label(Nt=8)

# ---------------- F-S stability functions vs the classes ----------------
def _one_step_ratio(name, zL, zN):
    """|u_1| / |u_0| of one step (h = 1) of the actual class on Linear2 (one-step schemes)"""
    p = Linear2(zL, zN, T=1.0); s = make(name, p, backend=DenseExact); s.hist = [(0.0, p.u0())]; u1 = s.step(0.0, 1.0); return abs(u1[0])
@pytest.mark.parametrize('name', ['ARK3', 'ETDRK4', 'EXPRB43', 'ROS3P', 'SDIRK3', 'SSPRK3'])
def test_stability_function_matches_class(name):
    rng = np.random.default_rng(3)
    for _ in range(4):
        zL = -float(rng.uniform(0.2, 20)); zN = complex(rng.uniform(-3, 1), rng.uniform(-3, 3))
        r_fun = float(SR.rho(name, zL, np.array([zN]))[0]); r_cls = _one_step_ratio(name, zL, zN)
        assert abs(r_fun - r_cls) <= 1e-7 * max(1.0, r_cls), (name, zL, zN, r_fun, r_cls)

def test_sanaa5_characteristic_polynomial_matches_exact_history_step():
    """with exact history u_k = e^{(zL+zN) k}, the three-step scheme returns u_3; the characteristic polynomial must annihilate (u_0..u_3)
    (real z_N only: the scheme's complex-step tangents need a real state; the complex axis is covered by the coefficient identity in test_stability.py)"""
    from HighOrderIntegration.integrators.sanaa.coefficients import HEM3
    E, P, EW1, EW0, EWd = (np.array(HEM3[k]) for k in ('E', 'P', 'EW1', 'EW0', 'EWd')); EWm1, EWm2 = HEM3['EWm1'][0], HEM3['EWm2'][0]
    pv = lambda c, x: sum(ci * x ** i for i, ci in enumerate(c))
    for zL, zN in ((-5.0, 0.7), (-30.0, 2.0)):          # real z_N: the complex-step tangents of the scheme are valid on a real state
        p = Linear2(zL, zN, T=4.0); s = make('rHEM3-newton', p, backend=KrylovRational)
        s.hist = s.start(0.0, p.u0(), 1.0); u3 = s.step(2.0, 1.0)[0]; u = [p.ref_at(k)[0] for k in range(3)] + [u3]
        a3 = pv(E, zL) - zN * pv(EW1, zL) - zN * (zL + zN) * pv(EWd, zL); a2 = -(pv(P, zL) + zN * pv(EW0, zL))
        res = a3 * u[3] + a2 * u[2] - zN * EWm1 * u[1] - zN * EWm2 * u[0]
        assert abs(res) <= 1e-6 * max(abs(x) for x in u), (zL, zN, res)

def test_known_values_of_sanaa5_region():
    assert abs(SR.rho('SANAA5-ML', -1.0, np.array([1.0 + 0j]))[0] - 1.0) < 1e-9          # z_N = -z_L: |zeta| = 1 (consistency)
    assert SR.rho('SANAA5-ML', -10.0, np.array([9.9 + 0j]))[0] < 1 and SR.rho('SANAA5-ML', -10.0, np.array([10.1 + 0j]))[0] > 1

# ---------------- figures on a synthetic group ----------------
def test_figures_run_on_a_tiny_group():
    from HighOrderIntegration import paths
    from HighOrderIntegration.benchmark import figures as F
    from HighOrderIntegration.benchmark.protocols import save_row
    saved = paths.RESULTS; paths.RESULTS = tempfile.mkdtemp()
    try: _figures_tiny(F, save_row)
    finally: paths.RESULTS = saved

def _figures_tiny(F, save_row):
    from HighOrderIntegration.benchmark.protocols import stability_limit, save_limit
    for M in (64, 128):
        p = Heater1D(M=M)
        for name, Ns in (('SANAA5-ML', (4, 8, 16)), ('ARK3', (32, 64, 128)), ('ROS3P', (4, 8, 16))):
            rows = [run_one(p, name, N) for N in Ns]
            for r in rows: save_row(r, 'tiny')
            save_limit(stability_limit(p, name, rows), p, name, 'tiny')       # fig_D reads the stored limit (no fallback)
    outs = F.fig_M('tiny', 'cost') + F.fig_E('tiny', 'cost1d') + F.fig_D('tiny')
    sib = lambda o, ext, tail='': o.replace(os.sep + 'png' + os.sep, os.sep + ext + os.sep)[:-4] + tail + '.' + ext     # R7: same stem, other type folder
    assert len(outs) == 1 + 2 + 1 and all(os.path.exists(o) and os.path.exists(sib(o, 'csv')) and os.path.exists(sib(o, 'pdf')) for o in outs)
    out = F.fig_S('tiny', zLs=(-1.0, -100.0), n_re=41, n_im=82); assert os.path.exists(out) and os.path.exists(sib(out, 'md', '_table'))

# ---------------- merge fixes (19 Oct): titles parse, F-S table, missing limit, campaign ladder, tables ----------------
def test_every_family_title_parses_in_mathtext():
    """\\tfrac / \\big are rejected by matplotlib mathtext: every family's title (with its parameters) must render"""
    import io, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from HighOrderIntegration.benchmark import figures as F
    from HighOrderIntegration.equations import FAMILIES
    for fam, cls in FAMILIES.items():
        params = json.loads(json.dumps(cls(M=32).params, default=str))     # as figures reads them back from a row
        fig = plt.figure(); fig.text(0, 0, F.equation_title(fam, params, 32)); fig.savefig(io.BytesIO(), format='png'); plt.close(fig)

def test_fs_table_reports_largest_stable_not_first_unstable():
    """SSPRK3 is unstable at z_N = 0 for z_L = -10 (|z_L| > 2.51): largest stable |z_N| is 0, not the first scan point"""
    neg, imag = SR.axis_extents('SSPRK3', -10.0); assert neg == 0.0 and imag == 0.0
    neg, _ = SR.axis_extents('SSPRK3', -1.0); assert 1.45 < neg < 1.52          # real-axis radius 2.51 minus |z_L| = 1
    neg, imag = SR.axis_extents('EXPRB43', -10.0); assert neg == float('inf') and imag == float('inf')

def test_fig_D_refuses_missing_limits():
    from HighOrderIntegration import paths
    from HighOrderIntegration.benchmark import figures as F
    from HighOrderIntegration.benchmark.protocols import save_row
    saved = paths.RESULTS; paths.RESULTS = tempfile.mkdtemp()
    try:
        p = Heater1D(M=64)
        for N in (32, 64): save_row(run_one(p, 'ARK3', N), 'nolim')
        with pytest.raises(FileNotFoundError): F.fig_D('nolim')
    finally: paths.RESULTS = saved

def test_campaign_ladder_and_dense_phi_cap():
    from HighOrderIntegration.benchmark import group
    from HighOrderIntegration.ml.training import splits
    lad = group.campaign_ladder(); assert lad[0] == 4 and lad[-1] == 2 ** 15 and all(b == 2 * a for a, b in zip(lad[:-1], lad[1:]))
    P = group.pairs('T3sweep', ['ARK3', 'ETDRK4', 'EXPRB43'])          # v5 (19 Oct): only EXPRB43 on F5 keeps the M <= 512 cap
    assert all(int(st[1]['M']) <= 512 for _, st, s in P if s == 'EXPRB43' and st[0] == 'F5') and any(int(st[1]['M']) > 512 for _, st, s in P if s == 'ARK3')
    assert any(int(st[1]['M']) > 512 for _, st, s in P if s == 'ETDRK4') and any(int(st[1]['M']) > 512 and st[0] != 'F5' for _, st, s in P if s == 'EXPRB43')
    assert all(st[2] == splits.CAMPAIGN_LADDER for st in splits.settings('T0campaign') + splits.settings('T3sweep'))

def test_cost_at_refuses_nonfinite_and_steady_is_exact_per_currency():
    from HighOrderIntegration.benchmark.cost import cost_at, steady_rows
    rows = [dict(stable=True, err=1e-3, dt=0.1, N=10, cost=100.0, cost1d=60.0, nsteps=8, cost_start=20.0, cost_start1d=12.0),
            dict(stable=True, err=1e-5, dt=0.05, N=20, cost=float('nan'), cost1d=110.0, nsteps=18, cost_start=20.0, cost_start1d=12.0)]
    assert cost_at(rows, 1e-4, 'cost') == (None, 'invalid')
    s1 = steady_rows(rows, key='cost1d'); assert abs(s1[0]['cost1d'] - (60.0 - 12.0) * 10 / 8) < 1e-12
    assert steady_rows([dict(rows[0], cost_start1d=float('nan'))], key='cost1d') == []      # unknown start in C_1: dropped, not guessed

def test_group_rows_carry_exact_start_costs_and_compare_table():
    from HighOrderIntegration import paths
    from HighOrderIntegration.benchmark import group, compare
    saved = paths.RESULTS; paths.RESULTS = tempfile.mkdtemp()
    try:
        p = Heater1D(M=64)
        for name in ('SANAA5-ML', 'ARK3'):
            r = group.run_one_counted(p, name, 64)
            assert np.isfinite(r['cost_start1d']) and r['cost_start1d'] <= r['cost_start']
            assert abs((r['cost_start'] - r['cost_start1d']) % 4.0) < 1e-9 or abs((r['cost_start'] - r['cost_start1d']) % 4.0 - 4.0) < 1e-9
            from HighOrderIntegration.benchmark.protocols import save_row; save_row(r, 'tab')
        t = compare.table('tab', 'SANAA5-ML', 'ARK3')
        assert '| scheme | target | cost | cost1d | cost3d |' in t and 'speed-up of SANAA5-ML over ARK3' in t
        assert '| wall |' not in t and '| dt_max | dt_stable_rung |' in t      # R6: no wall column until v5; M1: bisected dt_max + rung beside
    finally: paths.RESULTS = saved
