"""every family: complex-step tangent finite, L equals the tangent of the stiff term, conservation where it holds, references"""
import numpy as np, pytest
from HighOrderIntegration.equations import Heater1D, HotSpot1D, BurgersConduction1D, BistableBurgers1D, LowMachHeatedGas1D, Advection1D
from HighOrderIntegration.equations import operators as op
CASES = [Heater1D(M=64), HotSpot1D(M=64), BurgersConduction1D(M=64), BurgersConduction1D(M=64, case='sindecay', n_exp=0, kappa0=0.2, conv='cen4', diff='diff4'),
         BistableBurgers1D(M=64), LowMachHeatedGas1D(M=64), Advection1D(M=64, diff='diff4'), Heater1D(M=64, n_exp=0.7, Lvar='frozen'), Heater1D(M=64, kmode='harm')]
@pytest.mark.parametrize('eq', CASES, ids=[e.label(Nt=1) for e in CASES])
def test_tangent_and_L(eq):
    u = eq.u0() * (1 + 0.05 * np.sin(np.arange(eq.n))); v = np.random.default_rng(1).standard_normal(eq.n); t = 0.03
    assert np.all(np.isfinite(eq.f(u, t))) and np.all(np.isfinite(eq.jvp(u, v, t)))
    L = eq.L(u); assert L.shape == (eq.n, eq.n)
    if eq.Lvar == 'exact' and eq.family in ('F1', 'F2'):
        assert np.allclose(L @ v, eq.jvp(u, v, t), rtol=1e-8, atol=1e-8)             # pure conduction: L is the full Jacobian
    if eq.Lvar == 'frozen':
        kc = eq.kappa(u); assert np.allclose(L @ v, op.diffusion(v, kc, eq.dx, eq.diff_order, eq.kmode))
def test_banded_jacobian_periodic_wrap():
    n = 128; J = op.banded_jacobian(lambda v: np.roll(v, 1) - 2 * v + np.roll(v, -1), n, 1)
    assert J[0, n - 1] == 1 and J[0, 1] == 1 and J[0, 0] == -2 and J[n - 1, 0] == 1
def test_conservation():
    eq = Advection1D(M=64); u = eq.u0(); assert abs(np.sum(eq.f(u, 0.1))) < 1e-10                 # (a theta)_x and diffusion are conservative
    eq = HotSpot1D(M=64); assert abs(np.sum(eq.f(eq.u0(), 0.0))) < 1e-10
def test_lowmach_divergence_free_mean_and_pressure_rise():
    eq = LowMachHeatedGas1D(M=64); w = eq.u0(); f = eq.f(w, 0.2); assert f[-1] > 0                   # p0 rises with the mean heat input
    assert abs(np.mean(eq.velocity(w, 0.2))) < 1e-12
def test_cole_hopf_matches_initial_condition():
    eq = BurgersConduction1D(M=64, case='sindecay', n_exp=0, kappa0=0.2); assert np.allclose(eq.cole_hopf(0.0), eq.u0(), atol=1e-10)
def test_bistable_growth_rate():
    eq = BistableBurgers1D(M=64, r=4.0, a=1.4, kappa0=0.0, n_exp=0); assert abs(eq.growth_rate() - 4 * 0.4 * 0.6) < 1e-12
