"""integrators.baseline.rk3 -- explicit three-stage TVD (SSP) Runge-Kutta, Shu-Osher form, as JAX-Fluids runs it.

    u1 = u + dt f(u);   u2 = 3/4 u + 1/4 (u1 + dt f(u1));   u_{n+1} = u/3 + 2/3 (u2 + dt f(u2))

Used by the experiments as: the E31 references (RK3 at h_RK3 / 4 and / 8, lanes DH / DS / K), the RK3 ladders and
one-step comparator cells (E26 / E31 DH 'RK3|...', 'ONE|...|rk3'), the cost baseline (E2 M9: 3 f per step), and the
flow part of the corrected Strang split (RK3 on f - f_heat, acoustic CFL 0.9 sub-steps).
Source of the formula (the code that ran those cells): experiments/E12_cheap_variant_decisive/code/e12_gpu.py
build_rk3 / build_rk3f (= e6_core.make_rk3); 1-D: experiments/E27_order4_recovery/code/e27_step1d.py rk3_lin.
Same arithmetic, statement for statement (identity: tests/test_baseline_1d.py, tests/gpu/identity_3d.py).
RHS only: f(u) -> du/dt (autonomous, as every caller; the heater is frozen at the state time).  Backend-generic
(numpy or jax.numpy arrays); pass jit=jax.jit to make_rk3 to compile the step as the experiments do.
"""


def ssp_rk3_step(f, u, dt):
    u1 = u + dt * f(u)
    u2 = 0.75 * u + 0.25 * (u1 + dt * f(u1))
    return u / 3.0 + (2.0 / 3.0) * (u2 + dt * f(u2))


def make_rk3(f, jit=None):
    """step(u, dt); jit: e.g. jax.jit (the experiments jit the whole step)."""
    def step(u, dt):
        return ssp_rk3_step(f, u, dt)
    return jit(step) if jit is not None else step


def difference_rhs(fa, fb):
    """x -> fa(x) - fb(x): the split's flow RHS f - f_heat (e12_gpu.build_rk3f)."""
    def f(x):
        return fa(x) - fb(x)
    return f


F_PER_STEP = 3                                           # f evaluations per RK3 step (E2 M9 cost law)
# the components of ONE step (Shu-Osher form above), per stage: (f, axpy, scale) on the state size n
#   stage 1  u1 = u + dt f(u)                       f, 1 axpy
#   stage 2  u2 = 3/4 u + 1/4 (u1 + dt f(u1))       f, 2 axpy, 1 scale
#   stage 3  u+ = u/3 + 2/3 (u2 + dt f(u2))         f, 2 axpy, 1 scale
STAGE_OPS = ((1, 1, 0), (1, 2, 1), (1, 2, 1))


def count_step(led, n):
    """charge one RK3 step to a tools/ledger3d Ledger component by component (components stage1..3), as the three-step
    scheme and ARK3 are counted; the cost of a jitted (fused) step is then sum n_k pi_k of these components, and the
    fused step's own wall is reported apart, never as the cost"""
    from integrators.tools import ledger3d as LG
    for i, (nf, nax, nsc) in enumerate(STAGE_OPS, 1):
        with led.component("stage%d" % i):
            led.charge("f", nf)
            led.charge(LG.vkey("axpy", n), nax)
            if nsc:
                led.charge(LG.vkey("scale", n), nsc)


def march(step, u, dt, n, on_step=None):
    """n steps of size dt; on_step(k, u) after each (k = 1..n)."""
    for k in range(1, n + 1):
        u = step(u, dt)
        if on_step is not None:
            on_step(k, u)
    return u
