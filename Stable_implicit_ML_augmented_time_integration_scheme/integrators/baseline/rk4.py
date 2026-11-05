"""integrators.baseline.rk4 -- the classical explicit four-stage, fourth-order Runge-Kutta method, on the SAME
semi-discrete right-hand side as integrators/baseline/rk3.py (f(u) -> du/dt, autonomous, the heater frozen at the state
time, exactly as every RK3 caller passes it).

    k1 = f(u);  k2 = f(u + dt/2 k1);  k3 = f(u + dt/2 k2);  k4 = f(u + dt k3)
    u_{n+1} = u + dt/6 (k1 + 2 k2 + 2 k3 + k4)

Tableau: Kutta (1901); e.g. Hairer, Norsett and Wanner, Solving ODEs I, Table 1.2 (sec. II.1), 'the' Runge-Kutta method.
Verified by integrators/tests/test_rk4_ark4.py (the 8 order-4 conditions in exact rationals; measured order 4 on a
linear system with an exact matrix-exponential solution and on a nonlinear system by self-convergence).
Cost law (as RK3's): 4 f per step; the ledger is charged component by component (stage1..4) like rk3.count_step, so a
jitted (fused) step costs sum n_k pi_k of these components and its own wall is reported apart, never as the cost.
Backend-generic (numpy or jax.numpy); pass jit=jax.jit to make_rk4 to compile the whole step, as run_rk3 does.
"""

A = ((0.0, 0.0, 0.0, 0.0), (0.5, 0.0, 0.0, 0.0), (0.0, 0.5, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0))
B = (1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0)
CN = (0.0, 0.5, 0.5, 1.0)
ORDER = 4
F_PER_STEP = 4


def rk4_step(f, u, dt):
    k1 = f(u)
    k2 = f(u + (0.5 * dt) * k1)
    k3 = f(u + (0.5 * dt) * k2)
    k4 = f(u + dt * k3)
    return u + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def make_rk4(f, jit=None):
    """step(u, dt); jit: e.g. jax.jit (the experiments jit the whole step)"""
    def step(u, dt):
        return rk4_step(f, u, dt)
    return jit(step) if jit is not None else step


# the components of ONE step, per stage: (f, axpy, scale) on the state size n (the rk3.STAGE_OPS convention: an
# 'axpy' is one fused a x + y on the state; the final combination u + dt/6 (k1 + 2 k2 + 2 k3 + k4) = 4 axpy)
#   stage 1  k1 = f(u);  y2 = u + dt/2 k1                f, 1 axpy
#   stage 2  k2 = f(y2); y3 = u + dt/2 k2                f, 1 axpy
#   stage 3  k3 = f(y3); y4 = u + dt k3                  f, 1 axpy
#   stage 4  k4 = f(y4); u+ = u + dt/6 (k1+2k2+2k3+k4)   f, 4 axpy
STAGE_OPS = ((1, 1, 0), (1, 1, 0), (1, 1, 0), (1, 4, 0))


def count_step(led, n):
    """charge one RK4 step to a tools/ledger3d Ledger component by component (stage1..4), as rk3.count_step does"""
    from integrators.tools import ledger3d as LG
    for i, (nf, nax, nsc) in enumerate(STAGE_OPS, 1):
        with led.component("stage%d" % i):
            led.charge("f", nf)
            led.charge(LG.vkey("axpy", n), nax)
            if nsc:
                led.charge(LG.vkey("scale", n), nsc)


def march(step, u, dt, n, on_step=None):
    """n steps of size dt; on_step(k, u) after each (k = 1..n)"""
    for k in range(1, n + 1):
        u = step(u, dt)
        if on_step is not None:
            on_step(k, u)
    return u
