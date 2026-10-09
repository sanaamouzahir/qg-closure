"""E8b toy problem (laptop, CPU jax): the 8^3 toy residual of the E8 dry run (scratchpad e8_cpu_mock.py, FakeState /
FakeOps / FakeCtx copied verbatim except the heat coefficient, which is a parameter here so the non-stiff arm can lower
it).  f = real scalar heat term H(T) (e6_core.ScalarAny) + artificial advection -0.3 * central difference along axis 1
+ 0.01 (rho - 1)^2.  Production step code (e8_step.Step8, e8_worker.Ctx helpers) is IMPORTED, never re-implemented.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E8B = os.path.dirname(HERE)
E8_CODE = os.path.join(os.path.dirname(E8B), "E8_implicit_slope_first_march", "code")
sys.path.insert(0, E8_CODE)
import numpy as np
import e8_paths as P
# in-memory redirect only (no E8 file is edited): anything the imported worker might log goes to E8b
P.STEPS_DIR = os.path.join(E8B, "results", "step1", "steps")
P.LOGS_DIR = os.path.join(E8B, "results", "step1", "logs")
P.PROGRESS_LOG = os.path.join(P.LOGS_DIR, "progress.log")
import e6_core as C
import e8_scheme as S6
import e8_step as S8
import e8_worker as WK
import jax
import jax.numpy as jnp

N = 8


class FakeState:
    def __init__(self, kappa_coef=0.05):
        self.grid = N
        self.case = {"material_properties": {"equation_of_state": {"model": "IdealGas", "specific_heat_ratio": 1.4,
                                                                   "specific_gas_constant": 1.0},
                                             "transport": {"thermal_conductivity": {
                                                 "model": "CUSTOM", "value": "lambda T: %r*T**3" % kappa_coef}}},
                     "boundary_conditions": {"x": {"type": "PERIODIC"}},
                     "domain": {a: {"range": [0.0, 1.0], "cells": N} for a in "xyz"}}
        x = (np.arange(N) + 0.5) / N
        X = x[:, None, None] * np.ones((1, N, N))
        rho = 1.0 + 0.1 * np.sin(2 * np.pi * X)
        T = 1.0 + 0.5 * np.exp(-((X - 0.5) ** 2) / 0.02)
        p = rho * T
        vx = 0.1 * np.cos(2 * np.pi * X)
        self.u = jnp.asarray(np.stack([rho, rho * vx, 0 * rho, 0 * rho, p / 0.4 + 0.5 * rho * vx ** 2]))
        self.h_rk3 = 2e-4
        self.meta = {"wave_kx": 1}
        self.t = 0.0


class FakeOps:
    def __init__(self, S):
        self.S = S
        self.sc = C.ScalarAny(S)
        sc = self.sc
        dx = 1.0 / N

        def fG(u):
            return jnp.zeros_like(u).at[4].set(sc.H_pure(sc.temperature_pure(u)))

        def adv(u):
            return -0.3 * (jnp.roll(u, -1, 1) - jnp.roll(u, 1, 1)) / (2 * dx) + 0.01 * (u[0:1] - 1.0) ** 2

        f = lambda u: fG(u) + adv(u)
        self.RC = type("R", (), {"f": staticmethod(f)})
        self.RG = type("R", (), {"f": staticmethod(fG)})
        self._f = jax.jit(f)
        self._fG = jax.jit(fG)
        self._jC = jax.jit(lambda u, v: jax.jvp(f, (u,), (v,))[1])
        self._jG = jax.jit(lambda u, v: jax.jvp(fG, (u,), (v,))[1])
        self.n = {"f": 0, "full_jvp": 0, "heat_jvp": 0, "energy_row_ops": 0, "temp_jvp": 0, "vector_ops": 0}
        self.un = self.uP = None
        self.force_exact_5field = False
        self.jvp_rule = "mock"
        self.scalar_error = None

    def L(self, v):
        return self._jG(self.un, v)


class FakeCtx(WK.Ctx):
    def __init__(self, kappa_coef=0.05):
        self.state, self.grid, self.variant = "TOY", N, None
        self.S = FakeState(kappa_coef)
        self.ops = FakeOps(self.S)
        C.install_temperature_jvp(self.ops.sc)
        self.gas = (1.4, 1.0)
        self.rk3 = C.make_rk3(self.ops)
        self.t_f = 1.0
        self.unit = {"t_fG_ms": 0.5}
        self.patch = None
        self.ctx = {}
