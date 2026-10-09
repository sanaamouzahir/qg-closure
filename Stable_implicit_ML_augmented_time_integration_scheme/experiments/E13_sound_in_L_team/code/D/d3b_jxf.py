"""E13 PART_D task D3(b): the REAL JAX-Fluids residual on the laptop CPU (16^3), same numerical setup as the lane
(experiments/E3_step_size_resolution/setup/K0/numerical_setup.json: GODUNOV, HLLC + Einfeldt, WENO5-Z on CHAR-PRIMITIVE,
CENTRAL4 dissipative fluxes, NASA positivity flux limiter + interpolation limiter ON, double precision), built through
the lane's own wrappers (E2 e2_wrapper.build_residual -> E1 e1_wrapper.Residual; read-only imports).
JAX-Fluids on the laptop = the U1 upstream clone (0.2.1, with the stable-tangent WENO patch); the ORCD lane runs a
different JAX-Fluids version (Part H incident), so this is "JAX-Fluids-faithful", not bit-identical to the lane.
Gas: gamma 5/3, R 0.6 (lane values); mu = 1e-6 constant, kappa = 1e-6 T^3 (tiny: the sound-in-L question, not heat).
Context ops: f = term set C (convective + viscous + heat), L_heat = JVP of term set G (heat only), sc = ScalarAny
(production heat preconditioner), frozen primal = v2 wrapper on a SEPARATE C-residual instance, 'Glin' frozen JVP =
JVP of the v2 frozen primal with the weights captured at the linearisation point (identical to lever 3a, Part G).
States: seeded sound wave along x (16 cells per wavelength = 1 wavelength on the box, amplitude 1e-4) at rest and
against a Mach-0.3 flow; a smooth Taylor-Green-like vortex (U0 = 0.1, Mach 0.1), history by RK3.
Usage: python d3b_jxf.py --smoke | [--cells ..] [--arms ..] [--nsteps N]  -> results/D/d3b_jxf.json"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d_toy as DT  # noqa: E402
import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

C, S6, S8, WK, P, ST, AC, W8, W9, FP2 = DT.C, DT.S6, DT.S8, DT.WK, DT.P, DT.ST, DT.AC, DT.W8, DT.W9, DT.FP2
EXP = DT.EXP
sys.path.insert(0, os.path.join(EXP, "cost_step_count_run_stats", "code"))
OUT = DT.OUT
NUM = os.path.join(EXP, "E3_step_size_resolution", "setup", "K0", "numerical_setup.json")
G5, RG5 = 1.6666666666666667, 0.6
RHO0, P0 = 1.0, 0.6
C0 = float(np.sqrt(G5 * P0 / RHO0))           # = 1
N = 16


def case_dict(N=N, k0=1e-6):
    pb = {"type": "PERIODIC"}
    return {"general": {"case_name": "e13d_jxf", "end_time": 1.0, "save_path": os.path.join(OUT, "jxf_scratch"),
                        "save_dt": 1.0},
            "restart": {"is_restart": False, "file_path": ""},
            "domain": {**{a: {"cells": N, "range": [0.0, 1.0]} for a in "xyz"},
                       "decomposition": {"split_x": 1, "split_y": 1, "split_z": 1}},
            "boundary_conditions": {k: dict(pb) for k in ("east", "west", "north", "south", "top", "bottom")},
            "initial_condition": {"rho": RHO0, "u": 0.0, "v": 0.0, "w": 0.0, "p": P0},
            "material_properties": {"equation_of_state": {"model": "IdealGas", "specific_heat_ratio": G5,
                                                          "specific_gas_constant": RG5},
                                    "transport": {"dynamic_viscosity": {"model": "CUSTOM", "value": 1e-6},
                                                  "bulk_viscosity": 0.0,
                                                  "thermal_conductivity": {"model": "CUSTOM",
                                                                           "value": "lambda T: %r*T**3" % k0}}},
            "nondimensionalization_parameters": {"density_reference": 1.0, "length_reference": 1.0,
                                                 "velocity_reference": 1.0, "temperature_reference": 1.0},
            "output": {"primitives": ["density", "velocity", "pressure"]}}


def cons(r, u, v, w, p):
    return np.stack([r, r * u, r * v, r * w, p / (G5 - 1) + 0.5 * r * (u * u + v * v + w * w)])


def wave(t, Mach, d, amp=1e-4):
    x = (np.arange(N) + 0.5) / N
    X = x[:, None, None] * np.ones((1, N, N))
    ph = np.cos(2 * np.pi * (X - (Mach * C0 + d * C0) * t))
    z = 0 * X
    return cons(RHO0 + amp * ph, Mach * C0 + d * amp * C0 / RHO0 * ph, z, z, P0 + amp * C0 ** 2 * ph)


def tgv(U0=0.1):
    x = 2 * np.pi * (np.arange(N) + 0.5) / N
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    u = U0 * np.sin(X) * np.cos(Y) * np.cos(Z)
    v = -U0 * np.cos(X) * np.sin(Y) * np.cos(Z)
    p = P0 + RHO0 * U0 ** 2 / 16 * (np.cos(2 * X) + np.cos(2 * Y)) * (np.cos(2 * Z) + 2)
    return cons(RHO0 + 0 * X, u, v, 0 * X, p)


class JState:
    def __init__(self, u, ubg, case):
        self.grid, self.case = N, case
        self.u, self.ubg = jnp.asarray(u), jnp.asarray(ubg)
        umax = float(np.max(np.abs(u[1] / u[0])))
        self.h_rk3 = 0.9 * (1.0 / N) / (C0 + umax)
        self.meta, self.t, self.dx = {}, 0.0, [1.0 / N] * 3


class JOps:
    def __init__(self, S, num):
        import e2_wrapper as E2W
        self.S = S
        self.sc = C.ScalarAny(S)
        RCi = E2W.build_residual(S.case, num, "C", "on", False, 0.0, S.h_rk3)
        RGi = E2W.build_residual(S.case, num, "G", "on", False, 0.0, S.h_rk3)
        RFi = E2W.build_residual(S.case, num, "C", "on", False, 0.0, S.h_rk3)        # separate: frozen primal
        rs = RFi.ss.convective_flux_solver.reconstruction_stencil
        assert type(rs).__name__ == "WENO5Z", type(rs).__name__
        holder = FP2.patch_stencil(rs)
        self.RC, self.RG = RCi, RGi
        self._f = jax.jit(RCi.f)
        self._fG = jax.jit(RGi.f)
        self._jC = jax.jit(lambda u, v: jax.jvp(RCi.f, (u,), (v,))[1])
        self._jG = jax.jit(lambda u, v: jax.jvp(RGi.f, (u,), (v,))[1])
        self.fp = FP2.make_from_residual_fn(RFi.f, holder)
        fp = self.fp
        self.jvp_frozen = lambda u, v: fp["jvp"](u, v, fp["capture"](u)[1])
        self.n = {"f": 0, "full_jvp": 0, "heat_jvp": 0, "energy_row_ops": 0, "temp_jvp": 0, "vector_ops": 0}
        self.un = self.uP = None
        self.force_exact_5field = False
        self.jvp_rule = RCi.jvp_rule
        self.scalar_error = None
        self.positivity = E2W.positivity_readback(RCi)

    def L(self, v):
        return self._jG(self.un, v)


class JCtx(DT.TOY.FakeCtx):
    def __init__(self, u, ubg):
        self.state, self.grid, self.variant = "E13D_JXF", N, None
        num = json.load(open(NUM))
        self.S = JState(u, ubg, case_dict())
        self.ops = JOps(self.S, num)
        C.install_temperature_jvp(self.ops.sc)
        self.gas = (G5, RG5)
        self.rk3 = C.make_rk3(self.ops)
        self.t_f, self.unit, self.patch, self.ctx = 1.0, {"t_fG_ms": 0.5}, None, {}
        self.jvp_frozen = self.ops.jvp_frozen
        self.frozen_primal = self.ops.fp


CELLS = {"rest_y1": ("wave", 1.0, 0.0, 1), "rest_y2": ("wave", 2.0, 0.0, 1), "rest_y3.5": ("wave", 3.5, 0.0, 1),
         "cf_y1": ("wave", 1.0, 0.3, -1), "cf_y2": ("wave", 2.0, 0.3, -1),
         "tgv_M5": ("tgv", 5.0, 0.0, 1), "tgv_M20": ("tgv", 20.0, 0.0, 1)}
_CX = {}


def make_cell(name):
    kind, a, Mach, d = CELLS[name]
    s6 = DT.s6_of(N)
    if kind == "wave":
        ubg = wave(0.0, Mach, d, amp=0.0)
        key = ("wave", Mach, d)
        if key not in _CX:
            _CX[key] = JCtx(wave(0.0, Mach, d), ubg)        # residuals are state-independent: build once per flow
        cx = _CX[key]
        y = a
        dt = y / s6 / N / C0
        hist = cx.start_hist(jnp.asarray(wave(-dt, Mach, d)), jnp.asarray(wave(0.0, Mach, d)))
    else:
        u0 = tgv()
        ubg = cons(RHO0 + 0 * u0[0], 0 * u0[0], 0 * u0[0], 0 * u0[0], P0 + 0 * u0[0])
        key = ("tgv",)
        if key not in _CX:
            _CX[key] = JCtx(u0, ubg)
        cx = _CX[key]
        dt = a * cx.S.h_rk3
        y = dt * C0 * s6 * N
        ns = WK.nsub_of(a)
        hist = cx.start_hist(cx.S.u, cx.march_rk3(cx.S.u, ns, dt / ns))
    return cx, hist, dt, y


def install():
    DT.make_cell = make_cell
    DT.CELLS = CELLS
    DT.GAM = G5


def peak_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2 ** 20
    except Exception:
        return None


def smoke():
    t0 = time.time()
    out = {"jaxfluids": __import__("jaxfluids").__file__, "jax": jax.__version__}
    cx, hist, dt, y = make_cell("rest_y2")
    out["build_s"] = time.time() - t0
    out["rss_mb_after_build"] = peak_mb()
    un = hist["un"]
    t1 = time.time()
    f = cx.ops._f(un).block_until_ready()
    out["first_f_s"] = time.time() - t1
    out["f_dtype"] = str(f.dtype)
    assert f.dtype == jnp.float64
    t1 = time.time()
    for _ in range(5):
        cx.ops._f(un).block_until_ready()
    out["t_f_s"] = (time.time() - t1) / 5
    out["checks"] = DT.self_checks(cx, un)
    out["positivity"] = {k: str(v) for k, v in cx.ops.positivity.items()}
    out["jvp_rule"] = cx.ops.jvp_rule
    # the C residual on the uniform background must vanish; L_ac vs the WENO linear symbol: done in the marches
    out["f_of_background_rel"] = float(jnp.linalg.norm(cx.ops._f(cx.S.ubg)) / jnp.linalg.norm(f))
    out["rss_mb_end"] = peak_mb()
    out["wall_s"] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cells", default=",".join(CELLS))
    ap.add_argument("--arms", default="V0,V1f,V2f,V4,V4f")
    ap.add_argument("--nsteps", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(OUT, "d3b_jxf.json"))
    a = ap.parse_args()
    install()
    res = json.load(open(a.out)) if os.path.exists(a.out) else {"doc": __doc__, "marches": {}, "tight": {}}
    assert res.get("stop_rule", DT.RULE) == DT.RULE, ("output file written under another stop rule", res.get("stop_rule"))
    res["stop_rule"] = DT.RULE
    if a.smoke or "smoke" not in res:
        res["smoke"] = smoke()
        print("smoke", json.dumps(res["smoke"], default=str), flush=True)
        json.dump(res, open(a.out, "w"), indent=1, default=str)
        if a.smoke:
            return
    for cell in a.cells.split(","):
        tp = os.path.join(OUT, "d3b_tight_%s.npy" % cell)
        if cell not in res["tight"]:
            cx, hist, dt, y = make_cell(cell)
            t0 = time.time()
            u, inf = DT.tight_full(cx, hist, dt)
            inf["wall_s"] = time.time() - t0
            res["tight"][cell] = inf
            np.save(tp, np.asarray(u))
            print("tight", cell, inf, flush=True)
            json.dump(res, open(a.out, "w"), indent=1, default=str)
        tref = (jnp.asarray(np.load(tp)),) if os.path.exists(tp) else None
        for arm in a.arms.split(","):
            key = "%s|%s" % (cell, arm)
            if key in res["marches"]:
                continue
            try:
                r = DT.march(cell, arm, a.nsteps, tight_ref=tref if arm[:2] != "V0" else None)
            except Exception as ex:
                import traceback
                r = {"cell": cell, "arm": arm, "status": "error: %r" % ex, "trace": traceback.format_exc()}
            if "rows" in r:
                r["summary"] = DT.summarize(r)
            res["marches"][key] = r
            print(key, r.get("summary", r.get("status")), round(r.get("wall_s", 0)), "rss", peak_mb(), flush=True)
            json.dump(res, open(a.out, "w"), indent=1, default=str)
    print("done", flush=True)


if __name__ == "__main__":
    main()
