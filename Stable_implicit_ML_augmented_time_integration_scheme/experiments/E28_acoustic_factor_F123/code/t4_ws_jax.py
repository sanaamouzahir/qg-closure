"""E28 T4 task 1 (secondary, JAX on the laptop CPU): w_S with JIT-fused kernels, the setting closest to production.

Denominators (one f, jitted, 16^3 and where possible 32^3, float64):
  f_jxf : the REAL JAX-Fluids residual (laptop U1 upstream clone 0.2.1) with the lane's numerical setup
          (E3 setup/K0/numerical_setup.json: HLLC + Einfeldt, WENO5-Z on characteristic-primitive variables, CENTRAL4
          dissipative fluxes, positivity limiters on), term set C (convective + viscous + heat), built through the lane's
          wrappers (cost_step_count_run_stats e2_wrapper.build_residual; read-only import, as E13 PART_D d3b_jxf).
          Gas gamma 5/3, R 0.6; rho 1, p 0.6, mu 1e-6, kappa 1e-6 T^3; plane sound wave amplitude 1e-4.
  f_toy : the E13 base3d toy f in JAX (LF-split componentwise WENO5-Z + energy-row heat), same as t4_ws.py's numpy toy.
Numerator: S3_F1 q = q - g^2 sum_a [alpha D_a D_a q + beta D_a(eta D_a q)], complex128, g = dt / r1, jitted (9 D6).
Also: real-g S (surrogate), the elimination rhs+back-substitution, the FFT conditioner apply.
Timing: median over repeats of perf_counter around fn(...).block_until_ready() after warm-up (compile excluded).
CPU threads: XLA's own intra-op pool; we set XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
intra_op_parallelism_threads=<T4_JAX_THREADS, default 1> to keep it to one or two cores (stated in the output).
Usage: C:/Users/mouza/u1venv/Scripts/python.exe t4_ws_jax.py [--reps 200] [--sizes 16,32] -> results/T4/t4_ws_jax.json"""
import os
NTHR = int(os.environ.get("T4_JAX_THREADS", "1"))
os.environ["XLA_FLAGS"] = ("--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=%d" % NTHR)
os.environ.setdefault("OMP_NUM_THREADS", str(NTHR))
import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import jax  # noqa: E402
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
E28 = os.path.dirname(HERE)
EXP = os.path.dirname(E28)
sys.path.insert(0, HERE)
from e28_weights import WeightSet  # noqa: E402

RES = os.path.join(E28, "results", "T4")
SCR = os.path.join(RES, "jxf_scratch")
os.makedirs(SCR, exist_ok=True)
NUM = os.path.join(EXP, "E3_step_size_resolution", "setup", "K0", "numerical_setup.json")
C6 = (45.0 / 60.0, -9.0 / 60.0, 1.0 / 60.0)
G5, RG5, RHO0, P0 = 1.6666666666666667, 0.6, 1.0, 0.6


def timeit(fn, reps, warm=10):
    for _ in range(warm):
        fn().block_until_ready()
    ts = np.empty(reps)
    for i in range(reps):
        t0 = time.perf_counter()
        fn().block_until_ready()
        ts[i] = time.perf_counter() - t0
    return {"median": float(np.median(ts)), "p10": float(np.percentile(ts, 10)), "p90": float(np.percentile(ts, 90)),
            "reps": reps}


def case_dict(N, k0=1e-6):
    pb = {"type": "PERIODIC"}
    return {"general": {"case_name": "e28_t4_jxf", "end_time": 1.0, "save_path": SCR, "save_dt": 1.0},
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


def wave_state(N, mach=0.0, amp=1e-4, gam=G5, p0=P0):
    x = (np.arange(N) + 0.5) / N
    X = x[:, None, None] * np.ones((1, N, N))
    c0 = np.sqrt(gam * p0 / RHO0)
    ph = np.cos(2 * np.pi * X)
    r = RHO0 + amp * ph
    u = mach * c0 + amp * c0 * ph
    p = p0 + amp * c0 ** 2 * ph
    z = 0 * X
    return np.stack([r, r * u, z, z, p / (gam - 1) + 0.5 * r * u * u])


def D6(v, ax, dx):
    out = 0.0
    for k, c in enumerate(C6, start=1):
        out = out + c * (jnp.roll(v, -k, ax) - jnp.roll(v, k, ax))
    return out / dx


def weno_face(v0, v1, v2, v3, v4):
    b0 = 13.0 / 12.0 * (v0 - 2 * v1 + v2) ** 2 + 0.25 * (v0 - 4 * v1 + 3 * v2) ** 2
    b1 = 13.0 / 12.0 * (v1 - 2 * v2 + v3) ** 2 + 0.25 * (v1 - v3) ** 2
    b2 = 13.0 / 12.0 * (v2 - 2 * v3 + v4) ** 2 + 0.25 * (3 * v2 - 4 * v3 + v4) ** 2
    t5 = jnp.abs(b0 - b2)
    eps = 1e-30
    a0 = 0.1 * (1 + t5 / (b0 + eps)); a1 = 0.6 * (1 + t5 / (b1 + eps)); a2 = 0.3 * (1 + t5 / (b2 + eps))
    s = a0 + a1 + a2
    return ((a0 / s) * (2 * v0 - 7 * v1 + 11 * v2) + (a1 / s) * (-v1 + 5 * v2 + 2 * v3)
            + (a2 / s) * (2 * v2 + 5 * v3 - v4)) / 6.0


def make_toy_f(N, alpha=1.3, kcoef=1e-6, gam=1.4):
    dx = 1.0 / N
    cv = 1.0 / (gam - 1)

    def flux(u, a):
        rho = u[0]
        vel = u[1 + a] / rho
        p = (gam - 1.0) * (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho)
        F = jnp.stack([u[1 + a], u[1] * vel, u[2] * vel, u[3] * vel, (u[4] + p) * vel])
        return F.at[1 + a].add(p)

    def heat(u):
        rho = u[0]
        T = (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho) / (rho * cv)
        out = jnp.zeros_like(T)
        for a in range(3):
            r = lambda q, k: jnp.roll(q, k, a)
            tf = (-r(T, 1) + 9.0 * T + 9.0 * r(T, -1) - r(T, -2)) / 16.0
            fl = kcoef * tf ** 3 * (r(T, 1) - 27.0 * T + 27.0 * r(T, -1) - r(T, -2)) / (24.0 * dx)
            out = out + (fl - r(fl, 1)) / dx
        return out

    def f(u):
        out = jnp.zeros_like(u)
        for a in range(3):
            ax = a + 1
            F = flux(u, a)
            Fp, Fm = 0.5 * (F + alpha * u), 0.5 * (F - alpha * u)
            sh = lambda q, k: jnp.roll(q, -k, ax)
            fp = weno_face(sh(Fp, -2), sh(Fp, -1), Fp, sh(Fp, 1), sh(Fp, 2))
            fm = weno_face(sh(Fm, 3), sh(Fm, 2), sh(Fm, 1), Fm, sh(Fm, -1))
            Fh = fp + fm
            out = out - (Fh - jnp.roll(Fh, 1, ax)) / dx
        return out.at[4].add(heat(u))
    return jax.jit(f)


def make_ops(N, al, be, et, dt, r):
    dx = 1.0 / N
    g = dt / r

    @jax.jit
    def S(q):
        acc = 0.0
        for a in range(3):
            d = D6(q, a, dx)
            acc = acc + al * D6(d, a, dx) + be * D6(et * d, a, dx)
        return q - (g * g) * acc

    gr = dt / abs(r)

    @jax.jit
    def Sr(q):
        acc = 0.0
        for a in range(3):
            d = D6(q, a, dx)
            acc = acc + al * D6(d, a, dx) + be * D6(et * d, a, dx)
        return q - (gr * gr) * acc

    # rhs and back-substitution as SEPARATE jits: one fused graph (rhs feeding back) makes XLA-CPU recompute chained
    # rolls (measured 3.7x slower at 16^3); production would also run them as separate kernels.
    @jax.jit
    def rhs(p):
        div_m = sum(D6(p[1 + a], a, dx) for a in range(3))
        div_em = sum(D6(et * p[1 + a], a, dx) for a in range(3))
        return -(al * p[0] + be * p[4]) / r + (dt / r ** 2) * (al * div_m + be * div_em)

    @jax.jit
    def back(p, q):
        m = [-(p[1 + a] + dt * D6(q, a, dx)) / r for a in range(3)]
        drho = -(p[0] + dt * sum(D6(m[a], a, dx) for a in range(3))) / r
        dE = -(p[4] + dt * sum(D6(et * m[a], a, dx) for a in range(3))) / r
        return jnp.stack([drho, m[0], m[1], m[2], dE])

    def rhs_back(p):
        return back(p, rhs(p))

    th = 2 * np.pi * np.fft.fftfreq(N)
    s6 = sum(2 * c * np.sin(k * th) for k, c in enumerate(C6, start=1)) / dx
    K2 = s6[:, None, None] ** 2 + s6[None, :, None] ** 2 + s6[None, None, :] ** 2
    sym = jnp.asarray(1.0 + g * g * float(np.mean(np.asarray(al + be * et))) * K2)

    @jax.jit
    def Pf(q):
        return jnp.fft.ifftn(jnp.fft.fftn(q) / sym)
    return S, Sr, rhs_back, Pf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--sizes", default="16,32")
    ap.add_argument("--nojxf", action="store_true")
    a = ap.parse_args()
    ws = WeightSet.from_env()
    r1 = ws.mu_roots[0]
    out = {"doc": __doc__, "weights": ws.name, "jax": jax.__version__, "xla_flags": os.environ["XLA_FLAGS"],
           "hardware": "Intel(R) Core(TM) Ultra 7 255U (12 cores / 14 logical), 16 GB, Windows 11; " + platform.platform(),
           "rows": []}
    E2C = os.path.join(EXP, "cost_step_count_run_stats", "code")
    for N in [int(s) for s in a.sizes.split(",")]:
        dx = 1.0 / N
        u = jnp.asarray(wave_state(N))
        rho, p = np.asarray(u[0]), (G5 - 1) * (np.asarray(u[4]) - 0.5 * np.asarray(u[1]) ** 2 / np.asarray(u[0]))
        w = 0.5
        cT2, e, h = p / rho, p / ((G5 - 1) * rho), G5 * p / ((G5 - 1) * rho)
        al, be, et = jnp.asarray(w * cT2), jnp.asarray((1 - w) * (G5 - 1) + 0 * rho), jnp.asarray((1 - w) * h + w * e)
        dt = 8.0 * dx / 1.0
        S, Sr, rb, Pf = make_ops(N, al, be, et, dt, r1)
        rng = np.random.default_rng(3)
        q = jnp.asarray(rng.standard_normal((N, N, N)) + 1j * rng.standard_normal((N, N, N)))
        qr = jnp.real(q)
        pv = jnp.asarray(rng.standard_normal((5, N, N, N)) + 0j)
        ftoy = make_toy_f(N)
        utoy = jnp.asarray(wave_state(N, gam=1.4, p0=1.0 / 1.4))
        row = {"N": N, "w_blend": w, "cfl": 8.0,
               "t_S": timeit(lambda: S(q), a.reps), "t_S_real": timeit(lambda: Sr(qr), a.reps),
               "t_rhs_back": timeit(lambda: rb(pv), a.reps), "t_fft": timeit(lambda: Pf(q), a.reps),
               "t_f_toy": timeit(lambda: ftoy(utoy), a.reps)}
        if not a.nojxf:
            try:
                if E2C not in sys.path:
                    sys.path.append(E2C)
                import e2_wrapper as E2W
                num = json.load(open(NUM))
                t0 = time.perf_counter()
                R = E2W.build_residual(case_dict(N), num, "C", "on", False, 0.0, 0.9 * dx)
                fj = jax.jit(R.f)
                fj(u).block_until_ready()
                row["jxf_build_s"] = time.perf_counter() - t0
                row["t_f_jxf"] = timeit(lambda: fj(u), max(a.reps // 2, 30))
                row["jxf_positivity"] = {k: str(v) for k, v in E2W.positivity_readback(R).items()}
            except Exception as ex:  # declared, not hidden
                row["jxf_error"] = repr(ex)[:500]
        for den in ("t_f_toy", "t_f_jxf"):
            if den in row:
                tag = den[4:]
                for num_k in ("t_S", "t_S_real", "t_rhs_back", "t_fft"):
                    row["w%s_vs_%s" % (num_k[1:], tag)] = row[num_k]["median"] / row[den]["median"]
        out["rows"].append(row)
        print(json.dumps({k: (v["median"] if isinstance(v, dict) and "median" in v else v) for k, v in row.items()
                          if k != "jxf_positivity"}), flush=True)
        json.dump(out, open(os.path.join(RES, "t4_ws_jax_thr%d.json" % NTHR), "w"), indent=1)


if __name__ == "__main__":
    main()
