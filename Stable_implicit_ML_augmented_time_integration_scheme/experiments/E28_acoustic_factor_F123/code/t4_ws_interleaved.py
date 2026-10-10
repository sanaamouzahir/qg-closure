"""E28 T4: w_S re-timed INTERLEAVED (coordinator, load-robust): in one process, alternate one f and one S matvec
round-robin (f, S, f, S, ...), take each pair's ratio t_S / t_f, and report the MEDIAN ratio (and p10/p90).
A ratio taken pairwise is far less sensitive to background load than absolute walls. Label: "loaded, interleaved".
Backends: --backend numpy (1D N = 128, 256 WENO5-Z f; 3D 16^3 toy f; same S operators as t4_ws.py) or
--backend jax (run with the u1venv python: REAL JAX-Fluids f and the jitted 3D S, 16^3 and 32^3; same as t4_ws_jax.py).
One thread.  Output: results/T4/t4_ws_interleaved_<backend>.json"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def interleave(f, S, n, sync=lambda x: x, warm=10):
    for _ in range(warm):
        sync(f()); sync(S())
    import numpy as np
    rat, tf, ts = [], [], []
    for _ in range(n):
        t0 = time.perf_counter(); sync(f()); t1 = time.perf_counter(); sync(S()); t2 = time.perf_counter()
        tf.append(t1 - t0); ts.append(t2 - t1); rat.append((t2 - t1) / (t1 - t0))
    rat = np.array(rat)
    return {"w_median": float(np.median(rat)), "w_p10": float(np.percentile(rat, 10)), "w_p90": float(np.percentile(rat, 90)),
            "t_f_median": float(np.median(tf)), "t_S_median": float(np.median(ts)), "pairs": n}


def run_numpy(n):
    import numpy as np
    import t4_ws as W
    import e28_weights as EW
    ws = EW.WeightSet.from_env()
    r1 = ws.mu_roots[0]
    rows = []
    for N in (128, 256):
        P = W.PB.build("wave", N)
        U, dx, kap0 = P["U0"], P["dx"], P["kap0"]
        dt = 8.0 * dx / P["smax"]
        al, be, et, w = W.coeffs_1d(U, dx, dt, kap0, "hc")
        S = W.make_S1(al, be, et, dx, dt / r1)
        m = np.random.default_rng(1).standard_normal(N) + 1j * np.random.default_rng(2).standard_normal(N)
        rows.append(dict(dim="1D", N=N, state="wave rest h30", f="WENO5-Z euler1dh.f_full",
                         **interleave(lambda: W.EH.f_full(U, dx, kap0), lambda: S(m), n)))
        print(rows[-1], flush=True)
    for mach in (0.0, 0.35):
        toy = W.Toy3D(16, mach=mach)
        dx = toy.dx
        dt = 8.0 * dx / (1.0 + mach)
        al, be, et = toy.coeffs(0.5 * np.ones((16, 16, 16)))
        S = W.make_S3(al, be, et, dx, dt / r1)
        q = np.random.default_rng(3).standard_normal((16, 16, 16)) + 0j
        rows.append(dict(dim="3D", N=16, state="toy wave Mach %.2f" % mach, f="numpy toy LF-WENO5-Z + heat",
                         **interleave(lambda: toy.f(toy.u), lambda: S(q), max(n // 4, 100))))
        print(rows[-1], flush=True)
    return rows, ws.name


def run_jax(n):
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    import t4_ws_jax as J
    import numpy as np
    import jax
    import jax.numpy as jnp
    ws = J.WeightSet.from_env()
    r1 = ws.mu_roots[0]
    sys.path.append(os.path.join(J.EXP, "cost_step_count_run_stats", "code"))
    import e2_wrapper as E2W
    num = json.load(open(J.NUM))
    rows = []
    for N in (16, 32):
        dx = 1.0 / N
        u = jnp.asarray(J.wave_state(N))
        un = np.asarray(u)
        rho = un[0]; p = (J.G5 - 1) * (un[4] - 0.5 * un[1] ** 2 / un[0])
        w = 0.5
        cT2, e, h = p / rho, p / ((J.G5 - 1) * rho), J.G5 * p / ((J.G5 - 1) * rho)
        al, be, et = jnp.asarray(w * cT2), jnp.asarray((1 - w) * (J.G5 - 1) + 0 * rho), jnp.asarray((1 - w) * h + w * e)
        S, _, _, _ = J.make_ops(N, al, be, et, 8.0 * dx, r1)
        q = jnp.asarray(np.random.default_rng(3).standard_normal((N, N, N)) + 0j)
        R = E2W.build_residual(J.case_dict(N), num, "C", "on", False, 0.0, 0.9 * dx)
        fj = jax.jit(R.f)
        sync = lambda x: x.block_until_ready()
        rows.append(dict(dim="3D", N=N, state="sound wave at rest", f="REAL JAX-Fluids (term set C, limiters on), jit",
                         **interleave(lambda: fj(u), lambda: S(q), n, sync)))
        print(rows[-1], flush=True)
    return rows, ws.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="numpy", choices=("numpy", "jax"))
    ap.add_argument("--pairs", type=int, default=600)
    a = ap.parse_args()
    rows, wsn = run_numpy(a.pairs) if a.backend == "numpy" else run_jax(a.pairs)
    out = {"doc": __doc__, "label": "loaded, interleaved", "date": time.strftime("%Y-%m-%d %H:%M:%S"),
           "weights": wsn, "threads": 1, "rows": rows}
    E28 = os.path.dirname(HERE)
    json.dump(out, open(os.path.join(E28, "results", "T4", "t4_ws_interleaved_%s.json" % a.backend), "w"), indent=1)


if __name__ == "__main__":
    main()
