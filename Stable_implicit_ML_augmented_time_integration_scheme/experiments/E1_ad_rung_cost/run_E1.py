"""E1: one invocation = one configuration (numerics x term set x grid).

Times every quantity of E1_SPEC.md section 2 as a separately jitted function on one GPU,
runs the correctness checks of section 5, and writes results_<numerics>_<set>_<grid>.json.

Timing protocol (spec section 2): one warm-up call whose wall time IS the compile time
(trace + lower + compile + execute, measured with perf_counter around the call including
block_until_ready), then --ntimed timed calls, each block_until_ready'd.  Compilation is
therefore excluded from every reported timing.

Memory: two independent numbers per quantity.
  peak_mem_GB  = jax.local_devices()[0].memory_stats()["peak_bytes_in_use"] read AFTER the
                 quantity.  This counter is a process-lifetime running maximum and JAX
                 exposes no reset, so it is monotone across the rows of one run: read it as
                 "peak so far", not as "this quantity alone".  peak_bytes_before is also
                 recorded so the per-quantity increment is recoverable.
  xla_mem_GB   = per-executable, order-independent: temp + argument + output sizes from
                 jitted.lower(args).compile().memory_analysis().  This is the number to
                 compare across quantities.  It costs a second compilation of the same
                 function; it is done AFTER the timing so it cannot contaminate compile_s.

Nothing in JAX-Fluids is modified; e1_wrapper/e1_ad/e1_checks are imported unchanged.
"""
import argparse, json, os, platform, socket, subprocess, sys, time, traceback
from datetime import datetime, timezone

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from e1_wrapper import Residual, make_case_setup, make_numerical_setup
from e1_ad import make_ad, scatter_mul_rule_selftest
from e1_checks import (check_d1_vs_fd, check_d2_symmetry, check_jet_vs_nested,
                       finite, rel_l2, cellwise)

HERE = os.path.dirname(os.path.abspath(__file__))
GB = 1e9  # spec section 4 quotes 5*n^3*8 bytes as 0.08/0.67/5.4 GB, i.e. decimal GB


# --------------------------------------------------------------------------------------
# status classification
# --------------------------------------------------------------------------------------
def classify(exc):
    """Map an exception raised while building/running a quantity onto a spec status."""
    msg = str(exc)
    name = type(exc).__name__
    if "RESOURCE_EXHAUSTED" in msg or "out of memory" in msg.lower():
        return "OOM"
    if isinstance(exc, NotImplementedError):
        # jet raises NotImplementedError("<prim> does not have a jet rule") for a missing primitive
        prim = msg.strip().split()[0].strip("'\"") if msg.strip() else "unknown"
        return "jet_missing_rule:%s" % prim
    if isinstance(exc, KeyError):
        return "jet_missing_rule:%s" % msg.strip("'\" ")
    return "error:%s:%s" % (name, msg.replace("\n", " ")[:300])


def peak_bytes():
    try:
        ms = jax.local_devices()[0].memory_stats()
        if ms is None:
            return None
        return int(ms.get("peak_bytes_in_use"))
    except Exception:
        return None


def mem_analysis(jitted, args):
    """XLA per-executable memory footprint of the SAME function (second compilation)."""
    try:
        ma = jitted.lower(*args).compile().memory_analysis()
        if ma is None:
            return None
        d = {}
        for k in ("temp_size_in_bytes", "argument_size_in_bytes", "output_size_in_bytes",
                  "alias_size_in_bytes", "generated_code_size_in_bytes"):
            d[k] = int(getattr(ma, k, 0) or 0)
        d["sum_GB"] = (d["temp_size_in_bytes"] + d["argument_size_in_bytes"]
                       + d["output_size_in_bytes"]) / GB
        return d
    except Exception as e:
        return {"error": "%s: %s" % (type(e).__name__, str(e)[:200])}


def all_finite(x):
    """Finiteness of a single array or of a tuple/list of arrays."""
    if isinstance(x, (tuple, list)):
        return all(finite(o) for o in x)
    return finite(x)


def time_quantity(name, fn, args, ntimed, keep=False):
    """Time one quantity. Returns (row, output-or-None).  Never raises."""
    row = {"quantity": name, "status": "ok", "compile_s": None, "raw_ms": [],
           "mean_ms": None, "std_ms": None, "min_ms": None,
           "peak_bytes_before": peak_bytes(), "peak_bytes_after": None,
           "peak_mem_GB": None, "xla": None, "xla_mem_GB": None, "finite": None}
    jitted = jax.jit(fn)
    out = None
    try:
        t0 = time.perf_counter()
        out = jax.block_until_ready(jitted(*args))
        row["compile_s"] = time.perf_counter() - t0
    except Exception as e:
        row["status"] = classify(e)
        row["traceback"] = traceback.format_exc()[-1500:]
        row["peak_bytes_after"] = peak_bytes()
        if row["peak_bytes_after"] is not None:
            row["peak_mem_GB"] = row["peak_bytes_after"] / GB
        print("   %-12s %s" % (name, row["status"]), flush=True)
        return row, None
    try:
        for _ in range(ntimed):
            t0 = time.perf_counter()
            o = jax.block_until_ready(jitted(*args))
            row["raw_ms"].append((time.perf_counter() - t0) * 1e3)
            del o
    except Exception as e:
        row["status"] = classify(e)
        row["traceback"] = traceback.format_exc()[-1500:]
    if row["raw_ms"]:
        a = np.asarray(row["raw_ms"], dtype=np.float64)
        row["mean_ms"] = float(a.mean())
        row["std_ms"] = float(a.std())
        row["min_ms"] = float(a.min())
    row["peak_bytes_after"] = peak_bytes()
    if row["peak_bytes_after"] is not None:
        row["peak_mem_GB"] = row["peak_bytes_after"] / GB
    # finiteness (spec check 4)
    try:
        row["finite"] = bool(all_finite(out))
    except Exception as e:
        row["finite"] = None
        row["finite_error"] = "%s: %s" % (type(e).__name__, str(e)[:200])
    if row["status"] == "ok" and row["finite"] is False:
        row["status"] = "nonfinite"
    # XLA memory analysis (second compilation, after timing)
    t0 = time.perf_counter()
    row["xla"] = mem_analysis(jitted, args)
    row["mem_analysis_s"] = time.perf_counter() - t0
    if isinstance(row["xla"], dict) and "sum_GB" in row["xla"]:
        row["xla_mem_GB"] = row["xla"]["sum_GB"]
    nan = float("nan")
    print("   %-12s %-9s mean %9.3f ms  compile %7.2f s  peak %6.3f GB  xla %6.3f GB  finite=%s"
          % (name, row["status"],
             row["mean_ms"] if row["mean_ms"] is not None else nan,
             row["compile_s"] if row["compile_s"] is not None else nan,
             row["peak_mem_GB"] if row["peak_mem_GB"] is not None else nan,
             row["xla_mem_GB"] if row["xla_mem_GB"] is not None else nan,
             row["finite"]), flush=True)
    if not keep:
        del out
        out = None
    return row, out


# --------------------------------------------------------------------------------------
def env_info():
    import importlib.metadata as md

    def ver(pkg):
        try:
            return md.version(pkg)
        except Exception:
            return None

    dev = jax.devices()[0]
    e = {"jax": jax.__version__,
         "jaxlib": ver("jaxlib"),
         "jax_cuda_plugin": {p: ver(p) for p in
                             ("jax-cuda13-plugin", "jax-cuda13-pjrt",
                              "jax-cuda12-plugin", "jax-cuda12-pjrt")},
         "device_kind": dev.device_kind, "device_platform": dev.platform,
         "n_devices": len(jax.devices()), "devices": [str(d) for d in jax.devices()],
         "backend": jax.default_backend(),
         "hostname": socket.gethostname(),
         "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
         "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
         "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
         "python": sys.version, "python_short": platform.python_version(),
         "numpy": np.__version__,
         "date_utc": datetime.now(timezone.utc).isoformat(),
         "x64_enabled": bool(jax.config.read("jax_enable_x64"))}
    for repo, key in ((os.path.join(HERE, "..", "..", "JAXFLUIDS"), "jaxfluids_commit"),
                      (os.path.join(HERE, "..", ".."), "repo_commit")):
        try:
            e[key] = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"],
                                    capture_output=True, text=True,
                                    timeout=30).stdout.strip() or None
        except Exception:
            e[key] = None
    try:
        e["nvidia_smi"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        e["nvidia_smi"] = None
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--numerics", choices=["weno", "aldm"], required=True)
    ap.add_argument("--term-set", choices=["A", "B", "C"], required=True)
    ap.add_argument("--grid", type=int, required=True)
    ap.add_argument("--nsteps", type=int, default=10)
    ap.add_argument("--ntimed", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()

    tag = "%s_%s_%d" % (a.numerics, a.term_set, a.grid)
    outdir = os.path.abspath(a.out)
    cfgdir = os.path.join(outdir, tag)
    os.makedirs(cfgdir, exist_ok=True)

    R0 = {"numerics": a.numerics, "term_set": a.term_set, "grid": a.grid,
          "precision": "float64", "nsteps": a.nsteps, "ntimed": a.ntimed,
          "argv": sys.argv, "env": env_info(), "rows": [], "checks": {}}
    print("== E1 %s  ntimed=%d nsteps=%d" % (tag, a.ntimed, a.nsteps), flush=True)
    print("== device %s  x64=%s" % (R0["env"]["devices"], R0["env"]["x64_enabled"]), flush=True)

    def dump():
        with open(os.path.join(outdir, "results_%s.json" % tag), "w") as fh:
            json.dump(R0, fh, indent=1, default=str)

    try:
        # ---- (a) setups -------------------------------------------------------------
        base_case = json.load(open(os.path.join(HERE, "case_hit.json")))
        base_num = json.load(open(os.path.join(HERE, "num_%s.json" % a.numerics)))
        case = make_case_setup(base_case, a.grid, os.path.join(cfgdir, "jxf"))
        num = make_numerical_setup(base_num, a.term_set)
        prec = num.get("precision", {})
        assert prec.get("is_double_precision_compute") is True, \
            "spec section 3: is_double_precision_compute must be true, got %r" % prec
        json.dump(case, open(os.path.join(cfgdir, "case_setup.json"), "w"), indent=1)
        json.dump(num, open(os.path.join(cfgdir, "numerical_setup.json"), "w"), indent=1)
        R0["case_setup"], R0["numerical_setup"] = case, num

        # ---- (b) state ---------------------------------------------------------------
        t0 = time.perf_counter()
        R = Residual(case, num)
        u = R.advance(a.nsteps)
        R0["build_advance_s"] = time.perf_counter() - t0
        R0["t"], R0["dt"], R0["shape"] = R.t, R.dt, list(u.shape)
        R0["u_dtype"] = str(u.dtype)
        np.save(os.path.join(cfgdir, "state.npy"), np.asarray(u))
        assert str(u.dtype) == "float64", "spec section 8: no float32; got %s" % u.dtype
        print("== state t=%.6g dt=%.6g shape=%s dtype=%s"
              % (R.t, R.dt, u.shape, u.dtype), flush=True)
        dump()

        ad = make_ad(R.f)

        # ---- (c) real directions (computed once, jitted) -----------------------------
        t0 = time.perf_counter()
        u1 = jax.block_until_ready(jax.jit(R.f)(u))
        n1 = jax.block_until_ready(jax.jit(ad["d1"])(u, u1))
        u2 = n1
        n2 = jax.block_until_ready(jax.jit(ad["N2"])(u, u1, u2))
        u3 = n2
        n3 = jax.block_until_ready(jax.jit(ad["N3"])(u, u1, u2, u3))
        u4 = n3
        n4 = jax.block_until_ready(jax.jit(ad["N4"])(u, u1, u2, u3, u4))
        R0["real_directions_s"] = time.perf_counter() - t0
        nested = (n1, n2, n3, n4)
        names = ("u1", "N1", "N2", "N3", "N4")
        vals = (u1, n1, n2, n3, n4)
        R0["norms"] = {"u": float(jnp.linalg.norm(u))}
        R0["norms"].update({k: float(jnp.linalg.norm(v)) for k, v in zip(names, vals)})
        R0["real_directions_finite"] = {k: finite(v) for k, v in zip(names, vals)}
        print("== norms", R0["norms"], flush=True)
        dump()

        # ---- (d) timings, real directions --------------------------------------------
        d1, d2, d3, d4 = ad["d1"], ad["d2"], ad["d3"], ad["d4"]
        jet_k = ad["jet_k"]
        plan = [
            ("f", R.f, (u,)),
            ("d1", d1, (u, u1)),
            ("d2", d2, (u, u1, u2)),
            ("d3", d3, (u, u1, u1, u1)),
            ("d4", d4, (u, u1, u1, u1, u1)),
            ("N2", ad["N2"], (u, u1, u2)),
            ("N3", ad["N3"], (u, u1, u2, u3)),
            ("N4", ad["N4"], (u, u1, u2, u3, u4)),
            ("ladder", ad["ladder"], (u,)),
        ]
        for name, fn, args in plan:
            row, _ = time_quantity(name, fn, args, a.ntimed)
            R0["rows"].append(row)
            dump()

        series = (u1, n1, n2, n3)
        jet_out = {}
        for k in range(1, 5):
            row, out = time_quantity("jet%d" % k, lambda uu, *s: jet_k(uu, s),
                                     (u,) + series[:k], a.ntimed, keep=True)
            R0["rows"].append(row)
            jet_out[k] = out
            dump()

        row, _ = time_quantity("jet_ladder", ad["jet_ladder"], (u,), a.ntimed)
        R0["rows"].append(row)
        dump()

        # ---- (e) random directions -----------------------------------------------------
        keys = jax.random.split(jax.random.PRNGKey(0), 4)
        rv = []
        for kk in keys:
            v = jax.random.normal(kk, u.shape, dtype=u.dtype)
            rv.append(jax.block_until_ready(v / jnp.linalg.norm(v)))
        R0["random_direction_norms"] = [float(jnp.linalg.norm(v)) for v in rv]
        rand_plan = [(d1, (u, rv[0])),
                     (d2, (u, rv[0], rv[1])),
                     (d3, (u, rv[0], rv[1], rv[2])),
                     (d4, (u, rv[0], rv[1], rv[2], rv[3]))]
        for k, (fn, args) in enumerate(rand_plan, start=1):
            row, _ = time_quantity("d%d_rand" % k, fn, args, a.ntimed)
            R0["rows"].append(row)
            dump()

        # ---- (f) checks -----------------------------------------------------------------
        C = R0["checks"]
        try:
            C["check1_d1_vs_fd"] = check_d1_vs_fd(jax.jit(R.f), jax.jit(d1), u, u1)
        except Exception as e:
            C["check1_d1_vs_fd"] = {"status": classify(e),
                                    "traceback": traceback.format_exc()[-1500:]}
        print("   check1", C["check1_d1_vs_fd"], flush=True)
        dump()
        try:
            C["check2_d2_symmetry"] = check_d2_symmetry(jax.jit(d2), u, u1, n1)
        except Exception as e:
            C["check2_d2_symmetry"] = {"status": classify(e),
                                       "traceback": traceback.format_exc()[-1500:]}
        print("   check2", C["check2_d2_symmetry"], flush=True)
        dump()

        C["check3_jet_vs_nested"] = {}
        for k in range(1, 5):
            if jet_out.get(k) is None:
                st = [r["status"] for r in R0["rows"] if r["quantity"] == "jet%d" % k]
                C["check3_jet_vs_nested"][k] = {"status": st[0] if st else "missing"}
            else:
                try:
                    C["check3_jet_vs_nested"][k] = {
                        "status": "ok",
                        "per_order": check_jet_vs_nested(jet_out[k], nested[:k])}
                except Exception as e:
                    C["check3_jet_vs_nested"][k] = {"status": classify(e)}
            print("   check3 k=%d" % k, C["check3_jet_vs_nested"][k], flush=True)
        dump()

        C["check4_finiteness"] = {r["quantity"]: r["finite"] for r in R0["rows"]}
        C["check4_finiteness"].update({"real_%s" % k: v for k, v
                                       in R0["real_directions_finite"].items()})
        C["check4_nonfinite_list"] = sorted(k for k, v in C["check4_finiteness"].items()
                                            if v is not True)

        # spec section 5.5: jet convention on sin + the scatter-mul rule self-test
        try:
            import math
            from jax.experimental import jet as jet_mod
            ad_s = make_ad(jnp.sin)
            u0, s = 0.3, (1.0, 0.5, -0.2, 0.1)
            us = tuple(jnp.float64(x) for x in (u0,) + s)
            nest = [ad_s["d1"](us[0], us[1]),
                    ad_s["N2"](us[0], us[1], us[2]),
                    ad_s["N3"](us[0], us[1], us[2], us[3]),
                    ad_s["N4"](us[0], us[1], us[2], us[3], us[4])]
            _, jt = jet_mod.jet(jnp.sin, (us[0],), ((us[1], us[2], us[3], us[4]),))
            c, sn = math.cos(u0), math.sin(u0)
            ana = [c * s[0],
                   c * s[1] - sn * s[0] ** 2,
                   c * s[2] - 3 * sn * s[0] * s[1] - c * s[0] ** 3,
                   c * s[3] - 4 * sn * s[0] * s[2] - 3 * sn * s[1] ** 2
                   - 6 * c * s[0] ** 2 * s[1] + sn * s[0] ** 4]
            C["check5_jet_convention_sin"] = {
                "rel_jet_vs_nested": [rel_l2(x, y) for x, y in zip(jt, nest)],
                "rel_nested_vs_analytic": [rel_l2(x, y) for x, y in zip(nest, ana)]}
            C["check5_scatter_mul_rule_selftest"] = scatter_mul_rule_selftest()
        except Exception as e:
            C["check5_jet_convention_sin"] = {"status": classify(e)}
        dump()

        # check 0: wrapper f vs one EULER step of the SimulationManager on the same state
        try:
            RE = Residual(case, make_numerical_setup(base_num, a.term_set,
                                                     integrator="EULER"))
            RE.set_state_from(R)
            u_new = RE.advance(1)
            diff = np.asarray(u_new - u, dtype=np.float64).ravel()
            fv = np.asarray(u1, dtype=np.float64).ravel()
            dt_fit = float(diff @ fv / (fv @ fv))
            C["check0_euler_step"] = {"dt_after_step": RE.dt, "dt_fit": dt_fit,
                                      "rel_err_with_dt_after": rel_l2(diff / RE.dt, fv),
                                      "rel_err_with_dt_fit": rel_l2(diff / dt_fit, fv)}
            C["check0_euler_step"].update({"cell_" + k: v for k, v
                                           in cellwise(diff / dt_fit, fv, 1e-8).items()})
        except Exception as e:
            C["check0_euler_step"] = {"status": classify(e),
                                      "traceback": traceback.format_exc()[-1500:]}
        print("   check0", C["check0_euler_step"], flush=True)

        R0["status"] = "complete"
    except Exception as e:
        R0["status"] = "fatal:%s" % type(e).__name__
        R0["fatal_error"] = "%s: %s" % (type(e).__name__, e)
        R0["fatal_traceback"] = traceback.format_exc()[-4000:]
        print("FATAL", R0["fatal_error"], flush=True)
        print(R0["fatal_traceback"], flush=True)

    dump()
    print("== wrote", os.path.join(outdir, "results_%s.json" % tag),
          "status", R0["status"], flush=True)
    return 0 if R0["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
