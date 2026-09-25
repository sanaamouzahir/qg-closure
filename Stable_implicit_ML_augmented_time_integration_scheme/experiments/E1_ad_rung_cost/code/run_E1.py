"""E1: one invocation = one configuration (numerics x term set x grid).

Times every quantity of E1_SPEC.md section 2 as a separately jitted function on one GPU,
runs the correctness checks of section 5, and writes results_<numerics>_<set>_<grid>.json.

Layout (restructure 2026-09-25): this file lives in E1_ad_rung_cost/code/; the base setups are read from
../setup/{case_hit,num_weno,num_aldm}.json; one run directory OUT (--out, e.g. ../results/production_23614136)
receives OUT/tables/results_<tag>.json and OUT/configs/<tag>/{case_setup.json, numerical_setup.json, state.npy, jxf/}.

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

OOM (spec section 4: "OOM is a result"; section 8: no planned entry silently skipped):
  state build OOM   -> every planned row written with status OOM:state_build, checks not_run,
                       exit 0.
  direction OOM     -> the real directions u1=f(u), N1, N2, N3 (, N4 for check3) are built one
                       at a time; the first failure (e.g. OOM:direction_N3) becomes the status
                       of every row that needs that or a later direction; all other rows are
                       still timed.  Each row records the directions it used ("directions").
  per-quantity OOM  -> status OOM, device buffers of the failed call dropped (gc), continue.
  Evidence: array 23614136 -- 16/18 tasks died at the unprotected direction/state build
  (128^3 A/C: jit_N3 tried to allocate 16-30 GiB on a 48 GB L40S).

Nothing in JAX-Fluids is modified; e1_wrapper/e1_ad/e1_checks are imported unchanged.
"""
import argparse, gc, json, os, platform, socket, subprocess, sys, time, traceback
from datetime import datetime, timezone

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from e1_wrapper import Residual, make_case_setup, make_numerical_setup
from e1_ad import make_ad, scatter_mul_rule_selftest
from e1_checks import (check_d1_vs_fd, check_d2_symmetry, check_jet_vs_nested,
                       finite, rel_l2, cellwise)

HERE = os.path.dirname(os.path.abspath(__file__))                     # E1_ad_rung_cost/code
SETUP = os.path.abspath(os.path.join(HERE, "..", "setup"))            # case_hit.json, num_weno.json, num_aldm.json
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))          # project root (holds JAXFLUIDS/)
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


ROW_ORDER = ["f", "d1", "d2", "d3", "d4", "N2", "N3", "N4", "ladder",
             "jet1", "jet2", "jet3", "jet4", "jet_ladder",
             "d1_rand", "d2_rand", "d3_rand", "d4_rand"]
CHECK_NAMES = ["check0_euler_step", "check1_d1_vs_fd", "check2_d2_symmetry",
               "check3_jet_vs_nested", "check4_finiteness", "check5_jet_convention_sin"]


def is_oom(exc):
    """GPU OOM as raised by XLA (jax.errors.JaxRuntimeError / XlaRuntimeError); job 23614136
    logs: 'RESOURCE_EXHAUSTED: Out of memory while trying to allocate 23.63GiB ...'."""
    return classify(exc) == "OOM"


def oom_message(exc):
    """First line of the exception message (carries the allocation size for an OOM)."""
    return ("%s: %s" % (type(exc).__name__, str(exc).strip().split(chr(10))[0]))[:400]


def free_memory():
    """Drop unreachable device buffers (a failed executable's arguments/outputs held only by
    dead frames) so a later, smaller quantity can still allocate."""
    gc.collect()


def placeholder_row(name, status, directions):
    """A planned row that was not attempted (spec section 8: every planned entry appears)."""
    return {"quantity": name, "status": status, "directions": directions,
            "compile_s": None, "raw_ms": [], "mean_ms": None, "std_ms": None,
            "min_ms": None, "peak_bytes_before": None, "peak_bytes_after": None,
            "peak_mem_GB": None, "xla": None, "xla_mem_GB": None, "finite": None}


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
    failed = False
    try:
        t0 = time.perf_counter()
        out = jax.block_until_ready(jitted(*args))
        row["compile_s"] = time.perf_counter() - t0
    except Exception as e:
        failed = True
        row["status"] = classify(e)
        row["error"] = oom_message(e)
        row["traceback"] = traceback.format_exc()[-1500:]
        row["peak_bytes_after"] = peak_bytes()
        if row["peak_bytes_after"] is not None:
            row["peak_mem_GB"] = row["peak_bytes_after"] / GB
        print("   %-12s %s  %s" % (name, row["status"], row["error"]), flush=True)
    if failed:
        # outside the except block: the exception and its traceback frames are released
        # first, then the failed executable, then gc drops their device buffers
        jitted = out = None
        free_memory()
        return row, None
    try:
        for _ in range(ntimed):
            t0 = time.perf_counter()
            o = jax.block_until_ready(jitted(*args))
            row["raw_ms"].append((time.perf_counter() - t0) * 1e3)
            del o
    except Exception as e:
        row["status"] = classify(e)
        row["error"] = oom_message(e)
        row["traceback"] = traceback.format_exc()[-1500:]
    if row["status"] != "ok":
        free_memory()   # after the except block, so the traceback frames are already gone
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
    for repo, key in ((os.path.join(ROOT, "JAXFLUIDS"), "jaxfluids_commit"),
                      (ROOT, "repo_commit")):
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
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "production_new"),
                    help="run directory; results_<tag>.json -> OUT/tables/, per-config files -> OUT/configs/<tag>/")
    a = ap.parse_args()

    tag = "%s_%s_%d" % (a.numerics, a.term_set, a.grid)
    rundir = os.path.abspath(a.out)
    outdir = os.path.join(rundir, "tables")                  # results_<tag>.json (merge_E1.py reads them here)
    cfgdir = os.path.join(rundir, "configs", tag)            # case_setup.json, numerical_setup.json, state.npy, jxf/
    os.makedirs(outdir, exist_ok=True)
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
        base_case = json.load(open(os.path.join(SETUP, "case_hit.json")))
        base_num = json.load(open(os.path.join(SETUP, "num_%s.json" % a.numerics)))
        case = make_case_setup(base_case, a.grid, os.path.join(cfgdir, "jxf"))
        num = make_numerical_setup(base_num, a.term_set)
        prec = num.get("precision", {})
        assert prec.get("is_double_precision_compute") is True, \
            "spec section 3: is_double_precision_compute must be true, got %r" % prec
        json.dump(case, open(os.path.join(cfgdir, "case_setup.json"), "w"), indent=1)
        json.dump(num, open(os.path.join(cfgdir, "numerical_setup.json"), "w"), indent=1)
        R0["case_setup"], R0["numerical_setup"] = case, num

        # ---- (b) state ---------------------------------------------------------------
        # Spec section 4: OOM is a result.  An OOM here (512^3: Residual construction or the
        # 10-step advance) leaves nothing to measure, so every planned row is written with
        # status OOM:state_build and the checks as not_run, and the task exits 0.
        t0 = time.perf_counter()
        try:
            R = Residual(case, num)
            u = R.advance(a.nsteps)
        except Exception as e:
            if not is_oom(e):
                raise
            R0["build_advance_s"] = time.perf_counter() - t0
            R0["state_build_error"] = oom_message(e)
            R0["state_build_traceback"] = traceback.format_exc()[-1500:]
            print("== state build OOM:", R0["state_build_error"], flush=True)
            R0["rows"] = [placeholder_row(q, "OOM:state_build", "-") for q in ROW_ORDER]
            R0["checks"] = {c: {"status": "not_run:state_build_OOM"} for c in CHECK_NAMES}
            R0["status"] = "OOM:state_build"
            dump()
            print("== wrote", os.path.join(outdir, "results_%s.json" % tag),
                  "status", R0["status"], flush=True)
            return 0
        R0["build_advance_s"] = time.perf_counter() - t0
        R0["t"], R0["dt"], R0["shape"] = R.t, R.dt, list(u.shape)
        R0["u_dtype"] = str(u.dtype)
        np.save(os.path.join(cfgdir, "state.npy"), np.asarray(u))
        assert str(u.dtype) == "float64", "spec section 8: no float32; got %s" % u.dtype
        print("== state t=%.6g dt=%.6g shape=%s dtype=%s"
              % (R.t, R.dt, u.shape, u.dtype), flush=True)
        dump()

        ad = make_ad(R.f)

        # ---- (c) real directions, built incrementally and protected -------------------
        # u1 = f(u), u2 = N1, u3 = N2, u4 = N3 (spec section 1).  N4 is needed only as the
        # nested reference of check3 order 4.  A direction that fails (OOM) makes every later
        # one unavailable with the SAME root-cause status; every row that needs a missing
        # direction is recorded with that status, everything else is still timed.
        D = {}          # name -> array, only for directions that exist
        D_status = {}   # name -> "ok" | root-cause status of the missing direction
        D_label = {"u1": "f", "u2": "direction_N1", "u3": "direction_N2",
                   "u4": "direction_N3", "n4": "direction_N4"}
        build = [("u1", lambda: jax.jit(R.f)(u)),
                 ("u2", lambda: jax.jit(ad["d1"])(u, D["u1"])),
                 ("u3", lambda: jax.jit(ad["N2"])(u, D["u1"], D["u2"])),
                 ("u4", lambda: jax.jit(ad["N3"])(u, D["u1"], D["u2"], D["u3"])),
                 ("n4", lambda: jax.jit(ad["N4"])(u, D["u1"], D["u2"], D["u3"], D["u4"]))]
        R0["direction_build"] = {}
        root = None
        t0 = time.perf_counter()
        for dn, thunk in build:
            if root is not None:
                D_status[dn] = root
                continue
            t1 = time.perf_counter()
            try:
                D[dn] = jax.block_until_ready(thunk())
                D_status[dn] = "ok"
                R0["direction_build"][dn] = {"status": "ok", "s": time.perf_counter() - t1}
            except Exception as e:
                st = classify(e)
                root = ("OOM:%s" % D_label[dn]) if st == "OOM" else \
                       ("not_run:%s_failed:%s" % (D_label[dn], st))
                D_status[dn] = root
                R0["direction_build"][dn] = {"status": root, "s": time.perf_counter() - t1,
                                             "error": oom_message(e),
                                             "traceback": traceback.format_exc()[-1500:]}
                print("== direction %s (%s) FAILED: %s -- %s"
                      % (dn, D_label[dn], root, oom_message(e)), flush=True)
            free_memory()
        R0["real_directions_s"] = time.perf_counter() - t0
        R0["direction_status"] = dict(D_status)
        # names in the rung convention: u1 = f(u), N1 = u2, N2 = u3, N3 = u4, N4 = n4
        rung = {"u1": "u1", "u2": "N1", "u3": "N2", "u4": "N3", "n4": "N4"}
        R0["norms"] = {"u": float(jnp.linalg.norm(u))}
        R0["norms"].update({rung[k]: float(jnp.linalg.norm(v)) for k, v in D.items()})
        R0["real_directions_finite"] = {rung[k]: finite(v) for k, v in D.items()}
        print("== norms", R0["norms"], flush=True)
        print("== direction status", D_status, flush=True)
        dump()

        def need(*names):
            """None if all directions exist, else the root-cause status of the first missing."""
            for n in names:
                if n not in D:
                    return D_status[n]
            return None

        def run_row(name, fn, argnames, directions, keep=False, gate=None):
            """Time one row whose arguments are u plus the named directions, or record the
            missing-direction status.  argnames: tuple of D keys (after u); gate: directions
            that must exist without being passed (defaults to argnames)."""
            req = tuple(argnames) + tuple(gate or ())
            miss = need(*req)
            if miss is not None:
                row = placeholder_row(name, miss, directions)
                print("   %-12s %s (not attempted: needs %s)"
                      % (name, miss, ",".join(req)), flush=True)
                R0["rows"].append(row)
                dump()
                return None
            row, out = time_quantity(name, fn, (u,) + tuple(D[n] for n in argnames),
                                     a.ntimed, keep=keep)
            row["directions"] = directions
            R0["rows"].append(row)
            dump()
            return out

        # ---- (d) timings, real directions --------------------------------------------
        d1, d2, d3, d4 = ad["d1"], ad["d2"], ad["d3"], ad["d4"]
        jet_k = ad["jet_k"]
        run_row("f", R.f, (), "-")
        run_row("d1", d1, ("u1",), "v=u1")
        # d2's cost does not depend on direction values (spec section 4, checked by d2_rand);
        # when N1 is missing, fall back to (u1,u1) and say so.
        if "u2" in D:
            run_row("d2", d2, ("u1", "u2"), "v=u1,w=N1")
        else:
            run_row("d2", d2, ("u1", "u1"), "v=u1,w=u1 (N1 unavailable: %s)" % D_status["u2"])
        run_row("d3", d3, ("u1", "u1", "u1"), "u1,u1,u1")
        run_row("d4", d4, ("u1", "u1", "u1", "u1"), "u1,u1,u1,u1")
        run_row("N2", ad["N2"], ("u1", "u2"), "u1,u2=N1")
        run_row("N3", ad["N3"], ("u1", "u2", "u3"), "u1,u2=N1,u3=N2")
        run_row("N4", ad["N4"], ("u1", "u2", "u3", "u4"), "u1,u2=N1,u3=N2,u4=N3")
        # ladder builds its own directions from u, but it contains the full N3 computation;
        # when the standalone N3 direction OOMed it is recorded with that root cause.
        run_row("ladder", ad["ladder"], (), "internal recursion from u (gated on N3 direction)",
                gate=("u4",))

        jet_out = {}
        series_names = ("u1", "u2", "u3", "u4")
        series_lab = ("u1", "N1", "N2", "N3")
        for k in range(1, 5):
            jet_out[k] = run_row("jet%d" % k, lambda uu, *s: jet_k(uu, s), series_names[:k],
                                 "series=(%s)" % ",".join(series_lab[:k]), keep=True)
        run_row("jet_ladder", ad["jet_ladder"], (),
                "internal recursion from u (gated on N3 direction)", gate=("u4",))

        # ---- (e) random directions (need no recursion) --------------------------------
        keys = jax.random.split(jax.random.PRNGKey(0), 4)
        for i, kk in enumerate(keys):
            v = jax.random.normal(kk, u.shape, dtype=u.dtype)
            D["r%d" % i] = jax.block_until_ready(v / jnp.linalg.norm(v))
            D_status["r%d" % i] = "ok"
        R0["random_direction_norms"] = [float(jnp.linalg.norm(D["r%d" % i])) for i in range(4)]
        for k, fn in enumerate((d1, d2, d3, d4), start=1):
            rn = tuple("r%d" % i for i in range(k))
            run_row("d%d_rand" % k, fn, rn, "random unit-norm " + ",".join(rn))

        # ---- (f) checks -----------------------------------------------------------------
        C = R0["checks"]
        if "u1" in D:
            try:
                C["check1_d1_vs_fd"] = check_d1_vs_fd(jax.jit(R.f), jax.jit(d1), u, D["u1"])
            except Exception as e:
                C["check1_d1_vs_fd"] = {"status": classify(e),
                                        "traceback": traceback.format_exc()[-1500:]}
            free_memory()
        else:
            C["check1_d1_vs_fd"] = {"status": "not_run:" + D_status["u1"]}
        print("   check1", C["check1_d1_vs_fd"], flush=True)
        dump()
        if "u1" in D and "u2" in D:
            try:
                C["check2_d2_symmetry"] = check_d2_symmetry(jax.jit(d2), u, D["u1"], D["u2"])
            except Exception as e:
                C["check2_d2_symmetry"] = {"status": classify(e),
                                           "traceback": traceback.format_exc()[-1500:]}
            free_memory()
        else:
            C["check2_d2_symmetry"] = {"status": "not_run:" + (need("u1", "u2") or "?")}
        print("   check2", C["check2_d2_symmetry"], flush=True)
        dump()

        C["check3_jet_vs_nested"] = {}
        nested_names = ("u2", "u3", "u4", "n4")   # N1..N4
        for k in range(1, 5):
            if jet_out.get(k) is None:
                st = [r["status"] for r in R0["rows"] if r["quantity"] == "jet%d" % k]
                C["check3_jet_vs_nested"][k] = {"status": "not_run:jet%d_%s"
                                                % (k, st[0] if st else "absent")}
            elif need(*nested_names[:k]) is not None:
                C["check3_jet_vs_nested"][k] = {
                    "status": "not_run:nested_reference_" + need(*nested_names[:k])}
            else:
                try:
                    C["check3_jet_vs_nested"][k] = {
                        "status": "ok",
                        "per_order": check_jet_vs_nested(
                            jet_out[k], tuple(D[n] for n in nested_names[:k]))}
                except Exception as e:
                    C["check3_jet_vs_nested"][k] = {"status": classify(e)}
            print("   check3 k=%d" % k, C["check3_jet_vs_nested"][k], flush=True)
        jet_out.clear()
        free_memory()
        dump()

        C["check4_finiteness"] = {r["quantity"]: r["finite"] for r in R0["rows"]}
        C["check4_finiteness"].update({"real_%s" % k: v for k, v
                                       in R0["real_directions_finite"].items()})
        # rows never run carry finite=None; list them apart from genuine nonfinite outputs
        C["check4_nonfinite_list"] = sorted(k for k, v in C["check4_finiteness"].items()
                                            if v is False)
        C["check4_not_run_list"] = sorted(k for k, v in C["check4_finiteness"].items()
                                          if v is None)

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
        if "u1" in D:
            try:
                RE = Residual(case, make_numerical_setup(base_num, a.term_set,
                                                         integrator="EULER"))
                RE.set_state_from(R)
                u_new = RE.advance(1)
                diff = np.asarray(u_new - u, dtype=np.float64).ravel()
                fv = np.asarray(D["u1"], dtype=np.float64).ravel()
                dt_fit = float(diff @ fv / (fv @ fv))
                C["check0_euler_step"] = {"dt_after_step": RE.dt, "dt_fit": dt_fit,
                                          "rel_err_with_dt_after": rel_l2(diff / RE.dt, fv),
                                          "rel_err_with_dt_fit": rel_l2(diff / dt_fit, fv)}
                C["check0_euler_step"].update({"cell_" + k: v for k, v
                                               in cellwise(diff / dt_fit, fv, 1e-8).items()})
            except Exception as e:
                C["check0_euler_step"] = {"status": classify(e),
                                          "traceback": traceback.format_exc()[-1500:]}
        else:
            C["check0_euler_step"] = {"status": "not_run:" + D_status["u1"]}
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
