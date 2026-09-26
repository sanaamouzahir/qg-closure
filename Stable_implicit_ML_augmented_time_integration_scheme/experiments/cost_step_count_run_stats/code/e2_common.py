"""E2 shared helpers: status classification, timing protocol (spec 4.3), memory, env info, state loading.

Import order matters: this module enables x64 BEFORE anything builds arrays.  It imports jax, so it may only
run inside a Slurm job (never on the ORCD login node).

Timing protocol (spec 4.3): jitted; jax.block_until_ready; one warm-up call NOT counted (its wall time =
trace + compile + first execution, reported as compile_s); NTIMED = 10 timed calls; mean, std (population,
ddof=0 as E1), min in ms.  Peak memory: jax.local_devices()[0].memory_stats()["peak_bytes_in_use"] is a
process-lifetime maximum with no reset (decision 8) -> every (state, grid, term set, limiter, measurement)
group runs in a fresh process (e2_worker.py) and rows carry peak_bytes_before/after; xla_mem_GB = the
compiled executable's memory_analysis() (temp + argument + output), order-independent.
"""
import gc
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from e2_paths import ROOT, STATES, state_files  # noqa: E402

GB = 1e9
NTIMED = 10
STABLE_TANGENT = False   # process flag: set True by e2_worker for groups with params["stable_tangent"]


# ---------------------------------------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------------------------------------
def classify(exc) -> str:
    """Spec section 8 statuses: OOM for XLA RESOURCE_EXHAUSTED; anything else error:<type>:<msg>."""
    msg = str(exc)
    if "RESOURCE_EXHAUSTED" in msg or "out of memory" in msg.lower():
        return "OOM"
    return "error:%s:%s" % (type(exc).__name__, msg.replace("\n", " ")[:300])


def short_error(exc) -> str:
    return ("%s: %s" % (type(exc).__name__, str(exc).strip().split("\n")[0]))[:400]


def free_memory():
    gc.collect()


def finite(x) -> bool:
    if isinstance(x, (tuple, list)):
        return all(finite(o) for o in x)
    return bool(np.isfinite(np.asarray(x)).all())


def peak_bytes():
    try:
        ms = jax.local_devices()[0].memory_stats()
        return None if ms is None else int(ms.get("peak_bytes_in_use"))
    except Exception:
        return None


def bytes_in_use():
    try:
        ms = jax.local_devices()[0].memory_stats()
        return None if ms is None else int(ms.get("bytes_in_use"))
    except Exception:
        return None


def mem_analysis(jitted, args):
    """XLA per-executable footprint (second compilation, run AFTER timing so it cannot touch compile_s)."""
    try:
        ma = jitted.lower(*args).compile().memory_analysis()
        if ma is None:
            return None
        d = {k: int(getattr(ma, k, 0) or 0) for k in
             ("temp_size_in_bytes", "argument_size_in_bytes", "output_size_in_bytes",
              "alias_size_in_bytes", "generated_code_size_in_bytes")}
        d["sum_GB"] = (d["temp_size_in_bytes"] + d["argument_size_in_bytes"] + d["output_size_in_bytes"]) / GB
        return d
    except Exception as e:
        return {"error": short_error(e)}


def time_jitted(fn, args, ntimed=NTIMED, keep=False, xla=True):
    """Time jax.jit(fn)(*args) per spec 4.3.  Never raises.  Returns (row, out-or-None).
    row: status, compile_s, raw_ms, mean_ms, std_ms, min_ms, peak_bytes_before/after, peak_mem_GB,
    xla, xla_mem_GB, finite."""
    row = {"status": "ok", "compile_s": None, "raw_ms": [], "mean_ms": None, "std_ms": None, "min_ms": None,
           "peak_bytes_before": peak_bytes(), "peak_bytes_after": None, "peak_mem_GB": None,
           "xla": None, "xla_mem_GB": None, "finite": None}
    jitted = jax.jit(fn)
    out, failed = None, False
    try:
        t0 = time.perf_counter()
        out = jax.block_until_ready(jitted(*args))
        row["compile_s"] = time.perf_counter() - t0
    except Exception as e:
        failed = True
        row["status"], row["error"] = classify(e), short_error(e)
        row["traceback"] = traceback.format_exc()[-1500:]
    if failed:
        jitted = out = None
        free_memory()
        row["peak_bytes_after"] = peak_bytes()
        row["peak_mem_GB"] = None if row["peak_bytes_after"] is None else row["peak_bytes_after"] / GB
        return row, None
    try:
        for _ in range(ntimed):
            t0 = time.perf_counter()
            o = jax.block_until_ready(jitted(*args))
            row["raw_ms"].append((time.perf_counter() - t0) * 1e3)
            del o
    except Exception as e:
        row["status"], row["error"] = classify(e), short_error(e)
        row["traceback"] = traceback.format_exc()[-1500:]
    if row["raw_ms"]:
        a = np.asarray(row["raw_ms"], dtype=np.float64)
        row["mean_ms"], row["std_ms"], row["min_ms"] = float(a.mean()), float(a.std()), float(a.min())
    row["peak_bytes_after"] = peak_bytes()
    row["peak_mem_GB"] = None if row["peak_bytes_after"] is None else row["peak_bytes_after"] / GB
    try:
        row["finite"] = finite(out)
    except Exception as e:
        row["finite_error"] = short_error(e)
    if row["status"] == "ok" and row["finite"] is False:
        row["status"] = "nonfinite"
    if xla:
        t0 = time.perf_counter()
        row["xla"] = mem_analysis(jitted, args)
        row["mem_analysis_s"] = time.perf_counter() - t0
        if isinstance(row["xla"], dict) and "sum_GB" in row["xla"]:
            row["xla_mem_GB"] = row["xla"]["sum_GB"]
    if not keep:
        out = None
    return row, out


def time_callable(call, ntimed=NTIMED):
    """Time an already-compiled callable call() -> arrays (e.g. a linearized f_lin(v) Partial, which dispatches
    its own compiled executable).  First call = warm-up (compile_s), then ntimed timed calls.  Never raises."""
    row = {"status": "ok", "compile_s": None, "raw_ms": [], "mean_ms": None, "std_ms": None, "min_ms": None,
           "peak_bytes_before": peak_bytes(), "peak_bytes_after": None, "peak_mem_GB": None, "finite": None}
    out = None
    try:
        t0 = time.perf_counter()
        out = jax.block_until_ready(call())
        row["compile_s"] = time.perf_counter() - t0
        for _ in range(ntimed):
            t0 = time.perf_counter()
            o = jax.block_until_ready(call())
            row["raw_ms"].append((time.perf_counter() - t0) * 1e3)
            del o
    except Exception as e:
        row["status"], row["error"] = classify(e), short_error(e)
        row["traceback"] = traceback.format_exc()[-1500:]
    if row["raw_ms"]:
        a = np.asarray(row["raw_ms"], dtype=np.float64)
        row["mean_ms"], row["std_ms"], row["min_ms"] = float(a.mean()), float(a.std()), float(a.min())
    row["peak_bytes_after"] = peak_bytes()
    row["peak_mem_GB"] = None if row["peak_bytes_after"] is None else row["peak_bytes_after"] / GB
    if out is not None:
        row["finite"] = finite(out)
        if row["status"] == "ok" and row["finite"] is False:
            row["status"] = "nonfinite"
    return row, out


# ---------------------------------------------------------------------------------------------------------
# environment (env.json)
# ---------------------------------------------------------------------------------------------------------
def env_info() -> dict:
    import importlib.metadata as md

    def ver(p):
        try:
            return md.version(p)
        except Exception:
            return None

    dev = jax.devices()[0]
    e = {"jax": jax.__version__, "jaxlib": ver("jaxlib"),
         "jax_cuda_plugin": {p: ver(p) for p in ("jax-cuda13-plugin", "jax-cuda13-pjrt")},
         "jaxfluids": ver("jaxfluids"), "numpy": np.__version__,
         "device_kind": dev.device_kind, "device_platform": dev.platform, "devices": [str(d) for d in jax.devices()],
         "hostname": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
         "python": sys.version, "python_short": platform.python_version(),
         "x64_enabled": bool(jax.config.read("jax_enable_x64")),
         "date_utc": datetime.now(timezone.utc).isoformat()}
    try:
        e["jaxfluids_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=os.path.join(ROOT, "JAXFLUIDS"),
                                               capture_output=True, text=True, timeout=30).stdout.strip() or None
    except Exception:
        e["jaxfluids_commit"] = None
    try:
        e["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                          "--format=csv,noheader"], capture_output=True, text=True,
                                         timeout=30).stdout.strip()
    except Exception:
        e["nvidia_smi"] = None
    return e


def assert_l40s():
    """Decision 4: every timing on an NVIDIA L40S."""
    kind = jax.devices()[0].device_kind
    assert jax.devices()[0].platform == "gpu" and "L40S" in kind, "not an L40S: %r" % kind
    return kind


# ---------------------------------------------------------------------------------------------------------
# states
# ---------------------------------------------------------------------------------------------------------
def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


class State:
    """A saved, verified state (states/<state>_<N>/): u (device array), meta (state.json), case, lane num."""

    def __init__(self, state: str, grid: int, verify_sha: bool = True):
        self.state, self.grid = state, int(grid)
        self.files = state_files(state, grid)
        self.meta = json.load(open(self.files["meta"]))
        assert self.meta.get("verified") is True, "state %s_%d not verified by the state builder" % (state, grid)
        if verify_sha:
            s = sha256_file(self.files["u"])
            assert s == self.meta["u_sha256"], ("state.npy sha mismatch", s, self.meta["u_sha256"])
        u = np.load(self.files["u"])
        assert u.dtype == np.float64 and u.shape == (5, grid, grid, grid), (u.dtype, u.shape)
        self.u = jnp.asarray(u)
        self.case = json.load(open(self.files["case"]))
        self.num = json.load(open(self.files["num"]))
        self.t = float(self.meta["t"])
        self.h_rk3 = float(self.meta["h_RK3"])
        self.lane_limiters = STATES[state]["limiters"]
        self.has_heater = bool(STATES[state]["heater"])

    def limiter_settings(self, term_set: str):
        """Spec 4.2 + decision 7: C, E, A with lane limiters AND off (H, B); T1 only 'none'."""
        if self.lane_limiters == "none":
            return ["none"]
        return ["on", "off"] if term_set in ("C", "E", "A") else ["on"]

    def residual(self, term_set: str, limiters: str = None, heater: bool = None, stable_tangent: bool = None):
        """E2Residual at this state's (t, h_RK3).  heater defaults to (H state and set C).  stable_tangent
        defaults to the process flag STABLE_TANGENT (set by e2_worker from the group's params), applied to
        sets with a convective flux only."""
        from e2_wrapper import build_residual, TERM_SETS
        limiters = self.lane_limiters if limiters is None else limiters
        if heater is None:
            heater = self.has_heater and term_set == "C"
        if stable_tangent is None:
            stable_tangent = STABLE_TANGENT and TERM_SETS[term_set][0]
        return build_residual(self.case, self.num, term_set, limiters, heater, self.t, self.h_rk3,
                              stable_tangent=stable_tangent)

    def check_f_ref(self, R, fu) -> float:
        """rel-l2 of f(u) (set C, lane limiters, lane heater) against the builder's saved f: continuity guard."""
        ref = np.load(self.files["f_ref"])
        a = np.asarray(fu, dtype=np.float64)
        return float(np.linalg.norm(a - ref) / max(np.linalg.norm(ref), 1e-300))


def random_unit(shape, seed: int, dtype=jnp.float64):
    v = jax.random.normal(jax.random.PRNGKey(seed), shape, dtype=dtype)
    return v / jnp.linalg.norm(v)


# ---------------------------------------------------------------------------------------------------------
# linear operators (shared by M2 (ii) and M4-M7; ONE recipe so the two agree)
# ---------------------------------------------------------------------------------------------------------
_APPLY = jax.jit(lambda fl, v: fl(v))


def linearize_op(f, u):
    """y = f(u) and apply(v) = f'(u) v from ONE jax.linearize of the jitted f (residuals computed once, held on
    the device).  jax.linearize returns f_lin as a jax.tree_util.Partial (a pytree whose leaves are the
    residuals), so it is passed as an ARGUMENT of a jitted apply: every application is one compiled
    executable, not an op-by-op evaluation of the linear jaxpr.  VERIFIED on jax 0.11.2 / L40S by the M2/M3
    dev run, job 23955456 (H1_64, sets C and G, store results_dev_timing): (a) f_lin is a
    jax.tree_util.Partial (C: 1313 leaves, 4.16 GB residuals; G: 104 leaves, 0.11 GB); (b) apply(v) equals
    jax.jvp bitwise (rel-l2 0.0) for v = f(u) and a random unit v, both sets; (c) _APPLY cache size 0 -> 1
    at the warm-up and stays 1 over 20 timed calls (one executable per linearization); apply time = 1.47x
    (C: 21.4 vs 14.5 ms) and 1.8x (G: 0.66 vs 0.37 ms) the fresh jax.jvp time at 64^3."""
    fj = jax.jit(f)
    y, f_lin = jax.linearize(fj, u)
    return y, (lambda v: _APPLY(f_lin, v)), f_lin


def jvp_op(f, u):
    """apply(v) = jax.jvp(f, (u,), (v,))[1], jitted (the fresh-JVP route; M2 (i) and the OOM fallback)."""
    jv = jax.jit(lambda uu, v: jax.jvp(f, (uu,), (v,))[1])
    return lambda v: jv(u, v)
