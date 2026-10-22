"""e31ctx.py -- the E31 case-context builder of the S5 driver, WITHOUT the import-order assert of a test module.

Fixes the 22 Oct ORCD failure (probe job 26615811: every case failed in ~2 s; pricing job 26612367 stages 3-4): the
driver built its contexts by importing integrators/tests/gpu/identity_3d.py, whose module-level
`assert "jax" not in sys.modules` (a TEST precondition) fires when an entry point has already imported jax.  The two
functions the driver needs are carried here statement for statement (identity_3d.check_ref_files / context, sha256
values identical; identity_3d.py itself is unchanged and keeps its own assert for the identity job).

Determinism: the XLA flag --xla_gpu_deterministic_ops=true must be in XLA_FLAGS before jax initialises its backend.
It is set here when jax is not yet imported, and every S5 job script exports it before python starts (the real
guarantee); deterministic_flag_ok() reports whether the running process has it.  Pure python at import.
"""
import hashlib
import os
import sys

DETFLAG = "--xla_gpu_deterministic_ops=true"
if "jax" not in sys.modules and DETFLAG not in os.environ.get("XLA_FLAGS", "").split():
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + DETFLAG).strip()

CODE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(CODE)))          # experiments/S5_3d/code -> the SI root
EXP = os.environ.get("S5_EXPERIMENTS") or os.path.join(ROOT, "experiments")   # override: laptop tests (read-only tree)
E31C = os.path.join(EXP, "E31_lock_scheme", "code")
X4C = os.path.join(EXP, "X4_hem_novelty", "scheme", "code")

REF_SHA = {   # = integrators/tests/gpu/identity_3d.REF_SHA (the production reference files, sha256 asserted before use)
    os.path.join(E31C, "e31_run_x4r2.py"): "4387a0d51d0d136604bfa5e82c403d7c6425d7bedb8f4ba589faaa8b429f139f",
    os.path.join(E31C, "e31_run_x4r2_v3.py"): "4c8f919dc7fda4b2e2239a66b30f5a97bc068fd25a1b24c316128c75549cc168",
    os.path.join(X4C, "x4_re31_v2.py"): "668a59603e2a3ac09bd67ed61e50ab56cf8cb109a02fe17500886b9cb943d8b7",
    os.path.join(X4C, "x4_rhem2_v2.py"): "11526ba59b8a0c1d5004ace8a6a53a6f738287331d39c58555ca701b214eee42",
    os.path.join(X4C, "x4_re31_v3.py"): "ecd0eb36170e193214e0a5e36c888f85b39ddd208b9b41b3c5b2201a20207400",
    os.path.join(X4C, "x4_rhem2_v3.py"): "f206955a4cf01cc6b640274637840f0e76a9537ed16f4cf38bcd369e216e0ceb",
    os.path.join(EXP, "X3_numerics_lane", "code", "item1_heatpc", "x3_heatpc.py"):
        "3151edd6f28a0f2089dc71e6e0de1c55f87f0435c17d8a2d6275a65d6dafd15f",
}


def deterministic_flag_ok():
    return DETFLAG in os.environ.get("XLA_FLAGS", "").split()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_ref_files():
    for p, want in REF_SHA.items():
        got = sha_file(p)
        assert got == want, ("reference file changed: STOP", p, got, want)


def context(runner, case):
    """The production prelude of run_entry (x4_re31_v*.run_entry): recon UPWIND5, setup_process, make_ctx31, RK3
    forbidden.  runner: 'e31_run_x4r2' or 'e31_run_x4r2_v3' (read-only import).  = identity_3d.context."""
    if os.environ.get("S5_TEST_STOP_AT_CONTEXT") == "1":       # TEST ONLY (code/test_entrypoints.py): the entry point
        print("REACHED_CONTEXT %s jax_imported=%s" % (case, "jax" in sys.modules), flush=True)   # got here through its
        raise SystemExit(77)                                   # real import order; stop before needing the GPU / pool
    if E31C not in sys.path:
        sys.path.insert(0, E31C)
    import importlib
    R31 = importlib.import_module(runner)
    R31.REFMODE["legacy"] = False
    R31.RUN["recon"] = "UPWIND5"
    d0 = R31.setup_process(case)
    assert d0 is not None, "no GPU visible to JAX"
    cx = R31.make_ctx31(case)
    R31.forbid_rk3(cx)
    return R31, cx


RUNNER = "e31_run_x4r2_v3"


def preload_runner():
    """import the E31 production runner while jax is NOT yet imported (its module-level assert requires that; ORCD job
    26623829 stage 4 died on it when an entry point had imported jax before building the context).  Called at import of
    this module, which s5_run.py imports first thing.  Returns the module, or None when the E31 code is absent (16^3
    wiring trees) or jax is already imported (then context() reports it)."""
    if RUNNER in sys.modules:
        return sys.modules[RUNNER]
    if "jax" in sys.modules or not os.path.isdir(E31C):
        return None
    if E31C not in sys.path:
        sys.path.insert(0, E31C)
    import importlib
    return importlib.import_module(RUNNER)


preload_runner()
