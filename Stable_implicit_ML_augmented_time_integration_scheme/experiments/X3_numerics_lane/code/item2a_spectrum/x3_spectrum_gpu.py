"""X3 item 2(a), GPU path: spectrum of dt L on the heater cases from the PRODUCTION operator, L v = jax.jvp of the E2 heat
residual (set G) at the case's start state u_0 (e6_core.Ops._jG, the function the scheme's L calls), matrix-free ARPACK
on the energy row (spec(L) = spec(L_EE) U {0}).  ORCD only (GPU); imports the E31 runner as a library to build the
exact context the runner builds (setup_process + make_ctx31, linear upwind-5 recon: the heat operator does not depend on
the reconstruction).
Self-check FIRST (spec 0.7): the numpy twin x3_spectrum.Heat (independent rewrite, validated on the laptop) against the
JAX jvp on the SAME state: energy row rel diff <= SELF_TOL on 3 random energy-only directions, and the rho / m rows of
L v exactly 0.  If it fails the script writes the numbers and exits 5 (the job stops).
Usage (from this folder, GPU job):  python x3_spectrum_gpu.py CASE [CASE ...]  -> ../../results/item2a/spectrum_gpu_<case>.json
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
X3 = os.path.dirname(os.path.dirname(HERE))
EXP = os.path.dirname(X3)
E31C = os.path.join(EXP, "E31_lock_scheme", "code")
OUT = os.path.join(X3, "results", "item2a")
sys.path.insert(0, E31C)
import e31_run as R31  # noqa: E402  (sets the deterministic XLA flag before jax)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from scipy.sparse.linalg import LinearOperator, eigs  # noqa: E402
import x3_spectrum as XS  # noqa: E402

SELF_TOL = 1e-12
GPU_MAXIT = {"LR": 300}     # LR restart cap on the GPU job (rightmost eigenvalues cluster at 0: report the converged
                            # subset; the laptop dense coarse spectra cover that region)
CASES = ("H1_128", "Q1a_128", "HOT_64")


def run_case(case):
    d0 = R31.setup_process(case)
    assert d0 is not None, "no GPU"
    R31.RUN["recon"] = "UPWIND5"
    cx = R31.make_ctx31(case)
    u0 = cx.S.u
    jnp = R31.Z.jnp
    jG = cx.ops._jG
    sc = cx.ops.sc
    assert sc is not None, ("scalar heat operator unavailable", cx.ops.scalar_error)
    src = sc.kappa_src.replace(" ", "")
    assert src.startswith("lambdaT:") and src.endswith("*T**3"), sc.kappa_src
    k0 = float(src.split(":")[1].split("*")[0])
    XS.CLAMP = float(sc.clamp)
    U = np.asarray(u0)
    Hm = XS.Heat(U, float(sc.g), float(sc.R), k0, [float(v) for v in sc.dx])
    sh = Hm.T.shape
    rep = {"case": case, "h_rk3": float(cx.S.h_rk3), "t0": float(cx.S.t), "kappa0": k0, "dx": [float(v) for v in sc.dx],
           "clamp": XS.CLAMP, "T_min": float(Hm.T.min()), "T_max": float(Hm.T.max()), "device": d0.device_kind}

    def LE(w):
        v = jnp.zeros_like(u0).at[4].set(jnp.asarray(w.reshape(sh)))
        out = np.asarray(jG(u0, v))
        return out
    rng = np.random.default_rng(1)
    worst, worst_rows = 0.0, 0.0
    for _ in range(3):
        w = rng.standard_normal(sh)
        o = LE(w)
        tw = Hm.LEE(w)
        worst = max(worst, float(np.linalg.norm(o[4] - tw) / np.linalg.norm(tw)))
        worst_rows = max(worst_rows, float(np.max(np.abs(o[:4]))))
    rep["selfcheck"] = {"energy_row_rel": worst, "other_rows_max_abs": worst_rows, "tol": SELF_TOL,
                        "pass": bool(worst <= SELF_TOL and worst_rows == 0.0)}
    print("[%s] self-check JAX jvp vs numpy twin: energy row rel %.2e, rho/m rows max %.1e -> %s" % (
        case, worst, worst_rows, rep["selfcheck"]["pass"]), flush=True)
    if not rep["selfcheck"]["pass"]:
        return rep, 5
    n = Hm.T.size
    A = LinearOperator((n, n), matvec=lambda x: LE(x)[4].ravel(), dtype=np.float64)
    ritz = {}
    for which in ("LM", "LI", "LR"):
        k, ncv = XS.ARPACK_PAR[which]
        t1 = time.time()
        conv = True
        try:
            w = eigs(A, k=k, which=which, ncv=ncv, tol=XS.ARPACK_TOL, maxiter=GPU_MAXIT.get(which, XS.ARPACK_MAXIT[which]),
                     return_eigenvectors=False)
        except XS.ArpackNoConvergence as ex:
            w, conv = ex.eigenvalues, False
        ritz[which] = {"values": [[float(z.real), float(z.imag)] for z in w], "seconds": time.time() - t1,
                       "all_converged": conv, "n_converged": int(len(w))}
        print("[%s] ARPACK %s %.0f s: %s" % (case, which, time.time() - t1,
                                             ["%.4e%+.4ei" % (z.real, z.imag) for z in w[:6]]), flush=True)
    rep["ritz"] = ritz
    rep["wedge_certificate"] = XS.wedge_certificate(ritz)
    allv = np.array([complex(*v) for r in ritz.values() for v in r["values"]])
    ang, where, maxre, maxabs = Hm.local_symbol(np.linspace(2 * np.pi / sh[0], np.pi, 64))
    rep["symbol_bound"] = {"max_angle_deg": ang, "where": where, "max_re_lambda": maxre, "max_abs_lambda": maxabs}
    sets = {k: XS.load_set(p) for k, p in XS.SETS.items() if os.path.exists(p)}
    ladder = R31.CASES31[case]["ladder"]
    rep["per_M"] = {str(M): XS.image_report(allv, M * rep["h_rk3"], sets) for M in ladder}
    return rep, 0


def main():
    os.makedirs(OUT, exist_ok=True)
    cases = sys.argv[1:] or list(CASES)
    rc = 0
    for case in cases:
        rep, code = run_case(case)
        with open(os.path.join(OUT, "spectrum_gpu_%s.json" % case), "w") as fh:
            json.dump(rep, fh, indent=1, default=str)
        if code:
            print("== self-check FAILED on %s: stop" % case, flush=True)
            return code
    return rc


if __name__ == "__main__":
    sys.exit(main())
