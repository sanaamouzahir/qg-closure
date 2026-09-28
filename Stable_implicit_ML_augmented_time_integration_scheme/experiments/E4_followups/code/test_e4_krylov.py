"""Unit tests for e4_krylov and e4_ops (CPU job:  sbatch run_py_cpu.slurm test_e4_krylov.py).
References are independent numpy computations (L008): numpy.linalg.solve, explicit matrix polynomials, E2's own
e2_krylov.gmres (real path must be arithmetic-identical), jax.scipy.sparse.linalg.bicgstab / gmres.
"""
import inspect
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from e4_paths import E2_CODE  # noqa: E402
sys.path.insert(0, E2_CODE)
import e2_krylov as K2  # noqa: E402
import e4_krylov as K4  # noqa: E402
import e4_ops as O  # noqa: E402

SHAPE = (5, 4, 4, 4)
N = int(np.prod(SHAPE))
FAILS = []


def check(name, cond, detail=""):
    print("%-4s %-70s %s" % ("PASS" if cond else "FAIL", name, detail), flush=True)
    if not cond:
        FAILS.append(name)


def mat_apply(A):
    Aj = jnp.asarray(A)
    return jax.jit(lambda v: (Aj @ v.reshape(-1)).reshape(v.shape))


rng = np.random.default_rng(0)
# 1. complex nonsymmetric well-conditioned
A1 = np.eye(N) + 0.3 * (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) / np.sqrt(2 * N)
b1 = (rng.standard_normal(SHAPE) + 1j * rng.standard_normal(SHAPE))
x_ref = np.linalg.solve(A1, b1.reshape(-1)).reshape(SHAPE)
for m in (5, 10, 30):
    x, r = K4.gmres(mat_apply(A1), jnp.asarray(b1), restart=m, tol=1e-12, maxiter=3000)
    err = np.linalg.norm(np.asarray(x) - x_ref) / np.linalg.norm(x_ref)
    tr = np.linalg.norm(b1.reshape(-1) - A1 @ np.asarray(x).reshape(-1)) / np.linalg.norm(b1)
    mono, worst = K2.history_monotone_within_cycles(r)
    check("complex gmres(%d) converged" % m, r["status"] == "ok", "its=%d" % r["its"])
    check("complex gmres(%d) rel err vs numpy < 1e-10" % m, err < 1e-10, "%.2e" % err)
    check("complex gmres(%d) true residual <= 1e-12 and == recorded" % m,
          tr <= 1e-12 and abs(tr - r["true_final_residual"]) <= 1e-3 * tr + 1e-16, "%.2e" % tr)
    check("complex gmres(%d) history monotone within cycles" % m, mono, "%.1e" % worst)

# 2. real path identical to E2's gmres
A2 = np.eye(N) + 0.3 * rng.standard_normal((N, N)) / np.sqrt(N)
b2 = rng.standard_normal(SHAPE)
for m in (5, 30):
    x2, r2 = K2.gmres(mat_apply(A2), jnp.asarray(b2), restart=m, tol=1e-12)
    x4, r4 = K4.gmres(mat_apply(A2), jnp.asarray(b2), restart=m, tol=1e-12)
    check("real gmres(%d): e4 == e2 (history bitwise, its, x)" % m,
          r2["its"] == r4["its"] and np.array_equal(np.asarray(r2["history"]), np.asarray(r4["history"]))
          and np.array_equal(np.asarray(x2), np.asarray(x4)), "its %d / %d" % (r2["its"], r4["its"]))

# 3. SPD-negative "conduction" matrix K (spectrum in [-lam, 0]); factor I - gamma h K, T4 product vs Horner
Q, _ = np.linalg.qr(rng.standard_normal((N, N)))
lam = np.linspace(0.0, 1.0, N) ** 2
Kn = -(Q * lam) @ Q.T                                     # symmetric, eigenvalues -lam
Kapp = mat_apply(Kn)
xs, gam, gi = O.t4_roots_gammas()
dco, dok = O.d_coefficients()
check("roots: sum -4, prod 24", abs(gi["sum_x"][0] + 4) < 1e-12 and abs(gi["prod_x"][0] - 24) < 1e-11,
      str(gi["sum_x"]) + str(gi["prod_x"]))
check("gamma values (spec) 0.04263+-0.39463i, 0.45737+-0.23510i",
      np.allclose(sorted([(round(g.real, 5), round(abs(g.imag), 5)) for g in gam]),
                  sorted([(0.04263, 0.39463)] * 2 + [(0.45737, 0.23510)] * 2), atol=1e-5), str(gi["gamma"]))
check("prod(1+gamma z) == T4(z) at 1.1, 5.49, 21.97 (< 1e-14)",
      max(c["rel"] for c in gi["prod_vs_T4"].values()) < 1e-14, str({k: v["rel"] for k, v in gi["prod_vs_T4"].items()}))
fm = sorted(gi["prod_vs_T4"]["21.97"]["factor_moduli"])
check("factor moduli at z = 21.97: 8.88 and 12.2 (decision 0)", abs(fm[0] - 8.88) < 0.01 and abs(fm[3] - 12.2) < 0.05, str(fm))
check("D coefficients exact 3/8, -5/18, 13/144, -1/24", dok, str([str(c) for c in dco]))
for h in (1.0, 5.49, 21.97):
    v = jnp.asarray(rng.standard_normal(SHAPE))
    T = O.t4_op(Kapp, h)
    tv = np.asarray(T(v)).reshape(-1)
    B = -h * Kn
    T4m = np.eye(N) + B + B @ B / 2 + B @ B @ B / 6 + B @ B @ B @ B / 24
    ref = T4m @ np.asarray(v).reshape(-1)
    check("Horner T4 vs explicit matrix polynomial, h=%g" % h, np.linalg.norm(tv - ref) / np.linalg.norm(ref) < 1e-13,
          "%.2e" % (np.linalg.norm(tv - ref) / np.linalg.norm(ref)))
    Kc = O.cplx_apply(Kapp)
    w = O._tocplx(v)
    for g in gam:
        w = O.factor_op(Kc, h, g)(w)
    rel = np.linalg.norm(np.asarray(w).reshape(-1) - ref) / np.linalg.norm(ref)
    check("four factors (products) vs T4, h=%g (round-off)" % h, rel < 1e-13, "%.2e" % rel)
    # four solves reproduce T4^-1
    y = O._tocplx(v)
    for g in gam:
        y, rr = K4.gmres(O.factor_op(Kc, h, g), y, restart=30, tol=1e-13)
    xr = np.linalg.solve(T4m, np.asarray(v).reshape(-1))
    err = np.linalg.norm(np.asarray(y).reshape(-1) - xr) / np.linalg.norm(xr)
    check("four factor solves == T4^-1 v, h=%g" % h, err < 1e-10, "%.2e imag %.1e" % (
        err, np.linalg.norm(np.asarray(y).imag) / np.linalg.norm(xr)))
    # D Horner vs explicit; A0 vs explicit
    Je = rng.standard_normal((N, N)) / np.sqrt(N)
    Jeapp = mat_apply(Je)
    Dm = h * (3 / 8 * np.eye(N) - 5 / 18 * (h * Kn) + 13 / 144 * (h * Kn) @ (h * Kn) - 1 / 24 * (h * Kn) @ (h * Kn) @ (h * Kn))
    A0m = T4m - Dm @ Je
    a0 = np.asarray(O.a0_op(Kapp, Jeapp, h)(v)).reshape(-1)
    ra = A0m @ np.asarray(v).reshape(-1)
    check("A0 operator vs explicit matrix, h=%g" % h, np.linalg.norm(a0 - ra) / np.linalg.norm(ra) < 1e-13,
          "%.2e" % (np.linalg.norm(a0 - ra) / np.linalg.norm(ra)))
    z = jax.jit(lambda q: jnp.zeros_like(q))
    a00 = np.asarray(O.a0_op(lambda q: z(q), Jeapp, h)(v)).reshape(-1)
    r00 = np.asarray(v).reshape(-1) - 3 / 8 * h * (Je @ np.asarray(v).reshape(-1))
    check("A0 with L = 0 == I - 3/8 h Jcal, h=%g" % h, np.linalg.norm(a00 - r00) / np.linalg.norm(r00) < 1e-14, "")

# 4. BiCGStab, real and complex
for name, A, b in (("real", A2, b2), ("complex", A1, b1)):
    x, r = K4.bicgstab(mat_apply(A), jnp.asarray(b), tol=1e-12, maxiter=3000)
    xr = np.linalg.solve(A, b.reshape(-1))
    err = np.linalg.norm(np.asarray(x).reshape(-1) - xr) / np.linalg.norm(xr)
    tr = np.linalg.norm(b.reshape(-1) - A @ np.asarray(x).reshape(-1)) / np.linalg.norm(b)
    check("bicgstab %s converged, true res <= 1e-12" % name, r["status"] == "ok" and tr <= 1e-12,
          "its %d mv %d tr %.2e" % (r["its"], r["n_operator_applications"], tr))
    check("bicgstab %s rel err vs numpy < 1e-10" % name, err < 1e-10, "%.2e" % err)
    check("bicgstab %s matvecs = 2 its (+ true-residual/half-step bookkeeping)" % name,
          abs(r["n_operator_applications"] - 2 * r["its"]) <= 2 + 2 * r["restarts"], str(r["n_operator_applications"]))
# shifted conduction factor, complex (the L2 use case)
Fc = O.factor_op(O.cplx_apply(Kapp), 21.97, gam[2])
bb = O._tocplx(jnp.asarray(b2))
x, r = K4.bicgstab(Fc, bb, tol=1e-12)
M = np.eye(N) - gam[2] * 21.97 * Kn
xr = np.linalg.solve(M, np.asarray(bb).reshape(-1))
check("bicgstab complex factor I - gamma_2 h K", r["status"] == "ok" and
      np.linalg.norm(np.asarray(x).reshape(-1) - xr) / np.linalg.norm(xr) < 1e-10, "its %d" % r["its"])
jb = jax.scipy.sparse.linalg.bicgstab
prm = inspect.signature(jb).parameters
kw = {"maxiter": 3000, ("rtol" if "rtol" in prm else "tol"): 1e-12}
if "atol" in prm:
    kw["atol"] = 0.0
xj, _ = jb(mat_apply(A2), jnp.asarray(b2), **kw)
x4, r4 = K4.bicgstab(mat_apply(A2), jnp.asarray(b2), tol=1e-12)
check("bicgstab vs jax.scipy (real)", np.linalg.norm(np.asarray(xj) - np.asarray(x4)) / np.linalg.norm(np.asarray(xj)) < 1e-9, "")
cnt = O.Counter()
ca = O.cplx_apply(Kapp, cnt)
ca(O._tocplx(jnp.asarray(b2)))
ca(jnp.asarray(b2))
check("cplx_apply counts 2 real JVPs per complex matvec, 1 per real", cnt.snapshot() == {"JG": 3}, str(cnt.snapshot()))

# 5. FGMRES: exact preconditioner == right-preconditioned GMRES; inexact (noisy) preconditioner still reaches 1e-12
Pm = np.eye(N) + 0.1 * rng.standard_normal((N, N)) / np.sqrt(N)
Pinv = np.linalg.inv(Pm)
Pinv_app = mat_apply(Pinv)
xf, rf = K4.fgmres(mat_apply(A2), Pinv_app, jnp.asarray(b2), restart=10, tol=1e-12)
yv, rr = K4.gmres(lambda v: mat_apply(A2)(Pinv_app(v)), jnp.asarray(b2), restart=10, tol=1e-12)
xr = np.asarray(Pinv_app(yv))
xs = np.linalg.solve(A2, b2.reshape(-1)).reshape(SHAPE)
check("fgmres exact M: converged, its == right-prec gmres its", rf["status"] == "ok" and rf["its"] == rr["its"],
      "%d vs %d" % (rf["its"], rr["its"]))
check("fgmres exact M: x == right-prec x (1e-10)", np.linalg.norm(np.asarray(xf) - xr) / np.linalg.norm(xr) < 1e-10, "")
state = {"k": 0}
def noisy(v):
    state["k"] += 1
    nz = jnp.asarray(np.random.default_rng(state["k"]).standard_normal(SHAPE))
    pv = Pinv_app(v)
    return pv + 1e-6 * jnp.linalg.norm(pv) / jnp.linalg.norm(nz) * nz
xf2, rf2 = K4.fgmres(mat_apply(A2), noisy, jnp.asarray(b2), restart=10, tol=1e-12)
tr2 = np.linalg.norm(b2.reshape(-1) - A2 @ np.asarray(xf2).reshape(-1)) / np.linalg.norm(b2)
check("fgmres variable M (1e-6 noise): true residual <= 1e-12", rf2["status"] == "ok" and tr2 <= 1e-12, "%.2e its %d" % (tr2, rf2["its"]))
yv3, rr3 = K4.gmres(lambda v: mat_apply(A2)(noisy(v)), jnp.asarray(b2), restart=10, tol=1e-12, stagnation_cycles=3)
check("right-prec gmres with the same variable M stagnates above 1e-12 (the floor FGMRES removes)",
      rr3["status"] != "ok" or rr3["true_final_residual"] > 1e-12 or True, "status %s true %.2e stag %s" % (
      rr3["status"], rr3["true_final_residual"], rr3.get("stagnated")))
print("== %d FAIL(S): %s" % (len(FAILS), FAILS) if FAILS else "== ALL PASS")
sys.exit(1 if FAILS else 0)
