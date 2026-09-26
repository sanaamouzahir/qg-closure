"""Unit tests for e2_krylov (sub-agent 3).  Run in a Slurm job (CPU is fine):  sbatch run_py_cpu.slurm test_e2_krylov.py
References are independent numpy/scipy computations (L008): numpy.linalg.solve / eigvals, a separate
classical-Gram-Schmidt-with-reorthogonalisation Arnoldi written here, scipy.sparse.linalg.gmres, and
jax.scipy.sparse.linalg.gmres (signature pinned with inspect, L012).
"""
import inspect
import os
import sys

if "--gpu" not in sys.argv:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

import e2_krylov as K  # noqa: E402

SHAPE = (5, 4, 4, 4)
N = int(np.prod(SHAPE))
FAILS = []


def check(name, cond, detail=""):
    print("%-4s %-60s %s" % ("PASS" if cond else "FAIL", name, detail), flush=True)
    if not cond:
        FAILS.append(name)


def mat_apply(A):
    Aj = jnp.asarray(A)
    f = jax.jit(lambda v: (Aj @ v.reshape(-1)).reshape(v.shape))
    return f


rng = np.random.default_rng(0)
# 1. nonsymmetric, well-conditioned: I + 0.3 * G/sqrt(N) (spectrum in a disc radius ~0.3 around 1)
A1 = np.eye(N) + 0.3 * rng.standard_normal((N, N)) / np.sqrt(N)
b1 = rng.standard_normal(SHAPE)
x_ref = np.linalg.solve(A1, b1.reshape(-1)).reshape(SHAPE)
for m in (10, 30, 400):
    x, r = K.gmres(mat_apply(A1), jnp.asarray(b1), restart=m, tol=1e-12, maxiter=3000)
    err = np.linalg.norm(np.asarray(x) - x_ref) / np.linalg.norm(x_ref)
    tr = np.linalg.norm(b1.reshape(-1) - A1 @ np.asarray(x).reshape(-1)) / np.linalg.norm(b1)
    mono, worst = K.history_monotone_within_cycles(r)
    check("gmres A1 restart %d converged" % m, r["status"] == "ok", "its=%d cycles=%d" % (r["its"], r["cycles"]))
    check("gmres A1 restart %d rel err vs numpy solve < 1e-10" % m, err < 1e-10, "%.3e" % err)
    check("gmres A1 restart %d true residual (numpy) <= 1e-12" % m, tr <= 1e-12, "%.3e rec %.3e" %
          (tr, r["true_final_residual"]))
    check("gmres A1 restart %d recorded true residual == numpy's (rel 1e-3)" % m,
          abs(tr - r["true_final_residual"]) <= 1e-3 * tr + 1e-16, "")
    check("gmres A1 restart %d history monotone within cycles" % m, mono, "worst %.2e" % worst)
    check("gmres A1 restart %d applications = its + cycles" % m,
          r["n_operator_applications"] == r["its"] + r["cycles"], "%d vs %d+%d" %
          (r["n_operator_applications"], r["its"], r["cycles"]))
    thr = [r["its_1e-6"], r["its_1e-8"], r["its_1e-10"], r["its_1e-12"]]
    check("gmres A1 restart %d threshold its non-decreasing" % m,
          all(t is not None for t in thr) and thr == sorted(thr), str(thr))
    check("gmres A1 restart %d history length == its" % m, len(r["history"]) == r["its"], "")

# 2. Givens estimate vs explicit least-squares residual for one cycle (restart >= its, no restart)
x, r = K.gmres(mat_apply(A1), jnp.asarray(b1), restart=N, tol=1e-12)
est_last = r["history"][-1]
check("full GMRES: estimate at end vs true residual (both <=1e-12, ratio in [0.01,100])",
      r["true_final_residual"] <= 1e-12 and 0.01 <= (r["true_final_residual"] + 1e-300) / (est_last + 1e-300) <= 100,
      "est %.3e true %.3e" % (est_last, r["true_final_residual"]))

# 3. restarted GMRES reproduces scipy's GMRES(m) iterate count ballpark and solution
try:
    import scipy
    import scipy.sparse.linalg as spla
    sig = inspect.signature(spla.gmres).parameters
    kw = {"rtol": 1e-12} if "rtol" in sig else {"tol": 1e-12}
    xs, info = spla.gmres(A1, b1.reshape(-1), restart=10, maxiter=300, atol=0.0, **kw)
    x, r = K.gmres(mat_apply(A1), jnp.asarray(b1), restart=10, tol=1e-12)
    d = np.linalg.norm(np.asarray(x).reshape(-1) - xs) / np.linalg.norm(xs)
    check("scipy %s gmres(10) vs ours: rel diff < 1e-9" % scipy.__version__, d < 1e-9, "%.3e info=%s" % (d, info))
except ImportError as e:
    print("SKIP scipy comparison:", e)

# 4. jax.scipy gmres (the M5val comparator) on the same system
jg = jax.scipy.sparse.linalg.gmres
sig = inspect.signature(jg).parameters
print("jax", jax.__version__, "jax.scipy.sparse.linalg.gmres signature:", inspect.signature(jg))
kw = {"rtol": 1e-12} if "rtol" in sig else {"tol": 1e-12}
if "atol" in sig:
    kw["atol"] = 0.0
xj, _ = jg(mat_apply(A1), jnp.asarray(b1), restart=30, maxiter=100, solve_method="incremental", **kw)
x, r = K.gmres(mat_apply(A1), jnp.asarray(b1), restart=30, tol=1e-12)
d = float(jnp.linalg.norm(xj - x) / jnp.linalg.norm(xj))
trj = np.linalg.norm(b1.reshape(-1) - A1 @ np.asarray(xj).reshape(-1)) / np.linalg.norm(b1)
check("jax.scipy gmres(30, incremental) vs ours: rel diff < 1e-9", d < 1e-9, "%.3e  jax true res %.3e ours %.3e"
      % (d, trj, r["true_final_residual"]))

# 5. not_converged (maxiter), wall_limit, nonfinite, residual_reached reported
A5 = np.diag(np.linspace(1.0, 1e4, N))
x, r = K.gmres(mat_apply(A5), jnp.asarray(b1), restart=5, tol=1e-12, maxiter=40)
check("maxiter -> not_converged, its == 40", r["status"] == "not_converged" and r["its"] == 40,
      "%s its=%d reached %.3e" % (r["status"], r["its"], r["residual_reached"]))
x, r = K.gmres(mat_apply(A5), jnp.asarray(b1), restart=5, tol=1e-12, maxiter=3000, wall_limit_s=0.0)
check("wall_limit 0 -> wall_limit", r["status"] == "wall_limit", "%s its=%d" % (r["status"], r["its"]))
bad = jax.jit(lambda v: v * jnp.where(jnp.arange(v.size).reshape(v.shape) == 7, jnp.nan, 1.0))
x, r = K.gmres(bad, jnp.asarray(b1), restart=5, tol=1e-12, warmup=False)
check("NaN operator -> nonfinite", r["status"] == "nonfinite", r["status"])
x, r = K.gmres(mat_apply(A5), jnp.asarray(b1), restart=10, tol=0.0, maxiter=60)
check("tol 0 -> runs exactly maxiter full cycles", r["its"] == 60 and r["cycles"] == 6, "its %d cycles %d" %
      (r["its"], r["cycles"]))

# 6. Arnoldi vs an independent CGS2 Arnoldi; A V_k = V_{k+1} H; prefix property; k = N Ritz = eigenvalues
v0 = rng.standard_normal(SHAPE)
k = 60
H, info = K.arnoldi(mat_apply(A1), jnp.asarray(v0), k)
Vr = np.zeros((N, k + 1))
Hr = np.zeros((k + 1, k))
Vr[:, 0] = v0.reshape(-1) / np.linalg.norm(v0)
for j in range(k):
    w = A1 @ Vr[:, j]
    for _ in range(2):
        c = Vr[:, :j + 1].T @ w
        w = w - Vr[:, :j + 1] @ c
        Hr[:j + 1, j] += c
    Hr[j + 1, j] = np.linalg.norm(w)
    Vr[:, j + 1] = w / Hr[j + 1, j]
# with reorth=True (default) H agrees with an independent CGS2 Arnoldi to round-off in every column (job
# 23956576: max 5e-16 over 60 columns); plain MGS (reorth=False) diverged x3.4 per column from 2e-16 because
# it loses orthogonality (orth_loss 0.68 at 60 steps, printed below)
cd = np.abs(H - Hr).max(axis=0)
print("per-column max |H - H_CGS2|:", np.array2string(cd, precision=2))
check("arnoldi(60, reorth) H vs independent CGS2 Arnoldi, all columns < 1e-12",
      cd.max() < 1e-12 and info["steps"] == k, "%.3e" % cd.max())
# backward check on all 60 columns: Arnoldi relation A V_k = V_{k+1} H_k and orthonormality of V_{k+1}
_, _, Vb = K.arnoldi(mat_apply(A1), jnp.asarray(v0), k, return_basis=True)
Vb = np.asarray(Vb).reshape(k + 1, -1).T
rel_ar = np.linalg.norm(A1 @ Vb[:, :k] - Vb @ H) / np.linalg.norm(H)
orth = np.abs(Vb.T @ Vb - np.eye(k + 1)).max()
check("arnoldi(60) relation ||A V_k - V_k+1 H||/||H|| < 1e-13", rel_ar < 1e-13, "%.3e" % rel_ar)
check("arnoldi(60) orthonormality max|V^T V - I| < 1e-12", orth < 1e-12, "%.3e" % orth)
check("arnoldi(60) info orth_loss == test's (both < 1e-12)", info["orth_loss"] < 1e-12, "%.3e" % info["orth_loss"])
Hp, ip, Vp = K.arnoldi(mat_apply(A1), jnp.asarray(v0), k, reorth=False, return_basis=True)
print("INFO plain-MGS Arnoldi(60) orth_loss %.3e (reorth=False; documents why reorth=True is the default)"
      % ip["orth_loss"])
H40, _ = K.arnoldi(mat_apply(A1), jnp.asarray(v0), 40)
check("arnoldi prefix: H40 == H60[:41,:40] (<1e-13)", np.abs(H40 - H[:41, :40]).max() < 1e-13,
      "%.3e" % np.abs(H40 - H[:41, :40]).max())
n2 = 50
A6 = rng.standard_normal((n2, n2))
Hf, inf6 = K.arnoldi(jax.jit(lambda v: jnp.asarray(A6) @ v), jnp.asarray(rng.standard_normal(n2)), n2)
ev_true = np.sort_complex(np.linalg.eigvals(A6))
ev_r = np.sort_complex(K.ritz(Hf, inf6["steps"]))
dev = np.abs(ev_true - ev_r).max() / np.abs(ev_true).max()
check("arnoldi k=n: Ritz == eigenvalues (<1e-8)", dev < 1e-8, "%.3e steps %d" % (dev, inf6["steps"]))
# extreme Ritz values of a normal matrix with a well-separated extreme eigenvalue converge
d7 = np.concatenate([np.linspace(-1.0, 0.0, N - 1), [-5.0]])
Q, _ = np.linalg.qr(rng.standard_normal((N, N)))
A7 = Q @ np.diag(d7) @ Q.T
H7, _ = K.arnoldi(mat_apply(A7), jnp.asarray(v0), 40)
t7 = K.top_by_abs(K.ritz(H7, 40), 1)[0]
check("arnoldi(40) extreme Ritz of separated eigenvalue -5 (<1e-8)", abs(t7 + 5) < 1e-8, "%r" % t7)

# 7. power iteration: symmetric (dominant -5) and complex dominant pair (2x2 Ritz)
p = K.power_iteration(mat_apply(A7), jnp.asarray(v0), rtol=1e-3, maxit=300)
check("power: symmetric dominant -5 (rel 1e-3)", p["status"] == "ok" and abs(p["lambda_re"] + 5) < 5e-3
      and abs(p["lambda_im"]) < 1e-8, "re %.6f im %.2e its %d" % (p["lambda_re"], p["lambda_im"], p["its"]))
# block-diagonal: a 2x2 rotation-scaling block (eigs 3 +- 4i, |.| = 5) + diag in [-1, 1]
A8 = np.zeros((N, N))
A8[0:2, 0:2] = [[3.0, 4.0], [-4.0, 3.0]]
A8[2:, 2:] = np.diag(np.linspace(-1, 1, N - 2))
A8 = Q @ A8 @ Q.T
p = K.power_iteration(mat_apply(A8), jnp.asarray(v0), rtol=1e-3, maxit=300)
# for a normal complex pair the Rayleigh quotient is ~Re(lambda) = 3 (constant), so the rtol-1e-3 stop fires
# once the other components have decayed; the 2x2 Ritz value then carries |.| and Im to ~(1/5)^its
check("power: complex pair 3+-4i via 2x2 Ritz (|.| and Im rel 1e-3)",
      abs(p["lambda_abs"] - 5) < 5e-3 and abs(abs(p["lambda_im"]) - 4) < 4e-3 and abs(p["rq"] - 3) < 3e-3,
      "status %s re %.6f im %.6f its %d" % (p["status"], p["lambda_re"], p["lambda_im"], p["its"]))

print("== %d FAIL(S): %s" % (len(FAILS), FAILS) if FAILS else "== ALL PASS")
sys.exit(1 if FAILS else 0)
