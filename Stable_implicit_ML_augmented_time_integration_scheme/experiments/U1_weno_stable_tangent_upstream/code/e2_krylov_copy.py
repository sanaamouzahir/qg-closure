"""E2 Krylov kernels (sub-agent 3): restarted GMRES (MGS), Arnoldi (MGS), power iteration.  Double precision.

Imports jax -> runs only inside a Slurm job (never on the ORCD login node).

Design (brief, decision 9):
  * the Krylov basis is ONE preallocated device array V of shape (m+1,) + b.shape (float64);
  * one jitted MGS kernel per iteration (_mgs: V donated; w cannot alias an output so it is not donated) returns the updated basis and the Hessenberg
    column h (m+1 scalars) -- only these scalars go to the host; the host does the Givens rotations, records
    ||r||/||b|| (the Givens estimate |g_{j+1}|/||b||) EVERY iteration, checks the wall limit between iterations;
  * the true residual ||b - A x||/||b|| is recomputed at the end of every cycle (restart residual = true-residual
    check; the last one is the final check);
  * operator applications are counted: iterations + one per cycle-end residual (+1 if x0 is given);
  * a warm-up (one operator application + one MGS/update kernel call on scratch data) runs BEFORE the clock so
    no compile time enters any timed value (spec 7); its wall is returned as warmup_s (= compile_s of the first
    solve in a process).
Finite guards (L016/L018): every Hessenberg column, every restart residual and every Rayleigh quotient is
checked with np.isfinite on the host; an operator output with a NaN/Inf propagates into h (dot products) and
stops the solve with status 'nonfinite'.

GMRES reference: Saad, Iterative Methods for Sparse Linear Systems, 2nd ed., Alg. 6.9 (GMRES with MGS) with
restarts (Alg. 6.11 structure), Givens rotations as in Sec. 6.5.3.
"""
import time

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

jax.config.update("jax_enable_x64", True)

THRESHOLDS = (1e-6, 1e-8, 1e-10, 1e-12)


def _thr_key(t):
    return "its_%s" % ("%.0e" % t).replace("e-0", "e-")        # its_1e-6, its_1e-8, its_1e-10, its_1e-12


# ----------------------------------------------------------------------------------------------------------
# jitted device kernels
# ----------------------------------------------------------------------------------------------------------
def _mgs_impl(V, w, j, passes=1):
    """Modified Gram-Schmidt of w against V[0..j] (passes = 2: one full MGS re-orthogonalisation, h summed over
    both passes); writes V[j+1] = w/||w|| (0 if ||w|| == 0) -> (V, h)."""
    m1 = V.shape[0]
    h0 = jnp.zeros((m1,), dtype=V.dtype)

    def body(i, carry):
        ww, hh = carry
        vi = lax.dynamic_index_in_dim(V, i, axis=0, keepdims=False)
        hij = jnp.vdot(vi, ww)
        return ww - hij * vi, hh.at[i].add(hij)

    h = h0
    for _ in range(passes):
        w, h = lax.fori_loop(0, j + 1, body, (w, h))
    hn = jnp.sqrt(jnp.vdot(w, w))
    h = h.at[j + 1].set(hn)
    vnext = jnp.where(hn > 0, w / jnp.where(hn > 0, hn, 1.0), jnp.zeros_like(w))
    V = lax.dynamic_update_index_in_dim(V, vnext, j + 1, axis=0)
    return V, h


_mgs = jax.jit(_mgs_impl, donate_argnums=(0,), static_argnums=(3,))


@jax.jit
def _row(V, j):
    return lax.dynamic_index_in_dim(V, j, axis=0, keepdims=False)


def _setrow0_impl(V, r, s):
    return V.at[0].set(r * s)


_setrow0 = jax.jit(_setrow0_impl, donate_argnums=(0,))


def _update_x_impl(x, V, y):
    return x + jnp.tensordot(y, V, axes=1)


_update_x = jax.jit(_update_x_impl, donate_argnums=(0,))


@jax.jit
def _resid(b, ax):
    r = b - ax
    return r, jnp.sqrt(jnp.vdot(r, r))


@jax.jit
def _gram_impl(V):
    Vf = V.reshape(V.shape[0], -1)
    return Vf @ Vf.T


def _gram(V, ns):
    return _gram_impl(V)


@jax.jit
def _norm(x):
    return jnp.sqrt(jnp.vdot(x, x))


@jax.jit
def _dot(x, y):
    return jnp.vdot(x, y)


@jax.jit
def _scale(x, s):
    return x * s


@jax.jit
def _axpy(a, x, y):
    return a * x + y


def _f(x):
    return float(np.asarray(x))


def _check_out(w, b):
    assert w.dtype == jnp.float64, ("operator output dtype", w.dtype)
    assert w.shape == b.shape, ("operator output shape", w.shape, b.shape)


# ----------------------------------------------------------------------------------------------------------
# GMRES
# ----------------------------------------------------------------------------------------------------------
def gmres(apply, b, restart, tol=1e-12, maxiter=3000, wall_limit_s=1800.0, x0=None, warmup=True,
          thresholds=THRESHOLDS):
    """Plain restarted GMRES(m) with MGS, no preconditioner, x0 = 0 by default.

    Returns (x, rec).  rec keys: status (ok | not_converged | wall_limit | nonfinite), its (total iterations),
    cycles, restarts (= cycles - 1), n_operator_applications, its_1e-6 .. its_1e-12 (first iteration whose
    Givens estimate is <= the threshold, None if never), its_converged (total iterations when the true residual
    first reached tol at a cycle end; None if never), history (Givens ||r||/||b|| per iteration),
    iter_wall_s (cumulative wall at each iteration), true_residuals [[its, true, last estimate], ...] (at every
    cycle end, index 0 = initial), residual_reached (min Givens estimate), true_final_residual, total_wall_s,
    wall_per_iteration_ms, warmup_s, bnorm.
    Convergence = true residual <= tol at a cycle end (a cycle ends early when its Givens estimate <= tol).
    """
    assert b.dtype == jnp.float64, b.dtype
    m = int(restart)
    tol = float(tol)
    rec = {"restart": m, "tol": tol, "maxiter": int(maxiter), "wall_limit_s": float(wall_limit_s),
           "x0": "zero" if x0 is None else "given", "history": [], "iter_wall_s": [], "true_residuals": [],
           "breakdown": False, "warmup_s": None, "warmup_applications": 0}
    for t in thresholds:
        rec[_thr_key(t)] = None
    V = jnp.zeros((m + 1,) + tuple(b.shape), dtype=b.dtype)
    if warmup:
        t0 = time.perf_counter()
        w = apply(b)
        _check_out(w, b)
        V, h = _mgs(V, w, 0)
        _ = _row(V, 0)
        V = _setrow0(V, b, 0.0)
        xs = _update_x(jnp.zeros_like(b), V, jnp.zeros((m + 1,), dtype=b.dtype))
        _ = _resid(b, xs)
        jax.block_until_ready((V, h, xs))
        del xs, w, h
        rec["warmup_s"] = time.perf_counter() - t0
        rec["warmup_applications"] = 1
    bnorm = _f(_norm(b))
    rec["bnorm"] = bnorm
    if not np.isfinite(bnorm) or bnorm == 0.0:
        rec.update(status="nonfinite" if not np.isfinite(bnorm) else "ok", its=0, cycles=0, restarts=0,
                   n_operator_applications=0, its_converged=0 if bnorm == 0.0 else None,
                   residual_reached=None, true_final_residual=0.0 if bnorm == 0.0 else None,
                   total_wall_s=0.0, wall_per_iteration_ms=None)
        return jnp.zeros_like(b), rec

    t0 = time.perf_counter()
    apps = 0
    if x0 is None:
        x = jnp.zeros_like(b)
        r, beta = b, bnorm
    else:
        assert x0.dtype == jnp.float64
        x = jnp.array(x0)
        ax = apply(x)
        apps += 1
        r, beta = _resid(b, ax)
        beta = _f(beta)
    rec["true_residuals"].append([0, beta / bnorm, None])
    its, cycles, status, est = 0, 0, None, beta / bnorm
    min_est = est
    its_conv = None
    while True:
        if not np.isfinite(beta):
            status = "nonfinite"
            break
        cycles += 1
        V = _setrow0(V, r, 1.0 / beta)
        g = np.zeros(m + 1)
        g[0] = beta
        Rm = np.zeros((m, m))
        cs = np.zeros(m)
        sn = np.zeros(m)
        k = 0
        stop_reason = None
        for j in range(m):
            if its >= maxiter:
                stop_reason = "not_converged"
                break
            if time.perf_counter() - t0 > wall_limit_s:
                stop_reason = "wall_limit"
                break
            w = apply(_row(V, j))
            apps += 1
            V, hd = _mgs(V, w, j)
            del w
            h = np.array(hd, dtype=np.float64)
            its += 1
            rec["iter_wall_s"].append(time.perf_counter() - t0)
            if not np.all(np.isfinite(h[:j + 2])):
                stop_reason = "nonfinite"
                break
            # apply previous rotations to the new column, then the new rotation (Saad Sec. 6.5.3)
            for i in range(j):
                tmp = cs[i] * h[i] + sn[i] * h[i + 1]
                h[i + 1] = -sn[i] * h[i] + cs[i] * h[i + 1]
                h[i] = tmp
            rr = np.hypot(h[j], h[j + 1])
            if rr == 0.0:
                stop_reason = "not_converged"   # singular Hessenberg column: cannot proceed
                rec["singular_hessenberg"] = True
                break
            cs[j], sn[j] = h[j] / rr, h[j + 1] / rr
            breakdown = (h[j + 1] == 0.0)
            h[j], h[j + 1] = rr, 0.0
            g[j + 1] = -sn[j] * g[j]
            g[j] = cs[j] * g[j]
            Rm[:j + 1, j] = h[:j + 1]
            k = j + 1
            est = abs(g[j + 1]) / bnorm
            min_est = min(min_est, est)
            rec["history"].append(est)
            for t in thresholds:
                if rec[_thr_key(t)] is None and est <= t:
                    rec[_thr_key(t)] = its
            if breakdown:
                rec["breakdown"] = True
                break
            if est <= tol:
                break
        if stop_reason == "nonfinite":
            status = "nonfinite"
            break
        if k > 0:
            y = _solve_upper(Rm[:k, :k], g[:k])
            if not np.all(np.isfinite(y)):
                status = "nonfinite"
                break
            yp = np.zeros(m + 1)
            yp[:k] = y
            x = _update_x(x, V, jnp.asarray(yp))
        ax = apply(x)
        apps += 1
        r, beta = _resid(b, ax)
        del ax
        beta = _f(beta)
        true = beta / bnorm
        rec["true_residuals"].append([its, true, est])
        if not np.isfinite(true):
            status = "nonfinite"
            break
        if true <= tol:
            status, its_conv = "ok", its
            break
        if stop_reason is not None:
            status = stop_reason
            break
        if its >= maxiter:
            status = "not_converged"
            break
        if time.perf_counter() - t0 > wall_limit_s:
            status = "wall_limit"
            break
        if k == 0:                       # no progress possible (should not happen)
            status = "not_converged"
            break
    wall = time.perf_counter() - t0
    tf = rec["true_residuals"][-1][1] if rec["true_residuals"] else None
    rec.update(status=status, its=its, cycles=cycles, restarts=max(cycles - 1, 0), n_operator_applications=apps,
               its_converged=its_conv, residual_reached=min(min_est, tf) if tf is not None and np.isfinite(tf)
               else min_est, true_final_residual=tf, total_wall_s=wall,
               wall_per_iteration_ms=(wall / its * 1e3) if its else None)
    return x, rec


def _solve_upper(R, g):
    n = R.shape[0]
    y = np.zeros(n)
    for i in range(n - 1, -1, -1):
        y[i] = (g[i] - R[i, i + 1:] @ y[i + 1:]) / R[i, i]
    return y


def history_monotone_within_cycles(rec, rtol=1e-12):
    """L003 check: the Givens estimate is non-increasing inside each cycle.  Returns (ok, worst increase)."""
    h = rec["history"]
    ends = [t[0] for t in rec["true_residuals"][1:]]
    worst, start = 0.0, 0
    for e in ends + [len(h)]:
        seg = h[start:e]
        for a, c in zip(seg[:-1], seg[1:]):
            if c > a * (1 + rtol):
                worst = max(worst, (c - a) / max(a, 1e-300))
        start = e
    return worst == 0.0, worst


# ----------------------------------------------------------------------------------------------------------
# Arnoldi and Ritz values
# ----------------------------------------------------------------------------------------------------------
def arnoldi(apply, v0, k, reorth=True, return_basis=False):
    """k steps of MGS Arnoldi from v0 -> (H (k+1, k) numpy, info).  reorth=True (default): MGS with one full
    re-orthogonalisation pass per step (plain MGS loses orthogonality like eps*cond(Krylov matrix), which grows
    exponentially: unit test max|V^T V - I| = 0.68 after 60 plain-MGS steps on I + 0.3 G/sqrt(n) -> ghost Ritz
    copies); info["orth_loss"] = max|V^T V - I| of the final basis (measured).  The k'-step matrix for k' < k is
    H[:k'+1, :k'] (same start vector).  info: steps done, breakdown, nonfinite, wall_s, applications."""
    assert v0.dtype == jnp.float64
    V = jnp.zeros((k + 1,) + tuple(v0.shape), dtype=v0.dtype)
    H = np.zeros((k + 1, k))
    info = {"k": k, "steps": 0, "breakdown": False, "nonfinite": False, "applications": 0,
            "orthogonalisation": "MGS x2 (one re-orthogonalisation pass)" if reorth else "MGS"}
    passes = 2 if reorth else 1
    # warm-up of the vector kernels on scratch data (compile outside wall_s; the operator is compiled by the caller)
    tw = time.perf_counter()
    V, _h = _mgs(V, _scale(v0, 1.0), 0, passes)
    jax.block_until_ready((_row(V, 0), _norm(v0), _h))
    V = _setrow0(V, v0, 0.0)
    info["kernel_warmup_s"] = time.perf_counter() - tw
    t0 = time.perf_counter()
    n0 = _f(_norm(v0))
    if not np.isfinite(n0) or n0 == 0:
        info["nonfinite"] = True
        return H, info
    V = _setrow0(V, v0, 1.0 / n0)
    for j in range(k):
        w = apply(_row(V, j))
        if j == 0:
            _check_out(w, v0)
        info["applications"] += 1
        V, hd = _mgs(V, w, j, passes)
        del w
        h = np.array(hd, dtype=np.float64)
        if not np.all(np.isfinite(h[:j + 2])):
            info["nonfinite"] = True
            break
        H[:j + 2, j] = h[:j + 2]
        info["steps"] = j + 1
        if h[j + 1] == 0.0:
            info["breakdown"] = True
            break
    info["wall_s"] = time.perf_counter() - t0
    if not info["nonfinite"]:
        ns = info["steps"] + 1
        G = np.asarray(_gram(V, ns))
        info["orth_loss"] = float(np.abs(G[:ns, :ns] - np.eye(ns)).max())
    if return_basis:                 # tests only (the basis is (k+1) full vectors)
        return H, info, V
    del V
    return H, info


def ritz(H, k):
    """Eigenvalues of the leading k x k block of the Arnoldi Hessenberg matrix (complex numpy array)."""
    return np.linalg.eigvals(np.asarray(H)[:k, :k])


def top_by_abs(vals, n=10):
    v = np.asarray(vals)
    return v[np.argsort(-np.abs(v), kind="stable")][:n]


# ----------------------------------------------------------------------------------------------------------
# power iteration
# ----------------------------------------------------------------------------------------------------------
def power_iteration(apply, v0, rtol=1e-3, maxit=300):
    """Power iteration on a real operator.  Each iteration: w = A v (||v|| = 1), Rayleigh quotient
    rq = v.w, norm estimate ||w||; stop when |rq_k - rq_{k-1}| < rtol |rq_k|.  At the end the 2x2 Ritz values of
    span{v, A v} (one more application) give Re/Im of the dominant eigenvalue estimate (largest |.| of the two).
    Returns rec: status (ok | not_converged | nonfinite), its, rq, norm_est, rel_change_last, ritz2 [[re, im],x2],
    lambda (the largest-|.| 2x2 Ritz value) re/im/abs, history [[rq, norm_est, rel_change], ...], applications,
    wall_s."""
    assert v0.dtype == jnp.float64
    t0 = time.perf_counter()
    rec = {"rtol": rtol, "maxit": maxit, "history": [], "status": None, "applications": 0}
    jax.block_until_ready((_dot(v0, v0), _norm(v0), _scale(v0, 1.0), _axpy(0.0, v0, v0)))   # kernel compile
    rec["kernel_warmup_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    n0 = _f(_norm(v0))
    v = _scale(v0, 1.0 / n0)
    rq_prev, rel = None, None
    w = None
    its = 0
    for it in range(1, maxit + 1):
        w = apply(v)
        if it == 1:
            _check_out(w, v0)
        rec["applications"] += 1
        its = it
        rq = _f(_dot(v, w))
        nw = _f(_norm(w))
        if not (np.isfinite(rq) and np.isfinite(nw)) or nw == 0.0:
            rec["status"] = "nonfinite"
            rec["history"].append([rq, nw, None])
            break
        rel = None if rq_prev is None else abs(rq - rq_prev) / max(abs(rq), 1e-300)
        rec["history"].append([rq, nw, rel])
        if rel is not None and rel < rtol:
            rec["status"] = "ok"
            break
        rq_prev = rq
        if it < maxit:
            v = _scale(w, 1.0 / nw)
    if rec["status"] is None:
        rec["status"] = "not_converged"
    rec.update(its=its, rq=rec["history"][-1][0], norm_est=rec["history"][-1][1], rel_change_last=rel)
    if rec["status"] != "nonfinite":
        # 2x2 Ritz on span{v, Av}: q1 = v, q2 = (w - (q1.w) q1)/||.||, T = Q^T A Q
        a11 = _f(_dot(v, w))
        w2 = _axpy(-a11, v, w)
        n2 = _f(_norm(w2))
        if n2 > 0 and np.isfinite(n2):
            q2 = _scale(w2, 1.0 / n2)
            aq2 = apply(q2)
            rec["applications"] += 1
            T = np.array([[a11, _f(_dot(v, aq2))], [_f(_dot(q2, w)), _f(_dot(q2, aq2))]])
            if np.all(np.isfinite(T)):
                ev = np.linalg.eigvals(T)
                ev = ev[np.argsort(-np.abs(ev))]
                rec["ritz2"] = [[float(e.real), float(e.imag)] for e in ev]
                rec["ritz2_T"] = T.tolist()
                lam = ev[0]
            else:
                rec["status"] = "nonfinite"
                lam = complex(np.nan, np.nan)
        else:
            lam = complex(a11, 0.0)
            rec["ritz2"] = None
        rec["lambda_re"], rec["lambda_im"], rec["lambda_abs"] = float(lam.real), float(lam.imag), float(abs(lam))
    rec["wall_s"] = time.perf_counter() - t0
    return rec
