"""E4 Krylov kernels: complex-capable restarted GMRES (MGS) and BiCGStab.  Double precision (float64 / complex128).

Imports jax -> Slurm jobs only.

gmres(): a copy of E2's e2_krylov.gmres (sha 72d822c3..., Saad Alg. 6.9 with restarts, MGS, host Givens, true
residual at every cycle end, per-iteration Givens estimate history, wall limit between iterations, warm-up before
the clock), generalized to complex vectors (decision 3: the T4 factors I - gamma_i h J_G are complex):
  * inner products jnp.vdot (conjugates its first argument), norms sqrt(Re vdot(w, w));
  * complex Givens rotation G = [[conj(c), conj(s)], [-s, c]], c = h_j / r, s = h_{j+1} / r, r = hypot(|h_j|, |h_{j+1}|)
    (unitary; zeroes h_{j+1}; for real data it is E2's rotation [[c, s], [-s, c]] exactly, so real solves take the
    same arithmetic path as E2's code -- checked against e2_krylov.gmres in the L1 validation entry).
For REAL operators E4 calls e2_krylov.gmres itself (decision 5: GMRES(5/10) = the E2 code, restart changed).

bicgstab(): van der Vorst (1992) BiCGStab, unpreconditioned, x0 = 0, shadow residual r0hat = r0, complex-capable
(conjugated inner products).  One iteration = 2 operator applications.  Stops when the recursive residual estimate
||s||/||b|| or ||r||/||b|| <= tol (checked after each half step, as jax.scipy.sparse.linalg.bicgstab does), then
recomputes the true residual; if the true residual is above tol it RESTARTS from the current x (fresh r, r0hat) up
to the iteration cap -- "converged" = true residual <= tol (the E2 convention).  Records the residual estimate after
every half step, the true residual at every (re)start end, matvecs, breakdown events (rho = 0 or omega = 0).
"""
import time

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

jax.config.update("jax_enable_x64", True)

THRESHOLDS = (1e-6, 1e-8, 1e-10, 1e-12)


def _thr_key(t):
    return "its_%s" % ("%.0e" % t).replace("e-0", "e-")


def _is_ok_dtype(d):
    return d in (jnp.float64, jnp.complex128)


# ----------------------------------------------------------------------------------------------------------
# device kernels (generic in dtype)
# ----------------------------------------------------------------------------------------------------------
def _mgs_impl(V, w, j):
    m1 = V.shape[0]
    h0 = jnp.zeros((m1,), dtype=V.dtype)

    def body(i, carry):
        ww, hh = carry
        vi = lax.dynamic_index_in_dim(V, i, axis=0, keepdims=False)
        hij = jnp.vdot(vi, ww)
        return ww - hij * vi, hh.at[i].add(hij)

    w, h = lax.fori_loop(0, j + 1, body, (w, h0))
    hn = jnp.sqrt(jnp.real(jnp.vdot(w, w)))
    h = h.at[j + 1].set(hn.astype(V.dtype))
    vnext = jnp.where(hn > 0, w / jnp.where(hn > 0, hn, 1.0).astype(V.dtype), jnp.zeros_like(w))
    V = lax.dynamic_update_index_in_dim(V, vnext, j + 1, axis=0)
    return V, h


_mgs = jax.jit(_mgs_impl, donate_argnums=(0,))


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
    return r, jnp.sqrt(jnp.real(jnp.vdot(r, r)))


@jax.jit
def _norm(x):
    return jnp.sqrt(jnp.real(jnp.vdot(x, x)))


@jax.jit
def _dot(x, y):
    return jnp.vdot(x, y)


def _f(x):
    return float(np.asarray(x))


def _c(x):
    return complex(np.asarray(x))


def _check_out(w, b):
    assert w.dtype == b.dtype, ("operator output dtype", w.dtype, b.dtype)
    assert w.shape == b.shape, ("operator output shape", w.shape, b.shape)


def _solve_upper(R, g):
    n = R.shape[0]
    y = np.zeros(n, dtype=R.dtype)
    for i in range(n - 1, -1, -1):
        y[i] = (g[i] - R[i, i + 1:] @ y[i + 1:]) / R[i, i]
    return y


# ----------------------------------------------------------------------------------------------------------
# GMRES (complex-capable copy of e2_krylov.gmres)
# ----------------------------------------------------------------------------------------------------------
def gmres(apply, b, restart, tol=1e-12, maxiter=3000, wall_limit_s=1800.0, x0=None, warmup=True,
          thresholds=THRESHOLDS, stagnation_cycles=None):
    """Restarted GMRES(m), MGS, no preconditioner, x0 = 0 by default.  Same record keys as e2_krylov.gmres.
    stagnation_cycles = n (E4 addition, used only for the L3 (ii) outer solve): stop with status not_converged and
    rec["stagnated"] = True when the cycle-end TRUE residual has failed to fall below 0.5 x the best earlier one for
    n consecutive cycle ends (an inexact inner M^-1 puts a floor ~ inner tol under the composite true residual,
    staging entry L3|L3|H1|64|E+G|on|prec_1e-10_hf|5: 2996 restarts at 1e-10 while the estimate was 1e-14).
    None (default) = E2 behaviour exactly."""
    assert _is_ok_dtype(b.dtype), b.dtype
    cplx = b.dtype == jnp.complex128
    npdt = np.complex128 if cplx else np.float64
    m = int(restart)
    tol = float(tol)
    rec = {"restart": m, "tol": tol, "maxiter": int(maxiter), "wall_limit_s": float(wall_limit_s),
           "x0": "zero" if x0 is None else "given", "history": [], "iter_wall_s": [], "true_residuals": [],
           "breakdown": False, "warmup_s": None, "warmup_applications": 0, "dtype": str(b.dtype)}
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
        assert x0.dtype == b.dtype
        x = jnp.array(x0)
        ax = apply(x)
        apps += 1
        r, beta = _resid(b, ax)
        beta = _f(beta)
    rec["true_residuals"].append([0, beta / bnorm, None])
    its, cycles, status, est = 0, 0, None, beta / bnorm
    min_est = est
    its_conv = None
    best_true, n_stag = 1.0, 0
    rec["stagnated"] = False
    while True:
        if not np.isfinite(beta):
            status = "nonfinite"
            break
        cycles += 1
        V = _setrow0(V, r, 1.0 / beta)
        g = np.zeros(m + 1, dtype=npdt)
        g[0] = beta
        Rm = np.zeros((m, m), dtype=npdt)
        cs = np.zeros(m, dtype=npdt)
        sn = np.zeros(m, dtype=npdt)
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
            h = np.array(hd, dtype=npdt)
            its += 1
            rec["iter_wall_s"].append(time.perf_counter() - t0)
            if not np.all(np.isfinite(h[:j + 2])):
                stop_reason = "nonfinite"
                break
            for i in range(j):
                tmp = np.conj(cs[i]) * h[i] + np.conj(sn[i]) * h[i + 1]
                h[i + 1] = -sn[i] * h[i] + cs[i] * h[i + 1]
                h[i] = tmp
            rr = np.hypot(abs(h[j]), abs(h[j + 1]))
            if rr == 0.0:
                stop_reason = "not_converged"
                rec["singular_hessenberg"] = True
                break
            cs[j], sn[j] = h[j] / rr, h[j + 1] / rr
            breakdown = (h[j + 1] == 0.0)
            h[j], h[j + 1] = rr, 0.0
            g[j + 1] = -sn[j] * g[j]
            g[j] = np.conj(cs[j]) * g[j]
            Rm[:j + 1, j] = h[:j + 1]
            k = j + 1
            est = abs(g[j + 1]) / bnorm
            min_est = min(min_est, est)
            rec["history"].append(float(est))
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
            yp = np.zeros(m + 1, dtype=npdt)
            yp[:k] = y
            x = _update_x(x, V, jnp.asarray(yp))
        ax = apply(x)
        apps += 1
        r, beta = _resid(b, ax)
        del ax
        beta = _f(beta)
        true = beta / bnorm
        rec["true_residuals"].append([its, true, float(est)])
        if not np.isfinite(true):
            status = "nonfinite"
            break
        if true <= tol:
            status, its_conv = "ok", its
            break
        if stop_reason is not None:
            status = stop_reason
            break
        if stagnation_cycles:
            if true < 0.5 * best_true:
                n_stag = 0
            else:
                n_stag += 1
            best_true = min(best_true, true)
            if n_stag >= stagnation_cycles:
                status = "not_converged"
                rec["stagnated"] = True
                break
        if its >= maxiter:
            status = "not_converged"
            break
        if time.perf_counter() - t0 > wall_limit_s:
            status = "wall_limit"
            break
        if k == 0:
            status = "not_converged"
            break
    wall = time.perf_counter() - t0
    tf = rec["true_residuals"][-1][1] if rec["true_residuals"] else None
    rec["min_true_residual"] = min(t[1] for t in rec["true_residuals"])
    rec.update(status=status, its=its, cycles=cycles, restarts=max(cycles - 1, 0), n_operator_applications=apps,
               its_converged=its_conv, residual_reached=min(min_est, tf) if tf is not None and np.isfinite(tf)
               else min_est, true_final_residual=tf, total_wall_s=wall,
               wall_per_iteration_ms=(wall / its * 1e3) if its else None)
    return x, rec


# ----------------------------------------------------------------------------------------------------------
# BiCGStab
# ----------------------------------------------------------------------------------------------------------
@jax.jit
def _bic_p(r, p, v, beta, omega):
    return r + beta * (p - omega * v)


@jax.jit
def _bic_s(r, v, alpha):
    s = r - alpha * v
    return s, jnp.sqrt(jnp.real(jnp.vdot(s, s)))


@jax.jit
def _bic_omega(t, s):
    tt = jnp.real(jnp.vdot(t, t))
    return jnp.vdot(t, s) / jnp.where(tt > 0, tt, 1.0), tt


@jax.jit
def _bic_update(x, p, s, t, alpha, omega, r0h):
    x = x + alpha * p + omega * s
    r = s - omega * t
    return x, r, jnp.sqrt(jnp.real(jnp.vdot(r, r))), jnp.vdot(r0h, r)


@jax.jit
def _bic_half(x, p, alpha):
    return x + alpha * p


def bicgstab(apply, b, tol=1e-12, maxiter=3000, wall_limit_s=1800.0, warmup=True, thresholds=THRESHOLDS):
    """Unpreconditioned BiCGStab, x0 = 0, restarted from the current x if the true residual at a recursive-estimate
    stop is above tol.  its = BiCGStab iterations (2 applications each; a half-step exit counts as one iteration
    with 1 application).  Returns (x, rec) with E2-style keys: status, its, n_operator_applications (incl. the
    true-residual applications), its_1e-x (first iteration whose recursive estimate is <= threshold), history
    (estimate after each half step, with its index), true_residuals [[its, true, est], ...], restarts, breakdowns,
    true_final_residual, total_wall_s, wall_per_iteration_ms, wall_per_matvec_ms."""
    assert _is_ok_dtype(b.dtype), b.dtype
    tol = float(tol)
    rec = {"method": "bicgstab (van der Vorst 1992), x0 = 0, r0hat = r0, restart on true-residual miss",
           "tol": tol, "maxiter": int(maxiter), "wall_limit_s": float(wall_limit_s), "history": [],
           "true_residuals": [], "breakdowns": [], "warmup_s": None, "dtype": str(b.dtype)}
    for t in thresholds:
        rec[_thr_key(t)] = None
    if warmup:                                        # compile every kernel on scratch data (outside the clock)
        t0 = time.perf_counter()
        w = apply(b)
        _check_out(w, b)
        one = jnp.asarray(1.0, dtype=b.dtype)
        p = _bic_p(b, b, w, one, one)
        s, _n = _bic_s(b, w, one)
        om, _tt = _bic_omega(w, s)
        xx, rr, _rn, _rh = _bic_update(jnp.zeros_like(b), p, s, w, one, om, b)
        xh = _bic_half(xx, p, one)
        _ = _resid(b, xh)
        _ = _dot(b, b)
        jax.block_until_ready((p, s, om, xx, rr, xh))
        del w, p, s, xx, rr, xh
        rec["warmup_s"] = time.perf_counter() - t0
    bnorm = _f(_norm(b))
    rec["bnorm"] = bnorm
    if not np.isfinite(bnorm) or bnorm == 0.0:
        rec.update(status="nonfinite" if not np.isfinite(bnorm) else "ok", its=0, n_operator_applications=0,
                   true_final_residual=0.0 if bnorm == 0.0 else None, total_wall_s=0.0, restarts=0,
                   wall_per_iteration_ms=None, wall_per_matvec_ms=None, its_converged=0 if bnorm == 0 else None)
        return jnp.zeros_like(b), rec
    cplx = b.dtype == jnp.complex128
    sc = _c if cplx else _f                          # host scalars in the vector dtype's field
    t0 = time.perf_counter()
    x = jnp.zeros_like(b)
    r = b
    apps, its, restarts = 0, 0, 0
    status = None
    rec["true_residuals"].append([0, 1.0, None])
    est = 1.0

    def note(e, half):
        rec["history"].append([its, half, float(e)])
        for t in thresholds:
            if rec[_thr_key(t)] is None and e <= t:
                rec[_thr_key(t)] = its

    while status is None:
        r0h = r
        rho = sc(_dot(r0h, r))
        p = r
        v = jnp.zeros_like(b)
        alpha = omega = sc(1.0)
        rho_old = 1.0
        first = True
        exit_reason = None
        while True:
            if its >= maxiter:
                exit_reason = "not_converged"
                break
            if time.perf_counter() - t0 > wall_limit_s:
                exit_reason = "wall_limit"
                break
            if not first:
                if rho == 0:
                    rec["breakdowns"].append([its, "rho=0"])
                    exit_reason = "breakdown"
                    break
                beta = (rho / rho_old) * (alpha / omega)
                p = _bic_p(r, p, v, jnp.asarray(beta, dtype=b.dtype), jnp.asarray(omega, dtype=b.dtype))
            first = False
            v = apply(p)
            apps += 1
            den = sc(_dot(r0h, v))
            its += 1
            if not np.isfinite(den) or den == 0:
                rec["breakdowns"].append([its, "r0h.v=0 or nonfinite"])
                exit_reason = "nonfinite" if not np.isfinite(den) else "breakdown"
                break
            alpha = rho / den
            s, sn = _bic_s(r, v, jnp.asarray(alpha, dtype=b.dtype))
            est = _f(sn) / bnorm
            if not np.isfinite(est):
                exit_reason = "nonfinite"
                break
            note(est, 0.5)
            if est <= tol:
                x = _bic_half(x, p, jnp.asarray(alpha, dtype=b.dtype))
                exit_reason = "estimate"
                break
            t = apply(s)
            apps += 1
            om, tt = _bic_omega(t, s)
            omega = sc(om)
            if _f(tt) == 0 or omega == 0:
                rec["breakdowns"].append([its, "omega=0"])
                x = _bic_half(x, p, jnp.asarray(alpha, dtype=b.dtype))
                exit_reason = "breakdown"
                break
            x, r, rn, rh = _bic_update(x, p, s, t, jnp.asarray(alpha, dtype=b.dtype),
                                       jnp.asarray(omega, dtype=b.dtype), r0h)
            est = _f(rn) / bnorm
            if not np.isfinite(est):
                exit_reason = "nonfinite"
                break
            note(est, 1.0)
            rho_old, rho = rho, sc(rh)
            if est <= tol:
                exit_reason = "estimate"
                break
        if exit_reason == "nonfinite":
            status = "nonfinite"
            break
        ax = apply(x)
        apps += 1
        r, tn = _resid(b, ax)
        del ax
        true = _f(tn) / bnorm
        rec["true_residuals"].append([its, true, float(est)])
        if not np.isfinite(true):
            status = "nonfinite"
        elif true <= tol:
            status = "ok"
        elif exit_reason in ("not_converged", "wall_limit"):
            status = exit_reason
        elif its >= maxiter:
            status = "not_converged"
        else:
            restarts += 1                        # estimate/true mismatch or breakdown: restart from x
    wall = time.perf_counter() - t0
    tf = rec["true_residuals"][-1][1]
    rec.update(status=status, its=its, n_operator_applications=apps, restarts=restarts, true_final_residual=tf,
               its_converged=its if status == "ok" else None, total_wall_s=wall,
               wall_per_iteration_ms=(wall / its * 1e3) if its else None,
               wall_per_matvec_ms=(wall / apps * 1e3) if apps else None)
    return x, rec


# ----------------------------------------------------------------------------------------------------------
# Flexible GMRES (FGMRES(m), Saad 2nd ed. Alg. 9.6), right preconditioning with a possibly variable M^-1
# (coordinator ruling 2026-09-28: primary L3 (ii) solver).  Same MGS kernel, host Givens and record keys as gmres();
# stores z_j = M^-1 v_j as actually computed and forms x = x0 + Z_m y, so the true residual follows the Givens
# estimate even with inexact inner solves.  Real or complex data.
# ----------------------------------------------------------------------------------------------------------
def _setrow_impl(Z, z, j):
    return lax.dynamic_update_index_in_dim(Z, z, j, axis=0)


_setrow = jax.jit(_setrow_impl, donate_argnums=(0,))


def fgmres(apply, precond, b, restart, tol=1e-12, maxiter=3000, wall_limit_s=1800.0, warmup=True,
           thresholds=THRESHOLDS):
    """apply(z) = A z, precond(v) = M^-1 v (may vary between calls).  x0 = 0.  Returns (x, rec); rec as gmres()
    plus n_precond_applications.  Operator applications = its (A z_j) + one per cycle end (true residual)."""
    assert _is_ok_dtype(b.dtype), b.dtype
    cplx = b.dtype == jnp.complex128
    npdt = np.complex128 if cplx else np.float64
    m = int(restart)
    tol = float(tol)
    rec = {"method": "FGMRES(m), Saad Alg. 9.6, MGS, right-preconditioned, Z stored", "restart": m, "tol": tol,
           "maxiter": int(maxiter), "wall_limit_s": float(wall_limit_s), "history": [], "iter_wall_s": [],
           "true_residuals": [], "breakdown": False, "warmup_s": None, "dtype": str(b.dtype)}
    for t in thresholds:
        rec[_thr_key(t)] = None
    V = jnp.zeros((m + 1,) + tuple(b.shape), dtype=b.dtype)
    Z = jnp.zeros((m,) + tuple(b.shape), dtype=b.dtype)
    if warmup:
        t0 = time.perf_counter()
        z = precond(b)
        w = apply(z)
        _check_out(w, b)
        V, h = _mgs(V, w, 0)
        Z = _setrow(Z, z, 0)
        _ = _row(V, 0)
        V = _setrow0(V, b, 0.0)
        xs = _update_x(jnp.zeros_like(b), Z, jnp.zeros((m,), dtype=b.dtype))
        _ = _resid(b, xs)
        jax.block_until_ready((V, Z, h, xs))
        del xs, w, h, z
        rec["warmup_s"] = time.perf_counter() - t0
    bnorm = _f(_norm(b))
    rec["bnorm"] = bnorm
    t0 = time.perf_counter()
    apps, pre = 0, 0
    x = jnp.zeros_like(b)
    r, beta = b, bnorm
    rec["true_residuals"].append([0, 1.0, None])
    its, cycles, status, est = 0, 0, None, 1.0
    min_est, its_conv = 1.0, None
    while True:
        if not np.isfinite(beta):
            status = "nonfinite"
            break
        cycles += 1
        V = _setrow0(V, r, 1.0 / beta)
        g = np.zeros(m + 1, dtype=npdt)
        g[0] = beta
        Rm = np.zeros((m, m), dtype=npdt)
        cs = np.zeros(m, dtype=npdt)
        sn = np.zeros(m, dtype=npdt)
        k = 0
        stop_reason = None
        for j in range(m):
            if its >= maxiter:
                stop_reason = "not_converged"
                break
            if time.perf_counter() - t0 > wall_limit_s:
                stop_reason = "wall_limit"
                break
            z = precond(_row(V, j))
            pre += 1
            Z = _setrow(Z, z, j)
            w = apply(z)
            apps += 1
            del z
            V, hd = _mgs(V, w, j)
            del w
            h = np.array(hd, dtype=npdt)
            its += 1
            rec["iter_wall_s"].append(time.perf_counter() - t0)
            if not np.all(np.isfinite(h[:j + 2])):
                stop_reason = "nonfinite"
                break
            for i in range(j):
                tmp = np.conj(cs[i]) * h[i] + np.conj(sn[i]) * h[i + 1]
                h[i + 1] = -sn[i] * h[i] + cs[i] * h[i + 1]
                h[i] = tmp
            rr = np.hypot(abs(h[j]), abs(h[j + 1]))
            if rr == 0.0:
                stop_reason = "not_converged"
                rec["singular_hessenberg"] = True
                break
            cs[j], sn[j] = h[j] / rr, h[j + 1] / rr
            breakdown = (h[j + 1] == 0.0)
            h[j], h[j + 1] = rr, 0.0
            g[j + 1] = -sn[j] * g[j]
            g[j] = np.conj(cs[j]) * g[j]
            Rm[:j + 1, j] = h[:j + 1]
            k = j + 1
            est = abs(g[j + 1]) / bnorm
            min_est = min(min_est, est)
            rec["history"].append(float(est))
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
            yp = np.zeros(m, dtype=npdt)
            yp[:k] = y
            x = _update_x(x, Z, jnp.asarray(yp))          # x = x + Z_k y  (flexible update)
        ax = apply(x)
        apps += 1
        r, beta = _resid(b, ax)
        del ax
        beta = _f(beta)
        true = beta / bnorm
        rec["true_residuals"].append([its, true, float(est)])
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
        if k == 0:
            status = "not_converged"
            break
    wall = time.perf_counter() - t0
    tf = rec["true_residuals"][-1][1]
    rec.update(status=status, its=its, cycles=cycles, restarts=max(cycles - 1, 0), n_operator_applications=apps,
               n_precond_applications=pre, its_converged=its_conv,
               residual_reached=min(min_est, tf) if np.isfinite(tf) else min_est, true_final_residual=tf,
               total_wall_s=wall, wall_per_iteration_ms=(wall / its * 1e3) if its else None,
               min_true_residual=min(t[1] for t in rec["true_residuals"]))
    return x, rec
