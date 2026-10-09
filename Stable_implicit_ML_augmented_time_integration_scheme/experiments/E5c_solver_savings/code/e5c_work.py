"""E5c: two solver savings (Change A: delta = Z y, no final M^-1; Change B: outer tolerance eta * e_est).  Called from
E5's e5_worker with its Ctx `cx`.  Imports jax -> Slurm only.  Decisions C1-C6 (spec/COORDINATOR_DECISIONS.md).

  fgmres_ab   copy of E4 e4_krylov.fgmres (sha in PROVENANCE) that also returns, per cycle, u_c = V_c y_c, so the
              Change A identity delta = Z y = sum_c M^-1(u_c) can be checked (C3)
  CA          Change A check (one 64^3 state at 20x): exact (direct M7) and inexact (CG inner) preconditioners
  EEST        e_est plumbing check: the N4 partial of the Horner right side equals r(N4) - r(0) and the term-by-term
              evaluation dt^5 [-(19/720) N4 + (1/288) X N4 - (1/96) X^2 N4], X = dt L
  floor       C5: 10 eps sum_k ||X^k w~_k||, w~_k = sum_j |c_kj| |v_j| (cellwise) over the Horner terms of r
  CMARCH      40-step marched check per eta (and 1e-12), E5b section-5 machinery and finiteness guard (C4, B9)
"""
import time

import numpy as np

import e5_core as C
import jax
import jax.numpy as jnp

E = C.E
K4 = C.K4
EPS = float(np.finfo(np.float64).eps)
TOP = (-19.0 / 720.0, 1.0 / 288.0, -1.0 / 96.0)


def top_partial(sch, N4):
    """e_est vector: dt^5 [-(19/720) I + (1/288) X - (1/96) X^2] N4 by Horner (2 heat JVPs)."""
    return sch.dt ** 5 * C._poly5(sch.ops.L, TOP, N4, sch.dt)


def top_partial_terms(sch, N4):
    L, dt = sch.ops.L, sch.dt
    XN = dt * L(N4)
    XXN = dt * L(XN)
    return dt ** 5 * (TOP[0] * N4 + TOP[1] * XN + TOP[2] * XXN)


def floor_C5(sch, uP, fP, N4):
    """10 eps sum_k ||X^k w~_k|| over the Horner terms of r (C5); w~_k = cellwise sum of |coefficient x vector|."""
    h, dt = sch.h, sch.dt
    un, un1, un2, fn, fn1, fn2 = h["un"], h["un1"], h["un2"], h["fn"], h["fn1"], h["fn2"]
    d5 = dt ** 5
    A = jnp.abs
    w = [A(-2.0 * un) + A(3.0 * un1) + A(un2) + dt * (A(3 / 8 * fP) + A(19 / 24 * fn) + A(5 / 24 * fn1) + A(fn2 / 24))
         + A(19 / 720 * d5 * N4),
         A(13 / 12 * un) + A(5 / 3 * un1) + A(7 / 12 * un2) + dt * (A(97 / 360 * fP) + A(19 / 60 * fn) + A(13 / 120 * fn1)
                                                                      + A(fn2 / 45)) + A(d5 * N4 / 288),
         A(3 / 8 * un) + A(7 / 12 * un1) + A(5 / 24 * un2) + dt * (A(77 / 720 * fP) + A(fn / 12) + A(7 / 240 * fn1)
                                                                     + A(fn2 / 180)) + A(d5 * N4 / 96),
         A(23 / 240 * un) + A(3 / 20 * un1) + A(13 / 240 * un2) + dt * (A(19 / 720 * fP) + A(fn / 40) + A(fn1 / 80)
                                                                          + A(fn2 / 360)),
         A(un / 48) + A(un1 / 30) + A(un2 / 80) + dt * A(fP / 120)]
    tot = 0.0
    for k, wk in enumerate(w):
        v = wk
        for _ in range(k):
            v = dt * sch.ops.L(v)
        tot += C._f(C._norm(v))
    return 10.0 * EPS * tot, tot


def fgmres_ab(apply, precond, b, restart, tol, maxiter=3000, wall_limit_s=1800.0):
    """E4 fgmres (Saad Alg. 9.6, MGS, x0 = 0, true residual at cycle ends) + the per-cycle u_c = V_c y_c."""
    m = int(restart)
    tol = float(tol)
    rec = {"history": [], "true_residuals": [], "breakdown": False}
    V = jnp.zeros((m + 1,) + tuple(b.shape), dtype=b.dtype)
    Z = jnp.zeros((m,) + tuple(b.shape), dtype=b.dtype)
    bnorm = K4._f(K4._norm(b))
    t0 = time.perf_counter()
    x = jnp.zeros_like(b)
    r, beta = b, bnorm
    its, cycles, status, est = 0, 0, None, 1.0
    ucycles = []
    while True:
        cycles += 1
        V = K4._setrow0(V, r, 1.0 / beta)
        g = np.zeros(m + 1)
        g[0] = beta
        Rm = np.zeros((m, m))
        cs = np.zeros(m)
        sn = np.zeros(m)
        k = 0
        stop = None
        for j in range(m):
            if its >= maxiter:
                stop = "not_converged"
                break
            if time.perf_counter() - t0 > wall_limit_s:
                stop = "wall_limit"
                break
            z = precond(K4._row(V, j))
            Z = K4._setrow(Z, z, j)
            w = apply(z)
            V, hd = K4._mgs(V, w, j)
            h = np.array(hd)
            its += 1
            if not np.all(np.isfinite(h[:j + 2])):
                stop = "nonfinite"
                break
            for i in range(j):
                tmp = cs[i] * h[i] + sn[i] * h[i + 1]
                h[i + 1] = -sn[i] * h[i] + cs[i] * h[i + 1]
                h[i] = tmp
            rr = np.hypot(h[j], h[j + 1])
            if rr == 0.0:
                stop = "not_converged"
                break
            cs[j], sn[j] = h[j] / rr, h[j + 1] / rr
            brk = (h[j + 1] == 0.0)
            h[j], h[j + 1] = rr, 0.0
            g[j + 1] = -sn[j] * g[j]
            g[j] = cs[j] * g[j]
            Rm[:j + 1, j] = h[:j + 1]
            k = j + 1
            est = abs(g[j + 1]) / bnorm
            rec["history"].append(float(est))
            if brk:
                rec["breakdown"] = True
                break
            if est <= tol:
                break
        if stop == "nonfinite":
            status = "nonfinite"
            break
        if k > 0:
            y = K4._solve_upper(Rm[:k, :k], g[:k])
            yp = np.zeros(m)
            yp[:k] = y
            ypj = jnp.asarray(yp)
            ucycles.append(K4._update_x(jnp.zeros_like(b), V[:m], ypj))          # u_c = V_c y_c
            x = K4._update_x(x, Z, ypj)                                            # delta += Z_c y_c (Change A)
        ax = apply(x)
        r, beta = K4._resid(b, ax)
        beta = K4._f(beta)
        true = beta / bnorm
        rec["true_residuals"].append([its, true, float(est)])
        if not np.isfinite(true):
            status = "nonfinite"
            break
        if true <= tol:
            status = "ok"
            break
        if stop is not None:
            status = stop
            break
        if its >= maxiter or k == 0:
            status = "not_converged"
            break
    rec.update(status=status, its=its, cycles=cycles, true_final_residual=rec["true_residuals"][-1][1] if
               rec["true_residuals"] else None, total_wall_s=time.perf_counter() - t0, Z_vectors=m)
    return x, rec, ucycles


def _scheme_at(cx, m):
    ops = cx.ops
    h, _ = cx.hist(m, 4)
    dt = m * cx.S.h_rk3
    ops.un = h["un"]
    sch = C.Scheme(ops, h, dt)
    uP, _ = sch.predictor("ext3")
    fP = C.sync(ops.f(uP))
    ops.uP = uP
    N4, _ = sch.toprung(uP, fP, "ext3")
    r = sch.rhs_horner(uP, fP, N4)
    return h, dt, sch, uP, fP, N4, r


def run_CA(cx, e):
    """C3: delta = Z y vs sum_c M^-1(V_c y_c); exact preconditioner -> round-off; inexact -> vs the inner tol."""
    m, cfg = int(e["h_mult"]), e["cfg"]
    h, dt, sch, uP, fP, N4, r = _scheme_at(cx, m)
    M = C.Precond(cx.ops, cfg, dt, *(_er_kern(cx, m, cfg)), zL=None, A_apply=sch.A_horner)
    tm0 = time.perf_counter()
    delta, rec, uc = fgmres_ab(sch.A_horner, M.apply, r, int(cfg["restart"]), 1e-8)
    delta = C.sync(delta)
    t_solve = time.perf_counter() - tm0
    t1 = time.perf_counter()
    alt = None
    for u in uc:
        z = M.apply(u)
        alt = z if alt is None else alt + z
    alt = C.sync(alt)
    t_minv = (time.perf_counter() - t1) / max(len(uc), 1)
    d = C._f(C._norm(delta - alt)) / C._f(C._norm(delta))
    un1a, un1b = uP + delta, uP + alt
    dstep = C._f(C._norm(un1a - un1b)) / C._f(C._norm(un1a))
    exact = cfg["precond"] == "M7"
    tol_ref = 1e-12 if exact else max(1e-12, 10.0 * float(cfg.get("inner_tol") or 1e-12))
    ok = bool(d <= tol_ref)
    vec_bytes = int(np.prod(r.shape)) * 8
    return {"status": "pass" if ok else "fail", "delta_Zy_vs_Minv_Vy_rel": d, "step_rel_diff": dstep,
            "preconditioner_exact": exact, "inner_tol": cfg.get("inner_tol"), "criterion_value": tol_ref,
            "cycles": len(uc), "k_outer": rec.get("its"), "time_saved_per_step_ms": t_minv * 1e3,
            "time_saved_per_step_over_t_f": t_minv * 1e3 / cx.t_f, "Z_memory_GB": int(cfg["restart"]) * vec_bytes / 1e9,
            "outer_solve_ms": t_solve * 1e3, "t_f_job_ms": cx.t_f}, {
        "h": dt, "criterion": "exact M (direct line solves): <= 1e-12 (round-off, C3); inexact (CG inner): recorded "
                              "against 10 x the inner tolerance"}


def _er_kern(cx, m, cfg):
    if cfg.get("family") in ("exact", "picard"):
        er, kern = cx.er(m, cfg["family"], 4)
        return er, kern
    return None, None


def run_EEST(cx, e):
    m = int(e["h_mult"])
    h, dt, sch, uP, fP, N4, r = _scheme_at(cx, m)
    v1 = top_partial(sch, N4)
    v2 = top_partial_terms(sch, N4)
    r0 = sch.rhs_horner(uP, fP, jnp.zeros_like(N4))
    v3 = r - r0
    n1 = C._f(C._norm(v1))
    fl, tot = floor_C5(sch, uP, fP, N4)
    a = C._f(C._norm(v1 - v2)) / n1
    b = C._f(C._norm(v1 - v3)) / n1
    ok = bool(a <= 1e-12 and b <= max(1e-10, 10 * EPS * tot / n1))
    return {"status": "pass" if ok else "fail", "e_est": n1, "horner_vs_term_by_term_rel": a,
            "partial_vs_r_minus_r0_rel": b, "floor_C5": fl, "sum_terms": tot, "r_norm": C._f(C._norm(r)),
            "e_est_over_r": n1 / C._f(C._norm(r)), "eps_sum_terms_over_e_est": EPS * tot / n1}, {
        "h": dt, "criterion": "Horner vs term-by-term <= 1e-12; vs r(N4) - r(0) <= max(1e-10, 10 eps sum_terms / e_est) "
                              "(r(N4) - r(0) carries the round-off of the whole right side)"}
