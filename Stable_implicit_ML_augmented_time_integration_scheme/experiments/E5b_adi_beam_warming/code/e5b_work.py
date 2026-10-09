"""E5b worker entries (called from E5's e5_worker with its Ctx `cx`).  Imports jax -> Slurm only.

  BSELF   algebra self-test of the cyclic banded / block-tridiagonal solver against dense numpy solves (random systems)
  P1      sum_d L_d v = L v (five-field heat JVP's energy row), the directional pieces of the exact heat Jacobian
  P2      every line solve satisfies its own system: residual of (factor) z - b along all lines, H4/H2, linear and
          quadratic factors, flow blocks (Rusanov, HLLC)
  P3      product of the three directional sweeps = (I - c dt L_x)(I - c dt L_y)(I - c dt L_z) applied as products
          (round-off), and the ADI splitting error ||(product) v - (I - c dt L) v|| / ||(I - c dt L) v|| at 5x/10x/20x
  P4      A_d v (blocks) vs a central finite difference of the direction-d first-order residual contribution
          (Rusanov: wave speed frozen, B3; HLLC: per-cell, excluding cells where a wave-speed switch flips inside the
          difference stencil, B3)
  BU      unit costs (spec 3)
  BMARCH  40-step marched sequence, rebuild every 1/5/20 steps (spec 5, B9 finiteness guard)
"""
import time

import numpy as np

import e5b_m7 as M
import e5_core as C
import jax
import jax.numpy as jnp

E = C.E
TOL_ROUND = 1e-12


def _rel(a, b):
    nb = C._f(C._norm(b))
    return C._f(C._norm(a - b)) / (nb if nb > 0 else 1.0)


def run_BSELF(cx, e):
    rng = np.random.default_rng(7701)
    out = {}
    worst = 0.0
    for (Bn, n, p) in ((3, 16, 1), (3, 16, 2), (2, 32, 4)):
        band = rng.standard_normal((Bn, n, 2 * p + 1)) * 0.2
        band[..., p] += 3.0                                               # diagonally dominant
        b = rng.standard_normal((Bn, n))
        dense = np.zeros((Bn, n, n))
        for j, o in enumerate(range(-p, p + 1)):
            for i in range(n):
                dense[:, i, (i + o) % n] += band[:, i, j]
        xd = np.linalg.solve(dense, b[..., None])[..., 0]
        Lo, Di, Up = M.band_to_blocks(jnp.asarray(band))
        fac = M.bt_factor_j(Lo, Di, Up)
        x = np.asarray(M.lines_solve_scalar(fac, jnp.asarray(b), p))
        err = float(np.abs(x - xd).max() / np.abs(xd).max())
        mv = np.asarray(M.band_matvec(jnp.asarray(band), jnp.asarray(xd)))
        err_mv = float(np.abs(mv - b).max() / np.abs(b).max())
        Pq = np.asarray(M.poly_band(jnp.asarray(band), (1.0, -0.3, 0.07), 0.5))
        dq = np.eye(n)[None] - 0.3 * 0.5 * dense + 0.07 * 0.25 * (dense @ dense)
        dense_q = np.zeros_like(dense)
        pq = (Pq.shape[-1] - 1) // 2
        for j, o in enumerate(range(-pq, pq + 1)):
            for i in range(n):
                dense_q[:, i, (i + o) % n] += Pq[:, i, j]
        err_q = float(np.abs(dense_q - dq).max() / np.abs(dq).max())
        out["scalar_n%d_p%d" % (n, p)] = {"solve": err, "matvec": err_mv, "poly_band": err_q}
        worst = max(worst, err, err_mv, err_q)
    # block (q = 5) cyclic tridiagonal
    Bn, m, q = 3, 12, 5
    Lo = rng.standard_normal((Bn, m, q, q)) * 0.1
    Up = rng.standard_normal((Bn, m, q, q)) * 0.1
    Di = rng.standard_normal((Bn, m, q, q)) * 0.1 + 2.0 * np.eye(q)
    dense = np.zeros((Bn, m * q, m * q))
    for k in range(m):
        dense[:, k * q:(k + 1) * q, ((k - 1) % m) * q:((k - 1) % m + 1) * q] += Lo[:, k]
        dense[:, k * q:(k + 1) * q, k * q:(k + 1) * q] += Di[:, k]
        dense[:, k * q:(k + 1) * q, ((k + 1) % m) * q:((k + 1) % m + 1) * q] += Up[:, k]
    b = rng.standard_normal((Bn, m, q))
    xd = np.linalg.solve(dense, b.reshape(Bn, m * q, 1))[..., 0].reshape(Bn, m, q)
    fac = M.bt_factor_j(jnp.asarray(Lo), jnp.asarray(Di), jnp.asarray(Up))
    x = np.asarray(M.bt_solve_j(fac, jnp.asarray(b)))
    errb = float(np.abs(x - xd).max() / np.abs(xd).max())
    out["block_q5_m12"] = errb
    worst = max(worst, errb)
    return {"status": "pass" if worst <= 1e-12 else "fail", "max_rel": worst, **out}, {
        "criterion": "max |x - x_dense| / max |x_dense| <= 1e-12 on random diagonally dominant cyclic systems"}


def _heat_lines(cx, un, stencil):
    return M.HeatLines(cx.ops.sc, un, stencil)


def run_P1(cx, e):
    ops, u = cx.ops, cx.S.u
    hl = _heat_lines(cx, u, "H4")
    worst = 0.0
    for s in (7801, 7802, 7803):
        w = E.random_unit(u.shape[1:], s)
        y = w / hl.D
        sumd = hl.Kd(y, 0) + hl.Kd(y, 1) + hl.Kd(y, 2)
        ref = ops._jG(u, jnp.zeros_like(u).at[4].set(w))[4]
        worst = max(worst, _rel(sumd, ref))
    # banded extraction reproduces K_d D^-1 along lines (all three directions)
    wb = 0.0
    N = u.shape[1]
    for a in range(3):
        w = E.random_unit(u.shape[1:], 7810 + a)
        y1 = M.from_lines(M.band_matvec(hl.bands[a], M.to_lines(w, a)), a, N)
        y2 = hl.Kd(w / hl.D, a)
        wb = max(wb, _rel(y1, y2))
    ok = bool(worst <= TOL_ROUND and wb <= TOL_ROUND)
    return {"status": "pass" if ok else "fail", "sum_d_vs_5field_rel": worst, "band_vs_operator_rel": wb}, {
        "criterion": "both <= 1e-12 (round-off)"}


def run_P2(cx, e):
    ops, u, m = cx.ops, cx.S.u, int(e["h_mult"])
    dt = m * cx.S.h_rk3
    N = u.shape[1]
    res = {}
    worst = 0.0
    for st in ("H4", "H2"):
        hl = _heat_lines(cx, u, st)
        for name, coefs in (("lin_0.357", (1.0, -0.357)), ("quad_Q45", C.Q45), ("quad_Q23", C.Q23)):
            for a in range(3):
                bandP = M.poly_band(hl.bands[a], coefs, dt)
                pw = (bandP.shape[-1] - 1) // 2
                fac = M.bt_factor_j(*M.band_to_blocks(bandP))
                b = M.to_lines(E.random_unit(u.shape[1:], 7900 + a), a)
                x = M.lines_solve_scalar(fac, b, pw)
                r = _rel(M.band_matvec(bandP, x), b)
                res["%s_%s_d%d" % (st, name, a)] = r
                worst = max(worst, r)
    ops.uP = u
    for fl in ("rus", "hllc"):
        F = M.Flow(cx.S, u, fl)
        c = 0.375 * dt
        I5 = jnp.eye(5)
        for d in range(3):
            Lo, Di, Up = F.blocks[d]
            Lo, Di, Up = -c * Lo, I5 - c * Di, -c * Up
            fac = M.bt_factor_j(Lo, Di, Up)
            b = jax.random.normal(jax.random.PRNGKey(7950 + d), (N * N, N, 5))
            x = M.bt_solve_j(fac, b)
            Ax = (jnp.einsum("bnij,bnj->bni", Lo, jnp.roll(x, 1, 1)) + jnp.einsum("bnij,bnj->bni", Di, x) +
                  jnp.einsum("bnij,bnj->bni", Up, jnp.roll(x, -1, 1)))
            r = _rel(Ax, b)
            res["flow_%s_d%d" % (fl, d)] = r
            worst = max(worst, r)
    return {"status": "pass" if worst <= TOL_ROUND else "fail", "max_rel_residual": worst, "detail": res}, {
        "h": dt, "criterion": "relative residual of every line system <= 1e-12"}


def run_P3(cx, e):
    ops, u, m = cx.ops, cx.S.u, int(e["h_mult"])
    dt = m * cx.S.h_rk3
    N = u.shape[1]
    hl = _heat_lines(cx, u, "H4")
    D = hl.D
    c = 0.357
    out = {}
    w = E.random_unit(u.shape[1:], 8001)
    # products applied directionally: P w = (I - c dt L_x)(I - c dt L_y)(I - c dt L_z) w, L_d w = K_d(w / D)
    def Ld(x, a):
        return hl.Kd(x / D, a)
    y = w
    for a in (2, 1, 0):
        y = y - c * dt * Ld(y, a)
    # the same with the banded line matrices
    yb = w
    for a in (2, 1, 0):
        yb = yb - c * dt * M.from_lines(M.band_matvec(hl.bands[a], M.to_lines(yb, a)), a, N)
    # sweeps: solving the three directional factors must invert the product
    z = y
    for a in (0, 1, 2):
        bandP = M.poly_band(hl.bands[a], (1.0, -c), dt)
        fac = M.bt_factor_j(*M.band_to_blocks(bandP))
        z = M.from_lines(M.lines_solve_scalar(fac, M.to_lines(z, a), (bandP.shape[-1] - 1) // 2), a, N)
    full = w - c * dt * (Ld(w, 0) + Ld(w, 1) + Ld(w, 2))
    out["product_band_vs_operator_rel"] = _rel(yb, y)
    out["sweeps_invert_product_rel"] = _rel(z, w)
    out["adi_splitting_error_rel"] = _rel(y, full)
    ok = bool(out["product_band_vs_operator_rel"] <= TOL_ROUND and out["sweeps_invert_product_rel"] <= 1e-10)
    return {"status": "pass" if ok else "fail", **out, "c": c}, {
        "h": dt, "criterion": "band product = operator product (<= 1e-12); the three sweeps invert the product "
                              "(<= 1e-10); the ADI splitting error is reported, not gated"}


def run_P4(cx, e):
    u, fl = cx.S.u, e["flux"]
    F = M.Flow(cx.S, u, fl)
    out = {}
    worst = 0.0
    for d in range(3):
        v = E.random_unit(u.shape, 8101 + d)
        v = v * (jnp.abs(u) + 1e-3 * jnp.max(jnp.abs(u), axis=(1, 2, 3), keepdims=True))   # field-scaled direction
        eps = 1e-6 * C._f(jnp.max(jnp.abs(u))) / C._f(jnp.max(jnp.abs(v)))
        Av = F.apply_Ad(v, d)
        if fl == "rus":
            lam = F.lam_faces(u, d)
            fd = (F.residual_d(u + eps * v, d, lam) - F.residual_d(u - eps * v, d, lam)) / (2 * eps)
            r = _rel(Av, fd)
            out["d%d" % d] = {"rel_l2": r, "eps": eps}
            worst = max(worst, r)
        else:
            a = d + 1

            def speeds(uu):
                _, (SL, Ss, SR) = F.hllc(uu, jnp.roll(uu, -1, a), d)
                return jnp.stack([jnp.sign(SL), jnp.sign(Ss), jnp.sign(SR)], 0)
            sp, sm = speeds(u + eps * v), speeds(u - eps * v)
            flip_face = jnp.any(sp != sm, axis=0)                          # face i+1/2
            flip_cell = flip_face | jnp.roll(flip_face, 1, d)
            fd = (F.residual_d(u + eps * v, d) - F.residual_d(u - eps * v, d)) / (2 * eps)
            scale = C._f(jnp.max(jnp.abs(Av)))
            cell = jnp.max(jnp.abs(Av - fd), axis=0) / scale
            cell_ok = jnp.where(flip_cell, 0.0, cell)
            m = C._f(jnp.max(cell_ok))
            out["d%d" % d] = {"max_cell_rel_excl_switch": m, "n_switch_cells": int(jnp.sum(flip_cell)),
                              "max_cell_rel_all": C._f(jnp.max(cell)), "eps": eps}
            worst = max(worst, m)
    return {"status": "pass" if worst <= 1e-7 else "fail", "max": worst, **out}, {
        "criterion": "Rusanov: rel-l2 of A_d v vs the frozen-speed central difference <= 1e-7; HLLC: per-cell "
                     "|A_d v - FD| / max|A_d v| <= 1e-7 excluding (and counting) wave-speed-switch cells (B3)"}


# ---------------------------------------------------------------------------------------------- unit costs
def run_BU(cx, e):
    ops, u, m, it = cx.ops, cx.S.u, int(e["h_mult"]), e["item"]
    dt = m * cx.S.h_rk3
    h, _ = cx.hist(m, 4)
    ops.un = h["un"]
    uP = 3.0 * h["un"] - 3.0 * h["un1"] + h["un2"]
    ops.uP = uP
    tf = cx.t_f
    row = {"status": "ok", "t_f_job_ms": tf}
    v5 = E.random_unit(u.shape, 8201)
    if it.startswith("heatlines_"):
        st = it.split("_")[1]
        r, _ = E.time_callable(lambda: M.HeatLines(ops.sc, h["un"], st).bands, ntimed=10)
        hl = M.HeatLines(ops.sc, h["un"], st)
        r2, _ = E.time_callable(lambda: [M.bt_factor_j(*M.band_to_blocks(M.poly_band(hl.bands[a], (1.0, -0.357), dt)))
                                         for a in range(3)], ntimed=10)
        row.update(build_ms=r["mean_ms"], build_over_t_f=r["mean_ms"] / tf, factor_linear_3dirs_ms=r2["mean_ms"],
                   factor_linear_3dirs_over_t_f=r2["mean_ms"] / tf)
    elif it.startswith("flow_"):
        fl = it.split("_")[1]
        r, _ = E.time_callable(lambda: M.Flow(cx.S, uP, fl).blocks, ntimed=10)
        F = M.Flow(cx.S, uP, fl)
        c = 0.375 * dt
        I5 = jnp.eye(5)
        r2, _ = E.time_callable(lambda: [M.bt_factor_j(-c * F.blocks[d][0], I5 - c * F.blocks[d][1], -c * F.blocks[d][2])
                                         for d in range(3)], ntimed=10)
        row.update(build_ms=r["mean_ms"], build_over_t_f=r["mean_ms"] / tf, factor_3dirs_ms=r2["mean_ms"],
                   factor_3dirs_over_t_f=r2["mean_ms"] / tf)
    else:
        parts = it.split("_")
        if parts[0] == "heatpart":
            Mo = M.M7(ops, cx.S, h["un"], uP, dt, "heat", heat=parts[1], stencil=parts[2])
            nf = len(Mo.factors)
        elif parts[0] == "flowpart":
            Mo = M.M7(ops, cx.S, h["un"], uP, dt, "flow", flux=parts[1])
            nf = None
        else:
            Mo = M.M7(ops, cx.S, h["un"], uP, dt, "full", heat=parts[1], stencil=parts[2], flux=parts[3])
            nf = len(Mo.factors)
        r, z = E.time_callable(lambda: Mo.apply(v5), ntimed=10)
        row.update(apply_ms=r["mean_ms"], apply_over_t_f=r["mean_ms"] / tf, build_times_s=Mo.times,
                   per_heat_factor_ms=(r["mean_ms"] / nf) if (nf and parts[0] == "heatpart") else None,
                   finite=bool(E.finite(z)))
        if not row["finite"]:
            row["status"] = "nonfinite"
    row["t_L_ms"], row["t_J_ms"] = cx.t_L, cx.t_J
    return row, {"h": dt, "timing": "E2 time_callable: 1 warm-up excluded, 10 timed calls, block_until_ready"}


# ---------------------------------------------------------------------------------------------- marching
def run_BMARCH(cx, e, P, one_step_fn):
    """40 scheme steps from a 3-level RK3 history; preconditioner rebuilt every `rebuild` steps; step error vs RK3
    marched to the same times (20 RK3 steps of h_RK3 per scheme step at 20x).  B9: finiteness guard every step."""
    ops, m, cfg, rb, nst = cx.ops, int(e["h_mult"]), e["cfg"], int(e["rebuild"]), int(e["nsteps"])
    dt = m * cx.S.h_rk3
    h0, info = cx.hist(m, 4)
    hist = {"un2": h0["un2"], "un1": h0["un1"], "un": h0["un"], "fn2": h0["fn2"], "fn1": h0["fn1"], "fn": h0["fn"]}
    uref = h0["un"]
    steps = []
    Mcached = None
    status = "ok"
    for k in range(nst):
        t0 = time.perf_counter()
        ops.un = hist["un"]
        sch = C.Scheme(ops, hist, dt)
        uP, _ = sch.predictor("ext3")
        fP = ops.f(uP)
        ops.uP = uP
        N4, _ = sch.toprung(uP, fP, "ext3")
        r = sch.rhs_horner(uP, fP, N4)
        tb = time.perf_counter()
        if Mcached is None or k % rb == 0:
            Mcached = C.Precond(ops, cfg, dt)
        tbuild = time.perf_counter() - tb
        tol = float(cfg["outer_tol"])
        eest = thr = None
        t_floor = 0.0
        if cfg.get("eta") is not None:                         # E5c Change B in the marched check (C4)
            import e5c_work as WC
            eest = C._f(C._norm(WC.top_partial(sch, N4)))
            tf0 = time.perf_counter()
            fl, _ = WC.floor_C5(sch, uP, fP, N4)               # diagnostic floor: excluded from the step time
            t_floor = time.perf_counter() - tf0
            thr = max(float(cfg["eta"]) * eest, fl)
            tol = thr / C._f(C._norm(r))
        delta, orec = C.K4.fgmres(sch.A_horner, Mcached.apply, r, restart=int(cfg["restart"]),
                                  tol=tol, maxiter=C.OUTER_MAXIT, wall_limit_s=C.OUTER_WALL, warmup=False)
        un1 = C.sync(C._add(uP, delta))
        fn1 = ops.f(un1)
        tstep = time.perf_counter() - t0 - t_floor
        for _ in range(m):
            uref = cx.rk3(uref, cx.S.h_rk3)
        uref = C.sync(uref)
        fin = bool(E.finite(un1))
        tr = C._f(C._norm(r - sch.A_horner(delta))) / C._f(C._norm(r)) if fin else None
        se = C.step_error(un1, uref) if fin else None
        steps.append({"step": k + 1, "k_outer": orec.get("its"), "outer_status": orec.get("status"), "true_residual": tr,
                      "t_step_ms": tstep * 1e3, "t_step_over_tf": tstep * 1e3 / cx.t_f, "rebuilt": k % rb == 0,
                      "t_build_ms": tbuild * 1e3, "step_error_rel": se["rel_l2"] if se else None,
                      "step_error_abs": se["abs_rms"] if se else None, "finite": fin, "e_est": eest,
                      "threshold_abs": thr})
        if not fin:
            status = "nonfinite"
            break
        hist = {"un2": hist["un1"], "un1": hist["un"], "un": un1, "fn2": hist["fn1"], "fn1": hist["fn"], "fn": fn1}
    first_bad = next((s["step"] for s in steps if not s["finite"]), None)
    return {"status": status, "steps": steps, "nonfinite_at_step": first_bad, "rebuild": rb, "n_steps_done": len(steps),
            "t_f_job_ms": cx.t_f}, {"cfg": cfg, "from": e.get("from"), "h": dt,
                                    "note": "first step timing includes compilation; error = global error vs RK3 at h_RK3"}
