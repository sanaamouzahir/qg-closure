"""E5e worker entries on the E5d scheme (called from E5's e5_worker with its Ctx `cx`).  Imports jax -> Slurm only.

  S1  long marches (300 steps) at 20x and 30x (D16), per-step norms, |delta|, e_est, k, error vs RK3 (+ the RK3
      reference estimate h vs h/2, F3), decorrelation-insensitive diagnostics for both runs (F4), flags
  S2  convergence: single steps and 20-step marches at dt = h_RK3 x (1, 2, 5, 20, 30) (D16); refined RK3 reference for
      m <= 5 (F3), RK3 at h_RK3 with its h/2 estimate otherwise; observed orders, error constants
  S3  largest stable step: 100-step marches at 20, 30, 40, 60, 80 (stop at the first unstable multiple), first
      instability field and location (F4)
  OM  40-step marches on H1, B2, KH at 64^3, 20x: O2 initial guess, O3 GCRO-DR recycling, O4 rebuild frequency
  D1  the two full JVPs at u^P at 128^3: sequential / batched (previous-step stand-in) / jax.linearize
  D3  stored-vector memory per outer solver and restart at 128^3 (analytic) + process peak
"""
import time

import numpy as np

import e5d_scheme as D
import e5d_work as DW
import e5_core as C
import jax
import jax.numpy as jnp

E = C.E
F5_CFG = {"prec": "M8a", "stencil": "H4", "flux": "rus", "restart": 10, "outer": "fgmres", "eta": 0.1, "tol": None}


def _n(x):
    return C._f(C._norm(x))


# ---------------------------------------------------------------------------------------------- diagnostics (F4)
def make_diag(S):
    eos = S.case["material_properties"]["equation_of_state"]
    g = float(eos["specific_heat_ratio"])
    dom = S.case["domain"]
    dx = [(float(dom[a]["range"][1]) - float(dom[a]["range"][0])) / int(dom[a]["cells"]) for a in ("x", "y", "z")]
    dV = dx[0] * dx[1] * dx[2]

    def d(u):
        rho = u[0]
        v = u[1:4] / rho
        ke = 0.5 * rho * jnp.sum(v ** 2, axis=0)
        p = (g - 1.0) * (u[4] - ke)
        c = jnp.sqrt(jnp.maximum(g * p / rho, 0.0))

        def ddx(f, a):
            return (jnp.roll(f, -1, a) - jnp.roll(f, 1, a)) / (2.0 * dx[a])
        wx = ddx(v[2], 1) - ddx(v[1], 2)
        wy = ddx(v[0], 2) - ddx(v[2], 0)
        wz = ddx(v[1], 0) - ddx(v[0], 1)
        return jnp.stack([jnp.sqrt(jnp.vdot(u, u)), jnp.sum(ke) * dV, jnp.sum(u[4] - ke) * dV,
                          jnp.sum(wx ** 2 + wy ** 2 + wz ** 2) * dV, jnp.max(jnp.sqrt(jnp.sum(v ** 2, axis=0)) / c),
                          jnp.min(p), jnp.min(rho)])
    dj = jax.jit(d)
    names = ("norm_u", "kinetic", "internal", "enstrophy", "max_mach", "min_p", "min_rho")
    return lambda u: dict(zip(names, [float(x) for x in np.asarray(dj(u))]))


def _cfg_for(cx, e):
    return dict(e.get("cfg") or F5_CFG)


def _first_bad(u):
    a = np.asarray(u)
    bad = ~np.isfinite(a)
    if bad.any():
        idx = np.argwhere(bad)[0]
        return {"kind": "nonfinite", "field": int(idx[0]), "cell": [int(i) for i in idx[1:]]}
    return None


def _maxloc(x):
    a = np.abs(np.asarray(x))
    idx = np.unravel_index(int(np.nanargmax(a)), a.shape)
    return {"field": int(idx[0]), "cell": [int(i) for i in idx[1:]], "value": float(np.asarray(x)[idx])}


def march(cx, m, cfg, nsteps, record_every=1, ref_half_every=10, stop_unstable=False, guess=None, recycle_k=None,
          rebuild=1):
    """Generic E5d march from the RK3 2-level history at multiple m; returns (steps, summary)."""
    ops = cx.ops
    diag = make_diag(cx.S)
    h0, _ = cx.hist(m, 4)
    hist = {"un1": h0["un1"], "un": h0["un"], "fn1": h0["fn1"], "fn": h0["fn"]}
    uref, uref_h = h0["un"], h0["un"]
    u0ref = h0["un"]
    d0 = diag(h0["un"])
    steps, status, first_flag, unstable = [], "ok", None, None
    dprev = dprev2 = None
    rec = None
    if recycle_k:
        import e5e_krylov as KE
        rec = KE.Recycle(recycle_k)
    Mkeep = None
    for k in range(nsteps):
        d0g = None
        if guess == "extrap" and dprev is not None and dprev2 is not None:
            d0g = 2.0 * dprev - dprev2
        Mpre = Mkeep if (rebuild > 1 and Mkeep is not None and k % rebuild != 0) else None
        (un1, fn1, uP, r, delta, sch, rg, N4, S, ), info = D.one_step_d(cx, m, cfg, hist=dict(hist, uref=uref),
                                                                        delta0=d0g, recycle=rec, Mprebuilt=Mpre)
        if rebuild > 1 and (Mkeep is None or k % rebuild == 0):
            Mkeep = info["M"]
        for _ in range(m):
            uref = cx.rk3(uref, cx.S.h_rk3)
        uref = C.sync(uref)
        est = None
        if ref_half_every:
            for _ in range(2 * m):
                uref_h = cx.rk3(uref_h, cx.S.h_rk3 / 2)
            if (k + 1) % ref_half_every == 0:
                est = _n(C.sync(uref_h) - uref)
        fin = bool(E.finite(un1))
        row = {"step": k + 1, "k_outer": info["outer"].get("its"), "outer_status": info["outer"].get("status"),
               "t_step_over_tf": info["t_step_s"] * 1e3 / cx.t_f, "e_est_P": info["e_est_P"], "finite": fin,
               "delta_norm": _n(delta) if fin else None, "rk3_ref_estimate_abs_l2": est}
        if fin:
            err = _n(un1 - uref)
            var = _n(uref - u0ref)
            row.update(norm_u=_n(un1), err_abs_l2=err, err_rel=err / _n(uref), rk3_variation=var,
                       diag=diag(un1), diag_rk3=diag(uref))
            if first_flag is None and var > 0 and err > var:
                first_flag = k + 1
            if stop_unstable:
                dg = row["diag"]
                if dg["norm_u"] > 10 * d0["norm_u"] or dg["max_mach"] > 10 * max(d0["max_mach"], 1e-12) or \
                        dg["min_rho"] <= 0 or dg["min_p"] <= 0:
                    unstable = {"step": k + 1, "reason": "diagnostic blow-up", "max_abs_delta": _maxloc(delta), "diag": dg}
        solve_failed = info["outer"].get("status") != "ok"
        if (k + 1) % record_every == 0 or not fin or unstable or solve_failed:
            steps.append(row)
        if solve_failed and fin and not unstable:              # bounded cost: the march ends at a failed solve
            status = "solve_failed"
            unstable = {"step": k + 1, "reason": "outer solve not converged (%s)" % info["outer"].get("status"),
                        "true_final_residual": info["outer"].get("true_final_residual")}
            break
        if not fin:
            status = "nonfinite"
            unstable = {"step": k + 1, "reason": "nonfinite", "first_nonfinite": _first_bad(un1)}
            break
        if unstable:
            status = "unstable"
            break
        dprev2, dprev = dprev, delta
        hist = {"un1": hist["un"], "un": un1, "fn1": hist["fn"], "fn": fn1}
    summ = {"status": status, "n_steps_done": len(steps) if record_every == 1 else k + 1, "first_err_gt_variation": first_flag,
            "instability": unstable, "diag0": d0}
    return steps, summ


def run_S1(cx, e):
    m, cfg = int(e["h_mult"]), _cfg_for(cx, e)
    steps, summ = march(cx, m, cfg, int(e.get("nsteps", 300)))
    return {"status": "ok" if summ["status"] == "ok" else summ["status"], "summary": summ, "steps": steps,
            "cfg_used": D.d_cfg_name(cfg), "t_f_job_ms": cx.t_f}, {
        "flags": "first_err_gt_variation = first step where ||u - u_RK3|| exceeds ||u_RK3(t) - u_RK3(t0)||; nonfinite "
                 "stops the run (F4 diagnostics for both runs per step)", "F5_default_used": e.get("cfg") is None}


def run_S2(cx, e):
    cfg = dict(_cfg_for(cx, e), eta=None, tol=1e-12)
    mults = (1, 2, 5, 20, 30)
    single, marched = {}, {}
    for m in mults:
        if m <= 5:
            h, est = DW.refined_history(cx, m)
            refname = "RK3 h/8 Richardson (F3)"
        else:
            h, _ = cx.hist(m, 4)
            est = DW.rk3_ref_estimate(cx, m)
            refname = "RK3 at h_RK3 (estimate h vs h/2 attached)"
        (un1, *_), info = D.one_step_d(cx, m, cfg, hist=h)
        single[m] = {"err_abs_l2": _n(un1 - h["uref"]), "err_rel": _n(un1 - h["uref"]) / _n(h["uref"]),
                     "outer_status": info["outer"].get("status"), "reference": refname, "ref_estimate": est}
        # 20-step march; reference RK3 at h_RK3/8 (Richardson) for m <= 5, else RK3 at h_RK3 with its h/2 estimate
        hist = {"un1": h["un1"], "un": h["un"], "fn1": h["fn1"], "fn": h["fn"]}
        sub = 8 if m <= 5 else 1
        uf, uc = h["un"], h["un"]
        st = "ok"
        for k in range(20):
            (un1, fn1, *_), inf = D.one_step_d(cx, m, cfg, hist=dict(hist, uref=h["uref"]))
            for _ in range(m * sub):
                uf = cx.rk3(uf, cx.S.h_rk3 / sub)
            for _ in range(m * max(sub // 2, 1) * (1 if sub > 1 else 2)):
                uc = cx.rk3(uc, cx.S.h_rk3 / (sub // 2 if sub > 1 else 2))
            if not E.finite(un1):
                st = "nonfinite"
                break
            hist = {"un1": hist["un"], "un": un1, "fn1": hist["fn"], "fn": fn1}
        uf, uc = C.sync(uf), C.sync(uc)
        if sub > 1:
            uref = uf + (uf - uc) / 7.0
            rest = _n(uref - uf)
        else:
            uref = uf
            rest = _n(uc - uf)
        marched[m] = {"err_abs_l2": _n(hist["un"] - uref) if st == "ok" else None, "status": st,
                      "ref_estimate_abs_l2": rest, "reference": refname}
    def orders(dct):
        ms = [m for m in mults if dct[m].get("err_abs_l2")]
        return {"%d->%d" % (a, b): float(np.log(dct[b]["err_abs_l2"] / dct[a]["err_abs_l2"]) / np.log(b / a))
                for a, b in zip(ms[:-1], ms[1:])}
    h1 = cx.S.h_rk3
    const = {m: {"single_err_over_dt5": single[m]["err_abs_l2"] / (m * h1) ** 5,
                 "march_err_over_dt4": (marched[m]["err_abs_l2"] / (m * h1) ** 4) if marched[m]["err_abs_l2"] else None}
             for m in mults}
    return {"status": "ok", "single": single, "marched": marched, "orders_single": orders(single),
            "orders_marched": orders(marched), "error_constants": const, "cfg_used": D.d_cfg_name(cfg),
            "t_f_job_ms": cx.t_f}, {"solve": "tol 1e-12 (time error isolated)"}


def run_S3(cx, e):
    cfg = _cfg_for(cx, e)
    ladder = (20, 30, 40, 60, 80)
    res, last_stable = {}, None
    for m in ladder:
        steps, summ = march(cx, m, cfg, 100, record_every=10, stop_unstable=True)
        res[m] = {"summary": summ, "steps_sampled": steps}
        if summ["status"] == "ok":
            last_stable = m
        else:
            break
    return {"status": "ok", "last_stable_multiple": last_stable, "ladder": res, "cfg_used": D.d_cfg_name(cfg),
            "t_f_job_ms": cx.t_f}, {"rule": "stop at the first multiple whose 100-step march is non-finite or shows a "
                                            "diagnostic blow-up (||u|| or max Mach > 10x initial, rho or p <= 0)"}


def run_OM(cx, e):
    cfg = _cfg_for(cx, e)
    var = e["variant"]
    kw = {}
    if var == "guess0":
        pass
    elif var == "guess_extrap":
        kw["guess"] = "extrap"
    elif var.startswith("gcrodr"):
        kcyc = int(var[len("gcrodr"):])
        cfg = dict(cfg, outer="gcrodr", restart=10, k=kcyc)
        kw["recycle_k"] = kcyc
    elif var.startswith("rebuild"):
        kw["rebuild"] = int(var[len("rebuild"):])
    steps, summ = march(cx, int(e["h_mult"]), cfg, 40, ref_half_every=10, **kw)
    vec_gb = int(np.prod(cx.S.u.shape)) * 8 / 1e9
    return {"status": "ok" if summ["status"] == "ok" else summ["status"], "variant": var, "summary": summ,
            "steps": steps, "k_per_step": [s["k_outer"] for s in steps], "cfg_used": D.d_cfg_name(cfg),
            "extra_memory_GB": (2 * kw.get("recycle_k", 0) * vec_gb) if kw.get("recycle_k") else
            (vec_gb if kw.get("guess") else 0.0), "t_f_job_ms": cx.t_f}, {"marches": "40 steps, 20x"}


def run_D1(cx, e):
    m = int(e["h_mult"])
    ops = cx.ops
    out = {}
    h, _ = cx.hist(m, 4)
    dt = m * cx.S.h_rk3
    ops.un = h["un"]
    sch = D.Scheme2(ops, h, dt)
    uP = sch.predictor()
    fP = C.sync(ops.f(uP))
    ops.uP = uP
    fC = ops.RC.f
    jv = ops._jC

    def seq():
        g = jv(uP, fP)
        Nd = g - ops.L(fP)
        rg = sch.rungs(uP, fP, Nd)
        return jv(uP, rg["u4"])
    r_a, _ = E.time_callable(seq, ntimed=10)
    out["a_sequential_ms"] = r_a["mean_ms"]
    # (b) batched with a stand-in u4 from the previous step's slope: previous step = the step that produced u_n
    hp = {"un1": h["un2"], "un": h["un1"], "fn1": h["fn2"], "fn": h["fn1"]}
    schp = D.Scheme2(ops, hp, dt)
    uPp = schp.predictor()
    fPp = ops.f(uPp)
    Ndp = jv(uPp, fPp) - ops.L(fPp)
    rg_stand = sch.rungs(uP, fP, Ndp)
    bj = jax.jit(lambda u, V: jax.vmap(lambda v: jax.jvp(fC, (u,), (v,))[1])(V))
    Vs = jnp.stack([fP, rg_stand["u4"]])
    try:
        r_b, outb = E.time_callable(lambda: bj(uP, Vs), ntimed=10)
        out["b_batched_ms"] = r_b["mean_ms"]
        g_b, Ju4s = outb[0], outb[1]
        cfg = dict(F5_CFG, eta=None, tol=1e-12)
        (u_ok, *_), _ = D.one_step_d(cx, m, cfg)
        N4s = Ju4s - ops.L(rg_stand["u4"])
        Ndb = g_b - ops.L(fP)
        rg_b = sch.rungs(uP, fP, Ndb)
        (u_st, *_), _ = D.one_step_d(cx, m, cfg, R=(N4s - (sch.J(rg_b["u4"]) - ops.L(rg_b["u4"]))))
        out["b_step_error_exact_rel"] = _n(u_ok - h["uref"]) / _n(h["uref"])
        out["b_step_error_standin_rel"] = _n(u_st - h["uref"]) / _n(h["uref"])
    except Exception as ex:
        out["b_status"] = E.classify(ex)
        out["b_error"] = E.short_error(ex)
    try:
        lin = jax.jit(lambda u: jax.linearize(fC, u)[1])

        def lin_two():
            fl = jax.linearize(fC, uP)[1]
            g = fl(fP)
            Nd = g - ops.L(fP)
            rg = sch.rungs(uP, fP, Nd)
            return fl(rg["u4"])
        r_c, _ = E.time_callable(lin_two, ntimed=5)
        out["c_linearize_two_applications_ms"] = r_c["mean_ms"]
    except Exception as ex:
        out["c_status"] = E.classify(ex)
        out["c_error"] = E.short_error(ex)
    out.update(t_f_job_ms=cx.t_f, t_J_ms=cx.t_J, peak_GB=(E.peak_bytes() or 0) / 1e9)
    return {"status": "ok", **out}, {"note": "(b) u4 from the previous step's slope as the stand-in for the batched "
                                             "call; its step-error effect via the exact solve with N4 replaced"}


def run_D3(cx, e):
    vec_gb = int(np.prod(cx.S.u.shape)) * 8 / 1e9
    tab = {}
    for name, nvec in (("fgmres10", 21), ("fgmres20", 41), ("gcr10", 20), ("bicgstab", 7),
                       ("gcrodr10k2", (10 - 2 + 1) + 4 + 2), ("gcrodr10k5", (10 - 5 + 1) + 10 + 5)):
        tab[name] = {"stored_vectors": nvec, "GB": nvec * vec_gb}
    return {"status": "ok", "vector_GB": vec_gb, "stored": tab, "process_peak_GB": (E.peak_bytes() or 0) / 1e9}, {
        "note": "analytic stored vectors (FGMRES: V m+1 + Z m; GCR: 2m; GCRO-DR: m-k+1 + U,C 2k + k carried; "
                "BiCGStab: 7); measured peaks are in the O1 128^3 rows (process-cumulative)"}


def run_SMK(cx, e):
    """ORCD-side smoke check of one code path (laptop independence, E5 I17): runs it at minimal size; pass = no
    exception.  Gates the stages that use the path."""
    t = e["target"]
    c = dict(F5_CFG)
    if t == "march":
        steps, summ = march(cx, 20, c, 2, ref_half_every=1)
        out = {"summary_status": summ["status"]}
    elif t == "march_variants":
        out = {}
        for nm, kw, cc in (("extrap", {"guess": "extrap"}, c), ("rebuild2", {"rebuild": 2}, c),
                           ("gcrodr2", {"recycle_k": 2}, dict(c, outer="gcrodr", restart=10, k=2))):
            steps, summ = march(cx, 20, cc, 3, ref_half_every=0, **kw)
            out[nm] = summ["status"]
    elif t == "D1":
        row, _ = run_D1(cx, {"h_mult": 20})
        out = {k: row.get(k) for k in ("a_sequential_ms", "b_batched_ms", "c_linearize_two_applications_ms")}
    elif t == "D3":
        row, _ = run_D3(cx, {})
        out = {"vector_GB": row["vector_GB"]}
    elif t == "S2":
        out = {}
        for m in (1, 20):
            h, _ = (DW.refined_history(cx, m) if m <= 5 else cx.hist(m, 4))
            (u1, *_), inf = D.one_step_d(cx, m, dict(c, eta=None, tol=1e-12), hist=h)
            out["x%d" % m] = bool(E.finite(u1))
    else:
        raise KeyError(t)
    return {"status": "pass", "target": t, "detail": out}, {"rule": "pass = ran without exception at minimal size"}
