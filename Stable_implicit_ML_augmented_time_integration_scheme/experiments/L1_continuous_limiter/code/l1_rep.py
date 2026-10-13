"""L1 replay driver (laptop, CPU, float64).  One fresh process per (job, replay, arm).

Replays (spec section 3):
  B12  blast 64^3, 1x (dt = h_RK3), step 12   -- E30 blast configuration (pe_pfloor, T-form 6c, arm b = chord rebuilt every
                                                 pass, E1 + guard 1e-2, band), LINEAR upwind-5 f (E26 LinState)
  x20  weak heater 128^3, 20x, step 122       -- O2-31 configuration (running weights, E26 arm g, guard 1e-3, band)
  x10  weak heater 128^3, 10x, step 198       -- idem
Arms (one change each vs base): base | frozen (= the recorded s2gfz arm: stall2g + union-mask freeze, O2-34 / E.14) |
  c2_005, c2_01, c2_02 (continuous limiter, C2 smootherstep, delta 0.05 / 0.1 / 0.2) | c1_01 (C1, delta 0.1).

Jobs:
  python l1_rep.py save B12              march the blast 1x cell from t0 and save the full history entering step 12
  python l1_rep.py rep <replay> <arm>    one step from the saved history, instrumented (spec section 4)
  python l1_rep.py rk3 <replay> <arm>    RK3 at h_RK3/4 over one dt from u_n with the arm's f (base = hard limiter)
  python l1_rep.py rk3end <replay> <arm> the same RK3 continued to the window end (weak heater, information)
"""
import json
import math
import os
import sys
import time

import l1_common as C

REPLAYS = {"B12": {"case": "B2_64", "M": 1, "j": 12, "blast": True, "arm": "b", "fam": "B2", "c": 1e-2},
           "x20": {"case": "Q1a_128", "M": 20, "j": 122, "blast": False, "arm": "g", "fam": "Q1a", "c": 1e-3,
                   "otag": "x20"},
           "x10": {"case": "Q1a_128", "M": 10, "j": 198, "blast": False, "arm": "g", "fam": "Q1a", "c": 1e-3,
                   "otag": "x10"}}
ARMS = {"base": ("hard", "C2", 0.1), "frozen": ("hard", "C2", 0.1), "base_rh": ("hard", "C2", 0.1),
        "c2_005": ("cont", "C2", 0.05), "c2_01": ("cont", "C2", 0.1), "c2_02": ("cont", "C2", 0.2),
        "c1_01": ("cont", "C1", 0.1)}
HKEYS = ("un2", "fn2", "un1", "fn1", "un", "fn")


def hist_path(rp):
    r = REPLAYS[rp]
    if r["blast"]:
        return os.path.join(C.DATA, "scratch", "hist_B2_64_x1_j12.npz")
    return os.path.join(C.POOL, "E27", "O2", "stall", "hist_Q1a_128_%s_j%d.npz" % (r["otag"], r["j"]))


def setup(rp, arm, tag):
    r = REPLAYS[rp]
    kind, S, delta = ARMS[arm]
    Z, F, S2, OG, O, GB, E30 = C.bootstrap(tag, r["blast"], mode_kind=kind, S=S, delta=delta, tag=tag)
    Z.ORIG.setdefault("E1Rule", F.E1Rule)
    GB.install(F, Z.CASES[r["case"]]["fam"], band=True)
    assert GB.GUARD["c"] == r["c"] and GB.BAND["on"] and GB.BAND["gcro_patched"], (GB.GUARD, GB.BAND)
    cx = Z.make_ctx(r["case"])
    if getattr(Z.L, "jnp", None) is None:          # E17 make_counted resolves jnp through its module global
        Z.L.jnp = Z.jnp
    O._capture()
    info = None
    if r["blast"]:
        info = O.install_set(OG.config()["set"])
        assert OG.config()["set"] == "pe_pfloor"
        hf = OG.heat_form_install()
        assert hf == "T", hf
    return Z, F, S2, OG, O, GB, cx, info


def load_hist(rp):
    import numpy as np
    import jax.numpy as jnp
    p = hist_path(rp)
    z = np.load(p)
    meta = json.load(open(p + ".json"))
    hist = {k: jnp.asarray(z[k]) for k in HKEYS if k in z.files}
    mem = {"q": [jnp.asarray(z["q%d" % i]) for i in range(meta["nq"])]} if meta["nq"] else {}
    return hist, mem, meta


def reeval_history(cx, Z, hist, mem):
    """The replay history's f-values with THIS process's f (states u unchanged): f_{n-2}, f_{n-1}, f_n and the slope
    memory q = [Jf(u_{n-1}), Jf(u_n)], Jf(u) = (f(u + e f(u)) - f(u)) / e, e = EPS_C (1 + |u|) / |f(u)| (the production
    formula, e10_reuse.StepR.geval_diag / Geval).  The saved history came from a HARD-limiter march: replaying a
    continuous arm with it mixes two f's (f_n hard inside every chord product (f(u_n + e v) - f_n)/e).  Returns the new
    history, memory, and the relative change of every replaced array (a control: ~1e-12 for the hard f on CPU vs the
    GPU-stored values)."""
    import jax.numpy as jnp
    S6, F = Z.S6, Z.F
    f = cx.ops._f
    nrm = lambda a: S6.f_(S6._n2(a))
    out, rel = dict(hist), {}
    for uk, fk in (("un2", "fn2"), ("un1", "fn1"), ("un", "fn")):
        if uk in hist:
            fv = S6.sync(f(hist[uk]))
            rel[fk] = float(nrm(fv - hist[fk]) / nrm(hist[fk]))
            out[fk] = fv
    mem2 = dict(mem)
    if mem.get("q"):
        q = []
        srcs = [("un1", "fn1"), ("un", "fn")][-len(mem["q"]):]
        for (uk, fk), q_old in zip(srcs, mem["q"]):
            u, fu = out[uk], out[fk]
            e = F.R.S8.EPS_C * (1.0 + nrm(u)) / nrm(fu)
            qn = S6.sync((f(u + e * fu) - fu) / e)
            rel["q_%s" % uk] = float(nrm(qn - jnp.asarray(q_old)) / nrm(jnp.asarray(q_old)))
            q.append(qn)
        mem2["q"] = q
    return out, mem2, rel


# ------------------------------------------------------------------------------------------------ stats f
def make_stats_fn(cx, Z):
    """Diagnostic f (own trace, MODE stats): returns per-call scalars of the limiter on that state:
    n_theta_lt1, sum(1-theta), n_theta0, n_hard (m < 0, the hard limiter's decision), and the flux-limiter sum."""
    import jax
    import jax.numpy as jnp
    fc = Z.L.make_counted(cx.ops.RC)

    def stats(u):
        C.CAP.clear()
        C.MODE["stats"] = True
        try:
            out, cnt = fc(u)
            th = [C.CAP[k]["theta"] for k in sorted(C.CAP)]
            mm = [C.CAP[k]["m"] for k in sorted(C.CAP)]
        finally:
            C.MODE["stats"] = False
        s = jnp.stack([sum(jnp.sum(t < 1.0) for t in th).astype(out.dtype),
                       sum(jnp.sum(1.0 - t) for t in th),
                       sum(jnp.sum(t <= 0.0) for t in th).astype(out.dtype),
                       sum(jnp.sum(m < 0.0) for m in mm).astype(out.dtype),
                       cnt[0], cnt[1]])
        return s
    return jax.jit(stats)


def make_mode_f(cx, Z, kind, S="C2", delta=0.1):
    """A jitted counted f traced with the given limiter mode (restored afterwards)."""
    import jax
    fc = jax.jit(Z.L.make_counted(cx.ops.RC))
    old = dict(C.MODE)

    def f(u):
        C.MODE.update(kind=kind, S=S, delta=float(delta), stats=False)
        try:
            return fc(u)[0]
        finally:
            C.MODE.update(old)
    return f


# ------------------------------------------------------------------------------------------------ jobs
def job_save(rp):
    """Blast only: the recorded march (E30 VAR base = o1_gate.run_var 'base' = run_new_gate) from t0; the history
    entering step 12 is saved (o2_stall.run_save logic, path in L1 data/scratch); the march's own steps are recorded."""
    import numpy as np
    r = REPLAYS[rp]
    assert r["blast"]
    tag = "save_%s" % rp
    Z, F, S2, OG, O, GB, cx, info = setup(rp, "base", tag)
    saved = {}
    base_run_step = F.run_step
    jt = r["j"]

    def run_step(cls, cap, cx_, hist, dt, cfg, vcfg, mem, e_hist, j, M_, arm_):
        if j == jt and not saved:
            p = hist_path(rp)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            arr = {k: np.asarray(v) for k, v in hist.items() if k in HKEYS}
            q = mem.get("q") or []
            for i, x in enumerate(q):
                arr["q%d" % i] = np.asarray(x)
            np.savez(p + ".tmp.npz", **arr)
            os.replace(p + ".tmp.npz", p)
            json.dump({"j": j, "e_hist": list(e_hist), "nq": len(q), "dt": dt, "M": M_}, open(p + ".json", "w"))
            saved["ok"] = True
        return base_run_step(cls, cap, cx_, hist, dt, cfg, vcfg, mem, e_hist, j, M_, arm_)
    F.run_step = run_step
    t0 = time.time()
    row = Z.run_new(cx, r["case"], r["M"], r["arm"], "SAVE|%s|x%d" % (r["case"], r["M"]))
    F.run_step = base_run_step
    ss = row.get("steps") or []
    keep = ("j", "stop_fired", "passes", "G0", "G_norms_true", "d_per_pass", "inner_its_per_pass", "n_f", "e_raw_final",
            "failed", "err")
    res = {"status": row.get("status"), "saved": bool(saved.get("ok")), "set_info": info, "wall_s": time.time() - t0,
           "steps": [{k: s.get(k) for k in keep} for s in ss], "start": row.get("start")}
    rec = json.load(open(os.path.join(C.EXP, "E30_case_breadth", "results", "VAR", "entries",
                                      "VAR__B2_64__x1__base.json")))["row"]
    cmp_ = []
    for a, b in zip(ss, rec["steps"]):
        ga, gb = a.get("G_norms_true") or [], b.get("G_norms_true") or []
        same_len = len(ga) == len(gb)
        rel = max([abs(x - y) / abs(y) for x, y in zip(ga, gb) if y] or [None]) if same_len else None
        cmp_.append({"j": a.get("j"), "passes": [a.get("passes"), b.get("passes")],
                     "stop": [a.get("stop_fired"), b.get("stop_fired")], "G_bitwise": ga == gb,
                     "G_max_rel_diff": rel})
    res["vs_recorded_VAR_base"] = cmp_
    C.atomic_json(os.path.join(C.RESULTS, "runs", tag, "result.json"), res)
    C.log("SAVE done: %s" % json.dumps(cmp_[-3:]))


def job_rep(rp, arm):
    import numpy as np
    import jax
    import jax.numpy as jnp
    r = REPLAYS[rp]
    tag = "rep_%s_%s" % (rp, arm)
    Z, F, S2, OG, O, GB, cx, info = setup(rp, arm, tag)
    import o1_frozen as FR
    if getattr(Z.L, "jnp", None) is None:
        Z.L.jnp = Z.jnp
    fns = FR.install(cx.ops.RC, Z.L.make_counted)
    st_test = FR.selftest(fns, cx.ops._f, cx.S.u)
    S2.REPCTX["fns"] = fns
    S2.INS.update(iter=[], prev=None, last_change=None)
    S2.INS["pass"] = []
    S2.install_instruments(cx, fns)
    f_prod = cx.ops._f
    S2.FZ2.update(fns=fns, f_true=f_prod, cx=cx, masks=None, n_frozen=0, armed_at_pass=None)
    S2.install_arm("s2gfz" if arm == "frozen" else "base")
    # per-f-call limiter statistics (diagnostic trace; production f output returned untouched)
    calls = []
    sfn = make_stats_fn(cx, Z) if arm != "frozen" else None
    if sfn is not None:
        def f_logged(u):
            out = f_prod(u)
            if not isinstance(u, jax.core.Tracer):
                out.block_until_ready()
                s = sfn(u)
                calls.append([float(x) for x in np.asarray(s)])
            return out
        cx.ops._f = f_logged
        S2.FZ2["f_true"] = f_logged
    # capture the RHS F and the iterates of every true residual, and the kept Krylov space of the last solve
    R = F.R
    cap = {"F": None, "iters": [], "kept": None}
    g_inst = R.StepR.geval_cat

    def geval_cat(self, u, Fv):
        cap["F"] = Fv
        cap["iters"].append(np.asarray(u))
        return g_inst(self, u, Fv)
    R.StepR.geval_cat = geval_cat
    G1 = R.GCRO

    class GCROk(G1):
        def solve(self, b, kept):
            out = G1.solve(self, b, kept)
            cap["kept"] = kept
            return out
    R.GCRO = GCROk
    hist, mem, meta = load_hist(rp)
    rh = None
    if arm == "base_rh" or ARMS[arm][0] == "cont":       # one change to f includes the f-values of the history
        hist, mem, rh = reeval_history(cx, Z, hist, mem)
        calls.clear()
        C.log("history re-evaluated with this arm's f: %s" % rh)
    conf = F.arm_conf(r["case"], r["arm"])
    cls, capd = F.make_e15_class(r["case"], F.class_arm(r["arm"]))
    cfg = F.P.cfg(F.P.NEW, tau_in=conf["tau_in"])
    vcfg = {"items": conf["items"], "rec": None}
    dt = r["M"] * cx.S.h_rk3
    t1 = time.time()
    out = F.run_step(cls, capd, cx, hist, dt, cfg, vcfg, dict(mem), list(meta["e_hist"]), r["j"], r["M"], r["arm"])
    wall = time.time() - t1
    u_fin, rec, st = out[0], out[5], out[6]
    summ = S2.step_summary(rec)
    res = {"replay": rp, "arm": arm, "mode": dict(C.MODE), "frozen_selftest": st_test, "set_info": info,
           "step": summ, "iters_hard_instrument": list(S2.INS["iter"]), "gcro": list(S2.INS["pass"]),
           "e1_log": rec.get("e1_log"), "f_call_stats": calls,
           "f_call_stats_cols": ["n_theta_lt1", "sum_1_minus_theta", "n_theta0", "n_hard_m_lt_0",
                                 "jaxfluids_interp_counter", "flux_limiter_sum"],
           "wall_s_incl_compile": wall, "accepted": not rec.get("failed"), "history_reevaluated": rh}
    if arm == "frozen":
        ft = f_prod(u_fin)
        ff = fns["app"](u_fin, S2.FZ2["masks"])[0] if S2.FZ2["masks"] is not None else ft
        res["freeze"] = {"armed_at_pass": S2.FZ2["armed_at_pass"], "n_frozen_calls": S2.FZ2["n_frozen"],
                         "unfrozen_check_rel": float(jnp.sqrt(jnp.sum((ft - ff) ** 2)) / jnp.sqrt(jnp.sum(ft ** 2)))}
        cx.ops._f = f_prod
    # ---- post-step diagnostics (all diagnostic f calls; never the step path)
    w = st.norm.w
    nrm = lambda a: float(jnp.sqrt(jnp.sum(a * a)))
    f_hard = make_mode_f(cx, Z, "hard")
    f_arm = (lambda u: fns["app"](u, S2.FZ2["masks"])[0]) if (arm == "frozen" and S2.FZ2["masks"] is not None) \
        else f_prod
    Fv = cap["F"]
    post = {}
    # (a) residual of the final state: arm f (consistency with the recorded last |G|) and hard-limiter f (true residual)
    for name, ff in (("arm", f_arm), ("hard", f_hard)):
        cx.ops._f = ff
        G, _ = st.geval_diag(u_fin, Fv)
        post["G_final_%s_l2w" % name] = nrm(G * w)
        post["G_final_%s_l2" % name] = nrm(G)
    cx.ops._f = f_prod
    g0 = summ.get("G0")
    post["G0"] = g0
    gl = (summ.get("G_norms_true") or [None])[-1]
    post["G_last_recorded"] = gl
    fh, fa = f_hard(u_fin), f_arm(u_fin)
    post["f_hard_vs_f_arm_rel_at_final"] = nrm(fh - fa) / nrm(fh)
    # which G norm the rule uses: the one that reproduces the recorded last |G|
    for k in ("l2w", "l2"):
        v = post["G_final_arm_%s" % k]
        if gl and abs(v / gl - 1.0) < 1e-6:
            post["rule_norm"] = k
            post["G_final_hard_over_G0"] = post["G_final_hard_%s" % k] / g0
            post["G_final_arm_over_G0"] = v / g0
    # (b) FD-product consistency at the final state (fdacc2 protocol: one-sided at EPS_C vs 4th-order central at EPS_C,
    #     self-check at 10 EPS_C), arm f; directions: 2 kept (oldest, newest), 1 random, + the last Newton update
    eps_c = float(F.R.S8.EPS_C)
    rs = np.random.RandomState(4321)
    zr = jnp.asarray(rs.randn(*u_fin.shape))
    kept = cap["kept"]

    def fd_set(un_, fn_):
        unl2 = nrm(un_)

        def e_of(v, c):
            return c * (1.0 + unl2) / nrm(v)

        def ref4(v, c):
            e = e_of(v, c)
            return (-f_arm(un_ + 2 * e * v) + 8 * f_arm(un_ + e * v) - 8 * f_arm(un_ - e * v)
                    + f_arm(un_ - 2 * e * v)) / (12 * e)
        dirs = []
        if kept is not None and kept.n:
            dirs += [("kept_first", kept.U[0] / w), ("kept_last", kept.U[kept.n - 1] / w)]
        dirs.append(("random", (zr / nrm(zr)) / w))
        if len(cap["iters"]) >= 2:
            d = jnp.asarray(cap["iters"][-1] - cap["iters"][-2])
            if nrm(d) > 0:
                dirs.append(("last_newton_update", d))
        out_ = []
        for name, v in dirs:
            r7, r6 = ref4(v, eps_c), ref4(v, 10 * eps_c)
            rn = max(nrm(r7), 1e-300)
            e = e_of(v, eps_c)
            one = (f_arm(un_ + e * v) - fn_) / e
            e01 = e_of(v, 0.1 * eps_c)
            one01 = (f_arm(un_ + e01 * v) - fn_) / e01
            out_.append({"dir": name, "one_sided": nrm(one - r7) / rn, "one_sided_eps01": nrm(one01 - r7) / rn,
                         "ref_selfcheck_10eps": nrm(r6 - r7) / rn})
        return out_
    fd = fd_set(u_fin, f_arm(u_fin))
    # the chord point u_n with the step's own f_n (the production chord products are (f(u_n + e v) - f_n) / e)
    post["fd_consistency_at_un"] = fd_set(hist["un"], hist["fn"])
    post["fd_consistency"] = fd
    res["post"] = post
    # iterate states of the step -> scratch (for the identity checks); u_n is in the history file
    os.makedirs(os.path.join(C.DATA, "scratch"), exist_ok=True)
    np.savez(os.path.join(C.DATA, "scratch", "iters_%s_%s.npz" % (rp, arm)),
             **{"it%d" % i: x for i, x in enumerate(cap["iters"])}, u_fin=np.asarray(u_fin))
    res["n_iterates_saved"] = len(cap["iters"])
    C.atomic_json(os.path.join(C.RESULTS, "runs", tag, "result.json"), res)
    C.log("REP %s %s: stop %s passes %s G/G0 %s accepted %s" % (rp, arm, summ.get("stop_fired"), summ.get("passes"),
                                                             [g / g0 for g in summ.get("G_norms_true") or []],
                                                             res["accepted"]))


def job_rk3(rp, arm, to_end=False):
    """RK3 at h_RK3/4 from the replay's u_n with the arm's f (MODE set before any trace): over one dt (4M substeps), or
    to the weak-heater window end (information).  Final state saved to data/scratch."""
    import numpy as np
    r = REPLAYS[rp]
    tag = "rk3%s_%s_%s" % ("end" if to_end else "", rp, arm)
    Z, F, S2, OG, O, GB, cx, info = setup(rp, arm, tag)
    hist, mem, meta = load_hist(rp)
    un = hist["un"]
    h = cx.S.h_rk3
    rk3 = Z.rk3_counted(cx)
    n_int = r["j"] - 1                                    # u_n = state at interval j-1 (t0 + (j-1) M h)
    if to_end:
        K = Z.CASES[r["case"]]["K"]
        nsub = 4 * (K - n_int * r["M"])
    else:
        nsub = 4 * r["M"]
    if not to_end:                                         # f(u_n) of this arm: independent first-order cross-check
        np.save(os.path.join(C.DATA, "scratch", "f_un_%s_%s.npy" % (rp, arm)), np.asarray(cx.ops._f(un)))
    t1 = time.time()
    u = un
    out = {"t_start_over_h": n_int * r["M"], "nsub": nsub, "dt_sub": h / 4.0, "checkpoints": []}
    for i in range(nsub):
        u = rk3(u, h / 4.0)
        if to_end and (i + 1) % (4 * 20) == 0:
            Z.S6.sync(u)
            C.log("%s substep %d/%d (%.0f s)" % (tag, i + 1, nsub, time.time() - t1))
    u = Z.S6.sync(u)
    p = os.path.join(C.DATA, "scratch", "%s.npy" % tag)
    np.save(p, np.asarray(u))
    out.update(wall_s=time.time() - t1, finite=bool(np.isfinite(np.asarray(u)).all()), path=p)
    C.atomic_json(os.path.join(C.RESULTS, "runs", tag, "result.json"), out)
    C.log("RK3 %s done %s" % (tag, out))


def main():
    a = sys.argv[1:]
    job = a[0]
    if job == "save":
        job_save(a[1])
    elif job == "rep":
        job_rep(a[1], a[2])
    elif job == "rk3":
        job_rk3(a[1], a[2])
    elif job == "rk3end":
        job_rk3(a[1], a[2], to_end=True)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
