"""v2_smokeC.py -- the STAGE C smoke (one process, one case, one rung): the locked twin (lock6, through bn_lock_run ->
hl_job10.run_cs, unchanged) marches --max-steps steps; v2_rec captures the first full attempt of step >= --step; then,
on that live scheme:
  C1  phi_forward (tight solves) == rhem3.phi_increment with tight solves, rel <= 1e-9
  C2  dot test: <lam, dPhi v> (rhem3.pass_map_full, forward mode) vs <phi_vjp(lam), v>, rel <= 1e-5
  C3  transposed solves (g1 and conj g2): true residual <= 1e-6 (a gradient tolerance; solved to 1e-9)
  C4  u* of the step (tight Picard from the last iterate, else rhem3 fixed_point_full_nk), residual <= 1e-12 nu
  C5  the K = 1, 2, 4, 8 unrolls (force: K passes) with a fresh dil2t_w8 net (smoke normalisation from this step,
      labelled): forward + backward, gradients finite; device PEAK bytes after each K (monotone), wall per K
  C6  one real-decision unroll (K 8, budget 19) -> wall per sample, passes run, why it ended
The memory verdict: peak(K 8) vs card_frac x card_gb of the config (job block).  Over -> rc 6 and the largest K under.
    <jax py> -B v2_smokeC.py --config CFG --case C --N n --step s --max-steps m --out DIR
Writes DIR/smoke_C.json.  Exit 0 ok; 5 a check failed; 6 K 8 over the card limit (the number reported)."""
import argparse
import hashlib
import json
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
BN = os.path.join(S5, "nn2_inloop1", "benign_v1")
for _d in (os.path.join(S5, "nn2_inloop1", "code"), os.path.join(S5, "nn2_netonoff", "code"), BN, CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import v2_unroll as U  # noqa: E402  (sys.path: this tree first)
import numpy as np  # noqa: E402

GB = 1024.0 ** 3


def say(m):
    print("[v2_smokeC %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def rel(a, b):
    import jax.numpy as jnp
    return float(jnp.linalg.norm(jnp.ravel(a - b)) / max(float(jnp.linalg.norm(jnp.ravel(b))), 1e-300))


def tight_scheme(sch, tol):
    """the scheme's own solves at an explicit tolerance (no warm start, no inexact rule): for the C1 / C4 references"""
    sch.o["solve_tol"] = float(tol)
    sch.o["warm_start"] = "off"
    sch._itol = None
    return sch


def ustar_of(ops, C, cap, sch, tol=1e-12, cap_passes=400):
    S, h = cap["S"], cap["h"]
    u = cap["u_last"]
    nu = 1.0 + float(U.wnorm(u, ops.w))
    t0 = time.time()
    for i in range(cap_passes):
        _, d, _ = U.phi_forward(ops, C, S, h, u)
        nd = float(U.wnorm(d, ops.w))
        if not math.isfinite(nd):
            break
        if nd <= tol * nu:
            return u, dict(method="picard", passes=i, res_over_nu=nd / nu, wall_s=time.time() - t0)
        u = u + d
    import v2_ops3d as O
    from v2_guard import scheme_guarded
    with scheme_guarded(sch, dict(solve_tol=O.TIGHT, warm_start="off")):
            u2, info = sch.fixed_point_full_nk(S, h, cap["u_last"], tol=1e-11, maxit=20, rtol=1e-8)
    if u2 is not None and info.get("converged"):                 # the label rule: polish with the tight Picard
        up = u2
        for i in range(40):
            _, d, _ = U.phi_forward(ops, C, S, h, up)
            nd = float(U.wnorm(d, ops.w))
            if nd <= tol * nu:
                u2 = up
                break
            up = up + d
    _, d, _ = U.phi_forward(ops, C, S, h, u2)
    return u2, dict(method="newton", res_over_nu=float(U.wnorm(d, ops.w)) / nu, its=info.get("its"),
                    converged=info.get("converged"), wall_s=time.time() - t0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--step", type=int, default=6)
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--Ks", default="1,2,4,8")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    raw = open(a.config, "rb").read()
    cfg = json.loads(raw.decode())
    cfg["_sha256"] = hashlib.sha256(raw).hexdigest()
    cfg["_path"] = a.config
    import bn_aprime as BA
    BA.clean_parent_env()
    os.environ.update(BA.case_env(cfg, a.case))
    import nof_core as K
    import v2_rec as R
    target = [None]

    def want(st):
        return st is not None and int(st) >= a.step and target[0] is None and not target.__setitem__(0, int(st))
    BOX = R.install(K, want, keep_all=True, keep_device=True)
    import bn_lock_run as BL
    ns = argparse.Namespace(case=a.case, N=a.N, out_root=os.path.join(a.out, "twin"), max_steps=a.max_steps)
    t0 = time.time()
    rc = BL.run(ns, cfg)
    peak_march = U.device_peak_bytes()
    out = dict(case=a.case, N=a.N, rc_twin=rc, wall_twin_s=time.time() - t0, peak_march_gb=(peak_march or 0) / GB,
               rec_err=BOX["err"], checks={}, config_sha256=cfg["_sha256"])

    def done(code):
        out["rc"] = code
        with open(os.path.join(a.out, "smoke_C.json"), "w") as fh:
            json.dump(out, fh, indent=1, default=str)
        say("rc %d -> %s" % (code, os.path.join(a.out, "smoke_C.json")))
        return code
    if not BOX["caps"] or BOX["sch"] is None:
        out["why"] = "no step captured (rc %s, err %s)" % (rc, BOX["err"])
        return done(5)
    step, cap = next(iter(BOX["caps"].items()))
    sch = BOX["sch"]
    out.update(step=step, attempt=cap["attempt"], outcome=cap["outcome"], reason=cap["reason"],
               twin_passes=len(cap["passes"]), rates=[p["q"] for p in cap["passes"]])
    say("captured step %s: %d passes, %s (%s)" % (step, len(cap["passes"]), cap["outcome"], cap["reason"]))
    import jax
    import jax.numpy as jnp
    import v2_ops3d as O
    import v2_net as VN
    C = U.scheme_constants()
    ops = O.Ops3D(sch)
    S, h = cap["S"], cap["h"]
    k_ref = min(3, len(cap["passes"]) - 1)
    uk = cap["keep"][k_ref]["u"]
    # C4
    ust, ui = ustar_of(ops, C, cap, sch)
    import v2_stageb as SB
    out["checks"]["C4_ustar"] = dict(ui, ok=ust is not None and SB.label_ok(ui),
                                     rule="v2_stageb.label_ok (n2d3: Picard 1e-12, Newton 1e-11)")
    from v2_guard import scheme_guarded                  # (smoke 30118759: C4b ran before this name was bound)
    # C4b (NON-gating, main D21): the same Newton with the EXACT jax J.f (n2d3's newton_exact switch: sch._fcache None,
    # jf 'exact'); its own residual on the exact-J.f map -> could stage B meet R8's 1e-12 literally?
    try:
        keep = (sch._fcache, sch.o.get("jf"))
        t4 = time.time()
        with scheme_guarded(sch, dict(solve_tol=O.TIGHT, warm_start="off")):
            sch._fcache, sch.o["jf"] = None, "exact"
            try:
                u4, i4 = sch.fixed_point_full_nk(S, h, cap["u_last"], tol=1e-12, maxit=20, rtol=1e-10)
            finally:
                sch._fcache, sch.o["jf"] = keep
        out["checks"]["C4b_exact_jf_newton"] = dict(res_over_nu=i4.get("res"), converged=i4.get("converged"),
                                                    its=i4.get("its"), wall_s=time.time() - t4, gating=False,
                                                    note="residual on the exact-J.f map (not the deployed FD map)")
    except Exception as ex:                              # noqa: BLE001  diagnostic only
        out["checks"]["C4b_exact_jf_newton"] = dict(error="%s: %s" % (type(ex).__name__, str(ex)[:300]), gating=False)
    if ust is None:
        return done(5)
    if not out["checks"]["C4_ustar"]["ok"]:              # memory / wall do not depend on u*: C5 / C6 still measured
        out["c4_note"] = "C4 failed: L_E / L_band values below are NOT meaningful (u* = the unconverged Newton iterate)"
    # C1
    _, d, tp = U.phi_forward(ops, C, S, h, uk)
    from v2_guard import scheme_guarded
    with scheme_guarded(sch, dict(solve_tol=O.TIGHT, warm_start="off")):   # AFTER the u* solve (shared-state check)
        d_s = sch.phi_increment(S, h, uk)[0]
    r1 = rel(d, d_s)
    out["checks"]["C1_phi_vs_scheme"] = dict(rel=r1, ok=r1 <= 1e-9)
    # C2
    rng = np.random.default_rng(0)
    lam = jnp.asarray(rng.standard_normal(uk.shape)) * (1.0 if ops.w is None else ops.w * ops.w)
    v = jnp.asarray(rng.standard_normal(uk.shape)) * jnp.max(jnp.abs(d))
    g = U.phi_vjp(ops, C, S, h, uk, tp, lam)
    with scheme_guarded(sch, dict(solve_tol=O.TIGHT, warm_start="off")):   # the reference's solves tight, traceless
        _, _, A = sch.pass_map_full(S, h, uk)
        Jv = v - A(v)
    lhs, rhs = float(jnp.sum(lam * Jv)), float(jnp.sum(g * v))
    r2 = abs(lhs - rhs) / max(abs(lhs), 1e-300)
    out["checks"]["C2_dot_test"] = dict(lhs=lhs, rhs=rhs, rel=r2, ok=r2 <= 1e-5)
    # C3
    b = jnp.asarray(rng.standard_normal(uk.shape))
    r3 = []
    for gT in (C["G1"], C["G2"].conjugate()):
        bb = b.astype(jnp.complex128) if isinstance(gT, complex) else b
        mu = ops.solve_T(gT, uk, bb, h)
        r3.append(ops.residual_T(gT, uk, bb, h, mu))
    out["checks"]["C3_transposed_solve"] = dict(res=r3, stats=dict(ops.stats), ok=max(r3) <= 1e-6,
                                                rule="gradient accuracy: 1e-6 relative (the dot test C2 needs 1e-5)")
    # the smoke normalisation (THIS step only; labelled, never a trained net's)
    raw4, ex3, ss, n = [], [], np.zeros(5), 0
    for k, kp in sorted(cap["keep"].items()):
        if k < 1:
            continue
        p = cap["passes"][k]
        x, s, c4, e3 = U.pass_inputs(dict(consts=[[0.0] * 4, [1.0] * 4], target_norm=dict(sigma=[1.0] * 5),
                                          extra_inputs=dict(mu=[0, 0, 0], sd=[1, 1, 1])), kp["d"], kp["d_prev"],
                                     kp["u"], S["u"], ops.kappa(kp["u"]), ops.gamma, h, ops.dx,
                                     p["q"] if p["q"] is not None else 1.0, k, cap["dt"])
        raw4.append(np.asarray(c4))
        ex3.append(np.asarray(e3))
        t = (ust - kp["u"] - kp["d"]) / s[:, None, None, None]
        ss += np.asarray(jnp.sum(t.reshape(5, -1) ** 2, axis=1))
        n += int(np.prod(t.shape[1:]))
    meta = VN.norm_meta(np.array(raw4), np.sqrt(ss / n), np.array(ex3))
    meta["smoke_normalisation"] = "fitted on the smoke step only (memory / plumbing test; not a trained net)"
    P, sp = VN.fresh(0)
    import v2_unroll as UU
    net = VN.make(P, sp, meta, UU.head_init(0))
    k0 = next((p["k"] for p in cap["passes"] if p["k"] >= 2 and p["q"] is not None and 0.4 < float(p["q"]) <= 2.5), 2)
    k0 = min(k0, len(cap["passes"]) - 1)
    kp = cap["keep"][k0]
    cls = "L" if cap["outcome"] == "rejected" else ("S" if len(cap["passes"]) >= 10 else "M")
    W = {t: 1.0 for t in U.LOSS_TERMS}
    cfgL = dict(band=dict(k0=8, lam=64.0))

    def sample(budget, force):
        return U.Sample(S, h, cap["dt"], ust, e_ref=cap["e_ref"], nu=cap["nu"], k0=k0, u0=kp["u"],
                        d_prev=kp["d_prev"], D_prev=kp["D_prev"], prev_net=False, cls=cls, floor=3.0e-10, budget=budget)
    card = float(cfg["job"]["card_gb"]) * float(cfg["job"]["card_frac"])
    runs, ok5 = [], True
    for Kk in [int(x) for x in a.Ks.split(",")]:
        t1 = time.time()
        smp = sample(None, True)
        tape, summ = U.forward(net, smp, ops, cfgL, K=Kk, C=C, force=True)
        U.mark_reject_star(smp, tape)
        t2 = time.time()
        gP, gH, terms, hl = U.backward(net, smp, ops, cfgL, tape, W, C=C)
        jax.block_until_ready(jax.tree_util.tree_leaves(gP))
        t3 = time.time()
        fin = all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(gP))
        pk = U.device_peak_bytes()
        r = dict(K=Kk, passes=summ["n"], net_passes=summ["net_passes"], fwd_s=t2 - t1, bwd_s=t3 - t2,
                 peak_gb=(pk or 0) / GB, grads_finite=fin, terms=terms, head_loss=hl,
                 under_card=((pk or 0) / GB) <= card)
        runs.append(r)
        ok5 = ok5 and fin and summ["n"] == Kk
        say("K %d: %d passes (%d net), fwd %.1f s bwd %.1f s, peak %.2f GB, finite %s" % (
            Kk, summ["n"], summ["net_passes"], t2 - t1, t3 - t2, r["peak_gb"], fin))
    out["checks"]["C5_unroll"] = dict(runs=runs, card_limit_gb=card, ok=ok5)
    t1 = time.time()
    smp = sample(19, False)
    tape, summ = U.forward(net, smp, ops, cfgL, K=8, C=C)
    U.mark_reject_star(smp, tape)
    gP, gH, terms, hl = U.backward(net, smp, ops, cfgL, tape, W, C=C)
    out["checks"]["C6_real_decisions"] = dict(summ, wall_s=time.time() - t1, terms=terms, ok=True)
    out["peak_final_gb"] = (U.device_peak_bytes() or 0) / GB
    feas = [r["K"] for r in runs if r["under_card"]]
    out["K_largest_feasible"] = max(feas) if feas else 0
    out["K8_over_card"] = not any(r["K"] == 8 and r["under_card"] for r in runs)
    bad = [k for k, v in out["checks"].items() if v.get("gating", True) and not v.get("ok")]
    out["failed"] = bad
    if bad:
        return done(5)
    return done(6 if out["K8_over_card"] else 0)


if __name__ == "__main__":
    sys.exit(main())
