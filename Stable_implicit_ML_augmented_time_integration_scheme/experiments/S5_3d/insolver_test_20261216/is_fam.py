"""is_fam.py -- family G (is_spec) run by pa_run's machinery UNCHANGED as code: names bound IN MEMORY in this process
only (ht_fam.bind's pattern; pa_run / pa_ctx / ht_* never edited):
  pa_run.P          -> is_spec (every non-G case delegated to ht_spec -> pa_spec unchanged)
  pa_ctx.make_ctx   -> G cases: build() below (the lab context of the stored records); others: the previous make_ctx
  pa_run.ic_check   -> G: the stored start bit for bit (sha-checked at load) + the f / J f fingerprint vs the record
  pa_run.T_END      -> tau_end of the task's rung (run clock tau = t - t0)
  is_spec.T_SAVE['G'] -> the rung's save times (window: 0, k_mid dt, span; long: 0, nearest steps to 2 / 4 / 6, 8)
  pa_run.save_state -> + a sidecar json with the exact time of the saved state (tau, t = t0 + tau)
  pa_run.save_ckpt  -> HERM tasks: rolling checkpoint every ck_every = max(1, round(0.1 / dt)) steps + at every save time
                       + at the end (ht_fam's throttle)
Builders (jax imported lazily):
  3-D  cs16/cs_case._ctx (the TGV parent setup, kappa0 of the label) -> ljc._ctx_at(stock state at t 1.2, h_pin = the
       record's h_RK3) -> lk_ctx.install_soft_flux(d = the record's) -> spos.install(sigma 0.5) -> fingerprint at the
       warmed start vs the record (<= 1e-12, else STOP) -> state = the warmed start, t = t0  (= ht_fam.build_Kw's rule)
  2-D  tg2_chain.apply() + lk_chain.install_hooks() (the big1 TG2 chain, in memory) -> ljc._make_ctx(label) (lk_chain:
       lk_ctx.make_ctx slab 64 x 64 x 5 + S6Slab norm) -> ljc._ctx_at(stock, 1.2, h_pin) (lk_chain: slab norm at the stock
       state) -> soft flux d -> spos 0.5 -> fingerprint -> warmed start
  resume (u given): the same build, then the state set to u (pa_run._build restores the saved norm weights)."""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
PA = os.path.join(S5, "paper_anchored_herm_20261206")
HT = os.path.join(S5, "hermes_test_eqs_20261207")
LK = os.path.join(S5, "lecoanet_kh2d")
LTJ = os.path.join(S5, "lean_two_jobs", "code")
CS16 = os.path.join(S5, "nn2_inloop1", "cs16")
TG2 = os.path.join(S5, "big1_tgv2d_20261203")
SPOS = os.path.join(S5, "smooth_positivity", "code")
for _d in (HERE, HT, PA):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import is_spec as GS  # noqa: E402

STATE = dict(bound=False, task=None, cid=None, ck_every=None, ck_written=0, ck_skipped=0, ck_last_t=None)


def _paths(*ds):
    for d in ds:
        if d not in sys.path:
            sys.path.insert(1, d)


def _sha(p):
    import hashlib
    hh = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            hh.update(b)
    return hh.hexdigest()


def start_file(cid, which):
    """the stored lab state (which 'start' | 'stock'): its ORCD path, or (laptop tests only) IS_START_DIR/<which>_<label>.npy"""
    loc = os.environ.get("IS_START_DIR")
    if loc:
        if os.environ.get("SLURM_JOB_ID") and not os.environ.get("IS_SMOKE_JOB"):
            raise SystemExit("is_fam: IS_START_DIR is a laptop-test switch; refused inside Slurm")
        return os.path.join(loc, "%s_%s.npy" % (which, cid))
    return GS.g(cid)["%s_path" % which]


def load_checked(cid, which):
    import numpy as np
    p = start_file(cid, which)
    want = GS.g(cid)["%s_sha256" % which]
    got = _sha(p) if os.path.isfile(p) else None
    if got != want:
        raise SystemExit("is_fam: %s %s state %s: sha256 %s != the record's %s (STOP)" % (cid, which, p, got, want))
    return np.load(p), p


def _ctx_3d(cid, c):
    _paths(LK, os.path.join(S5, "code"))
    import ctx16
    ctx16._paths()
    import lk_ctx as LC
    LC.enable_x64()
    _paths(LTJ, CS16)
    import ljc
    import cs_case as CC
    lab = cid
    if CC.CASES.get(lab) != dict(flow="TGV", kappa0=float(c["kappa0"])):
        raise SystemExit("is_fam: %s is not cs_case's TGV kappa0 %r twin (%s)" % (lab, c["kappa0"], CC.CASES.get(lab)))
    CC.extend([lab])
    tmp = tempfile.mkdtemp(prefix="is_g3_")
    try:
        cx0, files, words, case, parent, src = CC._ctx(tmp, lab, c["kappa0"], "setup")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return cx0, ljc, LC, dict(words=words, case=case, origin="cs16/cs_case._ctx (TGV parent, kappa0 %r) -> ljc._ctx_at"
                              % c["kappa0"])


def _ctx_2d(cid, c):
    _paths(LK, TG2, LTJ, CS16)
    import tg2_chain as TC
    TC.apply()
    import lk_chain as LKC
    LKC.install_hooks()
    import lk_ctx as LC
    LC.enable_x64()
    import cs_case as CC                              # registered by lk_chain's POST hook (tg2: the TG2 labels)
    ljc = CC.ljc
    if not LKC.is_lk(cid):
        raise SystemExit("is_fam: %s is not a TG2 slab label of tg2_chain" % cid)
    if float(LKC.case_of_label(cid)["kappa0"]) != float(c["kappa0"]):
        raise SystemExit("is_fam: %s kappa0 %r != is_spec's %r" % (cid, LKC.case_of_label(cid)["kappa0"], c["kappa0"]))
    CC.extend([cid])
    words = CC.FLOWS["TG2"]["words"] % float(c["kappa0"])
    cx0 = ljc._make_ctx(cid, None, CC.FAMILY, words, heater=False)     # lk_chain: lk_make_ctx (slab, S6Slab norm)
    import lk_phys as PH
    return cx0, ljc, LC, dict(words=words, case=PH.case_json(64, float(c["kappa0"])),
                              origin="tg2_chain.apply + lk_chain hooks: ljc._make_ctx -> lk_chain.lk_make_ctx (slab "
                                     "64 x 64 x 5, S6Slab) -> ljc._ctx_at (slab_norm at the stock state)")


def build(cid, u=None, t=0.0, h=None, flux_d=None, check_fp=True):
    """the lab context of case cid (header); u / t: resume state (tau clock); h / flux_d (resume meta): must equal the
    record's (a RUN never mixes contexts)"""
    import types
    import numpy as np
    c = GS.g(cid)
    if h is not None and float(h) != float(c["h_rk3"]):
        raise SystemExit("is_fam: %s resume h %r != the record's h_RK3 %r" % (cid, h, c["h_rk3"]))
    if flux_d not in (None, 0.0) and float(flux_d) != float(c["d"]):
        raise SystemExit("is_fam: %s resume flux d %r != the record's %r" % (cid, flux_d, c["d"]))
    cx0, ljc, LC, inf = (_ctx_3d if c["dim"] == 3 else _ctx_2d)(cid, c)
    jax = LC.enable_x64()
    import jax.numpy as jnp
    _paths(SPOS)
    u_stock, p_stock = load_checked(cid, "stock")
    u_warm, p_warm = load_checked(cid, "start")
    cx = ljc._ctx_at(cx0, jnp.asarray(u_stock), float(c["stock_t0"]), h_pin=float(c["h_rk3"]))
    del cx0
    if float(cx.S.h_rk3) != float(c["h_rk3"]):
        raise SystemExit("is_fam: %s h_RK3 %r after _ctx_at != the record's %r" % (cid, float(cx.S.h_rk3), c["h_rk3"]))
    g = float(cx.gas[0])
    finfo = LC.install_soft_flux(cx.ops, float(c["d"]), g)
    import spos as SP
    pinfo = SP.install(types.SimpleNamespace(cx=cx, prob=None), jax, jnp, GS.SPOS_SIGMA)
    from integrators.rhs import jaxfluids_heat as JH
    pr = JH.Prob3D(cx, cx.norm_weights)
    uw = jnp.asarray(u_warm)
    fu = pr._f(uw)
    fp = dict(f_norm=float(pr.norm(fu)), jf_norm=float(pr.norm(pr.jvp(uw, fu))))
    fpd = max(abs(fp[k] - c["fp"][k]) / abs(c["fp"][k]) for k in ("f_norm", "jf_norm"))
    if check_fp and not fpd <= GS.FP_TOL:
        raise SystemExit("is_fam: %s f / J f fingerprint at the warmed start differs from the record by %.3g (> %g): "
                         "not the lab's f (STOP)" % (cid, fpd, GS.FP_TOL))
    if u is None:
        cx.S.u, cx.S.t = uw, 0.0                   # tau clock (pa_run marches from t 0)
    else:
        cx.S.u, cx.S.t = jnp.asarray(u), float(t)
    cx.cid, cx.coef, cx.flux_d, cx.case_json, cx.N = cid, float(c["kappa0"]), float(c["d"]), inf["case"], 64
    cx.u_warm, cx.g_case = uw, c
    cx.fingerprint, cx.fingerprint_rel_diff = fp, fpd
    grid = [64, 64, 64] if c["dim"] == 3 else [64, 64, 5]
    cx.info = dict(cx.info, case=cid, label=cid, coef=float(c["kappa0"]), K=GS.k_law_str(cid, c["kappa0"]), nu=1e-6,
                   grid=grid, flux="smooth (record d) + spos 0.5", flux_d=float(c["d"]), flux_install=finfo, spos=pinfo,
                   h_rk3=float(cx.S.h_rk3), lambda_max=getattr(cx, "lambda_max", None), t0_abs=float(c["t0"]),
                   clock="tau = t - t0", start=dict(path=p_warm, sha256=c["start_sha256"], t0=c["t0"]),
                   stock=dict(path=p_stock, sha256=c["stock_sha256"], t=c["stock_t0"]), fingerprint=fp,
                   fingerprint_record=c["fp"], fingerprint_rel_diff=fpd, record=c["record"], words=inf["words"],
                   origin=inf["origin"])
    return cx


def ic_check(np, cx):
    """the stored start bit for bit (sha-checked at load) and the fingerprint vs the record (pa_run's <= 1e-12 rule)"""
    same = bool(np.array_equal(np.asarray(cx.S.u), np.asarray(cx.u_warm)))
    return dict(start_state_differs=0.0 if same else 1.0, fingerprint_rel_diff=float(cx.fingerprint_rel_diff))


# ------------------------------------------------------------------------------------------------ binding
def bind(task=None, out=None, cid=None):
    """bind pa_run / pa_ctx names for this process (idempotent per process).  task 'herm:<cid>:<i>' | 'ref:<cid>:<leg>'"""
    import pa_run as R
    import pa_ctx as X
    k, x = None, None
    if task:
        k, cid, x = task.split(":")
    if STATE["bound"]:
        if (STATE["task"], STATE["cid"]) != (task, cid):
            raise RuntimeError("is_fam: already bound for %s / %s" % (STATE["task"], STATE["cid"]))
        return R
    R.P = GS
    mk0, ic0 = X.make_ctx, R.ic_check

    def make_ctx(c, coef, u=None, t=0.0, h=None, flux_d=None, n_scale=1.0):
        if GS.is_new(c):
            if float(n_scale) != 1.0:
                raise SystemExit("is_fam: G starts from stored 64-grid states (no reduced grid)")
            cx_ = build(c, u=u, t=t, h=h, flux_d=flux_d)
        else:
            cx_ = mk0(c, coef, u=u, t=t, h=h, flux_d=flux_d, n_scale=n_scale)
        STATE["cx_obj"] = cx_
        return cx_
    X.make_ctx = make_ctx

    def ic_check_(np, cx):
        if GS.is_new(getattr(cx, "cid", None)):
            return ic_check(np, cx)
        return ic0(np, cx)
    R.ic_check = ic_check_
    if cid and GS.is_new(cid):
        GS.G_ACTIVE["cid"] = cid
        c = GS.g(cid)
        STATE["t0_abs"] = float(c["t0"])
    if k == "herm" and GS.is_new(cid):
        i = int(x)
        GS.G_ACTIVE["rung"] = i
        rg = GS.g_rungs(cid)[i]
        dt = rg[1]
        te = GS.tau_end(cid, i)
        if os.environ.get("IS_TEST_TEND"):                # smoke / laptop tests: a short march (declared in is_start.json)
            te = float(os.environ["IS_TEST_TEND"])
        R.T_END = te
        tsv = tuple(s for s in GS.save_taus(cid, i) if s <= te + 0.5 * dt)
        if os.environ.get("IS_TEST_SAVES"):               # T2: extra save taus (laptop / smoke only)
            if os.environ.get("SLURM_JOB_ID") and not os.environ.get("IS_SMOKE_JOB"):
                raise SystemExit("is_fam: IS_TEST_SAVES is a test switch; refused inside the screen job")
            tsv = tuple(sorted(set(tsv) | {float(v) for v in os.environ["IS_TEST_SAVES"].split(",") if v}))
        GS.T_SAVE[GS.FAMG] = tsv
        n = max(1, int(round(0.1 / dt)))
        STATE.update(ck_every=n, tau_end=te, t_save_tau=list(tsv), dt=dt, rung=rg)
        t0a = STATE["t0_abs"]
        if out:
            d0 = R.tdir(out, task)
            os.makedirs(d0, exist_ok=True)
            p0 = os.path.join(d0, "is_start.json")
            if not os.path.isfile(p0):
                R.wjson(p0, dict(case=cid, rung=i, N=rg[0], dt=dt, dt_repr=repr(dt), n_steps=rg[3], t0_abs=t0a,
                                 clock="tau = t - t0", tau_end=te, test_tend=os.environ.get("IS_TEST_TEND"),
                                 t_save_tau=list(tsv), save_kinds=list(GS.save_kinds(cid, i)), start=GS.g(cid)["start_path"],
                                 start_sha256=GS.g(cid)["start_sha256"], dt_rule=GS.g(cid)["dt_rule"],
                                 long=GS.is_long(cid, i)))
        ss0, sv0 = R.save_state, R.save_ckpt

        def save_state(np, d, t, U):
            r = ss0(np, d, t, U)
            kk = int(round(float(t) / dt))
            R.wjson(os.path.join(d, "state_t%s.json" % GS.tag(t)),
                    dict(t_tag=float(t), k=kk, dt=dt, tau_exact=kk * dt, t_exact=t0a + kk * dt, t0_abs=t0a,
                         clock="tau = t - t0", rule="pa_run.on_grid: the step nearest to the tag (tags on the grid)"))
            return r
        R.save_state = save_state

        def save_ckpt(np, d, U, t, kk, meta):
            on_save = any(abs(float(t) - s_) < 0.5 * dt for s_ in tsv)
            at_end = float(t) >= float(R.T_END) - 0.5 * dt
            if (meta or {}).get("at") == "grid" and int(kk) % n and not on_save and not at_end:
                STATE["ck_skipped"] += 1
                return None
            r = sv0(np, d, U, t, kk, dict(meta or {}, ck_every=n))
            STATE["ck_written"] += 1
            STATE["ck_last_t"] = float(t)
            return r
        R.save_ckpt = save_ckpt
    STATE.update(bound=True, task=task, cid=cid)
    return R


def summary():
    return {k: v for k, v in STATE.items() if k not in ("bound", "cx_obj")}
