"""ht_fam.py -- the three NEW case families (ht_spec: K 3-D KH, R radiative 2-D KH, U uniform Lecoanet) run by pa_run's
machinery UNCHANGED as code (march3 t 0 -> 8, saves, rolling checkpoint, resume, records, references, errors): names are
bound IN MEMORY in this process only (the ht_run.bind pattern; pa_spec.py / pa_ctx.py / pa_run.py never edited):
  pa_run.P            -> ht_spec (pa cases delegated to pa_spec unchanged; C gets rung 4 = CFL 0.65 by pa's formula)
  pa_ctx.make_ctx     -> dispatch: pa cases -> pa_ctx.make_ctx (unchanged); K / R / U -> the case's ORIGINAL builder:
      K  cs16/cs_case._ctx (kappa0 registered as bn_khk.register / cs_case.extend do) -> ljc.tgc_case (ONLY the
         conductivity coefficient of the P3 KH case file swapped) -> ljc._make_ctx -> ctx16.make_ctx (u(0) at t = 0,
         h_RK3 = 0.9 x 2.51 / |lambda_max(J(u0))|, operators built at that h).  Flux: 'stock' (default) = the cs16/ljc
         build's f bit for bit (HLLC + upwind-5 + the stock positivity limiters of the KH numerical setup) | 'smooth'
         (RUN switch HT_K_FLUX at stage) = that build + lk_ctx.install_soft_flux(d = 0.1 x mean sound speed at u(0)),
         pa_ctx's rule for its 3-D families.  The windowed production KH runs (ltj / sfc) carried the smooth flux with d
         from the spun-up start record AND smooth positivity (spos); neither exists at u(0): declared.
      R  rc_chain.apply() (lk_phys.case_json -> rc_phys.case_json, lk_patch.install_all -> rc_patch.install_all: K =
         lambda T_f^3 / rho_f, mu = nu rho_f, RScalar, x-y MG) -> lk_ctx.make_ctx(64, lambda) (smooth Rusanov flux,
         d = 0.1 x mean sound speed at the stock u(0); h_RK3 = 0.9 sqrt(3) / |lambda_max|)
      U  lk_ctx.make_ctx(256, 2e-5) (lk_patch: K = chi rho_f, mu = nu rho_f, LKScalar, x-y MG; smooth flux as R)
      resume (u, t, h, flux_d given): K = the same build at u(0) + h pinned (ljc._rebuild_ops when it differs) + the
      state set to the checkpoint (an uninterrupted run's operators were built at u(0) too); R / U = lk_ctx.make_ctx's
      own u / t / h / flux_d arguments (pa_ctx's resume rule)
  pa_run.ic_check     -> K: ljc.ic_rel_diff (JAX-Fluids u(0) vs the numpy IC of the case strings, rel l2 per field);
                         R / U: lk_ctx.ic_check (Eq. 8 at the cell centres, abs per primitive, + vz, z-uniformity);
                         pa cases unchanged.  child_herm / child_ref refuse a run when any value > 1e-12 (pa's rule)
  pa_run.save_ckpt    -> K / R / U HERM tasks only: n_per_out = 1 (every step through pa's outputs(): series + saves
                         at t 0, 2, 4, 6, 8 exactly) and the rolling checkpoint written every ck_every = round(0.1 / dt)
                         steps + at every save time + at start; other calls skipped (counted in STATE)
Imports jax lazily (builders only)."""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
SI = os.path.dirname(os.path.dirname(S5))
PA = os.path.join(S5, "paper_anchored_herm_20261206")
LK = os.path.join(S5, "lecoanet_kh2d")
RC = os.path.join(S5, "lecoanet_kh2d_radcond_20261130")
LTJ = os.path.join(S5, "lean_two_jobs", "code")
CS16 = os.path.join(S5, "nn2_inloop1", "cs16")
for _d in (HERE, PA):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import ht_spec as HS  # noqa: E402

K_FLUX_MODES = ("stock", "smooth")
STATE = dict(bound=False, task=None, cid=None, k_flux="stock", k_start="window", ck_every=None, ck_written=0,
             ck_skipped=0, ck_last_t=None)


def _rm_tmp(d):
    shutil.rmtree(d, ignore_errors=True)                 # the builder's own temporary setup folder (tempfile.mkdtemp)


def _paths(*ds):
    for d in ds:
        if d not in sys.path:
            sys.path.insert(1, d)


# ------------------------------------------------------------------------------------------------ builders (jax)
def build_K(cid, kappa0, u=None, t=0.0, h=None, flux_d=None, n_scale=1.0, k_flux=None):
    k_flux = STATE["k_flux"] if k_flux is None else k_flux
    assert k_flux in K_FLUX_MODES, k_flux
    _paths(LK, os.path.join(S5, "code"))
    import ctx16
    ctx16._paths()
    import lk_ctx as LC
    LC.enable_x64()
    import jax.numpy as jnp
    _paths(LTJ, CS16)
    import ljc
    import cs_case as CC
    lab = CC.label_of("KH", kappa0)
    old = CC.CASES.get(lab)
    if old is not None and (old.get("flow"), float(old.get("kappa0"))) != ("KH", float(kappa0)):
        raise SystemExit("ht_fam: %s already registered as %s" % (lab, old))
    CC.CASES[lab] = dict(flow="KH", kappa0=float(kappa0))          # bn_khk.register's rule
    CC.extend([lab])
    n = HS.NEW_FAM["K"]["N"] if float(n_scale) == 1.0 else max(8, int(round(HS.NEW_FAM["K"]["N"] * float(n_scale))))
    n0 = ljc.N_GRID
    ljc.N_GRID = n                                                  # laptop tests only (n_scale < 1)
    tmp = tempfile.mkdtemp(prefix="ht_k_")
    try:
        cx, files, words, case, parent, src = CC._ctx(tmp, lab, kappa0, "setup")
    finally:
        ljc.N_GRID = n0
        _rm_tmp(tmp)
    if h is not None and float(h) != float(cx.S.h_rk3):
        h_meas = float(cx.S.h_rk3)
        ljc._rebuild_ops(cx, float(h))
        cx.info["h_rk3_measured_at_rebuild"] = h_meas
    u0 = cx.S.u
    g = float(cx.gas[0])
    fd = None
    if k_flux == "stock" and flux_d not in (None, 0.0):
        raise SystemExit("ht_fam: K stock flux but a smooth-flux d %r was given (RUN mixes fluxes)" % (flux_d,))
    if k_flux == "smooth" and flux_d == 0.0:
        raise SystemExit("ht_fam: K smooth flux but the record says stock (d 0.0)")
    if k_flux == "smooth":
        fd = LC.SOFT_D * LC.mean_sound_speed(u0, gamma=g) if flux_d is None else float(flux_d)
        cx.ops.flux = LC.install_soft_flux(cx.ops, fd, g)
    if u is not None:
        assert tuple(u.shape) == tuple(u0.shape), (u.shape, u0.shape)
        cx.S.u, cx.S.t = jnp.asarray(u), float(t)
    # pa_run._build (resume) does float(meta['flux_d']): the stock flux is recorded as d 0.0 (= no smooth flux installed;
    # info['flux'] says which); a smooth-flux run always has d > 0 (laptop resume test, 7 Dec: float(None) TypeError)
    cx.cid, cx.coef, cx.flux_d, cx.case_json, cx.N = cid, float(kappa0), (0.0 if fd is None else fd), case, n
    cx.k_label = lab
    cx.info = dict(cx.info, case=cid, label=lab, coef=float(kappa0), K=HS.k_law_str(cid, kappa0), nu=HS.KH_MU,
                   grid=[n, n, n], flux=k_flux, flux_d=fd, h_rk3=float(cx.S.h_rk3), lambda_max=cx.lambda_max,
                   recon=cx.recon_info, words=words, setup_src=src,
                   origin="cs16/cs_case._ctx -> ljc.tgc_case (kappa0 swapped) -> ljc._make_ctx -> ctx16.make_ctx")
    return cx


def build_RU(cid, fam, coef, u=None, t=0.0, h=None, flux_d=None, n_scale=1.0):
    _paths(LK)
    import lk_ctx as LC
    LC.enable_x64()
    if fam == "R":
        _paths(RC)
        import rc_chain
        rc_chain.apply()
    import lk_phys as PH
    N = HS.NEW_FAM[fam]["N"] if float(n_scale) == 1.0 else max(8, int(round(HS.NEW_FAM[fam]["N"] * float(n_scale))))
    cx = LC.make_ctx(N, float(coef), u=u, t=t, h=h, flux="smooth", flux_d=flux_d)
    import lk_patch as LP
    cx.cid, cx.coef = cid, float(coef)
    cx.case_json = PH.case_json(N, float(coef))
    cx.info = dict(cx.info, case=cid, coef=float(coef), K=HS.k_law_str(cid, coef), grid=list(PH.shape_of(N)),
                   flux="smooth", flux_d=cx.flux_d, patches=LP.summary(),
                   origin=("rc_chain.apply() -> lk_ctx.make_ctx (rc_patch K = lambda T^3 / rho)" if fam == "R" else
                           "lk_ctx.make_ctx (lk_patch K = chi rho)"))
    return cx


def _kstart_file(st, which):
    """the stored state of the windowed start: ORCD path of the record, or (laptop tests) HT_KSTART_DIR/<label>_<which>.npy"""
    loc = os.environ.get("HT_KSTART_DIR")
    if loc:
        if os.environ.get("SLURM_JOB_ID"):
            raise SystemExit("ht_fam: HT_KSTART_DIR is a laptop-test switch; refused inside Slurm")
        return os.path.join(loc, "%s_%s.npy" % (st["label"], which))
    return st["%s_path" % which]


def _sha(p):
    import hashlib
    hh = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            hh.update(b)
    return hh.hexdigest()


def build_Kw(cid, kappa0, u=None, t=0.0, h=None, flux_d=None, n_scale=1.0, spos=True, check_fp=True):
    """K from the windowed runs' developed start (HS.K_START): ljc.build_case's ctx (cs_case._ctx at u(0) with kappa0
    swapped -> ljc._ctx_at at the stored stock state, h_RK3 pinned to the record's; when the stock state is not available
    (KHr): the warmed start, h pinned by ljc._rebuild_ops, declared), then the record's smooth flux d
    (lk_ctx.install_soft_flux = sfc.install_smooth_flux(verify False)'s statements) and smooth positivity sigma 0.5
    (spos.install, as ltj.install_x), then the f / J f fingerprint at the warmed start vs the record (sfc.fingerprint /
    fp_diff, <= 1e-12, else STOP); the state = the warmed start (or the checkpoint's u when resuming), t = its t0"""
    import types
    import numpy as np
    st = HS.K_START[cid]
    if float(n_scale) != 1.0:
        raise SystemExit("ht_fam: the K windowed start is a stored 64^3 state (no reduced grid)")
    _paths(LK, os.path.join(S5, "code"))
    import ctx16
    ctx16._paths()
    import lk_ctx as LC
    jax = LC.enable_x64()
    import jax.numpy as jnp
    _paths(LTJ, CS16, os.path.join(S5, "smooth_positivity", "code"))
    import ljc
    import cs_case as CC
    lab = CC.label_of("KH", kappa0)
    CC.CASES[lab] = dict(flow="KH", kappa0=float(kappa0))
    CC.extend([lab])
    tmp = tempfile.mkdtemp(prefix="ht_kw_")
    try:
        cx0, files, words, case, parent, src = CC._ctx(tmp, lab, kappa0, "setup")
    finally:
        _rm_tmp(tmp)
    hr = float(st["h_rk3"]) if h is None else float(h)
    pw = _kstart_file(st, "warm")
    if _sha(pw) != st["warm_sha256"]:
        raise SystemExit("ht_fam: %s warmed start %s: sha256 differs from the record" % (cid, pw))
    u_warm = np.load(pw)
    ps = _kstart_file(st, "stock")
    stock_ok = os.path.isfile(ps) and _sha(ps) == st["stock_sha256"]
    if stock_ok:                                          # ljc.build_case's rule: measured h == the record's to 1e-12
        cx = ljc._ctx_at(cx0, jnp.asarray(np.load(ps)), float(st["stock_t0"]), h_pin=hr)
        base = "stock state %s (t %r), h pinned (ljc._ctx_at h_pin)" % (ps, st["stock_t0"])
    else:
        cx = ljc._ctx_at(cx0, jnp.asarray(u_warm), float(st["t0"]), h_pin=None)
        if float(cx.S.h_rk3) != hr:
            ljc._rebuild_ops(cx, hr)
        base = "warmed start (the stock state %s is not available), h pinned by ljc._rebuild_ops" % ps
    del cx0
    g = float(cx.gas[0])
    d = float(st["d"]) if flux_d in (None, 0.0) else float(flux_d)
    cx.ops.flux = LC.install_soft_flux(cx.ops, d, g)
    pinfo = None
    if spos:
        import spos as SP
        pinfo = SP.install(types.SimpleNamespace(cx=cx, prob=None), jax, jnp, HS.K_START_SIGMA)
    from integrators.rhs import jaxfluids_heat as JH
    pr = JH.Prob3D(cx, cx.norm_weights)
    uw = jnp.asarray(u_warm)
    fu = pr._f(uw)
    fp = dict(f_norm=float(pr.norm(fu)), jf_norm=float(pr.norm(pr.jvp(uw, fu))))
    fpd = max(abs(fp[k] - st["fp"][k]) / abs(st["fp"][k]) for k in ("f_norm", "jf_norm"))
    if check_fp and not fpd <= HS.K_FP_TOL:
        raise SystemExit("ht_fam: %s f / J f fingerprint at the warmed start differs from the windowed record by %.3g "
                         "(> %g): not the windowed runs' f (STOP)" % (cid, fpd, HS.K_FP_TOL))
    cx.S.u, cx.S.t = (uw, float(st["t0"])) if u is None else (jnp.asarray(u), float(t))
    cx.cid, cx.coef, cx.flux_d, cx.case_json, cx.N = cid, float(kappa0), d, case, 64
    cx.k_label, cx.k_start, cx.u_warm = lab, st, uw
    cx.fingerprint, cx.fingerprint_rel_diff = fp, fpd
    cx.info = dict(cx.info, case=cid, label=lab, windowed_label=st["label"], coef=float(kappa0),
                   K=HS.k_law_str(cid, kappa0), nu=HS.KH_MU, grid=[64, 64, 64], flux="smooth (record d) + spos 0.5",
                   flux_d=d, spos=pinfo, h_rk3=float(cx.S.h_rk3), lambda_max=cx.lambda_max, t0_abs=float(st["t0"]),
                   start=dict(st, base=base, stock_used=bool(stock_ok)), fingerprint=fp,
                   fingerprint_record=st["fp"], fingerprint_rel_diff=fpd, words=words,
                   origin="the windowed runs' start (sfc reference record) + ljc.build_case ctx + sfc smooth flux + spos")
    return cx


def k_start_mode(out=None, cid=None):
    if out and cid:
        try:
            return (json.load(open(os.path.join(out, "scaled.json"))).get(cid) or {}).get("k_start", "window")
        except (OSError, ValueError):
            pass
    return STATE.get("k_start", "window")


def build(cid, coef, u=None, t=0.0, h=None, flux_d=None, n_scale=1.0):
    fam = HS.fam_of(cid)
    if fam == "K" and STATE.get("k_start", "window") == "window":
        return build_Kw(cid, coef, u, t, h, flux_d, n_scale)
    if fam == "K":
        return build_K(cid, coef, u, t, h, flux_d, n_scale)
    return build_RU(cid, fam, coef, u, t, h, flux_d, n_scale)


def ic_check_new(np, cx):
    fam = HS.fam_of(cx.cid)
    if fam == "K" and getattr(cx, "k_start", None) is not None:
        # the windowed start: the stored state bit for bit (sha-checked at load) and its f fingerprint vs the record
        same = bool(np.array_equal(np.asarray(cx.S.u), np.asarray(cx.u_warm)))
        return dict(start_state_differs=0.0 if same else 1.0, fingerprint_rel_diff=float(cx.fingerprint_rel_diff))
    if fam == "K":
        import ljc
        return ljc.ic_rel_diff(cx.S.u, cx.case_json, N=cx.N)
    import lk_ctx as LC
    return LC.ic_check(cx, np)


# ------------------------------------------------------------------------------------------------ binding
def _kflux_of(out, cid):
    try:
        s = json.load(open(os.path.join(out, "scaled.json"))).get(cid) or {}
    except (OSError, ValueError):
        s = {}
    return s.get("k_flux", "stock")


def bind(task=None, out=None, cid=None):
    """bind pa_run / pa_ctx names for this process (idempotent per process).  task 'herm:<cid>:<i>' | 'ref:<cid>:<leg>'"""
    import pa_run as R
    import pa_ctx as X
    if task:
        k, cid, x = task.split(":")
    else:
        k, x = None, None
    if STATE["bound"]:
        if (STATE["task"], STATE["cid"]) != (task, cid):
            raise RuntimeError("ht_fam: already bound for %s / %s" % (STATE["task"], STATE["cid"]))
        return R
    R.P = HS
    mk0, ic0, sv0 = X.make_ctx, R.ic_check, R.save_ckpt

    def make_ctx(c, coef, u=None, t=0.0, h=None, flux_d=None, n_scale=1.0):
        if HS.is_new(c):
            cx_ = build(c, coef, u=u, t=t, h=h, flux_d=flux_d, n_scale=n_scale)
        else:
            cx_ = mk0(c, coef, u=u, t=t, h=h, flux_d=flux_d, n_scale=n_scale)
        STATE["cx_obj"] = cx_                             # the branch scheme (ht_branch) is built on the same context
        return cx_
    X.make_ctx = make_ctx

    def ic_check(np, cx):
        if HS.is_new(getattr(cx, "cid", None)):
            return ic_check_new(np, cx)
        return ic0(np, cx)
    R.ic_check = ic_check
    if cid and HS.is_new(cid) and out:
        STATE["k_flux"] = _kflux_of(out, cid)
        STATE["k_start"] = k_start_mode(out, cid)
    if cid and HS.is_new(cid) and HS.fam_of(cid) == "K" and STATE.get("k_start", "window") == "window":
        # the windowed start: the run clock is tau = t - t0 (pa_run.T_END, T_SAVE['K'], rungs('K') of this case)
        t0 = HS.k_t0(cid)
        HS.K_ACTIVE["cid"] = cid
        HS.T_SAVE["K"] = HS.k_tsave(cid)
        if float(R.T_END) == float(HS.T_END):
            R.T_END = HS.T_END - t0
        STATE.update(t0_abs=t0, tau_end=float(R.T_END), t_save_tau=list(HS.T_SAVE["K"]))
        if k in ("herm", "ref") and out:
            d0 = R.tdir(out, task)
            os.makedirs(d0, exist_ok=True)
            p0 = os.path.join(d0, "ht_kstart.json")
            if not os.path.isfile(p0):
                i = int(x) if k == "herm" else None
                R.wjson(p0, dict(case=cid, t0_abs=t0, clock="tau = t - t0", tau_end=float(R.T_END),
                                 t_save_tau=list(HS.T_SAVE["K"]), start=HS.K_START[cid],
                                 dt=(HS.k_rungs(cid)[i][1] if i is not None else None),
                                 save_offsets=(HS.k_save_offsets(cid, i) if i is not None else None),
                                 rule="dt = (8 - t0) / ceil((8 - t0) / dt_native); saves at the step nearest to t 2, 4, 6"
                                      " (|t - x| < dt / 2), t0 and 8 exact"))
    if k == "herm" and HS.is_new(cid):
        dt = HS.rungs(HS.fam_of(cid))[int(x)][1]
        n = HS.ck_every(dt)
        STATE["ck_every"] = n
        tsv = list(HS.T_SAVE[HS.fam_of(cid)])
        ss0 = R.save_state
        t0a = float(STATE.get("t0_abs") or 0.0)

        def save_state(np, d, t, U):                      # + the EXACT time of the saved state (its own sidecar json)
            r = ss0(np, d, t, U)
            kk = int(round(float(t) / dt))
            p_ = os.path.join(d, "state_t%s.json" % (("%g" % t).replace(".", "p")))
            R.wjson(p_, dict(t_tag=float(t), k=kk, dt=dt, tau_exact=kk * dt, t_exact=t0a + kk * dt, t0_abs=t0a,
                             clock="tau = t - t0" if t0a else "t", rule="pa_run.on_grid: the step nearest to the tag"))
            return r
        R.save_state = save_state
        # the HERM self-reference legs: BRANCH states at every distinct actual save time of the test rungs (K windowed)
        btaus = None
        if os.environ.get("HT_BRANCH_TIMES"):             # laptop tests only: any task, explicit taus
            if os.environ.get("SLURM_JOB_ID"):
                raise SystemExit("ht_fam: HT_BRANCH_TIMES is a laptop-test switch; refused inside Slurm")
            btaus = [float(v) for v in os.environ["HT_BRANCH_TIMES"].split(",") if v]
        elif HS.fam_of(cid) == "K" and STATE.get("k_start", "window") == "window" and int(x) >= HS.n_ladder("K"):
            btaus = HS.k_save_taus(cid)[1]
            if os.environ.get("PA_SMOKE_JOB") and float(R.T_END) < btaus[0]:
                btaus = [0.37 * float(R.T_END), 0.71 * float(R.T_END)]   # smoke: two branch steps inside its short span
        if btaus and out:
            import ht_branch as HB
            HB.install(R, lambda: STATE["cx_obj"], R.tdir(out, task), btaus, t0a)
            STATE["branch_taus"] = len(btaus)

        def save_ckpt(np, d, U, t, kk, meta):
            on_save = any(abs(float(t) - s_) < 0.5 * dt for s_ in tsv)
            at_end = float(t) >= float(R.T_END) - 0.5 * dt          # the end state always lands in ckpt.npy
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
    return {k: v for k, v in STATE.items() if k != "bound"}


def flux_rule(cid, k_flux="stock"):
    fam = HS.fam_of(cid)
    if fam == "K":
        return ("stock: the cs16/ljc build's f (HLLC + upwind-5, stock positivity limiters)" if k_flux == "stock" else
                "smooth: the cs16/ljc build + lk_ctx.install_soft_flux(d = 0.1 x mean sound speed at u(0))")
    return "smooth Rusanov (sfc.soft_flux), d = 0.1 x mean sound speed at u(0) (lk_ctx rule)"

