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
STATE = dict(bound=False, task=None, cid=None, k_flux="stock", ck_every=None, ck_written=0, ck_skipped=0,
             ck_last_t=None)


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
        shutil.rmtree(tmp, ignore_errors=True)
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


def build(cid, coef, u=None, t=0.0, h=None, flux_d=None, n_scale=1.0):
    fam = HS.fam_of(cid)
    if fam == "K":
        return build_K(cid, coef, u, t, h, flux_d, n_scale)
    return build_RU(cid, fam, coef, u, t, h, flux_d, n_scale)


def ic_check_new(np, cx):
    fam = HS.fam_of(cx.cid)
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
            return build(c, coef, u=u, t=t, h=h, flux_d=flux_d, n_scale=n_scale)
        return mk0(c, coef, u=u, t=t, h=h, flux_d=flux_d, n_scale=n_scale)
    X.make_ctx = make_ctx

    def ic_check(np, cx):
        if HS.is_new(getattr(cx, "cid", None)):
            return ic_check_new(np, cx)
        return ic0(np, cx)
    R.ic_check = ic_check
    if cid and HS.is_new(cid) and out:
        STATE["k_flux"] = _kflux_of(out, cid)
    if k == "herm" and HS.is_new(cid):
        dt = HS.rungs(HS.fam_of(cid))[int(x)][1]
        n = HS.ck_every(dt)
        STATE["ck_every"] = n

        def save_ckpt(np, d, U, t, kk, meta):
            on_save = abs(float(t) - 2.0 * round(float(t) / 2.0)) < 0.5 * dt
            if (meta or {}).get("at") == "grid" and int(kk) % n and not on_save:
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

