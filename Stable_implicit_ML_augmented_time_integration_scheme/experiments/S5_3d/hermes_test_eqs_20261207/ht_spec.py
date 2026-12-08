"""ht_spec.py -- the HERMES-vs-HERM test cases on UNSEEN equations (FINAL PLAN of 7 Dec 2026, PLAN.md beside the
hermes_test_eqs_20261207 downloads): pa_spec's interface (case / rungs / T_SAVE / T_EARLY / CFL_WHY / DT_OUT / T_END /
HERM_CASES / FAM ...) with three NEW families beside pa's A / B / C, every pa case delegated to pa_spec UNCHANGED.
Pure python (no jax / numpy at import).  Bound IN MEMORY as pa_run.P by ht_fam.bind (pa_spec.py is never edited).

  K  3-D KH 64^3 (P3 KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6, case_KH_k2_64.json), kappa = kappa0 T^3 with kappa0
     swapped exactly as cs16/cs_case._ctx does (ljc.tgc_case), from the case's u(0) at t = 0 (no spin-up).
     8 cases kappa0 0.003 (KHr) 0.006 0.012 0.015 0.019 0.024 0.0336 0.048; the 19-rung KH ladder (hl_job10.LADDER_KH)
     N 6 ... 1810 over the KHr window T_W = 2000 x 3.834593551573516e-4 = 0.7669 (cs_case.FLOWS['KH']).
  R  2-D radiative KH slab 64 x 128 x 5, K = lambda T^3 / rho (rc_phys / rc_patch), lambda 0.01 ... 0.05, from the STOCK
     u(0) (lk_phys Eq. 8, drho 0; no ARK3 spin-up); 5 rungs N 547 / 711 / 1015 / 1421 / 1973 over T_W = 1.0000009
     (the rc ladder CFL 0.65 / 0.5 / 0.35 / 0.25 + the 0.18 guard rung).
  U  Lecoanet uniform density (LKHc2em5_256: drho 0, chi = nu = 2e-5, K = chi rho, mu = nu rho) 256 x 512 x 5 via lk_ctx
     from t = 0; rungs N 160 / 320 / 640 / 1280 / 1810 over T_W = 1.0.  Dye NOT carried (as the existing 256 sweep).
  C  pa's family C (C0 only here): pa's 4 rungs (CFL 0.5 0.35 0.25 0.18, rung 0..3, = the campaign's) + rung 4 = CFL 0.65
     by pa's own formula (dt = 0.1 / ceil(0.1 s0 / (dx_min CFL))).
dt rule (FINAL PLAN ruling 4): dt = 2 / ceil(2 / dt_native), dt_native = T_W / N, so the saves t = 0, 2, 4, 6, 8 are on the
step grid (M = 2 / dt steps per save interval).  pa_run's outputs() runs every n_per_out steps; n_per_out = 1 for K / R / U
(M has no useful divisor near 0.1 / dt for many rungs, e.g. M 4721 prime) and the ROLLING checkpoint is throttled by
ht_fam to every ck_every = max(1, round(0.1 / dt)) steps + at every save time (pa's 'every 0.1' rule)."""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PA = os.path.join(os.path.dirname(HERE), "paper_anchored_herm_20261206")
if PA not in sys.path:
    sys.path.insert(0, PA)
import pa_spec as _P  # noqa: E402

T_END = _P.T_END
DT_OUT = _P.DT_OUT
PR_STEAM = _P.PR_STEAM
T_SAVE_NEW = (0.0, 2.0, 4.0, 6.0, 8.0)
SNAP = 2.0                                   # dt = SNAP / ceil(SNAP / dt_native)
HREF_FAMS = ("K", "U")                       # HERM self-references replace the RK3 legs (Sanaa 7 Dec)
CK_EVERY_T = 0.1                             # rolling checkpoint every ~0.1 time unit (pa's rule)
C_EXTRA_CFL = 0.65                           # C0's new rung (rung 4)

KH_TW = 2000 * 3.834593551573516e-4          # cs_case.FLOWS['KH']: win x h_parent (KHr's window)
KH_LADDER = (6, 8, 10, 14, 20, 24, 28, 34, 40, 57, 70, 80, 90, 113, 160, 320, 640, 1280, 1810)   # hl_job10.LADDER_KH
KH_KAPPAS = (0.003, 0.006, 0.012, 0.015, 0.019, 0.024, 0.0336, 0.048)
KH_MU = 1e-6                                 # the P3 KH case's dynamic viscosity (case file, constant)
R_TW = 1.0000009                             # the rc window t0 -> t0 + 1.0000009 (PLAN FINAL table)
R_LADDER = (547, 711, 1015, 1421, 1973)
R_LAMS = (0.01, 0.02, 0.03, 0.04, 0.05)      # rc_phys.LAMS
U_TW = 1.0
U_LADDER = (160, 320, 640, 1280, 1810)
U_CHI = 2e-5                                 # lk_phys.NU = CHI_PAPER
NU_LK = 2e-5


def _tag(x):
    return repr(float(x)).replace(".", "p")


K_IDS = tuple("K%s" % _tag(k) for k in KH_KAPPAS)          # K0p003 ... K0p048
R_IDS = tuple("R%s" % _tag(l) for l in R_LAMS)            # R0p01 ... R0p05
U_IDS = ("U0",)

NEW_FAM = {
    "K": dict(dim=3, N=64, shape=(64, 64, 64), gamma=5.0 / 3.0, ladder=KH_LADDER, T_W=KH_TW, nu_anchor=KH_MU,
              paper="3-D KH, P3 KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6 (case_KH_k2_64.json), kappa0 swapped as "
                    "cs16/cs_case (ljc.tgc_case), from u(0) at t = 0",
              ladder_why="the 19-rung KH ladder hl_job10.LADDER_KH (N 6 ... 1810) over the KHr window 2000 x "
                         "3.834593551573516e-4; dt = 2 / ceil(2 N / T_W); first entry of a rung = native N (not a CFL)"),
    "R": dict(dim=2, N=64, shape=(64, 128, 5), gamma=5.0 / 3.0, ladder=R_LADDER, T_W=R_TW, nu_anchor=NU_LK,
              paper="Lecoanet 2016 KH slab, drho 0, RADIATIVE conduction K = lambda T^3 / rho (rc_phys / rc_patch), "
                    "stock u(0) at t = 0 (no ARK3 spin-up)",
              ladder_why="the rc ladder N 547 / 711 / 1015 / 1421 (CFL 0.65 0.5 0.35 0.25) + the 0.18 guard rung 1973 over "
                         "T_W 1.0000009; dt = 2 / ceil(2 N / T_W); first entry of a rung = native N"),
    "U": dict(dim=2, N=256, shape=(256, 512, 5), gamma=5.0 / 3.0, ladder=U_LADDER, T_W=U_TW, nu_anchor=NU_LK,
              paper="Lecoanet et al. 2016 KH, uniform density (drho 0), chi = nu = 2e-5 (LKHc2em5_256), lk_ctx, from t = 0;"
                    " dye NOT carried (as the existing 256 sweep)",
              ladder_why="the 256 sweep's ladder N 160 / 320 / 640 / 1280 / 1810 over T_W 1.0; dt = 2 / ceil(2 N / T_W); "
                         "first entry of a rung = native N"),
}
NEW_CASES = tuple([(cid, "K", k) for cid, k in zip(K_IDS, KH_KAPPAS)] + [(cid, "R", l) for cid, l in zip(R_IDS, R_LAMS)]
                  + [("U0", "U", U_CHI)])
NEW_IDS = tuple(c[0] for c in NEW_CASES)

FAM = dict(_P.FAM)
for _f, _d in NEW_FAM.items():
    FAM[_f] = dict(_d, T0=None, rho_min=None, s0=None)
CFL = dict(_P.CFL)
CFL["C"] = tuple(_P.CFL["C"]) + (C_EXTRA_CFL,)
CFL_WHY = dict(_P.CFL_WHY)
CFL_WHY["C"] = _P.CFL_WHY["C"] + "; + rung 4 = CFL 0.65 (ht: the HERMES test's new C0 rung, pa's formula)"
for _f, _d in NEW_FAM.items():
    CFL_WHY[_f] = _d["ladder_why"]
T_SAVE = dict(_P.T_SAVE)
T_EARLY = dict(_P.T_EARLY)
for _f in NEW_FAM:
    T_SAVE[_f] = T_SAVE_NEW
    T_EARLY[_f] = 4.0
CASES = tuple(_P.CASES) + tuple((cid, fam, "ht", None, "HERMES test, unseen equation") for cid, fam, _ in NEW_CASES)
HERM_CASES = tuple(_P.HERM_CASES) + NEW_IDS
ORDER_2D = _P.ORDER_2D
ORDER_3D = _P.ORDER_3D
LAW_N = _P.LAW_N


def trace_imports():
    """laptop tests only: HT_TRACE_IMPORTS=<prefix> -> at exit, <prefix>.<pid>.json = every imported module file inside
    this tree (relative to the tree root), for the code-list coverage test"""
    pre = os.environ.get("HT_TRACE_IMPORTS")
    if not pre:
        return
    import atexit
    import json
    si = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))

    def dump():
        fs = set()
        for m in list(sys.modules.values()):
            f = getattr(m, "__file__", None)
            if f:
                f = os.path.abspath(f)
                if f.startswith(si + os.sep) and "site-packages" not in f:
                    fs.add(os.path.relpath(f, si).replace(os.sep, "/"))
        with open("%s.%d.json" % (pre, os.getpid()), "w") as fh:
            json.dump(sorted(fs), fh, indent=0)
    atexit.register(dump)


def is_new(cid):
    return cid in NEW_IDS


def coef_of(cid):
    """kappa0 (K) / lambda (R) / chi (U)"""
    for c, f, v in NEW_CASES:
        if c == cid:
            return float(v)
    raise KeyError(cid)


def fam_of(cid):
    for c, f, v in NEW_CASES:
        if c == cid:
            return f
    return _P.case(cid)["fam"]


def case(cid):
    if not is_new(cid):
        return _P.case(cid)
    f = fam_of(cid)
    d = dict(FAM[f])
    return dict(id=cid, fam=f, law="ht", D=None, role="HERMES test, unseen equation", coef=coef_of(cid), **d)


def dx_min(fam):
    if fam in NEW_FAM:
        f = NEW_FAM[fam]
        return 1.0 / f["N"]                    # K: [0, 1]^3 / 64; R / U: dx = dy = 1 / N (dz = 4 dx)
    return _P.dx_min(fam)


def snap(dt_native):
    m = int(math.ceil(SNAP / float(dt_native) - 1e-9))
    return SNAP / m, m


def ck_every(dt):
    return max(1, int(round(CK_EVERY_T / float(dt))))


def new_rungs(fam):
    """[(N_native, dt, n_per_out = 1, n_steps)] coarse -> fine; dt = 2 / ceil(2 N / T_W).  K and U (HREF_FAMS): + the two
    HERM self-reference steps (Sanaa 7 Dec) right after the ladder: h_ref = dt_finest / 4 and h_ref / 2 (first entry
    'href_h' / 'href_h2', not an N).  K: 2 / 18884, 2 / 37768 (indices 19, 20); U: 2 / 14480, 2 / 28960 (indices 5, 6)"""
    f = NEW_FAM[fam]
    out = []
    for n in f["ladder"]:
        dt, m = snap(f["T_W"] / n)
        out.append((int(n), dt, 1, int(round(T_END / dt))))
    if fam in HREF_FAMS:
        m = int(round(SNAP / out[-1][1]))                       # K 4721, U 3620
        for tag, mult in (("href_h", 4), ("href_h2", 8)):
            dt = SNAP / (m * mult)
            out.append((tag, dt, 1, int(round(T_END / dt))))
    return out


HREF_LEGS = ("h", "h2")


def href_idx(cid, leg):
    """the href leg's rung index = the pa HERM task herm:<case>:<i> it runs as (RUN/href/runs/<case>/rung<i>)"""
    return n_ladder(fam_of(cid)) + HREF_LEGS.index(leg)


def n_ladder(fam):
    return len(NEW_FAM[fam]["ladder"]) if fam in NEW_FAM else len(rungs(fam))


def href_pa_task(task):
    """href:<case>:h|h2 -> the pa_run HERM task it runs as"""
    k, cid, leg = task.split(":")
    assert k == "href" and fam_of(cid) in HREF_FAMS and leg in HREF_LEGS, task
    return "herm:%s:%d" % (cid, href_idx(cid, leg))


def c_rung(s0, dxm, cfl):
    """pa_spec.rungs' formula for one CFL (checked equal to pa_spec.rungs on the 4 pa CFLs by test_ht_fam)"""
    n_out = int(math.ceil(DT_OUT * s0 / (dxm * cfl)))
    dt = DT_OUT / n_out
    return (cfl, dt, n_out, int(round(T_END / dt)))


def rungs(fam, s0=None, dxm=None):
    if fam == "K" and K_ACTIVE["cid"] is not None:
        return k_rungs(K_ACTIVE["cid"])
    if fam in NEW_FAM:
        return new_rungs(fam)
    out = list(_P.rungs(fam, s0, dxm))
    if fam == "C":
        s0 = FAM["C"]["s0"] if s0 is None else s0
        dxm = _P.dx_min("C") if dxm is None else dxm
        out.append(c_rung(s0, dxm, C_EXTRA_CFL))
    return out


def coef_estimate(cid, dt_c=None):
    return coef_of(cid) if is_new(cid) else _P.coef_estimate(cid, dt_c)


def nu_of(cid, coef):
    if is_new(cid):
        return float(NEW_FAM[fam_of(cid)]["nu_anchor"])
    return _P.nu_of(cid, coef)


def k_law_str(cid, coef):
    if not is_new(cid):
        return _P.k_law_str(cid, coef)
    f = fam_of(cid)
    if f == "K":
        return "lambda T: %r * T**3 (ljc.kappa_string; K = kappa0 T^3)" % float(coef)
    if f == "R":
        return "K = %r T_f^3 / rho_f (rc_patch, radiative)" % float(coef)
    return "K = %r rho_f (lk_patch, chi rho)" % float(coef)


def ic_strings(cid):
    if is_new(cid):
        raise RuntimeError("ht_spec: %s is built by its original path (ht_fam), not by pa_spec's strings" % cid)
    return _P.ic_strings(cid)


def ic_numpy(np, cid, X, Y, Z):
    if is_new(cid):
        raise RuntimeError("ht_spec: %s: the IC check is the original path's (ht_fam.ic_check)" % cid)
    return _P.ic_numpy(np, cid, X, Y, Z)


def case_json(cid, coef=None, n_scale=1):
    if is_new(cid):
        raise RuntimeError("ht_spec: %s: the case JSON is the original path's (ht_fam)" % cid)
    return _P.case_json(cid, coef, n_scale)


# ------------------------------------------------------------------------------------------------ the two jobs' task lists
ARMS = ("HERM", "N2C", "N2W")
C0_RUNGS = (0, 1, 2, 3, 4)
C0_HERM_NEW = (4,)                 # HERM rungs 0..3 + the C0 reference are REUSED from campaign_2d_2 (job 32038445)


def herm_tasks(cid):
    if cid == "C0":
        return ["herm:C0:%d" % i for i in C0_RUNGS]
    return ["herm:%s:%d" % (cid, i) for i in range(n_ladder(fam_of(cid)))]


def arm_tasks(arm, cid):
    ts = herm_tasks(cid)
    if cid == "C0" and arm == "HERM":
        ts = ["herm:C0:%d" % i for i in C0_HERM_NEW]
    return ts


def ref_tasks(cid):
    """C0: reused; K and U (Sanaa 7 Dec): HERM self-references href:<case>:h / :h2 replace the RK3 legs; R: RK3 h, h/2"""
    if cid == "C0":
        return []
    if fam_of(cid) in HREF_FAMS:
        return ["href:%s:h" % cid, "href:%s:h2" % cid]
    return ["ref:%s:h" % cid, "ref:%s:h2" % cid]


def job_cases(job):
    """job 1: C0 + U0 (priority group 0, never overtaken), then the radiative R cases; job 2: the 8 K cases"""
    if job == 1:
        return [("C0", 0), ("U0", 0)] + [(c, 1) for c in R_IDS]
    if job == 2:
        return [(c, 1) for c in K_IDS_JOB2]
    raise KeyError(job)


def job_tasks(job):
    """[(group, arm or 'REF' / 'HREF', task)]: every arm's HERM / HERMES runs + the references, group order; the HERM
    self-references (HREF: K in job 2, U in job 1) are group 0 = the HEAD of the queue (never overtaken; job 1 with C0 /
    U)"""
    out, head = [], []
    for cid, g in job_cases(job):
        for arm in ARMS:
            out += [(g, arm, t) for t in arm_tasks(arm, cid)]
        for t in ref_tasks(cid):
            if t.startswith("href:"):
                head.append((0, "HREF", t))
            else:
                out.append((g, "REF", t))
    return head + out

# ------------------------------------------------------------------------------------------------ K from the developed state
# Sanaa 7 Dec: K starts from the STORED DEVELOPED START of the windowed runs (the warmed start t0 ~ 1.60-1.63 = the stored
# stock state at 1.6003562338377446 + 48 h_RK3 of RK3 under the smooth flux; sfc's reference stage), f = the windowed
# runs' f: the ljc build at the stock state with h_RK3 pinned to the record's (ljc.build_case), + the smooth flux with the
# record's d + smooth positivity sigma 0.5 (ltj.install_x); checked against the record's f / J f fingerprint at the
# warmed start (sfc.FP_TOL 1e-12).  Records (ORCD, read-only): the sfc reference record of each label (path 'record').
# dt rule: no constant dt <= dt_native divides both (2 - t0) and 2 (t0 irrational on the 0.1 / 2 grids; checked per rung
# by k_divisible) -> ONE constant dt = (8 - t0) / ceil((8 - t0) / dt_native) (t = 8 exact); saves at t0 (exact), 8 (exact)
# and at the step NEAREST to 2, 4, 6 (pa_run.on_grid's |t - x| < dt / 2), its time offset recorded (ht_kstart.json).
# The run clock is tau = t - t0 (pa_run.T_END = 8 - t0, T_SAVE = 0, 2 - t0, 4 - t0, 6 - t0, 8 - t0 bound per process).
K_START = {
    "K0p003": dict(label="KHr_64", t0=1.6187622828852974, warm_path="/orcd/scratch/orcd/010/sanaamz/inloop1/run_1/ladder/stage_pool/mirror/005/sanaamz/S5_3d/lean_two_jobs/work/run_ltj2/reference_start/KHr_64/h4_000000.npy", warm_sha256="37d72d666f5c34a0279d85e09efa19fce2f5635123dcb2e272cec448aeb5b08d", stock_t0=1.6003562338377446, stock_path="/orcd/scratch/orcd/010/sanaamz/inloop1/run_1/ladder/stage_pool/mirror/005/sanaamz/E31/DS/ref/KHr_64/h4_000000.npy", stock_sha256="79ff9ffff9645cfa3a291f5137a940640b1ade87987aa6fccb3251bf38a0dbd0", h_rk3=0.0003834593551573516, d=0.13150288086955494, fp=dict(f_norm=1.6693649998552444, jf_norm=16.11253189798817), record="inloop1/run_1/ladder/stage_pool/run_ltj2_out/json/halves_fullT_vs_ark3_3d/reference/KHr_64.json"),
    "K0p006": dict(label="KHk0p006_64", t0=1.6272251450419288, warm_path="/orcd/scratch/orcd/010/sanaamz/inloop1/khk6_1/ref_work/reference_start/KHk0p006_64/h4_000000.npy", warm_sha256="e72e54fcdb74cf2ad793349d63ecef4e5b758c0fed45d4c33359991f3def3e35", stock_t0=1.6003562338377446, stock_path="/orcd/scratch/orcd/010/sanaamz/inloop1/khk6_1/cases/KHk0p006_64/stock/h4_000000.npy", stock_sha256="9ad24b77c61a72e451ab32755ee4acde4e9986496e51f7f298376973239bcd79", h_rk3=0.0005597689834205025, d=0.1299110309517156, fp=dict(f_norm=1.5617030814248223, jf_norm=11.734563070415394), record="inloop1/khk6_1/ref_out/json/halves_fullT_vs_ark3_3d/reference/KHk0p006_64.json"),
    "K0p012": dict(label="KHk0p012_64", t0=1.617056682415093, warm_path="/orcd/scratch/orcd/010/sanaamz/inloop1/khk6_1/ref_work/reference_start/KHk0p012_64/h4_000000.npy", warm_sha256="4554a801e6e1e7d765bb5ed371b2cf9d11b7a6cfa5e506ddaa740d51ab18543c", stock_t0=1.6003562338377446, stock_path="/orcd/scratch/orcd/010/sanaamz/inloop1/khk6_1/cases/KHk0p012_64/stock/h4_000000.npy", stock_sha256="f8e2f604ff36057129215a6d6d3b9a751eae0f9fa50caceb3b5eb8ac6d81ae74", h_rk3=0.0003479260120280882, d=0.12960545268770018, fp=dict(f_norm=1.1886236011470994, jf_norm=14.893987043335708), record="inloop1/khk6_1/ref_out/json/halves_fullT_vs_ark3_3d/reference/KHk0p012_64.json"),
    "K0p015": dict(label="KHk0p015_64", t0=1.613502760796465, warm_path="/orcd/scratch/orcd/010/sanaamz/inloop1/khk6_1/ref_work/reference_start/KHk0p015_64/h4_000000.npy", warm_sha256="73772f1b9db954c8991e2afdd201bb2137cec2c6f42c2c3b678fc1abfd00658b", stock_t0=1.6003562338377446, stock_path="/orcd/scratch/orcd/010/sanaamz/inloop1/khk6_1/cases/KHk0p015_64/stock/h4_000000.npy", stock_sha256="11e4646e87aef7b275810ce624522cedcd6fc361419ad93ef1a177c7c5f81125", h_rk3=0.00027388597830667316, d=0.12962861828487918, fp=dict(f_norm=1.0532052006059196, jf_norm=17.883541818052908), record="inloop1/khk6_1/ref_out/json/halves_fullT_vs_ark3_3d/reference/KHk0p015_64.json"),
    "K0p019": dict(label="KHk0p019_64", t0=1.610532057418651, warm_path="/orcd/scratch/orcd/010/sanaamz/inloop1/khk6_1/ref_work/reference_start/KHk0p019_64/h4_000000.npy", warm_sha256="1823431a2364e280f8ca84dfb44ad8a3d98b72b52254dc4a36e0d21e09cf8929", stock_t0=1.6003562338377446, stock_path="/orcd/scratch/orcd/010/sanaamz/inloop1/khk6_1/cases/KHk0p019_64/stock/h4_000000.npy", stock_sha256="9daf119d23fcd070979fa9513c57ade2a723fcd323cae8e7363d26d58ec0dac5", h_rk3=0.00021199632460221785, d=0.12966568764311992, fp=dict(f_norm=0.9182728091494503, jf_norm=28.50360517495464), record="inloop1/khk6_1/ref_out/json/halves_fullT_vs_ark3_3d/reference/KHk0p019_64.json"),
    "K0p024": dict(label="KHk0p024_64", t0=1.6082425260564612, warm_path="/orcd/scratch/orcd/010/sanaamz/inloop1/khk6_1/ref_work/reference_start/KHk0p024_64/h4_000000.npy", warm_sha256="ae91459716d69f3fe80787164514da1f1d0488beb7cb91c95b090acda6b5986c", stock_t0=1.6003562338377446, stock_path="/orcd/scratch/orcd/010/sanaamz/inloop1/khk6_1/cases/KHk0p024_64/stock/h4_000000.npy", stock_sha256="136d6928bfe9e4c075321a467594b772c3d349d397d11e09ea790faaf9881100", h_rk3=0.0001642977545565972, d=0.12970006476984894, fp=dict(f_norm=1.024974757747102, jf_norm=45.55721067221425), record="inloop1/khk6_1/ref_out/json/halves_fullT_vs_ark3_3d/reference/KHk0p024_64.json"),
    "K0p0336": dict(label="KHk0p0336_64", t0=1.60582432472566, warm_path="/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1/ref_work/reference_start/KHk0p0336_64/h4_000000.npy", warm_sha256="347491a10c3b92f24b0b14394fb74b0d10a5e69d5e7f8b6cad425189fc17cc23", stock_t0=1.6003562338377446, stock_path="/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1/cases/KHk0p0336_64/stock/h4_000000.npy", stock_sha256="5a18f951f52e9f9d428293919e891666c85062976361bbb375ca1bbc0352c448", h_rk3=0.00011391856016490714, d=0.12972558660075334, fp=dict(f_norm=1.6653879029711292, jf_norm=96.71838632611654), record="inloop1/cs16/run_1/ref_out/json/halves_fullT_vs_ark3_3d/reference/KHk0p0336_64.json"),
    "K0p048": dict(label="KHk0p048_64", t0=1.6040356755088332, warm_path="/orcd/scratch/orcd/010/sanaamz/inloop1/khk6_1/ref_work/reference_start/KHk0p048_64/h4_000000.npy", warm_sha256="1d453314586ab6a29cea5daf891bbd9841285af8cde915e39324cedb3f0c048e", stock_t0=1.6003562338377446, stock_path="/orcd/scratch/orcd/010/sanaamz/inloop1/khk6_1/cases/KHk0p048_64/stock/h4_000000.npy", stock_sha256="130be481ddd7c66c6eaa43daed3b9b8dcc9201939d49082d7c5e0a3cfe47134f", h_rk3=7.665503481434584e-05, d=0.12970721072066108, fp=dict(f_norm=2.780973449468038, jf_norm=182.17501213333426), record="inloop1/khk6_1/ref_out/json/halves_fullT_vs_ark3_3d/reference/KHk0p048_64.json"),
}
K_START_SIGMA = 0.5                       # ltj.SIGMA = spos.SIGMA (the windowed runs' smooth positivity)
K_FP_TOL = 1e-12                          # sfc.FP_TOL
K_ACTIVE = {"cid": None}                  # the K case of this process (ht_fam.bind): rungs("K") follow its t0


def k_t0(cid):
    return float(K_START[cid]["t0"])


def k_rungs(cid, t0=None):
    """K rungs from the windowed start: dt = (8 - t0) / ceil((8 - t0) / dt_native) (+ the two href legs)"""
    t0 = k_t0(cid) if t0 is None else float(t0)
    tau = T_END - t0
    out = []
    for n in KH_LADDER:
        dtn = KH_TW / n
        m = int(math.ceil(tau / dtn - 1e-9))
        out.append((int(n), tau / m, 1, m))
    m = out[-1][3]
    for tag, mult in (("href_h", 4), ("href_h2", 8)):
        out.append((tag, tau / (m * mult), 1, m * mult))
    return out


def k_tsave(cid):
    t0 = k_t0(cid)
    return tuple([0.0] + [x - t0 for x in (2.0, 4.0, 6.0, 8.0)])


def k_save_offsets(cid, i):
    """(target t, actual t of the nearest step, offset) per save time of rung i"""
    t0 = k_t0(cid)
    dt = k_rungs(cid)[i][1]
    out = []
    for x in (2.0, 4.0, 6.0, 8.0):
        k = int(round((x - t0) / dt))
        out.append((x, t0 + k * dt, t0 + k * dt - x))
    return out


def k_divisible(cid, i, slack=0.05, tol=1e-9):
    """the largest dt <= dt_native (within slack) dividing both (2 - t0) and 2, or None"""
    t0 = k_t0(cid)
    dtn = KH_TW / KH_LADDER[i]
    m2 = int(math.ceil(2.0 / dtn - 1e-12))
    while 2.0 / m2 >= (1.0 - slack) * dtn:
        r = (2.0 - t0) / (2.0 / m2)
        if abs(r - round(r)) < tol * max(1.0, r):
            return 2.0 / m2
        m2 += 1
    return None


# K0p003 (KHr_64) is HELD OUT of job 2 (laptop test 7 Dec): its windowed runs were built by the E31 lane (stock start
# E31/DS/ref/KHr_64/h4_000000.npy, sha 79ff9fff..., NOT on ORCD scratch), and the ljc rebuild at the warmed start misses
# the record's f / J f fingerprint by 5.6e-3 (> 1e-12): its f cannot be reproduced exactly here.  HT_K_INCLUDE_KHR=1
# puts it back (the child would still STOP on the fingerprint unless its stock state is supplied).
K_IDS_JOB2 = tuple(c for c in K_IDS if c != "K0p003" or os.environ.get("HT_K_INCLUDE_KHR") == "1")


def k_save_taus(cid, n=None):
    """the ACTUAL save times (run clock tau = t - t0) of the K test rungs at t 2, 4, 6: {rung: [tau_2, tau_4, tau_6]}
    (tau = k dt, k = round((x - t0) / dt): pa_run.on_grid's nearest step) and the distinct taus (the href branch times)"""
    t0 = k_t0(cid)
    rg = k_rungs(cid)
    per = {}
    for i in range(len(KH_LADDER) if n is None else n):
        dt = rg[i][1]
        per[i] = [int(round((x - t0) / dt)) * dt for x in (2.0, 4.0, 6.0)]
    taus = sorted({t for v in per.values() for t in v})
    return per, taus
