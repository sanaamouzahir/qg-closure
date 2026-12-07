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
    """[(N_native, dt, n_per_out = 1, n_steps)] coarse -> fine; dt = 2 / ceil(2 N / T_W)"""
    f = NEW_FAM[fam]
    out = []
    for n in f["ladder"]:
        dt, m = snap(f["T_W"] / n)
        out.append((int(n), dt, 1, int(round(T_END / dt))))
    return out


def c_rung(s0, dxm, cfl):
    """pa_spec.rungs' formula for one CFL (checked equal to pa_spec.rungs on the 4 pa CFLs by test_ht_fam)"""
    n_out = int(math.ceil(DT_OUT * s0 / (dxm * cfl)))
    dt = DT_OUT / n_out
    return (cfl, dt, n_out, int(round(T_END / dt)))


def rungs(fam, s0=None, dxm=None):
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
    return ["herm:%s:%d" % (cid, i) for i in range(len(NEW_FAM[fam_of(cid)]["ladder"]))]


def arm_tasks(arm, cid):
    ts = herm_tasks(cid)
    if cid == "C0" and arm == "HERM":
        ts = ["herm:C0:%d" % i for i in C0_HERM_NEW]
    return ts


def ref_tasks(cid):
    return [] if cid == "C0" else ["ref:%s:h" % cid, "ref:%s:h2" % cid]


def job_cases(job):
    """job 1: C0 + U0 (priority group 0, never overtaken), then the radiative R cases; job 2: the 8 K cases"""
    if job == 1:
        return [("C0", 0), ("U0", 0)] + [(c, 1) for c in R_IDS]
    if job == 2:
        return [(c, 1) for c in K_IDS]
    raise KeyError(job)


def job_tasks(job):
    """[(group, arm or 'REF', task)]: every arm's HERM / HERMES runs + the references, group order"""
    out = []
    for cid, g in job_cases(job):
        for arm in ARMS:
            out += [(g, arm, t) for t in arm_tasks(arm, cid)]
        out += [(g, "REF", t) for t in ref_tasks(cid)]
    return out
