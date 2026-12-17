"""is_spec.py -- the in-solver SCREEN job (Sanaa's GO 16 Dec 2026, SPEC_insolver_screen_20261216): family G = the 2-D TG2
slab and 3-D TGV WINDOWS of the out-of-loop / in-loop lab records, run by pa_run's machinery unchanged as code (the
ht_spec / ht_fam pattern: names bound IN MEMORY per process by is_fam.bind).  Pure python (no jax / numpy at import).

Cases (lab labels used as case ids; every number below is copied from the lab record named in `record`, ORCD read-only):
  TG2k0p2_64   2-D training case (twod/tgv2d_k0p2): the FULL in-loop ladder (hermes_inloop_datagen run_1a manifest,
               13 N 93..184, dt = span / N, span 0.81603005477156 = the in-loop datagen's window)
  TG2k0p252_64 2-D unseen (selection) case: the 8 selection rows of hermes_retrain/run_1/manifest.csv (source own2_2 =
               big1/tg2_B_val/data_tg2), dt = W h_RK3 / N (= the manifest dt, checked bit for bit by test_is unit)
  TG2k0p4_64   2-D unseen: 9 selection rows, + the LONG run
  TGVk0p2_64   3-D training case (threed/kappa0_tgv_k0p2): the FULL in-loop ladder (run_1b, 13 N 123..220), + LONG
  TGVk0p4_64   3-D unseen: 10 selection rows (source d1 = hermes_night_20261129/d1/run/data_d1), + LONG
  TG2k0p2_64 also has the LONG run.
Start (every case) = the lab's warmed start h4_000000.npy (stock state at t 1.2 + 48 h_RK3 of RK3 at h_RK3 / 4 under the
smooth flux; the sfc reference record's start), t0 = the record's t0.  Context = the lab context of the stored records:
built at the STOCK state (t 1.2) with h_RK3 pinned to the record's (ljc._ctx_at h_pin: the scheme norm is taken there),
smooth flux with the record's d (lk_ctx.install_soft_flux), smooth positivity sigma 0.5 (spos.install), then the f / J f
fingerprint at the warmed start checked against the record (sfc.FP_TOL 1e-12); 2-D: tg2_chain.apply() + lk_chain hooks
(S6Slab: the z momentum taken as a zero field in the norm, symmetry_zero [3]).
Run clock tau = t - t0 (pa_run.T_END / T_SAVE bound per process, the ht K-windowed rule).
  window rung i  (N, dt): tau 0 -> span (march3 takes round(span / dt) = N steps), saves at tau 0, k_mid dt (k_mid = N // 2,
                 the mid-window error) and span (the window end)
  long rung      the MIDDLE rung of the case's ladder (index (n - 1) // 2 of the ascending ladder), from t0 to t = 8:
                 dt = (8 - t0) / ceil((8 - t0) / dt_rung) (t = 8 exact), saves at tau 0, at the step nearest to t = 2, 4, 6
                 (k = round((x - t0) / dt)) and 8
References: SSP-RK3 (pa_run.rk3_stepper's step, unchanged) at h = min(dt_min / 4, 0.8 sqrt(3) / lambda_max(J(u_start)))
and h / 2, tau 0 -> the case's last time, with BRANCH steps (one RK3 step of size tau_s - tau_n from the main state, side
branch, main march unchanged) at every distinct save time of the case's rungs; Richardson floor (8/7)|u_h - u_h2| / |u_h2|."""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
HT = os.path.join(S5, "hermes_test_eqs_20261207")
PA = os.path.join(S5, "paper_anchored_herm_20261206")
for _d in (HT, PA):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import ht_spec as _H  # noqa: E402  (pa_spec's interface + the K / R / U families; pa cases delegated unchanged)

T_END = 8.0
DT_OUT = _H.DT_OUT
PR_STEAM = _H.PR_STEAM
ORCD = "/orcd/scratch/orcd/010/sanaamz"
FP_TOL = 1e-12                               # sfc.FP_TOL
SPOS_SIGMA = 0.5                             # ltj.SIGMA = spos.SIGMA
INLOOP_SPAN = 0.81603005477156               # hermes_inloop_datagen run_1a / run_1b manifests 'span' (= cs_case TGV win x
#                                              h_parent = tg2_phys.T_PHYS)
LONG_T = (2.0, 4.0, 6.0, 8.0)

# ------------------------------------------------------------------------------------------------ the five lab cases
# From the sfc reference records (ref_out/json/halves_fullT_vs_ark3_3d/reference/<label>.json) and the stage setup
# records (cases/<label>/setup.json); file sha256 = sha256sum of the npy FILE (computed on ORCD 16 Dec, equal to the
# record's own value for every start and stock file).
_R2A = "big1/tg2_A_train"
_R2B = "big1/tg2_B_val"
_R3 = "inloop1/cs16/run_1"


def _paths(root, lab):
    return dict(start_path="%s/%s/ref_work/reference_start/%s/h4_000000.npy" % (ORCD, root, lab),
                stock_path="%s/%s/cases/%s/stock/h4_000000.npy" % (ORCD, root, lab),
                record="%s/%s/ref_out/json/halves_fullT_vs_ark3_3d/reference/%s.json" % (ORCD, root, lab),
                setup="%s/%s/cases/%s/setup.json" % (ORCD, root, lab),
                ref_dir="%s/%s/ref_work/reference/%s" % (ORCD, root, lab))


G_CASES = {
    "TG2k0p2_64": dict(
        dim=2, kappa0=0.2, role="train", lab_root=_R2A, t0=1.2155156137236582, stock_t0=1.2,
        h_rk3=0.0003232419525762125, W=2525, d=0.09643381052351004,
        fp=dict(f_norm=0.6519610507354936, jf_norm=13.470088148007365),
        start_sha256="39a435876c9aa2b7db164cdb5cc6841e28857baec3798e198629ddc6b0aed48d",
        start_array_sha256="bd5ed529655a066f96c75aa6a16f6802579953d98fd92acf997a348398739372",
        stock_sha256="d7fb5edb18a6b3f55d9d91a6e45a41eb6d8ad71931eb3971a80b52ba511449fb",
        record_sha256="5b0848574be7dbce8e2d9aa3268f466628564bca6a4dd9c668f6e93cdbb27b97", code_commit="46b248fe",
        ref_end_sha256="30db6ede33f717fb5d79ab7adf534097e68087249ed0784fb75c794b23828a6a",
        ladder=(93, 97, 102, 107, 112, 123, 130, 138, 147, 156, 165, 175, 184), span=INLOOP_SPAN,
        dt_rule="in-loop: dt = span / N (hermes_inloop_datagen/run_1a manifest; span 0.81603005477156)",
        ladder_src="hermes_inloop_datagen/run_1a/manifest.json case twod/tgv2d_k0p2 (13 runs)", long=True,
        **_paths(_R2A, "TG2k0p2_64")),
    "TG2k0p252_64": dict(
        dim=2, kappa0=0.252, role="select", lab_root=_R2B, t0=1.2122838603161155, stock_t0=1.2,
        h_rk3=0.00025591375658573864, W=3189, d=0.09644316217975897,
        fp=dict(f_norm=0.9397547379030133, jf_norm=25.143196236632885),
        start_sha256="3ec7a235a3b09961a36cf080a9af48463f38505ae8a973d25e99a486b13311df",
        stock_sha256="13994a776594eb51fb666925c3215948fe9381a933c89600cf49782dbff69f52",
        record_sha256="d17853c36e492b9559be61c94c484262fdba1886e74bb50485b1c69bb15dc7ed", code_commit="46b248fe",
        ref_end_sha256="3e3eec0805927404987f8d6e20bfe3bfb060158230c04135c3bf28d1f9ee1bd7",
        ladder=(123, 130, 138, 147, 156, 165, 175, 184), span=None,
        dt_rule="selection rows: dt = W h_RK3 / N (= hermes_retrain/run_1/manifest.csv dt, source own2_2)",
        ladder_src="hermes_retrain/run_1/manifest.csv include 1, split select", long=False,
        **_paths(_R2B, "TG2k0p252_64")),
    "TG2k0p4_64": dict(
        dim=2, kappa0=0.4, role="select", lab_root=_R2B, t0=1.2074181488906748, stock_t0=1.2,
        h_rk3=0.00015454476855572384, W=5280, d=0.09644208013445227,
        fp=dict(f_norm=1.547202556079548, jf_norm=65.10047805837227),
        start_sha256="a1207b6521c618eea164e6e7ebc062161a733da8822201579f69ec2925ef4b6f",
        stock_sha256="40f0fa28495732240d4623d7b18fe0cabf23bdec21ff77b67c7b318587c1c9ec",
        record_sha256="b5f06dfb27d977214776eba0f7f58a1624b9b6dd10e1e39e757eef3db913ec33", code_commit="46b248fe",
        ref_end_sha256="31ac9b512397722456b8bab51583ed29577c8b8a71653048e4441d90e2715ace",
        ladder=(123, 130, 138, 147, 156, 165, 175, 184, 200), span=None,
        dt_rule="selection rows: dt = W h_RK3 / N (= hermes_retrain/run_1/manifest.csv dt, source own2_2)",
        ladder_src="hermes_retrain/run_1/manifest.csv include 1, split select", long=True,
        **_paths(_R2B, "TG2k0p4_64")),
    "TGVk0p2_64": dict(
        dim=3, kappa0=0.2, role="train", lab_root=_R3, t0=1.209173763629387, stock_t0=1.2,
        h_rk3=0.00019112007561223164, W=4270, d=0.09821999389007506,
        fp=dict(f_norm=0.5512559133600535, jf_norm=8.532818493588957),
        start_sha256="d7a666ff7c11b65f0010d789fea65604b8c9acf52a6d0ea9cf802f6bf04ee5a3",
        start_array_sha256="a36eff88f96911a20f3874d09d409bc5f9fea1cd67dc01583d7b8a51e50b31f3",
        stock_sha256="1cb0803b1e3f4986737a6a2963000f8e3e5296892025d1172a8b35db1bc0cf73",
        record_sha256="0b2c3d6afbd62dba6e34e76e1818ffe4db826201700894fe5c8f04b11574e526", code_commit="ca9b3088",
        ref_end_sha256="7e53d082358d2946c5342fb2acd00cf6a61d4b3140eb1e7dd48b16f038eb65ca",
        ladder=(123, 130, 136, 138, 142, 147, 149, 156, 165, 175, 184, 200, 220), span=INLOOP_SPAN,
        dt_rule="in-loop: dt = span / N (hermes_inloop_datagen/run_1b manifest; span 0.81603005477156)",
        ladder_src="hermes_inloop_datagen/run_1b/manifest.json case threed/kappa0_tgv_k0p2 (13 runs)", long=True,
        **_paths(_R3, "TGVk0p2_64")),
    "TGVk0p4_64": dict(
        dim=3, kappa0=0.4, role="select", lab_root=_R3, t0=1.2043647499945058, stock_t0=1.2,
        h_rk3=9.093229155220568e-05, W=8974, d=0.09817505035847085,
        fp=dict(f_norm=0.9984363311179765, jf_norm=21.85994577741457),
        start_sha256="c9fef9d6380d7756d0f68554d5c66defe365faa719f905ec93d4de0e93cdf3b5",
        stock_sha256="202390823c501e295094a0cd830a3a6bd05df1711f425fd32034aac37946eadb",
        record_sha256="88fdd3d72d1bda900884e3f748e6e663fd0d9de08e38da0bc8be641f0294ff75", code_commit="ca9b3088",
        ref_end_sha256="5d30ed14c209774bf35e5d55eb4066a593ea4c282834546973982ff20a4aaa72",
        ladder=(123, 130, 138, 147, 156, 165, 175, 184, 200, 220), span=None,
        dt_rule="selection rows: dt = W h_RK3 / N (= hermes_retrain/run_1/manifest.csv dt, source d1)",
        ladder_src="hermes_retrain/run_1/manifest.csv include 1, split select", long=True,
        **_paths(_R3, "TGVk0p4_64")),
}
# the manifest dt of every selection row (hermes_retrain/run_1/manifest.csv, read 16 Dec): test_is unit checks
# W h_RK3 / N == these bit for bit, and the in-loop span / N == the run_1a / run_1b values given
MANIFEST_DT = {
    "TG2k0p252_64": {123: 0.006635032274405857, 130: 0.006277761305784004, 138: 0.005913833114144351,
                     147: 0.005551761698992656, 156: 0.0052314677548200034, 165: 0.004946114968193457,
                     175: 0.004663479827153831, 184: 0.004435374835608264},
    "TG2k0p4_64": {123: 0.006634116894099365, 130: 0.006276895215186322, 138: 0.00591301723169726,
                   147: 0.005550995768532121, 156: 0.005230746012655268, 165: 0.004945432593783163,
                   175: 0.004662836445566982, 184: 0.0044347629237729445, 200: 0.004079981889871109},
    "TGVk0p4_64": {123: 0.006634360848695071, 130: 0.006277126033765337, 138: 0.0059132346694890855,
                   147: 0.00555119989380608, 156: 0.005230938361471114, 165: 0.0049456144508454175,
                   175: 0.004663007910797107, 184: 0.004434926002116814, 200: 0.004080131921947469,
                   220: 0.0037092108381340627},
    "TG2k0p2_64": {184: 0.004434945949845435},
    "TGVk0p2_64": {220: 0.003709227521688909},
}
G_IDS = tuple(G_CASES)
ORDER = ("TGVk0p4_64", "TGVk0p2_64", "TG2k0p4_64", "TG2k0p2_64", "TG2k0p252_64")   # 3-D first (longest), then 2-D
FAMG = "G"
G_ACTIVE = {"cid": None, "rung": None}       # this process's case / rung (is_fam.bind): rungs('G'), T_SAVE['G']


def is_new(cid):
    return cid in G_CASES


def g(cid):
    return G_CASES[cid]


def span_of(cid):
    c = G_CASES[cid]
    return float(c["span"]) if c["span"] is not None else c["W"] * c["h_rk3"]


def window_dt(cid, N):
    c = G_CASES[cid]
    return (c["span"] / N) if c["span"] is not None else (c["W"] * c["h_rk3"]) / N


def long_index(cid):
    """the middle rung of the ascending ladder: index (n - 1) // 2"""
    return (len(G_CASES[cid]["ladder"]) - 1) // 2


def g_rungs(cid):
    """[(N, dt, 1, n_steps)] window rungs (ascending N = coarse -> fine) + ('long<N>', dt, 1, m) when the case has one"""
    c = G_CASES[cid]
    out = [(int(N), window_dt(cid, N), 1, int(N)) for N in c["ladder"]]
    if c["long"]:
        N = c["ladder"][long_index(cid)]
        tau = T_END - c["t0"]
        m = int(math.ceil(tau / window_dt(cid, N) - 1e-9))
        out.append(("long%d" % N, tau / m, 1, m))
    return out


def n_window(cid):
    return len(G_CASES[cid]["ladder"])


def is_long(cid, i):
    return int(i) >= n_window(cid)


def tau_end(cid, i):
    return (T_END - G_CASES[cid]["t0"]) if is_long(cid, i) else span_of(cid)


def save_taus(cid, i):
    """the run's save times on its own step grid (tau): window 0, k_mid dt, span; long 0, nearest steps to 2 / 4 / 6, 8"""
    rg = g_rungs(cid)[int(i)]
    dt, m = rg[1], rg[3]
    if not is_long(cid, i):
        return (0.0, (int(rg[0]) // 2) * dt, span_of(cid))
    t0 = G_CASES[cid]["t0"]
    return tuple([0.0] + [int(round((x - t0) / dt)) * dt for x in LONG_T[:-1]] + [T_END - t0])


def save_kinds(cid, i):
    """the label of each save time (same order as save_taus)"""
    if not is_long(cid, i):
        return ("start", "mid", "end")
    return ("start", "t2", "t4", "t6", "t8")


def ref_taus(cid):
    """every distinct save time of the case's rungs (tau), sorted; the reference legs branch at each"""
    out = set()
    for i in range(len(g_rungs(cid))):
        out.update(save_taus(cid, i)[1:])
    return sorted(out)


def ref_tau_end(cid):
    return max(tau_end(cid, i) for i in range(len(g_rungs(cid))))


def tag(t):
    """pa_run.save_state's file tag of a save time"""
    return ("%g" % t).replace(".", "p")


# ------------------------------------------------------------------------------------------------ pa_spec's interface
FAM = dict(_H.FAM)
FAM[FAMG] = dict(dim=None, N=64, gamma=5.0 / 3.0, T0=None, rho_min=None, s0=None, nu_anchor=1e-6,
                 paper="the lab TG2 / TGV windows (big1 tg2 / cs16 records), developed start, smooth flux + spos")
CFL = dict(_H.CFL)
CFL_WHY = dict(_H.CFL_WHY)
CFL_WHY[FAMG] = ("window rungs: the in-loop ladder (training cases) or the selection rows (unseen cases) over the lab "
                 "window from its developed start; long rung: the middle rung's dt snapped to (8 - t0) / m")
T_SAVE = dict(_H.T_SAVE)
T_EARLY = dict(_H.T_EARLY)
T_SAVE[FAMG] = (0.0,)                        # bound per process (is_fam.bind) to save_taus(case, rung)
T_EARLY[FAMG] = None
CASES = tuple(_H.CASES) + tuple((cid, FAMG, "is", None, "in-solver screen, %s" % G_CASES[cid]["role"]) for cid in G_IDS)
HERM_CASES = tuple(_H.HERM_CASES) + G_IDS
ORDER_2D = _H.ORDER_2D
ORDER_3D = _H.ORDER_3D
LAW_N = _H.LAW_N
trace_imports = _H.trace_imports


def fam_of(cid):
    return FAMG if cid in G_CASES else _H.fam_of(cid)


def case(cid):
    if cid not in G_CASES:
        return _H.case(cid)
    c = G_CASES[cid]
    d = dict(FAM[FAMG], dim=c["dim"], shape=((64, 64, 64) if c["dim"] == 3 else (64, 64, 5)))
    return dict(d, id=cid, fam=FAMG, law="is", D=None, role=c["role"], coef=c["kappa0"])


def rungs(fam, s0=None, dxm=None):
    if fam == FAMG:
        if G_ACTIVE["cid"] is None:
            raise RuntimeError("is_spec: rungs('G') before is_fam.bind set the case")
        return g_rungs(G_ACTIVE["cid"])
    return _H.rungs(fam, s0, dxm)


def dx_min(fam):
    return 1.0 / 64 if fam == FAMG else _H.dx_min(fam)


def coef_of(cid):
    return float(G_CASES[cid]["kappa0"]) if cid in G_CASES else _H.coef_of(cid)


def coef_estimate(cid, dt_c=None):
    return coef_of(cid) if cid in G_CASES else _H.coef_estimate(cid, dt_c)


def nu_of(cid, coef):
    return 1e-6 if cid in G_CASES else _H.nu_of(cid, coef)


def k_law_str(cid, coef):
    if cid in G_CASES:
        return "lambda T: %r * T**3 (K = kappa0 T^3, mu 1e-6: the TGV parent's law)" % float(coef)
    return _H.k_law_str(cid, coef)


def ic_strings(cid):
    if cid in G_CASES:
        raise RuntimeError("is_spec: %s starts from the stored lab start (is_fam)" % cid)
    return _H.ic_strings(cid)


def ic_numpy(np, cid, X, Y, Z):
    if cid in G_CASES:
        raise RuntimeError("is_spec: %s: the start check is is_fam.ic_check" % cid)
    return _H.ic_numpy(np, cid, X, Y, Z)


def case_json(cid, coef=None, n_scale=1):
    if cid in G_CASES:
        raise RuntimeError("is_spec: %s: the case JSON is the lab builder's (is_fam)" % cid)
    return _H.case_json(cid, coef, n_scale)


# ------------------------------------------------------------------------------------------------ arms / tasks
ARMS = ("HERM", "LPWs2", "Ws0", "Ws2")
NETS = {   # in-memory ht_n2.ARMS entries (is_run): all n2w12, 565 parameters
    "LPWs2": dict(name="LPW_s2", arch="n2w12", params=565,
                  sha256="5817a175a4fa5601496048cd04baf0f8443a320251a9a4097d6abd4e57db459b",
                  src=ORCD + "/big1/train_1c_1/train/LPW_s2/params_final.pkl"),
    "Ws0": dict(name="W_s0", arch="n2w12", params=565,
                sha256="41cd333313f58c147ee440222637ef44be039be3c808047860e734df93ba625e",
                src=ORCD + "/hermes_inloop_retrain/run_1/train/W_s0/params_final.pkl"),
    "Ws2": dict(name="W_s2", arch="n2w12", params=565,
                sha256="d2cff13d8f1d65caf0648c8b66f8fcf2e9fa0cf08a9c172f74d942479bd0b702",
                src=ORCD + "/hermes_retrain/run_1/train/W_s2/params_final.pkl"),
}
ARM_NAMES = {"HERM": "HERM", "LPWs2": "HERMES-LPW_s2", "Ws0": "HERMES-W_s0", "Ws2": "HERMES-W_s2"}


def herm_tasks(cid):
    return ["herm:%s:%d" % (cid, i) for i in range(len(g_rungs(cid)))]


def ref_tasks(cid):
    return ["ref:%s:h" % cid, "ref:%s:h2" % cid]


def job_tasks():
    """[(arm or 'REF', task)]: the reference legs first (needed by every error), then every arm's runs"""
    out = []
    for cid in ORDER:
        out += [("REF", t) for t in ref_tasks(cid)]
    for cid in ORDER:
        for arm in ARMS:
            out += [(arm, t) for t in herm_tasks(cid)]
    return out


# ------------------------------------------------------------------------------------------------ what is NOT in this job
HELD = dict(
    oned=("1-D (F3_steep_shock, F4_two_front_diffusive, F6_n0p7 at M 512 / 1024 / 2048 = 24 selection runs per arm; "
          "F6_n3 M 1024, 20 in-loop rungs per arm): HELD -- the 1-D lab hermlocked + HERMES variant-V wrapper and the "
          "Radau refcache path are not in this tree (lab 1-D runner lives outside the S5 tree); not improvised"),
    kh="KH: not in this job (Sanaa's answer 5)")
