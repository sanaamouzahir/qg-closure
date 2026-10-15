"""E31 DXA: spatial-convergence checks of the remaining E31 cases (Sanaa 2026-10-14: convergence checks before Stage 1,
priority over the WENO fixes).  ONE change per case = the grid; the fine/coarse state is the parent pipeline's own state
at the same physical time (template: code/CDX, the cloud check; its helpers restrict2 / totals / rel_l2_per_var are
imported, not re-implemented -- L011).  Pure python (no jax): constants, case tables, comparison points, and the
in-memory registry patches.

Pairs (ORCD read 2026-10-14 ~21:15, lane DXALL; every t / h below is the state.json value, recorded verbatim):
  KHr    coarse KHr_64  (E4 L4 'KHr', P3 KH_k2 N64_t2.0 data_1.6003562338.h5)        t0 1.6003562338377446  h 3.8346e-4
         fine   KHr_128 (E4 L4 'KHr' at 128 = the SAME nominal output '1.600' of N128_t2.0: data_1.6000856081.h5;
                the per-grid rmin rule picked it; verified True; steps.csv row 46385, heat_cp)
                                                                                     t0 1.6000856080710155  h 9.3302e-5
                -> REUSED as is (no rebuild: a rebuild by E4's builder from the same h5 is this state).  t0 offset
                   -2.706e-4 = -0.71 h_64 = -2.90 h_128 (the outputs are 0.05 apart: 1.55 / 1.60 / 1.65).
  B2     coarse B2_64   (E2 'B2', P2 C3 N64_t1.2 data_0.5020680671.h5)                 t0 0.5020680670647895  h 4.3337e-3
         fine   B2_128  (E2 'B2' at 128, P2 C3 N128_t1.2 data_0.5007575822.h5, verified True, heat_cp)
                                                                                     t0 0.5007575822120252  h 1.0115e-3
                -> the N128 run holds ONE output near 0.5 (data_0.5007575822.h5; next outputs far away), so "the
                   output nearest 0.50207" IS the existing E2 B2_128: REUSED, not rebuilt.  Residual t0 offset
                   -1.3105e-3 = -0.302 h_64 = -1.296 h_128 (documented; the dx diagnostic interpolates the 64^3
                   reference in time, the CDX rule).
  H1     no P2 256^3 run exists (ORCD: no N256 under P2_point_explosion) and 256^3 does not fit an L40S (below) ->
         the check is at the COARSER pair 64^3 -> 128^3:
         coarse H1_64   (E2 'H1', P2 Q10 N64_t1.2 data_1.1000093073.h5, verified)      t0 1.1000093072655746  h 1.1149e-5
         fine   H1_128  (the E31 case)                                                 t0 1.1000020124797114  h 2.8021e-6
  Q1a    same reason, pair 64^3 -> 128^3:
         coarse Q1a_64  (E4 L7 'Q1a', P2 Q1 N64_t1.2 data_0.6000233500.h5, verified)   t0 0.6000233500242771  h 9.2677e-5
         fine   Q1a_128 (the E31 case)                                                 t0 0.6000003901903609  h 2.3097e-5
  HOT    coarse HOT_64  (E11 trackD HOTCOND_64, E8b build_hotcond: T = Tbg (1 + 3 exp(-r^2 / 2 sigma^2)), uniform p,
                zero velocity, Tbg 0.392556133496859, p 6e-4, sigma 6 dx_64, centre (0.5, 0.5, 0.5); t0 0, h = dt_cond)
         fine   HOT_128 = NEW state ('HOTCOND', 128) built from the same formula with the same PHYSICAL width
                (sigma = 6 dx_64 = 12 dx_128) by code/DXA/dxa_prep_hot.py; unit h = h_64 / 4 exactly (declared: the
                128^3 times are then exact multiples of the 64^3 checkpoints; the measured 128^3 dt_cond is recorded).
  TGVL   restriction diff only (no new run): DS refs TGV128 (every 10 h, to 1200) vs TGV64 (every h, to 600).
Memory, 256^3 on an L40S (48 GB): the 128^3 WENO5-Z + exact cell was estimated at ~25 GB (CDX); every grid-sized term
scales by 8 -> ~200 GB at 256^3 (one state 671 MB; a 200-vector Krylov space alone 134 GB).  Does not fit; hence the
64/128 pair for H1 / Q1a.
"""
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
CDX_DIR = os.path.join(CODE, "CDX")
import sys  # noqa: E402
if CDX_DIR not in sys.path:
    sys.path.insert(0, CDX_DIR)
import cdx_state as CS  # noqa: E402  (restrict2, totals, rel_l2_per_var, VARS: reused)

restrict2, totals, rel_l2_per_var, VARS = CS.restrict2, CS.totals, CS.rel_l2_per_var, CS.VARS

P31 = "/orcd/pool/005/sanaamz/E31"
PREP_ROOT = os.path.join(P31, "states", "prep")
EXP_REMOTE = "/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/experiments"   # ORCD (~ = home)

# -------------------------------------------------------------------------------------------------- state constants
ST_ = {   # (state, grid): t0, h (state.json values, ORCD read 2026-10-14)
    ("KHr", 64): (1.6003562338377446, 0.0003834593551573516),
    ("KHr", 128): (1.6000856080710155, 9.330245851977644e-05),
    ("B2", 64): (0.5020680670647895, 0.004333687743690049),
    ("B2", 128): (0.5007575822120252, 0.001011453420219382),
    ("H1", 64): (1.1000093072655746, 1.1148977326439335e-05),
    ("H1", 128): (1.1000020124797114, 2.802058165838502e-06),
    ("Q1a", 64): (0.6000233500242771, 9.26772636030474e-05),
    ("Q1a", 128): (0.6000003901903609, 2.3096753100284842e-05),
    ("HOTCOND", 64): (0.0, 3.2304790146553213e-08),
    ("TGVr", 64): (1.200002502511097, 0.00040801502738578),
    ("TGVr", 128): (1.2000250241207746, 0.0001019992646953953),
}
HOT_STATE, HOT_GRID = "HOTCOND", 128
HOT_DIR = os.path.join(PREP_ROOT, "HOTCOND_128")
HOT_H64 = ST_[("HOTCOND", 64)][1]
ST_[("HOTCOND", 128)] = (0.0, HOT_H64 / 4.0)          # declared unit: h_64 / 4 exactly (dt_cond_128 measured, recorded)
HOT64_DESC = {"T_background": 0.392556133496859, "p_uniform": 0.0006, "sigma_cells_64": 6.0,
              "center": [0.5, 0.5, 0.5], "u_sha256_64": "66e4703acc4da46fe187d1f5f6728a949d99870a15470639d3a01ef3b9550ab6"}


def win_floor(fine, coarse, Kc, which="fine"):
    """Largest number of `which`-grid units whose end lies inside the other grid's window of Kc units (same physical
    time).  fine/coarse = (state, grid) keys; which = 'fine' -> fine units inside the coarse window, 'coarse' ->
    coarse units inside the fine window."""
    (t0f, hf), (t0c, hc) = ST_[fine], ST_[coarse]
    if which == "fine":
        return int(math.floor((t0c + Kc * hc - t0f) / hf + 1e-9))
    return int(math.floor((t0f + Kc * hf - t0c) / hc + 1e-9))


K_KHr128 = win_floor(("KHr", 128), ("KHr", 64), 400)                  # 1646 (1646.84)
K_B2128 = win_floor(("B2", 128), ("B2", 64), 400)                     # 1715 (1715.14)
K_H164 = win_floor(("H1", 128), ("H1", 64), 9000, "coarse")           # 2261 (2261.30)
KX_H164 = win_floor(("H1", 128), ("H1", 64), 13500, "coarse")         # 3392 (3392.28)
K_Q1a64 = win_floor(("Q1a", 128), ("Q1a", 64), 2700, "coarse")        # 672 (672.64)
KX_Q1a64 = win_floor(("Q1a", 128), ("Q1a", 64), 4050, "coarse")       # 1009 (1009.08)
assert (K_KHr128, K_B2128, K_H164, KX_H164, K_Q1a64, KX_Q1a64) == (1646, 1715, 2261, 3392, 672, 1009), \
    (K_KHr128, K_B2128, K_H164, KX_H164, K_Q1a64, KX_Q1a64)
# the 64^3 heater REFERENCES run one unit further (ceil) than the scheme windows (floor), so that the fine window's
# last time (13500 / 4050 h_128 = 3392.28 / 1009.08 h_64) is bracketed by two saved 64^3 states
KREF_H164 = int(math.ceil((ST_[("H1", 128)][0] + 13500 * ST_[("H1", 128)][1] - ST_[("H1", 64)][0]) / ST_[("H1", 64)][1]))
KREF_Q1a64 = int(math.ceil((ST_[("Q1a", 128)][0] + 4050 * ST_[("Q1a", 128)][1] - ST_[("Q1a", 64)][0])
                           / ST_[("Q1a", 64)][1]))
assert (KREF_H164, KREF_Q1a64) == (3393, 1010), (KREF_H164, KREF_Q1a64)
HOT_NINT = 31
HOT_REF_K = 4 * 3100                                                    # 12400 h_128 = 3100 h_64 = 31 x 100 h_64

# -------------------------------------------------------------------------------------------------- runner cases
# our scheme (locked base: linear + exact, ramp).  M in units of the case's own h.  Rungs: 1x; the coarse grid's
# linear + exact ceiling and its first failing rung (same M in own units AND the physically equal dt); cells with
# fewer than 5 steps are not used.  Linear + exact ceilings measured on the existing grid (E31 entries, 14 Oct):
# KHr_64 75 ok / 100 failed_step; B2_64 none (1x failed_step); H1_128 2600 ok / 3000 failed_step (ext);
# Q1a_128 50..400 ok, 540 failed_step (10, 20 also fail); HOT_64 2450 ok / 3000 failed_step.
RCASES = {
    # case: Z.CASES (E26 case table) entry + CASES31 entry
    "KHr_128": dict(state="KHr", grid=128, kind="flow", arm="gt", fam="KHr", family="taylor_green",
                    name="Kelvin-Helmholtz 128^3 at the KHr_64 time (DXA grid check)",
                    c31=dict(fam="S", K=K_KHr128, Kext=None, ladder=[1, 75, 100, 150, 200, 308], h_spec=9.33e-5)),
    "B2_128": dict(state="B2", grid=128, kind="flow", arm="b", fam="B2", family="blast",
                   name="blast 128^3 at the B2_64 time (DXA grid check)",
                   c31=dict(fam="K", K=K_B2128, Kext=None, ladder=[1, 2, 4, 10], h_spec=1.01e-3)),
    "H1_64": dict(state="H1", grid=64, kind="heater", arm="g", fam="H1", family=None,
                  name="strong heater 64^3 (DXA grid check, coarse twin of H1_128)",
                  c31=dict(fam="H", K=K_H164, Kext=KX_H164, ladder=[1, 653, 754], h_spec=1.11e-5)),
    "Q1a_64": dict(state="Q1a", grid=64, kind="heater", arm="g", fam="Q1a", family=None,
                   name="weak heater 64^3 (DXA grid check, coarse twin of Q1a_128)",
                   c31=dict(fam="H", K=K_Q1a64, Kext=KX_Q1a64, ladder=[1, 5, 12, 100, 135], h_spec=9.27e-5)),
    "HOT_128": dict(state="HOTCOND", grid=128, kind="heater", arm="i5g", fam="HOTCOND", family=None, hot=True,
                    nsteps=30, name="hot conduction bump 128^3 (DXA grid check; unit dt_cond_64 / 4)",
                    c31=dict(fam="H", K=None, Kext=None, nint=HOT_NINT, ladder=[200, 2450, 9800, 12000],
                             h_spec=8.08e-9)),
}
for _c, _v in RCASES.items():
    _v["t0"], _v["h"] = ST_[(_v["state"], _v["grid"])]
    _v["c31"]["name"] = _v["name"]
HOT_CASES_ADD = ("HOT_128",)
WENO_ADD = ("B2_128", "Q1a_64")          # mirror the coarse/fine twin: B2_64, Q1a_128 are E36_WENO cases (+lin arm)
REFS_ADD = {
    "KHr_128": {"dir": P31 + "/DS/ref", "key": "KHr_128", "recon": "UPWIND5",
                "src": "lane DS driver REF KHr_128 (DXA, linear, RK3 h/4, 0..1646)"},
    "B2_128": {"dir": P31 + "/DS/ref", "key": "B2_128", "recon": "UPWIND5",
               "src": "lane DS driver REF B2_128 (DXA, linear, RK3 h/4, 0..1715)"},
    "B2_128@WENO5Z": {"dir": P31 + "/DS/ref", "key": "B2_128_wz", "recon": "WENO5Z",
                      "src": "lane DS driver REF B2_128_wz (DXA, WENO5-Z, optional arm)"},
    "H1_64": {"dir": P31 + "/ref", "key": "H1_64", "recon": "UPWIND5", "src": "lane DH driver REF H1_64 (DXA)"},
    "Q1a_64": {"dir": P31 + "/ref", "key": "Q1a_64", "recon": "UPWIND5", "src": "lane DH driver REF Q1a_64 (DXA)"},
    "HOT_128": {"dir": P31 + "/ref", "key": "HOT_128", "recon": "UPWIND5",
                "src": "lane DH driver REF HOT_128 (DXA, to 12400 h_128 = 3100 h_64)"},
}


def register_cases(Z, GB=None):
    """E26 case-table entries (setdefault: an existing key is never changed).  Call BEFORE Z.bind()."""
    for c, v in RCASES.items():
        d = {k: v[k] for k in ("state", "grid", "kind", "arm", "fam", "name", "t0", "h")}
        d.update(K=v["c31"]["Kext"] or v["c31"]["K"] or HOT_REF_K, ladder=list(v["c31"]["ladder"]), lock=[],
                 cbase=[10], ref="own", group="DXA")
        if v.get("hot"):
            d.update(hot=True, nsteps=v["nsteps"])
        Z.CASES.setdefault(c, d)
        if GB is not None and v.get("family"):
            GB.STATE_FAMILY.setdefault(v["state"], v["family"])
    return list(RCASES)


def cases31():
    return {c: dict(v["c31"]) for c, v in RCASES.items()}


def register_e6(ST):
    """('HOTCOND', 128) -> the E31 pool prep folder (idempotent); every other state resolves exactly as before."""
    ST.STATES.setdefault(HOT_STATE, {"source": "e8", "limiters": "on", "heater": False})
    if not getattr(ST.state_dir, "_dxa", False):
        orig = ST.state_dir

        def state_dir(state, grid):
            if state == HOT_STATE and int(grid) == HOT_GRID:
                return HOT_DIR
            return orig(state, grid)
        state_dir._dxa = True
        state_dir._orig = orig
        ST.state_dir = state_dir
    assert ST.state_files(HOT_STATE, HOT_GRID)["u"] == os.path.join(HOT_DIR, "output", "state.npy")
    return ST.state_files(HOT_STATE, HOT_GRID)


def patch_make_ctx(Z):
    """E26's make_ctx sends every hot case to E16's make_ctx('HOT_64') (64^3 only, sha-locked).  For HOT_128 only:
    the same steps on ('HOTCOND', 128) -- registry entry (source e8), folder redirect, Ctx, h / t0 / dtype asserts,
    recon_info (LinState: linear weights; the HOTCOND f difference is recorded, as for HOT_64).  Idempotent; every
    other case calls the original."""
    if getattr(Z.make_ctx, "_dxa", False):
        return
    orig = Z.make_ctx

    def make_ctx(case):
        if case not in HOT_CASES_ADD:
            return orig(case)
        cs = Z.CASES[case]
        import e6_state as ST
        register_e6(ST)
        cx = Z.WK.Ctx(cs["state"], cs["grid"])
        assert abs(cx.S.h_rk3 / cs["h"] - 1.0) <= 1e-12, ("h_RK3", case, cx.S.h_rk3, cs["h"])
        assert abs(cx.S.t - cs["t0"]) <= 1e-12, ("t0", case, cx.S.t, cs["t0"])
        assert cx.S.u.dtype == Z.jnp.float64
        cx.recon_info = Z.recon_info(cx)
        Z.X.CX = cx
        return cx
    make_ctx._dxa = True
    make_ctx._orig = orig
    Z.make_ctx = make_ctx


# -------------------------------------------------------------------------------------------------- reference sets
def map_time(fine, coarse, cf):
    """Coarse-grid position x (in coarse units) of the fine time t0_f + cf h_f."""
    (t0f, hf), (t0c, hc) = ST_[fine], ST_[coarse]
    return (t0f + cf * hf - t0c) / hc


def bracket(fine, coarse, cfs, Kc):
    """Coarse units bracketing each fine comparison time (floor, ceil), inside [0, Kc]."""
    out = set()
    for cf in cfs:
        x = map_time(fine, coarse, cf)
        if x < 0:
            out.add(0)
            continue
        a = int(math.floor(x + 1e-12))
        out |= {min(a, Kc), min(a + 1, Kc)}
    return sorted(out)


# fine comparison points (all saved by the fine reference)
PTS = {
    "KHr": [0] + list(range(100, 1601, 100)) + [K_KHr128],
    "B2": [0] + list(range(100, 1701, 100)) + [K_B2128],
    "TGVL": list(range(0, 1201, 100)),
    "H1": [0] + list(range(1350, 13501, 1350)),          # H1_128 checkpoints (multiples of 450)
    "Q1a": [0] + list(range(450, 4051, 450)),            # Q1a_128 checkpoints (multiples of 450)
    "HOT": [4 * c for c in (0, 50, 100, 200, 500, 1000, 1550, 2000, 3100)],   # 4 x HOT_64 checkpoints
}
NCHK = {"H1_64": 226, "Q1a_64": 67}
DH_ADD = {   # lane DH driver cases (refs only; DH dict format)
    "H1_64": {"K": K_H164, "Kext": KREF_H164, "ladder": [1, 653, 754], "cbase": [NCHK["H1_64"]],
              "ncheck": NCHK["H1_64"], "ts": 100,
              "extra": bracket(("H1", 128), ("H1", 64), PTS["H1"], KREF_H164) + [KX_H164]},
    "Q1a_64": {"K": K_Q1a64, "Kext": KREF_Q1a64, "ladder": [1, 5, 12, 100, 135], "cbase": [NCHK["Q1a_64"]],
               "ncheck": NCHK["Q1a_64"], "ts": 100,
               "extra": bracket(("Q1a", 128), ("Q1a", 64), PTS["Q1a"], KREF_Q1a64) + [KX_Q1a64]},
    "HOT_128": {"nint": HOT_NINT, "ladder": [200, 400], "ts": 100, "hot": True, "extra": list(PTS["HOT"])},
}
assert HOT_NINT * max(DH_ADD["HOT_128"]["ladder"]) == HOT_REF_K
DS_ADD = {   # lane DS driver cases (refs only; CDX format)
    "KHr_128": dict(state="KHr", grid=128, fam="KHr", t0=ST_[("KHr", 128)][0], h=ST_[("KHr", 128)][1], K=K_KHr128,
                    KX=K_KHr128, ladder=[1, 75, 100, 150, 200, 308], every=20, every8=20, h8=True, h8_with_h2=True,
                    refs_only=True, name="Kelvin-Helmholtz 128^3 at the KHr_64 time (DXA)"),
    "B2_128": dict(state="B2", grid=128, fam="B2", t0=ST_[("B2", 128)][0], h=ST_[("B2", 128)][1], K=K_B2128,
                   KX=K_B2128, ladder=[1, 2, 4, 10], every=20, every8=20, h8=True, h8_with_h2=True, refs_only=True,
                   name="blast 128^3 at the B2_64 time (DXA)"),
}
DS_ADD["B2_128_wz"] = dict(DS_ADD["B2_128"], name=DS_ADD["B2_128"]["name"] + " [WENO5-Z]", recon="WENO5Z")
DS_SELECTED = ["KHr_128", "B2_128", "B2_128_wz"]           # run only when named in E31DS_CASES

# -------------------------------------------------------------------------------------------------- dx diagnostic
# arm -> (fine ref dir, coarse ref dir, coarse temporal e_ref at T (stage-0 Table B) or None = read the DH REFCHK rows)
PAIRS = {
    "KHr": dict(fine=("KHr", 128), coarse=("KHr", 64), Kc=400, exact=False,
                arms={"linear upwind-5": (P31 + "/DS/ref/KHr_128", P31 + "/DS/ref/KHr_64", 3.93e-11)}),
    "B2": dict(fine=("B2", 128), coarse=("B2", 64), Kc=400, exact=False,
               arms={"linear upwind-5": (P31 + "/DS/ref/B2_128", P31 + "/K/ref/B2_64_lin", 2.21e-5),
                     "WENO5-Z": (P31 + "/DS/ref/B2_128_wz", P31 + "/K/ref/B2_64", 1.21e-7)},
               optional_arms=("WENO5-Z",)),
    "TGVL": dict(fine=("TGVr", 128), coarse=("TGVr", 64), Kc=600, exact=False,
                 arms={"linear upwind-5": (P31 + "/DS/ref/TGV128", P31 + "/DS/ref/TGV64", 2.8e-12)}),
    "H1": dict(fine=("H1", 128), coarse=("H1", 64), Kc=KREF_H164, exact=False,
               arms={"linear upwind-5": (P31 + "/ref/H1_128", P31 + "/ref/H1_64", None)},
               refchk_coarse="H1_64", e_ref_fine=2.29e-08),
    "Q1a": dict(fine=("Q1a", 128), coarse=("Q1a", 64), Kc=KREF_Q1a64, exact=False,
                arms={"linear upwind-5": (P31 + "/ref/Q1a_128", P31 + "/ref/Q1a_64", None)},
                refchk_coarse="Q1a_64", e_ref_fine=1.62e-07),
    "HOT": dict(fine=("HOTCOND", 128), coarse=("HOTCOND", 64), Kc=93000, exact=True, ratio=4,
                arms={"linear upwind-5": (P31 + "/ref/HOT_128", P31 + "/ref/HOT_64", None)},
                refchk_coarse="HOT_64"),
}
