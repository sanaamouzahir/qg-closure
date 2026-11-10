"""test_ljc.py -- laptop toys for ljc.py (ONE python process, numpy only: no jax, no JAX-Fluids, no simulation).
    python -B test_ljc.py        -> prints ALL OK (exit 0) or the first failure (exit 1)"""
import os
import sys
import tempfile

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
# Windows MAX_PATH: the parent setup files under a long worktree path may not open; then the laptop main tree's copies
# (git-tracked, the same blobs) are read through INTEGRATORS_EXPERIMENTS
_SHORT = "C:/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments"
if os.path.isdir(_SHORT):
    os.environ.setdefault("INTEGRATORS_EXPERIMENTS", _SHORT)
_before = set(sys.modules)
import ljc as L  # noqa: E402

FAILS = []


def ok(cond, what):
    print("%s %s" % ("ok  " if cond else "FAIL", what), flush=True)
    if not cond:
        FAILS.append(what)


def refused(fn, *a, **k):
    try:
        fn(*a, **k)
    except L.Refused:
        return True
    return False


def diff_paths(a, b, path=()):
    """the leaf paths where two json trees differ"""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += diff_paths(a.get(k, "<missing>"), b.get(k, "<missing>"), path + (k,))
        return out
    return [] if a == b else [path]


def main():
    new = set(sys.modules) - _before
    ok("jax" not in sys.modules and "numpy" not in new and not any(m.startswith("jax") for m in new),
       "import ljc: no jax, no numpy (pure python at import)")
    ok(L.LABELS == ("SHV_64", "TGC_64", "SHC_64") and all(x.endswith("_64") for x in L.LABELS),
       "LABELS (8 Nov: + SHC_64, the constant-density strong heater; strong_heater_const/LOG.md)")
    import numpy as np

    # ---------------------------------------------------------------- SHV initial condition
    parent, num, src = L.load_src("SHV_64")
    shv = L.shv_case(parent)
    ok(diff_paths(parent, shv) == [("initial_condition", "p"), ("initial_condition", "rho")],
       "SHV json = the Q10 heater json except the IC (rho, p; u v w already 0): %s" % diff_paths(parent, shv))
    ok(shv["forcings"] == parent["forcings"] and "8.36" in shv["forcings"]["custom_forcing"]["p"]
       and num["active_forcings"]["is_custom_forcing"] is True, "SHV heater forcing kept, custom forcing on")
    ok(shv["material_properties"]["transport"]["thermal_conductivity"]["value"] == "lambda T: 0.216 * T**3"
       and shv["material_properties"]["transport"]["dynamic_viscosity"]["value"] == 1e-6
       and abs(shv["material_properties"]["equation_of_state"]["specific_heat_ratio"] - 5.0 / 3.0) < 1e-15
       and shv["material_properties"]["equation_of_state"]["specific_gas_constant"] == 0.6
       and "positivity" in num["conservatives"], "SHV law kappa 0.216 T^3, mu 1e-6, gamma 5/3, R 0.6, limiters on")
    pr = L.eval_ic(shv)
    fin = all(np.all(np.isfinite(pr[k])) for k in pr)
    ok(fin and np.all(pr["p"] == 0.6) and np.all(pr["u"] == 0) and np.all(pr["v"] == 0) and np.all(pr["w"] == 0),
       "SHV IC finite, p == 0.6, u = 0")
    ok(pr["T"].min() >= 1.0 - 1e-12 and pr["T"].max() <= 4.0 + 1e-12 and pr["T"].max() > 3.99
       and pr["T"].min() < 1.0 + 1e-6, "SHV T in [1, 4] (min %.6g max %.6g)" % (pr["T"].min(), pr["T"].max()))
    xc = (np.arange(64) + 0.5) / 64
    x, y, z = np.meshgrid(xc, xc, xc, indexing="ij")
    r = np.sqrt((x - .5) ** 2 + (y - .5) ** 2 + (z - .5) ** 2)
    T_ind = 1 + 3 * 0.5 * (1 - np.tanh(128 * (r - 0.08)))
    ok(np.max(np.abs(pr["T"] - T_ind)) < 1e-12 and np.max(np.abs(pr["rho"] - 0.6 / (0.6 * T_ind))) < 1e-12,
       "SHV T, rho = p / (R T) vs an independent formula")
    chk = L.check_start(L.conserved(pr), "SHV")
    ok(chk["rho_min"] > 0 and chk["p_min"] > 0 and abs(chk["p_min"] - 0.6) < 1e-12, "SHV check_start passes")
    ok(L.ic_rel_diff(L.conserved(pr), shv)["max"] == 0.0, "ic_rel_diff of the numpy IC itself is 0")

    # ---------------------------------------------------------------- TGC = TGVL except kappa0
    tparent, tnum, _ = L.load_src("TGC_64")
    tg = L.tgc_case(tparent, 1.5)
    ok(diff_paths(tparent, tg) == [("material_properties", "transport", "thermal_conductivity", "value")]
       and tg["material_properties"]["transport"]["thermal_conductivity"]["value"] == "lambda T: 1.5 * T**3"
       and tparent["material_properties"]["transport"]["thermal_conductivity"]["value"] == "lambda T: 0.05 * T**3",
       "TGC json = TGVL json except kappa0 (0.05 -> 1.5)")
    ok("active_forcings" not in tnum or not tnum["active_forcings"].get("is_custom_forcing"), "TGC: no heater")
    tp = L.eval_ic(tg)
    ok(all(np.all(np.isfinite(tp[k])) for k in tp) and tp["rho"].min() > 0 and tp["p"].min() > 0
       and abs(tp["T"].max() - 1.5) < 1e-2 and abs(tp["T"].min() - 0.5) < 1e-2, "TGC IC finite, rho, p > 0, T 0.5..1.5")
    ok(L.check_start(L.conserved(tp), "TGC")["p_min"] > 0, "TGC check_start passes")

    # ---------------------------------------------------------------- check_start refusals
    bad = L.conserved(pr).copy()
    bad[4, 3, 3, 3] = -1.0
    ok(refused(L.check_start, bad, "neg p"), "check_start refuses p <= 0")
    bad = L.conserved(pr).copy()
    bad[0, 1, 2, 3] = np.nan
    ok(refused(L.check_start, bad, "nan"), "check_start refuses non-finite")
    bad = L.conserved(pr).copy()
    bad[0, 0, 0, 0] = -0.1
    ok(refused(L.check_start, bad, "neg rho"), "check_start refuses rho <= 0")

    # ---------------------------------------------------------------- rung rule
    Ns = L.rung_rule(1.0, 10.0)                       # acfl(N) = 10 / N
    ok(Ns == [4, 6, 8, 11, 15, 21], "rung rule N = 4 x1.4 half-up, stops at the first acfl <= 0.5: %s" % Ns)
    ok(all(b > a for a, b in zip(Ns, Ns[1:])) and 10.0 / Ns[-1] <= 0.5 < 10.0 / Ns[-2], "strictly increasing, last <= 0.5")
    ok(L.rung_rule(1.0, 2.0) == [4], "acfl(4) = 0.5 exactly: one rung (<= 0.5 included)")
    ok(L.rung_rule(1.0, 2.0001) == [4, 6], "acfl(4) just above 0.5: one more rung")
    ok(L.rung_rule(1.0, 1.0) == [4], "acfl(4) < 0.5: N = 4 only")
    rg, tab = L.rung_table(1000, 1e-3, 10.0, 2.0, [1 / 64.] * 3)
    ok(rg == (63, 45, 32, 23, 21, 16, 15, 11, 8) and [r["N"] for r in tab] == list(rg),
       "rung_table: union of dt = 16 x 1.4^k h_RK3 (to the first acfl >= 0.5: N 16) and the coarse rungs, acfl > 1.5 "
       "(N 6, 4) dropped, DESCENDING N")
    ok(all(r["acoustic_cfl"] <= 1.5 for r in tab), "rung_table: no rung above acfl 1.5")
    ok(L.rung_rule_h(1000, 1.0, 10.0) == [17, 24, 33, 46, 65, 91, 128, 179, 250], "rung_rule_h: dt/h 4, 5.6, ... to acfl >= 0.5")
    ok(L.rung_rule_h(10, 1.0, 0.1) == [1, 2, 3], "rung_rule_h: duplicates dropped, stops at N = 1")
    r0 = [r for r in tab if r["N"] == 21][0]
    ok(abs(r0["dt"] - 1.0 / 21) < 1e-15 and abs(r0["dt_over_h_rk3"] - 1000 / 21.) < 1e-12
       and abs(r0["acoustic_cfl"] - 10.0 / 21) < 1e-15
       and abs(r0["heat_r_cv"] - (1.0 / 21) * 2.0 * 3 * 64 ** 2) < 1e-9
       and abs(r0["heat_r_cp"] - r0["heat_r_cv"] * 3 / 5.) < 1e-9, "rung_table: dt, dt/h, acfl, heat numbers")

    # ---------------------------------------------------------------- window rule
    w = L.window_rule(L.T_PHYS["SHV_64"], 6.4e-7)
    ok(w["W"] == round(3393 * 1.1148977326439335e-05 / 6.4e-7) and not w["shortened"], "SHV window W = round(T / h)")
    w = L.window_rule(0.816, 1e-7, cap=True)
    ok(w["shortened"] and w["W"] == 1000000 and w["W_full"] == 8160000, "TGC window shortened to 1e6 when 4 W > 4e6")
    w = L.window_rule(0.816, 0.816 / 1e6, cap=True)
    ok(not w["shortened"] and w["W"] == 1000000, "TGC 4 W = 4e6 exactly: not shortened")
    ok(abs(L.T_PHYS["TGC_64"] - 2000 * 4.08015e-4) < 1e-6 and abs(L.T_PHYS["SHV_64"] - 3393 * 1.11490e-5) < 1e-6,
       "windows = the spec's 3393 x 1.11490e-5 and 2000 x 4.08015e-4")

    # ---------------------------------------------------------------- kappa0 rule
    seen = []

    def lin(A):
        def m(k):
            seen.append(k)
            return A / k                              # heat-limited: h ~ 1/kappa
        return m
    c = L.kappa_calibrate(lin(0.375))
    ok(abs(c["k1"] - 1.5) < 1e-12 and c["kappa0"] == 1.5 and not c["respin"] and seen == [1.5, 1.5],
       "kappa rule fixed point at the trial: kappa0 = trial, no second spin-up")
    seen[:] = []
    c = L.kappa_calibrate(lin(0.5))                   # acfl(1.5) = 1/3 -> k1 = 2.0 -> acfl 0.25 -> k2 = 2.0
    ok(abs(c["k1"] - 2.0) < 1e-12 and c["kappa0"] == 2.0 and c["respin"] and len(seen) == 2,
       "kappa rule k1 = trial acfl / 0.25; kappa0 2.0 differs > 1 %: respin")
    c = L.kappa_calibrate(lin(0.375 * 1.009))         # kappa0 0.9 % above the trial: kept at the trial
    ok(c["kappa0"] == 1.5 and not c["respin"] and abs(c["k2_rounded"] - 1.5135) <= 6e-4, "within 1 %: kappa0 = trial")
    c = L.kappa_calibrate(lin(0.375 * 1.011))
    ok(c["respin"] and c["kappa0"] == c["k2_rounded"] != 1.5, "beyond 1 %: kappa0 = k2 rounded, respin")

    def nonlin(k):
        return 0.4 / k + 0.02                         # an acoustic floor: the second iteration moves kappa
    c = L.kappa_calibrate(nonlin)
    k1 = 1.5 * nonlin(1.5) / 0.25
    k2 = k1 * nonlin(k1) / 0.25
    ok(abs(c["k1"] - k1) < 1e-12 and abs(c["k2"] - k2) < 1e-12 and c["kappa0"] == float("%.4g" % k2)
       and c["kappa0"] != c["k1"], "kappa rule: second iteration recorded, kappa0 = k2 to 4 digits (%r)" % c["kappa0"])
    ok(refused(L.kappa_calibrate, lin(10.0)), "kappa rule refuses k1 > 4.5")
    ok(refused(L.kappa_calibrate, lin(0.01)), "kappa rule refuses k1 < 0.5")
    ok(refused(L.kappa_calibrate, lambda k: 0.1 if k == 1.5 else 0.05), "kappa rule refuses kappa0 < 0.5 (k1 0.6 ok)")
    c = L.kappa_calibrate(lin(0.07), refuse=False)    # the dry run: k1 0.28 out of band, recorded only
    ok(abs(c["k1"] - 0.28) < 1e-12 and not c["in_band"]["k1"] and not c["in_band"]["kappa0"]
       and not c["refused_outside_band"], "dry calibration (refuse False): out of band recorded, not refused")
    ok(not refused(L.kappa_check, 0.5, "x") and not refused(L.kappa_check, 4.5, "x"), "kappa bounds inclusive")
    f = L.acfl100_flag(0.27)
    g = L.acfl100_flag(0.28)
    ok(not f["flagged"] and g["flagged"] and abs(g["rel_dev"] - 0.12) < 1e-12, "acfl(100 h) flag at > 10 % from 0.25")

    # ---------------------------------------------------------------- heater buffer check (synthetic buffers)
    xc = (np.arange(64) + 0.5) / 64
    x, y, z = np.meshgrid(xc, xc, xc, indexing="ij")
    qf = 8.36 * np.exp(-((x - .5) ** 2 + (y - .5) ** 2 + (z - .5) ** 2) / 0.005)
    buf = np.zeros((5, 64, 64, 64))
    buf[4] = qf
    hc = L._heater_check(buf)
    ok(hc["verified"] and hc["energy_max_rel_dev"] <= 1e-12 and hc["energy_field_rel_l2_vs_formula"] < 1e-15
       and abs(hc["expected_energy_max"] - 8.36 * np.exp(-3 / (128 ** 2 * 0.005))) < 1e-15,
       "heater check passes on the Q10 source in the energy row")
    b2 = buf.copy()
    b2[0, 5, 5, 5] = 1e-3
    ok(refused(L._heater_check, b2), "heater check refuses a non-zero non-energy row")
    ok(refused(L._heater_check, buf * 1.5), "heater check refuses a wrong amplitude")
    hc = L._heater_check(np.zeros((64, 64, 64, 5)))
    ok(not hc["verified"] and "not verified" in hc["note"], "heater check: other layout recorded, not verified")
    ok("window_cap" in L._interp("TGC_64") and "kappa0" in L._interp("TGC_64") and "start_rule" in L._interp("SHV_64")
       and "rung_cfls" in L._interp("SHV_64"), "interpretations recorded (window cap, start rule, rung CFL state)")

    # ---------------------------------------------------------------- register on fake registries
    recs = {"SHV_64": dict(label="SHV_64", window=59000, rungs=[11, 8, 6, 4], words="shv", h_rk3=6.4e-7),
            "TGC_64": dict(label="TGC_64", window=32000, rungs=[170, 121, 86, 4], words="tgc", h_rk3=2.5e-5)}
    q = {"H1_64": dict(window=3393)}
    fl, fa, fp = {"HOT_64": 1}, {"HOT_64": 1, "KHr_64": 2}, {"HOT_64": "lowq", "KHr_64": "highq"}
    bd = {"KHr_64": "/x"}
    w = L.register(recs, q, fl, fa, fp, bd, {"SHV_64": "/s", "TGC_64": "/t"}, (400, 2000))
    ok(set(q) == {"H1_64", "SHV_64", "TGC_64"} and set(fa) == {"HOT_64", "KHr_64", "SHV_64", "TGC_64"}
       and fl["HOT_64"] == 1 and fp["KHr_64"] == "highq" and bd["KHr_64"] == "/x", "register keeps the other cases")
    ok(fa["SHV_64"]["rungs"] == (11, 8, 6, 4) and fa["TGC_64"]["window"] == 32000 and fp["SHV_64"] == "lowq"
       and bd["TGC_64"] == "/t" and abs(q["SHV_64"]["dt"][0] - 59000 * 6.4e-7 / 11) < 1e-18
       and len(q["TGC_64"]["dt"]) == 4 and q["TGC_64"]["h_rk3"] == 2.5e-5, "register: window, rungs, dt, h, part, base dir")
    ok(w == (400, 2000, 32000, 59000), "register: windows allowed extended: %s" % (w,))
    ok(refused(L.register, {"X": dict(window=1, rungs=[4, 6], words="", h_rk3=1.0)}, {}, {}, {}, {}, {}, {"X": "/"}),
       "register refuses rungs not strictly descending")

    # ---------------------------------------------------------------- records + the stock-sample hook
    with tempfile.TemporaryDirectory() as td:
        ok(not L.record_complete(td, "SHV_64"), "record_complete: no file -> False")
        os.makedirs(os.path.join(td, "SHV_64"))
        L.wjson(L.record_path(td, "SHV_64"), dict(complete=False))
        ok(not L.record_complete(td, "SHV_64"), "record_complete: complete False -> False")
        L.wjson(L.record_path(td, "SHV_64", dry=True), dict(complete=False, dry=True))
        L.wjson(L.record_path(td, "SHV_64"), dict(complete=True, rules=dict(rungs="the first, coarse-only rule")))
        ok(L.record_complete(td, "SHV_64") is True,
           "record_complete: a record of another rung rule is accepted with a WARN (record only, 7 Nov)")
        L.wjson(L.record_path(td, "SHV_64"), dict(complete=True, rules=dict(rungs=L.RUNG_WORDS)))
        ok(L.record_complete(td, "SHV_64") and not L.record_complete(None, "SHV_64"), "record_complete: True")
        sd = L.stock_dir(td, "SHV_64")
        os.makedirs(sd)
        np.save(os.path.join(sd, L.STOCK0), np.zeros(3))
        L._CFG["SHV_64"] = dict(stock=sd)
        L._ORIG["stock_samples"] = lambda dirs, T: "orig"
        try:
            ok(L.stock_samples_x([sd], 59000) == [(0, os.path.join(sd, L.STOCK0))], "stock samples: [(0, start)] only")
            ok(L.stock_samples_x([os.path.join(td, "other")], 5) == "orig", "stock samples: other cases -> sfc's own")
        finally:
            L._CFG.clear()
            L._ORIG.clear()
    ok("jax" not in sys.modules, "still no jax in this process")
    print("ALL OK" if not FAILS else "FAILED: %d (%s)" % (len(FAILS), "; ".join(FAILS)))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
