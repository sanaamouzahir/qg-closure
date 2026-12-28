"""test_hp.py -- tests of hp_herm.py / pa3_table.py against the REAL modules (CPU, small).
Pure part (always): cells rules, A0 declared-why split, the 3-D table check, key ratios, ladders file.
Fixture part (HP_TEST_FX = a folder mirroring the ORCD scratch paths, laptop / WSL only):
  * hp_herm stage + score on a test comparator OUT (the real plan.json, the real reference file h4_000083 of
    TG2k3p5000em05r_64): the v2 run's rel l2 RECOMPUTED == errors.csv == summary (5.902522784461474e-07); the big1 run
    (no end state) scored from its record; a wrong reference file is caught
  * hp_herm price on MOCK hermfam tables (an existing comparator table with its ARK families renamed hermes_r/hermes_c:
    plumbing only, never a price): finite V2, keys-from rule, existing/hermfam ratio == 1 on identical keys
  * pa3_table plan (A0-A5 on the campaign json records, state files touched): ok, A0 'no HERM meta' declared only;
    reprice of A1 rung 0 HERM on the A1 table of the HERM-only pa_vtable job: finite V2
    <py> -B test_hp.py            (HP_PP_ROOT needed for the pa3 part)"""
import copy
import csv
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FX = os.environ.get("HP_TEST_FX")
TABLES = os.environ.get("HP_TEST_TABLES")         # local copy of the comparator's tables/*__cmp20.json
N_OK = [0]


def ok(cond, msg):
    if not cond:
        raise AssertionError(msg)
    N_OK[0] += 1


def pure():
    import pa3_table as PA
    import hp_herm as HP
    rows = [dict(case="A1", rung=0, method="HERM", rel_l2_t8=1e-5, cost_v2=100.0, doc_cost=50.0),
            dict(case="A1", rung=0, method="ARK3", rel_l2_t8=2e-5, cost_v2=10.0, doc_cost=5.0),
            dict(case="A1", rung=1, method="ARK3", rel_l2_t8=5e-6, cost_v2=300.0, doc_cost=150.0),
            dict(case="A1", rung=2, method="ARK3", rel_l2_t8=1e-6, cost_v2=200.0, doc_cost=400.0),
            dict(case="A1", rung=0, method="ARK4", rel_l2_t8=None, cost_v2=None, doc_cost=None)]
    C = PA.cells(rows)
    ok(len(C) == 1 and C[0]["ARK3_rung_v2"] == 2 and C[0]["ARK3_over_HERM_v2"] == 2.0, "cells v2 %s" % C)
    ok(C[0]["ARK3_rung_doc"] == 1 and C[0]["ARK3_over_HERM_doc"] == 3.0, "cells doc %s" % C)
    ok(C[0]["ARK4_rung_v2"] is None, "no ARK4 candidate")
    w = ["A0 rung 0: no HERM meta /x/rung0/meta.json", "A0: 2 saved ref_h2 states <= t 8 (need >= 3)"]
    ok(PA.split_why("A0", w) == ([w[1]], [w[0]]), "A0 split")
    ok(PA.split_why("A1", w) == (w, []), "A1 not split")
    hr = [dict(case="X", N=10, eps_rel_l2="1e-6", cost="100", dt_over_h_rk3=1)]
    cr = [dict(case="X", method="ark4", N=5, completed="True", eps_rel_l2="5e-7", cost="80"),
          dict(case="X", method="ARK4", N=4, completed="True", eps_rel_l2="2e-6", cost="10"),
          dict(case="X", method="RK3", N=9, completed="False", eps_rel_l2="1e-9", cost="1")]
    c2 = HP.cells_of(hr, cr)[0]
    ok(c2["ARK4_N"] == 5 and abs(c2["ARK4_over_HERM"] - 0.8) < 1e-15 and c2["RK3_N"] is None, "cells_of %s" % c2)
    Te = dict(summary=dict(keys={"f": dict(feq=dict(mean=1.0), s=dict(mean=2e-4)), "axpy": dict(feq=dict(mean=0.02))}))
    Tf = dict(summary=dict(keys={"f": dict(feq=dict(mean=1.0), s=dict(mean=1e-4)), "axpy": dict(feq=dict(mean=0.04))}))
    kr, fs = HP.key_ratios(Te, Tf)
    ok(kr == {"f": 1.0, "axpy": 0.5} and fs == 2.0, "key ratios %s %s" % (kr, fs))
    L = json.load(open(HP.LADDERS))
    ok(len(L["cases"]) == 15 and sum(len(v["ladder"]) for v in L["cases"].values()) == 150, "ladders 15 / 150")
    ok(L["cases"]["TG2k3p5000em05r_64"]["ladder"] == [77, 85, 93, 102, 112, 123, 135, 148, 163, 179], "ladder value")
    pl = json.load(open(os.path.join(HP.TC, "plan.json")))
    ok(sorted(L["cases"]) == sorted(pl["order"]), "ladder cases == plan cases")
    c = pl["cases"]["TG2k0p8_64"]
    ok(HP.herm_dir(c, "TG2k0p8_64", 123).endswith("big1/tg2_A_train/runs/herm_lock6/TG2k0p8_64/N0123/plain"), "big1 dir")
    c = pl["cases"]["TG2k3p5000em05r_64"]
    ok(HP.herm_dir(c, "TG2k3p5000em05r_64", 179).endswith(
        "herm_step_probe/v2_A_1/runs/TG2_rho_D0p01_64/herm_lock6/TG2k3p5000em05r_64/N0179/plain"), "v2 dir")
    T = dict(complete=True, gpu="NVIDIA L40S", alone=dict(ok=True), per_state=[dict(keys=dict(f=dict(mean=1.0)))] * 3,
             summary=dict(fams={}, keys={k: {} for k in ("f", "f_fd", "L_apply", "L_form[3d]", "admissible")}))
    why = PA.check_table3d(T, dict(families=["hermes_r@N3600"], states=[1, 2, 3]))
    ok("family hermes_r@N3600 missing" in why and "key axpy[n=1310720] missing" in why and len(why) == 5,
       "check3d %s" % why)


def tc_fixture(root):
    """a test comparator OUT: the real plan.json + the real reference end file of TG2k3p5000em05r_64 + dummy samples"""
    import hp_herm as HP
    tc = os.path.join(root, "tc")
    os.makedirs(os.path.join(tc, "stage", "ref_work", "reference", "TG2k3p5000em05r_64"))
    shutil.copy(os.path.join(HP.TC, "plan.json"), os.path.join(tc, "plan.json"))
    src = os.path.join(FX, "paper_anchored_herm", "tgv_train_cmp_1", "stage", "ref_work", "reference",
                       "TG2k3p5000em05r_64", "h4_000083.npy")
    shutil.copy(src, os.path.join(tc, HP.ref_rel("TG2k3p5000em05r_64", 83)))
    open(os.path.join(tc, "TREE_tc.txt"), "w").write(HP.TC_TREE + "\n")
    pl = json.load(open(os.path.join(tc, "plan.json")))
    for lab in pl["order"]:
        d = os.path.join(tc, "work", "samples", lab)
        os.makedirs(d)
        open(os.path.join(d, "u_k000000_of_4.npy"), "wb").write(b"x")
    rels = ["plan.json"] + [HP.ref_rel(lab, pl["cases"][lab]["W"]) for lab in pl["order"]]
    for rel in rels[1:]:                              # the 14 not scored here: dummy bytes (listed like the real stage)
        if not os.path.exists(os.path.join(tc, rel)):
            os.makedirs(os.path.dirname(os.path.join(tc, rel)), exist_ok=True)
            open(os.path.join(tc, rel), "wb").write(b"dummy")
    with open(os.path.join(tc, "STAGED_SHA256.txt"), "w") as fh:
        for rel in rels:
            fh.write("%s  %s\n" % (HP.sha(os.path.join(tc, rel)), rel))
    return tc


def fixture_herm(root):
    import hp_herm as HP
    tc = tc_fixture(root)
    HP.TC_OUT, HP.SCR = tc, FX
    lad = json.load(open(HP.LADDERS))
    for k in lad["cases"]:
        lad["cases"][k]["ladder"] = []
    lad["cases"]["TG2k3p5000em05r_64"]["ladder"] = [179]
    lad["cases"]["TG2k0p8_64"]["ladder"] = [123]
    HP.LADDERS = os.path.join(root, "ladders_test.json")
    json.dump(lad, open(HP.LADDERS, "w"))
    out = os.path.join(root, "out")
    ok(HP.main(["stage", "--out", out]) == 0, "stage rc")
    ok(HP.main(["score", "--out", out]) == 0, "score rc (see %s)" % os.path.join(out, "done", "score.json"))
    R = {r["case"]: r for r in json.load(open(os.path.join(out, "herm", "herm_errors.json")))["rows"]}
    v = R["TG2k3p5000em05r_64"]
    ok(v["eps_rel_l2_recomputed"] == 5.902522784461474e-07 == v["eps_rel_l2"] == v["eps_rel_l2_summary"],
       "v2 recompute %r %r" % (v["eps_rel_l2_recomputed"], v["eps_rel_l2"]))
    ok(v["floor_limited"] is True and v["lock6"] and v["budget"] == 19 and v["exit_rule"] is True, "v2 flags")
    b = R["TG2k0p8_64"]
    ok(b["ok"] and b["eps_rel_l2_recomputed"] is None and 0 < b["eps_rel_l2"] < 1e-5, "big1 %s" % b.get("why"))
    pl = json.load(open(os.path.join(out, "plan.json")))
    r2, why = HP.score_run(pl["cases"]["TG2k3p5000em05r_64"], "TG2k3p5000em05r_64", 179, out, "0" * 64)
    ok(any("staged reference file sha" in w for w in why), "wrong reference caught %s" % why)
    if TABLES:
        mock_price(out, tc, pl)
    print("hp_herm fixture: v2 rel l2 recomputed %r == recorded; big1 %r" % (v["eps_rel_l2_recomputed"], b["eps_rel_l2"]))


def mock_table(src_json, lab, N):
    """MOCK (plumbing only): an existing comparator table with its first ARK3 / ARK4 families renamed hermes_r / hermes_c"""
    T = json.load(open(src_json))
    fams = T["summary"]["fams"]
    a3 = sorted(k for k in fams if k.startswith("ark3_r@"))[0]
    a4 = sorted(k for k in fams if k.startswith("ark4_r@"))[0]
    T["summary"]["fams"] = {"hermes_r@N%d" % N: copy.deepcopy(fams[a3]), "hermes_c@N%d" % N: copy.deepcopy(fams[a4])}
    T["dts"] = {"hermes": {str(N): 1.0}}
    T["case"], T["mock"] = lab, True
    return T


def mock_price(out, tc, pl):
    import hp_herm as HP
    os.makedirs(os.path.join(tc, "tables"))
    shutil.copy(os.path.join(TABLES, "TG2k0p8_64__cmp20.json"), os.path.join(tc, "tables", "TG2k0p8_64__cmp20.json"))
    HP.wjson(HP.table_path(out, "TG2k0p8_64"), mock_table(os.path.join(TABLES, "TG2k0p8_64__cmp20.json"), "TG2k0p8_64", 123))
    HP.wjson(HP.table_path(out, "TG2k3p5000em05r_64"),
             mock_table(os.path.join(TABLES, "TG2k3p0129em03c_64__cmp20.json"), "TG2k3p5000em05r_64", 179))
    ok(HP.table_ok(HP.table_path(out, "TG2k0p8_64"), [123])[0], "table_ok mock")
    rc = HP.main(["price", "--out", out])
    rows = {r["case"]: r for r in csv.DictReader(open(os.path.join(out, "herm", "herm_priced.csv"), newline=""))}
    b, v = rows["TG2k0p8_64"], rows["TG2k3p5000em05r_64"]
    ok(rc == 0, "price rc %s (%s)" % (rc, json.load(open(os.path.join(out, "done", "price.json")))["bad"]))
    ok(float(b["cost"]) > 0 and b["keys_from"] == "existing comparator table" and float(
        b["cost_ratio_existing_over_hermfam"]) == 1.0, "big1 price %s" % b)
    ok(float(v["cost"]) > 0 and v["keys_from"].startswith("hermfam"), "v2 price %s" % v)
    ok(float(b["doc_cost_f_plus_f_fd"]) > 0 and b["solves_k_check"] == "True", "doc cost / solves_k")
    print("hp_herm MOCK price (plumbing): big1 N123 %s f-eq (%s), v2 N179 %s f-eq (%s)" % (
        b["cost"], b["solve_pricing"], v["cost"], v["solve_pricing"]))
    ok(HP.main(["cells", "--out", out]) == 0, "cells rc (no runs_priced -> not done)")


def fixture_pa3(root):
    import pa3_table as PA
    src = os.path.join(root, "pah")
    shutil.copytree(os.path.join(FX, "paper_anchored_herm", "campaign_3d_2"), os.path.join(src, "campaign_3d_2"))
    shutil.copytree(os.path.join(FX, "paper_anchored_herm", "paa_job2_run_3"), os.path.join(src, "paa_job2_run_3"))
    for cid in PA.CASES:
        d = os.path.join(src, "campaign_3d_2", "runs", cid, "ref_h2")
        for t in json.load(open(os.path.join(d, "meta.json")))["t_save"]:
            open(os.path.join(d, "state_t%s.npy" % ("%g" % t).replace(".", "p")), "wb").close()
    out = os.path.join(root, "a")
    ok(PA.main(["plan", "--out", out, "--src-root", src]) == 0, "pa3 plan rc")
    P = json.load(open(os.path.join(out, "plan.json")))
    ok(len(P["declared"]["A0"]) == 4 and not any(P["declared"][c] for c in PA.CASES[1:]), "A0 declared only")
    for c in PA.CASES:
        p = P["cases"][c]
        ok(len(p["rungs"]) == 4 and len(p["states"]) == 7 and len(p["families"]) == 16, "%s plan shape" % c)
    ok([r["N"] for r in P["cases"]["A1"]["rungs"]] == [3600, 7200, 14320, 20240], "A1 N ladder")
    os.makedirs(os.path.join(out, "tables"))
    shutil.copy(os.path.join(FX, "paper_anchored_herm", "price_A_1", "tables", "A1__main.json"),
                os.path.join(out, "tables", "A1__main.json"))
    shutil.copy(os.path.join(FX, "paper_anchored_herm", "price_A_1", "tables", "agree.json"),
                os.path.join(out, "tables", "agree.json"))
    _PT, PP = PA.modules()
    tot, st, info = PP.herm_ledger(os.path.join(src, "campaign_3d_2", "runs", "A1", "rung0"), PA.T8)
    pc = PP.price_herm(out, "A1", 3600, tot, st)
    ok(pc["C"] is not None and pc["C"] > 0 and not pc["missing"], "A1 HERM price %s" % pc)
    ok(info["t_last"] is not None and abs(info["t_last"] - 8.0) < 1e-9, "A1 rung0 ledger reaches t 8: %s" % info)
    why = PA.check_table3d(json.load(open(os.path.join(out, "tables", "A1__main.json"))), P["cases"]["A1"])
    ok(any("ark3_r@N3600 missing" in w for w in why) and not any(w.startswith("key ") for w in why),
       "old HERM-only A1 table: ARK families missing, every 3-D key present %s" % why[:3])
    print("pa3 fixture: A1 rung 0 HERM to t 8 = %.6g f-eq (V2, kbar; start %.4g f-eq excluded); ledger %s" % (
        pc["C"], pc["start_f"], info))


def main():
    pure()
    print("pure: ok")
    if FX:
        root = tempfile.mkdtemp(prefix="hp_test_")
        try:
            fixture_herm(root)
            if os.environ.get("HP_PP_ROOT"):
                fixture_pa3(root)
        finally:
            shutil.rmtree(root, ignore_errors=True)
    print("test_hp: %d checks OK%s" % (N_OK[0], "" if FX else " (pure only: HP_TEST_FX unset)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
