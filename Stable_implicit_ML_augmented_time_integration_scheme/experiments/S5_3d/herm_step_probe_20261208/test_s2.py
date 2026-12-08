"""test_s2.py -- stage 2, d = 2 / 3: the record path on REAL stage-1 inputs (fetched, sha256 checked), no hand-made record.
    python -B test_s2.py --inputs <big1_inputs_20261203> --a0 <herm_step_probe_20261208/fetch_A0> --config <bn_config_v2.json>
                         --out <new dir>
(R) arm A's real record TGVk0p2_64 N 123 s 10 k 2 (the stage-1 test record): its arrays' sha256 (v2_stageb._sha_arrays) ==
    the index; s2_records recomputes |d_k| / floor from the stored solver's d_k == the index d_over_floor (1e-5) == the census
    (1e-5); label residual / |e|_S == b1_rec.xy's (stage 1's reader); finish() on a data folder holding that record (files
    copied byte for byte): no STOP, RECORDS_MANIFEST carries ladder_status, counts table written, sha manifest == files
(Q) selection UNCHANGED: v2_stageb.select (as s2_job.select calls it) on arm A's census (armA_census_v2_steps.csv) with the
    tree's bn_config_v2.json reproduces arm A's derived config, selected_steps.csv and selected_passes_netoff.csv bit for bit;
    and the same restricted to ONE case (s2_job runs one case at a time) reproduces that case's rows
(C) census restriction: s2_job.census_tables (bn_census.tables with the case's ladder) on the 2-D stage-1 joined runs
    (tg2_A_train census_joined, fetched) reproduces the stage-1 census rows of TG2k0p2_64 at N 123, 130 bit for bit
(P) GPU queue: fractions (2 peak + 1 GiB) / card summed <= 0.90, <= nproc processes, an OOM task re-run ALONE with the same
    fraction; present ladders refused; a case without ladder_status refused"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import s2_records as SR  # noqa: E402
import s2_job as SJ  # noqa: E402

RES = []
RID = "TGVk0p2_64|123|10|2|netoff|0"
SHA = {"armA/steps/TGVk0p2_64_N0123_s00010.npz": "f0ff8fa9b5b245d587b3d8017bb8fdbf6528bb6882e5d49f4af1d1f058983764",
       "armA/recs/TGVk0p2_64_N0123_s00010_k02.npz": "967d17dc6f007dd8b73fb031c1d2bb4a8fc7a6c5c27d2cc53dd7f26278a171bd"}


def check(name, ok, msg=""):
    RES.append((name, bool(ok)))
    print("%s %s %s" % ("ok  " if ok else "FAIL", name, msg), flush=True)


def t_record(a):
    bad = [k for k, v in SHA.items() if SR.sha_file(os.path.join(a.inputs, k)) != v]
    rows = {r["rid"]: r for r in SR.read_csv(os.path.join(a.inputs, "armA_record_index.csv"))}
    r = rows[RID]
    src = os.path.join(a.inputs, "armA")
    z = np.load(os.path.join(src, r["rec_file"]))
    sha_ok = SR.sha_arrays(**{k: z[k] for k in z.files}) == r["sha256"]
    data = os.path.join(a.out, "armA_one", "data")
    for sub in ("steps", "recs"):
        os.makedirs(os.path.join(data, sub), exist_ok=True)
    for f in (r["step_file"], r["rec_file"]):
        shutil.copyfile(os.path.join(src, f), os.path.join(data, f))
    SR.write_csv(os.path.join(data, "record_index.csv"), [r], list(r.keys()))
    meta = {"TGVk0p2_64": dict(case="TGVk0p2_64", dim=3, grid="64^3", law="kappa0 T^3", coef=0.2, role="train",
                               ladder=[123], ladder_status=SR.LADDER_UNCONFIRMED, lock="lock6",
                               record_path_version=SR.V_STAGE1)}
    out = os.path.join(a.out, "armA_one", "s2")
    os.makedirs(out, exist_ok=True)
    res = SR.finish(data, meta, 3, out)
    x = SR.read_csv(os.path.join(data, "s2_record_index.csv"))[0]
    sys.path.insert(1, os.path.join(SJ.S5, "hermes_big1_20261203"))
    import b1_rec as B
    m = dict(d=3, rid=RID, rec_file=r["rec_file"], step_file=r["step_file"], index_sha256=r["sha256"],
             ustar_residual_over_nu=r["ustar_residual_over_nu"])
    q = B.xy(B.load(data, m))
    lr_b1 = q["label_res_over_e"]
    lr_s2 = float(x["label_res_over_ne"])
    man = SR.read_csv(os.path.join(out, "RECORDS_MANIFEST.csv"))
    shm = {y["path"]: y["sha256"] for y in SR.read_csv(os.path.join(out, "SHA256_MANIFEST.csv"))}
    ok = (not bad and sha_ok and x["identity_rec_ok"] == "1" and x["census_identity_ok"] == "1" and not res["stop"]
          and abs(lr_s2 - lr_b1) <= 1e-12 * lr_b1 and abs(float(x["ne_rec"]) - q["ne"]) <= 1e-12 * q["ne"]
          and man[0]["ladder_status"] == SR.LADDER_UNCONFIRMED and shm.get(r["rec_file"]) == SHA["armA/" + r["rec_file"]]
          and man[0]["record_path_version"] == SR.V_STAGE1 and x["keep"] == "1")
    check("R", ok, "inputs sha %s; arrays sha == index %s; |d_k|/floor %s vs index %s vs census %s; label res / |e| %.6e "
                   "(b1_rec %.6e); |e|_S %.6e (b1_rec %.6e); band %s attempt %s held %s; STOP %s" % (
                       "ok" if not bad else bad, sha_ok, x["d_over_floor_rec"], r["d_over_floor"], r["census_d_over_floor"],
                       lr_s2, lr_b1, float(x["ne_rec"]), q["ne"], x["rate_band"], x["s2_attempt"], x["held"],
                       res["stop"] or "none"))


def t_select(a):
    cfg = SJ.load_cfg(a.config)
    _, _, _, SB = SJ._bn()
    out = os.path.join(a.out, "sel_all")
    cen = os.path.join(a.inputs, "armA_census_v2_steps.csv")
    SB.select(cfg, cen, out)
    pairs = (("cfg_v2_stageb.json", "armA_cfg_v2_stageb.json"), ("selected_steps.csv", "armA_selected_steps.csv"),
             ("selected_passes_netoff.csv", "armA_selected_passes_netoff.csv"))

    def norm(p):
        return open(p, "rb").read().replace(b"\r\n", b"\n")
    same = {f: norm(os.path.join(out, f)) == norm(os.path.join(a.inputs, g)) for f, g in pairs}
    ja = json.loads(norm(os.path.join(out, "cfg_v2_stageb.json")))
    jb = json.loads(norm(os.path.join(a.inputs, pairs[0][1])))
    js = {k: v for k, v in ja.items() if k != "_path"} == {k: v for k, v in jb.items() if k != "_path"}   # _path = where the file lies
    # one case at a time (s2_job's unit): TGVk0p2_64 rows only
    case = "TGVk0p2_64"
    rows = [r for r in SR.read_csv(cen) if r["case"] == case]
    one = os.path.join(a.out, "census_one.csv")
    SR.write_csv(one, rows, list(rows[0].keys()))
    out1 = os.path.join(a.out, "sel_one")
    SB.select(cfg, one, out1)
    ref_s = [r for r in SR.read_csv(os.path.join(a.inputs, "armA_selected_steps.csv")) if r["case"] == case]
    ref_p = [r for r in SR.read_csv(os.path.join(a.inputs, "armA_selected_passes_netoff.csv")) if r["case"] == case]
    got_s = SR.read_csv(os.path.join(out1, "selected_steps.csv"))
    got_p = SR.read_csv(os.path.join(out1, "selected_passes_netoff.csv"))
    check("Q", all(same[f] for f in same if f != "cfg_v2_stageb.json") and js and got_s == ref_s and got_p == ref_p,
          "all cases: bytes equal %s, derived config equal (json, _path aside) %s; one case %s: steps %d == %d, passes %d == %d" % (
              same, js, case, len(got_s), len(ref_s), len(got_p), len(ref_p)))


def t_extras(a):
    """F3 on arm A's real census: every extra pass is gate-open with q in (1, 2.5], >= 2 floors, eligible class, n >= drop,
    not TEST, never a stage-1 pick; stage-1 picks untouched.  F6: the derived config of a 3b case (TG2k0p2_64, new rungs
    112 and 102 over the 8 present) scales the quotas by 2 / 10, sets the label's split and roots, keeps the rest"""
    cfg = SJ.load_cfg(a.config)
    _, _, _, SB = SJ._bn()
    cen = SR.read_csv(os.path.join(a.inputs, "armA_census_v2_steps.csv"))
    sel = SR.read_csv(os.path.join(a.inputs, "armA_selected_steps.csv"))
    ps = SR.read_csv(os.path.join(a.inputs, "armA_selected_passes_netoff.csv"))
    xs, xp = SJ.extras(cfg, cen, sel, ps)
    by = {(r["case"], r["rung"], r["n"]): r for r in cen}
    bad = []
    for p in xp:
        r = by[(p["case"], str(p["rung"]), str(p["n"]))]
        q = float(json.loads(r["rates"])[int(p["k"])])
        dof = json.loads(r["d_over_floor"])[int(p["k"])]
        if not (1.0 < q <= 2.5) or int(p["k"]) not in json.loads(r["gate_open_ks"]) or dof < 2.0 or                 SB.class_v2(r, cfg, "index") not in ("M", "S", "L", "E") or int(r["n"]) < 5 or r["split"] == "TEST":
            bad.append(p)
    dup = {(p["case"], p["rung"], p["n"], p["k"]) for p in ps} & {(p["case"], str(p["rung"]), str(p["n"]), str(p["k"]))
                                                                for p in xp}
    nq1 = sum(1 for p in ps if float(p["q_phi"]) > 1.0)
    # F6 on the fetched 2-D stage-1 config
    c = dict(case="TG2k0p2_64_3b", run_label="TG2k0p2_64", dim=2, grid="64x64 (x5 slab)", law="kappa0 T^3", coef=0.2,
             role="train", ladder=[112, 102], ladder_status=SR.LADDER_UNCONFIRMED,
             config=os.path.join(a.a0, "tg2_A_train", "tg2_config_run.json"),
             roots=dict(LTJ_CASE_ROOT="/x/cases", G10P_SRC_OUT="/x/ref_out", G10P_SRC_WORK="/x/ref_work"))
    run = os.path.join(a.out, "f6run")
    pth = SJ.derived_cfg(c, run)
    d = json.load(open(pth))
    b = json.load(open(c["config"]))
    f = d["s2_overlay"]["quota_factor"]
    qok = all(d["quotas"]["fit_per_case_per_round"][k] == max(1, int(round(v * 0.2)))
              for k, v in b["quotas"]["fit_per_case_per_round"].items())
    rest = {k for k in b if b[k] != d.get(k)} - {"quotas", "split", "a_prime"}
    check("X", not bad and not dup and xp and abs(f - 0.2) < 1e-15 and qok and not rest and
          d["a_prime"]["case_roots"]["TG2k0p2_64"]["LTJ_CASE_ROOT"] == "/x/cases" and 0.2 in d["split"]["FIT"]["TG2"],
          "F3 extras on arm A census: %d passes on %d new steps (stage-1 picks with q > 1: %d), %d off-rule, %d duplicate; "
          "F6 factor %s (%s), FIT quotas %s -> %s, other keys changed %s" % (
              len(xp), len(xs), nq1, len(bad), len(dup), f, d["s2_overlay"]["quota_factor_rule"],
              b["quotas"]["fit_per_case_per_round"], d["quotas"]["fit_per_case_per_round"], sorted(rest) or "none"))


def t_census(a):
    cfgp = os.path.join(a.a0, "tg2_A_train", "tg2_config_run.json")
    cfg = SJ.load_cfg(cfgp)
    c = dict(case="TG2k0p2_64", ladder=[123, 130])
    out = os.path.join(a.out, "census_tg2")
    rows = [r for r in SJ.census_tables(c, os.path.join(a.a0, "tg2_A_train", "census_joined"), out, cfg)
            if r["case"] == c["case"]]
    ref = [r for r in SR.read_csv(os.path.join(a.a0, "tg2_A_train", "census", "steps.csv"))
           if r["case"] == c["case"] and int(r["rung"]) in (123, 130)]
    other = sorted({int(r["rung"]) for r in rows} - {123, 130})
    check("C", rows == ref and rows and not other, "TG2k0p2_64 N 123, 130: %d rows == stage-1 census %d rows; other rungs %s" % (
        len(rows), len(ref), other or "none"))


def t_pool(a):
    py = sys.executable
    lg = os.path.join(a.out, "pool")
    os.makedirs(lg, exist_ok=True)
    flag = os.path.join(lg, "oom_once")
    seen = []

    def mk(i, oom=False):
        code = ("import os,sys,time;f=%r\nif %r and not os.path.exists(f):\n open(f,'w').close();print('RESOURCE_EXHAUSTED');"
                "sys.exit(1)\ntime.sleep(0.5)" % (flag, oom))
        return dict(tid="t%d" % i, case=dict(grid="64^3"), log=os.path.join(lg, "t%d.log" % i), done=lambda: False,
                    cmd=lambda mf, c=code: [py, "-c", c],
                    env=lambda mf, i=i: (seen.append((i, mf)) or dict(os.environ)))
    T = [mk(i, oom=(i == 2)) for i in range(6)]
    card = 24.0 * SJ.GIB                                 # (2 x 2.71e9 + 1 GiB) / 24 GiB = 0.252 -> 3 at a time
    res = SJ.run_queue(T, card, 9)
    mf = sorted({round(m, 6) for _, m in seen})
    ok = (all(v["rc"] == 0 for v in res.values()) and res["t2"]["attempts"] == 2 and len(mf) == 1
          and 3 * mf[0] <= SJ.CARD_FRAC_MAX < 4 * mf[0])
    bad = SJ.refuse_present([dict(case="TG2k0p2_64", dim=2, coef=0.2, law="kappa0 T^3", grid="64x64 (x5 slab)",
                                  ladder=[112, 123])])
    jp = os.path.join(a.out, "nostatus.json")
    json.dump(dict(cases=[dict(case="x", dim=3, grid="64^3", law="constant", coef=1.0, role="train", ladder=[100])]),
              open(jp, "w"))
    try:
        SR.load_cases(jp)
        r1 = False
    except ValueError:
        r1 = True
    check("P", ok and bad and r1, "rc all 0 %s; OOM task attempts %s (re-run alone); one fraction %s per task (3 fit in "
                                  "0.90 of 24 GiB); present ladder refused %s; no ladder_status refused %s" % (
                                      all(v["rc"] == 0 for v in res.values()), res["t2"]["attempts"], mf, bad, r1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--a0", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    for t in (t_record, t_select, t_extras, t_census, t_pool):
        try:
            t(a)
        except Exception as ex:                          # noqa: BLE001
            import traceback
            traceback.print_exc()
            check(t.__name__, False, "raised %s: %s" % (type(ex).__name__, ex))
    print("ALL OK" if all(x[1] for x in RES) else "FAILED %s" % [x[0] for x in RES if not x[1]])
    return 0 if all(x[1] for x in RES) else 1


if __name__ == "__main__":
    sys.exit(main())
