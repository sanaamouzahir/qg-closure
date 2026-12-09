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


def t_cap(a):
    """the record cap (lead's ruling 8 Dec, provisional), pure numpy, on arm A's REAL index rows of TGVk0p2_64 (393 records;
    the q > 1 passes tagged as F3 extras): cap 300 -> exactly 300 kept, the other records thinned evenly over the (N, rate
    band) cells (water-filling: every thinned cell keeps the same level L, +1 at most), the extras all kept; cap 4 (below
    the 6 extras of this case) -> every other record thinned, the extras thinned evenly to 4; deterministic (twice equal); stage-1 rows
    never thinned; RECORD_COUNTS carries the cap table"""
    rows0 = [r for r in SR.read_csv(os.path.join(a.inputs, "armA_record_index.csv")) if r["case"] == "TGVk0p2_64"]

    def mk(version):
        out = []
        for r in rows0:
            q = float(r["q_phi"])
            out.append(dict(r, record_path_version=version, case_id="TGVk0p2_64", keep=1, drop_reason="",
                            rate_band=SR.band_of(q), pick=SR.EXTRA_PICK if q > 1.0 else "first", s2_level="full",
                            s2_attempt="accepted", label_filter_ok=1, identity_rec_ok=1, census_identity_ok="",
                            finite_ok=1, ne_index_ok="", f5="", ladder_status=SR.LADDER_UNCONFIRMED))
        return out
    res = {}
    for cap in (300, 4):
        R1, R2 = mk(SR.V_NEW), mk(SR.V_NEW)
        rep1, rep2 = SR.thin(R1, cap), SR.thin(R2, cap)
        k1 = sorted(r["rid"] for r in R1 if str(r["keep"]) == "1")
        k2 = sorted(r["rid"] for r in R2 if str(r["keep"]) == "1")
        x_all = sum(1 for r in R1 if r["pick"] == SR.EXTRA_PICK)
        x_kept = sum(1 for r in R1 if r["pick"] == SR.EXTRA_PICK and str(r["keep"]) == "1")
        o_kept = sum(1 for r in R1 if r["pick"] != SR.EXTRA_PICK and str(r["keep"]) == "1")
        rp = list(rep1.values())[0]
        lv = [v["kept_other"] for v in rp["cells"].values() if v["kept_other"] < v["before_other"]]
        even = (max(lv) - min(lv) <= 1) if lv else True
        full = all(v["kept_other"] == v["before_other"] for v in rp["cells"].values()
                   if v["before_other"] <= (min(lv) if lv else 0))
        lvx = [v["kept_extra"] for v in rp["cells"].values() if v["kept_extra"] < v["before_extra"]]
        evenx = (max(lvx) - min(lvx) <= 1) if lvx else True
        res[cap] = dict(kept=len(k1), det=k1 == k2, x_all=x_all, x_kept=x_kept, o_kept=o_kept, even=even and full,
                        evenx=evenx, reason=sorted({r["drop_reason"] for r in R1 if str(r["keep"]) != "1"}))
    S1 = mk(SR.V_STAGE1)
    SR.thin(S1, 10)
    s1_ok = all(str(r["keep"]) == "1" for r in S1)
    R = mk(SR.V_NEW)
    caps = SR.thin(R, 300)
    chk = SR.checks(R, {})
    md = SR.counts_md(chk, R, caps)
    ok = (res[300]["kept"] == 300 and res[300]["x_kept"] == res[300]["x_all"] and res[300]["even"] and res[300]["det"]
          and res[4]["kept"] == 4 and res[4]["o_kept"] == 0 and res[4]["evenx"] and res[4]["det"] and s1_ok
          and "record cap 300" in md and "| cap cell (N, rate band)" in md and res[300]["reason"] == ["cap_300"])
    check("K", ok, "393 real rows (%d with q > 1 as extras): cap 300 -> kept %d (extras %d / %d, others %d), even over "
                   "cells %s, deterministic %s; cap 4 (below the extras) -> kept %d (others %d, extras %d evenly %s); stage-1 rows untouched %s; "
                   "RECORD_COUNTS cap table %s" % (
                       res[300]["x_all"], res[300]["kept"], res[300]["x_kept"], res[300]["x_all"], res[300]["o_kept"],
                       res[300]["even"], res[300]["det"], res[4]["kept"], res[4]["o_kept"], res[4]["x_kept"],
                       res[4]["evenx"], s1_ok, "record cap 300" in md))


def t_v2(a):
    """spec v2 section 5, pure: (a) s2_tag_v2 on the REAL stage-1 1-D index rows of F3_sindecay_n0__M512 (fetched, job
    31545391): every piece row in_training 0 'v2: pieces excluded', every full row 1, all columns kept, a second write to
    the same output refused; (b) s2_records.finish on a real 1-D stage-1 data folder written by the real writers (the
    laptop gate run, --data1d): piece records tagged out of training, counts / cap over full-step records only;
    (c) s2_gen's piece recorder is off unless --pieces"""
    import subprocess
    src = os.path.join(a.fetched, "rec1d_F3n0M512_index.csv")
    out = os.path.join(a.out, "v2tag", "tagged.csv")
    tool = os.path.join(HERE, "s2_tag_v2.py")
    r1 = subprocess.call([sys.executable, "-B", tool, "--in", src, "--out", out])
    rows_in, rows = SR.read_csv(src), SR.read_csv(out)
    pieces = [r for r in rows if r["level"] == "piece"]
    full = [r for r in rows if r["level"] != "piece"]
    same = all({k: v for k, v in r.items() if k not in ("in_training", "in_training_reason")} == q
               for r, q in zip(rows, rows_in))
    r2 = subprocess.call([sys.executable, "-B", tool, "--in", src, "--out", out])
    ok_a = (r1 == 0 and r2 == 2 and len(rows) == len(rows_in) and same and pieces and
            all(r["in_training"] == "0" and r["in_training_reason"] == SR.PIECES_OUT for r in pieces) and
            all(r["in_training"] == "1" for r in full))
    msg = "tag: %d rows, %d pieces out, %d full in, columns kept %s, rerun refused %s" % (
        len(rows), len(pieces), len(full), same, r2 == 2)
    ok_b = True
    if a.data1d:
        import shutil
        d = os.path.join(a.out, "v2data")
        shutil.copytree(a.data1d, d)
        meta = {"F3_sindecay_n0__M512": dict(case="F3_sindecay_n0", dim=1, grid="512", law="kappa0 u^n", coef=0.15,
                                             role="train", ladder=[12], ladder_status=SR.LADDER_UNCONFIRMED,
                                             record_path_version=SR.V_STAGE1)}
        o = os.path.join(a.out, "v2data_s2")
        os.makedirs(o, exist_ok=True)
        res = SR.finish(d, meta, 1, o)
        x = SR.read_csv(os.path.join(d, "s2_record_index.csv"))
        cc = list(res["cases"].values())[0]
        pz = [r for r in x if r["level"] == "piece"]
        ok_b = (pz and all(r["in_training"] == "0" and r["in_training_reason"] == SR.PIECES_OUT for r in pz)
                and all(r["in_training"] == "1" for r in x if r["level"] != "piece")
                and cc["kept"] == len(x) - len(pz) and cc["pieces_out_of_training"] == len(pz)
                and sum(cc["cells"].values()) == len(x) - len(pz) and not res["stop"]
                and SR.PIECES_OUT in open(os.path.join(o, "RECORD_COUNTS.md")).read())
        msg += "; finish on the real 1-D folder: %d records, %d pieces tagged out, training %d, cells sum %d, STOP %s" % (
            len(x), len(pz), cc["kept"], sum(cc["cells"].values()), res["stop"] or "none")
    g = open(os.path.join(HERE, "s2_gen.py")).read()
    ok_c = "if a.pieces and not a.no_pieces and want_p:" in g
    check("V", ok_a and ok_b and ok_c, msg + "; s2_gen pieces only with --pieces %s" % ok_c)


def t_v2cases(a):
    """s2_cases_from_v2 on REAL fetched probe RUN files (v2_C_1 and v2_A_1: levels/*.json, levels/dev/*.json,
    v2_registry.json, search/ as fetched -- empty at fetch time) + the v2 path of s2_job on the real levels:
    (a) the generator: every accepted case without a ladder and every STOP level is SKIPPED with its reason; no entry is
        invented; the gate entry (TG2k0p2_64, chain v2, stage-1 roots, route stage1) is written;
    (b) on each real accepted level (entry() with the level's label / coefficient / registry, ladder = the probe's start
        step N_ref as a PLACEHOLDER since no search exists yet): derived_cfg puts the label into the config's case_labels
        (flow TG2 / TGV, kappa0 = the coefficient), the split per role, the roots = <RUN>/build; child_cmd = sp_v2_chain
        entry s2_gen --law orig ... -- gen --case <label>; child_env SP_V2_REG = the RUN's registry; record_cap 325 3-D
        train / 650 else; the gate entry's config finds the present label TG2k0p2_64"""
    import subprocess
    import s2_cases_from_v2 as G
    rows, okb = [], True
    os.environ["S5_CODE_ROOT"] = os.path.dirname(os.path.dirname(SJ.S5))
    for job, run in (("C", "v2_C_1"), ("A", "v2_A_1")):
        src = os.path.join(a.v2fetch, run)
        ra = "/orcd/scratch/orcd/010/sanaamz/herm_step_probe/" + run
        out = os.path.join(a.out, "v2cases_%s.json" % run)
        gate = os.path.join(a.out, "gate_%s.json" % run)
        rc = subprocess.call([sys.executable, "-B", os.path.join(HERE, "s2_cases_from_v2.py"), "--run", src, "--run-as",
                              ra, "--jobs", job, "--out", out, "--gate-out", gate])
        d = json.load(open(out))
        lv = {f[:-5]: json.load(open(os.path.join(src, "levels", f))) for f in os.listdir(os.path.join(src, "levels"))
              if f.endswith(".json")}
        searched = set(f[:-5] for f in os.listdir(os.path.join(src, "search"))) if os.path.isdir(
            os.path.join(src, "search")) else set()
        exp_skip = {k for k, v in lv.items() if v["status"] != "accepted" or k not in searched}
        got_skip = {x["case"] for x in d["skipped"]}
        rows.append("%s: %d levels (%d accepted), %d search files, %d entries, %d skipped %s" % (
            run, len(lv), sum(v["status"] == "accepted" for v in lv.values()), len(searched), len(d["cases"]),
            len(got_skip), sorted(got_skip)))
        okb = okb and rc == 0 and got_skip == exp_skip and len(d["cases"]) == len(lv) - len(exp_skip)
        gl = json.load(open(gate))["cases"]
        g, g3 = gl[0], gl[1]
        okb = okb and len(gl) == 2 and g["run_label"] == "TG2k0p2_64" and g["chain"] == "v2" and g["label_route"] == "stage1"
        okb = okb and g3["run_label"] == "TGVk0p2_64" and g3["dim"] == 3 and g3["stage1"]["data"].endswith("armA/data_r0")
        g3c = dict(g3, config=os.path.expandvars(g3["config"]), lock="lock6", exit_rule="ON")
        cfg3 = SJ.load_cfg(SJ.derived_cfg(g3c, os.path.join(a.out, "gaterun3_%s" % run)))
        cmd3 = SJ.child_cmd(g3c, os.path.join(HERE, "s2_gen.py"), "--stage1", "--", "gen", "--case", "TGVk0p2_64")
        ok3 = (cfg3["a_prime"]["case_roots"]["TGVk0p2_64"]["LTJ_CASE_ROOT"].endswith("cs16/run_1/cases")
               and cmd3[2].endswith("sp_v2_chain.py") and cmd3[3] == "entry")
        okb = okb and ok3
        rows.append("3-D gate entry: config label / cs16 roots / sp_v2_chain entry %s" % ok3)
        # (b) the v2 path on every real accepted level (placeholder ladder)
        reg = json.load(open(os.path.join(src, "v2_registry.json")))
        for cid, v in sorted(lv.items()):
            if v["status"] != "accepted":
                continue
            c0 = next(x for x in G.VC.cases() if x["id"] == cid)
            e = G.entry(cid, c0["dim"], G.VC.grid_str(c0["dim"], c0["N_grid"]), c0["law"], v["coefficient"],
                        "select" if c0["job"] == "C" else "train", [c0["N_ref"]], v["label"], ra, dict(keep=True))
            e["config"] = os.path.expandvars(e["config"])
            e.update(lock="lock6", exit_rule="ON")
            run2 = os.path.join(a.out, "v2run_%s" % run)
            cfg = SJ.load_cfg(SJ.derived_cfg(e, run2))
            fl = "TG2" if c0["dim"] == 2 else "TGV"
            k = repr(float(v["coefficient"]))
            cmd = SJ.child_cmd(e, os.path.join(HERE, "s2_gen.py"), "--law", "orig", "--", "gen", "--case", v["label"])
            env = SJ.child_env(e, run2, "t", 0.1, cfg)
            sp = "FIT" if e["role"] == "train" else "SELECT"
            ok1 = (cfg["case_labels"][fl][k] == v["label"] and float(v["coefficient"]) in cfg["split"][sp][fl]
                   and cfg["a_prime"]["case_roots"][v["label"]]["LTJ_CASE_ROOT"] == ra + "/build/cases"
                   and cmd[2].endswith("sp_v2_chain.py") and cmd[3] == "entry" and cmd[4].endswith("s2_gen.py")
                   and env["SP_V2_REG"] == ra + "/v2_registry.json" and env["LTJ_CASE_ROOT"] == ra + "/build/cases"
                   and v["label"] in reg and e["record_cap"] == (325 if (c0["dim"] == 3 and e["role"] == "train") else 650))
            okb = okb and ok1
            rows.append("  %s label %s c %r %s cap %d: cfg label / split / roots / chain cmd / env %s" % (
                cid, v["label"], v["coefficient"], e["role"], e["record_cap"], ok1))
        gc = dict(g, config=os.path.expandvars(g["config"]), lock="lock6", exit_rule="ON")
        cfgg = SJ.load_cfg(SJ.derived_cfg(gc, os.path.join(a.out, "gaterun_%s" % run)))
        okb = okb and cfgg["a_prime"]["case_roots"]["TG2k0p2_64"]["LTJ_CASE_ROOT"].endswith("tg2_A_train/cases")
    check("G", okb, " | ".join(rows) + " | NOT COVERED: entries from a real search ladder (no search file existed at "
                                        "fetch time; the ladder is a placeholder in (b))")


def t_rule(a):
    """the search-rule check of s2_cases_from_v2, pure, on a copy of the REAL fetched v2_C_1 files: search/<case>.json
    added for two accepted cases (ladder + keep ok), one with rule_version = sp_v2_job.SEARCH_RULE, one with an older
    rule; plus a search/superseded/ file and a levels/rulings/ file holding a DIFFERENT ladder for the good case ->
    exactly the current-rule case becomes an entry (its ladder from search/<case>.json), the other is skipped 'ladder from a
    superseded search rule', the superseded / rulings files are never read (their ladder never appears)"""
    import s2_cases_from_v2 as G
    import sp_v2_job as VJ
    src = os.path.join(a.v2fetch, "v2_C_1")
    run = os.path.join(a.out, "rule_run")
    shutil.copytree(src, run)
    os.makedirs(os.path.join(run, "search", "superseded"), exist_ok=True)
    os.makedirs(os.path.join(run, "levels", "rulings"), exist_ok=True)
    good, old = "TG2_rho_D0p3_64", "TGV_rho_D0p3_64"
    mk = lambda lad, rv: dict(ladder=dict(N=lad), keep=dict(ok=True, n_ge6=5), rule_version=rv, D_at_largest_step=1.0)  # noqa
    json.dump(mk([90, 100, 110, 123, 135, 150, 165], VJ.SEARCH_RULE), open(os.path.join(run, "search", good + ".json"), "w"))
    json.dump(mk([80, 90, 100], "an older rule"), open(os.path.join(run, "search", old + ".json"), "w"))
    json.dump(mk([777, 778, 779], VJ.SEARCH_RULE), open(os.path.join(run, "search", "superseded", good + "_x.json"), "w"))
    json.dump(dict(ladder=[888]), open(os.path.join(run, "levels", "rulings", good + ".json"), "w"))
    ents, skipped = G.cases_of_run(run, ["C"], "/orcd/x/v2_C_1")
    sk = {x["case"]: x["why"] for x in skipped}
    ok = ([e["case"] for e in ents] == [good] and ents[0]["ladder"] == [90, 100, 110, 123, 135, 150, 165]
          and sk.get(old, "").startswith("ladder from a superseded search rule")
          and all(N not in ents[0]["ladder"] for N in (777, 888)))
    check("U", ok, "entries %s (ladder %s); skipped %s" % ([e["case"] for e in ents], ents[0]["ladder"] if ents else None,
                                                          {k: v[:60] for k, v in sk.items()}))


def t_gatecmp(a):
    """the gate's comparison rule (s2_job.compare_records), pure, on arm A's REAL record (TGVk0p2_64 N 123 s 10 k 2):
    an identical copy -> bitwise, pass; d_tight perturbed by 1e-10 relative (sha differs) -> within 1e-8, FLAGGED, pass;
    perturbed by 1e-6 -> over, FAIL; a missing id -> FAIL"""
    import numpy as np
    rows = {r["rid"]: r for r in SR.read_csv(os.path.join(a.inputs, "armA_record_index.csv")) if r["rid"] == RID}
    src = os.path.join(a.inputs, "armA")
    res = {}
    for tag, eps in (("same", 0.0), ("tiny", 1e-10), ("big", 1e-6)):
        d = os.path.join(a.out, "gatecmp_" + tag)
        for sub in ("steps", "recs"):
            os.makedirs(os.path.join(d, sub), exist_ok=True)
        r = rows[RID]
        shutil.copyfile(os.path.join(src, r["step_file"]), os.path.join(d, r["step_file"]))
        z = dict(np.load(os.path.join(src, r["rec_file"])))
        if eps:
            z["d_tight"] = z["d_tight"] * (1.0 + eps)
        np.savez(os.path.join(d, r["rec_file"]), **z)
        got = {RID: dict(r, sha256=SR.sha_arrays(**{k: z[k] for k in z}))}
        res[tag] = SJ.compare_records(rows, got, src, d)
    miss = SJ.compare_records(rows, {}, src, src)
    ok = (res["same"]["ok"] and res["same"]["bitwise"] == 1 and res["tiny"]["ok"] and res["tiny"]["n_flagged"] == 1
          and not res["big"]["ok"] and res["big"]["n_over"] == 1 and not miss["ok"])
    check("T", ok, "identical: ok %s bitwise %d; 1e-10: ok %s flagged %d (max %.2e); 1e-6: ok %s over %d (max %.2e); "
                   "missing id: ok %s" % (res["same"]["ok"], res["same"]["bitwise"], res["tiny"]["ok"],
                                         res["tiny"]["n_flagged"], res["tiny"]["max_rel_dev"], res["big"]["ok"],
                                         res["big"]["n_over"], res["big"]["max_rel_dev"], miss["ok"]))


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
    ap.add_argument("--fetched", default="")
    ap.add_argument("--data1d", default="")
    ap.add_argument("--v2fetch", default="")
    ap.add_argument("--only", nargs="*", default=None, help="test names (t_record t_select t_extras t_cap t_census t_pool)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    for t in (t_record, t_select, t_extras, t_cap, t_v2, t_v2cases, t_rule, t_gatecmp, t_census, t_pool):
        if a.only and t.__name__ not in a.only:
            continue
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
