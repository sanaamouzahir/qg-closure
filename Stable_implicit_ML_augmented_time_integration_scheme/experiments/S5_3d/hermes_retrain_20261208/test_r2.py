"""test_r2.py -- the 8 Dec retrain path (r2_src, r2_train, r2_tables).  CPU, jax float64.
    [R2_REAL=<folder of real present records>] [R2_B1_INPUTS=<big1_inputs folder>] [R2_1C_EVAL=<stage 1c eval/LPW_s2.csv>]
    [R2_WARM=<LPW_s2 params_final.pkl>] python -B test_r2.py <tmp folder>
  L1  loader rules on synthetic lab-format and repo-format sources: pieces, in_training 0, keep 0, label filter, stage-1 rows
      in a new index, dropped cases never enter; a never-trained case with role train is refused; ids / passes unique
  L2  sampler: every training step draws exactly ONE record per (d, case), from that case's fit records only (pieces never)
  L3  REAL present records: the r2 loader's (X, T, om, s, w) == the stage-1c path (b1_rec manifest_rows + load + xy), bitwise
  L4  loss identity on a fixed real record set: b1_train.make_loss('log') == the formula mean over d of the per-d mean of
      1/2 ln(r^2 + 0.02^2) with r from b1_train.r_record (per record, independent of the batched code)
  L5  the warm-start network's r on the real records == stage 1c's own eval (eval/LPW_s2.csv), per rid (1e-5 on the GPU;
      5e-3 on a CPU: stage 1c ran its float32 convolutions in TF32 on the L40S)
  L7  fd_off (Sanaa 9 Dec ~22:45): records with fd_off = 1 are kept, new and present, and counted per source
  L8  coverage gate (Sanaa 10 Dec): balanced set passes; each rule R0-R4 fails when broken
  L9  pool read probe: a readable source passes with throughput logged; a stalled read times out with RC_POOL
  L10 top-up case alias: a top-up label joins its present case; a repeated pass is still refused
  L6  warm start: step-0 score == the warm network's; lr 0 for every step leaves the weights unchanged bit for bit; a real
      step changes them; seed = data order only (same start, different draws)
  S1  CPU smoke end to end: manifest -> all --smoke (load, 3-phase train, eval, select, tables) on synthetic + real records"""
import json
import argparse
import math
import os
import pickle
import shutil
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import r2_train as RT  # noqa: E402
import r2_src as R  # noqa: E402
import b1_rec as B  # noqa: E402
import b1_train as T  # noqa: E402
import b1_n2c as C  # noqa: E402

RES = []
REAL = os.environ.get("R2_REAL", "")
B1IN = os.environ.get("R2_B1_INPUTS", "")
EV1C = os.environ.get("R2_1C_EVAL", "")
WARM = os.environ.get("R2_WARM", "")


def check(name, ok, msg):
    RES.append((name, bool(ok)))
    print("%s %s %s" % ("ok  " if ok else "FAIL", name, msg), flush=True)


def lab_folder(root, d, rows_spec, index_name="record_index.csv", extra_cols=None, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(root, "steps"), exist_ok=True)
    os.makedirs(os.path.join(root, "recs"), exist_ok=True)
    rows = []
    for i, sp in enumerate(rows_spec):
        case, rung, n, k = sp["case"], sp.get("rung", 100), sp["n"], sp.get("k", 2)
        shp = {1: (1, 64), 2: (5, 16, 16, 1), 3: (5, 8, 8, 8)}[d]

        def fld():
            a = rng.normal(size=shp)
            if d == 2:
                a[3] = 0.0
                a = np.repeat(a, 5, axis=3)
            return a
        u, dk, dp = fld(), 1e-6 * fld(), 2e-6 * fld()
        us = u + dk + 1e-7 * fld()
        tag = "_p1" if sp.get("level") == "piece" else ""
        sf = "steps/%s_N%04d_s%05d%s.npz" % (case, rung, n, tag)
        rf = "recs/%s_N%04d_s%05d%s_k%02d.npz" % (case, rung, n, tag, k)
        np.savez(os.path.join(root, sf), S_u=u, ustar=us, w=np.ones(shp[0]), h=np.float64(0.1), dt=np.float64(0.01),
                 nu=np.float64(1.0), e_ref=np.float64(np.nan))
        arr = dict(u=u, d_dep=dk, d_tight=dk, d_prev=dp, D_prev=dp)
        np.savez(os.path.join(root, rf), **arr)
        r = dict(rid="%s|%d|%d|%d|%s|%d" % (case, rung, n, k, sp.get("level", "full"), i), case=case, rung=rung, n=n, k=k,
                 dt=0.816 / rung, twin_class="M", q_phi=0.5 + 0.1 * (k % 5), step_file=sf, rec_file=rf,
                 sha256=B.sha_arrays(**arr), ustar_residual_over_nu=1e-12, level=sp.get("level", "full"))
        r.update(sp.get("cols", {}))
        rows.append(r)
    cols = list(rows[0].keys())
    for r in rows:
        for c in r:
            if c not in cols:
                cols.append(c)
    R.write_csv(os.path.join(root, index_name), rows, cols)
    return root


def repo_folder(root, metas, d=1, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(root, exist_ok=True)
    arrays = {}
    for i, m in enumerate(metas):
        dk = rng.normal(size=(1, 64)) * 1e-6
        arrays.update({"r%d.dk" % i: dk, "r%d.dprev" % i: 0.5 * dk, "r%d.e" % i: 0.1 * dk + 1e-8 * rng.normal(size=dk.shape),
                       "r%d.w" % i: np.ones(1)})
    np.savez(os.path.join(root, "run_a.npz"), n=np.asarray(len(metas)), meta=np.asarray(json.dumps(dict(records=metas))),
             **arrays)
    return root


def synthetic_sources(tmp):
    pres1 = lab_folder(os.path.join(tmp, "pres1"), 1, [
        dict(case="CaseA__M64", n=n, k=k) for n in range(1, 8) for k in (2, 3)] + [
        dict(case="CaseA__M64", n=3, k=4, level="piece"), dict(case="CaseA__M64", n=6, k=5, level="piece"),
        dict(case="SelA__M64", n=2, k=2), dict(case="SelA__M64", n=3, k=2), dict(case="Drop__M64", n=1, k=2)])
    new_spec = [dict(case="CaseA__M64", rung=200, n=n, k=2, cols=dict(record_path_version="spec-v1, 8 Dec", role="train",
                                                                     keep=1, label_filter_ok=1, in_training=1))
                for n in range(1, 7)]
    new_spec += [
        dict(case="CaseA__M64", rung=200, n=7, k=2, level="piece", cols=dict(record_path_version="spec-v1, 8 Dec", role="train",
                                                                            keep=1, label_filter_ok=1, in_training=0)),
        dict(case="CaseA__M64", rung=200, n=8, k=2, cols=dict(record_path_version="spec-v1, 8 Dec", role="train", keep=1,
                                                             label_filter_ok=1, in_training=0, in_training_reason="x")),
        dict(case="CaseA__M64", rung=200, n=9, k=2, cols=dict(record_path_version="spec-v1, 8 Dec", role="train", keep=0,
                                                             drop_reason="cap_650", label_filter_ok=1, in_training=1)),
        dict(case="CaseA__M64", rung=200, n=11, k=2, cols=dict(record_path_version="spec-v1, 8 Dec", role="train", keep=1,
                                                              label_filter_ok=0, in_training=1)),
        dict(case="CaseA__M64", rung=100, n=1, k=3, cols=dict(record_path_version="stage1", role="train", keep=1,
                                                             label_filter_ok=1, in_training=1)),
        dict(case="NewB__M64", rung=50, n=1, k=2, cols=dict(record_path_version="spec-v1, 8 Dec", role="train", keep=1,
                                                           label_filter_ok=1, in_training=1)),
        dict(case="NewB__M64", rung=50, n=2, k=2, cols=dict(record_path_version="spec-v1, 8 Dec", role="train", keep=1,
                                                           label_filter_ok=1, in_training=1)),
        dict(case="NewSel__M64", rung=50, n=2, k=2, cols=dict(record_path_version="spec-v1, 8 Dec", role="select", keep=1,
                                                             label_filter_ok=1, in_training=1))]
    new1 = lab_folder(os.path.join(tmp, "new1"), 1, new_spec, "s2_record_index.csv", seed=1)
    pres2 = lab_folder(os.path.join(tmp, "pres2"), 2, [dict(case="TGs_16", n=n, k=2) for n in range(1, 7)] +
                       [dict(case="TGsSel_16", n=1, k=2)], seed=2)
    pres3 = lab_folder(os.path.join(tmp, "pres3"), 3, [dict(case="TGV3_8", n=n, k=2) for n in range(1, 7)] +
                       [dict(case="KHt_8", n=1, k=2)], seed=3)
    rep = repo_folder(os.path.join(tmp, "repo1"), [
        dict(case="RepC", n=1, k=2, dt=0.01, q_gate=0.5, piece=False, ustar_ok=True, label_res=1e-4),
        dict(case="RepC", n=2, k=2, dt=0.01, q_gate=0.7, piece=False, ustar_ok=True, label_res=1e-4),
        dict(case="RepC", n=3, k=2, dt=0.01, q_gate=0.7, piece=True, ustar_ok=True, label_res=1e-4),
        dict(case="RepC", n=4, k=2, dt=0.01, q_gate=0.7, piece=False, ustar_ok=True, label_res=0.5)])
    J = dict(drop_cases=["Drop__M64"], rho={"CaseA__M64": 1000.0}, sources=[
        dict(name="pres1", kind="lab", root=pres1, d=1, version="stage1",
             roles={"CaseA__M64": "train", "SelA__M64": "select", "Drop__M64": "train"}),
        dict(name="new1", kind="lab", root=new1, d=1, version="new", index="s2_record_index.csv"),
        dict(name="pres2", kind="lab", root=pres2, d=2, version="stage1", roles={"TGs_16": "train", "TGsSel_16": "select"}),
        dict(name="pres3", kind="lab", root=pres3, d=3, version="stage1", roles={"TGV3_8": "train", "KHt_8": "eval"}),
        dict(name="repo1", kind="repo", root=rep, d=1, version="new", roles={"RepC": "train"})])
    p = os.path.join(tmp, "sources.json")
    json.dump(J, open(p, "w"), indent=1)
    return p, J


def t_rules(tmp):
    p, J = synthetic_sources(tmp)
    srcs, extra = R.load_sources(p)
    rows = R.manifest(srcs, extra)
    inc = [r for r in rows if r["include"]]
    why = {}
    for r in rows:
        if not r["include"]:
            k = r["reason"].split(":")[0]
            why[k] = why.get(k, 0) + 1
    want = {"piece": 4, "in_training_0": 1, "keep_0": 1, "label_filter": 2, "stage1_row_in_new_source": 1, "dropped_case": 1}
    nopiece = all(r["level"] != "piece" for r in inc)
    ok_new = sorted((r["case"], r["n"]) for r in inc if r["source"] == "new1") == sorted(
        [("CaseA__M64", n) for n in range(1, 7)] + [("NewB__M64", 1), ("NewB__M64", 2), ("NewSel__M64", 2)])
    J2 = json.loads(json.dumps(J))
    J2["sources"][3]["roles"]["KHt_8"] = "train"
    p2 = os.path.join(tmp, "sources_bad.json")
    json.dump(J2, open(p2, "w"))
    try:
        R.manifest(*R.load_sources(p2))
        refused = False
    except R.SourceError:
        refused = True
    Dok = all(abs(r["D"] - r["dt"] * 1000.0) < 1e-12 for r in inc if r["case"] == "CaseA__M64")
    check("L1", why == want and nopiece and ok_new and refused and Dok and len(inc) == len(rows) - sum(want.values()),
          "excluded by reason %s (want %s); included %d of %d; no piece included %s; new-source set exact %s; KH with role "
          "train refused %s; D = dt x rho %s" % (why, want, len(inc), len(rows), nopiece, ok_new, refused, Dok))
    return p, rows


def t_fd_off(tmp):
    """L7: Sanaa's 9 Dec ~22:45 ruling -- records with fd_off = 1 are KEPT (new and present) and counted per source"""
    nv = dict(record_path_version="spec-v1, 8 Dec", role="train", keep=1, label_filter_ok=1, in_training=1)
    newA = lab_folder(os.path.join(tmp, "fdA"), 1, [dict(case="FdA__M64", rung=90, n=n, k=2, cols=dict(nv, fd_off=int(n in (2, 3))))
                                                    for n in range(1, 7)], "s2_record_index.csv", seed=7)
    pres = lab_folder(os.path.join(tmp, "fdP"), 1, [dict(case="FdP__M64", n=n, k=2, cols=dict(fd_off=int(n == 1)))
                                                    for n in range(1, 4)], seed=9)
    J = dict(sources=[dict(name="fdA", kind="lab", root=newA, d=1, version="new", index="s2_record_index.csv"),
                      dict(name="fdP", kind="lab", root=pres, d=1, version="stage1", roles={"FdP__M64": "train"})])
    p = os.path.join(tmp, "fd.json")
    json.dump(J, open(p, "w"))
    rows = R.manifest(*R.load_sources(p), hash_files=False)
    cnt = R.fd_off_counts(rows)
    ok = all(r["include"] for r in rows) and cnt == {"fdA": (2, 2), "fdP": (1, 1)} and not any(r["reason"] for r in rows)
    check("L7", ok, "fd_off = 1 records kept (new and present): every row included %s; counted per source %s (want "
          "fdA 2 / 2 included, fdP 1 / 1)" % (all(r["include"] for r in rows), cnt))


def t_gate():
    """L8: the coverage gate -- a balanced synthetic ensemble PASSES; removing one target level, thinning a band below 50,
    a case with 2 steps / one outcome, a case > 25 %, and a 1-D case without rho each FAIL with their rule"""
    import r2_gate as G

    def recs(d, case, n, Ns=(100, 120, 140), acc=0.5):
        out = []
        for i in range(n):
            N = Ns[i % len(Ns)]
            out.append(dict(d=d, case=case, role="train", split="fit", include=1, rung=N, dt=0.816 / N,
                            attempt="accepted" if (i % 100) < 100 * acc else "rejected", band="0.6-1"))
        return out
    lv = {"cases": {}}
    rows = []
    for d in (2, 3):
        for i, D in enumerate((0.01, 0.1, 1.0, 3.0, 10.0, 100.0, 20.0, 500.0)):
            c = "c%d_%d" % (d, i)
            lv["cases"][c] = dict(D_window=D, D_kind="window")
            rows += recs(d, c, 200)
    for g in ("a", "b", "c", "d", "e"):
        lv["cases"]["one_" + g] = dict(rho=1000.0)
        rows += recs(1, "one_" + g, 200)
    ok = G.evaluate([dict(r) for r in rows], lv)["passed"]
    r1 = G.evaluate([dict(r) for r in rows if r["case"] != "c2_2"], lv)["fails"]
    r3 = G.evaluate([dict(r) for r in rows if r["case"] != "c2_4" or r["rung"] != 140], lv)["fails"]
    big = [dict(r) for r in rows] + recs(3, "c3_0", 2000)
    r4 = G.evaluate(big, lv)["fails"]
    lv2 = json.loads(json.dumps(lv))
    del lv2["cases"]["one_a"]["rho"]
    r0 = G.evaluate([dict(r) for r in rows], lv2)["fails"]
    thin = [dict(r) for r in rows if r["case"] != "c2_2"] + recs(2, "c2_2", 40)
    r2 = G.evaluate(thin, lv)["fails"]
    short = [dict(r) for r in rows if r["case"] != "one_b"] + recs(1, "one_b", 60)
    lv3 = json.loads(json.dumps(lv))
    lv3["exemptions"] = [dict(rule="R1", case_prefix="one_b", reason="physics limit", ruling="test ruling")]
    rs_no = G.evaluate([dict(r) for r in short], lv)
    rs_ex = G.evaluate([dict(r) for r in short], lv3)
    exok = (not rs_no["passed"] and rs_ex["passed"] and any("EXEMPT by test ruling: physics limit" in x for x in rs_ex["exempt"]))
    lv4 = json.loads(json.dumps(lv))
    for c in lv4["cases"]:
        lv4["cases"][c]["cfl_N"] = 30.0
    rc4 = G.evaluate([dict(r) for r in rows], lv4)
    rc5 = G.evaluate([dict(r) for r in rows], lv)
    cflok = (not rc4["cfl_flags"] and rc4["passed"] and any(f.startswith("CFL d 2") for f in rc5["cfl_flags"])
             and rc5["passed"])
    good = (cflok and exok and ok and any(f.startswith("R1 d 2: target D 1 ") for f in r1) and any(f.startswith("R2 d 2 band 0.3-3") for f in r2)
            and any(f.startswith("R3 c2_4") for f in r3) and any(f.startswith("R4 c3_0") for f in r4)
            and any(f.startswith("R0 one_a") for f in r0))
    check("L8", good, "coverage gate: CFL table information only, flags without failing %s; named exemption honoured and printed %s; balanced set PASS %s; band of 40 -> %s; missing D 1 -> %s; 2 steps -> %s; > 25 %% -> %s; 1-D rho missing -> %s" % (
        cflok, exok, ok, [f for f in r2 if f.startswith("R2")][:1], [f for f in r1 if f.startswith("R1")][:1], [f for f in r3 if f.startswith("R3")][:1],
        [f for f in r4 if f.startswith("R4")][:1], [f for f in r0 if f.startswith("R0")][:1]))


def t_probe(tmp):
    """L9: the bounded pool read probe -- a readable 'pool' source passes and logs throughput; a stalled read (simulated
    by R2_PROBE_SLEEP) hits the timeout and the probe returns RC_POOL with a TIMEOUT message, in bounded wall time"""
    root = lab_folder(os.path.join(tmp, "pool_src"), 1, [dict(case="PoolC__M64", n=n, k=2) for n in range(1, 4)], seed=11)
    J = dict(sources=[dict(name="poolA", kind="lab", root=root, d=1, version="new", index="record_index.csv",
                           roles={"PoolC__M64": "train"})])
    p = os.path.join(tmp, "pool.json")
    json.dump(J, open(p, "w"))
    run = os.path.join(tmp, "probe_run")
    rc_ok = RT.main(["probe", "--run", run, "--sources", p, "--pool-prefix", root, "--probe-timeout", "60"])
    pj = json.load(open(os.path.join(run, "done", "pool_probe.json")))
    os.environ["R2_PROBE_SLEEP"] = "30"
    t0 = time.time()
    try:
        rc_to = RT.main(["probe", "--run", run, "--sources", p, "--pool-prefix", root, "--probe-timeout", "3"])
    finally:
        del os.environ["R2_PROBE_SLEEP"]
    wall = time.time() - t0
    pt = json.load(open(os.path.join(run, "done", "pool_probe.json")))
    check("L9", rc_ok == 0 and "poolA" in pj["sources"] and pj["sources"]["poolA"]["MB_per_s"] > 0 and rc_to == RT.RC_POOL
          and any("TIMEOUT" in x for x in pt["failed"]) and wall < 20,
          "pool probe: readable source rc %s (%.1f MB/s logged); stalled read rc %s after %.1f s (timeout 3 s): %s" % (
              rc_ok, pj["sources"].get("poolA", {}).get("MB_per_s", float("nan")), rc_to, wall, pt["failed"]))


def t_alias(tmp):
    """L10: a top-up label (case_alias) joins its present case: one (d, case) group for the draw, rho of the case for D,
    no duplicate-pass refusal for new step sizes; an aliased row repeating a present pass is still refused"""
    nv = dict(record_path_version="spec-v1, 8 Dec", role="train", keep=1, label_filter_ok=1, in_training=1)
    pres = lab_folder(os.path.join(tmp, "alP"), 1, [dict(case="AlC__M64", rung=100, n=n, k=2) for n in range(1, 7)], seed=12)
    top = lab_folder(os.path.join(tmp, "alT"), 1, [dict(case="AlC_topup_g64__M64", rung=110, n=n, k=2, cols=nv)
                                                   for n in range(1, 7)], "s2_record_index.csv", seed=13)
    J = dict(case_alias={"AlC_topup_g64__M64": "AlC__M64"}, rho={"AlC__M64": 100.0}, sources=[
        dict(name="alP", kind="lab", root=pres, d=1, version="stage1", roles={"AlC__M64": "train"}),
        dict(name="alT", kind="lab", root=top, d=1, version="new", index="s2_record_index.csv")])
    p = os.path.join(tmp, "al.json")
    json.dump(J, open(p, "w"))
    rows = R.manifest(*R.load_sources(p), hash_files=False)
    one = {r["case"] for r in rows if r["include"]} == {"AlC__M64"} and {r["case_label"] for r in rows} == {
        "AlC__M64", "AlC_topup_g64__M64"} and all(abs(r["D"] - r["dt"] * 100.0) < 1e-12 for r in rows)
    T_ = R.read_csv(os.path.join(top, "s2_record_index.csv"))
    T_[0]["rung"] = "100"
    T_[0]["n"] = "1"
    R.write_csv(os.path.join(top, "s2_record_index.csv"), T_, list(T_[0].keys()))
    try:
        R.manifest(*R.load_sources(p), hash_files=False)
        dup = False
    except R.SourceError:
        dup = True
    check("L10", one and dup, "top-up label joins its case (one group, D = dt x rho of the case) %s; a repeated present "
          "pass under the alias refused %s" % (one, dup))


def t_sampler(rows, roots):
    fit = [m for m in rows if m["include"] and m["split"] == "fit"]
    T.CUR["arch"] = "n2w12"
    B.SLAB_REL_TOL = 1e-2
    data, bad = RT.load_set(fit, roots, 1)
    ts = T.TrainSet(fit, data, 1.0)
    rng = np.random.default_rng([0, 20261203, 11])
    byc = {}
    for m in fit:
        byc.setdefault((m["d"], m["case"]), set()).add(m["rid"])
    ok, seen = True, set()
    orig = T.TrainSet.batch
    for _ in range(200):
        drawn = []
        st = rng.bit_generator.state
        for k in ts.keys:
            drawn.append((k, ts.cases[k][int(rng.integers(len(ts.cases[k])))]))
        rng.bit_generator.state = st
        b = orig(ts, rng)
        ok &= sum(v["X"].shape[0] for v in b.values()) == len(ts.keys)
        ok &= all(rid in byc[k] for k, rid in drawn)
        seen |= {rid for _, rid in drawn}
    allfit = set().union(*byc.values())
    check("L2", ok and not bad and seen <= allfit and len(ts.keys) == len(byc),
          "200 steps: one record per (d, case) per step over %d groups %s; every drawn record is a fit record of its case; "
          "%d of %d fit records drawn" % (len(ts.keys), sorted(ts.keys), len(seen), len(allfit)))


def real_sources(tmp):
    """real present records: 1-D / 2-D samples (R2_REAL) and the two 3-D records of big1_inputs (R2_B1_INPUTS); indexes
    reduced to the rows whose files are here (the rest of each index is not fetched)"""
    J = dict(drop_cases=["TGVk0p252_64", "KHk0p0336_64"], sources=[])
    roles1 = json.load(open(os.path.join(os.path.dirname(CODE), "hermes_big1_20261203", "b1_roles_d1.json")))
    roles2 = json.load(open(os.path.join(os.path.dirname(CODE), "hermes_big1_20261203", "b1_roles_d2.json")))
    for nm, sub, d, roles in (("own1", "rec1d", 1, roles1), ("own2", "tg2A", 2, roles2), ("own2_2", "tg2B", 2, roles2)):
        root = os.path.join(REAL, sub)
        idx = [r for r in R.read_csv(os.path.join(root, "record_index.csv")) if os.path.exists(os.path.join(root, r["rec_file"]))]
        p = os.path.join(tmp, "idx_%s.csv" % nm)
        R.write_csv(p, idx, list(idx[0].keys()))
        J["sources"].append(dict(name=nm, kind="lab", root=root, d=d, version="stage1", index=p, roles=roles))
    if B1IN:
        for nm in ("armA", "d1"):
            idx = [r for r in R.read_csv(os.path.join(B1IN, "%s_record_index.csv" % nm))
                   if os.path.exists(os.path.join(B1IN, nm, r["rec_file"]))]
            p = os.path.join(tmp, "idx_%s.csv" % nm)
            R.write_csv(p, idx, list(idx[0].keys()))
            J["sources"].append(dict(name=nm, kind="lab", root=os.path.join(B1IN, nm), d=3, version="stage1", index=p,
                                     roles={c: v[0] for c, v in B.ROLES3.items() if v[1] == nm}))
    p = os.path.join(tmp, "sources_real.json")
    json.dump(J, open(p, "w"), indent=1)
    return p


def t_real(tmp):
    import jax.numpy as jnp
    p = real_sources(tmp)
    srcs, extra = R.load_sources(p)
    rows = R.manifest(srcs, extra)
    roots = {s["name"]: s["root"] for s in srcs}
    inc = [m for m in rows if m["include"]]
    npiece = sum(1 for m in rows if m["reason"] == "piece")
    B.SLAB_REL_TOL = 1e-2
    T.CUR["arch"] = "n2w12"
    ours, bad = RT.load_set(inc, roots, 1)
    dev = 0
    for s in srcs:
        roles = {c: (v, s["name"], None) for c, v in s["roles"].items()}
        m1, _ = B.manifest_rows(s["d"], R.read_csv(s["index"]), s["name"], roles)
        for m in m1:
            if m["rid"] not in ours:
                continue
            q = B.xy(B.load(roots[s["name"]], m))
            o = ours[m["rid"]]
            same = (np.array_equal(o[0], q["X"]) and np.array_equal(o[1], q["T"]) and np.array_equal(o[2], q["om"])
                    and np.array_equal(o[8], q["s"]) and np.array_equal(o[7], q["w"]))
            dev += int(not same)
    check("L3", not bad and dev == 0 and len(ours) == len(inc),
          "%d real present records (d = %s) through the r2 loader == the stage-1c path bitwise (X, T, om, s, w): %d differ; "
          "%d piece records excluded" % (len(ours), sorted({m["d"] for m in inc}), dev, npiece))
    if not WARM:
        check("L4", True, "skip (no R2_WARM)")
        return rows, roots, ours, p
    P = [tuple(jnp.asarray(x) for x in L) for L in RT.warm_params(WARM)]
    fit_like = [m for m in inc]
    ts = T.TrainSet(fit_like, ours, 1.0)
    rng = np.random.default_rng(5)
    batch = ts.batch(rng)
    groups, ds = T.to_groups(batch)
    L, Ld = T.make_loss("log", False, None, "equal")(P, groups, ds)
    per_d = {}
    for g, d in zip(batch.values(), ds):
        for i in range(g["X"].shape[0]):
            T_ = g["T"][i]
            item = (g["X"][i], T_, g["om"][i], 1.0, 1.0, 0.5, 0.0, None, None)
            y = np.asarray(C.forward_jax(P, jnp.asarray(g["X"][i][None])), np.float64)[0]
            r2 = float(np.sum(g["om"][i] * np.sum((T_ - y).reshape(T_.shape[0], -1) ** 2, axis=1)))
            per_d.setdefault(d, []).append(0.5 * math.log(r2 + 0.02 ** 2))
    ref = float(np.mean([np.mean(v) for v in per_d.values()]))
    rr = []
    for k in ts.keys:
        for rid in ts.cases[k][:1]:
            it = ours[rid]
            r, _, _ = T.r_record(P, it, None, k[0])
            X, Tt, om = it[0], it[1], it[2]
            y = np.asarray(C.forward_jax(P, jnp.asarray(X[None])), np.float64)[0]
            rr.append(abs(math.sqrt(float(np.sum(om * np.sum((Tt - y).reshape(Tt.shape[0], -1) ** 2, axis=1)))) - r) / r)
    check("L4", abs(float(L) - ref) <= 1e-12 * abs(ref) and max(rr) < 1e-10,
          "b1_train.make_loss('log') on a fixed real batch (%d groups, d %s) = %.15f; per-record formula = %.15f (rel dev "
          "%.1e); sqrt(sum om |T - y|^2) == r_record's |e - c|_S / |e|_S to %.1e" % (
              len(groups), ds, float(L), ref, abs(float(L) - ref) / abs(ref), max(rr)))
    return rows, roots, ours, p


def t_eval_identity(rows, roots, ours):
    if not (WARM and EV1C):
        check("L5", True, "skip (no R2_WARM / R2_1C_EVAL)")
        return
    import jax.numpy as jnp
    P = [tuple(jnp.asarray(x) for x in L) for L in RT.warm_params(WARM)]
    ref = {r["rid"]: r for r in R.read_csv(EV1C)}
    dev, n, nd = 0.0, 0, {}
    for m in rows:
        if m["include"] and m["rid"] in ref and m["rid"] in ours:
            r, r0, _ = T.r_record(P, ours[m["rid"]], None, m["d"])
            dev = max(dev, abs(r - float(ref[m["rid"]]["r"])) / float(ref[m["rid"]]["r"]),
                      abs(r0 - float(ref[m["rid"]]["r_P0"])) / float(ref[m["rid"]]["r_P0"]))
            n += 1
            nd[m["d"]] = nd.get(m["d"], 0) + 1
    import jax
    plat = jax.devices()[0].platform
    tol = 1e-5 if plat == "gpu" else 5e-3
    check("L5", n > 0 and dev <= tol, "warm network r and r_P0 on %d real records (per d %s) vs stage 1c's eval/LPW_s2.csv: "
          "max rel dev %.1e (tolerance %.0e on %s: stage 1c evaluated on the L40S, whose float32 convolutions run in TF32; "
          "the CPU computes full float32 -- emulating TF32 operands reproduces the 3-D records to 4e-7)" % (n, nd, dev, tol, plat))


def t_warm(tmp, rows, roots, ours):
    if not WARM:
        check("L6", True, "skip (no R2_WARM)")
        return
    import jax.numpy as jnp
    Pw = RT.warm_params(WARM)
    fit = [m for m in rows if m["include"]]
    ts = T.TrainSet(fit, ours, 1.0)
    val = [(m["d"], ours[m["rid"]]) for m in fit[:4]]
    run = os.path.join(tmp, "warm_run")
    cfg = dict(d_weight="equal", log_every=1, val_every=2, ckpt_every=2)
    sc0, _ = T.sel_score([tuple(jnp.asarray(x) for x in L) for L in Pw], None, False, val)
    RT.write_warm_state(run, "zero_lr", Pw, 0, val)
    T.train_one(run, "zero_lr", ts, None, False, "log", 0, 3, 0.0, val, cfg)
    Pz, _ = T.load_params(run, "zero_lr")
    same = all(np.array_equal(np.asarray(a), b) for La, Lb in zip(Pz, Pw) for a, b in zip(La, Lb))
    v0 = R.read_csv(os.path.join(run, "train", "zero_lr", "curve_val.csv"))[0]
    out = {}
    for s in (0, 1):
        RT.write_warm_state(run, "s%d" % s, Pw, s, val)
        T.train_one(run, "s%d" % s, ts, None, False, "log", s, 3, 2e-2, val, cfg)
        out[s] = T.load_params(run, "s%d" % s)[0]
    moved = any(not np.array_equal(np.asarray(a), b) for La, Lb in zip(out[0], Pw) for a, b in zip(La, Lb))
    differ = any(not np.array_equal(np.asarray(a), np.asarray(b)) for La, Lb in zip(out[0], out[1]) for a, b in zip(La, Lb))
    check("L6", same and float(v0["score"]) == sc0 and moved and (differ or len(ts.keys) * min(len(v) for v in ts.cases.values()) <= 1),
          "lr 0 for 3 steps leaves the 565 warm weights bit-identical %s; step-0 score %.6f == warm %.6f; lr 2e-2 moves them "
          "%s; seeds 0 / 1 (same start, other draws) end different %s" % (same, float(v0["score"]), sc0, moved, differ))


def t_optin(tmp, p_syn):
    """16 Dec opt-in flags: per-d loss weight from the pooling, parallel hashing == serial, warm start as a champion
    candidate, --lr-final"""
    fit = ([dict(d=1, case="C%d__M%d" % (i, g)) for i in range(7) for g in (512, 1024, 2048)]
           + [dict(d=2, case="T%d" % i) for i in range(10)] + [dict(d=3, case="V%d" % i) for i in range(9)])
    w, ng, nd = RT.loss_weight_per_d(fit, "equal")
    wr, _, _ = RT.loss_weight_per_d(fit, "records")
    check("N1", ng == 40 and nd == {1: 21, 2: 10, 3: 9} and all(abs(x - 1 / 3.0) < 1e-15 for x in w.values())
          and abs(wr[1] - 21 / 40.0) < 1e-15, "40 groups %s; equal -> %s; records -> %s" % (nd, w, wr))
    srcs, extra = R.load_sources(p_syn)
    a = R.manifest(srcs, extra, hash_workers=1)
    b = R.manifest(srcs, extra, hash_workers=4)
    sa = [(r["rid"], r.get("rec_sha256"), r.get("step_sha256")) for r in a]
    sb = [(r["rid"], r.get("rec_sha256"), r.get("step_sha256")) for r in b]
    roots = {x["name"]: x["root"] for x in srcs}
    one = next(os.path.join(roots[r["source"]], r["rec_file"]) for r in a if r["rec_file"])
    hp = R.hash_paths([one, one + ".absent"], 3)
    check("N2", sa == sb and len(sa) > 0 and hp[one] == R.sha256_file(one) and hp[one + ".absent"] == "MISSING",
          "manifest hashes, 4 workers == serial on %d rows; a missing file -> MISSING" % len(sa))
    run = os.path.join(tmp, "sel_run")
    os.makedirs(os.path.join(run, "eval"))
    for nm in ("W_s0", "W_s1", "W_s2"):
        os.makedirs(os.path.join(run, "train", nm))
        open(os.path.join(run, "train", nm, "params_final.pkl"), "wb").write(nm.encode())
    init = os.path.join(tmp, "warm.pkl")
    open(init, "wb").write(b"WARM")
    for nm, r in (("W_s0", 0.3), ("W_s1", 0.2), ("W_s2", 0.25), ("baseline", 0.15)):
        R.write_csv(os.path.join(run, "eval", "%s.csv" % nm), [dict(split="select", d=d, r=r) for d in (1, 2, 3)],
                    ("split", "d", "r"))
    names = ["W_s0", "W_s1", "W_s2"]
    b0, _, c0 = RT.pick_champion(run, names, dict(), init)
    p0 = open(os.path.join(run, "champion_params_final.pkl"), "rb").read()
    b1, _, c1 = RT.pick_champion(run, names, dict(baseline_candidate=True), init)
    p1 = open(os.path.join(run, "champion_params_final.pkl"), "rb").read()
    check("N3", b0 == "W_s1" and p0 == b"W_s1" and "baseline" not in c0 and b1 == "baseline" and p1 == b"WARM"
          and c1 == names + ["baseline"], "default: champion %s over %s; --baseline-candidate: champion %s over %s, "
          "params = the warm-start file" % (b0, c0, b1, c1))
    old = T.LR_DIV
    ap = argparse.Namespace(smoke=False, steps=0, seeds="", lr0=2.0e-4, lr_final=2.0e-5, baseline_candidate=True)
    c = RT.cfg_of(ap)
    lr_a, lr_e = T.lr_at(0, 20000, c["lr0"]), T.lr_at(20000, 20000, c["lr0"])
    T.LR_DIV = old
    c2 = RT.cfg_of(argparse.Namespace(smoke=False, steps=0, seeds="", lr0=2.0e-3))
    check("N4", abs(lr_a - 2.0e-4) < 1e-18 and abs(lr_e - 2.0e-5) < 1e-18 and c["baseline_candidate"] and T.LR_DIV == old
          and c2["lr_div"] == old and not c2["baseline_candidate"],
          "--lr0 2e-4 --lr-final 2e-5: lr(0) %.3e lr(end) %.3e; defaults unchanged (lr_div %s)" % (lr_a, lr_e, old))


def t_smoke(tmp, p_syn):
    if not WARM:
        check("S1", True, "skip (no R2_WARM)")
        return
    J = json.load(open(p_syn))
    if REAL:
        Jr = json.load(open(os.path.join(tmp, "sources_real.json")))
        J["sources"] += Jr["sources"]
        J["drop_cases"] += Jr["drop_cases"]
    p = os.path.join(tmp, "sources_smoke.json")
    json.dump(J, open(p, "w"), indent=1)
    run = os.path.join(tmp, "smoke_run")
    rc1 = RT.main(["manifest", "--run", run, "--sources", p])
    rc2 = RT.main(["all", "--run", run, "--sources", p, "--init", WARM, "--smoke"] + (["--stage1c-eval", EV1C] if EV1C else []))
    sel = json.load(open(os.path.join(run, "done", "select.json")))
    tp = json.load(open(os.path.join(run, "TRAIN_PARAMS.json")))
    ev = sorted(f[:-4] for f in os.listdir(os.path.join(run, "eval")))
    z = R.read_csv(os.path.join(run, "eval", "zero.csv"))
    ok = (rc1 == 0 and rc2 == 0 and os.path.exists(os.path.join(run, "tables", "TABLES.md")) and ev == ["W_s0", "baseline", "zero"]
          and all(float(r["r"]) == 1.0 for r in z) and tp["network"]["params"] == 565 and tp["warm_start"]["sha256"]
          and os.path.exists(os.path.join(run, "COVERAGE_D.md")))
    check("S1", ok, "manifest rc %s, all rc %s; eval models %s; zero r == 1 on %d records; champion %s; selection scores %s; "
          "stage-1c identity %s" % (rc1, rc2, ev, len(z), sel["champion"],
                                    {k: round(v["score"], 5) for k, v in sel["scores"].items()}, sel.get("stage1c_identity")))


def t_smoke_optin(tmp, p_syn):
    if not WARM:
        check("S2", True, "skip (no R2_WARM)")
        return
    old = T.LR_DIV
    run = os.path.join(tmp, "smoke_optin")
    rc1 = RT.main(["manifest", "--run", run, "--sources", p_syn, "--hash-workers", "3"])
    rc2 = RT.main(["all", "--run", run, "--sources", p_syn, "--init", WARM, "--smoke", "--lr0", "2.0e-4", "--lr-final",
                   "2.0e-5", "--baseline-candidate", "--declare", "test"])
    T.LR_DIV = old
    sel = json.load(open(os.path.join(run, "done", "select.json")))
    tp = json.load(open(os.path.join(run, "TRAIN_PARAMS.json")))
    ch = open(os.path.join(run, "champion_params_final.pkl"), "rb").read()
    src = WARM if sel["champion"] == "baseline" else os.path.join(run, "train", sel["champion"], "params_final.pkl")
    ok = (rc1 == 0 and rc2 == 0 and sel["candidates"] == ["W_s0", "baseline"] and tp["champion_candidates"] == sel["candidates"]
          and abs(tp["optimizer"]["lr0"] - 2.0e-4) < 1e-18 and abs(tp["optimizer"]["lr_final"] - 2.0e-5) < 1e-18
          and tp["declared"] == "test" and ch == open(src, "rb").read())
    check("S2", ok, "opt-in smoke: rc %s/%s; candidates %s; champion %s; lr0 %s lr_final %s" % (
        rc1, rc2, sel["candidates"], sel["champion"], tp["optimizer"]["lr0"], tp["optimizer"]["lr_final"]))


if __name__ == "__main__":
    tmp = sys.argv[1]
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    p_syn, rows = t_rules(tmp)
    t_fd_off(tmp)
    t_gate()
    t_probe(tmp)
    t_alias(tmp)
    srcs, _ = R.load_sources(p_syn)
    t_sampler(rows, {s["name"]: s["root"] for s in srcs})
    if REAL:
        rows_r, roots_r, ours, _ = t_real(tmp)
        t_eval_identity(rows_r, roots_r, ours)
        t_warm(tmp, rows_r, roots_r, ours)
    t_optin(tmp, p_syn)
    t_smoke(tmp, p_syn)
    t_smoke_optin(tmp, p_syn)
    bad = [n for n, ok in RES if not ok]
    print("ALL OK" if not bad else "FAILED: %s" % bad)
    sys.exit(0 if not bad else 1)
