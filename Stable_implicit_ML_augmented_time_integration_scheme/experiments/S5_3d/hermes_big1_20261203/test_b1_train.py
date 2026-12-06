"""test_b1_train.py -- the training / evaluation path end to end, tiny (b1_train --smoke), on the REAL 3-D records of
test_b1_rec.py (arm A + D1, one each) plus d = 1 and d = 2 records: the 1-D / 2-D writers' real records when B1_REC1D /
B1_REC2D are given, else stand-ins written in the raw format here (mechanics only: flagged in the output).
    B1_INPUTS=<folder> [B1_REC1D=<1-D data>] [B1_REC2D=<2-D data>] python -B test_b1_train.py <tmp run folder>
Checks: manifest -> load -> sweep -> 3 arms x 1 seed + per-d alone -> eval csvs; losses finite, logged per d; LS / LE start
exactly at R-1 (selection score at step 0 equal to R-1's); the eval csv rows of R-1 / A-L1 at d = 3 equal test_b1_rec's r."""
import json
import os
import shutil
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import b1_rec as B  # noqa: E402
import b1_train as T  # noqa: E402

IN = os.environ.get("B1_INPUTS", "")
PLAN = os.environ.get("B1_TEST_PLAN", "1")
RES = []


def check(name, ok, msg):
    RES.append((name, bool(ok)))
    print("%s %s %s" % ("ok  " if ok else "FAIL", name, msg))


def standin(root, d, cases):
    """raw-format stand-in records (mechanics only): d = 1 (1, 256), d = 2 slab (5, 32, 32, 5)"""
    rng = np.random.default_rng(d)
    os.makedirs(os.path.join(root, "steps"), exist_ok=True)
    os.makedirs(os.path.join(root, "recs"), exist_ok=True)
    rows = []
    for ci, (case, role) in enumerate(cases):
        for n, k in ((6, 2), (7, 3), (10, 2)):
            shp = (1, 256) if d == 1 else (5, 32, 32, 1)
            def fld():
                a = rng.normal(size=shp)
                if d == 2:
                    a[3] = 0.0
                    a = np.repeat(a, 5, axis=3)
                return a
            u, dk, dp, us = fld(), 1e-6 * fld(), 2e-6 * fld(), fld()
            us = u + dk + 1e-7 * (us - u)
            sf = "steps/%s_N0100_s%05d.npz" % (case, n)
            rf = "recs/%s_N0100_s%05d_k%02d.npz" % (case, n, k)
            np.savez(os.path.join(root, sf), S_u=u, ustar=us, w=np.ones(shp[0]), h=np.float64(0.1),
                     dt=np.float64(0.1), nu=np.float64(1.0 + np.linalg.norm(u)), e_ref=np.float64(np.nan))
            arr = dict(u=u, d_dep=dk, d_tight=dk, d_prev=dp, D_prev=dp)
            np.savez(os.path.join(root, rf), **arr)
            rows.append(dict(rid="%s|100|%d|%d|netoff|0" % (case, n, k), case=case, rung=100, n=n, k=k,
                             twin_class="M", q_phi=0.5 + 0.1 * k, step_file=sf, rec_file=rf,
                             sha256=B.sha_arrays(**arr), ustar_residual_over_nu=1e-12, level="full"))
    B.write_csv(os.path.join(root, "record_index.csv"), rows)
    json.dump({c: r for c, r in cases}, open(os.path.join(root, "roles.json"), "w"))
    return root


if __name__ == "__main__":
    run = sys.argv[1]
    if os.path.exists(run):
        shutil.rmtree(run)
    os.makedirs(run)
    r1d = os.environ.get("B1_REC1D") or standin(os.path.join(run, "si1"), 1, [("F1si_512", "train"), ("F1siV_512", "select")])
    r2d = os.environ.get("B1_REC2D") or standin(os.path.join(run, "si2"), 2, [("TGV2si_32", "train"), ("TGV2siV_32", "select")])
    real12 = bool(os.environ.get("B1_REC1D")), bool(os.environ.get("B1_REC2D"))
    rc = T.main(["manifest", "--run", run, "--idx3", "armA=" + os.path.join(IN, "armA_record_index.csv"),
                 "--idx3", "d1=" + os.path.join(IN, "d1_record_index.csv"),
                 "--idx", "d=1:%s:%s" % (os.path.join(r1d, "record_index.csv"), os.environ.get("B1_ROLES1") or os.path.join(r1d, "roles.json")),
                 "--idx", "d=2:%s:%s" % (os.path.join(r2d, "record_index.csv"), os.environ.get("B1_ROLES2") or os.path.join(r2d, "roles.json"))])
    roots = {"armA": os.path.join(IN, "armA"), "d1": os.path.join(IN, "d1"), "own1": r1d, "own2": r2d}
    man = B.read_csv(os.path.join(run, "b1_manifest.csv"))
    B.write_csv(os.path.join(run, "b1_manifest_full.csv"), man, B.MAN_COLS)
    keep = [m for m in man if os.path.exists(os.path.join(roots[m["source"]], m["rec_file"]))]
    for m in keep:                                       # smoke only: the fetched arm A record (a V step) acts as fit
        if m["case"] == "TGVk0p2_64":
            m["split"] = "fit"
    B.write_csv(os.path.join(run, "b1_manifest.csv"), keep, B.MAN_COLS)
    rc = T.main(["all", "--run", run, "--smoke", "--root", "armA=" + roots["armA"], "--root", "d1=" + roots["d1"],
                 "--root", "own1=" + r1d, "--root", "own2=" + r2d, "--r1", os.path.join(IN, "R-1_nn.npz"),
                 "--al1", os.path.join(IN, "A-L1.npz"), "--plan", PLAN])
    ld = T.rjson(os.path.join(run, "done", "load.json"))
    tr = T.rjson(os.path.join(run, "done", "train.json"))
    ev = T.rjson(os.path.join(run, "done", "eval.json"))
    check("S1", rc == 0 and ld and tr and ev, "phases rc %s; load %s; trainings %s; eval %s (d = 1 / 2 records: %s)" % (
        rc, ld and ld["per_d"], tr and tr["names"], ev and (ev["n"], ev["models"]),
        "REAL writers" if all(real12) else "STAND-INS (mechanics only)"))
    curves = {nm: B.read_csv(os.path.join(run, "train", nm, "curve_train.csv")) for nm in tr["names"]}
    fin = all(np.isfinite(float(r["loss"])) for c in curves.values() for r in c)
    if PLAN == "1c":
        lc = T.rjson(os.path.join(run, "done", "lrcheck_1c.json"))
        want = ["LPC_s0", "LPW_s0"]
        v0 = {nm: B.read_csv(os.path.join(run, "train", nm, "curve_val.csv"))[0] for nm in want}
        dn = {nm: T.rjson(os.path.join(run, "train", nm, "DONE.json")) for nm in want}
        evn = sorted(os.path.basename(p_)[:-4] for p_ in os.listdir(os.path.join(run, "eval")))
        perd = all(all(r.get("loss_d%d" % d) not in (None, "") for d in (1, 2, 3)) for r in curves["LPC_s0"])
        check("S2", fin and perd and tr["names"] == want and all(float(v0[n]["score"]) == 1.0 for n in want)
              and dn["LPC_s0"]["params"] == 545 and dn["LPW_s0"]["params"] == 565 and dn["LPC_s0"]["arch"] == "n2c"
              and dn["LPW_s0"]["arch"] == "n2w12" and set(lc["scores"]) == {"0.01", "0.02", "0.04"} and lc["used"] == 0.02
              and all(n in evn for n in want),
              "plan 1c: trainings %s (params %s / %s, arch %s / %s); LR check %s; step-0 score 1.0 for both" % (
                  tr["names"], dn["LPC_s0"]["params"], dn["LPW_s0"]["params"], dn["LPC_s0"]["arch"],
                  dn["LPW_s0"]["arch"], lc["scores"]))
    elif PLAN == "1b":
        sw = T.rjson(os.path.join(run, "done", "sweep_1b.json"))
        want = ["LPlog_s0", "LPE_s0"] + ["%s_alone_d%d_s0" % (a_, d) for a_ in ("LPlog", "LPE") for d in (1, 2, 3)]
        perd = all(all(r.get("loss_d%d" % d) not in (None, "") for d in (1, 2, 3)) for r in curves["LPlog_s0"])
        v0 = {nm: B.read_csv(os.path.join(run, "train", nm, "curve_val.csv"))[0] for nm in ("LPlog_s0", "LPE_s0")}
        evn = sorted(os.path.basename(p_)[:-4] for p_ in os.listdir(os.path.join(run, "eval")))
        check("S2", fin and perd and tr["names"] == want and float(v0["LPlog_s0"]["score"]) == 1.0
              and float(v0["LPE_s0"]["score"]) == 1.0 and set(sw["chosen_lr0"]) == {"LPlog", "LPE"}
              and all(n in evn for n in want),
              "plan 1b: trainings %s; sweep per loss %s chosen %s top-edge %s; step-0 score 1.0 for both (N2 = 0, no base)" % (
                  tr["names"], sw["scores"], sw["chosen_lr0"], sw["at_top_edge"]))
    else:
        perd = all(all(r.get("loss_d%d" % d) not in (None, "") for d in (1, 2, 3)) for r in curves["LS_s0"])
        v0 = {nm: B.read_csv(os.path.join(run, "train", nm, "curve_val.csv"))[0] for nm in ("LS_s0", "LE_s0", "LP_s0")}
        check("S2", fin and perd and v0["LS_s0"]["score"] == v0["LE_s0"]["score"],
              "losses finite in every curve; LS logged per d (1, 2, 3); step-0 selection score LS %s == LE %s (both = R-1 at "
              "d = 3 + 0), LP %s" % (v0["LS_s0"]["score"], v0["LE_s0"]["score"], v0["LP_s0"]["score"]))
    ref = {"A-L1": 0.2006487620, "R-1": 0.2029541417}
    rows = {nm: [r for r in B.read_csv(os.path.join(run, "eval", "%s.csv" % nm)) if r["case"] == "TGVk0p4_64"]
            for nm in ref}
    dev = max(abs(float(rows[nm][0]["r"]) - v) / v for nm, v in ref.items()) if all(rows.values()) else 1.0
    check("S3", dev <= 1e-8, "eval csv r of R-1 / A-L1 on the real D1 record == NN-OOL's (max rel dev %.1e)" % dev)
    # S4: the raw-file gate (job 31519141: arm A's index lists TGVk0p252_64 records whose files are not in data_r0)
    full = B.read_csv(os.path.join(run, "b1_manifest_full.csv"))
    extra = [m for m in full if m["case"] == "TGVk0p252_64"][:3]
    os.makedirs(os.path.join(run, "g"), exist_ok=True)
    os.makedirs(os.path.join(run, "g", "done"), exist_ok=True)
    rc1 = T.files_gate(os.path.join(run, "g"), keep + extra, roots, "")
    g1 = T.rjson(os.path.join(run, "g", "done", "files_gate.json"))
    rc2 = T.files_gate(os.path.join(run, "g"), keep + extra, roots, "TGVk0p252_64")
    check("S4", rc1 == 5 and g1["missing_not_dropped"] == {"d3|TGVk0p252_64|select": 3} and rc2 == 0,
          "files gate: 3 TGVk0p252_64 rows without files -> rc %s %s; with --drop-cases TGVk0p252_64 -> rc %s" % (
              rc1, g1["missing_not_dropped"], rc2))
    bad = [n for n, ok in RES if not ok]
    print("ALL OK" if not bad else "FAILED: %s" % bad)
    sys.exit(0 if not bad else 1)
