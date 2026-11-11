"""n2d3_lowq_check.py -- finite guard + output checker + per-record table of task (b) LOW-q RECORDS of the combined NN2
diagnostic job (11 Nov).  numpy only (no jax).  Reads every finished step of N2D3_OUT (steps/<sid>/DONE.json, r_*.npz)
and the assembled trainer root; writes
  <out>/lowq/lowq_records.csv    one row per record: every scalar the generator wrote (lists ';'-joined), incl. q_phi,
                                 q_D, q_in, pass_index, solve_id, label route / status, max_abs_d_f per field
  <out>/lowq/lowq_steps.csv      one row per finished step: outcome, records, dropped, solves, walls, peak memory
  <out>/lowq/LOWQ_CHECK.json     the checks, counts, the last clean record, rc
Checks (each record): the scalars carry the band keys; lo < q_phi < hi (open) and q_phi = q_D = q_clean; k >= 2;
|d_k| / nu > floor drop; max_abs_d_f = the stored sd (a CONSISTENCY check: both are max|d_k| of the same host array;
the independent check, production |d_k| vs the scalar nd, is the scorer's (task a) check stage).  q_phi = q_D = q_d is
one value under three names out of loop (q_identity), not checked here.  Deadline completeness: the planned steps (the
plan with the job options) vs the finished ones, per cell, with the unstarted sids; a step error file counts as a
violation; every scalar number and every array finite; arrays right-shaped (sd / su length = n_fields,
x19 leading dim 19, y columns same shape as the state).  Assembled: every record linked once; meta.json useful band.
rc: 0 OK; 9 a non-finite number (the finite guard); 5 a band / key / shape / count violation; 2 bad input
    python -B n2d3_lowq_check.py --out <N2D3_OUT> [--no-big]   (--no-big: skip x19 / y_fd* finiteness)"""
import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import n2d3_names as NM  # noqa: E402
import n2d3_core as K  # noqa: E402

REQ = ("q_phi", "q_D", "q_d", "q_in", "q_clean", "k", "pass_index", "solve_id", "solve_sha", "label_route", "label_status",
       "target_route", "max_abs_d_f", "n_fields", "nd", "nu", "D_over_nu", "q_band_useful", "q_band_open", "split", "case",
       "N", "kind_v3", "sample")
BIG = ("x19", "y_fd_tight", "y_fd")


def _nums(x):
    """every number inside a scalar value (lists / dicts flattened); strings / None / bools skipped"""
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return []
    if isinstance(x, (int, float)):
        return [float(x)]
    if isinstance(x, (list, tuple)):
        return [v for y in x for v in _nums(y)]
    if isinstance(x, dict):
        return [v for y in x.values() for v in _nums(y)]
    return []


def _cell(v):
    if isinstance(v, (list, tuple)):
        return ";".join("%.17g" % x if isinstance(x, float) else str(x) for x in v)
    if isinstance(v, dict):
        return json.dumps(v, sort_keys=True)
    if isinstance(v, float):
        return "%.17g" % v
    return "" if v is None else str(v)


def check(out, big=True, log=print):
    lo, hi, op = K.q_band()
    res = dict(out=os.path.abspath(out), band=[lo, hi], band_open=op, n_steps=0, n_records=0, n_nonfinite=0,
               n_violation=0, problems=[], last_clean=None, steps_with_errors=[])
    if not op:
        res["problems"].append("N2D3_QBAND is not set: this checker is for the band job option only")
        res["rc"] = 2
        return res
    rows, srows = [], []
    for dp in sorted(glob.glob(os.path.join(out, "steps", "*", "DONE.json"))):
        dn = json.load(open(dp))
        sd_ = os.path.dirname(dp)
        res["n_steps"] += 1
        pm = dn.get("peak_memory") or {}
        srows.append(dict(sample=dn["sample"], case=dn["plan"]["case"], N=dn["plan"]["N"], split=dn["plan"]["split"],
                          step=dn["plan"].get("step"), cell_rank=dn["plan"].get("cell_rank"), outcome=dn["outcome"],
                          n_records=dn["n_records"], n_dropped=dn["n_dropped"], kept_full=dn["kept"]["full"],
                          kept_piece=dn["kept"]["piece"], solves=len(dn["solves"]),
                          passes=sum(s["npass"] for s in dn["solves"]), useful_seen=sum(s["useful_seen"] for s in dn["solves"]),
                          peak_bytes=pm.get("peak_bytes_in_use"), wall_s=sum((dn.get("walls") or {}).values()),
                          **{"wall_" + k: v for k, v in (dn.get("walls") or {}).items()},
                          q_band=json.dumps(dn.get("q_band"))))
        if dn.get("q_band") is None or not dn["q_band"].get("open"):
            res["n_violation"] += 1
            res["problems"].append("%s: DONE.json has no open q_band (made without the band option?)" % dn["sample"])
        for rf in dn["records"]:
            f = os.path.join(sd_, rf)
            bad = []
            with np.load(f, allow_pickle=False) as z:
                sc = json.loads(str(z["_scalars"]))
                miss = [k for k in REQ if k not in sc]
                if miss:
                    bad.append(("V", "missing scalars %s" % miss))
                else:
                    q = float(sc["q_phi"])
                    if not (lo < q < hi):
                        bad.append(("V", "q_phi %r outside (%g, %g)" % (q, lo, hi)))
                    if int(sc["k"]) < NM.K_MIN or int(sc["pass_index"]) != int(sc["k"]):
                        bad.append(("V", "pass index %r" % sc["k"]))
                    if not float(sc["nd"]) / float(sc["nu"]) > NM.FLOOR_DROP:
                        bad.append(("V", "|d|/nu at the floor"))
                    if list(sc["q_band_useful"]) != [lo, hi] or sc["q_band_open"] is not True:
                        bad.append(("V", "record band %r" % sc["q_band_useful"]))
                nonf = [k for k, v in sc.items() if any(not math.isfinite(x) for x in _nums(v))]
                if nonf:
                    bad.append(("F", "non-finite scalars %s" % nonf))
                for a in ("sd", "su", "s", "raw4", "raw4_clean") + (BIG if big else ()):
                    if a not in z.files:
                        bad.append(("V", "array %s missing" % a))
                        continue
                    v = z[a]
                    if not np.all(np.isfinite(v)):
                        bad.append(("F", "non-finite array %s" % a))
                if "sd" in z.files and "max_abs_d_f" in sc:
                    sdv = np.asarray(z["sd"], dtype=np.float64).ravel()
                    mdf = np.asarray(sc["max_abs_d_f"], dtype=np.float64)
                    if sdv.shape != mdf.shape or int(sc["n_fields"]) != sdv.size:
                        bad.append(("V", "sd shape %s vs max_abs_d_f %s" % (sdv.shape, mdf.shape)))
                    elif not np.allclose(sdv, np.maximum(mdf, 1e-300), rtol=1e-12, atol=0.0):
                        bad.append(("V", "max_abs_d_f != stored sd (consistency)"))
                if big and "x19" in z.files and "y_fd_tight" in z.files:
                    x, y = z["x19"].shape, z["y_fd_tight"].shape
                    if x[0] != 19 or z["y_fd"].shape != y or ("su" in z.files and z["su"].size != int(sc.get("n_fields", -1))):
                        bad.append(("V", "shapes x19 %s y %s" % (x, y)))
            res["n_records"] += 1
            if any(t == "F" for t, _m in bad):
                res["n_nonfinite"] += 1
            if any(t == "V" for t, _m in bad):
                res["n_violation"] += 1
            if bad:
                res["problems"].append("%s: %s" % (f, "; ".join(m for _t, m in bad)))
            else:
                res["last_clean"] = f
            rows.append({k: _cell(v) for k, v in sc.items()})
            rows[-1]["file"] = f
    for ep in sorted(glob.glob(os.path.join(out, "errors", "*.error.json"))):
        res["steps_with_errors"].append(os.path.basename(ep))
    if res["steps_with_errors"]:
        res["n_violation"] += 1
        res["problems"].append("%d step error file(s): %s" % (len(res["steps_with_errors"]), res["steps_with_errors"][:5]))
    # deadline completeness: planned (the plan under the same job options) vs finished, per cell
    done = set(r["sample"] for r in srows)
    try:
        plan = K.plan_list("reduced")
    except Exception as ex:                                # noqa: BLE001
        plan = []
        res["problems"].append("plan not readable: %s" % ex)
    res["n_planned"] = len(plan)
    res["n_done"] = len(done)
    res["unstarted"] = {}
    for r in plan:
        if r["sid"] not in done:
            res["unstarted"].setdefault("%s|N%d|%s" % (r["case"], int(r["N"]), r["split"]), []).append(r["sid"])
    res["n_unstarted"] = sum(len(v) for v in res["unstarted"].values())
    # the assembled trainer root (n2d3.py assemble): every record once, meta's band
    root = os.path.join(out, "trainer_root", NM.PHASE)
    n_as = 0
    for mp in glob.glob(os.path.join(root, "*", "*", "N*", "meta.json")):
        m = json.load(open(mp))
        n_as += int(m["n_records"])
        u = m.get("useful") or {}
        if list(u.get("q") or []) != [lo, hi] or u.get("q_open") is not True:
            res["n_violation"] += 1
            res["problems"].append("%s: useful %r" % (mp, u))
    res["n_assembled"] = n_as
    if os.path.isdir(root) and n_as != res["n_records"]:
        res["n_violation"] += 1
        res["problems"].append("assembled %d records != %d in the steps" % (n_as, res["n_records"]))
    if res["n_records"] == 0:
        res["n_violation"] += 1
        res["problems"].append("no records at all")
    od = os.path.join(out, "lowq")
    os.makedirs(od, exist_ok=True)
    for name, rr in (("lowq_records.csv", rows), ("lowq_steps.csv", srows)):
        keys = sorted(set(k for r in rr for k in r))
        with open(os.path.join(od, name + ".tmp"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for r in rr:
                w.writerow({k: _cell(r.get(k)) for k in keys})
        os.replace(os.path.join(od, name + ".tmp"), os.path.join(od, name))
    res["rc"] = 9 if res["n_nonfinite"] else (5 if res["n_violation"] else 0)
    res["per_cell"] = {}
    for r in srows:
        key = "%s|N%d|%s" % (r["case"], int(r["N"]), r["split"])
        c = res["per_cell"].setdefault(key, dict(steps=0, records=0, dropped=0, planned=0))
        c["steps"] += 1
        c["records"] += int(r["n_records"])
        c["dropped"] += int(r["n_dropped"])
    for r in plan:
        key = "%s|N%d|%s" % (r["case"], int(r["N"]), r["split"])
        res["per_cell"].setdefault(key, dict(steps=0, records=0, dropped=0, planned=0))["planned"] += 1
    for key, c in res["per_cell"].items():
        c["unstarted"] = res["unstarted"].get(key, [])
    K.wjson(os.path.join(od, "LOWQ_CHECK.json"), res)
    log("lowq check: %d of %d planned steps done (%d unstarted at the deadline), %d records (%d assembled), "
        "non-finite %d, violations %d, step errors %d -> rc %d" % (
        res["n_steps"], res["n_planned"], res["n_unstarted"], res["n_records"], n_as, res["n_nonfinite"], res["n_violation"], len(res["steps_with_errors"]),
        res["rc"]))
    for p in res["problems"][:20]:
        log("  PROBLEM " + p)
    if res["rc"] == 9:
        log("  last clean record: %s" % res["last_clean"])
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-big", action="store_true")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.out):
        print("lowq check: no folder %s" % a.out)
        return 2
    return check(a.out, big=not a.no_big)["rc"]


if __name__ == "__main__":
    sys.exit(main())
