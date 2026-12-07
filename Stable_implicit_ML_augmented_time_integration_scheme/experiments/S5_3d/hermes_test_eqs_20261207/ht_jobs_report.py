"""ht_jobs_report.py -- the verdict of a job's SMOKE (HT_SMOKE=1 of ht_job1 / ht_job2) from the files the real writers
wrote (pa_run end.json / meta.json / steps.jsonl / hl_records, ht_run ht_arm.json / ht_passes.csv, ht_price_*.json).
Numpy only.  Pass rule:
  every HERM / HERMES child: status ok / ok_halved, records written, metric version, exit rule ON, ht_passes.csv schema,
     hl_records (steps.csv, passes.csv), ht_gate_check 0 violations; HERMES: every checked fire within tolerance (0
     failed) and the csv's fire count == the corrector's counter
  HERMES fires >= 1 per arm over the job's children (job 1: 2-D; job 2: 3-D)
  per family HERM identity: HERM through ht_run == pa_run's child with the families bound only (RUN/plain): every
     steps.jsonl row equal but wall_s, hl_records/steps.csv equal but the run name, the rolling checkpoint bit for bit
  every reference leg: end.json rc 0, finite (pa_run.child_ref's own checks)
  the IC check of every run's meta.json <= 1e-12 (the original path's u(0))
    python ht_jobs_report.py --run RUN --job 1|2   -> RUN/smoke_report_job<J>.json + table; exit 0 pass, 3 fail"""
import argparse
import csv
import glob
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ht_gate_check as G  # noqa: E402
import ht_pool as HP  # noqa: E402
import ht_spec as HS  # noqa: E402

PASS_COLS = ["att", "t1", "h", "attempt", "k", "nd", "nD", "q", "q_d", "q_D", "q_gate", "fired", "nc_l2raw", "act", "test",
             "phi_pre"]


def rj(p):
    try:
        return json.load(open(p))
    except Exception:  # noqa: BLE001
        return None


def last_seg(d):
    segs = sorted(glob.glob(os.path.join(d, "seg_*")))
    return segs[-1] if segs else d


def steps_rows(seg):
    out = []
    p = os.path.join(seg, "steps.jsonl")
    for line in (open(p) if os.path.isfile(p) else []):
        r = json.loads(line)
        r.pop("wall_s", None)
        out.append(r)
    return out


def csv_rows(p, drop=("run",)):
    if not os.path.isfile(p):
        return None
    return [{k: v for k, v in r.items() if k not in drop} for r in csv.DictReader(open(p, newline=""))]


def identity(d_ht, d_plain):
    import numpy as np
    a, b = last_seg(d_ht), last_seg(d_plain)
    sa, sb = steps_rows(a), steps_rows(b)
    ca = csv_rows(os.path.join(a, "hl_records", "steps.csv"))
    cb = csv_rows(os.path.join(b, "hl_records", "steps.csv"))
    try:
        ck = bool(np.array_equal(np.load(os.path.join(d_ht, "ckpt.npy")), np.load(os.path.join(d_plain, "ckpt.npy"))))
    except Exception:  # noqa: BLE001
        ck = False
    return dict(steps_equal=bool(sa and sa == sb), n_steps=len(sa), n_steps_plain=len(sb),
                hl_steps_csv_equal=bool(ca is not None and ca == cb), ckpt_equal=ck,
                ok=bool(sa and sa == sb and ca is not None and ca == cb and ck))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--job", type=int, required=True)
    a = ap.parse_args(argv)
    rows, ok_all, fires_by, ident, refs = [], True, {}, {}, []
    for g, arm, task, tend in HP.smoke_tasks(a.job):
        d = HP.tdir(a.run, arm, task)
        k, cid, x = task.split(":")
        if arm == "PLAIN":
            continue
        if arm == "REF":
            e = rj(os.path.join(d, "end.json")) or {}
            meta = rj(os.path.join(d, "meta.json")) or {}
            ic = meta.get("ic_check") or {}
            r = dict(task=task, rc=e.get("rc"), t=e.get("t"), k=e.get("k"), peak_GB=(e.get("peak_bytes") or 0) / 1e9,
                     dt=meta.get("dt"), ic_max=max([float(v) for v in ic.values()] or [1.0]),
                     fail=rj(os.path.join(d, "fail.json")))
            r["ok"] = bool(r["rc"] == 0 and r["ic_max"] <= 1e-12 and not r["fail"])
            ok_all &= r["ok"]
            refs.append(r)
            continue
        seg = last_seg(d)
        end, meta, ha = rj(os.path.join(seg, "end.json")) or {}, rj(os.path.join(d, "meta.json")) or {}, \
            rj(os.path.join(seg, "ht_arm.json")) or {}
        walls = [r.get("wall_s") for r in (json.loads(l) for l in open(os.path.join(seg, "steps.jsonl")))
                 if r.get("wall_s") is not None] if os.path.isfile(os.path.join(seg, "steps.jsonl")) else []
        pc = os.path.join(seg, "ht_passes.csv")
        cols = next(csv.reader(open(pc, newline="")), None) if os.path.isfile(pc) else None
        hl = all(os.path.isfile(os.path.join(seg, "hl_records", f)) for f in ("steps.csv", "passes.csv"))
        fires = ((ha.get("fires") or {}).get("fires")) if arm != "HERM" else None
        chk = ha.get("check") or {}
        dim = "3d" if HS.case(cid)["dim"] == 3 else "2d"
        ic = meta.get("ic_check") or {}
        r = dict(arm=arm, case=cid, rung=x, dim=dim, dt=meta.get("dt"), status=end.get("status"),
                 t_reached=end.get("t_reached"), steps=end.get("n_steps"), peak_GB=(end.get("peak_bytes") or 0) / 1e9,
                 records=end.get("records_written"), hl_records=hl, metric_version=bool(end.get("metric_version")),
                 exit_rule=end.get("exit_rule"), s_per_step_median=(statistics.median(walls[1:]) if len(walls) > 1 else None),
                 fires=fires, check_checked=chk.get("checked"), check_max_rel=chk.get("max_rel"),
                 check_failed=chk.get("failed"), passes_cols_ok=(cols == PASS_COLS), rc=ha.get("rc"),
                 ic_max=max([float(v) for v in ic.values()] or [1.0]), family=ha.get("family"))
        gc = G.check(pc, herm=(arm == "HERM")) if os.path.isfile(pc) else dict(violations=["no ht_passes.csv"], fires=None)
        r["gate_violations"], r["gate_fires_csv"] = len(gc["violations"]), gc["fires"]
        good = (r["status"] in ("ok", "ok_halved") and r["records"] and hl and r["metric_version"] and r["exit_rule"] == "ON"
                and r["passes_cols_ok"] and r["gate_violations"] == 0 and r["ic_max"] <= 1e-12
                and (arm == "HERM" or (chk.get("failed") == 0 and gc["fires"] == fires)))
        r["ok"] = bool(good)
        ok_all &= r["ok"]
        if arm != "HERM":
            fires_by[(arm, dim)] = fires_by.get((arm, dim), 0) + int(fires or 0)
        else:
            idr = identity(d, HP.tdir(a.run, "PLAIN", task))
            ident[task] = idr
            ok_all &= idr["ok"]
        rows.append(r)
    dims = {"3d" if HS.case(t[2].split(":")[1])["dim"] == 3 else "2d" for t in HP.smoke_tasks(a.job)}
    for arm in ("N2C", "N2W"):
        for dim in dims:
            if fires_by.get((arm, dim), 0) < 1:
                ok_all = False
    rep = dict(ok=bool(ok_all and rows), job=a.job, rows=rows, references=refs, herm_identity=ident,
               fires_by_arm_dim={"%s|%s" % k: v for k, v in fires_by.items()},
               price=[rj(p) for p in sorted(glob.glob(os.path.join(a.run, "timing", "ht_price_*.json")))])
    json.dump(rep, open(os.path.join(a.run, "smoke_report_job%d.json" % a.job), "w"), indent=1, default=str)
    for r in rows:
        print("%-4s %-7s r%-3s dt %-10.4g %-9s t %-7.4g steps %-4s peak %.2f GB s/step %s fires %s chk %s/%s max_rel %s "
              "gate_viol %s ic %.1e ok %s" % (r["arm"], r["case"], r["rung"], r["dt"] or 0, r["status"], r["t_reached"] or 0,
                                            r["steps"], r["peak_GB"], None if r["s_per_step_median"] is None else
                                            "%.3f" % r["s_per_step_median"], r["fires"], r["check_checked"],
                                            r["check_failed"], r["check_max_rel"], r["gate_violations"], r["ic_max"], r["ok"]))
    for r in refs:
        print("REF %-16s rc %s t %s steps %s dt %s peak %.2f GB ic %.1e ok %s" % (r["task"], r["rc"], r["t"], r["k"], r["dt"],
                                                                                 r["peak_GB"], r["ic_max"], r["ok"]))
    for t, v in ident.items():
        print("HERM identity %-18s %s" % (t, v))
    for p in rep["price"]:
        if p:
            print("price %s: f %.3e s; %s" % (p.get("case"), p.get("t_f_median_s") or 0, {k: round(v["price_f_per_fire"], 4)
                                                                                     for k, v in (p.get("arms") or {}).items()}))
    print("fires by arm/dim:", rep["fires_by_arm_dim"])
    print("SMOKE job %d" % a.job, "PASS" if rep["ok"] else "FAIL")
    return 0 if rep["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
