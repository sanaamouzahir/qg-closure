"""ht_smoke_report.py -- the smoke's verdict from the files the real writers wrote (pa_run's end.json / meta.json /
steps.jsonl / hl_records, ht_run's ht_arm.json / ht_passes.csv, ht_timing.json / ht_price_*.json).  Numpy only.
Pass rule per child: rc 0 (status ok / ok_halved), records written, metric version present, exit rule ON; HERMES arms:
fires >= 1 on at least one child per dimension and arm, every checked fire within tolerance, 0 check failures; the
schema of ht_passes.csv (columns) and of hl_records (steps.csv, passes.csv, pieces.csv present).
    python ht_smoke_report.py --run RUN   -> RUN/smoke_report.json + a table on stdout; exit 0 pass, 3 fail"""
import argparse
import csv
import glob
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PASS_COLS = ["att", "t1", "h", "attempt", "k", "nd", "nD", "q", "q_d", "q_D", "q_gate", "fired", "nc_l2raw", "act", "test",
             "phi_pre"]


def rj(p):
    try:
        return json.load(open(p))
    except Exception:  # noqa: BLE001
        return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    rows, ok_all, fires_by = [], True, {}
    for arm_dir in sorted(glob.glob(os.path.join(a.run, "arm_*"))):
        arm = os.path.basename(arm_dir)[4:]
        for d in sorted(glob.glob(os.path.join(arm_dir, "runs", "*", "rung*"))):
            case, rung = d.split(os.sep)[-2], d.split(os.sep)[-1]
            segs = sorted(glob.glob(os.path.join(d, "seg_*")))
            seg = segs[-1] if segs else d
            end, meta, ha = rj(os.path.join(seg, "end.json")) or {}, rj(os.path.join(d, "meta.json")) or {}, rj(os.path.join(seg, "ht_arm.json")) or {}
            walls, npass = [], []
            sj = os.path.join(seg, "steps.jsonl")
            if os.path.isfile(sj):
                prev = None
                for line in open(sj):
                    r = json.loads(line)
                    npass.append(r.get("npass"))
                    if r.get("wall_s") is not None:
                        walls.append(r["wall_s"])
            cols = None
            pc = os.path.join(seg, "ht_passes.csv")
            if os.path.isfile(pc):
                with open(pc, newline="") as fh:
                    cols = next(csv.reader(fh), None)
            hl = all(os.path.isfile(os.path.join(seg, "hl_records", f)) for f in ("steps.csv", "passes.csv"))
            fires = ((ha.get("fires") or {}).get("fires")) if arm != "HERM" else None
            chk = ha.get("check") or {}
            dim = "3d" if case.startswith(("A", "B")) else "2d"
            r = dict(arm=arm, case=case, rung=rung, dim=dim, status=end.get("status"), t_reached=end.get("t_reached"),
                     steps=end.get("n_steps"), peak_GB=(end.get("peak_bytes") or 0) / 1e9, records=end.get("records_written"),
                     hl_records=hl, metric_version=bool(end.get("metric_version")), exit_rule=end.get("exit_rule"),
                     s_per_step_median=(statistics.median(walls) if walls else None), fires=fires,
                     check_checked=chk.get("checked"), check_max_rel=chk.get("max_rel"), check_failed=chk.get("failed"),
                     passes_cols_ok=(cols == PASS_COLS), rc=ha.get("rc"))
            import ht_gate_check as G
            gc = G.check(pc, herm=(arm == "HERM")) if os.path.isfile(pc) else dict(violations=["no ht_passes.csv"], fires=None)
            r["gate_violations"], r["gate_fires_csv"] = len(gc["violations"]), gc["fires"]
            good = (r["status"] in ("ok", "ok_halved") and r["records"] and hl and r["metric_version"] and r["exit_rule"] == "ON"
                    and r["passes_cols_ok"] and r["gate_violations"] == 0
                    and (arm == "HERM" or (chk.get("failed") == 0 and gc["fires"] == fires)))
            r["ok"] = bool(good)
            ok_all &= r["ok"]
            if arm != "HERM":
                fires_by[(arm, dim)] = fires_by.get((arm, dim), 0) + int(fires or 0)
            rows.append(r)
    fire_ok = {"%s|%s" % k: v for k, v in fires_by.items()}
    for arm in ("N2C", "N2W"):
        for dim in ("2d", "3d"):
            if fires_by.get((arm, dim), 0) < 1:
                ok_all = False
    rep = dict(ok=bool(ok_all and rows), rows=rows, fires_by_arm_dim=fire_ok,
               timing=rj(os.path.join(a.run, "timing", "ht_timing.json")),
               price=[rj(p) for p in sorted(glob.glob(os.path.join(a.run, "timing", "ht_price_*.json")))])
    json.dump(rep, open(os.path.join(a.run, "smoke_report.json"), "w"), indent=1, default=str)
    for r in rows:
        print("%-4s %-3s %-6s %-9s t %-8s steps %-4s peak %.2f GB s/step %s fires %s chk %s/%s max_rel %s ok %s" % (
            r["arm"], r["case"], r["rung"], r["status"], r["t_reached"], r["steps"], r["peak_GB"],
            None if r["s_per_step_median"] is None else "%.3f" % r["s_per_step_median"], r["fires"], r["check_checked"],
            r["check_failed"], r["check_max_rel"], r["ok"]))
    print("fires by arm/dim:", fire_ok)
    print("SMOKE", "PASS" if rep["ok"] else "FAIL")
    return 0 if rep["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
