"""test_pa_wall.py -- pa_wall.run_wall on REAL records only (L011: no hand-made fixtures).
Data (read-only copies from ORCD, 16 Dec; qg-closure/diagnostics/herm_wall_audit_20261216/):
  real_trees/paper_anchored_herm/campaign_2d_2/runs/C0/rung3   2-D C0 CFL 0.18, 6 segments (H100 x3, L40S x3)
  real_trees/paper_anchored_herm/campaign_3d_2/runs/A3/rung0   single segment
  real_trees/paper_anchored_herm/campaign_2d_6/runs/C4/ref_h2  reference leg (series.jsonl only)
  real_trees/hermes_c0/run_2/runs/C0/hermesB_rung2             HERMES, seg_02 has no end.json
  real_trees/hermes_c0/report_20261213/extra.txt               the delivered HERMES wall (job 32980266)
  raw_paper_anchored_herm.json, raw_other.json                 the audit's raw records (collect_remote.py)
  sacct_segments.txt                                            Slurm accounting of every attempt
Tests:
  A  C0 rung 3: 6 segments, 41.4 h (149,047 s), check ok, x25.26 over the run end.json, GPUs H100 x3 + L40S x3,
     unique full steps + 3 x starts = planned steps (57,822 + 18 = 57,840)
  B  the same run from the raw JSON records: 41.4 h; every raw run whose segments all have end.json = audit CSV sum
  C  single segment: ratio all / last = 1.0 exactly (real tree + every finished single-segment raw run)
  D  truncated segment list flagged: middle segment dropped (records), last segment dropped (tree copy -> raises),
     first segment dropped (tree copy -> raises); a truncated steps.jsonl (rows halved) fails C1
  E  HERMES rung 2: seg_02 wall from its steps.jsonl, total 54,958 s; dedup per-step sum = delivered extra.py 53,830 s;
     unique steps = 41,668 (delivered)
  F  reference leg: lower bound = the audit's series sum, labelled lower bound
    <py> -B test_pa_wall.py [--data DIR]       rc 0 = all ok; a missing data file is a FAIL, never a skip"""
import argparse
import copy
import csv
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pa_wall as W                                                     # noqa: E402

DATA = r"C:\Users\mouza\Downloads\qg-closure\diagnostics\herm_wall_audit_20261216"
RES = {}


def check(name, passed, **info):
    RES[name] = dict(passed=bool(passed), **info)
    print("  %-4s %s  %s" % (name, "ok  " if passed else "FAIL", info), flush=True)


def raw_records(raw_seg):
    """an audit raw segment -> a pa_wall record (rows unknown: steps from end.json, walls from end.json)"""
    return dict(seg=raw_seg["seg"], start=raw_seg["start"] or {}, end=raw_seg["end"], rows=None, bad_lines=0,
                steps_mtime=None, start_mtime=raw_seg.get("mtime_start"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    a = ap.parse_args()
    T = os.path.join(a.data, "real_trees")
    sacct_p = os.path.join(a.data, "sacct_segments.txt")
    need = [os.path.join(T, "paper_anchored_herm", "campaign_2d_2", "runs", "C0", "rung3"),
            os.path.join(T, "paper_anchored_herm", "campaign_3d_2", "runs", "A3", "rung0"),
            os.path.join(T, "paper_anchored_herm", "campaign_2d_6", "runs", "C4", "ref_h2"),
            os.path.join(T, "hermes_c0", "run_2", "runs", "C0", "hermesB_rung2"),
            os.path.join(T, "hermes_c0", "report_20261213", "extra.txt"),
            os.path.join(a.data, "raw_paper_anchored_herm.json"), os.path.join(a.data, "raw_other.json"),
            os.path.join(a.data, "herm_wall_audit_runs.csv"), sacct_p]
    miss = [p for p in need if not os.path.exists(p)]
    check("data", len(miss) == 0, missing=miss)
    if len(miss) > 0:
        return 1
    c0, a3, ref, hm2 = need[:4]
    sacct = W.read_sacct(sacct_p)

    # ---- A
    r = W.run_wall(c0, sacct=sacct)
    meta = W.rjson(os.path.join(c0, "meta.json"))
    gp = {g: v["segments"] for g, v in r["wall_by_gpu"].items()}
    check("A1", r["n_segments"] == 6 and abs(r["wall_s_all_segments"] / 3600.0 - 41.40) < 0.01,
          segments=r["n_segments"], wall_h=round(r["wall_s_all_segments"] / 3600.0, 4))
    check("A2", r["check"]["ok"] is True and 0.95 <= r["check"]["steps_over_seg_ratio"] <= 1.01,
          ok=r["check"]["ok"], steps_over_seg=r["check"]["steps_over_seg_ratio"], failures=r["check"]["failures"])
    check("A3", abs(r["ratio_all_over_last"] - 25.26) < 0.01, ratio_all_over_last=r["ratio_all_over_last"],
          last_segment_h=r["wall_s_last_segment"] / 3600.0)
    check("A4", gp == {"NVIDIA H100 80GB HBM3": 3, "NVIDIA L40S": 3}, gpus=gp)
    check("A5", r["n_steps_unique"] + 3 * r["n_segments"] == int(meta["n_steps"]),
          unique=r["n_steps_unique"], redone=r["n_steps_redone"], all=r["n_steps_all_segments"], planned=meta["n_steps"])
    check("A6", all("sacct_elapsed_s" in s or "span_check_s" in s for s in r["segments"]),
          compared=[(s["seg"], round(s["wall_s"]), s.get("sacct_elapsed_s", s.get("span_check_s"))) for s in r["segments"]])

    # ---- B raw JSON
    raw = []
    for f in ("raw_paper_anchored_herm.json", "raw_other.json"):
        raw += json.load(open(os.path.join(a.data, f)))["runs"]
    rc3 = [x for x in raw if x["dir"] == "paper_anchored_herm/campaign_2d_2/runs/C0/rung3"][0]
    rb = W.wall_from_records([raw_records(s) for s in rc3["segs"]], run_end=rc3["top_end"], sacct=sacct)
    check("B1", abs(rb["wall_s_all_segments"] - r["wall_s_all_segments"]) < 1e-6 and rb["check"]["ok"] is not False,
          raw_h=rb["wall_s_all_segments"] / 3600.0, tree_h=r["wall_s_all_segments"] / 3600.0, ok=rb["check"]["ok"],
          notes=rb["check"]["notes"])
    audit = {(row["campaign"], row["task"]): row for row in csv.DictReader(open(os.path.join(a.data, "herm_wall_audit_runs.csv")))}
    bad, n_cmp = [], 0
    for x in raw:
        if len(x["segs"]) == 0 or any(s["end"] is None for s in x["segs"]):
            continue
        rr = W.wall_from_records([raw_records(s) for s in x["segs"]], run_end=x["top_end"])
        key = (x["dir"].split("/runs/")[0], x["dir"].split("/runs/")[-1])
        if key not in audit:
            continue
        n_cmp += 1
        if abs(rr["wall_s_all_segments"] - float(audit[key]["sum_seg_wall_s"])) > 1e-6:
            bad.append(key)
    check("B2", n_cmp > 100 and len(bad) == 0, runs_compared=n_cmp, mismatched=bad)

    # ---- C single segment
    r1 = W.run_wall(a3, sacct=sacct)
    check("C1", r1["n_segments"] == 1 and r1["ratio_all_over_last"] == 1.0 and r1["check"]["ok"] is True,
          ratio=r1["ratio_all_over_last"], ok=r1["check"]["ok"])
    ones, not_one = 0, []
    for x in raw:
        if (len(x["segs"]) == 1 and x["top_end"] is not None and W.fnum(x["top_end"].get("wall_s")) is not None
                and x["segs"][0]["end"] is not None):                 # finished runs (cut / moved / dropped: no wall)
            rr = W.wall_from_records([raw_records(x["segs"][0])], run_end=x["top_end"])
            ones += 1
            if rr["ratio_all_over_last"] != 1.0:
                not_one.append((x["dir"], rr["ratio_all_over_last"]))
    check("C2", ones > 0 and len(not_one) == 0, single_segment_runs=ones, not_exactly_one=not_one)

    # ---- D truncation
    recs = [W.read_segment(os.path.join(c0, "seg_%02d" % i)) for i in range(6)]
    run_end = W.rjson(os.path.join(c0, "end.json"))
    rd = W.wall_from_records(recs[:2] + recs[3:], run_end=run_end)
    check("D1", rd["check"]["ok"] is False and any(f.startswith("C3") for f in rd["check"]["failures"]),
          failures=rd["check"]["failures"])
    tmp = tempfile.mkdtemp(prefix="pa_wall_test_")
    try:
        for drop, nm in (("seg_05", "D2"), ("seg_00", "D3")):
            dst = os.path.join(tmp, nm, "rung3")
            shutil.copytree(c0, dst, ignore=lambda d, fs, drop=drop: [f for f in fs if f == drop])
            try:
                W.run_wall(dst)
                check(nm, False, why="no WallCheckError with %s dropped" % drop)
            except W.WallCheckError as ex:
                check(nm, "C3" in str(ex), dropped=drop, error=str(ex)[:300])
            rn = W.run_wall(dst, strict=False)
            if rn["check"]["ok"] is not False:
                check(nm + "b", False, why="strict=False must still report ok False")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    recs_t = copy.deepcopy(recs)
    recs_t[1]["rows"] = recs_t[1]["rows"][: len(recs_t[1]["rows"]) // 2]
    rt = W.wall_from_records(recs_t, run_end=run_end)
    check("D4", rt["check"]["ok"] is False and any(f.startswith("C1") or f.startswith("C3") for f in rt["check"]["failures"]),
          failures=rt["check"]["failures"])

    # ---- E HERMES rung 2
    rh = W.run_wall(hm2, sacct=sacct)
    extra = {}
    for ln in open(need[4]):
        p, js = ln.split(" ", 1)
        extra[os.path.basename(p.strip())] = json.loads(js)
    e2 = extra["hermesB_rung2"]
    check("E1", rh["segments_wall_from_steps"] == ["seg_02"] and abs(rh["wall_s_all_segments"] - 54958.47) < 0.1
          and rh["check"]["ok"] is True, wall_s=rh["wall_s_all_segments"], from_steps=rh["segments_wall_from_steps"],
          ok=rh["check"]["ok"])
    check("E2", abs(rh["steps_wall_sum_dedup_s"] - e2["wall_s"]) < 1e-6 * e2["wall_s"]
          and abs(rh["steps_wall_sum_all_s"] - e2["wall_s_asl"]) < 1e-6 * e2["wall_s_asl"]
          and rh["n_steps_unique"] == e2["steps"] == 41668,
          dedup=rh["steps_wall_sum_dedup_s"], extra_wall_s=e2["wall_s"], all_rows=rh["steps_wall_sum_all_s"],
          extra_asl=e2["wall_s_asl"], unique=rh["n_steps_unique"], extra_steps=e2["steps"])

    # ---- F reference leg
    rf = W.run_wall(ref)
    raw_ref = [x for x in raw if x["dir"] == "paper_anchored_herm/campaign_2d_6/runs/C4/ref_h2"][0]
    check("F1", rf["kind"] == "reference_leg" and abs(rf["wall_s_lower_bound"] - raw_ref["series_wall_sum"]) < 1e-6
          and "lower bound" in rf["wall_s_lower_bound_label"] and rf["wall_s_all_segments"] is None,
          lower_bound_h=rf["wall_s_lower_bound"] / 3600.0, last_process_h=rf["wall_segment_s_last_process"] / 3600.0,
          label=rf["wall_s_lower_bound_label"])

    n_bad = sum(1 for v in RES.values() if not v["passed"])
    print("== %d checks, %d FAIL" % (len(RES), n_bad))
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
