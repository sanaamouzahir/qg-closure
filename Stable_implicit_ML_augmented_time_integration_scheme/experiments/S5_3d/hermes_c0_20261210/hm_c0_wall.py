"""hm_c0_wall.py -- HERMES C0 totals with the requeue wall fix (Sanaa 16 Dec, docs/HERM_WALL_AUDIT_20261216.md).
Additive helper beside hm_c0_run.py (not changed): hermes_totals_v2(d, price) = hm_c0_run.hermes_totals(d, price) with
the wall routed through pa_wall.run_wall.
  Why: hm_c0_run.hermes_totals sums seg_*/end.json wall_s only, so a segment killed without the TERM path (no end.json;
  e.g. hermesB_rung2 seg_02) drops out of the wall.  run_wall falls back on that segment's per-step walls.
  wall_h                         run_wall wall_s_all_segments / 3600 (every segment, redone steps included)
  wall_h_end_json_segments_only  the old hermes_totals value (kept beside it, labelled)
  wall_h_steps_dedup             per-step walls with the redone rows dropped (= the delivered 'sum of step walls')
  steps_all_segments / steps_redone / steps_unique, wall_check_ok / _failures / _notes, wall_by_gpu
CLI (laptop, read-only on copies):
  python hm_c0_wall.py TASK_DIR [TASK_DIR ...] [--sacct FILE] [--delivered HERM_vs_HERMES_C0_4rung.md]
  prints old / run_wall / dedup per task and, with --delivered, the delivered HERMES wall column of that table
  (rows matched by CFL); rc 3 if a wall check fails."""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PA = os.path.join(os.path.dirname(HERE), "paper_anchored_herm_20261206")
for p in (HERE, PA):
    if p not in sys.path:
        sys.path.insert(0, p)
import pa_wall                                                          # noqa: E402

CFL_OF_RUNG = {0: "0.5", 1: "0.35", 2: "0.25", 3: "0.18"}              # hm_c0_run module doc (the campaign's rungs)


def hermes_totals_v2(d, price, sacct=None):
    import hm_c0_run as R
    tot = R.hermes_totals(d, price)
    w = pa_wall.run_wall(d, sacct=sacct, strict=False)
    tot["wall_h_end_json_segments_only"] = tot.pop("wall_h")
    ws = w["wall_s_all_segments"]
    tot["wall_h"] = ws / 3600.0 if ws is not None else None
    dd = w.get("steps_wall_sum_dedup_s")
    tot["wall_h_steps_dedup"] = dd / 3600.0 if dd is not None else None
    tot.update(wall_complete=w.get("wall_complete"), wall_segments_from_steps=w.get("segments_wall_from_steps"),
               steps_all_segments=w.get("n_steps_all_segments"), steps_redone=w.get("n_steps_redone"),
               steps_unique=w.get("n_steps_unique"), wall_by_gpu=w.get("wall_by_gpu"),
               wall_check_ok=w["check"]["ok"], wall_check_failures=w["check"]["failures"],
               wall_check_notes=w["check"]["notes"])
    return tot


def delivered_walls(md):
    """{cfl: wall_h} of the HERMES rows of a delivered HERM_vs_HERMES_C0 table (column 'wall, sum of step walls')"""
    out = {}
    head = None
    for ln in open(md, encoding="utf-8"):
        if not ln.startswith("|"):
            continue
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if head is None and "arm" in c:
            head = c
            continue
        if head is None or len(c) != len(head) or c[0].startswith("---"):
            continue
        row = dict(zip(head, c))
        if row.get("arm") != "HERMES":
            continue
        wc = [k for k in head if k.startswith("wall")][0]
        m = re.match(r"([0-9.]+)\s*h", row[wc])
        if m:
            out[row["CFL"]] = float(m.group(1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", nargs="+")
    ap.add_argument("--sacct")
    ap.add_argument("--delivered")
    ap.add_argument("--price", type=float, default=None)
    a = ap.parse_args()
    sacct = pa_wall.read_sacct(a.sacct) if a.sacct else None
    dl = delivered_walls(a.delivered) if a.delivered else {}
    rc = 0
    for t in a.task:
        tot = hermes_totals_v2(t, a.price, sacct=sacct)
        m = re.search(r"rung(\d+)$", os.path.basename(os.path.normpath(t)))
        cfl = CFL_OF_RUNG.get(int(m.group(1))) if m else None
        print(json.dumps(dict(task=os.path.basename(os.path.normpath(t)), cfl=cfl,
                              wall_h_end_json_segments_only=tot["wall_h_end_json_segments_only"],
                              wall_h_run_wall=tot["wall_h"], wall_h_steps_dedup=tot["wall_h_steps_dedup"],
                              wall_h_delivered=dl.get(cfl), steps_unique=tot["steps_unique"],
                              steps_redone=tot["steps_redone"], segments_wall_from_steps=tot["wall_segments_from_steps"],
                              wall_check_ok=tot["wall_check_ok"], failures=tot["wall_check_failures"],
                              notes=tot["wall_check_notes"])))
        if tot["wall_check_ok"] is False:
            rc = 3
    return rc


if __name__ == "__main__":
    sys.exit(main())
