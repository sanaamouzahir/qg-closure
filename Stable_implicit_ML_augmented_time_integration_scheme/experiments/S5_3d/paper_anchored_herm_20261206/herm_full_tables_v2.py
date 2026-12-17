"""herm_full_tables_v2.py -- herm_full_tables.py (14 Dec, ORCD herm_full_tables_20261214b, sha256 36600bcd..., kept
byte-identical beside this file) with the requeue wall fix (Sanaa 16 Dec, docs/HERM_WALL_AUDIT_20261216.md).
The v1 code is imported and not changed; v2 wraps its per-task builder for the paper-anchored layout:
  renamed (v2 output only)  end.wall_s  -> wall_s_last_segment   (the run end.json = a copy of the LAST segment's end)
                            end.n_steps -> n_steps_last_segment  (same: that segment's on_step calls only)
  new, via pa_wall.run_wall wall_s_all_segments, n_steps_all_segments, s_per_step_all_segments,
                            n_steps_redone_all_segments, n_steps_unique_all_segments, wall_complete,
                            wall_segments_from_steps, wall_by_gpu, wall_s_lower_bound_ref (+ _label; reference legs),
                            wall_check_ok, wall_check_failures, wall_check_notes
  every md gets one note line under its title naming the two wall definitions.
The hermLOCKED layout (hl:) is unchanged: its runs are atomic (no seg_*), the new columns stay empty there.
A failed wall check is written into the table AND makes the exit code 3 (flagged, never silent).
Usage: python herm_full_tables_v2.py OUT_DIR ROOT_SPEC [ROOT_SPEC ...] [--sacct FILE]   (ROOT_SPEC as v1)"""
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import herm_full_tables as H                                            # noqa: E402  (v1, unchanged)
import pa_wall                                                          # noqa: E402

NEW_COLS = ["wall_s_all_segments", "n_steps_all_segments", "s_per_step_all_segments"]
RENAME = {"end.wall_s": "wall_s_last_segment", "end.n_steps": "n_steps_last_segment"}
NOTE = ("Walls: wall_s_last_segment / n_steps_last_segment = the run end.json fields, LAST SEGMENT ONLY (a requeued "
        "run writes one seg_XX per process); wall_s_all_segments / n_steps_all_segments / s_per_step_all_segments = "
        "pa_wall.run_wall, the sum over every segment (redone steps included: wall spent with steps spent). "
        "Reference legs: wall_s_lower_bound_ref is a LOWER BOUND.")
STATE = dict(sacct=None, failed=[], errors=[])
_v1_pa_task = H.pa_task


def pa_task_v2(td, case, label, camp, cfiles):
    out = _v1_pa_task(td, case, label, camp, cfiles)
    for old, new in RENAME.items():
        if old in out:
            out[new] = out.pop(old)
    try:
        r = pa_wall.run_wall(td, sacct=STATE["sacct"], strict=False)
    except Exception as ex:                                               # unreadable records: flagged in the table
        out["wall_check_ok"] = "ERROR"
        out["wall_check_failures"] = "%s: %s" % (type(ex).__name__, ex)
        STATE["errors"].append((camp, case, label, str(ex)))
        return out
    if r["kind"] == "segmented":
        out.update(wall_s_all_segments=r["wall_s_all_segments"], n_steps_all_segments=r["n_steps_all_segments"],
                   s_per_step_all_segments=r["s_per_step_all_segments"],
                   n_steps_redone_all_segments=r["n_steps_redone"], n_steps_unique_all_segments=r["n_steps_unique"],
                   wall_complete=r["wall_complete"],
                   wall_segments_from_steps=";".join(r["segments_wall_from_steps"] + r["segments_wall_from_span"]),
                   wall_by_gpu=json.dumps({g: dict(wall_s=round(v["wall_s"], 3), n_steps=v["n_steps"],
                                                   segments=v["segments"]) for g, v in r["wall_by_gpu"].items()}))
    else:
        out.update(wall_s_lower_bound_ref=r.get("wall_s_lower_bound"),
                   wall_s_lower_bound_ref_label=pa_wall.LOWER_BOUND_LABEL)
    ok = r["check"]["ok"]
    out["wall_check_ok"] = "not checkable" if ok is None else ok
    out["wall_check_failures"] = " | ".join(r["check"]["failures"])
    out["wall_check_notes"] = " | ".join(r["check"]["notes"])
    if ok is False:
        STATE["failed"].append((camp, case, label, r["check"]["failures"]))
    return out


def main(argv):
    argv = list(argv)
    if "--sacct" in argv:
        i = argv.index("--sacct")
        STATE["sacct"] = pa_wall.read_sacct(argv[i + 1])
        del argv[i:i + 2]
    H.pa_task = pa_task_v2
    for c in NEW_COLS:
        if c not in H.EXPECTED:
            H.EXPECTED.append(c)
    rc = H.main(argv)
    outd = argv[0]
    ix = json.load(io.open(os.path.join(outd, "INDEX.json"), encoding="utf-8"))
    for c in ix["cases"]:
        p = os.path.join(outd, c["md"])
        L = io.open(p, encoding="utf-8").read().split("\n")
        L.insert(2, NOTE + "\n")
        with io.open(p, "w", encoding="utf-8") as fh:
            fh.write("\n".join(L))
    for f in STATE["failed"]:
        print("== WALL CHECK FAILED %s %s %s: %s" % (f[0], f[1], f[2], "; ".join(f[3])))
    for e in STATE["errors"]:
        print("== WALL READ ERROR %s %s %s: %s" % e)
    print("== v2 wall: %d tasks failed the wall check, %d unreadable" % (len(STATE["failed"]), len(STATE["errors"])))
    if rc != 0:
        return rc
    return 3 if (len(STATE["failed"]) > 0 or len(STATE["errors"]) > 0) else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
