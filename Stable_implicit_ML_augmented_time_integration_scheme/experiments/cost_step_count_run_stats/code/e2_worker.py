"""E2 worker: measures ONE plan group in THIS (fresh) process, recording every entry as soon as it is measured.

    python e2_worker.py --group '<gid>' [--grid-override 64]

Launched by e2_driver.py (one subprocess per group, decision 8).  Entries already recorded are skipped.
--grid-override (pilot only, together with E2_RESULTS_DIR=results_pilot) runs the group on another grid;
entry ids then carry that grid.

Measurement modules (each exposes run_group(group, entries, ctx)):
  M1, M2, M3 -> m_time.py      M4, M5, M6, M7, M8 -> m_linalg.py      M9 -> m_baseline.py (CPU, no jax needed)
ctx: {"group": group, "pilot": bool, "job_id": str}.  A module records each entry with
e2_results.record_entry(entry, row, extra) and MUST record every entry it was handed (a failed entry is
recorded with its status; an exception escaping run_group is caught here and the unrecorded entries are left
for the driver's retry / final failure recording).
"""
import argparse
import copy
import json
import os
import sys
import time
import traceback

from e2_paths import RESULTS_DIR
from e2_plan import build_plan
import e2_results as RS

MODULES = {"M0": "m_stable", "M1": "m_time", "M2": "m_time", "M3": "m_time", "M4": "m_linalg", "M5": "m_linalg",
           "M6": "m_linalg", "M7": "m_linalg", "M8": "m_linalg", "M9": "m_baseline"}


def find_group(gid):
    for g in build_plan():
        if g["gid"] == gid:
            return g
    raise KeyError(gid)


def regrid(group, n):
    g = copy.deepcopy(group)
    g["params"]["grid"] = n
    for e in g["entries"]:
        e["grid"] = n
        e["entry_id"] = "|".join(str(e[k]) for k in ("measurement", "state", "grid", "term_set", "limiters",
                                                      "variant", "h_mult"))
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    ap.add_argument("--grid-override", type=int, default=None)
    a = ap.parse_args()
    g = find_group(a.group)
    if a.grid_override is not None:
        assert os.path.basename(RESULTS_DIR) != "results", "--grid-override only with E2_RESULTS_DIR != results"
        g = regrid(g, a.grid_override)
    ids = RS.recorded_ids()
    todo = [e for e in g["entries"] if not RS.is_recorded_fast(e["entry_id"], ids)]
    print("== worker group %s: %d/%d entries to do  (results %s)" % (g["gid"], len(todo), len(g["entries"]),
                                                                    RESULTS_DIR), flush=True)
    if not todo:
        return 0
    mod = __import__(MODULES[g["measurement"]])
    if g["device"] == "gpu":
        import e2_common
        if os.environ.get("E2_ALLOW_CPU_TEST") == "1" and os.path.basename(RESULTS_DIR) != "results":
            kind = "CPU-TEST (E2_ALLOW_CPU_TEST, never in results/)"   # staging tests of code paths only
        else:
            kind = e2_common.assert_l40s()
        env_dir = os.path.join(RESULTS_DIR, "env_records")
        os.makedirs(env_dir, exist_ok=True)
        with open(os.path.join(env_dir, RS.safe_name(g["gid"]) + ".json"), "w") as fh:
            json.dump(e2_common.env_info(), fh, indent=1)
        print("== device", kind, flush=True)
    stable = bool(g["params"].get("stable_tangent", False))
    if g["device"] == "gpu":
        import e2_wrapper
        e2_common.STABLE_TANGENT = stable
        RS.JVP_RULE_HOOK = e2_wrapper.jvp_rule_in_effect
    for e in todo:   # modules dispatch on the base variant; the recorded variant keeps the suffix
        if e["measurement"] != "M0" and e["variant"].endswith(RS.STABLE_SUFFIX):
            assert stable, "stable_tangent variant in a group without the flag: %s" % e["entry_id"]
            e["variant_full"] = e["variant"]
            e["variant"] = e["variant"][:-len(RS.STABLE_SUFFIX)]
            if e["variant"].endswith("_jvproute"):   # route-comparison groups (params route="jvp")
                assert g["params"].get("route") == "jvp", e["entry_id"]
                e["variant"] = e["variant"][:-len("_jvproute")]
    ctx = {"group": g, "pilot": a.grid_override is not None, "job_id": os.environ.get("SLURM_JOB_ID"),
           "stable_tangent": stable}
    t0 = time.time()
    try:
        mod.run_group(g, todo, ctx)
    except Exception:
        print("== worker group %s raised:\n%s" % (g["gid"], traceback.format_exc()), flush=True)
        return 1
    if g["device"] == "gpu":   # env record: the jvp rule actually in effect in this process (never inferred)
        p_env = os.path.join(RESULTS_DIR, "env_records", RS.safe_name(g["gid"]) + ".json")
        try:
            rec = json.load(open(p_env))
            rec["jvp_rule_in_effect"] = RS.JVP_RULE_HOOK()
            rec["stable_tangent_flag"] = stable
            with open(p_env, "w") as fh:
                json.dump(rec, fh, indent=1)
        except Exception as ex:
            print("== env record update failed:", ex, flush=True)
    ids = RS.recorded_ids()
    left = [e["entry_id"] for e in g["entries"] if not RS.is_recorded_fast(e["entry_id"], ids)]
    print("== worker group %s done in %.1f s; unrecorded: %s" % (g["gid"], time.time() - t0, left), flush=True)
    return 0 if not left else 2


if __name__ == "__main__":
    sys.exit(main())
