"""KB worker (copy of E4's e4_worker.py, sha 7e2befd8..., adapted): measures ONE plan group in THIS (fresh) process,
recording every entry as soon as it is measured.

    python kb_worker.py --group '<gid>'

Every group goes to m_kb.run_group.  Entries already recorded are skipped.  An exception escaping the module leaves
the unrecorded entries for the driver's retry / final failure recording.
"""
import argparse
import json
import os
import sys
import time
import traceback

from kb_paths import ENV_DIR
from kb_plan import build_plan
import kb_results as RS


def find_group(gid):
    for g in build_plan():
        if g["gid"] == gid:
            return g
    raise KeyError(gid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    a = ap.parse_args()
    g = find_group(a.group)
    ids = RS.recorded_ids()
    todo = [e for e in g["entries"] if not RS.is_recorded_fast(e["entry_id"], ids)]
    print("== worker group %s: %d/%d entries to do" % (g["gid"], len(todo), len(g["entries"])), flush=True)
    if not todo:
        return 0
    import kb_common
    dev = kb_common.assert_l40s()
    os.makedirs(ENV_DIR, exist_ok=True)
    env = kb_common.env_info()
    env["reused_file_sha256"] = kb_common.reused_shas()
    with open(os.path.join(ENV_DIR, RS.safe_name(g["gid"]) + ".json"), "w") as fh:
        json.dump(env, fh, indent=1)
    print("== device", dev, "jax", env.get("jax"), "jaxfluids", env.get("jaxfluids_commit"), flush=True)
    import e2_wrapper
    RS.JVP_RULE_HOOK = e2_wrapper.jvp_rule_in_effect
    if g["params"].get("stable_tangent"):
        for e in todo:
            e["jvp_rule_expected"] = "stable_tangent"
    t0 = time.time()
    import m_kb
    mod = m_kb
    if g["gid"].startswith("TA"):
        import m_tarm
        mod = m_tarm
    try:
        mod.run_group(g, todo, {"job_id": os.environ.get("SLURM_JOB_ID")})
    except Exception:
        print("== worker group %s raised:\n%s" % (g["gid"], traceback.format_exc()), flush=True)
        return 1
    try:
        p_env = os.path.join(ENV_DIR, RS.safe_name(g["gid"]) + ".json")
        rec = json.load(open(p_env))
        rec["jvp_rule_in_effect"] = RS.JVP_RULE_HOOK()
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
