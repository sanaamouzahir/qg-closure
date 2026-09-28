"""E4 worker (copy of E2's e2_worker.py, sha f4e5b807..., adapted): measures ONE plan group in THIS (fresh)
process, recording every entry as soon as it is measured.

    python e4_worker.py --group '<gid>'

Dispatch on the gid's first field:
  L1chk L1val L1 L2val L2 L3chk L3 L6 -> m_e4.py      M4a M4b M4c M5 M6 -> e4_m_linalg.py (E2 copy)
  BUILD -> e4_states.build (L4/L7 state builder, E2 copy)
Entries already recorded are skipped.  A module records each entry it was handed; an exception escaping it leaves
the unrecorded entries for the driver's retry / final failure recording.
"""
import argparse
import json
import os
import sys
import time
import traceback

from e4_paths import ENV_DIR, state_files
from e4_plan import build_plan
import e4_results as RS

MODULES = {"L1chk": "m_e4", "L1val": "m_e4", "L1": "m_e4", "L2val": "m_e4", "L2": "m_e4", "L3chk": "m_e4",
           "L3": "m_e4", "L3val": "m_e4", "L6": "m_e4", "M4a": "e4_m_linalg", "M4b": "e4_m_linalg", "M4c": "e4_m_linalg",
           "M5": "e4_m_linalg", "M6": "e4_m_linalg", "BUILD": "e4_states", "DIAG": "diag_tgv_g"}


def find_group(gid):
    for g in build_plan():
        if g["gid"] == gid:
            return g
    raise KeyError(gid)


def run_build(g, todo):
    import e4_states
    s, n = g["params"]["state"], g["params"]["grid"]
    e = todo[0]
    t0 = time.time()
    try:
        ok = e4_states.build(s, n)
        err = None
    except Exception as ex:
        ok, err = False, "%s: %s" % (type(ex).__name__, str(ex)[:300])
        print(traceback.format_exc(), flush=True)
    meta = {}
    try:
        meta = json.load(open(state_files(s, n)["meta"]))
    except Exception:
        pass
    fails = [f.get("check") for f in meta.get("failures", [])]
    st = "ok" if ok else ("error:state_not_verified:%s" % (",".join(fails)[:200] if fails else (err or "unknown")))
    q = meta.get("quantities", {})
    RS.record_entry(e, {"status": st, "mean_ms": (time.time() - t0) * 1e3,
                        "count_detail": {"verified": meta.get("verified"), "t": meta.get("t"),
                                         "h_RK3": meta.get("h_RK3"), "dx": q.get("dx"),
                                         "lambda_diff": q.get("lambda_diff"), "lambda_ac": q.get("lambda_ac"),
                                         "ratio": q.get("ratio"), "max_mach": q.get("max_mach"),
                                         "max_alpha_cv": q.get("max_alpha_cv"),
                                         "max_vmag_plus_c": q.get("max_vmag_plus_c"),
                                         "binding_limit": q.get("binding_limit"), "failures": fails}},
                    {"meta_path": state_files(s, n)["meta"] if meta else None, "error": err,
                     "source": meta.get("source"), "checks_summary": {k: (v.get("pass") if isinstance(v, dict) else v)
                                                                      for k, v in meta.get("checks", {}).items()
                                                                      if k != "wrapper_vs_euler_stepper"},
                     "stepper_pass_basis": {k: v.get("pass_basis") for k, v in
                                            meta.get("checks", {}).get("wrapper_vs_euler_stepper", {}).items()}})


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
    kind = g["gid"].split("|")[0]
    import e4_common
    if os.environ.get("E4_ALLOW_CPU_TEST") == "1" and os.path.basename(os.path.dirname(ENV_DIR)) != "results":
        dev = "CPU-TEST (E4_ALLOW_CPU_TEST, never in results/)"
    else:
        dev = e4_common.assert_l40s()
    os.makedirs(ENV_DIR, exist_ok=True)
    env = e4_common.env_info()
    env["reused_file_sha256"] = e4_common.reused_shas()
    with open(os.path.join(ENV_DIR, RS.safe_name(g["gid"]) + ".json"), "w") as fh:
        json.dump(env, fh, indent=1)
    print("== device", dev, flush=True)
    stable = bool(g["params"].get("stable_tangent", False))
    import e2_wrapper
    e4_common.STABLE_TANGENT = stable
    RS.JVP_RULE_HOOK = e2_wrapper.jvp_rule_in_effect
    t0 = time.time()
    if kind == "BUILD":
        run_build(g, todo)
    elif kind == "DIAG":
        import diag_tgv_g
        res = diag_tgv_g.run()
        r128 = res["TGVr_128"]["G_mismatch_over_face_flux_sum"]
        RS.record_entry(todo[0], {"status": "ok", "count_detail": {
            "pass": bool(r128["max"] <= 1e-13), "TGVr_128": res["TGVr_128"], "TGVr_64": res["TGVr_64"]}},
            {"criterion": "max over cells |f_G,wrapper - f_G,stepper| / sum_faces |F_face|/dx <= 1e-13 (dt x1000)"})
    else:
        mod = __import__(MODULES[kind])
        for e in todo:   # modules dispatch on the base variant; the recorded variant keeps the suffix (E2)
            if e["variant"].endswith(RS.STABLE_SUFFIX):
                assert stable, "stable_tangent variant in a group without the flag: %s" % e["entry_id"]
                e["variant_full"] = e["variant"]
                e["variant"] = e["variant"][:-len(RS.STABLE_SUFFIX)]
        ctx = {"group": g, "job_id": os.environ.get("SLURM_JOB_ID"), "stable_tangent": stable}
        try:
            mod.run_group(g, todo, ctx)
        except Exception:
            print("== worker group %s raised:\n%s" % (g["gid"], traceback.format_exc()), flush=True)
            return 1
    try:
        p_env = os.path.join(ENV_DIR, RS.safe_name(g["gid"]) + ".json")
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
