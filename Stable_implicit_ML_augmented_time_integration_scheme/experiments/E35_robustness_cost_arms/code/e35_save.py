"""E35 section 1.1, source 'rerun': re-run a Stage-0 ceiling cell on the laptop CPU up to its first failing step and save
the full inputs of the failing step and of two accepted control steps (e35_steps.choose_controls).

The march is e31_run.march itself (ramp start, Table-1 scheme, nothing changed); only e31_run.run_one_step is wrapped to
copy each step's inputs (hist arrays u_n2.., f_n2.., Jf_n, the item-5 slope memory q, e_hist, dt, j, M) to the host before
the step runs and its output fingerprint (e31_run.step_fingerprint: G0, every |G_k| as repr, passes, inner, clause, n_f,
e_raw_final, sha256 of u_{n+1}, f(u_{n+1}), q) after it.  Kept Krylov space: none to save (a fresh step object per step;
kept_at_start = 0, E31 ruling-7 audit).  Written (never deleted, no rolling files): ramp step 1 and the first dt step at
once; the last accepted step and the failing step at the failure.  Each saved step: data/steps/<id>/<key>/{in.npz, in.json,
out.json, rec.json, out_u.npy (u_{n+1} of the CPU step)}; manifest data/steps/<id>/manifest.json (slots fail / ctl_early / ctl_late -> key).
The rerun stops (StopRerun) two dt steps after the recorded failing step if the CPU march has not failed by then.
CPU vs GPU (recorded cells ran on an L40S, deterministic GPU ops): the CPU trajectory is compared step by step with the
GPU record (passes, clause, inner its, max relative |G_k| difference) in results/save/<id>.json.
Usage:  python e35_save.py <STEP_ID>
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e35_common as C      # noqa: E402  (sets JAX_PLATFORMS=cpu before any jax import)
import e35_steps as ST      # noqa: E402

HKEYS = ("un2", "fn2", "un1", "fn1", "un", "fn", "Jfn")
REC_KEYS = ("j", "status", "stop_fired", "failed", "fail_reason", "passes", "inner_its_per_pass", "inner_cap_hits",
            "G0", "G_norms_true", "G_final_over_G0", "n_true_G", "n_f", "f_by_purpose", "item5_applied", "n_L", "n_Lk",
            "n_A", "n_Minv", "cg_its_heat", "cg_its_total", "n_pred_cg_its", "wall_s", "e1_log", "guard_refusals",
            "e_raw_final", "heat_r2", "heat_cg_its_r2", "heat_cg_per_Minv", "f_law", "finite", "deferred_passes",
            "d_per_pass", "contraction_per_pass", "dist_uP", "fcount", "kept_final", "e16")


class StopRerun(Exception):
    pass


def gpu_steps(eid):
    """{key: GPU step record} of the recorded cell: ramp steps 'ramp%02d', dt steps 'j%05d'."""
    ent, lane = C.gpu_entry(eid)
    if ent is None:
        return {}, None
    row = ent["row"]
    out = {}
    for i, r in enumerate((row.get("start") or {}).get("ramp_steps") or []):
        out["ramp%02d" % i] = r
    for r in row.get("steps") or []:
        out["j%05d" % int(r["j"])] = r
    return out, lane


def compare_gpu(rec, g):
    """CPU step vs GPU record: same passes / clause / inner its; max relative difference of G0 and every |G_k|."""
    if g is None:
        return None
    ga, gb = rec.get("G_norms_true") or [], g.get("G_norms_true") or []
    rels = []
    for a, b in zip(ga, gb):
        if a is not None and b is not None and b != 0 and a == a and b == b:
            rels.append(abs(a - b) / abs(b))
    g0a, g0b = rec.get("G0"), g.get("G0")
    return {"passes": [rec.get("passes"), g.get("passes")], "clause": [rec.get("stop_fired"), g.get("stop_fired")],
            "inner": [rec.get("inner_its_per_pass"), g.get("inner_its_per_pass")],
            "same_passes_clause_inner": (rec.get("passes") == g.get("passes") and rec.get("stop_fired") ==
                                         g.get("stop_fired") and rec.get("inner_its_per_pass") ==
                                         g.get("inner_its_per_pass")),
            "G0_rel_diff": (abs(g0a - g0b) / abs(g0b)) if (g0a and g0b) else None,
            "G_max_rel_diff": max(rels) if rels else None, "n_G_compared": len(rels),
            "n_f": [rec.get("n_f"), g.get("n_f")]}


def write_step(d, arrays, meta, u_out=None):
    import numpy as np
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, "in.npz"), **arrays)
    if u_out is not None:                               # u_{n+1} of the CPU step: the controls' 'error change' reading
        np.save(os.path.join(d, "out_u.npy"), u_out)
    C.atomic_json(os.path.join(d, "in.json"), meta)


def main(step_id):
    import numpy as np
    s = ST.STEPS[step_id]
    assert s["source"] == "rerun", s
    tag = "save_" + step_id
    R31 = C.bootstrap(tag, hot=(s["case"] == "HOT_64"))
    cx, binfo = C.base_install(R31, s["case"], s["recon"])
    h = cx.S.h_rk3
    sdir = os.path.join(C.STEPDIR, step_id)
    os.makedirs(sdir, exist_ok=True)
    gsteps, lane = gpu_steps(s["eid"])
    orig = R31.run_one_step
    st = {"ramp_i": 0, "prev": None, "fail": None, "written": {}, "accepted": [], "traj": [], "recs": {}}

    def capture(hist, mem, dt, e_hist, j, M, is_ramp, key):
        arr = {x: np.asarray(hist[x]) for x in HKEYS if hist.get(x) is not None}
        for i, qv in enumerate((mem or {}).get("q") or []):
            arr["q%d" % i] = np.asarray(qv)
        meta = {"step_id": step_id, "key": key, "case": s["case"], "M": M, "dt": dt, "dt_over_unit": dt / h, "j": j,
                "e_hist": list(e_hist), "is_ramp": is_ramp, "ramp_index": (st["ramp_i"] if is_ramp else None),
                "hist_keys": sorted(arr), "recon": s["recon"], "eid_gpu": s["eid"], "source": "laptop CPU rerun",
                "nq": len((mem or {}).get("q") or [])}
        return arr, meta

    def wrapper(S, cx_, hist, dt, mem, e_hist, j, M):
        is_ramp = bool(R31.RAMPSTEP["on"])
        key = ("ramp%02d" % st["ramp_i"]) if is_ramp else ("j%05d" % j)
        arr, meta = capture(hist, mem, dt, e_hist, j, M, is_ramp, key)
        out = orig(S, cx_, hist, dt, mem, e_hist, j, M)
        u, fu, q, info, mo, rec, stp = out
        u_host = np.asarray(u)
        if key in ("ramp00", "j00002"):                 # always needed (control or failure): written at once
            write_step(os.path.join(sdir, key), arr, meta, u_host)
            st["written"][key] = True
        fp = R31.step_fingerprint(u, fu, q, rec, mo, info)
        failed = bool(rec.get("failed")) or info.get("status") == "nonfinite" or not R31.Z.F.finite(u)
        st["recs"][key] = (rec, fp)
        st["traj"].append((key, is_ramp))
        if is_ramp:
            st["ramp_i"] += 1
        if failed:
            st["fail"] = (key, arr, meta, u_host)
        else:
            st["accepted"].append((key, is_ramp, j))
            st["prev"] = (key, arr, meta, u_host)
        if (not is_ramp) and (not failed) and j >= s["j_fail"] + 2:
            raise StopRerun("CPU march did not fail by j = %d (recorded failure at j = %d)" % (j, s["j_fail"]))
        return out
    R31.run_one_step = wrapper
    nint = ST.nint_of(R31, s)
    eid = "E35SAVE|%s|x%s|%s" % (s["case"], R31.mtok(s["M"]), s["mode"])
    C.log("E35 save %s: %s, rerun of %s (GPU lane %s), nint %d, recorded failure j=%s %s; free RAM %.2f GB" % (
        step_id, s["case"], s["eid"], lane, nint, s["j_fail"], s["clause"], C.free_ram_gb() or -1))
    t0 = time.perf_counter()
    stop = None
    row = None
    try:
        row = R31.march(cx, s["case"], s["M"], nint, eid, s["mode"], "ramp", set())
    except StopRerun as ex:
        stop = str(ex)
    R31.run_one_step = orig
    wall = time.perf_counter() - t0
    # ---- choose the slots, write the buffered steps
    ctl = ST.choose_controls(st["accepted"])
    if st["prev"] is not None and st["prev"][0] in ctl.values() and not st["written"].get(st["prev"][0]):
        k, arr, meta, uo = st["prev"]
        write_step(os.path.join(sdir, k), arr, meta, uo)
        st["written"][k] = True
    fail_key = None
    if st["fail"] is not None:
        fail_key, arr, meta, uo = st["fail"]
        if not st["written"].get(fail_key):
            write_step(os.path.join(sdir, fail_key), arr, meta, uo)
            st["written"][fail_key] = True
    missing = [k for k in ctl.values() if k is not None and not st["written"].get(k)]
    for k in st["written"]:
        rec, fp = st["recs"][k]
        C.atomic_json(os.path.join(sdir, k, "out.json"), fp)
        C.atomic_json(os.path.join(sdir, k, "rec.json"), {x: rec.get(x) for x in REC_KEYS if x in rec})
    rec_key = ("ramp%02d" % (s["ramp_fail"] - 1)) if s.get("ramp_fail") else ("j%05d" % s["j_fail"])
    manifest = {"step_id": step_id, "slots": {"fail": fail_key, "ctl_early": ctl.get("ctl_early"),
                                              "ctl_late": ctl.get("ctl_late")},
                "recorded_fail_key": rec_key, "cpu_fail_matches_record": fail_key == rec_key,
                "written": sorted(st["written"]), "missing_controls": missing, "stop": stop,
                "base_info": binfo, "nint": nint, "gpu_lane": lane}
    C.atomic_json(os.path.join(sdir, "manifest.json"), manifest)
    traj = []
    for key, is_ramp in st["traj"]:
        rec, fp = st["recs"][key]
        traj.append({"key": key, "cpu": {x: rec.get(x) for x in ("passes", "stop_fired", "inner_its_per_pass", "n_f",
                                                                   "G0", "G_norms_true", "failed")},
                     "vs_gpu": compare_gpu(rec, gsteps.get(key))})
    res = {"step_id": step_id, "spec": s, "manifest": manifest, "wall_s": wall, "row_status": (row or {}).get("status"),
           "trajectory_vs_gpu": traj, "cpu": R31._e35_cpu, "jaxfluids": R31._e35_jf, "peak_rss_gb": C.peak_rss_gb(),
           "code_sha256": C.code_shas(),
           "all_steps_same_passes_clause_inner": all((t["vs_gpu"] or {}).get("same_passes_clause_inner", False)
                                                     for t in traj if t["vs_gpu"] is not None)}
    C.atomic_json(os.path.join(C.RESULTS, "save", step_id + ".json"), res)
    C.log("E35 save %s done: fail=%s (recorded %s, match %s) controls=%s missing=%s stop=%s wall %.0f s peak RSS %.2f GB"
          % (step_id, fail_key, rec_key, manifest["cpu_fail_matches_record"], ctl, missing, stop, wall,
             res["peak_rss_gb"] or -1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
