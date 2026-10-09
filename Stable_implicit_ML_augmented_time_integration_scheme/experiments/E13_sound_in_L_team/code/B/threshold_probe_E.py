"""PART_B sensitivity probe of the ruled rule's 1e-3 floor threshold on PART_E's stiff-heat marches.
NOT a change of the rule (the rule is ruled): a diagnostic. PART_E code is imported READ-ONLY (code/E/e4_march.run_arm,
stepE, problems); only the module constant stop_rule.FLOOR_ACCEPT_MAX is changed in memory for this process.
Question: in the PART_E marches whose failing floor was within ~2x of 1e-3 (floor/G0 = 1.4e-3 .. 2.1e-3), would a 10x
looser threshold have given a stable, accurate march (= the failure was a false alarm) or did the march blow up / end
inaccurate anyway (= the failure was a true alarm)?  Criterion (PART_E's 'stable'): reaches T_end finite, no step failed
by the rule, no capped step, end error (all cells, vs RK3 at h_RK3/2) <= 0.1.
Usage: python threshold_probe_E.py <problem> <arm> <M> <threshold>   -> results/B/threshold_probe_E.json (merged)"""
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
E13 = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(E13, "code", "E"))
sys.path.insert(0, os.path.join(E13, "code", "tools"))
import stop_rule as SR  # noqa: E402
import e4_march as EM  # noqa: E402

assert EM.SE.SR is SR, "stepE must use the same stop_rule module object"
name, arm, M, thr = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
SR.FLOOR_ACCEPT_MAX = thr
P = EM.PB.build(name, 128)
uref, self_err = EM.reference(P)            # reads results/E/ref_<problem>.npz (exists; read-only)
t0 = time.time()
r = EM.run_arm(P, uref, arm, M)
r["threshold"] = thr
r["wall_total_s"] = time.time() - t0
r["code_sha256"] = {f: hashlib.sha256(open(os.path.join(E13, "code", "E", f), "rb").read()).hexdigest()[:16]
                    for f in ("e4_march.py", "stepE.py", "problems.py")}
r["T_end"] = EM.TEND[name]
r["h_rk3"] = P["h_rk3"]
r["dx"] = P["dx"]
fn = os.path.join(E13, "results", "B", "threshold_probe_E.json")
res = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "runs": {}}
res["runs"]["%s_%s_M%g_thr%g" % (name, arm, M, thr)] = r
json.dump(res, open(fn + ".tmp", "w"), indent=1, default=str)
os.replace(fn + ".tmp", fn)
fl = [x["floor"] for x in r["steps"] if x["stop"] and "floor" in x["stop"]]
print(name, arm, "M", M, "thr", thr, r["status"], "steps %d/%d" % (r["n_steps_done"], r["n_steps_planned"]),
      "err", r["err"], "capped", r["capped_steps"], "floor-acc", r["accepted_10x_floor"],
      "max floor/G0 %.2e" % max(fl) if fl else "-", "stable", r["stable"], "%.0fs" % r["wall_total_s"], flush=True)
