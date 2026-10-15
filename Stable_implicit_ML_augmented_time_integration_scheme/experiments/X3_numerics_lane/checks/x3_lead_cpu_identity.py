"""X3 lead: runner-level CPU identity (laptop JAX, float64).  TGVm_64 10x, ramp + steps (nint 2) on the CURRENT runner
(with every X3 token line present, no token used) through E35's idrun harness (imported, never edited), with every
E35/E36 output root redirected into X3_numerics_lane/checks/cpu_id/.  Verdict: fingerprints bitwise equal to E35's
recorded fingerprints of the pre-X3 runner (E35 results/checks/id/TGVm_64_x10_a.json).
    u1venv python x3_lead_cpu_identity.py
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(os.path.dirname(HERE))
E35C = os.path.join(EXP, "E35_robustness_cost_arms", "code")
sys.path.insert(0, E35C)
import e35_common as C          # sets JAX_PLATFORMS=cpu before jax
OUTD = os.path.join(HERE, "cpu_id")
os.makedirs(OUTD, exist_ok=True)
C.E35 = OUTD
C.DATA = os.path.join(OUTD, "data")
C.RESULTS = os.path.join(OUTD, "results")
C.STEPDIR = os.path.join(C.DATA, "steps")
import e35_checks as K
K.CHK = os.path.join(C.RESULTS, "checks")
outp = os.path.join(OUTD, "idS_TGVm_64_x10_current.json")
ref = os.path.join(EXP, "E35_robustness_cost_arms", "results", "checks", "id", "TGVm_64_x10_a.json")
rc = K.idrun("TGVm_64", 10, 2, "base", outp)
a = json.load(open(outp)); b = json.load(open(ref))
fa, fb = a["fingerprints"], b["fingerprints"]
v = {"bitwise_equal": fa == fb, "n_steps": [len(fa), len(fb)], "status": a.get("status"),
     "ref_runner_sha": (b.get("code_sha256") or {}).get("e31_run.py"),
     "cur_runner_sha": (a.get("code_sha256") or {}).get("e31_run.py"), "peak_rss_gb": a.get("peak_rss_gb")}
json.dump(v, open(os.path.join(OUTD, "verdict.json"), "w"), indent=1)
print("LEAD CPU IDENTITY", "PASS" if v["bitwise_equal"] else "FAIL", v)
sys.exit(0 if v["bitwise_equal"] else 3)
