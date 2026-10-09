"""E9 Part E-a, 1D prototype: the part-C step (production formulas imported, slope FD c = 1e-7) with L_tot = L_euler
(velocity included) and its factor solve (FGMRES preconditioned by the at-rest elimination, tol = tau_cg).
Implemented by substituting lac1d.Acoustic with euler_lin.EulerLinFactory in this process; nothing else changes.
At rest L_euler == L_ac exactly, so the at-rest part-C results carry over unchanged (checked on two cases).
Usage: python partE_a_proto.py <config index>; writes results/partE/partE_a_proto_<i>.json."""
import json, os, sys, time
import numpy as np
import euler_lin as EL
from euler_lin import LA
HERE = os.path.dirname(os.path.abspath(__file__))
PBC = os.path.join(HERE, "..", "partBC")
LA.Acoustic = EL.EulerLinFactory
src = open(os.path.join(PBC, "partC4.py")).read().split("YS = [")[0]
ns = {"__file__": os.path.join(PBC, "partC4.py")}
exec(compile(src, "partC4.py", "exec"), ns)
EU, B, march_wave, march_spot = ns["EU"], ns["B"], ns["march_wave"], ns["march_spot"]
YS = [0.35, 1.0, 2.0, 3.5, 7.0, 18.0]
CFG = [("against flow, linear weights, momentum floor", "wave", dict(recon=EU.linear5_left, amp=1e-4, Uflow=0.3, direction=-1, mfloor=1.0)),
       ("against flow, linear weights, production norm", "wave", dict(recon=EU.linear5_left, amp=1e-4, Uflow=0.3, direction=-1)),
       ("against flow, WENO5-Z, production norm (production settings)", "wave", dict(recon=EU.weno5z_left, amp=1e-4, Uflow=0.3, direction=-1)),
       ("with flow, linear weights, momentum floor", "wave", dict(recon=EU.linear5_left, amp=1e-4, Uflow=0.3, direction=+1, mfloor=1.0)),
       ("entropy spot Mach 0.3", "spot", None),
       ("at rest check, WENO5-Z production (must equal part C)", "rest", dict(recon=EU.weno5z_left, amp=1e-4))]
i = int(sys.argv[1])
name, kind, kw = CFG[i]
T0 = time.time()
out = {"doc": __doc__, "config": name, "rows": []}
if kind == "wave":
    for y in (YS if len(sys.argv) < 3 else [float(a) for a in sys.argv[2].split(",")]):
        try:
            r = march_wave(y, **kw)
        except ValueError as ex:      # first step already nonfinite: no completed ratio
            r = {"y": y, "status": "nonfinite at step 1 (no completed step): %s" % ex, "ratio_mean_steps6-20": None,
                 "absR_iy": None, "pred_companion_ratio_mean_steps6-20": None, "inner_its_per_pass_mean": None,
                 "passes_mean": None, "capped_steps": None}
        out["rows"].append(r)
        print(name, y, r["status"], r["ratio_mean_steps6-20"], r["absR_iy"], r["pred_companion_ratio_mean_steps6-20"],
              r["inner_its_per_pass_mean"], r["passes_mean"], r["capped_steps"], round(time.time() - T0), flush=True)
        json.dump(out, open(os.path.join(B.E9, "results", "partE", ("partE_a_proto_%d.json" % i if len(sys.argv) < 3 else "partE_a_proto_%d_b.json" % i)), "w"), indent=1, default=str)
elif kind == "rest":
    for y in (0.35, 2.0):
        r = march_wave(y, **kw); out["rows"].append(r)
        print(name, y, r["status"], r["ratio_mean_steps6-20"], r["inner_its_per_pass_mean"], flush=True)
else:
    for rc in (EU.weno5z_left, EU.linear5_left):
        for cc in (0.5, 1.0, 2.0):
            r = march_spot(cc, recon=rc); out["rows"].append(r)
            print(name, rc.__name__, cc, r["status"], r["inner_its_per_pass_mean"], r["passes_mean"], r["capped_steps"],
                  r["rho_err_rel_L2_vs_exact"], r["max_abs_p_minus_p0_over_p0"], round(time.time() - T0), flush=True)
            json.dump(out, open(os.path.join(B.E9, "results", "partE", ("partE_a_proto_%d.json" % i if len(sys.argv) < 3 else "partE_a_proto_%d_b.json" % i)), "w"), indent=1, default=str)
out["wall_s"] = time.time() - T0
json.dump(out, open(os.path.join(B.E9, "results", "partE", ("partE_a_proto_%d.json" % i if len(sys.argv) < 3 else "partE_a_proto_%d_b.json" % i)), "w"), indent=1, default=str)
print("done", out["wall_s"])
