"""E9 C4 diagnostic variants (NOT the spec configuration): the same sound-wave marches with the chord norm's momentum
scale floored at rho0 c0 = 1.  Production scales each field by its max at u_n; with the gas at rest that makes the
momentum scale equal to the wave amplitude, and the scaled chord operator strongly non-normal (cond(A M^-1) 8.7e7 scaled
vs 13 unscaled at y = 2, linear weights).  Reuses the functions of partC4.py (its run section is not executed).
Writes partC4b_results.json."""
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "partC4.py")).read().split("YS = [")[0]
ns = {"__file__": os.path.join(HERE, "partC4.py")}
exec(compile(src, "partC4.py", "exec"), ns)
EU, B, CS, march_wave, march_spot = ns["EU"], ns["B"], ns["CS"], ns["march_wave"], ns["march_spot"]
T0 = time.time()
YS = [0.35, 0.7, 1.0, 1.5, 2.0, 3.5, 5.0, 7.0, 10.0, 18.0]
RUNS = [("wave_rest_linear5_amp1e-4_mfloor", dict(recon=EU.linear5_left, amp=1e-4, mfloor=1.0)),
        ("wave_rest_wenoz_amp1e-4_mfloor", dict(recon=EU.weno5z_left, amp=1e-4, mfloor=1.0)),
        ("wave_rest_wenoz_amp1e-2_mfloor", dict(recon=EU.weno5z_left, amp=1e-2, mfloor=1.0)),
        ("wave_Mach0.3_against_flow_linear5_amp1e-4_mfloor", dict(recon=EU.linear5_left, amp=1e-4, Uflow=0.3,
                                                                  direction=-1, mfloor=1.0)),
        ("wave_Mach0.3_with_flow_linear5_amp1e-4_mfloor", dict(recon=EU.linear5_left, amp=1e-4, Uflow=0.3,
                                                               direction=+1, mfloor=1.0))]
out = {"doc": __doc__, "cfg": CS.CFG, "runs": {}}
for name, kw in RUNS:
    out["runs"][name] = []
    for y in YS:
        r = march_wave(y, **kw)
        out["runs"][name].append(r)
        print(name[:34], y, r["status"], "ratio %.5f |R| %.5f comp %.5f" % (
            r["ratio_mean_steps6-20"] if r["ratio_mean_steps6-20"] is not None else -1, r["absR_iy"],
            r["pred_companion_ratio_mean_steps6-20"]), "growth %.3g" % r["amp_growth_total"],
            "inner %.1f max %d" % (r["inner_its_per_pass_mean"] or -1, r["inner_its_per_pass_max"] or -1),
            "passes %.1f" % r["passes_mean"], "capped", r["capped_steps"], round(time.time() - T0), flush=True)
        B.dump("partC4b_results.json", out)
out["wall_s"] = time.time() - T0
B.dump("partC4b_results.json", out)
print("done", out["wall_s"])
