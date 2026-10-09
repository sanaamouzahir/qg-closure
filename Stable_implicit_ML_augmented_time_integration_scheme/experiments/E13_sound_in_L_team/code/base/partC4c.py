"""E9 C4 entropy-spot marches, rerun with the corrected nonfinite detection (the first run in partC4_results.json
reported 'ok' although steps went nonfinite; its spot rows are superseded by this file).  WENO5-Z (spec) and the
linear-weight limit (diagnostic).  Writes partC4c_results.json."""
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "partC4.py")).read().split("YS = [")[0]
ns = {"__file__": os.path.join(HERE, "partC4.py")}
exec(compile(src, "partC4.py", "exec"), ns)
EU, B, march_spot = ns["EU"], ns["B"], ns["march_spot"]
T0 = time.time()
out = {"doc": __doc__, "runs": {}}
for name, rc in (("entropy_spot_wenoz (spec)", EU.weno5z_left), ("entropy_spot_linear5 (diagnostic)", EU.linear5_left)):
    out["runs"][name] = []
    for cc in (0.5, 1.0, 2.0):
        r = march_spot(cc, recon=rc)
        out["runs"][name].append(r)
        print(name, cc, r["status"], r["inner_its_per_pass_mean"], r["passes_mean"], r["capped_steps"],
              r["rho_err_rel_L2_vs_exact"], r["max_abs_p_minus_p0_over_p0"], round(time.time() - T0), flush=True)
        B.dump("partC4c_results.json", out)
print("done", time.time() - T0)
