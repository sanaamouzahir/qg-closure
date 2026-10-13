"""L-A2 section 4 control 3: heat-only block (T form) with the acoustic factor removed and the inner cap raised to 400,
ONE isolated production GCRO solve at CFL 3 on 32^3 kx4 (does the base converge at all, or stall?).
Usage: python a2_controls.py cap400 -> results/A2/controls/cap400_N32_cfl3.json"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a1_lib as AL
ST = AL.ST
OUT = os.path.join(os.path.dirname(AL.RES), "A2", "controls"); os.makedirs(OUT, exist_ok=True)
if sys.argv[1] == "cap400":
    ctx = AL.setup(32, 4, 3.0)
    t0 = time.perf_counter()
    g = ST.isolated_solve(ctx["st"], ctx["su"], "HT", {"k": 1}, tau=3e-3, cap=400, tau_cg=1e-3)
    rec = {"N": 32, "cfl": 3, "M": ctx["M"], "cap": 400, "its": g["its"], "status": g["status"], "final_rel": g["final_rel"],
           "true_rel": g["true_rel"], "true_checks": g.get("true_checks"), "wall_s": time.perf_counter() - t0}
    json.dump(AL.jsonable(rec), open(os.path.join(OUT, "cap400_N32_cfl3.json"), "w"), indent=1)
    print(rec, flush=True)
