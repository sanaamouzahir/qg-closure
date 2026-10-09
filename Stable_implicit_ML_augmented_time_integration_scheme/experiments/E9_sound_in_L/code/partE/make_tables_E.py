"""Part E tables (markdown) from results/partE/*.json -> results/partE/tables_E.md."""
import glob, json, os
import numpy as np
import ewlib as L
B = L.B
R = os.path.join(B.E9, "results", "partE")
T = []
def f(x, d=4):
    if x is None: return "-"
    if isinstance(x, str): return x
    if isinstance(x, (int, np.integer)): return str(x)
    return ("%.2e" % x) if (x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e4)) else ("%." + str(d) + "g") % x
for i in range(5):
    rows = []
    for fn in ("partE_a_proto_%d.json" % i, "partE_a_proto_%d_b.json" % i):
        p = os.path.join(R, fn)
        if os.path.exists(p):
            d = json.load(open(p)); name = d["config"]; rows += d["rows"]
    if not rows: continue
    T.append("\n## E-a 1D prototype: %s\n" % name)
    if i == 4:
        T.append("| flux | convective CFL | acoustic CFL | outcome | inner its/pass | passes | capped | rho error | max abs(p-p0)/p0 |\n|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            T.append("| %s | %g | %.3g | %s | %s | %s | %s | %s | %s |" % (r["recon"], r["CFL_conv"], r["CFL_ac"], r["status"], f(r["inner_its_per_pass_mean"], 3),
                     f(r["passes_mean"], 3), r["capped_steps"], f(r["rho_err_rel_L2_vs_exact"]), f(r["max_abs_p_minus_p0_over_p0"])))
        continue
    sp = 0.7 if "against" in name else 1.3
    T.append("| y (at-rest c) | acoustic CFL | outcome | amp. ratio | linear prediction | abs R(i y_L), y_L = %.1f y | inner its/pass | passes | capped |\n|---|---|---|---|---|---|---|---|---|" % sp)
    seen = set()
    for r in sorted(rows, key=lambda q: q["y"]):
        if r["y"] in seen: continue
        seen.add(r["y"])
        Ry = abs(B.weights(1j * sp * r["y"])["R"])
        T.append("| %g | %s | %s | %s | %s | %s | %s | %s | %s |" % (r["y"], f(r.get("CFL_ac"), 3), r["status"], f(r["ratio_mean_steps6-20"], 5),
                 f(r["pred_companion_ratio_mean_steps6-20"], 5), f(float(Ry), 5), f(r["inner_its_per_pass_mean"], 3), f(r["passes_mean"], 3), r["capped_steps"]))
open(os.path.join(R, "tables_E.md"), "w").write("\n".join(T) + "\n")
print("\n".join(T))
