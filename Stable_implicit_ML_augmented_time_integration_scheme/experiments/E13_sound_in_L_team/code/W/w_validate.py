"""PART_W: validate the vectorised all-bin evaluator (w_lin.allbin) against PART_C's c1_linear outputs (relaxed, B)
on every (Mach, y) row: rho_allK, rho_all (K-free), mu_min.  Writes results/W/validate_allbin.json."""
import json, os, time
import numpy as np
import w_lin as WL
t0 = time.time()
sym = WL.build_symbols()
print("symbols", round(time.time() - t0, 1), "s")
out = {}
for name, fn in (("relaxed", "c1_linear_relaxed.json"), ("B", "c1_linear_B.json")):
    ref = json.load(open(os.path.join(WL.E13, "results", "C", fn)))
    ws = WL.load_set(name)
    WL.assert_set(ws, need_q0=(name == "B"))
    dev = {"rho_allK": 0.0, "rho_all": 0.0, "mu_min": 0.0}
    for im, Ma in enumerate(WL.MACHS_ALL):
        rows = ref["per_Mach"][str(Ma)]["rows"]
        ys = np.array([r["y"] for r in rows])
        oK = WL.allbin(ws, sym, ys, [im], withK=True)
        o0 = WL.allbin(ws, sym, ys, [im], withK=False, want_mu=False)
        dev["rho_allK"] = max(dev["rho_allK"], float(np.max(np.abs(oK["rho"][0] - [r["rho_allK"] for r in rows]))))
        dev["rho_all"] = max(dev["rho_all"], float(np.max(np.abs(o0["rho"][0] - [r["rho_all"] for r in rows]))))
        dev["mu_min"] = max(dev["mu_min"], float(np.max(np.abs(oK["mu"][0] - [r["mu_min"] for r in rows]))))
    out[name] = dev
    print(name, dev, "q", WL.q_coeffs(ws).tolist())
out["wall_s"] = time.time() - t0
WL.dump("validate_allbin.json", out)
