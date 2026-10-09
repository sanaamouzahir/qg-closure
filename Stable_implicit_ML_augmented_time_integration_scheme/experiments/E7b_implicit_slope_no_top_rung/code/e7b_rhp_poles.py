"""E7b: first pole of the checked step on the POSITIVE real z_N axis (physically growing modes), per W_d variant:
smallest p > 0 with 1 - W_{n+1}(z_L) p - W_d(z_L) p (z_L + p) = 0; today's step: p = 1/W_{n+1}(z_L).
Writes results/e7b_rhp_poles.json."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import e7b_core as K
from e7b_run import NUMS, RES
out = {}
for s in ("refitA", "optB", "exact", "runWd"):
    out[s] = {}
    for zL in (0.0, -5.0, -11.0, -22.0, -34.0, -50.0, -100.0):
        w1, wd = [float(np.ravel(v)[0]) for v in K.weights_over_E(s, np.array([zL]), NUMS)]
        r = np.roots([-wd, -w1 - wd * zL, 1.0])      # -wd p^2 + (-w1 - wd zL) p + 1 = 0
        pos = sorted(float(x.real) for x in r if abs(x.imag) < 1e-12 and x.real > 0)
        out[s]["%g" % zL] = {"W_{n+1}": w1, "W_d": wd, "first_positive_pole_p": pos[0] if pos else None,
                             "today_pole_1/W_{n+1}": 1 / w1}
json.dump(out, open(os.path.join(RES, "e7b_rhp_poles.json"), "w"), indent=1)
for s, d in out.items():
    print(s, {k: (None if v["first_positive_pole_p"] is None else round(v["first_positive_pole_p"], 3)) for k, v in d.items()})
print("today", {k: round(v["today_pole_1/W_{n+1}"], 2) for k, v in out["exact"].items()})
# every admissible degree-4 c4 (c4 < c4_crit): first positive pole at z_L = -22, -50, -100
Wj = json.load(open(os.path.join(RES, "e7b_weights.json")))
cr = [float(c) for c in Wj["running_Wd_numerator"]]; c4c = float(Wj["c4_critical"])
deg4 = {}
for c4 in (c4c * 1.0001, c4c * 1.5, -1e-3, -59 / 50000, -2e-3, -5e-3):
    nums = tuple(cr) + (c4,); row = {}
    for zL in (-11.0, -22.0, -50.0, -100.0):
        E = K.pv(K.W.ECO, zL); w1 = K.pv(K.W.WNP1, zL) / E; wd = K.pv(nums, zL) / E
        r = np.roots([-wd, -w1 - wd * zL, 1.0]); pos = sorted(float(x.real) for x in r if abs(x.imag) < 1e-12 and x.real > 0)
        row["%g" % zL] = round(pos[0], 3) if pos else None
    deg4["%.6g" % c4] = row
out["degree4_c4_sweep_first_positive_pole"] = deg4
json.dump(out, open(os.path.join(RES, "e7b_rhp_poles.json"), "w"), indent=1)
print(deg4)
