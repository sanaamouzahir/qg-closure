"""X4 item (h): compare our exact-rounded rHEM2 / rHEM1 numerators and EW_omega with inputs/novelty/hem_coefficients.py,
(1) called with the full-precision locked E (pe_pfloor.json) and (2) with its default E_LOCKED (a 6-digit rounding).
Downloaded module imported read-only (defines functions only). Run: python -I x4_h_compare.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x4_exact as X
sys.path.append(X.INPUTS)
import hem_coefficients as H
C2 = json.load(open(os.path.join(X.NUM, "coef", "rHEM2_locked_E_numerators_v1.json")))
C1 = json.load(open(os.path.join(X.NUM, "coef", "rHEM1_locked_E_numerators_v1.json")))
CW = json.load(open(os.path.join(X.NUM, "coef", "rHEM2_estimator_EWomega_v1.json")))
Efull = X.locked_set()["E"]
m2 = {"P": "P", "EW1": "W1", "EW0": "W0", "EWm": "Wm", "EWd": "Wd"}
m1 = {"P": "P", "EW1": "W1", "EW0": "W0", "EWd0": "Wd0", "EWd1": "Wd1"}
def md(a, b):
    n = max(len(a), len(b)); a = list(a) + [0.0] * (n - len(a)); b = list(b) + [0.0] * (n - len(b))
    return max(abs(x - y) for x, y in zip(a, b))
out = {"hem_coefficients_sha256": X.sha256_file(os.path.join(X.INPUTS, "hem_coefficients.py")),
       "E_LOCKED_in_module": H.E_LOCKED, "E_LOCKED_vs_pe_pfloor_maxabs": md(H.E_LOCKED, Efull)}
for tag, E in (("full_locked_E", Efull), ("module_default_E_LOCKED", H.E_LOCKED)):
    t = H.two_step(list(E)); o = H.one_step(list(E)); w = H.estimator(list(E), t)
    out[tag] = {"two_step_maxdiff": {k: md(t[k], C2[v]) for k, v in m2.items()},
                "one_step_maxdiff": {k: md(o[k], C1[v]) for k, v in m1.items()},
                "estimator_maxdiff": md(w, CW["EW_om"])}
    out[tag]["two_step_overall"] = max(out[tag]["two_step_maxdiff"].values())
    out[tag]["one_step_overall"] = max(out[tag]["one_step_maxdiff"].values())
# exactness defect of the module-default set against the PRODUCTION E (what a mixed deployment would see)
import x4_ab_numerators as AB
t = H.two_step()
S = {v: t[k] for k, v in m2.items()}
out["module_default_numerators_with_production_E_exactness_defect"] = AB.exactness_defect(Efull, S)
out["module_default_numerators_with_module_E_exactness_defect"] = AB.exactness_defect(H.E_LOCKED, S)
json.dump(out, open(os.path.join(X.NUM, "out", "x4_h_compare.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
