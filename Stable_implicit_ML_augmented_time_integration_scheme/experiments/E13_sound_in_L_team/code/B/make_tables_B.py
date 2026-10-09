"""E13 PART_B: markdown tables of the ruled-rule baseline (results/B/cells_<form>_<norm>_base.json,
order_<prob>_<form>_<norm>_base.json) next to the old production rule S0 on the same code, and against E9 Part F
(read-only).  Separate columns: steps accepted by the 1e-6 clause, by the floor clause, at the pass cap; accepted steps
with any capped pass (pass cap or inner cap); steps failed by the rule.
Usage: PYTHONIOENCODING=utf-8 python make_tables_B.py > results/B/tables_base.md"""
import json
import os

E13 = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RES = os.path.join(E13, "results", "B")
E9F = os.path.join(os.path.dirname(E13), "E9_sound_in_L", "results", "partF")
CELLS = ["rest_y0.35", "rest_y1", "rest_y2", "rest_y3.5", "rest_y7", "rest_y18", "flow_y1", "flow_y2", "flow_y3.5",
         "spot_c0.5", "spot_c1", "spot_c2"]
DESC = {"rest_y0.35": "wave at rest, y = 0.35", "rest_y1": "wave at rest, y = 1", "rest_y2": "wave at rest, y = 2",
        "rest_y3.5": "wave at rest, y = 3.5", "rest_y7": "wave at rest, y = 7", "rest_y18": "wave at rest, y = 18",
        "flow_y1": "against Mach 0.3, y = 1", "flow_y2": "against Mach 0.3, y = 2",
        "flow_y3.5": "against Mach 0.3, y = 3.5", "spot_c0.5": "entropy spot, conv. CFL 0.5",
        "spot_c1": "entropy spot, conv. CFL 1", "spot_c2": "entropy spot, conv. CFL 2"}
FORMS = {"frozen_un": "frozen at u_n", "lin_uP": "linearised about u^P", "full": "full residual"}
NORMS = {"floor": "floored norm", "prod": "production norm"}
E9COMBO = {("full", "prod"): "fd1e-7", ("full", "floor"): "fd1e-7+floor", ("frozen_un", "prod"): "G-wn",
           ("frozen_un", "floor"): "G-wn+floor", ("lin_uP", "prod"): "G-lin", ("lin_uP", "floor"): "G-lin+floor"}


def g(x, f="%.1e"):
    return "–" if x is None else f % x


def kinds(k):
    rel = k.get("S0_rel1e-6", 0)
    fl = k.get("S0fix_10x_floor", 0) + k.get("S0_10x_floor", 0)
    cap = k.get("cap_accept", 0)
    fail = k.get("FAIL_floor>1e-3", 0)
    nonf = k.get("nonfinite", 0)
    known = rel + fl + cap + fail + nonf
    assert known == sum(k.values()), k          # every stop kind is classified (no silent new kind)
    return rel, fl, cap, fail, nonf


def outcome(st, rec=None):
    if st == "ok":
        return "20 steps"
    if st.startswith("FAILED"):
        x = rec["steps"][-1] if rec else None
        step = st.split("step ")[1].split(" ")[0]
        return "**rule FAIL at step %s**%s" % (step, " (pass %d, floor ‖G‖/‖G0‖ %.1e)" % (
            x["passes"], x["G_over_G0"]) if x else "")
    return st.replace("nonfinite", "non-finite")


def rat(s):
    if "ratio_mean_6_end" in s:
        return "%.5f (%.5f)" % (s["ratio_mean_6_end"], s["pred_ratio_mean_6_end"])
    if "rho_err_rel" in s:
        return "ρ err %.1e" % s["rho_err_rel"]
    return "–"


L = []
tot = {}
for norm in ("floor", "prod"):
    L.append("\n### Cells, %s\n" % NORMS[norm])
    for form in ("frozen_un", "lin_uP", "full"):
        p = os.path.join(RES, "cells_%s_%s_base.json" % (form, norm))
        if not os.path.exists(p):
            L.append("\n#### %s, %s: not yet run\n" % (FORMS[form], NORMS[norm]))
            continue
        res = json.load(open(p))["cells"]
        e9p = os.path.join(E9F, "run_%s.json" % E9COMBO[(form, norm)])
        e9 = json.load(open(e9p))["cells"] if os.path.exists(e9p) else {}
        L.append("\n#### %s, %s\n" % (FORMS[form], NORMS[norm]))
        L.append("Ruled rule:\n")
        L.append("| cell | acoustic CFL | outcome | steps accepted | by 1e-6 | by floor | at pass cap | accepted with a capped pass | failed by rule | max accepted ‖G‖/‖G0‖ "
                 "| ratio (prediction) or ρ error | scheme err, last accepted step | f-equiv. per step | inner its per step | PASS |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        L2 = ["\nOld production rule S0 on the same code and histories, and E9 Part F (old rule):\n",
              "| cell | S0 outcome | by 1e-6 | by floor | at pass cap | capped | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | S0 PASS | E9 Part F: PASS, status |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        npass = {"R": 0, "S0": 0, "E9": 0}
        for c in CELLS:
            if c not in res:
                L.append("| %s | not run |" % DESC[c])
                continue
            cr = res[c]
            R, S = cr["summary"]["R"], cr["summary"]["S0"]
            rr, ss = kinds(R["kinds"]), kinds(S["kinds"])
            assert rr[0] + rr[1] + rr[2] == R["steps_completed"], (form, norm, c)
            e = e9.get(c, {})
            npass["R"] += bool(R["PASS_E9"]); npass["S0"] += bool(S["PASS_E9"]); npass["E9"] += bool(e.get("PASS"))
            L.append("| %s | %.2f | %s | %d | %d | %d | %d | %d | %s | %s | %s | %s | %s | %s | %s |" % (
                DESC[c], cr["CFL_ac"], outcome(R["status"], cr["records"]["R"]), R["steps_completed"], rr[0], rr[1],
                rr[2], R["capped_accepted"], ("1 (step %s)" % R["status"].split("step ")[1].split(" ")[0]) if rr[3] else "0",
                g(R["max_G_over_G0"]), rat(R), g(R["scheme_err_final"]), g(R["nf_per_step"], "%.0f"),
                g(R["inner_per_step"], "%.0f"), "pass" if R["PASS_E9"] else "fail"))
            L2.append("| %s | %s | %d | %d | %d | %d | %s | %s | %s | %s, %s |" % (
                DESC[c], outcome(S["status"]), ss[0], ss[1], ss[2], S["capped_accepted"], g(S["max_G_over_G0"]),
                rat(S), "pass" if S["PASS_E9"] else "fail", "pass" if e.get("PASS") else "fail",
                str(e.get("status", "–"))[:30]))
        L.extend(L2)
        tot[(form, norm)] = npass
        L.append("\nPASS counts (of 12; criterion of E9 Part F: 20 finite steps, no capped step, wave ratio within 2%% of "
                 "the prediction): ruled rule %d, old S0 here %d, E9 Part F %d.\n" % (npass["R"], npass["S0"], npass["E9"]))

L.append("\n### Smooth order problems (production tolerances; global error at T = 64h vs RK3 CFL 0.1)\n")
for norm in ("floor", "prod"):
    for prob in ("wave", "spot"):
        L.append("\n#### %s, %s\n" % ("sound wave (2 wavelengths, amplitude 1e-2, N = 64)" if prob == "wave" else
                                      "entropy spot (amplitude 0.2, width 0.05, Mach 0.3, N = 128)", NORMS[norm]))
        L.append("| form | M | Δt | steps | ruled: outcome | accepted | by 1e-6 | by floor | at pass cap | failed by rule | max accepted ‖G‖/‖G0‖ "
                 "| global err | f-equiv/step | old S0: outcome | S0 global err | S0 1e-6/floor/cap | S0 max ‖G‖/‖G0‖ |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for form in ("frozen_un", "lin_uP", "full"):
            p = os.path.join(RES, "order_%s_%s_%s_base.json" % (prob, form, norm))
            if not os.path.exists(p):
                L.append("| %s | not yet run |" % FORMS[form])
                continue
            rows = json.load(open(p))["rows"]
            for M in ("1", "2", "4", "8"):
                if M not in rows:
                    L.append("| %s | %s | not yet run |" % (FORMS[form], M))
                    continue
                R, S = rows[M]["rules"]["R"], rows[M]["rules"]["S0"]
                rr, ss = kinds(R["kinds"]), kinds(S["kinds"])
                L.append("| %s | %s | %.3e | %d | %s | %d | %d | %d | %d | %s | %s | %s | %s | %s | %s | %d/%d/%d | %s |" % (
                    FORMS[form], M, rows[M]["dt"], rows[M]["steps"],
                    outcome(R["status"]).replace("20 steps", "ok"), R["steps_completed"], rr[0], rr[1], rr[2],
                    ("1 (step %s)" % R["status"].split("step ")[1].split(" ")[0]) if rr[3] else "0",
                    g(R["max_G_over_G0"]), g(R["global_err"], "%.3e"), g(R["nf_per_step"], "%.0f"),
                    outcome(S["status"]).replace("20 steps", "ok"), g(S["global_err"], "%.3e"), ss[0], ss[1], ss[2],
                    g(S["max_G_over_G0"])))
print("\n".join(L))

# ---- classify_fail: one row per ruled-rule failure (results/B/classify_fail.json, written by classify_fail.py)
cf = json.load(open(os.path.join(RES, "classify_fail.json")))
C = ["\n### Every ruled-rule failure and what old S0 did on the same history\n",
     "Population: the %d marches (of %d) in which the ruled rule failed a step; the other %d are step-for-step identical "
     "to old S0 (asserted in classify_fail.py).\n" % (cf["n_rfail"], cf["n_rfail"] + cf["n_identical"], cf["n_identical"]),
     "| residual form | norm | cell | ruled rule fails at step | at pass | stall floor ‖G‖/‖G0‖ | old S0 at that step | old S0 afterwards | old S0 max accepted ‖G‖/‖G0‖ |",
     "|---|---|---|---|---|---|---|---|---|"]
for r in cf["fails"]:
    s0 = r["S0_at_that_step"]
    C.append("| %s | %s | %s | %d | %d | %.1e | %s | %s | %s |" % (
        FORMS[r["form"]], NORMS[r["norm"]], DESC[r["cell"]], r["R_fail_step"], r["R_fail_pass"], r["R_fail_G_over_G0"],
        "–" if s0 is None else "%s, %.1e" % (s0["kind"].replace("S0_10x_floor", "floor accept").replace("cap_accept", "pass-cap accept"),
                                            s0["G_over_G0"]),
        r["S0_outcome"], g(r["S0_max_G_over_G0"])))
print("\n".join(C))
