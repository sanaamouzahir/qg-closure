"""spv_report.py -- the validation verdict of the smooth positivity treatment (no jax; numpy for the saved states).
Pass rules = ../PLAN.md section 5 (fixed before the run).  Writes OUT/md/SMOOTH_POSITIVITY.md and OUT/md/verdict.json.
    python -B spv_report.py --out OUT
Exit 0 PASS; 1 FAIL or incomplete."""
import argparse
import json
import math
import os
import sys

CASES = ("H1_64", "Q1a_64")
WORDS = {"H1_64": "strong heater 64³", "Q1a_64": "weak heater 64³"}
PASS_ARMS = ("soft_sp", "lf0_sp")
MARCH_ARMS = ("soft_prod", "soft_sp", "lf0_sp", "soft_sp25", "soft_sp100")
POS_ARMS = ("soft_prod", "lf0_prod", "soft_sp", "lf0_sp", "soft_sp100")
LADDER_ARMS = ("soft_sp", "lf0_sp")
PAIRS = {"soft_sp": "soft_prod", "lf0_sp": "lf0_prod", "soft_sp100": "soft_prod"}
F_MIN, M_MIN, RK3_MIN = 4.5, 3.5, 2.8
ARM_WORDS = {"soft_prod": "smooth wave speed + production limiter", "lf0_prod": "frozen α₀ + production limiter",
             "soft_sp": "smooth wave speed + smooth positivity σ 0.5", "lf0_sp": "frozen α₀ + smooth positivity σ 0.5",
             "soft_sp25": "smooth wave speed + smooth positivity σ 0.25",
             "soft_sp100": "smooth wave speed + smooth positivity σ 1"}


def load(p):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def g(x, f="%.3g"):
    return "–" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f % x


def pair_slope(rows, floor, ok):
    """the slope over the two LARGEST dt whose scheme-norm error is above the floor (rows: dt_over_h, err)"""
    pts = sorted([(r["dt_over_h"], r["err"]["scheme"]) for r in rows if ok(r) and (r.get("err") or {}).get("scheme")
                  and math.isfinite(r["err"]["scheme"]) and r["err"]["scheme"] > floor])
    if len(pts) < 2:
        return None, pts
    (m1, e1), (m2, e2) = pts[-2], pts[-1]
    return math.log(e2 / e1) / math.log(m2 / m1), pts


def order_of(h):
    """(formula, member, rk3) slopes: LS of ol.summarize when it has >= 3 points, else the largest-dt pair slope"""
    s = h.get("summary") or {}
    floor = (s.get("floor") or {}).get("err_floor_used") or 0.0
    floored = (s.get("floor") or {}).get("smallest_dt_formula_floored")
    mins = min([r["dt_over_h"] for r in h.get("marches", []) if r["kind"] == "formula"] or [0])

    def okf(r):
        return (r["kind"] == "formula" and r.get("status") == "ok" and not r.get("n_subfb")
                and not (r["dt_over_h"] == mins and floored is not False))

    def okm(r):
        return r["kind"] == "member" and r.get("status") == "ok"
    res = {}
    for key, ls, rows, ok in (("formula", (s.get("march_formula") or {}).get("scheme"), h.get("marches", []), okf),
                              ("member", (s.get("march_member") or {}).get("scheme"), h.get("marches", []), okm),
                              ("rk3", (s.get("rk3") or {}).get("scheme"), h.get("rk3", []), lambda r: True)):
        ps, pts = pair_slope(rows, floor, ok)
        res[key] = dict(ls=ls, pair=ps, used=ls if ls is not None else ps, how="LS" if ls is not None else "pair",
                        points=pts)
    res["floor"] = floor
    res["errors"] = {"formula": [(r["dt_over_h"], (r.get("err") or {}).get("scheme"), r.get("status"), r.get("n_subfb"))
                                 for r in h.get("marches", []) if r["kind"] == "formula"],
                     "member": [(r["dt_over_h"], (r.get("err") or {}).get("scheme")) for r in h.get("marches", [])
                                if r["kind"] == "member"],
                     "rk3": [(r["dt_over_h"], (r.get("err") or {}).get("scheme")) for r in h.get("rk3", [])]}
    ends = [(r.get("err") or {}).get("end_state") for r in h.get("marches", []) + h.get("rk3", [])]
    res["end_states_positive"] = bool(ends) and all(e and e.get("finite") and e.get("rho_min", -1) > 0
                                                    and e.get("p_min", -1) > 0 for e in ends)
    res["n_end_states"] = len(ends)
    return res


def state_diff(a, b, gamma, np):
    """rel l2 per field and of T = p / (rho R) (R cancels) between two conserved states"""
    out = {}
    for i, n in enumerate(("rho", "rho_u", "rho_v", "rho_w", "E")):
        out[n] = float(np.linalg.norm(a[i] - b[i]) / np.linalg.norm(b[i]))

    def T(u):
        p = (gamma - 1.0) * (u[4] - 0.5 * np.sum(u[1:4] ** 2, axis=0) / u[0])
        return p / u[0]
    ta, tb = T(a), T(b)
    out["T"] = float(np.linalg.norm(ta - tb) / np.linalg.norm(tb))
    out["T_max_abs_rel"] = float(np.max(np.abs(ta - tb)) / np.max(np.abs(tb)))
    out["all"] = float(np.linalg.norm(a - b) / np.linalg.norm(b))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import numpy as np
    O = a.out
    fails, missing = [], []
    V = dict(cases={})
    L = ["# Smooth positivity treatment on the heaters: validation (rules: PLAN.md section 5, fixed before the run)", ""]
    for c in CASES:
        cv = V["cases"][c] = dict(order={}, pos={}, ladder={}, aux={}, change={})
        for arm in MARCH_ARMS:
            h = load(os.path.join(O, "march", arm, "json", "h3_%s_smooth.json" % c))
            if not (h and h.get("complete")):
                missing.append("order %s %s" % (c, arm))
                continue
            cv["order"][arm] = order_of(h)
        for arm in POS_ARMS:
            p = load(os.path.join(O, "pos", "json", "pos_%s_%s.json" % (c, arm)))
            if not (p and p.get("complete")):
                missing.append("positivity %s %s" % (c, arm))
                continue
            cv["pos"][arm] = {k: p.get(k) for k in ("all_positive", "rho_min", "p_min", "max_interp_count",
                                                    "max_flux_limiter_sum", "first_bad", "wall_s", "total_h",
                                                    "vs_stored_production_at_window")}
            cv["pos"][arm]["n_states"] = len(p.get("series") or [])
        for arm in LADDER_ARMS:
            d = load(os.path.join(O, "ladder", "json", "ladder_%s_%s.json" % (c, arm)))
            if not (d and d.get("complete")):
                missing.append("ladder %s %s" % (c, arm))
                continue
            cv["ladder"][arm] = {k: d.get(k) for k in ("status", "t_end_over_h", "halvings", "end_state",
                                                       "all_steps_positive", "error", "wall_s", "dt_over_h",
                                                       "err_vs_stored_production")}
            cv["ladder"][arm]["n_steps"] = len(d.get("steps") or [])
        for fl in ("soft", "lf0"):
            x = load(os.path.join(O, "aux", "json", "aux_%s_%s.json" % (c, fl)))
            if x and x.get("complete"):
                cv["aux"][fl] = x
            else:
                missing.append("aux %s %s" % (c, fl))
        wd = os.path.join(O, "pos", "work")
        win = {"H1_64": 3393, "Q1a_64": 1010}[c]
        for arm, base in PAIRS.items():
            pa, pb = (os.path.join(wd, "%s_%s_c%06d.npy" % (c, x, win)) for x in (arm, base))
            pz = os.path.join(wd, "planes_%s_%s.npz" % (c, arm))
            if os.path.exists(pa) and os.path.exists(pb) and os.path.exists(pz):
                gam = float(np.load(pz)["gas"][0])
                cv["change"][arm] = dict(vs=base, **state_diff(np.load(pa), np.load(pb), gam, np))
        # rules
        for arm in PASS_ARMS:
            o, p, d = cv["order"].get(arm), cv["pos"].get(arm), cv["ladder"].get(arm)
            if not (o and p and d):
                fails.append("%s %s: incomplete (no verdict)" % (c, arm))
                continue
            if not p["all_positive"]:
                fails.append("rule 1 %s %s: positivity run NOT finite / positive (first bad %s)" % (c, arm, p["first_bad"]))
            if p["max_flux_limiter_sum"] and p["max_flux_limiter_sum"] > 0:
                fails.append("rule 1 %s %s: the flux limiter fires (max sum %g)" % (c, arm, p["max_flux_limiter_sum"]))
            if not o["end_states_positive"]:
                fails.append("rule 1 %s %s: an order-run end state is not finite / positive" % (c, arm))
            win_ = {"H1_64": 3393, "Q1a_64": 1010}[c]
            if (not d.get("all_steps_positive") or d.get("error") or d.get("status") not in ("ok", "ok_halved")
                    or d.get("t_end_over_h") is None or abs(d["t_end_over_h"] - win_) > 1e-6 * win_):
                fails.append("rule 1 %s %s: the ladder run (N 8) did not reach the window positive at every step (status %s, t_end/h %s, error %s)" % (c, arm, d.get("status"), d.get("t_end_over_h"), d.get("error")))
            fo, mo, ro = o["formula"]["used"], o["member"]["used"], o["rk3"]["used"]
            if fo is None or fo < F_MIN:
                fails.append("rule 2 %s %s: formula order %s (%s) < %g" % (c, arm, g(fo, "%.2f"), o["formula"]["how"], F_MIN))
            if mo is None or mo < M_MIN:
                fails.append("rule 2 %s %s: member order %s (%s) < %g" % (c, arm, g(mo, "%.2f"), o["member"]["how"], M_MIN))
            if ro is None or ro < RK3_MIN:
                fails.append("rule 4 %s %s: RK3 order %s (%s) < %g" % (c, arm, g(ro, "%.2f"), o["rk3"]["how"], RK3_MIN))
    verdict = "PASS" if not fails else ("INCOMPLETE" if all("incomplete" in f for f in fails) else "FAIL")
    V.update(verdict=verdict, fails=fails, missing=missing)
    L += ["**Verdict: %s.**" % verdict, ""]
    L += ["- %s" % f for f in fails] or ["- every rule met."]
    L += ["", "## Orders (scheme norm; LS over the usable points, or the largest-Δt pair when fewer than 3)", "",
          "| case | arm | formula | member | RK3 | floor | formula errors (Δt/h: e) | end states positive |",
          "|---|---|---|---|---|---|---|---|"]
    for c in CASES:
        for arm in MARCH_ARMS:
            o = V["cases"][c]["order"].get(arm)
            if not o:
                L.append("| %s | %s | not recorded | | | | | |" % (WORDS[c], ARM_WORDS[arm]))
                continue
            ff = lambda k: "%s (%s; LS %s, pair %s)" % (g(o[k]["used"], "%.2f"), o[k]["how"], g(o[k]["ls"], "%.2f"),  # noqa: E731
                                                       g(o[k]["pair"], "%.2f"))
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s (%d) |" % (
                WORDS[c], ARM_WORDS[arm], ff("formula"), ff("member"), ff("rk3"), g(o["floor"]),
                ", ".join("%g: %s" % (m, g(e)) for m, e, _s, _n in o["errors"]["formula"]),
                o["end_states_positive"], o["n_end_states"]))
    L += ["", "## Positivity over the whole window (RK3 h_RK3/4 from the stored u0, 48 + window h_RK3, every h_RK3)", "",
          "| case | arm | states | all finite, ρ, p > 0 | min ρ | min p | max faces θ<1 / limited | max flux-limiter sum | "
          "vs stored production at c = window (rel l2) |", "|---|---|---|---|---|---|---|---|---|"]
    for c in CASES:
        for arm in POS_ARMS:
            p = V["cases"][c]["pos"].get(arm)
            if not p:
                L.append("| %s | %s | not recorded | | | | | | |" % (WORDS[c], ARM_WORDS[arm]))
                continue
            vs = p.get("vs_stored_production_at_window") or {}
            L.append("| %s | %s | %d | %s | %s | %s | %s | %s | %s |" % (
                WORDS[c], ARM_WORDS[arm], p["n_states"], p["all_positive"], g(p["rho_min"]), g(p["p_min"]),
                g(p["max_interp_count"], "%g"), g(p["max_flux_limiter_sum"], "%g"), g(vs.get("rel_l2"))))
    L += ["", "## Plain Picard (g10 options, halves) over the whole window at N 8", "",
          "| case | arm | status | steps | halvings | all steps positive | error vs stored production (scheme) | wall s |",
          "|---|---|---|---|---|---|---|---|"]
    for c in CASES:
        for arm in LADDER_ARMS:
            d = V["cases"][c]["ladder"].get(arm)
            if not d:
                L.append("| %s | %s | not recorded | | | | | |" % (WORDS[c], ARM_WORDS[arm]))
                continue
            L.append("| %s | %s | %s | %d | %s | %s | %s | %.0f |" % (
                WORDS[c], ARM_WORDS[arm], d.get("status") or d.get("error"), d["n_steps"], d.get("halvings"),
                d.get("all_steps_positive"), g((d.get("err_vs_stored_production") or {}).get("scheme")),
                d.get("wall_s") or 0))
    L += ["", "## Size of the change (state at c = window, same start, same flux; rel l2)", "",
          "| case | arm | vs | ρ | ρu | ρv | ρw | E | T | max abs ΔT / max T |", "|---|---|---|---|---|---|---|---|---|---|"]
    for c in CASES:
        for arm, ch in V["cases"][c]["change"].items():
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                WORDS[c], ARM_WORDS[arm], ARM_WORDS[ch["vs"]], g(ch["rho"]), g(ch["rho_u"]), g(ch["rho_v"]),
                g(ch["rho_w"]), g(ch["E"]), g(ch["T"]), g(ch["T_max_abs_rel"])))
    L += ["", "## Faces and smoothness at the stored states (aux)", "",
          "Smoothness of f along u(λ) = u_100 + λ (u_108 − u_100): max third difference at spacings h = 1/512 … 8/512; "
          "the ratio max(h) / max(2h) tends to 1 for a smooth f as h shrinks, ~8 (and growing) for a jump.", ""]
    for c in CASES:
        for fl, x in V["cases"][c]["aux"].items():
            L.append("- %s, %s flux: %d face values; production: %s; faces by min margin below threshold (c 0 / c 100): "
                     "%s." % (WORDS[c], fl, x.get("n_face_values", 0), json.dumps(x.get("production")),
                              json.dumps(x.get("census_faces_min_margin_below"))))
            L.append("  - line, production: ratios %s" % json.dumps(x["line_production"]["ratio_h_over_2h"]))
            for sk, r in sorted((x.get("sp") or {}).items()):
                L.append("  - σ %s: rel change of f at c 0 / c 100: %s / %s; faces θ<1 at c 100: %s; line ratios %s" % (
                    sk, g(r["c0"]["rel_change_of_f"]), g(r["c100"]["rel_change_of_f"]), g(r["c100"]["count_theta_lt_1"], "%g"),
                    json.dumps(r["line"]["ratio_h_over_2h"])))
    if missing:
        L += ["", "Missing records: %s" % ", ".join(missing)]
    os.makedirs(os.path.join(O, "md"), exist_ok=True)
    with open(os.path.join(O, "md", "SMOOTH_POSITIVITY.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(O, "md", "verdict.json"), "w") as fh:
        json.dump(V, fh, indent=1, default=str)
    print("[spv_report] verdict %s; %d failure(s); %d missing" % (verdict, len(fails), len(missing)))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
