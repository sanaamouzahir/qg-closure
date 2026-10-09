"""E10 report tables (pure python + numpy, no jax: safe anywhere).
    python e10_tables.py --entries ../results/entries --out ../report/E10_tables.md
    python e10_tables.py --toy ../results/toy/e10_toy_M20.json --out ../results/toy/e10_toy_tables_M20.md
Tables: (1) gate, (2) variant x cell, (3) f floor of V-all, (4) item-6 statistics, (5) lag contraction per cell.
"""
import argparse
import glob
import json
import os

import numpy as np

CELL_LABEL = {"C|Q1a_128|x20|n10": "weak heater 128^3, 20x, 10 steps",
              "C|Q1a_128|x30|n10": "weak heater 128^3, 30x, 10 steps",
              "C|TGVr_64|x2|n10": "Taylor-Green 64^3, M = 2, 10 steps",
              "C|B2_64|x1|n10": "shocked blast 64^3, M = 1, 10 steps",
              "C|Q1a_128|x20|n50|best": "weak heater 128^3, 20x, 50 steps (B + best combination by the spec check)"}


def label(eid):
    if eid.startswith("X|Q1a_128|x20|n50|"):
        return "weak heater 128^3, 20x, 50 steps (B + error-relative winner %s)" % eid.split("|")[-1]
    return CELL_LABEL.get(eid, eid)


ERR_CHECK = 0.1          # error-relative check: |u - u_B| <= 0.1 x the baseline's one-step error (step 1)


def g(x, f="%.2e"):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "NO"
    if isinstance(x, (int, np.integer)):
        return "%d" % x
    try:
        return f % x
    except TypeError:
        return str(x)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def mx(xs):
    xs = [x for x in xs if x is not None]
    return float(np.max(xs)) if xs else None


def recs_of(cell, v):
    return [s["B"] if v == "B" else s["runs"].get(v) for s in cell["steps"]]


def gate_table(G):
    L = ["## 1. Gate (weak heater 128^3, 20x, one step from the start history)", "",
         "Status: **%s**.  Rule: %s." % (G.get("status"), G.get("gate_rule")), "",
         "| check | value | threshold | result |", "|---|---|---|---|"]
    a = G.get("item1_relation_and_additivity") or {}
    ch = G.get("checks") or {}
    tau = G.get("tau_stop")
    L.append("| item 1: relation A z_j = (V H + C B) e_j, max over %d random columns (fresh FD products; repeats the "
             "same deterministic product, storage check only) | %s | 1e-12 | %s |"
             % (len(a.get("relation") or []), g(a.get("relation_max")), g(ch.get("item1_relation_le_1e-12"))))
    for x in a.get("additivity") or []:
        L.append("| item 1: additivity |A(Z y) - (A Z) y| / |(A Z) y|, y = %s | %s | reported | - |" % (x["y"], g(x["rel"])))
    v1 = (G.get("runs") or {}).get("V1", {})
    L.append("| item 1: V1 answer |u - u_B| / |u_B| vs 10 tau_stop (tau_stop = %s) | %s | %s | %s |"
             % (g(tau), g(v1.get("inv")), g(10 * tau if tau else None), g(ch.get("item1_V1_answer_le_10tau"))))
    for o in G.get("item2_identity_per_pass") or []:
        L.append("| item 2: identity, pass %s (right side %s): mismatch / |G^k| ; round-off floor | %s ; %s | 1e-10 "
                 "(pass 1 gates) | %s |" % (o["k"], o["rhs"], g(o.get("identity_mismatch_rel")),
                                            g(o.get("identity_roundoff_floor_rel")),
                                            g(ch.get("item2_identity_pass1_le_1e-10")) if o["k"] == 1 else "-"))
        L.append("| item 2: chord defect, pass %s: remainder N / |G^k| ; remainder Ndot / |G^k| | %s ; %s | reported | - |"
                 % (o["k"], g(o.get("remainder_N_rel")), g(o.get("remainder_Ndot_rel"))))
    L.append("| item 5: |G0_extrap - G0_true| / |G0_true| | %s | reported | - |" % g(G.get("item5_G0_extrap_rel_err")))
    zl = G.get("zL") or {}
    L.append("| z_L extreme (40-vector Arnoldi on dt L at u_n) | %s | - | - |" % g(zl.get("zL_extreme")))
    for route, p in (G.get("rho_lag_pred") or {}).items():
        L.append("| item 3: rho_lag predicted (|z_N| = %s, %s route): spec formula ; scalar model at z_L = 0 ; at z_L "
                 "extreme | %s ; %s ; %s | - | - |" % (g(p["zN_abs"], "%.3g"), route, g(p["spec_formula"]),
                                                         g(p["scalar_zL=0"]), g(p["scalar_zL=extreme"])))
    cm = G.get("contraction_measured") or {}
    for n in ("B", "V1", "V13", "V123", "V12"):
        if n in cm:
            L.append("| measured |G^{k+1}| / |G^k| per pass, %s | %s | - | - |" % (n, ", ".join(g(x) for x in cm[n])))
    L += ["", "One-step answer check of every variant at the gate cell:", "",
          "| variant | status | passes | n_f | |u - u_B| / |u_B| | spec check (10 tau) | |u - u_B| / |u_B - u^P| | "
          "consistent check (10 tau) |", "|---|---|---|---|---|---|---|---|"]
    for n, r in (G.get("runs") or {}).items():
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (n, r.get("status"), r.get("m_outer"), r.get("n_f"),
                                                                g(r.get("inv")), g(r.get("inv_pass")),
                                                                g(r.get("inv_over_corr")), g(r.get("inv_corr_pass"))))
    return L


def cell_rows(eid, cell, t_f_note=True):
    rows = []
    for v in cell["variants"]:
        rs = [r for r in recs_of(cell, v) if r is not None]
        ok = [r for r in rs if r.get("status") == "ok"]
        if not rs:
            continue
        fb = {k: mean([r["f_by_purpose"][k] for r in rs if r.get("f_by_purpose")]) for k in
              ("res_base", "res_slope", "prod1", "prod2", "refresh")}
        npp = [r.get("new_vectors_per_pass") for r in rs]
        Bs = recs_of(cell, "B")
        err1B = Bs[0].get("err") if Bs and Bs[0] else None
        dd = []
        for i, r in enumerate(recs_of(cell, v)):
            if r is None:
                continue
            if v == "B":
                dd.append(0.0)
            elif r.get("inv_over_corr") is not None and Bs[i] and Bs[i].get("dist_uP"):
                dd.append(r["inv_over_corr"] * Bs[i]["dist_uP"])
            else:
                dd.append(None)
        einv = [x / err1B if (x is not None and err1B) else None for x in dd]
        inv = [0.0] * len(rs) if v == "B" else [r.get("inv") for r in rs]
        invc = [0.0] * len(rs) if v == "B" else [r.get("inv_over_corr") for r in rs]
        rows.append({"cell": eid, "v": v, "n": len(rs), "n_ok": len(ok),
                     "n_capped": sum(1 for r in rs if r.get("capped")),
                     "n_f": mean([r.get("n_f") for r in rs]), "fb": fb, "n_f_diag": mean([r.get("n_f_diag") for r in rs]),
                     "n_L": mean([r.get("n_L") for r in rs]), "cg_solves": mean([r.get("cg_solves") for r in rs]),
                     "cg_its": mean([r.get("cg_its_total") for r in rs]), "orth": mean([r.get("orth_total") for r in rs]),
                     "t_tf": mean([r.get("t_step_over_tf") for r in rs]), "t_s": mean([r.get("t_step_s") for r in rs]),
                     "passes": mean([r.get("m_outer") for r in rs]), "passes_max": mx([r.get("m_outer") for r in rs]),
                     "new_tot": mean([r.get("new_vectors_total") for r in rs]), "npp_first": npp[0] if npp else None,
                     "npp_last": npp[-1] if npp else None, "n_true": mean([r.get("n_true_G") for r in rs]),
                     "cost": mean([r.get("cost_tf_counted") for r in rs]),
                     "inv_max": mx(inv), "inv_all": all(r.get("inv_pass", True) for r in rs) if v != "B" else True,
                     "invc_max": mx(invc), "invc_all": all(r.get("inv_corr_pass", True) for r in rs) if v != "B" else True,
                     "einv_max": mx(einv), "einv_all": all(x is not None and x <= ERR_CHECK for x in einv),
                     "err1": rs[0].get("err"), "err_end": rs[-1].get("err"),
                     "err_ratio_max": None if v == "B" else mx([r.get("err_ratio") for r in rs]),
                     "acc_fail": sum((r.get("accept_fail_after_linear_stop") or 0) for r in rs)})
    return rows


def variant_table(cells):
    L = ["## 2. Variant x cell (per-step means over the cell's steps unless stated; slope = FD, c = 1e-7)", "",
         "f split: residual base f(u^k) / residual slope f(u^k + e f^k) / first solver product / second solver product "
         "/ recycle refresh.  cost = n_f + 0.055 n_L + 0.012 n_Lk (E8 convention).  The answer check is |u - u_B| / |u_B| "
         "<= 10 tau_stop at EVERY step (spec); the correction-relative check divides by the step's correction |u_B - u^P| "
         "instead (same 10 tau_stop); the error-relative check (USER RULING 2026-10-06: this one decides pass/fail) requires |u - u_B| <= 0.1 x the baseline's one-step error "
         "against the reference (its step-1 error, from the same state), at every step.",
         "", "| cell | variant | steps ok/run | capped | f/step | f split | f diag | L/step | CG solves / its | orth "
         "vec | t_step / t_f | t_step s | passes mean / max | new Krylov per pass (step 1 ; last) | new total | true G "
         "evals | accept fails after linear stop | max |u - u_B| / |u_B| | spec check | max |u - u_B| / |u_B - u^P| | "
         "consistent check | max |u - u_B| / (B one-step error) | error-relative check (<= 0.1) | step-1 error (one-step) | "
         "final error | max err / err_B | cost (t_f) |",
         "|" + "---|" * 27]
    for eid, cell in cells.items():
        lab = label(eid)
        for r in cell_rows(eid, cell):
            fb = r["fb"]
            L.append("| %s | %s | %d/%d | %d | %s | %s | %s | %s | %s / %s | %s | %s | %s | %s / %s | %s ; %s | %s | %s | "
                     "%d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                         lab, r["v"], r["n_ok"], r["n"], r["n_capped"], g(r["n_f"], "%.1f"),
                         "/".join(g(fb[k], "%.1f") for k in ("res_base", "res_slope", "prod1", "prod2", "refresh")),
                         g(r["n_f_diag"], "%.1f"), g(r["n_L"], "%.0f"), g(r["cg_solves"], "%.0f"), g(r["cg_its"], "%.0f"),
                         g(r["orth"], "%.0f"), g(r["t_tf"], "%.1f"), g(r["t_s"], "%.3f"), g(r["passes"], "%.1f"),
                         g(r["passes_max"], "%.0f"), r["npp_first"], r["npp_last"], g(r["new_tot"], "%.1f"),
                         g(r["n_true"], "%.1f"), r["acc_fail"], g(r["inv_max"]), g(r["inv_all"]), g(r["invc_max"]),
                         g(r["invc_all"]), g(r["einv_max"]), g(r["einv_all"]), g(r["err1"]), g(r["err_end"]), g(r["err_ratio_max"], "%.3f"),
                         g(r["cost"], "%.1f")))
        add = None
        for s in cell["steps"]:
            a = (s["runs"].get("V1") or {}).get("additivity_check")
            if a:
                add = a
        if add:
            L.append("")
            L.append("%s: additivity of the stored relation at step 1 (V1, first cycle): actual y %s, max over actual + 3 "
                     "random y %s; relation max %s." % (lab, g(add.get("additivity_actual")), g(add.get("additivity_max")),
                                                       g(add.get("relation_max"))))
            L.append("")
    return L


def floor_table(cells):
    L = ["## 3. f floor of V-all", "",
         "n_tot = new Krylov vectors per step.  Arithmetic floor with items 1-2 (two FD products per vector, true G at "
         "pass 0 and at acceptance): 4 + 2 n_tot; with item 3 (one product per vector): 4 + n_tot (item 5 removes one "
         "more f at pass 0).  RK3 at the same time: 3M f per step.", "",
         "| cell | variant | f/step measured | n_tot | 4 + 2 n_tot | 4 + n_tot | refresh f | B f/step | RK3 3M |",
         "|---|---|---|---|---|---|---|---|---|"]
    for eid, cell in cells.items():
        rows = {r["v"]: r for r in cell_rows(eid, cell)}
        if "B" not in rows:
            continue
        for v, r in rows.items():
            if not (v.startswith("Vall") or ("n50" in eid and v != "B")):
                continue
            n = r["new_tot"] or 0.0
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                label(eid), v, g(r["n_f"], "%.1f"), g(n, "%.1f"), g(4 + 2 * n, "%.1f"), g(4 + n, "%.1f"),
                g(r["fb"]["refresh"], "%.1f"), g(rows["B"]["n_f"], "%.1f"), g(cell.get("rk3_cost_tf_per_step"), "%.0f")))
    return L


def item6_table(cells):
    L = ["## 4. Item 6 (measure only): acceptance on the cheap quantity |G~^m| + |remainder of the previous pass| vs "
         "on the true |G^m|", "",
         "| cell | variant | acceptance checks | differ | cheap accepts, true rejects | true accepts, cheap rejects | "
         "no previous remainder | true/cheap min / median / max |", "|---|---|---|---|---|---|---|---|"]
    for eid, cell in cells.items():
        for v in cell["variants"]:
            ch = []
            for r in recs_of(cell, v):
                if r and r.get("acceptance_checks"):
                    ch += r["acceptance_checks"]
            if not ch:
                continue
            ratios = [x["ratio_true_over_cheap"] for x in ch if x.get("ratio_true_over_cheap") is not None]
            L.append("| %s | %s | %d | %d | %d | %d | %d | %s / %s / %s |" % (
                label(eid), v, len(ch), sum(1 for x in ch if x["accept_true"] != x["accept_cheap"]),
                sum(1 for x in ch if x["accept_cheap"] and not x["accept_true"]),
                sum(1 for x in ch if x["accept_true"] and not x["accept_cheap"]),
                sum(1 for x in ch if x.get("rem_prev") is None),
                g(min(ratios)) if ratios else "-", g(float(np.median(ratios))) if ratios else "-",
                g(max(ratios)) if ratios else "-"))
    return L


def lag_table(cells):
    L = ["## 5. Item 3: measured contraction vs predicted rho_lag", "",
         "Measured: |G^{k+1}| / |G^k| between successive TRUE residuals (all of them for B and V1; for item-2 variants "
         "the counted true residuals, i.e. one per chord step).  Predicted: spec formula (|z_N|^2/8)/(1 + (29/48)|z_N|) "
         "and the scalar model |W_d(z_L) z_N (z_L + z_N)| / |E(z_L) - W_{n+1}(z_L) z_N| (max over the phase of z_N) "
         "at z_L = 0 and at the measured z_L extreme; |z_N| from the E8 gate Arnoldi x M.", "",
         "| cell | z_L extreme | route | |z_N| | spec formula | scalar z_L=0 | scalar z_L=ext | B median ratio | V12 median "
         "chord-step ratio | V123 median chord-step ratio | V123 passes mean vs V12 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for eid, cell in cells.items():
        def med(v, counted):
            xs = []
            for r in recs_of(cell, v):
                if not r:
                    continue
                gts = r.get("G_norms_true") or []
                xs += [b / a for a, b in zip(gts[:-1], gts[1:]) if a and b]
            return float(np.median(xs)) if xs else None
        rows = {r["v"]: r for r in cell_rows(eid, cell)}
        zl = (cell.get("zL") or {}).get("zL_extreme")
        for route, p in (cell.get("rho_lag_pred") or {"-": {}}).items():
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s vs %s |" % (
                label(eid), g(zl[0] if zl else None, "%.3g"), route, g(p.get("zN_abs"), "%.3g"),
                g(p.get("spec_formula")), g(p.get("scalar_zL=0")), g(p.get("scalar_zL=extreme")), g(med("B", 0)),
                g(med("V12", 1)), g(med("V123", 1)), g((rows.get("V123") or {}).get("passes"), "%.1f"),
                g((rows.get("V12") or {}).get("passes"), "%.1f")))
    return L


def best_table(cells):
    L = ["## 6. Best combination for the 50-step run, under each check", "",
         "Choice rule (as in the chain): among the reuse variants (not the baseline, not the one-tight-pass run) with "
         "status ok at every step of the weak-heater 20x 10-step cell and passing the named check at every step, the "
         "lowest mean counted cost.  The chain used the spec check; the user ruled (2026-10-06) that the error-relative "
         "check decides, and its winner gets its own 50-step entry if it differs.", "",
         "| check | chosen variant | its mean cost (t_f) | passing variants (mean cost) |", "|---|---|---|---|"]
    cell = cells.get("C|Q1a_128|x20|n10")
    if not cell:
        return L + ["| - | 20x cell not available | - | - |"]
    rows = [r for r in cell_rows("C|Q1a_128|x20|n10", cell) if r["v"] not in ("B", "P1")]
    for lab, key in (("spec (|u - u_B|/|u_B| <= 10 tau)", "inv_all"), ("correction-relative", "invc_all"),
                     ("error-relative (<= 0.1 one-step error) -- DECIDES", "einv_all")):
        ok = [r for r in rows if r[key] and r["n_ok"] == r["n"]]
        ok.sort(key=lambda r: r["cost"])
        L.append("| %s | %s | %s | %s |" % (lab, ok[0]["v"] if ok else "none", g(ok[0]["cost"], "%.1f") if ok else "-",
                                           ", ".join("%s (%.1f)" % (r["v"], r["cost"]) for r in ok) or "none"))
    return L


def cellgate_table(cells):
    L = ["## 7. Per-cell gate numbers (step 1 of each cell)", "",
         "Relation and additivity: first restart cycle of pass 1 of the item-1 variant at step 1 (fresh FD products).  "
         "Chord defect: |G(u^{k+1}) - [G(u^k) - A d]| / |G(u^k)| per pass of the item-1 variant, median and max over "
         "the cell.", "",
         "| cell | relation max | additivity, actual y | additivity, max (actual + 3 random) | item-1 chord defect "
         "median / max | baseline per-pass contraction median | items 1+2+3 chord-step contraction median | items 1+2 "
         "chord-step contraction median | rho_lag predicted (route: spec ; scalar z_L=0 ; scalar z_L=ext) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for eid, cell in cells.items():
        if not cell.get("steps"):
            continue
        add = None
        for s in cell["steps"]:
            a = (s["runs"].get("V1") or {}).get("additivity_check")
            if a:
                add = a
        cds = [o.get("chord_defect") for r in recs_of(cell, "V1") if r for o in r.get("outer", [])
               if o.get("chord_defect") is not None]

        def med_ratio(v):
            xs = []
            for r in recs_of(cell, v):
                if not r:
                    continue
                gts = r.get("G_norms_true") or []
                xs += [b / a for a, b in zip(gts[:-1], gts[1:]) if a and b]
            return float(np.median(xs)) if xs else None
        pr = "; ".join("%s: %s ; %s ; %s" % (k, g(p["spec_formula"]), g(p["scalar_zL=0"]), g(p["scalar_zL=extreme"]))
                       for k, p in (cell.get("rho_lag_pred") or {}).items()) or "-"
        L.append("| %s | %s | %s | %s | %s / %s | %s | %s | %s | %s |" % (
            label(eid), g((add or {}).get("relation_max")), g((add or {}).get("additivity_actual")),
            g((add or {}).get("additivity_max")), g(float(np.median(cds)) if cds else None), g(max(cds) if cds else None),
            g(med_ratio("B")), g(med_ratio("V123")), g(med_ratio("V12")), pr))
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries")
    ap.add_argument("--toy")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    G, cells = None, {}
    if a.toy:
        d = json.load(open(a.toy))
        G = d["gate"]
        cells = {"TOY (8^3 toy, M = %g, %d steps)" % (d["M"], d["steps"]): d["cell"]}
    else:
        for p in sorted(glob.glob(os.path.join(a.entries, "*.json"))):
            rec = json.load(open(p))
            eid, row = rec["entry_id"], rec["row"]
            if eid.startswith("G|"):
                G = row
            elif row.get("steps"):
                cells[eid] = row
            else:
                cells[eid + " (status %s)" % row.get("status")] = {"variants": [], "steps": []}
        order = list(CELL_LABEL)
        cells = dict(sorted(cells.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else 99))
    L = ["# E10 tables (generated by e10_tables.py)", ""]
    if G:
        L += gate_table(G) + [""]
    L += variant_table(cells) + [""] + floor_table(cells) + [""] + item6_table(cells) + [""] + lag_table(cells) + [""] +         best_table(cells) + [""] + cellgate_table(cells) + [""]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
