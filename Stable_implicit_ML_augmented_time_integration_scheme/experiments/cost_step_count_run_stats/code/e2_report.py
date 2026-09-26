"""E2 report: report/E2_report.md, NUMBERS ONLY, spec Section 9 (i)-(x) + the Section-3 state table.

Pure python (no jax).  Runs e2_assemble.assemble() first, then reads results/{results,eigs,checks,env}.json.

    python e2_report.py [--results results] [--grid-override N]

For a store other than results/ (dev / pilot) the report goes to <store>/report/E2_report.md, never to report/.
"""
import argparse
import json
import os
import sys
from collections import OrderedDict, defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=None)
ap.add_argument("--grid-override", type=int, default=None)
A = ap.parse_args()
if A.results:
    os.environ["E2_RESULTS_DIR"] = A.results

import e2_assemble  # noqa: E402  (reads E2_RESULTS_DIR at import)
from e2_paths import (RESULTS_DIR, REPORT_DIR, STATES, STATE_ORDER, CASE_Q10, CASE_C3, RUNS)  # noqa: E402
from e2_plan import H_MULTS, M5_OPS, M6_OPS, RHS, M8_RESTARTS  # noqa: E402
from e2_paths import E2  # noqa: E402

ST = "_stable_tangent"
FINDING_MD = os.path.join(E2, "diag", "tangent", "FINDING.md")


def is_st(r):
    return str(r.get("variant")).endswith(ST)


def g(x, fmt="%.4g"):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return str(x)
    try:
        return fmt % float(x)
    except Exception:
        return str(x)


def table(hdr, rows):
    out = ["| " + " | ".join(hdr) + " |", "|" + "|".join("---" for _ in hdr) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c).replace("|", "/") for c in r) + " |")
    return "\n".join(out)


def cd_of(row):
    cd = row.get("count_detail")
    if isinstance(cd, str):
        try:
            return json.loads(cd)
        except Exception:
            return {}
    return cd or {}


def main():
    res = e2_assemble.assemble(A.grid_override)
    RJ = json.load(open(os.path.join(RESULTS_DIR, "results.json")))
    EJ = json.load(open(os.path.join(RESULTS_DIR, "eigs.json")))
    CJ = json.load(open(os.path.join(RESULTS_DIR, "checks.json")))
    EV = json.load(open(os.path.join(RESULTS_DIR, "env.json")))
    ents = RJ["entries"]
    by_m = defaultdict(list)
    for e in ents:
        by_m[e["row"]["measurement"]].append(e)
    L = []
    a = RJ["assembly"]
    L.append("# E2 cost inventory: report (numbers only)\n")
    L.append("Assembled %s from `%s`. Planned entries %d, recorded %d (planned+recorded %d), unplanned recorded %d. "
             "Status counts: %s. First/last entry finished (UTC): %s / %s.\n"
             % (a["assembled_utc"], os.path.relpath(RESULTS_DIR, os.path.dirname(REPORT_DIR)), a["n_planned"],
                a["n_recorded"], a["n_planned_recorded"], len(a["unplanned_recorded"]),
                json.dumps(a["status_counts"]), a["first_finished_utc"], a["last_finished_utc"]))
    L.append("Definitions of the derived columns: " + "; ".join("%s = %s" % kv for kv in a["definitions"].items())
             + ".\n")

    # ---------------- Section-3 state table
    L.append("## States (Section 3)\n")
    L.append("Lanes: H = Q10 (`%s`), B = C3_mu1em6 (`%s`), T = E1 HIT case with E1 'weno' numerics (10 RK3 steps). "
             "Runs: %s.\n" % (CASE_Q10, CASE_C3, "; ".join("%s %d: %s" % (k[0], k[1], os.path.basename(v))
                                                             for k, v in RUNS.items())))
    rows = []
    for sid, e in EJ.items():
        f = e["formula"]
        st = CJ["states"].get(sid, {})
        rows.append([sid, g(e.get("t"), "%.8g"), g(f.get("dx")), g(e.get("h_RK3")), g(f.get("max_alpha_cv")),
                     g(f.get("max_vmag_plus_c")), g(f.get("lambda_diff")), g(f.get("lambda_ac")), g(f.get("ratio")),
                     g(f.get("max_mach")), STATES[e["state"]]["limiters"], g(st.get("verified")),
                     len(st.get("failures") or [])])
    L.append(table(["state", "t", "dx", "h_RK3", "max kappa/(rho c_v)", "max(|v|+c)", "lambda_diff", "lambda_ac",
                    "lambda_diff/lambda_ac", "max Mach", "limiters (lane)", "verified", "#failed checks"], rows))
    L.append("\nlambda_diff = 12 max[kappa/(rho c_v)]/dx^2; lambda_ac = 3 max(|v|+c)/dx (|v| = magnitude).\n")

    # ---------------- (i) M1, M2
    L.append("## (i) t/t_f per term set (M1) and JVP variants (M2), 128^3\n")
    rows = []
    for e in by_m["M1"] + by_m["M2"]:
        r = e["row"]
        rows.append([r["state"], r["grid"], r["measurement"], r["term_set"], r["limiters"], r["variant"],
                     r.get("jvp_rule") or "-", g(r.get("mean_ms")), g(r.get("std_ms")), g(r.get("min_ms")),
                     g(r.get("compile_s")), g(r.get("peak_mem_GB")), g(r.get("ratio_to_f")), r["status"]])
    L.append(table(["state", "N", "M", "set", "lim", "variant", "jvp_rule", "mean ms", "std ms", "min ms",
                    "compile s", "peak GB", "t/t_f", "status"], rows))
    L.append("\n### (i-b) M2, sets A/E/C: stock_jvp vs stable_tangent side by side\n")
    rows = []
    idx = {e["entry_id"]: e for e in by_m["M2"]}
    for e in by_m["M2"]:
        r = e["row"]
        if is_st(r) or r["term_set"] not in ("A", "E", "C"):
            continue
        so = idx.get(e["entry_id"].replace("|" + r["variant"] + "|", "|" + r["variant"] + ST + "|"))
        rs = (so or {}).get("row") or {}
        ratio = ((so or {}).get("derived") or {}).get("ratio_stable_over_stock")
        rows.append([r["state"], r["grid"], r["term_set"], r["limiters"], r["variant"], g(r.get("mean_ms")),
                     g(r.get("ratio_to_f")), g(r.get("peak_mem_GB")), r["status"], g(rs.get("mean_ms")),
                     g(rs.get("ratio_to_f")), g(rs.get("peak_mem_GB")), rs.get("status", "pending"), g(ratio)])
    L.append(table(["state", "N", "set", "lim", "variant", "stock ms", "stock t/t_f", "stock peak GB", "stock status",
                    "stable ms", "stable t/t_f", "stable peak GB", "stable status", "stable/stock"], rows))
    L.append("\nH states: f on set C includes the heater (reference t_f); f_noheater = same without it. "
             "linearize: one timed call after one warm-up (std = -).\n")

    # ---------------- (ii) M4
    L.append("## (ii) Eigenvalues (M4) and ratios to the formula rates\n")
    rows = []
    for sid, e in EJ.items():
        en = e["entries"]
        pj = (en.get("power_JG") or {}).get("row") or {}
        pc = cd_of(pj)
        ar = {}
        for k in ("arnoldi_JE_40", "arnoldi_JE_60", "arnoldi_JC_40", "arnoldi_JC_60"):
            rr = (en.get(k + ST) or en.get(k) or {}).get("row") or {}
            top = cd_of(rr).get("top10")
            ar[k] = max(((x[0] ** 2 + x[1] ** 2) ** 0.5 for x in top), default=None) if top else None
            if k.endswith("60"):
                mv = cd_of(rr).get("moved_vs_40")
                ar[k + "_moved"] = None if mv is None else sum(1 for x in mv if x)
        r = e["measured_over_formula"]
        rows.append([sid, g(pc.get("abs")), g(pc.get("lambda_re")), g(pc.get("lambda_im")), g(pj.get("count")),
                     pj.get("status", "-"), g(r.get("absJG_over_lambda_diff")),
                     g(ar["arnoldi_JE_40"]), g(ar["arnoldi_JE_60"]), g(ar.get("arnoldi_JE_60_moved")),
                     g(r.get("max_abs_ritz_JE_over_lambda_ac")),
                     g(ar["arnoldi_JC_40"]), g(ar["arnoldi_JC_60"]), g(ar.get("arnoldi_JC_60_moved")),
                     g(r.get("max_abs_ritz_JC_over_lambda_ac")),
                     "%s / %s" % (e.get("jvp_rule_JE", "-"), e.get("jvp_rule_JC", "-"))])
    L.append(table(["state", "abs lambda(J_G)", "Re", "Im", "power its", "status", "abs/lambda_diff",
                    "max abs Ritz J_E k40", "k60", "#moved of 10", "/lambda_ac",
                    "max abs Ritz J_C k40", "k60", "#moved of 10", "/lambda_ac", "jvp_rule J_E / J_C"], rows))
    L.append("\nJ_E (M4b) and J_C (M4c): stable_tangent JVP (variants *%s); J_G (M4a): no WENO, jvp_rule none.\n"
             % ST)
    rows = []
    for sid, e in EJ.items():
        zt = e["z_tables"]
        for kind, key in (("zL", "z_abs"), ("zN", "z_abs_max"), ("zC", "z_abs_max")):
            vals = [g((zt.get("%s_h%d" % (kind, m)) or zt.get("%s%s_h%d" % (kind, ST, m)) or {}).get(key))
                    for m in H_MULTS]
            if any(v != "-" for v in vals):
                rows.append([sid, kind] + vals)
    L.append("\n|z| = h |lambda| for h = h_RK3 x {%s} (zL: J_G power; zN: max over the 10 largest J_E Ritz values; "
             "zC: same for J_C; complex values in eigs.json):\n" % ", ".join(map(str, H_MULTS)))
    L.append(table(["state", "z"] + ["h x%d" % m for m in H_MULTS], rows))

    # ---------------- (iii) M5, M6
    for M, title in (("M5", "(iii-a) Krylov counts on conduction operators (M5): (a) I - h/4 J_G, (b) 25/12 I - h J_G, "
                            "(c) T4(-h J_G)"),
                     ("M6", "(iii-b) Krylov counts on full-Jacobian operators (M6, stable_tangent JVP): "
                            "AM4 I - 3/8 h f', BDF4 I - 12/25 h f'")):
        L.append("\n## %s\n" % title)
        rows = []
        for e in by_m[M]:
            r = e["row"]
            c = cd_of(r)
            rows.append([r["state"], r["grid"], r["variant"], r.get("jvp_rule") or "-", r["h_mult"], g(r.get("z_L")),
                         g(c.get("its_1e-6")),
                         g(c.get("its_1e-8")), g(c.get("its_1e-10")), g(c.get("its_1e-12")), g(r.get("count")),
                         g(c.get("n_jvp_or_JG_applications")), g(r.get("mean_ms")), g(c.get("total_wall_s")),
                         g(c.get("true_final_residual")), g(r.get("peak_mem_GB")), g(r.get("ratio_to_f")),
                         r["status"]])
        L.append(table(["state", "N", "operator_rhs", "jvp_rule", "h/h_RK3", "z_L", "its 1e-6", "1e-8", "1e-10", "1e-12", "count",
                        "#J applications", "ms/it", "total s", "true final res", "peak GB", "(ms/it)/t_f", "status"],
                       rows))

    # ---------------- (iv) M7
    L.append("\n## (iv) Newton for y - h/4 G(y) = r (M7)\n")
    rows = []
    for e in by_m["M7"]:
        r = e["row"]
        c = cd_of(r)
        rows.append([r["state"], r["grid"], r["h_mult"], g(r.get("z_L")), g(c.get("newton_its_1e-8")),
                     g(c.get("newton_its_1e-12")), g(c.get("total_gmres_its")), g(c.get("one_step_rel_err")),
                     g(r.get("mean_ms")), g(r.get("ratio_to_f")), r["status"]])
    L.append(table(["state", "N", "h/h_RK3", "z_L", "Newton its 1e-8", "Newton its 1e-12", "total GMRES its",
                    "one-step rel err", "total ms", "total/t_f", "status"], rows))

    # ---------------- (v) M8
    L.append("\n## (v) Vector operations and GMRES overhead (M8, 128^3, one state vector 5x128^3 doubles)\n")
    rows = []
    for e in by_m["M8"]:
        r = e["row"]
        rows.append([r["variant"], g(r.get("mean_ms")), g(r.get("std_ms")), g(r.get("min_ms")), g(r.get("count")),
                     g(r.get("peak_mem_GB")), g(r.get("ratio_to_f")), r["status"]])
    L.append(table(["variant", "mean ms", "std ms", "min ms", "count", "peak GB", "/t_f", "status"], rows))

    # ---------------- (vi) M9
    L.append("\n## (vi) Explicit TVD-RK3 baseline from the archived runs (M9)\n")
    rows, hist = [], []
    for e in by_m["M9"]:
        r, x = e["row"], e.get("extra") or {}
        c = cd_of(r)
        po = x.get("per_output") or []
        rk = x.get("primary_ratio_column", "").split(" ")[0]
        mk = "max_mach" if po and "max_mach" in po[0] else "mach_max"
        ratios = [h.get(rk) for h in po if h.get(rk) is not None]
        machs = [h.get(mk) for h in po if h.get(mk) is not None]
        seg = c.get("wall_per_step_ms_per_segment")
        rows.append([r["state"], x.get("run", "-"), r["grid"], g(r.get("count")), g(c.get("t_end"), "%.7g"),
                     g(c.get("n_steps_to_reach_t1.1")), g(c.get("total_wall_simulate_s")), g(c.get("sum_step_walls_s")),
                     g(r.get("mean_ms")) + ("" if not seg else " (segments %s)" % ", ".join(g(v) for v in seg.values())),
                     g(c.get("wall_per_f_ms")), json.dumps(c.get("binding_counts_all_steps")),
                     json.dumps(c.get("binding_at_outputs_counts")), g(max(ratios) if ratios else None),
                     g(ratios[-1] if ratios else None), g(max(machs) if machs else None), c.get("gpu"), r["status"]])
        for h in po:
            hist.append([r["state"], r["grid"], g(h.get("t"), "%.5g"), g(h.get("lambda_diff_cv")),
                         g(h.get("lambda_ac_3vmag", h.get("lambda_ac"))), g(h.get(rk)), g(h.get(mk)),
                         h.get("binding_steps_csv", h.get("binding"))])
    L.append(table(["lane", "run", "N", "RK3 steps", "t_end", "steps to t=1.1", "wall simulate s", "sum step walls s",
                    "wall/step ms (mean, steps>=10)", "wall/f ms", "binding counts (all steps)",
                    "binding at outputs", "max lambda_diff/lambda_ac", "last", "max Mach (outputs)", "GPU",
                    "status"], rows))
    L.append("\nwall/f = wall/step / 3. lambda_diff with c_v; lambda_ac = 3 max(|v|+c)/dx (magnitude) in every lane's "
             "primary ratio column (definitions per run in results.json M9 extra['definitions']). Binding at outputs: "
             "steps.csv binding_next of the row ending at the output (Q10/Q1/C3; t = 0 from run_meta limits_t0), "
             "field-formula binding from the h5 fields (C03, S: no per-step binding column). Q10 128^3 wall "
             "simulate includes the steps recomputed after the restart; sum of step walls covers stitched steps only."
             "\n")
    L.append("### (vi-b) per-output histories\n")
    L.append(table(["lane", "N", "t", "lambda_diff (c_v)", "lambda_ac (3 max(|v|+c)/dx)", "ratio", "max Mach",
                    "binding"], hist))

    # ---------------- (vii) M3
    L.append("\n## (vii) Correctness checks (M3)\n")
    rows = []
    for e in by_m["M3"]:
        r = e["row"]
        c = cd_of(r)
        keys = [k for k in ("rel_l2", "max_abs_over_maxref", "max_abs_over_field_max", "eps", "n_cells_above",
                            "rel_l2_fu", "max_abs_over_maxref_fu", "rel_l2_rand", "max_abs_over_maxref_rand",
                            "additivity_rand", "homogeneity_3_rand", "homogeneity_1e-3_rand", "oddness_rand",
                            "repeat_rand", "additivity_fu", "homogeneity_3_fu",
                            "rel_l2_heater_minus_S", "G_on_vs_off_rel_l2", "V_on_vs_off_rel_l2", "all_finite",
                            "n_outputs_checked") if k in c]
        rows.append([r["state"], r["grid"], r["term_set"], r["limiters"], r["variant"], r.get("jvp_rule") or "-",
                     "; ".join("%s %s" % (k, g(c[k])) for k in keys), r["status"]])
    L.append(table(["state", "N", "set", "lim", "check", "jvp_rule", "numbers", "status"], rows))
    L.append("\n### (vii-b) M3, sets A/E/C: stock_jvp vs stable_tangent side by side\n")
    heads = {"fd_vs_jvp": ("rel_l2", "max_abs_over_field_max"), "lin_vs_jvp": ("rel_l2_fu", "rel_l2_rand"),
             "jvp_linearity": ("additivity_rand", "homogeneity_3_rand", "homogeneity_1e-3_rand", "additivity_fu",
                               "oddness_rand", "repeat_rand"),
             "finite": ("all_finite",)}
    rows = []
    for k, pr in CJ.get("M3_stock_vs_stable", {}).items():
        st_, n_, ts_, lim_, var_ = k.split("|")
        if ts_ not in ("A", "E", "C") or var_ not in heads:
            continue
        a_ = cd_of(pr.get("stock_jvp") or {})
        b_ = cd_of(pr.get("stable_tangent") or {})
        for kk in heads[var_]:
            rows.append([st_, n_, ts_, lim_, var_, kk, g(a_.get(kk)), g(b_.get(kk)),
                         (pr.get("stock_jvp") or {}).get("status", "pending"),
                         (pr.get("stable_tangent") or {}).get("status", "pending")])
    L.append(table(["state", "N", "set", "lim", "check", "number", "stock_jvp", "stable_tangent", "stock status",
                    "stable status"], rows) if rows else "no A/E/C M3 rows recorded")
    L.append("\nfd_vs_jvp: central FD with eps = 1e-6 ||u||_inf/||v||_inf, v = f(u); reference jax.jvp; "
             "max_abs_over_maxref normalised by the max over all 5 fields, max_abs_over_field_max per field "
             "(top-20 cells with (i,j,k) and radius in checks.json). Additivity: heater excluded from f(C) "
             "(decision 5); rel_l2_heater_minus_S = f(C with heater) - S vs f(E) + f(G).\n")
    rows = []
    for x in CJ.get("M1_f_ref_continuity", []):
        rows.append([x["entry_id"], g(x["rel_l2"]), x["status"]])
    if rows:
        L.append("f(u) on set C (lane limiters, lane heater) vs the state builder's f_C_lane.npy:\n")
        L.append(table(["entry", "rel l2", "status"], rows))
    rows = []
    for x in CJ.get("M5_jax_scipy_validation", []):
        c = cd_of(x["row"])
        rows.append([x["entry_id"], g(c.get("jax_scipy_rel_l2_diff")), g(c.get("jax_scipy_true_residual")),
                     x["row"]["status"]])
    if rows:
        L.append("\nGMRES (own, MGS) vs jax.scipy.sparse.linalg.gmres:\n")
        L.append(table(["entry", "rel l2 diff of solutions", "jax.scipy true residual", "status"], rows))

    # ---------------- Finding: WENO5-Z tangent cancellation
    L.append("\n## Finding: WENO5-Z tangent cancellation\n")
    try:
        with open(FINDING_MD) as fh:
            md = fh.read().splitlines()
        body = [("#" + line) if line.startswith("## ") else line for line in md[1:]]
        L.append("Source: `diag/tangent/FINDING.md` (sub-agent 3 diagnosis; text verbatim, headings demoted).\n")
        L.append("\n".join(body))
    except Exception as ex:
        L.append("FINDING.md not readable: %s" % ex)
    L.append("\n### M0 pre-flight of the stable-tangent JVP (checks.json M0_preflight)\n")
    rows = []
    for x in CJ.get("M0_preflight", []):
        cd = cd_of(x["row"])
        det = (x.get("extra") or {}).get("detail") or {}
        for cfg, v in (cd.get("per_config") or {}).items():
            d = det.get(cfg, {})
            dil = v.get("agree_by_dilation") or {}
            rows.append([x["row"]["state"], x["row"]["grid"], cfg, g(v.get("primal_bitwise")), g(v.get("lin_max")),
                         g(v.get("agree_max")), g(dil.get("0")), g(dil.get("2")), g(dil.get("4")), g(dil.get("8")),
                         g(dil.get("12")), g(v.get("stock_add_outside")), g(d.get("agree_rand_inside_flat")),
                         g(d.get("n_flat_core")), g(d.get("n_flat_dilated")),
                         g((d.get("stock_rand") or {}).get("additivity")),
                         g((d.get("stable_rand") or {}).get("additivity")), g(v.get("linearize_vs_jvp_rand")),
                         g(v.get("pass"))])
        rows.append([x["row"]["state"], x["row"]["grid"], "ALL", "", "", "", "", "", "", "", "", "", "", "", "",
                     "", "", "",
                     "%s (tol lin %s, agree %s)" % (g(cd.get("pass")), g(cd.get("tol_linearity")),
                                                     g(cd.get("tol_agreement")))])
    L.append("Gate: primal bitwise; stable linearity <= 1e-12; agreement with stock <= 1e-10 outside the flat core "
             "dilated by 8 cells (coordinator ruling 2026-09-26: within 4-8 cells the stock JVP is itself non-linear, "
             "column 'stock add. outside D'). Columns dil k = rel diff (random v) outside the core dilated by k cells.\n")
    L.append(table(["state", "N", "set_lim", "primal bitwise", "max linearity defect (stable)",
                    "gate: max rel diff outside D (dil 8)", "dil 0", "dil 2", "dil 4", "dil 8", "dil 12",
                    "stock add. outside D", "rel diff inside D (random v)", "#flat core cells",
                    "#cells in D (dil 8)", "stock additivity (random)", "stable additivity (random)",
                    "linearize vs jvp route (random v)", "pass"],
                   rows) if rows else "M0 not recorded yet.")

    # ---------------- route comparison (coordinator ruling 2026-09-26)
    L.append("\n### Route comparison: forced jvp route vs production linearize route (stable tangent, 64^3)\n")
    L.append("M4bJ/M4cJ/M6J rows (variants *_jvproute_stable_tangent, operator_mode jvp_forced) against the production "
             "rows of the same state/grid (operator_mode as recorded). Same start vectors / RHS seeds. This bounds the "
             "effect of the route choice, including the jvp fallback used for set C at 128^3.\n")
    byid = {e["entry_id"]: e for e in ents}
    rows = []
    for s_ in ("H1", "B1"):
        for tag, ts in (("JE", "E"), ("JC", "C")):
            for k in (40, 60):
                a = byid.get("M4|%s|64|%s|on|arnoldi_%s_%d_stable_tangent|-" % (s_, ts, tag, k))
                b = byid.get("M4|%s|64|%s|on|arnoldi_%s_%d_jvproute_stable_tangent|-" % (s_, ts, tag, k))
                if not a or not b or a["row"].get("status") != "ok" or b["row"].get("status") != "ok":
                    rows.append([s_, "J_%s" % ts, k, "missing", "", "", "", ""])
                    continue
                ta, tb = cd_of(a["row"]), cd_of(b["row"])
                try:
                    za = [complex(x[0], x[1]) for x in ta["top10"]]
                    zb = [complex(x[0], x[1]) for x in tb["top10"]]
                    dd = sorted(min(abs(p_ - q_) for q_ in zb) / max(abs(p_), 1e-300) for p_ in za)
                    rows.append([s_, "J_%s" % ts, k, g(za[0].real), g(zb[0].real), g(dd[-1]), g(dd[len(dd) // 2]),
                                 "%s / %s" % (((a.get("extra") or {}).get("operator") or {}).get("operator_mode"),
                                              ((b.get("extra") or {}).get("operator") or {}).get("operator_mode"))])
                except Exception as ex:
                    rows.append([s_, "J_%s" % ts, k, "unparsed: %s" % ex, "", "", "", ""])
    L.append(table(["state", "operator", "Arnoldi k", "top Ritz Re (linearize)", "top Ritz Re (jvp)",
                    "max rel dist top-10", "median rel dist top-10", "operator_mode lin / jvp"], rows))
    L.append("")
    rows = []
    for s_ in ("H1", "B1"):
        for v in ("am4_hf", "am4_rand", "bdf4_hf", "bdf4_rand"):
            for m in (1, 5, 20):
                a = byid.get("M6|%s|64|C|on|%s_stable_tangent|%d" % (s_, v, m))
                b = byid.get("M6|%s|64|C|on|%s_jvproute_stable_tangent|%d" % (s_, v, m))
                if not a or not b:
                    rows.append([s_, v, m, "missing", "", "", ""])
                    continue
                ca, cb = cd_of(a["row"]), cd_of(b["row"])
                f4 = lambda c: "%s/%s/%s/%s" % (c.get("its_1e-6"), c.get("its_1e-8"), c.get("its_1e-10"),
                                               c.get("its_1e-12"))
                rows.append([s_, v, m, f4(ca), f4(cb), g(ca.get("true_final_residual")),
                             g(cb.get("true_final_residual"))])
    L.append(table(["state", "operator_rhs", "h mult", "its 1e-6/8/10/12 (linearize)", "its (jvp)",
                    "true residual (linearize)", "true residual (jvp)"], rows))

    # ---------------- (viii) non-ok
    L.append("\n## (viii) Entries not finished or not ok\n")
    pend = defaultdict(int)
    rows = []
    for e in ents:
        st = e["row"].get("status")
        if st == "pending":
            pend[e["row"]["measurement"]] += 1
        elif st != "ok":
            rows.append([e["entry_id"], st[:160]])
    L.append("Pending (not recorded) per measurement: %s\n" % (json.dumps(dict(pend)) if pend else "none"))
    L.append(table(["entry", "status"], rows) if rows else "No recorded entry has a status other than ok.")

    # ---------------- (ix) deviations
    L.append("\n## (ix) Deviations from the instructions\n")
    try:
        with open(os.path.join(E2, "report", "E2_deviations.md")) as fh:
            L.append(fh.read())
    except Exception as ex:
        L.append("_E2_deviations.md not readable: %s_\n" % ex)
    L.append("Caveats (recorded): (1) Jacobian-based rows of sets A/E/C use the stable-tangent WENO5-Z JVP by "
             "coordinator decision 2026-09-26 (variants *%s, jvp_rule stable_tangent); the stock rows are the "
             "comparison variant (jvp_rule stock_jvp). (2) Residual floor: in near-flat stencils the WENO-Z "
             "derivative is determined only to 2e-10 .. 3.8e-2 per cell (FINDING.md); the stable form fixes the "
             "linearity of the JVP, not WENO-Z's intrinsic ill-definition of the derivative at flat states. "
             "(3) Rows recorded before the jvp_rule column existed carry jvp_rule stock_jvp with "
             "jvp_rule_provenance 'code without stable-tangent path (deployed before 2026-09-26)'.\n" % ST)
    auto = []
    for e in ents:
        modes = e2_assemble._find_all(e.get("extra") or {}, "operator_mode")
        fb = [p for p, v in modes if v == "jvp_fallback"]
        if fb:
            auto.append([e["entry_id"], "operator_mode jvp_fallback at %s" % ", ".join(fb[:3])])
        st = e["row"].get("status") or ""
        if st.startswith("error:f_ref_mismatch") or st.startswith("error:jvp_rule_mismatch"):
            auto.append([e["entry_id"], st])
    for eid in RJ["assembly"]["unplanned_recorded"]:
        auto.append([eid, "recorded but not in the plan"])
    L.append("Automatically detected:\n")
    L.append(table(["entry", "item"], auto) if auto else "none")

    # ---------------- (x) env
    L.append("\n## (x) Hardware and software (env.json)\n")
    s = EV.get("summary", {})
    rows = [[k, json.dumps(v)] for k, v in s.items()]
    recs_ = EV.get("records", {}).values()
    rows += [["jvp_rule_in_effect (distinct over env records)",
              ", ".join(sorted({str(v.get("jvp_rule_in_effect")) for v in recs_}))],
             ["stable_tangent_flag (distinct)",
              ", ".join(sorted({str(v.get("stable_tangent_flag")) for v in recs_}))],
             ["jvp_rule counts over results rows", json.dumps(a.get("jvp_rule_counts"))],
             ["jvp_rule_provenance counts", json.dumps(a.get("jvp_rule_provenance_counts"))]]
    rows += [["hostnames", json.dumps(EV.get("hostnames"))], ["start_utc", EV.get("start_utc")],
             ["end_utc", EV.get("end_utc")], ["n_env_records", EV.get("n_env_records")]]
    L.append(table(["key", "value"], rows))
    L.append("")

    rdir = REPORT_DIR if os.path.basename(RESULTS_DIR) == "results" else os.path.join(RESULTS_DIR, "report")
    os.makedirs(rdir, exist_ok=True)
    p = os.path.join(rdir, "E2_report.md")
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w", newline="\n") as fh:
        fh.write("\n".join(L))
    os.replace(tmp, p)
    print("== e2_report: %s  (%s)" % (p, json.dumps(res)), flush=True)


if __name__ == "__main__":
    main()
