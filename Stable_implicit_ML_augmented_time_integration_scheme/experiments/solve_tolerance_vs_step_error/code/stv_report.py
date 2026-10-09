"""STV report assembly.  Pure python (no jax).   python stv_report.py  -> report/STV_report.md  (numbers only)."""
import json
import math
import os

import stv_paths as P


def load(eid):
    p = P.entry_path(eid)
    return json.load(open(p)) if os.path.exists(p) else None


def g(x, fmt="%.3g"):
    if x is None:
        return "-"
    if isinstance(x, float):
        if not math.isfinite(x):
            return "nan" if math.isnan(x) else "inf"
        return fmt % x
    return str(x)


def main():
    plan = P.plan()
    L = ["# STV: implicit heat-solve tolerance vs time-stepping error (numbers only)", ""]
    n_all = sum(len(e) for _, _, e in plan)
    recs = {e["entry_id"]: load(e["entry_id"]) for _, _, ents in plan for e in ents}
    n_rec = sum(1 for v in recs.values() if v is not None)
    st = {}
    for v in recs.values():
        if v is not None:
            s = v["row"]["status"]
            st[s] = st.get(s, 0) + 1
    L += ["Planned entries %d, recorded %d. Status counts: %s." % (n_all, n_rec, json.dumps(st, sort_keys=True)), ""]
    L += ["## Step 0: existing full-step implicit/IMEX integrators", "",
          "None. Searched experiments/ and tools/ on the laptop and on ORCD for ARK4, SBDF, IMEX, Kennedy, ESDIRK and "
          "DIRK. What exists:",
          "- Stage-level blocks only:",
          "  - E2 M5: linear heat operators I - (1/4)hJ_G and (25/12)I - hJ_G;",
          "  - E2 M7: Newton for one IMEX-RK4 heat stage;",
          "  - KB m_tarm: Picard-CG / Newton on the same stage.",
          "- E4 e4_l5.py: cost-assembly formulas for SBDF4 and IMEX-RK4.",
          "- E3 e3_combine.py / e3_table.py: error-constant tables (ARK4 norm bound, SBDF4 implicit part).",
          "- JAX-Fluids 819edcd time_integration/: EULER, RK2, RK2_LS4 and RK3 (explicit only).",
          "No integrator was built (brief + Addendum 1 (3)); only the stage-level study was run.", ""]
    L += ["## Conventions", "",
          "Stage: U - (1/4) dt G(U) = r, with r = u + (1/4) dt G(u) (E2 M7), G = heat term (E2 set G, lane limiters), "
          "dt = h_mult x h_RK3.",
          "",
          "Tolerance tol, applied to both levels:",
          "- outer: ||F(x_k)||/||F(x_0)|| <= tol, with x_0 = u (Newton) or T(u) (Picard);",
          "- inner Picard: jax cg, tol = tol, atol = 0; it stops on the recursive unpreconditioned residual "
          "<= tol ||b|| (Jacobi variant: M v = v/diag(A_P(T_k)));",
          "- inner Newton: E2 GMRES(30), true residual ||b - A d||/||b|| <= tol at a cycle end;",
          "- caps: Picard 50 outer, Newton 20 outer, 3000 inner.",
          "",
          "Reference: every method is run at 1e-13 (outer and inner). Its status is 'converged' (1e-13 reached) or "
          "'floor' (no new minimum of ||F||/||F_0|| for 3 outer iterations, or the outer cap). The floor iterate is "
          "the minimum-residual one. U_ref = the method with the lowest residual; the other two are recorded against "
          "it.",
          "",
          "Error columns (population = all cells of the box):",
          "- rel = ||U_tol - U_ref||_2 / ||U_ref||_2 over the 5 fields;",
          "- /dtf = ||U_tol - U_ref||_2 / ||dt f(u)||_2, with f = the full f (set C, lane limiters, heater on H1/Q1a), "
          "the same f that t_f times;",
          "- K = /dtf / tol (Addendum 1 (2));",
          "- E-row versions: relE, /dtfE, KE;",
          "- maxcell = max over the 5 components of max|dU_c| / max|U_ref,c| (maxcellE = energy component);",
          "- rmsE = E3 rms_full of dE (e3_common.rms), the norm of the time-error table.",
          "",
          "Wall: 1 warm-up excluded, 10 timed runs of the whole outer loop, mean, block_until_ready, L40S, float64. "
          "t_f = mean of 10 timed jitted calls of the full f, measured in the same process.",
          ""]
    # t_f
    L += ["## t_f (full f with limiters; same process as the solves)", "",
          "| state | N | t_f ms | std | min | f vs stored f_C_lane | heater | job |", "|---|---|---|---|---|---|---|---|"]
    for gid, p, ents in plan:
        r = recs.get("%s|tf" % gid)
        if r is None:
            L.append("| %s | %d | - | - | - | - | - | - |" % (p["state"], p["grid"]))
            continue
        d = r["row"].get("detail", {})
        L.append("| %s | %d | %s | %s | %s | %s | %s | %s |" % (p["state"], p["grid"], g(d.get("t_f_ms"), "%.4g"),
                                                               g(d.get("t_f_std_ms")), g(d.get("t_f_min_ms"), "%.4g"),
                                                               g(d.get("f_vs_stored_f_C_lane"), "%.1e"), d.get("heater"),
                                                               r.get("job_id")))
    L.append("")
    # references
    L += ["## References (tol 1e-13 or floor)", "",
          "| state | N | dt/dt_RK3 | method | status | min ||F||/||F0|| | outer | inner total | wall ms | wall/t_f | "
          "rel vs U_ref | U_ref? | rho,m vs r |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for gid, p, ents in plan:
        for m in P.H_MULTS:
            rows = {meth: recs.get("%s|ref|%s|x%d" % (gid, meth, m)) for meth in P.METHODS}
            avail = {k: v for k, v in rows.items() if v is not None and "F_min_rel" in v["row"]}
            refm = min(avail, key=lambda k: (avail[k]["row"]["F_min_rel"], k)) if len(avail) == len(P.METHODS) else None
            soln = None
            for meth in P.METHODS:
                e = recs.get("%s|solve|%s|x%d|1e-04" % (gid, meth, m))
                if e is not None and "ref" in e["row"]:
                    soln = e["row"]["ref"]
                    break
            for meth in P.METHODS:
                r = rows[meth]
                if r is None:
                    L.append("| %s | %d | %d | %s | - | - | - | - | - | - | - | - | - |" % (p["state"], p["grid"], m, meth))
                    continue
                w = r["row"]
                vs = "0" if meth == refm else (g(soln["others"][meth]["vs_ref_rel_all"], "%.2e")
                                                if soln and meth in soln.get("others", {}) else "-")
                L.append("| %s | %d | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    p["state"], p["grid"], m, meth, w["status"], g(w.get("F_min_rel"), "%.2e"), g(w.get("outer_done")),
                    g(w.get("total_inner_its")), g(w.get("wall_ms_mean"), "%.4g"), g(w.get("wall_over_t_f"), "%.3g"),
                    vs, "yes" if meth == refm else "", g(w.get("rho_m_vs_r_rel"), "%.1e")))
    L.append("")
    # solves, one table per state
    for s in P.STATES:
        L += ["## %s: tolerance solves" % s, "",
              "| N | dt/dt_RK3 | method | tol | status | outer | inner total | final ||F||/||F0|| | rel | /dtf | K | relE | "
              "/dtfE | KE | maxcell | maxcellE | rmsE | wall ms | wall/t_f |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for gid, p, ents in plan:
            if p["state"] != s:
                continue
            for m in P.H_MULTS:
                for meth in P.METHODS:
                    for tol in P.TOLS:
                        r = recs.get("%s|solve|%s|x%d|%.0e" % (gid, meth, m, tol))
                        if r is None:
                            L.append("| %d | %d | %s | %.0e | (not recorded) |" % (p["grid"], m, meth, tol) + " |" * 14)
                            continue
                        w = r["row"]
                        mt = w.get("metrics") or {}
                        L.append("| %d | %d | %s | %.0e | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                                 % (p["grid"], m, meth, tol, w["status"], g(w.get("outer_its")),
                                    g(w.get("total_inner_its")), g(w.get("F_final_rel"), "%.2e"),
                                    g(mt.get("rel_all"), "%.2e"), g(mt.get("over_dtf"), "%.2e"),
                                    g(mt.get("K_est"), "%.3g"), g(mt.get("rel_E"), "%.2e"),
                                    g(mt.get("over_dtf_E"), "%.2e"), g(mt.get("K_est_E"), "%.3g"),
                                    g(mt.get("maxcell_max"), "%.2e"), g(mt.get("maxcell_E"), "%.2e"),
                                    g((mt.get("rms_full") or {}).get("E"), "%.2e"), g(w.get("wall_ms_mean"), "%.4g"),
                                    g(w.get("wall_over_t_f"), "%.3g")))
        L.append("")
    # time-error table
    tp = os.path.join(P.RESULTS_DIR, "time_error_table.json")
    if os.path.exists(tp):
        T = json.load(open(tp))
        L += ["## Reference local time error (for comparison; formulas next to each number)", "",
              "Population: full (all cells); E3 rms per field. h = dt = h_mult x h_RK3 of the state. Tags: [M] measured, "
              "[E] estimated.",
              "",
              "- [M] E3 local: rms_full(one RK3 step of h_loc from u_ref(t_k), minus u_ref(t_k + h_loc)) / "
              "(1 - (1/8)^3), at E3's h_loc = plan dt0.",
              "- [E] local x (h/h_loc)^4.",
              "- [E] h^4 ||PE||, with PE = the E3 AD RK3 principal error vector.",
              "- [M] ||u^(4)||, ||u^(5)|| (E4 L6, AD).",
              "- [E] C h^5 ||u^(5)||: the printed number is h^5 ||u^(5)||, C is a symbol.",
              "- [E] C' h^4 ||u^(4)||: the printed number is h^4 ||u^(4)||, C' is a symbol.",
              "",
              "| state | N | dt/dt_RK3 | h | field | [M] E3 local (h_loc) | [E] local (h/h_loc)^4 | [E] h^4 PE | [M] u4 | "
              "[M] u5 | [E] h^5 u5 (x C) | [E] h^4 u4 (x C') | source |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in T["rows"]:
            if not r["available"]:
                L.append("| %s | %d | %d | %s | - | not available: %s | | | | | | | |" % (
                    r["state"], r["grid"], r["h_mult"], g(r["h"], "%.3e"), r.get("reason")))
                continue
            for fld, d in r["fields"].items():
                L.append("| %s | %d | %d | %s | %s | %s (%s) | %s | %s | %s | %s | %s | %s | E3 %s k=%d t=%s (state t - E3 t = %s) |" % (
                    r["state"], r["grid"], r["h_mult"], g(r["h"], "%.3e"), fld, g(d["E3_local_err_measured"], "%.2e"),
                    g(d["E3_h_loc"], "%.3e"), g(d["E3_local_err_scaled_h4_estimated"], "%.2e"),
                    g(d["h4_PE_estimated"], "%.2e"), g(d.get("L6_u4"), "%.3e"), g(d.get("L6_u5"), "%.3e"),
                    g(d.get("h5_u5_estimated_times_C"), "%.2e"), g(d.get("h4_u4_estimated_times_Cp"), "%.2e"),
                    r["e3_case"], r["e3_k"], g(r["e3_t"]), g(r["dt_state_minus_e3"], "%.1e")))
        L += ["", "E3/L6 numbers are taken at E3's fixed-step 64^3 reference state u_ref(t_k) of the same case, not at "
                  "the E2/E4 state array.", "", "Checks:", ""]
        for c in T["checks"]:
            L.append("- " + json.dumps(c))
        L.append("")
    os.makedirs(P.REPORT_DIR, exist_ok=True)
    out = os.path.join(P.REPORT_DIR, "STV_report.md")
    open(out, "w").write("\n".join(L) + "\n")
    print("wrote %s (%d lines)" % (out, len(L)))


if __name__ == "__main__":
    main()
