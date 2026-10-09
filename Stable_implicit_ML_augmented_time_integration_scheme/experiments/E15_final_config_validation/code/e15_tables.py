"""E15 tables (no jax; runs on ORCD in the final job or on the laptop on fetched copies).
    python e15_tables.py [e15_results_dir] [e12_results_dir] [out_md]
Reads E15 entries/plans and the E12 entries it compares against; writes report/E15_tables.md.  Empty populations print
'–', never crash (incident rule 2026-10-08 E14 tables).
Cost columns: f-count (MEASURED counts as f-equivalents: n_f + 0.055 (n_L + predictor exact-L) + 0.012 n_Lk for the new
scheme; counted f + f_heat x t_fheat/t_f + 0.012 n_Lk for the split; counted f for RK3) and plain wall seconds.
"""
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E15 = os.path.dirname(HERE)
EXP = os.path.dirname(E15)
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(E15, "results")
E12R = sys.argv[2] if len(sys.argv) > 2 else os.path.join(EXP, "E12_cheap_variant_decisive", "results")
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(E15, "report", "E15_tables.md")
sys.path.insert(0, HERE)
import e15_gpu as X  # noqa: E402  (pure python at import)

NAMES = {"Q1a_128": "weak heater 128³", "H1_128": "strong heater 128³", "TGVr_128": "Taylor–Green 128³",
         "B2_64": "shocked blast 64³", "B2_128": "shocked blast 128³", "Q1a_64": "weak heater 64³ (smoke)"}
WHY = {"Q1a_128": "Run A: the final config vs E12's best on the weak heater; Run C: fair split curve; Run D: answer check",
       "H1_128": "Run A: the final config vs E12's best on the strong heater; Run B: the missing RK3 and split "
                 "comparisons; Run C: fair split curve; Run D: answer check",
       "B2_128": "Run A: the final config (chord rebuilt every pass + E1) vs E12 on the blast; Run D: answer check",
       "B2_64": "Run A: the final config vs E12 on the blast 64³",
       "TGVr_128": "the final config (flow settings, chord at u_n) vs E12's cheap variant (1e-6 stop) and RK3; Run C: "
                   "fair split curve (τ_CG 1e-10 vs 1e-6) in the equal-error readouts"}
SCHEME_TG = ("new scheme (implicit slope, option-B weights, no top rung), exact-L SBDF2 predictor τ_P 1e-3, true G (full "
             "WENO5-Z), chord frozen at u_n, 6c preconditioner, GCRO(10) with reuse item 1, τ_in 3e-3, E1 stop (ruled "
             "rule as fail-safe), caps 10 passes / 100 inner")
SCHEME = {"heater": "new scheme (implicit slope, option-B weights, no top rung), exact-L SBDF2 predictor τ_P 1e-3, true "
                    "G (full WENO5-Z), chord frozen at u_n, 6c preconditioner (5 factors: frozen-κ Jacobi-CG τ_CG 1e-3 + "
                    "one exact-L correction), GCRO(10) with reuse items 1+2+3+5, τ_in 3e-2, E1 stop (ruled rule as "
                    "fail-safe), caps 10 passes / 100 inner",
          "flow": "new scheme (implicit slope, option-B weights, no top rung), exact-L SBDF2 predictor τ_P 1e-3, true G "
                  "(full WENO5-Z), chord rebuilt at the iterate every pass (kept space cleared), 6c preconditioner, "
                  "GCRO(10) with reuse item 1, τ_in 3e-3, E1 stop (ruled rule as fail-safe), caps 10 passes / 100 inner"}


ARMLAB = {"a": "final config", "b": "final config", "c": "diagnostic arm, item 2 off"}


def ld(base, eid):
    try:
        return json.load(open(os.path.join(base, "entries", eid.replace("|", "__") + ".json")))
    except Exception:
        return None


def row(base, eid):
    r = ld(base, eid)
    return r["row"] if r else None


def g(x, f="%.3g"):
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return str(x)
    if isinstance(x, float):
        return f % x if math.isfinite(x) else str(x)
    return str(x)


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def fc_full(s):
    """New-scheme f-count incl. the predictor's exact energy-row applications (as counted by step_record)."""
    return s.get("fcount")


def fc_uniform(s):
    """E12-uniform measure (excl. the predictor's applications; E12's early heater entries lack that count)."""
    return s["n_f"] + 0.055 * s["n_L"] + 0.012 * s["n_Lk"]


def mxrel(chk):
    v = (chk or {}).get("max_rel_diff_per_field")
    return max(v) if v else None


def interp(pts, xq):
    pts = sorted(p for p in pts if p[0] and p[1] and p[0] > 0 and p[1] > 0)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= xq <= x1 and x1 > x0:
            t = (math.log(xq) - math.log(x0)) / (math.log(x1) - math.log(x0))
            return math.exp(math.log(y0) + t * (math.log(y1) - math.log(y0)))
    return None


def march_totals(r, M, fcf=fc_full, upto=None):
    """(f-count, wall s) of a new-scheme march from t0 through interval upto (all if None), incl. the RK3 start."""
    st = r["start"]
    ss = [s for s in r["steps"] if upto is None or s["j"] <= upto]
    fcs = [fcf(s) for s in ss]
    if any(x is None for x in fcs):
        return None, None
    return (st.get("fcount_start", 3.0 * M + 3) + sum(fcs),
            st["wall_rk3_s"] + st["wall_hist_s"] + sum(s["wall_s"] for s in ss))


def ok_end(r):
    if not r or "steps" not in r:
        return False
    st = r["steps"]
    return bool(st) and not st[-1]["failed"] and st[-1]["j"] == r["n_intervals"] and st[-1].get("err") is not None


def main():
    L = ["# E15 tables (generated by code/e15_tables.py)", "",
         "Errors: scheme norm (per field RMS over every cell of x / max|u_ref,field|, then RMS over the 5 fields; no "
         "mask) against the RK3 h_RK3/4 reference (E12's files when REFCHK matched). 'RL' = reference-limited (e_ref > "
         "0.1 × the error). Cost columns: f-count = measured counts as f-equivalents (weights 0.055 per exact L, 0.012 "
         "per frozen-κ L; the jobs' measured ratios are in the appendix); wall s = plain measured seconds on L40S after a "
         "warm-up, device-synced, diagnostics excluded for E15 (E12's heater walls include StepR's diagnostic true-G "
         "evaluations). RK3 comparisons are EQUAL-TIME (same interval ends); equal-error comparisons are in the "
         "cost–error sections.", ""]
    appendix = ["## Appendix: raw counts and measured unit costs", "",
                "| entry | job | node | t_f ms | t_L/t_f | t_Lκ/t_f | t_fheat/t_f | n_f | n_L | n_Lκ | passes | inner its | "
                "CG its | extra |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    dump = {}
    for case, cs in X.PLAN.items():
        nm = NAMES.get(case, case)
        L += ["## %s" % nm, ""]
        try:
            p = json.load(open(os.path.join(RES, "plan_%s.json" % case)))
        except Exception:
            L += ["Plan not written (probe or E12 plan missing).", ""]
            continue
        K, Cset = p["K"], set(p["C"])
        rc = row(RES, "REFCHK|%s" % case)
        e12base = E12R
        rkrow = row(RES, "RK3c|%s" % case) or row(e12base, "RK3c|%s" % case)
        rk_src = "E15" if row(RES, "RK3c|%s" % case) else "E12"
        h = (rkrow or {}).get("h_rk3") or (rc or {}).get("h_rk3")
        t0 = (rc or {}).get("t0")
        L.append("- Why: %s." % WHY.get(case, ""))
        L.append("- Start state t₀ = %s, h_RK3 = %s, common end T_end = t₀ + %d h_RK3%s." % (
            g(t0, "%.10g"), g(h, "%.6g"), K, (" = %s" % g(t0 + K * h, "%.10g")) if (t0 and h) else ""))
        if rc:
            ch = rc.get("checks", {})
            L.append("- Reference re-use check (REFCHK): %s. h/4 and h/2 recomputed to c = %s h_RK3: bitwise equal %s / %s; "
                     "max rel. diff per field %s / %s; manifest of %d E12 reference files (sha256), missing %d." % (
                         rc.get("status"), rc.get("c_checked"), g((ch.get("h4") or {}).get("bitwise_equal")),
                         g((ch.get("h2") or {}).get("bitwise_equal")),
                         g(mxrel(ch.get("h4"))), g(mxrel(ch.get("h2"))),
                         len(rc.get("manifest_sha256") or {}), len(rc.get("missing") or [])))
        rkby = {r["c"]: r for r in (rkrow or {}).get("rows", [])}
        if rkrow:
            L.append("- RK3 at h_RK3 (%s entry, equal-time comparison): f calls per step %s (run-time check %s); wall per "
                     "step %s s; t_f %s ms; wall per step ÷ t_f = %s." % (
                         rk_src, rkrow.get("f_calls_per_rk3_step_traced"), rkrow.get("f_calls_per_rk3_step_runtime"),
                         g(rkrow.get("wall_per_rk3_step_s"), "%.4g"), g(rkrow.get("t_f_ms"), "%.2f"),
                         g(rkrow.get("wall_per_rk3_step_over_t_f"), "%.2f")))
        L.append("")
        # ---------------- probe
        if cs["probe"]:
            pr = row(RES, "PROBE|%s|%s" % (case, cs["arm"]))
            if pr:
                L += ["### Probe (20 steps; pass = no failed step and ≥ 18 by E1 or 1e-6)", "",
                      "| M | pass | steps | by E1/1e-6 | clauses | failed at | reason | f-count/step | wall/step s | inner-cap hits |",
                      "|---|---|---|---|---|---|---|---|---|---|"]
                for M, v in sorted((pr.get("tried") or {}).items(), key=lambda kv: int(kv[0])):
                    L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                        M, g(v["pass"]), v["n_steps"], v.get("n_converged"), v.get("stops"), v.get("failed_at_interval"),
                        v.get("fail_reason"), g(v.get("fcount_mean"), "%.1f"), g(v.get("wall_mean_s"), "%.2f"),
                        v.get("inner_cap_hits")))
                e12p = row(e12base, "PROBE|%s|a" % case) or {}
                L += ["", "- M_obs (E15 final config) = %s; long march at M_run = %s. E12 M_obs (ruled 1e-6 rule) = %s." % (
                    p.get("M_obs"), p.get("M_run"), e12p.get("M_obs")), ""]
        # ---------------- Run A
        curves = {}
        if rkby.get(K, {}).get("err") is not None:
            curves["RK3"] = [(rkby[K]["f_calls_cum"], rkby[K]["wall_cum_s"], rkby[K]["err"], "1 (h_RK3)")]
        arms = [cs["arm"]] + (["c"] if cs["kind"] == "heater" else [])
        for arm_, M in [(a_, M_) for a_ in arms for M_ in p["Ms_new"]]:
            eid = "NEW|%s|x%s|%s" % (case, X.mt(M), arm_)
            r = row(RES, eid)
            e12a = "a" if arm_ == "c" else arm_
            armlab = ARMLAB[arm_]
            r12 = row(e12base, "NEW|%s|x%s|%s" % (case, X.mt(M), e12a))
            r12o = row(e12base, "NEW|%s|x%s|%s" % (case, X.mt(M), "a" if e12a == "b" else "b")) if case.startswith("B2") else None
            tag = " (M_run from the probe)" if M == p.get("M_run") and M not in cs["ladder"] else ""
            dtabs = M * h if h else None
            L += ["### Run A — %s at Δt = %d × h_RK3 = %s%s — %s" % (nm, M, g(dtabs, "%.6g"), tag, armlab), ""]
            if r is None or "steps" not in r:
                L += ["Not recorded: %s" % ((r or {}).get("status")), ""]
                continue
            st = r["steps"]
            dx = r.get("dx")
            L += ["| item | value |", "|---|---|",
                  "| case | %s |" % nm, "| scheme and solver steps | %s%s |" % ((SCHEME_TG if case.startswith("TGVr") else SCHEME[cs["kind"]]),
                                                                       " — DIAGNOSTIC ARM: reuse item 2 OFF (items 1+3+5), true G every pass" if arm_ == "c" else ""),
                  "| Δt | %d × h_RK3 = %s |" % (M, g(dtabs, "%.6g")), "| Δx | %s |" % (g(dx[0], "%.6g") if dx else "–"),
                  "| t₀ → T, steps | %s → %s, 1 RK3 start interval (%d RK3 steps) + %d new-scheme steps planned |" % (
                      g(r.get("t0"), "%.8g"), g(r["t0"] + K * h if (r.get("t0") is not None and h) else None, "%.8g"), M,
                      r["n_steps_planned"]),
                  "| why | the final config at this Δt vs E12's best (same start, Δt, end time, reference) |",
                  "| what it does | marches to T_end; errors at the reference checkpoints; per-step stop clause and costs |",
                  "| criterion | no failed step; error ≈ E12's (the stop must not degrade the answer); cost below E12's |",
                  "| result | status %s; %d of %d steps; clauses %s; failed at interval %s (%s); job %s |" % (
                      r["status"], len(st), r["n_steps_planned"], r.get("stops"), r.get("failed_at_interval"),
                      r.get("fail_reason"), ld(RES, eid).get("job_id")), ""]
            # comparison with E12 at the last common error checkpoint
            L += ["| arm | status | steps | failed at | clauses | last common checkpoint j | error there | f-count (E12 measure) "
                  "to there | wall s to there | error ratio E15/E12 | f-count ratio | wall ratio |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            s15 = {s["j"]: s for s in st}
            comps = [("E12 arm %s" % e12a, r12)] + ([("E12 arm %s" % ("a" if e12a == "b" else "b"), r12o)] if r12o else [])
            for lab, rr in comps:
                if not rr or "steps" not in rr:
                    L.append("| %s | not recorded | | | | | | | | | | |" % lab)
                    continue
                s12 = {s["j"]: s for s in rr["steps"]}
                common = sorted(j for j in set(s15) & set(s12) if s15[j].get("err") is not None and s12[j].get("err") is not None)
                jc = common[-1] if common else None
                if jc:
                    f15, w15 = march_totals(r, M, fc_uniform, jc)
                    f12, w12 = march_totals(rr, M, fc_uniform, jc)
                    e15_, e12_ = s15[jc]["err"], s12[jc]["err"]
                else:
                    f15 = w15 = f12 = w12 = e15_ = e12_ = None
                if lab == comps[0][0]:
                    L.append("| E15 " + armlab + " | %s | %d | %s | %s | %s | %s | %s | %s | | | |" % (
                        r["status"], len(st), r.get("failed_at_interval"), r.get("stops"), jc, g(e15_), g(f15, "%.1f"),
                        g(w15, "%.2f")))
                L.append("| %s | %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    lab, rr["status"], len(rr["steps"]), rr.get("failed_at_interval"), rr.get("stops"), jc, g(e12_),
                    g(f12, "%.1f"), g(w12, "%.2f"), g(e15_ / e12_ if (e15_ and e12_) else None),
                    g(f15 / f12 if (f15 and f12) else None), g(w15 / w12 if (w15 and w12) else None)))
            L.append("")
            # per-interval (error checkpoints)
            L += ["| j | t/h_RK3 | E15 error | E15 f-count | E15 wall s | E12 error | E12 f-count | E12 wall s | RK3 error | "
                  "RK3 f-count | RK3 wall s | e_ref | RL |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            s12 = {s["j"]: s for s in (r12 or {}).get("steps", [])}
            for j in range(1, r["n_intervals"] + 1):
                c = j * M
                if j == 1:
                    ne, nf, nw = r["start"].get("err"), r["start"].get("fcount_start"), r["start"]["wall_rk3_s"] + r["start"]["wall_hist_s"]
                    e2 = (r12 or {}).get("start", {}).get("err")
                    f2 = (r12 or {}).get("start", {}).get("fcount_start")
                    w2 = ((r12 or {}).get("start", {}).get("wall_rk3_s") or 0) + ((r12 or {}).get("start", {}).get("wall_hist_s") or 0) if r12 else None
                else:
                    s = s15.get(j)
                    if s is None:
                        break
                    ne, nf, nw = s.get("err"), fc_full(s), s["wall_s"]
                    t = s12.get(j)
                    e2, f2, w2 = (t.get("err"), fc_uniform(t), t["wall_s"]) if t else (None, None, None)
                rr = rkby.get(c, {})
                if ne is None and e2 is None and j not in (1, r["n_intervals"]):
                    continue
                rkw = (rr.get("wall_cum_s", 0) - rkby.get(c - M, {}).get("wall_cum_s", 0)) if rr else None
                rkf = (rr.get("f_calls_cum", 0) - rkby.get(c - M, {}).get("f_calls_cum", 0)) if rr else None
                ee = rr.get("ref_err_est")
                rl = [n_ for n_, e_ in (("E15", ne), ("E12", e2), ("RK3", rr.get("err"))) if e_ and ee and ee > 0.1 * e_]
                L.append("| %d | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    j, c, g(ne), g(nf, "%.1f"), g(nw, "%.3f"), g(e2), g(f2, "%.1f"), g(w2, "%.3f"), g(rr.get("err")),
                    g(rkf), g(rkw, "%.3f"), g(ee), ", ".join(rl)))
            L.append("")
            # per step
            L += ["E15 per step (clause E1 = ŝ ≤ 0.1·e_raw; ŝ = ρ/(1−ρ)·d, ρ = d_k/d_{k−1}; e_raw = ‖(7/1440)Δt⁵N⁽⁴⁾‖ at "
                  "the accepted iterate; e_guarded = max(e_raw, last 3 steps' final e_raw, 1e-7‖G0‖), recorded only):", "",
                  "| j | clause | failed | passes | inner its | true ‖G‖/‖G0‖ | floor/‖G0‖ | e_raw | e_guarded | ŝ | "
                  "true G forced by E1 | n_f | n_L | n_Lκ | f-count | wall s | diag s excluded | min ρ | min p | min T |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for s in st:
                ph = s.get("phys") or {}
                L.append("| %d | %s | %s | %d | %s | %s | %s | %s | %s | %s | %s | %d | %d | %d | %s | %s | %s | %s | %s | %s |" % (
                    s["j"], s["stop_fired"], g(s["failed"]), s["passes"], ",".join(str(x) for x in s["inner_its_per_pass"]),
                    g(s.get("G_final_over_G0")), g(s.get("floor_over_G0")), g(s.get("e_raw_final")),
                    g(s.get("e_guarded_final")), g(s.get("s_hat_final")), s.get("n_true_forced_by_E1"), s["n_f"], s["n_L"],
                    s["n_Lk"], g(fc_full(s), "%.1f"), g(s["wall_s"], "%.3f"), g(s.get("t_diag_s"), "%.3f"),
                    g(ph.get("min_rho"), "%.4g"), g(ph.get("min_p"), "%.4g"), g(ph.get("min_T"), "%.4g")))
            L.append("")
            if ok_end(r):
                fcT, wT = march_totals(r, M)
                curves.setdefault("new (E15 %s)" % armlab, []).append((fcT, wT, r["steps"][-1]["err"], M))
            ns = len(st)
            appendix.append("| %s | %s | %s | %s | %s | %s | %s | %d | %d | %d | %d | %d | %d | n_pred_B %s, E1 history L %s |" % (
                eid, ld(RES, eid).get("job_id"), ld(RES, eid).get("node"), g(r.get("t_f_ms"), "%.2f"),
                g((r.get("unit") or {}).get("t_L_exact_ms", 0) / r["t_f_ms"] if r.get("t_f_ms") else None, "%.3f"),
                g((r.get("unit") or {}).get("t_L_frozen_ms", 0) / r["t_f_ms"] if r.get("t_f_ms") else None, "%.4f"),
                g((r.get("unit") or {}).get("t_fG_ms", 0) / r["t_f_ms"] if r.get("t_f_ms") else None, "%.3f"),
                sum(s["n_f"] for s in st), sum(s["n_L"] for s in st), sum(s["n_Lk"] for s in st),
                sum(s["passes"] for s in st), sum(sum(x or 0 for x in s["inner_its_per_pass"]) for s in st),
                sum(s.get("cg_its_total") or 0 for s in st), sum(s.get("n_pred_B") or 0 for s in st),
                sum(s.get("e1_history_L_extra") or 0 for s in st)) if ns else "| %s | | | | | | | 0 | 0 | 0 | 0 | 0 | 0 | |" % eid)
        # E12 new-scheme points for the flow cases E15 does not rerun (Taylor-Green): used in the equal-error readouts
        if case.startswith("TGVr"):
            e12plan = None
            try:
                e12plan = json.load(open(os.path.join(e12base, "plan_%s.json" % case)))
            except Exception:
                pass
            for M in (e12plan or {}).get("Ms_all", []):
                rr = row(e12base, "NEW|%s|x%s|a" % (case, X.mt(M)))
                if ok_end(rr):
                    fcT, wT = march_totals(rr, M, fc_uniform)
                    curves.setdefault("new (E12 flow config, ruled stop)", []).append((fcT, wT, rr["steps"][-1]["err"], M))
        # ---------------- split runs (Runs B, C)
        spl_t = {}
        for tt in ("t6", "t10"):
            pts = []
            Ms = p["split"].get(tt, [])
            src = {M: (RES, "SPLc|%s|x%s|%s" % (case, X.mt(M), tt)) for M in Ms}
            if tt == "t6":                                       # E12's tau 1e-6 ladder entries complete the 1e-6 curve
                e12plan = None
                try:
                    e12plan = json.load(open(os.path.join(e12base, "plan_%s.json" % case)))
                except Exception:
                    pass
                for M in (e12plan or {}).get("Ms_all", []):
                    if M not in src and row(e12base, "SPLc|%s|x%s" % (case, X.mt(M))):
                        src[M] = (e12base, "SPLc|%s|x%s" % (case, X.mt(M)))
            for M in sorted(src):
                base, eid = src[M]
                sr = row(base, eid)
                if not sr or sr.get("status") != "ok":
                    pts.append((M, None, None, None, (sr or {}).get("status"), "E15" if base == RES else "E12", None))
                    continue
                rows_ = sr["rows"]
                eT = next((x.get("err") for x in rows_ if x["j"] == K // M), None)
                pts.append((M, sum(x["fcount"] for x in rows_), sum(x["wall_s"] for x in rows_), eT, "ok",
                            "E15" if base == RES else "E12", sum(x["counts"]["cg_its"] for x in rows_ if "counts" in x)))
                if base == RES:
                    appendix.append("| %s | %s | %s | %s | | | %s | %d f + %d f_heat | | | %d substeps | | %d | %d CG solves |" % (
                        eid, ld(base, eid).get("job_id"), ld(base, eid).get("node"), g(sr.get("t_f_ms"), "%.2f"),
                        g(sr.get("t_fheat_over_t_f_measured"), "%.3f"),
                        sum(x["counts"]["f_calls"] for x in rows_), sum(x["counts"]["fheat_calls"] for x in rows_),
                        sum(x["n_substeps"] for x in rows_), sum(x["counts"]["cg_its"] for x in rows_),
                        sum(x["counts"]["cg_solves"] for x in rows_)))
            fr = None
            if tt in cs["splitfree"]:
                fr = (RES, "SPLFc|%s|%s" % (case, tt))
            elif tt == "t6" and row(e12base, "SPLFc|%s" % case):
                fr = (e12base, "SPLFc|%s" % case)
            own = None
            if fr:
                sr = row(*fr)
                if sr and sr.get("status") == "ok":
                    own = (sr["n_steps"], sr["fcount_total"], sr["wall_total_s"], sr.get("err_T_end"),
                           "E15" if fr[0] == RES else "E12")
            spl_t[tt] = (pts, own)
            for M, fc_, w_, e_, stt, srcn, _cg in pts:
                if e_ is not None:
                    curves.setdefault("split τ_CG %s" % ("1e-6" if tt == "t6" else "1e-10"), []).append((fc_, w_, e_, M))
            if own and own[3] is not None:
                curves.setdefault("split τ_CG %s" % ("1e-6" if tt == "t6" else "1e-10"), []).append(
                    (own[1], own[2], own[3], "own max"))
        if spl_t:
            L += ["### Runs B/C — RK3 + split heat (Strang; conduction SDIRK2 with Jacobi-CG to τ_CG; flow RK3; own max "
                  "step = acoustic CFL 0.9) — error vs Δt at both tolerances", "",
                  "Case %s; Δx as above; t₀ → T_end = t₀ + %d h_RK3; why: %s; what: one Strang substep per interval of M "
                  "h_RK3 (subdivided if M h_RK3 exceeds its own max step), errors at T_end; criterion: Strang second "
                  "order (local slope ≈ 2) once the CG tolerance no longer limits." % (nm, K, WHY.get(case, "")), "",
                  "| M | Δt | τ_CG 1e-6: error at T_end | slope | f-count | wall s | CG its | src | τ_CG 1e-10: error at T_end | "
                  "slope | f-count | wall s | CG its | src |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            Ms = sorted(set(M for tt in spl_t for M, *_ in spl_t[tt][0]))
            by = {tt: {q[0]: q for q in spl_t[tt][0]} for tt in spl_t}
            prev = {}
            for M in Ms:
                cells = []
                for tt in ("t6", "t10"):
                    q = by.get(tt, {}).get(M)
                    if q is None:
                        cells += ["–"] * 6
                        continue
                    _, fc_, w_, e_, stt, srcn, cg = q
                    sl = None
                    if e_ and prev.get(tt) and prev[tt][1]:
                        sl = math.log(e_ / prev[tt][1]) / math.log(M / prev[tt][0])
                    if e_:
                        prev[tt] = (M, e_)
                    cells += [g(e_) if stt == "ok" else str(stt), g(sl, "%.2f"), g(fc_, "%.1f"), g(w_, "%.2f"), g(cg), srcn]
                L.append("| %d | %s | %s |" % (M, g(M * h if h else None, "%.4g"), " | ".join(cells)))
            for tt in ("t6", "t10"):
                own = spl_t.get(tt, (None, None))[1]
                if own:
                    L.append("| own max (τ %s) | %d steps, mean %s h | %s | | %s | %s | | %s | | | | | | |" % (
                        "1e-6" if tt == "t6" else "1e-10", own[0], g(K / max(own[0], 1), "%.3g"), g(own[3]),
                        g(own[1], "%.1f"), g(own[2], "%.2f"), own[4]))
            L.append("")
        # ---------------- cost-error curves and equal-error readouts
        if curves:
            L += ["### %s: cost–error points at T_end and the equal-error / equal-cost readouts" % nm, "",
                  "| method | M | error at T_end | f-count to T_end | wall s to T_end |", "|---|---|---|---|---|"]
            for m, pts in curves.items():
                for fc_, w_, e_, M in sorted(pts, key=lambda q: (q[0] or 0)):
                    L.append("| %s | %s | %s | %s | %s |" % (m, M, g(e_), g(fc_, "%.1f"), g(w_, "%.2f")))
            L += ["", "Log–log interpolation on each split curve at each new-scheme point (equal error → the split's cost; "
                  "equal cost → the split's error). Ratio = split cost / new-scheme cost (> 1: the new scheme is cheaper at "
                  "equal error).", "",
                  "| new-scheme point | its error | its f-count | its wall s | competitor | f-count at equal error (ratio) | "
                  "wall s at equal error (ratio) | error at equal f-count | error at equal wall |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for m, pts in curves.items():
                if not m.startswith("new"):
                    continue
                for fc_, w_, e_, M in pts:
                    for comp in ("split τ_CG 1e-6", "split τ_CG 1e-10"):
                        cp = curves.get(comp, [])
                        fe = interp([(q[2], q[0]) for q in cp], e_)
                        we = interp([(q[2], q[1]) for q in cp], e_)
                        L.append("| %s at %s× | %s | %s | %s | %s | %s (%s) | %s (%s) | %s | %s |" % (
                            m, M, g(e_), g(fc_, "%.1f"), g(w_, "%.2f"), comp, g(fe, "%.1f"),
                            g(fe / fc_ if (fe and fc_) else None, "%.3g"), g(we, "%.2f"),
                            g(we / w_ if (we and w_) else None, "%.3g"), g(interp([(q[0], q[2]) for q in cp], fc_)),
                            g(interp([(q[1], q[2]) for q in cp], w_))))
            L += ["", "('–' = the point lies outside that curve's range: no interpolation, no extrapolation.)", ""]
        dump[case] = {"h": h, "K": K, "curves": curves,
                      "split_by_M": {tt: [list(q[:4]) for q in v[0]] for tt, v in spl_t.items()}}
        # ---------------- Run D
        for arm_, M in [(a_, M_) for a_ in ([cs["arm"]] + (["c"] if cs["kind"] == "heater" else [])) for M_ in cs["lock"]]:
            eid = "LOCK|%s|x%s" % (case, X.mt(M)) + ("|c" if arm_ == "c" else "")
            r = row(RES, eid)
            L += ["### Run D — answer check, %s at Δt = %d × h_RK3 = %s (10-step lockstep) — %s" % (
                nm, M, g(M * h if h else None, "%.6g"), ARMLAB[arm_]), ""]
            if not r or "steps" not in r:
                L += ["Not recorded: %s" % ((r or {}).get("status")), ""]
                continue
            L += ["Case %s; scheme: final config (%s) from the history carried by the tight answer; tight solve = E14 code "
                  "(true G, FD chord at u_n, items %s, target 1e-9‖G0‖, 50-pass cap, 8-pass stall end, answer = smallest "
                  "true ‖G‖), run twice at steps 1 and 2; one-step error = ‖u_tight − u_RK3(h/2)‖; criterion ‖u − "
                  "u_tight‖ ≤ 0.1 × one-step error. Result: %s of %d steps pass; ratio min / median / max = %s / %s / %s; "
                  "tight spread (max over steps 1–2) = %s × one-step error (judgeable: %s); status %s." % (
                      nm, (SCHEME_TG if case.startswith("TGVr") else SCHEME[cs["kind"]]), r.get("tight_items"), r.get("n_pass"), len(r["steps"]), g(r.get("ratio_min")),
                      g(r.get("ratio_median")), g(r.get("ratio_max")), g(r.get("tight_spread_max")), g(r.get("judgeable")),
                      r.get("status")), "",
                  "| step | one-step error | RK3 own error | tight stop | tight best pass | tight ‖G‖/‖G0‖ | tight repeat / err | "
                  "clause | passes | inner its | true ‖G‖/‖G0‖ | e_raw | ŝ | ‖u − u_tight‖ / err | pass | its one-step error | "
                  "f-count | wall s |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for s in r["steps"]:
                f_ = s.get("final_config") or {}
                tg = s.get("tight") or {}
                L.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    s["step"], g(s.get("one_step_err")), g(s.get("rk3_self_err_est")), tg.get("stop"), tg.get("best_pass"),
                    g(tg.get("G_final_true_over_G0")), g((s.get("tight_repeat") or {}).get("diff_over_one_step_err")),
                    f_.get("stop_fired"), f_.get("passes"), ",".join(str(x) for x in f_.get("inner_its_per_pass") or []),
                    g(f_.get("G_final_over_G0")), g(f_.get("e_raw_final")), g(f_.get("s_hat_final")),
                    g(f_.get("answer_ratio")), g(f_.get("answer_pass")), g(f_.get("one_step_err")),
                    g(fc_full(f_) if f_ else None, "%.1f"), g(f_.get("wall_s"), "%.3f")))
            L.append("")
        # ---------------- RK3 certificate (Run B and all cases)
        if rkby:
            L += ["### Reference certificate (%s RK3 entry; observed order, never p = 3)" % rk_src, "",
                  "| t/h_RK3 | ‖u_{h/2} − u_{h/4}‖ | ‖u_h − u_{h/2}‖ | observed p | e_ref | RK3 error | RK3 f calls cum | "
                  "RK3 wall s cum | RL (RK3) |", "|---|---|---|---|---|---|---|---|---|"]
            for c in sorted(Cset):
                rr = rkby.get(c)
                if not rr or rr.get("err") is None:
                    continue
                ee, er = rr.get("ref_err_est"), rr.get("err")
                L.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    c, g(rr.get("d1")), g(rr.get("d2")), g(rr.get("p_obs"), "%.2f"), g(ee), g(er), g(rr.get("f_calls_cum")),
                    g(rr.get("wall_cum_s"), "%.2f"), g(bool(ee and er and ee > 0.1 * er))))
            L.append("")
    L += appendix + [""]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(dump, open(os.path.join(os.path.dirname(OUT), "E15_curves.json"), "w", encoding="utf-8"), indent=1, default=str)
    open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
