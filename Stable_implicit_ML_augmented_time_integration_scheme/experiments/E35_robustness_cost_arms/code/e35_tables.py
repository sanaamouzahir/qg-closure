"""E35 section 1.6: the screening table (Stop 1), generated from the result JSONs only (results/save, results/replays,
results/marches, results/rk3, results/m8, results/m9).  Pure python + numpy (rk3 state differences); no jax.

  python e35_tables.py            -> results/tables_E35.md and results/screening_E35.json

Tables:
  0. Saved steps and base replays: CPU rerun vs the GPU record (same passes / clause / inner its at every step up to the
     failure; max relative |G_k| difference), the base replay bit for bit against the saved CPU step, the documented
     CPU-vs-GPU tolerance reading.
  R. One table per robustness arm (cases as rows): base reproduced, the failing step under the arm (clause, accepted,
     passes, G_final/G0, monotone), the two controls (accepted, passes vs base, |du| vs the base step), f and passes vs
     base, the arm's own record (one line), the mechanism reading; promotion per spec 1.6.
  C. Class C (R10, R9 on the limiter steps): the L1 quantities.
  M. Cost arms on the short marches (case x M rows): f, passes, inner, end error vs the base march; the row's rule.
  M8 / M9: the degree-4 denominator verdict (rho map) and the 1D epsilon signature (orders against epsilon).
Control harm (declared reading of "does no harm: same acceptance, pass count within one, error change at round-off"):
  harm = acceptance changed, or |passes - base| > 1, or |du| > e_est of the base step (the step error itself);
  |du| is printed against both ||u|| (round-off <= 1e-11) and e_est, so the reader sees which regime it is in.
"""
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e35_steps as ST      # noqa: E402

E35 = os.path.dirname(HERE)
RES = os.path.join(E35, "results")
ROUNDOFF_REL = 1e-11


def g(x, f="%.3g"):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    try:
        return f % x
    except TypeError:
        return str(x)


def load(pattern):
    out = {}
    for p in sorted(glob.glob(os.path.join(RES, pattern))):
        try:
            out[os.path.basename(p)[:-5]] = json.load(open(p))
        except Exception:                          # noqa: BLE001
            pass
    return out


def rep(R, sid, slot, arm):
    return R.get("%s__%s__%s" % (sid, slot, arm))


def final_ratio(sm):
    gs = [x for x in (sm.get("G_over_G0") or []) if x is not None]
    return gs[-1] if gs else None


def mechanism(arm, r, base):
    """One-line mechanism reading from the arm's own record (no judgement beyond the numbers)."""
    if r is None:
        return "not run"
    sm = r.get("summary") or {}
    rec = r.get("records") or {}
    if arm == "R1":
        gs = [x for x in (sm.get("G_over_G0") or []) if x is not None]
        if len(gs) >= 12:
            tail = gs[10:]
            falling = all(tail[i + 1] < tail[i] for i in range(len(tail) - 1))
            return "passes 11-%d: residual %s (%s)" % (len(gs) - 1, "keeps falling" if falling else "stalls/oscillates",
                                                      "slow contraction" if falling else "not a cap problem")
        return "ended at pass %s by %s (the cap did not bind)" % (sm.get("passes"), sm.get("clause"))
    if arm == "R2":
        al = [x.get("alpha") for x in rec.get("r2") or []]
        return "alpha per pass %s; %s rejected residuals" % (al, (r.get("rec") or {}).get("e35_r2_rejected"))
    if arm == "R3":
        r3 = rec.get("r3") or []
        return ("theta %s (min rho %s, min p %s at u^P)" % (g(r3[0].get("theta")), g(r3[0].get("min_rho_u0")),
                                                          g(r3[0].get("min_p_u0"))) if r3 else
                "u^P admissible: safeguard not fired (= base)")
    if arm == "R5":
        return "eta per pass %s" % ["%.1e" % x.get("eta") for x in rec.get("r5") or []]
    if arm == "R6":
        r6 = rec.get("r6") or []
        return "%d lagged passes, %d fresh re-checks" % (len(r6), sum(1 for x in r6 if "G_fresh" in x))
    if arm in ("R9", "R9d"):
        res9 = [x["rescue"] for x in rec.get("r9") or [] if "rescue" in x]
        fired = [x for x in rec.get("r9") or [] if x.get("fired")]
        if res9:
            return "cycle at pass %s; rescue %s; ts1 defect %s" % (fired[0].get("pass") if fired else "?",
                                                                  "accepted" if res9[0].get("rescued") else "FAILED",
                                                                  g((res9[0].get("ts1_defect_estimate") or {})
                                                                    .get("value")))
        return "no cycle detected (%s)" % [x.get("cond") for x in rec.get("r9") or []]
    if arm == "R7":
        return "extra corrections %s; heat CG per M^-1 %s (base %s)" % (
            (rec.get("heat") or {}).get("n_rich_extra"), g(sm.get("heat_cg_per_Minv")),
            g(((base or {}).get("summary") or {}).get("heat_cg_per_Minv")))
    if arm == "R8":
        return "factor at u^P (%s constructions); heat CG per M^-1 %s (base %s)" % (
            (rec.get("heat") or {}).get("r8_frozen_at_uP"), g(sm.get("heat_cg_per_Minv")),
            g(((base or {}).get("summary") or {}).get("heat_cg_per_Minv")))
    if arm == "R4":
        return "passes %s vs base %s; inner %s" % (sm.get("passes"), ((base or {}).get("summary") or {}).get("passes"),
                                                  sm.get("inner_its_per_pass"))
    if arm == "R11":
        tc = r.get("tangent_cost") or {}
        return "tangent products %s at %s f each" % (sm.get("n_jvp_exact"), g(tc.get("jvp_over_f")))
    if arm.startswith("R10"):
        lm = r.get("limiter") or {}
        return "theta0 = hard at u_n %s / final %s; |G_hard(final)| %s; f_hard vs f_arm %s" % (
            g(lm.get("theta0_equals_hard_un")), g(lm.get("theta0_equals_hard_final")),
            g(lm.get("G_final_hard_l2w")), g(lm.get("f_hard_vs_f_arm_rel_at_final")))
    return ""


def control_harm(r, b):
    if r is None or b is None:
        return None, "not run"
    sa, sb = r.get("summary") or {}, b.get("summary") or {}
    du = r.get("du_vs_saved_base") or {}
    harm = []
    if sa.get("accepted") != sb.get("accepted"):
        harm.append("acceptance")
    if sa.get("passes") is not None and sb.get("passes") is not None and abs(sa["passes"] - sb["passes"]) > 1:
        harm.append("passes %s vs %s" % (sa["passes"], sb["passes"]))
    oe = du.get("over_e_est_base")
    if oe is not None and oe > 1.0:
        harm.append("|du| = %.2g e_est" % oe)
    regime = ("round-off" if (du.get("rel") is not None and du["rel"] <= ROUNDOFF_REL) else
              "solve level" if (oe is not None and oe <= 1.0) else "-")
    return (not harm), ("%s acc %s p %s du/u %s du/e %s [%s]" % ("ok" if not harm else "HARM: " + ", ".join(harm),
                                                                 g(sa.get("accepted")), sa.get("passes"),
                                                                 g(du.get("rel"), "%.1e"), g(oe, "%.1e"), regime))


def main():
    R = load("replays/*.json")
    SV = load("save/*.json")
    MA = load("marches/*.json")
    L = ["# E35 laptop screening (Stop 1) - generated by code/e35_tables.py from the result JSONs only", ""]
    summ = {"robust": {}, "cost": {}, "class_c": {}}
    # ---- 0. saved steps and base replays
    L += ["## 0. Saved steps, CPU rerun vs GPU record, base replay", "",
          "| step | case | M | recon | recorded failure | CPU failure | controls | CPU = GPU (passes, clause, inner) at "
          "every step | max rel |G| diff (fail step) | base replay bitwise (fail / early / late) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for sid, s in ST.STEPS.items():
        sv = SV.get(sid) or {}
        man = sv.get("manifest") or {}
        traj = sv.get("trajectory_vs_gpu") or []
        failt = next((t for t in traj if t["key"] == (man.get("slots") or {}).get("fail")), None)
        bw = []
        for slot in ST.SLOTS:
            b = rep(R, sid, slot, "base")
            bw.append(g(b.get("bitwise_vs_saved")) if b else "-")
        L.append("| %s | %s | %s | %s | j=%s %s | %s | %s | %s | %s | %s |" % (
            sid, s["case"], s["M"], s["recon"], s["j_fail"], s["clause"],
            (man.get("slots") or {}).get("fail") if man else ("L1 history" if s["source"] == "l1" else "not saved"),
            "/".join(str((man.get("slots") or {}).get(k)) for k in ("ctl_early", "ctl_late")) if man else "-",
            g(sv.get("all_steps_same_passes_clause_inner")) if sv else "-",
            g(((failt or {}).get("vs_gpu") or {}).get("G_max_rel_diff"), "%.2e"), " / ".join(bw)))
    L += ["", "Documented CPU-vs-GPU tolerance: the GPU cells are bitwise only on the same device kind (deterministic "
          "XLA ops per device type); on the laptop CPU the base replay is checked bit for bit against the CPU rerun of "
          "the same cell, and the CPU rerun against the GPU record in passes, clause and inner iterations at every step "
          "with the max relative |G_k| difference printed (L1 reached 4e-9 on the same harness).", ""]
    # ---- R. robustness arms
    arms_r = ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R9d", "R11")
    for arm in arms_r:
        L += ["## Arm %s" % arm, "", "| step | base: clause, passes, f | arm: clause, accepted, passes, G_end/G0, monotone, "
              "f (law) | control early | control late | mechanism |", "|---|---|---|---|---|---|"]
        rescued, harmed, ran = [], [], 0
        for sid in ST.STEPS:
            if arm not in ST.arms_for(sid):
                continue
            b = rep(R, sid, "fail", "base")
            r = rep(R, sid, "fail", arm)
            if r is None and b is None:
                continue
            ran += 1
            sb = (b or {}).get("summary") or {}
            sa = (r or {}).get("summary") or {}
            cells = []
            for slot in ("ctl_early", "ctl_late"):
                ok, txt = control_harm(rep(R, sid, slot, arm), rep(R, sid, slot, "base"))
                cells.append(txt)
                if ok is False:
                    harmed.append("%s %s" % (sid, slot))
            if r and sa.get("accepted") and not sb.get("accepted") and sa.get("monotone_residual"):
                rescued.append(sid)
            law = (sa.get("f_law_arm") or {}).get("ok")
            L.append("| %s | %s, %s, %s | %s | %s | %s | %s |" % (
                sid, sb.get("clause"), sb.get("passes"), sb.get("n_f"),
                ("%s, %s, %s, %s, %s, %s (%s)" % (sa.get("clause"), g(sa.get("accepted")), sa.get("passes"),
                                                  g(final_ratio(sa)), g(sa.get("monotone_residual")), sa.get("n_f"),
                                                  "law ok" if law else ("law n/a" if law is None else "LAW FAIL")))
                if r else "not run", cells[0], cells[1], mechanism(arm, r, b)))
        prom = bool(rescued) and not harmed
        summ["robust"][arm] = {"rescued_failing_steps": rescued, "harmed_controls": harmed, "rows": ran,
                               "promoted_by_rule": prom}
        L += ["", "Promotion (spec 1.6: turns >= 1 failing step into an accepted step with a monotone residual and harms "
              "no control): **%s** (rescued %s; harmed %s)" % ("PROMOTE" if prom else "drop" if ran else "not run",
                                                               rescued or "none", harmed or "none"), ""]
    # ---- C. class C limiter diagnostics
    L += ["## Class C: R10 (continuous limiter, small delta, exact tangent) and R9 on the limiter steps", "",
          "| step | arm | clause, accepted, passes, monotone | theta0 = hard (u_n / final) | faces theta<1 (u_n) | "
          "sum(1-theta) (u_n) | |G| under hard f at the end (l2w) | FD one-sided err (random dir, u_n) | f change: "
          "|u_RK3,arm - u_RK3,hard| / e_est |", "|---|---|---|---|---|---|---|---|---|"]
    rk = load("rk3/*.json")
    for sid, s in ST.STEPS.items():
        if not s.get("limiter"):
            continue
        for arm in ("base", "R10_rh", "R10_d001", "R10_d002", "R9", "R9d"):
            r = rep(R, sid, "fail", arm)
            if r is None:
                continue
            sm = r.get("summary") or {}
            lm = r.get("limiter") or ((r.get("l1_result") or {}).get("post") or {})
            st_un = lm.get("stats_un") or [None] * 6
            fdr = next((x for x in lm.get("fd_consistency_at_un") or [] if x.get("dir") == "random"), {})
            ratio = None
            ra, rb = rk.get("%s__%s" % (sid, arm)), rk.get("%s__base" % sid)
            if ra and rb and os.path.exists(ra.get("path", "")) and os.path.exists(rb.get("path", "")):
                import numpy as np
                ua, ub = np.load(ra["path"]), np.load(rb["path"])
                sc = np.max(np.abs(ub.reshape(5, -1)), axis=1).reshape(5, 1, 1, 1)
                d = float(np.sqrt(np.mean(((ua - ub) / sc) ** 2)))
                ratio = d / rb["e_est_base"] if rb.get("e_est_base") else None
            L.append("| %s | %s | %s, %s, %s, %s | %s / %s | %s | %s | %s | %s | %s |" % (
                sid, arm, sm.get("clause"), g(sm.get("accepted")), sm.get("passes"), g(sm.get("monotone_residual")),
                g(lm.get("theta0_equals_hard_un")), g(lm.get("theta0_equals_hard_final")), g(st_un[0]), g(st_un[1]),
                g(lm.get("G_final_hard_l2w")), g(fdr.get("one_sided"), "%.2e"), g(ratio, "%.3f")))
            summ["class_c"]["%s__%s" % (sid, arm)] = {"accepted": sm.get("accepted"), "rk3_ratio": ratio}
    L += ["", "Reading rule (spec 1.4): R10 is a final-set-up candidate if the cycle is removed, the f change is <= 0.1 "
          "e_est (L1's rule; the RK3 norm here = RMS of the field-max-scaled difference, the L1 table's scheme norm "
          "of u_n) and the theta = 0 face set equals the hard limiter's.", ""]
    # ---- M. cost arms
    L += ["## Cost arms (short marches, laptop CPU; f and counted f-equivalents only, no wall comparison)", "",
          "| case | M | arm | status | f_total (base) | df % | passes (base) | inner total (base) | inner/pass | "
          "heat CG / factor solve (base) | err_end (base) | derr % | rule |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rules = {"M1": "f falls >= 5 % at |derr| <= 10 %", "M2_m5": "beats m = 10 on inner/pass AND f-equivalents",
             "M2_m20": "beats m = 10 on inner/pass AND f-equivalents", "M3": "recorded (f, passes, error)",
             "M4": "recorded (passes, |G0|)", "M5": "recorded (inner total, passes, error)",
             "M6": "inner/pass unchanged within +-1 and CG its per factor recorded -> promoted if unchanged",
             "M7": "CG its per factor (pe_run only; base = pe_run base)"}
    for k, m in sorted(MA.items()):
        if m.get("arm") == "base":
            continue
        bk = "%s__x%s__base%s" % (m["case"], ("%g" % m["M"]).replace(".", "p"),
                                  "" if m.get("set") in (None, "pe_pfloor") else "__" + m["set"])
        b = MA.get(bk) or {}
        df = (100.0 * (m["f_total"] / b["f_total"] - 1.0)) if (b.get("f_total") and m.get("f_total")) else None
        de = (100.0 * (m["err_end"] / b["err_end"] - 1.0)) if (b.get("err_end") and m.get("err_end")) else None
        ipp = m.get("inner_per_pass_mean")
        verdict = None
        if m["arm"] == "M1" and df is not None and de is not None:
            verdict = df <= -5.0 and abs(de) <= 10.0
        elif m["arm"] in ("M2_m5", "M2_m20") and b:
            verdict = (ipp is not None and b.get("inner_per_pass_mean") is not None and ipp < b["inner_per_pass_mean"]
                       and m.get("fcount_f_equivalents_steps", 1e300) < b.get("fcount_f_equivalents_steps", 0))
        elif m["arm"] == "M6" and b and ipp is not None and b.get("inner_per_pass_mean") is not None:
            verdict = abs(ipp - b["inner_per_pass_mean"]) <= 1.0
        L.append("| %s | %s | %s | %s | %s (%s) | %s | %s (%s) | %s (%s) | %s | %s (%s) | %s (%s) | %s | %s: %s |" % (
            m["case"], m["M"], m["arm"], m.get("status"), m.get("f_total"), b.get("f_total"), g(df, "%+.1f"),
            m.get("passes"), b.get("passes"), m.get("inner_total"), b.get("inner_total"), g(ipp, "%.1f"),
            g(m.get("heat_cg_per_factor_solve_mean"), "%.1f"), g(b.get("heat_cg_per_factor_solve_mean"), "%.1f"),
            g(m.get("err_end"), "%.4e"), g(b.get("err_end"), "%.4e"), g(de, "%+.1f"), rules.get(m["arm"], ""),
            g(verdict)))
        summ["cost"][k] = {"df_pct": df, "derr_pct": de, "rule_met": verdict}
    # ---- M8 / M9
    m8p = os.path.join(RES, "m8", "m8_design.json")
    if os.path.exists(m8p):
        m8 = json.load(open(m8p))
        L += ["", "## M8 degree-4 denominator (rho map first)", "",
              "| layout | sup|P/E - e^x| | poly-exact residual | max rho (refined) | rho <= 1 | set file |", "|---|---|---|---|---|---|"]
        c = m8.get("control_pe_pfloor") or {}
        L.append("| pe_pfloor (control, degree 5) | %s | - | %s | %s | - |" % (g(c.get("P_abs_floor_deg5"), "%.3e"),
                                                                            g(c.get("max_rho"), "%.15f"), g(c.get("pass"))))
        for lay, v in (m8.get("layouts") or {}).items():
            L.append("| %s | %s | %s | %s | %s | %s |" % (lay, g(v.get("P_abs_floor"), "%.3e"),
                                                        g(v.get("poly_exact_residual"), "%.1e"),
                                                        g(v.get("max_rho_refined"), "%.15f"), g(v.get("rho_pass")),
                                                        v.get("set_file", "-")))
        summ["m8"] = m8.get("verdict")
    for p in sorted(glob.glob(os.path.join(RES, "m9", "m9_*.json"))):
        m9 = json.load(open(p))
        L += ["", "## M9 1D epsilon signature (%s; oracle start, tight solve)" % m9.get("set"), "",
              "| arm | err M=16 | M=8 | M=4 | M=2 | orders 8->16 / 4->8 / 2->4 |", "|---|---|---|---|---|---|"]
        for arm, od in (m9.get("orders") or {}).items():
            cl = m9["cells"]
            L.append("| %s | %s | %s | %s | %s | %s |" % (arm, *[g((cl.get("%s_%d" % (arm, M)) or {}).get("err"), "%.4e")
                                                               for M in (16, 8, 4, 2)],
                                                      " / ".join(g(od.get(k), "%.2f") for k in ("8->16", "4->8", "2->4"))))
        L.append("")
        L.append("Identity (os1e-7 override vs the un-overridden production step): %s" % m9.get("identity_os1e-7_vs_base"))
        summ.setdefault("m9", {})[m9.get("set")] = m9.get("orders")
    out = "\n".join(L) + "\n"
    os.makedirs(RES, exist_ok=True)
    open(os.path.join(RES, "tables_E35.md"), "w", newline="\n").write(out)
    json.dump(summ, open(os.path.join(RES, "screening_E35.json"), "w", newline="\n"), indent=1, default=str)
    print("wrote results/tables_E35.md (%d replay, %d save, %d march JSONs)" % (len(R), len(SV), len(MA)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
