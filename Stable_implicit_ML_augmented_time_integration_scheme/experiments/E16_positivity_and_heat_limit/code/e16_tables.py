"""E16 tables (pure python, no jax).  Usage: python e16_tables.py RESULTS_DIR OUT_MD [OLD_157C_JSON]
Reads results/entries/*.json (rows) and writes the markdown tables of report/E16_tables.md."""
import glob
import json
import math
import os
import statistics as stt
import sys

UNIT_NAME = {"HOT_64": "Δt_cond", "H1_128": "Δt_RK3"}


def load(res, eid):
    p = os.path.join(res, "entries", eid.replace("|", "__") + ".json")
    try:
        return json.load(open(p, encoding="utf-8"))["row"]
    except Exception:
        return None


def g(x, n=3):
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    try:
        x = float(x)
    except Exception:
        return str(x)
    if not math.isfinite(x):
        return str(x)
    if x == 0:
        return "0"
    if 1e-3 <= abs(x) < 1e4:
        return ("%." + str(n) + "g") % x
    return ("%." + str(max(n - 1, 1)) + "e") % x


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def med(xs):
    xs = [x for x in xs if x is not None]
    return stt.median(xs) if xs else None


def ref_wall(ref, c):
    for r in (ref or {}).get("rows", []):
        if r["c"] == c:
            return r["wall_cum_s"]
    return None


def own_err_max(ref, cmax=None):
    v = [r.get("own_err") for r in (ref or {}).get("own_error_rows", []) if r.get("own_err") is not None
         and (cmax is None or r["c"] <= cmax)]
    return max(v) if v else None


def first_loss_text(s):
    fl = (s.get("e16") or {}).get("first_positivity_loss")
    if not fl:
        return None
    return "%s: %s at cell %s (value %s)" % (fl.get("stage"), fl.get("field"), fl.get("cell"), g(fl.get("value")))


def min_over(steps, key, which):
    vals = []
    for s in steps:
        e = s.get("e16") or {}
        if which in ("u0", "all") and e.get("pos_u0"):
            vals.append(e["pos_u0"].get(key))
        if which in ("pass", "all"):
            vals += [p.get(key) for p in e.get("pos_per_pass") or [] if key in p]
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    fin = [v for v in vals if math.isfinite(v)]
    return min(fin) if len(fin) == len(vals) else float("nan")


def inner_all(steps):
    return [x for s in steps for x in (s.get("inner_its_per_pass") or []) if x is not None]


def stops_text(st):
    return ", ".join("%s %d" % (k, v) for k, v in sorted((st or {}).items()))


def cell_summary(row, ref):
    ss = row.get("steps") or []
    nint = row["n_intervals"]
    M = row["M"]
    j_end = row["failed_at_interval"] or (ss[-1]["j"] if ss else 1)
    errs = [s.get("err") for s in ss if s.get("err") is not None]
    return {"ss": ss, "M": M, "nint": nint, "j_end": j_end, "errs": errs,
            "rk3_wall_window": ref_wall(ref, nint * M), "rk3_wall_to_end": ref_wall(ref, j_end * M)}


def case_a(res, L):
    case = "HOT_64"
    ref = load(res, "REF|%s" % case)
    L += ["## Case A — hot conduction bump 64³: three ways to start the chord iteration", ""]
    L += ["**Run description.** Case: hot conduction bump, 64³, Δx = 1/64, gas at rest, uniform T = 0.392556 and "
          "p = 6.0e-4, Gaussian temperature bump of peak 4× the background and width 6 cells, κ = 0.216 T³, no "
          "heater, built state at t = 0. Step unit Δt_cond = 3.2305e-8 (RK3 conduction step); acoustic step 1.13e-2. "
          "Scheme: the adopted configuration (SPEC D1), three arms that differ only in how each step's chord "
          "iteration starts (SPEC D2). Ladder Δt = 200, 500, 1000, 3000 Δt_cond = 6.461e-6, 1.615e-5, 3.230e-5, "
          "9.691e-5; each from the built state: one RK3 interval (M RK3 steps at Δt_cond), then 30 scheme steps "
          "(t = 0 → 31·M·Δt_cond) or until failure. Why: on this state the production first chord pass sent p and "
          "T negative at the bump centre for Δt ≥ 500 Δt_cond (E11 Track D, row 133). What it does: tests whether "
          "starting from u_n, or damping only the first update, keeps the iteration positive. Criterion: a cell "
          "counts if no step fails and ≥ 27 of 30 steps are accepted by E1.", ""]
    if ref:
        L += ["**Reference.** RK3 at Δt_cond, t = 0 → %s Δt_cond; status %s; %d checkpoints; wall per RK3 step %s s "
              "(%s t_f); f calls per RK3 step traced %s, at run time %s; t_f = %s ms. RK3 own error (8/7)|u_h − u_h/2| "
              "up to 6000 Δt_cond: max %s." % (
                  g(max(ref.get("points") or [0])), ref.get("status"), len(ref.get("rows") or []),
                  g(ref.get("wall_per_rk3_step_s")), g(ref.get("wall_per_rk3_step_over_t_f")),
                  g(ref.get("f_calls_per_rk3_step_traced")), g(ref.get("f_calls_per_rk3_step_runtime")),
                  g(ref.get("t_f_ms")), g(own_err_max(ref))), ""]
        L += ["| c (Δt_cond) | RK3 own error | min p of reference | min T of reference |", "|---|---|---|---|"]
        rr = {r["c"]: r for r in ref.get("rows", [])}
        for r in ref.get("own_error_rows", []):
            q = rr.get(r["c"], {})
            L.append("| %d | %s | %s | %s |" % (r["c"], g(r.get("own_err")), g(q.get("min_p")), g(q.get("min_T"))))
        L.append("")
    else:
        L += ["**Reference.** not recorded.", ""]
    L += ["### A1. Summary per arm and Δt", "",
          "| arm | Δt (M Δt_cond = abs) | steps done / 30 | counts | by E1 | stops | failed at (step, clause) | "
          "positivity first lost (stage, field, cell) | passes mean / max | inner its per pass median / max | "
          "final ‖G‖/‖G0‖ max | min p after u0 / after passes | min T after u0 / after passes | λ used | "
          "error step 1 / last / max | n_f per step | f-equiv per step | wall per step s | RK3 wall over window s |",
          "|" + "---|" * 19]
    best = {}
    for arm in ("i", "ii", "iii"):
        for M in (200, 500, 1000, 3000):
            row = load(res, "NEW|%s|x%d|%s" % (case, M, arm))
            if row is None:
                L.append("| %s | %d | not recorded |" % (arm, M) + " |" * 16)
                continue
            if "steps" not in row:
                L.append("| %s | %d | %s |" % (arm, M, row.get("status")) + " |" * 16)
                continue
            c = cell_summary(row, ref)
            ss = c["ss"]
            fs = next((s for s in ss if s.get("failed")), None)
            fl = next((first_loss_text(s) for s in ss if first_loss_text(s)), None)
            inn = inner_all(ss)
            lams = [(s.get("e16") or {}).get("lambda") for s in ss]
            lam_txt = "–" if arm != "iii" else ", ".join("%g×%d" % (v, lams.count(v)) for v in sorted(set(
                x for x in lams if x is not None), reverse=True)) or "–"
            if arm == "iii" and any((s.get("e16") or {}).get("no_positive_lambda") for s in ss):
                lam_txt += " (no positive λ in %d steps)" % sum(1 for s in ss if (s.get("e16") or {}).get(
                    "no_positive_lambda"))
            if row.get("counts"):
                best[arm] = max(best.get(arm, 0), M)
            L.append("| %s | %d = %s | %d | %s | %d | %s | %s | %s | %s / %s | %s / %s | %s | %s / %s | %s / %s | %s | "
                     "%s / %s / %s | %s | %s | %s | %s |" % (
                         arm, M, g(row["dt"], 4), len(ss), g(bool(row.get("counts"))), row.get("n_E1", 0),
                         stops_text(row.get("stops")),
                         ("%d, %s" % (fs["j"] - 1, fs["stop_fired"])) if fs else "–", fl or "–",
                         g(mean([s["passes"] for s in ss])), g(max([s["passes"] for s in ss] or [None]) if ss else None),
                         g(med(inn)), g(max(inn) if inn else None),
                         g(max([s.get("G_final_over_G0") or 0 for s in ss]) if ss else None),
                         g(min_over(ss, "min_p", "u0")), g(min_over(ss, "min_p", "pass")),
                         g(min_over(ss, "min_T", "u0")), g(min_over(ss, "min_T", "pass")), lam_txt,
                         g(c["errs"][0] if c["errs"] else None), g(c["errs"][-1] if c["errs"] else None),
                         g(max(c["errs"]) if c["errs"] else None),
                         g(mean([s.get("n_f") for s in ss])), g(mean([s.get("fcount") for s in ss])),
                         g(mean([s.get("wall_s") for s in ss])), g(c["rk3_wall_window"])))
    L += ["", "Steps are numbered 1 … 30 after the RK3 start interval (step k = interval k + 1). 'counts' = no failed "
          "step and ≥ 27 of 30 steps accepted by the E1 clause. RK3 wall over window = measured RK3 wall from t = 0 "
          "to 31·M Δt_cond (the cell's full planned window).", ""]
    L += ["**Largest Δt that completes (counts), per arm:** " + "; ".join(
        "arm %s: %s" % (a, ("%d Δt_cond" % best[a]) if a in best else "none") for a in ("i", "ii", "iii")), ""]
    L += ["### A2. Every failure: step, pass, field and cell where positivity was lost", ""]
    nf = 0
    for arm in ("i", "ii", "iii"):
        for M in (200, 500, 1000, 3000):
            row = load(res, "NEW|%s|x%d|%s" % (case, M, arm))
            if not row or "steps" not in row:
                continue
            for s in row["steps"]:
                if not s.get("failed"):
                    continue
                nf += 1
                e = s.get("e16") or {}
                L.append("- arm %s, Δt = %d Δt_cond, step %d: clause %s (%s); passes %d; inner its %s; ‖G‖/‖G0‖ per "
                         "evaluation %s; λ %s; positivity: %s." % (
                             arm, M, s["j"] - 1, s["stop_fired"], s.get("fail_reason"), s["passes"],
                             s.get("inner_its_per_pass"), [g(x / s["G0"]) if (x is not None and s.get("G0")) else None
                                                           for x in (s.get("G_norms_true") or [])],
                             g(e.get("lambda")), first_loss_text(s) or "never lost (failure without loss of positivity)"))
    if nf == 0:
        L.append("- no failed step.")
    L.append("")
    L += ["### A3. Per-step records", ""]
    for arm in ("i", "ii", "iii"):
        for M in (200, 500, 1000, 3000):
            row = load(res, "NEW|%s|x%d|%s" % (case, M, arm))
            if not row or "steps" not in row:
                continue
            L += ["#### arm %s, Δt = %d Δt_cond = %s (start interval: RK3, error %s; min p at u_n %s)" % (
                arm, M, g(row["dt"], 4), g(row["start"].get("err")), g((row["start"].get("pos") or {}).get("min_p"))),
                "", "| step | clause | passes | inner its per pass | ‖G‖/‖G0‖ | min ρ / p / T at u0 | min p after each "
                "pass | min T after each pass | λ | error | n_f | f-equiv | wall s |", "|" + "---|" * 13]
            for s in row["steps"]:
                e = s.get("e16") or {}
                p0 = e.get("pos_u0") or {}
                pp = e.get("pos_per_pass") or []
                L.append("| %d | %s | %d | %s | %s | %s / %s / %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    s["j"] - 1, s["stop_fired"], s["passes"], s.get("inner_its_per_pass"), g(s.get("G_final_over_G0")),
                    g(p0.get("min_rho")), g(p0.get("min_p")), g(p0.get("min_T")),
                    " ".join(g(p.get("min_p")) for p in pp), " ".join(g(p.get("min_T")) for p in pp),
                    g(e.get("lambda")), g(s.get("err")), g(s.get("n_f")), g(s.get("fcount")), g(s.get("wall_s"))))
            L.append("")
    return best


def inner_stats(ss):
    per_med = [med(s.get("inner_its_per_pass") or []) for s in ss]
    per_max = [max(s.get("inner_its_per_pass") or [0]) for s in ss]
    return per_med, per_max


def case_b(res, L, old_path):
    case = "H1_128"
    ref = load(res, "REF|%s" % case)
    arn = load(res, "ARN|%s" % case)
    L += ["## Case B — strong heater 128³: how far the adopted configuration goes on the heat axis", ""]
    L += ["**Run description.** Case: strong heater 128³, Δx = 1/128, stored state at t₀ = 1.1000020, Δt_RK3 = "
          "2.8021e-6 (RK3 at CFL 0.5, heat-limited). Scheme: the adopted configuration (SPEC D1), chord matrix frozen "
          "at u_n. Ladder: Δt = 1000 (control, rerun with the adopted configuration), 1500 and 2000 Δt_RK3 = 2.802e-3, "
          "4.203e-3, 5.604e-3; 1750 or 1250 added by the gate (SPEC D7). Each from t₀: one RK3 interval, then 20 "
          "scheme steps (t₀ → t₀ + 21·M·Δt_RK3). Why: find the heat limit of the adopted configuration and test the "
          "prediction that the inner iterations grow where Δt·|λ_N| ≈ 1–2. What it does: the ladder plus a 40-vector "
          "Arnoldi on Δt_RK3·(J − L). Criterion: a cell counts if no step fails and ≥ 18 of 20 steps are accepted by "
          "E1.", ""]
    zN = {}
    if arn and arn.get("status") == "ok":
        L += ["### B1. Arnoldi on Δt_RK3·(J − L) at u(t₀) (40 vectors; J and L by FD products)", "",
              "| start | kind | Ritz value (Re, Im) per Δt_RK3 | |λ| | relative residual | cell of the Ritz vector | "
              "dominant field |", "|---|---|---|---|---|---|---|"]
        for nm, a in arn["arnoldi"].items():
            for key in ("max_abs", "max_im", "max_re"):
                d = a[key]
                rg = d.get("region") or {}
                L.append("| %s | largest %s | (%s, %s) | %s | %s | %s | %s |" % (
                    nm, {"max_abs": "|λ|", "max_im": "|Im|", "max_re": "|Re|"}[key], g(d["lambda"][0], 4),
                    g(d["lambda"][1], 4), g(d["abs"], 4), g(d.get("rel_residual")), rg.get("argmax_cell"),
                    rg.get("dominant_field")))
        L += ["", "Acoustic CFL of Δt_RK3 per direction %s; diagonal sum %s." % (
            [g(x) for x in arn.get("acoustic_CFL_per_direction") or []], g(arn.get("acoustic_CFL_diagonal_sum"))), "",
            "| M | Δt | M·max|Im| | M·max|Re| | Δt·|λ_N| = M·max|λ| |", "|---|---|---|---|---|"]
        for M, v in sorted(arn["scaled_by_M"].items(), key=lambda kv: int(kv[0])):
            zN[int(M)] = v["M_abs_lambda"]
            L.append("| %s | %s | %s | %s | %s |" % (M, g(int(M) * 2.802058165838502e-06, 4), g(v["M_abs_Im"]),
                                                    g(v["M_abs_Re"]), g(v["M_abs_lambda"])))
        L.append("")
    else:
        L += ["### B1. Arnoldi: %s" % ((arn or {}).get("status") or "not recorded"), ""]
    if ref:
        L += ["**Reference.** RK3 at Δt_RK3, t₀ → t₀ + %s Δt_RK3; status %s; wall per RK3 step %s s (%s t_f); f calls "
              "per RK3 step traced %s, at run time %s; t_f = %s ms. RK3 own error (8/7)|u_h − u_h/2| up to 4000 Δt_RK3: "
              "max %s." % (g(max(ref.get("points") or [0])), ref.get("status"), g(ref.get("wall_per_rk3_step_s")),
                           g(ref.get("wall_per_rk3_step_over_t_f")), g(ref.get("f_calls_per_rk3_step_traced")),
                           g(ref.get("f_calls_per_rk3_step_runtime")), g(ref.get("t_f_ms")), g(own_err_max(ref))), ""]
    L += ["### B2. Ladder", "",
          "| run | Δt (M Δt_RK3 = abs) | Δt·|λ_N| | steps done / 20 | counts | by E1 | stops | failed at | passes mean / "
          "max | inner its per step: median of per-step median / median of per-step max / max | mean inner per pass | "
          "inner-cap hits | final ‖G‖/‖G0‖ max | error step 1 / last / max | n_f per step | f-equiv per step | wall per "
          "step s | RK3 wall over window s |", "|" + "---|" * 18]
    gate_ms = [1000, 1250, 1500, 1750, 2000]
    rowsB = {}
    for M in gate_ms:
        row = load(res, "NEW|%s|x%d|i" % (case, M))
        if row is None:
            continue
        if "steps" not in row:
            L.append("| adopted | %d | %s | %s |" % (M, g(zN.get(M)), row.get("status")) + " |" * 15)
            continue
        rowsB[M] = row
        c = cell_summary(row, ref)
        ss = c["ss"]
        pm, px = inner_stats(ss)
        inn = inner_all(ss)
        fs = next((s for s in ss if s.get("failed")), None)
        L.append("| adopted | %d = %s | %s | %d | %s | %d | %s | %s | %s / %s | %s / %s / %s | %s | %d | %s | %s / %s / "
                 "%s | %s | %s | %s | %s |" % (
                     M, g(row["dt"], 4), g(zN.get(M)), len(ss), g(bool(row.get("counts"))), row.get("n_E1", 0),
                     stops_text(row.get("stops")), ("%d, %s" % (fs["j"] - 1, fs["stop_fired"])) if fs else "–",
                     g(mean([s["passes"] for s in ss])), g(max([s["passes"] for s in ss]) if ss else None),
                     g(med(pm)), g(med(px)), g(max(px) if px else None), g(mean(inn)),
                     sum(s.get("inner_cap_hits") or 0 for s in ss),
                     g(max([s.get("G_final_over_G0") or 0 for s in ss]) if ss else None),
                     g(c["errs"][0] if c["errs"] else None), g(c["errs"][-1] if c["errs"] else None),
                     g(max(c["errs"]) if c["errs"] else None), g(mean([s.get("n_f") for s in ss])),
                     g(mean([s.get("fcount") for s in ss])), g(mean([s.get("wall_s") for s in ss])),
                     g(c["rk3_wall_window"])))
    old = None
    if old_path and os.path.exists(old_path):
        try:
            old = json.load(open(old_path, encoding="utf-8"))["row"]
        except Exception:
            old = None
    if old:
        ss = old["steps"]
        px = [max(s.get("inner_its_per_pass") or [0]) for s in ss]
        pm = [med(s.get("inner_its_per_pass") or []) for s in ss]
        inn = [x for s in ss for x in (s.get("inner_its_per_pass") or [])]
        errs = [s.get("step_err") for s in ss if s.get("step_err") is not None]
        stops = {}
        for s in ss:
            stops[s["stop_fired"]] = stops.get(s["stop_fired"], 0) + 1
        L.append("| old run (production + κ′, old stop rule, FGMRES(10), τ_in 1e-3; E11 Track D-6c row 157c) | 1000 = "
                 "2.802e-3 | %s | %d | – | – | %s | – | %s / %s | %s / %s / %s | %s | %d | %s | %s / %s / %s | %s | %s | "
                 "%s (t_step, diagnostics not separated) | %s (its own reference march) |" % (
                     g(zN.get(1000)), len(ss), stops_text(stops), g(mean([s["passes"] for s in ss])),
                     g(max(s["passes"] for s in ss)), g(med(pm)), g(med(px)), g(max(px)), g(mean(inn)),
                     sum(1 for s in ss if s.get("capped_inner_any")), g(max(s.get("G_final_over_G0") or 0 for s in ss)),
                     g(errs[0] if errs else None), g(errs[-1] if errs else None), g(max(errs) if errs else None),
                     g(mean([s.get("n_f") for s in ss])), g(mean([s.get("cost_tf_counted") for s in ss])),
                     g(mean([s.get("t_step_s") for s in ss])), g(old.get("wall_reference_s"))))
    else:
        L.append("| old run (row 157c) | 1000 | entry not found at %s |" % old_path + " |" * 15)
    L += ["", "f-equiv = n_f + 0.055 (n_L + predictor products) + 0.012 n_Lκ (E15 B7). The old run's f-equiv column is "
          "its own counted cost (n_f + 0.055 (n_L + n_Lx) + 0.012 n_Lκ).", ""]
    ctrl = rowsB.get(1000)
    grow = None
    if ctrl:
        _, pxc = inner_stats(ctrl["steps"])
        base = med(pxc)
        for M in sorted(rowsB):
            if M == 1000:
                continue
            _, px = inner_stats(rowsB[M]["steps"])
            if base and med(px) is not None and med(px) >= 1.5 * base:
                grow = M
                break
        L += ["**Growth of the inner iterations (SPEC D6 criterion: median over steps of the per-step maximum inner "
              "iterations ≥ 1.5 × the 1000 Δt_RK3 control's, %s):** %s." % (
                  g(base), ("first at %d Δt_RK3, Δt·|λ_N| = %s" % (grow, g(zN.get(grow)))) if grow else
                  "not reached on the ladder run"), ""]
    best = max([M for M, r in rowsB.items() if r.get("counts")] or [None], key=lambda x: x or 0)
    L += ["**Largest Δt completed under the 90 %% rule:** %s." % (("%d Δt_RK3 = %s" % (best, g(best * 2.802058165838502e-06,
                                                                                            4))) if best else "none"), ""]
    L += ["### B3. Per-step records", ""]
    for M in sorted(rowsB):
        row = rowsB[M]
        L += ["#### Δt = %d Δt_RK3 = %s (start interval: RK3, error %s)" % (M, g(row["dt"], 4), g(row["start"].get("err"))),
              "", "| step | clause | passes | inner its per pass | median / max | inner-cap hits | ‖G‖/‖G0‖ | min p after "
              "passes | error | n_f | f-equiv | wall s |", "|" + "---|" * 12]
        for s in row["steps"]:
            ii = s.get("inner_its_per_pass") or []
            pp = (s.get("e16") or {}).get("pos_per_pass") or []
            L.append("| %d | %s | %d | %s | %s / %s | %s | %s | %s | %s | %s | %s | %s |" % (
                s["j"] - 1, s["stop_fired"], s["passes"], ii, g(med(ii)), g(max(ii) if ii else None),
                s.get("inner_cap_hits"), g(s.get("G_final_over_G0")),
                g(min([p.get("min_p") for p in pp if p.get("min_p") is not None] or [None]) if pp else None),
                g(s.get("err")), g(s.get("n_f")), g(s.get("fcount")), g(s.get("wall_s"))))
        L.append("")
    return best, grow, zN


def main():
    res, out = sys.argv[1], sys.argv[2]
    old = sys.argv[3] if len(sys.argv) > 3 else None
    L = ["# E16 tables (built from the recorded entries)", ""]
    if os.path.isdir(os.path.join(res, "entries")):
        ents = sorted(glob.glob(os.path.join(res, "entries", "*.json")))
        L += ["Entries read: %d from %s." % (len(ents), res), ""]
        for p in ents:
            try:
                d = json.load(open(p, encoding="utf-8"))
                r = d["row"]
                L.append("- %s: status %s, job %s, t_f %s ms" % (d["entry_id"], r.get("status"), d.get("job_id"),
                                                               g(r.get("t_f_ms"))))
            except Exception as ex:
                L.append("- %s: unreadable (%s)" % (os.path.basename(p), ex))
        L.append("")
    case_a(res, L)
    case_b(res, L, old)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote %s (%d lines)" % (out, len(L)))


if __name__ == "__main__":
    main()
