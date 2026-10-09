"""E26 tables (no jax).  python e26_tables.py RESULTS_DIR OUT_TABLES_MD OUT_STATUS_MD
Per case: scheme vs RK3 vs corrected split vs reference on the SAME linear-weight f; order; largest guarded step;
equal-error / equal-cost read-outs (raw f calls and wall s first, f-equivalents as an extra column); answer checks;
diagnostic arms (Taylor-Green 128^3); consistency checks (every contradiction listed as a STOP-and-reconcile item).
Asserts that every row (scheme, RK3, split, reference) carries the same reconstruction flag (UPWIND5, d = 0.1/0.6/0.3,
limiters on)."""
import glob
import json
import math
import os
import statistics
import sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("E26_RES", sys.argv[-1] if len(sys.argv) == 3 else sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), "results"))
import e26_gpu as E  # noqa: E402  (pure python at import)

FLAG = {"class": "UPWIND5", "dr": [0.1, 0.6, 0.3], "limiters": "on"}


def g(x, f="%.3g"):
    if x is None:
        return "—"
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    try:
        return f % x
    except Exception:
        return str(x)


def load(res):
    rows = {}
    for p in glob.glob(os.path.join(res, "entries", "*.json")):
        try:
            d = json.load(open(p))
            rows[d["entry_id"]] = d
        except Exception as ex:
            rows[os.path.basename(p)] = {"row": {"status": "unreadable:%s" % ex}}
    return rows


def row(R, eid):
    return (R.get(eid) or {}).get("row")


def errs_of(r):
    return {int(float(k)): v for k, v in ((r or {}).get("errs") or {}).items() if v is not None}


def interp_loglog(pts, x, xi, yi):
    """pts: list of dicts sorted by xi; piecewise log-log linear interpolation of yi at xi = x (no extrapolation)."""
    P = sorted([(p[xi], p[yi]) for p in pts if p.get(xi) and p.get(yi) and p[xi] > 0 and p[yi] > 0])
    for (x1, y1), (x2, y2) in zip(P, P[1:]):
        lo, hi = min(x1, x2), max(x1, x2)
        if lo <= x <= hi and x1 != x2:
            t = (math.log(x) - math.log(x1)) / (math.log(x2) - math.log(x1))
            return math.exp(math.log(y1) + t * (math.log(y2) - math.log(y1)))
    return None


def interp_cost_at_err(pts, e, ck):
    """Cost on a curve where the error equals e (curve: points with 'err' and cost key ck; errors sorted)."""
    P = sorted([(p["err"], p[ck]) for p in pts if p.get("err") and p.get(ck)])
    for (e1, c1), (e2, c2) in zip(P, P[1:]):
        if min(e1, e2) <= e <= max(e1, e2) and e1 != e2:
            t = (math.log(e) - math.log(e1)) / (math.log(e2) - math.log(e1))
            return math.exp(math.log(c1) + t * (math.log(c2) - math.log(c1)))
    return None


STOP = []


def stop(case, msg):
    STOP.append("%s: %s" % (case, msg))


def check_flag(case, eid, r):
    f = (r or {}).get("recon")
    if f is None:
        return
    assert f == FLAG, ("E26 fairness assertion: %s carries reconstruction flag %r, not %r" % (eid, f, FLAG))


def scheme_cells(R, case):
    cs = E.CASES[case]
    out = []
    for M in cs["ladder"]:
        eid = "NEW|%s|x%s|%s" % (case, E.mt(M), cs["arm"])
        r = row(R, eid)
        out.append((M, eid, r))
    return out


def split_cells(R, case):
    return [(M, "SPL|%s|x%s" % (case, E.mt(M)), row(R, "SPL|%s|x%s" % (case, E.mt(M)))) for M in E.CASES[case]["ladder"]]


def cum_cost_scheme(r, c, M):
    """Raw f and wall from t0 to checkpoint c (start interval + steps j = 2 .. c/M)."""
    st = r.get("start") or {}
    f = int(st.get("f_calls_rk3_actual", st.get("f_calls_rk3") or 0)) + int(st.get("f_calls_hist") or 0)
    w = float(st.get("wall_rk3_s") or 0.0) + float(st.get("wall_hist_s") or 0.0)
    for s in r.get("steps") or []:
        if int(s["j"]) * M <= c:
            f += int(s.get("n_f") or 0)
            w += float(s.get("wall_s") or 0.0)
    return f, w


def feq_scheme(r, wts):
    t = r.get("totals") or {}
    return (t.get("f_raw_total", 0) + wts["exact_L_over_f"] * (t.get("n_L_exact", 0) + t.get("n_L_pred", 0))
            + wts["frozen_L_over_f"] * t.get("n_L_frozen", 0))


def rk3_at(r, c):
    for x in (r or {}).get("rows") or []:
        if int(x["c"]) == int(c):
            return x
    return None


def slopes(pts):
    """pts: list of (M, errs dict, usable flag).  Adjacent pairs among usable cells: slope at the latest common checkpoint."""
    U = [(M, e) for M, e, ok in pts if ok and e]
    out = []
    for (M1, e1), (M2, e2) in zip(U, U[1:]):
        com = sorted(set(e1) & set(e2))
        if not com:
            out.append({"pair": (M1, M2), "c": None, "slope": None})
            continue
        c = com[-1]
        a, b = e1[c], e2[c]
        s = math.log(b / a) / math.log(M2 / M1) if (a > 0 and b > 0) else None
        out.append({"pair": (M1, M2), "c": c, "e1": a, "e2": b, "slope": s})
    return out


def section_case(R, case, L):
    cs = E.CASES[case]
    hot = bool(cs.get("hot"))
    K = cs.get("K")
    unit = "Δt_cond" if hot else "h_RK3"
    L.append("\n## %s\n" % cs["name"])
    if E.SCHEME_PAUSED:
        L.append("- **Our scheme's production cells are PAUSED** (Sanaa ruling 2026-10-09: order-4 recovery first). Any "
                 "scheme cell shown below was written before the pause and is labelled 'paused, pre-order-fix'. RK3, the "
                 "corrected split and the reference are complete comparator curves for reuse after the order fix.")
    rk = row(R, "RK3|%s" % case)
    ref = row(R, "REFCHK|%s" % case) or row(R, "REF|%s" % case)
    anyr = next((r for _, _, r in scheme_cells(R, case) if r and r.get("unit")), None) or rk or ref or {}
    h = cs["h"]
    dx = (anyr.get("dx") or [None])[0]
    wts = anyr.get("weights_measured") or {"exact_L_over_f": float("nan"), "frozen_L_over_f": float("nan"),
                                            "f_heat_over_f": float("nan")}
    L.append("- Start t₀ = %.10g, %s = %.6g, Δx = %s, %s." % (cs["t0"], unit, h, g(dx, "%.6g"),
             ("window per cell 31 M %s (1 RK3 start interval + 30 steps)" % unit) if hot else
             ("window K = %d h_RK3 → T = %.8g; cell end T_M = ⌊K/M⌋M" % (K, cs["t0"] + K * h))))
    L.append("- f: LINEAR reconstruction weights (UPWIND5, d = 0.1/0.6/0.3), HLLC, positivity limiters ON, viscous/heat "
             "terms%s unchanged. Every row below asserted to carry this flag." % (" and heater" if cs["kind"] == "heater"
                                                                                 and not hot else ""))
    L.append("- Measured cost weights in this case's jobs (f-equivalents only): exact L / f = %s, frozen-κ L / f = %s, "
             "f_heat / f = %s; t_f = %s ms." % (g(wts.get("exact_L_over_f")), g(wts.get("frozen_L_over_f")),
                                               g(wts.get("f_heat_over_f")), g(anyr.get("t_f_ms"), "%.2f")))
    if hot:
        su = row(R, "SETUP|%s" % case)
        if su:
            L.append("- Δt_cond for the linear-weight f: |λ_max(J f_lin)| = %s → 0.9·2.51/|λ| = %s; same Arnoldi on the "
                     "WENO5-Z f: %s → %s; ratio λ_lin/λ_WZ = %s; |λ(J_heat)| = %s; stored Δt_cond used = %s "
                     "(unchanged: %s). ‖f_lin − f_WZ‖/‖f_WZ‖ at t₀ = %s." % (
                         g((su.get("lambda_f_lin") or {}).get("extreme_abs"), "%.6g"), g(su.get("dt_cond_lin"), "%.6g"),
                         g((su.get("lambda_f_WENO5Z") or {}).get("extreme_abs"), "%.6g"),
                         g(su.get("dt_cond_WENO5Z_same_arnoldi"), "%.6g"), g(su.get("lambda_ratio_lin_over_WZ"), "%.8f"),
                         g((su.get("lambda_J_heat") or {}).get("extreme_abs"), "%.6g"), g(su.get("dt_cond_used"), "%.8g"),
                         su.get("dt_cond_unchanged"), g(su.get("f_lin_vs_f_WZ_rel_l2"))))
            if su.get("dt_cond_unchanged") is False:
                stop(case, "Δt_cond of the linear-weight f differs from the stored one by > 1e-3 (ratio %s)"
                     % su.get("lambda_ratio_lin_over_WZ"))
    # reference
    if ref:
        check_flag(case, "ref", ref)
        if case == "TGVL_128":
            ic = ref.get("identity_check") or {}
            L.append("- Reference: E17's RK3 h/4 files re-used (status %s; E17 h_RK3 / t₀ / K equal; plan checkpoints equal: "
                     "%s; missing %s). Identity check of E26's f vs E17's: 40 RK3 h/4 steps → bitwise %s, max rel. diff "
                     "per field %s. E17 estimate of the reference error 6.5e-14 (h/2 march)." % (
                         ref.get("status"), ref.get("e17_plan_C_equals_E26_checkpoints"), len(ref.get("missing") or []),
                         ic.get("bitwise_equal"), [g(x) for x in ic.get("max_rel_diff_per_field") or []]))
        else:
            L.append("- Reference: own RK3 at %s/4 (status %s, %s steps, wall %s s, f calls per RK3 step traced %s / run "
                     "time %s)." % (unit, ref.get("status"), ref.get("n_steps"), g(ref.get("wall_total_s"), "%.0f"),
                                    ref.get("f_calls_per_rk3_step_traced"), ref.get("f_calls_per_rk3_step_runtime")))
    else:
        L.append("- Reference: not recorded yet.")
    rk_e = errs_of(rk)
    eref = (lambda c: 6.5e-14) if case == "TGVL_128" else (lambda c: (rk_e.get(c) or 0.0) / 63.0 if rk_e.get(c) else None)

    # ---------------------------------------------------------------- run descriptions
    L.append("\n### Runs\n")
    L.append("| run | scheme and solver steps | Δt | Δx | t₀ → T, steps | why | what it does | what it checks |")
    L.append("|---|---|---|---|---|---|---|---|")
    sch = E.ARM_DESC[cs["arm"]]
    for M in cs["ladder"]:
        TM = E.T_M(case, M)
        L.append("| scheme %g %s | %s | %g × %s = %.6g | %s | %.8g → %.8g; 1 RK3 start interval (%d RK3 steps) + %d steps "
                 "| order / error / cost / largest step on the linear-weight f | marches t₀ → T_M; errors at every "
                 "reference checkpoint on its interval ends | completes with no failed step under the guard; error vs "
                 "reference |" % (M, unit, sch, M, unit, M * h, g(dx, "%.6g"), cs["t0"], cs["t0"] + TM * h, M,
                                  E.nint_of(case, M) - 1))
    L.append("| RK3 | SSP-RK3, linear-weight f, positivity limiters | 1 × %s = %.6g | %s | %.8g → %.8g; %d steps | the "
             "explicit baseline at its own stable step | marches the window | error vs reference at every checkpoint; "
             "raw f / wall to every interval end |" % (unit, h, g(dx, "%.6g"), cs["t0"],
                                                       cs["t0"] + max(E.checkpoints(case)) * h, max(E.checkpoints(case))))
    L.append("| split M | %s | M × %s | %s | as the scheme cell of the same M | the fair stiff comparator | marches the "
             "window with acoustic substeps | error vs reference; completes |" % (E.SPLIT_METHOD, unit, g(dx, "%.6g")))
    L.append("| split own max | as above, step = acoustic CFL 0.9 recomputed every step | adaptive | %s | t₀ → end of "
             "the window | its largest stable step | marches the window | error at the window end; cost |" % g(dx, "%.6g"))
    L.append("| reference | SSP-RK3 at %s/4 | %.6g | %s | t₀ → end of the window | truth for every error | stores the "
             "state at every checkpoint | its error estimate e_RK3(h)/63 vs every error read |" % (unit, h / 4.0,
                                                                                                 g(dx, "%.6g")))

    # ---------------------------------------------------------------- scheme cells
    L.append("\n### Scheme cells (raw counts first; f-eq = f + w_L·(exact L incl. predictor) + w_Lκ·frozen L, measured weights)\n")
    L.append("| M | Δt | T_M/%s | status | steps done/planned | failed at | clauses | error at T_M | error at K | raw f "
             "| exact L (+pred) | frozen L | wall s | passes | inner its | max ‖G‖/‖G0‖ accepted | guard refusals | "
             "f-eq | flag |" % unit)
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    curve, ord_pts = [], []
    for M, eid, r in scheme_cells(R, case):
        if r is None:
            L.append("| %g | %.4g | %d | pending |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |" % (M, M * h,
                                                                                               E.T_M(case, M)))
            continue
        check_flag(case, eid, r)
        t = r.get("totals") or {}
        e = errs_of(r)
        TM = E.T_M(case, M)
        fl = []
        if r.get("one_step_cell"):
            fl.append("ONE scheme step: excluded from order/curves")
        elif (E.nint_of(case, M) - 1) < 3:
            fl.append("< 3 scheme steps")
        if hot is False and K % M:
            fl.append("T_M ≠ K")
        if E.SCHEME_PAUSED:
            fl.append("paused, pre-order-fix")
        L.append("| %g | %.4g | %d | %s | %s/%s | %s | %s | %s | %s | %s | %s (+%s) | %s | %s | %s | %s | %s | %s | %s | "
                 "%s |" % (M, M * h, TM, r.get("status"), t.get("steps_done"), t.get("steps_planned"),
                           r.get("failed_at_interval"), t.get("clauses"), g(e.get(TM)), g(e.get(K)) if K else "—",
                           t.get("f_raw_total"), t.get("n_L_exact"), t.get("n_L_pred"), t.get("n_L_frozen"),
                           g(t.get("wall_total_s"), "%.1f"), t.get("passes"), t.get("inner_its"),
                           g(t.get("max_G_over_G0_accepted")), t.get("guard_refusals"), g(feq_scheme(r, wts), "%.0f"),
                           "; ".join(fl)))
        ok = bool(r.get("completed")) and not r.get("one_step_cell")
        ord_pts.append((M, e, ok))
        if ok and not hot and K in e:
            curve.append({"M": M, "err": e[K], "f": t.get("f_raw_total"), "wall": t.get("wall_total_s"),
                          "feq": feq_scheme(r, wts)})
        if ok and e.get(TM) and eref(TM) and eref(TM) > 0.1 * e[TM]:
            stop(case, "scheme M = %g: reference-limited (e_ref %.2g > 0.1 × error %.2g)" % (M, eref(TM), e[TM]))
    comp = [(M, r) for M, _, r in scheme_cells(R, case) if r and r.get("completed")]
    lg = max([M for M, r in comp if not r.get("one_step_cell")], default=None)
    lg1 = max([M for M, r in comp], default=None)
    failed = [M for M, _, r in scheme_cells(R, case) if r and not r.get("completed")]
    L.append("\n- **Largest guarded step** (largest ladder M completing the window with no failed step under the guard): "
             "%s %s%s; cells not completing: %s." % (
                 g(lg), unit, (" (the one-step cell %g also completed; not counted)" % lg1) if lg1 and lg1 != lg else "",
                 failed or "none"))
    if lg is not None and lg == max(cs["ladder"]):
        L.append("  The top of the ladder completed: the largest guarded step is ≥ %g %s (not probed beyond)." % (lg, unit))

    # ---------------------------------------------------------------- order
    sl = slopes(ord_pts)
    L.append("\n### Order of the scheme (adjacent pairs; slope = log(e₂/e₁)/log(M₂/M₁) at the latest common checkpoint)\n")
    L.append("| pair (M₁, M₂) | checkpoint c/%s | e₁ | e₂ | slope | e_ref(c) | asymptotic |" % unit)
    L.append("|---|---|---|---|---|---|---|")
    asym = []
    for s in sl:
        er = eref(s["c"]) if s["c"] else None
        a = (s["slope"] is not None and er is not None and min(s.get("e1", 0), s.get("e2", 0)) >= 10 * er)
        if a:
            asym.append(s["slope"])
        L.append("| %s | %s | %s | %s | %s | %s | %s |" % (s["pair"], s["c"], g(s.get("e1")), g(s.get("e2")),
                                                         g(s["slope"], "%.2f"), g(er), "yes" if a else "no"))
    L.append("\n- Median slope over the asymptotic range (both errors ≥ 10 × e_ref, both cells complete with ≥ 2 steps): "
             "**%s** (%d pairs)." % (g(statistics.median(asym), "%.2f") if asym else "—", len(asym)))

    # ---------------------------------------------------------------- RK3, split
    L.append("\n### RK3 at %s and the corrected split\n" % unit)
    if rk:
        check_flag(case, "RK3", rk)
        last = max(rk_e) if rk_e else None
        x = rk3_at(rk, last) if last else None
        L.append("- RK3 (M = 1): status %s; f calls per step traced %s / run time %s; wall per step %s s; error at the "
                 "window end (c = %s) %s; raw f %s; wall %s s." % (
                     rk.get("status"), rk.get("f_calls_per_rk3_step_traced"), rk.get("f_calls_per_rk3_step_runtime"),
                     g(rk.get("wall_per_rk3_step_s")), last, g(rk_e.get(last)), (x or {}).get("f_calls_cum"),
                     g((x or {}).get("wall_cum_s"), "%.1f")))
    else:
        L.append("- RK3: pending.")
    L.append("\n| split M | Δt | status | substeps | error at T_M | error at K | raw f | f_heat | CG solves / its | κ evals | "
             "wall s | f-eq | Picard stages > tol |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    scurve, spts = [], []
    for M, eid, r in split_cells(R, case):
        if r is None:
            L.append("| %g | %.4g | pending |  |  |  |  |  |  |  |  |  |  |" % (M, M * h))
            continue
        check_flag(case, eid, r)
        t = r.get("totals") or {}
        e = errs_of(r)
        TM = E.T_M(case, M)
        np_ = sum(1 for x in r.get("rows") or [] for p in x.get("picard") or []
                  if p.get("last_rel_change") is not None and p["last_rel_change"] > 1e-10)
        L.append("| %g | %.4g | %s | %s | %s | %s | %s | %s | %s / %s | %s | %s | %s | %s |" % (
            M, M * h, r.get("status"), t.get("substeps"), g(e.get(TM)), g(e.get(K)) if K else "—", t.get("f_calls"),
            t.get("fheat_calls"), t.get("cg_solves"), t.get("cg_its"), t.get("kappa_evals"),
            g(t.get("wall_total_s"), "%.1f"), g(t.get("fcount_equiv"), "%.0f"), np_))
        ok = bool(r.get("completed"))
        spts.append((M, e, ok))
        if ok and not hot and K in e:
            scurve.append({"M": M, "err": e[K], "f": t.get("f_calls"), "wall": t.get("wall_total_s"),
                           "feq": t.get("fcount_equiv")})
    sf = row(R, "SPLF|%s" % case)
    if sf:
        check_flag(case, "SPLF", sf)
        t = sf.get("totals") or {}
        L.append("\n- Split at its own largest stable step: status %s, %s steps, mean Δt = %s %s, error at the window end "
                 "%s, raw f %s, f_heat %s, CG its %s, κ evals %s, wall %s s." % (
                     sf.get("status"), sf.get("n_steps"), g(sf.get("mean_dt_over_h"), "%.2f"), unit,
                     g(sf.get("err_T_end")), t.get("f_calls"), t.get("fheat_calls"), t.get("cg_its"),
                     t.get("kappa_evals"), g(t.get("wall_total_s"), "%.1f")))
        if sf.get("status") == "ok" and sf.get("err_T_end") and not hot:
            scurve.append({"M": "own max", "err": sf["err_T_end"], "f": t.get("f_calls"), "wall": t.get("wall_total_s"),
                           "feq": t.get("fcount_equiv")})
    ss = slopes(spts)
    sa = [s["slope"] for s in ss if s["slope"] is not None and s["c"] and eref(s["c"]) is not None
          and min(s["e1"], s["e2"]) >= 10 * eref(s["c"])]
    L.append("- Split order: adjacent slopes %s; median over the asymptotic range **%s**." % (
        [(s["pair"], g(s["slope"], "%.2f")) for s in ss], g(statistics.median(sa), "%.2f") if sa else "—"))

    # ---------------------------------------------------------------- equal error / equal cost
    L.append("\n### Cost at target error (raw f calls and wall s; f-eq extra)\n")
    if hot:
        L.append("Hot bump: every cell has its own end time (31 M Δt_cond), so the comparison is equal-time, cell by cell.\n")
        L.append("| M | T/Δt_cond | scheme error | RK3 error | split error | scheme raw f / wall | RK3 raw f / wall | split "
                 "raw f / wall | scheme÷RK3 f / wall | scheme÷split f / wall |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for M, eid, r in scheme_cells(R, case):
            TM = E.T_M(case, M)
            x = rk3_at(rk, TM)
            sr = row(R, "SPL|%s|x%s" % (case, E.mt(M)))
            se = errs_of(r).get(TM) if r else None
            sp_e = errs_of(sr).get(TM) if sr else None
            sf_, sw = ((r.get("totals") or {}).get("f_raw_total"), (r.get("totals") or {}).get("wall_total_s")) if r else (None, None)
            pf, pw = ((sr.get("totals") or {}).get("f_calls"), (sr.get("totals") or {}).get("wall_total_s")) if sr else (None, None)
            L.append("| %g | %d | %s | %s | %s | %s / %s | %s / %s | %s / %s | %s / %s | %s / %s |" % (
                M, TM, g(se), g((x or {}).get("err")), g(sp_e), sf_, g(sw, "%.1f"), (x or {}).get("f_calls_cum"),
                g((x or {}).get("wall_cum_s"), "%.1f"), pf, g(pw, "%.1f"),
                g(sf_ / x["f_calls_cum"] if (sf_ and x and x.get("f_calls_cum")) else None, "%.3f"),
                g(sw / x["wall_cum_s"] if (sw and x and x.get("wall_cum_s")) else None, "%.3f"),
                g(sf_ / pf if (sf_ and pf) else None, "%.3f"), g(sw / pw if (sw and pw) else None, "%.3f")))
    else:
        L.append("Curves at T = K (cells whose end is K, complete, more than one scheme step).\n")
        L.append("- Scheme curve: %s" % [(c["M"], g(c["err"]), c["f"], g(c["wall"], "%.1f")) for c in sorted(curve, key=lambda c: c["M"])])
        L.append("- Split curve: %s" % [(c["M"], g(c["err"]), c["f"], g(c["wall"], "%.1f")) for c in scurve])
        x = rk3_at(rk, K)
        if x and x.get("err"):
            L.append("\n| vs | target | scheme cost at that error (f / wall) | comparator cost (f / wall) | equal-error ratio "
                     "scheme÷comparator (f / wall / f-eq) | scheme error at the comparator's cost (f / wall) | equal-cost "
                     "error ratio scheme÷comparator (f / wall) |")
            L.append("|---|---|---|---|---|---|---|")
            tgt = [("RK3 (M = 1)", x["err"], x.get("f_calls_cum"), x.get("wall_cum_s"), x.get("f_calls_cum"))]
            for c in scurve:
                tgt.append(("split %s" % c["M"], c["err"], c["f"], c["wall"], c["feq"]))
            for nm, e_, cf, cw, cq in tgt:
                sfc = interp_cost_at_err(curve, e_, "f")
                swc = interp_cost_at_err(curve, e_, "wall")
                sqc = interp_cost_at_err(curve, e_, "feq")
                ef = interp_loglog(curve, cf, "f", "err") if cf else None
                ew = interp_loglog(curve, cw, "wall", "err") if cw else None
                L.append("| %s | %s | %s / %s | %s / %s | %s / %s / %s | %s / %s | %s / %s |" % (
                    nm, g(e_), g(sfc, "%.0f"), g(swc, "%.1f"), cf, g(cw, "%.1f"),
                    g(sfc / cf if (sfc and cf) else None, "%.3f"), g(swc / cw if (swc and cw) else None, "%.3f"),
                    g(sqc / cq if (sqc and cq) else None, "%.3f"),
                    g(ef), g(ew), g(ef / e_ if ef else None, "%.3f"), g(ew / e_ if ew else None, "%.3f")))
            L.append("\n'—' = the target lies outside the scheme curve (no extrapolation).")
        L.append("\nEqual-time comparison at each cell's own end T_M (scheme vs RK3 at the same T_M):\n")
        L.append("| M | T_M | scheme error | RK3 error | scheme raw f / wall | RK3 raw f / wall | f ratio | wall ratio |")
        L.append("|---|---|---|---|---|---|---|---|")
        for M, eid, r in scheme_cells(R, case):
            if not r:
                continue
            TM = E.T_M(case, M)
            x = rk3_at(rk, TM) or {}
            f_, w_ = cum_cost_scheme(r, TM, M)
            L.append("| %g | %d | %s | %s | %s / %s | %s / %s | %s | %s |" % (
                M, TM, g(errs_of(r).get(TM)), g(x.get("err")), f_, g(w_, "%.1f"), x.get("f_calls_cum"),
                g(x.get("wall_cum_s"), "%.1f"), g(f_ / x["f_calls_cum"] if x.get("f_calls_cum") else None, "%.3f"),
                g(w_ / x["wall_cum_s"] if x.get("wall_cum_s") else None, "%.3f")))

    # ---------------------------------------------------------------- answer checks
    L.append("\n### Answer checks (lockstep vs a tight-solve answer, 10 steps; pass = ‖u − u_tight‖ ≤ 0.1 × one-step error)\n")
    L.append("| M | status | passes / steps | ratio min / median / max | tight-solve spread (max, ÷ one-step error) | "
             "judgeable |")
    L.append("|---|---|---|---|---|---|")
    for M in cs["lock"]:
        r = row(R, "LOCK|%s|x%s" % (case, E.mt(M)))
        if not r:
            L.append("| %g | pending |  |  |  |  |" % M)
            continue
        L.append("| %g | %s | %s / %s | %s / %s / %s | %s | %s |" % (
            M, r.get("status"), r.get("n_pass"), len(r.get("steps") or []), g(r.get("ratio_min")),
            g(r.get("ratio_median")), g(r.get("ratio_max")), g(r.get("tight_spread_max")), r.get("judgeable")))

    # ---------------------------------------------------------------- consistency
    for M, eid, r in scheme_cells(R, case):
        if r and r.get("h_rk3") and abs(r["h_rk3"] / h - 1) > 1e-12:
            stop(case, "%s h_RK3 %r differs from the plan %r" % (eid, r["h_rk3"], h))
    ce = [(M, errs_of(r).get(K)) for M, _, r in scheme_cells(R, case) if r and r.get("completed") and K
          and errs_of(r).get(K)]
    for (M1, e1), (M2, e2) in zip(ce, ce[1:]):
        if e2 < e1 * 0.999:
            stop(case, "scheme error at K decreases from M = %g (%.3g) to M = %g (%.3g): non-monotone, reconcile" % (
                M1, e1, M2, e2))
    if case == "TGVL_128":
        _e17_checks(R, L)
    return curve


def _e17_checks(R, L):
    """Independent cross-checks against E17 (same f, same t0, same h): RK3 at h; scheme cells without refusals."""
    base = os.path.join(os.path.dirname(os.path.dirname(HERE)), "E17_tgv_linear_weights", "results", "entries")
    L.append("\n### Cross-check against E17 (same linear-weight f, same start, same h_RK3)\n")
    try:
        r17 = json.load(open(os.path.join(base, "RK3c__TGVL_128.json")))["row"]
        e17 = {int(x["c"]): x.get("err") for x in r17.get("rows") or [] if x.get("err") is not None}
        rk = row(R, "RK3|TGVL_128")
        e26 = errs_of(rk)
        com = sorted(set(e17) & set(e26))
        if com:
            d = max(abs(e26[c] - e17[c]) / e17[c] for c in com if e17[c])
            L.append("- RK3 at h: max relative difference of the error E26 vs E17 over %d checkpoints = %.3g." % (len(com), d))
            if d > 1e-6:
                stop("TGVL_128", "RK3 error differs from E17's (same f, same h) by %.3g relative" % d)
    except Exception as ex:
        L.append("- RK3 cross-check unavailable (%s)." % ex)
    for M in (2, 5, 10, 20, 40):
        try:
            a = json.load(open(os.path.join(base, "NEW__TGVL_128__x%d__a.json" % M)))["row"]
        except Exception:
            continue
        r = row(R, "NEW|TGVL_128|x%d|gt" % M)
        if not r:
            continue
        ea = {int(s["j"]) * M: s["err"] for s in a.get("steps") or [] if s.get("err") is not None}
        eb = errs_of(r)
        com = sorted(set(ea) & set(eb))
        refs = (r.get("totals") or {}).get("guard_refusals")
        if com:
            c = com[-1]
            d = abs(eb[c] - ea[c]) / ea[c] if ea[c] else None
            L.append("- scheme %d h: E26 error at c = %d %s vs E17 arm a %s (rel. diff %s; E26 guard refusals %s)." % (
                M, c, g(eb[c]), g(ea[c]), g(d), refs))
            if refs == 0 and d is not None and d > 1e-6:
                stop("TGVL_128", "scheme %d h without guard refusals differs from E17 arm a by %.3g relative" % (M, d))


def section_diag(R, L):
    cs = E.CASES["TGVL_128"]
    dg = cs["diag"]
    L.append("\n## Taylor–Green 128³ — diagnostic arms (coordinator item 2; NOT scheme changes)\n")
    L.append("Each arm changes ONE thing against the scheme cell of the same M ('gt' = baseline). Errors at the common "
             "end times 100, 200, 400 h_RK3 (all of 2, 5, 10, 20 divide them = arm (d)).\n")
    L.append("| arm | M | status | steps | clauses | e(100) | e(200) | e(400) | raw f | wall s | passes | inner its | "
             "max ‖G‖/‖G0‖ |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    arms = [(v, v) for v in dg["variants"]]
    table = {}
    for nm, v in arms:
        for M in dg["Ms"]:
            eid = "DIAG|TGVL_128|x%s|%s" % (E.mt(M), v)
            r = row(R, eid)
            if not r:
                L.append("| %s | %g | pending |  |  |  |  |  |  |  |  |  |  |" % (nm, M))
                continue
            check_flag("TGVL_128", eid, r)
            t = r.get("totals") or {}
            e = errs_of(r)
            table[(nm, M)] = e
            L.append("| %s | %g | %s | %s/%s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                nm, M, r.get("status"), t.get("steps_done"), t.get("steps_planned"), t.get("clauses"), g(e.get(100)),
                g(e.get(200)), g(e.get(400)), t.get("f_raw_total"), g(t.get("wall_total_s"), "%.1f"), t.get("passes"),
                t.get("inner_its"), g(t.get("max_G_over_G0_accepted"))))
    L.append("\n| arm | common time | slopes (2→5, 5→10, 10→20) |")
    L.append("|---|---|---|")
    for nm, _ in arms:
        for c in (100, 200, 400):
            s = []
            for M1, M2 in zip(dg["Ms"], dg["Ms"][1:]):
                a = (table.get((nm, M1)) or {}).get(c)
                b = (table.get((nm, M2)) or {}).get(c)
                s.append(g(math.log(b / a) / math.log(M2 / M1), "%.2f") if (a and b) else "—")
            L.append("| %s | %d h | %s |" % (nm, c, ", ".join(s)))


def order_diag(res):
    """results/order_diag/: the Taylor-Green 128^3 order diagnostic arm for experiments/E27_order4_recovery (md + json).
    Writes DONE when every arm entry is recorded."""
    R = load(res)
    dg = E.CASES["TGVL_128"]["diag"]
    out = {"what": "E26 Taylor-Green 128^3 order diagnostic (coordinator item 2, 2026-10-09); linear-weight f; scheme "
                   "as frozen ('gt'); ONE change per variant; errors vs E17's certified RK3 h/4 reference (est. 6.5e-14)",
           "variants": {v: E.ARM_DESC["gt_" + v] for v in dg["variants"]}, "cells": {}, "slopes": {}}
    L = ["# E26 order diagnostic - Taylor-Green 128^3, linear-weight f (%s)" % datetime.now(timezone.utc).isoformat(
        timespec="seconds"), "",
         "Scheme as frozen (E15 arm c config for flow: item 1, tau_in 3e-3, chord at u_n, E1 + guard 1e-3) = 'base'. Each "
         "other variant changes ONE thing (DIAGNOSTIC, not a scheme change): tight = accept only at |G| <= 1e-10 |G0|, "
         "tau_in 1e-8, pass cap 30; eps10 / eps01 = every FD epsilon x10 / x0.1; start4 = RK3 start interval at h/4. "
         "Errors at the common end times 100, 200, 300, 400 h_RK3 (every M divides them) vs E17's linear-weight RK3 h/4 "
         "reference. h_RK3 = 1.0200e-4, t0 = 1.20002502, dx = 1/128. Raw f = full-f calls (start interval + steps), "
         "wall = measured s.",
         "", "| variant | M | status | steps | clauses | e(100) | e(200) | e(300) | e(400) | raw f | wall s | passes | "
             "inner its | inner-cap hits | max |G|/|G0| accepted | eps_C |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    ndone = 0
    for v in dg["variants"]:
        for M in dg["Ms"]:
            eid = "DIAG|TGVL_128|x%s|%s" % (E.mt(M), v)
            r = row(R, eid)
            if r is None:
                L.append("| %s | %g | pending |" % (v, M) + " |" * 13)
                continue
            ndone += 1
            t = r.get("totals") or {}
            e = errs_of(r)
            out["cells"]["%s|%g" % (v, M)] = {"status": r.get("status"), "errs": e, "totals": t, "eps_c": r.get("eps_c"),
                                             "outer_cap": r.get("outer_cap"), "failed_at": r.get("failed_at_interval")}
            L.append("| %s | %g | %s | %s/%s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                v, M, r.get("status"), t.get("steps_done"), t.get("steps_planned"), t.get("clauses"), g(e.get(100)),
                g(e.get(200)), g(e.get(300)), g(e.get(400)), t.get("f_raw_total"), g(t.get("wall_total_s"), "%.1f"),
                t.get("passes"), t.get("inner_its"), t.get("inner_cap_hits"), g(t.get("max_G_over_G0_accepted")),
                g(r.get("eps_c"))))
    L += ["", "Slopes log(e2/e1)/log(M2/M1) at each common time (about 4 expected for a 4th-order scheme):", "",
          "| variant | t/h_RK3 | 2->5 | 5->10 | 10->20 |", "|---|---|---|---|---|"]
    for v in dg["variants"]:
        for c in (100, 200, 300, 400):
            sl = []
            for M1, M2 in zip(dg["Ms"], dg["Ms"][1:]):
                a = (out["cells"].get("%s|%g" % (v, M1)) or {}).get("errs", {}).get(c)
                b = (out["cells"].get("%s|%g" % (v, M2)) or {}).get("errs", {}).get(c)
                sl.append(math.log(b / a) / math.log(M2 / M1) if (a and b) else None)
            out["slopes"]["%s|%d" % (v, c)] = sl
            L.append("| %s | %d | %s |" % (v, c, " | ".join(g(x, "%.2f") for x in sl)))
    rk = row(R, "RK3|TGVL_128")
    if rk:
        L += ["", "RK3 at h_RK3 on the same f: error at 100/200/300/400 h = %s." % [g(errs_of(rk).get(c)) for c in
                                                                                    (100, 200, 300, 400)]]
    L += ["", "Reading guide (not a verdict): if 'tight' restores a slope near 4 the stop/solve tolerance limits the "
              "order; if eps10/eps01 move the errors the FD slope truncation/rounding does; if start4 moves them the start "
              "interval does; a slope that changes with the end time points to accumulation rather than a local defect."]
    d = os.path.join(res, "order_diag")
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "order_diag.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(d, "order_diag.json"), "w"), indent=1, default=str)
    total = len(dg["variants"]) * len(dg["Ms"])
    if ndone == total:
        open(os.path.join(d, "DONE"), "w").write("%s %d/%d\n" % (datetime.now(timezone.utc).isoformat(), ndone, total))
    print("order_diag: %d/%d cells" % (ndone, total))


def status(R, out):
    lines = ["# E26 status (%s)" % datetime.now(timezone.utc).isoformat(timespec="seconds"), ""]
    res = os.environ["E26_RES"]
    for m in ("SMOKE_PASS", "SMOKE_FAIL", "FINAL_DONE"):
        if os.path.exists(os.path.join(res, m)):
            lines.append("- %s: %s" % (m, open(os.path.join(res, m)).read().strip()[:300]))
    for grp in ["S"] + list(E.GROUPS):
        es = E.group_entries(grp)
        dn = [e for e in es if e in R]
        lines.append("- group %s: %d/%d recorded; GROUP_DONE %s" % (grp, len(dn), len(es), os.path.exists(
            os.path.join(res, "GROUP_DONE_%s" % grp))))
        for e in es:
            r = row(R, e)
            if r is not None:
                lines.append("  - %s: %s" % (e, r.get("status")))
    if STOP:
        lines += ["", "## STOP-and-reconcile items"] + ["- " + s for s in STOP]
    open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")


def main():
    if sys.argv[1] == "--order-diag":
        order_diag(sys.argv[2])
        return
    res, out_md, out_status = sys.argv[1], sys.argv[2], sys.argv[3]
    R = load(res)
    L = ["# E26 tables — fair comparison on the linear-weight f (generated by code/e26_tables.py, %s)" %
         datetime.now(timezone.utc).isoformat(timespec="seconds"), "",
         "Error = per-field RMS over every cell / max|u_ref,field|, then RMS over the 5 fields (no mask), vs the RK3 h/4 "
         "reference on the same f. Cost: raw full-f calls and measured wall seconds (L40S, after a warm-up, device-"
         "synced, diagnostics excluded); f-equivalents only as an extra column, with the weights measured in the same "
         "jobs. Every row (scheme, RK3, split, reference) is asserted to carry the same reconstruction flag %r." % FLAG]
    sm = [row(R, e) for e in E.SMOKE_IDS]
    L.append("\n## Smoke\n")
    for e, r in zip(E.SMOKE_IDS, sm):
        L.append("- %s: %s" % (e, "pending" if r is None else "%s / verdict %s%s" % (
            r.get("status"), r.get("verdict"), ("; step %s" % r.get("step")) if r.get("step") else "")))
    for case in E.CASES:
        try:
            section_case(R, case, L)
        except AssertionError:
            raise
        except Exception as ex:
            import traceback
            L.append("\n(section %s failed: %s)\n```\n%s\n```" % (case, ex, traceback.format_exc()[-1500:]))
    try:
        section_diag(R, L)
    except AssertionError:
        raise
    except Exception as ex:
        L.append("\n(diagnostic section failed: %s)" % ex)
    L.append("\n## STOP-and-reconcile items (internal consistency)\n")
    L += ["- " + s for s in STOP] or ["- none found by the automatic checks"]
    os.makedirs(os.path.dirname(out_md), exist_ok=True)
    open(out_md, "w", encoding="utf-8").write("\n".join(L) + "\n")
    status(R, out_status)
    try:
        order_diag(res)
    except Exception as ex:
        print("order_diag failed: %s" % ex)
    print("tables written: %s (%d STOP items)" % (out_md, len(STOP)))


if __name__ == "__main__":
    main()
