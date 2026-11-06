"""ltj_checks.py -- the checks the lean 3-D jobs fold into the main runs (spec LEAN_TWO_JOBS v1/v2, "Checks folded into
the main runs"), written beside sfc_report's tables as OUT/md/LEAN_CHECKS.md + OUT/csv/lean_*.csv.  Pure python
(numpy only for the reference cross-check); per case, never pooled.
  1. one-step production identity (identity/<case>.json)
  2. references: per-step monitor of the reference process (min rho / p, theta < 1 census, guard), RK3 self-convergence
  3. every run: per-step monitor summary (finite, min rho, min p, faces theta < 1, flux limiter, guard + dumps)
  4. low-q screening quantities: q per dt (median / max of the attempts' pass rates and of the pieces' rates, per run)
  5. orders from the main ladders (foc_report's csv/foc_order.csv), per case and method; the member order is
     'not recorded' (no member-only ladder: the spec forbids separate runs)
  6. reference cross-check against the finest completed RK3 run (its last field vs the reference state at T)
  7. memory: each task's measured peak (scheduler) and the per-type estimates
Returns 0, or 1 when a check failed (listed)."""
import csv
import glob
import json
import os


def _load(p):
    try:
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def g(x, f="%.3g"):
    try:
        return f % float(x) if x is not None else "–"
    except (TypeError, ValueError):
        return str(x)


def med(v):
    v = sorted(x for x in v if isinstance(x, (int, float)))
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def q_of(row):
    """(attempt pass rates, piece rates) of an arm row: steps_log[*].attempt_rates and steps_detail[*].pieces[*].rates"""
    att, pcs = [], []
    for s in row.get("steps_log") or []:
        att += [x for x in (s.get("attempt_rates") or []) if isinstance(x, (int, float))]
    for s in row.get("steps_detail") or []:
        for p in s.get("pieces") or []:
            pcs += [x for x in (p.get("rates") or []) if isinstance(x, (int, float))]
    return att, pcs


def method_of(row):
    return row.get("arm_id") or row.get("comparator") or row.get("arm") or row.get("scheme") or "?"


def cross_check(case, runs, ref_state_path, ref_rec, np=None):
    """the finest completed RK3 (cold) run of the case: its saved last field vs the reference state at T (rel l2), the
    row's own error at T, and the reference's Richardson error at T"""
    def coarser_than_ref(r):                     # dt = h/4 is the reference's own step (bit-identical: vacuous)
        h = r.get("h_rk3")
        return not (h and r.get("dt") and float(r["dt"]) <= 0.25 * float(h) * (1 + 1e-9))
    rk = [r for _p, r in runs if r.get("case") == case and (r.get("comparator") or r.get("arm")) == "rk3" and
          r.get("completed") and (r.get("last_field") or {}).get("saved") and coarser_than_ref(r)]
    if not rk:
        return dict(verdict="NOT RECORDED", reason="no completed RK3 run coarser than h/4 with a saved last field")
    r = min(rk, key=lambda x: float(x.get("dt") or 1e300))
    out = dict(N=r.get("N"), dt=r.get("dt"), row_err_T_rel_l2=r.get("err_T_rel_l2"),
               last_field=r["last_field"].get("path"), reference_state=ref_state_path)
    sc = (ref_rec or {}).get("self_convergence") or {}
    rich = (sc.get("richardson_err_h4_at_T") or {}).get("rel_l2")
    out["reference_richardson_err_T_rel_l2"] = rich
    if np is None:
        import numpy as np
    try:
        u = np.load(r["last_field"]["path"])["u"]
        ur = np.load(ref_state_path)
        e = float(np.linalg.norm(u - ur)) / float(np.linalg.norm(ur))
    except (OSError, KeyError, ValueError) as ex:
        out.update(verdict="FAIL", reason="files: %s" % ex)
        return out
    out["recomputed_rel_l2"] = e
    re_ = r.get("err_T_rel_l2")
    consistent = isinstance(re_, (int, float)) and abs(e - re_) <= 1e-9 * max(abs(re_), 1e-300) + 1e-15
    out["consistent_with_row"] = bool(consistent)
    out["ratio_rk3_err_over_reference_err"] = (e / rich) if rich else None
    resolved = rich is not None and rich > 0 and e >= 10 * rich
    out["verdict"] = ("PASS" if consistent and resolved else
                      "FLAG (reference error within 10x of the finest RK3's)" if consistent else "FAIL (file != row)")
    out["rule"] = ("finest completed RK3 run: the saved state at T vs the reference state at T (rel l2) must equal the "
                   "row's own error (1e-9 rel) and be >= 10x the reference's Richardson error (8/7)|h4 - h8| at T")
    return out


def write(out, work, cases, job, sched_state=None, ident_tol=None, camp_root=None, ref_dir=None, ref_json=None,
          runs=None):
    bad, L = [], ["# Lean job checks (folded into the main runs)", "",
                  "Per case, never pooled. Spec LEAN_TWO_JOBS v2. %s." % job.get("words"), ""]
    # 1. identity
    L += ["## 1. One-step production identity (production flux + production limiter, RK3 h/4 vs the stored "
          "production reference)", "", "| stored case | c | steps | rel l2 | max abs | bit equal | verdict | smooth vs "
          "production (record) |", "|---|---|---|---|---|---|---|---|"]
    for par in sorted(set((job.get("ident") or {}).values())):
        r = _load(os.path.join(camp_root, "identity", "%s.json" % par))
        if not r:
            bad.append("identity %s: no record" % par)
            L.append("| %s | | | | | | MISSING | |" % par)
            continue
        if r.get("verdict") != "PASS":
            bad.append("identity %s: %s (rel l2 %s > %s)" % (par, r.get("verdict"), r.get("rel_l2"), ident_tol))
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (par, r.get("c1"), r.get("steps"), g(r.get("rel_l2")),
                 g(r.get("max_abs")), r.get("bit_equal"), r.get("verdict"),
                 g((r.get("smooth_vs_production_at_c1") or {}).get("rel_l2"))))
    # 2. references
    L += ["", "## 2. References (RK3 h_RK3/4, smooth flux + smooth positivity): per-step monitor and self-convergence",
          "", "| case | phase | steps | min rho | min p | steps with theta<1 | max faces theta<1 | flux-limiter steps |",
          "|---|---|---|---|---|---|---|---|"]
    for c in cases:
        m = _load(os.path.join(camp_root, "ltj_ref_monitor", "%s.json" % c))
        if not m:
            bad.append("%s: no reference monitor record" % c)
            L.append("| %s | MISSING | | | | | | |" % c)
            continue
        if m.get("guard"):
            bad.append("%s: the finiteness guard fired in the reference process: %s" % (c, m["guard"]))
        for ph, b in sorted((m.get("by_phase") or {}).items()):
            L.append("| %s | %s | %d | %s | %s | %d | %s | %d |" % (c, ph, b["n"], g(b["rho_min"]), g(b["p_min"]),
                     b["steps_theta_lt_1"], g(b["faces_max"]), b["flux_steps"]))
        rr = _load(ref_json(c)) if ref_json else None
        sc = (rr or {}).get("self_convergence") or {}
        L.append("| %s | RK3 self-convergence order at T (rel l2 / scheme) | %s / %s | verdict %s | | | | |" % (
            c, g((sc.get("order_at_T") or {}).get("rel_l2"), "%.2f"), g((sc.get("order_at_T") or {}).get("scheme_norm"),
                                                                          "%.2f"), sc.get("verdict")))
    # 3. + 4. every run
    runs = runs or []
    rows3 = []
    for p, r in runs:
        lm = r.get("lean_monitor") or {}
        att, pcs = q_of(r)
        x = dict(case=r.get("case"), method=method_of(r), variant=r.get("ark3_variant") or r.get("variant"), N=r.get("N"),
                 dt=r.get("dt"), dt_over_h=r.get("dt_over_h_rk3") or r.get("dt_over_h"), status=r.get("status"),
                 completed=r.get("completed"), err_T_rel_l2=r.get("err_T_rel_l2"),
                 err_T_scheme=r.get("err_T_scheme_norm"), acoustic_cfl_max=r.get("acoustic_cfl_max"),
                 n_observed=lm.get("n_observed"), all_finite=lm.get("all_finite"), rho_min=lm.get("rho_min"),
                 p_min=lm.get("p_min"), steps_theta_lt_1=lm.get("steps_with_theta_lt_1"),
                 faces_theta_lt_1_max=lm.get("faces_theta_lt_1_max"), flux_limiter_steps=lm.get("flux_limiter_steps"),
                 guard=bool(lm.get("guard")), series_saved=(lm.get("series") or {}).get("saved"),
                 q_attempt_median=med(att), q_attempt_max=max(att) if att else None, q_piece_median=med(pcs),
                 q_piece_max=max(pcs) if pcs else None, n_attempt_rates=len(att), n_piece_rates=len(pcs),
                 node=r.get("node"), path=os.path.relpath(p, out))
        rows3.append(x)
        if not lm:
            bad.append("%s %s N %s: no per-step monitor record" % (x["case"], x["method"], x["N"]))
        elif lm.get("n_observed") and not (lm.get("series") or {}).get("saved"):
            bad.append("%s %s N %s: monitor series not saved" % (x["case"], x["method"], x["N"]))
        if r.get("smooth_positivity", {}).get("installed") != 0.5:
            bad.append("%s %s N %s: smooth positivity not installed (sigma %s)" % (
                x["case"], x["method"], x["N"], (r.get("smooth_positivity") or {}).get("installed")))
    os.makedirs(os.path.join(out, "csv"), exist_ok=True)
    keys = list(rows3[0]) if rows3 else ["empty"]
    with open(os.path.join(out, "csv", "lean_runs.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="not recorded")
        w.writeheader()
        for x in rows3:
            w.writerow(x)
    for c in cases:
        R = sorted([x for x in rows3 if x["case"] == c], key=lambda x: (x["method"], -(x["N"] or 0)))
        L += ["", "## 3-4. %s: every run (per-step monitor; q per dt for our arms)" % c, "",
              "| method | N | dt/h_RK3 | status | rel l2 at T | scheme at T | min rho | min p | steps theta<1 | max faces "
              "theta<1 | flux-lim steps | guard | q attempts median / max | q pieces median / max |",
              "|" + "---|" * 14]
        for x in R:
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s / %s | %s / %s |" % (
                x["method"], x["N"], g(x["dt_over_h"], "%.4g"), x["status"], g(x["err_T_rel_l2"]), g(x["err_T_scheme"]),
                g(x["rho_min"]), g(x["p_min"]), x["steps_theta_lt_1"], g(x["faces_theta_lt_1_max"]),
                x["flux_limiter_steps"], "FIRED" if x["guard"] else "no", g(x["q_attempt_median"]),
                g(x["q_attempt_max"]), g(x["q_piece_median"]), g(x["q_piece_max"])))
    # 5. orders
    L += ["", "## 5. Orders from the main ladders (foc_report csv/foc_order.csv; fitted + adjacent pairs, both norms)", "",
          "| case | method | norm | runs | at reference floor | fitted order | pairs [dt1, dt2, p] |", "|---|---|---|---|---|---|---|"]
    op = os.path.join(out, "csv", "foc_order.csv")
    if os.path.exists(op):
        with open(op, encoding="utf-8") as fh:
            for x in csv.DictReader(fh):
                if x.get("case") in cases:
                    L.append("| %s | %s | %s | %s | %s | %s | %s |" % (x["case"], x["method"], x["norm"], x["n_runs"],
                             x["n_at_reference_floor"], x["fitted_order"] or "not recorded", x["pairs"]))
    else:
        bad.append("no csv/foc_order.csv (the sfc report did not run?)")
    L += ["- Positivity (supersedes sfc_report's sentence 'positivity limiters ON as in production'): the interpolation "
          "limiter is the smooth treatment (spos, sigma 0.5) in every process; the flux limiter is production and is "
          "counted every step (section 3)."]
    L += ["- The formula order = our plain Picard g10 arm's ladder; RK3 / RK4 / ARK3 / ARK4 orders = their ladders. "
          "The member (order-4) order is **not recorded**: the main ladders contain no member-only run and the spec "
          "forbids separate runs."]
    # 6. cross-check
    L += ["", "## 6. Reference cross-check against the finest RK3 run", ""]
    for c in cases:
        rr = _load(ref_json(c)) if ref_json else None
        T = int((rr or {}).get("window") or 0)
        rp = os.path.join(ref_dir(c), "h4_%06d.npy" % T) if (ref_dir and T) else None
        x = cross_check(c, runs, rp, rr)
        if str(x.get("verdict")).startswith("FAIL"):
            bad.append("%s: reference cross-check %s" % (c, x.get("verdict")))
        L.append("- %s: %s; finest RK3 N %s (dt %s): recomputed %s vs row %s; reference Richardson error %s; ratio %s." % (
            c, x.get("verdict"), x.get("N"), g(x.get("dt"), "%.4g"), g(x.get("recomputed_rel_l2")),
            g(x.get("row_err_T_rel_l2")), g(x.get("reference_richardson_err_T_rel_l2")),
            g(x.get("ratio_rk3_err_over_reference_err"))))
        with open(os.path.join(out, "csv", "lean_crosscheck_%s.json" % c), "w", encoding="utf-8") as fh:
            json.dump(x, fh, indent=1, default=str)
    # 7. memory
    L += ["", "## 7. GPU memory (in-job scheduler: admission by measured per-type peak + margin; budget <= 0.92)", ""]
    sj = _load(os.path.join(sched_state, "sched.json")) if sched_state else None
    if sj:
        L += ["- Card %s, %s MiB; budget %s, margin %s MiB, max processes %s; max concurrent estimate %s MiB." % (
            (sj.get("card") or {}).get("kind"), (sj.get("card") or {}).get("total_mib"), sj.get("budget"),
            sj.get("margin_mib"), sj.get("max_procs"), sj.get("max_alive_est_mib")),
              "", "| type | declared MiB | measured peak MiB |", "|---|---|---|"]
        for t, d in sorted((sj.get("declared_mib") or {}).items()):
            L.append("| %s | %s | %s |" % (t, d, (sj.get("measured_mib") or {}).get(t, "not measured")))
        L += ["", "| task | rc | peak MiB (nvidia-smi / JAX) | wall s |", "|---|---|---|---|"]
        for h in sj.get("history") or []:
            L.append("| %s | %s | %s (%s / %s) | %.0f |" % (h["task"], h["rc"], h["peak_mib"], h["peak_mib_smi"],
                                                           h["peak_mib_jax"], h["wall_s"]))
    else:
        L.append("- no scheduler state recorded")
    nguard = sum(1 for x in rows3 if x["guard"])
    L += ["", "## Checks", "", "- runs: %d; guard fired on %d (BREAK rows, dumps on the pool)." % (len(rows3), nguard)]
    L += ["- %d check failure(s)." % len(bad)] + ["- %s" % b for b in bad]
    os.makedirs(os.path.join(out, "md"), exist_ok=True)
    with open(os.path.join(out, "md", "LEAN_CHECKS.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print("[ltj_checks] %d runs, %d guard, %d check failure(s): md/LEAN_CHECKS.md" % (len(rows3), nguard, len(bad)))
    return 1 if bad else 0
