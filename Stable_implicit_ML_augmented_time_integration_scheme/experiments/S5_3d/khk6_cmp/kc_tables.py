"""kc_tables.py -- the delivery of the six-KH comparator job: RUN/deliver/kh_six_comparators_<date>/ (no jax; runs in the
job's 'deliver' phase and on the laptop on a fetched RUN).
  runs_all_methods.csv  the TGV sweep delivery's columns (tgv_highk_order_and_comparators_20261120): HERM (locked) rows
                        JOINED from khk6_1's priced table (price_hl/khk_priced/runs_by_rung.csv, job 30083739: hl_price10i
                        per solve, decisions 13-15, each case's own V2 table; staged sha-checked) + this job's RK3 / RK4 /
                        ARK3 / ARK4 rows priced by cmp20_price.price_new (unchanged) on the SAME case V2 main table + this
                        job's ARK family table (tables/<case>__cmp20.json, alone on the card)
  targets.csv           the JAX-Fluids census format: per (case, norm, target 1e-6 .. 1e-9) the cheapest completed, priced
                        run of each method with error <= target ('N n cost c'); a target below 5 x the case's reference
                        error (its own Richardson estimate at T, same norm) is marked 'below reference floor', no cost read
  cost_at_targets.csv   the TGV sweep's envelope reading (cmp20_price.cost_at: Pareto lower envelope, log-log between
                        envelope points, 'met by the cheapest completed run' above every error) for every method incl. HERM
  checks.json           RK cost per step within [stages, stages + 1] f; every ARK per-solve record passed its count check;
                        no completed comparator run unpriced; the envelope cost never decreases as the target tightens;
                        khk6_1's input folders untouched (size + mtime listing at stage == now); the HERM lock audit
  provenance.json, README.md (plain English; every number from the csvs above)
    python -B kc_tables.py --out RUN [--date YYYYMMDD]
Exit 0 ok; 6 a check failed (the files are written anyway)."""
import argparse
import csv
import json
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
for _d in (os.path.join(S5, "nn2_inloop1", "wp16"), os.path.join(S5, "lowq_recost", "code"), os.path.join(S5, "cmp20"),
           os.path.join(S5, "nn2_inloop1", "cs16"), os.path.join(S5, "hermlocked"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import kc_job as KJ  # noqa: E402

METHOD_WORDS = {"rk3": "RK3", "rk4": "RK4", "ark3": "ARK3", "ark4": "ARK4"}
METHODS = ("HERM (locked)", "RK3", "RK4", "ARK3", "ARK4")
STAGES = {"RK3": 3, "RK4": 4}
NORMS = (("eps_rel_l2", "relative l2"), ("eps_scheme", "scheme norm"))
RUN_COLS = ("case", "case_code", "method", "variant", "N", "dt", "dt_over_h_rk3", "steps", "completed", "status",
            "broke_reason", "abs_guard", "run_flag", "eps_scheme", "eps_rel_l2", "cost", "pricer", "cost_other",
            "other_convention", "solves_check", "source")
TGT_COLS = ("case_code", "kappa0", "norm", "target", "reference_error", "floor_5x", "status", "cheapest_HERM",
            "cheapest_RK3", "cheapest_RK4", "cheapest_ARK3", "cheapest_ARK4", "cheapest_method", "flagged_cells")
CAT_COLS = ("case", "case_code", "method", "norm", "target", "cost", "how", "set_by", "flagged_points_used")
HERM_SOURCE = "khk6_1 priced HERM (job 30083739, code 3116bc20; runs job 29901526, tree 4a395840)"
HERM_PRICER = ("case V2 table, hl_price10i (lane decisions 13-15: wp C_v2, every solve at its own GMRES count, start "
               "excluded)")


def rjson(p, d=None):
    return KJ.rjson(p, d)


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def wcsv(p, rows, cols):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cols), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})


def rcsv(p):
    try:
        with open(p, newline="") as fh:
            return list(csv.DictReader(fh))
    except OSError:
        return []


def words(c, plan=None):
    k = KJ.KAPPA.get(c, ((plan or {}).get("cases", {}).get(c) or {}).get("kappa0"))
    return "KH κ₀ %s" % repr(k)


# ------------------------------------------------------------------------------------------------ rows
def herm_rows(out, plan):
    """khk6_1's priced HERM rows (staged copy), mapped onto the run columns; flags as the TGV delivery carried them
    (lower bound = cost_is_lower_bound 1; all-fallback = every counted step fell back)"""
    rows = []
    for r in rcsv(os.path.join(out, "inputs", "herm", "runs_by_rung.csv")):
        c = r["case_code"]
        if c not in plan["cases"]:
            continue
        W = plan["cases"][c]["W"]
        N = int(float(r["N"]))
        comp = r.get("completed", "").startswith("yes")
        flags = []
        if r.get("cost_is_lower_bound") in ("1", "True", "true"):
            flags.append("lower bound")
        cs_, fb = fnum(r.get("counted_steps")), fnum(r.get("steps_fell_back"))
        if comp and cs_ and fb is not None and fb >= cs_:
            flags.append("all-fallback")
        rows.append(dict(case=words(c, plan), case_code=c, method="HERM (locked)", variant="lock6", N=N, dt=fnum(r.get("dt")),
                         dt_over_h_rk3=W / float(N), steps=r.get("counted_steps"), completed=comp,
                         status=("ok" if comp else r.get("completed")), run_flag="; ".join(flags),
                         eps_scheme=fnum(r.get("err_scheme_norm")), eps_rel_l2=fnum(r.get("err_rel_l2")),
                         cost=fnum(r.get("cost_feq")) if comp else None, pricer=HERM_PRICER,
                         cost_other=fnum(r.get("cost_other_convention_feq")) if comp else None,
                         other_convention="mean GMRES count (C_v2_kbar)",
                         solves_check=(r.get("solves_matched_to_steps") == "1") if comp else None, source=HERM_SOURCE))
    return rows


def cmp_rows(out, plan):
    import cmp20_price as CP
    rows = []
    for c in plan["cases"]:
        T = dict(main=rjson(os.path.join(out, "inputs", "tables", "%s__main.json" % c), {}) or {},
                 cmp=rjson(os.path.join(out, "tables", "%s__cmp20.json" % c), {}) or {})
        seen = set()
        for t in plan["tasks"]:
            if t["case"] != c or (t["scheme"], t["variant"]) in seen:
                continue
            seen.add((t["scheme"], t["variant"]))
            d = KJ.task_dir(out, t)
            for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                if not (f.startswith("N") and f.endswith(".json") and f[1:-5].isdigit()):
                    continue
                rw = rjson(os.path.join(d, f), {}) or {}
                N = int(f[1:-5])
                wp = rjson(os.path.join(d, "N%05d_wp.json" % N), {}) or {}
                expl = t["scheme"] in ("rk3", "rk4")
                if not rw.get("completed"):
                    cc = dict(C_v2=None)
                else:
                    try:
                        cc = CP.price_new(rw, t["scheme"], t["variant"], N, d, T, "cs16") if T["main"].get("complete") \
                            else dict(C_v2=None, missing="no main V2 table")
                    except Exception as ex:                          # noqa: BLE001  recorded, never dropped
                        cc = dict(C_v2=None, missing="pricing failed: %s: %s" % (type(ex).__name__, str(ex)[:200]))
                ag = wp.get("abs_guard")
                rows.append(dict(
                    case=words(c, plan), case_code=c, method=METHOD_WORDS[t["scheme"]], variant=t["variant"], N=N,
                    dt=rw.get("dt"), dt_over_h_rk3=rw.get("dt_over_h_rk3"), steps=rw.get("steps"),
                    completed=bool(rw.get("completed")), status=rw.get("status"), broke_reason=rw.get("broke_reason"),
                    abs_guard=(ag.get("abs_guard") if isinstance(ag, dict) else ""),
                    run_flag=cc.get("missing", "") or cc.get("flags", ""), eps_scheme=rw.get("err_T_scheme_norm"),
                    eps_rel_l2=rw.get("err_T_rel_l2"), cost=cc.get("C_v2"),
                    pricer=("case V2 table, wp_report.price_other (explicit: ledger keys)" if expl else
                            "case V2 table + this job's ARK table, wp_report.price_run (per-solve when the record "
                            "passes)"),
                    cost_other=(cc.get("C_v2") if expl else cc.get("C_v2_kbar")),
                    other_convention=("same (explicit: no solves)" if expl else "mean GMRES count (C_v2_kbar)"),
                    solves_check=(wp.get("solves_check") or {}).get("ok"), source="new (this job)"))
    return rows


# ------------------------------------------------------------------------------------------------ targets
def cheapest(rows, ek, target):
    ok = [r for r in rows if r.get("completed") and fnum(r.get("cost")) is not None and fnum(r.get(ek)) is not None and
          fnum(r[ek]) <= target]
    return min(ok, key=lambda r: fnum(r["cost"])) if ok else None


def cell(r):
    return "" if r is None else "N %d cost %.6g" % (int(r["N"]), fnum(r["cost"]))


def target_rows(rows, plan):
    out = []
    for c, v in plan["cases"].items():
        for ek, enm in NORMS:
            ref = v.get("floor_rel_l2") if ek == "eps_rel_l2" else v.get("floor_scheme")
            for t in plan["targets"]:
                r = dict(case_code=c, kappa0=v["kappa0"], norm=enm, target=t, reference_error=ref,
                         floor_5x=(5.0 * ref if ref is not None else None))
                if ref is None:
                    r["status"] = "no reference error recorded"
                elif t < 5.0 * ref:
                    r["status"] = "below reference floor"
                    out.append(r)
                    continue
                else:
                    r["status"] = "usable"
                best, flagged = {}, []
                for m in METHODS:
                    b = cheapest([x for x in rows if x["case_code"] == c and x["method"] == m], ek, t)
                    r["cheapest_%s" % ("HERM" if m.startswith("HERM") else m)] = cell(b)
                    if b is not None:
                        best[m] = fnum(b["cost"])
                        if b.get("run_flag"):
                            flagged.append("%s N %d (%s)" % (m, int(b["N"]), b["run_flag"]))
                r["cheapest_method"] = min(best, key=best.get) if best else ""
                r["flagged_cells"] = "; ".join(flagged)
                out.append(r)
    return out


def cat_rows(rows, plan):
    """cmp20_price.cost_at (the TGV sweep's envelope reading), every method incl. HERM"""
    import cmp20_price as CP
    out = []
    for c in plan["cases"]:
        for m in METHODS:
            rs = [dict(r, cost=fnum(r.get("cost")), eps_scheme=fnum(r.get("eps_scheme")),
                       eps_rel_l2=fnum(r.get("eps_rel_l2"))) for r in rows if r["case_code"] == c and r["method"] == m]
            if not rs:
                continue
            for ek, enm in NORMS:
                for t in plan["targets"]:
                    try:
                        cst, how, by = CP.cost_at(rs, t, ek)
                    except Exception as ex:                          # noqa: BLE001
                        cst, how, by = None, "failed: %s: %s" % (type(ex).__name__, ex), ""
                    fl = []
                    for tok in str(by or "").replace("N ", " ").replace("..", " ").split():
                        if tok.strip(",").isdigit():
                            n = int(tok.strip(","))
                            fl += ["N %d (%s)" % (n, r["run_flag"]) for r in rs if int(r["N"]) == n and r.get("run_flag")]
                    out.append(dict(case=words(c, plan), case_code=c, method=m, norm=enm, target=t, cost=cst, how=how,
                                    set_by=by, flagged_points_used="; ".join(sorted(set(fl)))))
    return out


# ------------------------------------------------------------------------------------------------ checks
def checks(out, rows, cats, plan):
    ck = {}
    bad = []
    for r in rows:
        if r["method"] in STAGES and r.get("completed") and fnum(r.get("cost")) is not None and fnum(r.get("steps")):
            per = fnum(r["cost"]) / fnum(r["steps"])
            if not (STAGES[r["method"]] - 1e-9 <= per <= STAGES[r["method"]] + 1.0 + 1e-9):
                bad.append(dict(case=r["case_code"], method=r["method"], N=r["N"], cost_per_step=per))
    ck["rk_cost_per_step"] = dict(ok=not bad, bad=bad, rule="RK3 / RK4 cost per step in [stages, stages + 1] f")
    bad = [dict(case=r["case_code"], method=r["method"], N=r["N"]) for r in rows
           if r["method"] in ("ARK3", "ARK4") and r.get("completed") and r.get("solves_check") is not True]
    ck["ark_solves_check"] = dict(ok=not bad, bad=bad, rule="every completed ARK run's per-solve record passed its count "
                                                            "check (else it is priced at the ledger's mean count)")
    bad = [dict(case=r["case_code"], method=r["method"], N=r["N"], why=r.get("run_flag")) for r in rows
           if r["method"] != "HERM (locked)" and r.get("completed") and fnum(r.get("cost")) is None]
    ck["comparators_priced"] = dict(ok=not bad, bad=bad, rule="a completed comparator run without a price = STOP")
    bad = []
    for c in plan["cases"]:
        for m in METHODS:
            for _ek, enm in NORMS:
                cs_ = [(x["target"], fnum(x["cost"])) for x in cats if x["case_code"] == c and x["method"] == m and
                       x["norm"] == enm]
                cs_ = sorted(cs_, key=lambda z: -z[0])
                prev = None
                for t, v in cs_:
                    if v is None:
                        continue
                    if prev is not None and v < prev - 1e-9 * max(1.0, prev):
                        bad.append(dict(case=c, method=m, norm=enm, target=t, cost=v, looser=prev))
                    prev = v
    ck["envelope_monotone"] = dict(ok=not bad, bad=bad, rule="the envelope cost never decreases as the target tightens")
    st = rjson(os.path.join(out, "checks", "khk6_listing_stage.json"), None)
    if st is None:
        ck["khk6_untouched"] = dict(ok=False, why="no stage listing")
    else:
        now = KJ.listing() if os.path.isdir(KJ.KHK) else None
        if now is None:
            ck["khk6_untouched"] = dict(ok=None, why="khk6_1 not reachable here (laptop rerun): stage listing kept")
        else:
            diff = sorted(set(k for k in set(st) | set(now) if st.get(k) != now.get(k)))
            ck["khk6_untouched"] = dict(ok=not diff, n_files=len(now), changed=diff[:50], n_changed=len(diff))
    la = rjson(os.path.join(out, "checks", "herm_lock_audit.json"), {}) or {}
    ck["herm_lock_audit"] = dict(ok=bool(la.get("ok")), n=la.get("n"), n_ok=la.get("n_ok"), bad=la.get("bad"))
    ck["ok"] = all(v.get("ok") is not False for v in ck.values() if isinstance(v, dict))
    return ck


# ------------------------------------------------------------------------------------------------ README
def fmt(x):
    v = fnum(x)
    return "" if v is None else ("%.0f" % v if v >= 100 else "%.3g" % v)


def readme(plan, rows, tgts, cats, ck, prov):
    L = []
    nc = sum(1 for r in rows if r["method"] != "HERM (locked)")
    ncc = sum(1 for r in rows if r["method"] != "HERM (locked)" and r["completed"])
    L.append("# Six KH conductions: HERM against RK3, RK4, ARK3 and ARK4 (%s)" % prov["date"])
    L.append("")
    L.append("This folder compares locked HERM with four comparators on the six new Kelvin-Helmholtz conductions "
             "(kappa0 0.006, 0.012, 0.015, 0.019, 0.024 and 0.048 T^3). It is the same comparison the TGV conduction "
             "sweep and the JAX-Fluids HIT cases got.")
    L.append("")
    L.append("## What ran")
    L.append("- ORCD job %s on mit_normal_gpu with one L40S, run folder %s, code tree %s." % (
        prov.get("job"), prov.get("run"), prov.get("tree")))
    L.append("- HERM was NOT rerun. Its rows are joined from the priced six-KH runs (%s)." % HERM_SOURCE)
    L.append("- The comparators are new: %d comparator runs, %d of them completed (runs_all_methods.csv)." % (nc, ncc))
    L.append("- RK3 and RK4: the smallest stable N was searched first (the run completes with relative l2 <= 0.1, "
             "bracketed to 0.4%). Then two rungs just above it (x 1.01, x 1.03) and x 1.5^k rungs until both norms "
             "were <= 5e-10. No rung was planned past the stability limit.")
    L.append("- ARK3 and ARK4 (warm-started GMRES, as HERM): six rungs per case from the KH order model of the TGV sweep "
             "job, then up to 2 finer rungs (x 1.4) while a target was unreached, and up to 2 coarser rungs (/ 1.3). "
             "Caps: ARK3 N 6000, ARK4 N 4000.")
    L.append("- A run was stopped as broken when it went non-finite, when density or pressure went <= 0, or when any "
             "field grew past 10 x its start value.")
    L.append("")
    L.append("## How cost is counted (the same for every method)")
    L.append("- The unit f is one smooth-flux right-hand side. Each case is priced on its OWN V2 table "
             "(tables/<case>__main.json of the six-KH job, timed alone on the card).")
    L.append("- HERM: hl_price10i, every solve at its own GMRES count, start ramp excluded (the TGV sweep's pricer).")
    L.append("- RK3 / RK4: the counted keys of the run's ledger on the same table.")
    L.append("- ARK3 / ARK4: the same table for every non-solve key; each solve priced from the ARK solve families "
             "measured in this job alone on the card (same protocol, same sample states), at its own GMRES count.")
    L.append("- Bookkeeping and feature builds are excluded everywhere. cost_other is the mean-GMRES-count convention.")
    L.append("")
    L.append("## Cheapest method per target (targets.csv)")
    L.append("Each cell is the cheapest completed run of that method whose error is at or below the target, as "
             "'N / cost in f'. 'below floor' means the target is below 5 x the reference's own error.")
    for _ek, enm in NORMS:
        L.append("")
        L.append("**%s**" % enm)
        L.append("")
        L.append("| case | target | HERM | RK3 | RK4 | ARK3 | ARK4 | cheapest |")
        L.append("|---|---|---|---|---|---|---|---|")
        for t in tgts:
            if t["norm"] != enm:
                continue
            if t["status"] != "usable":
                L.append("| %s | %g | %s |  |  |  |  |  |" % (t["case_code"], t["target"], t["status"]))
                continue
            cells = [str(t.get("cheapest_%s" % m) or "not reached").replace("N ", "").replace(" cost ", " / ")
                     for m in ("HERM", "RK3", "RK4", "ARK3", "ARK4")]
            L.append("| %s | %g | %s | %s |" % (t["case_code"], t["target"], " | ".join(cells),
                                                t.get("cheapest_method") or "none"))
    L.append("")
    L.append("cost_at_targets.csv gives the same cells read on each method's Pareto envelope (the TGV sweep's rule: "
             "log-log between envelope runs; above every error, the cheapest run).")
    L.append("")
    L.append("## What did not run or did not complete")
    nb = {}
    for r in rows:
        if r["method"] != "HERM (locked)" and not r["completed"]:
            nb.setdefault((r["case_code"], r["method"]), []).append("N %d (%s)" % (int(r["N"]), r.get("broke_reason") or
                                                                                  r.get("status") or ""))
    nh = [r for r in rows if r["method"] == "HERM (locked)" and not r["completed"]]
    L.append("- HERM: %d of its runs did not complete (the coarse rungs of the six-KH job; they are kept as rows with "
             "no cost)." % len(nh))
    if nb:
        for (c, m), v in sorted(nb.items()):
            L.append("- %s %s: %d broke or did not complete: %s." % (c, m, len(v), ", ".join(v[:8]) +
                                                                     (" ..." if len(v) > 8 else "")))
    else:
        L.append("- Every comparator run completed.")
    fails = prov.get("failed_tasks") or []
    L.append("- Failed job tasks: %s." % (", ".join(fails) if fails else "none"))
    nr = [t for t in tgts if t["status"] == "usable" for m in ("HERM", "RK3", "RK4", "ARK3", "ARK4")
          if not t.get("cheapest_%s" % m)]
    L.append("- Cells with no run reaching the target: %d (empty in targets.csv)." % len(nr))
    L.append("")
    L.append("## Checks (checks.json)")
    for k, v in ck.items():
        if isinstance(v, dict):
            L.append("- %s: %s. %s" % (k, {True: "passed", False: "FAILED", None: "not checked here"}[v.get("ok")],
                                       v.get("rule", v.get("why", ""))))
    L.append("")
    L.append("## Flags")
    L.append("- run_flag 'lower bound': some coarse-step solves raised before their GMRES count was recorded; they are "
             "counted with 0 iterations, so the cost is a lower bound. 'all-fallback': every counted step was redone in "
             "halves. targets.csv lists any cheapest cell read from a flagged run in flagged_cells.")
    L.append("")
    L.append("## Files")
    L.append("- runs_all_methods.csv: every run, one row each (columns as in the TGV sweep delivery).")
    L.append("- targets.csv: the cheapest run per method per (case, norm, target), with the reference floor rule.")
    L.append("- cost_at_targets.csv: the envelope reading per (case, method, norm, target).")
    L.append("- checks.json, provenance.json (code tree, input shas, ARK table shas, plan).")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--date", default=None)
    a = ap.parse_args(argv)
    plan = rjson(os.path.join(a.out, "plan.json"))
    date = a.date or time.strftime("%Y%m%d", time.gmtime())
    dst = os.path.join(a.out, "deliver", "kh_six_comparators_%s" % date)
    rows = herm_rows(a.out, plan) + cmp_rows(a.out, plan)
    order = {m: i for i, m in enumerate(METHODS)}
    rows.sort(key=lambda r: (r["case_code"], order[r["method"]], int(r["N"])))
    tgts = target_rows(rows, plan)
    cats = cat_rows(rows, plan)
    ck = checks(a.out, rows, cats, plan)
    import glob
    failed = sorted(os.path.basename(p)[:-6] for p in glob.glob(os.path.join(a.out, "done", "*.final")))
    for p in glob.glob(os.path.join(a.out, "done", "*.rc")):
        tid = os.path.basename(p)[:-3]
        lines = [ln.split() for ln in open(p) if ln.strip()]
        if lines and all(x[0] != "0" for x in lines) and tid not in failed:
            failed.append(tid)
    prov = dict(date=date, run=a.out, tree=os.environ.get("KC_TREE") or (open(os.path.join(a.out, "TREE_kc.txt")).read()
                                                                         .strip() if os.path.isfile(
                                                                             os.path.join(a.out, "TREE_kc.txt")) else None),
                job=os.environ.get("SLURM_JOB_ID"), staged_sha256=os.path.join(a.out, "STAGED_SHA256.txt"),
                ark_tables={c: (KJ.sha(os.path.join(a.out, "tables", "%s__cmp20.json" % c))
                                if os.path.isfile(os.path.join(a.out, "tables", "%s__cmp20.json" % c)) else None)
                            for c in plan["cases"]},
                main_tables=KJ.TABLE_SHA, herm_inputs=KJ.HERM_FILES, failed_tasks=sorted(failed),
                smoke=rjson(os.path.join(a.out, "done", "smoke.json"), {}), plan_estimate=plan.get("estimate"),
                cases={c: {k: v[k] for k in ("kappa0", "W", "h", "floor_rel_l2", "floor_scheme")}
                       for c, v in plan["cases"].items()})
    wcsv(os.path.join(dst, "runs_all_methods.csv"), rows, RUN_COLS)
    wcsv(os.path.join(dst, "targets.csv"), tgts, TGT_COLS)
    wcsv(os.path.join(dst, "cost_at_targets.csv"), cats, CAT_COLS)
    KJ.wjson(os.path.join(dst, "checks.json"), ck)
    KJ.wjson(os.path.join(dst, "provenance.json"), prov)
    with open(os.path.join(dst, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(readme(plan, rows, tgts, cats, ck, prov))
    print("[kc_tables] %d rows, %d target rows, %d envelope cells -> %s; checks %s" % (
        len(rows), len(tgts), len(cats), dst, "OK" if ck["ok"] else "FAILED %s" % [k for k, v in ck.items()
                                                                                    if isinstance(v, dict) and
                                                                                    v.get("ok") is False]), flush=True)
    return 0 if ck["ok"] else 6


if __name__ == "__main__":
    sys.exit(main())
