"""pf_tables.py -- the analysis of the variant job "HERM lock6 + piece floor 1e-7" (NOT the lock) on the six KH conductions:
the NEW HERM cost envelope and the competitor / HERM ratios, side by side with the locked ones.  No jax (laptop or the job's
deliver phase).  Nothing re-derived: the HERM rows are mapped by khk6_cmp/kc_tables.herm_rows (the comparator delivery's own
mapping: lower-bound / all-fallback flags, costs, errors) and every envelope cell is cmp20_price.cost_at (the TGV sweep's
rule that kc_tables.cat_rows applies: Pareto lower envelope, log-log between envelope runs, 'met by the cheapest completed
run' above every error).
  NEW HERM envelope, per case and norm = cost_at over
      {locked rows (completed) whose run had NO fallback step, at rungs this job did not rerun}
    U {every variant row (this job's priced runs, incl. the identity controls and any run that did not complete)}.
  Each rung appears once; 'set_by' names its source (locked / variant).  The locked envelope is recomputed from ALL locked
  rows by the same call and must equal the comparator delivery's HERM (locked) cells (cost_at_targets.csv) exactly.
  Competitor costs (RK3, RK4, ARK3, ARK4) are the comparator delivery's cost_at_targets.csv cells, unchanged; ratio =
  competitor cost / HERM cost (> 1: HERM cheaper), the convention of its ratios_all_targets.csv.
Files (OUT/kh_six_pf1e-7_<date>/): runs_variant_vs_locked.csv, herm_envelope_locked_vs_variant.csv,
ratios_locked_vs_variant.csv, checks.json, provenance.json, README.md.
    python -B pf_tables.py --locked LOCKED_runs_by_rung.csv --variant VARIANT_runs_by_rung.csv --cmp cost_at_targets.csv
                           --out OUTDIR [--plan plan.json] [--checks-dir RUN/checks] [--run RUN] [--date YYYYMMDD]
Exit 0 ok; 6 a check failed (files written anyway)."""
import argparse
import os
import shutil
import sys
import tempfile
import time

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
KC = os.path.join(S5, "khk6_cmp")
for _d in (KC, CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import kc_tables as KT  # noqa: E402  (sets the wp16 / cmp20 / cs16 / hermlocked paths; no jax)
import kc_job as KJ  # noqa: E402
import pf_lock as PF  # noqa: E402

TARGETS = (1e-6, 1e-7, 1e-8, 1e-9)
COMPS = ("RK3", "RK4", "ARK3", "ARK4")
LOCKED = "HERM (locked)"
fnum = KT.fnum


def plan_cases():
    return {c: dict(W=KJ.W_PIN[c], kappa0=KJ.KAPPA[c]) for c in KJ.CASES}


def rows_of(csv_path, method, source, cases=None):
    """kc_tables.herm_rows on one priced runs_by_rung.csv (staged into a temp RUN layout), + the fallback count"""
    tmp = tempfile.mkdtemp(prefix="pf_rows_")
    try:
        d = os.path.join(tmp, "inputs", "herm")
        os.makedirs(d)
        shutil.copyfile(csv_path, os.path.join(d, "runs_by_rung.csv"))
        rows = KT.herm_rows(tmp, dict(cases=cases or plan_cases()))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    raw = {(r["case_code"], int(float(r["N"]))): r for r in KT.rcsv(csv_path)}
    for r in rows:
        x = raw[(r["case_code"], int(r["N"]))]
        r.update(method=method, source=source, steps_fell_back=int(float(x.get("steps_fell_back") or 0)),
                 passes_total=fnum(x.get("passes_total")), completed_text=x.get("completed"))
    return rows


def env_rows(rows):
    return [dict(r, cost=fnum(r.get("cost")), eps_scheme=fnum(r.get("eps_scheme")), eps_rel_l2=fnum(r.get("eps_rel_l2")))
            for r in rows]


def cost_at(rows, t, ek):
    import cmp20_price as CP
    try:
        return CP.cost_at(env_rows(rows), t, ek)
    except Exception as ex:                                          # noqa: BLE001  recorded (as kc_tables.cat_rows)
        return None, "failed: %s: %s" % (type(ex).__name__, ex), ""


def new_set(locked, variant):
    """the NEW HERM point set of one case: locked completed no-fallback rows at rungs not rerun + all variant rows"""
    vN = set(int(r["N"]) for r in variant)
    keep = [r for r in locked if r["completed"] and r["steps_fell_back"] == 0 and int(r["N"]) not in vN]
    return keep + list(variant)


def source_of(by, rows):
    """'N a..N b' -> 'variant N a .. locked N b'"""
    src = {int(r["N"]): ("variant" if r["source"] == "variant" else "locked") for r in rows}
    toks = []
    for part in str(by or "").split(".."):
        p = part.strip()
        if p.startswith("N ") and p[2:].strip().isdigit():
            n = int(p[2:])
            toks.append("%s N %d" % (src.get(n, "?"), n))
        elif p:
            toks.append(p)
    return " .. ".join(toks)


def read_cmp(path):
    """{(case, method, norm, target): cost} of the comparator delivery's cost_at_targets.csv"""
    out = {}
    for r in KT.rcsv(path):
        c = r.get("case_code") or r["case"]                 # khk6 delivery: case_code; cmp20 report: case
        out[(c, r["method"], r["norm"], float(r["target"]))] = (fnum(r["cost"]), r.get("set_by"))
    return out


def ratio(a, b):
    return (a / b) if (a is not None and b) else None


def build(locked_csv, variant_csv, cmp_csv, plan=None, cases=None, label=None):
    """cases: {case: dict(W, kappa0)} (default: the six KH conductions); label: the variant's method label.  The
    locked-envelope reproduction check runs where the comparator table carries HERM (locked) cells (the khk6 delivery);
    where it has none (cmp20's report) the cell is recorded as not checked here (None)"""
    cases = cases or plan_cases()
    L = rows_of(locked_csv, LOCKED, "locked", cases)
    V = rows_of(variant_csv, label or PF.LABEL, "variant", cases)
    C = read_cmp(cmp_csv)
    has_locked = any(k[1] == LOCKED for k in C)
    ctl = {(r["case"], int(r["N"])): bool(r["control"]) for r in (plan or {}).get("runs", [])}
    runs, env, rat, bad_repro, mono = [], [], [], [], []
    for c in cases:
        kap, Wc = cases[c]["kappa0"], cases[c]["W"]
        lc = [r for r in L if r["case_code"] == c]
        vc = [r for r in V if r["case_code"] == c]
        lmap = {int(r["N"]): r for r in lc}
        for v in sorted(vc, key=lambda r: int(r["N"])):
            n = int(v["N"])
            lo = lmap.get(n, {})
            runs.append(dict(case_code=c, kappa0=kap, N=n, dt=v.get("dt"), control=ctl.get((c, n)),
                             locked_completed=lo.get("completed"), locked_steps_fell_back=lo.get("steps_fell_back"),
                             locked_passes=lo.get("passes_total"), locked_cost=lo.get("cost"),
                             locked_err_rel_l2=lo.get("eps_rel_l2"), locked_err_scheme=lo.get("eps_scheme"),
                             locked_flag=lo.get("run_flag"),
                             variant_completed=v["completed"], variant_status=v.get("completed_text"),
                             variant_steps_fell_back=v["steps_fell_back"], variant_passes=v.get("passes_total"),
                             variant_cost=v.get("cost"), variant_err_rel_l2=v.get("eps_rel_l2"),
                             variant_err_scheme=v.get("eps_scheme"), variant_flag=v.get("run_flag"),
                             cost_variant_over_locked=ratio(fnum(v.get("cost")), fnum(lo.get("cost")))))
        ns = new_set(lc, vc)
        for ek, enm in KT.NORMS:
            prev = None
            for t in TARGETS:
                cl, hl, bl = cost_at(lc, t, ek)
                cn, hn, bn = cost_at(ns, t, ek)
                want = C.get((c, LOCKED, enm, t), (None, None))[0]
                rep = (cl is None and want is None) or (cl is not None and want is not None and
                                                        abs(cl - want) <= 1e-9 * max(1.0, abs(want)))
                if not has_locked:
                    rep = None
                elif not rep:
                    bad_repro.append(dict(case=c, norm=enm, target=t, recomputed=cl, delivered=want))
                if cn is not None and prev is not None and cn < prev - 1e-9 * prev:
                    mono.append(dict(case=c, norm=enm, target=t, cost=cn, looser=prev))
                prev = cn if cn is not None else prev
                env.append(dict(case_code=c, kappa0=kap, norm=enm, target=t, cost_locked=cl,
                                set_by_locked="locked " + str(bl) if bl else "", how_locked=hl, cost_new=cn,
                                set_by_new=source_of(bn, ns), how_new=hn,
                                new_over_locked=ratio(cn, cl), locked_reproduces_delivery=rep))
                r = dict(case_code=c, kappa0=kap, W=Wc, norm=enm, target=t, HERM_locked=cl, HERM_new=cn,
                         HERM_new_set_by=source_of(bn, ns))
                for m in COMPS:
                    cc = C.get((c, m, enm, t), (None, None))[0]
                    r["%s_cost" % m] = cc
                    r["%s_over_HERM_locked" % m] = ratio(cc, cl)
                    r["%s_over_HERM_new" % m] = ratio(cc, cn)
                rat.append(r)
    checks = dict(
        locked_envelope_reproduces_delivery=dict(ok=(not bad_repro) if has_locked else None, bad=bad_repro, rule=(
            "cost_at over ALL locked rows == the comparator delivery's HERM (locked) cell (rel 1e-9), every case x norm "
            "x target")),
        new_envelope_monotone=dict(ok=not mono, bad=mono, rule="the new envelope cost never decreases as the target "
                                                               "tightens"),
        variant_rows=dict(ok=bool(V), n=len(V), n_completed=sum(1 for r in V if r["completed"])))
    return runs, env, rat, checks


RUN_COLS = ("case_code", "kappa0", "N", "dt", "control", "locked_completed", "locked_steps_fell_back", "locked_passes",
            "locked_cost", "locked_err_rel_l2", "locked_err_scheme", "locked_flag", "variant_completed", "variant_status",
            "variant_steps_fell_back", "variant_passes", "variant_cost", "variant_err_rel_l2", "variant_err_scheme",
            "variant_flag", "cost_variant_over_locked")
ENV_COLS = ("case_code", "kappa0", "norm", "target", "cost_locked", "set_by_locked", "how_locked", "cost_new", "set_by_new",
            "how_new", "new_over_locked", "locked_reproduces_delivery")
RAT_COLS = ("case_code", "kappa0", "W", "norm", "target", "HERM_locked", "HERM_new", "HERM_new_set_by") + tuple(
    "%s_%s" % (m, k) for m in COMPS for k in ("cost", "over_HERM_locked", "over_HERM_new"))


def f0(x):
    v = fnum(x)
    return "" if v is None else ("%.0f" % v if v >= 100 else "%.3g" % v)


def f2(x):
    v = fnum(x)
    return "-" if v is None else "%.2f" % v


def readme(runs, env, rat, checks, prov):
    L = [prov.get("title") or "# Six KH conductions: HERM with the piece floor at 1e-7 instead of 3e-10 (%s)" % prov["date"],
         "",
         "This is NOT the locked HERM. It is the lock with ONE change: a fallback piece now stops when its update is "
         "below 1e-7 (1 + |u|) instead of 3e-10 (1 + |u|). Everything else is the lock: quintic predictor, exit rule with "
         "B = 19 on full steps, start tolerance 3e-10, full-step floor 3e-10, theta 0.1, pass cap 60, halving down to dt/32.",
         "", "## What ran",
         "- One ORCD GPU job (%s), run folder %s, code %s." % (prov.get("job"), prov.get("run"), prov.get("tree")),
         prov.get("cases_line") or "- Same six cases, same references, same windows, same norms and the same per-case "
                                    "cost tables as the locked runs.",
         "- Rungs: every rung where the locked run fell back at least once or did not complete, plus the next two finer "
         "rungs. The finer rungs take no fallback piece, so they must equal the locked runs exactly (identity controls).",
         "- %d runs; %d completed." % (len(runs), sum(1 for r in runs if r["variant_completed"])), "",
         "## Checks"]
    for k, v in checks.items():
        if isinstance(v, dict):
            L.append("- %s: %s. %s" % (k, {True: "passed", False: "FAILED", None: "not checked here"}[v.get("ok")],
                                       v.get("rule", "")))
    L += ["", "## How the new HERM cost is read",
          "- The point set per case: the locked runs with no fallback step, plus every run of this job.",
          "- The cost at a target is read on that set's cost-error envelope, with the same rule as the comparator delivery "
          "(log-log between envelope runs; above every error, the cheapest run).",
          "- Competitor costs are unchanged from the comparator delivery. Ratio = competitor cost / HERM cost, so a ratio "
          "above 1 means HERM is cheaper.", ""]
    for _ek, enm in KT.NORMS:
        L += ["## HERM cost and ratios, %s" % enm, "",
              "Each ratio cell is 'locked -> new'. Cost in f (smooth-flux right-hand sides).", "",
              "| case | target | HERM locked | HERM new | set by | RK3 / HERM | RK4 / HERM | ARK3 / HERM | ARK4 / HERM |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in rat:
            if r["norm"] != enm:
                continue
            cells = ["%s -> %s" % (f2(r["%s_over_HERM_locked" % m]), f2(r["%s_over_HERM_new" % m])) for m in COMPS]
            L.append("| κ₀ %s | %g | %s | %s | %s | %s |" % (r["kappa0"], r["target"], f0(r["HERM_locked"]),
                                                             f0(r["HERM_new"]), r["HERM_new_set_by"], " | ".join(cells)))
        L.append("")
    L += ["## The rerun rungs (runs_variant_vs_locked.csv)",
          "Each cell is cost in f / relative l2 error at T, locked -> new. 'no' = did not complete.", "",
          "| case | N | control | locked | new | cost new / locked |", "|---|---|---|---|---|---|"]
    for r in runs:
        lo = ("%s / %s" % (f0(r["locked_cost"]), f0(r["locked_err_rel_l2"]))) if r["locked_completed"] else "no"
        nw = ("%s / %s" % (f0(r["variant_cost"]), f0(r["variant_err_rel_l2"]))) if r["variant_completed"] else "no"
        L.append("| κ₀ %s | %d | %s | %s | %s | %s |" % (r["kappa0"], r["N"], "yes" if r["control"] else "",
                                                         lo, nw, f2(r["cost_variant_over_locked"])))
    L += ["", "## Files",
          "- runs_variant_vs_locked.csv: every rerun rung, locked and new side by side (cost, errors, passes, fallbacks).",
          "- herm_envelope_locked_vs_variant.csv: HERM cost per case, norm and target, locked and new, and which run sets it.",
          "- ratios_locked_vs_variant.csv: competitor costs and competitor / HERM ratios, locked and new.",
          "- checks.json, provenance.json."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--locked", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--cmp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", default=None)
    ap.add_argument("--checks-dir", default=None)
    ap.add_argument("--run", default=None)
    ap.add_argument("--date", default=None)
    a = ap.parse_args(argv)
    plan = KT.rjson(a.plan) if a.plan else None
    date = a.date or time.strftime("%Y%m%d", time.gmtime())
    dst = os.path.join(a.out, "kh_six_pf1e-7_%s" % date)
    runs, env, rat, ck = build(a.locked, a.variant, a.cmp, plan)
    if a.checks_dir:
        for name, f in (("identity_controls", "identity_controls.json"), ("variant_audit", "variant_audit.json"),
                        ("khk6_untouched", "khk6_untouched.json")):
            j = KT.rjson(os.path.join(a.checks_dir, f), None)
            ck[name] = dict(ok=None if j is None else bool(j.get("ok")), rule=(j or {}).get("rule", ""),
                            n=(j or {}).get("n"), n_ok=(j or {}).get("n_ok"))
    ck["ok"] = all(v.get("ok") is not False for v in ck.values() if isinstance(v, dict))
    prov = dict(date=date, label=PF.LABEL, piece_floor=PF.PIECE_FLOOR_PF, run=a.run, job=os.environ.get("SLURM_JOB_ID"),
                tree=os.environ.get("PF_TREE"), inputs={k: (p, KJ.sha(p)) for k, p in (("locked", a.locked),
                                                                                       ("variant", a.variant),
                                                                                       ("cmp", a.cmp))},
                plan_rule=(plan or {}).get("rule"), envelope_rule="cmp20_price.cost_at (kc_tables.cat_rows' rule)")
    KT.wcsv(os.path.join(dst, "runs_variant_vs_locked.csv"), runs, RUN_COLS)
    KT.wcsv(os.path.join(dst, "herm_envelope_locked_vs_variant.csv"), env, ENV_COLS)
    KT.wcsv(os.path.join(dst, "ratios_locked_vs_variant.csv"), rat, RAT_COLS)
    KJ.wjson(os.path.join(dst, "checks.json"), ck)
    KJ.wjson(os.path.join(dst, "provenance.json"), prov)
    with open(os.path.join(dst, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(readme(runs, env, rat, ck, prov))
    print("[pf_tables] %d rerun rows, %d envelope cells, %d ratio rows -> %s; checks %s" % (
        len(runs), len(env), len(rat), dst, "OK" if ck["ok"] else "FAILED %s" % [k for k, v in ck.items()
                                                                                 if isinstance(v, dict) and
                                                                                 v.get("ok") is False]), flush=True)
    return 0 if ck["ok"] else 6


if __name__ == "__main__":
    sys.exit(main())
