"""pf10_price.py -- V2 pricing per solve of the sweep10-case variant runs ("HERM lock6 (exit rule on) + piece floor 1e-7", NOT
the lock) with the SAME pricers that produced the locked sweep's delivered table: hermlocked/hl_price10i.py (dry matcher
first, then lane decisions 13-15: every solve at its own GMRES count, start ramp excluded; = sweep10's price10_ld13c, same
code as tree e62f2186) and hl_price10kb.py (the mean-count cross-check; = price10_fallback_kbar), each case on ITS OWN
cs16 V2 main table (sweep10's inputs/cs16/tables, staged sha-checked by pf10_job stage into RUN/inputs/cs16/tables).
No jax; read only on the runs.  hl_job10's registries are restricted IN MEMORY to the herm_lock6 arm and the rungs this
job ran (a planned run without hl_records/hl_rec.json is listed, not priced).
Layout (HL = RUN/price_ctl or RUN/price_hl): HL/runs10 -> RUN/runs10 (symlink), HL/inputs/cs16/tables (copies), then
the pricers' own HL/MATCH_OK.json, HL/price10_ld13/runs10_ld13.csv, HL/price10_fallback_kbar/runs10_fallback_kbar.csv;
this file adds HL/pf_priced/runs_by_rung.csv (ld13_to_rbr: the khk6 'runs_by_rung' columns, so kc_tables.herm_rows maps
it) and HL/pf_priced/done.json.  The SAME converter turns sweep10's own ld13c / kbar tables into the locked rows.
    python -B pf10_price.py --run RUN --hl HL --plan RUN/plan10.json [--only controls|all]
Exit: 0 ok; 2 refused (inputs); 3 dry matcher failed; 4 a pricer failed."""
import argparse
import csv
import json
import os
import shutil
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(S5))
HLD = os.path.join(S5, "hermlocked")
for _d in (HLD, CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
if SI not in sys.path:
    sys.path.insert(0, SI)

ARM = "herm_lock6"
RBR_COLS = ("case_code", "N", "dt", "completed", "cost_feq", "cost_other_convention_feq", "cost_fallback_kbar_crosscheck_feq",
            "n_unrecorded_rejected_solves", "n_unrecorded_start_solves", "cost_is_lower_bound", "note", "err_rel_l2",
            "err_scheme_norm", "passes_total", "counted_steps", "steps_fell_back", "section10_ok",
            "solves_matched_to_steps", "step_costs_sum_equals_cost", "nof", "scheme")


def say(m):
    print("[pf10_price %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(p + ".tmp", p)


def ld13_to_rbr(ld13_csv, kbar_csv=None, scheme="HERM (locked, lock6 quintic)", keep=None):
    """runs10_ld13.csv (+ runs10_fallback_kbar.csv) herm_lock6 rows -> runs_by_rung rows (bn_khk_price.post's mapping:
    cost_feq = C, cost_other_convention_feq = C_other_convention, kbar cross-check = kbar C, completed 'yes' iff
    nof_accepted).  keep: {case: set(N)} restricts the rows"""
    kb = {}
    if kbar_csv and os.path.isfile(kbar_csv):
        kb = {(r["case"], int(r["N"])): r for r in csv.DictReader(open(kbar_csv, newline=""))
              if r.get("arm", ARM) == ARM}
    out = []
    for r in csv.DictReader(open(ld13_csv, newline="")):
        if r.get("arm") != ARM:
            continue
        c, n = r["case"], int(r["N"])
        if keep is not None and n not in keep.get(c, ()):
            continue
        done = r["nof_accepted"] == "1"
        k = kb.get((c, n), {})
        out.append(dict(case_code=c, N=n, dt=r.get("dt"), completed="yes" if done else "no (solver did not complete)",
                        cost_feq=r.get("C") if done else "", cost_other_convention_feq=r.get("C_other_convention") if done
                        else "", cost_fallback_kbar_crosscheck_feq=k.get("C") if done else "",
                        n_unrecorded_rejected_solves=r.get("n_unrecorded_rejected_solves"),
                        n_unrecorded_start_solves=r.get("n_unrecorded_start_solves"),
                        cost_is_lower_bound=r.get("cost_is_lower_bound"), note=r.get("note"),
                        err_rel_l2=r.get("err_rel_l2"), err_scheme_norm=r.get("err_scheme_norm"),
                        passes_total=r.get("passes_total"), counted_steps=r.get("counted_steps"),
                        steps_fell_back=r.get("steps_fell_back"), section10_ok=r.get("section10_ok"),
                        solves_matched_to_steps=r.get("solves_attributed"),
                        step_costs_sum_equals_cost=r.get("step_sum_equals_run_C"), nof=r.get("nof"), scheme=scheme))
    return out


def write_rbr(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(RBR_COLS))
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in RBR_COLS})


def plan_rungs(plan, only="all"):
    out = {}
    for r in plan["runs"]:
        if only == "controls" and not r["control"]:
            continue
        out.setdefault(r["case"], []).append(int(r["N"]))
    return {c: sorted(v) for c, v in out.items()}


def wire10(rungs):
    """hl_job10's own registries, restricted in memory: arm herm_lock6, each case's rungs = this job's"""
    import hl_job8 as J8
    import hl_job10 as J10
    for c in list(J10.CASES10):
        if c not in rungs:
            J10.CASES10.pop(c)
    for c, ns in rungs.items():
        J10.CASES10[c] = dict(J10.CASES10[c], rungs=tuple(ns))
        J8.CASES8[c] = J10.CASES10[c]
    J10.ARMS10 = (ARM,)
    return J8, J10


def stage_hl(run, hl, cases):
    os.makedirs(hl, exist_ok=True)
    link = os.path.join(hl, "runs10")
    if not os.path.lexists(link):
        os.symlink(os.path.join(run, "runs10"), link)
    ok = True
    for c in cases:
        src = os.path.join(run, "inputs", "cs16", "tables", "%s__main.json" % c)
        dst = os.path.join(hl, "inputs", "cs16", "tables", "%s__main.json" % c)
        if os.path.isfile(src) and not os.path.isfile(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
        ok = ok and os.path.isfile(dst)
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--hl", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--only", choices=("controls", "all"), default="all")
    a = ap.parse_args(argv)
    plan = json.load(open(a.plan))
    rungs, missing = {}, []
    for c, ns in plan_rungs(plan, a.only).items():
        for n in ns:
            if os.path.isfile(os.path.join(a.run, "runs10", ARM, c, "N%04d" % n, "plain", "hl_records", "hl_rec.json")):
                rungs.setdefault(c, []).append(n)
            else:
                missing.append((c, n))
    if not rungs:
        say("REFUSED: no planned run has records")
        return 4
    if not stage_hl(a.run, a.hl, sorted(rungs)):
        say("REFUSED: tables not staged")
        return 2
    wire10(rungs)
    import hl_price10i as P13
    import hl_price10kb as PKB
    res = dict(rungs=rungs, only=a.only, planned_without_records=missing)
    if not os.path.isfile(os.path.join(a.hl, "MATCH_OK.json")):
        rc = P13.main(["--hl", a.hl, "--dry"])
        if rc:
            wjson(os.path.join(a.hl, "pf_priced", "done.json"), dict(res, ok=False, dry_rc=rc))
            return 3
    if not os.path.isfile(os.path.join(a.hl, "price10_ld13", "done.json")):
        P13.main(["--hl", a.hl])
    ld = json.load(open(os.path.join(a.hl, "price10_ld13", "done.json")))
    if not os.path.isfile(os.path.join(a.hl, "price10_fallback_kbar", "done.json")):
        PKB.main(["--hl", a.hl])
    kb = json.load(open(os.path.join(a.hl, "price10_fallback_kbar", "done.json")))
    rows = ld13_to_rbr(os.path.join(a.hl, "price10_ld13", "runs10_ld13.csv"),
                       os.path.join(a.hl, "price10_fallback_kbar", "runs10_fallback_kbar.csv"), scheme=
                       "HERM lock6 (exit rule on) + piece floor 1e-7 (NOT the lock)")
    write_rbr(rows, os.path.join(a.hl, "pf_priced", "runs_by_rung.csv"))
    ok = bool(ld.get("ok")) and bool(kb.get("ok"))
    res.update(ok=ok, n_rows=len(rows), ld13={k: v for k, v in ld.items() if k != "errors"},
               kbar={k: v for k, v in kb.items() if k != "runs"})
    wjson(os.path.join(a.hl, "pf_priced", "done.json"), res)
    say("%s: %d rows priced, missing records %s; ld13 ok %s, kbar ok %s" % (a.only, len(rows), missing, ld.get("ok"),
                                                                           kb.get("ok")))
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
