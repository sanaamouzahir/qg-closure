#!/usr/bin/env python3
"""gate_stage1.py -- stage-1 gate of the diagnostic job: arm A (fully instrumented, net off) must reproduce job
28724047's net-off arms BIT FOR BIT in states and scheme cost.  Stdlib only (no numpy, no JAX).

The old run saved no state arrays, so "states" = every state-derived number it recorded, compared as exact strings /
exact floats (repr round trip):
  errors.csv          every column (error vs the reference at every 100 h_RK3 and at T, scheme norm and rel l2)
  steps.csv           per main step: eps (both norms), t, dt, kind, fallback, passes, pieces, depths, h/dt, piece
                      passes, rejections, stop, RHS / f / Krylov counts, priced f-eq per step
  passes.csv          per pass: k, nu, |d_k|, |D_k|, rates, test, stop, reject, counts, ledger
  solves.csv          per solve: passes, ok, reason, rate lists, |D| list, counts, ledger
  summary.json        cost (total, start, head, status), counters, start ledger, err_T in both norms, error grids,
                      pass / piece / rejection totals, v3 counters (via row.json)
  row.json            ledger, ledger_by_comp, counters, c_T, err_T, errors, errors_rel_l2, f_count, v3_counters,
                      stop_error_sum, passes_per_step, nsteps
Columns / keys that only carry walls, provenance, paths or the arm label are excluded (EXCLUDE_*).  A column present in
the old file but missing in the new one is a FAILURE (the recorder must keep every old column); new columns are ignored.
NOTE: only arm A (net off) is gated.  The net arms C1 C2 C3 are EXPECTED to differ from 28724047's net arm: the merged
tree carries rhem3 929b91d5 (plain-Phi pre-tests), which change net-on runs but leave no-net runs bit-identical.
EARLY GATE (--steps K, Sanaa 11 Nov): a K-step run of arm A vs the FIRST K steps of the old run: steps.csv / passes.csv /
solves.csv rows with step < K (per-step eps, passes, |d_k|, |D_k|, rates, counts, ledger, priced f-eq per step) and the
summary's start ledger / t0 / dt_over_h / reference sha.  A cell the short run leaves EMPTY (e.g. a field computed only
at the end of a full run) is counted as not computed and listed, never as a match; every non-empty cell must be equal.
errors.csv and row.json totals are full-run quantities and are not compared in the early gate.
Usage: gate_stage1.py [--steps K] --new <A dir of one flow> --old <28724047 plain dir of that flow> [--new ... --old ...]
       [--report gate.json]      pairs are matched in order.  Exit 0 identical; 1 any difference; 2 usage / missing.
"""
import argparse
import csv
import json
import os
import sys

# FIX_1 (11 Nov, job 28745813): the relative-l2 error vs the reference is a POST-RUN JAX reduction (FT.rel_l2 on the
# GPU), not a state and not a cost: in the early gate it differed from 28724047 by 2-3 ulps while every state-derived
# number (|d_k|, |D_k|, rates, eps in the scheme norm, counts, ledger, priced cost) was bit-identical.  These columns /
# keys are compared to REL_TOL (relative) and reported separately; everything else stays exact.
REL_TOL = 1e-13
ULP_COL = {"eps_rel_l2", "rel_l2"}
ULP_KEYS = {"err_T_rel_l2", "errors_rel_l2_grid", "errors_rel_l2"}
ULP_SEEN = {"max_rel_diff": 0.0, "n_cells_not_exact": 0}


def close_rel(x, y):
    try:
        a, b = float(x), float(y)
    except (TypeError, ValueError):
        return x == y
    if a == b:
        return True
    d = abs(a - b) / max(abs(a), abs(b))
    ULP_SEEN["max_rel_diff"] = max(ULP_SEEN["max_rel_diff"], d)
    ULP_SEEN["n_cells_not_exact"] += 1
    return d <= REL_TOL


def close_json(x, y):
    if isinstance(x, dict) and isinstance(y, dict):
        return x.keys() == y.keys() and all(close_json(x[k], y[k]) for k in x)
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(close_json(a, b) for a, b in zip(x, y))
    if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
        return close_rel(x, y)
    return x == y


# job 2 (launcher, 11 Nov evening): rec_s / record_s are the recorder's own wall seconds and 'saved' is the StepSaver's
# record-only flag (on in run_2's full arm A, off in a --no-save run, step set depends on --max-steps): none is a state or
# a cost.  Job 28752916's proof_fix2 tasks failed on exactly rec_s / record_s (walls) with every other cell identical.
EXCLUDE_COL = {"arm", "wall_step_s", "wall_pass_s", "wall_solve_s", "net_fwd_s", "eps_ref_source", "rec_s", "record_s",
               "saved"}
CSVS = ("errors.csv", "steps.csv", "passes.csv", "solves.csv")
SUMMARY_KEYS = ("n_steps", "n_steps_planned", "completed", "status", "passes_total", "passes_full", "passes_pieces",
                "n_full_attempts", "full_attempts_rejected", "full_attempt_reject_reasons", "steps_fell_back",
                "n_pieces", "pieces_ok", "pieces_failed", "piece_fail_reasons", "piece_depth_hist", "net_calls",
                "gate_opens", "rates_full", "rates_pieces", "n_rhs_passes", "n_krylov_passes", "n_rhs_steps",
                "err_T_scheme_norm", "err_T_rel_l2", "errors_scheme_grid", "errors_rel_l2_grid", "counters", "nsubfb",
                "cost.cost_total", "cost.cost_start", "cost.cost_head", "cost.cost_status", "start_ledger",
                "dt_over_h", "window", "t0", "reference_record_sha256")
ROW_KEYS = ("ledger", "ledger_by_comp", "counters", "c_T", "err_T", "errors", "errors_rel_l2", "err_T_rel_l2",
            "err_T_scheme_norm", "f_count", "v3_counters", "stop_error_sum", "passes_per_step", "nsteps", "Nt",
            "dt", "h_rk3", "T", "halvings", "nsubfb", "subnet_counters", "halve_counts")
MUST_HAVE = ("errors.csv", "steps.csv", "passes.csv", "summary.json", "row.json")


def get(x, dotted):
    for p in dotted.split("."):
        if not isinstance(x, dict) or p not in x:
            raise KeyError(dotted)
        x = x[p]
    return x


def cmp_csv(new, old, label, fails, maxshow=5, steps=None, notes=None):
    with open(old, newline="") as f:
        ro = list(csv.DictReader(f))
    with open(new, newline="") as f:
        rn = list(csv.DictReader(f))
    if steps is not None:
        ro = [r for r in ro if int(float(r["step"])) < steps]
        rn = [r for r in rn if int(float(r["step"])) < steps]
        if not ro:
            fails.append("%s: the old file has no rows with step < %d" % (label, steps))
    co = list(ro[0].keys()) if ro else []
    cn = set(rn[0].keys()) if rn else set()
    miss = [c for c in co if c not in cn and c not in EXCLUDE_COL]
    if miss:
        fails.append("%s: columns missing in the new file: %s" % (label, miss))
    if len(ro) != len(rn):
        fails.append("%s: %d rows new vs %d old" % (label, len(rn), len(ro)))
        return 0
    cols = [c for c in co if c in cn and c not in EXCLUDE_COL]
    nd, shown = 0, 0
    for i, (a, b) in enumerate(zip(rn, ro)):
        for c in cols:
            if steps is not None and a[c] == "" and b[c] != "":
                if notes is not None:
                    notes.setdefault(label + ":" + c, 0)
                    notes[label + ":" + c] += 1
                continue
            if c in ULP_COL and a[c] != b[c] and close_rel(a[c], b[c]):
                continue
            if a[c] != b[c]:
                nd += 1
                if shown < maxshow:
                    fails.append("%s row %d col %s: new %r old %r" % (label, i, c, a[c], b[c]))
                    shown += 1
    if nd > shown:
        fails.append("%s: %d differing cells in total" % (label, nd))
    return len(ro) * len(cols)


def cmp_json(new, old, keys, label, fails):
    jn = json.load(open(new))
    jo = json.load(open(old))
    n = 0
    for k in keys:
        try:
            vo = get(jo, k)
        except KeyError:
            continue                                            # the old file never had it: nothing to reproduce
        try:
            vn = get(jn, k)
        except KeyError:
            fails.append("%s: key %s missing in the new file" % (label, k))
            continue
        n += 1
        if k in ULP_KEYS:
            if not close_json(vn, vo):
                fails.append("%s: %s differs beyond rel %g: new %s | old %s" % (label, k, REL_TOL, json.dumps(vn)[:200],
                                                                               json.dumps(vo)[:200]))
            continue
        if json.dumps(vn, sort_keys=True) != json.dumps(vo, sort_keys=True):
            fails.append("%s: %s differs: new %s | old %s" % (label, k, json.dumps(vn)[:200], json.dumps(vo)[:200]))
    return n


EARLY_SUMMARY = ("start_ledger", "dt_over_h", "window", "t0", "reference_record_sha256")


def gate_pair(new, old, steps=None, notes=None):
    fails, n = [], 0
    if steps is not None:
        for f in ("steps.csv", "passes.csv", "solves.csv", "summary.json"):
            if not os.path.isfile(os.path.join(new, f)) or not os.path.isfile(os.path.join(old, f)):
                fails.append("missing %s" % f)
        if fails:
            return fails, 0
        for f in ("steps.csv", "passes.csv", "solves.csv"):
            n += cmp_csv(os.path.join(new, f), os.path.join(old, f), f, fails, steps=steps, notes=notes)
        n += cmp_json(os.path.join(new, "summary.json"), os.path.join(old, "summary.json"), EARLY_SUMMARY,
                      "summary.json", fails)
        return fails, n
    for f in MUST_HAVE:
        for d in (new, old):
            if not os.path.isfile(os.path.join(d, f)):
                fails.append("missing %s" % os.path.join(d, f))
    if fails:
        return fails, 0
    for f in CSVS:
        if os.path.isfile(os.path.join(old, f)):
            if not os.path.isfile(os.path.join(new, f)):
                fails.append("missing %s" % os.path.join(new, f))
                continue
            n += cmp_csv(os.path.join(new, f), os.path.join(old, f), f, fails)
    n += cmp_json(os.path.join(new, "summary.json"), os.path.join(old, "summary.json"), SUMMARY_KEYS, "summary.json",
                  fails)
    n += cmp_json(os.path.join(new, "row.json"), os.path.join(old, "row.json"), ROW_KEYS, "row.json", fails)
    sn = json.load(open(os.path.join(new, "summary.json")))
    if not sn.get("complete", False):
        fails.append("summary.json: new arm A not complete")
    return fails, n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", action="append", required=True)
    ap.add_argument("--old", action="append", required=True)
    ap.add_argument("--report", default=None)
    ap.add_argument("--steps", type=int, default=None, help="early gate: compare only the first K steps")
    a = ap.parse_args(argv)
    if len(a.new) != len(a.old):
        print("== usage: --new and --old must pair up")
        return 2
    rep, bad, missing = {}, 0, False
    for new, old in zip(a.new, a.old):
        notes = {}
        fails, n = gate_pair(new, old, a.steps, notes)
        missing |= any(f.startswith("missing ") for f in fails)
        rep[new] = {"old": old, "compared": n, "fails": fails, "identical": not fails, "steps": a.steps,
                    "not_computed_in_short_run": notes}
        if notes:
            print("   NOTE cells empty in the short run (not compared): %s" % notes)
        rep[new]["rel_l2_not_exact"] = dict(ULP_SEEN)
        print("== %s vs %s: %d values compared, %s" % (new, old, n, "IDENTICAL" if not fails else
                                                         "%d DIFFERENCES" % len(fails)))
        for f in fails[:40]:
            print("   DIFF " + f)
        bad += bool(fails)
    if a.report:
        with open(a.report, "w") as f:
            json.dump(rep, f, indent=1)
    what = "the first %d steps of " % a.steps if a.steps else ""
    print("== rel-l2 error (post-run reduction, not a state): %d cells not bit-equal, max relative difference %.3g "
          "(tolerance %g)" % (ULP_SEEN["n_cells_not_exact"], ULP_SEEN["max_rel_diff"], REL_TOL))
    print("== GATE %s" % ("PASS: arm A reproduces %sthe reference arm-A run bit for bit in states and scheme cost" % what
                          if not bad else "FAIL"))
    return 0 if not bad else (2 if missing else 1)


if __name__ == "__main__":
    sys.exit(main())
