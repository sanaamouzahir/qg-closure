"""E1: merge every results_*.json of a run directory into results.csv / results.json /
checks.json / env.json.

Layout (restructure 2026-09-25): --dir is a run directory ../results/<run>/; inputs are
<run>/tables/results_*.json (fallback: <run>/results_*.json for an old flat dir); outputs go to
<run>/tables/ unless --out is given.  To VERIFY an existing run without touching its tables,
write to a scratch dir and diff:  python merge_E1.py --dir ../results/<run> --out /tmp/x
and compare /tmp/x/* with ../results/<run>/tables/* (the default overwrites them).

Pure json + numpy on purpose: this runs on the ORCD LOGIN NODE, where importing jax is
forbidden (E1_SPEC.md section 8).  Nothing here touches a device.

results.csv columns are exactly those of E1_SPEC.md section 6:
  numerics, term_set, grid, precision, quantity, mean_ms, std_ms, min_ms, compile_s,
  peak_mem_GB, xla_mem_GB, ratio_to_f, status
ratio_to_f uses the mean_ms of the f row of the SAME (numerics, term_set, grid).
Rows are emitted in the canonical order below; a quantity a run never reached is still
emitted (spec section 8: no silently skipped entry).  Its status is the run's own status
string (e.g. "fatal:JaxRuntimeError", "OOM:state_build") propagated verbatim; "missing" is
used ONLY when the run reports status "complete" and the row is still absent.
An extra trailing column `directions` records which directions each row used.
"""
import argparse, csv, glob, json, os, sys

import numpy as np

ROW_ORDER = ["f", "d1", "d2", "d3", "d4", "N2", "N3", "N4", "ladder",
             "jet1", "jet2", "jet3", "jet4", "jet_ladder",
             "d1_rand", "d2_rand", "d3_rand", "d4_rand"]
COLUMNS = ["numerics", "term_set", "grid", "precision", "quantity", "mean_ms", "std_ms",
           "min_ms", "compile_s", "peak_mem_GB", "xla_mem_GB", "ratio_to_f", "status", "directions"]


def fmt(x, nd=6):
    if x is None:
        return ""
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    x = float(x)
    if not np.isfinite(x):          # L016: never format a NaN as if it were a number
        return "nan"
    return "%.*g" % (nd, x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "..", "results", "production_new"),
                    help="run directory ../results/<run> (reads <run>/tables/results_*.json)")
    ap.add_argument("--out", default=None,
                    help="output dir; defaults to <run>/tables (OVERWRITES results.csv/json, checks.json, env.json there)")
    a = ap.parse_args()
    rd = os.path.abspath(a.dir)
    d = os.path.join(rd, "tables")
    files = sorted(glob.glob(os.path.join(d, "results_*.json")))
    if not files:                                     # old flat layout (results_*.json directly in the dir)
        d = rd
        files = sorted(glob.glob(os.path.join(d, "results_*.json")))
    if not files:
        print("no results_*.json in %s/tables or %s" % (rd, rd))
        return 1
    out = os.path.abspath(a.out) if a.out else d
    os.makedirs(out, exist_ok=True)
    print("merging %d file(s) from %s" % (len(files), d))

    everything, checks, envs, csv_rows = {}, {}, {}, []
    for fp in files:
        with open(fp) as fh:
            R = json.load(fh)
        key = "%s_%s_%d" % (R["numerics"], R["term_set"], R["grid"])
        everything[key] = R
        checks[key] = R.get("checks", {})
        envs[key] = R.get("env", {})
        rows = {r["quantity"]: r for r in R.get("rows", [])}
        fmean = rows.get("f", {}).get("mean_ms")
        for q in ROW_ORDER:
            r = rows.get(q)
            if r is None:
                run_st = R.get("status")
                st = "missing" if run_st in (None, "complete") else run_st
                csv_rows.append({"numerics": R["numerics"], "term_set": R["term_set"],
                                 "grid": R["grid"], "precision": R.get("precision", ""),
                                 "quantity": q, "mean_ms": "", "std_ms": "", "min_ms": "",
                                 "compile_s": "", "peak_mem_GB": "", "xla_mem_GB": "",
                                 "ratio_to_f": "", "status": st, "directions": ""})
                continue
            ratio = None
            if fmean not in (None, 0) and r.get("mean_ms") is not None:
                ratio = r["mean_ms"] / fmean
            csv_rows.append({
                "numerics": R["numerics"], "term_set": R["term_set"], "grid": R["grid"],
                "precision": R.get("precision", ""), "quantity": q,
                "mean_ms": fmt(r.get("mean_ms")), "std_ms": fmt(r.get("std_ms")),
                "min_ms": fmt(r.get("min_ms")), "compile_s": fmt(r.get("compile_s")),
                "peak_mem_GB": fmt(r.get("peak_mem_GB")), "xla_mem_GB": fmt(r.get("xla_mem_GB")),
                "ratio_to_f": fmt(ratio, 4), "status": r.get("status", ""),
                "directions": r.get("directions", "")})
        # spec section 7: state 2*t_f and 6*t_f per configuration
        if fmean is not None:
            everything[key]["t_f_ms"] = fmean
            everything[key]["two_t_f_ms"] = 2 * fmean
            everything[key]["six_t_f_ms"] = 6 * fmean
        everything[key]["run_status"] = R.get("status")

    with open(os.path.join(out, "results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for r in csv_rows:
            w.writerow(r)
    for name, obj in (("results.json", everything), ("checks.json", checks),
                      ("env.json", envs)):
        with open(os.path.join(out, name), "w") as fh:
            json.dump(obj, fh, indent=1, default=str)

    bad = [(r["numerics"], r["term_set"], r["grid"], r["quantity"], r["status"])
           for r in csv_rows if r["status"] != "ok"]
    print("wrote results.csv (%d rows), results.json, checks.json, env.json in %s"
          % (len(csv_rows), out))
    print("configurations: %s" % ", ".join(sorted(everything)))
    print("run_status: %s" % {k: v.get("run_status") for k, v in everything.items()})
    if bad:
        print("non-ok rows (%d):" % len(bad))
        for b in bad:
            print("   %s %s %s %-11s %s" % b)
    else:
        print("all rows ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
