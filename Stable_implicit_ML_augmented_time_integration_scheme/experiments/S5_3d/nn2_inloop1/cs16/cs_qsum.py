"""cs_qsum.py -- the q-probe summary of the conduction sweep (no jax): per case and candidate N, the plain fixed-point
rate q_phi of HERM's passes (nof passes.csv of a short --max-steps run), split by level: depth 0 = the full-step
attempts, depth d >= 1 = the fallback pieces at h = dt / 2^d.  Per (case, N, depth): passes, median / max / min q_phi
(finite values only), attempts, pieces, and the fraction of passes with q_phi > 1.  Start-ramp passes (t0 = case start,
step 0) excluded when the column 'step' says so (record: 'with_start' kept beside).
    python -B cs_qsum.py --root QPROBE_OUT --out CSV [--md MD]"""
import argparse
import csv
import glob
import json
import math
import os
import statistics


def fin(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def summarise(passes_csv):
    rows = list(csv.DictReader(open(passes_csv, newline="", encoding="utf-8")))
    out = {}
    for r in rows:
        try:
            step = int(float(r.get("step") or 0))
        except ValueError:
            step = 0
        dep = int(float(r.get("depth") or 0))
        q = fin(r.get("q_phi"))
        for key in (("main", dep) if step >= 1 else None, ("with_start", dep)):
            if key is None:
                continue
            o = out.setdefault(key, dict(q=[], n=0, att=set(), pieces=set()))
            o["n"] += 1
            if q is not None:
                o["q"].append(q)
            o["att"].add((r.get("step"), r.get("attempt")))
            o["pieces"].add((r.get("step"), r.get("solve"), r.get("depth"), r.get("t0")))
    res = []
    for (which, dep), o in sorted(out.items()):
        qs = o["q"]
        res.append(dict(which=which, depth=dep, level="full" if dep == 0 else "piece h=dt/%d" % (2 ** dep),
                        passes=o["n"], n_q=len(qs), q_median=statistics.median(qs) if qs else None,
                        q_max=max(qs) if qs else None, q_min=min(qs) if qs else None,
                        frac_q_gt1=(sum(1 for x in qs if x > 1) / len(qs)) if qs else None,
                        n_units=len(o["pieces"]) if dep else len(o["att"])))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", default=None)
    a = ap.parse_args(argv)
    allr = []
    for p in sorted(glob.glob(os.path.join(a.root, "*", "N*", "plain_smoke", "passes.csv"))):
        d = os.path.dirname(p)
        case = os.path.basename(os.path.dirname(os.path.dirname(d)))
        N = int(os.path.basename(os.path.dirname(d))[1:])
        try:
            sm = json.load(open(os.path.join(d, "summary.json")))
        except (OSError, ValueError):
            sm = {}
        try:
            rw = json.load(open(os.path.join(d, "row.json")))
        except (OSError, ValueError):
            rw = {}
        try:
            import cs_case as CC
            k0 = (CC.CASES.get(case) or {}).get("kappa0")
        except Exception:                                   # noqa: BLE001
            k0 = None
        for r in summarise(p):
            r.update(case=case, kappa0=k0, N=N, dt=rw.get("dt"), dt_over_h=sm.get("dt_over_h"), steps=sm.get("n_steps"),
                     stopped=sm.get("stopped"), rc=sm.get("rc"))
            allr.append(r)
    cols = ("case", "kappa0", "N", "dt", "dt_over_h", "which", "depth", "level", "passes", "n_q", "q_median", "q_max", "q_min",
            "frac_q_gt1", "n_units", "steps", "stopped", "rc")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(allr)
    if a.md:
        with open(a.md, "w", encoding="utf-8") as fh:
            fh.write("Plain q_phi of HERM's passes (main steps, start excluded). dt is absolute; dt/h_RK3 is NOT comparable "
                     "with the endpoint cases (ljc's h rule gives 1.9x the parents' stored h).\n\n")
            fh.write("| case | kappa0 | N | dt | dt/h | level | passes | q median | q max | frac q>1 |\n"
                     "|---|---|---|---|---|---|---|---|---|---|\n")
            for r in sorted(allr, key=lambda r: (r["case"], r["N"], r["depth"])):
                if r["which"] != "main":
                    continue
                f = lambda v: "-" if v is None else ("%.3g" % v)          # noqa: E731
                fh.write("| %s | %s | %d | %s | %s | %s | %d | %s | %s | %s |\n" % (
                    r["case"], r["kappa0"], r["N"], f(r["dt"]), f(r["dt_over_h"]), r["level"], r["passes"],
                    f(r["q_median"]), f(r["q_max"]), f(r["frac_q_gt1"])))
    print("[cs_qsum] %d rows -> %s" % (len(allr), a.out), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
