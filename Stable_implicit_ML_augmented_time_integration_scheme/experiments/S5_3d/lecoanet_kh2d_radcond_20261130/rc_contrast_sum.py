"""rc_contrast_sum.py -- item 6 summary (report only): the two laws' density contrast side by side at every recorded t,
plus max over the spin-up (t < 2) and over the window (2 <= t <= 3).  Pure python.
    python -B rc_contrast_sum.py --dir DIR"""
import argparse
import csv
import json
import os
import sys


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args(argv)
    rd = {}
    for law in ("radiative", "present"):
        p = os.path.join(a.dir, "contrast_%s.csv" % law)
        rd[law] = {round(float(r["t"]), 9): r for r in csv.DictReader(open(p))} if os.path.isfile(p) else {}
    ts = sorted(set(rd["radiative"]) | set(rd["present"]))
    rows = []
    for t in ts:
        r = dict(t=t)
        for law in rd:
            x = rd[law].get(t) or {}
            for k in ("contrast", "rho_ratio", "rho_min", "rho_max", "T_min", "T_max", "mach_max", "energy_rel"):
                r["%s_%s" % (k, law)] = x.get(k)
        rows.append(r)
    with open(os.path.join(a.dir, "contrast_side_by_side.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["t"])
        w.writeheader()
        w.writerows(rows)
    out = {}
    for law in rd:
        for name, lo, hi in (("spinup", 0.0, 2.0 - 1e-9), ("window", 2.0, 3.0 + 1e-9)):
            v = [float(x["contrast"]) for t, x in rd[law].items() if lo <= t <= hi and x.get("contrast")]
            out["%s_%s_max_contrast" % (law, name)] = max(v) if v else None
        for t in (2.0, 3.0):
            x = rd[law].get(t) or {}
            out["%s_contrast_t%g" % (law, t)] = x.get("contrast")
            out["%s_T_range_t%g" % (law, t)] = [x.get("T_min"), x.get("T_max")]
    with open(os.path.join(a.dir, "contrast_summary.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
