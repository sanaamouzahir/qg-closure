"""v2_monitor.py -- CPU, read only: per-epoch WEIGHTED loss terms of a v2_train round from its log.csv (per-update mean
unweighted terms over the workers) and weights.json, and the dominance alert (main D22: any single weighted term above
100x the sum of the others is reported; nothing is changed automatically).
    python -B v2_monitor.py --round-dir <RUN>/train_r<r> [--out epoch_terms.csv]
Prints one line per epoch and ALERT lines; exit 3 when an alert fired."""
import argparse
import csv
import json
import math
import os
import sys

TERMS = ("L_E", "L_band", "L_pass", "L_noharm", "L_reject", "L_rho")
RATIO = 100.0


def epoch_table(rows, weights):
    by = {}
    for r in rows:
        if str(r.get("skipped")) == "1":
            continue
        e = int(r["ep"])
        for t in TERMS:
            v = r.get(t)
            if v in (None, ""):
                continue
            by.setdefault(e, {}).setdefault(t, []).append(float(v) * float(weights.get(t, 0.0)))
    out = []
    for e in sorted(by):
        m = {t: (sum(v) / len(v)) for t, v in by[e].items() if v}
        tot = sum(m.values())
        alerts = [t for t, x in m.items() if (tot - x) > 0 and x > RATIO * (tot - x)]
        out.append(dict(epoch=e, **{"w_" + t: m.get(t) for t in TERMS}, weighted_total=tot, dominant=" ".join(alerts)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--round-dir", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    W = json.load(open(os.path.join(a.round_dir, "weights.json")))["weights"]
    rows = list(csv.DictReader(open(os.path.join(a.round_dir, "log.csv"), newline="")))
    tab = epoch_table(rows, W)
    if a.out:
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(tab[0]) if tab else ["epoch"])
            w.writeheader()
            w.writerows(tab)
    alert = False
    for r in tab:
        print("epoch %d: %s" % (r["epoch"], {k: ("%.3g" % v if isinstance(v, float) and math.isfinite(v) else v)
                                            for k, v in r.items() if k.startswith("w_") and v is not None}))
        if r["dominant"]:
            alert = True
            print("ALERT epoch %d: weighted %s > %gx the others' sum" % (r["epoch"], r["dominant"], RATIO))
    return 3 if alert else 0


if __name__ == "__main__":
    sys.exit(main())
