"""E3 h^3/h^2 crossover per case and population:  python e3_crossover.py <ladder.csv> [...] > crossover.csv

For every (case, start_k, pop, field in rho/mom/E, output k) with >= 3 rungs of positive Richardson-corrected error
e_m^R: non-negative least squares of e(h) = A h^3 + B h^2 in RELATIVE residuals (rows scaled by 1/e), giving
h* = B/A (h* = 0: pure h^3 over the tested range; h* = inf: pure h^2).  Reported per (case, start_k, pop): median and
10/90 percentiles of h* over (t, field), the tested h range, and the fraction of cells with h* inside the tested range
(the order visibly changes between rungs).  numpy only.
"""
import csv
import math
import sys
from collections import defaultdict

import numpy as np


def nnls2(M, y):
    """min ||M x - y|| with x >= 0 for two unknowns (enumerate the active sets)."""
    best = None
    for act in ((0, 1), (0,), (1,)):
        Ma = M[:, act]
        xa, *_ = np.linalg.lstsq(Ma, y, rcond=None)
        if np.all(xa >= 0):
            x = np.zeros(2)
            x[list(act)] = xa
            r = float(np.linalg.norm(M @ x - y))
            if best is None or r < best[0]:
                best = (r, x)
    return best[1] if best else np.zeros(2)


def main():
    rows = []
    for p in sys.argv[1:]:
        rows += list(csv.DictReader(open(p)))
    cells = defaultdict(list)
    for r in rows:
        if r["field"] not in ("rho", "mom", "E"):
            continue
        try:
            e, h = float(r["err_rich"]), float(r["h"])
        except ValueError:
            continue
        if math.isfinite(e) and e > 0:
            cells[(r["case"], r["start_k"], r["pop"], r["field"], r["k"])].append((h, e))
    agg = defaultdict(lambda: {"hs": [], "hmin": np.inf, "hmax": 0.0, "inside": 0, "n": 0})
    for (case, K, pop, fld, k), he in cells.items():
        he = sorted(set(he))
        if len(he) < 3:
            continue
        h = np.array([x[0] for x in he])
        e = np.array([x[1] for x in he])
        M = np.stack([h ** 3 / e, h ** 2 / e], axis=1)
        A, B = nnls2(M, np.ones_like(e))
        hstar = (B / A) if A > 0 else (np.inf if B > 0 else np.nan)
        a = agg[(case, K, pop)]
        if np.isfinite(hstar) or hstar == np.inf:
            a["hs"].append(hstar)
        a["hmin"], a["hmax"] = min(a["hmin"], h.min()), max(a["hmax"], h.max())
        a["n"] += 1
        a["inside"] += int(h.min() <= hstar <= h.max())
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(("case", "start_k", "pop", "n_cells", "h_tested_min", "h_tested_max", "hstar_p10", "hstar_median",
                "hstar_p90", "frac_pure_h3", "frac_pure_h2", "frac_hstar_inside_tested"))
    for (case, K, pop), a in sorted(agg.items()):
        hs = np.array(a["hs"])
        if hs.size == 0:
            continue
        q = lambda f: float(np.quantile(hs, f, method="nearest"))
        w.writerow((case, K, pop, a["n"], "%.3g" % a["hmin"], "%.3g" % a["hmax"], "%.3g" % q(0.1), "%.3g" % q(0.5),
                    "%.3g" % q(0.9), "%.2f" % np.mean(hs == 0), "%.2f" % np.mean(np.isinf(hs)),
                    "%.2f" % (a["inside"] / max(a["n"], 1))))


if __name__ == "__main__":
    main()
