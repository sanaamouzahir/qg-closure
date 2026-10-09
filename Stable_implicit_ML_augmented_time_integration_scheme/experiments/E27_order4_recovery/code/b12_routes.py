"""E27 B1 / B2: achieved sup error of weight sets against degree / pole layout (laptop; b_design.py machinery).
    python b12_routes.py route1        gamma scan, E = (1 - gamma x)^5, numerator degrees (4,2,2,3) and (4,3,3,3)
    python b12_routes.py route2 [n]    distinct poles: layouts 'cc r' and 'c rrr', n Nelder-Mead starts each
Output: ../results/B/route1.json, route2.json (best sets with coefficients, sup errors per weight, the x -> 0 values).
Objective S = max(sup|P/E - e^x|, max_k sup |W_k - W_k^exact| / (|W_k^exact| + 1e-3)) on x in [-2000, 0]."""
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import b_design as B  # noqa: E402

OUT = B.OUT


def route1():
    xs = B.grid()
    rows = []
    for degs in ((4, 2, 2, 3), (4, 3, 3, 3), (4, 4, 4, 3)):
        best = None
        for g in np.linspace(0.15, 0.6, 46):
            e = np.array([math.comb(5, k) * (-g) ** k for k in range(6)])
            S, info = B.objective(e, xs, degs)
            if info is None:
                continue
            if best is None or S < best[0]:
                best = (S, g, info)
        S, g, info = best
        # refine
        for g2 in np.linspace(g - 0.01, g + 0.01, 21):
            e = np.array([math.comb(5, k) * (-g2) ** k for k in range(6)])
            S2, info2 = B.objective(e, xs, degs)
            if info2 is not None and S2 < S:
                S, g, info = S2, g2, info2
        e = np.array([math.comb(5, k) * (-g) ** k for k in range(6)])
        ev = B.evaluate(e, info["nums"], B.grid(n1=8000, n2=12000))
        rows.append({"degs": degs, "gamma": g, "S_grid": S, "check_grid": ev,
                     "nums": {k: list(v) for k, v in info["nums"].items()}, "E": list(e), "P": list(B.T4_Eexp(e))})
        print("route1 degs", degs, "gamma %.4f S %.4e" % (g, S), "check", {k: "%.3e" % v for k, v in ev.items()})
    json.dump(rows, open(os.path.join(OUT, "route1.json"), "w"), indent=1)


def route2(nstart=12):
    xs = B.grid(n1=600, n2=900)          # coarse grid for the search, dense check afterwards
    rng = np.random.default_rng(1)
    res = []
    for layout in ("cc r", "c rrr"):
        best = None
        for s in range(nstart):
            x0 = np.array([rng.uniform(-0.5, 2.5), rng.uniform(0.5, 6), rng.uniform(-0.5, 2.5), rng.uniform(0.5, 6),
                           rng.uniform(-0.5, 2.5)]) if layout == "cc r" else \
                np.array([rng.uniform(-0.5, 2.5), rng.uniform(0.5, 6), rng.uniform(-0.5, 2.5), rng.uniform(-0.5, 2.5),
                          rng.uniform(-0.5, 2.5)])

            def J(p):
                e, _ = B.E_from_poles(p, layout)
                S, _ = B.objective(e, xs)
                return S
            t0 = time.time()
            r = minimize(J, x0, method="Nelder-Mead", options={"maxiter": 400, "xatol": 1e-4, "fatol": 1e-7})
            print("route2 %s start %d S %.4e (%.0fs)" % (layout, s, r.fun, time.time() - t0), flush=True)
            if best is None or r.fun < best[0]:
                best = (r.fun, r.x)
        e, poles = B.E_from_poles(best[1], layout)
        xsd = B.grid()
        S, info = B.objective(e, xsd)
        ev = B.evaluate(e, info["nums"], B.grid(n1=8000, n2=12000))
        res.append({"layout": layout, "params": list(best[1]), "poles": [[p.real, p.imag] if isinstance(p, complex) else [p, 0.0]
                                                                      for p in poles],
                    "S_search": best[0], "S_grid": S, "check_grid": ev, "E": list(e), "P": list(B.T4_Eexp(e)),
                    "nums": {k: list(v) for k, v in info["nums"].items()}})
        print("route2 best", layout, "S %.4e" % S, {k: "%.3e" % v for k, v in ev.items()}, flush=True)
        json.dump(res, open(os.path.join(OUT, "route2.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "route1":
        route1()
    else:
        route2(int(sys.argv[2]) if len(sys.argv) > 2 else 12)
