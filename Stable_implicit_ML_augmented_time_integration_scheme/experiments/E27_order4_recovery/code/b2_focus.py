"""E27 B2 focused search: Route 2 (2 complex pole pairs + 1 real pole), started from the P/E-floor poles
(results/B/route2_P_floor.json, layout 'cc r'), objective S = max(sup|P/E - e^x|, LP numerator sup error) on the
search grid, numerator degrees (4,2,2,3), (4,3,3,3), (4,4,4,3).  Nelder-Mead polish (600 its) per degree set, dense
check grid afterwards.  -> results/B/route2_focus.json"""
import json, os, sys, time
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b_design as B
fl = json.load(open(os.path.join(B.OUT, "route2_P_floor.json")))["cc r"]
xs = B.grid(n1=600, n2=900)
out = []
for degs in ((4, 2, 2, 3), (4, 3, 3, 3), (4, 4, 4, 3)):
    t0 = time.time()
    J = lambda p: B.objective(B.E_from_poles(p, "cc r")[0], xs, degs)[0]
    p0 = np.array(fl["params"])
    S0 = J(p0)
    r = minimize(J, p0, method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-5, "fatol": 1e-8})
    e, poles = B.E_from_poles(r.x, "cc r")
    S, info = B.objective(e, B.grid(), degs)
    ev = B.evaluate(e, info["nums"], B.grid(n1=8000, n2=12000))
    rec = {"degs": degs, "S_start": S0, "S_search": r.fun, "S_grid": S, "check": ev, "params": list(r.x),
           "poles": [[complex(p).real, complex(p).imag] for p in poles], "E": list(e), "P": list(B.T4_Eexp(e)),
           "nums": {k: list(v) for k, v in info["nums"].items()}}
    out.append(rec)
    print(degs, "S start %.3e -> %.3e (dense check %.3e)" % (S0, r.fun, ev["S"]), {k: "%.2e" % v for k, v in ev.items()},
          "%.0fs" % (time.time() - t0), flush=True)
    json.dump(out, open(os.path.join(B.OUT, "route2_focus.json"), "w"), indent=1)
