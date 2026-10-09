"""PART_C C2 polish: Nelder-Mead on max rho over a DENSER |z_N| <= R box (no accuracy tie-breaker), hard barrier,
starting from a weight JSON in results/C, staying in the steady-state-preserving family (q == 0) when 'ssp' is given.
Usage: python c2_polish.py <weights json name> <R> <deg> [ssp] [maxfev]
Writes results/C/<name>_polished_R<R>.json (coefficients + the same final report as c2_search)."""
import json, os, sys
import numpy as np
from scipy.optimize import minimize
name, R, deg = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
ssp = "ssp" in sys.argv[4:]
maxfev = int(next((a for a in sys.argv[4:] if a.isdigit()), 3000))
sys.argv = ["c2_search.py", str(R), str(deg), "0"] + (["ssp"] if ssp else [])
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "c2_search.py")).read()
head = src.split("nfree = fam.basis")[0]
tail = src.split("# ------------------------------------------------------------------ final dense checks")[1].split("final = {")[0]
exec(head)
exec(tail)
w = json.load(open(os.path.join(Cc.RES, name)))
cp, Nb = fam.basis(g0)
t0 = Nb.T @ (pad(w) - cp)
DENSE = box(13, 300, 20, 25, R)


def objd(p):
    c = cp + Nb @ p
    v = viol(c, g0)
    if v > 0:
        return 1e3 + v
    r, _ = L.rho(c, g0, deg, DENSE[0], DENSE[1])
    return float(np.log(np.max(r)))


f0 = objd(t0)
res = minimize(objd, t0, method="Nelder-Mead", options={"maxfev": maxfev, "xatol": 1e-13, "fatol": 1e-15, "adaptive": True})
c = cp + Nb @ res.x
out = {"doc": __doc__, "start": name, "R": R, "deg": deg, "ssp": ssp, "obj_start_dense": f0, "obj_end_dense": float(res.fun),
       "coeffs": {k: v.tolist() for k, v in fam.split(c).items()}, "gamma": g0, "violation": viol(c, g0),
       "report": report(c, g0, deg)}
Cc.dump(name.replace(".json", "") + "_polished_R%g.json" % R, out)
print(json.dumps({k: out["report"][k] for k in ("max_rho |zN|<=2", "max_rho |zN|<=2.5", "max_rho |zN|<=3", "min_Re_mu |zN|<=2")}), f0, res.fun)
