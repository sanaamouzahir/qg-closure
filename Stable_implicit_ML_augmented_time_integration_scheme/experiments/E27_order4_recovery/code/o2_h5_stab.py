"""E27 lane O2: scalar stability preview, production cubic (exact phi-weights) vs quartic-with-Ndot_n (exact phi-weights).
Model u' = (lamL + lamN) u, L = lamL (implicit, exact in the weights), N = lamN u, Ndot = lamN (lamL + lamN) u; zL = dt lamL,
zN = dt lamN.  Recurrence (converged step):
  cubic  : [1 - W1 zN - Wd zN (zL+zN)] u1 = [e^zL + Wn zN] u0 + Wm zN u_{-1}
  quartic: [1 - W1 zN - Wd zN (zL+zN)] u1 = [e^zL + Wn zN + Wdn zN (zL+zN)] u0 + Wm zN u_{-1}
rho = max |root|.  Grid: zL in -logspace(-2, log10 2000) and 0; zN = i y (y in [0, 3]) and zN = -x (x in [0, 3]).
Reports the largest |zN| along each axis with rho <= 1 + 1e-12 for every zL (a stability-region preview only; the real
scheme uses rational weights, a chord solve and the E1 stop).  Writes ../results/O2_1d/h5_stab.json."""
import json
import math
import os

import numpy as np

import e27_step1d as S27
import o2_h5 as H5


def weights(z, quartic):
    ph = S27.phi_mats(np.array([[z]]), 5)
    B = H5.QB if quartic else {k: np.append(v, 0.0) for k, v in S27.HB.items()}
    W = {k: sum(c[j] * math.factorial(j) * ph[j + 1][0, 0] for j in range(5)) for k, c in B.items()}
    return ph[0][0, 0], W


def rho(zL, zN, quartic, cache):
    key = (zL, quartic)
    if key not in cache:
        cache[key] = weights(zL, quartic)
    e, W = cache[key]
    D = 1 - W["Wnp1"] * zN - W["Wd"] * zN * (zL + zN)
    a = (e + W["Wn"] * zN + (W["Wdn"] * zN * (zL + zN) if quartic else 0.0)) / D
    b = W["Wnm1"] * zN / D
    disc = np.sqrt(a * a + 4 * b + 0j)
    return max(abs(0.5 * (a + disc)), abs(0.5 * (a - disc)))


def main():
    zLs = [0.0] + list(-np.logspace(-2, math.log10(2000.0), 60))
    out = {}
    for quartic in (False, True):
        cache = {}
        res = {}
        for axis in ("imag", "negreal"):
            ys = np.linspace(0, 3, 301)
            ok_max = 0.0
            worst = []
            for y in ys:
                zN = 1j * y if axis == "imag" else -y
                r = max(rho(zL, zN, quartic, cache) for zL in zLs)
                worst.append(r)
                if r <= 1 + 1e-12:
                    ok_max = y
                else:
                    break
            res[axis] = {"max_abs_zN_stable_all_zL": float(ok_max)}
        # heat-only axis (zN = 0) and a coupled diagonal zN = 0.1 zL (stiff N)
        res["zN0_maxrho"] = float(max(rho(zL, 0.0, quartic, cache) for zL in zLs))
        out["quartic_Ndot_n" if quartic else "cubic_production"] = res
        print("quartic" if quartic else "cubic  ", res, flush=True)
    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(out, open(os.path.join(os.path.dirname(here), "results", "O2_1d", "h5_stab.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
