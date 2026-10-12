"""E31 Part F (lane L4), laptop: option-B rho map of the theta-blend (production rational form), reproducible.

Scalar model u' = (lamL + lamN) u, L = lamL (in the weights), N = lamN u, Ndot = lamN (lamL + lamN) u,
zL = dt lamL = x, zN = dt lamN.  Converged step, numerators n_k(zL) (polynomials, Horner via np.polyval), common E:
   [E - n1 zN - nd zN (zL + zN)] u_{n+1} = [P + nn zN + ndn zN (zL + zN)] u_n + nm zN u_{n-1}
(ndn = theta * EW^Q_dn; for the cubic, ndn = 0 and this is exactly o1_stab.rho_set).  rho = max |root| of
D r^2 - A r - B = 0 (large root without cancellation, small root = -B / (D r1)).
Grid (spec F.2): zL in {0} U -logspace(-3, log10 2000, NL); zN = r e^{i th}, th = 90..180 deg (step DTH),
r in logspace(-2, 3, NR).  Then a local refinement (Nelder-Mead in (log10|zL|, th, log10 r), clipped to the box) from
the 5 worst grid points.  Requirement: max rho <= 1 + 1e-12.
Usage: python f_stab_map.py [NL NR DTH]   (defaults 401 1201 0.5).  Writes ../results/F/stab_map.json.
"""
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "results", "F")
sys.path.insert(0, HERE)
import f_quartic_design as FD   # noqa: E402

TOL = 1e-12
THETAS = (0.0, 0.5, 0.6, 0.7, 0.8, 1.0)          # 0.8 added by lane P (spec v2 sec. 8.2)


def coeffs(S):
    return {k: np.asarray(S.get(k, [0.0]), dtype=float)[::-1] for k in ("E", "P", "Wnp1", "Wd", "Wn", "Wdn", "Wnm1")}


def rho(C, zL, zN):
    pv = lambda k: np.polyval(C[k], zL)
    e, p, n1, nd, nn, ndn, nm = (pv(k) for k in ("E", "P", "Wnp1", "Wd", "Wn", "Wdn", "Wnm1"))
    zz = zN * (zL + zN)
    D = e - n1 * zN - nd * zz
    A = p + nn * zN + ndn * zz
    B = nm * zN
    sq = np.sqrt(A * A + 4 * D * B + 0j)
    s = np.where(np.real(np.conj(A) * sq) >= 0, 1.0, -1.0)
    r1 = (A + s * sq) / (2 * D)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(r1 != 0, -B / (D * r1), 0.0)
    return np.maximum(np.abs(r1), np.abs(r2))


def scan(C, NL, NR, DTH):
    zLs = np.concatenate([[0.0], -np.logspace(-3, np.log10(2000.0), NL)])
    th = np.deg2rad(np.arange(90.0, 180.0 + 1e-9, DTH))
    r = np.logspace(-2, 3, NR)
    zN = (r[:, None] * np.exp(1j * th[None, :]))
    top = []          # (rho, zL, r, th_deg)
    per_zL = np.zeros(len(zLs))
    for i, zL in enumerate(zLs):
        rh = rho(C, zL, zN)
        per_zL[i] = rh.max()
        j = np.unravel_index(int(np.argmax(rh)), rh.shape)
        top.append((float(rh[j]), float(zL), float(r[j[0]]), float(np.rad2deg(th[j[1]]))))
    top.sort(key=lambda t: -t[0])
    return top, zLs, per_zL


def refine(C, start):
    rh0, zL0, r0, th0 = start

    def unpack(v):
        lzl, thd, lr = v
        zL = 0.0 if zL0 == 0.0 else -10 ** np.clip(lzl, -3, np.log10(2000.0))
        return zL, 10 ** np.clip(lr, -2, 3), np.clip(thd, 90.0, 180.0)

    def obj(v):
        zL, rr, thd = unpack(v)
        return -float(rho(C, zL, rr * np.exp(1j * np.deg2rad(thd))))
    v0 = [np.log10(-zL0) if zL0 != 0 else 0.0, th0, np.log10(r0)]
    res = minimize(obj, v0, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-16, "maxiter": 4000})
    zL, rr, thd = unpack(res.x)
    return (-float(res.fun), float(zL), float(rr), float(thd))


def main():
    NL, NR, DTH = 401, 1201, 0.5
    if len(sys.argv) > 3:
        NL, NR, DTH = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    out = {"grid": {"NL": NL, "NR": NR, "DTH_deg": DTH, "zL": "{0} U -logspace(-3, log10 2000, NL)",
                    "zN": "r e^{i th}, r logspace(-2, 3, NR), th 90..180"}, "tol": TOL, "sets": {}}
    for name in ("pe_pfloor", "pe_run"):
        SC = FD.load(name)
        SQ = json.load(open(os.path.join(OUT, "sets", "quartic_%s.json" % name)))
        out["sets"][name] = {}
        for th in THETAS:
            t0 = time.time()
            C = coeffs(FD.blend(SQ, SC, th))
            top, zLs, per_zL = scan(C, NL, NR, DTH)
            best = top[0]
            for st in top[:5]:
                rf = refine(C, st)
                if rf[0] > best[0]:
                    best = rf
            # zL = 0 imaginary axis: small-y coefficient of rho - 1 ~ c y^6
            ys = np.array([0.05, 0.1, 0.2])
            rr = rho(C, 0.0, 1j * ys) - 1.0
            c6 = (rr / ys ** 6).tolist()
            # largest |zN| on each ray family with rho <= 1 + tol for every zL (stable radius)
            ok_zL = per_zL <= 1 + TOL
            rec = {"max_rho_grid": top[0][0], "at_grid": {"zL": top[0][1], "absZN": top[0][2], "deg": top[0][3]},
                   "max_rho_refined": best[0], "at_refined": {"zL": best[1], "absZN": best[2], "deg": best[3]},
                   "pass": bool(best[0] <= 1 + TOL), "rho_minus_1_over_y6_at_zL0_imag_y=0.05,0.1,0.2": c6,
                   "n_zL_failing": int(np.sum(~ok_zL)),
                   "zL_failing_range": ([float(zLs[~ok_zL].max()), float(zLs[~ok_zL].min())] if np.any(~ok_zL)
                                        else None), "sec": round(time.time() - t0, 1)}
            out["sets"][name]["theta=%.1f" % th] = rec
            print(name, "theta %.1f: max rho %.15f at zL %.4g |zN| %.4g %.2f deg  pass %s  c6 %s  (%d zL failing) %.0fs"
                  % (th, best[0], best[1], best[2], best[3], rec["pass"], ["%.3e" % c for c in c6],
                     rec["n_zL_failing"], rec["sec"]), flush=True)
    json.dump(out, open(os.path.join(OUT, "stab_map.json"), "w", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
