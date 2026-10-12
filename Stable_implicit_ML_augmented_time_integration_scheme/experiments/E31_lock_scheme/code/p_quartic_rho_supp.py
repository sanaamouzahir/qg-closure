"""E31 lane P, item 2 supplement to f_stab_map.py (same rho, same blend, same box).

For theta in {0.5, 0.6, 0.7, 0.8} on both denominators:
  (i)  max rho on the box restricted to |zN| >= 0.1 (the full-box maximum of a stable blend sits at the trivial corner
       zL = 0, |zN| = 0.01, where rho = 1 - c6 y^6 -> 1; this shows the largest non-trivial value and where it is);
  (ii) rho at zL = 0, zN = 1000 i (the large-|zN| imaginary-axis limit that fails first at theta = 0.8, 1.0);
  (iii) theta* = the largest theta whose box maximum is <= 1 + 1e-12, by bisection on [0.7, 0.8] to 1e-4 on the
       grid NL 201, NR 601, DTH 0.5 deg (grid value; the sign change of c6 = lim (rho - 1)/y^6 on the imaginary axis is
       bisected too, as an independent locator).
Usage: python p_quartic_rho_supp.py  ->  ../results/F/rho_supp.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f_quartic_design as FD  # noqa: E402
import f_stab_map as SM  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "results", "F")


def boxmax(C, NL=201, NR=601, DTH=0.5, rmin=0.01):
    zLs = np.concatenate([[0.0], -np.logspace(-3, np.log10(2000.0), NL)])
    th = np.deg2rad(np.arange(90.0, 180.0 + 1e-9, DTH))
    r = np.logspace(np.log10(rmin), 3, NR)
    zN = r[:, None] * np.exp(1j * th[None, :])
    best = (0.0, None)
    for zL in zLs:
        rh = SM.rho(C, zL, zN)
        j = np.unravel_index(int(np.argmax(rh)), rh.shape)
        if rh[j] > best[0]:
            best = (float(rh[j]), {"zL": float(zL), "absZN": float(r[j[0]]), "deg": float(np.rad2deg(th[j[1]]))})
    return best


def c6(C):
    ys = np.array([0.05, 0.1])
    return float(np.mean((SM.rho(C, 0.0, 1j * ys) - 1.0) / ys ** 6))


def main():
    out = {}
    for name in ("pe_pfloor", "pe_run"):
        SC = FD.load(name)
        SQ = json.load(open(os.path.join(OUT, "sets", "quartic_%s.json" % name)))
        Cth = lambda th: SM.coeffs(FD.blend(SQ, SC, th))
        rec = {}
        for th in (0.5, 0.6, 0.7, 0.8):
            C = Cth(th)
            m, at = boxmax(C, rmin=0.1)
            rec["theta=%.1f" % th] = {"max_rho_absZN_ge_0.1": m, "at": at,
                                      "rho_zL0_zN_1000i": float(SM.rho(C, 0.0, np.array([1000j]))[0]), "c6": c6(C)}
            print(name, th, rec["theta=%.1f" % th], flush=True)
        lo, hi = 0.7, 0.8
        while hi - lo > 1e-4:
            mid = 0.5 * (lo + hi)
            if boxmax(Cth(mid))[0] <= 1 + SM.TOL:
                lo = mid
            else:
                hi = mid
        a, b = 0.7, 0.8
        while b - a > 1e-6:
            mid = 0.5 * (a + b)
            if c6(Cth(mid)) < 0:
                a = mid
            else:
                b = mid
        rec["theta_star_box_grid"] = [lo, hi]
        rec["theta_c6_zero"] = [a, b]
        print(name, "theta* box", lo, hi, "c6 = 0 at", a, b, flush=True)
        out[name] = rec
    json.dump(out, open(os.path.join(OUT, "rho_supp.json"), "w", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
