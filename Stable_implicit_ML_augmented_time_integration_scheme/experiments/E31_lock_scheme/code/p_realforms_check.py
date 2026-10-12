"""E31 lane P item 3, LAPTOP check: the real equivalent forms (p_realforms.py, the SAME source the GPU job runs, here with
the numpy backend) reproduce the complex COCG factor solve of pe_pfloor's complex poles.

Model energy row (3D periodic, N^3, dx = 1/N): K y = sum_d [kf+ (y+ - y) - kf- (y - y-)] / dx^2 (symmetric NSD,
frozen kappa faces kf = kappa0 * mean(T_i, T_j)^3 from a heater-like temperature T = 1 + A exp(-|r - r0|^2 / s^2)),
D = rho c_v (rho = 1 + 0.2 sin), diag(K) analytic.  'Exact L' for the Richardson correction: K with the faces perturbed
by a kappa'-like term (kf (1 + 0.15 cos)) -- a different symmetric operator, as the production exact L differs from the
frozen-kappa K.  dt is set so that x_max = dt |lambda_max(D^-1 K)| takes the listed values (heater 450x ~ 1e3..1e4).
Checks per complex pole p of pe_pfloor and per x_max:
  (1) tight tau = 1e-12: rel. difference of the MINRES / GMRES solutions to the COCG solution (expect <= 1e-9);
  (2) production tau = 1e-3: iterations, final TRUE relative residual (must be <= 1e-3), rel. difference to COCG and
      rel. error against the tight solution (all O(tau));
  (3) the whole 6c factor (solve + one exact-L Richardson correction, complex shift 1/p) per form: rel. difference of
      the factor output to the COCG one.
Usage: python p_realforms_check.py [N]   -> ../results/P/cost/laptop_check.json
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p_realforms as RF  # noqa: E402

E31 = os.path.dirname(HERE)
EXP = os.path.dirname(E31)
OUT = os.path.join(E31, "results", "P", "cost")
os.makedirs(OUT, exist_ok=True)


def build(N, amp=20.0):
    x = (np.arange(N) + 0.5) / N
    X, Y, Zc = np.meshgrid(x, x, x, indexing="ij")
    r2 = (X - 0.5) ** 2 + (Y - 0.5) ** 2 + (Zc - 0.5) ** 2
    T = 1.0 + amp * np.exp(-r2 / 0.02)
    rho = 1.0 + 0.2 * np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    D = rho * 1.5
    k = T ** 3
    dx = 1.0 / N
    faces = [0.5 * (k + np.roll(k, -1, axis=a)) for a in range(3)]   # face i+1/2 along axis a
    pert = [f * (1.0 + 0.15 * np.cos(2 * np.pi * (X + Y + Zc))) for f in faces]

    def mk(fc):
        def K(y):
            out = np.zeros_like(y)
            for a in range(3):
                fp = fc[a] * (np.roll(y, -1, axis=a) - y)
                out += fp - np.roll(fp, 1, axis=a)
            return out / dx ** 2
        return K
    dK = -sum(fc + np.roll(fc, 1, axis=a) for a, fc in enumerate(faces)) / dx ** 2
    return D, mk(faces), mk(pert), dK


def lam_max(K, D, n, it=200):
    v = np.random.default_rng(0).standard_normal(n)
    for _ in range(it):
        w = K(v / np.sqrt(D)) / np.sqrt(D)
        lam = np.linalg.norm(w) / np.linalg.norm(v)
        v = w / np.linalg.norm(w)
    return lam


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    be = RF.NumpyBackend
    D, K, Lx, dK = build(N)
    lm = lam_max(K, D, (N, N, N))
    poles = json.load(open(os.path.join(EXP, "E27_order4_recovery", "results", "O1", "sets", "pe_pfloor.json")))["poles"]
    ups = [complex(a, b) for a, b in poles if b > 0]
    rng = np.random.default_rng(1)
    rhs_real = rng.standard_normal((N, N, N)) * D           # a real energy-row right side (factor input is real)
    out = {"N": N, "lambda_max_DinvK": lm, "poles_upper": [[p.real, p.imag] for p in ups], "cells": []}
    for xmax in (50.0, 1000.0, 1e4):
        dt = xmax / lm
        for p in ups:
            c1 = -1.0 / p
            rec = {"x_max": xmax, "pole": [p.real, p.imag], "dt": dt}
            tight = RF.make_factor_solvers(be, K, D, dK, dt, c1, 1e-12, 20000)
            prod = RF.make_factor_solvers(be, K, D, dK, dt, c1, 1e-3, 3000)
            b = rhs_real.astype(complex)
            yt = {}
            for f in ("cocg", "minres", "gmres"):
                t0 = time.perf_counter()
                y, k, rr = tight[f](b)
                yt[f] = y
                rec["tight_" + f] = {"its": int(k), "relres_reported": float(rr),
                                     "relres_true": rel(tight["S"](y), b), "sec": time.perf_counter() - t0}
            rec["tight_minres_vs_cocg"] = rel(yt["minres"], yt["cocg"])
            rec["tight_gmres_vs_cocg"] = rel(yt["gmres"], yt["cocg"])
            yp = {}
            for f in ("cocg", "minres", "gmres"):
                y, k, rr = prod[f](b)
                yp[f] = y
                rec["prod_" + f] = {"its": int(k), "relres_reported": float(rr), "relres_true": rel(prod["S"](y), b),
                                    "relerr_vs_tight": rel(y, yt["cocg"]), "reldiff_vs_cocg": rel(y, yp["cocg"])}
            # whole 6c factor: w0 = S^-1 r; w = w0 + S^-1 (r - (D w0 - (1/p) dt D... )) -- energy-row analogue of
            # o1_gpu._fac: F w = w - s dt L_exact w with s = 1/p, in the 'D y' variables of _solve (z = D y)
            s = 1.0 / p
            fac = {}
            for f in ("cocg", "minres", "gmres"):
                y0, _, _ = prod[f](b)
                w0 = D * y0
                Fw0 = w0 - s * dt * (Lx(np.real(w0 / D)) + 1j * Lx(np.imag(w0 / D)))
                y1, _, _ = prod[f](b - Fw0)                     # rhs = r - F w0 (b = r)
                fac[f] = w0 + D * y1
            rec["factor6c_minres_vs_cocg"] = rel(fac["minres"], fac["cocg"])
            rec["factor6c_gmres_vs_cocg"] = rel(fac["gmres"], fac["cocg"])
            out["cells"].append(rec)
            print("x_max %.0e pole %.4f%+.4fi | tight its c/m/g %d/%d/%d diff m %.1e g %.1e | prod its %d/%d/%d "
                  "relres %.1e/%.1e/%.1e diff-vs-cocg m %.1e g %.1e | 6c factor diff m %.1e g %.1e" % (
                      xmax, p.real, p.imag, rec["tight_cocg"]["its"], rec["tight_minres"]["its"],
                      rec["tight_gmres"]["its"], rec["tight_minres_vs_cocg"], rec["tight_gmres_vs_cocg"],
                      rec["prod_cocg"]["its"], rec["prod_minres"]["its"], rec["prod_gmres"]["its"],
                      rec["prod_cocg"]["relres_true"], rec["prod_minres"]["relres_true"],
                      rec["prod_gmres"]["relres_true"], rec["prod_minres"]["reldiff_vs_cocg"],
                      rec["prod_gmres"]["reldiff_vs_cocg"], rec["factor6c_minres_vs_cocg"],
                      rec["factor6c_gmres_vs_cocg"]), flush=True)
    ok = all(c["tight_minres_vs_cocg"] <= 1e-9 and c["tight_gmres_vs_cocg"] <= 1e-9
             and max(c["prod_" + f]["relres_true"] for f in ("cocg", "minres", "gmres")) <= 1e-3 * (1 + 1e-9)
             for c in out["cells"])
    out["PASS"] = bool(ok)
    print("PASS", ok)
    json.dump(out, open(os.path.join(OUT, "laptop_check.json"), "w", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
