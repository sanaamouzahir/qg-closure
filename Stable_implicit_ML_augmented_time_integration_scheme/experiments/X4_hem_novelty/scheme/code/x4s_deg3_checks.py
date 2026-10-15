"""Unit checks of the degree-3 denominator set pe_deg3 and its HEM-S numerators (numpy, jax-free):
  D1  strict accuracy on cubics for x in {0, -0.5, -1, -10, -100, -1000, -1e4} and order 4 at x = 0, THROUGH THE
      PRODUCTION FORMULAS (e8_formulas F8 / Lhs8, W swapped as o1_gpu.install_set swaps it), two-step set and HEM-S;
  D2  the runner's own set checks (o1_gpu.taylor_checks) and the heat-block pole structure make_mheat_r2 asserts;
  D3  |P/E| <= 1 on the negative real axis and on the imaginary axis (dense scans), poles in Re > 0;
  D4  partial-fraction reconstruction: MHeatR2's factor algebra (real factor, then each complex pair by ONE complex
      factor and z <- 2 Re(A y), A = 1/(1 - p/conj(p))) applied to v = 1 equals 1/E(x), x on both axes;
  D5  sup |P/E - e^x| on [-2000, 0] (claimed 1.2e-2) and, for reference, the locked set's (1.47e-4).
    python x4s_deg3_checks.py -> ../checks/deg3_checks.json
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import x4s_switch as X  # noqa: E402

SETD = os.path.join(HERE, "..", "sets")
SETS = os.path.join(X.EXP, "E27_order4_recovery", "results", "O1", "sets")
FM = X._formulas()
W = FM.W


def pv(c, x):
    r = 0.0 * x
    for a in reversed(c):
        r = r * x + a
    return r


def strict_two_step(d):
    keys = ("ECO", "PCO", "WNP1", "WN", "WNM1", "WD")
    old = {k: getattr(W, k) for k in keys}
    w3, w4 = 0.0, 0.0
    try:
        W.ECO, W.PCO = tuple(d["E"]), tuple(d["P"])
        W.WNP1, W.WN, W.WNM1, W.WD = tuple(d["Wnp1"]), tuple(d["Wn"]), tuple(d["Wnm1"]), tuple(d["Wd"])
        for x in (0.0, -0.5, -1.0, -10.0, -100.0, -1000.0, -1e4):
            for J in range(5):
                if J == 4 and x != 0.0:
                    continue
                h, t0 = 0.37, 0.6
                lam = x / h
                L = (lambda v, lam=lam: lam * v)
                u = lambda t, J=J: t ** J
                du = lambda t, J=J: J * t ** (J - 1) if J else 0.0
                d2u = lambda t, J=J: J * (J - 1) * t ** (J - 2) if J > 1 else 0.0
                N = lambda t, lam=lam: du(t) - lam * u(t)
                dN = lambda t, lam=lam: d2u(t) - lam * du(t)
                F_ = FM.F8(L, h, u(t0), N(t0), N(t0 - h))
                u1 = u(t0 + h)
                lhs = FM.Lhs8(L, h, u1, N(t0 + h), dN(t0 + h))
                dG = FM.Lhs8(L, h, u1 + 1.0, N(t0 + h) - lam, dN(t0 + h) - lam * lam) - lhs
                err = abs(lhs - F_) / abs(dG) / max(1.0, abs(u1))
                if J <= 3:
                    w3 = max(w3, err)
                else:
                    w4 = max(w4, err)
    finally:
        for k, v in old.items():
            setattr(W, k, v)
    return {"cubic_exact_all_x": w3, "quartic_exact_x0": w4, "ok": bool(w3 <= 1e-12 and w4 <= 1e-12)}


def main():
    out = {}
    d = json.load(open(os.path.join(SETD, "pe_deg3.json")))
    hs = json.load(open(os.path.join(SETD, "hems_pe_deg3.json")))
    out["D1_two_step"] = strict_two_step(d)
    c = {"E": hs["E"], "P": hs["P"], "W1": hs["W1"], "W0": hs["W0"], "Wd": hs["Wd1"], "Wd0": hs["Wd0"]}
    out["D1_hems"] = X.hems_conditions(c)
    sys.path.insert(0, os.path.join(X.EXP, "E27_order4_recovery", "code"))
    import o1_gpu as O
    out["D2_taylor_checks"] = O.taylor_checks(d)
    poles = [complex(a, b) for a, b in d["poles"]]
    ups = [p for p in poles if p.imag > 0.0]
    reals = [p.real for p in poles if p.imag == 0.0]
    out["D2_pole_structure"] = {"n_real": len(reals), "n_pairs": len(ups),
                                "conjugates_exact": all(any(abs(q - p.conjugate()) < 1e-14 * abs(p) for q in poles)
                                                        for p in ups),
                                "factor_solves_per_M_application": len(reals) + len(ups),
                                "poles": d["poles"]}
    y = np.concatenate([np.linspace(0, 60, 600001), np.logspace(np.log10(60), 8, 20001)])
    xr = -y
    Rr = np.abs(pv(d["P"], xr) / pv(d["E"], xr))
    Ri = np.abs(pv(d["P"], 1j * y) / pv(d["E"], 1j * y))
    out["D3"] = {"max_abs_R_neg_axis": float(np.max(Rr)), "max_abs_R_imag_axis": float(np.max(Ri)),
                 "min_pole_re": float(min(p.real for p in poles)),
                 "ok": bool(np.max(Rr) <= 1 + 1e-12 and np.max(Ri) <= 1 + 1e-12 and min(p.real for p in poles) > 0)}
    xs = np.concatenate([-np.logspace(-3, 4, 200), 1j * np.logspace(-3, 4, 200)])
    z = np.ones_like(xs, dtype=complex)
    for r in reals:
        z = z / (1 - xs / r)
    for p in ups:
        A = 1.0 / (1.0 - p / np.conj(p))
        yv = z / (1 - xs / p)
        z = 2.0 * np.real(A * yv) if np.all(np.isreal(xs)) else (A * yv + np.conj(A) * z / (1 - xs / np.conj(p)))
    # the runner applies the pair to REAL vectors (heat block: x real per mode); on the imaginary axis the pair
    # identity A/(1-x/p) + conj(A)/(1-x/conj(p)) = 1/((1-x/p)(1-x/conj(p))) is checked in complex arithmetic
    zr = np.ones(200)
    for r in reals:
        zr = zr / (1 - xs[:200].real / r)
    for p in ups:
        A = 1.0 / (1.0 - p / np.conj(p))
        zr = 2.0 * np.real(A * (zr / (1 - xs[:200].real / p)))
    ref = 1.0 / pv(d["E"], xs)
    out["D4"] = {"neg_axis_real_algebra_max_rel": float(np.max(np.abs(zr - ref[:200].real) / np.abs(ref[:200]))),
                 "imag_axis_pair_identity_max_rel": float(np.max(np.abs(z[200:] - ref[200:]) / np.abs(ref[200:])))}
    out["D4"]["ok"] = bool(out["D4"]["neg_axis_real_algebra_max_rel"] <= 1e-12
                           and out["D4"]["imag_axis_pair_identity_max_rel"] <= 1e-12)
    xx = -np.linspace(0, 2000, 400001)
    lk = json.load(open(os.path.join(SETS, "pe_pfloor.json")))
    out["D5"] = {"sup_PE_minus_exp_deg3": float(np.max(np.abs(pv(d["P"], xx) / pv(d["E"], xx) - np.exp(xx)))),
                 "sup_PE_minus_exp_locked": float(np.max(np.abs(pv(lk["P"], xx) / pv(lk["E"], xx) - np.exp(xx))))}
    out["PASS"] = bool(out["D1_two_step"]["ok"] and out["D1_hems"]["ok"] and out["D2_taylor_checks"]["pass"]
                       and out["D2_pole_structure"]["conjugates_exact"] and out["D3"]["ok"] and out["D4"]["ok"])
    print(json.dumps(out, indent=1, default=str))
    json.dump(out, open(os.path.join(HERE, "..", "checks", "deg3_checks.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
