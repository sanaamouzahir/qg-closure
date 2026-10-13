"""E35 M8 (spec 1.5): a degree-4 denominator.  Laptop design only (no run): the rho map decides whether anything goes on.

Steps (each recorded in results/m8/m8_design.json):
 1. P-floor at degree 4: minimise sup|P/E - e^x| on the E27 grid of [-2000, 0] (o1_design.grid) with P = T4(E e^x) (the
    u_n order condition), over 4-pole layouts 'cc' (two complex pairs), 'crr' (one pair + two real), 'rrrr' (four real
    distinct) and 'r4' (one four-fold real pole, the running structure), Nelder-Mead from NSTART random starts each, then
    polish (the E27 B2 floor method, code/b2_pfloor.py, at degree 5 there: 1.47e-4 for 'cc r').
 2. For each layout's best E: the polynomial-exact numerators by E27 o1_design.poly_exact_set (E D_J == 0 as polynomials
    for J = 0..3 + the x -> 0 values 29/48, 5/12, -1/48, -1/8), numerator degrees (4, 4, 4, 4, 3) as production, else
    (4, 3, 3, 3, 2); the linear system's residual and rank (consistency at degree 4 is checked, not assumed); P(poly-exact) vs T4(E e^x); o1_gpu.taylor_checks (the
    production set checks: P - T4(E e^x), x0 values, joint moments, E from the poles); o1_design.sup_summary.
 3. rho map of E31 section 8.2 (E31 code/f_stab_map.py scan + refine, imported read-only; theta = 0: the cubic step,
    Wdn = 0): max rho over zL in {0} U -[1e-3, 2000], zN = r e^{i th}, th 90..180 deg, r in [1e-2, 1e3]; pass iff
    max rho <= 1 + 1e-12 (the E31 requirement).  pe_pfloor is mapped on the same grid as the control.
 4. Every set that passes is written to results/m8/sets/pe4_<layout>.json (O1 set format) for the 1D order check:
    python e35_m9_1d.py --setfile results/m8/sets/pe4_<layout>.json --arms os1e-7
Usage: python e35_m8_design.py [--nstart 60] [--grid NL NR DTH]   (defaults 60 starts; grid 201 601 1.0)
"""
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
E35 = os.path.dirname(HERE)
EXP = os.path.dirname(E35)
E27C = os.path.join(EXP, "E27_order4_recovery", "code")
E31C = os.path.join(EXP, "E31_lock_scheme", "code")
sys.path.insert(0, E27C)
sys.path.insert(0, E31C)
OUT = os.environ.get("E35_M8_OUT") or os.path.join(E35, "results", "m8")      # env: smoke tests only
LAYOUTS = ("cc", "crr", "rrrr", "r4")
DEGS = ((4, 4, 4, 4, 3), (4, 3, 3, 3, 2))       # production degrees first; then one lower (P stays T4)


def poles_of(params, layout):
    """Pole list (complex) from the unconstrained parameters: real parts / moduli through exp (positive real parts:
    poles in the right half plane, E(x) > 0 on x <= 0)."""
    if layout == "cc":
        a1, b1, a2, b2 = params
        p = [complex(math.exp(a1), b1), complex(math.exp(a2), b2)]
        return [p[0], p[0].conjugate(), p[1], p[1].conjugate()]
    if layout == "crr":
        a1, b1, r1, r2 = params
        p = complex(math.exp(a1), b1)
        return [p, p.conjugate(), complex(math.exp(r1), 0.0), complex(math.exp(r2), 0.0)]
    if layout == "rrrr":
        return [complex(math.exp(r), 0.0) for r in params]
    if layout == "r4":
        return [complex(math.exp(params[0]), 0.0)] * 4
    raise ValueError(layout)


def nparams(layout):
    return {"cc": 4, "crr": 4, "rrrr": 4, "r4": 1}[layout]


def E_of(poles):
    poly = np.array([1.0 + 0j])
    for q in poles:
        poly = np.convolve(poly, np.array([1.0, -1.0 / q]))
    return np.real(poly)


def main():
    a = sys.argv[1:]
    nstart = int(a[a.index("--nstart") + 1]) if "--nstart" in a else 60
    NL, NR, DTH = (int(a[a.index("--grid") + 1]), int(a[a.index("--grid") + 2]), float(a[a.index("--grid") + 3])) \
        if "--grid" in a else (201, 601, 1.0)
    import o1_design as D
    import f_stab_map as SM
    import f_quartic_design as FD
    os.makedirs(os.path.join(OUT, "sets"), exist_ok=True)
    xs = D.grid(n1=1500, n2=2500)
    ex = np.exp(xs)

    def pabs(e):
        Ex = np.polyval(e[::-1], xs)
        if np.min(Ex) <= 0:
            return 1e9
        Pc = D.T4_Eexp(e)
        return float(np.max(np.abs(np.polyval(Pc[::-1], xs) / Ex - ex)))

    rng = np.random.default_rng(35)
    out = {"doc": __doc__, "nstart": nstart, "grid": {"NL": NL, "NR": NR, "DTH": DTH}, "layouts": {}}
    t0 = time.time()
    # control: pe_pfloor on the same rho grid
    Sc = FD.load("pe_pfloor")
    Cc = SM.coeffs(Sc)
    top, _, _ = SM.scan(Cc, NL, NR, DTH)
    best = max([top[0]] + [SM.refine(Cc, s_) for s_ in top[:5]], key=lambda t: t[0])
    out["control_pe_pfloor"] = {"P_abs_floor_deg5": pabs(np.asarray(Sc["E"], dtype=float)), "max_rho": best[0],
                                "at": best[1:], "pass": bool(best[0] <= 1 + SM.TOL)}
    print("control pe_pfloor: sup|P/E - e^x| %.3e  max rho %.15f" % (out["control_pe_pfloor"]["P_abs_floor_deg5"],
                                                                     best[0]), flush=True)
    for layout in LAYOUTS:
        bestf = (1e9, None)
        for s_ in range(nstart if layout != "r4" else max(8, nstart // 8)):
            if layout == "cc":
                x0 = [rng.uniform(-1, 2), rng.uniform(0, 8), rng.uniform(-1, 2), rng.uniform(0, 8)]
            elif layout == "crr":
                x0 = [rng.uniform(-1, 2), rng.uniform(0, 8), rng.uniform(-1, 2), rng.uniform(-1, 2)]
            elif layout == "rrrr":
                x0 = list(rng.uniform(-1, 2, 4))
            else:
                x0 = [rng.uniform(-1, 2)]
            r = minimize(lambda p: pabs(E_of(poles_of(p, layout))), x0, method="Nelder-Mead",
                         options={"maxiter": 3000, "xatol": 1e-8, "fatol": 1e-12})
            if r.fun < bestf[0]:
                bestf = (float(r.fun), list(map(float, r.x)))
        r = minimize(lambda p: pabs(E_of(poles_of(p, layout))), bestf[1], method="Nelder-Mead",
                     options={"maxiter": 20000, "xatol": 1e-12, "fatol": 1e-15})
        params = list(map(float, r.x)) if r.fun <= bestf[0] else bestf[1]
        poles = poles_of(params, layout)
        e = E_of(poles)
        tries = []
        for degs in DEGS:                                  # numerator degrees (P, W_{n+1}, W_n, W_{n-1}, W_d)
            S_, resid_, rank_ = D.poly_exact_set(e, degs=degs)
            tries.append({"degs": list(degs), "residual": resid_, "rank": rank_})
            if resid_ <= 1e-10:
                break
        S, resid, rank = S_, resid_, rank_
        S["poles"] = [[p.real, p.imag] for p in poles]
        P_t4 = D.T4_Eexp(e)
        rec = {"P_abs_floor": pabs(e), "params": params, "poles": S["poles"], "E": list(map(float, e)),
               "poly_exact_residual": resid, "poly_exact_rank": rank, "poly_exact_tries": tries,
               "P_polyexact_minus_T4_max": float(np.max(np.abs(np.asarray(S["P"]) - P_t4[:len(S["P"])]))),
               "E_min_on_grid": float(np.min(np.polyval(e[::-1], xs)))}
        sys.path.insert(0, E27C)
        try:
            import o1_gpu as OG1
            rec["taylor_checks"] = OG1.taylor_checks(S)
        except Exception as exn:                      # noqa: BLE001
            rec["taylor_checks"] = {"error": repr(exn)}
        try:
            rec["sup_summary"] = D.sup_summary(S)
        except Exception as exn:                      # noqa: BLE001
            rec["sup_summary"] = {"error": repr(exn)}
        consistent = resid <= 1e-10
        rec["consistent_degree4"] = bool(consistent)
        if consistent:
            C_ = SM.coeffs(S)
            top, zLs, per_zL = SM.scan(C_, NL, NR, DTH)
            bst = max([top[0]] + [SM.refine(C_, s2) for s2 in top[:5]], key=lambda t: t[0])
            rec.update(max_rho_grid=top[0][0], max_rho_refined=bst[0], at_refined=bst[1:],
                       rho_pass=bool(bst[0] <= 1 + SM.TOL), n_zL_failing=int(np.sum(per_zL > 1 + SM.TOL)))
            if rec["rho_pass"]:
                S["design"] = ("E35 M8: polynomial-exact family, degree-4 denominator (layout %s), P-floor %.3e; rho "
                               "map max %.15f" % (layout, rec["P_abs_floor"], bst[0]))
                p = os.path.join(OUT, "sets", "pe4_%s.json" % layout)
                json.dump(S, open(p, "w", newline="\n"), indent=1)
                rec["set_file"] = p
        out["layouts"][layout] = rec
        print(layout, "floor %.3e  poly-exact resid %.1e rank %d  max rho %s  pass %s" % (
            rec["P_abs_floor"], resid, rank, rec.get("max_rho_refined"), rec.get("rho_pass")), flush=True)
        json.dump(out, open(os.path.join(OUT, "m8_design.json"), "w", newline="\n"), indent=1, default=str)
    out["wall_s"] = time.time() - t0
    out["verdict"] = {"any_stable_degree4_set": any(v.get("rho_pass") for v in out["layouts"].values()),
                      "rule": "promoted to one 3D case only if max rho <= 1 on the E31 map (spec 1.5 M8)"}
    json.dump(out, open(os.path.join(OUT, "m8_design.json"), "w", newline="\n"), indent=1, default=str)
    print("verdict", out["verdict"])


if __name__ == "__main__":
    main()
