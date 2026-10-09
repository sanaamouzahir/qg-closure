"""E13 PART_E Q4 marches: e4_march.py (unchanged, imported) with StepE replaced by factorN.StepEn and four new arms.
Usage: python e6_march_n.py <problem> <arm> [M list]
New arms (each ONE change from SxB = sound in L, option-B weights, exact factor by 3-field FGMRES):
  SB    the factor as specified (lac1d elimination, 'sym' frozen-kappa heat; no coupling, no kappa')
  SxnB  coupled exact scalar Schur, FGMRES(10) preconditioned by the 'sym' Jacobi-CG (nested, scalar)
  SxhB  coupled elimination with ONE Jacobi-CG on the Hermitian part H = (Sx + Sx^T)/2 (no outer Krylov)
  SxjB  coupled exact scalar Schur, GMRES(20) with the Jacobi diagonal (flat, no inner CG)
Counting: the new operations (Sx matvec, probe matvec, coupled rhs/back substitution) are timed once per process
(median of 7 x 200 calls, ratio to one full f) and stored in results/E/timing_new_N128.json; the march JSON keeps the raw
counts, so f-calls and wall seconds (the two cost columns) do not depend on these ratios."""
import json
import os
import sys
import time

import numpy as np

import e4_march as EM
import factorN as FN

SE, EH, PB = EM.SE, EM.EH, EM.PB
SE.StepE = FN.StepEn
EM.OPS = EM.OPS + ("Sx", "probe", "elim_cpl")
EM.ARMS.update({"SB": dict(SE.SIL, weights="B"), "SxnB": dict(SE.SIL, M="elim_sxn", weights="B"),
                "SxhB": dict(SE.SIL, M="elim_sxh", weights="B"), "SxjB": dict(SE.SIL, M="elim_sxj", weights="B")})
TN = os.path.join(EM.RES, "timing_new_N128.json")


def _tm(fn, n=200, rep=7):
    out = []
    for _ in range(rep):
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        out.append((time.perf_counter() - t0) / n)
    return float(np.median(out))


def timing_new():
    if os.path.exists(TN):
        return json.load(open(TN))
    res = {"doc": "t_op / t_f for the factorN operations (N = 128, problem state, M = 32 h_RK3)", "rows": {}}
    for name in ("wave", "heater", "spot", "pulse"):
        P = PB.build(name, 128); U, dx, k0 = P["U0"], P["dx"], P["kap0"]
        SE.set_weights("B")
        s = FN.StepEn(U, U, EH.f_full(U, dx, k0), EH.f_full(U, dx, k0), 32 * P["h_rk3"], dx, k0,
                      dict(SE.SIL, M="elim_sxn", weights="B"))
        g = SE.B.GAMMA_W * s.dt
        e = np.random.default_rng(0).standard_normal(128)
        r = np.random.default_rng(1).standard_normal((3, 128))
        tf = _tm(lambda: EH.f_full(U, dx, k0))
        t = {"Sx": _tm(lambda: s.cp.Sx(e, g)), "elim_cpl": _tm(lambda: s.cp.back(r, s.cp.rhs(r, g), g))}
        t["probe"] = t["Sx"]
        res["rows"][name] = {"t_f_s": tf, "ratio_to_f": {k: v / tf for k, v in t.items()}}
    json.dump(res, open(TN, "w"), indent=1)
    return res


_TNEW = timing_new()
_ratios0 = EM.ratios


def ratios(name):
    r = dict(_ratios0(name))
    r.update(_TNEW["rows"][name]["ratio_to_f"])
    return r


EM.ratios = ratios

if __name__ == "__main__":
    EM.main()
