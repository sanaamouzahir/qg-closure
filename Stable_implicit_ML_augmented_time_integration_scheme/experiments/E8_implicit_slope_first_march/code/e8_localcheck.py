"""Laptop check of e8_formulas (the exact functions the GPU step calls), numpy only.
    python e8_localcheck.py   -> ../results_local/e8_localcheck.json; exit 0 on pass
 (a) linear test problem u' = (lamL + lamN) u (diagonal, 400 modes, dt = 0.37): FD products are exact for linear f,
     A8 is then the exact Jacobian of Gc, so ONE chord pass with an exact linear solve gives Gc(u^1) = 0, and u^1 must
     equal the closed form of E7b report section 0 (independent formula, not e8_formulas):
       u_{n+1} = ([P + (EW_n) zN] u_n + (EW_{n-1}) zN u_{n-1}) / [E - (EW_{n+1}) zN - (EW_d) zN (zL + zN)]
     with z = dt lam;  also A8 applied to a vector == the analytic diagonal E - (EW_{n+1}) zN - (EW_d) zN (zL + zN).
 (b) both arm-S2 estimate formulas reproduce (7/1440) dt^5 N''''(t) exactly for random quartic N(t), and give 0
     for cubics (so the estimate vanishes on data the Hermite cubic integrates exactly).
"""
import json
import os
import sys

import numpy as np

import e8_formulas as F
import e8_weights as W

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "results_local", "e8_localcheck.json")


def pv(cs, z):
    acc = np.zeros_like(z) + cs[-1]
    for c in cs[-2::-1]:
        acc = acc * z + c
    return acc


def check_linear():
    rng = np.random.default_rng(3)
    n, dt = 400, 0.37
    lamL = -rng.uniform(0.0, 60.0, n)
    lamN = rng.uniform(-8.0, 0.5, n) + 1j * rng.uniform(-6.0, 6.0, n)
    lam = lamL + lamN
    un = rng.normal(size=n) + 1j * rng.normal(size=n)
    un1 = rng.normal(size=n) + 1j * rng.normal(size=n)
    L = lambda v: lamL * v
    f = lambda u: lam * u
    Nn, Nn1 = f(un) - L(un), f(un1) - L(un1)
    Fv = F.F8(L, dt, un, Nn, Nn1)

    def Gc(u):
        fu = f(u)
        Nu, Ndu = F.NNd(L, u, fu, lam * fu)                  # J f(u) exact for linear f
        return Fv - F.Lhs8(L, dt, u, Nu, Ndu)
    u0 = un + dt * (1.5 * f(un) - 0.5 * f(un1))             # any start
    ones = np.ones(n, dtype=complex)
    diagA = F.A8(L, dt, ones, lam * ones, lam * lam * ones)
    zL, zN = dt * lamL, dt * lamN
    diag_exact = pv(W.ECO, zL) - pv(W.WNP1, zL) * zN - pv(W.WD, zL) * zN * (zL + zN)
    d = Gc(u0) / diagA
    u1 = u0 + d
    closed = ((pv(W.PCO, zL) + pv(W.WN, zL) * zN) * un + pv(W.WNM1, zL) * zN * un1) / diag_exact
    rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
    out = {"A8_diag_vs_analytic_rel": rel(diagA, diag_exact), "u1_vs_closed_form_rel": rel(u1, closed),
           "Gc_u1_over_Gc_u0": float(np.linalg.norm(Gc(u1)) / np.linalg.norm(Gc(u0)))}
    out["ok"] = bool(out["A8_diag_vs_analytic_rel"] < 1e-13 and out["u1_vs_closed_form_rel"] < 1e-12
                     and out["Gc_u1_over_Gc_u0"] < 1e-12)
    return out


def check_eest():
    rng = np.random.default_rng(5)
    res = []
    ok = True
    for deg in (3, 4):
        for _ in range(5):
            a = rng.normal(size=deg + 1)                   # N(t) = sum a_k t^k, vector of 3 components
            a = np.stack([a, 2 * a, -a])
            t1, dt = rng.uniform(-1, 1), rng.uniform(0.05, 0.5)
            N = lambda t: sum(a[:, k] * t ** k for k in range(deg + 1))
            Nd = lambda t: sum(k * a[:, k] * t ** (k - 1) for k in range(1, deg + 1))
            want = F.C1440 * dt ** 5 * (24.0 * a[:, 4] if deg == 4 else 0.0 * a[:, 0])
            e2, _ = F.eest2_vec(dt, N(t1), Nd(t1), N(t1 - dt), N(t1 - 2 * dt), Nn2=N(t1 - 3 * dt))
            e1, _ = F.eest2_vec(dt, N(t1), Nd(t1), N(t1 - dt), N(t1 - 2 * dt), Ndn=Nd(t1 - dt))
            scale = F.C1440 * dt ** 5 * 24.0 * np.max(np.abs(a))
            r2 = float(np.max(np.abs(e2 - want)) / scale)
            r1 = float(np.max(np.abs(e1 - want)) / scale)
            res.append({"deg": deg, "err_steps_ge2": r2, "err_step1": r1})
            ok = ok and r2 < 1e-9 and r1 < 1e-9
    return {"cases": res, "ok": bool(ok)}


def main():
    out = {"linear": check_linear(), "eest2": check_eest()}
    out["status"] = "pass" if (out["linear"]["ok"] and out["eest2"]["ok"]) else "fail"
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps({"status": out["status"], "linear": out["linear"],
                      "eest2_worst": max(max(c["err_steps_ge2"], c["err_step1"]) for c in out["eest2"]["cases"])},
                     indent=1))
    return 0 if out["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
