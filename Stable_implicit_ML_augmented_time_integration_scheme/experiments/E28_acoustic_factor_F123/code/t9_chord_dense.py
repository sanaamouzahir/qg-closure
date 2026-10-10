"""E28 T9 tasks 3/4 dense diagnostic (no Krylov, no preconditioner): which LINEARISATION the outer iteration needs.
At a cell's first step (u_n = RK3 start, the marches' start; weights from E28_WEIGHTS), iterate u <- u + D^-1 G(u) from
the predictor with EXACT dense solves for operators D (one change each from the production chord):
  chord_n      the production chord at u_n (dense from FD products, = what the march solves): E(X) - EW1(X) dt (J_n - L)
               - EWd(X) dt^2 (J_n - L) J_n, J_n = Jacobian of the linear-weight f at u_n, L = heat Jacobian at u_n.
  chord_pred   the same chord with J taken at the PREDICTOR uP (one refresh, before pass 1; costs 0 extra f in the
               matrix-free version because f(uP) is already evaluated for G0).
  chord_1      chord_n for pass 1, then refreshed ONCE at the pass-1 iterate (Newton-chord hybrid).
  chord_k      refreshed at EVERY iterate (J(u_k) in both J factors; omits only the f'' f term of Newton).
  newton       -dG/du at the current iterate (dense central FD of the residual): exact Newton, incl. dt^2 Wd f''[f, .].
L (heat Jacobian at u_n) is part of the residual's definition and stays at u_n in every operator.
Record |G_k| / |G0| (production norm), k = 1..8.
Reading: chord_n stalls while chord_pred / chord_1 / chord_k converge -> the frozen linearisation POINT binds (cheap
fix: refresh); only newton converges -> the omitted f'' f term binds (needs a second-derivative product).
Usage: python t9_chord_dense.py <state> <cfl> [...] -> results/T9/chord_dense_<ws>.json (resumable)"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e28_precond as P  # noqa: E402
import e28_weights as EW  # noqa: E402
import t3_chord_diag as T3  # noqa: E402

RES = os.path.join(os.path.dirname(HERE), "results", "T9")


def jac_at(s, ub, eps=1e-6):
    n = ub.size
    Jm = np.zeros((n, n))
    sc = eps * (1.0 + np.linalg.norm(ub))
    for j in range(n):
        d = np.zeros(n); d[j] = sc; dd = d.reshape(ub.shape)
        Jm[:, j] = ((P.f_lin(ub + dd, s.dx, s.kap0) - P.f_lin(ub - dd, s.dx, s.kap0)) / (2 * sc)).ravel()
    return Jm


def chord_at(s, Jb, Lm):
    n = Lm.shape[0]
    X = s.dt * Lm
    I = np.eye(n)
    E, W1, Wd = (EW.polymat_asc(c, X, I) for c in (s.ws.E, s.ws.Wnp1, s.ws.Wd))
    return -(E - s.dt * W1 @ (Jb - Lm) - s.dt ** 2 * Wd @ (Jb - Lm) @ Jb)


def run(state, cfl, nit=8):
    st = P.build_state(state)
    ws = P.get_ws()
    dx, k0 = st["dx"], st["kap0"]
    dt = P.dt_of_cfl(st, cfl)
    un1, un, _ = P.start_pair(st, dt)
    fn1, fn = P.f_lin(un1, dx, k0), P.f_lin(un, dx, k0)
    out = {"state": state, "cfl": cfl, "dt": dt, "M": dt / st["h_rk3"], "ws": ws.name}
    t0 = time.perf_counter()
    s = P.Step28(un, un1, fn, fn1, dt, dx, k0, ws, cfg={"tau_in": st["tau_in"]})
    G0, uP, F = s.first_residual()
    g0 = s.norm(G0)
    Lm = s.Ldense()
    Jn = jac_at(s, un)
    # sign convention: the march adds the solve of A x = G (A = s.A ~ -dG/du); chord_at returns -A, so D = -chord_at = A
    Dn = -chord_at(s, Jn, Lm)
    for kind in ("chord_n", "chord_pred", "chord_1", "chord_k", "newton"):
        u = uP.copy(); G = G0; hist = []
        D = Dn
        for k in range(nit):
            if kind == "chord_pred" and k == 0:
                D = -chord_at(s, jac_at(s, uP), Lm)
            elif kind == "chord_1" and k == 1:
                D = -chord_at(s, jac_at(s, u), Lm)
            elif kind == "chord_k":
                D = -chord_at(s, jac_at(s, u), Lm)
            elif kind == "newton":
                D = -T3.dense_jac_G(s, F, u)
            d = np.linalg.solve(D, G.ravel()).reshape(u.shape)
            u = u + d
            G = s.Geval(u, F)[0]
            g = s.norm(G)
            hist.append(float(g / g0) if np.isfinite(g) else None)
            if not np.isfinite(g):
                break
        fin = [h for h in hist if h is not None]
        out[kind] = {"G_over_G0": hist, "min": min(fin) if fin else None}
    # consistency: the dense chord_n must equal the matrix-free production chord s.A
    v = np.random.default_rng(3).standard_normal(un.shape)
    Ad = -chord_at(s, Jn, Lm)
    out["chord_vs_sA"] = float(np.linalg.norm(Ad @ v.ravel() - s.A(v).ravel()) / np.linalg.norm(s.A(v)))
    out["G0"] = float(g0)
    out["wall_s"] = time.perf_counter() - t0
    return out


def main():
    state = sys.argv[1]
    ws = P.get_ws()
    os.makedirs(RES, exist_ok=True)
    fn = os.path.join(RES, "chord_dense_%s.json" % ws.name)
    res = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "cells": {}}
    for c in sys.argv[2:]:
        key = "%s@%s" % (state, c)
        if key in res["cells"]:
            continue
        r = run(state, float(c))
        res["cells"][key] = r
        json.dump(res, open(fn, "w"), indent=1)
        print(key, {k: ["%.1e" % h if h is not None else None for h in r[k]["G_over_G0"]] for k in
                    ("chord_n", "chord_pred", "chord_1", "chord_k", "newton")}, "chord-vs-sA %.1e" % r["chord_vs_sA"], flush=True)


if __name__ == "__main__":
    main()
