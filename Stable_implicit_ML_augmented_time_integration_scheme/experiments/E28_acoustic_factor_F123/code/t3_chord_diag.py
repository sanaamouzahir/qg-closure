"""E28 T3 diagnostic (no scheme change): at a cell's FIRST step (u_n = RK3 start, the same start as the marches), separate
the outer-iteration limiters with dense linear algebra (N = 128 -> 384 unknowns):
  G(u) = F - Lhs(u) is the step residual (production; FD slope c = 1e-7).  Starting from the predictor uP, iterate
  u <- u + D^-1 G(u) with EXACT dense solves (no Krylov, no preconditioner) for four operators D:
    'chord_fd'    dense matrix of the production chord s.A (FD products of the linear-weight f at u_n) - what the march
                  solves (to tau_in) at every pass;
    'chord_dense' T1's dense chord from the dense linear-weight Jacobian (labelled check of the FD products);
    'newton_fd'   -dG/du at the current iterate (dense central-FD Jacobian of the FD-slope residual, h = 1e-6 scaled):
                  the exact Newton operator, i.e. the chord PLUS the omitted second-derivative term dt^2 Wd f''[f, .]
                  and the moving linearisation point;
    'newton_cs'   the same Newton iteration on the complex-step-slope residual (Step28CS: the stable-tangent slope).
  Record |G_k|/|G0| (production norm) for k = 1..6 per operator, and the min reached (the attainable floor).
Reading: chord_fd ~ chord_dense and both stall/grow while newton_* converges -> the frozen chord (model error) binds;
newton_fd floors at ~1e-3 while newton_cs goes lower -> the FD-slope floor binds; all converge -> the inner solve /
preconditioner binds in the march.
Usage: python t3_chord_diag.py <state> <cfl> [<cfl> ...]   -> results/T3/chord_diag_<state>.json (resumable per CFL)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t2_common as TC  # noqa: E402
import e28_precond as P  # noqa: E402
import t2_march as TM  # noqa: E402


def dense_jac_G(s, F, u, h=1e-6):
    n = u.size
    J = np.zeros((n, n))
    sc = h * (1.0 + np.linalg.norm(u))
    for j in range(n):
        d = np.zeros(n); d[j] = sc
        d = d.reshape(u.shape)
        gp = s.Geval(u + d, F)[0]
        gm = s.Geval(u - d, F)[0]
        J[:, j] = ((gp - gm) / (2 * sc)).ravel()
    return J


def run(state, cfl, nit=6):
    st = TC.build_state(state)
    ws = P.get_ws()
    dx, k0 = st["dx"], st["kap0"]
    dt = P.dt_of_cfl(st, cfl)
    un1, un, _ = P.start_pair(st, dt)
    fn1, fn = P.f_lin(un1, dx, k0), P.f_lin(un, dx, k0)
    out = {"state": state, "cfl": cfl, "dt": dt, "M": dt / st["h_rk3"], "ws": ws.name}
    t0 = time.perf_counter()
    for kind in ("chord_fd", "chord_dense", "newton_fd", "newton_cs"):
        S = TM.Step28CS if kind == "newton_cs" else P.Step28
        s = S(un, un1, fn, fn1, dt, dx, k0, ws, cfg={"tau_in": st["tau_in"]})
        G0, uP, F = s.first_residual()
        if kind == "newton_cs":
            G0 = s.Geval(uP, F)[0]
        g0 = s.norm(G0)
        u = uP.copy()
        G = G0
        hist = []
        if kind == "chord_fd":
            D = P.dense_op(s.A, un.size, un.shape)
        elif kind == "chord_dense":
            D = s.Adense()
        for k in range(nit):
            if kind.startswith("newton"):
                D = -dense_jac_G(s, F, u)
            try:
                d = np.linalg.solve(D, G.ravel()).reshape(u.shape)
            except np.linalg.LinAlgError:
                hist.append(None)
                break
            u = u + d
            G = s.Geval(u, F)[0]
            g = s.norm(G)
            hist.append(float(g / g0) if np.isfinite(g) else None)
            if not np.isfinite(g):
                break
        fin = [h for h in hist if h is not None]
        out[kind] = {"G_over_G0": hist, "min": min(fin) if fin else None, "G0": float(g0)}
        if kind == "chord_fd":
            Dd = s.Adense()
            out["chord_fd_vs_dense_rel"] = float(np.linalg.norm(D - Dd) / np.linalg.norm(Dd))
    out["wall_s"] = time.perf_counter() - t0
    return out


def main():
    state = sys.argv[1]
    fn = os.path.join(TC.RES3, "chord_diag_%s.json" % state)
    res = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "cells": {}}
    for c in sys.argv[2:]:
        if c in res["cells"]:
            continue
        r = run(state, float(c))
        res["cells"][c] = r
        json.dump(res, open(fn, "w"), indent=1, default=str)
        print(state, c, {k: (r[k]["G_over_G0"] if isinstance(r.get(k), dict) else None) for k in
                         ("chord_fd", "chord_dense", "newton_fd", "newton_cs")}, "fd-vs-dense %.1e" % r["chord_fd_vs_dense_rel"],
              "%.0f s" % r["wall_s"], flush=True)


if __name__ == "__main__":
    main()
