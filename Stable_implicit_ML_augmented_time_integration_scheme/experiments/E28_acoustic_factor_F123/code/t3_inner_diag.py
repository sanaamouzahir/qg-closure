"""E28 T3 diagnostic (no scheme change): the first step of a cell, outer passes driven exactly as Step28.run (GCRO(10),
kept space carried across passes, true G as right side each pass) but logging per pass: inner iterations, the TRUE
linear residual |G - A d|/|G| reached (GCRO's own estimate is tau_in), and |G_{k+1}|/|G0|.  Repeated with the inner
tolerance tau_in = production (3e-2 rest / 3e-3 flow), 1e-3 and 1e-6 (diagnostic only; cap 100 / 300 inner).
Reading: if the outer stall disappears when tau_in tightens -> the inexact inner solve (tolerance vs the chord's
conditioning) binds, not the chord model (t3_chord_diag: exact chord solves converge) nor the slope floor.
Also: kept space reset every pass (no recycling; one change, diagnostic) and the FD chord's additivity
|A(v+w) - Av - Aw|/|Av + Aw| and homogeneity |1e3 A(1e-3 v) - Av|/|Av| on random directions.
Usage: python t3_inner_diag.py <state> <arm> <cfl> [<cfl> ...] -> results/T3/inner_diag_<state>__<arm>.json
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


GCRO0 = P.GCRO
PREC_EXTRA = {}


class Step28CSChord(P.Step28):
    """Diagnostic one change: the CHORD products J v by complex step Im f(u_n + i h v)/h, h = 1e-30 (exact to round-off,
    additive to 1e-14) instead of FD with c = 1e-7.  Residual G (FD slope) unchanged."""

    def jfd_n(self, v):
        nv = np.linalg.norm(v)
        if nv == 0.0:
            return np.zeros_like(v)
        self.cnt["f"] += 1
        h = 1e-30 / nv
        return np.imag(P.EH.f_full(self.un + 1j * h * v, self.dx, self.kap0, P.RECON_LIN)) / h


def run(state, arm, cfl, npass=6, variants=None):
    st = TC.build_state(state)
    ws = P.get_ws()
    form, opts = TC.ARMS[arm]
    dx, k0 = st["dx"], st["kap0"]
    dt = P.dt_of_cfl(st, cfl)
    un1, un, _ = P.start_pair(st, dt)
    fn1, fn = P.f_lin(un1, dx, k0), P.f_lin(un, dx, k0)
    out = {"state": state, "arm": arm, "cfl": cfl, "M": dt / st["h_rk3"], "tau_prod": st["tau_in"], "ws": ws.name}
    # FD-chord additivity at u_n on random directions (the chord the GCRO recycles C = A U for)
    s0 = P.Step28(un, un1, fn, fn1, dt, dx, k0, ws, cfg={"tau_in": st["tau_in"]})
    rng = np.random.default_rng(3)
    v, w2 = rng.standard_normal(un.shape) * s0.w ** -1, rng.standard_normal(un.shape) * s0.w ** -1
    Av, Aw, Avw = s0.A(v), s0.A(w2), s0.A(v + w2)
    out["chord_additivity_rel"] = float(np.linalg.norm(Avw - Av - Aw) / np.linalg.norm(Av + Aw))
    A2 = s0.A(1e-3 * v)
    out["chord_homogeneity_rel"] = float(np.linalg.norm(A2 * 1e3 - Av) / np.linalg.norm(Av))
    VAR = variants or ((st["tau_in"], 100, True, False), (st["tau_in"], 100, False, False),
                       (st["tau_in"], 100, "recompute", False), (1e-3, 100, True, False), (1e-3, 100, False, False))
    for tau, cap, keep, cschord in VAR:
        P.GCRO = TM._GCRORecompute if keep == "recompute" else GCRO0
        S = Step28CSChord if cschord else P.Step28
        s = S(un, un1, fn, fn1, dt, dx, k0, ws, cfg={"tau_in": tau})
        G0, uP, F = s.first_residual()
        g0 = s.norm(G0)
        prec = s.make_prec(form, **dict(opts, **PREC_EXTRA))
        kept = P.Kept()
        u, G = uP.copy(), G0
        rows = []
        t0 = time.perf_counter()
        for k in range(npass):
            if keep is False:
                kept = P.Kept()                  # diagnostic: no recycling across passes
            d, rec = s.inner_solve(prec, tau, cap=cap, b=G, kept=kept)
            u = u + d
            G = s.Geval(u, F)[0]
            g = s.norm(G)
            Cm = np.array([c.ravel() for c in kept.C]) if kept.n else None
            drift = (float(np.linalg.norm(np.array([(s.A(uu / s.w) * s.w).ravel() for uu in kept.U]) - Cm) / np.linalg.norm(Cm))
                     if kept.n else None)
            s.cnt["f"] -= 2 * kept.n                     # the drift probe's chord products are not part of the method
            rows.append({"d_norm": float(s.norm(d)), "d_norm_over_un": float(s.norm(d) / s.norm(un)), "kept": kept.n, "AU_minus_C_rel": drift, "its": rec["its"], "status": rec["status"], "true_lin_rel": rec["true_rel"],
                         "G_over_G0": float(g / g0) if np.isfinite(g) else None})
            if not np.isfinite(g) or g < 1e-8 * g0:
                break
        P.GCRO = GCRO0
        out["tau_%g%s%s" % (tau, {True: "", False: "_nokept", "recompute": "_recompute"}[keep],
                            "_cschord" if cschord else "")] = {"passes": rows,
                                                                          "f_calls": s.cnt["f"], "wall_s": time.perf_counter() - t0, "prec": prec.label}
    return out


def main():
    args = sys.argv[1:]
    cs = "--cschord" in args
    if cs:
        args.remove("--cschord")
    taucg = None
    if "--taucg" in args:
        i = args.index("--taucg")
        taucg = float(args[i + 1])
        del args[i:i + 2]
    global PREC_EXTRA
    PREC_EXTRA = {} if taucg is None else {"tau_cg": taucg}
    state, arm = args[0], args[1]
    fn = os.path.join(TC.RES3, "inner_diag_%s__%s%s%s.json" % (state, arm, "__cschord" if cs else "",
                                                             "" if taucg is None else "__taucg%g" % taucg))
    res = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "cells": {}}
    for c in args[2:]:
        if c in res["cells"]:
            continue
        st_ = TC.build_state(state)
        var = ((st_["tau_in"], 100, True, True), (st_["tau_in"], 100, False, True), (1e-3, 100, True, True)) if cs else (
            ((st_["tau_in"], 100, True, False), (st_["tau_in"], 100, False, False), (1e-3, 100, False, False)) if PREC_EXTRA else None)
        r = run(state, arm, float(c), variants=var)
        res["cells"][c] = r
        json.dump(res, open(fn, "w"), indent=1, default=str)
        print("additivity %.1e homogeneity %.1e" % (r["chord_additivity_rel"], r["chord_homogeneity_rel"]))
        for k, v in r.items():
            if k.startswith("tau_") and isinstance(v, dict):
                print(state, arm, c, k, [(p["its"], "%.1e" % p["true_lin_rel"], p["G_over_G0"] and "%.1e" % p["G_over_G0"])
                                         for p in v["passes"]], flush=True)


if __name__ == "__main__":
    main()
