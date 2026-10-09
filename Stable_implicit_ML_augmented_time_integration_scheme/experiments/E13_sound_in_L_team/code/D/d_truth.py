"""E13 PART_D: the true-G answer where the plain tight full-G solve from the predictor stalls, and the distance of the
frozen-at-u_n and linearised answers from it in units of the one-step error (coordinator's key question).
Per cell, step 1 (identical start for every arm):
  u_w = frozen-at-u_n + floored norm, production tolerances, ruling stop rule;  u_l = linearised about u^P + floor;
  true-G root: the TIGHT full-G solve (stop only at |G| <= 1e-8 |G0|, tau_in 1e-9, caps 15/200, floored norm, production
  FD chord at u_n) started from u_w instead of the predictor, and a second time started from u_l.  The root is accepted
  only if BOTH starts reach |G| <= 1e-6 |G0_pred| (full-G residual at the predictor) and agree with each other to <= 1e-3 of the one-step error
  (consistency check; G0 is then the residual at the start, so 1e-6 is relative to an already small residual -- the
  absolute |G| is also recorded and compared with the predictor-start G0).
Usage: python d_truth.py --toy g|16|jxf [--cells ..]  -> results/D/d_truth_<toy>.json"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--toy", required=True, choices=("g", "16", "jxf"))
    ap.add_argument("--cells", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import d_toy as DT
    if a.toy == "g":
        import d_toy_g as M
        M.install()
    elif a.toy == "jxf":
        import d3b_jxf as M
        M.install()
    import numpy as np
    import jax.numpy as jnp
    ST, S8, P, C = DT.ST, DT.S8, DT.P, DT.C
    out_p = os.path.join(DT.OUT, "d_truth_%s%s.json" % (a.toy, a.tag))
    res = json.load(open(out_p)) if os.path.exists(out_p) else {"doc": __doc__, "stop_rule": DT.RULE, "cells": {}}
    cells = a.cells.split(",") if a.cells else list(DT.CELLS)

    def abs_rule(thr_abs):
        class AbsTight(DT.TightS0):
            """test-only: stop only at |G| <= thr_abs (= 1e-8 |G0 of the full G at the predictor|); no floor clause."""
            def update(self, g):
                self.hist.append(float(g))
                if not np.isfinite(g):
                    return False, None, thr_abs
                return (True, "tight_abs", thr_abs) if g <= thr_abs else (False, None, thr_abs)
        return AbsTight

    def solve(cx, hist, dt, arm, start=None, tight=False, thr_abs=None):
        saved_mp = ST.make_pred
        saved_rule, ow = S8.S0Rule, C.OUTER_WALL
        if start is not None:
            def mp(step, scaled=False):
                def pred(ops, un, un1, Nn, Nn1, dt_, tau, tau_cg):
                    return start, {"fgmres_its": 0, "kind_detail": "start override"}, None
                return pred
            ST.make_pred = mp
        c = dict(P.NEW)
        if tight:
            S8.S0Rule, C.OUTER_WALL = abs_rule(thr_abs), 120.0
            c = dict(c, tau_in=1e-9, inner_cap=200, outer_cap=15)
        try:
            st = ST.make_step_class()(cx, hist, dt, dict(c, resid=DT.RESID[arm[:2]], mfloor=True))
            u, _, _, info = st.run(phase_diag=False)
        finally:
            ST.make_pred, S8.S0Rule, C.OUTER_WALL = saved_mp, saved_rule, ow
        assert S8.S0Rule is saved_rule and ST.make_pred is saved_mp
        return u, info

    for cell in cells:
        if cell in res["cells"]:
            continue
        t0 = time.time()
        cx, hist, dt, y = DT.make_cell(cell)
        un = hist["un"]
        M_ = dt / cx.S.h_rk3
        ns = DT.WK.nsub_of(M_)
        uref = cx.march_rk3(un, ns, dt / ns)
        ds = float(jnp.linalg.norm(uref - un))
        r = {"y": y, "dt": dt}
        U = {}
        for arm in ("V4f", "V2f"):
            u, inf = solve(cx, hist, dt, arm)
            U[arm] = u
            r[arm] = {"stop": inf["stop_fired"], "passes": inf["m_outer"], "G0": inf["G0"],
                      "err": float(jnp.linalg.norm(u - uref)) / ds if bool(DT.S6._isfin(u)) else None}
        roots = {}
        for arm in ("V4f", "V2f"):
            if r[arm]["err"] is None:
                continue
            g0p = r["V2f"]["G0"]                    # = full-G residual at u^P (the linearised G is exact at u^P)
            u, inf = solve(cx, hist, dt, "V1f", start=U[arm], tight=True, thr_abs=1e-8 * g0p)
            fin = bool(DT.S6._isfin(u))
            roots[arm] = u
            r["true_from_" + arm] = {"stop": inf["stop_fired"], "passes": inf["m_outer"], "G_start": inf["G0"],
                                     "G_final_abs": inf["G_norms"][-1], "G_over_Gstart": inf["G_final_over_G0"],
                                     "G_per_pass": [o["G_over_G0"] for o in inf["outer"]],
                                     "G_final_over_G0pred": inf["G_norms"][-1] / g0p,
                                     "reached_1e-6": bool(fin and np.isfinite(inf["G_norms"][-1])
                                                          and inf["G_norms"][-1] <= 1e-6 * g0p),
                                     "err": float(jnp.linalg.norm(u - uref)) / ds if fin else None,
                                     # how far the true-G passes move the answer, in units of the arm's own error,
                                     # and the TRUE residual of the arm's answer relative to the predictor-start G0
                                     "move_over_own_err": (float(jnp.linalg.norm(u - U[arm])) / ds / r[arm]["err"])
                                     if fin else None,
                                     "Gfull_at_arm_answer_over_G0pred": inf["G0"] / g0p,
                                     "best_pass_G_over_G0pred": float(np.nanmin(np.array(inf["G_norms"], float))) / g0p}
        ok = all(r.get("true_from_" + k, {}).get("reached_1e-6") for k in ("V4f", "V2f"))
        if ok:
            ut = roots["V4f"]
            e_true = float(jnp.linalg.norm(ut - uref)) / ds
            r["roots_agree_over_err"] = float(jnp.linalg.norm(roots["V4f"] - roots["V2f"])) / ds / e_true
            ok = r["roots_agree_over_err"] <= 1e-3
            r["true_err"] = e_true
            for arm in ("V4f", "V2f"):
                r[arm]["dist_to_true_over_true_err"] = float(jnp.linalg.norm(U[arm] - ut)) / ds / e_true
                r[arm]["dist_to_true_over_own_err"] = float(jnp.linalg.norm(U[arm] - ut)) / ds / r[arm]["err"]
        r["true_root_valid"] = bool(ok)
        r["wall_s"] = time.time() - t0
        res["cells"][cell] = r
        print(cell, json.dumps(r, default=str)[:900], flush=True)
        json.dump(res, open(out_p, "w"), indent=1, default=str)
    print("done", flush=True)


if __name__ == "__main__":
    main()
