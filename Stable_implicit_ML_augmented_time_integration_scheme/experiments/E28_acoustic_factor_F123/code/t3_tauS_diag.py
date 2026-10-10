"""E28 T3 reconciliation diagnostic: tau_S (shifted-solve scalar tolerance) 1e-3 vs 1e-6 on ONE cell, first step,
under T2's exact settings (same start, predictor, chord, GCRO(10), kept space carried across passes, tau_in production),
plus the isolated first inner solve at the T1-style tolerances.  No scheme change.
For each tau_S: (A) isolated GCRO solve of A d = G0 from an empty kept space at tau = 3e-3 (T2 production, flow),
1e-3 and 1e-6, with the true-residual check: iterations, true residual; (B) the full guarded step (Step28.run):
passes, inner its per pass, raw f, stop clause.
Usage: python t3_tauS_diag.py <state> <arm-without-S6> <cfl>  -> results/T3/tauS_diag_<state>__<arm>__cfl<c>.json"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t2_common as TC  # noqa: E402
import e28_precond as P  # noqa: E402


def main():
    state, arm, cfl = sys.argv[1], sys.argv[2], float(sys.argv[3])
    st = TC.build_state(state)
    ws = P.get_ws()
    form, opts = TC.ARMS[arm]
    dx, k0 = st["dx"], st["kap0"]
    dt = P.dt_of_cfl(st, cfl)
    un1, un, _ = P.start_pair(st, dt)
    fn1, fn = P.f_lin(un1, dx, k0), P.f_lin(un, dx, k0)
    out = {"state": state, "arm": arm, "cfl": cfl, "M": dt / st["h_rk3"], "tau_in_prod": st["tau_in"], "ws": ws.name}
    for tS in (1e-3, 1e-6):
        o = dict(opts, tau_S=tS)
        rec_all = {}
        for tau in (st["tau_in"], 1e-3, 1e-6):
            s = P.Step28(un, un1, fn, fn1, dt, dx, k0, ws, cfg={"tau_in": st["tau_in"]})
            prec = s.make_prec(form, **o)
            d, rec = s.inner_solve(prec, tau, cap=300, true_check=True)
            rec_all["%g" % tau] = {"its": rec["its"], "status": rec["status"], "true_rel": rec["true_rel"],
                                   "true_restarts": rec.get("true_restarts", 0), "f": rec["cnt"]["f"], "S": rec["cnt"]["S"],
                                   "prec": prec.label}
        s = P.Step28(un, un1, fn, fn1, dt, dx, k0, ws, cfg={"tau_in": st["tau_in"]})
        u, fu, info = s.run(form, o)
        out["tauS_%g" % tS] = {"isolated": rec_all,
                               "step": {"status": info["status"], "stop": info["stop"], "passes": info["passes"],
                                        "inner": info["inner_its"], "Ghist": info["Ghist"], "f": info["cnt"]["f"],
                                        "S": info["cnt"]["S"], "guard_refusals": info["guard_refusals"]}}
        print(tS, json.dumps(out["tauS_%g" % tS]), flush=True)
    fn_ = os.path.join(TC.RES3, "tauS_diag_%s__%s__cfl%g.json" % (state, arm, cfl))
    json.dump(out, open(fn_, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
