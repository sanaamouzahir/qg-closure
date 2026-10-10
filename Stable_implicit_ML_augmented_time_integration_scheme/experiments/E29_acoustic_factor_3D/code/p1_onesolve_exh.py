"""E29 P1 addendum: the heated GCRO comparisons of p1_onesolve_1d.py differ in iteration count by 1-3 between the one-
and two-solve forms.  Hypothesis (E28 T4 finding): the production heat block (Jacobi-CG at 1e-3) is a NONLINEAR operator,
so any round-off perturbation changes its CG counts and the outer history.  One change: heat CG at 1e-10 (exact heat
block, 'exH').  Same states / CFL; F1 with COCG 1e-6 (and with exact scalar LU).  Expect equal counts and agreement to
round-off.  Output results/P1/onesolve_1d_exH.json."""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p1_onesolve_1d as B
P = B.P
rows = []
ws = P.get_ws()
for name in ("wave_rest_h30", "spot_rest_h30", "wave_m03_h30", "wave_m07_h30", "spot_m03_h30", "wave_rest_h1000"):
    st = P.build_state(name)
    for cfl in (4.0, 8.0):
        dt = P.dt_of_cfl(st, cfl)
        un1, un, _ = P.start_pair(st, dt)
        fn, fn1 = P.f_lin(un, st["dx"], st["kap0"]), P.f_lin(un1, st["dx"], st["kap0"])
        s = P.Step28(un, un1, fn, fn1, dt, st["dx"], st["kap0"], ws)
        G0, _, _ = s.first_residual()
        for scal in ({"scalar": "cocg", "tau_S": 1e-6}, {"scalar": "lu"}):
            prec = s.make_prec("F1", tau_cg=1e-10, **scal)
            res = {}
            for mode in ("two", "one"):
                c0 = dict(s.cnt); t0 = time.perf_counter()
                d, rec = s.inner_solve(B.OnePrec(prec, mode), st["tau_in"], 100, b=G0)
                res[mode] = {"its": rec["its"], "status": rec["status"], "wall_s": time.perf_counter() - t0,
                             "shift": s.cnt["shift"] - c0["shift"], "S": s.cnt["S"] - c0["S"], "Sh": s.cnt["Sh"] - c0["Sh"], "d": d}
            dd = float(np.max(np.abs(res["one"]["d"] - res["two"]["d"])) / np.max(np.abs(res["two"]["d"])))
            for m in res: res[m].pop("d")
            r = {"state": name, "cfl": cfl, "M": dt / st["h_rk3"], "form": prec.label, "inner": res, "rel_diff_delta": dd}
            rows.append(r); print(json.dumps(r), flush=True)
json.dump({"doc": __doc__, "weights": ws.name, "rows": rows}, open(os.path.join(B.OUT, "onesolve_1d_exH.json"), "w"), indent=1)
