"""E28 T4: quiet-window re-timing of the per-mu^-1 wall for the key (state, form, scalar method + conditioner) cells.
ONE mu^-1 application = two complex-shifted solves (T6 elimination) on the step's H^-1 G0 vector at tol 1e-3, numpy,
1 thread, median over repeats (perf_counter), CFL (c+|u|) 8, w = hc.  Also re-times f (WENO5-Z euler1dh.f_full) on the
same state so every wall is also given in f units measured in the same window.
Usage: python t4_quiet.py [--reps 30] -> results/T4/t4_quiet_<tag>.json"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E28 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import e28_precond as P1  # noqa: E402
import t6_f2_elim as T6  # noqa: E402
from t4_iters import Cell, Conditioners  # noqa: E402
from t4_ws import timeit  # noqa: E402

CELLS = [("wave_rest_h30", "F1"), ("spot_rest_h30", "F1"), ("wave_m03_h30", "F2"), ("spot_m03_h30", "F2"),
         ("wave_m07_h30", "F2")]
COMBOS = [("gmres", "none"), ("gmres", "jacobi"), ("gmres", "fft"), ("gmres", "rsK"), ("cocg", "jacobi"), ("cocg", "fft")]


def mu_once(co, ws, q, meth, cn, tol=1e-3):
    r1, r2 = ws.mu_roots
    xs, nS = [], 0
    for r in (r1, r2):
        sh = T6._Shift(co, r)
        cd = Conditioners(co, r)
        C = {"none": None, "jacobi": cd.jacobi(sh) if cn == "jacobi" else None,
             "fft": cd.fft() if cn == "fft" else None, "rsK": cd.rsK() if cn == "rsK" else None}[cn]
        b = sh.rhs(q)
        if meth == "cocg":
            m, it, _ = T6._cocg(sh.S, b, tol, C, 2000)
        else:
            m, it, _ = T6._gmres(sh.S, b, tol, C, 30, 2000)
        xs.append(sh.back(q, m))
        nS += sh.n_S
    return (xs[0] - xs[1]) / (ws.a2 * (r1 - r2)), nS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--tag", default="quiet")
    a = ap.parse_args()
    ws = P1.get_ws()
    try:
        load = subprocess.run(["powershell", "-NoProfile", "-Command",
                               "(Get-Process python -ErrorAction SilentlyContinue | Measure-Object).Count"],
                              capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:
        load = None
    out = {"doc": __doc__, "weights": ws.name, "python_processes_at_start": load,
           "date": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": []}
    for sname, form in CELLS:
        cell = Cell(sname, 8.0, ws)
        co = T6.build_lac(cell.un, cell.dt, cell.dx, form, ws, kap0=cell.kap0)
        q = np.asarray(cell.q_G0, complex)
        t_f = timeit(lambda: P1.EH.f_full(cell.un, cell.dx, cell.kap0), 200)["median"]
        for meth, cn in COMBOS:
            if meth == "cocg" and form == "F2" and cn != "fft":
                continue
            _, nS = mu_once(co, ws, q, meth, cn)
            t = timeit(lambda: mu_once(co, ws, q, meth, cn), a.reps, warm=3)
            row = {"state": sname, "form": form, "method": meth, "cond": cn, "nS_per_mu": nS,
                   "wall_mu_s": t["median"], "wall_mu_p10": t["p10"], "t_f_s": t_f, "mu_in_f_units": t["median"] / t_f}
            out["rows"].append(row)
            print(json.dumps(row), flush=True)
    json.dump(out, open(os.path.join(E28, "results", "T4", "t4_quiet_%s.json" % a.tag), "w"), indent=1)


if __name__ == "__main__":
    main()
