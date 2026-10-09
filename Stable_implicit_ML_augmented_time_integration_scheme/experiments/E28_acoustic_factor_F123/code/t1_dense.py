"""E28 T1 dense cross-check: eigenvalues of A M^-1 (dense, scaled variables) and GCRO(10) counts with the DENSE
matrices, at selected (state, CFL) cells, against the sweep's matrix-free counts (results/T1/cells_*.json).
Dense A = columns of the production FD chord product (linear-weight f, c = 1e-7) on unit vectors ('fd') and the
chord from the dense central-FD linear-weight Jacobian ('jac', s.Adense()); they agree to ~3e-7 (selftest).
Dense M = columns of prec.apply with EXACT inner solves (heat CG tau_cg 1e-10, scalar shifted solves exact), because
a Krylov-inside preconditioner at production tolerances is nonlinear and its unit-vector matrix is not the operator
(labelled).  F3 (variable) is not densified; ALIN / ALINad are.  Also: the coordinator's check (smooth wave at rest,
r_h 0, CFL 3.6 and 4: F1 eigenvalues on the linear-weight chord).
Usage: python t1_dense.py <state>[,...] [--cfls 1,4,8,16] -> results/T1/dense_<state>__<ws>.json (resumable)."""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e28_precond as P  # noqa: E402

RES = os.path.join(os.path.dirname(HERE), "results", "T1")
FORMS = {"H": ("H", {}), "F1": ("F1", {}), "F2": ("F2", {}), "F1-ad": ("F1", {"ac": "ad"}), "F1-iso": ("F1", {"ac": "iso"}),
         "ALIN": ("ALIN", {"ac": "hc"}), "ALINad": ("ALIN", {"ac": "dop_ad"})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("states")
    ap.add_argument("--cfls", default="1,4,8,16")
    a = ap.parse_args()
    ws = P.get_ws()
    for name in a.states.split(","):
        st = P.build_state(name)
        fn = os.path.join(RES, "dense_%s__%s.json" % (name, ws.name))
        res = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "state": name, "ws": ws.name, "cells": {}}
        for cfl in [float(c) for c in a.cfls.split(",")]:
            dt = P.dt_of_cfl(st, cfl)
            un1, un, _ = P.start_pair(st, dt)
            dx, k0 = st["dx"], st["kap0"]
            s = P.Step28(un, un1, P.f_lin(un, dx, k0), P.f_lin(un1, dx, k0), dt, dx, k0, ws)
            w, n, sh = s.w, un.size, un.shape
            G0, _, _ = s.first_residual()
            b = (G0 * w).ravel()
            Wd = np.repeat(w[:, 0], sh[1])
            Ad = {}
            for chord in ("fd", "jac"):
                key0 = "%g|%s" % (cfl, chord)
                if all(("%s|%s" % (key0, f)) in res["cells"] for f in FORMS):
                    continue
                if chord == "fd":
                    Ad[chord] = P.dense_op(lambda v: s.A(v / w) * w, n, sh)
                else:
                    Ad[chord] = Wd[:, None] * s.Adense() / Wd[None, :]
            for fname, (form, opts) in FORMS.items():
                opts = dict(opts, tau_cg=1e-10)
                if form in ("F1", "F2"):
                    opts["scalar"] = "lu"
                pr = None
                for chord in Ad:
                    key = "%g|%s|%s" % (cfl, chord, fname)
                    if key in res["cells"]:
                        continue
                    if pr is None:
                        t0 = time.time()
                        pr = s.make_prec(form, **opts)
                        Md = P.dense_op(lambda v: pr.apply(v / w) * w, n, sh)
                    AM = Ad[chord] @ Md
                    ev = np.linalg.eigvals(AM)
                    rec = {}
                    for tau in (st["tau_in"], 1e-3):
                        g = P.GCRO(lambda x: AM @ x, lambda y: y, 10, tau, 400, 400)
                        _, _, r = g.solve(b.copy(), P.Kept())
                        rec["%g" % tau] = [r["its"], r["status"]]
                    res["cells"][key] = {"cfl": cfl, "chord": chord, "form": fname, "label": pr.label, "dt": dt,
                                         "M_dt_rk3": dt / st["h_rk3"], "x_heat": dt * st["lambda_heat_max"],
                                         "minRe": float(ev.real.min()), "n_neg": int((ev.real < 0).sum()),
                                         "maxabs": float(np.abs(ev).max()), "maxImag": float(np.abs(ev.imag).max()),
                                         "gcro_dense_its": rec, "ws": ws.name}
                    print(name, key, "minRe %.3g nneg %d maxabs %.3g" % (ev.real.min(), (ev.real < 0).sum(), np.abs(ev).max()),
                          rec, flush=True)
                    json.dump(res, open(fn + ".tmp", "w"), indent=1)
                    os.replace(fn + ".tmp", fn)


if __name__ == "__main__":
    main()
