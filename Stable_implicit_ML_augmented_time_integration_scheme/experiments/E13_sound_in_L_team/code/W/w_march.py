"""PART_C C1, 1D marches: limits of a weight set in moving gas with L = L_ac at rest (or another operator).
Step: the sound-in-L step (digest 'Solver steps'), G with WENO5-Z weights frozen at u_n, floored norm (momentum scale
max(max|m|, 1)), production caps (10 passes / 100 inner its), tau_in 1e-3, tau_cg 1e-3, tau_P 1e-3, stop rule S0
(1e-6 or 10 x floor; counted separately).  20 steps per cell, per-cell wall limit.
Cells: sound wave n = 16 cells per wavelength, N = 64, amplitude 1e-4, travelling against (-1) and with (+1) a uniform
flow at Mach 0.1 / 0.3 / 0.5 / 0.7; y on a coarse grid until 2 consecutive failures, then bisection (3 levels)
between the last pass and the first failure.  Entropy spot (amplitude 0.2, N = 128) at convective CFL
0.5 / 1 / 1.5 / 2 / 3 / 4 for each Mach.
Pass = 20 finite steps, no capped step, wave ratio within 2% of the linear prediction (companion, WENO5-Z FD symbols).
For the last pass and the first failure of every sweep: dense spectrum of the preconditioned chord operator
A M^-1 (exact M, scaled as FGMRES sees it) at the step-0 state: min Re, number of eigenvalues with Re < 0.
Usage: python c1_march.py <weights B|relaxed|file.json> <tag> [machs] [dirs] [what=waves,spots] [operator: none|euler_sne|acmean_sne|euler_sne_tol0.1 ...] [y grid comma]"""
import json
import sys
import time

import numpy as np

import wc_common as C

YGRID = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0]
WALL = 150


def dense_AM(Step, un, un1, dt, dx, mfloor=1.0, op_factory=None):
    """Dense matrix of the scaled preconditioned chord operator x -> A(M^-1(x/w)) w at the state u_n."""
    S = C.make_step(Step, op_factory)
    fn1, fn = C.EU.f_euler(un1, dx), C.EU.f_euler(un, dx)
    s = S(un, un1, fn, fn1, dt, dx, mfloor=mfloor)
    n = un.size
    g = C.B.GAMMA_W * dt
    if hasattr(s.ac, "full_matrix"):
        F = s.ac.full_matrix(g)
        F = F.toarray() if hasattr(F, "toarray") else np.asarray(F)
    else:
        F = np.zeros((n, n))
        for j in range(n):
            e = np.zeros(n); e[j] = 1.0
            v = e.reshape(un.shape)
            F[:, j] = (v - g * s.L(v)).ravel()
    Minv = np.linalg.matrix_power(np.linalg.inv(F), 5)
    w = np.repeat(s.norm.w[:, 0], un.shape[1])
    Mat = np.zeros((n, n))
    s.wG = C.SF.weights_at(un)
    for j in range(n):
        e = np.zeros(n); e[j] = 1.0
        z = (Minv @ (e / w)).reshape(un.shape)
        Mat[:, j] = s.A(z).ravel() * w
    lam = np.linalg.eigvals(Mat)
    return {"min_Re": float(lam.real.min()), "n_Re_neg": int(np.sum(lam.real < 0)), "max_abs": float(np.abs(lam).max())}


def wave_states(y, Mach, direction, n_per=16, N=64, amp=1e-4):
    dx = 1.0 / N
    dt = y / C.s6_of(n_per) * dx
    return (C.wave_state(N, dx, 0.0, Mach, direction, amp, n_per), C.wave_state(N, dx, -dt, Mach, direction, amp, n_per),
            dt, dx)


def run_cell(Step, y, Ma, d, op_factory=None):
    try:
        o = C.march_wave(Step, y, Mach=Ma, direction=d, wall=WALL, op_factory=op_factory)
    except Exception as ex:
        o = {"y": y, "status": "error %r" % ex, "PASS": False}
    o.pop("ratios", None); o.pop("pred_ratios", None)
    return o


def sweep(Step, Ma, d, op_factory=None):
    cells, nfail, lastpass, firstfail = {}, 0, None, None
    for y in YGRID:
        o = run_cell(Step, y, Ma, d, op_factory)
        cells[str(y)] = o
        print("  wave Ma %.2f %s y %.3g %s %s ratio %s pred %s its %s capped %s stops %s" % (
            Ma, "against" if d < 0 else "with", y, o["status"], "PASS" if o["PASS"] else "fail", o.get("ratio_mean"),
            o.get("pred_ratio_mean"), o.get("inner_its_per_pass_mean"), o.get("capped_steps"), o.get("stops")), flush=True)
        if o["PASS"]:
            nfail = 0
            if firstfail is None:
                lastpass = y
        else:
            nfail += 1
            if firstfail is None:
                firstfail = y
            if nfail >= 2:
                break
    if lastpass is not None and firstfail is not None:
        lo, hi = lastpass, firstfail
        for _ in range(3):
            mid = round(0.5 * (lo + hi), 4)
            o = run_cell(Step, mid, Ma, d, op_factory)
            cells[str(mid)] = o
            print("  bisect y %.4g %s %s" % (mid, o["status"], "PASS" if o["PASS"] else "fail"), flush=True)
            if o["PASS"]:
                lo = mid
            else:
                hi = mid
        lastpass, firstfail = lo, hi
    diag = {}
    for lab, yy in (("last_pass", lastpass), ("first_fail", firstfail)):
        if yy is None:
            continue
        try:
            un, un1, dt, dx = wave_states(yy, Ma, d)
            diag[lab] = dict(y=yy, **dense_AM(Step, un, un1, dt, dx, op_factory=op_factory))
        except Exception as ex:
            diag[lab] = {"y": yy, "error": repr(ex)}
    s6 = C.s6_of(16)
    return {"cells": cells, "y_last_pass": lastpass, "y_first_fail": firstfail,
            "CFLac_last_pass": lastpass / s6 if lastpass else None,
            "CFLac_first_fail": firstfail / s6 if firstfail else None, "dense_AMinv": diag}


def main(ws, tag, machs, dirs, what, op_factory=None, Step=None):
    C.set_weights(ws if ws in ("B", "relaxed") else json.load(open(ws)))
    Step = Step or C.step_frozen_un()
    fn = "c1_march_%s.json" % tag
    out = json.load(open(C.os.path.join(C.RES, fn))) if C.os.path.exists(C.os.path.join(C.RES, fn)) else {
        "doc": __doc__, "weights": C.CURRENT["name"], "waves": {}, "spots": {}}
    T0 = time.time()
    if "waves" in what:
        for Ma in machs:
            for d in dirs:
                key = "Mach%.2f_%s" % (Ma, "against" if d < 0 else "with")
                if key in out["waves"]:
                    continue
                print(key, flush=True)
                out["waves"][key] = sweep(Step, Ma, d, op_factory)
                print(key, "last pass y", out["waves"][key]["y_last_pass"], "first fail", out["waves"][key]["y_first_fail"],
                      out["waves"][key]["dense_AMinv"], round(time.time() - T0), flush=True)
                C.dump(fn, out)
    if "spots" in what:
        for Ma in machs:
            key = "Mach%.2f" % Ma
            out["spots"].setdefault(key, {})
            nfail = 0
            for cc in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
                if str(cc) in out["spots"][key]:
                    continue
                try:
                    o = C.march_spot(Step, cc, Mach=Ma, wall=WALL, op_factory=op_factory)
                except Exception as ex:
                    o = {"status": "error %r" % ex, "PASS": False}
                out["spots"][key][str(cc)] = o
                print("  spot Ma %.2f c %.2g %s %s its %s capped %s stops %s rho_err %s" % (
                    Ma, cc, o["status"], "PASS" if o["PASS"] else "fail", o.get("inner_its_per_pass_mean"),
                    o.get("capped_steps"), o.get("stops"), o.get("rho_err_rel")), flush=True)
                C.dump(fn, out)
                nfail = 0 if o["PASS"] else nfail + 1
                if nfail >= 2:
                    break
    out["wall_s_last_run"] = time.time() - T0
    C.dump(fn, out)
    C.set_weights("B")


if __name__ == "__main__":
    ws, tag = sys.argv[1], sys.argv[2]
    machs = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0.1, 0.3, 0.5, 0.7]
    dirs = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [-1, 1]
    what = sys.argv[5].split(",") if len(sys.argv) > 5 else ["waves", "spots"]
    if len(sys.argv) > 7:
        YGRID[:] = [float(v) for v in sys.argv[7].split(",")]
    opf = None
    if len(sys.argv) > 6 and sys.argv[6] != "none":
        import c_ops_step as OS
        opf = OS.factory(sys.argv[6])
    main(ws, tag, machs, dirs, what, op_factory=opf)
