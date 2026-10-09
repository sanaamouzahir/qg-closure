"""E27 A2/A3: order of the 1D heat-only step with linear weights, rational (running) vs exact phi-weights, on a ladder
of |x|_max = dt |lambda(L)|_max in {2, 8, 34, 150, 600}.

Cases (1D periodic [0,1), N = 128, dx = 1/128, gamma = 5/3, R = 0.6, kappa = kap0 T^3; E13 PART_E definitions):
  ewave : entropy wave with conduction = E13 'spot': rho = 1 + 0.2 exp(-(d/0.05)^2), u = 0.3, p = 0.6 (Mach 0.3)
  hpulse: heated pulse = E13 'pulse': rho = 1, u = 0, p = 0.6 (1 + 0.5 exp(-(d/0.05)^2))
  kap0 per case such that |x|_max = 600 falls at acoustic CFL dt max(|u|+c)/dx = 0.5 (so the whole ladder is
  heat-stiff and acoustically mild: the question is the heat weights only).
dt(|x|) = |x| / |lambda(L_EE)|_max at the initial state.  h_RK3 = min(0.9 dx / max(|u|+c), 0.9 * 2.51 / |lambda|_max)
(E13 convention).  Start: u_0 = initial state, u_1 = fine RK3 (h_RK3/16) to dt (exact start); then n steps of the scheme.
Two readings per |x| (both at the same population, all 128 cells x 3 fields):
  ladder : n = 20 steps at dt (end time 21 dt, differs per rung)  -> slope of log err vs log dt over the ladder = p + 1
           (fixed step count: global err ~ n C dt^(p+1));  'order' column = slope - 1
  pair   : the same end time with 41 steps at dt/2 (from u_1 = u(dt/2))  -> order = log2(err(dt) / err(dt/2))  (classical global order at |x|)
Error: scheme norm |(u - u_ref) w|, w = production norm weights (1 / (max|u_0,f| sqrt(3N))), and E13 rel_err beside it.
Reference: classical RK4 with the same (linear-weight) f at h_RK3/32 (used; self-error vs h_RK3/16 reported); the
spec's SSP-RK3 at h_RK3/4 is computed and its error against the RK4 reference reported (it was too coarse at small |x|).
Usage: python a2_ladder.py <case> <wmode> [xs comma] [--tight] [--n 20]   ->  ../results/A2/<case>_<wmode>[_tight].json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e27_step1d as S27  # noqa: E402

SA, SE, EH = S27.SA, S27.SE, S27.EH
sys.path.insert(0, os.path.join(SA.E13C, "E"))
import problems as PB  # noqa: E402

E27 = S27.E27
RES = os.path.join(E27, "results", "A2")
os.makedirs(RES, exist_ok=True)
XS = (2.0, 8.0, 34.0, 150.0, 600.0)
CFL_AT_600 = 0.5
CASEMAP = {"ewave": "spot", "hpulse": "pulse"}


KCONST = {"on": False}
START = {"h_factor": 1.0 / 16.0}   # start interval: RK3 substeps of h_RK3 * h_factor (1/16 = exact start; 1 = as the 3D lane)


def install_kconst(Tc):
    """DIAGNOSTIC (attribution of the order loss): conductivity frozen to the constant kap0 Tc^3 (Tc = max T of the
    initial state), so the heat operator is linear in T (the kappa(T) nonlinearity over the step is removed; T(u) stays
    the gas law).  Patches euler1dh.kfaces and HeatJac (kappa' = 0) in this process only."""
    import numpy as _np
    EHm = EH
    def kfaces(T, kap0):
        tf = EHm.face_T(T)
        return kap0 * Tc ** 3 * _np.ones_like(T), _np.ones_like(T, dtype=bool), tf
    EHm.kfaces = kfaces
    init0 = EHm.HeatJac.__init__
    def init(self, U, dx, kap0):
        init0(self, U, dx, kap0)
        self.dkf = _np.zeros_like(self.T)
    EHm.HeatJac.__init__ = init
    KCONST.update(on=True, Tc=float(Tc))


def install_klin(Tc, rho0=1.0):
    """DIAGNOSTIC: LINEAR heat operator.  Constant conductivity (as install_kconst) AND a linear temperature
    T_lin = E / (rho0 c_v) in the heat term only (the Euler flux keeps the gas law), so H(u) = K u with K constant: the
    exact heat Jacobian L equals H at every state and N = f - L u is the flow part alone (no heat remainder)."""
    install_kconst(Tc)
    EHm = EH
    EHm.temperature = lambda U: U[2] / (rho0 * EHm.CV)
    EHm.dT_of = lambda U, v: v[2] / (rho0 * EHm.CV)
    init0 = EHm.HeatJac.__init__
    def init(self, U, dx, kap0):
        init0(self, U, dx, kap0)
        self.Dcv = rho0 * EHm.CV * _np_ones_like(U[0])
    import numpy as _np
    _np_ones_like = _np.ones_like
    EHm.HeatJac.__init__ = init
    KCONST.update(linear_T=True, rho0=rho0)


def build_case(case, N=128):
    U, Ubg, _, dx = PB._base(CASEMAP[case], N)
    sm = PB.smax(U)
    lm1 = PB.heat_lmax(U, dx, 1.0)
    dt600 = CFL_AT_600 * dx / sm
    kap0 = (600.0 / dt600) / lm1
    h_ac, h_heat, h_rk3, lm = PB.steps(U, dx, kap0)
    return {"case": case, "e13_name": CASEMAP[case], "N": N, "dx": dx, "U0": U, "kap0": float(kap0), "h_ac": h_ac,
            "h_heat": h_heat, "h_rk3": h_rk3, "lambda_max": lm, "smax": sm, "heat_ratio": h_ac / h_heat}


def rk3_to(u, T, h0, P):
    n = int(np.ceil(T / h0 - 1e-9)); h = T / n
    for _ in range(n):
        u = S27.rk3_lin(u, h, P["dx"], P["kap0"])
    return u, n


def rk4_to(u, T, h0, P):
    n = int(np.ceil(T / h0 - 1e-9)); h = T / n
    dx, k0 = P["dx"], P["kap0"]
    f = lambda V: EH.f_full(V, dx, k0, EH.linear5_left)
    for _ in range(n):
        k1 = f(u); k2 = f(u + 0.5 * h * k1); k3 = f(u + 0.5 * h * k2); k4 = f(u + h * k3)
        u = u + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return u, n


def ref_cache(P, T, tag):
    """Reference: classical RK4 with the same linear-weight f at h_RK3/16 (used) and h_RK3/32 (self-error), plus the
    spec's SSP-RK3 at h_RK3/4 for the record.  DEVIATION (declared): the spec's RK3 at h_RK3/4 had a self-error at the
    level of the scheme errors at |x| = 2-8 (results/A2/superseded_rk3ref), so the reference was upgraded."""
    fn = os.path.join(RES, "ref4_%s_%s.npz" % (P["case"], tag))
    if os.path.exists(fn):
        d = np.load(fn)
        if abs(float(d["T"]) - T) < 1e-14 * max(T, 1e-300):
            return d["u16"], d["u32"], d["rk3h4"]
    u16, _ = rk4_to(P["U0"].copy(), T, P["h_rk3"] / 16, P)
    u32, _ = rk4_to(P["U0"].copy(), T, P["h_rk3"] / 32, P)
    r3, _ = rk3_to(P["U0"].copy(), T, P["h_rk3"] / 4, P)
    tmp = fn + ".tmp%d.npz" % os.getpid()
    np.savez(tmp, u16=u16, u32=u32, rk3h4=r3, T=T)
    os.replace(tmp, fn)
    return u16, u32, r3


def errs(u, uref, w):
    return float(np.linalg.norm((u - uref) * w)), PB.rel_err(u, uref)


def march(P, dt, nsteps, wmode, tight):
    dx, k0 = P["dx"], P["kap0"]
    cfg = dict(SA.ADOPTED, tau_in=3e-2, wmode=wmode, recon="linear", tight=tight)
    u0 = P["U0"].copy()
    u1, _ = rk3_to(u0.copy(), dt, P["h_rk3"] * START["h_factor"], P)
    f = lambda V: EH.f_full(V, dx, k0, EH.linear5_left)
    hist = (None, u0, u1, None, f(u0), f(u1))
    rows = []
    status = "ok"
    t0 = time.perf_counter()
    fcalls = 0
    xm = []
    for k in range(nsteps):
        un2, un1, un, fn2, fn1, fn = hist
        st = S27.Step27(un, un1, fn, fn1, dt, dx, k0, cfg, un2=un2, fn2=fn2)
        u, fu, info = st.run(wall_limit=600.0)
        fcalls += info["cnt"]["f"]
        if hasattr(st, "xmax"):
            xm.append(st.xmax)
        rows.append({"k": k + 1, "status": info["status"], "stop": info["stop"], "passes": info["passes"],
                     "inner": info["inner_its"], "f": info["cnt"]["f"], "final_G": info["final_G_over_G0"],
                     "wall_s": info["wall_s"], "wbuild_s": st.t_wbuild})
        if info["status"] != "ok" or not np.all(np.isfinite(u)):
            status = "%s (%s) at step %d" % (info["status"], info["stop"], k + 1)
            if not np.all(np.isfinite(u)):
                break
        hist = (un1, un, u, fn1, fn, fu)
        print("  step %d/%d %s %s passes %d inner %s G %.1e %.1fs" % (k + 1, nsteps, info["status"], info["stop"],
              info["passes"], info["inner_its"], info["final_G_over_G0"] or -1, info["wall_s"]), flush=True)
    return hist[2], {"status": status, "steps": rows, "f_calls": fcalls, "wall_s": time.perf_counter() - t0,
                     "xmax_dense_per_step": xm,
                     "clauses": {c: sum(1 for r in rows if r["stop"] == c) for c in set(r["stop"] for r in rows)},
                     "passes_mean": float(np.mean([r["passes"] for r in rows])),
                     "failed_steps": sum(1 for r in rows if r["status"] != "ok")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case"); ap.add_argument("wmode"); ap.add_argument("xs", nargs="?", default=None)
    ap.add_argument("--tight", action="store_true"); ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--nopair", action="store_true")
    ap.add_argument("--kconst", action="store_true")
    ap.add_argument("--klin", action="store_true")
    ap.add_argument("--start3d", action="store_true")
    ap.add_argument("--fdc", type=float, default=None)
    a = ap.parse_args()
    SE.set_weights("B")
    if a.kconst:
        U0, _, _, _ = PB._base(CASEMAP[a.case], 128)
        install_kconst(float(EH.temperature(U0).max()))
    if a.klin:
        U0, _, _, _ = PB._base(CASEMAP[a.case], 128)
        install_klin(float((U0[2] / EH.CV).max()))
    if a.start3d:                              # DIAGNOSTIC: start interval as in 3D (RK3 at h_RK3, ceil(M) substeps)
        START["h_factor"] = 1.0
    if a.fdc is not None:                      # DIAGNOSTIC: FD step constant of every FD product (production 1e-7)
        SA.CS.EPS_C = float(a.fdc)
    P = build_case(a.case)
    xs = [float(v) for v in a.xs.split(",")] if a.xs else list(XS)
    tag = a.wmode + ("_tight" if a.tight else "") + ("" if a.n == 20 else "_n%d" % a.n) + ("_kconst" if a.kconst else "") + ("_klin" if a.klin else "") + ("_start3d" if a.start3d else "")         + ("" if a.fdc is None else "_fdc%g" % a.fdc)
    fn = os.path.join(RES, "%s_%s.json" % (a.case, tag))
    res = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "case": a.case, "wmode": a.wmode,
                                                          "tight": a.tight, "n": a.n, "cells": {}}
    res.update({k: P[k] for k in ("N", "dx", "kap0", "h_ac", "h_heat", "h_rk3", "lambda_max", "smax", "heat_ratio")})
    res["kconst"] = dict(KCONST)
    res["fd_eps_c"] = SA.CS.EPS_C
    res["start_h_factor"] = START["h_factor"]
    w = SE.CS.Norm(P["U0"]).w
    for X in xs:
        key = "%g" % X
        if key in res["cells"]:
            continue
        dt = X / P["lambda_max"]
        T = (a.n + 1) * dt
        u16, uref, r3 = ref_cache(P, T, "x%g_n%d%s%s" % (X, a.n, "_kconst" if a.kconst else "", "_klin" if a.klin else ""))
        cell = {"x": X, "dt": dt, "dt_over_hRK3": dt / P["h_rk3"], "acoustic_CFL": dt * P["smax"] / P["dx"], "T": T,
                "ref_selferr_rk4_h16_vs_h32": errs(u16, uref, w)[0], "rk3_h4_err_vs_ref": errs(r3, uref, w)[0]}
        u, info = march(P, dt, a.n, a.wmode, a.tight)
        cell["full"] = dict(info, err=errs(u, uref, w)[0], rel_err=errs(u, uref, w)[1])
        if not a.nopair:
            u2, info2 = march(P, dt / 2, 2 * a.n + 1, a.wmode, a.tight)   # same end time (n+1) dt: 2n+1 steps from u_1 = u(dt/2)
            cell["half"] = dict(info2, err=errs(u2, uref, w)[0], rel_err=errs(u2, uref, w)[1])
            e1, e2 = cell["full"]["err"], cell["half"]["err"]
            cell["order_pair"] = float(np.log2(e1 / e2)) if (e1 > 0 and e2 > 0) else None
        res["cells"][key] = cell
        json.dump(res, open(fn, "w"), indent=1, default=str)
        print(a.case, tag, "x", X, "dt %.3e (%.2f h_RK3, CFL %.3f)" % (dt, cell["dt_over_hRK3"], cell["acoustic_CFL"]),
              "err %.3e" % cell["full"]["err"], cell["full"]["status"],
              ("half %.3e order_pair %.2f" % (cell["half"]["err"], cell["order_pair"] or -9)) if "half" in cell else "",
              "ref_self %.1e (rk3/4 %.1e)" % (cell["ref_selferr_rk4_h16_vs_h32"], cell["rk3_h4_err_vs_ref"]), "passes %.2f" % cell["full"]["passes_mean"],
              "f %d" % cell["full"]["f_calls"], "%.0fs" % cell["full"]["wall_s"], flush=True)
    # ladder slopes (fixed step count)
    ks = sorted(res["cells"], key=float)
    sl = []
    for i in range(1, len(ks)):
        c0, c1 = res["cells"][ks[i - 1]], res["cells"][ks[i]]
        if c0["full"]["err"] > 0 and c1["full"]["err"] > 0:
            s = np.log(c1["full"]["err"] / c0["full"]["err"]) / np.log(c1["dt"] / c0["dt"])
            sl.append({"from_x": float(ks[i - 1]), "to_x": float(ks[i]), "slope": float(s), "order_slope_minus_1": float(s - 1)})
    res["ladder_slopes"] = sl
    json.dump(res, open(fn, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
