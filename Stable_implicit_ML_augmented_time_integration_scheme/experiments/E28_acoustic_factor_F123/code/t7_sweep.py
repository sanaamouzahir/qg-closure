"""E28 T7: T1-style isolated inner solve with the dissipation-matched L_ac (candidate (a)) vs the central-6 baseline.

Harness = T1's (code/t1_sweep.py protocol, e28_precond library imported read-only):
  case   : T1 state at u_n = SSP-RK3 (linear-weight f) over one step dt from U0 (u_{n-1} = U0); N = 128, dx = 1/128,
           gamma 5/3, R 0.6; one step (T = dt), no march; CFL = (c+|u|) dt/dx, also M x dt_RK3 and dt absolute.
  scheme : implicit-slope step (WeightSet), linear weights in f, chord A on FD products (c = 1e-7), G0 = first residual;
           ONE GCRO(10) solve of A delta = G0 from an empty kept space, production tau_in (3e-2 rest / 3e-3 flowing),
           inner cap 100 ('prod' column).
  forms  (each one named change from its parent):
    H            heat-only kappa' 6c (parent; its apply wall is the M^-1 cost unit)
    F1           baseline central-6 F1, scalar COCG to tau_S 1e-6 (T1 headline)
    F1a          F1 with candidate (a) L_ac (parent F1): mu^-1 by the two shifts, each by the EXACT F1(a) scalar
                 elimination (t7_ops.ShiftF1A, nested R^-1 by banded LU) with scalar GMRES + FFT conditioner to tau_S 1e-6
    F2           baseline central-6 F2 (T6 elimination, scalar GMRES to tau_S 1e-6; T1 headline)
    F2a          F2 with candidate (a) L_ac (parent F2): shifted solves by exact sparse LU of (B - rI) (labelled direct;
                 no variable-coefficient scalar elimination for F2(a), see report)
    F3ad-k2-F2   baseline spec F3 (A_lin with adiabatic central-6 Doppler B, k = 2, base F2)
    F3adA-k2-F2  parent F3ad-k2-F2, ONE change: B inside A_lin = candidate (a) at w = 0 (= frozen-coefficient J)
    F3adA-k2-F2a parent F3adA-k2-F2, ONE change: base F2 -> F2a
    F3ad-k2-F1   baseline spec F3 with base F1 (A_lin adiabatic at rest)
    F3adA-k2-F1  parent F3ad-k2-F1, ONE change: B inside A_lin = (a) at rest, w = 0
  why    : spec amendment item 2 (T7): iteration counts flat beyond CFL 12 with M^-1 cost within T1's bounds
           (<= 2x H for F1/F2, <= 4x H for F3).
  checks : iterations/status, Ritz extremes of the GCRO cycles; 30-step Arnoldi of A M^-1 for fixed forms at CFL 8/16/32;
           wall of one M^-1 application and its ratio to one H application (same cell, median of 3), counters.
Usage: python t7_sweep.py <state>[,...] [--forms ...] [--cfls ...]  -> results/T7/cells_<state>__<ws>.json (resumable)."""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e28_precond as P  # noqa: E402
import t6_f2_elim as T6  # noqa: E402
import t7_ops as O  # noqa: E402
import t0_symbols as T0  # noqa: E402

RES = os.path.join(os.path.dirname(HERE), "results", "T7")
os.makedirs(RES, exist_ok=True)
CFLS = (0.5, 1, 2, 4, 8, 12, 16, 24, 32)
TAU_S = 1e-6
FORMS = ("H", "F1", "F1a", "F2", "F2a", "F3ad-k2-F2", "F3adA-k2-F2", "F3adA-k2-F2a", "F3ad-k2-F1", "F3adA-k2-F1")
FIXED = ("F1", "F1a", "F2", "F2a")
ARNOLDI_CFLS = (8, 16, 32)


class ShiftedF1AAdapter:
    """e28_precond shifted-solve interface (solve(p, scalar, tol) -> (x, its)) on t7_ops.ShiftF1A with scalar GMRES +
    FFT inverse of S at mean coefficients (to tau_S)."""

    def __init__(self, co, r, cnt, tau):
        self.s = O.ShiftF1A(co, r)
        self.cnt, self.tau = cnt, tau
        N, dx, dt = co.N, co.dx, co.dt
        th = 2 * np.pi * np.fft.fftfreq(N)
        c = float(np.mean(co.ce))
        R = complex(r) + dt * c * T0.d6(th) / dx
        self.Sh = -R - (dt * c * T0.s6(th) / dx) ** 2 / R

    def cond(self, v):
        return np.fft.ifft(np.fft.fft(v) / self.Sh)

    def solve(self, p, scalar=None, tol=None):
        n0S, n0R = self.s.n_S, self.s.n_R
        q = np.asarray(p, complex)
        b = self.s.rhs(q)
        m, its, _ = T6._gmres(self.s.S, b, self.tau, self.cond, 30, 3000)
        x = self.s.back(q, m)
        self.cnt["shift"] += 1
        self.cnt["S"] += self.s.n_S - n0S
        self.cnt["R_inv"] = self.cnt.get("R_inv", 0) + self.s.n_R - n0R
        return x, its


def B_a(kind, w0=False):
    def fn(step):
        co = O.LacA(step.un, step.dt, step.dx, kind, step.ws, kap0=step.kap0, w=0.0 if w0 else None)
        return co.sparse()
    return fn


def make(s, fname):
    S6 = {"tau_S": TAU_S}
    s.cnt.setdefault("R_inv", 0)
    if fname == "H":
        return s.make_prec("H")
    if fname == "F1":
        return s.make_prec("F1", **S6)
    if fname == "F2":
        return s.make_prec("F2", **S6)
    if fname == "F1a":
        p = s.make_prec("F1", B_fn=B_a("F1"), **S6)
        co = O.LacA(s.un, s.dt, s.dx, "F1", s.ws, kap0=s.kap0)
        p.sh = [ShiftedF1AAdapter(co, r, s.cnt, TAU_S) for r in (p.r1, p.r2)]
        p.w_mean = float(np.mean(co.w))
        p.label = "F1(a)[elim+R^-1, GMRES-FFT %g]" % TAU_S
        return p
    if fname == "F2a":
        p = s.make_prec("F2", B_fn=B_a("F2"), **S6)
        p.w_mean = float(np.mean(O.LacA(s.un, s.dt, s.dx, "F2", s.ws, kap0=s.kap0).w))
        p.label = "F2(a)[direct LU]"
        return p
    if fname == "F3ad-k2-F2":
        return s.make_prec("F3", k=2, base="F2", alin_ac="dop_ad", **S6)
    if fname == "F3ad-k2-F1":
        return s.make_prec("F3", k=2, base="F1", alin_ac="ad", **S6)
    if fname == "F3adA-k2-F2":
        p = s.make_prec("F3", k=2, base="F2", alin_ac="dop_ad", **S6)
        p.Bm = B_a("F2", w0=True)(s)
        p.label = "F3adA-k2-" + p.inner.label
        return p
    if fname == "F3adA-k2-F1":
        p = s.make_prec("F3", k=2, base="F1", alin_ac="ad", **S6)
        p.Bm = B_a("F1", w0=True)(s)
        p.label = "F3adA-k2-" + p.inner.label
        return p
    if fname == "F3adA-k2-F2a":
        p = s.make_prec("F3", k=2, base="F2", B_fn=B_a("F2"), **S6)
        p.Bm = B_a("F2", w0=True)(s)
        p.label = "F3adA-k2-F2(a)[direct LU]"
        return p
    raise ValueError(fname)


def fx(v):
    return None if v is None else float(v)


COLS = {"prod": "G0 right side, production tau_in, cap 100",
        "rnd": "white-noise right side (all wavenumbers, fixed seed), tau 1e-3, cap 400: probes the grid-scale spectrum"}
RND_FORMS = ("F1", "F1a", "F2", "F2a", "F3ad-k2-F2", "F3adA-k2-F2", "F3adA-k2-F2a")


def run_cell(st, cfl, fname, ws, col="prod"):
    dt = P.dt_of_cfl(st, cfl)
    un1, un, _ = P.start_pair(st, dt)
    dx, k0 = st["dx"], st["kap0"]
    fn, fn1 = P.f_lin(un, dx, k0), P.f_lin(un1, dx, k0)
    s = P.Step28(un, un1, fn, fn1, dt, dx, k0, ws)
    G0, uP, F = s.first_residual()
    tau, cap = (st["tau_in"], 100) if col == "prod" else (1e-3, 400)
    if col == "rnd":
        G0 = np.random.default_rng(7).standard_normal(G0.shape) / s.w
    s.cnt.setdefault("R_inv", 0)
    tb = time.perf_counter()
    prec = make(s, fname)
    t_build = time.perf_counter() - tb
    d, rec = s.inner_solve(prec, tau, cap=cap, b=G0)
    tf = []
    for _ in range(5):
        t0 = time.perf_counter(); P.f_lin(un, dx, k0); tf.append(time.perf_counter() - t0)
    t_f = float(np.median(tf))
    out = {"state": st["name"], "cfl": cfl, "form": fname, "col": col, "label": prec.label, "tau": tau, "cap": cap, "dt": dt,
           "M_dt_rk3": dt / st["h_rk3"], "dx": dx, "x_heat": dt * st["lambda_heat_max"], "ws": ws.name,
           "its": rec["its"], "status": rec["status"], "final_rel": fx(rec["final_rel"]), "true_rel": rec["true_rel"],
           "ritz_all": P.ritz_extremes(rec["ritz"]), "harm_ritz_all": P.ritz_extremes(rec["harm_ritz"]),
           "solve_wall_s": rec["wall_s"], "solve_cnt": rec["cnt"], "build_wall_s": t_build, "t_f": t_f,
           "w_mean": getattr(prec, "w_mean", None) if prec.form != "F3" else getattr(prec.inner, "w_mean", None)}
    if prec.n_apply:
        out["minv_n_apply"] = prec.n_apply
        out["minv_wall_per_apply_s"] = prec.m_wall / prec.n_apply
        out["minv_wall_per_apply_f"] = prec.m_wall / prec.n_apply / t_f
        out["minv_cnt_per_apply"] = {k: v / prec.n_apply for k, v in prec.m_cnt.items() if v}
    if fname != "H" and k0 > 0 and col == "prod":
        h = s.make_prec("H")
        th = []
        for _ in range(3):
            t0 = time.perf_counter(); h.apply(G0); th.append(time.perf_counter() - t0)
        out["H_wall_per_apply_s"] = float(np.median(th))
        if prec.n_apply:
            out["minv_over_H"] = out["minv_wall_per_apply_s"] / out["H_wall_per_apply_s"]
    sp_ = prec if prec.form != "F3" else prec.inner
    if sp_.S_its:
        out["scalar_its_per_shift_mean"] = float(np.mean([a for t in sp_.S_its for a in t]))
    if col == "prod" and fname in FIXED and cfl in ARNOLDI_CFLS:
        w = s.w
        rz, hz, k = P.arnoldi_ritz(lambda z: s.A(z / w) * w, lambda v: prec.apply(v / w) * w, G0 * w, m=30)
        out["arnoldi30_ritz"] = P.ritz_extremes([rz])
        out["arnoldi30_harm_ritz"] = P.ritz_extremes([hz])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("states")
    ap.add_argument("--forms", default=",".join(FORMS))
    ap.add_argument("--cfls", default=",".join("%g" % c for c in CFLS))
    ap.add_argument("--cols", default="prod,rnd")
    a = ap.parse_args()
    ws = P.get_ws()
    for name in a.states.split(","):
        st = P.build_state(name)
        fn = os.path.join(RES, "cells_%s__%s.json" % (name, ws.name))
        res = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "state": name, "desc": st["desc"],
                                                                "ws": ws.name, "cells": {}}
        res.update({"dx": st["dx"], "N": st["N"], "kap0": st["kap0"], "heat_ratio": st["heat_ratio"], "mach": st["mach"],
                    "smax": st["smax"], "h_rk3": st["h_rk3"], "h_ac": st["h_ac"], "tau_in": st["tau_in"]})
        for cfl in [float(c) for c in a.cfls.split(",")]:
          for col in a.cols.split(","):
            for fname in a.forms.split(","):
                if col == "rnd" and fname not in RND_FORMS:
                    continue
                key = "%g|%s|%s" % (cfl, fname, col)
                if key in res["cells"]:
                    continue
                t0 = time.time()
                try:
                    r = run_cell(st, cfl, fname, ws, col)
                except Exception as e:                      # a failure is a result: record it
                    r = {"state": name, "cfl": cfl, "form": fname, "error": repr(e)}
                r["cell_wall_s"] = time.time() - t0
                res["cells"][key] = r
                json.dump(res, open(fn + ".tmp", "w"), indent=1, default=str)
                os.replace(fn + ".tmp", fn)
                print(name, key, r.get("its"), r.get("status"), "Minv/H %s" % r.get("minv_over_H"),
                      "%.1fs" % r["cell_wall_s"], r.get("error", ""), flush=True)


if __name__ == "__main__":
    main()
