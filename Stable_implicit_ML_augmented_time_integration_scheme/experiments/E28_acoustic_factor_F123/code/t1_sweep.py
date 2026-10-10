"""E28 T1: the isolated inner solve on real 1D states (resumable sweep).

What it runs: for each state (e28_precond.STATE_NAMES), acoustic CFL (c+|u|) in CFLS, preconditioner form in FORMS and
tolerance column ('prod' = production tau_in (3e-2 at rest, 3e-3 flowing) with the production inner cap 100; 'fix'
= fixed tau 1e-3 with cap 400, for comparison with E18's dense table): ONE GCRO(10) solve of A delta = G0 from an
empty kept space (= production pass 1), where
  case   : the state at u_n = SSP-RK3 (linear-weight f) over one step dt from U0 (u_{n-1} = U0); N = 128, dx = 1/128,
           gamma = 5/3, R = 0.6; one step (T = dt), no march;
  scheme : the adopted implicit-slope step (WeightSet ws), LINEAR weights (omega_k = d_k) in f, L = exact heat Jacobian
           at u_n, chord A frozen at u_n on FD products of the linear-weight f (c = 1e-7), G0 = first residual at the
           exact-L SBDF2 predictor (tau_P 1e-3); Krylov GCRO(10) (kept space, item 2 off; flexible);
  forms  : H; F1 / F2 (scalar shifted solves: F1 Jacobi-COCG, F2 T6 elimination + GMRES, both to tau_S 1e-6: the
           headline after run 1 showed tau_S 1e-3 degrades the outer count, LOG) and F1-S3 / F2-S3 (tau_S 1e-3: one
           named change); run-1 cells F1-exS / F2-exS (exact scalar solves) are kept where they exist;
           H-exH / F1-exH (heat CG to 1e-10 instead of 1e-3: isolates the inexact heat block, diagnostic);
           F3k{1,2,3}-F1/F2 (heat-consistent B in A_lin, spec arm); F3ad-k{1,2,3}-F1/F2 (ADIABATIC B in A_lin,
           coordinator ruling: one named change); controls F1-ad, F1-iso, F1-rev, F2-ad, F2-iso; ALIN / ALINad =
           A_lin^-1 by dense LU (verification ceilings, heat-consistent at rest / adiabatic Doppler B).
           The 'fix' column runs only FIX_FORMS.
  why    : spec T1 - does each form keep the inner iteration count flat in CFL (to 8 at rest, to 4 against flow at
           Mach 0.3) at an M^-1 cost <= 2x heat-only (F1/F2), <= 4x (F3)?
  checks : iterations, Ritz extremes (GCRO cycle Hessenbergs; plus a 30-step plain Arnoldi of A M^-1 from G0 for
           the fixed forms in the 'prod' column), wall and counted cost of one M^-1 application (f units, measured),
           COCG iterations per shifted solve, mean blend weight w.
Each cell header records dt (CFL, M x dt_RK3, absolute), dx, x_heat = dt |lambda_heat|max, ws.name.
Usage: python t1_sweep.py <state>[,<state>...] [--forms ...] [--cfls ...] [--cols prod,fix]
Results: results/T1/cells_<state>__<ws>.json (dict keyed 'cfl|form|col'; resumable: done cells are skipped)."""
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
os.makedirs(RES, exist_ok=True)
CFLS = (0.5, 1, 2, 3, 4, 6, 8, 12, 16)
S6 = {"tau_S": 1e-6}
FORMS = {
    "H": ("H", {}),
    "H-exH": ("H", {"tau_cg": 1e-10}),
    "F1": ("F1", dict(S6)),
    "F2": ("F2", dict(S6)),
    "F1-S3": ("F1", {"tau_S": 1e-3}),
    "F2-S3": ("F2", {"tau_S": 1e-3}),
    "F1-exH": ("F1", dict(S6, tau_cg=1e-10)),
    "F3k1-F1": ("F3", dict(S6, k=1, base="F1")),
    "F3k2-F1": ("F3", dict(S6, k=2, base="F1")),
    "F3k3-F1": ("F3", dict(S6, k=3, base="F1")),
    "F3k1-F2": ("F3", dict(S6, k=1, base="F2")),
    "F3k2-F2": ("F3", dict(S6, k=2, base="F2")),
    "F3k3-F2": ("F3", dict(S6, k=3, base="F2")),
    "F3ad-k1-F1": ("F3", dict(S6, k=1, base="F1", alin_ac="ad")),
    "F3ad-k2-F1": ("F3", dict(S6, k=2, base="F1", alin_ac="ad")),
    "F3ad-k3-F1": ("F3", dict(S6, k=3, base="F1", alin_ac="ad")),
    "F3ad-k1-F2": ("F3", dict(S6, k=1, base="F2", alin_ac="dop_ad")),
    "F3ad-k2-F2": ("F3", dict(S6, k=2, base="F2", alin_ac="dop_ad")),
    "F3ad-k3-F2": ("F3", dict(S6, k=3, base="F2", alin_ac="dop_ad")),
    "F1-ad": ("F1", dict(S6, ac="ad")),
    "F1-iso": ("F1", dict(S6, ac="iso")),
    "F1-rev": ("F1", dict(S6, order="rev")),
    "F2-ad": ("F2", dict(S6, ac="dop_ad")),
    "F2-iso": ("F2", dict(S6, ac="dop_iso")),
    "F2-exH": ("F2", dict(S6, tau_cg=1e-10)),
    "F3ad-k2-F1-exH": ("F3", dict(S6, k=2, base="F1", alin_ac="ad", tau_cg=1e-10)),
    "F3ad-k2-F2-exH": ("F3", dict(S6, k=2, base="F2", alin_ac="dop_ad", tau_cg=1e-10)),
    "ALIN": ("ALIN", {"ac": "hc"}),
    "ALINad": ("ALIN", {"ac": "dop_ad"}),
}
OLD_ONLY = ("F1-exS", "F2-exS")       # run 1 only (exact scalar solves; equal counts to tau_S 1e-6 where both exist)
ARNOLDI_FORMS = ("H", "F1", "F2", "ALIN", "ALINad")
FIX_FORMS = ("H", "F1", "F2", "F3k2-F1", "F3k2-F2", "F3ad-k2-F1", "F3ad-k2-F2", "ALIN")
_CACHE = {}
COLS = {"prod": (None, 100), "fix": (1e-3, 400), "prodT": (None, 100), "fixT": (1e-3, 400)}
# 'prodT' / 'fixT' (DIAGNOSTIC, run only where the plain column falsely converged): the same solve with the GCRO
# convergence claim verified by the true residual b - A delta and continued from it on mismatch (the kept space
# drifts from A U = C on heated chords: FD-product non-additivity x ill-conditioned R, see LOG / T3).


def fx(v):
    return None if v is None else float(v)


def run_cell(st, cfl, fname, col, ws, uc):
    form, opts = FORMS[fname]
    dt = P.dt_of_cfl(st, cfl)
    dx, k0 = st["dx"], st["kap0"]
    key = (st["name"], float(cfl), ws.name)
    if key not in _CACHE:                     # the state, history and G0 are identical for every form at this cell
        _CACHE.clear()
        un1, un, nstart = P.start_pair(st, dt)
        fn, fn1 = P.f_lin(un, dx, k0), P.f_lin(un1, dx, k0)
        s0 = P.Step28(un, un1, fn, fn1, dt, dx, k0, ws)
        G0, uP, F = s0.first_residual()
        _CACHE[key] = (un1, un, fn, fn1, G0, uP)
    un1, un, fn, fn1, G0, uP = _CACHE[key]
    s = P.Step28(un, un1, fn, fn1, dt, dx, k0, ws)
    tau, cap = COLS[col]
    tau = st["tau_in"] if tau is None else tau
    tb = time.perf_counter()
    prec = s.make_prec(form, **opts)
    t_build = time.perf_counter() - tb
    d, rec = s.inner_solve(prec, tau, cap=cap, b=G0, true_check=col.endswith("T"))
    ritz_all = P.ritz_extremes(rec["ritz"])
    hritz_all = P.ritz_extremes(rec["harm_ritz"])
    ritz_c1 = P.ritz_extremes(rec["ritz"][:1])
    out = {"state": st["name"], "cfl": cfl, "form": fname, "label": prec.label, "col": col, "tau": tau, "cap": cap,
           "dt": dt, "M_dt_rk3": dt / st["h_rk3"], "dx": dx, "x_heat": dt * st["lambda_heat_max"],
           "cfl_c_alone": dt * np.sqrt(P.GAS_GAMMA * 0.6) / dx, "ws": ws.name,
           "its": rec["its"], "status": rec["status"], "cycles": rec["cycles"], "final_rel": fx(rec["final_rel"]),
           "true_rel": rec["true_rel"], "G0_norm": float(s.norm(G0)), "true_restarts": rec.get("true_restarts", 0),
           "true_checks": rec.get("true_checks"),
           "ritz_all": ritz_all, "harm_ritz_all": hritz_all, "ritz_cycle1": ritz_c1,
           "w_mean": getattr(prec, "w_mean", None) if form != "F3" else getattr(prec.inner, "w_mean", None),
           "f2_route": prec.f2_route_used if form != "F3" else prec.inner.f2_route_used,
           "solve_wall_s": rec["wall_s"], "solve_cnt": rec["cnt"], "solve_tim": rec["tim"], "build_wall_s": t_build}
    if prec.n_apply:
        mc = {k: v / prec.n_apply for k, v in prec.m_cnt.items() if v}
        out["minv_n_apply"] = prec.n_apply
        out["minv_cnt_per_apply"] = mc
        out["minv_wall_per_apply_s"] = prec.m_wall / prec.n_apply
        out["minv_wall_per_apply_f"] = prec.m_wall / prec.n_apply / uc["t_f"]
        out["minv_counted_per_apply_f"] = P.counted_cost(mc, uc)
    sp = prec if form != "F3" else prec.inner
    if sp.S_its:
        out["cocg_its_per_shift_mean"] = float(np.mean([a for t in sp.S_its for a in t]))
    out["cocg_breakdowns"] = s.cnt.get("cocg_breakdown", 0)
    if col == "prod" and fname in ARNOLDI_FORMS:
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
    ap.add_argument("--cols", default="prod,fix")
    ap.add_argument("--part", default=None, help="write to cells_<state>__<ws>__<part>.json (parallel CFL slices; "
                    "cells done in any part file of the state are skipped; t1_tables merges the parts)")
    a = ap.parse_args()
    ws = P.get_ws()
    for name in a.states.split(","):
        st = P.build_state(name)
        fn = os.path.join(RES, "cells_%s__%s%s.json" % (name, ws.name, "" if a.part is None else "__" + a.part))
        done_elsewhere = set()
        allcells = {}
        import glob as _g
        for other in _g.glob(os.path.join(RES, "cells_%s__%s*.json" % (name, ws.name))):
            if os.path.abspath(other) != os.path.abspath(fn):
                try:
                    oc = json.load(open(other))["cells"]
                    done_elsewhere |= set(oc)
                    allcells.update(oc)
                except Exception:
                    pass
        res = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "state": name, "desc": st["desc"],
                                                                "ws": ws.name, "cells": {}}
        uc = P.unit_costs(st)
        res.setdefault("unit_costs", []).append(uc)
        res.update({"dx": st["dx"], "N": st["N"], "kap0": st["kap0"], "heat_ratio": st["heat_ratio"], "mach": st["mach"],
                    "smax": st["smax"], "h_rk3": st["h_rk3"], "h_ac": st["h_ac"], "h_heat": st["h_heat"],
                    "lambda_heat_max": st["lambda_heat_max"], "tau_in": st["tau_in"]})
        for cfl in [float(c) for c in a.cfls.split(",")]:
            for col in a.cols.split(","):
                for fname in a.forms.split(","):
                    if col == "fix" and fname not in FIX_FORMS:
                        continue
                    if col.endswith("T"):                 # only where the plain column falsely converged
                        pk = "%g|%s|%s" % (cfl, fname, col[:-1])
                        pc = res["cells"].get(pk) or allcells.get(pk)
                        if not pc or "error" in pc or pc.get("status") != "ok" or pc["true_rel"] <= 1.5 * pc["tau"]:
                            continue
                    key = "%g|%s|%s" % (cfl, fname, col)
                    if key in res["cells"] or key in done_elsewhere:
                        continue
                    t0 = time.time()
                    try:
                        r = run_cell(st, cfl, fname, col, ws, uc)
                    except Exception as e:                      # a failure is a result: record it
                        r = {"state": name, "cfl": cfl, "form": fname, "col": col, "error": repr(e)}
                    r["cell_wall_s"] = time.time() - t0
                    res["cells"][key] = r
                    json.dump(res, open(fn + ".tmp", "w"), indent=1, default=str)
                    os.replace(fn + ".tmp", fn)
                    print(name, key, r.get("its"), r.get("status"), "minRe %.3g" % (r.get("ritz_all", {}).get("minRe") or np.nan),
                          "Minv %.2f f" % (r.get("minv_wall_per_apply_f") or np.nan), "%.1fs" % r["cell_wall_s"],
                          r.get("error", ""), flush=True)


if __name__ == "__main__":
    main()
