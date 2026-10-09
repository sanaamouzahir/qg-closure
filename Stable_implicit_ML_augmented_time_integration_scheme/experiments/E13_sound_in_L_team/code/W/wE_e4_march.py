"""PART_W copy of PART_E code/E/e4_march.py (sha a61c0144...): arm SxW, outputs to results/W, PART_E refs read-only.
E13 PART_E tasks E2-E4: marches of a fixed end time, Delta t sweep, for every arm and baseline.
Usage: python e4_march.py <problem> <arm> [M list]      (M = Delta t / h_RK3; default = geometric sweep)
Arms (cfg = stepE dicts; one change at a time from the named parent):
  H     heat-only production step (option B, full residual, production norm, MHeat, energy-row predictor)
  Hx    H with the EXACT heat factor in M (energy-row reduction incl. rho/m coupling and kappa', FGMRES + frozen-kappa CG)
  Hxfz  Hx with the frozen-at-u_n residual (ablation: residual)
  Hxfl  Hx with the floored norm (ablation: norm)
  S     sound-in-L step as specified (relaxed, frozen at u_n, floored norm, lac1d elimination 'sym' heat, full3 predictor)
  Sx    S with the EXACT sound-in-L factor in M (3-field FGMRES on I - g(L_ac + L_heat exact), elimination-preconditioned)
  SxB   Sx with option B weights (ablation: weights; gas at rest only)
  rk3   SSP-RK3 at h_RK3 (full f)
  split RK3 on the flow (f without heat) at the acoustic step 0.9 dx / max(|u| + c) + Strang SDIRK2 conduction on the
        internal energy (rho, m and kappa frozen per substep, energy-row Jacobi-CG to 1e-6)  (E11 FULL_REPORT 0.5)
Stop rule: USER RULING 2026-10-07 (code/tools/stop_rule.RulingRule), failed step ends the march.
History: u_0 = initial state, u_1 = RK3 over Delta t with substeps <= h_RK3/2; the march runs from t = Delta t to T_end.
Reference: RK3 at h_RK3/2 to T_end (self-error = |RK3(h_RK3) - RK3(h_RK3/2)|), cached in results/E/ref_<problem>.npz.
Stable (largest-stable-Delta-t definition, fixed once for all problems): the march reaches T_end finite, no step failed by
the stop rule, no capped step, and the end error (problems.rel_err, all cells) <= ERR_BOUND = 0.1.
Checkpoint after every cell to results/E/march_<problem>_<arm>.json."""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wE_stepE as SE  # noqa: E402
import wE_problems as PB  # noqa: E402

EH, LA = SE.EH, SE.LA
RES = os.path.abspath(os.path.join(HERE, "..", "..", "results", "E"))     # read-only here: ref_*.npz, timing_N128.json
RESW = os.path.abspath(os.path.join(HERE, "..", "..", "results", "W"))    # PART_W outputs
ERR_BOUND = 0.1
CELL_WALL = float(os.environ.get("E13_CELL_WALL", "1200"))
TEND = {"wave": 0.25, "heater": 0.2, "spot": 0.5, "pulse": 0.25}   # heater 0.4 -> 0.2 after the 2026-10-08 restart (45-min slot holds)
ARMS = {
    "H": dict(SE.HEATONLY), "Hx": dict(SE.HEATONLY, M="heat_x"), "Hxfz": dict(SE.HEATONLY, M="heat_x", resid="frozen_un"),
    "Hxfl": dict(SE.HEATONLY, M="heat_x", norm="floor"),
    "S": dict(SE.SIL), "Sx": dict(SE.SIL, M="elim_x"), "SxB": dict(SE.SIL, M="elim_x", weights="B"),
    # DIAGNOSTIC arms (2026-10-08): L and M built at the INITIAL state for the whole march (not rebuilt at u_n)
    "SxL0": dict(SE.SIL, M="elim_x", L_at="u0"), "HxL0": dict(SE.HEATONLY, M="heat_x", L_at="u0"),
    # PART_C steady-state-preserving (q == 0) weights, L rebuilt at u_n (one change from S / Sx)
    "Sq0": dict(SE.SIL, weights="q0"), "Sxq0": dict(SE.SIL, M="elim_x", weights="q0"),
    # PART_W: Sx with the weight set from env W_SET (one change from Sx / Sxq0: the weights)
    "SxW": dict(SE.SIL, M="elim_x", weights="W")}
OPS = ("f", "wcap", "Lh", "LEE", "Lac", "Sh", "Sel", "elim")


def tf_now(P):
    U, dx, k0 = P["U0"], P["dx"], P["kap0"]
    t0 = time.perf_counter()
    for _ in range(100):
        EH.f_full(U, dx, k0)
    return (time.perf_counter() - t0) / 100


def ratios(name):
    p = os.path.join(RES, "timing_N128.json")
    return json.load(open(p))["rows"][name]["ratio_to_f"]


def reference(P):
    fn = os.path.join(RES, "ref_%s.npz" % P["name"])
    if os.path.exists(fn):
        d = np.load(fn)
        return d["u"], float(d["self_err"])
    T = TEND[P["name"]]
    out = []
    for h0 in (P["h_rk3"], 0.5 * P["h_rk3"]):
        n = int(np.ceil(T / h0)); h = T / n
        u = P["U0"].copy()
        for _ in range(n):
            u = EH.rk3_full(u, h, P["dx"], P["kap0"])
        out.append(u)
    se = PB.rel_err(out[0], out[1])
    np.savez(fn, u=out[1], u_hrk3=out[0], self_err=se)
    return out[1], se


def rk3_sub(u, dt, P):
    ns = max(1, int(np.ceil(dt / (0.5 * P["h_rk3"]))))
    for _ in range(ns):
        u = EH.rk3_full(u, dt / ns, P["dx"], P["kap0"])
    return u, 3 * ns


def run_rk3(P, uref, hmul=1.0):
    T = TEND[P["name"]]
    n = int(np.ceil(T / (hmul * P["h_rk3"]))); h = T / n
    u = P["U0"].copy()
    t0 = time.perf_counter()
    fin = True
    for _ in range(n):
        u = EH.rk3_full(u, h, P["dx"], P["kap0"])
        if not np.all(np.isfinite(u)):
            fin = False
            break
    wall = time.perf_counter() - t0
    tf = tf_now(P)
    return {"arm": "rk3", "M": hmul, "dt": h, "n_steps": n, "status": "ok" if fin else "nonfinite",
            "err": PB.rel_err(u, uref) if fin else None, "cost_counted": 3.0 * n, "cost_wall": wall / tf,
            "cost_counted_per_time": 3.0 * n / T, "cost_wall_per_time": wall / tf / T, "t_f_s": tf}


def run_split(P, uref):
    """E11 0.5 mirrored: conduction(dt/2) - RK3 flow(dt) - conduction(dt/2); counts flow f + Lk (its + 1 per CG solve)."""
    T, dx, k0 = TEND[P["name"]], P["dx"], P["kap0"]
    gs = 1.0 - 1.0 / np.sqrt(2.0)
    n_f, n_lk, cg = [0], [0], []

    def cgsolve(D, kf, g, b, tol=1e-6):
        dK = LA.diagLk(kf, dx)
        dS = D - g * dK

        def S(y):
            n_lk[0] += 1
            return D * y - g * LA.Lk(kf, y, dx)
        y = np.zeros_like(b); r = b - S(y); z = r / dS; p = z.copy(); rz = r @ z; bn = np.linalg.norm(b); k = 0
        while k < 3000 and np.linalg.norm(r) > tol * bn:
            q = S(p); al = rz / (p @ q); y = y + al * p; r = r - al * q; z = r / dS; rz2 = r @ z
            p = z + rz2 / rz * p; rz = rz2; k += 1
        cg.append(k)
        return y

    def cond(u, hc):
        T_ = EH.temperature(u)
        kf, _, _ = EH.kfaces(T_, k0)
        D = u[0] * EH.CV
        ke = 0.5 * u[1] ** 2 / u[0]
        en = u[2] - ke
        e1 = D * cgsolve(D, kf, gs * hc, en)
        e2 = D * cgsolve(D, kf, gs * hc, en + ((1.0 - gs) / gs) * (e1 - en))
        u = u.copy(); u[2] = e2 + ke
        return u

    def flow(u, dt):
        def f(x):
            n_f[0] += 1
            return EH.f_euler(x, dx)
        u1 = u + dt * f(u)
        u2 = 0.75 * u + 0.25 * (u1 + dt * f(u1))
        return u / 3.0 + 2.0 / 3.0 * (u2 + dt * f(u2))
    u = P["U0"].copy(); t = 0.0; n = 0; dts = []
    t0 = time.perf_counter(); fin = True
    while t < T * (1 - 1e-14):
        dt = min(0.9 * dx / PB.smax(u), T - t)
        u = cond(u, 0.5 * dt); u = flow(u, dt); u = cond(u, 0.5 * dt)
        t += dt; n += 1; dts.append(dt)
        if not np.all(np.isfinite(u)):
            fin = False
            break
    wall = time.perf_counter() - t0
    tf = tf_now(P)
    rt = ratios(P["name"])
    cnt = n_f[0] + rt["Sh"] * n_lk[0]
    return {"arm": "split", "M": float(np.mean(dts)) / P["h_rk3"], "dt_mean": float(np.mean(dts)), "n_steps": n,
            "status": "ok" if fin else "nonfinite", "err": PB.rel_err(u, uref) if fin else None,
            "n_f": n_f[0], "n_Lk": n_lk[0], "cg_its_mean": float(np.mean(cg)), "cost_counted": cnt,
            "cost_wall": wall / tf, "cost_counted_per_time": cnt / T, "cost_wall_per_time": wall / tf / T, "t_f_s": tf}


def run_arm(P, uref, arm, M):
    cfg = ARMS[arm]
    SE.set_weights(cfg["weights"])
    T, dx, k0 = TEND[P["name"]], P["dx"], P["kap0"]
    nst = int(round(T / (M * P["h_rk3"])))
    dt = T / nst
    u0 = P["U0"].copy()
    u1, nf_start = rk3_sub(u0.copy(), dt, P)
    hist = (u0, u1, EH.f_full(u0, dx, k0), EH.f_full(u1, dx, k0))
    rt = ratios(P["name"])
    tot = {k: 0 for k in OPS}
    rows, status = [], "ok"
    wall = 0.0
    t0 = time.perf_counter()
    cfgS = dict(cfg, L_at_state=P["U0"]) if cfg.get("L_at") == "u0" else cfg
    for k in range(nst - 1):
        un1, un, fn1, fn = hist
        s = SE.StepE(un, un1, fn, fn1, dt, dx, k0, cfgS)
        u, fu, info = s.run(wall_limit=max(30.0, CELL_WALL / 4))
        wall += info["wall_s"]
        for o in OPS:
            tot[o] += info["cnt"][o]
        rows.append({"k": k + 1, "status": info["status"], "stop": info["stop"], "passes": info["passes"],
                     "capped": info["capped"], "inner": info["inner_its"], "pred_its": info["pred_its"],
                     "cg_mean": info["cg_its_mean"], "fx_mean": info["fx_its_mean"], "final_G": info["final_G_over_G0"],
                     "floor": info["rule_floor_over_G0"], "cnt": info["cnt"], "wall_s": info["wall_s"]})
        if info["status"] == "nonfinite" or not np.all(np.isfinite(u)):
            status = "nonfinite at step %d" % (k + 1)
            break
        if info["status"] == "failed_stop_rule":
            status = "failed_stop_rule at step %d" % (k + 1)
            break
        if time.perf_counter() - t0 > CELL_WALL:
            status = "cell wall limit after step %d" % (k + 1)
            break
        hist = (un, u, fn, fu)
    done = status == "ok"
    err = PB.rel_err(hist[1], uref) if done else None
    tf = tf_now(P)
    counted = sum(tot[o] * rt[o] for o in OPS)
    nd = len(rows)
    tsim = nd * dt
    capped = sum(r["capped"] for r in rows)
    out = {"arm": arm, "cfg": cfg, "M": M, "dt": dt, "acoustic_CFL": dt * P["smax"] / dx,
           "x_heat": dt * P["lambda_heat_max"], "n_steps_planned": nst - 1, "n_steps_done": nd, "status": status,
           "err": err, "capped_steps": capped,
           "accepted_rel1e-6": sum(r["stop"] == "S0_rel1e-6" for r in rows),
           "accepted_10x_floor": sum(r["stop"] == "S0fix_10x_floor" for r in rows),
           "stable": bool(done and capped == 0 and err is not None and err <= ERR_BOUND),
           "counts_total": tot, "cost_counted_total": counted, "cost_wall_total": wall / tf, "t_f_s": tf,
           "cost_counted_per_step": counted / max(nd, 1), "cost_wall_per_step": wall / tf / max(nd, 1),
           "cost_counted_per_time": counted / tsim if tsim > 0 else None,
           "cost_wall_per_time": wall / tf / tsim if tsim > 0 else None,
           "start_rk3_f": nf_start, "passes_mean": float(np.mean([r["passes"] for r in rows])) if rows else None,
           "inner_per_pass_mean": float(np.mean([i for r in rows for i in r["inner"]])) if rows else None,
           "cg_per_factor_mean": float(np.mean([r["cg_mean"] for r in rows])) if rows else None,
           "fx_per_factor_mean": float(np.mean([r["fx_mean"] for r in rows])) if rows else None,
           "steps": rows}
    return out


def main():
    name, arm = sys.argv[1], sys.argv[2]
    P = PB.build(name, 128)
    uref, self_err = reference(P)
    assert os.path.exists(os.path.join(RES, "ref_%s.npz" % name)), "PART_W never builds references: reuse PART_E's"
    fn = os.path.join(RESW, "march_%s_%s%s.json" % (name, arm, ("_" + SE.W_NAME) if arm == "SxW" else ""))
    res = json.load(open(fn)) if os.path.exists(fn) else {"doc": __doc__, "problem": name, "arm": arm, "cells": {}}
    res.update({"h_rk3": P["h_rk3"], "h_ac": P["h_ac"], "h_heat": P["h_heat"], "kap0": P["kap0"], "T_end": TEND[name],
                "ref_self_err": self_err, "ERR_BOUND": ERR_BOUND, "lambda_heat_max": P["lambda_heat_max"],
                "smax": P["smax"], "stop_rule": "USER RULING 2026-10-07 (RulingRule)"})
    if arm == "rk3":
        r = run_rk3(P, uref)
        res["cells"]["1"] = r
        print(json.dumps({k: v for k, v in r.items()}), flush=True)
        json.dump(res, open(fn, "w"), indent=1, default=str)
        return
    if arm == "split":
        r = run_split(P, uref)
        res["cells"]["ac"] = r
        print(json.dumps(r), flush=True)
        json.dump(res, open(fn, "w"), indent=1, default=str)
        return
    T = TEND[name]
    if len(sys.argv) > 3:
        Ms = [float(m) for m in sys.argv[3].split(",")]
    else:
        Mmax = T / P["h_rk3"] / 4.0                      # at least 4 steps
        M = 2.0 ** np.ceil(np.log2(max(2.0, T / P["h_rk3"] / 400.0)))   # at most ~400 steps
        Ms = []
        while M <= Mmax:
            Ms.append(float(M)); M *= 2.0
    nbad = 0
    for M in Ms:
        key = "%g" % M
        if key in res["cells"]:
            nbad = 0 if res["cells"][key]["stable"] else nbad + 1
            continue
        t0 = time.time()
        r = run_arm(P, uref, arm, M)
        res["cells"][key] = r
        json.dump(res, open(fn, "w"), indent=1, default=str)
        print(name, arm, "M", M, "CFL %.2f" % r["acoustic_CFL"], r["status"], "err", r["err"], "capped", r["capped_steps"],
              "floor-acc", r["accepted_10x_floor"], "stable", r["stable"], "cost/time %.3g" % (r["cost_counted_per_time"] or -1),
              "passes %.2f inner %.1f" % (r["passes_mean"] or -1, r["inner_per_pass_mean"] or -1),
              "%.0fs" % (time.time() - t0), flush=True)
        nbad = 0 if r["stable"] else nbad + 1
        if nbad >= 2 and len(sys.argv) <= 3:
            break


if __name__ == "__main__":
    main()
