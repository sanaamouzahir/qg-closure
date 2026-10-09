"""PART_W copy of PART_C code/C/c1_broadband.py (sha 49fba253...): wall seconds of the march recorded (march_wall_s,
wall_s_per_step); imports wc_common.
PART_C C1, broadband check of the all-bin linear limits (c1_linear) with 1D marches.
State: uniform flow at Mach Ma (rho 1, p 0.6) + random perturbation of relative size 1e-6 in all three conserved fields
(every Fourier bin seeded).  N = 64, nstep steps, ruled stop rule, floored norm, production caps.
Residual variants: 'lin5' = full residual with the linear-weight (upwind-5) flux (exactly the linear operator of the
companion with linear5 symbols); 'frz' = WENO5-Z weights frozen at u_n (production candidate).
Measured: per-bin growth factor = geometric mean of |u_hat_k(n+1)|/|u_hat_k(n)| (norm over the 3 fields) over steps
[n0, end]; predicted: spectral radius of the K-including companion at that bin (and without K).
Δt from y = c sigma6(16 cells) dt/dx as everywhere in PART_C.
Usage: python c1_broadband.py <weights> <tag> <cells: Ma:y,Ma:y,...> [variants lin5,frz] [nstep]"""
import json
import sys
import time

import numpy as np

import wc_common as C


def predicted(Ma, dt, N, op_factory=None):
    dx = 1.0 / N
    Ubg = C.EU.cons(np.ones(N), Ma * np.ones(N), 0.6 * np.ones(N))
    rho, u, p = C.EU.prim(Ubg)
    bg = C.LA.Background(rho, u, p, dx)
    op = C.LA.Acoustic(bg) if op_factory is None else op_factory(bg)
    out = []
    for k in range(1, N // 2 + 1):
        J, Lh = C.symbols(Ubg, dx, k, op, recon=C.EU.linear5_left)
        K = C.Ksym(Ubg, dx, k, op_factory)
        out.append((float(np.max(np.abs(np.linalg.eigvals(C.companion_K(J, Lh, K, dt))))),
                    float(np.max(np.abs(np.linalg.eigvals(C.companion(J, Lh, dt)))))))
    return out


def run(Ma, y, variant, nstep=30, N=64, amp=1e-6, n0=10, wall=300, op_factory=None, seed=3):
    dx = 1.0 / N
    dt = y / C.s6_of(16) * dx
    rng = np.random.default_rng(seed)
    Ubg = C.EU.cons(np.ones(N), Ma * np.ones(N), 0.6 * np.ones(N))
    pert = amp * rng.standard_normal((3, N)) * np.array([[1.0], [1.0], [1.0]])
    un = Ubg + pert
    un1 = un.copy()                    # start history: same state (first steps not used in the growth window)
    if variant == "lin5":
        Step = C.make_step(C.CS.Step1D, op_factory)
        kw = {"recon": C.EU.linear5_left}
        f = lambda U: C.EU.f_euler(U, dx, C.EU.linear5_left)
    else:
        Step = C.make_step(C.step_frozen_un(), op_factory)
        kw = {}
        f = lambda U: C.EU.f_euler(U, dx)
    fn1, fn = f(un1), f(un)
    hats = [np.fft.fft(un - Ubg, axis=1)]
    rows, status = [], "ok"
    t0 = time.time()
    for n in range(nstep):
        if time.time() - t0 > wall:
            status = "wall limit after %d steps" % n
            break
        s = Step(un, un1, fn, fn1, dt, dx, mfloor=1.0, **kw)
        try:
            u1, f1, info = s.run()
        except Exception as ex:
            status = "error at step %d: %r" % (n + 1, ex)
            break
        rows.append(info)
        if info["status"] == "nonfinite" or not np.all(np.isfinite(u1)):
            status = "nonfinite at step %d" % (n + 1)
            break
        if info["stop"] == "S0fix_FAIL_floor":
            status = "failed_stop_rule at step %d" % (n + 1)
            break
        hats.append(np.fft.fft(u1 - Ubg, axis=1))
        if np.max(np.linalg.norm(hats[-1], axis=0)) > 1e4 * np.max(np.linalg.norm(hats[0], axis=0)):
            status = "grew > 1e4x at step %d" % (n + 1)
            un1, un = un, u1
            break
        un1, fn1, un, fn = un, fn, u1, f1
    march_wall = time.time() - t0
    H = np.array([np.linalg.norm(np.abs(h), axis=0) for h in hats])        # (steps+1, N)
    out = C.summarise(rows)
    out["march_wall_s"] = march_wall
    out["wall_s_per_step"] = march_wall / max(len(rows), 1)
    out["bin_amplitude_history"] = H[:, :N // 2 + 1].tolist()
    out.update({"Mach": Ma, "y": y, "CFL_ac": y / C.s6_of(16), "CFL_conv": Ma * y / C.s6_of(16), "variant": variant,
                "status": status, "weights": C.CURRENT["name"], "stop_rule": C.STOP_RULE})
    m = H.shape[0] - 1
    if m > n0 + 2:
        g = (H[m, 1:N // 2 + 1] / H[n0, 1:N // 2 + 1]) ** (1.0 / (m - n0))
        out["measured_growth_per_bin"] = g.tolist()
        out["window"] = [n0, m]
    else:
        g = (H[m, 1:N // 2 + 1] / H[0, 1:N // 2 + 1]) ** (1.0 / max(m, 1))
        out["measured_growth_per_bin"] = g.tolist()
        out["window"] = [0, m]
    pr = predicted(Ma, dt, N, op_factory)
    # state-based check: run the K-including companion of each bin from the MEASURED [u_hat_n0, u_hat_n0-1] to step m
    # and compare its growth with the measured growth over the same window (removes transient/non-normal effects)
    if m > n0 + 2:
        Ubg_ = Ubg
        rho, u, p = C.EU.prim(Ubg_)
        bg = C.LA.Background(rho, u, p, dx)
        op = C.LA.Acoustic(bg) if op_factory is None else op_factory(bg)
        pg = []
        for k in range(1, N // 2 + 1):
            J, Lh = C.symbols(Ubg_, dx, k, op, recon=C.EU.linear5_left)
            CKm = C.companion_K(J, Lh, C.Ksym(Ubg_, dx, k, op_factory), dt)
            v = np.concatenate([hats[n0][:, k], hats[n0 - 1][:, k]])
            v0 = np.linalg.norm(v[:3])
            for _ in range(m - n0):
                v = CKm @ v
            pg.append((np.linalg.norm(v[:3]) / v0) ** (1.0 / (m - n0)))
        out["state_pred_growth_per_bin"] = pg
        out["state_pred_vs_measured_max_rel"] = float(np.max(np.abs(np.array(pg) / g - 1.0)))
    out["predK_per_bin"] = [a for a, b in pr]
    out["pred_noK_per_bin"] = [b for a, b in pr]
    out["max_measured"] = float(np.max(g)); out["k_max_measured"] = int(np.argmax(g) + 1)
    out["max_predK"] = float(max(a for a, b in pr)); out["k_max_predK"] = int(np.argmax([a for a, b in pr]) + 1)
    out["max_pred_noK"] = float(max(b for a, b in pr))
    return out


if __name__ == "__main__":
    ws, tag = sys.argv[1], sys.argv[2]
    cells = [tuple(float(v) for v in c.split(":")) for c in sys.argv[3].split(",")]
    variants = sys.argv[4].split(",") if len(sys.argv) > 4 else ["lin5", "frz"]
    nstep = int(sys.argv[5]) if len(sys.argv) > 5 else 30
    opf = None
    if len(sys.argv) > 6:
        import c_ops_step as OS
        opf = OS.factory(sys.argv[6])
    C.set_weights(ws if ws in ("B", "relaxed") else json.load(open(ws)))
    fn = "c1_broadband_%s.json" % tag
    pth = C.os.path.join(C.RES, fn)
    res = json.load(open(pth)) if C.os.path.exists(pth) else {"doc": __doc__, "cells": {}}
    for Ma, y in cells:
        for v in variants:
            key = "Ma%.2f_y%.3g_%s" % (Ma, y, v)
            if key in res["cells"]:
                continue
            o = run(Ma, y, v, nstep, op_factory=opf)
            res["cells"][key] = o
            print(key, o["status"], "measured max %.5f (k%d)  predK %.5f (k%d)  noK %.5f  state-pred rel %s its %s capped %s stops %s" % (
                o["max_measured"], o["k_max_measured"], o["max_predK"], o["k_max_predK"], o["max_pred_noK"],
                o.get("state_pred_vs_measured_max_rel"),
                o["inner_its_per_pass_mean"], o["capped_steps"], o["stops"]), flush=True)
            C.dump(fn, res)
    C.set_weights("B")
