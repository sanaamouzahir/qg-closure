"""E2 consistency audit 2026-09-26 (read-only on E2 results; writes ONLY results/audit_20260926/).  GPU job only.

    python audit_20260926.py m6     # ISSUE 1: component timing of one M6 GMRES iteration, H1_128, set C, stable tangent
    python audit_20260926.py t1     # ISSUE 2: T1 J_E Ritz values on time-/grid-matched states

m6: the production operator path (m_linalg.build_J -> e2_common.linearize_op, make_op('am4')), then separately
    timed: apply J, the am4 operator (J + axpby), the MGS kernel at j = 0/5/15/29, the host copy of h, the
    cycle-end update_x + apply + resid; then the recorded M6 solve (am4, rand rhs seed 5101, h x5) re-run
    through e2_krylov.gmres and its per-iteration increments compared with the component sum.
t1: 60-step Arnoldi (e2_krylov.arnoldi, seed 4102 = M4b) on the set-E stable-tangent residual (limiters none,
    the production M4b route: linearize_op) for: T1_64 and T1_128 saved states (reproduction check), T1_128
    restricted to 64^3 (2x2x2 box mean of the conservatives), T1_64-case advanced 5 steps from the IC
    (t ~ T1_128's t), T1_128-case advanced 20 steps (t ~ T1_64's t), and both ICs.  Per state: top-10 Ritz,
    max Re / min Re / max |Im|, lambda_ac = 3 max(|v|+c)/dx (dx = 2pi/N from the case), velocity-gradient
    maxima (2nd-order central, periodic), and the cell of the peak of the top-|.| Ritz vector.
"""
import json
import os
import sys
import time

import numpy as np

import e2_common as E  # x64 first
import jax
import jax.numpy as jnp

import e2_krylov as K
import m_linalg as ML
from e2_paths import E2

OUT = os.path.join(E2, "results", "audit_20260926")
os.makedirs(OUT, exist_ok=True)


def _t(fn, n=10):
    fn()
    jax.block_until_ready(fn())
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        ts.append((time.perf_counter() - t0) * 1e3)
    a = np.asarray(ts)
    return {"mean_ms": float(a.mean()), "std_ms": float(a.std()), "min_ms": float(a.min())}


def run_m6():
    E.assert_l40s()
    E.STABLE_TANGENT = True
    S = E.State("H1", 128)
    R, y, J, info = ML.build_J(S, "C", S.lane_limiters)
    op, _ = ML.make_op("am4", J)
    h = 5.0 * S.h_rk3
    hj = jnp.asarray(h, dtype=jnp.float64)
    A = (lambda v: op(v, hj))
    v = E.random_unit(S.u.shape, 777)
    res = {"state": "H1_128", "operator": info, "h": h, "bytes_in_use_GB": (E.bytes_in_use() or 0) / 1e9}
    res["apply_J"] = _t(lambda: J(v))
    res["apply_am4_op"] = _t(lambda: A(v))
    res["axpby"] = _t(lambda: ML._axpby(1.0, v, -0.375 * h, v))
    m = ML.GM_RESTART
    V = jax.block_until_ready(jnp.stack([E.random_unit(v.shape, 1000 + i) for i in range(m + 1)]))
    w = E.random_unit(v.shape, 555)
    mgs = {}
    for j in (0, 5, 15, 29):
        V, hd = K._mgs(V, w, j)
        jax.block_until_ready(hd)
        ts = []
        for _ in range(10):
            t0 = time.perf_counter()
            V, hd = K._mgs(V, w, j)
            jax.block_until_ready((V, hd))
            ts.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter()
        _ = np.array(hd, dtype=np.float64)
        mgs["j%d" % j] = {"mean_ms": float(np.mean(ts)), "min_ms": float(np.min(ts)),
                          "host_copy_ms": (time.perf_counter() - t0) * 1e3}
    res["mgs"] = mgs
    x = jnp.zeros_like(v)
    yp = jnp.asarray(np.r_[np.ones(4), np.zeros(m + 1 - 4)])
    res["update_x"] = _t(lambda: K._update_x(jnp.zeros_like(v), V, yp))
    res["resid"] = _t(lambda: K._resid(v, w))
    del V, x
    # the recorded solve M6|H1|128|C|on|am4_rand_stable_tangent|5
    b = E.random_unit(S.u.shape, ML.SEEDS["rhs_rand"])
    _, rec = K.gmres(A, b, restart=ML.GM_RESTART, tol=ML.GM_TOL, maxiter=ML.GM_MAXIT, wall_limit_s=ML.GM_WALL)
    iw = np.asarray(rec["iter_wall_s"])
    inc = np.diff(np.r_[0.0, iw]) * 1e3
    res["gmres_rerun"] = {k: rec[k] for k in ("status", "its", "cycles", "n_operator_applications", "total_wall_s",
                                              "wall_per_iteration_ms", "its_converged", "true_final_residual")}
    res["gmres_rerun"]["increments_ms"] = inc.tolist()
    res["gmres_rerun"]["tail_ms"] = (rec["total_wall_s"] - iw[-1]) * 1e3
    json.dump(res, open(os.path.join(OUT, "m6_components.json"), "w"), indent=1, default=str)
    print(json.dumps({k: res[k] for k in res if k not in ("operator",)}, indent=1, default=str), flush=True)


# ------------------------------------------------------------------------------------------------------------
def prim_diag(u, gamma, dx):
    u = np.asarray(u)
    rho = u[0]
    vel = u[1:4] / rho
    p = (gamma - 1.0) * (u[4] - 0.5 * rho * (vel ** 2).sum(0))
    c = np.sqrt(gamma * p / rho)
    vmag = np.sqrt((vel ** 2).sum(0))

    def d(f, ax):
        return (np.roll(f, -1, ax) - np.roll(f, 1, ax)) / (2.0 * dx)
    G = np.array([[d(vel[i], j) for j in range(3)] for i in range(3)])   # G[i,j] = du_i/dx_j
    div = G[0, 0] + G[1, 1] + G[2, 2]
    gmax = np.abs(G).max(axis=(0, 1))
    return {"lambda_ac": float(3.0 * (vmag + c).max() / dx), "max_vmag_plus_c": float((vmag + c).max()),
            "max_mach": float((vmag / c).max()), "min_rho": float(rho.min()), "min_p": float(p.min()),
            "max_compression_-div": float((-div).max()), "max_div": float(div.max()),
            "max_abs_grad_u": float(gmax.max()), "rms_abs_grad_u": float(np.sqrt((G ** 2).sum(axis=(0, 1)).mean())),
            "argmax_compression": [int(i) for i in np.unravel_index(np.argmax(-div), div.shape)]}, div, G


def ritz_stats(S64orS, u, tag, gamma, dx, want_vec=True):
    R = S64orS.residual("E", "none", stable_tangent=True)
    y, apply, fl = E.linearize_op(R.f, u)
    jax.block_until_ready(apply(E.random_unit(u.shape, 999)))
    v0 = E.random_unit(u.shape, ML.SEEDS["M4b"])
    out = {"tag": tag}
    basis = None
    try:
        if want_vec:
            H, info, basis = K.arnoldi(apply, v0, 60, return_basis=True)
        else:
            H, info = K.arnoldi(apply, v0, 60)
    except Exception as ex:
        if E.classify(ex) != "OOM":
            raise
        out["basis_oom"] = E.short_error(ex)
        basis = None
        H, info = K.arnoldi(apply, v0, 60)
    ev, Y = np.linalg.eig(H[:60, :60])
    r40 = K.ritz(H, 40)
    order = np.argsort(-np.abs(ev))
    top = ev[order[:10]]
    out.update({"top10": [[float(t.real), float(t.imag)] for t in top],
                "moved_vs_40": int(sum(np.min(np.abs(r40 - t)) / abs(t) > 1e-3 for t in top)),
                "max_abs": float(np.abs(ev).max()), "max_re": float(ev.real.max()), "min_re": float(ev.real.min()),
                "max_abs_im": float(np.abs(ev.imag).max()), "orth_loss": info.get("orth_loss")})
    pd, div, G = prim_diag(u, gamma, dx)
    out["prim"] = pd
    la = pd["lambda_ac"]
    out["ratios_to_lambda_ac"] = {k: out[k] / la for k in ("max_abs", "max_re", "min_re", "max_abs_im")}
    out["ratios_to_max_abs_grad_u"] = {k: out[k] / pd["max_abs_grad_u"] for k in ("max_re", "min_re")}
    if basis is not None:
        for name, idx in (("top_abs", order[0]), ("max_re", int(np.argmax(ev.real))), ("min_re", int(np.argmin(ev.real)))):
            yv = Y[:, idx]
            xv = np.real(np.tensordot(np.asarray(yv), np.asarray(basis[:60]), axes=1)) if abs(ev[idx].imag) < 1e-12 \
                else np.abs(np.tensordot(np.asarray(yv), np.asarray(basis[:60]), axes=1))
            amp = np.sqrt((xv ** 2).sum(0))
            cell = np.unravel_index(np.argmax(amp), amp.shape)
            frac = float(np.sort(amp.ravel() ** 2)[::-1][:max(1, amp.size // 1000)].sum() / (amp ** 2).sum())
            out["vec_" + name] = {"eig": [float(ev[idx].real), float(ev[idx].imag)], "peak_cell": [int(c) for c in cell],
                                  "div_at_peak": float(div[cell]), "max_abs_grad_u_at_peak": float(np.abs(G[(slice(None), slice(None)) + cell]).max()),
                                  "energy_frac_top_0.1pct_cells": frac}
        del basis
    return out


def run_t1():
    E.assert_l40s()
    E.STABLE_TANGENT = True
    import e2_wrapper  # noqa: F401  (puts E1_CODE on sys.path)
    from e1_wrapper import Residual
    S64, S128 = E.State("T1", 64), E.State("T1", 128)
    gamma = float(S64.case["material_properties"]["equation_of_state"]["specific_heat_ratio"])
    L = float(S64.case["domain"]["x"]["range"][1]) - float(S64.case["domain"]["x"]["range"][0])
    dx64, dx128 = L / 64, L / 128
    res = {"dx64": dx64, "dx128": dx128, "L": L, "t_T1_64": S64.t, "t_T1_128": S128.t, "cases": []}

    def save():
        json.dump(res, open(os.path.join(OUT, "t1_ritz.json"), "w"), indent=1, default=str)

    def add(o, t, N):
        o["t"], o["N"] = t, N
        res["cases"].append(o)
        save()
        print(json.dumps({k: o[k] for k in ("tag", "t", "N", "top10", "max_re", "min_re", "max_abs_im", "moved_vs_40",
                                             "ratios_to_lambda_ac", "prim")}, default=str), flush=True)

    add(ritz_stats(S64, S64.u, "T1_64 saved (reproduce 926.4)", gamma, dx64), S64.t, 64)
    u128 = np.asarray(S128.u)
    ur = jnp.asarray(u128.reshape(5, 64, 2, 64, 2, 64, 2).mean(axis=(2, 4, 6)))
    add(ritz_stats(S64, ur, "T1_128 restricted to 64 (2x2x2 box mean)", gamma, dx64), S128.t, 64)
    import copy
    for N, S, steps in ((64, S64, (0, 5)), (128, S128, (0, 20))):
        case = copy.deepcopy(S.case)
        case["general"]["save_path"] = os.path.join(OUT, "jxf_tmp_%d" % N)   # never write into states/
        Rt = Residual(case, S.num)
        done = 0
        for n in steps:
            u = Rt.advance(n - done)
            done = n
            if n == 0:
                u = Rt.state()
            if N == 128 and n == 0:
                ic128r = np.asarray(u).reshape(5, 64, 2, 64, 2, 64, 2).mean(axis=(2, 4, 6))
                res["ic128_restricted_vs_ic64_rel_l2_momentum"] = float(
                    np.linalg.norm(ic128r[1:4] - ic64[1:4]) / np.linalg.norm(ic64[1:4]))
            if N == 64 and n == 0:
                ic64 = np.asarray(u)
            add(ritz_stats(S, jnp.asarray(u), "T1_%d case advanced %d steps from IC" % (N, n), gamma, L / N,
                           want_vec=(N == 64)), Rt.t, N)
        del Rt
    add(ritz_stats(S128, S128.u, "T1_128 saved (reproduce -1174.7)", gamma, dx128, want_vec=False), S128.t, 128)
    print("DONE", flush=True)


if __name__ == "__main__":
    {"m6": run_m6, "t1": run_t1}[sys.argv[1]]()
