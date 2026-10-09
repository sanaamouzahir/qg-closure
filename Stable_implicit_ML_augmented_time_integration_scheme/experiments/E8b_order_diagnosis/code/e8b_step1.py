"""E8b Step 1 (laptop, CPU only): global and one-step order of the production step (e8_step.Step8, arm T9 = solve to
|G| <= 1e-9 |G0|, outer cap 50, as in e8_worker.run_G_ORDER) on the 8^3 toy residual.

  global : u_{n-1} = toy state (t0), u_n = reference at t0 + M h, march to t0 + T h (T = 64) for M = 1, 2, 4, 8
  local  : single state u_n = reference at t0 + 8h; u_{n-1} = reference at t0 + (8 - M) h; ONE step; compared with the
           reference at t0 + (8 + M) h
  reference: RK3 at h/k, Richardson p = 3 against h/(k/2); k = 16 (tightened to 32 if the reference error is not below
           0.1 x the smallest scheme error).  Reference error estimates in the scheme-error norm (Norm(u_ref): RMS over the
           5 fields of the RMS over cells of x / max|u_ref,field|):
             estA = |fine_k - fine_{k/2}| / 7   (error of the un-extrapolated fine march; conservative bound, used for the check)
             estB = |R_k - R_{k/2}|              (error of the coarser Richardson value; bounds R_k's error)
  max|x| = max |dt lambda(L)|, L = J_G(u) (exact heat Jacobian, dense, at t0 and at the end state), and the same for the
           full Jacobian J = df/du.
Usage: python e8b_step1.py [--kappa 0.05] [--k 16] [--T 64] [--tag base]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e8b_toy as TOY
from e8b_toy import P, S6, S8, WK, jax, jnp

E8B = TOY.E8B
OUT = os.path.join(E8B, "results", "step1")
MULTS = (1, 2, 4, 8)


def ref_traj(cx, u0, T, h, k):
    """Values at t0 + j h, j = 0..T, of RK3 marches at h/k, h/(k/2), h/(k/4)."""
    out = {}
    for kk in (k, k // 2, k // 4):
        u = u0
        traj = [u0]
        for j in range(T):
            u = cx.march_rk3(u, kk, h / kk)
            traj.append(u)
        out[kk] = traj
    return out


def richardson(tr, k, j):
    fine, coarse = tr[k][j], tr[k // 2][j]
    return fine + (fine - coarse) / 7.0


def ref_at(tr, k, j):
    R = richardson(tr, k, j)
    nrm = S6.Norm(R)
    estA = nrm(tr[k][j] - tr[k // 2][j]) / 7.0
    estB = nrm(R - richardson(tr, k // 2, j))
    return R, nrm, estA, estB


def spec_max(fun, u):
    n = int(np.prod(u.shape))
    eye = jnp.eye(n, dtype=u.dtype).reshape((n,) + u.shape)
    Jm = np.asarray(jax.vmap(lambda v: fun(u, v))(eye)).reshape(n, n).T
    ev = np.linalg.eigvals(Jm)
    return float(np.max(np.abs(ev))), float(np.min(ev.real)), float(np.max(np.abs(ev.imag)))


def run_step(cx, hist, dt):
    st = S8.Step8(cx, hist, dt, P.cfg(P.NEW, arm="T9", outer_cap=50))
    u1, f1, _, info = st.run(phase_diag=False)
    return u1, f1, {"status": info["status"], "passes": info["m_outer"], "capped": bool(info["capped"]),
                    "stalled": bool(info["stalled"]), "G_final_over_G0": info["G_final_over_G0"],
                    "stop": info["stop_fired"]}


def slopes(errs):
    s = []
    for a, b in zip(MULTS[:-1], MULTS[1:]):
        ea, eb = errs[str(a)], errs[str(b)]
        s.append(math.log(eb / ea) / math.log(b / a) if (ea and eb and ea > 0 and eb > 0) else None)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kappa", type=float, default=0.05)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--tag", default="base")
    a = ap.parse_args()
    t_start = time.time()
    cx = TOY.FakeCtx(a.kappa)
    h, u0, T, k = cx.S.h_rk3, cx.S.u, a.T, a.k
    tr = ref_traj(cx, u0, T, h, k)
    res = {"tag": a.tag, "kappa_coef": a.kappa, "h_rk3": h, "T_end_over_h": T, "ref_k": k,
           "reference": "RK3 at h/%d, Richardson p=3 against h/%d" % (k, k // 2), "arm": "T9 (|G|<=1e-9|G0|, cap 50)",
           "jax_devices": str(jax.devices())}
    # spectra
    uend_ref = richardson(tr, k, T)
    sp = {}
    for name, u in (("t0", u0), ("t_end", uend_ref)):
        sp[name] = {"L_heat": spec_max(cx.ops._jG, u), "J_full": spec_max(cx.ops._jC, u)}
    lamL = max(sp[n]["L_heat"][0] for n in sp)
    lamJ = max(sp[n]["J_full"][0] for n in sp)
    res["spectra"] = sp
    res["max_x"] = {str(m): {"L_heat": lamL * m * h, "J_full": lamJ * m * h} for m in MULTS}
    # global
    Rend, nend, estA_end, estB_end = ref_at(tr, k, T)
    glob = {}
    for m in MULTS:
        dt = m * h
        un = richardson(tr, k, m)
        hist = cx.start_hist(u0, un)
        steps = []
        u = None
        for _ in range(T // m - 1):
            u1, f1, si = run_step(cx, hist, dt)
            steps.append(si)
            if not bool(S6._isfin(u1)):
                break
            hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u1, "fn": f1}
            u = u1
        fin = u is not None and len(steps) == T // m - 1
        glob[str(m)] = {"steps_after_start": T // m - 1, "err_end": nend(u - Rend) if fin else None,
                        "passes": [s["passes"] for s in steps], "n_capped": sum(s["capped"] for s in steps),
                        "n_stalled": sum(s["stalled"] for s in steps),
                        "n_not_ok": sum(s["status"] != "ok" for s in steps),
                        "n_nonfinite": sum(s["status"] == "nonfinite" for s in steps) + (0 if fin else 1),
                        "max_G_final_over_G0": max(s["G_final_over_G0"] for s in steps)}
        print("global M=%d err=%s" % (m, glob[str(m)]["err_end"]), flush=True)
    gerr = {kk: v["err_end"] for kk, v in glob.items()}
    res["global"] = {"per_M": glob, "slopes": slopes(gerr), "ref_estA": estA_end, "ref_estB": estB_end}
    # local (single state u_n at t0 + 8h)
    jn = 8
    loc = {}
    for m in MULTS:
        un1, un = richardson(tr, k, jn - m), richardson(tr, k, jn)
        hist = cx.start_hist(un1, un)
        u1, _, si = run_step(cx, hist, m * h)
        R, nrm, eA, eB = ref_at(tr, k, jn + m)
        loc[str(m)] = dict(si, err=nrm(u1 - R), ref_estA=eA, ref_estB=eB)
        print("local M=%d err=%s refA=%s" % (m, loc[str(m)]["err"], eA), flush=True)
    lerr = {kk: v["err"] for kk, v in loc.items()}
    res["local"] = {"per_M": loc, "slopes": slopes(lerr), "t_n_over_h": jn}
    # checks
    min_g = min(v for v in gerr.values() if v)
    min_l = min(v for v in lerr.values() if v)
    res["ref_check"] = {
        "global_estA_over_min_err": estA_end / min_g, "global_estB_over_min_err": estB_end / min_g,
        "local_max_estA_over_err": max(loc[s]["ref_estA"] / loc[s]["err"] for s in loc),
        "local_max_estB_over_err": max(loc[s]["ref_estB"] / loc[s]["err"] for s in loc)}
    res["ref_ok"] = bool(res["ref_check"]["global_estA_over_min_err"] < 0.1
                         and res["ref_check"]["local_max_estA_over_err"] < 0.1)
    gs, ls = res["global"]["slopes"], res["local"]["slopes"]
    res["pass_global"] = all(s is not None and s >= 3.8 for s in gs)
    res["pass_local"] = all(s is not None and s >= 4.8 for s in ls)
    res["max_x_L_over_0p5"] = any(v["L_heat"] > 0.5 for v in res["max_x"].values())
    res["wall_s"] = time.time() - t_start
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "step1_%s_k%d.json" % (a.tag, k))
    with open(p + ".tmp", "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    os.replace(p + ".tmp", p)
    print(json.dumps({x: res[x] for x in ("max_x", "ref_check", "ref_ok", "pass_global", "pass_local")}, indent=1))
    print("global slopes", gs, "local slopes", ls, "->", p)


if __name__ == "__main__":
    main()
