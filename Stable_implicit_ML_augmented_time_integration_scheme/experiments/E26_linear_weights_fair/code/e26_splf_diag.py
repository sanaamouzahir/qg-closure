"""E26 post-hoc diagnostic (2026-10-09 evening, NOT a production entry; writes only results/splf_diag/<case>.json):
why did the corrected split at its OWN largest step (acoustic CFL 0.9) go non-finite on the strong heater (H1_128) and
the hot bump (HOT_64)?  Replays the first own-max step of run_splitfree exactly (same context, same split_setup, same
dt = min(dt_ac(u0), window)) and records the state after every sub-part:
    conduction half (SDIRK2 + Picard) -> RK3 stage 1 -> stage 2 -> stage 3 (RK3 on f - f_heat) -> conduction half,
with per-field finite counts, min rho / p / T / internal energy (+ argmin), max |v|, max Mach, the Picard record, and
dt_ac of the result.  Two one-change isolation arms from u0 at the same dt: (A) RK3 on f - f_heat ALONE (no conduction),
(B) the two conduction halves ALONE (no flow step).  Plus RK3-alone at 1/2 and 1/4 of dt (explicit-part stability edge).
float64, no clipping.  jax only inside the Slurm GPU job.
    python e26_splf_diag.py CASE        (CASE in H1_128, HOT_64)
"""
import json
import math
import os
import sys
import time

import e26_gpu as E


def stats(u, g, R_):
    jnp, np = E.jnp, E.np
    names = ["rho", "mom_x", "mom_y", "mom_z", "E"]
    fin = {n: int(jnp.sum(~jnp.isfinite(u[i]))) for i, n in enumerate(names)}
    rho = u[0]
    vel = u[1:4] / rho
    ke = 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho
    e = u[4] - ke
    p = (g - 1.0) * e
    T = p / (rho * R_)
    c2 = g * p / rho
    out = {"nonfinite_cells_per_field": fin, "all_finite": all(v == 0 for v in fin.values())}

    def mn(a, k):
        a = np.asarray(a)
        if not np.all(np.isfinite(a)):
            out[k] = None
            out[k + "_n_nonfinite"] = int(np.sum(~np.isfinite(a)))
            a = np.where(np.isfinite(a), a, np.inf)
        i = int(np.argmin(a))
        out["min_" + k] = float(a.flat[i])
        out["argmin_" + k] = [int(x) for x in np.unravel_index(i, a.shape)]
    mn(rho, "rho")
    mn(p, "p")
    mn(T, "T")
    mn(e, "e_int")
    vm = np.asarray(jnp.sqrt(jnp.sum(vel ** 2, axis=0)))
    out["max_speed"] = float(np.nanmax(vm)) if np.any(np.isfinite(vm)) else None
    out["n_cells_p_le_0"] = int(np.sum(np.asarray(p) <= 0))
    out["n_cells_rho_le_0"] = int(np.sum(np.asarray(rho) <= 0))
    c = np.sqrt(np.where(np.asarray(c2) > 0, np.asarray(c2), np.nan))
    out["max_mach"] = float(np.nanmax(vm / c)) if np.any(np.isfinite(vm / c)) else None
    out["max_T"] = float(np.nanmax(np.asarray(T))) if np.any(np.isfinite(np.asarray(T))) else None
    return out


def main():
    case = sys.argv[1]
    assert case in ("H1_128", "HOT_64"), case
    cs = E.CASES[case]
    E._imports(bool(cs.get("hot")))
    cx = E.make_ctx(case)
    E.split_setup(cx)
    jax, jnp = E.jax, E.jnp
    SP, F = E.SP, E.F
    rk3f, cond, dt_ac, pic = SP["rk3f"], SP["cond"], SP["dt_ac"], SP["pic"]
    g, R_ = cx.gas
    h, u0 = cx.S.h_rk3, cx.S.u
    ops = cx.ops
    gfun = jax.jit(lambda x: ops.RC.f(x) - ops.RG.f(x))
    Kend = max(E.checkpoints(case))
    T = Kend * h
    dmax = dt_ac(u0)
    dt = min(dmax, T)
    rec = {"case": case, "name": cs["name"], "h_rk3": h, "t0": cx.S.t, "dx": [float(x) for x in ops.sc.dx],
           "window_over_h": Kend, "dt_ac_u0_over_h": dmax / h, "dt_over_h": dt / h, "dt_abs": dt,
           "job": os.environ.get("SLURM_JOB_ID"), "node": os.environ.get("SLURMD_NODENAME"),
           "method": E.SPLIT_METHOD, "parts": [], "arms": {}}

    def put(lst, label, u, extra=None):
        S = E.S6.sync(u)
        d = {"part": label, **stats(S, g, R_)}
        if extra:
            d.update(extra)
        lst.append(E._py(d))
        print(label, json.dumps(E._py(d))[:600], flush=True)
        return S

    t1 = time.perf_counter()
    put(rec["parts"], "u0", u0)
    p0 = len(pic)
    ua = cond(u0, 0.5 * dt)
    ua = put(rec["parts"], "after conduction half 1", ua, {"picard": E._py(pic[p0:])})
    gu = gfun(ua)
    put(rec["parts"], "f - f_heat at stage-1 input (as a field)", gu)
    u1 = ua + dt * gu
    u1 = put(rec["parts"], "after RK3 stage 1", u1)
    u2 = 0.75 * ua + 0.25 * (u1 + dt * gfun(u1))
    u2 = put(rec["parts"], "after RK3 stage 2", u2)
    u3 = ua / 3.0 + (2.0 / 3.0) * (u2 + dt * gfun(u2))
    u3 = put(rec["parts"], "after RK3 stage 3", u3)
    ub_ref = E.S6.sync(rk3f(ua, dt))
    rec["rk3_manual_vs_production_max_abs"] = float(jnp.nanmax(jnp.abs(ub_ref - u3)))
    p0 = len(pic)
    uc = cond(u3, 0.5 * dt)
    uc = put(rec["parts"], "after conduction half 2 (= step 1 result)", uc, {"picard": E._py(pic[p0:])})
    try:
        d2 = dt_ac(uc)
    except Exception as ex:
        d2 = "error:%s" % ex
    rec["dt_ac_after_step1_over_h"] = d2 / h if isinstance(d2, float) else d2
    # isolation arms (one change each), same dt, from u0
    A = []
    put(A, "ARM A: RK3 alone at dt", rk3f(u0, dt))
    put(A, "ARM A: RK3 alone at dt/2", rk3f(u0, 0.5 * dt))
    put(A, "ARM A: RK3 alone at dt/4", rk3f(u0, 0.25 * dt))
    rec["arms"] = {"A_rk3_alone": A}
    B = []
    p0 = len(pic)
    ub = cond(u0, 0.5 * dt)
    ub = put(B, "ARM B: conduction half 1 alone", ub, {"picard": E._py(pic[p0:])})
    p0 = len(pic)
    ub = put(B, "ARM B: conduction half 1 + half 2 (no flow)", cond(ub, 0.5 * dt), {"picard": E._py(pic[p0:])})
    rec["arms"]["B_conduction_alone"] = B
    rec["wall_s"] = time.perf_counter() - t1
    rec["platform"] = str(jax.devices()[0].platform)
    out = os.path.join(E.RES, "splf_diag" + os.environ.get("E26_DIAG_SUFFIX", ""))
    os.makedirs(out, exist_ok=True)
    E.atomic_json(os.path.join(out, "%s.json" % case), rec)
    print("== written %s/%s.json" % (out, case), flush=True)


if __name__ == "__main__":
    main()
