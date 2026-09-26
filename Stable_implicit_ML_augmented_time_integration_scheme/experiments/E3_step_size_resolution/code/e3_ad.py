"""E3 exact time derivatives by AD (GPU):  python e3_ad.py --case K1 [--tag ""] [--wall-budget-s 19800]

For every output k = 1..n_out, at the reference state u = u_ref(t_k) (runs/<case>/N<N>_m8ref/output/states):
  d1u = f(u), d2u = f'f, d3u, d4u, d5u  -- E1's nested-JVP N^(m) ladder (experiments/E1_ad_rung_cost/code/e1_ad.py
       make_ad(f)["ladder"], imported read-only) on f = the E2 wrapper residual (E1 residual + heater buffer) with
       the E2 STABLE-TANGENT custom_jvp on WENO5-Z (cost_step_count_run_stats/code/e2_weno_tangent.py; mandatory
       for any JVP of the WENO5-Z residual, diag/tangent/FINDING.md);
  PE  = RK3 principal local-error vector.  For JAX-Fluids' RK3 (Shu-Osher, c = (0,1,1/2), b = (1/6,1/6,2/3)) the
       order-4 elementary-differential error coefficients (Phi(t) - 1/gamma(t))/sigma(t) are 0 for f'''(f,f,f),
       -1/24 for f''(f,f'f), +1/24 for f'f''(f,f), -1/24 for f'f'f'f, so
           Phi_h(u) - u(t+h) = h^4 PE + O(h^5),  PE = [-f''(f,f'f) + f'(f''(f,f)) - f'(f'(f'f))]/24
       (linear f = J u: PE = -J^3 f/24 = -u''''/24).
Saved as output/ad/ad_kKK.npy, shape (6, 5, N, N, N) = [d1u..d5u, PE]; output/ad/ad_meta.json (timings, checks).
f's closed-over (t, dt): dt = dt_ref (NASA flux limiter argument, same for every k); t is checked to be irrelevant
(f at t = t_k bitwise equal to f at t = 0 for the first and last k; otherwise every k is compiled at its own t).
Checks written: d1u vs output/f/f_kKK.npy (the stock-tangent E2 f of e3_ladder.py; the primal is identical, so
this must be bitwise), and the stable-vs-stock tangent difference of d2u at k = n_out/2 (information).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import e3_common as C                 # noqa: E402

sys.path.insert(0, C.E2_CODE)         # read-only imports
sys.path.insert(0, C.E1_CODE)
from e2_wrapper import build_residual  # noqa: E402
from e1_ad import make_ad              # noqa: E402


def f_at(R, t, dt):
    """A NEW function object per (t, dt): jax.jit caches traces by function equality and bound methods compare
    equal, so jax.jit(R.f) after R.set_point could silently reuse an old trace (review 2026-09-26)."""
    def f(uu):
        R.set_point(t, dt)
        return R.f(uu)
    return f


def make_fns(R, t, dt):
    ad = make_ad(f_at(R, t, dt))
    d1, d2 = ad["d1"], ad["d2"]

    def all_(u):
        u1, n1, n2, n3, n4 = ad["ladder"](u)
        pe = (-d2(u, u1, n1) + d1(u, d2(u, u1, u1)) - d1(u, d1(u, n1))) / 24.0
        return jnp.stack([u1, n1, n2, n3, n4, pe])
    return jax.jit(all_)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--wall-budget-s", type=float, default=19800.0)
    a = ap.parse_args()
    T0 = time.time()
    cid, tag = a.case, a.tag
    plan = json.load(open(C.plan_path(cid, tag)))
    sdir = os.path.dirname(C.plan_path(cid, tag))
    case = json.load(open(os.path.join(sdir, "case.json")))
    num = json.load(open(os.path.join(sdir, "numerical_setup.json")))
    N, n_out, out_dt, dt0 = plan["N"], plan["n_out"], plan["out_dt"], plan["dt0"]
    dt_ref = dt0 / C.M_REF
    ref = C.ladder_run_dir(cid, N, C.M_REF, tag)
    assert json.load(open(os.path.join(ref, "tables", "rung.json")))["status"] == "ok"
    lim = "on" if "positivity" in num["conservatives"] else "none"
    heater = bool(plan.get("heater", False))
    R = build_residual(case, num, "C", lim, heater, 0.0, dt_ref, stable_tangent=True)
    assert R.jvp_rule == "stable_tangent"
    meta_p = os.path.join(ref, "output", "ad", "ad_meta.json")
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {"per_k": {}}
    meta.update(case=cid, dt_ref=dt_ref, jvp_rule=R.jvp_rule, heater=heater, limiters=lim,
                device=str(jax.devices()[0]), jax=jax.__version__)
    # is t a live argument of f?  (bitwise test on the first and last reference states)
    f0 = jax.jit(f_at(R, 0.0, dt_ref))
    t_irrelevant = True
    for k in (1, n_out):
        u = jnp.asarray(np.load(C.state_path(ref, k, 0)))
        fk = np.asarray(jax.jit(f_at(R, k * out_dt, dt_ref))(u))
        eq = bool(np.array_equal(fk, np.asarray(f0(u))))
        meta["t_irrelevant_k%d" % k] = eq
        t_irrelevant &= eq
    meta["t_irrelevant"] = t_irrelevant
    print("== E3 AD %s: stable tangent, t irrelevant = %s" % (cid, t_irrelevant), flush=True)
    fn = make_fns(R, 0.0, dt_ref) if t_irrelevant else None
    status = "ok"
    for k in range(1, n_out + 1):
        p = C.ad_path(ref, k)
        if os.path.exists(p):
            continue
        if time.time() - T0 > a.wall_budget_s:
            status = "stopped_wall_budget"
            break
        u = jnp.asarray(np.load(C.state_path(ref, k, 0)))
        if not t_irrelevant:
            fn = make_fns(R, k * out_dt, dt_ref)
        t1 = time.time()
        out = np.asarray(jax.block_until_ready(fn(u)))
        wall = time.time() - t1
        if not np.isfinite(out).all():
            status = "nonfinite at k=%d" % k
            print("== E3 AD ABORT " + status, flush=True)
            break
        fe2 = np.load(C.f_path(ref, k))
        d_f = float(np.max(np.abs(out[0] - fe2)))
        C.save_atomic(p, out)
        meta["per_k"][str(k)] = {"wall_s": wall, "max_abs_d1u_minus_f_e2": d_f,
                                 "d1u_bitwise_f_e2": bool(np.array_equal(out[0], fe2))}
        C.json_atomic(meta_p, meta)
        print("== E3 AD %s k=%d wall=%.1fs |d1u - f_E2|max=%.3e" % (cid, k, wall, d_f), flush=True)
    if status == "ok" and "stock_vs_stable_d2u" not in meta:
        k = max(1, n_out // 2)
        Rs = build_residual(case, num, "C", lim, heater, 0.0, dt_ref, stable_tangent=False)
        u = jnp.asarray(np.load(C.state_path(ref, k, 0)))
        fs = f_at(Rs, 0.0, dt_ref)
        d1s = jax.jit(lambda x: jax.jvp(fs, (x,), (fs(x),))[1])(u)
        st = np.load(C.ad_path(ref, k))[1]
        meta["stock_vs_stable_d2u"] = {"k": k, "rel_l2": float(np.linalg.norm(np.asarray(d1s) - st) / np.linalg.norm(st))}
        C.json_atomic(meta_p, meta)
    meta["status"] = status
    C.json_atomic(meta_p, meta)
    print("== E3 AD %s status %s" % (cid, status), flush=True)
    sys.exit(0 if status == "ok" else (4 if status.startswith("stopped") else 3))


if __name__ == "__main__":
    main()
