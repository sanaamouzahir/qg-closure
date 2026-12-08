"""pa_diag_flux.py -- ONE-change diagnostic for the Johnsen anchor (A0): the campaign's explicit reference (SSP-RK3,
pa_run.rk3_stepper, same dt as campaign_3d_2/runs/A0/ref_h, same 64^3 case, same linear upwind-5 reconstruction and
numerical setup) with the convective Riemann flux switched from the campaign's smooth Rusanov (d = 0.1 x mean sound
speed) to the setup's stock HLLC.  Nothing else differs.  States saved at t = 0, 3.5, 5 (Johnsen Table 3 times);
KE and enstrophy by pa_anchor_post.ke_enstrophy (the same definitions as the campaign's anchor check).
    <jax py> -B pa_diag_flux.py --out DIR --dt DT [--t-end 5.0] [--flux hllc|smooth]"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dt", type=float, required=True)
    ap.add_argument("--t-end", type=float, default=5.0)
    ap.add_argument("--flux", default="hllc", choices=("hllc", "smooth"))
    a = ap.parse_args()
    import pa_ctx as X
    import pa_run as R
    import pa_anchor_post as AP
    import numpy as np
    import jax
    import jax.numpy as jnp
    import lk_ctx as LC
    os.makedirs(a.out, exist_ok=True)
    cx = X.make_ctx("A0", 0.0, flux=a.flux)
    lam = LC.lambda_max(cx.ops, cx.S.u)
    rec = dict(case="A0", flux=a.flux, flux_info=dict(cx.info["flux"]), dt=a.dt, lambda_max=lam,
               stab=a.dt * lam / math.sqrt(3.0), ic=R.ic_check(np, cx), t_end=a.t_end)
    if rec["stab"] > 1.0:
        rec["status"] = "refused: dt lambda / sqrt 3 > 1"
        json.dump(rec, open(os.path.join(a.out, "diag.json"), "w"), indent=1)
        return 2
    step = R.rk3_stepper(jax, jnp, cx, a.dt, False)
    U = cx.S.u
    dx = 2.0 * math.pi / U.shape[1]
    vals = {"0.0": AP.ke_enstrophy(np.asarray(U), dx)}
    R.save_state(np, a.out, 0.0, U)
    n_out = int(round(0.1 / a.dt))
    n_tot = int(round(a.t_end / a.dt))
    w0 = time.time()
    for k in range(1, n_tot + 1):
        U = step(U)
        if k % n_out == 0:
            t = k * a.dt
            if not bool(jnp.all(jnp.isfinite(U))):
                rec["status"] = "non-finite at t %.3f" % t
                break
            for ts in (3.5, 5.0):
                if abs(t - ts) < 0.5 * a.dt:
                    R.save_state(np, a.out, ts, U)
                    vals[repr(ts)] = AP.ke_enstrophy(np.asarray(U), dx)
    rec.setdefault("status", "ok")
    rec["wall_s"] = time.time() - w0
    rec["values"] = vals
    if "3.5" in vals:
        rec["Z35_over_Z0_c4"] = vals["3.5"]["Z_c4"] / vals["0.0"]["Z_c4"]
        rec["Z35_over_Z0_spec"] = vals["3.5"]["Z_spec"] / vals["0.0"]["Z_spec"]
    if "5.0" in vals:
        rec["KE5_over_KE0"] = vals["5.0"]["KE"] / vals["0.0"]["KE"]
    json.dump(rec, open(os.path.join(a.out, "diag.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k != "values"}))
    return 0 if rec["status"] == "ok" else 4


if __name__ == "__main__":
    sys.exit(main())
