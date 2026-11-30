"""rc_spincheck.py -- TO_LANE_2D_001 ruling 1b (report only, not blocking): the ARK3 spin-up path under K = lambda T^3 /
rho, 64^2, lambda 0.01, against the RK3 state of the item-6 test at t = 2:
  ARK3 warm (rc_legs.ark3_warm, the sweep's spin-up scheme) from the paper's u(0) to t = 2 at acoustic CFL 0.6 (the
  sweep's own n = ceil(2 x 5.485 x 64 / 0.6)) and at CFL 0.3 (2n), on the production f (HLLC), checkpointed (rc_ckpt);
  relative L2 difference of each against the item-6 RK3 state (state_radiative_t2.000.npy, RK3 at the spin-up step
  0.9 sqrt3 / |lambda_max|: its own error is far below ARK3's at these steps); expected ratio ~ 8 (order 3) when the
  step is halved.  Also: the 0.6 state against the sweep's stored start file (same scheme, same n -> bit-identical
  expected) when RC_SWEEP_RUN is given.
    <jax py> -B rc_chain.py entry rc_spincheck.py --rk3 STATE.npy --out DIR [--sweep-run RUN]"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LKD = os.path.join(os.path.dirname(HERE), "lecoanet_kh2d")
for _d in (LKD, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rk3", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sweep-run", default=None)
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--lam", type=float, default=0.01)
    a = ap.parse_args(argv)
    import numpy as np
    import lk_ctx as LC
    import lk_chain as LKC
    import rc_ckpt as CK
    import rc_legs as RL
    LC.enable_x64()
    import jax.numpy as jnp
    from integrators.rhs import jaxfluids_heat as JH
    cx = LC.make_ctx(a.N, a.lam, flux="hllc")
    LKC.slab_norm(cx)
    prob = JH.make_problem(cx, cx.norm_weights)
    u0 = jnp.asarray(cx.S.u)
    rk3 = np.load(a.rk3)
    nrm = lambda x: float(np.linalg.norm(np.ravel(x)))       # noqa: E731
    res = dict(N=a.N, lam=a.lam, rk3=a.rk3, runs={})
    n6 = RL.spin_steps(a.N, 2.0)
    for tag, n in (("cfl0.6", n6), ("cfl0.3", 2 * n6)):
        dt = 2.0 / n
        d = os.path.join(a.out, "ark3_%s" % tag)
        r = CK.march(RL.ark3_warm(prob), u0, 0.0, dt, n, d, dict(case="spincheck", n=n, dt=repr(dt)), np, jnp,
                     log=print)
        u = np.asarray(r["u"])
        np.save(os.path.join(a.out, "state_ark3_%s_t2.npy" % tag), u)
        res["runs"][tag] = dict(n=n, dt=dt, status=r["status"], wall_s=r["wall_s"],
                                rel_l2_vs_rk3=nrm(u - rk3) / nrm(rk3))
    e6, e3 = res["runs"]["cfl0.6"]["rel_l2_vs_rk3"], res["runs"]["cfl0.3"]["rel_l2_vs_rk3"]
    res["ratio_0.6_over_0.3"] = e6 / e3 if e3 > 0 else None
    res["observed_order"] = math.log(e6 / e3, 2) if (e3 > 0 and e6 > 0) else None
    if a.sweep_run:
        p = os.path.join(a.sweep_run, "cases", LKC.label(a.N, a.lam), "setup.json")
        try:
            su = json.load(open(p))
            us = np.load(su["start"]["path"])
            u6 = np.load(os.path.join(a.out, "state_ark3_cfl0.6_t2.npy"))
            res["sweep_start_vs_cfl0.6"] = dict(bit_equal=bool(np.array_equal(us, u6)), rel_l2=nrm(us - u6) / nrm(us),
                                                path=su["start"]["path"])
        except (OSError, ValueError, KeyError) as ex:
            res["sweep_start_vs_cfl0.6"] = dict(error=str(ex))
    res["rule"] = __doc__.split("\n")[0]
    with open(os.path.join(a.out, "spincheck.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print("rc_spincheck: rel l2 vs RK3: CFL 0.6 %.3e, CFL 0.3 %.3e, ratio %s" % (e6, e3, res["ratio_0.6_over_0.3"]),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
