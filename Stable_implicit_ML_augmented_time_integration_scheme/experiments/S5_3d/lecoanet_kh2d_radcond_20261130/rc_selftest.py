"""rc_selftest.py -- the smoke's LEG identity (TO_LANE_2D_004): ARK3 warm and ARK4 warm through rc_ckpt.march from the
case's warmed start (the reference record's start file, its smooth flux d, h_RK3), at leg B's step dt_min / 2:
  uninterrupted   STEPS steps in one march
  resumed         a march stopped after STEPS / 2 steps (checkpoint written), then a NEW scheme object resumed from the
                  checkpoint to STEPS
must agree BIT FOR BIT (np.array_equal on the final state and on every warm-start stage solution).
    <jax py> -B rc_chain.py entry rc_selftest.py --run RUN --case C --out JSON [--steps 12]"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LKD = os.path.join(os.path.dirname(HERE), "lecoanet_kh2d")
for _d in (LKD, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=12)
    a = ap.parse_args(argv)
    import numpy as np
    import lk_ctx as LC
    import lk_chain as LKC
    import rc_ckpt as CK
    import rc_legs as RL
    import rc_phys as RP
    LC.enable_x64()
    import jax.numpy as jnp
    from integrators.rhs import jaxfluids_heat as JH
    c = LKC.case_of_label(a.case)
    su = json.load(open(os.path.join(a.run, "cases", a.case, "setup.json")))
    rp = None
    for root, _d, fs in os.walk(os.path.join(a.run, "ref_out")):
        if a.case + ".json" in fs:
            rp = os.path.join(root, a.case + ".json")
    ref = json.load(open(rp))
    u0 = jnp.asarray(np.load(ref["start"]["path"]))
    h = float(ref["h_rk3"])
    cx = LC.make_ctx(c["N"], c["lam"], u=u0, t=float(ref["start"]["t0"]), h=h, flux="smooth",
                     flux_d=float(ref["smooth_flux"]["d"]))
    LKC.slab_norm(cx)
    prob = JH.make_problem(cx, cx.norm_weights)
    T = float(su["window_rule"]["T_window"])
    N = RL.herm_n_min(su, T)
    dt = T / (2 * N)
    res = dict(case=a.case, N_min=N, dt=dt, steps=a.steps, schemes={})
    base = os.path.join(a.run, "selftest_legs", "pid%d" % os.getpid())     # a NEW folder per call (nothing deleted)
    for name, mk in (("ark3", RL.ark3_warm), ("ark4", RL.ark4_warm)):
        dA, dB = os.path.join(base, name, "uninterrupted"), os.path.join(base, name, "resumed")
        key = dict(case=a.case, scheme=name, dt=repr(dt), n=a.steps)
        sA = mk(prob)
        rA = CK.march(sA, u0, 0.0, dt, a.steps, dA, key, np, jnp)
        sB1 = mk(prob)
        rB1 = CK.march(sB1, u0, 0.0, dt, a.steps, dB, key, np, jnp, stop_after=a.steps // 2)
        sB2 = mk(prob)
        rB2 = CK.march(sB2, u0, 0.0, dt, a.steps, dB, key, np, jnp)
        same_u = bool(np.array_equal(np.asarray(rA["u"]), np.asarray(rB2["u"])))
        ws_same = sorted(sA._ws) == sorted(sB2._ws) and all(
            np.array_equal(np.asarray(sA._ws[k]), np.asarray(sB2._ws[k])) for k in sA._ws)
        res["schemes"][name] = dict(status=[rA["status"], rB1["status"], rB2["status"]], resumed_from=rB2["resumed_from"],
                                    final_state_bit_equal=same_u, warm_solutions_bit_equal=bool(ws_same),
                                    max_abs_diff=float(np.max(np.abs(np.asarray(rA["u"]) - np.asarray(rB2["u"])))),
                                    ok=bool(same_u and ws_same and rA["status"] == "ok" and rB2["status"] == "ok" and
                                            rB2["resumed_from"] == a.steps // 2))
    res["ok"] = all(v["ok"] for v in res["schemes"].values())
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print("rc_selftest %s: %s" % (a.case, {k: v["ok"] for k, v in res["schemes"].items()}), flush=True)
    _ = RP
    return 0 if res["ok"] else 5


if __name__ == "__main__":
    sys.exit(main())
