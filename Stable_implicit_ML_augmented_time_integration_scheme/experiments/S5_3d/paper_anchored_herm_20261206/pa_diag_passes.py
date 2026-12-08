"""pa_diag_passes.py -- DIAGNOSTIC ONLY (Sanaa 8 Dec, check 4): one full HERM step of C0 at the CFL-0.18 rung from a
saved state, run for a FIXED number of passes with the rate test AND the exit rule OFF (declared; the lock is otherwise
built and checked exactly as the campaign's), recording |D_k| at every pass in units of the step's stop threshold
T = newton_tol x nu.  The start ramp (march3 'ramp1d', the campaign's restart rule) runs with the lock's own rules; only
the FIRST full step after it uses the replaced decision: 'continue' for k < NPASS - 1, then 'stop'.
    <jax py> -B pa_diag_passes.py --state STATE.npy --meta META.json --normw NORM_W.npy --out OUT.json [--npass 30]"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--normw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--npass", type=int, default=30)
    ap.add_argument("--t", type=float, default=4.0)
    a = ap.parse_args()
    import numpy as np
    import pa_ctx as X
    import pa_run as R
    import jax.numpy as jnp
    from integrators.scheme import march3
    meta = json.load(open(a.meta))
    U = np.load(a.state)[:5]
    cx = X.make_ctx(meta["case"], float(meta["coef"]), u=jnp.asarray(U), t=a.t, h=float(meta["h_rk3"]),
                    flux_d=float(meta["flux_d"]))
    cx.norm_weights = jnp.asarray(np.load(a.normw))
    os.environ.setdefault("PA_TEST_NO_OPTS", "1")

    class _A(object):
        out = os.path.dirname(os.path.abspath(a.out))
    sch, prob, diff, live = R.scheme_checked(_A(), cx)
    dt = float(meta["dt"])
    passes, state = [], dict(armed=False, done=False)
    orig = sch._v3_decide

    def diag_decide(it, nd, nu, q, floor, e_ref=None):
        if not state["armed"]:
            return orig(it, nd, nu, q, floor, e_ref)
        T = float(floor) * float(nu)
        passes.append(dict(k=int(it), D=float(nd), T=T, D_over_T=float(nd) / T, q=(None if q is None else float(q))))
        if it < a.npass - 1:
            return "continue", None
        state["armed"], state["done"] = False, True
        return "stop", "floor"
    sch._v3_decide = diag_decide

    def on_start(S, srecs):
        state["armed"] = True                      # the next full step is the diagnostic one
    t0 = time.time()
    status = None
    try:
        res = march3.march(sch, cx.S.u, a.t, dt, a.t + 4.0 * dt, start="ramp1d", on_start=on_start)
        status = res["status"]
    except Exception as ex:                        # noqa: BLE001
        status = "%s: %s" % (type(ex).__name__, ex)
    import jax
    rec = dict(diagnostic="one full step, %d passes, rate test + exit rule OFF (declared)" % a.npass, case=meta["case"],
               rung=meta.get("rung"), cfl=meta.get("cfl"), dt=dt, t_state=a.t, state=a.state, passes=passes,
               status=status, completed=state["done"], wall_s=time.time() - t0, live=live, options_diff=diff,
               device=str(jax.devices()[0]))
    if passes:
        r = [p["D_over_T"] for p in passes]
        kmin = int(min(range(len(r)), key=lambda i: r[i]))
        rec["min_D_over_T"], rec["k_at_min"] = r[kmin], kmin
    json.dump(rec, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k not in ("passes", "live")}))
    for p in passes:
        print("k %2d  |D|/T %.4g  q %s" % (p["k"], p["D_over_T"], p["q"]))
    return 0 if state["done"] else 4


if __name__ == "__main__":
    sys.exit(main())
