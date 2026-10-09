"""E13 PART_A measurement 1: temporal order of each residual form on smooth 1D problems, tight solves.
Usage: python order.py <prob> <arm> [M list, default 0.125,0.25,0.5,1,2,4,8]
  -> results/A/order/<prob>__<arm>.json (checkpoint after every M)
Needs results/A/refs/<prob>.npz (from mkref.py).
Per M: dt = M h, T = 64 h.
  one-step error: from the exact 3-level history (u(0), u(dt), u(2dt)), one step to 3 dt, vs the reference u(3 dt);
  global error  : history (u(0), u(dt)), march to T (T/dt - 1 steps; the first step uses the step-1 forms: S2 estimate
                  with the true slope at u_n, RX2s falls back to RX1s), vs the reference u(T).
Errors relative to |u_ref(T) - u_bg| (as E9 part G).  Tight solves (tau_in 1e-9, |G| <= 1e-8 |G0| or stall, 15 passes),
floored norm (mfloor = 1).  Per-step wall limit: cell aborted after WALL seconds in total."""
import json
import os
import sys
import time

import numpy as np

import probs as P
import remedies as R

EU, G = R.EU, R.G
E13 = os.path.abspath(os.path.join(R.HERE, "..", ".."))
OUT = os.path.join(E13, "results", "A", "order")
os.makedirs(OUT, exist_ok=True)
WALL = 3000.0


def jf(u, f, dx):
    e = 1e-7 * (1.0 + np.linalg.norm(u)) / np.linalg.norm(f)
    return (EU.f_euler(u + e * f, dx) - f) / e


def one(Step, un2, un1, un, dx, dt, first):
    fs = [EU.f_euler(v, dx) for v in (un2, un1, un)]
    hist = {"un2": un2, "fn2": fs[0]} if not first else {"Jfn": jf(un, fs[2], dx)}
    return Step(un, un1, fs[2], fs[1], dt, dx, mfloor=1.0, hist=hist).run()


def main():
    prob, arm = sys.argv[1], sys.argv[2]
    refname = prob
    import flswitch                     # floored WENO5-Z eps (arm '<base>_fl<k>'); reference from the same operator
    base, eps = flswitch.flinstall(arm)
    if eps is not None:
        R.ARMS[arm] = R.ARMS[base]
        refname = prob + arm[len(base):]
    Ms = [float(m) for m in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0.125, 0.25, 0.5, 1, 2, 4, 8]
    S = P.setup(prob)
    dx, h, T, ubg = S["dx"], S["h"], S["T"], S["ubg"]
    ref = np.load(os.path.join(E13, "results", "A", "refs", refname + ".npz"))
    uT = ref["uT"]
    scale = float(np.linalg.norm(uT - ubg))
    R.use_tight_a(True)
    Step = R.with_pred(R.ARMS[arm], "tauP1e-3", G.TIGHT)
    fn = os.path.join(OUT, "%s__%s.json" % (prob, arm))
    out = {"doc": __doc__, "prob": prob, "arm": arm, "h": h, "T": T, "scale": scale,
           "ref_self_error_rel_T": float(ref["errT"]) / scale, "rows": []}
    if os.path.exists(fn):
        old = json.load(open(fn))
        out["rows"] = [r for r in old["rows"] if r["M"] not in Ms]
    T0 = time.time()
    for M in Ms:
        key = "M%g" % M
        dt = M * h
        u0, u1, u2, u3 = (ref[key + "_t%d" % k] for k in range(4))
        # one-step error (3-level exact history)
        us, fs_, inf = one(Step, u0, u1, u2, dx, dt, False)
        e1 = float(np.linalg.norm(us - u3) / scale)
        one_info = {"stop": inf["stop"], "passes": inf["passes_total"], "post": {k: v for k, v in inf["post"].items()
                                                                                 if k != "inner"}}
        # global march
        nst = int(round(T / dt)) - 1
        um1, un = u0.copy(), u1.copy()
        fm1, fnn = EU.f_euler(um1, dx), EU.f_euler(un, dx)
        hist = {"Jfn": jf(un, fnn, dx)}
        prev_w = [None, None]
        status, stops, passes, inner, fe, worst = "ok", {}, [], [], [], 0.0
        r5_applied, r5_ratio, fallback, post_stops = 0, [], 0, {}
        tc = time.time()
        for k in range(nst):
            if time.time() - tc > WALL:
                status = "wall limit after %d steps" % k
                break
            hist["w_nm1"], hist["w_nm2"] = prev_w[0], prev_w[1]
            s = Step(un, um1, fnn, fm1, dt, dx, mfloor=1.0, hist=hist)
            unew, fnew, inf = s.run()
            if inf["status"] == "nonfinite" or not np.all(np.isfinite(unew)):
                status = "nonfinite at step %d" % (k + 1)
                break
            stops[inf["stop"]] = stops.get(inf["stop"], 0) + 1
            ps = inf["post"].get("stop")
            if ps:
                post_stops[ps] = post_stops.get(ps, 0) + 1
            passes.append(inf["passes_total"]); inner.append(inf["inner_total"]); fe.append(inf["f_equiv"])
            worst = max(worst, inf["outer"][-1]["G_over_G0"])
            if "applied" in inf["post"]:
                r5_applied += int(inf["post"]["applied"]); r5_ratio.append(inf["post"]["lag_over_est"])
            fallback += int(inf["fallback"])
            prev_w = [inf["w_n"], prev_w[0]]
            hist = {"un2": um1, "fn2": fm1}
            um1, fm1, un, fnn = un, fnn, unew, fnew
        eg = float(np.linalg.norm(un - uT) / scale) if status == "ok" else None
        row = {"M": M, "dt": dt, "one_step_err": e1, "one_step": one_info, "global_err": eg, "status": status,
               "steps": nst, "stops": stops, "post_stops": post_stops, "worst_final_G_over_G0": worst,
               "passes_mean": float(np.mean(passes)) if passes else None,
               "inner_mean": float(np.mean(inner)) if inner else None,
               "f_equiv_mean": float(np.mean(fe)) if fe else None, "r5_applied": r5_applied,
               "r5_lag_over_est_median": float(np.median(r5_ratio)) if r5_ratio else None,
               "r5_lag_over_est_range": [float(min(r5_ratio)), float(max(r5_ratio))] if r5_ratio else None,
               "fallback_steps": fallback, "final_state_file": None, "wall_s": round(time.time() - tc, 1)}
        np.save(os.path.join(OUT, "%s__%s__M%g.npy" % (prob, arm, M)), un)
        row["final_state_file"] = "%s__%s__M%g.npy" % (prob, arm, M)
        out["rows"] = sorted(out["rows"] + [row], key=lambda r: r["M"])
        print(prob, arm, "M", M, "e1 %.3e" % e1, "eg", eg, status, stops, row["passes_mean"], row["f_equiv_mean"],
              round(time.time() - T0), flush=True)
        json.dump(out, open(fn, "w"), indent=1, default=str)
    r = out["rows"]
    for key in ("global_err", "one_step_err"):
        out["slopes_" + key] = [float(np.log2(r[i + 1][key] / r[i][key])) if (r[i][key] and r[i + 1][key]
                                and r[i + 1]["M"] == 2 * r[i]["M"]) else None for i in range(len(r) - 1)]
    json.dump(out, open(fn, "w"), indent=1, default=str)
    print("slopes", out["slopes_global_err"], out["slopes_one_step_err"])


if __name__ == "__main__":
    main()
