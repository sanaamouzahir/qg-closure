"""E13 PART_E: laptop time ratios of every counted operation, per problem state (N = 128), relative to t_f = one full f
(WENO5-Z + HLLC + heat).  Median of 7 repeats of a 200-call loop.  Writes results/E/timing_N<N>.json."""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stepE as SE  # noqa: E402
import problems as PB  # noqa: E402

EH, LA, SF = SE.EH, SE.LA, SE.SF
N = int(sys.argv[1]) if len(sys.argv) > 1 else 128


def tm(fn, n=200, rep=7):
    out = []
    for _ in range(rep):
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        out.append((time.perf_counter() - t0) / n)
    return float(np.median(out))


res = {"doc": __doc__, "N": N, "rows": {}}
for name in ("wave", "heater", "spot", "pulse"):
    P = PB.build(name, N)
    U, dx, k0 = P["U0"], P["dx"], P["kap0"]
    cfg = dict(SE.SIL, M="elim")
    SE.set_weights("relaxed")
    s = SE.StepE(U, U, EH.f_full(U, dx, k0), EH.f_full(U, dx, k0), 10 * P["h_rk3"], dx, k0, cfg)
    sh = SE.StepE(U, U, EH.f_full(U, dx, k0), EH.f_full(U, dx, k0), 10 * P["h_rk3"], dx, k0, dict(cfg, M="heat_er"))
    v = np.random.default_rng(0).standard_normal(U.shape) * 1e-3 * np.abs(U).max(axis=1, keepdims=True)
    e = v[2].copy()
    g = SE.B.GAMMA_W * 10 * P["h_rk3"]
    wts = SF.weights_at(U)
    t = {}
    t["f"] = tm(lambda: EH.f_full(U, dx, k0))
    t["f_frozen"] = tm(lambda: SE.f_frozen_h(U, dx, wts, k0))
    t["wcap"] = tm(lambda: SF.weights_at(U))
    t["Lh"] = tm(lambda: s.hj.apply(v))
    t["LEE"] = tm(lambda: s.hj.LEE(e))
    t["Lac"] = tm(lambda: s.Lac(v))
    t["Sel"] = tm(lambda: s.ac.S(e, g))
    t["Sh"] = tm(lambda: sh.Dcv * e - g * LA.Lk(sh.kf, e, dx))
    t["elim"] = tm(lambda: (e - g * LA.D6(s.ac.bg.h * v[1], dx), v[1] - g * LA.D6(e, dx), v[0] - g * LA.D6(v[1], dx)))
    t["vec_axpy_3N"] = tm(lambda: v + 0.3 * v)
    r = {k: t[k] / t["f"] for k in t}
    res["rows"][name] = {"t_s": t, "ratio_to_f": r}
    print(name, {k: round(x, 4) for k, x in r.items()}, "t_f %.3e s" % t["f"], flush=True)
json.dump(res, open(os.path.join(HERE, "..", "..", "results", "E", "timing_N%d.json" % N), "w"), indent=1)
