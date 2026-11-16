"""wp_check.py -- two offline checks for the work-precision job (coordinator STOP, 16 Nov), CPU:
  arith   the in-loop scorecard's arithmetic net cost recomputed by ITS OWN function (nof.price, i.e. hfa_report.flat_run
          on the locked table) on stored HERMES rows (round 5's KH x1 / TGV x1 champion runs) and compared with their
          summaries; per-call value = C_nn_arith / net calls
  fit     the V2 quadratic fit on real solve points: rcs.solve_family with the FULL tolerance list (rcs.FAM_TOLS) for one
          HERM family and one ARK family at the start state, then wp_table.summarise (the job's own path); fits must
          be finite (cold and joint)
    <py> -B wp_check.py arith --run-dir D [--run-dir D2]
    <jax py> -B wp_check.py fit --case KHr_64 [--reps 2]"""
import argparse
import json
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
INL = os.path.dirname(CODE)
S5 = os.path.dirname(INL)
SI = os.path.dirname(os.path.dirname(S5))
for _d in (os.path.join(S5, "g10p_test", "code"), os.path.join(S5, "code"), os.path.join(S5, "lowq_recost", "code"),
           os.path.join(S5, "nn2_netonoff", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)


def arith(a):
    import nof
    ok = True
    for d in a.run_dir:
        row = json.load(open(os.path.join(d, "row.json")))
        sm = json.load(open(os.path.join(d, "summary.json")))
        cost, _p = nof.price(row, False)
        nn = sum(int(v) for k, v in (row.get("ledger") or {}).items() if str(k).startswith("nn["))
        s0 = sm.get("cost") or {}
        same = abs((cost.get("cost_head") or 0) - (s0.get("cost_head") or -1)) < 1e-6 and \
            abs((cost.get("C_nn_arith") or 0) - (s0.get("C_nn_arith") or -1)) < 1e-6
        ok = ok and same
        print("[wp_check arith] %s: recomputed cost_head %r (stored %r), C_nn_arith %r (stored %r), net calls %d, per call "
              "%.4g f; match %s; table %s" % (d, cost.get("cost_head"), s0.get("cost_head"), cost.get("C_nn_arith"),
                                               s0.get("C_nn_arith"), nn, (cost.get("C_nn_arith") or 0) / max(nn, 1), same,
                                               cost.get("price_table")), flush=True)
    return 0 if ok else 1


def fit(a):
    t0 = time.time()
    import rcs as R
    import wp_table as WT
    import g10p as G1
    L, H = G1.wire()
    F = L.F
    R.CASE_OF[0] = a.case
    ns = argparse.Namespace(out=os.environ["G10P_SRC_OUT"], work=os.environ["G10P_SRC_WORK"], case=a.case, window=None,
                            toy_base=None, grid_every=None)
    case, rf, rrec, rel = F._wire(ns)
    from integrators.tools import ledger3d as LG
    from integrators.scheme import rhem3 as R3
    from integrators.baseline import ark3 as A3m
    import jax
    import jax.numpy as jnp
    print("[wp_check fit] jax devices %s; wiring %.0f s" % (jax.devices(), time.time() - t0), flush=True)
    W = float(case.spec["cend"])
    u = case.u0
    fams = {}
    for fam, g, kind, meth, N in (("hermes_r", float(R3.G1), "r", "hermes", 80 if a.case == "KHr_64" else 65),
                                  ("ark3_r", float(A3m.G), "r", "ark3", 100 if a.case == "KHr_64" else 85)):
        t1 = time.time()
        fx = R.solve_family(case.prob, u, g, W * case.h / N, kind, LG, jnp, reps=a.reps, tols=R.FAM_TOLS[meth])
        fams["%s@N%d" % (fam, N)] = fx
        print("[wp_check fit] %s N %d: %d points, its %s, %.0f s" % (fam, N, len(fx["points"]),
                                                                   sorted(set(p["its"] for p in fx["points"])),
                                                                   time.time() - t1), flush=True)
    keys = R.time_keys({"f": lambda: case.prob.f(u, 0.0)}, LG, n=3, rounds=1)
    ps = [dict(state="c0", c=0.0, keys=keys, fams=fams, nn=dict(feq_measured=0.0, feq_arith=0.0,
                                                                  measured=dict(mean=0.0), arith_s=0.0))]
    S = WT.summarise(ps, R)
    ok = True
    for k, d in S["fams"].items():
        for mode in ("cold", "joint"):
            v = {p: d[mode][p]["mean"] for p in ("a", "b", "c2", "w")}
            fin = all(isinstance(v[p], float) for p in ("a", "b", "c2"))
            ok = ok and fin
            print("[wp_check fit] %s %s: a %s b %s c2 %s w %s r2_min %s finite %s" % (
                k, mode, v["a"], v["b"], v["c2"], v["w"], d[mode]["r2_min"], fin), flush=True)
    print("[wp_check fit] %s (%.0f s)" % ("OK" if ok else "FAILED", time.time() - t0), flush=True)
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("arith", "fit"))
    ap.add_argument("--run-dir", action="append", default=[])
    ap.add_argument("--case", default="KHr_64")
    ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args(argv)
    return arith(a) if a.cmd == "arith" else fit(a)


if __name__ == "__main__":
    sys.exit(main())
