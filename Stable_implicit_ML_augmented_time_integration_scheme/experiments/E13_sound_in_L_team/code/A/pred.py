"""E13 PART_A measurements 2 + 3: predictor dependence of each residual form, and its answer's distance from the TRUE
root (full WENO5-Z residual), one step, tight solves, floored norm.
Usage: python pred.py <cell,cell,...> <arm,arm,...>  -> results/A/pred/<cell>.json (checkpoint after every arm)
History: exact (u_{n-2}, u_{n-1}, u_n) at t = -2dt, -dt, 0.  Predictors: tau_P 1e-3, tau_P 1e-6, u^P = u_n.
Metrics (population: the one step; all 3N unknowns, 2-norm):
  e1      = |u - u_ref| / |u_ref - u_n|  (u_ref: Richardson fine RK3 from u_n over dt; mean over predictors)
  spread  = max pairwise |u_a - u_b| over the predictors / (e1 |u_ref - u_n|)
  Gtrue   = |G_true(u)| / |G0| for each answer (diagnostic, not counted in costs)
  d_true  = |u - u_true| / (e1 |u_ref - u_n|), u_true = the answer (any arm, predictor tau_P 1e-3) with the smallest
            |G_true| / |G0|, provided it is <= 1e-3 (the full-residual FD-slope noise floor is ~1e-4 |G0| at large dt; the level is reported) (else 'no true root found')."""
import itertools
import json
import os
import sys
import time

import numpy as np

import cells as C
import probs as P
import remedies as R

EU, G, FM = R.EU, R.G, R.FM
E13 = os.path.abspath(os.path.join(R.HERE, "..", ".."))
OUT = os.path.join(E13, "results", "A", "pred")
os.makedirs(OUT, exist_ok=True)
PREDS = ("tauP1e-3", "tauP1e-6", "un")
# declared: inner tolerance 1e-7 (not TIGHT's 1e-9: the FD-product noise floor ~1e-8 makes 1e-9 unreachable, every pass
# then runs to the 300-iteration cap); same for every arm and cell of this comparison
CFGP = dict(G.TIGHT, tau_in=1e-7)
R.ARMS["R4-inf"] = R.make("R4", r4_max=15)


def gtrue_rel(Step, un, un1, fn, fn1, dt, dx, u, g0):
    s = Step(un, un1, fn, fn1, dt, dx, mfloor=1.0)
    L = s.L
    F = FM.F8(L, dt, un, fn - L(un), fn1 - L(un1))
    Gt, _ = s.Geval(u, F, "true")
    return s.norm(Gt) / g0


def main():
    cl, arms = sys.argv[1].split(","), sys.argv[2].split(",")
    sfx = ""
    import flswitch
    sufs = {a[len(flswitch.flsuffix(a)[0]):] for a in arms}
    assert len(sufs) == 1, "never mix operators (floored eps values / production) in one pred file"
    sfx = sufs.pop()
    if sfx:                                     # floored WENO5-Z eps (flswitch): a separate comparison, own files
        flswitch.flinstall(arms[0])
        for a in arms:
            R.ARMS[a] = R.ARMS[flswitch.flsuffix(a)[0]]
    R.use_tight_a(True)
    for cname0 in cl:
        cname = cname0 + sfx
        c = C.cell(cname0)
        dt, dx = c["dt"], c["dx"]
        un2, un1, un = (c["state"](-k * dt) for k in (2, 1, 0))
        fn2, fn1, fn = (EU.f_euler(v, dx) for v in (un2, un1, un))
        fn_ = os.path.join(OUT, cname + ".json")
        res = json.load(open(fn_)) if os.path.exists(fn_) else {"doc": __doc__, "cell": cname, "dt": dt, "arms": {}}
        if "ref_self_err" not in res:
            uref, eref = P.ref_to(un, dt, dx, c["smax"])
            np.save(os.path.join(OUT, cname + "__ref.npy"), uref)
            res["ref_self_err_rel_step"] = eref / float(np.linalg.norm(uref - un))
            res["ref_self_err"] = eref
        uref = np.load(os.path.join(OUT, cname + "__ref.npy"))
        dstep = float(np.linalg.norm(uref - un))
        T0 = time.time()
        for arm in arms:
            sols, info = {}, {}
            for pred in PREDS:
                S = R.with_pred(R.ARMS[arm], pred, CFGP)
                t1 = time.time()
                u1, f1, inf = S(un, un1, fn, fn1, dt, dx, mfloor=1.0, hist={"un2": un2, "fn2": fn2}).run()
                ok = bool(np.all(np.isfinite(u1)))
                sols[pred] = u1
                np.save(os.path.join(OUT, "%s__%s__%s.npy" % (cname, arm, pred)), u1)
                info[pred] = {"status": inf["status"], "stop": inf["stop"], "passes_total": inf["passes_total"],
                              "final_G_over_G0": inf["outer"][-1]["G_over_G0"] if inf["outer"] else None,
                              "post": {k: v for k, v in inf["post"].items() if k != "inner"},
                              "inner_total": inf["inner_total"], "f_equiv": inf["f_equiv"], "cnt": inf["cnt"],
                              "err_rel_step": float(np.linalg.norm(u1 - uref) / dstep) if ok else None,
                              "Gtrue_over_G0": gtrue_rel(S, un, un1, fn, fn1, dt, dx, u1, inf["G0"]) if ok else None,
                              "wall": round(time.time() - t1, 1)}
            errs = [info[p]["err_rel_step"] for p in PREDS if info[p]["err_rel_step"] is not None]
            e1 = float(np.mean(errs)) if errs else None
            pairs = {"%s|%s" % (a, b): float(np.linalg.norm(sols[a] - sols[b]) / dstep)
                     for a, b in itertools.combinations(PREDS, 2)}
            res["arms"][arm] = {"runs": info, "e1": e1, "pairs_rel_step": pairs,
                                "spread_over_e1": float(max(pairs.values()) / e1) if e1 else None}
            print(cname, arm, "e1", e1, "spread/e1", res["arms"][arm]["spread_over_e1"],
                  {p: (info[p]["stop"], info[p]["passes_total"], info[p]["Gtrue_over_G0"]) for p in PREDS},
                  round(time.time() - T0), flush=True)
            json.dump(res, open(fn_, "w"), indent=1, default=str)
        # true root and distances
        cand = [(r["runs"]["tauP1e-3"]["Gtrue_over_G0"], a) for a, r in res["arms"].items()
                if r["runs"]["tauP1e-3"]["Gtrue_over_G0"] is not None]
        cand.sort()
        if cand and cand[0][0] <= 1e-3:
            ut = np.load(os.path.join(OUT, "%s__%s__tauP1e-3.npy" % (cname, cand[0][1])))
            res["true_root_from"] = cand[0][1]
            res["true_root_Gtrue_over_G0"] = cand[0][0]
            res["true_root_err_rel_step"] = float(np.linalg.norm(ut - uref) / dstep)
            for a, r in res["arms"].items():
                u = np.load(os.path.join(OUT, "%s__%s__tauP1e-3.npy" % (cname, a)))
                r["d_true_over_e1"] = float(np.linalg.norm(u - ut) / dstep / r["e1"]) if r["e1"] else None
        else:
            res["true_root_from"] = "no true root found (best |G_true|/|G0| = %s)" % (cand[0] if cand else None,)
        json.dump(res, open(fn_, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
