"""s8_lref_phaseC.py -- SPEC_partI_Lref_acoustics_20261228 Phase C (section 5): the Stage 3 production machinery (s8_stage3.py,
UNCHANGED file) run with L_ref of one variant as the linear part of EVERY method (HERM(3,1) NEW, Adams-Pade 5 (i), SBDF4,
SBDF5, ARK4; ARK5 stays dropped as in Stage 3 -- the 1-D verification failure, not re-verified), applied / solved by the
same FFT path (s8_lref).  ADDITIVE: everything below is an in-process patch of THIS process and of the children it starts.
    S8_LREF=a|b S8_PART=lambda0+mu python -B s8_lref_phaseC.py stage|pool|child|post|dry --out OUT [--task T] [--coef P]
Patches (recorded in OUT/checks/lref_phaseC.json):
  1. s8_lref.install(S8_LREF): s8_linear.make_prob returns the L_ref problem (the S8_PART label names rows only).
  2. Rungs (spec 5.2): the Stage 3 Courant list plus the coarser spec 4.2 rungs (0.9 ... 9.6); MIN_STEPS 8 (spec 4.2:
     N >= 20 full rung, 8..19 iteration_only -- marked in the report from N, the runs are identical).
  3. Children are started through this file (so they carry patches 1, 2, 4).
  4. Prices: the Stage 3 price child (prices3d.build_price_table, alone on the card) is run unchanged, then the solve keys
     are replaced by DIRECT timings of the FFT solve (prices3d's fit assumes GMRES: with 0 iterations it would price a
     solve at 0) -- solve_r / solve_c = one solve with its (shift, dt) set-up cached, gmres_it_* = 0, solve_setup_* = one
     new dense inverse; the replaced values are kept under prices_prices3d_fit (unused).
  5. Switch S8_PRICE_FPAIR=1 (default off): every price key is also timed between f brackets (s8_price_pair, the
     PRICE_SPREAD_DIAGNOSIS.md fix); C then uses r_k x c_f; the absolute medians are kept as prices_median_abs.
  The L_ref records of every child (reference state, set-ups per (shift, dt), symbol form wall) -> OUT/lref/."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
LADDER_COARSE = (9.6, 7.2, 4.8, 3.6, 2.4, 1.8, 1.2, 0.9)


def patch():
    import s8_lref as LR
    import s8_stage2 as S2
    import s8_stage3 as S3
    v = LR.from_env()
    if v not in ("a", "b"):
        raise SystemExit("s8_lref_phaseC: S8_LREF must be 'a' or 'b' (got %r)" % v)
    LR.install(v)
    import s8_linear as SL
    mk = SL.make_prob
    LR.STATE["probs"] = []

    def _reg(cx, part="lambda0"):
        p = mk(cx, part)
        LR.STATE["probs"].append(p)
        return p
    SL.make_prob = _reg
    base = tuple(S2.COURANT)
    S2.COURANT = tuple(sorted(set(base) | set(LADDER_COARSE), reverse=True))
    S2.MIN_STEPS = 8

    def _launch(a, task, frac):
        import subprocess
        env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="%.3f" % frac)
        log = os.path.join(a.out, "log", "task_%s.log" % task.replace(":", "_").replace(".", "p"))
        os.makedirs(os.path.dirname(log), exist_ok=True)
        fh = open(log, "a")
        p = subprocess.Popen([S3.PY, "-B", os.path.abspath(__file__), "child", "--task", task, "--out", a.out], env=env,
                             stdout=fh, stderr=subprocess.STDOUT, cwd=S3.SI)
        return p, fh
    S3._launch = _launch
    orig_price = S3.child_price

    def child_price(a, plan, D):
        rc = orig_price(a, plan, D)
        fix_prices(a.out, plan, D)
        return rc
    S3.child_price = child_price
    import s8_st3_post as P
    orig_checks = P.checks
    nr = len(S2.COURANT)

    def checks(rows, plan=None, refs=None):          # the post check counts rows per group: here len(COURANT) (18), not 10
        out = orig_checks(rows, plan, refs)
        grp = {}
        for r in rows:
            grp[(r["D"], r["part"], r["method"])] = grp.get((r["D"], r["part"], r["method"]), 0) + 1
        if grp and all(v == nr for v in grp.values()):
            out["fails"] = [f for f in out["fails"] if not f.startswith("group counts != 10")]
            out["ok"] = not out["fails"]
            out["group_count_rule"] = "rows per group = %d (Stage 3 rungs + spec 4.2 coarse rungs)" % nr
        return out
    P.checks = checks
    return dict(variant=v, courant=list(S2.COURANT), courant_stage3=list(base), min_steps=8,
                launch="children through s8_lref_phaseC.py", prices="solve keys by direct FFT-solve timings")


def fix_prices(out, plan, D):
    import jax
    import s8_stage3 as S3
    from integrators.tools import prices3d as PZ
    from integrators.scheme import rhem3 as R3
    import s8_linear as SL
    p = os.path.join(out, "price", "D%g.json" % D)
    rec = json.load(open(p))
    cx, c, rg = S3.make_ctx(plan, D)
    prob = SL.make_prob(cx, plan["part"])
    u0 = cx.S.u
    dt = float(c["dt_max"])
    f0 = prob.f(u0, 0.0)
    L = prob.Lmake(u0)
    new = {}
    for g, kind in ((R3.G1, "r"), (R3.G2, "c")):
        L._setup(g, dt)
        w, _ = L.solve(g, f0, dt)
        jax.block_until_ready(w)
        ts = []
        for _ in range(3):
            t1 = time.perf_counter()
            for _ in range(PZ.N_UNIT):
                w, _ = L.solve(g, f0, dt)
            jax.block_until_ready(w)
            ts.append((time.perf_counter() - t1) / PZ.N_UNIT)
        new["solve_" + kind] = sorted(ts)[1]
        new["gmres_it_" + kind] = 0.0
        su = []
        for i in range(4):
            L.dS.pop((complex(g), float(dt * (2 + i))), None)
            t1 = time.perf_counter()
            jax.block_until_ready(L._setup(g, dt * (2 + i)))
            su.append(time.perf_counter() - t1)
        new["solve_setup_" + kind] = sorted(su[1:])[1]
    import s8_price_pair as PP
    if PP.on():                                          # PRICE_SPREAD_DIAGNOSIS.md 5.2-5.4 (switch S8_PRICE_FPAIR)
        keys, _ = PZ.price_keys(prob, u0, dt)
        keys["solve_r"] = lambda: L.solve(R3.G1, f0, dt)[0]
        keys["solve_c"] = lambda: L.solve(R3.G2, f0, dt)[0]
        ratios, fst = PP.measure(keys)
        rec["prices_fpair"] = dict(ratios=ratios, f_stats=fst, rule="s8_price_pair (f bracket per key, 7 kept rounds)")
    prob.solves = []
    rec["prices_prices3d_fit"] = {k: rec["prices"].get(k) for k in new}
    rec["prices"].update(new)
    if "prices_fpair" in rec:
        rec["prices_median_abs"] = dict(rec["prices"])
        rec["prices"] = PP.apply(rec["prices"], rec["prices_fpair"]["ratios"])
        rec["prices_rule"] = "prices[k] = r_k x c_f (f-paired ratios); absolute medians in prices_median_abs"
    rec["lref_solve_prices"] = dict(new, rule="direct FFT solve timed alone (s8_lref_phaseC.fix_prices)",
                                    symbol_form=L.form, setup_log=L.setup_log)
    S3.wjson(p, rec)
    S3.say("price D=%g L_ref: solve_r %.4g s, solve_c %.4g s, set-up %.4g / %.4g s (c_f %.4g s)" % (
        D, new["solve_r"], new["solve_c"], new["solve_setup_r"], new["solve_setup_c"], rec["prices"]["f"]))


def _records(out):
    import s8_lref as LR
    recs = []
    for p in LR.STATE.get("probs", []):
        L = getattr(p, "_Lref", None)
        if L is not None:
            recs.append(dict(rec=L.rec, setup=L.setup_cost(), setup_log=L.setup_log, n_apply=L.n_apply,
                             n_solve=L.n_solve))
    d = os.path.join(out, "lref")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "lref_%d.json" % os.getpid()), "w") as fh:
        json.dump(dict(variant=LR.STATE.get("installed"), argv=sys.argv, lrefs=recs), fh, indent=1, default=str)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    info = patch()
    import atexit
    import s8_stage3 as S3
    if "--out" in argv:
        out = argv[argv.index("--out") + 1]
        atexit.register(_records, out)
        if argv[0] == "stage":
            S3.wjson(os.path.join(out, "checks", "lref_phaseC.json"), info)
    return S3.main(argv)


if __name__ == "__main__":
    sys.exit(main())
