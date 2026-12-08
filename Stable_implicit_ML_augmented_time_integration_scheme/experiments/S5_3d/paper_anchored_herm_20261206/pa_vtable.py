"""pa_vtable.py -- the V2 component price table of a paper-anchored case (Sanaa 8 Dec, ruling 3: price the work C of
family A), ALONE on the GPU, by the V2 protocol's OWN functions (lowq_recost/code/rcs.py: state_keys, time_keys,
solve_family, stats; wp16/wp_table.py: summarise + its axpy[n/2..n/8] keys), written in wp_table's table format so that
hermlocked/hl_v2price.WPPrice (wp_report.price_run, the kbar form) prices the campaign's run ledgers unchanged.
Differences from wp_table.table (declared):
  case / problem  pa_ctx.make_ctx(case, the smoke-rescaled coefficient) + jaxfluids_heat.make_problem (the campaign's
                  own f, L, solves) instead of g10p's wiring of TGVL_64
  states          the campaign's SAVED states of the case's h/2 reference (t = 0, 2, 4, 6, 8), not an untimed RK3 regen
  dts             every HERM rung of the case: N = the rung's step count to t = 8, with W x h = 8 (dt = 8 / N exactly)
  net             none (HERM): the nn fields are written as 0 with key 'nn[none]' (never priced: no nn keys in a HERM
                  ledger)
    <jax py> -B pa_vtable.py --run RUN --case A3 --out OUT [--dry]"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
for _d in (os.path.join(S5, "lowq_recost", "code"), os.path.join(S5, "nn2_inloop1", "wp16"), HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
T_STATES = (0.0, 2.0, 4.0, 6.0, 8.0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    keep = {k: os.environ.get(k) for k in ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION")}
    import rcs as R
    for k, v in keep.items():                       # rcs sets these at import: the job's own values stay
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    import wp_table as WT
    import pa_ctx as X
    import pa_run as PR
    import numpy as np
    import jax
    import jax.numpy as jnp
    from integrators.tools import ledger3d as LG, prices3d as PZ
    from integrators.scheme import rhem3 as R3
    from integrators.rhs import jaxfluids_heat as JH
    tag = "main"
    tj = os.path.join(a.out, "tables", "%s__%s.json" % (a.case, tag))
    if os.path.exists(tj) and json.load(open(tj)).get("complete"):
        print("table exists", tj)
        return 0
    coef, nu = PR.scaled(a.run, a.case)
    cx = X.make_ctx(a.case, coef)
    prob = JH.make_problem(cx, cx.norm_weights)
    Ns = []
    for i in range(4):
        m = json.load(open(os.path.join(a.run, "runs", a.case, "rung%d" % i, "meta.json")))
        Ns.append(int(m["n_steps"]))
    shifts = {"G1": float(R3.G1), "G2": complex(R3.G2)}
    tols = R.FAM_TOLS["hermes"]                      # dry: every tolerance too (the joint fits need them)
    reps, nrep, rounds = (R.SOLVE_REPS, R.REP_N, R.REP_ROUNDS) if not a.dry else (2, 3, 1)
    sdir = os.path.join(a.run, "runs", a.case, "ref_h2")
    states = []
    for t in (T_STATES if not a.dry else (0.0,)):
        p = os.path.join(sdir, PR.sname(t) if hasattr(PR, "sname") else "state_t%s.npy" % (("%g" % t).replace(".", "p")))
        states.append(("t%g" % t, t, jnp.asarray(np.load(p))))
    case = argparse.Namespace(prob=prob, u0=states[0][2], h=1.0)
    t0 = time.perf_counter()
    per_state = []
    for nm, c, u in states:
        ts1 = time.perf_counter()
        keys, f0 = R.state_keys(case, u, None, LG, jnp, jax, {})
        n = int(u.size)
        uf, ff = u.reshape(-1), f0.reshape(-1)
        for dv in WT.AXPY_DIV[1:]:
            m = n // dv
            xa, ya = uf[:m] + 0.0, ff[:m] + 0.0
            keys[LG.vkey("axpy", m)] = (lambda xa=xa, ya=ya: xa + 0.3 * ya)
        res = R.time_keys(keys, LG, n=nrep, rounds=rounds)
        fams = {}
        for N in Ns:
            for fam, gname, kind in WT.METHODS["hermes"]:
                fx = R.solve_family(prob, u, shifts[gname], 8.0 / N, kind, LG, jnp, reps=reps, tols=tols)
                fx.update(scheme="hermes", N=N, shift_name=gname, shift=repr(shifts[gname]))
                fams["%s@N%d" % (fam, N)] = fx
        zero = dict(mean=0.0, sd=0.0, median=0.0, min=0.0, max=0.0, n=0, cv=0.0)
        nn = dict(measured=zero, measured_call_with_projection=zero, arith_s=0.0, b_axpy_s=None, a_axpy_s=None,
                  axpy_points=None, points=int(u[0].size), feq_measured=0.0, feq_arith=0.0)
        per_state.append(dict(state=nm, c=c, keys=res, fams=fams, nn=nn, wall_s=time.perf_counter() - ts1))
        print("[pa_vtable] %s %s: f %.4g s, %d families, %.0f s" % (a.case, nm, res["f"]["mean"], len(fams),
                                                                   per_state[-1]["wall_s"]), flush=True)
    agg = WT.summarise(per_state, R)
    rec = dict(complete=True, case=a.case, tag=tag, dry=bool(a.dry), gpu=PZ.gpu_model(),
               utc=time.strftime("%FT%TZ", time.gmtime()), job=os.environ.get("SLURM_JOB_ID"),
               node=os.environ.get("SLURMD_NODENAME"), W=8.0, h_rk3=1.0, coef=coef, nu=nu,
               dts={"hermes": {str(N): 8.0 / N for N in Ns}}, samples=dict(rule="saved ref_h2 states", times=T_STATES),
               nn_net=dict(key="nn[none]", rule="HERM: no net"), per_state=per_state, summary=agg,
               wall_s=time.perf_counter() - t0,
               protocol=dict(rcs="lowq_recost/code/rcs.py V2 functions: state_keys, time_keys, solve_family, stats; "
                                 "wp_table.summarise", tols=list(tols), reps=reps, rep_n=nrep, rounds=rounds))
    os.makedirs(os.path.dirname(tj), exist_ok=True)
    with open(tj, "w") as fh:
        json.dump(rec, fh, default=lambda v: (float(v) if hasattr(v, "__float__") else str(v)))
    ag = os.path.join(a.out, "tables", "agree.json")
    d = json.load(open(ag)) if os.path.exists(ag) else {}
    d[a.case] = {}
    json.dump(d, open(ag, "w"))
    print("[pa_vtable] %s -> %s (%.0f s)" % (a.case, tj, rec["wall_s"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
