"""wp_table.py -- the V2 component price table of the work-precision job (16 Nov), per flow (KHr_64 / TGVL_64), ALONE on
the L40S.  The recost table protocol (lowq_recost/code/rcs.py of 1b542438, V2 quadratic solve model) through rcs's OWN
functions, unchanged: sample states (rcs.gen_states: start, W/4, W/2, 3W/4 by an untimed RK3 at h/4, and T), every
component key (rcs.state_keys + rcs.time_keys), the shifted-solve families (rcs.solve_family: cold + warm points at
rcs.FAM_TOLS, reps), here at EACH method's own dts (--dts method:N,N,..; Sanaa: its smallest, base and largest rung,
and every rung of a method whose 3-dt fits disagree), the RK3 / RK4 fused steps at their dts, and the net forward
'nn[<champion>]' BOTH ways:
  measured   the champion's zero-mean net (round 5, zm 6ae0b75c...) loaded by the production loader (il_net.activate,
             nzm.activate, models.load_net) and called through rhem3's own net path sch._nn (ledger key, SyncTimer, the
             scheme's synchronised timer) inside the nzm projection INSTALLED on a real g10p scheme (nzm.install), so the
             guard 'a zero-mean net was called outside an installed projection' is satisfied the production way.  The
             feature builder is replaced by the state tiled to cin channels (feature builds are excluded from the cost;
             the forward's arithmetic does not depend on the input values).
  arithmetic (MAC/pt + tanh/pt) x 64^3 x b_axpy, b_axpy = the least-squares slope of axpy[n] vs n (n, n/2, n/4, n/8),
             the cost3d.nn_arith_overrides rule.
Every price / f of the same state and session; table values = mean over states (spreads kept).  The wiring = the
in-loop runs' (g10p.wire; run_ltj2's smooth-flux reference record, READ ONLY).
    <jax py> -B wp_table.py table --case C --out OUT --work W --dts hermes:20,80,1280 ark3:100,428,731 ... [--tag T]
    <jax py> -B wp_table.py dry   --case C --out OUT --work W --dts ...   (state c0 only, 2 tolerances, 2 reps)
Exit 0 ok; 1 failed."""
import argparse
import hashlib
import json
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
INL = os.path.dirname(CODE)
S5 = os.path.dirname(INL)
SI = os.path.dirname(os.path.dirname(S5))
for _d in (os.path.join(S5, "g10p_test", "code"), os.path.join(S5, "code"), os.path.join(S5, "lowq_recost", "code"),
           os.path.join(INL, "code"), os.path.join(S5, "nn2_lock2", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)

METHODS = {"hermes": (("hermes_r", "G1", "r"), ("hermes_c", "G2", "c")), "ark3": (("ark3_r", "A3G", "r"),),
           "ark4": (("ark4_r", "A4G", "r"),), "rk3": (), "rk4": ()}
AXPY_DIV = (1, 2, 4, 8)


def say(m):
    print("[wp_table %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    t = p + ".tmp.%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(t, p)


def parse_dts(items):
    out = {}
    for it in items or []:
        m, ns = it.split(":")
        if m not in METHODS:
            raise SystemExit("wp_table: method %s not in %s" % (m, list(METHODS)))
        out[m] = sorted(set(int(x) for x in ns.split(",") if x))
    return out


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class NNTimer:
    """the champion's zero-mean net through rhem3's _nn inside an installed nzm projection (see the module doc)"""

    def __init__(self, H, NJ, case, LG, jnp):
        import g10p as G1
        import il_net
        import nzm
        il_net.activate()
        nzm.activate()
        from ml3d.g7 import models as Mo
        zdir = os.environ["WP_NET_ZM"]
        want = os.environ["WP_NET_ZM_SHA256"].strip().lower()
        got = sha_file(os.path.join(zdir, "weights.pkl"))
        if got != want:
            raise SystemExit("wp_table: net sha %s != %s" % (got, want))
        net = Mo.load_net(zdir)
        if not isinstance(net, nzm.ZeroMeanNet):
            raise SystemExit("wp_table: %s did not load as a ZeroMeanNet" % zdir)
        sch = G1.make_scheme(H, NJ, case, "g10p")
        sch.pass_net = net
        self.timer = LG.SyncTimer(True)
        sch.timer = self.timer
        self.cin = int(net.meta["cin"])
        self.key = LG.net_key(net)
        self.jnp = jnp
        self.u = None

        def host(d, d_prev, u, un, h, q_in):
            return sch._nn(sch.pass_net, self.x)
        sch._nn2_corr = host
        nzm.install(sch)
        self.sch, self.net = sch, net
        self.rec = dict(dir=zdir, weights_sha256=got, key=self.key, cin=self.cin, cout=net.meta.get("cout"),
                        macs_per_point=int(net.meta["macs_per_point"]), tanh_per_point=int(net.meta.get("tanh_per_point")
                                                                                             or 0),
                        nzm_installed=bool(getattr(sch, "nzm_installed", False)), scheme=type(sch).__name__,
                        rule="rhem3 sch._nn (ledger atomic + SyncTimer) inside nzm.install's armed _nn2_corr")

    def bind(self, u):
        jnp = self.jnp
        self.x = jnp.concatenate([u] * (self.cin // u.shape[0] + 1), axis=0)[:self.cin]
        self.d = 1e-3 * u
        self.u = u

    def call(self):
        return self.sch._nn2_corr(self.d, None, self.u, self.u, 1.0, 0.5)

    def time(self, n, rounds, LG):
        LG.block(self.call())
        ts, tw = [], []
        for _ in range(rounds):
            for _i in range(n):
                t0 = self.timer.t.get(self.key, 0.0)
                t1 = time.perf_counter()
                LG.block(self.call())
                tw.append(time.perf_counter() - t1)
                ts.append(self.timer.t[self.key] - t0)
        return ts, tw


def table(a, dry=False):
    tag = a.tag or ("dry" if dry else "main")
    tj = os.path.join(a.out, "tables", "%s__%s.json" % (a.case, tag))
    if os.path.exists(tj) and json.load(open(tj)).get("complete"):
        say("table %s exists" % tj)
        return 0
    import rcs as R
    import g10p as G1
    L, H = G1.wire()
    F = L.F
    import nnj as NJ
    R.CASE_OF[0] = a.case
    ns = argparse.Namespace(out=os.environ["G10P_SRC_OUT"], work=os.environ["G10P_SRC_WORK"], case=a.case, window=None,
                            toy_base=None, grid_every=None)
    case, rf, rrec, rel = F._wire(ns)
    from integrators.tools import ledger3d as LG, prices3d as PZ, cost3d as C3
    from integrators.scheme import rhem3 as R3
    from integrators.baseline import ark3 as A3m, ark4 as A4m, rk3 as RK, rk4 as RK4
    import jax
    import jax.numpy as jnp
    import numpy as np
    W = float(case.spec["cend"])
    dts = parse_dts(a.dts)
    shifts = {"G1": float(R3.G1), "G2": complex(R3.G2), "A3G": float(A3m.G), "A4G": float(A4m.G)}
    t0 = time.perf_counter()
    if dry:
        states, ginfo = [("c0", 0.0, case.u0)], dict(rule="dry: the start state only")
        tols = {k: v[:2] for k, v in R.FAM_TOLS.items()}
        reps, nrep, rounds = 2, 3, 1
    else:
        states, ginfo = R.gen_states(case, rf, LG, np, jax, a.work, n_gen=int(4 * W))
        tols, reps, nrep, rounds = dict(R.FAM_TOLS), R.SOLVE_REPS, R.REP_N, R.REP_ROUNDS
    say("table %s (%s): %d states, dts %s" % (a.case, tag, len(states), dts))
    nnt = NNTimer(H, NJ, case, LG, jnp)
    per_state = []
    for nm, c, u in states:
        ts1 = time.perf_counter()
        keys, f0 = R.state_keys(case, u, NJ, LG, jnp, jax, {})
        n = int(u.size)
        uf, ff = u.reshape(-1), f0.reshape(-1)
        for dv in AXPY_DIV[1:]:
            m = n // dv
            xa, ya = uf[:m] + 0.0, ff[:m] + 0.0
            keys[LG.vkey("axpy", m)] = (lambda xa=xa, ya=ya: xa + 0.3 * ya)
        res = R.time_keys(keys, LG, n=nrep, rounds=rounds)
        s3 = RK.make_rk3(case.prob._f, jit=jax.jit)
        s4 = RK4.make_rk4(case.prob._f, jit=jax.jit)
        sk = {}
        for meth, st in (("rk3", s3), ("rk4", s4)):
            for N in dts.get(meth, []):
                sk["step[%s]@N%d" % (meth, N)] = (lambda st=st, dt=W * case.h / N: st(u, dt))
        if sk:
            res.update(R.time_keys(sk, LG, n=min(nrep, R.STEP_REP_N), rounds=rounds))
        fams = {}
        for meth, fl in METHODS.items():
            for N in dts.get(meth, []):
                for fam, gname, kind in fl:
                    dt = W * case.h / N
                    fx = R.solve_family(case.prob, u, shifts[gname], dt, kind, LG, jnp, reps=reps, tols=tols[meth])
                    fx.update(scheme=meth, N=N, shift_name=gname, shift=repr(shifts[gname]))
                    fams["%s@N%d" % (fam, N)] = fx
        nnt.bind(u)
        tn, tw = nnt.time(nrep, rounds, LG)
        b, a_, pts = C3.axpy_slope({k: v["mean"] for k, v in res.items() if k.startswith("axpy[")})
        arith_s = (nnt.rec["macs_per_point"] + nnt.rec["tanh_per_point"]) * int(case.u0[0].size) * b
        fmean = res["f"]["mean"]
        nn = dict(measured=R.stats(tn), measured_call_with_projection=R.stats(tw), arith_s=arith_s, b_axpy_s=b,
                  a_axpy_s=a_, axpy_points=pts, points=int(case.u0[0].size),
                  feq_measured=R.stats(tn)["mean"] / fmean, feq_arith=arith_s / fmean)
        per_state.append(dict(state=nm, c=c, keys=res, fams=fams, nn=nn, wall_s=time.perf_counter() - ts1))
        say("state %s: f %.4g s, nn measured %.4g s (%.3g f), arith %.4g s (%.3g f), %d families, %.0f s" % (
            nm, fmean, nn["measured"]["mean"], nn["feq_measured"], arith_s, nn["feq_arith"], len(fams),
            per_state[-1]["wall_s"]))
    agg = summarise(per_state, R)
    try:
        import jaxstats
        pk = jaxstats.peak_memory()
    except Exception as ex:                                     # noqa: BLE001
        pk = dict(error=str(ex)[:200])
    rec = dict(complete=True, case=a.case, tag=tag, dry=dry, gpu=PZ.gpu_model(), utc=time.strftime("%FT%TZ", time.gmtime()),
               job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"), W=W, h_rk3=case.h,
               dts={m: {str(N): W * case.h / N for N in v} for m, v in dts.items()}, samples=ginfo, nn_net=nnt.rec,
               per_state=per_state, summary=agg, wall_s=time.perf_counter() - t0, peak_memory_process=pk,
               reference_record_sha256=rrec.get("_record_sha256"),
               sfc={k: (getattr(case, "sfc", None) or {}).get(k) for k in ("d_repr", "alpha0_repr", "record_sha256",
                                                                              "start_sha256")},
               protocol=dict(rcs="lowq_recost/code/rcs.py (1b542438 V2) functions: gen_states, state_keys, time_keys, "
                                 "solve_family, stats, quad_fit; tolerances rcs.FAM_TOLS%s" % (" (dry: 2)" if dry else ""),
                             reps=reps, rep_n=nrep, rounds=rounds))
    wjson(tj, rec)
    say("table %s: %s (%.0f s, peak %s)" % (a.case, tj, rec["wall_s"], (pk or {}).get("peak_bytes_in_use")))
    return 0


def summarise(per_state, R):
    """f-eq means over states: every key; per family@N the V2 fits (cold and joint) per state / its f, mean + spread"""
    out = {"keys": {}, "fams": {}, "nn": {}}
    for k in sorted(set(k for st in per_state for k in st["keys"])):
        fq = [st["keys"][k]["mean"] / st["keys"]["f"]["mean"] for st in per_state if k in st["keys"]]
        out["keys"][k] = dict(feq=R.across(fq), s=R.across([st["keys"][k]["mean"] for st in per_state if k in st["keys"]]))
    for fam in sorted(set(f for st in per_state for f in st["fams"])):
        per = []
        for st in per_state:
            if fam not in st["fams"]:
                continue
            f = st["keys"]["f"]["mean"]
            pts = st["fams"][fam]["points"]
            fc = R.quad_fit([p for p in pts if p["mode"] == "cold"], False)
            fj = R.quad_fit(pts, True)
            per.append(dict(state=st["state"], f=f, cold=fc, joint=fj,
                            its=sorted(set(int(p["its"]) for p in pts))))
        d = {}
        for mode in ("cold", "joint"):
            dd = {}
            for par in ("a", "b", "c2", "w"):
                dd[par] = R.across([p[mode][par] / p["f"] for p in per if R.fin(p[mode].get(par))])
            dd["r2_min"] = min((p[mode]["r2"] for p in per if R.fin(p[mode].get("r2"))), default=None)
            dd["rel_resid_max"] = max((p[mode].get("rel_resid_max") for p in per if R.fin(p[mode].get("rel_resid_max"))),
                                      default=None)
            d[mode] = dd
        su = [st["fams"][fam].get("setup_s") / st["keys"]["f"]["mean"] for st in per_state
              if fam in st["fams"] and R.fin(st["fams"][fam].get("setup_s"))]
        d["setup"] = R.across(su)
        d["per_state"] = per
        d["its_range"] = [min(min(p["its"]) for p in per), max(max(p["its"]) for p in per)] if per else None
        out["fams"][fam] = d
    for which in ("feq_measured", "feq_arith"):
        out["nn"][which] = R.across([st["nn"][which] for st in per_state])
    out["nn"]["measured_s"] = R.across([st["nn"]["measured"]["mean"] for st in per_state])
    out["nn"]["arith_s"] = R.across([st["nn"]["arith_s"] for st in per_state])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("table", "dry"))
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--dts", nargs="+", default=[])
    ap.add_argument("--tag", default=None)
    a = ap.parse_args(argv)
    return table(a, dry=(a.cmd == "dry"))


if __name__ == "__main__":
    sys.exit(main())
