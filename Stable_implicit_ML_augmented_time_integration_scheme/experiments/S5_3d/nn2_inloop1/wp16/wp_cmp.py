"""wp_cmp.py -- one comparator task of the work-precision job (16 Nov): RK3 / RK4 / ARK3 / ARK4, cold or warm, at the N
of plan.json (or the explicit stability record + ladder), on the SAME smooth flux / start / reference as the in-loop
HERM / HERMES runs.  Thin, nothing numerical here:
  wiring    g10p.wire() = ltj.wire('2') + sfc.patch(G10P_SRC_OUT) + hfa.wire_scheme  (the nof / in-loop wiring); the
            case by foc._wire on run_ltj2's smooth-flux reference record (G10P_SRC_OUT / G10P_SRC_WORK, READ ONLY)
  a run     foc._make_E (hfa.one_run inside ltj's probe + finiteness guard and sfc's smooth-flux tag) with foc's own
            runners: rk3 = s5_run.run_rk3, rk4 = foc.run_rk4, ark4 = foc.run_ark4 (warm: ark4.warm_class), ark3 =
            foc._ark3_runner (warm: hfa.ark3_warm_class); the row json is foc's; FOC_LASTFIELD / LTJ_DUMP unset: no states
  record    + per run: <N>_solves_k.csv (every shifted solve's GMRES k, wp_solvek; checked against the row ledger) and
            <N>_wp.json (process peak memory, wall, the check)
  search    rk3 / rk4: foc.cmp's explicit stability record verbatim (hfa.search on rel l2 <= foc.STAB_ERR from N = W/2,
            cap 4 W), then the ladder N_lim x plan.ladder_factor^k until eps_scheme <= plan.eps_floor[case] or N > cap
Commands
    <jax py> -B wp_cmp.py run --plan P --task ID --out OUT
    <jax py> -B wp_cmp.py dry --scheme S --variant V --case C --out OUT [--N n] [--steps k]
Exit 0 ok; 1 failed; 2 refused."""
import argparse
import json
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
INL = os.path.dirname(CODE)
S5 = os.path.dirname(INL)
SI = os.path.dirname(os.path.dirname(S5))
for _d in (os.path.join(S5, "g10p_test", "code"), os.path.join(S5, "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
import wp_solvek as SK  # noqa: E402


def say(m):
    print("[wp_cmp %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    t = p + ".tmp.%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(t, p)


def env(k):
    v = os.environ.get(k)
    if not v:
        raise SystemExit("wp_cmp: %s is not set" % k)
    return v


def wire(case_name):
    """the in-loop wiring; returns (L, H, F, NJ, case, rf, rrec, rel, a)"""
    for k in ("FOC_LASTFIELD", "LTJ_DUMP"):
        if os.environ.get(k):
            raise SystemExit("wp_cmp: %s is set (states would be written); refused" % k)
    import g10p as G1
    L, H = G1.wire()
    F = L.F
    import nnj as NJ
    a = argparse.Namespace(out=env("G10P_SRC_OUT"), work=env("G10P_SRC_WORK"), case=case_name, window=None,
                           toy_base=None, grid_every=None)
    case, rf, rrec, rel = F._wire(a)
    SK.install(case.prob)
    return L, H, F, NJ, case, rf, rrec, rel, a


def runner_of(F, scheme, variant):
    import nnj as NJ
    if scheme == "ark3":
        return F._ark3_runner(variant)
    if scheme == "rk3":
        return NJ.S5R.RUNNERS["rk3"]
    if scheme == "rk4":
        return F.run_rk4
    if scheme == "ark4":
        return (lambda c_, M_, obs=None: F.run_ark4(c_, M_, obs=obs, warm=True)) if variant == "warm" else F.run_ark4
    raise SystemExit("wp_cmp: no runner for %s" % scheme)


def peak():
    try:
        import jaxstats
        return jaxstats.peak_memory()
    except Exception as ex:                                     # noqa: BLE001
        return dict(error=str(ex)[:200])


def task_dir(out, scheme, variant, case):
    return os.path.join(out, "cmp", "%s__%s" % (scheme, variant), case)


def run_task(a):
    P = json.load(open(a.plan))
    t = [x for x in P["tasks"] if x["id"] == a.task]
    if len(t) != 1 or t[0]["kind"] != "cmp":
        raise SystemExit("wp_cmp: task %s not in the plan" % a.task)
    t = t[0]
    scheme, variant, cname = t["scheme"], t["variant"], t["case"]
    say("START task %s (%s %s %s) pid %d" % (a.task, scheme, variant, cname, os.getpid()))
    L, H, F, NJ, case, rf, rrec, rel, aa = wire(cname)
    S5R = NJ.S5R
    d = task_dir(a.out, scheme, variant, cname)
    os.makedirs(d, exist_ok=True)
    mon = H.new_mon()
    sname = "wp_%s__%s" % (scheme, variant)
    S5R.RUNNERS[sname] = H.watched(case, runner_of(F, scheme, variant), mon)
    win = int(case.spec["cend"])
    if win != int(P["window"]):
        raise SystemExit("wp_cmp: window %s != plan %s" % (win, P["window"]))
    path_of = lambda N: os.path.join(d, "N%05d.json" % int(N))   # noqa: E731
    run0 = F._make_E(aa, scheme, variant, case, rrec, rel, mon, sname, path_of, dict(wp_task=a.task))

    def run(N):
        N = int(N)
        fresh = not os.path.exists(path_of(N))
        if fresh:
            SK.reset(start_calls=0)
        t1 = time.time()
        r = run0(N)
        if fresh:
            SK.flush(case.prob)
            SK.stop()
            rs = SK.rows(start_calls=0)
            chk = SK.check(rs, r.get("ledger") or {}, None)
            SK.write(d, rs, chk, name="N%05d_solves_k" % N)
            wjson(os.path.join(d, "N%05d_wp.json" % N), dict(N=N, peak_memory_process=peak(), wall_task_s=time.time() - t1,
                                                            solves_check=chk, task=a.task, pid=os.getpid()))
            say("%s %s %s N %d: completed %s, eps scheme %s rel %s, wall %s s, solves %d (check %s)" % (
                cname, scheme, variant, N, r.get("completed"), r.get("err_T_scheme_norm"), r.get("err_T_rel_l2"),
                r.get("wall_single_s"), len(rs), chk["ok"]))
        return r
    rc = 0
    try:
        for N in t["Ns"]:
            run(N)
        if t.get("search"):
            fin = H.fin

            def E_of(ek):
                def E(N):
                    r = run(N)
                    return (float(r[ek]) if (r.get("completed") and fin(r.get(ek))) else None, bool(r.get("completed")))
                return E
            sp = os.path.join(d, "stability.json")
            cap = int(P["n_cap"])
            if not os.path.exists(sp):
                m = H.search(E_of("err_T_rel_l2"), F.STAB_ERR, max(3, win // 2), cap)
                m["verdict"] = str(m.get("verdict", "")).replace("ARK3", scheme.upper())
                Nl = m.get("N_star")
                m.update(case=cname, scheme=scheme, window_h_rk3=win, nmax=cap,
                         rule="foc.cmp's explicit stability record: N_lim = the smallest N finite at T with rel l2 <= %g, "
                              "N_lim - 1 measured and not; hfa.search from N = %d" % (F.STAB_ERR, max(3, win // 2)),
                         dt_lim_over_h_rk3=(win / float(Nl)) if Nl else None)
                wjson(sp, m)
                say("%s %s stability: N_lim %s: %s" % (cname, scheme, Nl, m["verdict"]))
            Nl = json.load(open(sp)).get("N_star")
            lad = dict(N_lim=Nl, factor=P["ladder_factor"], eps_floor=P["eps_floor"][cname], cap=cap, Ns=[])
            if Nl:
                k = 1
                while True:
                    N = int(math.ceil(Nl * P["ladder_factor"] ** k))
                    if N > cap:
                        lad["stop"] = "next N %d > cap %d" % (N, cap)
                        break
                    r = run(N)
                    lad["Ns"].append(N)
                    e = r.get("err_T_scheme_norm")
                    if r.get("completed") and fin(e) and float(e) <= lad["eps_floor"]:
                        lad["stop"] = "eps_scheme %.3g <= floor %.3g at N %d" % (float(e), lad["eps_floor"], N)
                        break
                    k += 1
            else:
                lad["stop"] = "no stability limit up to the cap"
            wjson(os.path.join(d, "ladder.json"), lad)
            say("%s %s ladder: %s (%s)" % (cname, scheme, lad["Ns"], lad.get("stop")))
    except Exception as ex:                                     # noqa: BLE001
        import traceback
        say("task %s STOPPED: %s: %s\n%s" % (a.task, type(ex).__name__, ex, traceback.format_exc()))
        rc = 1
    wjson(os.path.join(d, "task_end.json"), dict(task=a.task, rc=rc, peak_memory_process=peak(), utc=time.time()))
    say("END task %s rc %d peak %s" % (a.task, rc, peak()))
    return rc


def dry(a):
    """a few steps of the scheme at one N through the watched runner (ltj probe + guard; per-solve capture; ledger),
    the case window cut to steps x M (rcs.warmup's rule); records wall per step and the process peak"""
    L, H, F, NJ, case, rf, rrec, rel, aa = wire(a.case)
    S5R = NJ.S5R
    import jax.numpy as jnp
    mon = H.new_mon()
    sname = "wpdry_%s__%s" % (a.scheme, a.variant)
    S5R.RUNNERS[sname] = H.watched(case, runner_of(F, a.scheme, a.variant), mon)
    W = float(case.spec["cend"])
    N = int(a.N)
    M = W / N
    spec0 = case.spec
    out = dict(scheme=a.scheme, variant=a.variant, case=a.case, N=N, steps=a.steps, sfc=dict(
        (k, (getattr(case, "sfc", None) or {}).get(k)) for k in ("d_repr", "alpha0_repr", "record_sha256", "start_sha256",
                                                                 "t0", "warm_h_rk3")),
        reference_record_sha256=rrec.get("_record_sha256"))
    walls = []
    for rep in range(2):                                        # rep 0 compiles; rep 1 is the timed one
        case.spec = dict(spec0, cend=float(a.steps) * M)
        SK.reset(start_calls=0)
        t1 = time.perf_counter()
        try:
            u, t, wall, info = S5R.RUNNERS[sname](case, M, obs=lambda t_, u_: None)
            err = None
        except Exception as ex:                                 # noqa: BLE001
            u, info, err = None, {}, "%s: %s" % (type(ex).__name__, str(ex)[:400])
        finally:
            case.spec = spec0
        SK.flush(case.prob)
        SK.stop()
        rs = SK.rows(start_calls=0)
        walls.append(dict(rep=rep, wall_s=time.perf_counter() - t1, inner_wall_s=(wall if err is None else None),
                          status=info.get("status"), steps=info.get("steps"), error=err,
                          finite=(bool(jnp.all(jnp.isfinite(u))) if u is not None else None),
                          ledger=info.get("ledger"), solves=len(rs), solves_check=SK.check(rs, info.get("ledger") or {})))
    out["reps"] = walls
    r1 = walls[-1]
    out["wall_per_step_s"] = (r1["inner_wall_s"] / max(1, int(r1["steps"] or 0))) if r1["inner_wall_s"] else None
    out["peak_memory_process"] = peak()
    out["ok"] = all(w["error"] is None and w["finite"] and w["solves_check"]["ok"] for w in walls)
    p = os.path.join(a.out, "dry", "cmp_%s_%s_%s.json" % (a.scheme, a.variant, a.case))
    wjson(p, out)
    say("dry %s %s %s N %d x %d steps: ok %s, wall/step %s s, peak %s" % (
        a.scheme, a.variant, a.case, N, a.steps, out["ok"], out["wall_per_step_s"],
        (out["peak_memory_process"] or {}).get("peak_bytes_in_use")))
    return 0 if out["ok"] else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "dry"))
    ap.add_argument("--plan", default=None)
    ap.add_argument("--task", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scheme", default=None)
    ap.add_argument("--variant", default="cold")
    ap.add_argument("--case", default=None)
    ap.add_argument("--N", default=None)
    ap.add_argument("--steps", type=int, default=6)
    a = ap.parse_args(argv)
    return run_task(a) if a.cmd == "run" else dry(a)


if __name__ == "__main__":
    sys.exit(main())
