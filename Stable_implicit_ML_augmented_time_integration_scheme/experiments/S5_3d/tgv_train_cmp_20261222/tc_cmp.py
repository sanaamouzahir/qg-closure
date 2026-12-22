"""tc_cmp.py -- ONE comparator task of the TGV training-case comparator job (tc_plan.py): cmp20_cmp.py UNCHANGED on disk
(wp16's comparator path: wp_cmp.wire / foc._make_E / hfa.one_run inside ltj's probe + finiteness guard, the per-solve
GMRES record, the N#####.json / _solves_k.csv / _wp.json records), with two in-memory changes in THIS process only:
  GUARD   cmp20's absolute instability guard (field max |u| > 10 x its start value -- the growth-guard class that killed
          the paper-anchored TGV ARK runs; on the 2-D slab it also tripped on the round-off z momentum) is REPLACED by a
          rho / p <= 0 stop only (on ltj.Monitor.observe, after ltj's own finiteness guard, which stays: the NaN stop);
          and integrators.baseline.ark3.march (ARK3 and ARK4: ark4 imports it) runs with guard = inf, so its 1e6 x norm
          'blowup' test never fires (its 'nonfinite' and 'inadmissible' (rho / p) stops stay).
  KIND    'arkladder' (tc_plan.py's ARK rule): the coarse walk to the stability edge, then the fine walk to stop_err.
          'explicit' / 'rung' -> cmp20_cmp.run_task unchanged (RK3 stability search + band + ladder).
Launched as a child of the case's chain (`tg2_chain.py entry` / `sp_v2_chain.py entry` tc_cmp.py ... --case LABEL), so the
case set, the slab geometry and the conductivity law are the ones its HERM runs saw.
    <jax py> -B <chain> entry tc_cmp.py run --plan P --task ID --case LABEL --out OUT
    <jax py> -B <chain> entry tc_cmp.py dry --plan P --case LABEL --scheme S --variant V --N n --steps k --out OUT
Exit 0 ok; 1 failed; 2 refused."""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
CMP20 = os.path.join(S5, "cmp20")
for _d in (CMP20, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import cmp20_cmp as CM  # noqa: E402  (no jax at import; lk_chain's POST hook, if live, has run on it here)

GUARD = CM.GUARD                     # the same dict cmp20_cmp writes its records from (n_obs, last, installed)
STATE = {"replaced": None}


def say(m):
    print("[tc_cmp %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def rjson(p, default=None):
    return CM.rjson(p, default)


# ------------------------------------------------------------------------------------------------ pure helpers (tested)
def positivity_why(row):
    """the stop rule: ['min density ... <= 0', 'min pressure ... <= 0'] from ltj's probe row [t, finite_u, finite_f,
    rho_min, p_min, ...]; [] = no stop"""
    why = []
    if row is not None and len(row) > 4:
        if row[3] <= 0:
            why.append("min density %.4g <= 0" % row[3])
        if row[4] <= 0:
            why.append("min pressure %.4g <= 0" % row[4])
    return why


def is_stable(row):
    return CM.is_stable(row)


def fine_next(rows, stop_err, kmin, kmax, pmin, pmax):
    """the next finer N of the fine walk from the completed rows (sorted by N, rel l2 finite): (N or None, why).  The last
    two rows' local order p = log(e1 / e2) / log(N2 / N1) (clamped), the factor k = (e_last / (stop / 2))^(1 / p)
    (clamped to kmin .. kmax); one row -> kmax.  None when the finest row is at or below stop_err"""
    ok = [r for r in rows if is_stable(r) and isinstance(r.get("err_T_rel_l2"), (int, float))]
    ok.sort(key=lambda r: r["N"])
    if not ok:
        return None, "no stable rung"
    e = ok[-1]["err_T_rel_l2"]
    if e <= stop_err:
        return None, "rel l2 %.3g <= stop %.3g at N %d" % (e, stop_err, ok[-1]["N"])
    p, rule = None, "one rung: x %.2f" % kmax
    if len(ok) >= 2:
        r1, r2 = ok[-2], ok[-1]
        e1, e2 = r1["err_T_rel_l2"], r2["err_T_rel_l2"]
        if e1 > 0 and e2 > 0 and r2["N"] > r1["N"] and e1 > e2:
            p = min(pmax, max(pmin, math.log(e1 / e2) / math.log(float(r2["N"]) / r1["N"])))
    if p is None:
        k = kmax if len(ok) < 2 else kmin
        rule = rule if len(ok) < 2 else "no error decrease over the last two rungs: x %.2f" % kmin
    else:
        k = min(kmax, max(kmin, (e / (0.5 * stop_err)) ** (1.0 / p)))
        rule = "local order %.2f -> x %.3f" % (p, k)
    return int(math.ceil(ok[-1]["N"] * k)), rule


def ark_walk(E, n_start, ncap, stop_err, R):
    """the ARK ladder (tc_plan): E(N) -> row (cached by the runner: an existing N#####.json is read, not rerun).
    R = plan['rules'].  Returns the walk record"""
    rec = dict(n_start=n_start, ncap=ncap, stop_err=stop_err, coarse=[], fine=[])
    co, fi = R["coarse"], R["fine"]
    rows = {}

    def ev(N, leg):
        r = dict(E(int(N)) or {})
        r["N"] = int(N)
        rows[int(N)] = r
        rec[leg].append(dict(N=int(N), completed=bool(r.get("completed")), stable=is_stable(r),
                             rel_l2=r.get("err_T_rel_l2"), scheme=r.get("err_T_scheme_norm"),
                             broke_reason=r.get("broke_reason")))
        return is_stable(r)
    N = int(min(n_start, ncap))
    if ev(N, "coarse"):
        for _ in range(int(co["max"])):
            n2 = int(math.floor(N / co["k"]))
            if n2 < 2 or n2 == N:
                rec["edge"] = "stable down to N %d (N < 2 next): no break below" % N
                break
            if not ev(n2, "coarse"):
                rec["edge"] = "N %d stable, N %d not (ratio %.2f)" % (N, n2, N / float(n2))
                break
            N = n2
        else:
            rec["edge"] = "stable at %d coarser rungs down to N %d: coarse walk max reached" % (int(co["max"]), N)
    else:
        found = False
        for _ in range(int(co["up_max"])):
            n2 = int(math.ceil(N * co["k"]))
            if n2 > ncap:
                break
            if ev(n2, "coarse"):
                rec["edge"] = "N %d stable, N %d not (ratio %.2f)" % (n2, N, n2 / float(N))
                found = True
                break
            N = n2
        if not found:
            rec["edge"] = "no stable N up to %d (cap %d, %d up-steps)" % (N, ncap, int(co["up_max"]))
            rec["stop"] = "no stable rung"
            return rec
    for _ in range(int(fi["max"])):
        nxt, why = fine_next(list(rows.values()), stop_err, fi["kmin"], fi["kmax"], fi["pmin"], fi["pmax"])
        if nxt is None:
            rec["stop"] = why
            break
        if nxt > ncap:
            if max(rows) >= ncap:
                rec["stop"] = "cap N %d reached (%s)" % (ncap, why)
                break
            nxt = ncap
        if nxt in rows:
            rec["stop"] = "next N %d already run (%s)" % (nxt, why)
            break
        st = ev(nxt, "fine")
        rec["fine"][-1]["why"] = why
        if not st:
            rec["fine"][-1]["note"] = "a finer rung not stable: recorded, the walk continues from it"
    else:
        rec["stop"] = "fine walk max %d rungs reached" % int(fi["max"])
    fin = sorted((r for r in rows.values() if is_stable(r)), key=lambda r: r["N"])
    rec["finest_rel_l2"] = fin[-1]["err_T_rel_l2"] if fin else None
    rec["reached_stop"] = bool(fin) and fin[-1]["err_T_rel_l2"] <= stop_err
    return rec


# ------------------------------------------------------------------------------------------------ jax-side (in memory)
def wrap_monitor(Mon, GuardAbort):
    """Mon.observe wrapped (once): the original first (ltj's finiteness guard: the NaN stop), then the rho / p <= 0 stop"""
    if getattr(Mon, "_tc_pos", False):
        return False
    o = Mon.observe

    def observe(self, t, u, extra=None):
        o(self, t, u, extra)
        GUARD["n_obs"] = GUARD.get("n_obs", 0) + 1
        v = list(self.buf[-self.ncol:]) if self.ncol else None
        why = positivity_why(v)
        if why:
            n = len(self.buf) // self.ncol
            self.fired = dict(step_index=n - 1, t=float(t), finite_u=True, finite_f=True, abs_guard="; ".join(why),
                              dumps=dict(saved=False, reason="positivity stop: no dump"))
            GUARD["last"] = dict(self.fired)
            raise GuardAbort("positivity stop (%s): %s at observed step %d, t = %r" % (
                self.tag, "; ".join(why), n - 1, float(t)))
    Mon.observe = observe
    Mon._tc_pos = True
    return True


def patch_march(A3m, A4m):
    """ark3.march (also ark4's: it imports it) with guard = inf whatever the caller passes: the 'blowup' test
    (norm > guard x (1 + norm(u0))) never fires; 'nonfinite' and 'inadmissible' stay"""
    if getattr(A3m.march, "_tc_noblowup", False):
        A4m.march = A3m.march
        return False
    m0 = A3m.march

    def march(sch, u0, t0, h, nsteps, on_step=None, guard=None):
        return m0(sch, u0, t0, h, nsteps, on_step=on_step, guard=math.inf)
    march._tc_noblowup = True
    march._tc_base = m0
    A3m.march = march
    A4m.march = march
    return True


def install_positivity_guard():
    """REPLACES cmp20_cmp.install_abs_guard (module doc): the ltj.Monitor wrap + the march patch"""
    import ltj
    wrap_monitor(ltj.Monitor, ltj.GuardAbort)
    from integrators.baseline import ark3 as A3m, ark4 as A4m
    patch_march(A3m, A4m)
    GUARD.update(installed=True, kind="positivity only (rho / p <= 0) + ltj finiteness; ark3.march guard = inf",
                 growth_guard=False, march_guard=repr(math.inf), replaced=STATE["replaced"])


def wire_guard():
    """cmp20_cmp.make_runner / dry call the module-global install_abs_guard: pointed at ours (whatever wrapped it --
    lk_chain.reg_cmp20's slab rule wraps the growth guard, so it goes with it)"""
    if CM.install_abs_guard is not install_positivity_guard:
        STATE["replaced"] = getattr(CM.install_abs_guard, "__module__", "?") + "." + \
            getattr(CM.install_abs_guard, "__name__", "?")
        CM.install_abs_guard = install_positivity_guard
    return STATE["replaced"]


def run_arkladder(a, P, t):
    say("START %s pid %d" % (t["id"], os.getpid()))
    run, d = CM.make_runner(P, t["case"], t["scheme"], t["variant"], a.out, t["id"])
    rc, rec = 0, dict(task=t["id"], guard=dict(GUARD))
    try:
        w = ark_walk(run, int(t["N_start"]), int(t["ncap"]), float(t["stop_err"]), P["rules"])
        CM.WC.wjson(os.path.join(d, "arkladder.json"), dict(w, rule=P["rules"]["ark"], task=t["id"]))
        rec.update(w)
        say("%s: edge %s; stop %s; finest rel l2 %s" % (t["id"], w.get("edge"), w.get("stop"), w.get("finest_rel_l2")))
    except Exception as ex:                                     # noqa: BLE001
        import traceback
        say("task %s STOPPED: %s: %s\n%s" % (t["id"], type(ex).__name__, ex, traceback.format_exc()))
        rc = 1
    rec.update(rc=rc, peak_memory_process=CM.WC.peak(), utc=time.time())
    CM.WC.wjson(os.path.join(d, "%s.end.json" % t["id"]), rec)
    say("END %s rc %d" % (t["id"], rc))
    return rc


def wirecheck(a, P):
    """no jax, no run: this process's wiring through its chain, printed as one JSON line (laptop / login-free check):
    the guard replaced, the case known to cs_case (the chain's registration), the conductivity law wired for --case"""
    import cs_case as CC
    sv = sys.modules.get("sp_tg_law")                  # the law wiring sp_v2_chain.apply did for --case (None: T^3)
    lk = sys.modules.get("lk_chain")
    rec = dict(case=a.case, replaced=STATE["replaced"], ours=CM.install_abs_guard is install_positivity_guard,
               in_plan=a.case in P["cases"], cs_case_label=a.case in CC.CASES,
               cs_case_entry={k: v for k, v in (CC.CASES.get(a.case) or {}).items() if not callable(v)},
               law_state=({k: v for k, v in sv.STATE.items() if not callable(v)} if sv is not None else None),
               lk_hooks=(sorted(lk.STATE.get("installed", ())) if lk is not None else None),
               jax_imported="jax" in sys.modules)
    print("WIRECHECK " + json.dumps(rec, sort_keys=True, default=str), flush=True)
    return 0 if (rec["ours"] and rec["in_plan"] and rec["cs_case_label"] and not rec["jax_imported"]) else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "dry", "wirecheck"))
    ap.add_argument("--plan", required=True)
    ap.add_argument("--task", default=None)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scheme", default=None)
    ap.add_argument("--variant", default="cold")
    ap.add_argument("--N", default=None)
    ap.add_argument("--steps", type=int, default=3)
    a = ap.parse_args(argv)
    wire_guard()
    P = rjson(a.plan)
    if a.cmd == "wirecheck":
        return wirecheck(a, P)
    if a.cmd == "dry":
        return CM.dry(a)
    t = [x for x in P["tasks"] if x["id"] == a.task]
    if len(t) != 1 or t[0]["case"] != a.case:
        raise SystemExit("tc_cmp: task %s (case %s) not in the plan" % (a.task, a.case))
    if t[0]["kind"] == "arkladder":
        return run_arkladder(a, P, t[0])
    return CM.run_task(a)


if __name__ == "__main__":
    sys.exit(main())
