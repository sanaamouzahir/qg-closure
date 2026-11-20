"""cmp20_cmp.py -- ONE comparator task of the conduction-sweep cost-at-target job (20 Nov): RK3 / RK4 / ARK3 / ARK4 on
one case, through wp16's comparator path UNCHANGED (wp_cmp.wire / runner_of / task_dir and foc._make_E: hfa.one_run
inside ltj's probe + finiteness guard, sfc's smooth-flux tag, the per-solve GMRES record wp_solvek), with the case wired
first by its group (in memory, no file edited):
  cs16   cs_wire.wire()  (ltj job 'cs': the conduction sweep's setup records under LTJ_CASE_ROOT)
  wp16   nothing         (g10p.wire's own ltj job '2': KHr_64 / TGVL_64)
  tgc    ltj.wire('1')   (lean job 1: TGC_64 from LTJ_CASE_ROOT = hermLOCKED campaign 7's staged copy)
G10P_SRC_OUT / G10P_SRC_WORK = the case's reference OUT / WORK (set by the parent per case).
ABSOLUTE INSTABILITY GUARD (on top of ltj's finiteness guard, in memory: ltj.Monitor.observe wrapped): a run is aborted
as a BREAK at the first observed state with min density <= 0, min pressure <= 0, or any field's max |u| above
ABS_GROWTH x its value at the run's first observed state; the reason is in the row's lean_monitor.guard and in
N#####_wp.json.  (TGV / KH energy does not grow 10x: only an unstable run trips it.)
Kinds (plan.json task):
  rung      one N
  explicit  RK3 / RK4: stab_search (below), then the band N_s x 1.01, x 1.03 and the ladder N_s x 1.5^k (k = 1, 2) while
            a norm is above plan.floor_stop.  Every rung >= N_s, the smallest N found stable (never past the limit).
  extend    ARK3 / ARK4 after the task's planned rungs: finer N_fine x 1.4^k (max 2, cap plan.ncap) while some target is
            not reached at the fine end in some norm; coarser N_coarse / 1.3^k (max 2) while the coarsest completed rung
            is below the largest target in some norm and no coarser rung of the folder broke.
Records (wp16 layout): OUT/cmp/<scheme>__<variant>/<case>/N#####.json (foc's row), N#####_solves_k.csv,
N#####_wp.json (peak, wall, solves check, guard), stability.json / ladder.json / extend.json, <task>.end.json.
Per-step cost records: the foc comparator runners keep RUN totals only (ledger) + every solve's GMRES count; no
per-step ledger exists for them (stated in every row's _wp.json).
    <jax py> -B cmp20_cmp.py run --plan P --task ID --out OUT
    <jax py> -B cmp20_cmp.py dry --plan P --case C --scheme S --variant V --N n --steps k --out OUT
Exit 0 ok; 1 failed; 2 refused."""
import argparse
import json
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
WP16 = os.path.join(S5, "nn2_inloop1", "wp16")
CS16 = os.path.join(S5, "nn2_inloop1", "cs16")
LTJ = os.path.join(S5, "lean_two_jobs", "code")
for _d in (LTJ, CS16, WP16, CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import wp_cmp as WC  # noqa: E402  (sets the stamped tree first on sys.path; no jax at import)

ABS_GROWTH = 10.0
STAB_ERR = 0.1                       # foc.STAB_ERR (checked equal at run time)
STEP_DOWN, BISECT_TOL, MAX_PROBES = 1.04, 1.004, 16
NO_STEP_LEDGER = "foc comparator runners record run totals (ledger) and every solve's GMRES count only; no per-step ledger"


def say(m):
    print("[cmp20 %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def rjson(p, default=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


# ------------------------------------------------------------------------------------------------ pure helpers (tested)
def is_stable(row):
    """foc's explicit stability record rule: completed, finite rel l2 <= STAB_ERR"""
    e = (row or {}).get("err_T_rel_l2")
    return bool((row or {}).get("completed")) and isinstance(e, (int, float)) and math.isfinite(e) and e <= STAB_ERR


def stab_search(E, N1, nmax, step=STEP_DOWN, tol=BISECT_TOL, max_probes=MAX_PROBES):
    """the smallest stable N, bracketed to hi / lo <= tol: probe N1; walk down (/step) while stable, or up (x step)
    while unstable, until a stable / unstable pair exists; then bisect in log N.  E(N) -> row.  -> (N_s or None, probes,
    verdict).  Both ends are MEASURED; N_s is stable, N_s / tol is not (or broke)."""
    probes = []

    def ev(N):
        r = E(int(N))
        probes.append((int(N), is_stable(r)))
        return is_stable(r)
    lo = hi = None
    N = int(N1)
    while len(probes) < max_probes:
        if ev(N):
            hi = N
            if lo is not None:
                break
            N = int(math.floor(N / step))
            if N < 2:
                break
        else:
            lo = N
            if hi is not None:
                break
            N = int(math.ceil(N * step))
            if N > nmax:
                return None, probes, "no stable N up to the cap %d" % nmax
    if hi is None:
        return None, probes, "no stable N found in %d probes" % len(probes)
    if lo is None:
        return hi, probes, "stable down to N %d (no unstable probe): the limit is below; N_s = the smallest probed" % hi
    while hi / float(lo) > tol and hi - lo > 1 and len(probes) < max_probes:
        m = int(round(math.sqrt(hi * lo)))
        m = min(max(m, lo + 1), hi - 1)
        if ev(m):
            hi = m
        else:
            lo = m
    return hi, probes, "N_s %d stable, N %d unstable (ratio %.4f)" % (hi, lo, hi / float(lo))


def reached(rows, targets):
    """{(norm, target): bool} every target is met by some completed row in that norm"""
    out = {}
    for nk in ("err_T_scheme_norm", "err_T_rel_l2"):
        es = [r[nk] for r in rows if r.get("completed") and isinstance(r.get(nk), (int, float)) and math.isfinite(r[nk])]
        for t in targets:
            out[(nk, t)] = any(e <= t for e in es)
    return out


def extend_plan(rows, targets, ncap, k_fine=1.4, k_coarse=1.3):
    """the next N of an ARK extension (or None, why): FINER while some target is unreached at the fine end; COARSER while
    the coarsest completed row is below the largest target in some norm and no coarser row broke"""
    comp = sorted([r for r in rows if r.get("completed")], key=lambda r: r["N"])
    allN = sorted(r["N"] for r in rows)
    if not comp:
        return None, "no completed rung"
    rch = reached(comp, targets)
    if not all(rch.values()):
        nf = int(math.ceil(comp[-1]["N"] * k_fine))
        if nf > ncap:
            return None, "a target is unreached but the next finer N %d > cap %d" % (nf, ncap)
        return nf, "finer: unreached %s" % sorted("%s %.0e" % (k[0][6:], k[1]) for k, v in rch.items() if not v)
    top = max(targets)
    c0 = comp[0]
    below = any(isinstance(c0.get(nk), (int, float)) and c0[nk] <= top for nk in ("err_T_scheme_norm", "err_T_rel_l2"))
    broke_coarser = any(n < c0["N"] for n in allN)
    if below and not broke_coarser:
        nc = int(math.floor(c0["N"] / k_coarse))
        if nc >= 2:
            return nc, "coarser: the coarsest completed N %d is below %.0e and nothing coarser was run" % (c0["N"], top)
    return None, "bracketed (or stability-bound at the coarse end)"


# ------------------------------------------------------------------------------------------------ jax-side
def prewire(group):
    if group == "cs16":
        import cs_wire
        cs_wire.wire()
    elif group == "tgc":
        import ltj
        ltj.wire("1")
    elif group != "wp16":
        raise SystemExit("cmp20: unknown group %r" % group)


GUARD = {}


def install_abs_guard():
    """ltj.Monitor.observe wrapped (in memory): the absolute instability guard (module doc)"""
    import ltj
    import numpy as np
    if getattr(ltj.Monitor, "_cmp20_abs", False):
        return
    o = ltj.Monitor.observe
    MX = {}

    def mx(u):
        # jax imported lazily at the first observed state (gate 29743941: an import here, before wp_cmp.wire, broke
        # nnj's 'no jax before me' assert on the wp16 cases, whose pre-wire imports nothing)
        if "f" not in MX:
            import jax
            import jax.numpy as jnp
            MX["f"] = jax.jit(lambda v: jnp.max(jnp.abs(v.reshape(v.shape[0], -1)), axis=1))
        return MX["f"](u)

    def observe(self, t, u, extra=None):
        o(self, t, u, extra)
        GUARD["n_obs"] = GUARD.get("n_obs", 0) + 1
        v = list(self.buf[-self.ncol:]) if self.ncol else None      # the row just observed: [t, fu, ff, rho, p, ...]
        m = np.asarray(mx(u))
        if not hasattr(self, "_cmp20_ref"):
            self._cmp20_ref = m
        why = []
        if v is not None and v[3] <= 0:
            why.append("min density %.4g <= 0" % v[3])
        if v is not None and v[4] <= 0:
            why.append("min pressure %.4g <= 0" % v[4])
        big = [int(i) for i in np.where(m > ABS_GROWTH * self._cmp20_ref)[0]]
        if big:
            why.append("fields %s max|u| > %g x the start value" % (big, ABS_GROWTH))
        if why:
            n = len(self.buf) // self.ncol
            self.fired = dict(step_index=n - 1, t=float(t), finite_u=True, finite_f=True, abs_guard="; ".join(why),
                              dumps=dict(saved=False, reason="absolute guard: no dump"))
            GUARD["last"] = dict(self.fired)
            raise ltj.GuardAbort("absolute instability guard (%s): %s at observed step %d, t = %r" % (
                self.tag, "; ".join(why), n - 1, float(t)))
    ltj.Monitor.observe = observe
    ltj.Monitor._cmp20_abs = True
    GUARD["installed"] = True


def make_runner(P, case_name, scheme, variant, out, tag):
    v = P["cases"][case_name]
    prewire(v["group"])
    L, H, F, NJ, case, rf, rrec, rel, aa = WC.wire(case_name)
    if float(F.STAB_ERR) != STAB_ERR:
        raise SystemExit("cmp20: foc.STAB_ERR %r != %r" % (F.STAB_ERR, STAB_ERR))
    install_abs_guard()
    S5R = NJ.S5R
    win = int(case.spec["cend"])
    if win != int(v["W"]):
        raise SystemExit("cmp20: %s window %d != plan %d" % (case_name, win, v["W"]))
    d = WC.task_dir(out, scheme, variant, case_name)
    os.makedirs(d, exist_ok=True)
    mon = H.new_mon()
    sname = "wp_%s__%s" % (scheme, variant)
    S5R.RUNNERS[sname] = H.watched(case, WC.runner_of(F, scheme, variant), mon)
    path_of = lambda N: os.path.join(d, "N%05d.json" % int(N))   # noqa: E731
    run0 = F._make_E(aa, scheme, variant, case, rrec, rel, mon, sname, path_of, dict(cmp20_task=tag))
    SK = WC.SK

    def run(N):
        N = int(N)
        fresh = not os.path.exists(path_of(N))
        if fresh:
            SK.reset(start_calls=0)
            GUARD.pop("last", None)
        t1 = time.time()
        r = run0(N)
        if fresh:
            SK.flush(case.prob)
            SK.stop()
            rs = SK.rows(start_calls=0)
            chk = SK.check(rs, r.get("ledger") or {}, None)
            SK.write(d, rs, chk, name="N%05d_solves_k" % N)
            WC.wjson(os.path.join(d, "N%05d_wp.json" % N), dict(
                N=N, peak_memory_process=WC.peak(), wall_task_s=time.time() - t1, solves_check=chk, task=tag,
                pid=os.getpid(), abs_guard=GUARD.get("last"), per_step_records=NO_STEP_LEDGER,
                reference_record_sha256=rrec.get("_record_sha256"), window=win, h_rk3=case.h))
            say("%s %s %s N %d: completed %s, eps scheme %s rel %s, wall %.0f s, solves %d (check %s)%s" % (
                case_name, scheme, variant, N, r.get("completed"), r.get("err_T_scheme_norm"), r.get("err_T_rel_l2"),
                time.time() - t1, len(rs), chk["ok"], "" if not GUARD.get("last") else " ABS GUARD: %s" %
                GUARD["last"]["abs_guard"]))
        return r
    return run, d


def run_task(a):
    P = rjson(a.plan)
    t = [x for x in P["tasks"] if x["id"] == a.task]
    if len(t) != 1:
        raise SystemExit("cmp20: task %s not in the plan" % a.task)
    t = t[0]
    say("START %s pid %d" % (a.task, os.getpid()))
    run, d = make_runner(P, t["case"], t["scheme"], t["variant"], a.out, a.task)
    rc, rec = 0, dict(task=a.task)
    try:
        if t["kind"] == "rung":
            r = run(t["N"])
            rec.update(N=t["N"], completed=r.get("completed"))
        elif t["kind"] == "explicit":
            sp = os.path.join(d, "stability.json")
            if not os.path.exists(sp):
                cap = 4 * int(P["cases"][t["case"]]["W"])
                Ns, probes, verdict = stab_search(run, t["N_first"], cap)
                WC.wjson(sp, dict(N_s=Ns, probes=probes, verdict=verdict, N_first=t["N_first"], rule=(
                    "smallest N stable by foc's record (completed, rel l2 <= %g); walk /%.2f or x%.2f from N_first, then "
                    "bisection to N_s / N_unstable <= %g" % (STAB_ERR, STEP_DOWN, STEP_DOWN, BISECT_TOL))))
                say("%s stability: %s" % (a.task, verdict))
            Ns = rjson(sp)["N_s"]
            lad = dict(N_s=Ns, band=[], ladder=[])
            if Ns:
                for f in (1.01, 1.03):
                    lad["band"].append(int(math.ceil(Ns * f)))
                    run(lad["band"][-1])
                for k in (1, 2):
                    rows = [rjson(os.path.join(d, "N%05d.json" % n), {}) for n in [Ns] + lad["band"] + lad["ladder"]]
                    fin_rows = [r for r in rows if r.get("completed")]
                    if fin_rows and all(max(r.get(nk) or 1.0 for r in fin_rows[-1:]) <= float(P["floor_stop"])
                                        for nk in ("err_T_scheme_norm", "err_T_rel_l2")):
                        lad["stop"] = "both norms <= %g" % float(P["floor_stop"])
                        break
                    lad["ladder"].append(int(math.ceil(Ns * 1.5 ** k)))
                    run(lad["ladder"][-1])
            else:
                lad["stop"] = "no stable N"
            WC.wjson(os.path.join(d, "ladder.json"), lad)
            rec.update(lad)
        elif t["kind"] == "extend":
            ext, nfine, ncoarse = [], 0, 0
            for _ in range(5):
                rows = []
                for f in sorted(os.listdir(d)):
                    if f.startswith("N") and f.endswith(".json") and f[1:-5].isdigit():
                        r = rjson(os.path.join(d, f), {})
                        r["N"] = int(f[1:-5])
                        rows.append(r)
                N, why = extend_plan(rows, P["targets"], int(t["ncap"]))
                ext.append(dict(N=N, why=why))
                if N is None:
                    break
                fine = N > max(r["N"] for r in rows if r.get("completed"))
                if (nfine if fine else ncoarse) >= 2:
                    ext[-1]["why"] += " (max 2 %s rungs reached: not run)" % ("finer" if fine else "coarser")
                    break
                nfine, ncoarse = nfine + int(fine), ncoarse + int(not fine)
                run(N)
            WC.wjson(os.path.join(d, "extend.json"), dict(steps=ext))
            rec.update(extend=ext)
        else:
            raise SystemExit("cmp20: kind %r" % t["kind"])
    except Exception as ex:                                     # noqa: BLE001
        import traceback
        say("task %s STOPPED: %s: %s\n%s" % (a.task, type(ex).__name__, ex, traceback.format_exc()))
        rc = 1
    rec.update(rc=rc, peak_memory_process=WC.peak(), utc=time.time())
    WC.wjson(os.path.join(d, "%s.end.json" % a.task), rec)
    say("END %s rc %d" % (a.task, rc))
    return rc


def dry(a):
    """wp_cmp.dry (a few steps, compile + timed rep, ledger, per-solve check, peak) after the group's pre-wire and the
    absolute guard; writes OUT/dry/cmp_<scheme>_<variant>_<case>.json"""
    P = rjson(a.plan)
    prewire(P["cases"][a.case]["group"])
    install_abs_guard()
    rc = WC.dry(a)
    WC.wjson(os.path.join(a.out, "dry", "guard_%s_%s_%s.json" % (a.scheme, a.variant, a.case)), dict(
        installed=bool(GUARD.get("installed")), n_obs=int(GUARD.get("n_obs", 0)), fired=GUARD.get("last"),
        rule="ltj.Monitor.observe wrapped: n_obs = states observed over the dry's 2 reps (>= 2 x steps when live)"))
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "dry"))
    ap.add_argument("--plan", required=True)
    ap.add_argument("--task", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scheme", default=None)
    ap.add_argument("--variant", default="cold")
    ap.add_argument("--case", default=None)
    ap.add_argument("--N", default=None)
    ap.add_argument("--steps", type=int, default=3)
    a = ap.parse_args(argv)
    return run_task(a) if a.cmd == "run" else dry(a)


if __name__ == "__main__":
    sys.exit(main())
