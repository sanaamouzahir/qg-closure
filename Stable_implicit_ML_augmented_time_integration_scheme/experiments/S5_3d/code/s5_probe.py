"""Stability probe of the three-step scheme in 3-D (the 1-D data-lane rules), one case per process:

    python -B s5_probe.py --case C [--ladder m1,m2,..] [--steps 20] [--extend 4] [--root R] [--campaign C]

Per rung M (dt = M h_RK3 exactly): the three-step scheme with rules '1d' (integrators/scheme/rhem3.RULES_1D: rational
predictor, first step = estimate, L at the iterate + slow-rate refresh <= 3, no Newton, pass cap 60 with the iterate
kept, a failing step redone by one-step-member sub-steps h/16, h/16, h/8, h/4, h/2) from the case's t0 with the 1-D ramp
start ('ramp1d': levels t0 + dt, t0 + 2 dt, t0 + 3 dt), then --steps three-step steps (t_end = t0 + (3 + steps) dt).
No dt halving (the 1-D rule, march3 under rules '1d'): a sub-step that still fails after 4 halvings fails the RUN
(status 'failed_run' with its reason).

A rung FAILS when the run failed (failed_run or a crash), its end state is not finite, or it did not complete its steps.
The ladder runs the given rungs in order and stops at the first failing rung; when every given rung completes it grows
by x 1.25 from the last one, at most --extend more rungs.  A rung in the REJECTED REGIME (the 1-D definition, HOI
benchmark/protocols.py:76: sub-step fallbacks on more than half of the post-start steps, nsubfb > 0.5 nsteps) is NOT a
failure: the ladder climbs past it; it counts for dt_max_stable and not for dt_max_formula (HOI
ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/evaluate.py:712-720).

Per rung: status, steps done, sub-step fallbacks, L refreshes, Newton switches (0 by construction), passes per step
(mean, max), the acoustic CFL at t0, wall.  The probe reads NO reference file (Sanaa 2026-10-22: cheap logs only; no
error against the reference, no extras).  Summary: dt_max_stable and dt_max_formula (as M and dt), the rejected-regime
rungs, the first failing M and its reason.

Outputs (folder rule <what>/<campaign>/<sub>, campaign stability_probe_20261022):
    R/probes/<campaign>/<case>/json/rung_M<M>.json     one per rung, written atomically (the finished marker)
    R/probes/<campaign>/<case>/json/steps_M<M>.jsonl   one JSON line per step of the rung (ml3d.stepslog columns + kind)
    R/probes/<campaign>/<case>/dumps/M<M>/             with --dumps on (default ON, Sanaa 22 Oct), on a failing rung only:
                                                        last_good.npy, first_bad.npy (when there is one), reason.json
    R/probes/<campaign>/<case>/json/summary.json, R/probes/<campaign>/<case>/md/summary.md
Resume-safe: a rerun reads the finished rungs, does not repeat them, and stops at a recorded failure.
"""
import argparse
import os
import sys
import time
import traceback

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import s5_run as S5  # noqa: E402  (deterministic XLA flag; jax-free at import)

CAMPAIGN = "stability_probe_20261022"
GROW = 1.25
# Sanaa 2026-10-22: the probe ladders (start at the two-step scheme's limits, grow until the first failure)
LADDERS = {"TGVL_64": [40, 60, 80, 98, 120, 150, 190], "KHr_64": [30, 50, 75, 94, 118, 150],
           "SLABprm_64": [10, 20, 25, 32, 40, 50], "H1_64": [754, 940, 1180, 1470, 1840, 2300],
           "Q1a_64": [135, 170, 210, 265, 330, 410], "HOT_64": [2450, 3000, 3750, 4700, 5900],
           "TGV16": [2, 4, 8], "SLAB16": [2, 4, 8]}                   # 16^3: laptop wiring ladders only


def _tag(M):
    return ("%g" % M).replace(".", "p")


def _load(path):
    import json
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def failure_reason(row, steps):
    """None when the rung completed, else the reason.  Sanaa 2026-10-22, the 1-D rules: the ladder stops only at a rung
    that FAILS -- the run failed (status failed_run: a sub-step still failing after 4 halvings, or the blow-up guard; or
    a crash), a non-finite end state, or a run that did not complete its steps.  A rung in the rejected regime (sub-step
    fallbacks on more than half of the steps) is NOT a failure: the ladder climbs past it (see rejected_regime)."""
    if row.get("status") != "ok":
        return "status %s%s" % (row.get("status"), (": " + str(row["fail_reason"])[:160]) if row.get("fail_reason") else "")
    if not row.get("finite", False):
        return "non-finite end state"
    if int(row.get("steps_done") or 0) < int(steps):
        return "not completed: %s of %d steps" % (row.get("steps_done"), int(steps))
    return None


def next_rungs(ladder, done, extend, stop_at_rejected=False):
    """the rungs still to run: the given ladder, then x GROW from its last rung (at most extend more); done = {M: row}
    of finished rungs; nothing at or above the smallest recorded failing M runs.  stop_at_rejected (Sanaa 22 Oct, flag
    --stop-at-rejected): a recorded rejected-regime rung also ends the ladder (cheap probe: no long sub-stepping climb)"""
    seq = list(ladder)
    m = float(ladder[-1])
    for _ in range(int(extend)):
        m = m * GROW
        seq.append(float("%.4g" % m))
    failed = [M for M, r in done.items() if r.get("failure") or (stop_at_rejected and r.get("rejected_regime"))]
    fmin = min(failed) if failed else float("inf")           # a recorded failure ends the ladder there, whatever the
    out = []                                                 # ladder given on the rerun
    for M in seq:
        if float(M) >= fmin:
            break
        if float(M) not in done:
            out.append(M)
    return out


def _npsave(path, u):
    import numpy as np
    tmp = "%s.tmp.%d.npy" % (path[:-4], os.getpid())
    np.save(tmp, np.asarray(u, dtype=np.float64))
    os.replace(tmp, path)


def failure_dump(out_dir, M, row, last_good, sch, trace):
    """probes/<campaign>/<case>/dumps/M<M>/: last_good.npy (float64, the last accepted state), first_bad.npy (the
    rejected formula-step state, when the step produced one), reason.json (reason, times, the failing step's pass
    history, the scheme's pass trace of the last 200 passes)"""
    d = os.path.join(out_dir, "dumps", "M%s" % _tag(M))
    os.makedirs(d, exist_ok=True)
    files = []
    if last_good is not None:
        _npsave(os.path.join(d, "last_good.npy"), last_good["u"])
        files.append("last_good.npy")
    lb = getattr(sch, "last_bad", None) or {}
    bad = lb.get("u_bad")
    if bad is None:                                          # a crash inside a step: its last pass iterate, if any
        bad = getattr(sch, "_last_iter", None)
    if bad is not None:
        _npsave(os.path.join(d, "first_bad.npy"), bad)
        files.append("first_bad.npy")
    S5.write_json_atomic(os.path.join(d, "reason.json"), {
        "case": row["case"], "M": M, "failure": row.get("failure"), "status": row.get("status"),
        "error": row.get("error"), "march_fail": row.get("fail"),
        "t_last_good": last_good["t"] if last_good else None, "step_index_last_good": last_good["k"] if last_good else None,
        "scheme_reason": lb.get("reason"), "t_bad": lb.get("t"),
        "failing_step_passes": lb.get("passes"), "pass_trace_tail": [list(x) for x in trace[-200:]],
        "files": files,
        "trace_columns": ["t_from", "pass", "mode", "rate", "|du|", "theta e_prev", "L refreshes so far"]})
    return d


ATTEMPT_KEYS = ("attempt_npass", "attempt_rates", "attempt_du", "attempt_modes", "attempt_Lrefresh_at",
                "attempt_reason", "attempt_first", "attempt_e_prev_used")


def env_ref(root, campaign):
    """where this job's environment is recorded: logs/<campaign>/env_<job>_start.json (code/envsnap.py), the code tree
    (S5_CODE_ROOT, else this file's tree) and its deployed commit (DEPLOY_COMMIT.txt shipped by deploy.sh)"""
    job = os.environ.get("SLURM_JOB_ID", "nojob")
    code_root = os.environ.get("S5_CODE_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(CODE)))
    commit = None
    try:
        for ln in open(os.path.join(code_root, "DEPLOY_COMMIT.txt")):
            if ln.startswith("commit "):
                commit = ln.split(" ", 1)[1].strip()
    except OSError:
        pass
    return {"env_snapshot": os.path.join(root, "logs", campaign, "env_%s_start.json" % job), "job_id": job,
            "code_root": code_root, "deployed_commit": commit}


def run_rung(case, M, steps, out_dir=None, stats=None, inject_nan_after=None, dumps=False, env=None):
    """one rung; with out_dir: the per-step log json/steps_M<M>.jsonl (one line per step, ml3d.stepslog columns + kind,
    ref_err / e_ratio always null: no reference is read) and, on failure with dumps on, the dump"""
    import jax.numpy as jnp
    from integrators.scheme import rhem3 as R3, march3 as M3
    from ml3d import stepslog
    dt = float(M) * case.h
    t_end = case.t0 + (3 + int(steps)) * dt
    trace = []
    sch = R3.RHEM3(case.prob, trace=trace, **dict(R3.RULES_1D, step_diag=True))
    npass = []
    last_good = {"u": case.u0, "t": case.t0, "k": 0}
    st = stepslog.StepStats(case.prob, u0=case.u0, t0=case.t0, dt=dt, gamma=float(case.cx.gas[0]), dx=case.dx,
                            smax=case.smax)
    fh = None
    if out_dir is not None:
        os.makedirs(os.path.join(out_dir, "json"), exist_ok=True)
        fh = open(os.path.join(out_dir, "json", "steps_M%s.jsonl" % _tag(M)), "w")   # an unfinished rung restarts
    k = [0]

    def log(S, rec, kind, solves, extra=None):
        fb = bool(rec.get("substep_fallback"))
        if fb:                                                    # the REJECTED formula attempt's passes are the q of
            rec = dict(rec, rates=rec.get("attempt_rates") or [],  # this line (the fallback itself has no passes)
                       npass=rec.get("attempt_npass", 0), Lrefresh_at=rec.get("attempt_Lrefresh_at") or [])
        row_ = st.row(S, rec, step_index=k[0], solves=solves)        # first: block + the step wall
        row_["ref_err"] = row_["e_ratio"] = None                       # no reference in the probe
        row_["kind"] = "fallback" if fb else kind
        row_["n_Lrefresh_pass"] = int(rec.get("n_Lrefresh_pass", 0) or 0)   # slow-pass (formula) refreshes
        row_["n_Lrefresh_sub"] = int(rec.get("n_Lrefresh_sub", 0) or 0)     # start / sub-step one-step refreshes
        if fb:
            for k_ in ATTEMPT_KEYS:
                row_[k_] = rec.get(k_)
            row_["fallback_reason"] = rec.get("fallback_reason")
        if extra:
            row_.update(extra)
        if fh is not None:
            stepslog.StepStats.write(fh, row_)
        st.end_of_lane_work()

    def on_step(S, rec, u_prev):
        solves = case.prob.take()
        k[0] += 1
        npass.append(rec.get("npass"))
        log(S, rec, rec.get("kind"), solves)
        last_good.update(u=S["u"], t=float(S["t"]), k=k[0])
        if inject_nan_after is not None and k[0] == int(inject_nan_after):     # test only (--inject-nan-after)
            S["u"] = S["u"] * float("nan")

    def on_start(S, recs):
        solves = case.prob.take()
        r0 = dict((recs or [{}])[0])                              # the ramp record: its counters (its refreshes)
        r0.update(dt=dt, npass=0)
        log(S, r0, "start_ramp1d", solves, extra={"env": env})
        last_good.update(u=S["u"], t=float(S["t"]), k=0)

    row = {"case": case.name, "M": M, "dt": dt, "h_rk3": case.h, "t0": case.t0, "t_end_planned": t_end,
           "steps_planned": int(steps), "rules": "1d", "start": "ramp1d",
           "acoustic_cfl_t0": float(case.smax(case.u0)) * dt / min(case.dx)}
    t1 = time.perf_counter()
    st.begin()
    try:
        res = M3.march(sch, case.u0, case.t0, dt, t_end, start="ramp1d", max_halvings=0, on_step=on_step,
                       on_start=on_start, on_fail=lambda ex, info: (case.prob.take(), st.begin()))
        u = res["u"]
        row.update(status=res["status"], t_reached=float(res["t"]),
                   fail=[h["reason"] for h in res["halvings"]], fail_reason=res.get("fail_reason"),
                   finite=bool(jnp.all(jnp.isfinite(u))))
    except Exception as ex:                                  # noqa: BLE001  (a crash ends the rung, it is recorded)
        row.update(status="error", error="%s: %s" % (type(ex).__name__, str(ex)[:400]),
                   traceback=traceback.format_exc()[-1500:], finite=False, t_reached=None)
    finally:
        if fh is not None:
            fh.close()
    row["wall_s"] = time.perf_counter() - t1
    c = sch.cnt.d
    pp = [x for x in npass if x is not None]
    row.update(steps_done=len(npass), nsubfb=int(c.get("n_subfb", 0)), nLrefresh=int(c.get("n_Lrefresh", 0)),
               nswitch=int(c.get("n_switch", 0)), passes_mean=(sum(pp) / len(pp)) if pp else None,
               passes_max=max(pp) if pp else None, passes_per_step=pp,
               retraces=sch.retrace.retraced(), kernel_traces=dict(sch.retrace.traces))
    row["nLrefresh_pass"] = int(c.get("n_Lrefresh_pass", 0))
    row["nLrefresh_sub"] = int(c.get("n_Lrefresh_sub", 0))
    row["env"] = env
    if stats is not None:
        row["compile"] = stats.take()                        # compile events of this rung (jax.monitoring)
    import jaxstats
    row["peak_memory"] = jaxstats.peak_memory()             # the process peak so far (JAX: peak_bytes_in_use)
    row["failure"] = failure_reason(row, steps)
    # the 1-D rejected regime (HOI benchmark/protocols.py:76): nsubfb > 0.5 nsteps, nsteps = the post-start steps
    row["nsteps"] = row["steps_done"]
    row["rejected_regime"] = S5.rejected_regime(row["nsubfb"], row["steps_done"])
    if row["failure"] and out_dir is not None and dumps:
        row["dump"] = failure_dump(out_dir, M, row, last_good, sch, trace)
    return row


def limits(done):
    """the 1-D definitions (HOI ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/evaluate.py:712-720 stability_limits):
    dt_max_stable = the largest M of a completed, finite rung (rejected-regime rungs included); dt_max_formula = the
    largest M of such a rung NOT in the rejected regime (protocols.py:76: nsubfb > 0.5 nsteps)"""
    stab = [M for M, r in done.items() if not r.get("failure")]
    form = [M for M in stab if not done[M].get("rejected_regime")]
    return (max(stab) if stab else None), (max(form) if form else None)


def summary(case_name, ladder, done, steps, out_dir, proc=None):
    ok = sorted(M for M, r in done.items() if not r.get("failure"))
    bad = sorted((M, r) for M, r in done.items() if r.get("failure"))
    m_st, m_fo = limits(done)
    h = next((r.get("h_rk3") for r in done.values() if r.get("h_rk3")), None)
    s = {"case": case_name, "ladder": ladder, "steps": steps, "rules": "1d", "start": "ramp1d",
         "M_max_stable": m_st, "M_max_formula": m_fo,
         "dt_max_stable": (m_st * h) if (m_st is not None and h) else None,
         "dt_max_formula": (m_fo * h) if (m_fo is not None and h) else None,
         "rejected_regime_M": sorted(M for M, r in done.items() if r.get("rejected_regime") and not r.get("failure")),
         "largest_completed_M": ok[-1] if ok else None,
         "first_failing_M": bad[0][0] if bad else None, "first_failure_reason": bad[0][1]["failure"] if bad else None,
         "rungs": [done[M] for M in sorted(done)], "process": proc}
    for r in s["rungs"]:
        r.pop("traceback", None)
    S5.write_json_atomic(os.path.join(out_dir, "json", "summary.json"), s)
    g = lambda x, f="%.3g": "-" if x is None else (f % x)  # noqa: E731
    L = ["# Stability probe: %s" % case_name, "",
         "The three-step scheme under the 1-D data-lane rules (no Newton; a failing step is redone by sub-steps) from "
         "t0 with the 1-D ramp start, then %d steps of dt = M h_RK3. A rung fails when a step fails after its "
         "sub-steps (the run fails, as in 1-D), the end state is not finite, or the run does not complete. A rung in the "
         "rejected regime (sub-step fallbacks on more than half of the steps, the 1-D definition) is climbed past: it "
         "counts for dt_max_stable, not for dt_max_formula." % steps, "",
         "dt_max_stable: M = **%s** (dt %s). dt_max_formula: M = **%s** (dt %s). Rejected-regime rungs: %s." % (
             g(s["M_max_stable"], "%g"), g(s["dt_max_stable"]), g(s["M_max_formula"], "%g"), g(s["dt_max_formula"]),
             ", ".join("%g" % M for M in s["rejected_regime_M"]) or "none"), "",
         "Largest completed M: **%s**. First failing M: **%s** (%s)." % (
             g(s["largest_completed_M"], "%g"), g(s["first_failing_M"], "%g"), s["first_failure_reason"] or "none"), "",
         "| M | dt | acoustic CFL | status | steps done | sub-step fallbacks | L refreshes | Newton switches | passes "
         "(mean, max) | rejected regime | wall s | verdict |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in s["rungs"]:
        L.append("| %g | %s | %s | %s | %d | %d | %d | %d | %s | %s | %s | %s |" % (
            r["M"], g(r["dt"]), g(r["acoustic_cfl_t0"], "%.2f"), r["status"], r["steps_done"], r["nsubfb"],
            r["nLrefresh"], r["nswitch"],
            ("%.1f, %d" % (r["passes_mean"], r["passes_max"])) if r.get("passes_mean") is not None else "-",
            "YES" if r.get("rejected_regime") else "no", g(r.get("wall_s"), "%.1f"), "fails: " + r["failure"] if r["failure"] else "completed"))
    path = os.path.join(out_dir, "md", "summary.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    os.replace(tmp, path)
    print("\n".join(L))
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=sorted(LADDERS))
    ap.add_argument("--ladder", default="", help="comma-separated M (default: the case's probe ladder)")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--extend", type=int, default=4, help="rungs added by x1.25 after the ladder when all complete")
    ap.add_argument("--root", default=os.path.dirname(CODE))
    ap.add_argument("--campaign", default=CAMPAIGN)
    ap.add_argument("--dumps", choices=("on", "off"), default="on",
                    help="failure dumps (last good / first bad state, reason, pass trace); default on")
    ap.add_argument("--stop-at-rejected", action="store_true",
                    help="end the ladder at the first rejected-regime rung as well as at the first failed run")
    ap.add_argument("--inject-nan-after", type=int, default=None, help=argparse.SUPPRESS)   # tests only
    a = ap.parse_args(argv)
    ladder = [float(x) for x in a.ladder.split(",")] if a.ladder else [float(x) for x in LADDERS[a.case]]
    out_dir = os.path.join(a.root, "probes", a.campaign, a.case)
    os.makedirs(os.path.join(out_dir, "json"), exist_ok=True)
    done = {}
    import glob
    for p in glob.glob(os.path.join(out_dir, "json", "rung_M*.json")):
        r = _load(p)
        if r and r.get("steps_planned") == a.steps:
            done[float(r["M"])] = r
    todo = next_rungs(ladder, done, a.extend, a.stop_at_rejected)
    for M in sorted(done):
        print("== SKIP (finished): M %g %s" % (M, done[M].get("failure") or "completed"))
    import jaxstats
    stats = jaxstats.CompileLog().install() if todo else None
    t_ctx = time.perf_counter()
    case = S5.Case(a.case, refs=False) if todo else None      # no reference file read
    proc = {"context_s": time.perf_counter() - t_ctx, "context_compile": stats.take() if stats else None}
    for M in todo:
        row = run_rung(case, M, a.steps, out_dir=out_dir, stats=stats, inject_nan_after=a.inject_nan_after,
                       dumps=a.dumps == "on", env=env_ref(a.root, a.campaign))
        S5.write_json_atomic(os.path.join(out_dir, "json", "rung_M%s.json" % _tag(M)), row)
        done[float(M)] = row
        print("== %s M %g: %s, steps %d, sub-step fallbacks %d, L refreshes %d, acoustic CFL %.2f, wall %.1f s" % (
            a.case, M, row["failure"] or "completed", row["steps_done"], row["nsubfb"], row["nLrefresh"],
            row["acoustic_cfl_t0"], row["wall_s"]), flush=True)
        if row["failure"] or (a.stop_at_rejected and row.get("rejected_regime")):
            if not row["failure"]:
                print("== %s M %g: rejected regime -> ladder stops here (--stop-at-rejected)" % (a.case, M), flush=True)
            break
    if todo:
        proc["peak_memory"] = jaxstats.peak_memory()
    if not todo:                                             # a rerun with nothing to do keeps the last process record
        proc = (_load(os.path.join(out_dir, "json", "summary.json")) or {}).get("process")
    summary(a.case, ladder, done, a.steps, out_dir, proc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
