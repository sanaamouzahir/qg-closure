"""Stability probe of the three-step scheme in 3-D (the 1-D data-lane rules), one case per process:

    python -B s5_probe.py --case C [--ladder m1,m2,..] [--steps 20] [--extend 4] [--root R] [--campaign C]

Per rung M (dt = M h_RK3 exactly): the three-step scheme with rules '1d' (integrators/scheme/rhem3.RULES_1D: rational
predictor, first step = estimate, L at the iterate + slow-rate refresh <= 3, no Newton, pass cap 60 with the iterate
kept, a failing step redone by one-step-member sub-steps h/16, h/16, h/8, h/4, h/2) from the case's t0 with the 1-D ramp
start ('ramp1d': levels t0 + dt, t0 + 2 dt, t0 + 3 dt), then --steps three-step steps (t_end = t0 + (3 + steps) dt).
The march may not halve (max_halvings 0): a step that fails even after its sub-step fallback ends the rung.

A rung FAILS when: the march status is not 'ok' (a step failed after its sub-steps), or the end state is not finite, or
the sub-step fallback ran on more than 25 % of the steps.  The ladder runs the given rungs in order and stops at the
first failure; when every given rung completes it grows by x 1.25 from the last one, at most --extend more rungs.

Per rung: status, steps done, sub-step fallbacks, L refreshes, Newton switches (0 by construction), passes per step
(mean, max), the acoustic CFL at t0, wall, and the error against the RK3 reference at every reference point the march
passes (the end error when a reference point falls on the end time).  Summary: largest completed M, first failing M and
its reason.

Outputs (folder rule <what>/<campaign>/<sub>, campaign stability_20261022):
    R/probes/<campaign>/<case>/json/rung_M<M>.json     one per rung, written atomically (the finished marker)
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

CAMPAIGN = "stability_20261022"
GROW = 1.25
SUBFB_FRAC = 0.25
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
    """None when the rung completed, else the reason (the probe's failure rule)"""
    if row.get("status") != "ok":
        return "status %s" % row.get("status")
    if not row.get("finite", False):
        return "non-finite end state"
    if row.get("nsubfb", 0) > SUBFB_FRAC * steps:
        return "sub-step fallback on %d of %d steps (> %d %%)" % (row["nsubfb"], steps, int(100 * SUBFB_FRAC))
    return None


def next_rungs(ladder, done, extend):
    """the rungs still to run: the given ladder, then x GROW from its last rung (at most extend more); done = {M: row}
    of finished rungs; nothing at or above the smallest recorded failing M runs"""
    seq = list(ladder)
    m = float(ladder[-1])
    for _ in range(int(extend)):
        m = m * GROW
        seq.append(float("%.4g" % m))
    failed = [M for M, r in done.items() if r.get("failure")]
    fmin = min(failed) if failed else float("inf")           # a recorded failure ends the ladder there, whatever the
    out = []                                                 # ladder given on the rerun
    for M in seq:
        if float(M) >= fmin:
            break
        if float(M) not in done:
            out.append(M)
    return out


def run_rung(case, M, steps):
    import jax.numpy as jnp
    from integrators.scheme import rhem3 as R3, march3 as M3
    dt = float(M) * case.h
    t_end = case.t0 + (3 + int(steps)) * dt
    sch = R3.RHEM3(case.prob, **dict(R3.RULES_1D))
    errs, npass = {}, []

    def obs(tt, uu):
        c = (tt - case.t0) / case.h
        if abs(c - round(c)) < 1e-6:
            e = case.err(int(round(c)), uu)
            if e is not None:
                errs[int(round(c))] = e

    def on_step(S, rec, u_prev):
        case.prob.take()
        npass.append(rec.get("npass"))
        obs(S["t"], S["u"])

    def on_start(S, recs):
        case.prob.take()
        obs(S["t"], S["u"])

    row = {"case": case.name, "M": M, "dt": dt, "h_rk3": case.h, "t0": case.t0, "t_end_planned": t_end,
           "steps_planned": int(steps), "rules": "1d", "start": "ramp1d",
           "acoustic_cfl_t0": float(case.smax(case.u0)) * dt / min(case.dx)}
    t1 = time.perf_counter()
    try:
        res = M3.march(sch, case.u0, case.t0, dt, t_end, start="ramp1d", max_halvings=0, on_step=on_step,
                       on_start=on_start, on_fail=lambda ex, info: case.prob.take())
        u = res["u"]
        row.update(status=res["status"], t_reached=float(res["t"]),
                   fail=[h["reason"] for h in res["halvings"]],
                   finite=bool(jnp.all(jnp.isfinite(u))))
    except Exception as ex:                                  # noqa: BLE001  (a crash ends the rung, it is recorded)
        row.update(status="error", error="%s: %s" % (type(ex).__name__, str(ex)[:400]),
                   traceback=traceback.format_exc()[-1500:], finite=False, t_reached=None)
    row["wall_s"] = time.perf_counter() - t1
    c = sch.cnt.d
    pp = [x for x in npass if x is not None]
    row.update(steps_done=len(npass), nsubfb=int(c.get("n_subfb", 0)), nLrefresh=int(c.get("n_Lrefresh", 0)),
               nswitch=int(c.get("n_switch", 0)), passes_mean=(sum(pp) / len(pp)) if pp else None,
               passes_max=max(pp) if pp else None, passes_per_step=pp, errors=errs)
    if row.get("t_reached") is not None:
        cT = (row["t_reached"] - case.t0) / case.h
        row["err_end"] = errs.get(int(round(cT))) if abs(cT - round(cT)) < 1e-6 else None
    row["failure"] = failure_reason(row, steps)
    return row


def summary(case_name, ladder, done, steps, out_dir):
    ok = sorted(M for M, r in done.items() if not r.get("failure"))
    bad = sorted((M, r) for M, r in done.items() if r.get("failure"))
    s = {"case": case_name, "ladder": ladder, "steps": steps, "rules": "1d", "start": "ramp1d",
         "largest_completed_M": ok[-1] if ok else None,
         "first_failing_M": bad[0][0] if bad else None, "first_failure_reason": bad[0][1]["failure"] if bad else None,
         "rungs": [done[M] for M in sorted(done)]}
    for r in s["rungs"]:
        r.pop("traceback", None)
    S5.write_json_atomic(os.path.join(out_dir, "json", "summary.json"), s)
    g = lambda x, f="%.3g": "-" if x is None else (f % x)  # noqa: E731
    L = ["# Stability probe: %s" % case_name, "",
         "The three-step scheme under the 1-D data-lane rules (no Newton; a failing step is redone by sub-steps) from "
         "t0 with the 1-D ramp start, then %d steps of dt = M h_RK3. A rung fails when a step fails after its "
         "sub-steps, the end state is not finite, or sub-steps ran on more than %d %% of the steps." % (
             steps, int(100 * SUBFB_FRAC)), "",
         "Largest completed M: **%s**. First failing M: **%s** (%s)." % (
             g(s["largest_completed_M"], "%g"), g(s["first_failing_M"], "%g"), s["first_failure_reason"] or "none"), "",
         "| M | dt | acoustic CFL | status | steps done | sub-step fallbacks | L refreshes | Newton switches | passes "
         "(mean, max) | end error | wall s | verdict |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in s["rungs"]:
        L.append("| %g | %s | %s | %s | %d | %d | %d | %d | %s | %s | %s | %s |" % (
            r["M"], g(r["dt"]), g(r["acoustic_cfl_t0"], "%.2f"), r["status"], r["steps_done"], r["nsubfb"],
            r["nLrefresh"], r["nswitch"],
            ("%.1f, %d" % (r["passes_mean"], r["passes_max"])) if r.get("passes_mean") is not None else "-",
            g(r.get("err_end")), g(r.get("wall_s"), "%.1f"), "fails: " + r["failure"] if r["failure"] else "completed"))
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
    todo = next_rungs(ladder, done, a.extend)
    for M in sorted(done):
        print("== SKIP (finished): M %g %s" % (M, done[M].get("failure") or "completed"))
    case = S5.Case(a.case) if todo else None
    for M in todo:
        row = run_rung(case, M, a.steps)
        S5.write_json_atomic(os.path.join(out_dir, "json", "rung_M%s.json" % _tag(M)), row)
        done[float(M)] = row
        print("== %s M %g: %s, steps %d, sub-step fallbacks %d, L refreshes %d, acoustic CFL %.2f, end error %s, "
              "wall %.1f s" % (a.case, M, row["failure"] or "completed", row["steps_done"], row["nsubfb"],
                               row["nLrefresh"], row["acoustic_cfl_t0"], row.get("err_end"), row["wall_s"]), flush=True)
        if row["failure"]:
            break
    summary(a.case, ladder, done, a.steps, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
