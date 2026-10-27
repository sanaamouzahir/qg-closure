"""integrators.scheme.march3 -- the constant-step march of the THREE-STEP scheme (scheme/rhem3.py) with the production
restart rule of scheme/march.py (which is unchanged and drives the two-step scheme).

  (re)start  S, recs = sch.start_rule3(start, u_last, t_last, dt)  -> three levels at t, t + dt, t + 2 dt
             start 'ramp1d': S, recs = sch.start_ramp1d(u_last, t_last, dt) -> levels t + dt, t + 2 dt, t + 3 dt (the 1-D
             practical start; with rules '1d' a failing step is redone by sub-steps inside the scheme, so a StepFail
             reaching this loop means a sub-step failed even after 4 halvings)
             (or the given-history start sch.exact_history(u0, u1, u2, t0, dt), first attempt only)
  steps      while S["t"] < t_end - 0.5 dt:  S, rec = sch.step(S, dt, tight=<first three-step step after a start and
             sch.o['first'] == 'tight'>)
  StepFail   the attempt's records are kept; dt <- dt / 2; restart from the last accepted state with the SAME start rule;
             more than max_halvings halvings -> status 'failed_step' (MAX_HALVINGS = 3, as the two-step march)
Callbacks (optional, never change the numerics): on_start(S, recs), on_step(S, rec, u_prev), on_fail(ex, info).
  rules '1d' (Sanaa 2026-10-22, the 1-D rule): NO dt halving and NO restart.  A failing step is redone inside the
             scheme by sub-steps; a sub-step that still fails after 4 halvings (the 1-D _one_step depth <= 4) raises
             StepFail, and the RUN fails: status 'failed_run' with the reason, as the 1-D run_one (advance raises ->
             the run fails, err inf).  The halving restart above applies to the '3d' rules only.
Returns {status ('ok' | 'ok_halved' | 'failed_step' | 'failed_run'), S, u, t, records, halvings, dt_final, fail_reason}.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(os.path.dirname(HERE)) not in sys.path:
    sys.path.append(os.path.dirname(os.path.dirname(HERE)))
from integrators.scheme import rhem2 as R  # noqa: E402

MAX_HALVINGS = 3


def march(sch, u0, t0, dt, t_end, start="half2", max_halvings=MAX_HALVINGS, exact_u=None, on_start=None,
          on_step=None, on_fail=None):
    """exact_u: (u1, u2) = the states at t0 + dt and t0 + 2 dt for the given-history start (first attempt only)"""
    records, halvings = [], []
    rules_1d = getattr(sch, "o", {}).get("rules") in ("1d", "g7")   # g7: the 1-D rule too (no halving)
    fail_reason = None
    last = {"t": t0, "u": u0}
    S = None
    first3 = True
    status = "ok"
    while True:
        try:
            if S is None:
                if exact_u is not None and not halvings:
                    S, srecs = sch.exact_history(u0, exact_u[0], exact_u[1], t0, dt)
                else:
                    if start == "ramp1d":                    # the 1-D practical start: levels t + dt, t + 2 dt, t + 3 dt
                        S, srecs = sch.start_ramp1d(last["u"], last["t"], dt)
                    else:
                        S, srecs = sch.start_rule3(start, last["u"], last["t"], dt)
                    for r_ in srecs:
                        r_["start"] = r_.get("start_rule")
                records.extend(srecs)
                if on_start is not None:
                    on_start(S, srecs)
                first3 = True
                last = {"t": S["t"], "u": S["u"]}
            while S["t"] < t_end - 0.5 * dt:
                u_prev = S["u"]
                S, rec = sch.step(S, dt, tight=first3 and sch.o["first"] == "tight")
                first3 = False
                records.append(rec)
                if on_step is not None:
                    on_step(S, rec, u_prev)
                last = {"t": S["t"], "u": S["u"]}
            break
        except R.StepFail as ex:
            records.extend(ex.records)
            info = {"fail": str(ex), "t_last_accepted": last["t"], "dt": dt}
            records.append(info)
            if on_fail is not None:
                on_fail(ex, info)
            if rules_1d:                                     # the 1-D rule: the run fails, no halving, no restart
                status = "failed_run"
                fail_reason = str(ex)
                break
            halvings.append({"reason": str(ex), "dt_before": dt, "t_last_accepted": last["t"]})
            if len(halvings) > max_halvings:
                status = "failed_step"
                break
            dt *= 0.5
            S = None
    if status == "ok" and halvings:
        status = "ok_halved"
    return {"status": status, "S": S, "u": last["u"], "t": last["t"], "records": records, "halvings": halvings,
            "dt_final": dt, "fail_reason": fail_reason}
