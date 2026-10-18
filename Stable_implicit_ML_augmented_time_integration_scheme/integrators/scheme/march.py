"""integrators.scheme.march -- the constant-step march of OUR SCHEME with the production restart rule.

The sequence of scheme calls is the one of experiments/X4_hem_novelty/scheme/code/x4_re31_v3.run (and x4_re31_v2.run,
the production round-1 driver), without the experiment bookkeeping (entry rows, unit counts c, reference errors, step
files), which stays in the run folder:
  (re)start  S, recs = sch.start_rule(start, u_last, t_last, dt)   (or the exact-history start, first attempt only)
  steps      while S["t"] < t_end - 0.5 dt:  S, rec = sch.step(S, dt, tight=<first two-step step after a start>)
  StepFail   the attempt's records are kept; dt <- dt / 2; restart from the last accepted state with the SAME start
             rule; more than max_halvings halvings -> status 'failed_step' (x4_re31 MAX_HALVINGS = 3)
t_end is passed in by the caller (x4_re31: t_end = t0 + nint * M * h, dt = M * h; compute it the same way for
bit-identity of the loop count).

Callbacks (all optional, none changes the numerics): on_start(S, recs), on_step(S, rec, u_prev), on_fail(ex, info).
Returns a dict: status ('ok' / 'ok_halved' / 'failed_step'), S (last accepted state dict), records (every record,
accepted and failed, in order, plus one {'fail': ...} marker per StepFail), halvings, dt_final.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(os.path.dirname(HERE)) not in sys.path:
    sys.path.append(os.path.dirname(os.path.dirname(HERE)))
from integrators.scheme import rhem2 as R  # noqa: E402

MAX_HALVINGS = 3


def exact_history_start(sch, u0, t0, u1, dt):
    """The x4_re31 'oracle' start (u1 = the reference state at t0 + dt): f0, f1 and Jf1 = J(u1) f1 (no f_t term, as
    x4_re31_v3.run; f is autonomous on the 3-D stack)."""
    f0, f1 = sch.f(u0, t0), sch.f(u1, t0 + dt)
    S = {"u": u1, "um": u0, "f": f1, "fm": f0, "Jf": sch.jvp(u1, f1, t0 + dt), "t": t0 + dt,
         "e_prev": None, "crate": 1.0, "crate_p": 1.0}
    return S, [{"start": "oracle (exact history at t0 + dt)", "t": t0 + dt, "status": "accepted"}]


def march(sch, u0, t0, dt, t_end, start="half2", max_halvings=MAX_HALVINGS, exact_u1=None, on_start=None,
          on_step=None, on_fail=None):
    records, halvings = [], []
    last = {"t": t0, "u": u0}
    S = None
    first_two = True
    status = "ok"
    while True:
        try:
            if S is None:
                if exact_u1 is not None and not halvings:
                    S, srecs = exact_history_start(sch, u0, t0, exact_u1, dt)
                else:
                    S, srecs = sch.start_rule(start, last["u"], last["t"], dt)
                    for r_ in srecs:
                        r_["start"] = r_.get("start_rule")
                records.extend(srecs)
                if on_start is not None:
                    on_start(S, srecs)
                first_two = True
                last = {"t": S["t"], "u": S["u"]}
            while S["t"] < t_end - 0.5 * dt:
                u_prev = S["u"]
                S, rec = sch.step(S, dt, tight=first_two)
                first_two = False
                records.append(rec)
                if on_step is not None:
                    on_step(S, rec, u_prev)
                last = {"t": S["t"], "u": S["u"]}
            break
        except R.StepFail as ex:
            records.extend(ex.records)
            info = {"fail": str(ex), "t_last_accepted": last["t"], "dt": dt}
            records.append(info)
            halvings.append({"reason": str(ex), "dt_before": dt, "t_last_accepted": last["t"]})
            if on_fail is not None:
                on_fail(ex, info)
            if len(halvings) > max_halvings:
                status = "failed_step"
                break
            dt *= 0.5
            S = None
    if status == "ok" and halvings:
        status = "ok_halved"
    return {"status": status, "S": S, "u": last["u"], "t": last["t"], "records": records, "halvings": halvings,
            "dt_final": dt}
