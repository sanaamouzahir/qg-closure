"""nof_core.py -- the backend-free core of the NET ON / NET OFF solver run (combined NN2 diagnostic job, task c, 11 Nov).
No jax import: the same code runs on the numpy toy (laptop tests) and on the 3-D cases (nof.py on ORCD).

Nothing numerical is computed here.  The scheme is rhem3 (preset g10p) unchanged; this file only RECORDS, through the
scheme's own record-only pass hook (rhem3.pass_hook, default None) and two instance-level wrappers that are installed
only by this driver (default off: a scheme built anywhere else never has them):
  PassRecorder   rhem3.pass_hook: one row per pass of every full-step attempt and every fallback piece (begin / pass / end
                 events of _passes_v3 / _piece_v3), one row per solve; per pass the wall since the previous event of the
                 solve, the ledger charged since then (f evaluations, Krylov iterations, ...), the net forward wall
  install        pass_hook + (net arm only) a timing wrapper around the instance's _nn2_corr (the net's output is blocked on
                 before the clock stops; the caller's float(|D_k|) would sync it anyway) + a step wrapper: the step index,
                 the step wall, the runtime FINITE GUARD (a non-finite accepted state -> FiniteGuard, a BaseException
                 that no scheme / march / driver handler catches) and the smoke stop (max_steps -> SmokeStop)
  rows_*         per-pass / per-solve / per-step tables; summary; the side-by-side table of the two arms
Rates (the scheme's own numbers, never recomputed from fields):
  q_phi = the g7 gate secant (net arm: ev q_gate = |d_k| / |D_(k-1)| after a plain pass, |d_k - d_(k-1) + D_(k-1)| /
          |D_(k-1)| after a net pass; plain arm: = |d_k| / |d_(k-1)|, the plain rate, which is the same formula with c = 0)
  q_in  = rhem3.g7_q_in(k, 1.0, q_phi, prev_net): the q the net is fed (net arm, net on: the scheme's own q_in, checked
          equal); on passes where the net did not act the same function's value is recorded with q_in_fed = 0
  q_D   = |D_k| / |D_(k-1)| (what the floor / stop / reject read under v3_net_stop_reads 'D'; plain: |d_k| / |d_(k-1)|)
  |d_k|, |D_k| = the scheme's own logged norms; |c_k| = the same scheme norm (the problem's norm, NOT charged to the
          ledger, so the record never changes the priced cost) on the net's c_k; checked against the scheme's own log."""
import csv
import json
import math
import os
import time

PASS_COLS = ("arm", "case", "N", "step", "solve", "kind", "attempt", "depth", "h_over_dt", "t0", "k", "nu", "d", "D", "c",
             "c_over_d", "D_over_nu", "q_phi", "q_in", "q_in_fed", "q_D", "q_d", "q_stop", "nd_stop", "net_on",
             "gate_open", "cross_l", "act", "test", "stop", "reject", "n_f", "n_f_fd", "n_rhs", "n_krylov", "n_solve",
             "n_nn", "ledger", "wall_pass_s", "net_fwd_s")
SOLVE_COLS = ("arm", "case", "N", "step", "solve", "kind", "attempt", "depth", "h", "h_over_dt", "t0", "nu", "npass",
              "n_pass_rows", "n_net", "n_gate_open", "ok", "reason", "accepted_by_step", "q_phi_list", "q_D_list",
              "D_list", "n_rhs", "n_krylov", "ledger", "wall_solve_s", "net_fwd_s")
STEP_COLS = ("arm", "case", "N", "step", "t_from", "t", "dt", "kind", "fell_back", "fallback_reason", "n_attempts",
             "attempt_reasons", "passes_attempts", "passes_pieces", "passes_total", "n_pieces", "n_pieces_ok",
             "n_pieces_failed", "depth_max", "piece_h_over_dt", "piece_passes", "net_calls", "net_calls_attempts",
             "net_calls_pieces", "net_calls_ledger", "gate_opens", "rejections_rate_gt1", "rejections_other", "stop", "npass_accepted",
             "q_phi_max", "q_D_max", "n_rhs", "n_f", "n_f_fd", "n_krylov", "feq_step", "feq_pieces",
             "feq_attempts_rejected", "feq_attempts_accepted", "eps_scheme", "eps_rel_l2", "eps_ref_source", "wall_step_s",
             "net_fwd_s", "failed")
F_KEYS = ("f",)
FD_KEYS = ("f_fd", "f_fd_base")
KRY_KEYS = ("gmres_it_r", "gmres_it_c")
SOLVE_KEYS = ("solve_r", "solve_c")


class FiniteGuard(BaseException):
    """a non-finite accepted state: the run stops at once (rc 3), the last clean step is recorded"""


class SmokeStop(BaseException):
    """the smoke test's step budget is reached (the run is cut on purpose; never a production stop)"""


def fin(x):
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def fl(x):
    return float(x) if fin(x) else None


def ck(d):
    """{(comp, key): n} -> {'comp|key': n}"""
    return {"%s|%s" % k: int(n) for k, n in sorted(d.items())}


def by_key(ckd, keys):
    return int(sum(int(n) for s, n in (ckd or {}).items() if str(s).split("|", 1)[-1] in keys))


def nn_calls(ckd):
    return int(sum(int(n) for s, n in (ckd or {}).items() if str(s).split("|", 1)[-1].startswith("nn[")))


# ------------------------------------------------------------------------------------------------ the recorder
class PassRecorder:
    """rhem3.pass_hook (record only).  sch: the live scheme (p.norm for |c_k|, led for the ledger); q_in_fn = rhem3.g7_q_in.
    Holds NO array reference after an event returns."""

    def __init__(self, sch, q_in_fn, clock=time.perf_counter, meta=None):
        self.sch, self.q_in_fn, self.clock = sch, q_in_fn, clock
        # the scheme norm WITHOUT a ledger charge: rhem3 wraps the problem in _CountedProb (norm charged as a vector op);
        # the record must not change the ledger (= the priced cost), so the wrapped problem's own norm is used
        self._norm = getattr(sch.p, "_p", sch.p).norm
        # the gate as rhem3._v3_net tests it (record only): not cross-L (k >= 2 under v3) and min(1, q_phi) > pass_gate.
        # On the net arm gate_open != net_on only where the net was called and returned a non-finite D (piece: c = 0)
        self.pass_gate = float((getattr(sch, "o", None) or {}).get("pass_gate", 0.2))
        self.meta = dict(meta or {})
        self.passes, self.solves, self.steps = [], [], []
        self.cur = None
        self.step_i = 0                     # the index of the formula step being run (the step wrapper sets it)
        self.net_s = 0.0                    # net forward wall since the last pass event (the timing wrapper adds)
        self.n_net_fwd = 0
        self.net_s_total = 0.0
        self.n_events = 0
        self.anomalies = []                 # consistency findings (never silent; written to the summary)

    def note_net(self, s):
        self.net_s += float(s)
        self.net_s_total += float(s)
        self.n_net_fwd += 1

    def _close(self, ok, reason):
        s = self.cur
        if s is None:
            return
        t = self.clock()
        led = ck(self.sch.led.diff(s.pop("_led0")))
        s.pop("_led", None)
        s.update(ok=ok, reason=reason, wall_solve_s=t - s.pop("_t0"), ledger=json.dumps(led), n_rhs=by_key(led, F_KEYS + FD_KEYS),
                 n_krylov=by_key(led, KRY_KEYS), n_pass_rows=len(s["_rows"]),
                 q_phi_list=json.dumps([r["q_phi"] for r in s["_rows"]]),
                 q_D_list=json.dumps([r["q_D"] for r in s["_rows"]]), D_list=json.dumps([r["D"] for r in s["_rows"]]))
        s.pop("_tl", None)
        s.pop("_rows", None)
        s.pop("_prev_net", None)
        self.cur = None

    def __call__(self, ev):
        self.n_events += 1
        t = self.clock()
        e = ev.get("ev")
        if e == "begin":
            if self.cur is not None:
                self.anomalies.append("solve %d: no end event before the next begin" % self.cur["solve"])
                self._close(None, "no end event")
            kind = ev["kind"]
            self.cur = dict(self.meta, step=self.step_i, solve=len(self.solves), kind=kind, attempt=ev.get("attempt"),
                            depth=(0 if kind == "full" else int(ev.get("depth") or 0)), h=float(ev["h"]),
                            t0=fl(ev.get("t0")), nu=float(ev["nu"]), npass=0, n_net=0, n_gate_open=0, net_fwd_s=0.0,
                            accepted_by_step=None, _t0=t, _tl=t, _led0=self.sch.led.snapshot(),
                            _led=self.sch.led.snapshot(), _rows=[], _prev_net=False)
            self.solves.append(self.cur)
            return
        s = self.cur
        if s is None:
            self.anomalies.append("%s event outside a solve" % e)
            return
        if e == "pass":
            k = int(ev["k"])
            has_net = "D" in ev
            nd_stop, q_stop = float(ev["nd"]), ev.get("q")
            if has_net:
                nd_d, nD = float(ev["nd_d"]), float(ev["nD"])
                q_D, q_d, q_phi = ev.get("q_D"), ev.get("q_d"), ev.get("q_gate")
                net_on, cross = bool(ev.get("net_on")), ev.get("cross_l")
                c = ev.get("c")
                cn = float(self._norm(c)) if (net_on and c is not None) else 0.0
                q_fed = ev.get("q_in") if net_on else None
            else:                                        # plain: D = d, every rate is the plain rate
                nd_d = nD = nd_stop
                q_D = q_d = q_phi = q_stop
                net_on, cross, cn, q_fed = False, None, 0.0, None
            q_in = None
            if k >= 1 and q_phi is not None:
                q_in = float(self.q_in_fn(k, 1.0, float(q_phi), bool(s["_prev_net"])))
            if q_fed is not None:
                if q_in is None or not (q_in == float(q_fed) or (math.isnan(q_in) and math.isnan(float(q_fed)))):
                    self.anomalies.append("solve %d pass %d: q_in fed %r != g7_q_in %r" % (s["solve"], k, q_fed, q_in))
                q_in = float(q_fed)
            led = ck(self.sch.led.diff(s["_led"]))
            s["_led"] = self.sch.led.snapshot()
            act, test = ev.get("act"), ev.get("test")
            crossed = bool(cross) if cross is not None else k < 2
            gate = int((not crossed) and fin(q_phi) and fin(nd_d) and min(1.0, float(q_phi)) > self.pass_gate)
            row = dict(self.meta, step=s["step"], solve=s["solve"], kind=s["kind"], attempt=s["attempt"], depth=s["depth"],
                       t0=s["t0"], k=k, nu=s["nu"], d=fl(nd_d), D=fl(nD), c=cn, c_over_d=(cn / nd_d if nd_d else None),
                       D_over_nu=(nD / s["nu"] if fin(nD) else None), q_phi=fl(q_phi), q_in=fl(q_in),
                       q_in_fed=int(q_fed is not None), q_D=fl(q_D), q_d=fl(q_d), q_stop=fl(q_stop), nd_stop=fl(nd_stop),
                       net_on=int(net_on), gate_open=gate, cross_l=(None if cross is None else int(bool(cross))),
                       act=act, test=test, stop=(test if act == "stop" else None),
                       reject=(test if act == "reject" else None), n_f=by_key(led, F_KEYS), n_f_fd=by_key(led, FD_KEYS),
                       n_rhs=by_key(led, F_KEYS + FD_KEYS), n_krylov=by_key(led, KRY_KEYS),
                       n_solve=by_key(led, SOLVE_KEYS), n_nn=nn_calls(led), ledger=json.dumps(led),
                       wall_pass_s=t - s["_tl"], net_fwd_s=self.net_s, h=s["h"])
            self.net_s = 0.0
            s["_tl"] = t
            s["_prev_net"] = net_on
            s["npass"] += 1
            s["n_net"] += int(net_on)
            s["n_gate_open"] += gate
            s["net_fwd_s"] += row["net_fwd_s"]
            s["_rows"].append(row)
            self.passes.append(row)
            return
        if e == "end":
            self._close(bool(ev.get("ok")), str(ev.get("reason")))

    def finish(self):
        if self.cur is not None:
            self._close(None, "no end event (run ended)")


def install(sch, rec, block=None, clock=time.perf_counter, guard_finite=None, max_steps=None, on_step=None):
    """the driver's instrumentation of ONE live scheme (record only; default off everywhere else):
    sch.pass_hook = rec; net arm: _nn2_corr timed (block(c) before the clock stops); sch.step wrapped: step index, step
    wall, finite guard (guard_finite(u) -> bool; False -> FiniteGuard), smoke stop after max_steps steps."""
    sch.pass_hook = rec
    if getattr(sch, "pass_net", None) is not None:
        corr0 = sch._nn2_corr

        def _nn2_corr(*a, **k):
            t1 = clock()
            c = corr0(*a, **k)
            if block is not None:
                block(c)
            rec.note_net(clock() - t1)
            return c
        sch._nn2_corr = _nn2_corr
    step0 = sch.step

    def step(S, dt, tight=False):
        i = len(rec.steps)
        rec.step_i = i
        t1 = clock()
        t_from = float(S["t"])
        n0 = len(rec.solves)
        net0, nfwd0 = rec.net_s_total, rec.n_net_fwd
        try:
            S2, r = step0(S, dt, tight=tight)
        except BaseException as ex:                      # recorded, re-raised unchanged
            rec.finish()
            rec.steps.append(dict(step=i, t_from=t_from, t=None, dt=float(dt), wall_step_s=clock() - t1,
                                  net_fwd_s=rec.net_s_total - net0, n_net_fwd=rec.n_net_fwd - nfwd0,
                                  solves=list(range(n0, len(rec.solves))), failed="%s: %s" % (type(ex).__name__,
                                                                                            str(ex)[:300])))
            raise
        rec.finish()
        ok = True if guard_finite is None else bool(guard_finite(S2["u"]))
        rec.steps.append(dict(step=i, t_from=t_from, t=float(S2["t"]), dt=float(dt), wall_step_s=clock() - t1,
                              net_fwd_s=rec.net_s_total - net0, n_net_fwd=rec.n_net_fwd - nfwd0,
                              solves=list(range(n0, len(rec.solves))), failed=None, finite=ok,
                              kind=r.get("kind"), fell_back=bool(r.get("substep_fallback")), npass=r.get("npass"),
                              stop=r.get("stop")))
        # the accepted solve of the step: the last ok solve of a kept full step; every ok piece of a fallback step
        sv = [rec.solves[j] for j in range(n0, len(rec.solves))]
        if r.get("substep_fallback"):
            for s in sv:
                s["accepted_by_step"] = int(s["kind"] == "piece" and bool(s["ok"]))
        else:
            okf = [s for s in sv if s["kind"] == "full" and s["ok"]]
            for s in sv:
                s["accepted_by_step"] = int(bool(okf) and s is okf[-1])
        if not ok:
            raise FiniteGuard("non-finite accepted state after step %d (t %.9g); last clean step %d" % (
                i, float(S2["t"]), i - 1))
        if on_step is not None:
            on_step(i, S2)
        if max_steps is not None and len(rec.steps) >= int(max_steps):
            raise SmokeStop("smoke: %d steps done" % len(rec.steps))
        return S2, r
    sch.step = step
    return sch


# ------------------------------------------------------------------------------------------------ tables
def step_table(rec, meta, row=None, priced=None, eps=None):
    """one row per formula step: the recorder's passes / solves of the step + the scheme's own step record
    (row['steps_detail'], hfa._install_log) where it exists; priced = {step: dict(feq_step, ...)} (hfa_report.step_rows)"""
    det = {int(s.get("i")): s for s in ((row or {}).get("steps_detail") or [])}
    out = []
    for st in rec.steps:
        i = st["step"]
        sv = [rec.solves[j] for j in st["solves"]]
        ps = [p for p in rec.passes if p["step"] == i]
        full = [s for s in sv if s["kind"] == "full"]
        pcs = [s for s in sv if s["kind"] == "piece"]
        d = det.get(i, {})
        led = d.get("ledger") or {}
        pr = (priced or {}).get(i, {})
        acc = [s for s in full if s.get("accepted_by_step")]
        out.append(dict(meta, step=i, t_from=st["t_from"], t=st["t"], dt=st["dt"], kind=st.get("kind") or d.get("kind"),
                        fell_back=int(bool(st.get("fell_back"))), fallback_reason=d.get("fallback_reason"),
                        n_attempts=len(full), attempt_reasons="; ".join(str(s["reason"]) for s in full if not s["ok"]),
                        passes_attempts=sum(s["npass"] for s in full), passes_pieces=sum(s["npass"] for s in pcs),
                        passes_total=sum(s["npass"] for s in sv), n_pieces=len(pcs),
                        n_pieces_ok=sum(1 for s in pcs if s["ok"]), n_pieces_failed=sum(1 for s in pcs if not s["ok"]),
                        depth_max=max([s["depth"] for s in pcs], default=0),
                        piece_h_over_dt=json.dumps([round(s["h"] / st["dt"], 9) for s in pcs]),
                        piece_passes=json.dumps([s["npass"] for s in pcs]),
                        net_calls=sum(p["net_on"] for p in ps),
                        net_calls_attempts=sum(p["net_on"] for p in ps if p["kind"] == "full"),
                        net_calls_pieces=sum(p["net_on"] for p in ps if p["kind"] == "piece"),
                        gate_opens=sum(p["gate_open"] for p in ps), net_calls_ledger=sum(p["n_nn"] for p in ps),
                        rejections_rate_gt1=sum(1 for s in sv if not s["ok"] and "rate" in str(s["reason"]) and
                                                ("gt1" in str(s["reason"]) or "> 1" in str(s["reason"]))),
                        rejections_other=sum(1 for s in sv if not s["ok"] and not ("rate" in str(s["reason"]) and
                                             ("gt1" in str(s["reason"]) or "> 1" in str(s["reason"])))),
                        stop=st.get("stop") if st.get("stop") is not None else d.get("stop"),
                        npass_accepted=(acc[-1]["npass"] if acc else None),
                        q_phi_max=max([p["q_phi"] for p in ps if fin(p["q_phi"]) and p["k"] >= 1], default=None),
                        q_D_max=max([p["q_D"] for p in ps if fin(p["q_D"]) and p["k"] >= 1], default=None),
                        n_rhs=(by_key(led, F_KEYS + FD_KEYS) if led else sum(p["n_rhs"] for p in ps)),
                        n_f=(by_key(led, F_KEYS) if led else sum(p["n_f"] for p in ps)),
                        n_f_fd=(by_key(led, FD_KEYS) if led else sum(p["n_f_fd"] for p in ps)),
                        n_krylov=(by_key(led, KRY_KEYS) if led else sum(p["n_krylov"] for p in ps)),
                        feq_step=pr.get("feq_step"), feq_pieces=pr.get("feq_pieces"),
                        feq_attempts_rejected=pr.get("feq_attempts_rejected"),
                        feq_attempts_accepted=pr.get("feq_attempts_accepted"),
                        eps_scheme=(eps or {}).get(i, {}).get("scheme"), eps_rel_l2=(eps or {}).get(i, {}).get("rel_l2"),
                        eps_ref_source=(eps or {}).get(i, {}).get("source"),
                        wall_step_s=st["wall_step_s"], net_fwd_s=st["net_fwd_s"], failed=st.get("failed")))
    return out


def write_csv(path, rows, cols):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cols), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _cell(r.get(k)) for k in cols})
    os.replace(tmp, path)


def _cell(x):
    if x is None:
        return ""
    if isinstance(x, float):
        return repr(x)
    return x


def wjson(p, obj):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    tmp = "%s.tmp.%d" % (p, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=_jd, allow_nan=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)


def _jd(x):
    try:
        import numpy as np
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist() if x.size <= 16 else "array%s" % (x.shape,)
    except ImportError:                                  # pragma: no cover
        pass
    return str(x)


def stats(xs):
    v = sorted(float(x) for x in xs if fin(x))
    if not v:
        return dict(n=0, min=None, median=None, mean=None, max=None)
    return dict(n=len(v), min=v[0], median=v[len(v) // 2], mean=sum(v) / len(v), max=v[-1])


def summarize(rec, steps, meta, row=None, cost=None, extra=None):
    """the arm's summary (JSON): per-step / per-pass totals, the three rates (median / max over k >= 1 passes, attempts and
    pieces apart, never pooled across arms), fallbacks, rejections, cost, wall, final error, consistency findings"""
    row = row or {}
    full = [p for p in rec.passes if p["kind"] == "full"]
    pcs = [p for p in rec.passes if p["kind"] == "piece"]
    sv_full = [s for s in rec.solves if s["kind"] == "full"]
    sv_pc = [s for s in rec.solves if s["kind"] == "piece"]
    nst = len(steps)

    def rates(ps):
        k1 = [p for p in ps if p["k"] >= 1]
        return dict(q_phi=stats(p["q_phi"] for p in k1), q_in=stats(p["q_in"] for p in k1), q_D=stats(p["q_D"] for p in k1),
                    d=stats(p["d"] for p in ps), D=stats(p["D"] for p in ps),
                    c_net_passes=stats(p["c"] for p in ps if p["net_on"]),
                    c_over_d_net_passes=stats(p["c_over_d"] for p in ps if p["net_on"]))
    n_rej_full = sum(1 for s in sv_full if s["ok"] is False)
    out = dict(meta, n_steps=nst, n_steps_planned=row.get("Nt_planned"), completed=row.get("completed"),
               status=row.get("status"), broke_reason=row.get("broke_reason"),
               passes_total=len(rec.passes), passes_full=len(full), passes_pieces=len(pcs),
               passes_per_step=(len(rec.passes) / nst if nst else None),
               passes_full_per_step=(len(full) / nst if nst else None),
               passes_accepted_full_attempts=stats(s["npass"] for s in sv_full if s.get("accepted_by_step")),
               n_full_attempts=len(sv_full), full_attempts_rejected=n_rej_full,
               full_attempt_reject_reasons=_hist(s["reason"] for s in sv_full if s["ok"] is False),
               full_attempt_stop_reasons=_hist(s["reason"] for s in sv_full if s["ok"]),
               steps_fell_back=sum(1 for s in steps if s["fell_back"]),
               n_pieces=len(sv_pc), pieces_ok=sum(1 for s in sv_pc if s["ok"]),
               pieces_failed=sum(1 for s in sv_pc if s["ok"] is False),
               piece_fail_reasons=_hist(s["reason"] for s in sv_pc if s["ok"] is False),
               piece_depth_hist=_hist(s["depth"] for s in sv_pc),
               piece_passes=stats(s["npass"] for s in sv_pc),
               net_calls=sum(p["net_on"] for p in rec.passes), net_calls_full=sum(p["net_on"] for p in full),
               net_calls_pieces=sum(p["net_on"] for p in pcs), gate_opens=sum(p["gate_open"] for p in rec.passes),
               net_calls_ledger=sum(p["n_nn"] for p in rec.passes),
               net_calls_ledger_minus_recorded=sum(p["n_nn"] for p in rec.passes) - sum(p["net_on"] for p in rec.passes),
               net_forward_calls_timed=rec.n_net_fwd, net_forward_s=rec.net_s_total,
               rates_full=rates(full), rates_pieces=rates(pcs),
               n_rhs_passes=sum(p["n_rhs"] for p in rec.passes), n_krylov_passes=sum(p["n_krylov"] for p in rec.passes),
               n_rhs_steps=sum(s["n_rhs"] for s in steps if s["n_rhs"] is not None),
               wall_steps_s=sum(s["wall_step_s"] for s in steps), wall_step=stats(s["wall_step_s"] for s in steps),
               wall_run_s=row.get("wall_single_s"), err_T_scheme_norm=row.get("err_T_scheme_norm"),
               err_T_rel_l2=row.get("err_T_rel_l2"), errors_scheme_grid=row.get("errors"),
               errors_rel_l2_grid=row.get("errors_rel_l2"), counters=row.get("counters"),
               nsubfb=row.get("nsubfb"), cost=cost, anomalies=list(rec.anomalies), n_hook_events=rec.n_events)
    out.update(extra or {})
    return out


def _hist(xs):
    h = {}
    for x in xs:
        h[str(x)] = h.get(str(x), 0) + 1
    return dict(sorted(h.items()))


def consistency(rec, row):
    """the recorder against the scheme's own logs (rule: a contradiction is a STOP, never a finding): every full attempt
    in steps_detail has the same pass count and the same |D_k| sequence as the recorder's solve; every piece's |D| list
    (piece_log v3_passes) the same; the per-step pass totals equal; |c_k| equals the scheme's logged c (net passes)"""
    bad = []
    det = (row or {}).get("steps_detail") or []
    for st in rec.steps:
        i = st["step"]
        d = next((x for x in det if int(x.get("i", -1)) == i), None)
        if d is None:
            bad.append("step %d: no scheme step record" % i)
            continue
        sv = [rec.solves[j] for j in st["solves"]]
        full = [s for s in sv if s["kind"] == "full"]
        atts = d.get("attempts") or []
        if len(atts) != len(full):
            bad.append("step %d: %d attempts logged, %d recorded" % (i, len(atts), len(full)))
        for a, s in zip(atts, full):
            Dl = [p.get("D") for p in a.get("passes") or []]
            Dr = [p["D"] for p in rec.passes if p["solve"] == s["solve"]]
            if len(Dl) != s["npass"] and not (len(Dl) == s["npass"] + 1 and a.get("reason") in ("rate_nonfinite", "diverged")):
                bad.append("step %d attempt %s: %d passes logged, %d recorded" % (i, a.get("attempt"), len(Dl), s["npass"]))
            for x, y in zip(Dl, Dr):
                if fin(x) and fin(y) and float(x) != float(y):
                    bad.append("step %d attempt %s: |D| %r logged vs %r recorded" % (i, a.get("attempt"), x, y))
                    break
            for p_, r_ in zip(a.get("passes") or [], [p for p in rec.passes if p["solve"] == s["solve"]]):
                if r_["net_on"] and fin(p_.get("c")) and abs(float(p_["c"]) - r_["c"]) > 1e-12 * max(1.0, r_["c"]):
                    bad.append("step %d attempt %s pass %d: |c| %r logged vs %r recorded" % (
                        i, a.get("attempt"), r_["k"], p_.get("c"), r_["c"]))
        pcs_l = d.get("pieces") or []
        pcs = [s for s in sv if s["kind"] == "piece"]
        if pcs_l and len(pcs_l) != len(pcs):
            bad.append("step %d: %d pieces logged, %d recorded" % (i, len(pcs_l), len(pcs)))
        for pl, s in zip(pcs_l, pcs):
            if int(pl.get("npass", -1)) != s["npass"] and not (int(pl.get("npass", -1)) == s["npass"] + 1 and not s["ok"]):
                bad.append("step %d piece t0 %s: %s passes logged, %d recorded" % (i, pl.get("t0"), pl.get("npass"),
                                                                                    s["npass"]))
    return bad


def cost_problems(cost, steps):
    """review B1: why the cost is NOT a usable comparison measure ([] = priced): run cost_status 'ok', a finite headline
    (start excluded) and total, no step-pricing error, a finite feq_step on every main step"""
    c = cost or {}
    bad = []
    if c.get("cost_status") != "ok":
        bad.append("cost_status %r" % (c.get("cost_status"),))
    for k in ("cost_head", "cost_total"):
        if not fin(c.get(k)):
            bad.append("%s %r not finite" % (k, c.get(k)))
    if c.get("step_pricing_error"):
        bad.append("step pricing error: %s" % c["step_pricing_error"])
    nb = [s["step"] for s in steps or [] if not fin(s.get("feq_step"))]
    if nb or not steps:
        bad.append("feq_step not finite on %d of %d steps (first %s)" % (len(nb), len(steps or []), nb[:5]))
    return bad


SAME_KEYS = ("tree_commit", "reference_record_sha256", "dt_over_h", "window", "n_steps_planned", "t0", "start_ledger")


def arms_identity(plain, net):
    """review B2 (consistency, not a decision): the two arms of one (case, N) ran on the same tree, reference, dt, step
    plan and start time, and their start ramps (net-free in both arms) charged the SAME ledger; n_steps equal when both
    completed.  Returns the list of mismatches ([] = identical inputs)."""
    bad = []
    for k in SAME_KEYS:
        a, b = plain.get(k), net.get(k)
        if a is None or b is None or a != b:
            bad.append("%s: plain %r vs net %r" % (k, a, b))
    if plain.get("completed") and net.get("completed") and plain.get("n_steps") != net.get("n_steps"):
        bad.append("n_steps: plain %r vs net %r" % (plain.get("n_steps"), net.get("n_steps")))
    return bad


# ------------------------------------------------------------------------------------------------ the two arms
SIDE_COLS = (("passes per main step (attempts + pieces)", "passes_per_step", "%.3f"), ("full-attempt passes / step", "passes_full_per_step", "%.3f"),
             ("full attempts rejected", "full_attempts_rejected", "%d"), ("steps that fell back", "steps_fell_back", "%d"),
             ("pieces (ok / failed)", None, None), ("piece passes (total)", "passes_pieces", "%d"),
             ("net calls (full / pieces)", None, None), ("cost f-eq head (start excluded)", "cost_head", "%.6g"),
             ("cost f-eq total", "cost_total", "%.6g"), ("RHS evaluations (steps)", "n_rhs_steps", "%d"),
             ("wall, steps (s; incl. I/O: reference reads at grid points, syncs)", "wall_steps_s", "%.1f"),
             ("wall, run incl. compile and I/O (s)", "wall_run_s", "%.1f"),
             ("net forward wall (s)", "net_forward_s", "%.2f"), ("error at T, scheme norm", "err_T_scheme_norm", "%.6g"),
             ("error at T, rel l2", "err_T_rel_l2", "%.6g"), ("completed", "completed", "%s"))


def side_by_side(sums):
    """markdown: one column per arm (each summary has arm / case / N); one table per (case, N), never pooled"""
    md = []
    keys = sorted({(s["case"], int(s["N"])) for s in sums})
    for case, N in keys:
        ss = [s for s in sums if s["case"] == case and int(s["N"]) == N]
        ss.sort(key=lambda s: 0 if s["arm"] == "plain" else 1)
        md += ["### %s, N %d (dt = %s h_RK3)" % (case, N, ss[0].get("dt_over_h")), "",
               "| quantity | " + " | ".join("net %s" % ("OFF (plain)" if s["arm"] == "plain" else "ON") for s in ss) + " |",
               "|---|" + "---|" * len(ss)]
        for name, key, f in SIDE_COLS:
            vals = []
            for s in ss:
                if name.startswith("pieces"):
                    vals.append("%s / %s" % (s.get("pieces_ok"), s.get("pieces_failed")))
                elif name.startswith("net calls"):
                    vals.append("%s / %s" % (s.get("net_calls_full"), s.get("net_calls_pieces")))
                else:
                    v = (s.get("cost") or {}).get(key) if key in ("cost_head", "cost_total") else s.get(key)
                    vals.append(_fmt(v, f))
            md.append("| %s | %s |" % (name, " | ".join(vals)))
        for lab, part in (("full attempts", "rates_full"), ("pieces", "rates_pieces")):
            for q in ("q_phi", "q_in", "q_D"):
                md.append("| %s %s median / max (n) | %s |" % (lab, q, " | ".join(
                    "%s / %s (%s)" % (_fmt(s[part][q]["median"], "%.3g"), _fmt(s[part][q]["max"], "%.3g"), s[part][q]["n"])
                    for s in ss)))
        md.append("")
    return md


def _fmt(v, f):
    if v is None:
        return "-"
    if f == "%s":
        return str(v)
    try:
        if f == "%d":
            return "%d" % int(v)
        return f % float(v) if math.isfinite(float(v)) else str(v)
    except (TypeError, ValueError):
        return str(v)
