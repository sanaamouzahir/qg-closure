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
             "n_nn", "ledger", "wall_pass_s", "net_fwd_s",
             # diagnostic job 11 Nov (record only; DIAG_PASS_COLS below)
             "h", "phi_pre", "floor", "floor_thr", "e_ref", "theta", "theta_val", "theta_thr", "F_q",
             "d_share", "D_share", "d_mean", "c_mean", "c_mean_raw", "c_mean_after",
             "n_solves_log", "solve_its", "solve_its_max", "solve_tol_min", "solve_tol_max", "solve_rel_true_max",
             "solve_rel_true", "solve_its_list", "e_piece", "e_piece_src", "theta_fired",
             # diagnostic job 2 (record only, from the pass_hook event; None when the scheme has no such switch)
             "s1_tight", "g1_net_skipped", "g3_scale",
             # diagnostic job 3 (12 Nov, record only): on every NET CALL the per-field mean of the net's correction
             # BEFORE the zero-mean projection (net arms without the projection: of c as returned) and of the plain
             # update d_k the net was handed (None on passes without a net call); piece_floor_reads' per-pass flags
             "net_c_mean_raw", "net_d_mean", "f3_D_floor", "f3_d_floor", "rec_s")
DIAG_PASS_COLS = PASS_COLS[PASS_COLS.index("h"):]
SOLVE_COLS = ("arm", "case", "N", "step", "solve", "kind", "attempt", "depth", "h", "h_over_dt", "t0", "nu", "npass",
              "n_pass_rows", "n_net", "n_gate_open", "ok", "reason", "accepted_by_step", "q_phi_list", "q_D_list",
              "D_list", "n_rhs", "n_krylov", "ledger", "wall_solve_s", "net_fwd_s",
              "parent", "stop_kind", "floor", "e_ref", "n_solves_log", "solve_its", "solve_rel_true_max", "e_piece_list",
              "e_piece_src_list", "theta_fired_any", "saved", "rec_s")
STEP_COLS = ("arm", "case", "N", "step", "t_from", "t", "dt", "kind", "fell_back", "fallback_reason", "n_attempts",
             "attempt_reasons", "passes_attempts", "passes_pieces", "passes_total", "n_pieces", "n_pieces_ok",
             "n_pieces_failed", "depth_max", "piece_h_over_dt", "piece_passes", "net_calls", "net_calls_attempts",
             "net_calls_pieces", "net_calls_ledger", "gate_opens", "rejections_rate_gt1", "rejections_other", "stop", "npass_accepted",
             "q_phi_max", "q_D_max", "n_rhs", "n_f", "n_f_fd", "n_krylov", "feq_step", "feq_pieces",
             "feq_attempts_rejected", "feq_attempts_accepted", "eps_scheme", "eps_rel_l2", "eps_ref_source", "wall_step_s",
             "net_fwd_s", "failed",
             "field_mean", "stop_kinds_full", "stop_kinds_pieces", "saved", "record_s")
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


def jl(xs):
    """a list of floats (None for a non-finite value) as compact json"""
    if xs is None:
        return None
    return json.dumps([fl(x) for x in xs])


# ------------------------------------------------------------------------------------------------ fields (record only)
class FieldOps:
    """per-field reductions of a state-shaped array (record only: the backend's own ops, NEVER the scheme's counted norm,
    so nothing reaches the ledger).  Layout: a state of ndim >= 2 has its fields on axis 0 (3-D: (5, N, N, N)); a 1-D
    state is one field.  Weighted squares use the problem's norm weights w (the scheme norm |a|^2 = sum (w a)^2), so the
    field shares of |d|^2 add up to 1 in the scheme norm.  Means are plain cell means (uniform grid)."""

    def __init__(self, xp, w=None, to_host=None):
        self.xp, self.w = xp, w
        self.to_host = to_host or (lambda a: __import__("numpy").asarray(a))

    def nf(self, a):
        return int(a.shape[0]) if getattr(a, "ndim", 1) >= 2 else 1

    def _rows(self, a):
        return a.reshape((self.nf(a), -1))

    def sq(self, a):
        xp = self.xp
        r = xp.real(a)
        s = (self.w * self.w) * r * r if self.w is not None else r * r
        return [float(x) for x in self.to_host(xp.sum(self._rows(s), axis=1))]

    def share(self, a):
        s = self.sq(a)
        t = sum(s)
        return [x / t for x in s] if t > 0 and math.isfinite(t) else [None] * len(s)

    def mean_dev(self, a):
        """per-field cell means, ON THE DEVICE (shape (nf,))"""
        return self.xp.mean(self._rows(self.xp.real(a)), axis=1)

    def mean(self, a):
        return [float(x) for x in self.to_host(self.mean_dev(a))]

    def remove_mean(self, a):
        """a minus each field's cell mean (the zero-mean projection) and the removed means (device)"""
        m = self.mean_dev(a)
        if getattr(a, "ndim", 1) >= 2:
            return a - m.reshape((m.shape[0],) + (1,) * (a.ndim - 1)), m
        return a - m[0], m


def install_zero_mean(sch, fops, rec):
    """ARM C2 (Sanaa 11 Nov: driver side, rhem3 untouched): the pass net's correction c_k is returned with each field's
    cell mean removed, c_k <- c_k - mean_f(c_k), BEFORE the scheme adds it (D_k = d_k + c_k).  Wraps the instance's
    _nn2_corr (installed BEFORE nof_core.install, so the net timing includes the projection).  Charged to the scheme's
    ledger as one 'norm' (the per-field reductions) + one 'axpy' (the subtraction) of the state length: it is part of the
    arm's scheme, not of the record.  The removed means and the means after are recorded per pass (c_mean_raw /
    c_mean_after)."""
    corr0 = sch._nn2_corr

    def _nn2_corr(d, *a, **k):
        c = corr0(d, *a, **k)
        c2, m = fops.remove_mean(c)
        n = int(getattr(c, "size", 1))
        sch._V("norm", n)
        sch._V("axpy", n)
        t1 = rec.clock()
        rec.note_zm([float(x) for x in fops.to_host(m)], fops.mean(c2))
        rec.rec_extra += rec.clock() - t1
        return c2
    sch._nn2_corr = _nn2_corr
    sch.nof_zero_mean = True
    return sch


class StepSaver:
    """saved states (record only, Sanaa's spec 11 Nov): WHOLE formula steps only (the index set `steps`), every solve of
    the step (full attempts and fallback pieces): its start state u0, initial iterate uP (pieces), last iterate (ok: the
    returned state; failed: the last pass's u_k + D_k), accepted flag, depth, h, t0, parent; plus the step's macro
    history S (every array entry: u, um, uq, f, fm, fq, Jf when present -- the first half-piece's uq_half start reads
    u_(n-2), u_(n-1), u_n and their f) and the accepted output state.  One step_XXXX.npz per saved step + index.csv (one
    row per array saved).  Device references are held during the step and copied to the host AFTER the step's wall."""

    def __init__(self, out, steps, to_host=None, meta=None):
        self.out, self.steps = out, set(int(s) for s in steps)
        self.to_host = to_host or (lambda a: __import__("numpy").asarray(a))
        self.meta = dict(meta or {})
        self.cur = None
        self.bytes = 0
        self.n_files = 0
        self.index = os.path.join(out, "index.csv")
        os.makedirs(out, exist_ok=True)

    def active(self):
        return self.cur is not None

    def begin(self, i, S):
        if int(i) not in self.steps:
            self.cur = None
            return
        self.cur = dict(i=int(i), S={k: v for k, v in S.items() if hasattr(v, "shape") and getattr(v, "ndim", 0) >= 1},
                        t=float(S["t"]), solves=[])

    def solve_begin(self, sid, ev, meta):
        if self.cur is None:
            return
        self.cur["solves"].append(dict(meta, sid=sid, u0=ev.get("u0"), uP=ev.get("uP"), last_u=None, last_D=None,
                                       u_end=None))

    def solve_pass(self, uk, D):
        if self.cur is None or not self.cur["solves"]:
            return
        s = self.cur["solves"][-1]
        s["last_u"], s["last_D"] = uk, D

    def solve_end(self, ok, reason, u):
        if self.cur is None or not self.cur["solves"]:
            return
        self.cur["solves"][-1].update(ok=bool(ok), reason=str(reason), u_end=u)

    def end(self, S2, solves_meta):
        """write the step (host copies); solves_meta = {sid: the recorder's solve row} (accepted_by_step, npass, ...)"""
        if self.cur is None:
            return None
        import numpy as np
        c, self.cur = self.cur, None
        arrs, rows = {}, []
        h = self.to_host
        for k, v in c["S"].items():
            arrs["S_" + k] = np.asarray(h(v))
            rows.append(dict(name="S_" + k, role="macro history S[%r]" % k))
        if S2 is not None:
            arrs["out_u"] = np.asarray(h(S2["u"]))
            rows.append(dict(name="out_u", role="accepted output state of the step"))
        for j, s in enumerate(c["solves"]):
            m = solves_meta.get(s["sid"], {})
            base = dict(solve=s["sid"], j=j, kind=s.get("kind"), attempt=s.get("attempt"), depth=s.get("depth"),
                        h=s.get("h"), t0=s.get("t0"), parent=m.get("parent"), ok=int(bool(s.get("ok"))),
                        accepted=m.get("accepted_by_step"), npass=m.get("npass"), reason=s.get("reason"))
            for nm, v in (("u0", s.get("u0")), ("uP", s.get("uP"))):
                if v is not None:
                    arrs["s%02d_%s" % (j, nm)] = np.asarray(h(v))
                    rows.append(dict(base, name="s%02d_%s" % (j, nm), role=(
                        "initial iterate (full attempt: the predictor; its start state is S_u)" if s.get("kind") == "full"
                        else ("piece start state u0" if nm == "u0" else "piece initial iterate uP"))))
            if s.get("u_end") is not None:
                arrs["s%02d_last" % j] = np.asarray(h(s["u_end"]))
                rows.append(dict(base, name="s%02d_last" % j, role="last iterate (returned state)"))
            elif s.get("last_u") is not None and s.get("last_D") is not None:
                arrs["s%02d_last" % j] = np.asarray(h(s["last_u"])) + np.asarray(h(s["last_D"]))
                rows.append(dict(base, name="s%02d_last" % j, role="last iterate u_k + D_k (failed solve)"))
            else:
                rows.append(dict(base, name="", role="no iterate (failed before its first pass)"))
        fn = "step_%04d.npz" % c["i"]
        p = os.path.join(self.out, fn)
        tmp = p + ".tmp.npz"
        np.savez(tmp, **arrs)
        os.replace(tmp, p)
        self.bytes += os.path.getsize(p)
        self.n_files += 1
        new = not os.path.exists(self.index)
        cols = ("step", "t", "file", "name", "role", "solve", "j", "kind", "attempt", "depth", "h", "t0", "parent", "ok",
                "accepted", "npass", "reason", "shape", "dtype")
        with open(self.index, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(cols), extrasaction="ignore")
            if new:
                w.writeheader()
            for r in rows:
                a = arrs.get(r["name"])
                w.writerow({k: _cell(v) for k, v in dict(r, step=c["i"], t=c["t"], file=fn,
                                                          shape=(list(a.shape) if a is not None else None),
                                                          dtype=(str(a.dtype) if a is not None else None)).items()})
        return dict(file=fn, n_arrays=len(arrs), bytes=os.path.getsize(p))


class PieceLaw:
    """ARM P / P2 (Sanaa 11 Nov; main's ruling 11 Nov: no lag): rhem4's v3_piece_eref callable.  EVERY fallback piece of
    size h starting at t0 gets the law at its OWN start time (source label 'law_C(t)'):
        e = scale C(c) (h / h_RK3)^5,  log10 C(c) = polyval(coef, log10 c),  c = (t0 - T0) / h_RK3
        clamped to the fit's range [c_min, c_max] (no extrapolation of the quadratic)
    (there is no per-piece measurement, so a 'lagged' estimate would only carry an OLD law value and miss C's drift,
    ~x0.8 per 100 h_RK3; lag=True is kept only as a recorded, non-default switch: prev_e (h / prev_h)^5)
    C = the per-flow trend fit of check 5 (pstop_check5_C_variation_20261111, c_variation.py: quadratic in log10 c of
    log10 C over the 147 Richardson triples), FROZEN in nof_piece_law.json (sha pinned in nof.py).  C is measured on the
    ABSOLUTE scheme norm of the piece error (REPORT: 'absolute scheme norm, not divided by nu'), and rhem4 compares the
    ABSOLUTE F |D_k| with theta e_piece, so e is absolute, NO division by nu (main's ruling 11 Nov; div_nu stays False).
    scale: P 1.0, P2 0.5 (the KH law over-predicts phase-1's measured errors by 1.6-2x).  Every call is logged (.log) and
    the last one is .last (the recorder books e_piece_src per piece from it)."""
    __name__ = "nof_piece_law"

    def __init__(self, coef, T0, h_rk3, c_min, c_max, scale=1.0, div_nu=False, lag=False, label=None):
        self.coef = [float(x) for x in coef]
        self.T0, self.h_rk3, self.c_min, self.c_max = float(T0), float(h_rk3), float(c_min), float(c_max)
        self.scale, self.div_nu, self.lag, self.label = float(scale), bool(div_nu), bool(lag), label
        self.log, self.last = [], None

    def C(self, c):
        cc = min(max(float(c), self.c_min), self.c_max)
        x = math.log10(cc)
        y = 0.0
        for a in self.coef:                              # numpy.polyval order: highest power first
            y = y * x + a
        return 10.0 ** y, cc != float(c)

    def __call__(self, info):
        h, t0 = float(info["h"]), float(info["t0"])
        c = (t0 - self.T0) / self.h_rk3
        C, clamped = self.C(c)
        law = self.scale * C * (h / self.h_rk3) ** 5
        if self.div_nu:
            law = law / float(info["nu"])
        ph, pe = info.get("prev_h"), info.get("prev_e_piece")
        if self.lag and ph is not None and pe is not None and float(ph) > 0:
            e, src = float(pe) * (h / float(ph)) ** 5, "lagged"
        else:
            e, src = law, "law_C(t)"
        self.last = dict(t0=t0, h=h, depth=info.get("depth"), nu=info.get("nu"), c=c, C=C, clamped=bool(clamped),
                         e_law=law, e=e, src=src, prev_h=ph, prev_e_piece=pe, scale=self.scale)
        self.log.append(self.last)
        return e

    def describe(self):
        return dict(rule="every piece: scale C(c(t0)) (h/h_RK3)^5, absolute, no nu" + (" (lag on)" if self.lag else ""),
                    coef=self.coef, T0=self.T0, h_rk3=self.h_rk3, c_min=self.c_min, c_max=self.c_max,
                    scale=self.scale, div_nu=self.div_nu, lag=self.lag, label=self.label)


def save_steps_plan(n_steps, n_save=20):
    """about n_save whole-step indices spread evenly over 0..n_steps-1 (first and last included)"""
    n = int(n_steps)
    if n <= 0:
        return []
    if n <= n_save:
        return list(range(n))
    return sorted({int(round(i * (n - 1) / float(n_save - 1))) for i in range(n_save)})


# ------------------------------------------------------------------------------------------------ the recorder
class StepLimit(BaseException):
    """a PRODUCTION step budget (arm B3: the first 16 formula steps) is reached: the run ends there on purpose"""


def _ev_flag(ev, key):
    """a job-2 switch flag from a pass event: 1 / 0, None when the event does not carry it (record only)"""
    v = ev.get(key)
    return None if v is None else int(bool(v))


def switch_counts(rec):
    """job 2 (record only): passes where S1's tight solve was active, where G1 skipped the net, where G3 scaled c (scale
    < 1); n_recorded = passes whose event carried the key (0 = the switch is absent on this scheme)"""
    out = {}
    for col, test in (("s1_tight", lambda v: v == 1), ("g1_net_skipped", lambda v: v == 1),
                      ("g3_scale", lambda v: fin(v) and float(v) < 1.0)):
        vals = [p.get(col) for p in rec.passes if p.get(col) is not None]
        out[col] = dict(n_recorded=len(vals), n_active=sum(1 for v in vals if test(v)))
    sc = [float(p["g3_scale"]) for p in rec.passes if fin(p.get("g3_scale"))]
    out["g3_scale"].update(min=min(sc, default=None), median=(sorted(sc)[len(sc) // 2] if sc else None))
    return out


class PassRecorder:
    """rhem3.pass_hook (record only).  sch: the live scheme (p.norm for |c_k|, led for the ledger); q_in_fn = rhem3.g7_q_in.
    Diagnostic job (11 Nov, all optional, record only): fac_fn = rhem3.fac_g7 (the relative test's value F(q) |D_k|);
    fops = FieldOps (per-field shares of |d_k|^2 / |D_k|^2, per-field means of d_k and c_k); saver = StepSaver; the
    inner solves of each pass from the problem's own solve log (prob_raw.solves: iterations, target tol, achieved true
    residual).  The recorder's own wall (rec_s per pass, record_s per step) is a SEPARATE record-only category: it never
    reaches the ledger.  Holds NO array reference after an event returns (except the saver's, on saved steps only)."""

    def __init__(self, sch, q_in_fn, clock=time.perf_counter, meta=None, fac_fn=None, fops=None, saver=None):
        self.sch, self.q_in_fn, self.clock = sch, q_in_fn, clock
        # the scheme norm WITHOUT a ledger charge: rhem3 wraps the problem in _CountedProb (norm charged as a vector op);
        # the record must not change the ledger (= the priced cost), so the wrapped problem's own norm is used
        self._norm = getattr(sch.p, "_p", sch.p).norm
        # the gate as rhem3._v3_net tests it (record only): not cross-L (k >= 2 under v3) and min(1, q_phi) > pass_gate.
        # On the net arm gate_open != net_on only where the net was called and returned a non-finite D (piece: c = 0)
        self.pass_gate = float((getattr(sch, "o", None) or {}).get("pass_gate", 0.2))
        self.meta = dict(meta or {})
        self.fac_fn, self.fops, self.saver = fac_fn, fops, saver
        self.passes, self.solves, self.steps = [], [], []
        self.cur = None
        self.step_i = 0                     # the index of the formula step being run (the step wrapper sets it)
        self.net_s = 0.0                    # net forward wall since the last pass event (the timing wrapper adds)
        self.n_net_fwd = 0
        self.net_s_total = 0.0
        self.n_events = 0
        self.anomalies = []                 # consistency findings (never silent; written to the summary)
        self.rec_s_total = 0.0              # the recorder's own wall (record-only category)
        self.rec_extra = 0.0                # record-only wall spent outside the hook (zero-mean record, saver, means)
        self._zm = None                     # C2: (removed means, means after) of the last net call
        self._sl = (None, 0)                # (the problem's solve list object, index) at the previous event
        self._last_row = None
        self._s1_i = None                   # job 2 S1: sch.s1_log index at the previous pass event
        self._step_fail_by_depth = {}       # this step: depth -> the last failed solve (parent of the next pieces)

    def note_net(self, s):
        self.net_s += float(s)
        self.net_s_total += float(s)
        self.n_net_fwd += 1

    def _s1_new(self, ev):
        """S1 (record only): 1 if any S1 decision since the previous pass event was tight, 0 if S1 decided and none was,
        None when the scheme has no S1 log or S1 made no decision for this pass (pass 0).  A test may put the flag in
        the event itself under 's1_tight' (taken as is)."""
        if ev.get("s1_tight") is not None:
            return int(bool(ev["s1_tight"]))
        lg = getattr(self.sch, SW["s1_log"], None)
        if not isinstance(lg, list):
            return None
        i0 = self._s1_i if (self._s1_i is not None and self._s1_i <= len(lg)) else 0
        new = lg[i0:]
        self._s1_i = len(lg)
        return None if not new else int(any(bool(r.get("tight")) for r in new))

    def note_zm(self, raw, after):
        self._zm = (raw, after)

    # the inner solves since the previous event (record only): prob_raw.solves is a list the problem appends to and the
    # driver swaps (take()) only between steps
    def _solve_list(self):
        sl = getattr(getattr(self.sch, "prob_raw", None), "solves", None)
        return sl if isinstance(sl, list) else None

    def _mark_solves(self, i0=None):
        sl = self._solve_list()
        self._sl = (sl, len(sl) if (sl is not None and i0 is None) else (i0 or 0))

    def _new_solves(self):
        sl = self._solve_list()
        if sl is None:
            return []
        o, i0 = self._sl
        new = sl[i0:] if (o is sl and i0 <= len(sl)) else list(sl)
        self._sl = (sl, len(sl))
        return new

    def _close(self, ok, reason):
        s = self.cur
        if s is None:
            return
        t = self.clock()
        led = ck(self.sch.led.diff(s.pop("_led0")))
        s.pop("_led", None)
        rows = s["_rows"]
        s.update(ok=ok, reason=reason, wall_solve_s=t - s.pop("_t0"), ledger=json.dumps(led), n_rhs=by_key(led, F_KEYS + FD_KEYS),
                 n_krylov=by_key(led, KRY_KEYS), n_pass_rows=len(rows),
                 q_phi_list=json.dumps([r["q_phi"] for r in rows]),
                 q_D_list=json.dumps([r["q_D"] for r in rows]), D_list=json.dumps([r["D"] for r in rows]),
                 stop_kind=(rows[-1]["stop"] if (ok and rows) else None),
                 n_solves_log=sum(int(r["n_solves_log"] or 0) for r in rows),
                 solve_its=sum(int(r["solve_its"] or 0) for r in rows),
                 solve_rel_true_max=max([r["solve_rel_true_max"] for r in rows if fin(r["solve_rel_true_max"])],
                                        default=None),
                 e_piece_list=json.dumps([r["e_piece"] for r in rows]),
                 e_piece_src_list=json.dumps([r["e_piece_src"] for r in rows]),
                 theta_fired_any=int(any(r["theta_fired"] for r in rows)),
                 rec_s=sum(float(r["rec_s"] or 0.0) for r in rows))
        if ok is False:
            self._step_fail_by_depth[s["depth"] if s["kind"] == "piece" else -1] = s["solve"]
        s.pop("_tl", None)
        s.pop("_esrc", None)
        s.pop("_rows", None)
        s.pop("_prev_net", None)
        self.cur = None

    def __call__(self, ev):
        t_in = self.clock()
        try:
            self._event(ev, t_in)
        finally:
            dt_ = self.clock() - t_in
            self.rec_s_total += dt_
            if self._last_row is not None:
                self._last_row["rec_s"] = dt_
                self._last_row = None
            if self.cur is not None:
                self.cur["_tl"] = self.clock()          # the pass wall excludes the recorder's own work

    def _piece_src(self, ev):
        """arm P: the source of this piece's e_piece as the callable recorded it (PieceLaw.last: 'law_C(t)')"""
        fn = (getattr(self.sch, "p4", None) or {}).get("v3_piece_eref")
        last = getattr(fn, "last", None)
        if not last:
            return None
        if fl(last.get("t0")) == fl(ev.get("t0")) and fl(last.get("h")) == fl(ev.get("h")):
            return last.get("src")
        self.anomalies.append("piece t0 %r: the e_piece callable's last call (t0 %r) is not this piece" % (
            ev.get("t0"), last.get("t0")))
        return None

    def _event(self, ev, t):
        self.n_events += 1
        e = ev.get("ev")
        if e == "begin":
            if self.cur is not None:
                self.anomalies.append("solve %d: no end event before the next begin" % self.cur["solve"])
                self._close(None, "no end event")
            kind = ev["kind"]
            depth = (0 if kind == "full" else int(ev.get("depth") or 0))
            # parent: a piece at depth 0 = the step's last failed full attempt; at depth d >= 1 = the last failed piece
            # of depth d - 1 in this step (the halving recursion); a full attempt has none
            parent = None if kind == "full" else self._step_fail_by_depth.get(depth - 1 if depth >= 1 else -1)
            o = getattr(self.sch, "o", None) or {}
            fk = getattr(self.sch, "floor_knobs", None) or {}
            floor = o.get("newton_tol") if kind == "full" else fk.get("piece_floor")
            e_ref = (getattr(self.sch, "_v3_eref", None) or {}).get(float(ev["h"])) if kind == "full" else None
            self.cur = dict(self.meta, step=self.step_i, solve=len(self.solves), kind=kind, attempt=ev.get("attempt"),
                            depth=depth, h=float(ev["h"]),
                            t0=fl(ev.get("t0")), nu=float(ev["nu"]), npass=0, n_net=0, n_gate_open=0, net_fwd_s=0.0,
                            accepted_by_step=None, parent=parent, floor=fl(floor), e_ref=fl(e_ref),
                            saved=int(bool(self.saver is not None and self.saver.active())),
                            _esrc=self._piece_src(ev) if kind == "piece" else None,
                            _t0=t, _tl=t, _led0=self.sch.led.snapshot(),
                            _led=self.sch.led.snapshot(), _rows=[], _prev_net=False)
            # the full attempt's pass 0 solves run BEFORE its begin event: rhem3 marks the solve list there (_g7_si)
            if kind == "full" and isinstance(getattr(self.sch, "_g7_si", None), int):
                self._mark_solves(self.sch._g7_si)
            else:
                self._mark_solves()
            self.solves.append(self.cur)
            if self.saver is not None:
                self.saver.solve_begin(self.cur["solve"], ev, dict(kind=kind, attempt=ev.get("attempt"), depth=depth,
                                                                   h=float(ev["h"]), t0=fl(ev.get("t0"))))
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
                c = None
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
            # the tests' values against their thresholds (raw: the would-fire flags are computed post-run from these)
            nu = s["nu"]
            floor_thr = s["floor"] * nu if s["floor"] is not None else None
            Fq = float(self.fac_fn(q_stop)) if (self.fac_fn is not None and q_stop is not None) else None
            theta = float(getattr(self.sch, "theta", float("nan")))
            e_piece = ev.get("e_piece")                  # rhem4 (arm P) only; absent in rhem3
            e_cmp = s["e_ref"] if s["kind"] == "full" else (fl(e_piece) if e_piece is not None else None)
            theta_p = ev.get("theta_piece")
            if theta_p is None and s["kind"] == "piece" and e_piece is not None:
                theta_p = (getattr(self.sch, "p4", None) or {}).get("v3_piece_theta")
            th = float(theta_p) if (theta_p is not None and s["kind"] == "piece") else theta
            # the inner solves of this pass (problem's own log; the ledger's gmres_it keys are the priced counts)
            sv = self._new_solves()
            its = [int(r.get("vcycles") or 0) for r in sv]
            tols = [float(r["tol"]) for r in sv if r.get("tol") is not None]
            rels = [float(r["rel_true"]) for r in sv if r.get("rel_true") is not None]
            row = dict(self.meta, step=s["step"], solve=s["solve"], kind=s["kind"], attempt=s["attempt"], depth=s["depth"],
                       t0=s["t0"], k=k, nu=nu, d=fl(nd_d), D=fl(nD), c=cn, c_over_d=(cn / nd_d if nd_d else None),
                       D_over_nu=(nD / nu if fin(nD) else None), q_phi=fl(q_phi), q_in=fl(q_in),
                       q_in_fed=int(q_fed is not None), q_D=fl(q_D), q_d=fl(q_d), q_stop=fl(q_stop), nd_stop=fl(nd_stop),
                       net_on=int(net_on), gate_open=gate, cross_l=(None if cross is None else int(bool(cross))),
                       act=act, test=test, stop=(test if act == "stop" else None),
                       reject=(test if act == "reject" else None), n_f=by_key(led, F_KEYS), n_f_fd=by_key(led, FD_KEYS),
                       n_rhs=by_key(led, F_KEYS + FD_KEYS), n_krylov=by_key(led, KRY_KEYS),
                       n_solve=by_key(led, SOLVE_KEYS), n_nn=nn_calls(led), ledger=json.dumps(led),
                       wall_pass_s=t - s["_tl"], net_fwd_s=self.net_s, h=s["h"],
                       phi_pre=ev.get("phi_pre"), floor=s["floor"], floor_thr=fl(floor_thr), e_ref=s["e_ref"],
                       theta=fl(th),
                       theta_val=(fl(ev["test_value"]) if "test_value" in ev else
                                  (fl(Fq * nd_stop) if Fq is not None else None)),
                       theta_thr=(fl(ev["thr"]) if "thr" in ev else (fl(th * e_cmp) if e_cmp is not None else None)),
                       F_q=fl(Fq),
                       d_share=None, D_share=None, d_mean=None, c_mean=None, c_mean_raw=None, c_mean_after=None,
                       n_solves_log=len(sv), solve_its=sum(its), solve_its_max=max(its, default=None),
                       solve_tol_min=min(tols, default=None), solve_tol_max=max(tols, default=None),
                       solve_rel_true_max=max(rels, default=None), solve_rel_true=jl(rels), solve_its_list=json.dumps(its),
                       e_piece=fl(e_piece), e_piece_src=(ev.get("e_piece_src") or (s.get("_esrc") if e_piece is not None
                                                                                    else None)),
                       theta_fired=(int(bool(ev["theta_fired"])) if ev.get("theta_fired") is not None else
                                    int(act == "stop" and test == "theta")),
                       s1_tight=self._s1_new(ev), g1_net_skipped=_ev_flag(ev, SW["g1_ev"]),
                       g3_scale=fl(ev.get(SW["g3_ev"])) if ev.get(SW["g3_ev"]) is not None else None,
                       net_c_mean_raw=None, net_d_mean=None,
                       f3_D_floor=(None if ev.get("f3_D_floor") is None else int(bool(ev["f3_D_floor"]))),
                       f3_d_floor=(None if ev.get("f3_d_floor") is None else int(bool(ev["f3_d_floor"]))), rec_s=None)
            if self.fops is not None:                    # per-field (record only; backend ops, no ledger)
                dv = ev.get("d")
                if dv is not None:
                    row["d_share"] = jl(self.fops.share(dv))
                    row["d_mean"] = jl(self.fops.mean(dv))
                    Dv = ev.get("D") if has_net else dv
                    row["D_share"] = row["d_share"] if (Dv is dv or Dv is None) else jl(self.fops.share(Dv))
                if net_on and c is not None:
                    row["c_mean"] = jl(self.fops.mean(c))
            if net_on and self._zm is not None:          # C2: the means the projection removed / left
                row["c_mean_raw"], row["c_mean_after"] = jl(self._zm[0]), jl(self._zm[1])
            if net_on:                                   # job 3 (record only): every net call, uniform across arms
                row["net_c_mean_raw"] = row["c_mean_raw"] if self._zm is not None else row["c_mean"]
                row["net_d_mean"] = row["d_mean"]
            self._zm = None
            if self.saver is not None and self.saver.active():
                self.saver.solve_pass(ev.get("u"), ev.get("D") if has_net else ev.get("d"))
            self.net_s = 0.0
            s["_prev_net"] = net_on
            s["npass"] += 1
            s["n_net"] += int(net_on)
            s["n_gate_open"] += gate
            s["net_fwd_s"] += row["net_fwd_s"]
            s["_rows"].append(row)
            self.passes.append(row)
            self._last_row = row
            return
        if e == "end":
            if self.saver is not None and self.saver.active():
                self.saver.solve_end(ev.get("ok"), ev.get("reason"), ev.get("u"))
            self._close(bool(ev.get("ok")), str(ev.get("reason")))

    def finish(self):
        if self.cur is not None:
            self._close(None, "no end event (run ended)")


def install(sch, rec, block=None, clock=time.perf_counter, guard_finite=None, max_steps=None, on_step=None,
            limit_steps=None):
    """the driver's instrumentation of ONE live scheme (record only; default off everywhere else):
    sch.pass_hook = rec; net arm: _nn2_corr timed (block(c) before the clock stops); sch.step wrapped: step index, step
    wall, finite guard (guard_finite(u) -> bool; False -> FiniteGuard), smoke stop after max_steps steps, production stop
    after limit_steps steps (StepLimit); the saver (rec.saver) and the per-field means of the accepted state (rec.fops)
    AFTER the step's wall (record_s)."""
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
        rec._step_fail_by_depth = {}
        if rec.saver is not None:
            rec.saver.begin(i, S)
        r0, x0 = rec.rec_s_total, rec.rec_extra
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
                                                                                            str(ex)[:300]),
                                  record_s=(rec.rec_s_total - r0) + (rec.rec_extra - x0)))
            if rec.saver is not None:
                rec.saver.cur = None
            raise
        rec.finish()
        wall = clock() - t1
        ok = True if guard_finite is None else bool(guard_finite(S2["u"]))
        t2 = clock()                                     # record only, after the step's wall
        fm = jl(rec.fops.mean(S2["u"])) if rec.fops is not None else None
        sv = [rec.solves[j] for j in range(n0, len(rec.solves))]
        # the accepted solve of the step: the last ok solve of a kept full step; every ok piece of a fallback step
        if r.get("substep_fallback"):
            for s in sv:
                s["accepted_by_step"] = int(s["kind"] == "piece" and bool(s["ok"]))
        else:
            okf = [s for s in sv if s["kind"] == "full" and s["ok"]]
            for s in sv:
                s["accepted_by_step"] = int(bool(okf) and s is okf[-1])
        saved = None
        if rec.saver is not None and rec.saver.active():
            saved = rec.saver.end(S2, {s["solve"]: s for s in sv})
        rec.rec_extra += clock() - t2
        rec.steps.append(dict(step=i, t_from=t_from, t=float(S2["t"]), dt=float(dt), wall_step_s=wall,
                              net_fwd_s=rec.net_s_total - net0, n_net_fwd=rec.n_net_fwd - nfwd0,
                              solves=list(range(n0, len(rec.solves))), failed=None, finite=ok,
                              kind=r.get("kind"), fell_back=bool(r.get("substep_fallback")), npass=r.get("npass"),
                              stop=r.get("stop"), field_mean=fm, saved=saved,
                              record_s=(rec.rec_s_total - r0) + (rec.rec_extra - x0)))
        if not ok:
            raise FiniteGuard("non-finite accepted state after step %d (t %.9g); last clean step %d" % (
                i, float(S2["t"]), i - 1))
        if on_step is not None:
            on_step(i, S2)
        if max_steps is not None and len(rec.steps) >= int(max_steps):
            raise SmokeStop("smoke: %d steps done" % len(rec.steps))
        if limit_steps is not None and len(rec.steps) >= int(limit_steps):
            raise StepLimit("step limit: %d steps done" % len(rec.steps))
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
                        wall_step_s=st["wall_step_s"], net_fwd_s=st["net_fwd_s"], failed=st.get("failed"),
                        field_mean=st.get("field_mean"),
                        stop_kinds_full=json.dumps(_hist(s.get("stop_kind") for s in full if s.get("ok"))),
                        stop_kinds_pieces=json.dumps(_hist(s.get("stop_kind") for s in pcs if s.get("ok"))),
                        saved=(json.dumps(st["saved"]) if st.get("saved") else None), record_s=st.get("record_s")))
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
               nsubfb=row.get("nsubfb"), cost=cost, anomalies=list(rec.anomalies), n_hook_events=rec.n_events,
               # diagnostic job 11 Nov: stop kinds booked by the RECORDER from each solve's last pass (test / act), never
               # from the scheme's counters (rhem3 books every v3 piece stop as n_floor)
               stop_kinds_full=_hist(s.get("stop_kind") for s in sv_full if s["ok"]),
               stop_kinds_pieces=_hist(s.get("stop_kind") for s in sv_pc if s["ok"]),
               piece_stop_counter_scheme=dict(getattr(rec.sch, "piece_stop_cnt", {}) or {}),
               theta_fired_pieces=sum(int(s.get("theta_fired_any") or 0) for s in sv_pc),
               inner_solves=dict(n_logged=sum(int(p["n_solves_log"] or 0) for p in rec.passes),
                                 its=sum(int(p["solve_its"] or 0) for p in rec.passes),
                                 rel_true_max=stats(p["solve_rel_true_max"] for p in rec.passes)),
               record_only=dict(rule="the recorder's own wall (hook + field means + saved states + C2 mean record); "
                                     "never in the ledger, never in the priced cost",
                                hook_s=rec.rec_s_total, extra_s=rec.rec_extra,
                                total_s=rec.rec_s_total + rec.rec_extra,
                                steps_s=sum(float(s.get("record_s") or 0.0) for s in rec.steps)),
               saved_states=(dict(dir=rec.saver.out, files=rec.saver.n_files, bytes=rec.saver.bytes,
                                  steps=sorted(rec.saver.steps)) if rec.saver is not None else None))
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
        ss.sort(key=lambda s: (0 if s["arm"] in ("plain", "A") else 1, str(s["arm"])))
        md += ["### %s, N %d (dt = %s h_RK3)" % (case, N, ss[0].get("dt_over_h")), "",
               "| quantity | " + " | ".join(("net %s" % ("OFF (plain)" if s["arm"] == "plain" else "ON")) if s["arm"] in
                                            ("plain", "net") else "arm %s" % s["arm"] for s in ss) + " |",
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


# ------------------------------------------------------------------------------------------------ the diagnostic arms
# 11 Nov (Sanaa, team spec SPEC.txt): each arm changes ONE thing against A; the same quantities are recorded in every arm.
# opts = the arm's rhem3 options on top of {'preset': 'g10p'} (+ v3_net_stop_reads 'D' on net arms).  Under the preset
# its switches WIN over plain options, so floors / inexact / jf go through preset_override (solver READY, rhem3.py:751).
# expect = the live values each arm must show (checked on the live scheme: o[...] / floor_knobs[...]).
KH, TGV = "KHr_64", "TGVL_64"
G10P_FLOOR = 3.0e-10
DIAG_ARMS = {
    "A": dict(net=False, cases=(KH, TGV), opts={}, save="always",
              expect={"o.newton_tol": G10P_FLOOR, "fk.piece_floor": G10P_FLOOR, "o.inexact": "on", "o.jf": "fd"},
              words="g10p plain Picard, net off, fully instrumented (= today's plain arm)"),
    "B1": dict(net=False, cases=(KH, TGV), opts={"preset_override": {"newton_tol": 1.0e-9, "piece_floor": 1.0e-9}},
               expect={"o.newton_tol": 1.0e-9, "fk.piece_floor": 1.0e-9}, words="floor 1e-9 (full steps and pieces), net off"),
    "B2": dict(net=False, cases=(KH,), opts={"preset_override": {"newton_tol": 1.5e-9, "piece_floor": 1.5e-9}},
               expect={"o.newton_tol": 1.5e-9, "fk.piece_floor": 1.5e-9}, words="floor 1.5e-9 (full steps and pieces), net off"),
    "B3": dict(net=False, cases=(KH,), opts={"preset_override": {"inexact": "off", "jf": "exact"}, "solve_tol": 1.0e-12},
               expect={"o.inexact": "off", "o.jf": "exact", "o.solve_tol": 1.0e-12}, limit_steps=16,
               words="tight inner solves (inexact off, every solve to 1e-12) + exact J.f, net off, first 16 steps"),
    "C1": dict(net=True, cases=(KH, TGV), opts={}, save="flag", expect={"o.newton_tol": G10P_FLOOR},
               words="net on (n2v2_out), stop reads D"),
    "C2": dict(net=True, cases=(KH, TGV), opts={}, zero_mean=True, expect={"o.newton_tol": G10P_FLOOR},
               words="net on + zero-mean projection of the correction (each field's cell mean removed from c_k)"),
    "C3": dict(net=True, cases=(KH, TGV), opts={"preset_override": {"newton_tol": 1.0e-9, "piece_floor": 1.0e-9}},
               expect={"o.newton_tol": 1.0e-9, "fk.piece_floor": 1.0e-9}, words="net on + floor 1e-9"),
    "P": dict(net=False, cases=(KH,), opts={}, scheme="rhem4", law_scale=1.0, piece_F="1", piece_theta=1.0,
              expect={"p4.v3_piece_F": "1", "p4.v3_piece_theta": 1.0},
              words="relative piece test, F = 1, theta = 1, e_piece = fitted law C(t) h^5 (lagged when a previous "
                    "accepted piece exists), net off, rhem4"),
    "P2": dict(net=False, cases=(KH,), opts={}, scheme="rhem4", law_scale=0.5, piece_F="1", piece_theta=1.0,
               expect={"p4.v3_piece_F": "1", "p4.v3_piece_theta": 1.0},
               words="as P with the law's estimate halved (scale 0.5), net off, rhem4"),
}
# ---- diagnostic job 2 (11 Nov evening, SPEC diagjob2): S1 S2 G1 G2 G3 (+ A / B1 at other step counts, JOB2_TASKS) ----
# The solver role adds the S1 / G1 / G3 switches to rhem4.RHEM4 (rhem3 untouched).  Their option keys / values and the
# pass_hook event keys come from scratchpad/diagjob2/solver/READY.txt; until then they are PLACEHOLDER_* names, and
# test_nof_diag fails while any PLACEHOLDER remains (placeholders_left()).
PLACEHOLDER = "PLACEHOLDER_"
# solver READY 245a5a29 (rhem4.RHEM4 job-2 options, record dict sch.d2; all default off = rhem3 bit for bit)
SW = dict(
    s1_opt="s1_tight", s1_val="on",          # S1: tight inner solves (1e-12) + exact J.f when |D_k| <= 10 floor nu
    g1_opt="g1_gate_max", g1_val=1.0,        # G1: no net call when the gate rate q_gate > 1
    g3_opt="g3_cap", g3_val="on",            # G3: ||c|| > ||d|| -> c scaled to ||d|| (after C2's projection)
    s1_log="s1_log",               # S1 has no pass-event key: sch.s1_log rows (one per G call, 'tight') since the previous
    #                                event belong to this pass (pass k's G call runs between events k-1 and k)
    g1_ev="g1_gate_hi",            # pass event key: G1 skipped the net on this pass (bool)
    g3_ev="g3_scale")              # pass event key: G3's scale factor on c (float, None when the net did not act)
G2_GATE = 0.4
B3_OPTS = {"preset_override": {"inexact": "off", "jf": "exact"}, "solve_tol": 1.0e-12}
DIAG_ARMS.update({
    "S1": dict(net=False, cases=(KH, TGV), opts={SW["s1_opt"]: SW["s1_val"]}, scheme="rhem4",
               expect={"d2." + SW["s1_opt"]: SW["s1_val"]},
               words="tight inner solves (+ exact J.f) ONLY when the update is within 10x of the floor, net off, rhem4"),
    "S2": dict(net=False, cases=(KH,), opts=B3_OPTS,
               expect={"o.inexact": "off", "o.jf": "exact", "o.solve_tol": 1.0e-12},
               words="tight inner solves (inexact off, every solve to 1e-12) + exact J.f everywhere (= B3's settings), "
                     "net off, FULL window"),
    "G1": dict(net=True, cases=(KH, TGV), opts={SW["g1_opt"]: SW["g1_val"]}, zero_mean=True, scheme="rhem4",
               expect={"o.newton_tol": G10P_FLOOR, "d2." + SW["g1_opt"]: SW["g1_val"]},
               words="C2 (net on + zero-mean projection) + no net call when the gate rate is above 1, rhem4"),
    "G2": dict(net=True, cases=(KH, TGV), opts={"pass_gate": G2_GATE}, zero_mean=True,
               expect={"o.newton_tol": G10P_FLOOR, "o.pass_gate": G2_GATE},
               words="C2 (net on + zero-mean projection) + gate lower limit 0.4 (instead of 0.2)"),
    "G3": dict(net=True, cases=(KH, TGV), opts={SW["g3_opt"]: SW["g3_val"]}, zero_mean=True, scheme="rhem4",
               expect={"o.newton_tol": G10P_FLOOR, "d2." + SW["g3_opt"]: SW["g3_val"]},
               words="C2 (net on + zero-mean projection) + correction limited to the plain update: ||c|| > ||d|| "
                     "(solver norm) -> c scaled to ||d||, rhem4"),
})
# baseline arm of each job-2 arm (Sanaa 11 Nov): G1 G2 G3 = C2 + one change -> compared with C2; S1 S2 (and A / B1 at
# the new N) -> A.  Set HERE (DIAG_ARMS[arm]["baseline"]); read by baseline_of(), recorded in row/summary arm_diag and
# in nof.py compare's baseline table.
for _a in ("G1", "G2", "G3"):
    DIAG_ARMS[_a]["baseline"] = "C2"
for _a in ("S1", "S2"):
    DIAG_ARMS[_a]["baseline"] = "A"


# ---- diagnostic job 3 (Sanaa 12 Nov, step 2): where the piece floor reads on a net pass (rhem4 piece_floor_reads) ----
# Each = C2 (net on + zero-mean projection, stop reads D) on rhem4 + ONE option; baseline C2 (= the Lock 2 run).
# F0 is the control: the option at its default "D" (must reproduce Lock 2 / run_4 bit for bit).
F3_OPT = "piece_floor_reads"
DIAG_ARMS.update({
    "FA": dict(net=True, cases=(KH, TGV), opts={F3_OPT: "d"}, zero_mean=True, scheme="rhem4", baseline="C2",
               expect={"o.newton_tol": G10P_FLOOR, "f3." + F3_OPT: "d"},
               words="C2 + the piece floor test on a net pass reads the plain update d only (|d_k| <= floor nu), rhem4"),
    "FB": dict(net=True, cases=(KH, TGV), opts={F3_OPT: "d_within:1.5"}, zero_mean=True, scheme="rhem4",
               baseline="C2", expect={"o.newton_tol": G10P_FLOOR, "f3." + F3_OPT: "d_within:1.5"},
               words="C2 + the piece floor test on a net pass reads D only when |d_k| <= 1.5 floor nu, rhem4"),
    "F0": dict(net=True, cases=(KH, TGV), opts={F3_OPT: "D"}, zero_mean=True, scheme="rhem4", baseline="C2",
               expect={"o.newton_tol": G10P_FLOOR, "f3." + F3_OPT: "D"},
               words="control: C2 on rhem4 with piece_floor_reads 'D' (today's rule) = the Lock 2 run bit for bit"),
})
JOB3_ARMS = ("FA", "FB", "F0")


def baseline_of(arm):
    """the arm each arm is compared with: DIAG_ARMS[arm]['baseline'] (G arms: C2), A for every other diag arm"""
    return DIAG_ARMS.get(arm, {}).get("baseline", "A")


# longest first (the launcher's queue order): full window net arms, then full plain arms, then P, then the 16-step B3
ARM_ORDER = ("C1", "C2", "C3", "A", "B1", "B2", "P", "P2", "B3")
# job 2: A and B1 at other step counts (KH N 65 / 100, TGV N 50 / 80; N 80 / 65 exist in run_2), the new arms at the
# default N.  (case, N, arm), longest first: net arms (G), then the S arms, then A / B1 by N descending.
JOB2_NS = {KH: (100, 65), TGV: (80, 50)}
JOB2_DEFAULT_N = {KH: 80, TGV: 65}
JOB2_ARMS = ("G1", "G2", "G3", "S2", "S1")
JOB2_TASKS = tuple([(c, JOB2_DEFAULT_N[c], arm) for arm in JOB2_ARMS for c in DIAG_ARMS[arm]["cases"]] +
                   sorted([(c, n, arm) for arm in ("A", "B1") for c in (KH, TGV) for n in JOB2_NS[c]],
                          key=lambda x: (-x[1], x[2], x[0])))


def placeholders_left():
    """every PLACEHOLDER_* still in the job-2 switch keys / the arm table (must be empty before the job is built)"""
    out = sorted(k for k, v in SW.items() if PLACEHOLDER in str(v))
    out += sorted("%s: %r" % (a, DIAG_ARMS[a]) for a in DIAG_ARMS if PLACEHOLDER in repr(DIAG_ARMS[a]))
    return out


def declared_overrides(arm, net):
    """the arm's OWN declared changes = the ONE skip set of every check that compares live options with a preset / the
    plain path (FIX_2 standing rule): every key of diag_arm_opts except 'preset', every preset_override key, and on net
    arms the two net switches"""
    sk = {"substep_net", "v3_net_stop_reads"} if net else set()
    if arm in DIAG_ARMS:
        ao = diag_arm_opts(arm)
        sk |= set(ao) - {"preset"}
        sk |= set(ao.get("preset_override") or {})
    return sk


def diag_arm_opts(arm, preset="g10p", stop_reads="D"):
    """the arm's rhem3 options as nof hands them to hfa (H._CUR['arm_opts']); A = {'preset': 'g10p'} = today's plain arm"""
    a = DIAG_ARMS[arm]
    o = {"preset": preset}
    if a["net"]:
        o["v3_net_stop_reads"] = stop_reads
    for k, v in a["opts"].items():
        o[k] = dict(v) if isinstance(v, dict) else v
    return o


def arm_expect_check(arm, sch):
    """{key: (live, want, ok)} for the arm's expected live values (o.<option>, fk.<floor knob>, p4.<rhem4 option>,
    d2.<rhem4 job-2 switch>)"""
    out = {}
    for k, want in DIAG_ARMS[arm].get("expect", {}).items():
        src, name = k.split(".", 1)
        d = {"o": getattr(sch, "o", {}), "fk": getattr(sch, "floor_knobs", {}), "p4": getattr(sch, "p4", {}),
             "d2": getattr(sch, "d2", {}), "f3": getattr(sch, "f3", {})}[src] or {}
        live = d.get(name)
        ok = (live == want) if not isinstance(want, float) else (fin(live) and float(live) == want)
        out[k] = dict(live=live, want=want, ok=bool(ok))
    return out


# ---- diagnostic job 3 (Sanaa 12 Nov, step 2): the per-piece record (record only, from the pass rows) ----------------
PIECE_COLS = ("arm", "case", "N", "step", "solve", "depth", "h", "h_over_dt", "t0", "nu", "floor", "floor_thr", "ok",
              "reason", "accepted_by_step", "npass", "n_net_calls", "stop_kind", "stop_pass", "today_stop_pass",
              "today_stop_net", "today_stop_D", "passes_added", "n_net_D_floor", "piece_floor_reads")


def piece_table(rec, piece_floor_reads=None):
    """one row per fallback PIECE (solves.csv kind 'piece'): n_net_calls = its passes with a net call (net_on);
    stop_pass = the pass COUNT at which it stopped (k + 1 of the stopping pass; None when the piece failed);
    today_stop_pass = the pass count at which TODAY's floor rule |D_k| <= piece_floor nu (D = d on plain passes) would
    have stopped it -- the first pass of this piece with D <= floor_thr (the run is identical up to that pass, so the
    counterfactual is exact there); today_stop_net = 1 when that pass had a net call; passes_added = stop_pass -
    today_stop_pass (both present); n_net_D_floor = net passes with |D_k| <= floor nu.  Record only."""
    by = {}
    for p in rec.passes:
        if p.get("kind") == "piece":
            by.setdefault(p["solve"], []).append(p)
    out = []
    for s in rec.solves:
        if s.get("kind") != "piece":
            continue
        rows = sorted(by.get(s["solve"], []), key=lambda r: r["k"])
        thr = rows[0]["floor_thr"] if rows else None
        stop_pass = (rows[-1]["k"] + 1) if (s.get("ok") and rows and rows[-1].get("stop")) else None
        today = next((r for r in rows if thr is not None and fin(r["D"]) and float(r["D"]) <= float(thr)), None)
        tp = today["k"] + 1 if today is not None else None
        out.append(dict(s, floor_thr=thr, n_net_calls=sum(int(r["net_on"]) for r in rows), stop_pass=stop_pass,
                        today_stop_pass=tp, today_stop_net=(int(today["net_on"]) if today is not None else None),
                        today_stop_D=(today["D"] if today is not None else None),
                        passes_added=(stop_pass - tp if (stop_pass is not None and tp is not None) else None),
                        n_net_D_floor=sum(1 for r in rows if r["net_on"] and thr is not None and fin(r["D"]) and
                                          float(r["D"]) <= float(thr)),
                        piece_floor_reads=piece_floor_reads))
    return out


def build_scheme_class(orig, cls, R3, *a, **kw):
    """build the scheme through the driver's normal wiring `orig` (hfa / nnj: options, logs, fields), but of class `cls`
    (arm P / P2: rhem4.RHEM4) -- nnj.scheme constructs rhem3.RHEM3 by name, so for the duration of THIS call only the
    module attribute rhem3.RHEM3 is a factory whose __new__ builds cls (rhem3.RHEM3 restored around cls's own __init__,
    which calls R3.RHEM3.__init__, and in a finally).  cls is R3.RHEM3 -> orig unchanged."""
    real = R3.RHEM3
    if cls is real:
        return orig(*a, **kw)

    class _Factory(object):
        def __new__(_c, *aa, **kk):
            R3.RHEM3 = real
            try:
                return cls(*aa, **kk)
            finally:
                R3.RHEM3 = _Factory
    R3.RHEM3 = _Factory
    try:
        sch = orig(*a, **kw)
    finally:
        R3.RHEM3 = real
    if type(sch) is not cls:
        raise RuntimeError("build_scheme_class: built %s, wanted %s" % (type(sch).__name__, cls.__name__))
    return sch


def load_piece_law(path, case, sha_pin=None, scale=1.0, div_nu=False):
    """the frozen law of `case` from nof_piece_law.json (sha256 checked against sha_pin when given) -> (PieceLaw, record)"""
    import hashlib
    raw = open(path, "rb").read()
    sha = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    if sha_pin is not None and sha != sha_pin:
        raise ValueError("piece law %s sha256 %s != the pin %s" % (path, sha, sha_pin))
    js = json.loads(raw.decode("utf-8"))
    f = js["flows"][case]
    law = PieceLaw(f["coef"], f["T0"], f["h_rk3"], f["c_min"], f["c_max"], scale=scale, div_nu=div_nu,
                   label="%s scale %g" % (case, scale))
    return law, dict(path=path, sha256=sha, case=case, scale=scale, div_nu=div_nu, fit=f, rule=js.get("rule"))


LAW_COLS = ("t0", "h", "depth", "nu", "c", "C", "clamped", "e_law", "e", "src", "prev_h", "prev_e_piece", "scale")


def diag_finite(rec):
    """every recorded diag value is finite or None (json lists element-wise); rec_s finite on every pass"""
    for p in rec.passes:
        if not fin(p.get("rec_s")):
            return False
        for k in DIAG_PASS_COLS:
            v = p.get(k)
            if isinstance(v, float) and not math.isfinite(v):
                return False
            if isinstance(v, str) and v.startswith("["):
                if any(isinstance(x, float) and not math.isfinite(x) for x in json.loads(v)):
                    return False
    return True


def _walk_nonfinite(x, path, out, limit):
    """append the path of every non-finite number under x (dict / list / tuple / float / numpy scalar; a str that is a
    json list or object is parsed and walked; other text skipped; None = not recorded, not counted)"""
    if isinstance(x, bool) or x is None:
        return 0
    if isinstance(x, dict):
        return sum(_walk_nonfinite(v, "%s.%s" % (path, k), out, limit) for k, v in x.items())
    if isinstance(x, (list, tuple)):
        return sum(_walk_nonfinite(v, "%s[%d]" % (path, i), out, limit) for i, v in enumerate(x))
    if isinstance(x, str):
        t = x.lstrip()
        if t[:1] in ("[", "{"):
            try:
                return _walk_nonfinite(json.loads(t), path, out, limit)
            except ValueError:
                return 0
        return 0
    if isinstance(x, int):
        return 0
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0
    if math.isfinite(v):
        return 0
    if len(out) < limit:
        out.append("%s = %r" % (path, v))
    return 1


def nonfinite_outputs(objs, limit=20):
    """(number of non-finite numeric values, the first `limit` paths) over every numeric output of a run: objs =
    {name: object} (row.json, passes / solves / steps / errors rows, the summary).  The meaning of finite_guard_ok
    (diagnostic job 2): no non-finite value anywhere, whether or not the run reached T."""
    out = []
    n = sum(_walk_nonfinite(v, k, out, limit) for k, v in objs.items())
    return n, out

