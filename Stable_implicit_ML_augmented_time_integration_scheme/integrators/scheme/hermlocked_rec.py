"""integrators/scheme/hermlocked_rec.py -- hermLOCKED 3-D: the record-only additions of campaigns spec v2 3.2 (ruling R2).
New file; rhem3.py and hermlocked.py's arithmetic are untouched.  install(sch) puts instance-level wrappers on ONE
hermLOCKED (or today's g10p) scheme.  Every wrapper calls the original with the same arguments and returns its result;
the only things it adds are reads (ledger / counter copies, the problem's solve log) and, for one-step passes, the
problem's own UNCHARGED norm of the update (sch.prob_raw.norm, as nof_core.PassRecorder does for |c_k|).  No state,
counter, ledger entry, warm-start store or solve-log entry of the scheme is written.  The toy test
(integrators/tests/test_hermlocked_g1.py) checks records on == records off bit for bit, with and without rejections.

What is recorded (3-D list of spec 3.2):
  (a) the exit values on EVERY exit test of a full step (k >= 2, rhem3's tests found no decision, a rate exists):
      T, j, k + j and whether the rule acted.  They are recomputed with the pure functions the rule itself uses
      (rhem3.RHEM3._v3_decide, hermlocked.exit_decide), so they are the rule's own numbers.  On a scheme without the exit
      rule (control arm) the same values are recorded as "would-be" tests (exit_rule_on 0, acted 0).
  (b) the two estimates of every accepted full step: the bound (used; rhem3 rec 'e_bound') and the exact one
      (hermlocked exact_est_record; None when that flag is off).
  (c) GMRES per pass (full steps, pieces, start sub-steps): iterations of the real and of the complex solves, the
      tolerance the solves were given, warm guesses tried / used, solves at the iteration cap -- read from the solve
      records the problem appends (prob_raw.solves; rhs/jaxfluids_heat.py, rhs/pair_solve.py) during THAT pass's G call.
  (d) start-pass rows: every pass of every start-ramp sub-step (|d_k|, q_k, L re-formed, GMRES), and per sub-step its
      size, depth, passes, outcome, tolerance, ledger.
Also, per step / attempt / piece: the ledger delta (for the cost columns and the ledger-sum check of Section 10), the
pass counts, e_ref before and after, the predictor branch and whether its guard fired.

Pass attribution: one G call = one pass's update d_k (rhem3 _passes_v3 / _piece_v3 / the start loop compute d_k = -G(u_k));
the setup() calls between two G calls = "L re-formed before this pass"."""
import math
import re

from integrators.scheme import rhem3 as R3
from integrators.scheme import hermlocked as HL

SOLVE_MAXIT_DEFAULT = 80          # = rhs/jaxfluids_heat.py SOLVE_MAXIT (the test reads it from that file)
V3_DECIDE = R3.RHEM3._v3_decide   # rhem3's own (bound at import, before any nzm rebinding of rhem3.RHEM3)
TEST_REJECT = {"rate_gt1": "rate", "pass_budget": "exit_rule", "rate_nonfinite": "nonfinite", "diverged": "nonfinite",
               "pass_cap": "pass_cap"}


def _snap(led):
    return dict(led.counts)


def _delta(led, before):
    after = led.counts
    out = {}
    for k, v in after.items():
        d = v - before.get(k, 0)
        if d:
            out[k] = d
    return out


def gmres_stats(recs, maxit=SOLVE_MAXIT_DEFAULT):
    """pure: the solve records of one pass -> per-pass GMRES statistics.  'r' / 'c' records: one solve each
    ('vcycles' = its GMRES iterations); 'pair' records (einv_pair): the real and the complex system solved in lockstep,
    'vcycles_each' = [real, complex].  tol: the records' 'tol' (inexact / tolerance-routed solves); a record without it
    used the adapter's default SOLVE_TOL.  At the cap: iterations >= maxit."""
    s = dict(n_solve_r=0, n_solve_c=0, gmres_its_r=0, gmres_its_c=0, tol_min=None, tol_max=None, n_tol_default=0,
             warm_tried=0, warm_used=0, at_cap=0)
    for r in recs or []:
        g = r.get("g")
        if g == "pair":
            e = list(r.get("vcycles_each") or [0, 0])
            s["n_solve_r"] += 1
            s["n_solve_c"] += 1
            s["gmres_its_r"] += int(e[0])
            s["gmres_its_c"] += int(e[1])
            s["at_cap"] += sum(1 for x in e if int(x) >= maxit)
            nsys = 2
        else:
            v = int(r.get("vcycles") or 0)
            key = "c" if g == "c" else "r"
            s["n_solve_" + key] += 1
            s["gmres_its_" + key] += v
            s["at_cap"] += int(v >= maxit and not r.get("fixed"))
            nsys = 1
        if r.get("tol") is not None:
            t = float(r["tol"])
            s["tol_min"] = t if s["tol_min"] is None else min(s["tol_min"], t)
            s["tol_max"] = t if s["tol_max"] is None else max(s["tol_max"], t)
        else:
            s["n_tol_default"] += 1
        if r.get("warm"):
            wu = r.get("warm_used")
            s["warm_tried"] += nsys
            s["warm_used"] += (sum(1 for x in wu if x) if isinstance(wu, (list, tuple)) else int(bool(wu)))
    return s


def solve_maxit_from_source(path):
    """the SOLVE_MAXIT constant of rhs/jaxfluids_heat.py read from its text (no jax import)"""
    m = re.search(r"^SOLVE_MAXIT\s*=\s*(\d+)", open(path, encoding="utf-8").read(), re.M)
    return int(m.group(1)) if m else None


class Recorder(object):
    """the records of one scheme instance (sch.hl_rec)"""

    def __init__(self, sch, maxit=SOLVE_MAXIT_DEFAULT):
        self.sch, self.maxit = sch, int(maxit)
        self.steps, self.attempts, self.onestep, self.exit_tests = [], [], [], []
        self.start = None                 # the start ramp: dict(ledger, ok, reason)
        self.cur_step = None
        self.cur_att = None
        self._full = False
        self._one = []                    # stack of open one-step solve frames
        self._n_sub = 0                   # start sub-step counter
        self._n_piece = 0                 # piece counter (run-wide id)

    # ---------------------------------------------------------------------------------------------- helpers
    def _solve_list(self):
        sl = getattr(self.sch.prob_raw, "solves", None)
        return sl if isinstance(sl, list) else None

    def _wrap_setup_G(self, setup, G, frame, one_step):
        """setup / G of one solve, recorded: per G call the GMRES statistics of its solves and whether setup() ran since
        the previous G call; one-step solves also |d_k| = the uncharged problem norm of -G(u)"""
        rec = self
        frame["_Lflag"] = True             # pass 0: L formed for this solve before its first update (u_P / u0)

        def setup_w(*a, **k):
            frame["_Lflag"] = True
            frame["n_setup"] = frame.get("n_setup", 0) + 1
            return setup(*a, **k)

        def G_w(*a, **k):
            sl = rec._solve_list()
            i0 = len(sl) if sl is not None else 0
            g = G(*a, **k)
            sl2 = rec._solve_list()
            new = sl2[i0:] if (sl2 is not None and sl2 is sl and i0 <= len(sl2)) else (list(sl2) if sl2 else [])
            row = dict(gmres_stats(new, rec.maxit), L_reformed=bool(frame["_Lflag"]))
            frame["_Lflag"] = False
            if one_step:
                row["d_norm"] = float(rec.sch.prob_raw.norm(-1.0 * g))
            frame["gcalls"].append(row)
            return g
        return setup_w, G_w

    # ---------------------------------------------------------------------------------------------- wrappers
    def install(self):
        sch = self.sch
        rec_ = self

        sr0 = sch.start_ramp1d

        def start_ramp1d(*a, **k):
            L0 = _snap(sch.led)
            st = dict(ok=False, reason=None)
            try:
                out = sr0(*a, **k)
                st["ok"] = True
                return out
            except BaseException as ex:
                st["reason"] = "%s: %s" % (type(ex).__name__, str(ex)[:160])
                raise
            finally:
                st["ledger"] = _delta(sch.led, L0)
                rec_.start = st
        sch.start_ramp1d = start_ramp1d

        s1d0 = sch._step_1d

        def _step_1d(S, dt, *a, **k):
            fr = dict(step=len(rec_.steps), t_from=float(S["t"]), dt=float(dt),
                      eref_before=sch._v3_eref.get(float(dt)), atts=[], pieces=[], outcome=None, reason=None,
                      est_bound=None, est_exact=None)
            L0, c0 = _snap(sch.led), dict(sch.cnt.d)
            rec_.cur_step = fr
            try:
                S2, r = s1d0(S, dt, *a, **k)
                fr["t"] = float(S2["t"])
                if r.get("substep_fallback"):
                    fr.update(outcome="fallback", reason=r.get("fallback_reason"))
                else:
                    fr.update(outcome="full", est_bound=r.get("e_bound"), est_exact=r.get("e_exact_rec"),
                              predictor=r.get("predictor"))
                return S2, r
            except BaseException as ex:
                fr.update(outcome="failed", reason="%s: %s" % (type(ex).__name__, str(ex)[:160]), t=None)
                raise
            finally:
                fr["ledger"] = _delta(sch.led, L0)
                c1 = sch.cnt.d
                fr["guard_fired"] = bool((c1.get("n_predguard", 0) - c0.get("n_predguard", 0)) +
                                         (c1.get("n_predfb", 0) - c0.get("n_predfb", 0)))
                if fr.get("predictor") is None:
                    fr["predictor"] = (getattr(sch, "_last_st", None) or {}).get("pred_decision")
                fr["eref_after"] = sch._v3_eref.get(float(dt))
                rec_.cur_step = None
                rec_.steps.append(fr)
        sch._step_1d = _step_1d

        sb0 = sch._step_body

        def _step_body(S, h, tight):
            att = dict(step=(rec_.cur_step["step"] if rec_.cur_step is not None else None), h=float(h),
                       t1=float(S["t"]) + float(h), ok=False, reason=None, passes=[], gcalls=[], exits={},
                       L_pred=None, L_passes=None)
            L0 = _snap(sch.led)
            att["_L0"] = L0
            rec_.cur_att = att
            try:
                out = sb0(S, h, tight)
                att["ok"] = True
                return out
            except BaseException as ex:
                att["reason"] = "%s: %s" % (type(ex).__name__, str(ex)[:160])
                raise
            finally:
                att["ledger"] = _delta(sch.led, L0)
                att.pop("_L0", None)
                att.pop("_Lp", None)
                rec_.cur_att = None
                rec_.attempts.append(att)
                if rec_.cur_step is not None:
                    rec_.cur_step["atts"].append(att)
        sch._step_body = _step_body

        pv0 = sch._passes_v3

        def _passes_v3(u0, st, Sd, setup, G, *a, **k):
            att = rec_.cur_att
            if att is None:                                  # not inside a recorded attempt: pass through
                return pv0(u0, st, Sd, setup, G, *a, **k)
            att["L_pred"] = _delta(sch.led, att["_L0"])        # predictor (+ L at u_P): everything before the passes
            Lp = _snap(sch.led)
            setup_w, G_w = rec_._wrap_setup_G(setup, G, att, one_step=False)
            keep, rec_._full = rec_._full, True
            n0 = len(st.get("attempts") or [])
            try:
                return pv0(u0, st, Sd, setup_w, G_w, *a, **k)
            finally:
                rec_._full = keep
                att["L_passes"] = _delta(sch.led, Lp)
                al = st.get("attempts") or []
                a3 = al[n0] if len(al) > n0 else (al[-1] if al else {})
                att["passes"] = [dict((x, e.get(x)) for x in ("k", "d", "D", "D_over_nu", "raw_rate", "test", "net_on"))
                                 for e in a3.get("passes", [])]
                att["e_ref"], att["thr"], att["v3_reason"] = a3.get("e_ref"), a3.get("thr"), a3.get("reason")
        sch._passes_v3 = _passes_v3

        dv0 = sch._v3_decide
        theta = float(sch.theta)

        def _v3_decide(it, nd, nu, q, floor, e_ref=None):
            res = dv0(it, nd, nu, q, floor, e_ref)
            att = rec_.cur_att
            if rec_._full and att is not None:
                pre = V3_DECIDE(sch, it, nd, nu, q, floor, e_ref)              # pure: rhem3's own three tests
                inst = bool(getattr(sch, "r4_exit_installed", False))
                bud = int(sch.r4_exit_budget) if inst else HL.BUDGET            # control arm: would-be tests at B 19
                _new, info = HL.exit_decide(pre, it, nd, nu, q, floor, e_ref, theta, bud)
                if info is not None:
                    on = bool(inst and getattr(sch, "r4_exit_act", False))
                    j = info["passes_needed"]
                    x = dict(step=att["step"], k=int(it), T=float(info["target"]), j=j,
                             k_plus_j=(None if j is None else int(it) + int(j)), q=float(q), d=float(nd),
                             tau_nu=float(info["floor_nu"]), e_ref=e_ref, budget=bud, would_reject=bool(info["acted"]),
                             acted=bool(on and res == ("reject", "pass_budget")), exit_rule_on=on)
                    att["exits"][int(it)] = x
                    rec_.exit_tests.append(x)
            return res
        sch._v3_decide = _v3_decide

        ops0 = sch._onestep_ops

        def _onestep_ops(*a, **k):
            setup, G, uP = ops0(*a, **k)
            fr = rec_._one[-1] if rec_._one else None
            if fr is None:
                return setup, G, uP
            setup_w, G_w = rec_._wrap_setup_G(setup, G, fr, one_step=True)
            return setup_w, G_w, uP
        sch._onestep_ops = _onestep_ops

        os0 = sch._onestep_1d_solve

        def _onestep_1d_solve(u0, t0, h):
            piece = bool(sch._subnet_live)
            fr = dict(kind="piece" if piece else "start", step=(rec_.cur_step["step"] if rec_.cur_step else None),
                      t0=float(t0), h=float(h), depth=int(getattr(sch, "_pdepth", 0) or 0), gcalls=[], ok=False,
                      reason=None, outcome=None,
                      tol=float(sch.floor_knobs["piece_floor" if piece else "start_tol"]))
            if piece:
                fr["id"] = rec_._n_piece
                rec_._n_piece += 1
            else:
                fr["id"] = rec_._n_sub
                rec_._n_sub += 1
            L0, c0 = _snap(sch.led), sch.cnt.d.get("n_corr", 0)
            rec_._one.append(fr)
            try:
                u = os0(u0, t0, h)
                fr["ok"] = True
                return u
            except BaseException as ex:
                fr["reason"] = "%s: %s" % (type(ex).__name__, str(ex)[:160])
                raise
            finally:
                rec_._one.pop()
                fr["ledger"] = _delta(sch.led, L0)
                fr["n_corr"] = sch.cnt.d.get("n_corr", 0) - c0
                ng = len(fr["gcalls"])
                fr["passes"] = ng - 1 if (not fr["ok"] and ng and "did not converge in" in (fr["reason"] or "")) else ng
                rec_.onestep.append(fr)
                if piece and rec_.cur_step is not None:
                    rec_.cur_step["pieces"].append(fr)
        sch._onestep_1d_solve = _onestep_1d_solve

        o1d0 = sch._onestep_1d

        def _onestep_1d(u0, t0, h, depth=0):
            n = len(rec_.onestep)
            try:
                u = o1d0(u0, t0, h, depth=depth)
                fr = rec_.onestep[n] if len(rec_.onestep) > n else None
                if fr is not None and fr["outcome"] is None:
                    if len(rec_.onestep) > n + 1:        # halved below this level: this level's solve was rejected
                        fr["outcome"] = "rejected"
                        if fr["ok"]:
                            fr["reason"] = "end state inadmissible / non-finite"
                    else:
                        fr["outcome"] = "accepted"
                return u
            except BaseException:
                fr = rec_.onestep[n] if len(rec_.onestep) > n else None
                if fr is not None and fr["outcome"] is None:
                    fr["outcome"] = "rejected"
                    if fr["ok"]:
                        fr["reason"] = "end state inadmissible / non-finite"
                raise
        sch._onestep_1d = _onestep_1d
        return self


def install(sch, maxit=SOLVE_MAXIT_DEFAULT):
    """the record-only additions on one scheme (idempotent).  Install AFTER hermlocked.install (so the exit values are
    read around the exit rule's own wrapper) and before the run starts."""
    if getattr(sch, "hl_rec", None) is not None:
        return sch.hl_rec
    if not HL.is_rhem3(sch):                              # not isinstance: nzm rebinds rhem3.RHEM3 (see hermlocked)
        raise TypeError("hermlocked_rec: a rhem3.RHEM3 scheme (got %s)" % type(sch).__name__)
    rec = Recorder(sch, maxit)
    rec.install()
    sch.hl_rec = rec
    return rec


def decision_of(test):
    """a full-step pass's test field -> the decision word of passes.csv"""
    if test in ("floor", "theta", "phi_pre_floor", "phi_pre_theta"):   # phi_pre_*: HERMES's plain-d pre-test stops
        return "stop:" + test
    if test in TEST_REJECT:
        return "reject:" + TEST_REJECT[test]
    return "continue"


def fac_d(q, nd):
    return float(R3.fac_g7(q) * nd) if (q is not None and math.isfinite(float(q))) else None
