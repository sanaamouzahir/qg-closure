"""integrators/scheme/hermlocked.py -- hermLOCKED, 3-D: HERM (plain Picard, no net) locked per Sanaa's table of 18 Nov 2026
(experiments/spec/HERM_LOCKED_spec_20261118.md; the spec is binding).  New file: rhem3.py / rhem4.py / rhem5.py untouched.

WHAT IS LOCKED
  Today's 3-D HERM = rhem3.RHEM3 with preset g10p (rhem3.py:369-377 on g10, 346-358; rules g7), exactly as the cs16 sweep ran
  it (blobs of cs-20261116 / benign-v1-20261118), PLUS exactly the three changes of Sanaa's "What each cluster changes" row for
  3-D, each behind its own flag (FLAGS):
    'exit_rule'         the exit rule on FULL steps, from k = 2, B = 19, after rhem3's own tests (non-finite, threshold, rate
                        reject, theta) found no decision and before the 60-pass cap: the code of the 4-arm job,
                        experiments/S5_3d/nn2_inloop1/cs16/r4_rules.py at 631b422c (passes_needed, exit_decide, _log,
                        install_exit_rule), copied verbatim below (the test checks the copy against that file), with the
                        CLIPPED target of R1 (exit_target, 18 Nov; see below).  Pieces are not covered (table: "Exit rule
                        ... full step").
    'start_tol'         the start-ramp sub-step accept min(1, q_k) |d_k| <= tol nu: tol 1e-7 -> 3e-10 (rhem3's own option
                        start_tol; in 3-D the fallback pieces do not read it under stop_v3 -- they stop on the piece floor in
                        _piece_v3, rhem3.py:1725 -- so nothing needs splitting)
    'exact_est_record'  after every accepted full step, record e_exact = |h E(X)^-1 (3/10) alpha| (the 1-D estimate) next to
                        the bound e = (3/10) h |alpha| that the scheme uses.  NOT used (e_ref stays the bound) and NOT charged
                        (no ledger, counter, audit, warm-start or solve-log trace; the toy test checks bit-identity)
    'predictor_rational' (ruling 5, Sanaa 18 Nov evening; supersedes R6 / O3) the RATIONAL predictor on every full step:
                        rhem3's option pred = 'rational' (g10p sets 'quintic'), i.e. the production rational_pred path
                        that today serves only the first step after the start (rhem3.py:2216-2234), with today's guard
                        (rhem3.py:2265-2296: replace u_P if inadmissible or |u_P - u_n| > 3 |u_n - u_(n-1)| + 0.5 |u_n|;
                        replacement 2 u_n - u_(n-1) if admissible, else u_n; no quintic fallback is reachable because
                        free_pred is False).  Set on the instance (o['pred'] is read per step at rhem3.py:2232 only)
    'no_quintic'        (Sanaa 18 Nov evening, as 1-D ruling 5) u_Q is NOT formed and NOT charged: rhem3 forms it on every
                        full step (rhem3.py:2237-2240: 5 axpy + 1 scale in component 'pred', then the quintic kernel) even
                        when the predictor is rational, and under stop_v3 + the rational predictor nothing reads it (the
                        retry that would, rhem3.py:2570-2578, is unreachable: v3 returns at 2531-2539).  Instance wrappers
                        (install_no_quintic): armed at each full-step attempt, the first two charges of component 'pred'
                        must be exactly (axpy x5, scale x1) -- swallowed -- and the next quintic kernel call returns None
                        without computing.  Requires predictor_rational (a quintic predictor needs u_Q).
  FLAGS_TODAY (all False) = today's g10p bit for bit; FLAGS_LOCKED (all True) = hermLOCKED.

PIECE DEPTH (checked, no change): today a failed piece is halved with depth <= 4 (rhem3.py:1695-1705): depth 0 = dt/2, ...,
depth 4 = dt/32; a failure at depth 4 raises StepFail and march3 ends the run as failed (march3.py:73-76).  That IS the
table's "down to dt/32, past that the run stops as failed".

R1 (Sanaa 18 Nov, HERM_LOCKED_campaigns_spec_v2_20261118.md 3.1): the exit target is the CLIPPED one,
T = max(tau nu, theta e_ref / F(q_k)), F = fac_g7 (q~ = min(0.98, q)), the same formula as 1-D hermlocked.exit_target.
It was the 4-arm text theta e_ref (1 - q) / q (unclipped q) until eda35cef; that text is kept as exit_target_4arm.
Under the flag 'exit_rule' as before; passes_needed and exit_decide unchanged (verbatim).
"""
import math

from integrators.scheme import rhem3 as R3

NAME = "hermLOCKED"
SPEC = "HERM_LOCKED_spec_20261118.md (Sanaa, 18 Nov 2026)"
PRESET = "g10p"
TAU = 3.0e-10                    # = g10p newton_tol / piece_floor (unchanged)
THETA = 0.1                      # = RHEM3 theta (unchanged)
BUDGET = 19                      # B of the exit rule
START_TOL_LOCKED = 3.0e-10       # start-ramp sub-step accept (today START_TOL_1D = 1e-7)
EST_W = 0.3                      # 3/10 = EWom[0] (rhem3 HEM3["EWom"])
MAX_DEPTH = 4                    # rhem3._onestep_1d: depth >= 4 -> StepFail (depth 4 = dt/32): unchanged
FLAGS = ("exit_rule", "start_tol", "exact_est_record", "predictor_rational", "no_quintic")
FLAGS_TODAY = {k: False for k in FLAGS}
FLAGS_LOCKED = {k: True for k in FLAGS}
# ruling 6 (Sanaa, 19 Nov): the FINAL 3-D HERM lock = quintic predictor as today; exit rule + start_tol + exact estimate on
FLAGS_LOCK6 = dict(FLAGS_TODAY, exit_rule=True, start_tol=True, exact_est_record=True)
# the named flag sets a driver may use (ruling 7): 'lock6' (final lock), 'rational' (= job 29607797's set), 'off' (today)
FLAGSETS = {"lock6": FLAGS_LOCK6, "rational": FLAGS_LOCKED, "off": FLAGS_TODAY}
R4_RULES_COMMIT = "631b422c"     # the 4-arm job's commit (cs-20261116) the exit-rule code below is copied from

# =====================================================================================================================
# copied verbatim from experiments/S5_3d/nn2_inloop1/cs16/r4_rules.py at 631b422c (lines 21-53 and 120-161), EXCEPT
# exit_target: R1 (18 Nov) replaced its body by the clipped target (exit_target_table); the 4-arm text is kept, renamed,
# as exit_target_4arm (record / comparison only).  passes_needed, exit_decide, _log, install_exit_rule stay verbatim.
# =====================================================================================================================
EV_COLS = ("ev", "member", "k", "nd", "nu", "q", "q_d", "floor_nu", "e_ref", "target", "passes_needed", "budget",
           "orig", "new", "acted")


def passes_needed(nd, q, target):
    """pure: ceil(ln(nd / target) / ln(1 / q)); q >= 1 -> inf; q <= 0 -> 1; nd <= target -> 0"""
    nd, q, target = float(nd), float(q), float(target)
    if not (math.isfinite(nd) and math.isfinite(q) and math.isfinite(target)) or target <= 0.0:
        return math.inf
    if nd <= target:
        return 0
    if q >= 1.0:
        return math.inf
    if q <= 0.0:
        return 1
    return int(math.ceil(math.log(nd / target) / math.log(1.0 / q)))


def exit_target(floor_nu, e_ref, q, theta):
    """R1 (Sanaa 18 Nov, campaigns spec v2 3.1): the CLIPPED target T = max(tau nu, theta e_ref / F(q)), F = rhem3.fac_g7
    (q~ = min(0.98, q)) = exit_target_table.  NOT the 4-arm job's text any more (that one is exit_target_4arm below);
    exit_decide (verbatim) reads this module-level name, so the rule now uses the clipped F"""
    return exit_target_table(floor_nu, e_ref, q, theta)


def exit_decide(res, it, nd, nu, q, floor, e_ref, theta, budget):
    """pure: rhem3's result `res` -> (result, info).  Acts only on 'no decision' at k >= 2 with a rate"""
    if res != (None, None) or it < 2 or q is None:
        return res, None
    fl = float(floor) * float(nu)
    tg = exit_target(fl, e_ref, q, theta)
    pn = passes_needed(nd, q, tg)
    info = dict(k=int(it), nd=float(nd), nu=float(nu), q=float(q), floor_nu=fl, e_ref=e_ref, target=tg,
                passes_needed=(None if pn == math.inf else int(pn)), budget=budget)
    hit = budget is not None and (it + pn) > int(budget)
    info["acted"] = bool(hit)
    return (("reject", "pass_budget") if hit else res), info


def _log(sch, row):
    sch.r4_log.append({k: row.get(k) for k in EV_COLS})


def install_exit_rule(sch, budget, act=True):
    """the EXIT RULE on one HERM scheme instance, full steps only.  act False = inert: rhem3's decisions unchanged, the
    rejects the rule WOULD make at `budget` recorded (record only)"""
    if getattr(sch, "r4_exit_installed", False):
        return sch
    budget = int(budget)
    for k in ("r4_exit_tests", "r4_pass_budget", "r4_would_reject"):
        sch.v3cnt[k] = 0
    sch.r4_log = getattr(sch, "r4_log", [])
    theta = float(sch.theta)
    pv3, dv3 = sch._passes_v3, sch._v3_decide
    ctx = {"full": False}

    def _passes_v3(*a, **k):
        keep, ctx["full"] = ctx["full"], True
        try:
            return pv3(*a, **k)
        finally:
            ctx["full"] = keep

    def _v3_decide(it, nd, nu, q, floor, e_ref=None):
        res = dv3(it, nd, nu, q, floor, e_ref)
        if not ctx["full"]:
            return res
        new, info = exit_decide(res, it, nd, nu, q, floor, e_ref, theta, budget)
        if info is None:
            return res
        sch.v3cnt["r4_exit_tests"] += 1
        if info["acted"]:
            sch.v3cnt["r4_would_reject"] += 1
            sch.v3cnt["r4_pass_budget"] += int(bool(act))
            _log(sch, dict(info, ev="pass_budget" if act else "would_reject", member="full", orig="%s:%s" % res,
                           new="%s:%s" % new, acted=bool(act)))
        return new if act else res

    sch._passes_v3 = _passes_v3
    sch._v3_decide = _v3_decide
    sch.r4_exit_installed = True
    sch.r4_exit_budget = budget
    sch.r4_exit_act = bool(act)
    return sch
# =====================================================================================================================
# end of the verbatim copy
# =====================================================================================================================


def exit_target_table(floor_nu, e_ref, q, theta):
    """the table's literal T = max(tau nu, theta e_ref / F(q)), F = rhem3.fac_g7 (q~ = min(0.98, q)).  Since R1 (18 Nov) this
    IS the target of the exit rule (exit_target returns it).  Against the 4-arm text (exit_target_4arm): the same value in
    exact arithmetic for q <= 0.98 (in floating point up to 2 ulp apart, see test_hermlocked_g1.py); for 0.98 < q < 1 it is
    larger (fac_g7 caps F at 49).  q <= 0 (unreachable: |d_k| = 0 stops on the threshold first) -> floor nu"""
    t = float(floor_nu)
    if e_ref is not None and q is not None and float(q) > 0.0:
        t = max(t, float(theta) * float(e_ref) / R3.fac_g7(q))
    return t


def exit_target_4arm(floor_nu, e_ref, q, theta):
    """the 4-arm job's target: the body of r4_rules.exit_target at 631b422c, verbatim (record / comparison only: the flip
    count of campaigns spec v2 4.1)"""
    t = float(floor_nu)
    if e_ref is not None and q is not None and 0.0 < float(q) < 1.0:
        t = max(t, float(theta) * float(e_ref) * (1.0 - float(q)) / float(q))
    return t


# ---------------------------------------------------------------------------------------------------- the exact estimate
def install_exact_est_record(sch):
    """record e_exact = |h E(X)^-1 (3/10) alpha| after every ACCEPTED full step (the bound e = (3/10) h |alpha| is unchanged
    and stays e_ref).  alpha is the scheme's own (alpha_parts kernel output of the step's estimate, minus L of the stopping
    pass applied to its u-part, as rhem3.py:2391-2392); the E^-1 action is the scheme's einv with that L.  Not charged: the
    ledger is suppressed (and its counts, INFO keys included, restored) and every count / audit / warm-start store / solve log /
    timer touched by the action is restored."""
    if getattr(sch, "hl_est_installed", False):
        return sch
    sch.hl_est_log = []                                  # (t_(n+1), h, e_bound (used), e_exact (recorded))
    kern = sch._kern
    ap0 = kern["alpha_parts"]
    cap = {"parts": None}

    def alpha_parts(*a):
        out = ap0(*a)
        cap["parts"] = out
        return out
    kern["alpha_parts"] = alpha_parts
    body0 = sch._step_body

    def _step_body(S, h, tight):
        cap["parts"] = None
        S2, rec = body0(S, h, tight)
        parts = cap["parts"]
        if parts is not None:
            e_ex = _exact_norm(sch, parts, h)
            sch.hl_est_log.append((float(S2["t"]), float(h), float(rec.get("e_bound")), e_ex))
            rec["e_exact_rec"] = e_ex                    # record only (the step record)
        return S2, rec
    sch._step_body = _step_body
    sch.hl_est_installed = True
    return sch


def _exact_norm(sch, parts, h):
    import copy
    a_f, a_u = parts
    snap = dict(cnt=dict(sch.cnt.d), vcyc=len(sch.cnt.vcyc), audit=copy.deepcopy(sch.audit), pair=dict(sch.paircnt),
                ws=dict(sch._ws), slog=(None if sch.solve_log is None else len(sch.solve_log)),
                solves=(len(sch.prob_raw.solves) if isinstance(getattr(sch.prob_raw, "solves", None), list) else None),
                tt=dict(sch.timer.t), tn=dict(sch.timer.n), led=dict(sch.led.counts))
    try:
        with sch.led.suppress():
            alpha = a_f - sch.Lap(a_u)
            e_vec = h * sch.einv(sch._hornerX(h, sch._comb([(R3.HEM3["EWom"], alpha, 1.0)])), h)
            return float(sch.p.norm(e_vec))
    finally:                                             # restore every record the action touched (not charged, no trace)
        sch.cnt.d.clear(); sch.cnt.d.update(snap["cnt"])
        del sch.cnt.vcyc[snap["vcyc"]:]
        sch.audit.clear(); sch.audit.update(snap["audit"])
        sch.paircnt.clear(); sch.paircnt.update(snap["pair"])
        sch._ws.clear(); sch._ws.update(snap["ws"])
        if snap["slog"] is not None:
            del sch.solve_log[snap["slog"]:]
        if snap["solves"] is not None:
            del sch.prob_raw.solves[snap["solves"]:]
        sch.timer.t.clear(); sch.timer.t.update(snap["tt"])
        sch.timer.n.clear(); sch.timer.n.update(snap["tn"])
        sch.led.counts.clear(); sch.led.counts.update(snap["led"])     # the INFO keys (gmres_it_*, vcycle_*) are not suppressed


# ---------------------------------------------------------------------------------------------------- build / install
def is_rhem3(sch):
    """sch is a rhem3 scheme: rhem3's OWN RHEM3 class is in its MRO.  Not isinstance(sch, R3.RHEM3): nzm (lock 2) rebinds
    the module attribute rhem3.RHEM3 to its installing subclass at the first stamped-net load (nzm.py:239), while the
    HERMES class rhem5.RHEM5 keeps the ORIGINAL RHEM3 in its MRO (il_gen.py:83-85) -- dry7 job 29681441"""
    return any(c.__name__ == "RHEM3" and c.__module__ == R3.__name__ for c in type(sch).__mro__)


def check_flags(flags):
    fl = dict(FLAGS_LOCKED if flags is None else flags)
    if set(fl) != set(FLAGS) or not all(isinstance(v, bool) for v in fl.values()):
        raise ValueError("hermLOCKED flags must be exactly %s (bool): got %s" % (FLAGS, fl))
    if fl["no_quintic"] and not fl["predictor_rational"]:
        raise ValueError("hermLOCKED: no_quintic needs predictor_rational (a quintic predictor reads u_Q)")
    return fl


# ---------------------------------------------------------------------------------------------------- no_quintic
QUINTIC_CHARGES = (("axpy", 5), ("scale", 1))           # rhem3.py:2238-2239, component 'pred', before the kernel (2240)


def install_no_quintic(sch):
    """u_Q not formed, not charged (see FLAGS).  Every full-step attempt (rhem3._step_body) arms the skip; inside it the
    first two ledger charges of component 'pred' must be QUINTIC_CHARGES in order (else AssertionError: the code is not
    the one this wrapper was written for) and are swallowed; the next quintic kernel call returns None.  Records:
    sch.hl_noq = {'attempts', 'skipped'}"""
    if getattr(sch, "hl_noq", None) is not None:
        return sch
    st = sch.hl_noq = dict(attempts=0, skipped=0, _armed=0, _kern=False)
    v0, b0, k0 = sch._V, sch._step_body, sch._kern["quintic"]

    def _V(kind, n, k=1):
        if st["_armed"] and sch.led._comp[-1] == "pred" and not sch.led._sticky:
            want = QUINTIC_CHARGES[len(QUINTIC_CHARGES) - st["_armed"]]
            if (kind, int(k)) != want:
                raise AssertionError("no_quintic: expected the quintic charge %s, got %s" % (want, (kind, k)))
            st["_armed"] -= 1
            if st["_armed"] == 0:
                st["_kern"] = True
            return None
        return v0(kind, n, k)

    def quintic(*a, **kw):
        if st["_kern"]:
            st["_kern"] = False
            st["skipped"] += 1
            return None
        return k0(*a, **kw)

    def _step_body(S, h, tight):
        st["attempts"] += 1
        st["_armed"], st["_kern"] = len(QUINTIC_CHARGES), False
        try:
            return b0(S, h, tight)
        finally:
            st["_armed"], st["_kern"] = 0, False
    sch._V = _V
    sch._kern["quintic"] = quintic
    sch._step_body = _step_body
    return sch


def scheme_options(flags=None, **opts):
    """the RHEM3 options of hermLOCKED: preset g10p (+ start_tol 3e-10 with that flag); refuses a preset other than g10p and
    any start_tol other than the flag's"""
    fl = check_flags(flags)
    if fl["predictor_rational"] and opts.get("pred") not in (None, "rational"):
        raise ValueError("hermLOCKED predictor_rational: pred is locked to 'rational' (got %r)" % opts.get("pred"))
    if opts.get("preset", PRESET) != PRESET:
        raise ValueError("hermLOCKED is preset %s (got %r)" % (PRESET, opts.get("preset")))
    o = dict(opts, preset=PRESET)
    if fl["start_tol"]:
        if o.get("start_tol") not in (None, START_TOL_LOCKED):
            raise ValueError("hermLOCKED start_tol is locked to %g (got %r)" % (START_TOL_LOCKED, o.get("start_tol")))
        o["start_tol"] = START_TOL_LOCKED
    return o


def install(sch, flags=None, allow_net=False):
    """the hermLOCKED changes on one RHEM3 (g10p) instance.  start_tol: set on the instance when it was built without it
    (a driver-built scheme); every flag recorded in sch.hl_tags.  allow_net (ruling 7, 19 Nov: HERMES on the lock): the
    same changes on a scheme WITH a pass net (rhem4 / rhem5, the production HERMES path); the net path is not touched.
    Without allow_net a pass net is refused (HERM)"""
    fl = check_flags(flags)
    if getattr(sch, "hl_installed", False):
        return sch
    if not is_rhem3(sch) or (getattr(sch, "pass_net", None) is not None and not allow_net):
        raise TypeError("hermLOCKED is HERM: a plain rhem3.RHEM3 without a pass net (got %s)" % type(sch).__name__)
    if sch.o.get("preset") != PRESET:
        raise ValueError("hermLOCKED needs preset %s (got %r)" % (PRESET, sch.o.get("preset")))
    if fl["start_tol"]:
        sch.o["start_tol"] = START_TOL_LOCKED
        sch.floor_knobs["start_tol"] = START_TOL_LOCKED
    if fl["exit_rule"]:
        install_exit_rule(sch, BUDGET, act=True)
    if fl["exact_est_record"]:
        install_exact_est_record(sch)
    if fl["no_quintic"]:
        install_no_quintic(sch)
    if fl["predictor_rational"]:
        if sch.o.get("pred") not in ("quintic", "rational"):
            raise ValueError("hermLOCKED predictor_rational: unexpected pred %r" % sch.o.get("pred"))
        sch.o["pred"] = "rational"
        if isinstance(getattr(sch, "preset_record", None), dict):          # record only
            sch.preset_record = dict(sch.preset_record, hermlocked_override={"pred": "rational"})
    sch.hl_flags = fl
    sch.hl_tags = dict(name=NAME, spec=SPEC, preset=PRESET, flags=dict(fl), budget=(BUDGET if fl["exit_rule"] else None),
                       pass_net=(None if getattr(sch, "pass_net", None) is None else type(sch).__name__),
                       start_tol=float(sch.floor_knobs["start_tol"]), exit_rule_source="r4_rules.py@" + R4_RULES_COMMIT,
                       exit_target=("clipped: max(tau nu, theta e_ref / fac_g7(q)) (R1, 18 Nov)" if fl["exit_rule"] else None),
                       exit_members="full steps only", max_depth=MAX_DEPTH,
                       no_quintic=bool(fl["no_quintic"]),
                       predictor=("rational on every full step (ruling 5)" if fl["predictor_rational"] else
                                  "quintic; rational on the first step after the start (today)"))
    sch.hl_installed = True
    return sch


def make(prob, flags=None, **opts):
    """a hermLOCKED scheme: RHEM3(prob, preset g10p (+ start_tol), **opts) with the flags installed"""
    fl = check_flags(flags)
    return install(R3.RHEM3(prob, **scheme_options(fl, **opts)), fl)


def patch_nof_core(K, flags=None, allow_net=False):
    """driver hook (as r4_solver.main): wrap nof_core.build_scheme_class K so every scheme it builds is hermLOCKED
    (allow_net: also the HERMES schemes of the IL2 arm)"""
    fl = check_flags(flags)
    b0 = K.build_scheme_class

    def build_scheme_class(orig, cls, R3m, *a, **kw):
        return install(b0(orig, cls, R3m, *a, **kw), fl, allow_net=allow_net)
    K.build_scheme_class = build_scheme_class
    return K
