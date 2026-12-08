"""integrators/sanaa/rhem3.py — the three-step order-5 member (rHEM3 / SANAA-5): Padé(2,3) denominator, quintic
action-free predictor, learned estimate/predictor (est='ml', pred='ml3'), variable-step weights (varstep=True).
Ported from bench1d/schemes.py (18 Oct)."""
import numpy as np, math
from time import perf_counter as _pc
from ..base import Integrator, StartTooCoarse, hermite_quintic, hermite_cubic
from ..linear.solvers import newton, KrylovRational
from ...paths import model_path
from .rhem2 import RHEM2, _PredFallback, _polymat, _V, _opscale, _admissible, admissibility_flags, _push, _pop
from ...benchmark import ledger as LG
from ...benchmark.run_metrics import RunStats, counts_delta, _add as _led_add
from .coefficients import HEM3, ALPHA3, PRED3_N, PRED3_ND, QUINTIC

def _net_from_layers(path, size, layers, cin, rng):
    """ML-1d (predictor size sweep): a predictor stack the loader does not know by name, built from meta['layers'] =
    [[kind, cin, cout, k, dil, act], ...] as written by train_predictor_jax (models_jax layer spec). Conv layers only."""
    from ...ml.models import Net, Conv1dP
    if not layers: raise ValueError(f'{path}: unknown predictor arch {size!r} and no meta["layers"] to build it from')
    if any(l[0] != 'conv' for l in layers) or int(layers[0][1]) != cin: raise ValueError(f'{path}: meta["layers"] must be conv layers with cin = {cin}: {layers}')
    return Net([Conv1dP(int(a), int(b), int(k), rng, act=act, dil=int(dil)) for kind, a, b, k, dil, act in layers])

def _check_pred_net(path, net, meta):
    """the loaded predictor must match its file exactly (Net.load zips silently) and its counted MACs per point must be
    the ones of the ACTUAL network (R13: n_MAC exact; the counter charges meta['macs_per_point'] per point)"""
    import pickle as _pk
    P = _pk.load(open(path, 'rb'))['params']; Q = net.params()
    if len(P) != len(Q) or any(np.shape(p) != q.shape for p, q in zip(P, Q)): raise ValueError(f'{path}: parameter shapes do not fit the {meta.get("arch")!r} stack')
    if meta.get('macs_per_point') != net.macs_per_point(): raise ValueError(f'{path}: meta macs_per_point {meta.get("macs_per_point")} != network {net.macs_per_point()}')
    if meta.get('target_scale') is not None: raise ValueError(f'{path}: predictor with target_scale={meta.get("target_scale")!r} (F3 yscaled: u_P = u_Q + e_b,prev CNN) is not wired into the scheme; a-priori evaluation only (ml/validation/prev_eval.py)')

# BOOKKEEPING (Sanaa ruling 22 Oct: excluded from every cost): charged under the ledger component 'bk' -- the same keys and the
# same totals as before (Cmeas unchanged), only the component differs, so a cost that excludes bookkeeping drops ('bk', *).
# Sites (prices agent's classification): nu = 1 + |u|; |d_k| per pass and per refresh; the base rate |du| / nd_prev; |du| and its
# isfinite; the predictor guard; the fallback guess (admissible); |c_k|; the Phi-secant (pass rules, gate); the drop_corr swap; the
# corrected_rate |D_k|; the step-3 estimate (alpha, h E^-1 Horner(alpha), its scale and norm) and the first-step estimate.
def _B(kind, n, k=1):
    """k bookkeeping vector ops kind[n=n] (the _V key), booked under the ledger's bookkeeping context (component 'bk')"""
    with LG.bookkeeping(): _V(kind, n, k)

def _bk():
    """a bookkeeping block: every charge inside (nested components too) is booked under 'bk' (ledger.bookkeeping)"""
    return LG.bookkeeping()

STOP_BOUNDS = ('q', 'exact')          # rHEM3 option stop_bound (default 'q')
STOP_BOUND_CODE = {'q': 0.0, 'exact': 1.0}     # the record field 'stop_bound' (records.npz holds numbers only)
# ---- the six global scheme rules (Sanaa, 23 Oct; ONE bundled change, specs/DECISIONS.md + docs/INCIDENT_LOG.md 2026-10-23).
# Option rules_v selects the rule set; every row carries it as scheme_rules (benchmark/run_metrics.py).
#   'g6_20261023' (the default 23-24 Oct; reachable, bit-identical to ea95704a: tests/test_rhem3_global_rules.py):
#     1. slow-pass threshold picard_rate = 0.98 (default; rHEM3-base sets it) and stop-factor cap STOP_QCAP = 0.98 in F(q) = q/(1-q)
#     2. the in-pass L refresh recompute is REMOVED where it is a no-op (L_at 'iterate', the equation's Lvar 'exact', no Anderson
#        history): a slow pass (picard_rate < rate <= 1) only counts; the 4th slow pass of an attempt (max_refresh, default 3)
#        rejects the step. No L_form / setup / G recomputed, no net re-run. Elsewhere (L_at 'adaptive' / 'pred', Lvar 'lagged' /
#        'frozen', anderson > 0) the refresh is NOT a no-op and the old refresh is kept (rules 1, 3-6 still apply there).
#     3. Phi first, in every net arm (ML-N pass rules): fac(q_Phi) |d_k| <= theta e_prev before the net -> accept Phi(u_k), no net
#        call (pass_prestop / drop_corr pre-test semantics, for every pass_stop rule; the rule's prestop_q when it has one)
#     4. floor first, in every net arm: |d_k| <= newton_tol (1 + |u_P|) before the net -> no net call, accept Phi(u_k); a pass on
#        which the net ran is accepted ONLY by the stop rule's bound (pass_floor='net' semantics)
#     5. rejected-step retry from a NEW start: s_Q = |u_Q - u_H|_2 <= (h^3/120) |u_n|_2 -> u_Q (the step's quintic), else u_H (cubic
#        Hermite through (u_n, f_n, u_{n-1}, f_{n-1}) at t_{n+1}, base.hermite_cubic); operators built AT that start,
#        setup(L(start)), never at u_n. A failed retry -> rhem2's sub-step fallback as before. retry start recorded per retry.
#     6. a pass rate > 1 rejects the attempt at once (straight to the retry of rule 5); the rate is the arm's own rate test
#        (base: |d_k| / |D_{k-1}|; post_rate rules such as corrected_rate: |D_k| / |D_{k-1}| after the net)
#   'legacy_1903709': the behaviour of job 1903709 (a6e9ef8c / a30e7203), bit for bit (tests/test_rhem3_stop_options.py):
#     cap 0.9, picard_rate default 0.5 (rHEM3-base: 0.9, registry), in-pass refresh, pre-test / floor only by their options,
#     retry at u_n from u_P, no rate > 1 rule.
#   'g7_20261024' (DEFAULT since 24 Oct; Sanaa's two rules of 24 Oct on top of g6, specs/DECISIONS.md + docs/INCIDENT_LOG.md 2026-10-24):
#     g6 rules 1, 2, 3, 5, 6 unchanged; and
#     7a. the 60-pass cap: an attempt whose passes run out (for it in range(60) exhausted) without the stop bound or the floor
#         holding is REJECTED (RuntimeError, as the slow-pass cap: rule-5 retry from u_Q / u_H, then the sub-step fallback),
#         never accepted unconverged (g6 / legacy: accepted at pass 59, run metric m_stop_other). Counted m_reject_pass_cap.
#     7b. the floor REPLACES g6 rule 4: no floor test before the net. The net runs, its correction is applied, and the floor is
#         tested on the FULL applied update, |D_k| <= newton_tol (1 + |u_P|) -> accept u_k + D_k (D_k = d_k + c_k; D_k = d_k on
#         a pass with no net: base, gated-off). The bound test is the stop rule's, unchanged. Option pass_floor is refused.
#   'g8_20261025' (25 Oct, Sanaa; opt-in through rules_v, the default stays g7): g7 + ONE change, rule 8 (net withdrawal):
#     8.  in a net arm, when an attempt would be REJECTED by its rate test on pass k -- pass rate rho > 1 (rule 6), the slow-pass
#         cap reached (rule 2), or the first-step predictor-fallback trigger -- while plain Phi is still contracting on that pass,
#         q_Phi < picard_rate (q_Phi = the Phi-secant |d_k - d_{k-1} + D_{k-1}| / |D_{k-1}| along the applied update), the net
#         is WITHDRAWN for the rest of the step: pass k applies plain Phi(u_k) = u_k + d_k (a post-net failure drops c_k) and every
#         later pass of the step (retries included) is a plain-Phi pass with base's rate test, as a gated-off pass. Counted once
#         per step in m_net_withdrawn_steps; self._fb_reason = ('net_withdrawn', k, rho, q_Phi, 'pre-net' | 'post-net') (record).
#         Evidence (job 1903872, 25 (arm, cell) rejected-regime cases): every rejection was this rate test with q_Phi <= 0.89 on
#         the failing pass, and the net-corrected iterate was further from u* than plain Phi in every rejected attempt.
RULES_G6 = 'g6_20261023'
RULES_G7 = 'g7_20261024'
RULES_LEGACY = 'legacy_1903709'
RULES_G8 = 'g8_20261025'
RULES_V = (RULES_G7, RULES_G6, RULES_LEGACY, RULES_G8)
RULES_DEFAULT = RULES_G7
# g7 NaN guard (Sanaa ruling 28 Oct; nn23 fix 1): under g7 / g8 a NON-FINITE pass rate or applied-update norm rejects the attempt
# at once, before any comparison reads it (rule-5 retry, then the sub-step fallback, as every reject), so the carried rates crate_p
# and _q_meas are only ever updated from finite values. Before it, a NaN rate passed every test (NaN > x is False), crate_p became
# max(0.3 crate_p, NaN) = 0.3 crate_p (Python max) and _q_meas = min(NaN, 1) = NaN, and only then the attempt was rejected as diverged.
# With every rate finite the scheme is bit-identical to g7 without the guard (ml/nn23_1d_hparam/test_nn23_1d_hparam.py, tiny-run test).
# The rule-set tag written by the scheme is rules_tag = rules_v + '+' + G7_NAN_GUARD under g7 / g8.
G7_NAN_GUARD = 'nan_guard_20261028'
# Also 28 Oct (Sanaa: in-loop training and online deployment identical in everything the net sees): _v3_qin is THE q of a v3 N_2,
# used by the net call and written into every pass record as q_net (record only; the runtime formula is unchanged).
G6_RATE = 0.98                        # rule 1: the slow-pass threshold AND the stop-factor cap (the same q in both; g7 too)
STOP_QCAP = G6_RATE                   # 'exact': the contraction rate is capped here, so q / (1 - q) <= 49
STOP_QCAP_LEGACY = 0.9                # legacy_1903709: q / (1 - q) <= 9
PICARD_RATE_DEFAULT = {RULES_G7: G6_RATE, RULES_G6: G6_RATE, RULES_LEGACY: 0.5, RULES_G8: G6_RATE}     # picard_rate when the option is absent
PASS_CAP_MSG = 'corrections reached the 60-pass cap without the stop bound or the floor (rule 7a)'
# training-data generation (datasets / passdata / Step1..Step3 data / tight_targets) keeps the LEGACY rules: its records must stay
# those the existing nets were trained on (test_record_identity, the data lanes' own identity tests). Moving data generation to
# the g6 rules is a separate decision (not taken 23 Oct).
DATA_GEN_RULES_V = RULES_LEGACY
RETRY_QTOL = 1.0 / 120.0              # rule 5: u_Q is the retry start when |u_Q - u_H| <= RETRY_QTOL h^3 |u_n|

def retry_start_choice(uQ, uH, un, h):
    """rule 5: ('uQ' | 'uH', s_Q, thr) with s_Q = |uQ - uH|_2 and thr = (h^3/120) |u_n|_2 (both 2-norms): uQ when s_Q <= thr"""
    sQ = float(np.linalg.norm(uQ - uH)); thr = RETRY_QTOL * float(h) ** 3 * float(np.linalg.norm(un))
    return ('uQ' if sQ <= thr else 'uH'), sQ, thr
# pass_stop (22 Oct, counterfactual arms of the traced re-run; default None = the production rule, unchanged):
#   'drop_corr'      on a pass-net (ML-N rules) pass where the BASE test fac * |dup_k| <= theta e_prev already holds, stop and
#                    return Phi(u_k) = u_k + dup_k (the net's c_k is dropped: no next pass needs it); otherwise unchanged
#   'corrected_rate' (Sanaa's rule): fixed-point iteration on Phi^ = Phi + NN; same a-posteriori test as base, applied to Phi^.
#                    On a pass-net pass: D_k = Phi^(u_k) - u_k = d_k + c_k (the full applied update), stop rate q_k = |D_k| / |D_{k-1}|
#                    (pass 0: the usual min(1, carried rate)), stop when fac(q_k) |D_k| <= theta e_prev, accept u_{k+1}. The rate
#                    (fallback / refresh) test runs AFTER the net (evaluating Phi^ includes the net call, as base pays Phi before its
#                    test): |D_k| / |D_{k-1}| > picard_rate -> base's in-pass refresh (L at the iterate, G and the net again at u_k, the
#                    net re-run charged and counted in n_refresh_net_rerun; no second test, the same pass) or the failure. Needs the
#                    v3 ML-N pass rules; refused with spectral_newton, anderson, L_at='adaptive', newton_switch (D_k would not be the
#                    applied update / the base switch path does not exist after the net)
# pass_gate=<q_gate> (22 Oct with pass_stop='drop_corr'; 23 Oct also with pass_stop='corrected_rate'): the net runs on a pass only
#                    when the latest Phi-secant rate q_Phi > q_gate (pass 0: the net's own pass-0 rate, the last measured secant, 1e-3
#                    before any); a gated-off pass is plain Picard (c_k = 0), charged nothing for the net, and its stop test is the
#                    base test exactly. With corrected_rate (arm "in-loop net + D_k stop rule + drop c_k when q small"):
#                    - the GATE decision always reads the Phi-secant q_Phi (as with drop_corr; never the D-rate);
#                    - the STOP and the RATE (fallback / refresh) tests read ONE rate history q_D over the APPLIED updates,
#                      q_D,k = |D_k| / |D_{k-1}|, D_j = d_j + c_j with c_j = 0 on a gated-off pass (so D_j = d_j there). The
#                      carried norm |D_{k-1}| is whatever was applied on the previous pass, gated or not, so the history never
#                      mixes a Phi-secant into q_D nor a D-ratio into q_Phi. On a gated-off pass q_D,k = |d_k| / |D_{k-1}| is
#                      exactly base's rate (base's denominator is the applied update), the bound fac(q_D) |d_k| is base's bound,
#                      and the rate test runs ONCE, before the (absent) net, at base's place (no post-net |D|-ratio test);
#                    - pass 0: q_D = min(1, carried crate_p) (unchanged); crate_p is updated at pass 1 from q_D,1 (as corrected_rate).
# pass_floor (23 Oct; default 'legacy' = unchanged): the round-off floor test |.| <= newton_tol (1 + |u_P|).
#   'legacy' : nd_t <= tol nu (nd_t = |d_k| under the ML-N rules: the net's c_k is APPLIED but never checked; |D_k| under
#              corrected_rate)
#   'net'    : test before the net. When |d_k| <= tol nu at the start of a pass the net is not called (no features, no charge)
#              and the pass applies Phi(u_k) = u_k + d_k; the floor then accepts that state. On a pass where the net DID run, the
#              floor never accepts (only the rule's bound can stop it). Chosen over "also require |c_k| <= tol nu" because the
#              floor is a certificate on the Picard residual d_k only: it certifies Phi(u_k), not Phi(u_k) + c_k, so the
#              certified state is accepted and the net (whose output at round-off level is noise: the q0 damage) is not run at
#              all; the alternative would keep iterating whenever the net emits |c_k| > tol nu, with no bound on the passes.
#              Under corrected_rate a floor pass is a plain Picard pass like a gated-off one (rate test before the net, q_D as
#              above). Needs the ML-N pass rules. The rate test of a floor pass runs at base's place (before the net).
PASS_FLOORS = ('legacy', 'net')
PASS_STOPS_RESERVED = ()

def stop_factor(rate, bound, qcap=STOP_QCAP):
    """the multiplier of ||du_k|| in the stop test factor * ||du_k|| <= theta e_prev.
    'q': the rate itself (unchanged arithmetic). 'exact': q / (1 - q), q = min(qcap, rate); a non-finite or negative
    rate is replaced by the cap (the most conservative factor: 49 at the g6 cap 0.98, 9 at the legacy cap 0.9).
    qcap: the scheme's cap (RHEM3._qcap: STOP_QCAP under g6_20261023, STOP_QCAP_LEGACY under legacy_1903709)."""
    if bound == 'q': return rate
    q = float(rate)
    if not math.isfinite(q) or q < 0.0: q = qcap
    q = min(qcap, q)
    return q / (1.0 - q)

# ---- the stop test of one correction pass, factored (23 Oct): pass_stop names a rule in STOP_RULES ------------------------
# A rule is a pure function StopIn -> StopEval. It never changes the iterate and never charges anything itself unless it forms
# a new vector quantity (then it charges it with _B, as bookkeeping). New candidates (R1 conservative rate, R2 partial |c_k|
# charge, R3 Banach q/(1-q) bound with a |c_k - c_{k-1}| term, R4 theta/kappa, hybrids) are added with register_stop_rule
# and selected by pass_stop=<name>; the pass loop is not touched.
from collections import namedtuple
StopIn = namedtuple('StopIn', [
    'k',          # pass index in this attempt (0 = first correction)
    'v3r',        # True on a Picard pass under the ML-N pass rules (else the plain base test applies: rules must defer to _rule_nn2)
    'd', 'D',     # vectors: d_k = Phi(u_k) - u_k (Picard residual), D_k = the APPLIED update (d_k + c_k; = d_k when no net ran)
    'c', 'c_prev',  # vectors or None: this pass's net correction c_k, the previous pass's c_{k-1} (None: no net ran on that pass)
    'nd_d', 'nd_D', 'nc',   # |d_k|, |D_k|, |c_k| (|c_k| = 0.0 when no net ran)
    'nd_prev',    # the previous pass's carried norm (the previous StopEval.nd_t; 0.0 before any): the rate history denominator
    'q_phi',      # the pass rate the scheme measured before the stop: the Phi-secant under the ML-N rules (pass 0: min(1, crate_p);
                  # a gated-off pass: |d_k| / |D_{k-1}|), base's |du_k| / |du_{k-1}| otherwise
    'q_hist',     # list of the stop rates (StopEval.srate) of the earlier passes of this attempt (read only)
    'crate_p',    # the carried Picard contraction rate (pass-0 rate source)
    'theta', 'e_prev', 'sbound',   # the stop threshold is theta * e_prev; sbound = stop_bound ('q' | 'exact') for stop_factor
    'tight',      # True when pass_tight (data lane) is on: rules must not stop early there
    'state',      # a dict owned by the rule, fresh per attempt (corrections() call): e.g. the raw q_D of the previous pass (R1)
    'opts',       # the scheme's options (read only): the rule's own parameters (e.g. stop_qcut, crate_kappa), checked by StopRule.validate
    # appended 23 Oct (defaults keep hand-built StopIn valid):
    'qcap',       # the stop-factor cap of the run (RHEM3._qcap): pass it to stop_factor(q, x.sbound, x.qcap)
    'nd_D_prev',  # |D_{k-1}|, the previous pass's APPLIED-update norm (0.0 on pass 0)
    'nc_prev'],   # |c_{k-1}|, the previous pass's net-correction norm (0.0 on pass 0 or when no net ran on it): a carried scalar
    defaults=(STOP_QCAP, 0.0, 0.0))
StopEval = namedtuple('StopEval', [
    'srate',      # the stop rate (recorded as rate_stop; carried into crate_p at pass 1)
    'fac',        # its multiplier (stop_factor)
    'nd_t',       # the norm carried as the next pass's nd_prev (rate test AND rule): |d_k| (ML-N), |D_k| (corrected_rate)
    'bound',      # the bound compared with theta e_prev: the step stops (accepting the applied iterate) when bound <= theta e_prev
    'accept_phi',  # True: stop NOW and return Phi(u_k) = u_k + d_k (c_k dropped); checked before the bound
    'q_carry',    # the rate carried into crate_p at pass 1 (None: srate). R1 / R4 carry the RAW D-rate while srate is the safe rate
    'info'],      # None or a dict of rule-specific record-only values, exposed to the tracer as the frame local stop_info
    defaults=(None, None))
StopRule = namedtuple('StopRule', ['fn', 'post_rate', 'test_before_net', 'gate_ok', 'validate', 'prestop_q'], defaults=(None, None))
# post_rate      : the rate (fallback / refresh) test runs after the net on |D_k| / |D_{k-1}| (corrected_rate's mechanics)
# test_before_net: the base test on d_k runs before the net; when it holds the pass returns Phi(u_k) with no net call (drop_corr)
# gate_ok        : pass_gate may be combined with this rule
# validate       : None or validate(opts): raises ValueError on bad rule options (called once, in the constructor)
# prestop_q      : None or prestop_q(q_phi, k, state, opts) -> the rate of the BASE test before the net (drop_corr / pass_prestop);
#                  None = q_phi (today); state = the rule's per-attempt dict (StopIn.state)

def _rule_nn2(x):
    """pass_stop=None (production ML-N rule, 21 Oct): fac(q_Phi) |d_k| + |c_k| <= theta e_prev (triangle inequality,
    e_{k+1} = (Phi(u_k) - u*) + c_k); off the ML-N rules: base's fac(q) |du_k|. Bit-identical to the inline code of a6e9ef8c."""
    fac = stop_factor(x.q_phi, x.sbound, x.qcap); nd_t = x.nd_d if x.v3r else x.nd_D
    bound = fac * nd_t
    if x.v3r: bound += x.nc
    return StopEval(x.q_phi, fac, nd_t, bound, False)

def _rule_drop(x):
    """pass_stop='drop_corr': as _rule_nn2, plus: when the BASE test fac(q_Phi) |d_k| <= theta e_prev holds, return Phi(u_k)
    (c_k dropped); never under pass_tight"""
    e = _rule_nn2(x)
    return e._replace(accept_phi=bool(x.v3r and e.fac * e.nd_t <= x.theta * x.e_prev and not x.tight))

def _rule_drate(x):
    """pass_stop='corrected_rate' (Sanaa's rule): fac(q_D) |D_k| <= theta e_prev, q_D = |D_k| / |D_{k-1}| (pass 0: min(1,
    crate_p)); carries |D_k|. Off the ML-N rules: base's test."""
    if not x.v3r: return _rule_nn2(x)
    srate = min(1.0, x.crate_p) if x.k == 0 else (x.nd_D / x.nd_prev if x.nd_prev > 0 else 1.0)
    fac = stop_factor(srate, x.sbound, x.qcap)
    return StopEval(srate, fac, x.nd_D, fac * x.nd_D, False)

STOP_RULES = {None: StopRule(_rule_nn2, False, False, False),
              'drop_corr': StopRule(_rule_drop, False, True, True),
              'corrected_rate': StopRule(_rule_drate, True, False, True)}
PASS_STOPS = tuple(STOP_RULES)

# ---- candidate rules of 23 Oct as OPTIONS (not arms yet; Sanaa deciding). Registered with the hook below.
R2_KAPPA = 1.0; R2_GUARD_K = 2      # calibrated on the calibration half (tables/rule_R2.md section 3), at cap 0.9 under legacy rules
def _rule_trust(x):
    """pass_stop='trust_charge' (R2, rule_R2.md section 7): partial |c_k| charge set by in-run evidence of the net's error.
    stop when  fac(q_Phi)|d_k| + |c_k| <= theta e_prev  (the current rule)  OR  fac(q~)|D_k| + alpha |c_k| <= theta e_prev,
    alpha = min(1, kappa eps^), eps^ = (|d_k|/|d_{k-1}|) / q_Phi (the net's relative error on pass k-1), q~ = max(q_D, q_Phi) on
    k <= R2_GUARD_K (q_D collapse guard) else q_D, q_D = |D_k|/|D_{k-1}|. srate = q_Phi and nd_t = |d_k| as _rule_nn2, so the
    rate / refresh test, the floor and crate_p are those of the production ML-N rule.
    INTERACTION with the g6_20261023 rules: Phi-first (rule 3) runs the base test fac(q_Phi)|d_k| <= theta e_prev BEFORE the net
    with the same q_Phi, |d_k| and cap, so on every pass that reaches the net fac(q_Phi)|d_k| > theta e_prev and the first branch
    of the OR (fac|d_k| + |c_k|) can never hold: under g6 the rule is Phi-first OR the R2 bound alone. The rule was calibrated
    WITHOUT a pre-test (rule_R2.md: combining R2 with the base pre-test made premature stops worse on the calibration half) and at
    cap 0.9 (g6 caps q at 0.98: fac up to 49). Floor-first (rule 4): a net pass is never accepted by the floor. Not gate-able."""
    e = _rule_nn2(x)
    if not x.v3r or x.k == 0 or x.nc <= 0.0 or x.tight: return e
    qD = x.nd_D / x.nd_D_prev if x.nd_D_prev > 0 else 1.0
    qt = max(qD, x.q_phi) if x.k <= R2_GUARD_K else qD
    eps = (x.nd_d / x.nd_prev) / x.q_phi if (x.nd_prev > 0 and x.q_phi > 0) else math.inf
    alpha = min(1.0, R2_KAPPA * eps) if math.isfinite(eps) else 1.0
    b2 = stop_factor(qt, x.sbound, x.qcap) * x.nd_D + alpha * x.nc
    return e._replace(bound=min(e.bound, b2), info=dict(trust_bound=b2, trust_alpha=alpha, trust_eps=eps, trust_q=qt))

R3C_BETA = 0.5     # calibrated on the rule_split.json calibration half (tables/rule_R3.md), at cap 0.9 under legacy rules
def _rule_r3c(x):
    """pass_stop='drate_dc' (R3c, rule_R3.md patch spec): Banach on Phi^ plus the net-output path change,
    q_D/(1-q_D)|D_k| + beta | |c_k| - |c_{k-1}| | <= theta e_prev (norm form = the replayed rule; |c_{k-1}| is the carried scalar
    nc_prev: 0 on pass 0 and after a pass with no net). Carries |D_k| exactly as corrected_rate (post-net rate test).
    INTERACTION with the g6_20261023 rules: Phi-first (rule 3) runs the base test on d_k before the net (the replayed R3c had no
    pre-test: its own-trace numbers are not those of the g6 arm); floor-first (rule 4) never accepts a net pass by the floor; the
    post-net rate |D_k|/|D_{k-1}| > 1 rejects at once (rule 6); the cap is 0.98 (calibrated at 0.9). Gate-able (gate_ok)."""
    e = _rule_drate(x)
    if not x.v3r: return e
    return e._replace(bound=e.bound + R3C_BETA * abs(x.nc - x.nc_prev), info=dict(dc_term=R3C_BETA * abs(x.nc - x.nc_prev)))

def register_stop_rule(name, fn, *, post_rate=False, test_before_net=False, gate_ok=True, validate=None, prestop_q=None):
    """add a named stop rule (pass_stop=name). fn: StopIn -> StopEval (pure; see StopIn / StopEval). post_rate=True gives it
    corrected_rate's mechanics (rate test on |D_k|/|D_{k-1}| after the net, needs the ML-N pass rules, same refusals);
    test_before_net=True gives it drop_corr's base test before the net. Existing names cannot be redefined."""
    global PASS_STOPS
    if name in STOP_RULES: raise ValueError(f'stop rule {name!r} exists')
    if not isinstance(name, str) or not name: raise ValueError(f'stop rule name {name!r}: a non-empty string')
    STOP_RULES[name] = StopRule(fn, bool(post_rate), bool(test_before_net), bool(gate_ok), validate, prestop_q); PASS_STOPS = tuple(STOP_RULES)
    return STOP_RULES[name]

register_stop_rule('trust_charge', _rule_trust, post_rate=False, test_before_net=False, gate_ok=False)    # R2 (option, not an arm)
register_stop_rule('drate_dc', _rule_r3c, post_rate=True, test_before_net=False, gate_ok=True)          # R3c (option, not an arm)

# v3 generation (21 Oct): nets of ml/Step1_NoML_Step2_NNcorrection_Step3_NNest (PyTorch). Chosen per model when its manifest
# names that framework; the check reads the manifest only, so torch is imported only when a v3 net is actually loaded.
V3_PKG = 'Step1_NoML_Step2_NNcorrection_Step3_NNest'
V3_FRAMEWORK = 'torch'

def _is_v3_model(name):
    """True when models/<name>/manifest.json exists and names the v3 framework (same test as the v3 package's models.is_v3_model,
    without importing torch)"""
    import os, json
    p = os.path.join(os.path.dirname(model_path(name)), 'manifest.json')
    if not os.path.exists(p): return False
    with open(p) as fh: return json.load(fh).get('framework') == V3_FRAMEWORK

def _v3_load(name):
    """(net, meta) of a v3 model; imports the v3 package's models module (torch) here, lazily"""
    from ...ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import models as _v3m
    import torch
    torch.set_num_threads(1)         # cost lane (coordinator order): single-threaded net forward, as the price table measures it
    return _v3m.load_net(name)

# NN2 (24 Oct, opt-in only: pass_net=<model> whose manifest says kind 'nn2'; ml/nn2, designs A / B, numpy nets). Every other model
# keeps the paths above, unchanged. The NN2 pass: features ml.nn2.features.runtime_channels (scale s = max|d_k|, no q, velocity
# convention from the manifest), booked under the ledger component 'feat' (excluded under nofeat_nobk_arith_v1); the forward
# through Integrator._nn (key nn[NN2:<model>], priced at arithmetic cost by benchmark/group.nn_arith_overrides). The ML-N pass
# rules are on (pass_secant), so Phi-first and the floor rule follow rules_v exactly as for the v3 pass net.
def _is_nn2_model(name):
    """True when models/<name>/manifest.json exists and says kind 'nn2' (ml/nn2/train.py)"""
    import os, json
    p = os.path.join(os.path.dirname(model_path(name)), 'manifest.json')
    if not os.path.exists(p): return False
    with open(p) as fh: return json.load(fh).get('kind') == 'nn2'

def _nn2_load(name, opts, problem):
    """(net, meta) of an NN2 model (ml/nn2/train.load_model: shapes, MACs, channel count, velocity convention checked); refuses the
    combinations under which the net's map is not the one it was trained on"""
    bad = [k for k, v in (('rules_v=legacy_1903709', opts.get('rules_v') == RULES_LEGACY), ('pass_secant=False', opts.get('pass_secant', True) is False),
                          ('anderson', int(opts.get('anderson', 0)) > 0), ('spectral_newton', bool(opts.get('spectral_newton', False))),
                          ('ndot', opts.get('ndot') is not None), (f"L_at={opts.get('L_at')!r}", opts.get('L_at', 'iterate') != 'iterate'),
                          ("Lvar='lagged'", getattr(problem, 'Lvar', 'exact') == 'lagged')) if v]
    if bad: raise ValueError(f'pass_net={name!r} (NN2) cannot be combined with {bad}')
    from ...ml.nn2.train import load_model
    return load_model(name)

PASS_FILL_KEYS = ('delta', 'corr', 'scale', 'bound', 'thr', 'refreshed', 't_pass', 'q_in')   # per-pass fields filled in after the update

class RHEM3(RHEM2):
    """three-step member; see HEM3 above. Options as RHEM2 (solver, E1, est, pred in rational|quintic|ml3, L_at, first_step,
    est_check, pred_fallback)."""
    family = 'ours'; order = 5; nhist = 2
    def _spectral_newton(self, dup, u, h):
        """EXPERIMENT (20 Oct, option spectral_newton; off by default): quasi-Newton on the Picard increment by the frozen-
        coefficient symbol of the pass map, du = F^-1[ F[dup] / (1 - lambda(theta)) ], lambda = z_N (W1 + Wd (z_L + z_N))"""
        from .coefficients import HEM3 as _H
        n = u.size; th = 2 * np.pi * np.arange(n // 2 + 1) / n; dx = getattr(self.p, 'dx', 1.0)
        vel = float(np.mean(np.abs(self.p.a_face(self.hist[-1][0] + h)))) if hasattr(self.p, 'a_face') else float(np.mean(np.abs(u)))
        kap = float(np.mean(self._diffusivity(u))); C = vel * h / dx; D = kap * h / dx ** 2
        F = (2 * np.exp(-2j * th) - 13 * np.exp(-1j * th) + 47 + 27 * np.exp(1j * th) - 3 * np.exp(2j * th)) / 60
        zN = C * (-F * (1 - np.exp(-1j * th))); zL = -4 * D * np.sin(th / 2) ** 2
        pv = lambda c, x: sum(ci * x ** i for i, ci in enumerate(c))
        lam = zN * (pv(_H['EW1'], zL) / pv(_H['E'], zL) + pv(_H['EWd'], zL) / pv(_H['E'], zL) * (zL + zN))
        # cost: rfft + irfft (both 'rfft[n]'); ~45 elementwise ops on n/2 + 1 (complex) points ~ 23 length-n vops (approximate;
        # experiment, off by default); a_face (atomic) when the family has one; |a|, mean, mean(kappa): 3 vops
        if LG.active() is not None:
            LG.charge(f'rfft[n={n}]', 2); _V('vop', n, 26)
            if hasattr(self.p, 'a_face'): LG.charge('a_face')
        return np.fft.irfft(np.fft.rfft(dup) / (1.0 - lam), n=n)
    def _v3_qin(self, it, rate):
        """THE q a v3 N_2 is fed on pass it (Sanaa ruling 28 Oct: ONE function for the net call and the pass record field q_net):
        the pass's rate for k >= 1, else min(1, crate_p) under pass0_q='train', else the last measured secant _q_meas (1e-3 before
        any). The runtime formula of 721cff9d, unchanged; features.pass_channels floors it at 1e-3 (channel and scale s)."""
        return rate if it > 0 else (min(1.0, self.crate_p) if self._pass0_train else getattr(self, '_q_meas', 1e-3))
    def _q_net_record(self, it, rate, q_fed, gate_off):
        """the pass record's q_net (record only), ALWAYS _v3_qin (one path): with the pass's rate when the gate was open (the net ran,
        or plain Phi first accepted the pass), with the gate's own q on a gated-off pass k >= 1 (the secant / ratio it tested, which
        is what the net is fed when the gate opens). q_fed (the value the net was fed, when it ran) must equal it (counted, record only)."""
        if not getattr(self, '_v3_pass', False): return float('nan')
        r = self._gate_q if (gate_off and it > 0 and self._gate is not None and not math.isinf(self._gate)) else rate
        q = float(self._v3_qin(it, r))
        if q_fed is not None and q != float(q_fed): self.n_qnet_mismatch = getattr(self, 'n_qnet_mismatch', 0) + 1
        return q
    def _nn_infer(self, net, x):
        """one forward pass of a v3 (torch) net: counted and timed exactly like Integrator._nn (nNN += 1, t_NN), so w_NN and the
        R13 cost identity hold for v3 nets too"""
        with LG.atomic(LG.net_key(net)):
            t0 = _pc(); out = net.infer(x); self.c.t_NN += _pc() - t0
        self.c.nNN += 1; return out
    def step(self, t, h):
        """RHEM2.step plus: the pass records of a step that rhem2 then rejects (inadmissible state / exception -> sub-step
        fallback) are removed, as rhem2 removes its step records (record_passes: accepted steps only)"""
        prec = self.opts.get('record_passes'); np0 = len(prec) if prec is not None else 0; fb0 = self.c.nsubfb
        rs = self._rs; main = hasattr(self.c, 'start_counts')         # record only (benchmark/run_metrics.RunStats): main steps = after the start
        if main and rs.nnewton_start is None: rs.nnewton_start = self.c.nnewton
        k0, nc0, fbp0, ra0 = self.c.nnewton, rs.n_net_calls_pass, rs.n_passes_subfb, rs.n_refresh_attempt
        nrec = self.opts.get('nn2_recorder')      # NN2 in-loop recorder (ml/nn2/inloop.py; record only, never changes the run): absent -> no-op
        self._att_last = None; self._att_uP = None; self._rej_reason = None; self._fb_reason = None; un_ = self.hist[-1][1]
        try: u = RHEM2.step(self, t, h)
        except BaseException:
            if nrec is not None: nrec.abort_step()
            raise
        finally:
            if main:
                p = (self.c.nnewton - k0) - (rs.n_passes_subfb - fbp0); rs.n_main_steps += 1; rs.n_passes_main += p
                rs.n_refreshes_main += rs.n_refresh_attempt - ra0      # in-pass refreshes of this main step's rHEM3 attempts
                rs.passes_per_step.append(p); rs.net_per_step.append(rs.n_net_calls_pass - nc0)
        if prec is not None and self.c.nsubfb != fb0: del prec[np0:]
        rrec = self.opts.get('record_rejected')      # rejected attempts (30 Oct): recorded whether or not the macro-step was then redone successfully
        if rrec is not None and self.c.nsubfb != fb0:
            a = self._att_last or {}
            rrec.append(dict(t=float(t), h=float(h), nstep=int(self.c.nsteps), nsubfb=int(self.c.nsubfb), un=np.array(un_, copy=True),
                             uP=(np.array(self._att_uP, copy=True) if self._att_uP is not None else np.full(self.n, np.nan)),       # the predictor: L is frozen there (L_at = 'iterate') or at u_n (setup0)
                             u_iter=(np.array(a['u'], copy=True) if a.get('u') is not None else np.full(self.n, np.nan)),           # the iterate of the pass that raised
                             it=int(a.get('it', -1)), nd=float(a.get('nd', np.nan)), rho=float(a.get('rho', np.nan)), attempt=str(a.get('att', '?')),
                             reason=str(self._rej_reason), fb_reason=str(self._fb_reason), L_at=str(self.opts.get('L_at', 'iterate')),
                             # admissibility (30 Oct): separate flags for the frozen state (uP under L_at = 'iterate', u_n otherwise) and the raising iterate;
                             # a rejection with an inadmissible iterate is a loss of physical admissibility, not a failure of the iteration in the intended regime
                             **{f'frozen_{k}': v for k, v in admissibility_flags(self.p, self._att_uP if (self._att_uP is not None and self.opts.get('L_at', 'iterate') != 'un') else un_).items()},
                             **{f'iter_{k}': v for k, v in admissibility_flags(self.p, a['u'] if a.get('u') is not None else np.full(self.n, np.nan)).items()}))
        if nrec is not None:
            if self.c.nsubfb == fb0: nrec.end_step(u, self.e_prev)      # accepted by the corrections (e_prev = this step's e_sharp)
            else: nrec.abort_step()                                     # sub-step fallback: no u* of the recorded attempt
        return u
    def __init__(self, problem, **kw):
        kw.pop('E', None); Integrator.__init__(self, problem, **kw)
        self.Ecoef = HEM3['E']; self.num = HEM3; self.EWom = HEM3['EWom']; self.L_scale = 1.0; self.hermite = True; self.degE = 3
        self.name = 'rHEM3 (Q23)'; self._fc = {}; self.e_prev = None; self.crate = 1.0; self.crate_p = 1.0; self.e_log = []; self.e_check = []
        self.e_raw = None; self.e_floor_val = float('nan'); self.e_floor_active = 0.0; self.n_e_floor = 0; self.n_e_zero = 0   # indicator floor (30 Oct), see _apply_e_floor
        self._att_last = None; self._att_uP = None; self._rej_reason = None     # rejected-attempt record (30 Oct): opts['record_rejected'] = a list, see step()
        # stop_bound (Sanaa, 20 Oct): the correction stop test. 'q' (default, unchanged): rate_k ||du_k|| <= theta e_prev.
        # 'exact': the distance of the accepted iterate to the fixed point, q/(1 - q) ||du_k|| <= theta e_prev, q = min(STOP_QCAP,
        # rate_k). The ONLY change: the same rate_k in both (first pass: min(1, carried rate); then the measured ratio), same
        # theta, floor and 60-pass cap.
        sb = self.opts.get('stop_bound', 'q')
        if sb not in STOP_BOUNDS: raise ValueError(f'stop_bound={sb!r}: one of {STOP_BOUNDS}')
        # rules_v (23 Oct): the global rule set (module top). g6 = the six rules; legacy_1903709 = job 1903709 bit for bit
        rv = self.opts.get('rules_v', RULES_DEFAULT)
        if rv not in RULES_V: raise ValueError(f'rules_v={rv!r}: one of {RULES_V}')
        # _g6: the g6 rules 1, 2, 3, 5, 6 are on (g6 AND g7); _g7: the 24 Oct rules 7a (60-pass cap rejects) and 7b (floor on |D_k|)
        self.rules_v = rv; self._g8 = rv == RULES_G8; self._g7 = rv in (RULES_G7, RULES_G8); self._g6 = rv in (RULES_G6, RULES_G7, RULES_G8)
        self._nan_guard = self._g7; self.rules_tag = rv + ('+' + G7_NAN_GUARD if self._nan_guard else ''); self.n_rate_nonfinite = 0     # g7 NaN guard (module top)
        self._qcap = STOP_QCAP if self._g6 else STOP_QCAP_LEGACY
        self._rs = RunStats()      # record-only run metrics (benchmark/run_metrics.py)
        ps = self.opts.get('pass_stop')
        if ps in PASS_STOPS_RESERVED: raise NotImplementedError(f'pass_stop={ps!r} is reserved (rule under review), not implemented')
        if ps not in STOP_RULES: raise ValueError(f'pass_stop={ps!r}: one of {tuple(STOP_RULES)}')
        self._stop_rule = STOP_RULES[ps]
        if self._stop_rule.validate is not None: self._stop_rule.validate(self.opts)
        self._drop_corr = ps == 'drop_corr'; self._crate_rule = self._stop_rule.post_rate     # names read by fullT's trace
        pf = self.opts.get('pass_floor', 'legacy')
        if pf not in PASS_FLOORS: raise ValueError(f'pass_floor={pf!r}: one of {PASS_FLOORS}')
        if self._g7 and 'pass_floor' in self.opts: raise ValueError(f"pass_floor={pf!r} contradicts rules_v={rv!r} (rule 7b: the floor is tested on the applied |D_k| after the net; no floor option); use rules_v={RULES_G6!r} or {RULES_LEGACY!r}")
        if self._g6 and 'pass_floor' in self.opts and pf != 'net': raise ValueError(f"pass_floor={pf!r} contradicts rules_v={rv!r} (rule 4: floor first in every net arm); use rules_v={RULES_LEGACY!r}")
        self._floor_net = pf == 'net'
        if 'cr_rate' in self.opts: raise ValueError("cr_rate was removed (corrected_rate: the rate test after the net only)")
        p0 = self.opts.get('pass0_q')       # pass0_q='train' (22 Oct): pass-0 net rate input q_in = min(1, crate_p), as the trainer (train.py:63, 67)
        if p0 not in (None, 'train'): raise ValueError(f"pass0_q={p0!r}: None or 'train'")
        self._pass0_train = p0 == 'train'
        pp = self.opts.get('pass_prestop')     # pass_prestop='base' (corrected_rate only): the base test on d_k BEFORE the net; holds -> Phi(u_k), no net
        if pp not in (None, 'base') or (pp is not None and not self._crate_rule): raise ValueError(f"pass_prestop={pp!r}: 'base', with pass_stop='corrected_rate' only")
        self._prestop = pp == 'base'
        g = self.opts.get('pass_gate'); self._gate = None if g is None else float(g)
        if self._gate is not None and not self._stop_rule.gate_ok: raise ValueError(f"pass_gate={g!r} needs pass_stop='drop_corr' or 'corrected_rate' (got {ps!r})")
        # v3 (21 Oct): a pass_net / est_model whose manifest names the v3 framework loads through the v3 package (torch, lazily);
        # every other model keeps the v2 numpy loaders below, unchanged
        self._v3_pass = self._v3_est = False; self._nn2_pass = False
        if self.opts.get('pred') == 'ml-np' or self.opts.get('pass_net'):          # Stage A nets (20 Oct): ML-NP (step 1), ML-N (step 2a)
            if self.opts.get('pred') == 'ml-np':
                from ...ml.models import load_net
                self._ml_np = load_net(model_path(self.opts.get('pred_model', 'np3')))
            if self.opts.get('pass_net'):
                if _is_nn2_model(self.opts['pass_net']): self._ml_pass = _nn2_load(self.opts['pass_net'], self.opts, problem); self._nn2_pass = True   # NN2 (ml/nn2, designs A/B)
                elif _is_v3_model(self.opts['pass_net']): self._ml_pass = _v3_load(self.opts['pass_net']); self._v3_pass = True     # v3 (torch) N_2
                else:
                    from ...ml.models import load_net
                    self._ml_pass = load_net(model_path(self.opts['pass_net']))
        # ML-N stop rules of 21 Oct (secant rate q, Picard-residual stop test, the net's term in the bound): on for a v3 pass net;
        # option pass_secant=True turns them on for a v2 pass net too (default off there: the v2 arms rHEM3-N / -NPN stay bit-identical)
        self._pass_rules = bool(self.opts.get('pass_net')) and bool(self.opts.get('pass_secant', self._v3_pass or self._nn2_pass))   # NN2: always on (pass_secant=False refused in _nn2_load)
        if self._floor_net and not self._pass_rules: raise ValueError("pass_floor='net' needs a pass net under the ML-N pass rules (a v3 pass_net, or pass_secant=True)")
        if self._g6: self._floor_net = self._pass_rules and not self._g7     # rule 4 (g6): floor first in every net arm (ML-N pass rules); g7: off (7b)
        # rule 3: plain Phi tested before the net in every net arm under g6 (legacy: drop_corr's test_before_net or pass_prestop='base')
        self._pre_on = self._pass_rules and (self._stop_rule.test_before_net or self._prestop or self._g6)
        # rule 2: the in-pass refresh is a no-op (identical L, G, d_k) exactly when L is rebuilt at every iterate anyway (L_at
        # 'iterate'), L(u) is a pure function of u (Lvar 'exact') and no Anderson history is reset by it
        self._slow_noop = (self._g6 and self.opts.get('L_at', 'iterate') == 'iterate' and getattr(problem, 'Lvar', 'exact') == 'exact'
                           and int(self.opts.get('anderson', 0)) == 0)
        if self._crate_rule:              # corrected_rate: never a silent no-op, never a mixed update
            if not self._pass_rules: raise ValueError("pass_stop='corrected_rate' needs a pass net under the ML-N pass rules (a v3 pass_net, or pass_secant=True)")
            bad = [k for k, v in (('spectral_newton', self.opts.get('spectral_newton', False)), ('anderson', int(self.opts.get('anderson', 0)) > 0),
                                  ("L_at='adaptive'", self.opts.get('L_at', 'iterate') == 'adaptive'), ('newton_switch', self.opts.get('newton_switch', False))) if v]
            if bad: raise ValueError(f"pass_stop='corrected_rate' cannot be combined with {bad}")
        if self.opts.get('est') == 'ml' or self.opts.get('pred') == 'ml3':
            import pickle as _pk
            from ...ml.models import Dense, Net, Conv1dP
            if self.opts.get('est') == 'ml':
                em = self.opts.get('est_model', 'estimator3')
                if _is_v3_model(em): self._ml_est = _v3_load(em); self._v3_est = True                                          # v3 (torch) N_3
                else:
                    rng = np.random.default_rng(0); net = Net([Dense(9, 16, rng), Dense(16, 16, rng), Dense(16, 1, rng, act='none')])
                    meta = net.load(model_path(em)); self._ml_est = (net, meta)
            if self.opts.get('pred') == 'ml3' or (self.opts.get('pred') == 'auto' and self.opts.get('pred_model')):
                tag = self.opts.get('pred_model', 'tiny2_h3'); path = model_path(f"predictor3_{tag}")
                meta = _pk.load(open(path, 'rb'))['meta']; size = meta.get('arch', 'tiny2'); CH = meta.get('channels'); cin = len(CH); rng = np.random.default_rng(0)
                if size == 'tiny2': net = Net([Conv1dP(cin, 2, 3, rng), Conv1dP(2, 1, 3, rng, act='none')])
                elif size == 'tiny': net = Net([Conv1dP(cin, 3, 3, rng), Conv1dP(3, 1, 3, rng, act='none')])
                elif size == 'small': net = Net([Conv1dP(cin, 4, 3, rng), Conv1dP(4, 4, 3, rng), Conv1dP(4, 1, 3, rng, act='none')])
                elif size == 'small3': net = Net([Conv1dP(cin, 3, 3, rng), Conv1dP(3, 3, 3, rng), Conv1dP(3, 1, 3, rng, act='none')])
                elif size == 'mid': net = Net([Conv1dP(cin, 4, 3, rng), Conv1dP(4, 1, 3, rng, act='none')])
                else: net = _net_from_layers(path, size, meta.get('layers'), cin, rng)      # ML-1d size sweep (s24, s8, ...)
                meta = net.load(path); meta['channels'] = CH; self._ml_pred = (net, meta)
                _check_pred_net(path, net, meta)
        # ML-3 (round 2; OFF by default, ndot=None): Ndot = (J - L) f + f_t at every pass (every residual G) WITHOUT the full
        # tangent J f. L = J_cond at the iterate stays exact (L f is folded into the Horner as before) and f_t stays exact.
        #   ndot='analytic' (arms SANAA5-ndotA, SANAA5-num-ndotA; supervisor default R19, 20 Oct): (J - L) f by the exact discrete
        #       remainder stencil (integrators/sanaa/remainder.py), counted nJrem (own primitive, timed t_Jrem: R13)
        #   ndot='ml' (arm SANAA5-ML-ndot, kept for the record): the bilinear net models/ndot3_<ndot_model>/ (counted nNN, nMAC)
        # Mode per equation (remainder.ndot_mode): 'stencil' (F3, F4, F6 with conv='upw5'); 'zero' (F1/F2: J - L = 0 identically:
        # no tangent at all); 'exact' (F5: global coupling; conv != 'upw5'; an inexact L; L not at the iterate): the original path.
        self._ndot = None; self._ndot_on = False; nd = self.opts.get('ndot')
        if nd is not None:
            if nd not in ('analytic', 'ml'): raise ValueError(f"ndot={nd!r}: 'analytic', 'ml' or None (the default)")
            from .remainder import ndot_mode
            self.ndot_mode = ndot_mode(problem, self.opts.get('L_at', 'iterate')); self._ndot_on = self.ndot_mode != 'exact'
            if self.ndot_mode == 'stencil' and nd == 'ml':
                from ...ml.models import NdotNet
                self._ndot = NdotNet.from_file(self.opts.get('ndot_path') or model_path(f"ndot3_{self.opts.get('ndot_model', 'v1')}"))   # ndot_path: an explicit weights file (tests, evaluation)
    def _apply_e_floor(self, un):
        """Indicator floor (30 Oct, numerics note Sec. 7 / reviewer round 3). self.e_prev holds the RAW indicator e_raw (the norm
        of h E^-1 EW_omega alpha, or the first-step / ML estimate). With opts['e_floor'] = c (a multiplier, None = legacy, no floor):
            e_used = max(e_raw, c * eps_mach * U_scale),   U_scale = max(||u_n||_2, opts['u_ref'] (default 1.0))
        so the tolerance theta e_used of the next step stays positive at u_n = 0 (u_ref > 0 is the reference state scale; the
        fields must be consistently scaled for ||u_n||_2 to be meaningful). Kept separately: e_raw (self.e_raw, record e_raw),
        the floor value (e_floor), whether it was active (e_floor_active) and whether e_raw == 0 (e_zero). e_log keeps e_raw.
        Logarithmic post-processing of e_raw must state its own rule for e_zero == 1 (clip or drop): nothing is clipped here."""
        self.e_raw = float(self.e_prev); self.e_floor_val = float('nan'); self.e_floor_active = 0.0
        if self.e_raw == 0.0: self.n_e_zero += 1
        c = self.opts.get('e_floor')
        if c is None: return
        U = max(float(np.linalg.norm(un)), float(self.opts.get('u_ref', 1.0)))
        self.e_floor_val = float(c) * np.finfo(float).eps * U
        if not (self.e_raw >= self.e_floor_val): self.e_prev = self.e_floor_val; self.e_floor_active = 1.0; self.n_e_floor += 1

    @property
    def _picard_rate(self):
        """the corrections' slow-pass threshold: option picard_rate, else the rule set's default (g6 0.98, legacy 0.5); read at every
        step as before (callers such as the data generators update opts after construction)"""
        return float(self.opts.get('picard_rate', PICARD_RATE_DEFAULT[self.rules_v]))
    def _ndot_eval(self, u, fu, t, L):
        """Ndot(u) = (J - L) f + f_t, f_t exact (counted as before); (J - L) f = 0 (mode 'zero'), the exact remainder stencil
        (ndot='analytic': one nJrem, timed t_Jrem) or the net (ndot='ml': one nNN + its MACs; a non-finite output falls back to
        the exact tangent for that pass, counted as before)."""
        ftu = self._ft(u, t)
        if self.ndot_mode == 'zero': return ftu
        if self.opts['ndot'] == 'analytic':
            import time as _time
            from .remainder import remainder_tangent
            t0 = _time.perf_counter(); r = remainder_tangent(self.p, u, fu, t); self.c.t_Jrem += _time.perf_counter() - t0; self.c.nJrem += 1
            _V('axpy', u.size)                                  # jrem itself is charged in remainder.remainder_tangent
            return r + ftu
        from ...ml.features import ndot_inputs
        net = self._ndot; x, s_out, fmacs = self._feat(ndot_inputs, self.p, u, fu, t, self._diffusivity(u), net.meta['channels'])   # counted nfeat, timed (R13)
        y = self._nn(net, x[None])[0, 0]
        self.c.nMAC += net.macs_per_point() * u.size          # n_MAC = network layers only (the inputs are nfeat)
        r = s_out * y; _V('scale', u.size); _V('vop', u.size)
        if not np.all(np.isfinite(r)): self.ndot_fallbacks = getattr(self, 'ndot_fallbacks', 0) + 1; _V('axpy', u.size, 2); return self._jvp(u, fu, t) + ftu - self._Lv(L, fu)
        _V('axpy', u.size)
        return r + ftu
    def _ndot_record(self, k, u, fu, jv, ftu, L, t, h, theta):
        """one pass of the ML-3 record (record_ndot=True; never counted, never changes the run): the state u^(k), f, L f with
        the L that G used, J f (the tangent, without f_t), f_t, kappa, t, h, dx, e_prev, theta, and whether that L is L(u^(k))
        (1 / 0; -1 for a 'lagged' L, whose L() call would change the run). Target of G: Ndot = Jf + ft - Lf (rhem3.py G)."""
        lv = getattr(self.p, 'Lvar', 'exact'); fresh = -1 if lv == 'lagged' else int(np.array_equal(L, self.p.L(u)))
        return dict(k=k, u=u.copy(), f=fu.copy(), Lf=L @ fu, Jf=jv.copy(), ft=np.array(ftu, dtype=float).copy(), kappa=self._diffusivity(u).copy(), t=float(t), h=float(h),
                    dx=float(getattr(self.p, 'dx', 1.0)), e_prev=float(self.e_prev) if self.e_prev is not None else np.nan, theta=float(theta), Lfresh=fresh)

    def practical_start(self, t0, u0, dt):
        if self.opts.get('start', 'ramp') != 'ramp': raise ValueError(self.opts.get('start'))
        return self._ramp_history(t0, u0, dt, 3)
    def _step_core(self, t, h):
        (tn, un), (tm, um), (tq, uq) = self.hist[-1], self.hist[-2], self.hist[-3]; tn1 = t + h
        self._fc = {k: v for k, v in self._fc.items() if k in (float(tn), float(tm), float(tq))}
        fn, fm, fq = self._fval(un, tn), self._fval(um, tm), self._fval(uq, tq); Jfn = self._Jf_ft(un, tn)
        E, P, EW1, EW0, EWm1, EWm2, EWd = (HEM3[k] for k in ('E', 'P', 'EW1', 'EW0', 'EWm1', 'EWm2', 'EWd'))
        ALPHA, PREDN, PREDND, QUIN, EWOM = ALPHA3, PRED3_N, PRED3_ND, QUINTIC, self.EWom; uniform = True
        w1, w2 = (tn - tm) / h, (tm - tq) / h
        if self.opts.get('varstep', False) and (abs(w1 - 1.0) > 1e-9 or abs(w2 - 1.0) > 1e-9):
            # variable step: the N-weights, the estimate's alpha and EW_omega and the predictors for the actual nodes
            # (E and P are the same Padé (2,3) pair for every ratio: hem3_varstep.py); the learned components, trained on
            # uniform spacing, are not used on such a step (exact estimate, quintic predictor)
            from .varstep import coeffs, ratios_key
            C = coeffs(*ratios_key(w1, w2)); EW1, EW0, EWm1, EWm2, EWd = C['EW1'], C['EW0'], C['EWm1'], C['EWm2'], C['EWd']
            ALPHA, PREDN, PREDND, QUIN, EWOM = C['ALPHA'], C['PRED_N'], C['PRED_ND'], C['QUINTIC'], [C['EWom']]; uniform = False; self.c.nvarstep += 1
        thE1 = self.opts.get('E1', 0.1); theta = thE1 if thE1 is not None else 0.1
        self._retry_start = ''          # record / trace only: the start of this step's rejected-step retry ('uQ' | 'uH' | '' none)
        L_un = self._L(un); S = [None]; S0 = [None]; fb0 = self.c.npredfb; self._pass_buf = []; self._dup_prev = None   # Stage A: per-pass records, previous Picard increment
        self._e_prev_step = self.e_prev; self._crate_start = self.crate_p     # recorded with the passes (e_prev: reset below to the estimate the stop rule uses)
        fform = self.opts.get('fform', True)
        class _D(dict):
            # N-vectors (N_k = f_k - L u_k, Ndot_n = (Jf + f_t)_n - L f_n) formed only when a path needs them (rational predictor, first-step estimate, record)
            def __getitem__(me, k):
                if k in ('Nn', 'Nm', 'Nq', 'Ndn') and not dict.__contains__(me, k):
                    L = dict.__getitem__(me, 'L')
                    me['Nn'] = fn - self._Lv(L, un); me['Nm'] = fm - self._Lv(L, um); me['Nq'] = fq - self._Lv(L, uq); me['Ndn'] = Jfn - self._Lv(L, fn); _V('axpy', self.n, 4)
                return dict.__getitem__(me, k)
        def setup(L):
            self._rs.n_setup += 1                   # record only (run_metrics: m_Einv_setups)
            Xv = lambda v: h * self._Lv(L, v); _opscale(L, self.n); Einv = self.lin.inv_op(E, h * L)
            if fform:
                # r = P(X) u_n + h EW0(X) N_n + h EWm1 N_m + h EWm2 N_q with N_k = f_k - X u_k / h: one Horner of degree 2 (2 L-applications)
                r = self._horner(Xv, self._comb([(P, un, 1.0), (EW0, fn, h), ([0.0] + list(EW0), un, -1.0), (EWm1, fm, h), ([0.0] + list(EWm1), um, -1.0), (EWm2, fq, h), ([0.0] + list(EWm2), uq, -1.0)]))
                return _D(L=L, Xv=Xv, Einv=Einv, r=r)
            Nn, Nm, Nq = fn - self._Lv(L, un), fm - self._Lv(L, um), fq - self._Lv(L, uq); Ndn = Jfn - self._Lv(L, fn); _V('axpy', self.n, 4)
            r = self._horner(Xv, self._comb([(P, un, 1.0), (EW0, Nn, h), (EWm1, Nm, h), (EWm2, Nq, h)]))
            return _D(L=L, Xv=Xv, Einv=Einv, Nn=Nn, Nm=Nm, Nq=Nq, Ndn=Ndn, r=r)
        def setup0():
            if S0[0] is None: S0[0] = setup(L_un)
            return S0[0]
        def itol(kind):
            if not hasattr(self.lin, 'tol'): return
            self.lin.direct = self.e_prev is None
            if self.opts.get('inner_tol', 'fixed') != 'est': self.lin.tol = getattr(self.lin, 'tol_default', self.lin.tol); self.lin.atol = 0.0; return
            if self.e_prev is None: return
            scale = min(self.e_prev, getattr(self, '_last_delta', self.e_prev))
            a = {'pred': self.opts.get('cP', 1.0) * scale, 'corr': self.opts.get('cC', 0.1) * theta * scale}.get(kind, 0.1 * scale)
            self.lin.tol = 1e-13; self.lin.atol = float(a)
        Fbox = [None]
        passes = [] if (self.opts.get('record_ndot') and self.opts.get('record') is not None) else None     # ML-3 records (off by default)
        def G(u):
            with LG.component('pass'): return G_(u)
        def G_(u):
            d = S[0]; L, Xv = d['L'], d['Xv']
            if self._ndot_on:   # ML-3 arm: Ndot = (J - L) f [net] + f_t [exact]; no tangent, and in the f-form no L f term
                fu = self._f(u, tn1); Fbox[0] = fu; Nd = self._ndot_eval(u, fu, tn1, L)
                itol('corr'); _V('axpy', u.size, 2)             # r + Horner; u - E^-1(.)
                if fform: return u - d['Einv'].apply(d['r'] + self._horner(Xv, self._comb([(EW1, fu, h), ([0.0] + list(EW1), u, -1.0), (EWd, Nd, h * h)])))
                Nu = fu - self._Lv(L, u); _V('axpy', u.size)
                return u - d['Einv'].apply(d['r'] + self._horner(Xv, self._comb([(EW1, Nu, h), (EWd, Nd, h * h)])))
            if passes is not None:
                fu = self._f(u, tn1); Fbox[0] = fu; jv = self._jvp(u, fu, tn1); ftu = self._ft(u, tn1); Jfu = jv + ftu; _V('axpy', u.size)
                passes.append(self._ndot_record(len(passes), u, fu, jv, ftu, L, tn1, h, theta))
            else:
                fu = self._f(u, tn1); Fbox[0] = fu; Jfu = self._jvp(u, fu, tn1) + self._ft(u, tn1); _V('axpy', u.size)
            itol('corr'); _V('axpy', u.size, 2)                 # r + Horner; u - E^-1(.)
            if fform:   # h EW1(X) N(u) + h^2 EWd(X) Ndot(u) with N = f - X u / h, Ndot = (Jf + f_t) - X f / h: one Horner of degree 3 (3 L-applications instead of 4)
                return u - d['Einv'].apply(d['r'] + self._horner(Xv, self._comb([(EW1, fu, h), ([0.0] + list(EW1), u, -1.0), (EWd, Jfu, h * h), ([0.0] + list(EWd), fu, -h)])))
            Nu = fu - self._Lv(L, u); Ndu = Jfu - self._Lv(L, fu); _V('axpy', u.size, 2)
            return u - d['Einv'].apply(d['r'] + self._horner(Xv, self._comb([(EW1, Nu, h), (EWd, Ndu, h * h)])))
        def jmv(u, v):
            d = S[0]; L, Xv = d['L'], d['Xv']
            Jv = self._jvp(u, v, tn1); terms = [(EW1, Jv - self._Lv(L, v), h)]
            Ndv = self._jvp(u, Jv, tn1) - self._Lv(L, Jv); _V('axpy', v.size, 3)   # J v - L v; Ndv; v - E^-1(.)
            if hasattr(self.p, 'hvp'):
                f0 = Fbox[0] if Fbox[0] is not None else self._f(u, tn1); self.c.nJ += 1; _t0 = _pc(); Ndv = Ndv + self.p.hvp(u, v, f0, tn1); _V('axpy', v.size)
                if hasattr(self.c, 't_J'): self.c.t_J += _pc() - _t0       # v3 timer; Counters here has no t_J (dormant: no equation defines hvp)
            terms.append((EWd, Ndv, h * h))
            if hasattr(self.lin, 'tol'): self.lin.direct = True
            return v - d['Einv'].apply(self._horner(Xv, self._comb(terms)))
        Jg = None
        # ---- predictor ----
        def rational_pred():
            with LG.component('pred'): return rational_pred_()
        def rational_pred_():
            d = setup0(); S[0] = d
            NP = self._comb([([PREDN[0]], d['Nq'], 1.0), ([PREDN[1]], d['Nm'], 1.0), ([PREDN[2]], d['Nn'], 1.0), ([PREDN[3]], d['Ndn'], h)])[0]
            hNdP = self._comb([([PREDND[0]], d['Nq'], 1.0), ([PREDND[1]], d['Nm'], 1.0), ([PREDND[2]], d['Nn'], 1.0), ([PREDND[3]], d['Ndn'], h)])[0]
            if self.opts.get('pred') == 'ml-np' and uniform:
                # ML-NP (Stage A, step 1): the net corrects the cubic extrapolations of N and h Ndot; the E^-1 action below is unchanged
                from ...ml.features import np_channels, _velocity_field
                net, meta = self._ml_np
                ch, NPc, hNdPc, sN = self._feat(lambda: np_channels(d['Nq'], d['Nm'], d['Nn'], h * d['Ndn'], self._diffusivity(un), _velocity_field(self.p, tn1, self.n), h, getattr(self.p, 'dx', 1.0), meta.get('consts')))   # whole build timed (t_feat)
                out = self._nn(net, ch[None, :, :])[0]; self.c.nMAC += meta['macs_per_point'] * self.n
                NP = NP + sN * out[0]; hNdP = hNdP + sN * out[1]; _V('axpy', self.n, 2)
            itol('pred'); _V('axpy', self.n)                    # r + Horner
            return d['Einv'].apply(d['r'] + self._horner(d['Xv'], self._comb([(EW1, NP, h), (EWd, hNdP, h)])))
        pmode = self.opts.get('pred', 'rational')
        if pmode == 'auto': pmode = self._auto_choice()
        if self.e_prev is None or thE1 is None: pmode = 'rational'
        if pmode == 'ml3' and getattr(self, '_ml_off', 0) > 0: self._ml_off -= 1; pmode = 'rational'; self.c.nmloff += 1
        if pmode == 'ml3' and not uniform: pmode = 'quintic'
        free_pred = pmode in ('quintic', 'ml3')
        _pd_ = _push('pred'); _V('axpy', self.n, 5); _V('scale', self.n)     # uQ: 6 weighted levels
        uQ = QUIN[0] * uq + QUIN[1] * h * fq + QUIN[2] * um + QUIN[3] * h * fm + QUIN[4] * un + QUIN[5] * h * fn
        # pred_given (ML-1e tight-target regeneration only; default None = production path unchanged): the corrections start
        # from this given state (a record's stored predictor uP, already guarded in production), not from a predictor
        pgiven = self.opts.get('pred_given')
        if pgiven is not None: uP = np.array(pgiven, dtype=float); free_pred = False; _V('vop', self.n)
        elif pmode == 'quintic': uP = uQ
        elif pmode == 'ml3':
            from ...ml.features import pred_channels3, pred_inputs3, convection_speed, REG_FEATURES
            net, meta = self._ml_pred
            if meta.get('features') == REG_FEATURES:     # ML-1c: the whole build (speed incl. F5's velocity, channels) = ONE measured feature construction (nfeat, t_feat -> w_feat)
                ch, sQ = self._feat(lambda: pred_inputs3(uq, um, un, fq, fm, fn, h, self._diffusivity(un), getattr(self.p, 'dx', 1.0), meta=meta,
                                                         speed=convection_speed(self.p, un, tn), e_prev=self.e_prev))
            else: ch, sQ = self._feat(pred_channels3, uq, um, un, fq, fm, fn, h, self._diffusivity(un), getattr(self.p, 'dx', 1.0))
            if self.opts.get('feat_probe') is not None: self.opts['feat_probe'].append(dict(t=float(tn), h=float(h), ch=ch[meta['channels']].copy()))   # test hook (off by default)
            self.c.nMAC += meta['macs_per_point'] * self.n
            uP = uQ + sQ * self._nn(net, ch[meta['channels']][None, :, :])[0, 0]
            _V('vop', self.n, len(meta['channels'])); _V('axpy', self.n)    # channel selection (copy); uQ + sQ net
        else: uP = rational_pred()
        def guard(v):
            with _bk():                    # the predictor guard (admissible test, 2 axpy + 3 norm): bookkeeping
                if not _admissible(self.p, v): return True
                _V('axpy', self.n, 2); _V('norm', self.n, 3)
                return np.linalg.norm(v - un) > 3.0 * np.linalg.norm(un - um) + 0.5 * np.linalg.norm(un)
        fb_ok = self.opts.get('pred_fallback', True)        # False (19 Oct, 'ML only' arm): no rational fallback, no ML-off window
        if guard(uP) and free_pred and fb_ok: uP = rational_pred(); self.c.npredfb += 1; free_pred = False
        if pgiven is None and guard(uP):
            with _bk():
                _V('axpy', self.n)
                with LG.atomic('admissible'): uP = self._guess(2 * un - um, un)
            self.c.npredguard += 1
        _pop(_pd_)
        uP0 = uP; self._att_uP = uP
        # ---- first step: embedded estimate at the predictor ----
        first_est = False
        if self.e_prev is None and thE1 is not None and self.opts.get('first_step', 'estimate') == 'estimate' and np.all(np.isfinite(uP)):
            d = S[0] if S[0] is not None else setup0(); S[0] = d; L = d['L']
            with _bk():                    # the first-step estimate: bookkeeping
                fP = self._f(uP, tn1); NP_ = fP - self._Lv(L, uP); NdP_ = self._jvp(uP, fP, tn1) + self._ft(uP, tn1) - self._Lv(L, fP)
                aP = ALPHA[0] * d['Nq'] + ALPHA[1] * d['Nm'] + ALPHA[2] * d['Nn'] + ALPHA[3] * h * d['Ndn'] + ALPHA[4] * NP_ + ALPHA[5] * h * NdP_
                _V('axpy', self.n, 8); _V('scale', self.n, 2); _V('norm', self.n)   # NP_, NdP_ (2), aP (5 + 1 scale); h E^-1(.), its norm
                if hasattr(self.lin, 'tol'): self.lin.direct = False; self.lin.tol = 1e-3; self.lin.atol = 0.0
                self.e_prev = float(np.linalg.norm(h * d['Einv'].apply(self._horner(d['Xv'], self._comb([(EWOM, aP, 1.0)]))))); self.c.nfirstest += 1; first_est = True; self._apply_e_floor(un)
        use_stop = thE1 is not None and self.e_prev is not None
        if self.e_prev is not None: self._e_prev_step = self.e_prev       # first step: the estimate at the predictor is the one the stop rule uses
        kw = dict(tol=self.opts.get('newton_tol', 1e-9), counters=self.c, precond=None, jmv=jmv, chord_at=None, fixed_iters=self.opts.get('corrections'), stop_fn=None, trace=[])
        picard_rate = self._picard_rate; solver = self.opts.get('solver', 'hybrid')      # read at every step (opts may be updated after construction)
        stop = {}      # RECORD-ONLY diagnostics of the stop (R19, 19 Oct night): written into the step record, never read by the scheme
        sbound = self.opts.get('stop_bound', 'q'); qcap = self._qcap; rs = self._rs; att = ['main']     # att: the attempt kind (record only)
        wd = [False]       # g8 rule 8: the net withdrawn for the rest of THIS step (every attempt of it); never set under g7 / g6 / legacy
        nrec = self.opts.get('nn2_recorder')     # NN2 in-loop recorder (record only; absent -> every nrec line below is skipped)
        def corrections(uP, fb_on_switch=False):
            stop.clear(); rs.begin(att[0])
            if nrec is not None: nrec.begin_step(un, um, uq, tn, h, tm, tq, fn, fm, fq, Jfn, dict(E=E, P=P, EW1=EW1, EW0=EW0, EWm1=EWm1, EWm2=EWm2, EWd=EWd))
            # Stage A data lane: the passes of an abandoned attempt (other L, other start) are not paired with this attempt's u*
            # (v3 merge, 21 Oct: reset on EVERY attempt while passes are recorded, not only in tight mode; record content only)
            tmode = self.opts.get('pass_tight') is not None and self.opts.get('record_passes') is not None
            if self.opts.get('record_passes') is not None: self._pass_buf = []
            if tmode: self._tight_res = np.nan
            if not use_stop or solver == 'newton': u_ = newton(G, Jg, uP, self.lin, **kw)[0]; rs.stop('other', None); return u_
            d = S[0]; L = d['L']; u = uP.copy(); nu = 1.0 + np.linalg.norm(u); _V('vop', u.size); _B('norm', u.size); g = G(u); nd_prev = 0.0; mode = 'picard'; self.lin.begin_newton(Jg, None, jmv)
            refreshed = 0; slow = 0; m_and = int(self.opts.get('anderson', 0)); AR, AF, r_prev, F_prev = [], [], None, None     # slow: rule-2 slow passes of this attempt
            crate_post = self._crate_rule and self._pass_rules     # corrected_rate: the rate test after the net, on Phi^ (below)
            rule = self._stop_rule.fn; q_hist = []; c_prev = None; nc_prev = 0.0; ntol = kw['tol'] * nu; rstate = {}     # the stop rule (STOP_RULES), its rate history, c_{k-1}, |c_{k-1}|, its state
            preq = self._stop_rule.prestop_q
            fl_on = self._floor_net and self._pass_rules and self.opts.get('pass_tight') is None and not getattr(self, '_no_prestop', False)     # pass_floor='net' (test before the net); _no_prestop: test / price-capture hook only
            def _fin(x, what):
                # g7 NaN guard (module top): a non-finite rate / norm rejects the attempt before any comparison or carried-rate update reads it
                if self._nan_guard and not math.isfinite(float(x)):
                    self.n_rate_nonfinite += 1; self._fb_reason = ('rate_nonfinite', it, what); rs.reject('other')
                    raise RuntimeError(f'non-finite pass quantity {what} on pass {it} ({G7_NAN_GUARD})')
            for it in range(60):
                self.c.nnewton += 1
                self._att_last = dict(u=u, it=it, nd=float(nd_prev), rho=math.nan, att=att[0])     # rejected-attempt record (30 Oct): the pass's iterate
                if nrec is not None: n2_dp = None if it == 0 else self._dup_prev; n2_Dp = None if it == 0 else self._du_prev   # d_{k-1}, D_{k-1} before this pass overwrites them
                if mode == 'picard':
                    dup = -g; ndp = np.linalg.norm(dup); rho = (ndp / nd_prev if nd_prev > 0 else 0.0) if it > 0 else 0.0
                    self._att_last.update(nd=float(ndp), rho=float(rho))
                    _fin(ndp, '|d_k|')
                    # rho = |d_k| / nd_prev runs along the APPLIED (net-corrected) iterates: it is not the Phi-secant, and a bad net pass can trip it
                    if crate_post: rho = 0.0          # corrected_rate: this pass's rate test runs after the net, on |D_k| / |D_{k-1}| (below)
                    phi_secant = math.nan             # trace / record only: the Phi-secant the scheme formed on this pass (NaN: none)
                    # pass_floor='net': a floor pass (|d_k| <= tol nu) runs no net; under corrected_rate its rate test is base's, here
                    if fl_on and crate_post and it > 0 and ndp <= ntol: rho = ndp / nd_prev if nd_prev > 0 else 0.0
                    gate_off = False; ref0 = refreshed; gsec = None
                    if self._gate is not None and mode == 'picard':
                        # pass_gate: the decision BEFORE the rate test, on the latest Phi-secant (pass 0: the net's carried rate; after a
                        # gated-off pass the secant IS |d_k| / |D_{k-1}|); +-inf: a constant decision, no secant formed
                        if it == 0: gq = float(getattr(self, '_q_meas', 1e-3))
                        elif math.isinf(self._gate): gq = float('nan')
                        elif getattr(self, '_gate_prev_off', False): gq = float(ndp / self._last_delta) if self._last_delta > 0 else 1.0
                        else:
                            dl = self._du_prev; gq = gsec = min(float(np.linalg.norm(dup - self._dup_prev + dl) / max(np.linalg.norm(dl), 1e-300)), 1.0)
                            _B('axpy', u.size, 2); _B('norm', u.size, 2)
                        if not math.isinf(self._gate): _fin(gq, 'gate secant')
                        self._gate_q = gq; self._gate_on = (self._gate < 0) if math.isinf(self._gate) else (gq > self._gate); gate_off = not self._gate_on
                        # a gated-off pass is a BASE pass: rate test and refresh condition on the applied |D_{k-1}| (= base's nd_prev)
                        if gate_off and it > 0: rho = ndp / self._last_delta if self._last_delta > 0 else 0.0
                    if wd[0]:      # g8 rule 8: net withdrawn for the rest of the step -> a plain-Phi pass, base's rate test (as gated off)
                        gate_off = True; rho = (ndp / self._last_delta if self._last_delta > 0 else 0.0) if it > 0 else 0.0
                    _V('scale', u.size); _B('norm', u.size)
                    _fin(rho, 'rho')
                    if (self._g8 and not wd[0] and not gate_off and it > 0 and self.opts.get('pass_net') and solver == 'hybrid' and rho > picard_rate
                            and ((fb_on_switch and rho > max(picard_rate, 2.0 * self.crate_p)) or rho > 1.0
                                 or (self._slow_noop and slow >= self.opts.get('max_refresh', 3)))):
                        # g8 rule 8 (pre-net rate test): this pass would reject the attempt; withdraw the net when plain Phi still
                        # contracts on it, q_Phi = |d_k - d_{k-1} + D_{k-1}| / |D_{k-1}| < picard_rate (the ML-N secant, formed here)
                        dl = self._du_prev; qw = float(np.linalg.norm(dup - self._dup_prev + dl) / max(np.linalg.norm(dl), 1e-300))
                        _B('axpy', u.size, 2); _B('norm', u.size, 2); _fin(qw, 'g8 withdrawal secant')
                        if qw < picard_rate:
                            rs.on_rate(rho, picard_rate); wd[0] = True; rs.n_net_withdrawn += 1
                            self._fb_reason = ('net_withdrawn', it, float(rho), qw, 'pre-net'); gate_off = True; rho = 0.0   # this pass: plain Phi(u_k)
                    if solver == 'hybrid' and rho > picard_rate:
                        if tmode and nd_prev <= 1e3 * self.opts['pass_tight'] * nu:
                            # data lane: a rate test failing within 1e3 x pass_tight of the fixed point is round-off, not divergence:
                            # the iterate is u* (its residual is recorded as ustar_res); production runs never take this branch
                            self._tight_res = nd_prev / nu; rs.stop('other', it); return u
                        # fallback to the rational predictor only when the iteration is clearly worse than its usual contraction
                        # (a slow rate that the carried rate already shows is the iteration's, not the predictor's)
                        rs.on_rate(rho, picard_rate)
                        if fb_on_switch and rho > max(picard_rate, 2.0 * self.crate_p): self._fb_reason = ('rate', it, rho); raise _PredFallback()
                        if self._g6 and rho > 1.0: rs.reject('rate_gt1'); raise RuntimeError('pass rate > 1 (rule 6)')     # rule 6: no slow-pass allowance
                        if self._slow_noop:
                            # rule 2: the refresh would rebuild the same L at the same u (no-op): count the slow pass, recompute nothing
                            if slow >= self.opts.get('max_refresh', 3): rs.reject('slow_cap'); raise RuntimeError('corrections do not contract')
                            slow += 1
                        elif self.opts.get('L_at', 'iterate') in ('iterate', 'adaptive') and refreshed < self.opts.get('max_refresh', 3) and (ndp < (self._last_delta if gate_off else nd_prev) * 4 or refreshed == 0):
                            # quasi-Newton: with L = J(u) at the current iterate the functional iteration contracts again
                            # (for conduction J - L is then only the source part); the functional path stays action-only
                            refreshed += 1; self.c.nLrefresh += 1; S[0] = setup(self._L(u)); L = S[0]['L']; g = G(u); dup = -g; ndp = np.linalg.norm(dup); AR, AF, r_prev, F_prev = [], [], None, None; rs.n_refresh_attempt += 1
                            _V('scale', u.size); _B('norm', u.size)
                        elif not self.opts.get('newton_switch', False): rs.reject('slow_cap'); raise RuntimeError('corrections do not contract')     # production: rejected step -> substep fallback
                        else:
                            mode = 'newton'; self.c.nswitch += 1
                if mode == 'picard':
                    du = dup; self.c.npicard += 0 if (crate_post and it > 0) else 1; rate = min(1.0, self.crate_p) if it == 0 else (np.linalg.norm(du) / nd_prev if nd_prev > 0 else 1.0)
                    if it > 0 and nd_prev > 0: _B('norm', u.size)
                    if gate_off and it > 0: rate = np.linalg.norm(du) / self._last_delta if self._last_delta > 0 else 1.0     # base's rate
                    _fin(rate, 'rate')
                    if gsec is not None and refreshed == ref0:      # the gate's secant, already formed (and charged): not formed twice
                        phi_secant = gsec
                        if gate_off: self._q_meas = gsec
                        else: rate = gsec; self._q_meas = rate
                    elif self._pass_rules and it > 0 and not (self._gate is not None and (gate_off or getattr(self, '_gate_prev_off', False))):
                        # ML-N (21 Oct): secant estimate of |Phi'| along the applied update, dup_k - dup_{k-1} = (Phi' - I) delta_{k-1}:
                        # q = |dup_k - dup_{k-1} + delta_{k-1}| / |delta_{k-1}|; equals the residual ratio for a pure Picard update and is
                        # the exact Phi-secant along the applied step, so the net does not enter it (checked algebraically, 22 Oct audit). The
                        # earlier claim 'residual ratio under the net: F3 stopped 2x early, error 20x' is UNRECORDED (sources: a6643741 and the
                        # uncommitted DECISIONS.md:90, no error factor given); see docs/INCIDENT_LOG.md 2026-10-22
                        dl = self._du_prev; rate = float(np.linalg.norm(dup - self._dup_prev + dl) / max(np.linalg.norm(dl), 1e-300)); rate = min(rate, 1.0)
                        _B('axpy', u.size, 2); _B('norm', u.size, 2)
                        _fin(rate, 'secant')
                        self._q_meas = rate; phi_secant = rate
                    elif self._gate is not None and self._pass_rules and it > 0:
                        self._q_meas = min(float(rate), 1.0)     # this or the previous pass gated off: the secant IS the residual ratio, as base computes it
                        if getattr(self, '_gate_prev_off', False): phi_secant = self._q_meas     # previous update pure Picard: the ratio is the Phi-secant
                    if self.opts.get('record_passes') is not None:
                        # per-pass record (data lane): the iterate, the Picard increment, the previous increment, the rate; the applied update,
                        # the net's correction and scale, the bound, the threshold, the refresh flag and the pass wall time are filled in below; u* at the end of the step
                        self._pass_buf.append(dict(t=float(tn), k=it, u=u.copy(), dup=dup.copy(), dup_prev=(None if it == 0 else self._pass_buf[-1]['dup']), rate=float(rate), t_pass0=_pc()))
                    pre_stop = False; self._rerun_reused = False; floor_pre = False; q_fed = None     # q_fed (record only): the q the v3 net was fed on this pass
                    for _run in (0, 1):            # one pass of the net; corrected_rate may run it ONCE more after an in-pass refresh
                        sc = 0.0; corr = None; q_in = float('nan')     # q_in (record only): the rate fed to the net at this pass; NaN without a net
                        gate_open = not gate_off      # pass_gate: decided at the top of the pass (record: _gate_q, _gate_on)
                        if gate_off: self._net_corr = 0.0
                        # test before the net (drop_corr, incl. every gated arm; corrected_rate with pass_prestop='base'): when the BASE test
                        # fac(q_Phi) |d_k| <= theta e_prev already holds, the step stops with Phi(u_k) = u_k + d_k: no net call, no features, no
                        # charge. For drop_corr the result is bit-identical to calling the net and dropping c_k (only cheaper)
                        # (rule 3, g6: in every net arm; legacy: drop_corr / pass_prestop only -- self._pre_on)
                        if (_run == 0 and gate_open and self._pre_on and self.opts.get('pass_tight') is None
                                and not getattr(self, '_no_prestop', False) and stop_factor(rate if preq is None else preq(rate, it, rstate, self.opts), sbound, qcap) * ndp <= theta * self.e_prev):   # _no_prestop: test hook only
                            pre_stop = True; gate_open = False; self._net_corr = 0.0
                        # pass_floor='net': |d_k| <= tol nu (after any refresh at the top) -> no net on this pass; Phi(u_k) is applied and the
                        # floor accepts it below. Only before the first evaluation of the pass (a post-net refresh re-runs the net as before)
                        if _run == 0 and fl_on and gate_open and ndp <= ntol: floor_pre = True; gate_open = False; self._net_corr = 0.0
                        if self.opts.get('pass_net') and gate_open:
                            # ML-N (Stage A, step 2a): the net corrects the Picard increment towards the Newton correction (I - Phi')^-1 dup
                            net, meta = self._ml_pass
                            if self._nn2_pass:
                                # NN2 (ml/nn2): design A (fixed map) / B (+ the secant of the previous applied update); s = max|d_k| (no q)
                                from ...ml.nn2.features import runtime_channels as _nn2_ch
                                n2p = it > 0
                                ch, sc = self._feat(lambda: _nn2_ch(meta, self.p, u, dup, un, self._diffusivity(u), tn1, h, getattr(self.p, 'dx', 1.0),
                                                                    D_prev=(self._du_prev if n2p else None), d_prev=(self._dup_prev if n2p else None)))   # whole build in 'feat'
                                corr = sc * self._nn(net, ch[None, :, :])[0, 0]; _V('scale', u.size)
                            elif self._v3_pass:
                                # v3 N_2 (features A-N.2, 9 channels, target scale s = max(q, 1e-3) max|dup|): q = the secant rate on this pass,
                                # else the LAST MEASURED rate of the run (the carried crate_p is the stop rule's conservative value); none yet -> floor
                                from ...ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.features import pass_channels as _pc_v3, velocity_field as _vf_v3
                                qin = self._v3_qin(it, rate); q_in = max(float(qin), 1e-3); q_fed = float(qin)     # the q of the channels and of s (features.pass_channels floors at 1e-3)
                                if it == 0: self._q_in_pass0_source = 'train: min(1, crate_p)' if self._pass0_train else ('carried secant _q_meas' if hasattr(self, '_q_meas') else 'floor 1e-3')
                                ch, sc = self._feat(lambda: _pc_v3(dup, (None if it == 0 else self._dup_prev), u, un, self._diffusivity(u), _vf_v3(self.p, tn1, self.n), h, getattr(self.p, 'dx', 1.0), meta.get('consts'), rate=qin))   # whole build timed (t_feat)
                                corr = sc * self._nn_infer(net, ch)[0]; _V('scale', u.size)
                            else:
                                from ...ml.features import pass_channels, _velocity_field
                                ch, sc = self._feat(lambda: pass_channels(dup, (None if it == 0 else self._dup_prev), u, un, self._diffusivity(u), _velocity_field(self.p, tn1, self.n), h, getattr(self.p, 'dx', 1.0), meta.get('consts')))   # whole build timed
                                corr = sc * self._nn(net, ch[None, :, :])[0, 0]; q_in = float(rate); _V('scale', u.size)     # v2 net: no rate input; the rate this pass used
                            du = dup + corr; self._net_corr = float(np.linalg.norm(corr)); self.c.nMAC += meta['macs_per_point'] * self.n
                            _V('axpy', u.size); _B('norm', u.size)
                        # no post-net rate test when no net ran on the pass (gated off / floor pass: base's rate test ran at the top)
                        if pre_stop or gate_off or floor_pre or not (crate_post and it > 0 and _run == 0): break
                        # corrected_rate: fixed-point iteration on Phi^ = Phi + NN; same a-posteriori test as base, applied to Phi^: the rate
                        # test on D_k = Phi^(u_k) - u_k = d_k + c_k, rho_D = |D_k| / |D_{k-1}| (the net call is part of evaluating Phi^, as base pays Phi)
                        rhoD = float(np.linalg.norm(du)) / nd_prev if nd_prev > 0 else 0.0; _B('norm', u.size)
                        _fin(rhoD, 'q_D post-net')
                        if not (solver == 'hybrid' and rhoD > picard_rate): break
                        if (self._g8 and not wd[0] and np.isfinite(phi_secant) and phi_secant < picard_rate
                                and ((fb_on_switch and rhoD > max(picard_rate, 2.0 * self.crate_p)) or rhoD > 1.0
                                     or (self._slow_noop and slow >= self.opts.get('max_refresh', 3)))):
                            # g8 rule 8 (post-net rate test): this pass would reject the attempt while plain Phi contracts on it
                            # (q_Phi = this pass's Phi-secant < picard_rate): drop c_k, apply plain Phi(u_k), net withdrawn for the step
                            rs.on_rate(rhoD, picard_rate); wd[0] = True; rs.n_net_withdrawn += 1
                            self._fb_reason = ('net_withdrawn', it, float(rhoD), float(phi_secant), 'post-net')
                            du = dup; corr = None; self._net_corr = 0.0; gate_off = True; break
                        rs.on_rate(rhoD, picard_rate)
                        if fb_on_switch and rhoD > max(picard_rate, 2.0 * self.crate_p): self._fb_reason = ('rate', it, rhoD); raise _PredFallback()
                        if self._g6 and rhoD > 1.0: rs.reject('rate_gt1'); raise RuntimeError('pass rate > 1 (rule 6)')     # rule 6 on the post-net rate
                        if self._slow_noop:          # rule 2 (post-net rate): count the slow pass; the old refresh found d_k unchanged -> c_k reused
                            if slow >= self.opts.get('max_refresh', 3): rs.reject('slow_cap'); raise RuntimeError('corrections do not contract')
                            slow += 1; break
                        if self.opts.get('L_at', 'iterate') in ('iterate', 'adaptive') and refreshed < self.opts.get('max_refresh', 3) and (rhoD < 4 or refreshed == 0):
                            # base's in-pass refresh (L = J(u) at the iterate, G again at the same u_k), then Phi^ again: the net re-runs at u_k
                            # (charged; counted in n_refresh_net_rerun), no second rate test, the same pass k (nnewton / npicard counted once)
                            dup0 = dup
                            refreshed += 1; self.c.nLrefresh += 1; S[0] = setup(self._L(u)); L = S[0]['L']; g = G(u); dup = -g; ndp = np.linalg.norm(dup); AR, AF, r_prev, F_prev = [], [], None, None; rs.n_refresh_attempt += 1
                            _V('scale', u.size); _B('norm', u.size)
                            if np.array_equal(dup, dup0):    # the net input is unchanged -> its output too: c_k reused, no re-run, no re-count
                                self._rerun_reused = True; break
                            du = dup; self.c.n_refresh_net_rerun += 1
                            dl = self._du_prev; rate = float(np.linalg.norm(dup - self._dup_prev + dl) / max(np.linalg.norm(dl), 1e-300)); rate = min(rate, 1.0)
                            _B('axpy', u.size, 2); _B('norm', u.size, 2); _fin(rate, 'secant after refresh'); self._q_meas = rate; phi_secant = rate
                            continue
                        rs.reject('slow_cap'); raise RuntimeError('corrections do not contract')     # newton_switch is refused with corrected_rate at construction
                    if crate_post and it > 0: self.c.npicard += 1     # base's convention: a pass counts once its rate test has passed (a failed one stays charged in the ledger)
                    self._dup_prev = dup
                    if self._gate is not None: self._gate_prev_off = corr is None
                    if self.opts.get('spectral_newton', False):
                        # EXPERIMENT (20 Oct, off by default): quasi-Newton on the Picard increment by the frozen-coefficient symbol of the pass map
                        du = self._spectral_newton(dup, u, h)
                    if m_and > 0:                   # Anderson(m) mixing of the functional iteration (vector operations only, no extra actions)
                        r_k = dup; F_k = u + dup; _V('axpy', u.size)
                        if r_prev is not None:
                            AR.append(r_k - r_prev); AF.append(F_k - F_prev); AR, AF = AR[-m_and:], AF[-m_and:]
                            # cost: 2 differences; stack copies of AR, AF (m vops each); lstsq on the n x m system (own key
                            # lstsq[n=N,m=M], atomic); AF^T gam = m axpy; F_k - (.); isfinite; u_new - u
                            ma = len(AR); _V('axpy', u.size, 2 + ma + 1); _V('vop', u.size, 2 * ma + 1)
                            with LG.atomic(f'lstsq[n={u.size},m={ma}]'): gam = np.linalg.lstsq(np.array(AR).T, r_k, rcond=None)[0]
                            u_new = F_k - np.array(AF).T @ gam
                            if np.all(np.isfinite(u_new)): du = u_new - u; _V('axpy', u.size)
                        r_prev, F_prev = r_k, F_k
                else:
                    du = self.lin.newton_solve(G, Jg, u, g, None, jmv, None); rate = min(1.0, self.crate) if it == 0 else (np.linalg.norm(du) / nd_prev if nd_prev > 0 else 1.0)
                    if it > 0 and nd_prev > 0: _B('norm', u.size)
                    _fin(rate, 'newton rate')
                D_prev = self._last_delta if it > 0 else 0.0     # |D_{k-1}| (trace / record only: D_rate below)
                u_k = u; u = u + du; nd = np.linalg.norm(du); self._last_delta = nd; _V('axpy', u.size); _B('norm', u.size); _B('vop', u.size)   # update, its norm, isfinite
                if mode == 'picard': self._du_prev = du          # the APPLIED update (after net / spectral / Anderson): the secant's delta_{k-1}
                if self.opts.get('pass_trace') is not None: self.opts['pass_trace'].append((float(tn), it, mode, float(rate), float(nd), float(theta * self.e_prev), refreshed))   # Stage A evaluation (off by default)
                _fin(nd, '|D_k|')
                # ML-N stop rules (21 Oct; self._pass_rules): the bound is fac(q) |d_k| + |c_k|, d_k = Phi(u_k) - u_k the PICARD residual,
                # q the Phi-secant; |c_k| is added in full by the triangle inequality (e_{k+1} = (Phi(u_k) - u*) + c_k), so the test is never
                # looser than base and strictly harder on pass 0; pass_stop='drop_corr' is the zero-penalty counterfactual; 'corrected_rate'
                # rate and bound on the FULL update D_k = d_k + c_k. The fallback rate rho (top of the pass) is measured along the
                # net-corrected iterates. The rule itself: STOP_RULES[pass_stop] (module top), one pure function of StopIn
                v3r = mode == 'picard' and self._pass_rules
                st = rule(StopIn(it, v3r, dup, du, corr, c_prev, ndp, nd, self._net_corr if v3r else 0.0, nd_prev, rate, q_hist, self.crate_p,
                                 theta, self.e_prev, sbound, self.opts.get('pass_tight') is not None, rstate, self.opts, qcap, D_prev, nc_prev if v3r else 0.0))
                srate, fac, nd_t, bound, stop_info = st.srate, st.fac, st.nd_t, st.bound, st.info     # names read by fullT's trace (frame locals)
                _fin(srate, 'stop rate'); _fin(nd_t, 'stop norm')
                if it == 1 and st.q_carry is not None: _fin(st.q_carry, 'carried rate')
                # trace / record only (never read by the scheme): the Phi-secant formed on this pass (NaN: none) and the applied-update
                # ratio |D_k| / |D_{k-1}| (NaN on pass 0); under corrected_rate srate IS D_rate, under the ML-N rules srate is the secant
                D_rate = float(nd / D_prev) if (it > 0 and D_prev > 0) else math.nan
                if mode != 'picard': phi_secant = math.nan
                skip = '' if mode != 'picard' else ('phi_first' if pre_stop else ('floor_first' if floor_pre else ('gate' if gate_off else '')))   # record / trace: which skip fired
                # record only (run metrics): off the ML-N pass rules a Picard pass's applied-update ratio q_D = |D_k| / |D_{k-1}| (base:
                # D = d, so q_D = |d_k| / |d_{k-1}|); on a pure Picard update (no net, no Anderson / spectral step) it IS the Phi-secant
                q_D_rec = D_rate if (v3r or mode == 'picard') else math.nan
                q_phi_rec = phi_secant if v3r else (D_rate if (mode == 'picard' and corr is None and du is dup) else math.nan)
                rs.on_pass(mode == 'picard' and corr is not None, skip, q_phi_rec, q_D_rec, it)
                if nrec is not None and mode == 'picard':     # NN2 recorder: the pass as production saw it (c_k dropped by the rule: flagged, not applied)
                    nrec.on_pass(u_k, dup, n2_Dp, n2_dp, corr is not None, corr, bool(st.accept_phi and corr is not None))
                # the floor test (pass_floor): 'legacy' nd_t <= tol nu; 'net' only on a pass where no net ran, on |d_k| (= the applied update)
                # (the scheme applies it as: 'net' blocks the floor on a net pass (floor_block), every other pass keeps the legacy test,
                # which there is the same: no net ran -> D_k = d_k, nd_t = |d_k|). g7 (rule 7b): the floor is |D_k| = nd <= tol nu on
                # EVERY pass, the net's correction included. floor_ok = the floor ACCEPTS this pass (read by the trace: stop_by 'floor'
                # only when it does)
                floor_block = self._floor_net and v3r and corr is not None
                floor_ok = (not floor_block) and (nd if self._g7 else nd_t) <= ntol
                if self.opts.get('record_passes') is not None and mode == 'picard' and self._pass_buf and 't_pass0' in self._pass_buf[-1]:
                    self._pass_buf[-1].update(delta=du.copy(), corr=(np.zeros_like(du) if corr is None else np.asarray(corr, dtype=float).copy()), scale=float(sc), bound=float(bound),
                                              thr=float(theta * self.e_prev) if self.e_prev is not None else float('nan'), refreshed=int(refreshed), t_pass=_pc() - self._pass_buf[-1].pop('t_pass0'), q_in=float(q_in),
                                              q_net=self._q_net_record(it, rate, q_fed, gate_off))   # record only: the q the v3 net was (or would be) fed on this pass
                if it == 0: stop['rate0'] = float(srate); stop['nd1'] = float(nd)
                if it == 1:
                    if mode == 'picard': self.crate_p = max(0.3 * self.crate_p, srate if st.q_carry is None else st.q_carry)   # the rule's carried rate (ML-N: the secant; corrected_rate: the D-rate)
                    else: self.crate = max(0.3 * self.crate, rate)
                q_hist.append(srate)
                if mode == 'picard': c_prev = corr; nc_prev = self._net_corr if corr is not None else 0.0     # |c_{k-1}| carried (scalar, no new vector op)
                if pre_stop:                       # stopped before the net (see above): Phi(u_k), nothing of the net computed or charged
                    if not np.all(np.isfinite(u)): raise RuntimeError('corrections diverged')
                    self._last_delta = float(nd_t)
                    rs.stop('phi_first', it); stop['npass'] = it + 1; stop['e_prev_used'] = float(self.e_prev); stop['rate_stop'] = float(srate); stop['stop_fac'] = float(fac); stop['dropped_corr'] = 0.0; stop['prestop'] = 1.0; return u
                if st.accept_phi:
                    # the rule accepts Phi(u_k) (pass_stop='drop_corr': the base test holds), c_k dropped
                    if corr is not None: u = u_k + dup; _B('axpy', u.size); _B('vop', u.size)     # the applied update is d_k (gated off: u is already u_k + d_k)
                    self._last_delta = float(nd_t)
                    if not np.all(np.isfinite(u)): raise RuntimeError('corrections diverged')
                    rs.stop('accept_phi', it); stop['npass'] = it + 1; stop['e_prev_used'] = float(self.e_prev); stop['rate_stop'] = float(srate); stop['stop_fac'] = float(fac); stop['dropped_corr'] = 0.0 if corr is None else 1.0; return u
                if not np.all(np.isfinite(u)): raise RuntimeError('corrections diverged')
                tight = self.opts.get('pass_tight')        # data lane (Stage A): converge well past the production stop so u* is the fixed point
                if tight is not None and self.opts.get('record_passes') is not None:
                    if nd <= tight * nu or it >= 58: self._tight_res = nd / nu; rs.stop('other', it); return u     # ustar_res > pass_tight: the 59-pass cap hit (recorded, not hidden)
                elif floor_block and not bound <= theta * self.e_prev:
                    pass                           # pass_floor='net': a pass on which the net ran is accepted by the rule's bound only
                elif self._g7:                     # rule 7b: the rule's bound, or the floor on the full applied update |D_k| (floor_ok)
                    if bound <= theta * self.e_prev or floor_ok:
                        rs.stop('bound' if bound <= theta * self.e_prev else 'floor', it); stop['npass'] = it + 1; stop['e_prev_used'] = float(self.e_prev); stop['rate_stop'] = float(srate); stop['stop_fac'] = float(fac); return u
                # the next line's text is anchored by fullT.trace (STOP_TEST, exact match): keep it verbatim
                elif bound <= theta * self.e_prev or nd_t <= kw['tol'] * nu:
                    rs.stop('bound' if bound <= theta * self.e_prev else 'floor', it); stop['npass'] = it + 1; stop['e_prev_used'] = float(self.e_prev); stop['rate_stop'] = float(srate); stop['stop_fac'] = float(fac); return u
                # L refreshed at the iterate before the next correction: always ('iterate') or only when this correction did not
                # contract fast ('adaptive': rate > refresh_rate; a refresh costs ~7 L-applications of set-up)
                La = self.opts.get('L_at', 'iterate')
                if mode == 'picard' and (La == 'iterate' or (La == 'adaptive' and rate > self.opts.get('refresh_rate', 0.2))): S[0] = setup(self._L(u)); L = S[0]['L']
                nd_prev = nd_t; g = G(u)           # nd_t = |d_k| under the ML-N rules (|D_k| under corrected_rate), else |applied update|: the next rho's denominator
            if self._g7: rs.reject('pass_cap'); raise RuntimeError(PASS_CAP_MSG)     # rule 7a: never accepted unconverged -> retry / sub-step fallback
            rs.stop('other', 59); return u
        def retry():
            # rule 5 (g6): the rejected step restarts from a NEW predictor, operators built AT it (never at u_n)
            uH = hermite_cubic((tm, tn), (um, un), (fm, fn), tn1); _V('axpy', self.n, 3); _V('scale', self.n)     # u_H: 4 weighted levels
            with _bk():                    # the start test (2-norms of u_Q - u_H and of u_n): bookkeeping
                _V('axpy', self.n); _V('norm', self.n, 2)
                which, sQ, thr = retry_start_choice(uQ, uH, un, h)
            start = uQ if which == 'uQ' else uH
            setattr(rs, f'n_retry_{which}', getattr(rs, f'n_retry_{which}') + 1); rs.retry_log.append(dict(t=float(tn), start=which, s_Q=sQ, thr=thr, ok=False))
            self._retry_start = which; att[0] = 'retry'; l0 = dict(self.c.led.counts); self._in_retry = True     # _in_retry: record / test spy only
            try:
                S[0] = setup(self._L(start)); u_ = corrections(start, False)
                rs.retry_log[-1]['ok'] = True; rs.n_retry_ok += 1; return u_
            except BaseException: rs.close_open(); raise
            finally: att[0] = 'main'; self._in_retry = False; _led_add(rs.led_retry, counts_delta(self.c.led.counts, l0))
        def solve_from(uP, fb):
            _B('vop', self.n)
            if self.opts.get('L_at', 'iterate') in ('pred', 'iterate', 'adaptive') and np.all(np.isfinite(uP)):
                try:
                    S[0] = setup(self._L(uP)); return corrections(uP, fb)
                except _PredFallback: rs.close_open(); raise
                except (RuntimeError, ValueError, np.linalg.LinAlgError) as e:
                    rs.close_open()
                    if fb: self._fb_reason = ('exc', str(e)[:40]); raise _PredFallback()
                    if self._g6: return retry()
                    rs.n_retry_un += 1; rs.retry_log.append(dict(t=float(tn), start='u_n', s_Q=math.nan, thr=math.nan, ok=False)); att[0] = 'retry'; l0 = dict(self.c.led.counts)
                    try:
                        S[0] = setup0(); u_ = corrections(uP, fb)
                        rs.retry_log[-1]['ok'] = True; rs.n_retry_ok += 1; return u_
                    except BaseException: rs.close_open(); raise
                    finally: att[0] = 'main'; _led_add(rs.led_retry, counts_delta(self.c.led.counts, l0))
            if S[0] is None: S[0] = setup0()
            try: return corrections(uP, fb)
            except (RuntimeError, ValueError, np.linalg.LinAlgError) as e:
                rs.close_open()
                if fb: self._fb_reason = ('exc', str(e)[:40]); raise _PredFallback()
                raise
            except _PredFallback: rs.close_open(); raise
        fb = free_pred and self.opts.get('pred_fallback', True)
        try:
            u = solve_from(uP, fb or first_est)
        except _PredFallback:
            if free_pred and fb: self.c.npredfb += 1; uP = rational_pred(); uP0 = uP; self._att_uP = uP
            att[0] = 'predfb' if not first_est else 'first_newton'
            if first_est:
                if not self.opts.get('first_newton', False): rs.n_first_step_reject += 1; raise RuntimeError('first step: corrections did not contract')   # -> substep fallback of step()
                self.e_prev = None; kw['stop_fn'] = None; self.c.nfirstnewton += 1
                self._pass_buf = []; self._e_prev_step = None     # the abandoned attempt's passes are not this Newton solve's (no pass records)
                if hasattr(self.lin, 'tol'): self.lin.direct = True
                if not np.all(np.isfinite(uP)): uP = rational_pred(); uP0 = uP
                S[0] = setup(self._L(uP)); u = newton(G, Jg, uP, self.lin, **kw)[0]
            else: u = solve_from(uP, False)
        if (pmode == 'ml3' or self.opts.get('pred') in ('ml3', 'auto')) and self.opts.get('pred_fallback', True):
            hist = getattr(self, '_fb_hist', []); hist.append(1 if self.c.npredfb > fb0 else 0); self._fb_hist = hist[-8:]
            if sum(self._fb_hist) >= 4 and getattr(self, '_ml_off', 0) == 0: self._ml_off = 8; self._fb_hist = []
        # ---- embedded estimate at the accepted state ----
        _B('vop', self.n); _ed_ = _push('est')
        if np.all(np.isfinite(u)):
            d = S[0]; L = d['L']; fu = self._fval(u, tn1); Jfu = self._Jf_ft(u, tn1)
            self._nest = getattr(self, '_nest', 0) + 1
            with _bk():                     # the step-3 estimate's alpha: bookkeeping (fu, Jfu above are the next step's history: not)
              if fform:   # alpha = sum c_k N_k + ...: the f-part minus L applied once to the u-part (1 L-application instead of 2 + the four N-vectors)
                a_f = ALPHA[0] * fq + ALPHA[1] * fm + ALPHA[2] * fn + ALPHA[3] * h * Jfn + ALPHA[4] * fu + ALPHA[5] * h * Jfu
                a_u = ALPHA[0] * uq + ALPHA[1] * um + ALPHA[2] * un + ALPHA[3] * h * fn + ALPHA[4] * u + ALPHA[5] * h * fu
                alpha = a_f - self._Lv(L, a_u); _V('axpy', self.n, 11); _V('scale', self.n, 2)
              else:
                Nu = fu - self._Lv(L, u); Ndu = Jfu - self._Lv(L, fu)
                alpha = ALPHA[0] * d['Nq'] + ALPHA[1] * d['Nm'] + ALPHA[2] * d['Nn'] + ALPHA[3] * h * d['Ndn'] + ALPHA[4] * Nu + ALPHA[5] * h * Ndu; _V('axpy', self.n, 7); _V('scale', self.n)
            if self.opts.get('est', 'exact') == 'ml' and uniform and self._v3_est:
                # v3 N_3 (features E-9 of the v3 package; same 9 scalars as the v2 est_features). Its 3 FFTs are not counted separately
                # (the v3 features take no counters): the whole build is timed and priced as ONE key, feat[_ef_v3] (ledger.feat_key of
                # this lambda: its first loaded name), never double-priced. Called through the lambda (as the _pc_v3 pass site) so the
                # key differs from the v2 builder's feat[est_features] (FFTs counted, residual priced): same __name__, different cost
                from ...ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.features import est_features as _ef_v3
                feats, eb, es = self._feat(lambda: _ef_v3(alpha, h, self._diffusivity(un), getattr(self.p, 'dx', 1.0), ewom=self.EWom[0]))
                net, meta = self._ml_est; self.c.nMAC += meta['macs']; self.c._mac_extra += 12 * alpha.size      # MLP forward pass only (Sanaa ruling 19 Oct); _mac_extra: decision_work only
                _yh = self._nn_infer(net, (feats - np.asarray(meta['mu'])) / np.asarray(meta['sd']))
                if not np.all(np.isfinite(_yh)): self.n_n3_nan = getattr(self, 'n_n3_nan', 0) + 1     # record only (28 Oct): a NaN N3 output -> min(0, NaN) = 0 -> e = e_bound (behaviour unchanged, pending Sanaa)
                self.e_prev = float(eb * 10 ** min(0.0, _yh)); self.e_log.append((tn1, self.e_prev))
                if (self._nest % int(self.opts.get('est_check', 32))) == 0:
                    itol('est'); e_vec = h * d['Einv'].apply(self._horner(d['Xv'], self._comb([(EWOM, alpha, 1.0)]))); self.e_check.append((tn1, float(np.linalg.norm(e_vec)), self.e_prev)); _V('scale', self.n); _V('norm', self.n)
            elif self.opts.get('est', 'exact') == 'ml' and uniform:
                from ...ml.features import est_features
                feats, eb, es = self._feat(est_features, alpha, h, self._diffusivity(un), getattr(self.p, 'dx', 1.0), ewom=self.EWom[0], counters=self.c)   # counts its FFTs
                net, meta = self._ml_est; self.c.nMAC += meta['macs']; self.c._mac_extra += 12 * alpha.size      # MLP forward pass only (Sanaa ruling 19 Oct); _mac_extra: decision_work only
                self.e_prev = float(eb * 10 ** min(0.0, self._nn(net, ((feats - meta['mu']) / meta['sd'])[None, :])[0, 0])); self.e_log.append((tn1, self.e_prev))
                if (self._nest % int(self.opts.get('est_check', 32))) == 0:
                    itol('est'); e_vec = h * d['Einv'].apply(self._horner(d['Xv'], self._comb([(EWOM, alpha, 1.0)]))); self.e_check.append((tn1, float(np.linalg.norm(e_vec)), self.e_prev)); _V('scale', self.n); _V('norm', self.n)
            else:
                with _bk():                 # the exact step-3 estimate h E^-1 Horner(alpha), its scale and norm: bookkeeping
                    itol('est'); e_vec = h * d['Einv'].apply(self._horner(d['Xv'], self._comb([(EWOM, alpha, 1.0)])))
                    self.e_prev = float(np.linalg.norm(e_vec)); self.e_log.append((tn1, self.e_prev)); _V('scale', self.n); _V('norm', self.n)
            self._apply_e_floor(un)      # floor on the indicator (option e_floor; legacy: no-op except the e_raw / e_zero bookkeeping)
            _pop(_ed_)       # the records below are data-lane bookkeeping (never counted)
            rec = self.opts.get('record')
            if rec is not None:
                rec.append(dict(h=h, t=tn, un=un.copy(), um=um.copy(), uq=uq.copy(), fn=fn.copy(), fm=fm.copy(), fq=fq.copy(), uP=uP0.copy(), u1=u.copy(), alpha=alpha.copy(),
                                e_sharp=self.e_prev, e_bound=float(self.EWom[0] * h * np.linalg.norm(alpha)), kappa=self._diffusivity(un).copy(), upp=Jfn.copy(),
                                # indicator floor (30 Oct): e_raw = the unfloored indicator (e_sharp = the used one), e_floor = the floor value (nan: off),
                                # e_floor_active = 1 when e_sharp == e_floor > e_raw, e_zero = 1 when e_raw == 0 (log records: clip or drop, stated by the consumer)
                                e_raw=float(self.e_raw), e_floor=float(self.e_floor_val), e_floor_active=float(self.e_floor_active), e_zero=float(self.e_raw == 0.0),
                                dx=getattr(self.p, 'dx', 1.0), ncorr=0,
                                # R19 record-only stop diagnostics (nan when the step was not stopped by the rate test: Newton path, 60 passes)
                                rate0=stop.get('rate0', np.nan), npass=stop.get('npass', -1), nd1=stop.get('nd1', np.nan),
                                e_prev_used=stop.get('e_prev_used', np.nan), theta=float(theta),
                                # stop_bound (20 Oct): 0 = 'q', 1 = 'exact'; rate_stop = the (uncapped) rate the test used at the
                                # accepting pass; stop_fac = its multiplier of ||du|| (rate, or q/(1-q)); nan when not stopped by the test
                                stop_bound=STOP_BOUND_CODE[sbound], rate_stop=stop.get('rate_stop', np.nan), stop_fac=stop.get('stop_fac', np.nan),
                                Jf1=Jfu.copy()))          # Jf1 (Stage A, 20 Oct): the tangent at u1, for the ML-NP target h Ndot(u1)
                if passes is not None: rec[-1]['ndot_passes'] = passes      # not a RECORD_KEYS field: records.npz is unchanged
            prec = self.opts.get('record_passes')
            if prec is not None and uniform:
                vel = None
                if hasattr(self.p, 'a_face'):
                    af = np.asarray(self.p.a_face(tn1)); vel = 0.5 * (af + np.roll(af, 1)) if af.size == self.n else None
                ep = float(self._e_prev_step) if self._e_prev_step is not None else float('nan')
                for q in self._pass_buf:
                    if any(k not in q for k in PASS_FILL_KEYS):      # cannot happen (every exit fills the pass); never written half-filled
                        self.n_pass_incomplete = getattr(self, 'n_pass_incomplete', 0) + 1; continue
                    q.pop('t_pass0', None)
                    prec.append(dict(q, h=h, t_step=float(tn), ustar=u.copy(), un=un.copy(), kappa=self._diffusivity(q['u']).copy(), dx=getattr(self.p, 'dx', 1.0), npass=len(self._pass_buf),
                                     ustar_res=float(getattr(self, '_tight_res', np.nan)), e_prev=ep, vel=(np.zeros(self.n) if vel is None else vel.copy()), crate_start=float(self._crate_start)))
            self._pass_buf = []
        _pop(_ed_)
        return u

