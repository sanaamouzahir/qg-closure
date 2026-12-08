"""integrators/sanaa/hermlocked.py -- hermLOCKED, 1-D: HERM (plain Picard, no net) locked per Sanaa's table of 18 Nov 2026
(Stable_implicit_ML_augmented_time_integration_scheme/experiments/spec/HERM_LOCKED_spec_20261118.md; the spec is binding).

WHAT IS LOCKED
  The 1-D HERM of today = rHEM3-base under rules g7_20261024 + the g7 NaN guard (nan_guard_20261028), solver 'hybrid',
  stop_bound 'exact', picard_rate 0.98, with the HALVES fallback (ml/hermes_1d_rerun/hermes_scheme.py RHEM3Halves), i.e. the
  uncommitted working copy of integrators/sanaa/rhem2.py + rhem3.py (sha256 below) that the stored HERM runs declare, PLUS
  exactly the six changes of Sanaa's "What each cluster changes" row for 1-D, each behind its own flag (FLAGS):
    'threshold'  full-step threshold accept |d_k| <= tau nu: tau 1e-9 -> 3e-10
    'no_retry'   the rule-5 retry of a rejected full step (from u_Q / u_H) is removed: a rejected attempt goes to the fallback
    'no_slow'    the slow-pass rule (rate in (0.98, 1]: 4th such pass rejects) is removed
    'exit_rule'  exit rule from k = 2 when no test decided: T = max(tau nu, theta e_ref / F(q_k)) (T = tau nu with no e_ref),
                 j = ceil(ln(|d_k| / T) / ln(1 / q_k)), reject if k + j > B = 19; q_k = 1 -> j infinite -> reject
    'eref'       e_ref <- e after every accepted full step; a fallback does not change it; no estimate at the predictor; with no
                 e_ref yet the pass loop runs with the threshold only (today: estimate at the predictor at the start and after
                 every fallback, and a step with no estimate goes to the Newton solver)
    'start_tol'  the START RAMP sub-step accept min(1, q_k) |d_k| <= tol nu: tol 1e-7 -> 3e-10.  The option start_tol that today
                 the ramp and the fallback pieces SHARE is split: ramp 3e-10, pieces stay 1e-7 ("as is")
  FLAGS_TODAY (all False) reproduces today's locked code bit for bit (states, counters, ledger, e_log, run metrics) -- proved by
  ml/hermlocked_1d/test_hermlocked_1d.py against the production classes imported from the real modules.  FLAGS_LOCKED (all
  True) is hermLOCKED.

SELF-CONTAINED (git-anchorable)
  Every method on the HERM path whose arithmetic lives in the uncommitted working copy is COPIED here verbatim from it (the
  sha256 of the source files at copy time: SOURCE_SHA256), then edited ONLY at the lines marked '# hermLOCKED[<flag>]':
    _step_core (rhem3.py:555-1108), practical_start (rhem3.py:552-554), _apply_e_floor (rhem3.py:503-517), _v3_qin /
    _q_net_record (rhem3.py:344-357), _one_step (rhem2.py:151-169), _substep_record (rhem2.py:170-180), _one_step_map
    (rhem2.py:181-198), _one_step_solve (rhem2.py:199-276), _ramp_history (rhem2.py:277-338), admissibility_flags
    (rhem2.py:61-71), and _step_body / the record-only depth counters of ml/hermes_1d_rerun/hermes_scheme.py RHEM3Halves.
  The methods still inherited from rhem3.RHEM3 / rhem2.RHEM2 / base.Integrator (f, J v, L, Horner, combinations, the linear
  solves, advance, the record wrapper step) are byte-identical between HEAD and the working copy except for record-only
  lines (the test checks this against git HEAD).  So hermLOCKED's arithmetic is the same whether the working copy or HEAD
  sits under it.
  The ML branches of the copied _step_core are kept verbatim (so that a line diff against the working copy shows only the
  flag edits) but are unreachable: the constructor refuses every net / ML / ablation option (REFUSED_OPTS).
"""
import numpy as np, math, sys
from time import perf_counter as _pc
from ..base import StartTooCoarse, hermite_cubic
from ..linear.solvers import newton
from ...benchmark import ledger as LG
from ...benchmark.run_metrics import counts_delta, _add as _led_add
from .coefficients import HEM3, ALPHA3, PRED3_N, PRED3_ND, QUINTIC, one_step
from .rhem2 import _PredFallback, _V, _opscale, _admissible, _polymat, _push, _pop
from .rhem3 import (RHEM3, RULES_G7, G6_RATE, StopIn, stop_factor, retry_start_choice, PASS_CAP_MSG, PASS_FILL_KEYS,
                    STOP_BOUND_CODE)


# ---- bookkeeping kinds (record only): rhem3's _B / _bk leave the kind to ledger._site_kind, which resolves it from the text of
# the calling line but ONLY for frames in a file named integrators/sanaa/rhem3.py (else 'tests').  The copied lines below are
# rhem3.py's lines, so the same text rule (ledger._site_kind's, without the file-name gate) is applied here: the bookkeeping
# kinds (ledger.bk_kinds; bookkeeping is excluded from every cost) stay those of today.  Counting only.
_HL_SITE_KIND = {}


def _hl_site_kind(frame):
    import linecache
    co = frame.f_code; key = (co.co_filename, frame.f_lineno)
    k = _HL_SITE_KIND.get(key)
    if k is None:
        line = linecache.getline(co.co_filename, frame.f_lineno)
        nxt = linecache.getline(co.co_filename, frame.f_lineno + 1) + linecache.getline(co.co_filename, frame.f_lineno + 2)
        if 'estimate' in line: k = 'est'
        elif "_B('axpy', u.size, 2); _B('norm', u.size, 2)" in line: k = 'secant'
        elif line.strip().startswith('with _bk()') and '_guess(' in nxt: k = 'guess'
        else: k = 'tests'
        _HL_SITE_KIND[key] = k
    return k


def _B(kind, n, k=1):
    """rhem3._B with the kind resolved here (see above)"""
    with LG.bookkeeping(_hl_site_kind(sys._getframe(1))): _V(kind, n, k)


def _bk():
    """rhem3._bk with the kind resolved here (see above)"""
    return LG.bookkeeping(_hl_site_kind(sys._getframe(1)))

NAME = 'hermLOCKED'
SPEC = 'HERM_LOCKED_spec_20261118.md (Sanaa, 18 Nov 2026)'
G7_NAN_GUARD = 'nan_guard_20261028'              # = rhem3.G7_NAN_GUARD of the working copy (absent at HEAD 8237a97a)
SOURCE_SHA256 = {'rhem2.py': '45a5994e86ebbaada34a840536a28e1538162efeb1071a1d154c65e0b394d11f',      # working copy, 30 Oct 16:46
                 'rhem3.py': '8ff1e020c185e2a10cddefeb13726b25f1bb675833bf6893c84cfec885bc81b3',
                 'coefficients.py': '69b1117a14b04f470a05e4757ac2fdbac265c877691dc683b5b619f985cc864c'}

# ---- the locked constants (table: tau, theta, B; pieces "as is") ----
TAU = 3.0e-10                     # threshold accept |d_k| <= tau nu (today newton_tol 1e-9)
THETA = 0.1                       # theta (option E1, unchanged)
BUDGET = 19                       # B of the exit rule
EXIT_FROM_K = 2                   # the exit rule is tested from pass k = 2
START_TOL_LOCKED = 3.0e-10        # start ramp sub-step accept (today 1e-7)
PIECE_TOL = 1.0e-7                # fallback pieces: unchanged ("as is"; today's shared start_tol default)
TODAY_TAU = 1.0e-9                # today's full-step threshold (rhem3.py: kw tol = opts newton_tol, default 1e-9)

FLAGS = ('threshold', 'no_retry', 'no_slow', 'exit_rule', 'eref', 'start_tol', 'no_quintic', 'no_slow_net')
# HERMES on the lock (ruling 8 + item 9, 19 Nov): the net exactly as today's 1-D HERMES (benchmark/arm_tree.py:70, :124-125, arm
# inloop_net_Dk_stop_gate_q0p2 = 'rHEM3-base:pass_net=n2_v3_loop1,pass_stop=corrected_rate,pass_gate=0.2'); make_hermlocked(..., net=True).
HERMES_OPTS = dict(pass_net='n2_v3_loop1', pass_stop='corrected_rate', pass_gate=0.2)
# the production net that job 1904010 pinned and loaded (scripts/submit_nn2_g7_and_g8_rerun_and_failure_investigation.sh:61-65,
# :137-138; mseas D/models/n2_v3_loop1, read 19 Nov): a campaign job refuses to run when HOI_MODELS holds other bytes
NET_PIN = {'n2_v3_loop1/weights.pt': '4d4b8858b6900bb1a4ec62b1ba86a9c22c1b7faeffce93aadd30c04c589ecff2',
           'n2_v3_loop1/manifest.json': 'a01b5008914246cdef379ec253d8fefcfa51850487ac5bc03d3b277ce0a4e05c'}
FLAGS_TODAY = {k: False for k in FLAGS}
FLAGS_LOCKED = {k: True for k in FLAGS}
# tested switches NOT in the lock (pending Sanaa): default off; FLAGS_TODAY / FLAGS_LOCKED leave them off
# 'piece_tol' (HERM_LOCKED_1D_piece_tol_switch_20261118.md): the fallback-piece accept min(1, q_k)|d_k| <= tol nu, tol 1e-7 -> 3e-10
# 'budget' (Sanaa, later the same evening): B of the exit rule, a tested switch: 19 (default) or 13
SWITCHES = ('piece_tol', 'budget')
SWITCHES_DEFAULT = {'piece_tol': False, 'budget': 19}
BUDGETS_ALLOWED = (13, 19)
PIECE_TOL_SWITCH = 3.0e-10        # piece tolerance with the piece_tol switch on (the number only; the test is unchanged)

HERM_DEFAULTS = dict(solver='hybrid', picard_rate=G6_RATE, stop_bound='exact', rules_v=RULES_G7)   # = hermes_scheme.HERMES_DEFAULTS
# options that would leave the HERM path (nets, ML, ablations, data lanes) or override a locked constant: refused
REFUSED_OPTS = ('pass_net', 'est', 'est_model', 'pred_model', 'ndot', 'ndot_path', 'anderson', 'spectral_newton', 'pass_gate',
                'pass_stop', 'pass_prestop', 'pass_floor', 'pass_secant', 'pass0_q', 'pass_tight', 'newton_switch', 'first_newton',
                'corrections', 'varstep', 'pass_trace', 'start_half', 'start_ramp', 'adapt_tol', 'start_solver', 'start_newton', 'newton_tol',
                'start_tol', 'E1', 'e_floor', 'pred_given', 'fform', 'first_step', 'L_at', 'substep_fallback', 'inner_tol')
FIXED_OPTS = dict(solver='hybrid', picard_rate=G6_RATE, stop_bound='exact', rules_v=RULES_G7, pred='rational')


# ---- the exit rule (pure; table row "Exit rule", 1-D) ----
def exit_F(q, qcap=G6_RATE):
    """F(q) = q~ / (1 - q~), q~ = min(0.98, q) (the stop factor of the theta test, rhem3.stop_factor 'exact')"""
    return stop_factor(q, 'exact', qcap)


def exit_target(tau_nu, theta, e_ref, q):
    """T = max(tau nu, theta e_ref / F(q)); no e_ref -> T = tau nu.  F(q) = 0 (q = 0) -> T = inf (every update passes)"""
    t = float(tau_nu)
    if e_ref is None:
        return t
    f = exit_F(q)
    return max(t, math.inf if f <= 0.0 else float(theta) * float(e_ref) / f)


def exit_passes_needed(nd, q, T):
    """j = ceil(ln(|d_k| / T) / ln(1 / q)); |d_k| <= T -> 0; q >= 1 (or non-finite input) -> inf; q <= 0 -> 1"""
    nd, q, T = float(nd), float(q), float(T)
    if not (math.isfinite(nd) and math.isfinite(q)) or not T > 0.0:
        return math.inf
    if nd <= T:
        return 0
    if q >= 1.0:
        return math.inf
    if q <= 0.0:
        return 1
    return int(math.ceil(math.log(nd / T) / math.log(1.0 / q)))


def exit_rejects(k, nd, q, tau_nu, theta, e_ref, budget=BUDGET):
    """(reject?, T, j): from k = EXIT_FROM_K, reject when k + j > budget"""
    if k < EXIT_FROM_K:
        return False, None, None
    T = exit_target(tau_nu, theta, e_ref, q)
    j = exit_passes_needed(nd, q, T)
    return bool(k + j > budget), T, j


# copied verbatim: rhem2.py:61-71 (working copy; record-only)
def admissibility_flags(p, v):
    """record-only admissibility summary of a state (30 Oct): nonfinite count, min and max, min of the conductivity field when the
    equation exposes one (diffusivity), and the equation's own admissible() verdict (False when non-finite). 3-D equations extend
    this with their actual conditions (density, pressure / internal energy, temperature, conductivity)."""
    v = np.asarray(v); fin = np.isfinite(v); nnf = int((~fin).sum())
    out = dict(nonfinite=nnf, min=float(np.min(v[fin])) if fin.any() else float('nan'), max=float(np.max(v[fin])) if fin.any() else float('nan'))
    try: k = p.diffusivity(np.where(fin, v, 1.0)); out['kappa_min'] = float(np.min(k)) if nnf == 0 else float('nan')
    except Exception: out['kappa_min'] = float('nan')
    try: out['admissible'] = bool(nnf == 0 and p.admissible(v))
    except Exception: out['admissible'] = False
    return out


class RHEM3HermLocked(RHEM3):
    """hermLOCKED (1-D).  flags: {flag: bool} over FLAGS (default FLAGS_LOCKED); FLAGS_TODAY = today's locked HERM bit for bit.
    The class name starts with 'RHEM' on purpose (as hermes_scheme.RHEM3Halves): evaluate._attach_trace traces RHEM* only."""
    def __init__(self, problem, flags=None, net=False, **kw):
        fl = dict(FLAGS_LOCKED if flags is None else flags)
        sw = {**SWITCHES_DEFAULT, **{k: fl.pop(k) for k in SWITCHES if k in fl}}     # tested switches (not in the lock): default off
        if set(fl) != set(FLAGS) or not all(isinstance(v, bool) for v in fl.values()) or not isinstance(sw['piece_tol'], bool) \
                or isinstance(sw['budget'], bool) or sw['budget'] not in BUDGETS_ALLOWED:
            raise ValueError(f'hermLOCKED flags must be exactly {FLAGS} (bool), plus optionally piece_tol (bool) and budget '
                             f'(one of {BUDGETS_ALLOWED}): got {fl}, {sw}')
        if fl['no_quintic'] and not fl['no_retry']:
            raise ValueError('hermLOCKED: no_quintic needs no_retry (u_Q is read only by the rule-5 retry, which no_retry removes)')
        if net:          # HERMES on the lock: exactly today's 1-D HERMES options, nothing else
            for k, v in HERMES_OPTS.items():
                if k in kw and kw[k] != v: raise ValueError(f'hermLOCKED HERMES: option {k}={kw[k]!r} is fixed to {v!r}')
            kw = {**kw, **HERMES_OPTS}
        bad = sorted(k for k in kw if k in REFUSED_OPTS and not (net and k in HERMES_OPTS))
        if bad: raise ValueError(f'hermLOCKED: options {bad} are refused (locked scheme: no net / ML / ablation / override)')
        for k, v in FIXED_OPTS.items():
            if k in kw and kw[k] != v: raise ValueError(f'hermLOCKED: option {k}={kw[k]!r} is locked to {v!r}')
        kw = {**HERM_DEFAULTS, **kw}
        RHEM3.__init__(self, problem, **kw)
        self.hl_flags = {**fl, **sw}
        self.hl_net = HERMES_OPTS['pass_net'] if net else None
        self.hl_budget = int(sw['budget'])
        # the working copy's constructor attributes the copied methods read (identical values; set here so HEAD works too)
        self.e_raw = None; self.e_floor_val = float('nan'); self.e_floor_active = 0.0; self.n_e_floor = 0; self.n_e_zero = 0
        self._att_last = None; self._att_uP = None; self._rej_reason = None; self._fb_reason = None
        self._nan_guard = self._g7; self.rules_tag = self.rules_v + ('+' + G7_NAN_GUARD if self._nan_guard else ''); self.n_rate_nonfinite = 0
        # hermes_scheme.RHEM3Halves record-only extras (hermes_job reads them)
        self.fallback_schedule = 'halves'
        self.max_depth_start = 0; self.max_depth_fallback = 0; self._in_fb = False
        self.bk_kinds_start = None
        # hermLOCKED records (record only, never read by the scheme)
        self.hl_name = NAME; self.n_reject_exit = 0; self.n_exit_tests = 0; self.exit_log = []; self.n_threshold_only_steps = 0
        self.n_retry_removed = 0; self.n_slow_ignored = 0
        self.hl_tags = dict(name=NAME, spec=SPEC, flags=dict(fl), tau=(TAU if fl['threshold'] else TODAY_TAU), theta=THETA,
                            budget=(self.hl_budget if fl['exit_rule'] else None),
                            start_tol=(START_TOL_LOCKED if fl['start_tol'] else 1e-7),
                            piece_tol=(PIECE_TOL_SWITCH if sw['piece_tol'] else PIECE_TOL), switches=dict(sw),
                            net=(dict(HERMES_OPTS) if net else None))

    def _hl_exit(self, it, nd, rate, ntol, theta, rs):
        """the exit rule after the accept tests found nothing (k >= 2): reject -> RuntimeError (the fallback)"""
        rej, T, j = exit_rejects(it, nd, rate, ntol, theta, self.e_prev, budget=self.hl_budget)
        if T is not None: self.n_exit_tests += 1
        if rej:
            self.n_reject_exit += 1; self._fb_reason = ('exit_rule', it, float(rate), float(nd), float(T))
            self.exit_log.append(dict(k=int(it), nd=float(nd), q=float(rate), T=float(T), j=(None if j == math.inf else int(j)),
                                      e_ref=(None if self.e_prev is None else float(self.e_prev)), tau_nu=float(ntol)))
            rs.reject('other'); raise RuntimeError(f'exit rule: pass {it}, |d| {float(nd):.3e}, q {float(rate):.4f}, T {float(T):.3e}, j {j} -> k + j > {self.hl_budget}')

    # ---- copied verbatim: rhem3.py:344-357 RHEM3._v3_qin, _q_net_record (record only on HERM) (working copy) ----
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
    # ---- copied verbatim: rhem3.py:503-517 RHEM3._apply_e_floor (e_floor None: record only) (working copy) ----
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
    # ---- copied verbatim: rhem3.py:552-554 RHEM3.practical_start + hermes_scheme.RHEM3Halves.practical_start (record) ----
    def practical_start(self, t0, u0, dt):
        if self.opts.get('start', 'ramp') != 'ramp': raise ValueError(self.opts.get('start'))
        h = self._ramp_history(t0, u0, dt, 3)
        self.bk_kinds_start = dict(self.c.led.bk_kinds)            # record only (hermes_scheme.RHEM3Halves.practical_start)
        return h
    # ---- copied verbatim: rhem3.py:555-1108 RHEM3._step_core (working copy) ----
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
        _pd_ = _push('pred')   # hermLOCKED[no_quintic]: the original line, split (push unchanged)
        if not self.hl_flags['no_quintic']: _V('axpy', self.n, 5); _V('scale', self.n)     # uQ: 6 weighted levels   # hermLOCKED[no_quintic]: not charged when on
        uQ = None if self.hl_flags['no_quintic'] else QUIN[0] * uq + QUIN[1] * h * fq + QUIN[2] * um + QUIN[3] * h * fm + QUIN[4] * un + QUIN[5] * h * fn   # hermLOCKED[no_quintic]: not formed when on (read only by the removed retry)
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
        if self.e_prev is None and thE1 is not None and self.opts.get('first_step', 'estimate') == 'estimate' and np.all(np.isfinite(uP)) and not self.hl_flags['eref']:   # hermLOCKED[eref]: no estimate at the predictor
            d = S[0] if S[0] is not None else setup0(); S[0] = d; L = d['L']
            with _bk():                    # the first-step estimate: bookkeeping
                fP = self._f(uP, tn1); NP_ = fP - self._Lv(L, uP); NdP_ = self._jvp(uP, fP, tn1) + self._ft(uP, tn1) - self._Lv(L, fP)
                aP = ALPHA[0] * d['Nq'] + ALPHA[1] * d['Nm'] + ALPHA[2] * d['Nn'] + ALPHA[3] * h * d['Ndn'] + ALPHA[4] * NP_ + ALPHA[5] * h * NdP_
                _V('axpy', self.n, 8); _V('scale', self.n, 2); _V('norm', self.n)   # NP_, NdP_ (2), aP (5 + 1 scale); h E^-1(.), its norm
                if hasattr(self.lin, 'tol'): self.lin.direct = False; self.lin.tol = 1e-3; self.lin.atol = 0.0
                self.e_prev = float(np.linalg.norm(h * d['Einv'].apply(self._horner(d['Xv'], self._comb([(EWOM, aP, 1.0)]))))); self.c.nfirstest += 1; first_est = True; self._apply_e_floor(un)
        use_stop = thE1 is not None and self.e_prev is not None
        if self.hl_flags['eref'] and thE1 is not None and self.e_prev is None: use_stop = True; self.n_threshold_only_steps += 1   # hermLOCKED[eref]: no e_ref yet -> the pass loop, threshold accept only
        if self.e_prev is not None: self._e_prev_step = self.e_prev       # first step: the estimate at the predictor is the one the stop rule uses
        kw = dict(tol=(TAU if self.hl_flags['threshold'] else self.opts.get('newton_tol', 1e-9)), counters=self.c, precond=None, jmv=jmv, chord_at=None, fixed_iters=self.opts.get('corrections'), stop_fn=None, trace=[])   # hermLOCKED[threshold]: tau 1e-9 -> 3e-10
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
                        if self.hl_flags['no_slow']: self.n_slow_ignored += 1        # hermLOCKED[no_slow]: a rate in (0.98, 1] is no longer counted / rejected / refreshed
                        elif self._slow_noop:           # hermLOCKED[no_slow]: 'if' -> 'elif' (today's rule 2 when the flag is off)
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
                                and not getattr(self, '_no_prestop', False) and self.e_prev is not None and stop_factor(rate if preq is None else preq(rate, it, rstate, self.opts), sbound, qcap) * ndp <= theta * self.e_prev):   # _no_prestop: test hook only   # hermLOCKED[eref]: no e_ref -> no pre-test (threshold only)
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
                        if self.hl_flags['no_slow_net']: self.n_slow_ignored += 1; break   # hermLOCKED[no_slow_net]: a post-net rate in (0.98, 1] is no longer counted / rejected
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
                if self.opts.get('pass_trace') is not None: self.opts['pass_trace'].append((float(tn), it, mode, float(rate), float(nd), (float(theta * self.e_prev) if self.e_prev is not None else float('nan')), refreshed))   # Stage A evaluation (off by default)   # hermLOCKED[eref]: record only, nan without an e_ref (no crash)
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
                    th_ok = self.e_prev is not None and bound <= theta * self.e_prev       # hermLOCKED[eref]: no e_ref -> the threshold alone (with an e_ref: today's test)
                    if th_ok or floor_ok:    # hermLOCKED[eref]: reads th_ok (= today's bound test when an e_ref exists)
                        rs.stop('bound' if th_ok else 'floor', it); stop['npass'] = it + 1; stop['e_prev_used'] = float(self.e_prev) if self.e_prev is not None else float('nan'); stop['rate_stop'] = float(srate); stop['stop_fac'] = float(fac); return u   # hermLOCKED[eref]: e_prev_used nan without an e_ref
                # the next line's text is anchored by fullT.trace (STOP_TEST, exact match): keep it verbatim
                elif bound <= theta * self.e_prev or nd_t <= kw['tol'] * nu:
                    rs.stop('bound' if bound <= theta * self.e_prev else 'floor', it); stop['npass'] = it + 1; stop['e_prev_used'] = float(self.e_prev); stop['rate_stop'] = float(srate); stop['stop_fac'] = float(fac); return u
                # L refreshed at the iterate before the next correction: always ('iterate') or only when this correction did not
                # contract fast ('adaptive': rate > refresh_rate; a refresh costs ~7 L-applications of set-up)
                if self.hl_flags['exit_rule'] and mode == 'picard': self._hl_exit(it, nd_t, srate, ntol, theta, rs)   # hermLOCKED[exit_rule]: from k = 2, k + j > B -> reject; the stop rule's own norm and rate (item 9.3: = |d_k|, q_k under HERM; |D_k|, q_D under HERMES)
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
                    if self.hl_flags['no_retry']: self.n_retry_removed += 1; raise    # hermLOCKED[no_retry]: no retry -> the halves fallback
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
    # ---- copied verbatim: rhem2.py:151-169 RHEM2._one_step + the depth records of hermes_scheme.RHEM3Halves._one_step ----
    def _one_step(self, u0, t0, h, prev=None, depth=0):
        if self._in_fb: self.max_depth_fallback = max(self.max_depth_fallback, depth)     # record only (hermes_scheme.RHEM3Halves._one_step)
        else: self.max_depth_start = max(self.max_depth_start, depth)
        if self.n >= 1024: import gc; gc.collect()          # 1-D harness only (dense operators): see step()
        """Robust one-step-member step: on a solver failure or an inadmissible result the substep is halved (step
        rejection, depth <= 4); the halves are counted like any other substep (nrampsteps, nstarthalve)."""
        srec = self.opts.get('record_substeps')      # sub-step records (30 Oct, record only): one lightweight dict per sub-step attempt, see _substep_record
        try:
            u = self._one_step_solve(u0, t0, h, prev=prev)
            _V('vop', self.n)                                   # isfinite (admissible: atomic, only when finite)
            if np.all(np.isfinite(u)) and _admissible(self.p, u):
                if srec is not None: srec.append(self._substep_record(u0, t0, h, depth, u, 'ok'))
                return u
            if srec is not None: srec.append(self._substep_record(u0, t0, h, depth, u, 'inadmissible result'))
            raise RuntimeError('start: inadmissible state')
        except (RuntimeError, ValueError, np.linalg.LinAlgError, FloatingPointError) as e:
            if srec is not None and str(e) != 'start: inadmissible state': srec.append(self._substep_record(u0, t0, h, depth, None, f'{type(e).__name__}: {str(e)[:80]}'))
            if depth >= 4: raise
            self.c.nstarthalve += 1
            uh = self._one_step(u0, t0, 0.5 * h, prev=prev, depth=depth + 1)
            return self._one_step(uh, t0 + 0.5 * h, 0.5 * h, prev=(t0, u0), depth=depth + 1)
    # ---- copied verbatim: rhem2.py:170-180 RHEM2._substep_record (record only) (working copy) ----
    def _substep_record(self, u0, t0, h, depth, u1, outcome):
        """lightweight record of one sub-step attempt of the fallback ramp (30 Oct): actual h, parent macro-step (self._parent_attempt:
        (t, h, nsubfb) set by _step_body), halving depth, outcome, admissibility of the frozen state u0 (L is frozen at u0 in the
        one-step member) and of the result; the frozen state itself is kept only when opts['record_substeps_full'] is set (then every
        sub-step: the consumer selects first / failed / final). Nothing here enters the stepping."""
        adm = lambda v: admissibility_flags(self.p, v)
        r = dict(t0=float(t0), h=float(h), depth=int(depth), parent=tuple(getattr(self, '_parent_attempt', (float('nan'),) * 3)), outcome=str(outcome),
                 nrampsteps=int(self.c.nrampsteps), nstarthalve=int(self.c.nstarthalve))
        r.update({f'frozen_{k}': v for k, v in adm(u0).items()}); r.update({f'result_{k}': v for k, v in (adm(u1) if u1 is not None else adm(np.full(self.n, np.nan))).items()})
        if self.opts.get('record_substeps_full'): r['u0'] = np.array(u0, copy=True); r['u1'] = None if u1 is None else np.array(u1, copy=True)
        return r
    # ---- copied verbatim: rhem2.py:181-198 RHEM2._one_step_map (working copy) ----
    def _one_step_map(self, u0, t0, h):
        """the one-step member's step map from (t0, u0) over h, exactly as _one_step_solve builds it (the solve calls this; 27 Oct,
        moved out unchanged so that a recorder can rebuild a ramp pass's map on a private scheme). Returns a dict: the weights
        EW1_, EWd1 (and P1, EW0_, EWd0), t1, f0, Ndf0, setup(Lraw) -> the operator dict, G_(u) = u - Phi_{S[0]}(u) (uncomponented),
        the list S (S[0] = None: the caller sets S[0] = setup(L)) and Fbox (the last f(u) G_ formed)."""
        num1 = one_step(self.Ecoef); P1, EW1_, EW0_, EWd0, EWd1 = (num1[k] for k in ('P', 'EW1', 'EW0', 'EWd0', 'EWd1'))
        t1 = t0 + h; f0 = self._fval(u0, t0); Ndf0 = self._Jf_ft(u0, t0)
        def setup(Lraw):   # (f, u) form: r = P u0 + h EW0 N0 + h^2 EWd0 Ndot0 with N0 = f0 - X u0 / h, Ndot0 = (Jf + f_t)0 - X f0 / h: one Horner
            L = self.L_scale * Lraw; _opscale(Lraw, self.n, None); Xv = lambda v: h * self._Lv(L, v); _opscale(L, self.n); Einv = self.lin.inv_op(self.Ecoef, h * L)
            r = self._horner(Xv, self._comb([(P1, u0, 1.0), (EW0_, f0, h), ([0.0] + list(EW0_), u0, -1.0), (EWd0, Ndf0, h * h), ([0.0] + list(EWd0), f0, -h)]))
            return dict(L=L, Xv=Xv, Einv=Einv, r=r)
        S = [None]; Fbox = [None]
        def G_(u):
            L, Xv, Einv, r = S[0]['L'], S[0]['Xv'], S[0]['Einv'], S[0]['r']
            fu = self._f(u, t1); Fbox[0] = fu; Jfu = self._jvp(u, fu, t1) + self._ft(u, t1)
            _V('axpy', u.size, 3)                               # J f + f_t; r + Horner; u - E^-1(.)
            return u - Einv.apply(r + self._horner(Xv, self._comb([(EW1_, fu, h), ([0.0] + list(EW1_), u, -1.0), (EWd1, Jfu, h * h), ([0.0] + list(EWd1), fu, -h)])))
        return dict(P1=P1, EW1_=EW1_, EW0_=EW0_, EWd0=EWd0, EWd1=EWd1, t1=t1, f0=f0, Ndf0=Ndf0, setup=setup, G_=G_, S=S, Fbox=Fbox)
    # ---- copied verbatim: rhem2.py:199-276 RHEM2._one_step_solve (working copy) ----
    def _one_step_solve(self, u0, t0, h, prev=None):
        """One step of the one-step member (Padé (2,2) Hermite-Obreschkoff form, same E) from (t0, u0): used by the
        practical start (ramp) and by the substep fallback. Solver 'production' (default): functional corrections with
        the observed-rate test, L refreshed at the iterate on non-contraction (quasi-Newton), then Newton-GMRES with the
        exact tangent action (matrix-free, counted per Krylov vector) — never a dense Jacobian. Stop on the update:
        rate * |du| <= start_tol * (1 + |u|). Solver 'newton': the old damped dense Newton (n tangents per iteration)."""
        m = self._one_step_map(u0, t0, h); EW1_, EWd1, t1, f0, Ndf0 = (m[k] for k in ('EW1_', 'EWd1', 't1', 'f0', 'Ndf0'))
        setup, G_, S, Fbox = m['setup'], m['G_'], m['S'], m['Fbox']
        S[0] = setup(self._L(u0))
        rr = self.opts.get('ramp_recorder')      # record only (27 Oct, campaign nn2_1d_g7rec; default None = no call, arithmetic unchanged)
        if rr is not None: rr.ramp_begin(u0, t0, h)
        def G(u):
            with LG.component('pass'): return G_(u)
        def Jg(u):
            L, Einv = S[0]['L'], S[0]['Einv']
            X = h * L; I = self._eye(); J = self._jac(u, t1); JmL = J - L
            return I - Einv.mat @ (h * (_polymat(EW1_, X) @ JmL) + h * h * (_polymat(EWd1, X) @ (JmL @ J)))
        def jmv(u, v):
            L, Xv, Einv = S[0]['L'], S[0]['Xv'], S[0]['Einv']
            Jv = self._jvp(u, v, t1); Ndv = self._jvp(u, Jv, t1) - self._Lv(L, Jv)
            if hasattr(self.p, 'hvp'):
                f0_ = Fbox[0] if Fbox[0] is not None else self._f(u, t1); self.c.nJ += 1; Ndv = Ndv + self.p.hvp(u, v, f0_, t1); _V('axpy', v.size)
            _V('axpy', v.size, 3)                               # Ndv; J v - L v; v - E^-1(.)
            return v - Einv.apply(self._horner(Xv, self._comb([(EW1_, Jv - self._Lv(L, v), h), (EWd1, Ndv, h * h)])))
        sg = self.opts.get('start_guess', 'auto')
        if sg == 'auto':   # Taylor-2 unless its second-order term is not small against the first (a stiff transient: the explicit series overshoots) -> rational guess
            sg = 'taylor2' if np.linalg.norm(0.5 * h * h * Ndf0) <= 0.2 * np.linalg.norm(h * f0) + 1e-12 * (1.0 + np.linalg.norm(u0)) else 'rational'
            _V('scale', u0.size, 2); _V('norm', u0.size, 3)
        if sg == 'rational':
            # the one-step member with the old-level N, Ndot in place of the new ones (one action): exact for constant N, and the
            # stiff part goes through E^-1 P (no explicit-Taylor overshoot on a stiff transient)
            d = S[0]; _V('axpy', u0.size)
            uP = d['Einv'].apply(d['r'] + self._horner(d['Xv'], self._comb([(EW1_, f0, h), ([0.0] + list(EW1_), u0, -1.0), (EWd1, Ndf0, h * h), ([0.0] + list(EWd1), f0, -h)])))
        elif sg == 'euler': uP = u0 + h * f0; _V('axpy', u0.size)
        else: uP = u0 + h * f0 + 0.5 * h * h * Ndf0; _V('axpy', u0.size, 2)                    # Taylor-2 guess: u_tt = Jf + f_t is already in hand
        if prev is not None and sg in ('hermite', 'quartic'):
            # extrapolation through the previous level too: quartic through (u_p, f_p) at t_p and (u_0, f_0, u_tt0) at t_0 (unequal spacing)
            tp, up = prev; fp = self._fval(up, tp); H = t0 - tp; se = 1.0 + h / H
            A = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [1, 1, 1, 1, 1], [0, 1, 2, 3, 4], [0, 0, 2, 6, 12]], dtype=float)   # p(0), p'(0), p(1), p'(1), p''(1) in s = (t - t_p)/H
            if sg == 'hermite': A = A[:4, :4]; rhs = [up, H * fp, u0, H * f0]; pw = se ** np.arange(4)
            else: rhs = [up, H * fp, u0, H * f0, H * H * Ndf0]; pw = se ** np.arange(5)
            w = np.linalg.solve(A.T, pw)                                   # weights of the extrapolation value on the data
            uP = sum(wi * ri for wi, ri in zip(w, rhs)); _V('axpy', u0.size, len(rhs))
        with LG.atomic('admissible'): uP = self._guess(uP, u0)
        if self.opts.get('start_solver', 'production') == 'newton':      # the old damped dense Newton (n tangents per iteration)
            return newton(G, Jg, uP, self.lin, tol=self.opts.get('newton_tol', 1e-9), counters=self.c, precond=None, jmv=jmv, chord_at=None)[0]
        tol = (START_TOL_LOCKED if self.hl_flags['start_tol'] else self.opts.get('start_tol', 1e-7)) if not self._in_fb else (PIECE_TOL_SWITCH if self.hl_flags['piece_tol'] else self.opts.get('start_tol', 1e-7))   # hermLOCKED[start_tol] ramp 3e-10; [piece_tol] switch (not in the lock): pieces 1e-7 -> 3e-10 (start_tol is refused: = PIECE_TOL)
        picard_rate = self.opts.get('picard_rate', 0.5); max_refresh = self.opts.get('start_max_refresh', 3)   # hermLOCKED[start_tol]: the rest of the original line, unchanged
        refresh_rate = self.opts.get('start_refresh_rate', 0.2); refresh_first = self.opts.get('start_refresh_first', True)
        if not hasattr(self, '_kry'):
            from ..linear.solvers import KrylovRational
            self._kry = self.lin if isinstance(self.lin, KrylovRational) else KrylovRational(self.c, rtol=1e-6, restart=40, maxiter=2)   # bounded effort: at most 80 Krylov vectors per Newton solve
        u = uP.copy(); nu = 1.0 + np.linalg.norm(u); _V('vop', u.size); _V('norm', u.size); g = G(u); nd_prev = 0.0; mode = 'picard'; refreshed = 0; want_refresh = False; stalls = 0
        for it in range(60):
            self.c.nnewton += 1
            if mode == 'picard':
                du = -g; nd = np.linalg.norm(du); rate = nd / nd_prev if it > 0 and nd_prev > 0 else 1.0     # no contraction evidence yet at it = 0
                _V('scale', u.size); _V('norm', u.size)
                if rr is not None: rr.ramp_pass(it, u, du, refreshed)      # record only: the pass as this solve saw it (copies; never counted)
                if it > 0 and rate > picard_rate and refreshed >= max_refresh:
                    if not self.opts.get('start_newton', False): raise RuntimeError('start: functional corrections do not contract')   # -> the substep is halved
                    mode = 'newton'; self.c.nswitch += 1
                elif refreshed < max_refresh and ((it > 0 and rate > refresh_rate) or (it == 0 and refresh_first)):
                    want_refresh = True                 # quasi-Newton: L is stale on this transient -> refresh it at the iterate before the next G
                else: self.c.npicard += 1
            if mode == 'newton':
                try: du = self._kry.newton_solve(G, None, u, g, None, jmv, None)
                except RuntimeError: raise RuntimeError('start: Newton-GMRES failed')      # the caller halves the substep
                nd = np.linalg.norm(du); rate = nd / nd_prev if it > 0 and nd_prev > 0 else 1.0; _V('norm', u.size)
                stalls = stalls + 1 if (nd_prev > 0 and nd > 0.9 * nd_prev) else 0
                if stalls >= 3: raise RuntimeError('start: Newton stalled')
            u = u + du; _V('axpy', u.size); _V('vop', u.size)
            if not np.all(np.isfinite(u)): raise RuntimeError('start corrections diverged')
            if min(1.0, rate) * nd <= tol * nu:
                if rr is not None: rr.ramp_end(u)
                return u
            if want_refresh: refreshed += 1; self.c.nLrefresh += 1; S[0] = setup(self._L(u)); want_refresh = False
            nd_prev = nd; g = G(u)
        raise RuntimeError('start corrections did not converge in 60 iterations')
    # ---- copied verbatim: rhem2.py:277-338 RHEM2._ramp_history (working copy) ----
    def _ramp_history(self, t0, u0, dt, nlevels):
        """The practical start shared by the two- and three-level members. Ramp of one-step-member substeps dt/2^K, dt/2^K,
        dt/2^(K-1), ..., dt/2 to t0 + dt; then start_skip + nlevels - 2 more macro steps of the one-step member (two
        half-steps each) so that the history levels sit at (s dt, ..., (s + nlevels - 1) dt) with s = start_skip (never at
        t0: on a start-up transient the t0 level is not on the branch the multistep formula interpolates).
        Adaptive ramp (start_ramp='adaptive', default): if the two smallest substeps each converge in <= 2 corrections
        without a halving, there is no start-up transient at this step and the rest of the ramp is one substep to t0 + dt
        and the macro steps are single full steps (5 + skip + nlevels - 2 solves instead of 9); otherwise the full ramp."""
        K = int(self.opts.get('ramp_K', 4)); skip = int(self.opts.get('start_skip', 1)); adaptive = self.opts.get('start_ramp', 'fixed') == 'adaptive'
        hs = [dt / 2 ** K, dt / 2 ** K] + [dt / 2 ** k for k in range(K - 1, 0, -1)]
        u, t, prev = u0, t0, None; c0, h0 = self.c.nnewton, self.c.nstarthalve; us = [u0]
        for hh in hs[:2]: un_ = self._one_step(u, t, hh, prev=prev); prev = (t, u); u = un_; t += hh; self.c.nrampsteps += 1; us.append(u)
        atol = self.opts.get('adapt_tol')
        if atol is not None:
            # adaptive runs: a Richardson check of the ramp's first substeps (one extra one-step solve of 2 h_sub): local error of
            # the order-4 one-step member ~ |u(2 substeps) - u(1 step)| / 15 against the error-per-unit-step budget
            # tol (1 + |u|) (2 h_sub / T); too coarse -> the whole start is redone at a smaller step (StartTooCoarse)
            u_big = self._one_step(u0, t0, hs[0] + hs[1], prev=None); self.c.nrampsteps += 1
            err = np.linalg.norm(us[2] - u_big) / 15.0; budget = atol * (1.0 + np.linalg.norm(u0)) * (hs[0] + hs[1]) / self.opts.get('adapt_T', 1.0); _V('axpy', u0.size); _V('norm', u0.size, 2)
            if err > budget: raise StartTooCoarse(err / budget)
        # no start-up transient at this step: both substeps converged in <= 2 corrections without a halving, and the solution
        # advanced linearly (the change over the second substep within 10% of the change over the first: a decaying transient
        # decelerates, a growing one accelerates)
        d1, d2 = np.linalg.norm(us[1] - us[0]), np.linalg.norm(us[2] - us[1]); ratio = d2 / d1 if d1 > 0 else 1.0; _V('axpy', u0.size, 2); _V('norm', u0.size, 2)
        smooth = adaptive and (self.c.nnewton - c0) <= 4 and self.c.nstarthalve == h0 and abs(ratio - 1.0) <= self.opts.get('smooth_tol', 0.1)
        if smooth: self.c.nsmoothstart += 1
        us_ramp = list(us)
        for hh in ([t0 + dt - t] if smooth else hs[2:]): un_ = self._one_step(u, t, hh, prev=prev); prev = (t, u); u = un_; t += hh; self.c.nrampsteps += 1; us_ramp.append(u)
        levels = [(t0, u0.copy()), (t0 + dt, u)]; _V('vop', u0.size)
        if self.opts.get('start_half', 'onestep') == 'scheme' and skip == 1 and not smooth and self.opts.get('E1', 0.1) is not None:
            # the levels after the ramp are formed by the multistep scheme ITSELF at the half step dt/2 (order p, ~2 corrections
            # per step) instead of pairs of one-step-member solves (order 4, 3-4 corrections each): the ramp's last two states
            # u(dt/2), u(dt) [and one one-step solve to 1.5 dt for the three-level member] are the equally spaced history at
            # spacing dt/2; the scheme then steps to (nlevels) dt and every other level is the history at spacing dt.
            u_half = us_ramp[-2] if len(us_ramp) >= 2 else None
            if u_half is not None:
                hh = 0.5 * dt; hist = [(t0 + hh, u_half), (t0 + dt, u)]
                # start_half_onestep more one-step-member half steps before the scheme takes over (default nlevels - 1: the scheme's first
                # stencil then never contains u(dt/2), which still sits in the start-up transient)
                n_one = int(self.opts.get('start_half_onestep', nlevels - 1)); prev_ = (t0 + hh, u_half)
                for k in range(n_one):
                    tk = hist[-1][0]; uk = self._one_step(hist[-1][1], tk, hh, prev=prev_); prev_ = hist[-1]; hist.append((tk + hh, uk)); self.c.nrampsteps += 1
                hist = hist[-nlevels:]
                self.hist = hist; self.e_prev = None; tt = hist[-1][0]; n_half = int(round((t0 + nlevels * dt - tt) / hh))
                for k in range(n_half):
                    un_ = self.step(tt, hh); tt += hh; self.hist.append((tt, un_)); self.hist = self.hist[-(2 * nlevels):]; self.c.nrampsteps += 1
                if self.e_prev is not None: self.e_prev *= 2.0 ** (self.order + 1)     # local error of the half step scaled to the full step
                levels = [(t0 + k * dt, dict((round(float(t_), 12), v) for t_, v in self.hist)[round(float(t0 + k * dt), 12)]) for k in range(1, nlevels + 1)]
                self._fc = {k: v for k, v in self._fc.items() if k in tuple(float(x[0]) for x in levels)}
                return levels
        halves = self.opts.get('start_halves', True) and not (smooth and self.opts.get('smooth_full_steps', False))
        for k in range(skip + nlevels - 2):
            tk = t0 + (k + 1) * dt; uk = levels[-1][1]
            if halves:
                uh = self._one_step(uk, tk, 0.5 * dt, prev=prev); prev = (tk, uk)
                uk2 = self._one_step(uh, tk + 0.5 * dt, 0.5 * dt, prev=prev); prev = (tk + 0.5 * dt, uh); self.c.nrampsteps += 2
            else:
                uk2 = self._one_step(uk, tk, dt, prev=prev); prev = (tk, uk); self.c.nrampsteps += 1
            levels.append((tk + dt, uk2))
        levels = levels[-nlevels:]
        self._fc = {k: v for k, v in self._fc.items() if k in tuple(float(x[0]) for x in levels)}
        return levels
    # ---- copied verbatim: ml/hermes_1d_rerun/hermes_scheme.py RHEM3Halves._step_body (= rhem2.RHEM2._step_body with the halves) ----
    def _step_body(self, t, h):
        """RHEM2._step_body with the halves schedule (the only change: the sub-step tuple)"""
        if not self.opts.get('substep_fallback', True): return self._step_core(t, h)
        if self.n >= 1024: import gc; gc.collect()          # 1-D harness only: dense operators of the previous step are cyclic garbage (closures); collect before allocating new ones
        c0 = self.c.decision_work(self.n)                 # frozen 18 Oct work measure: decisions never read the accounting (v5 merge)
        rec = self.opts.get('record'); nrec0 = len(rec) if rec is not None else 0
        e_ref0 = self.e_prev                              # hermLOCKED[eref]: e_ref before this step (a fallback keeps it)
        try:
            k0 = self.c.nnewton; u = self._step_core(t, h); self._auto_record(self.c.decision_work(self.n) - c0, self.c.nnewton - k0)
            with LG.bookkeeping('tests'):     # the accepted-state test (isfinite, 2 norms, admissible): bookkeeping (Sanaa ruling 22 Oct), counting only
                _V('vop', u.size); ok = bool(np.all(np.isfinite(u)))
                if ok: _V('norm', u.size, 2); ok = bool(np.linalg.norm(u) <= 1e6 * (1 + np.linalg.norm(self.hist[-1][1])) and _admissible(self.p, u))
            if ok: return u
            self.c.ninadm += 1; self._rej_reason = 'inadmissible accepted state'     # an inadmissible accepted state (e.g. u <= 0 with kappa = u^3) is a rejected step
        except (RuntimeError, ValueError, np.linalg.LinAlgError, FloatingPointError) as e: self._rej_reason = f'{type(e).__name__}: {str(e)[:80]}'     # record only (30 Oct)
        if rec is not None: del rec[nrec0:]            # training records: accepted steps only
        self.c.nsubfb += 1; u = self.hist[-1][1]; tt = t; self._parent_attempt = (float(t), float(h), int(self.c.nsubfb))     # parent id of the sub-step records
        rs = getattr(self, '_rs', None); k0 = self.c.nnewton; l0 = dict(self.c.led.counts) if rs is not None else None     # record only (rhem3 RunStats)
        try:
            self._in_fb = True
            with np.errstate(all='ignore'):
                for hh in tuple(f * h for f in HALVES):
                    u = self._one_step(u, tt, hh); tt += hh; self.c.nrampsteps += 1
        finally:
            self._in_fb = False
            if rs is not None:
                rs.n_passes_subfb += self.c.nnewton - k0; _led_add(rs.led_fallback, counts_delta(self.c.led.counts, l0))
        self._fc = {k: v for k, v in self._fc.items() if k in tuple(float(x[0]) for x in self.hist)}
        if self.hl_flags['eref']: self.e_prev = e_ref0      # hermLOCKED[eref]: a fallback does not change e_ref (an estimate of the rejected attempt is dropped)
        else: self.e_prev = None                         # no estimate for the redone step: the next step starts as a first step (estimate at the predictor)
        return u


HALVES = (0.5, 0.5)
MAX_DEPTH = 4                     # _one_step: depth >= 4 raises; depth 0 = dt/2 ... depth 4 = dt/32 (table: "down to dt/32")
HermLocked = RHEM3HermLocked


def make_hermlocked(p, flags=None, net=False, **kw):
    return RHEM3HermLocked(p, flags=flags, net=net, **kw)


def make_hermlocked_today(p, **kw):
    """hermLOCKED with every flag off = today's locked HERM (the bit-identity control)"""
    return RHEM3HermLocked(p, flags=dict(FLAGS_TODAY), **kw)


def register(name=NAME):
    """REGISTRY[name] in THIS process (registry.py on disk untouched); idempotent"""
    from ..registry import REGISTRY
    REGISTRY[name] = make_hermlocked
    return REGISTRY
