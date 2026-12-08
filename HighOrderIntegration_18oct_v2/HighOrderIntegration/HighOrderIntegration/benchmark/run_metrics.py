"""benchmark/run_metrics.py -- THE per-run metric set of the rHEM3 family (Sanaa, 23 Oct: every run saves every relevant metric).
L009: every metric below is defined HERE, once, with its definition string (DEFS); the rows (evaluate.timed_run, fullT trace
runs) and the ledger sidecar take them from fields() and DEFS, nothing else re-derives them.

Two layers:
  RunStats   the raw, record-only event counts and per-step / per-pass samples the scheme writes while it runs (rhem3
             corrections(), solve_from, RHEM3.step; rhem2._step_body for the sub-step fallback). Plain python increments: never
             charged, never read by the scheme (a decision never depends on them).
  fields(s)  the metric values of one finished run of integrator s, from RunStats + Counters + the ledger + e_log.
Cost metrics (Cmeas, C_<component>, C_L_form, C_fallback_work, C_retry_work, C_feat_excluded, C_bookkeeping_excluded, C_bk_<kind>)
are priced in ONE place, benchmark.group.ledger_cost_fields; their definitions are listed in DEFS too and REQUIRED_ROW_KEYS names
every key a full row must carry (tests/test_run_metrics.py checks presence and finite-or-explicit-NaN).
A value that cannot be formed is NaN (float('nan')), never 0 and never omitted."""
import hashlib, json, math, os
import numpy as np

METRICS_VERSION = 'run_metrics_v3_20261025'      # v3: m_net_withdrawn_steps (g8 rule 8); v2: m_reject_pass_cap, m_refreshes_main, base-arm q_phi / q_D
PASS_HIST_BINS = ('0', '1', '2', '3', '4', '5_9', '10plus')       # passes per main step: 0 (Newton path), 1, 2, 3, 4, 5..9, >= 10
SCHEME_FILES = ('integrators/sanaa/rhem3.py', 'integrators/sanaa/rhem2.py', 'integrators/base.py', 'integrators/registry.py',
                'integrators/sanaa/coefficients.py', 'benchmark/ledger.py', 'benchmark/run_metrics.py')

class RunStats:
    """raw record-only events of one run (see module doc). Attempt kinds: 'main' (the first correction attempt of a step),
    'retry' (the rejected-step retry, rule 5 / legacy u_n restart), 'predfb' (after the predictor fallback), 'first_newton'."""
    COUNTS = ('n_attempts', 'n_attempts_rejected', 'n_passes_rejected', 'n_net_calls_pass', 'n_skip_phi_first', 'n_skip_floor_first',
              'n_skip_gate', 'n_stop_bound', 'n_stop_floor', 'n_stop_phi_first', 'n_stop_accept_phi', 'n_stop_other', 'n_slow_pass',
              'n_rate_gt1', 'n_reject_rate_gt1', 'n_reject_slow_cap', 'n_reject_other', 'n_first_step_reject', 'n_retry_uQ',
              'n_retry_uH', 'n_retry_un', 'n_retry_ok', 'n_setup', 'n_passes_subfb', 'n_main_steps', 'n_passes_main',
              'n_reject_pass_cap', 'n_refresh_attempt', 'n_refreshes_main', 'n_net_withdrawn')
    def __init__(self):
        for k in self.COUNTS: setattr(self, k, 0)
        self.passes_per_step = []      # per main step: correction passes of all its attempts (sub-step fallback passes excluded)
        self.net_per_step = []         # per main step: pass-net calls
        self.stop_k = []               # pass index k of every accepted stop (all attempts)
        self.q_phi = []                # every finite Phi-secant the scheme formed on a pass k >= 1
        self.q_D = []                  # every finite applied-update ratio |D_k| / |D_{k-1}|, k >= 1
        self.retry_log = []            # per retry: dict(t, start='uQ'|'uH'|'u_n', s_Q, thr, ok)
        self.led_fallback = {}         # ledger counts {(comp, key): n} charged inside sub-step fallbacks
        self.led_retry = {}            # ledger counts {(comp, key): n} charged inside rejected-step retries
        self.nnewton_start = None      # Counters.nnewton when the first main step begins (start phase ends)
        self._cur = None
    # ---- attempt life cycle (rhem3 corrections()) ----
    def begin(self, kind):
        self.n_attempts += 1; self._cur = dict(kind=kind, passes=0)
    def on_pass(self, net_ran, skip, q_phi, q_D, k):
        if self._cur is not None: self._cur['passes'] += 1
        if net_ran: self.n_net_calls_pass += 1
        if skip == 'phi_first': self.n_skip_phi_first += 1
        elif skip == 'floor_first': self.n_skip_floor_first += 1
        elif skip == 'gate': self.n_skip_gate += 1
        if k > 0:
            if q_phi is not None and math.isfinite(q_phi): self.q_phi.append(float(q_phi))
            if q_D is not None and math.isfinite(q_D): self.q_D.append(float(q_D))
    def on_rate(self, rho, picard_rate):
        """one rate test value (the arm's own rate: base |d_k|/|D_{k-1}|, corrected_rate |D_k|/|D_{k-1}| after the net)"""
        if rho > 1.0: self.n_rate_gt1 += 1
        elif rho > picard_rate: self.n_slow_pass += 1
    STOP_KEY = {'bound': 'n_stop_bound', 'floor': 'n_stop_floor', 'phi_first': 'n_stop_phi_first', 'accept_phi': 'n_stop_accept_phi'}
    def stop(self, why, k):
        if k is not None: self.stop_k.append(int(k))
        a = self.STOP_KEY.get(why, 'n_stop_other'); setattr(self, a, getattr(self, a) + 1)
        self._cur = None
    def reject(self, why):
        """the open attempt raised (why: 'rate_gt1' | 'slow_cap' | 'pass_cap' | 'other')"""
        if self._cur is not None: self.n_attempts_rejected += 1; self.n_passes_rejected += self._cur['passes']
        if why == 'rate_gt1': self.n_reject_rate_gt1 += 1
        elif why == 'slow_cap': self.n_reject_slow_cap += 1
        elif why == 'pass_cap': self.n_reject_pass_cap += 1
        else: self.n_reject_other += 1
        self._cur = None
    def close_open(self):
        """an attempt left open by an exception the scheme did not classify (e.g. 'corrections diverged', a linear-solver error)"""
        if self._cur is not None: self.reject('other')

def _add(dst, src):
    for k, n in src.items(): dst[k] = dst.get(k, 0) + n

def counts_delta(after, before):
    """{(comp, key): n} charged between two ledger snapshots"""
    return {k: n - before.get(k, 0) for k, n in after.items() if n - before.get(k, 0)}

def file_sha_lf(path):
    """sha256 of the file's bytes with CRLF -> LF (the deployed, LF form; identical on a laptop checkout with autocrlf)"""
    with open(path, 'rb') as fh: b = fh.read()
    return hashlib.sha256(b.replace(b'\r\n', b'\n')).hexdigest()

def scheme_shas():
    """{relative path: LF sha256} of the scheme code files (SCHEME_FILES), one json string for a row"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = {}
    for f in SCHEME_FILES:
        p = os.path.join(root, *f.split('/'))
        out[f] = file_sha_lf(p) if os.path.exists(p) else 'missing'
    return out

NAN = float('nan')

def _stat(v, fn):
    return float(fn(v)) if len(v) else NAN

# ---- the definitions (every key fields() returns + the cost keys of group.ledger_cost_fields) ----
DEFS = {
    'metrics_version': 'the version tag of this metric set (benchmark/run_metrics.METRICS_VERSION)',
    'scheme_rules': "the rHEM3 rule set the run used (option rules_v): 'g7_20261024' (g6 + the two rules of 24 Oct: the 60-pass cap rejects, the floor on |D_k| after the net), 'g6_20261023' (the six global rules of 23 Oct) or 'legacy_1903709' (job 1903709 / a6e9ef8c behaviour)",
    'cost_convention': 'the cost convention of every C_* column (benchmark.group.COST_CONVENTION)',
    'scheme_code_sha256': 'json {file: sha256 of its LF-normalised bytes} of the scheme code (run_metrics.SCHEME_FILES)',
    'arm_opts_json': 'json of the integrator options the run was built with (registry defaults merged with the arm options)',
    'picard_rate_used': 'the slow-pass threshold of the correction passes (rate test rho > picard_rate)',
    'stop_qcap_used': 'the cap q_max of the stop factor q/(1-q), q = min(q_max, rate) (stop_bound exact)',
    'm_passes_total_start_excl': 'correction passes of the run after the start phase = nnewton - nnewton at the first main step (sub-step fallbacks included)',
    'm_passes_total_start_incl': 'correction passes of the whole run, start phase included = nnewton',
    'm_passes_main': 'correction passes of the main steps\' rHEM3 attempts (all attempts; sub-step fallback passes excluded)',
    'm_passes_per_step_mean': 'mean over main steps of the passes of the step\'s rHEM3 attempts (sub-step fallback passes excluded)',
    'm_passes_per_step_max': 'max over main steps of the same passes count',
    **{f'm_passes_hist_{b}': f'number of main steps whose rHEM3 attempts took {b.replace("_", "-").replace("plus", " or more")} passes' for b in PASS_HIST_BINS},
    'm_passes_rejected_attempts': 'passes spent in correction attempts that were rejected (raised)',
    'm_passes_subfb': 'correction passes (nnewton) spent inside sub-step fallbacks',
    'm_net_calls_total': 'every network forward of the run (Counters.nNN: pass net, estimator and predictor nets)',
    'm_net_calls_pass': 'pass-net forwards inside the correction passes',
    'm_net_calls_pass_per_step': 'm_net_calls_pass / nsteps',
    'm_net_skip_phi_first': 'net passes on which the plain-Phi test held before the net (rule 3 / pass_prestop / drop_corr): no net call',
    'm_net_skip_floor_first': 'net passes on which the floor |d_k| <= tol (1 + |u_P|) held before the net (g6 rule 4 / pass_floor net): no net call; always 0 under g7_20261024 (rule 7b: no floor test before the net)',
    'm_net_skip_gate': 'net passes gated off (pass_gate): no net call',
    'm_stop_bound': 'accepted stops by the stop rule\'s bound',
    'm_stop_floor': 'accepted stops by the floor test (g7_20261024: |D_k| <= tol (1 + |u_P|) on the full applied update, net correction included; g6 / legacy: |d_k|, or |D_k| under corrected_rate, by pass_floor)',
    'm_stop_phi_first': 'accepted stops by the plain-Phi test before the net (returns Phi(u_k))',
    'm_stop_accept_phi': 'accepted stops by a rule\'s accept_phi after the net (drop_corr: returns Phi(u_k))',
    'm_stop_other': 'accepted returns by another path (data-lane tight mode, Newton fallback path; g6 / legacy: the 60-pass cap, accepted unconverged)',
    'm_stop_pass_mean': 'mean pass index k of the accepted stops (k = 0 is the first correction)',
    'm_slow_passes': 'rate tests with picard_rate < rate <= 1 (slow passes; the rate the arm\'s rate test uses)',
    'm_rate_gt1': 'rate tests with rate > 1',
    'm_reject_rate_gt1': 'attempts rejected at once because a pass rate exceeded 1 (rule 6; 0 under legacy)',
    'm_reject_slow_cap': 'attempts rejected at the slow-pass cap (the 4th slow pass under rule 2; legacy: no refresh left)',
    'm_reject_pass_cap': 'attempts rejected because the 60-pass cap was reached without the stop bound or the floor holding (g7_20261024 rule 7a; 0 under g6 / legacy, which accept such a step: m_stop_other)',
    'm_net_withdrawn_steps': 'steps in which the net was withdrawn (g8_20261025 rule 8: a pass that would reject the attempt by its rate test while plain Phi still contracts, q_Phi < picard_rate -> plain-Phi passes for the rest of the step; 0 under g7 / g6 / legacy)',
    'm_reject_other': 'attempts rejected by any other exception (divergence, linear-solver failure)',
    'm_first_step_reject': 'first-step attempts rejected (first-step estimate path: corrections did not contract -> sub-step fallback)',
    'm_attempts': 'correction attempts (corrections() calls) of the run',
    'm_attempts_rejected': 'correction attempts that raised',
    'm_retry_uQ': 'rejected-step retries started from u_Q (rule 5: s_Q <= h^3/120 |u_n|)',
    'm_retry_uH': 'rejected-step retries started from u_H (rule 5: s_Q > h^3/120 |u_n|)',
    'm_retry_un': 'legacy rejected-step retries (operators at u_n, same start u_P; legacy_1903709 only)',
    'm_retry_ok': 'rejected-step retries that were accepted',
    'm_nsubfb': 'steps redone by the sub-step fallback (Counters.nsubfb)',
    'm_npredfb': 'predictor fallbacks to the rational predictor (Counters.npredfb)',
    'm_npredguard': 'predictor guard replacements (Counters.npredguard)',
    'm_ninadm': 'inadmissible accepted states (Counters.ninadm)',
    'm_L_builds': 'L builds of the run (ledger L_form[...] count, every component; start ramp and sub-step fallbacks included)',
    'm_L_builds_per_step': 'm_L_builds / nsteps (start phase and fallbacks included)',
    'm_Einv_setups': 'E^-1 operator set-ups of the rHEM3 steps (rhem3 setup() calls; start-ramp set-ups not included)',
    'm_refreshes': 'in-pass L refresh recomputes of the whole run (Counters.nLrefresh; start ramp and sub-step fallbacks included)',
    'm_refreshes_main': "in-pass L refresh recomputes inside the main steps' rHEM3 correction attempts only (start ramp and sub-step fallbacks excluded; 0 under rule 2 where the refresh is a no-op)",
    'm_f_calls': 'right-hand-side evaluations f (Counters.nf)',
    'm_jv_calls': 'Jacobian-vector products / tangents (Counters.nJ)',
    'm_q_phi_median': "median of the Phi-secants formed on passes k >= 1 (net arms: the scheme's secant; a pure Picard pass with no net: |d_k| / |d_{k-1}|, which is its Phi-secant; NaN when none)",
    'm_q_phi_max': 'max of the same',
    'm_q_D_median': 'median of the applied-update ratios |D_k| / |D_{k-1}|, k >= 1, every Picard pass (base: D = d, q_D = |d_k| / |d_{k-1}|; NaN when none)',
    'm_q_D_max': 'max of the same',
    'm_crate_end': 'the carried Picard contraction rate crate_p at the end of the run',
    'm_e_prev_median': 'median of the step error estimates e_prev of the run (e_log; NaN when none)',
    'm_e_prev_max': 'max of the same',
    # cost keys (priced in benchmark.group.ledger_cost_fields; listed here so the row meta defines them)
    'Cmeas': 'ledger cost of the run in f-equivalents under cost_convention (feature builds and bookkeeping excluded, nets at arithmetic price)',
    'C_main': 'Cmeas part booked in ledger component main', 'C_pass': 'Cmeas part in component pass (the correction residuals G)',
    'C_pred': 'Cmeas part in component pred', 'C_est': 'Cmeas part in component est', 'C_start': 'Cmeas part in component start',
    'C_einv': 'Cmeas part in component einv (E^-1 set-up and application)',
    'C_L_form': 'Cmeas part of the L_form[...] keys (L builds), every component',
    'C_nn_arith': 'Cmeas part of the network forwards at the arithmetic price',
    'C_fallback_work': 'Cmeas-convention price of every charge made inside sub-step fallbacks (a subset of Cmeas across components)',
    'C_retry_work': 'Cmeas-convention price of every charge made inside rejected-step retries (a subset of Cmeas across components)',
    'C_feat_excluded': 'price of the excluded feature builds (never in Cmeas)',
    'C_bookkeeping_excluded': 'price of the excluded bookkeeping charges (never in Cmeas)',
    **{f'C_bk_{k}': f'C_bookkeeping_excluded part of kind {k}' for k in ('est', 'secant', 'guess', 'tests')},
    'wall': 'plain measured wall time of the reported run (s)',
    'err': 'relative 2-norm error at T against the reference',
}

SCHEME_KEYS = tuple(k for k in DEFS if k.startswith('m_')) + ('metrics_version', 'scheme_rules', 'scheme_code_sha256', 'arm_opts_json',
                                                                'picard_rate_used', 'stop_qcap_used')
COST_KEYS = ('Cmeas', 'C_main', 'C_pass', 'C_pred', 'C_est', 'C_start', 'C_einv', 'C_L_form', 'C_nn_arith', 'C_fallback_work', 'C_retry_work',
             'C_feat_excluded', 'C_bookkeeping_excluded', 'C_bk_est', 'C_bk_secant', 'C_bk_guess', 'C_bk_tests', 'cost_convention')
REQUIRED_ROW_KEYS = SCHEME_KEYS + COST_KEYS + ('wall', 'err')

def _json_opts(o):
    def ok(v):
        if isinstance(v, (str, int, float, bool)) or v is None: return v
        if isinstance(v, (list, tuple)) and all(isinstance(x, (str, int, float, bool)) or x is None for x in v): return list(v)
        return f'<{type(v).__name__}>'
    return json.dumps({k: ok(v) for k, v in sorted(o.items())}, sort_keys=True)

def fields(s):
    """the scheme metrics of one finished run of integrator s (SCHEME_KEYS). Schemes without RunStats (comparators) get NaN for the
    rHEM3-only counts. Cost keys are NOT here (group.ledger_cost_fields)."""
    c = s.c; rs = getattr(s, '_rs', None); led = getattr(c, 'led', None)
    g = lambda k: float(getattr(c, k, NAN))
    out = dict(metrics_version=METRICS_VERSION, scheme_rules=str(getattr(s, 'rules_v', '')) or 'n/a', scheme_code_sha256=json.dumps(scheme_shas(), sort_keys=True),
               arm_opts_json=_json_opts(getattr(s, 'opts', {}) or {}), picard_rate_used=float(getattr(s, '_picard_rate', NAN)), stop_qcap_used=float(getattr(s, '_qcap', NAN)))
    ns = float(getattr(c, 'nsteps', 0) or 0); per = (lambda x: x / ns if ns > 0 else NAN)
    nL = float(sum(n for (comp, key), n in led.counts.items() if str(key).startswith('L_form['))) if led is not None else NAN
    out.update(m_net_calls_total=g('nNN'), m_nsubfb=g('nsubfb'), m_npredfb=g('npredfb'), m_npredguard=g('npredguard'), m_ninadm=g('ninadm'),
               m_L_builds=nL, m_L_builds_per_step=per(nL), m_refreshes=g('nLrefresh'), m_f_calls=g('nf'), m_jv_calls=g('nJ'),
               m_passes_total_start_incl=g('nnewton'), m_crate_end=float(getattr(s, 'crate_p', NAN)))
    el = [float(e) for _, e in getattr(s, 'e_log', []) if e is not None and math.isfinite(float(e))]
    out.update(m_e_prev_median=_stat(el, np.median), m_e_prev_max=_stat(el, np.max))
    if rs is None:
        for k in SCHEME_KEYS:
            out.setdefault(k, NAN)
        return out
    pps = rs.passes_per_step
    out.update(m_passes_total_start_excl=(g('nnewton') - rs.nnewton_start) if rs.nnewton_start is not None else NAN,
               m_passes_main=float(rs.n_passes_main), m_passes_per_step_mean=_stat(pps, np.mean), m_passes_per_step_max=_stat(pps, np.max),
               m_passes_rejected_attempts=float(rs.n_passes_rejected), m_passes_subfb=float(rs.n_passes_subfb),
               m_net_calls_pass=float(rs.n_net_calls_pass), m_net_calls_pass_per_step=per(rs.n_net_calls_pass),
               m_net_skip_phi_first=float(rs.n_skip_phi_first), m_net_skip_floor_first=float(rs.n_skip_floor_first), m_net_skip_gate=float(rs.n_skip_gate),
               m_stop_bound=float(rs.n_stop_bound), m_stop_floor=float(rs.n_stop_floor), m_stop_phi_first=float(rs.n_stop_phi_first),
               m_stop_accept_phi=float(rs.n_stop_accept_phi), m_stop_other=float(rs.n_stop_other), m_stop_pass_mean=_stat(rs.stop_k, np.mean),
               m_slow_passes=float(rs.n_slow_pass), m_rate_gt1=float(rs.n_rate_gt1), m_reject_rate_gt1=float(rs.n_reject_rate_gt1),
               m_reject_slow_cap=float(rs.n_reject_slow_cap), m_reject_pass_cap=float(rs.n_reject_pass_cap), m_net_withdrawn_steps=float(rs.n_net_withdrawn), m_reject_other=float(rs.n_reject_other), m_first_step_reject=float(rs.n_first_step_reject),
               m_attempts=float(rs.n_attempts), m_attempts_rejected=float(rs.n_attempts_rejected),
               m_retry_uQ=float(rs.n_retry_uQ), m_retry_uH=float(rs.n_retry_uH), m_retry_un=float(rs.n_retry_un), m_retry_ok=float(rs.n_retry_ok),
               m_Einv_setups=float(rs.n_setup), m_refreshes_main=float(rs.n_refreshes_main),
               m_q_phi_median=_stat(rs.q_phi, np.median), m_q_phi_max=_stat(rs.q_phi, np.max), m_q_D_median=_stat(rs.q_D, np.median), m_q_D_max=_stat(rs.q_D, np.max))
    h = {b: 0 for b in PASS_HIST_BINS}
    for p in pps:
        h['10plus' if p >= 10 else ('5_9' if p >= 5 else str(int(p)))] += 1
    out.update({f'm_passes_hist_{b}': float(h[b]) for b in PASS_HIST_BINS})
    for k in SCHEME_KEYS: out.setdefault(k, NAN)
    return out

def subsets(s):
    """the ledger count subsets priced as their own cost columns (C_<name>_work): {'fallback': counts, 'retry': counts}"""
    rs = getattr(s, '_rs', None)
    return {} if rs is None else {'fallback': dict(rs.led_fallback), 'retry': dict(rs.led_retry)}

def check_row(row):
    """[(key, why)] of REQUIRED_ROW_KEYS missing from a row or holding neither a finite number nor an explicit NaN / a string"""
    bad = []
    for k in REQUIRED_ROW_KEYS:
        if k not in row: bad.append((k, 'missing')); continue
        v = row[k]
        if isinstance(v, str): continue
        try: x = float(v)
        except (TypeError, ValueError): bad.append((k, f'not a number: {v!r}')); continue
        if math.isinf(x) and k != 'err': bad.append((k, 'infinite'))
    return bad
