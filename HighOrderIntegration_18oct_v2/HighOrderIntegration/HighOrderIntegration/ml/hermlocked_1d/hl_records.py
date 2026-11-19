"""hl_records.py -- the RECORDS of a hermLOCKED (1-D) run (campaign spec v2, HERM_LOCKED_campaigns_spec_v2_20261118.md, Sections 3.2
and 9; Section 10's record checks).  RECORD ONLY: nothing here changes a state, a counter, the ledger or a decision of the scheme.

How it records (no edit of integrators/sanaa/hermlocked.py): HLRecorder.attach(s) installs, on ONE scheme instance,
  - instance wrappers of s._step_body, s._one_step and s._hl_exit (each calls the original and returns its result unchanged);
  - wrappers of the RunStats methods s._rs.begin / stop / reject (the attempt life cycle the scheme already reports);
  - a wrapper of the stop rule s._stop_rule.fn (called once per full-step pass with the pass's values; its result is returned as is);
  - s.opts['ramp_recorder'] (the existing record-only hook of the one-step solve: start sub-steps and fallback pieces).
Every value is read from arguments the scheme passes, from attributes it already sets, or by numpy on arrays it passes
(np.linalg.norm here is not a ledger charge: only the scheme's _V / charge calls are).  The ledger is only snapshotted (dict copy).
The records-on / records-off bit-identity (states, counters, ledger, bookkeeping kinds, e_log, run metrics) is tested on the toys of
test_hermlocked_1d.py, flags off and on, with and without forced rejections (test_hl_records_driver.py).

The exit values (T, j, k + j) are recorded on EVERY exit test: the wrapper of s._hl_exit evaluates the pure hermlocked.exit_rejects
with the same arguments before calling the original (which repeats the same pure arithmetic and decides).

Column names: SEC9 (one list per file; the names are the Section 9 phrases in snake case, the same list for both codes -- the
3-D lane is asked to use this list).  COLUMN_DEFS defines every column (the README is written from it)."""
import os, sys, json, math, hashlib, socket, datetime, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))          # .../HighOrderIntegration (the package dir)

# ------------------------------------------------------------------------------------------------ Section 9 column lists
PROVENANCE_COLUMNS = ('branch', 'commit', 'sha256_hermlocked', 'sha256_scheme_files', 'flag_states', 'preset', 'backend',
                      'price_table_id', 'price_table_sha256', 'reference_id', 'reference_sha256', 'node', 'date')
RUN_COLUMNS = ('scheme', 'arm', 'dimension', 'case_code', 'case_in_words', 'M_or_grid', 'N', 'dt', 'time_window', 'status', 'reason',
               'time_reached', 'counted_steps', 'short', 'full_steps_accepted',
               'full_steps_rejected_rate', 'full_steps_rejected_exit_rule', 'full_steps_rejected_non_finite',
               'full_steps_rejected_solver_failure', 'full_steps_rejected_inadmissible_state', 'full_steps_rejected_other',
               'steps_fell_back',
               *[f'pieces_attempted_depth{d}' for d in range(5)], *[f'pieces_accepted_depth{d}' for d in range(5)],
               *[f'pieces_rejected_depth{d}' for d in range(5)], 'deepest_level',
               'passes_total', 'passes_accepted_full_steps', 'passes_rejected_attempts', 'passes_pieces', 'passes_start',
               'steps_ended_theta', 'steps_ended_threshold',
               'hist_passes_1', 'hist_passes_2', 'hist_passes_3', 'hist_passes_4', 'hist_passes_5_9', 'hist_passes_10_20',
               'largest_pass_count_full_step_attempt', 'Nbar_k', 'q_k', 'exit_tests', 'exit_rejects', 'predictor_guard_events',
               'steps_no_eref', 'retries_removed', 'slow_passes_ignored',
               'C', 'C_start', 'C_predictor', 'C_passes', 'C_L_formation', 'C_estimate', 'C_rejected_attempts', 'C_pieces', 'C_other',
               'C_estimate_Einv_action', 'ledger_counts', 'err_T_rel_l2', 'err_T_rel_linf', 'reference_floor')
RUNS_CSV = PROVENANCE_COLUMNS + RUN_COLUMNS
STEPS_CSV = ('run', 'step_index', 'time', 'outcome', 'passes', 'stop_kind', 'stop_pass', 'reject_reason', 'reject_pass', 'norm_d0',
             'norm_d_at_stop', 'q_at_stop', 'tau_nu', 'theta_eref', 'eref_existed', 'eref_before', 'eref_after', 'estimate_new',
             'estimate_new_bound', 'estimate_new_exact', 'carried_rate_start', 'predictor_kind', 'guard_fired', 'pieces',
             'deepest_level', 'passes_in_pieces')
PASSES_CSV = ('run', 'step', 'kind', 'piece_id', 'depth', 'h', 'k', 'norm_d', 'q', 'F_q_norm_d', 'decision', 'exit_T', 'exit_j',
              'exit_k_plus_j', 'L_reformed', 'reformation_count', 'gmres_iters_real', 'gmres_iters_complex', 'gmres_tol', 'warm_start')
PIECES_CSV = ('run', 'step', 'piece_id', 'parent_id', 'time', 'size', 'depth', 'passes', 'outcome', 'reason', 'cost')
START_CSV = ('run', 'substep', 'parent_id', 'time', 'size', 'depth', 'passes', 'outcome', 'reason', 'cost')
STEPS_LEDGER_CSV = ('run', 'step_index', 'component', 'key', 'count')
SEC9 = dict(runs=RUNS_CSV, steps=STEPS_CSV, passes=PASSES_CSV, pieces=PIECES_CSV, start=START_CSV, steps_ledger=STEPS_LEDGER_CSV)

REJECT_REASONS = ('rate', 'exit_rule', 'non_finite', 'solver_failure', 'inadmissible_state', 'other')
NAN = float('nan')

COLUMN_DEFS = {
    # provenance
    'branch': 'git branch of the code tree the run used (or the stamp given to the driver when the tree has no git)',
    'commit': 'git commit of that tree (or the stamp)',
    'sha256_hermlocked': 'sha256 (LF-normalised bytes) of integrators/sanaa/hermlocked.py',
    'sha256_scheme_files': 'json {path: sha256 LF} of the scheme files under hermlocked.py and of the records / driver files (SCHEME_FILES)',
    'flag_states': 'json {flag: bool} of the six hermLOCKED flags (threshold, no_retry, no_slow, exit_rule, eref, start_tol) and of the tested switch piece_tol (not in the lock)',
    'preset': "3-D preset; 1-D: 'n/a (1-D)'",
    'backend': "the linear back-end name (s.lin.name): 'banded' = benchmark/protocols.py BACKEND default",
    'price_table_id': 'path of the (family, M) price table the run was priced on ("" when not priced)',
    'price_table_sha256': 'sha256 of that table ("" when not priced)',
    'reference_id': 'path of the Radau IIA reference (refcache) ("" when none)',
    'reference_sha256': 'hash of u_ref(T) recorded by refcache ("" when none)',
    'node': 'host name', 'date': 'UTC date and time of the run (ISO 8601)',
    # per run
    'scheme': "'hermLOCKED' (the lock's counters below are written under this name)",
    'arm': "'all_flags_on' (campaign) or 'all_flags_off' (control / identity: today's HERM)",
    'dimension': "'1-D'", 'case_code': 'case id (setting key __M<M>)', 'case_in_words': 'the setting in words',
    'M_or_grid': 'grid points M', 'N': 'N_t = T / dt (planned steps; the first 3 levels are the start)', 'dt': 'Delta t = T / N',
    'time_window': "'t0..T'", 'status': "'ok' | 'failed' (a fallback past dt/32 or another exception) | 'unstable' (non-finite / error > 10)",
    'reason': 'the failure message ("" when ok)', 'time_reached': 'the last time with an accepted state (= T when ok)',
    'counted_steps': 'N - 3 (the step records of a completed run)', 'short': '1 when N - 3 < 10 (fewer than 10 counted steps), else 0',
    'full_steps_accepted': 'steps accepted as full steps (step records, outcome full)',
    'full_steps_rejected_rate': 'steps whose full-step attempt was rejected by the rate test (q_k > 1; flags off also the slow-pass cap)',
    'full_steps_rejected_exit_rule': 'steps rejected by the exit rule (k + j > 19)',
    'full_steps_rejected_non_finite': 'steps rejected on a non-finite |d_k|, q_k or iterate (NaN guard / corrections diverged)',
    'full_steps_rejected_solver_failure': 'steps rejected by a linear-solver failure (LinAlgError)',
    'full_steps_rejected_inadmissible_state': 'steps whose accepted state failed the accept guard (non-finite, too large, inadmissible)',
    'full_steps_rejected_other': 'steps rejected for any other reason (60-pass cap, unclassified exception); 0 is expected under the lock',
    'steps_fell_back': 'steps redone by the fallback pieces (= Counters.nsubfb)',
    **{f'pieces_attempted_depth{d}': f'fallback pieces attempted at depth {d} (size dt/2^{d + 1})' for d in range(5)},
    **{f'pieces_accepted_depth{d}': f'fallback pieces at depth {d} whose own solve was accepted' for d in range(5)},
    **{f'pieces_rejected_depth{d}': f'fallback pieces at depth {d} whose own solve failed (halved; at depth 4 the run fails)' for d in range(5)},
    'deepest_level': 'deepest fallback-piece depth reached (-1: no fallback)',
    'passes_total': 'every correction pass of the run (= Counters.nnewton = rows of passes.csv)',
    'passes_accepted_full_steps': 'passes of the accepted full-step attempts',
    'passes_rejected_attempts': 'passes of the rejected full-step attempts',
    'passes_pieces': 'passes of the fallback pieces (every depth)', 'passes_start': 'passes of the start sub-steps',
    'steps_ended_theta': 'accepted full steps ended by the theta test', 'steps_ended_threshold': 'accepted full steps ended by the threshold',
    'hist_passes_1': 'accepted full steps with 1 pass', 'hist_passes_2': '... with 2 passes', 'hist_passes_3': '... with 3 passes',
    'hist_passes_4': '... with 4 passes', 'hist_passes_5_9': '... with 5 to 9 passes', 'hist_passes_10_20': '... with 10 to 20 passes '
    '(a count of more than 20 passes is not a bin: it cannot occur under the lock and is caught by the check)',
    'largest_pass_count_full_step_attempt': 'largest pass count of one full-step attempt (accepted or rejected)',
    'Nbar_k': 'all passes after the start (rejected attempts and pieces included) / counted steps',
    'q_k': 'median of the measured rates |d_k| / |d_(k-1)|, k >= 1, over the full-step passes (all attempts)',
    'exit_tests': 'exit-rule tests (pass k >= 2 with no other decision)', 'exit_rejects': 'exit-rule rejects',
    'predictor_guard_events': 'predictor guard replacements (Counters.npredguard)',
    'steps_no_eref': 'full-step attempts entered with no e_ref (threshold-only loop; hermlocked.n_threshold_only_steps)',
    'retries_removed': 'rejected full steps that today would have retried (hermlocked.n_retry_removed)',
    'slow_passes_ignored': 'passes with a rate in (0.98, 1] that today would count as slow (hermlocked.n_slow_ignored)',
    'C': 'headline cost, f-equivalents: the stored campaign convention hermes_1d_v1 (hermes_core.price_record, the same code): ledger '
         'counts x the (family, M) prices / price of f, start excluded, features and bookkeeping excluded, the estimates counted (their '
         'norms excluded). NaN when not priced',
    'C_start': 'cost of the start (start-component charges, same prices)',
    'C_predictor': "kept charges of ledger component 'pred' after the start",
    'C_passes': 'kept charges inside the full-step correction attempts (from the attempt begin to its accept / reject; all attempts)',
    'C_L_formation': 'kept L_form[...] charges after the start, every context (a key subset, not a part of the partition)',
    'C_estimate': "the counted estimates: bookkeeping kind 'est' without its norms, plus ledger component 'est', after the start",
    'C_rejected_attempts': 'the part of C_passes inside rejected attempts',
    'C_pieces': 'kept charges inside the fallback pieces, every depth',
    'C_other': 'C - C_predictor - C_passes - C_estimate - C_pieces: the step overhead outside those (L(u_n), the L and E^-1 set-up at u_P '
               'before pass 0, history f evaluations, accept-guard vector work)',
    'C_estimate_Einv_action': "cost of the estimate's E^-1 actions (bookkeeping kind 'est': one action = the gbtrs / wood_apply / "
                              "dense_solve of the real and complex shifts + caxpy + 1 axpy); part of C under the stored convention (open point O2)",
    'ledger_counts': 'json [[component, key, count], ...] of the whole run (start included)',
    'err_T_rel_l2': 'relative l2 error at T against the Radau IIA reference (NaN when no reference)',
    'err_T_rel_linf': 'relative max-norm error at T', 'reference_floor': 'the reference floor recorded by refcache',
    # per step
    'run': 'run id (case_code__N<N>__<arm>)', 'step_index': 'counted step 1 .. N - 3', 'time': 'time at the start of the step',
    'outcome': "'full' (accepted as a full step) | 'fell_back' (redone by pieces) | 'failed' (the run stopped in this step)",
    'passes': 'full-step passes of the step (all attempts; pieces excluded)',
    'stop_kind': "'theta' | 'threshold' ('' when the step fell back)", 'stop_pass': 'pass index k of the accepting pass',
    'reject_reason': 'reason of the rejected full-step attempt (REJECT_REASONS; "" when none)', 'reject_pass': 'its pass index k',
    'norm_d0': '|d_0| of the first attempt', 'norm_d_at_stop': '|d_k| at the accepting pass', 'q_at_stop': 'the q the tests used at the accepting pass',
    'tau_nu': 'tau nu = tau (1 + |u_P|) of the step', 'theta_eref': 'theta e_ref the theta test used (NaN when no e_ref)',
    'eref_existed': '1 when the step had an e_ref', 'eref_before': 'e_ref before the step (NaN: none)', 'eref_after': 'e_ref after the step',
    'estimate_new': 'the estimate of the step (e appended to e_log; NaN when the step fell back)',
    'estimate_new_bound': '3-D: the bound estimate (3/10) h |alpha|; 1-D: NaN (not formed)',
    'estimate_new_exact': 'the exact estimate |h E^-1 (3/10) alpha| (1-D: = estimate_new)',
    'carried_rate_start': 'the carried rate c at the start of the step', 'predictor_kind': "'rational' ('rational+fallback' if the rational fallback ran)",
    'guard_fired': '1 when the predictor guard replaced u_P', 'pieces': 'fallback pieces attempted in the step (every depth)',
    'deepest_level': 'deepest piece depth of the step (-1: none)', 'passes_in_pieces': 'passes of the pieces of the step',
    # per pass
    'step': 'step_index (0 for the start)', 'kind': "'full' | 'piece' | 'start'", 'piece_id': 'piece / start sub-step id ("" for full)',
    'depth': 'piece depth (0 = dt/2; start: halving depth of the sub-step)', 'h': 'the step of the solve', 'k': 'pass index from 0',
    'norm_d': '|d_k|', 'q': 'the rate the tests used: full step k >= 1 |d_k| / |d_(k-1)|, k = 0 min(1, c); piece / start: min(1, rate), k = 0: 1',
    'F_q_norm_d': 'full step: F(q_k) |d_k| (the theta test value); piece / start: min(1, q_k) |d_k| (their accept value)',
    'decision': "'continue' | 'accept_theta' | 'accept_threshold' | 'accept' (piece / start) | 'reject_<reason>'",
    'exit_T': 'exit target T on an exit test (NaN when no test)', 'exit_j': 'j of the exit test (inf: q >= 1)', 'exit_k_plus_j': 'k + j',
    'L_reformed': '1 when L was re-formed after this pass (before the next one)', 'reformation_count': 'pieces / start: L re-formations of the solve so far',
    'gmres_iters_real': '3-D only (NaN in 1-D: banded direct solves)', 'gmres_iters_complex': '3-D only (NaN)', 'gmres_tol': '3-D only (NaN)',
    'warm_start': '3-D only (NaN)',
    # per piece / start
    'parent_id': 'id of the piece (sub-step) whose failure created this one ("" at the top level)', 'size': 'h of the piece / sub-step',
    'substep': 'start sub-step id', 'cost': 'priced own cost of the piece / sub-step (its own solve; halves excluded), NaN when not priced',
    'reason': 'failure message ("" when accepted)',
    'component': 'ledger component', 'key': 'ledger key', 'count': 'charges of that (component, key) in the step',
}
# 'outcome' of a piece: 'accepted' | 'halved' (own solve failed, two halves follow) | 'failed' (own solve failed at depth 4: run stops)
COLUMN_DEFS_PIECE_OUTCOME = "pieces / start: 'accepted' | 'halved' (own solve failed; two halves follow) | 'failed' (failed at depth 4)"

# the files whose hashes are recorded (scheme files under hermlocked.py, the production path, records and driver)
SCHEME_FILES = ('integrators/sanaa/hermlocked.py', 'integrators/sanaa/rhem3.py', 'integrators/sanaa/rhem2.py',
                'integrators/sanaa/coefficients.py', 'integrators/base.py', 'integrators/registry.py', 'integrators/linear/banded.py',
                'integrators/linear/solvers.py', 'benchmark/ledger.py', 'benchmark/run_metrics.py', 'benchmark/protocols.py',
                'ml/hermes_1d_rerun/hermes_core.py', 'ml/hermes_1d_rerun/hermes_cases.py', 'ml/hermes_1d_rerun/hermes_scheme.py',
                'ml/hermlocked_1d/hl_records.py', 'ml/hermlocked_1d/hl_driver.py')


def sha_lf(path):
    with open(path, 'rb') as fh: b = fh.read()
    return hashlib.sha256(b.replace(b'\r\n', b'\n')).hexdigest()


def _file_of(f, pkg_root=None):
    """where SCHEME_FILES entry f was imported from: hermlocked.py = the loaded module's file; the records / driver = this folder;
    the rest = the imported HighOrderIntegration package (pkg_root overrides)"""
    if f.startswith('ml/hermlocked_1d/'): return os.path.join(HERE, os.path.basename(f))
    if f == 'integrators/sanaa/hermlocked.py':
        m = sys.modules.get('HighOrderIntegration.integrators.sanaa.hermlocked')
        if m is not None and getattr(m, '__file__', None): return m.__file__
    if pkg_root is None:
        pk = sys.modules.get('HighOrderIntegration')
        pkg_root = os.path.dirname(pk.__file__) if pk is not None and getattr(pk, '__file__', None) else PKG_ROOT
    return os.path.join(pkg_root, *f.split('/'))


def code_hashes(pkg_root=None):
    """{relative path: LF sha256} of SCHEME_FILES, each read where it was imported from (_file_of)"""
    out = {}
    for f in SCHEME_FILES:
        p = _file_of(f, pkg_root); out[f] = sha_lf(p) if os.path.isfile(p) else 'missing'
    return out


def git_stamp(path):
    """(branch, commit) of the git tree holding path; ('', '') without git"""
    try:
        br = subprocess.run(['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=path, capture_output=True, text=True, timeout=20).stdout.strip()
        cm = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=path, capture_output=True, text=True, timeout=20).stdout.strip()
        return br, cm
    except Exception:
        return '', ''


# ------------------------------------------------------------------------------------------------ the recorder
def _nrm(v):
    return float(np.linalg.norm(v))


def _reason_of(msg, fb_reason=None):
    """classify a rejection message into REJECT_REASONS"""
    m = str(msg or '')
    if fb_reason and fb_reason[0] == 'exit_rule' or m.startswith('exit rule'): return 'exit_rule'
    if fb_reason and fb_reason[0] == 'rate_nonfinite': return 'non_finite'
    if 'non-finite' in m or 'diverged' in m: return 'non_finite'
    if 'LinAlgError' in m: return 'solver_failure'
    if 'inadmissible' in m: return 'inadmissible_state'
    if 'pass rate > 1' in m or 'do not contract' in m or 'did not contract' in m: return 'rate'
    return 'other'


class HLRecorder:
    """the per-run records of ONE hermLOCKED run (attach before advance; one recorder per scheme instance)"""
    def __init__(self, run_id=''):
        self.run_id = run_id
        self.passes = []; self.steps = []; self.pieces = []; self.start = []; self.steps_ledger = []
        self.exit_tests = []                 # every exit test: dict(step, k, nd, q, T, j, kpj, reject)
        self.attempts = []                   # dict(step, kind, passes, outcome, reason, k_reject, led (delta), bkk (delta))
        self._step = None; self._att = None; self._pstack = []; self._npiece = 0; self._nstart = 0
        self.led_pieces = {}; self.led_attempts = {}; self.led_rejected = {}; self.bkk_pieces = {}; self.bkk_attempts = {}; self.bkk_rejected = {}
        self.s = None

    # ---------------------------------------------------------------- attach
    def attach(self, s):
        if self.s is not None: raise RuntimeError('HLRecorder: one recorder per scheme instance')
        self.s = s; rs = s._rs
        sb0, os0, ex0, oss0 = s._step_body, s._one_step, s._hl_exit, s._one_step_solve
        H = sys.modules[type(s).__module__]
        b0, st0, rj0 = rs.begin, rs.stop, rs.reject
        rule0 = s._stop_rule

        def step_body(t, h):
            self._step_begin(t, h)
            try: u = sb0(t, h)
            except BaseException as e:
                self._step_end(None, e); raise
            self._step_end(u, None); return u

        def one_step(u0, t0, h, prev=None, depth=0):
            self._piece_begin(t0, h, depth)
            try: u = os0(u0, t0, h, prev=prev, depth=depth)
            except BaseException as e:
                self._piece_end(None, e); raise
            self._piece_end(u, None); return u

        def one_step_solve(u0, t0, h, prev=None):
            try: return oss0(u0, t0, h, prev=prev)
            except BaseException as e:
                p = self._pstack[-1] if self._pstack else None
                if p is not None: p['err'] = f'{type(e).__name__}: {str(e)[:120]}'
                raise

        def hl_exit(it, nd, rate, ntol, theta, rs_):
            rej, T, j = H.exit_rejects(it, nd, rate, ntol, theta, s.e_prev)     # pure (no charge): the values the original decides on
            if T is not None:
                kpj = (math.inf if j == math.inf else int(it) + int(j))
                self.exit_tests.append(dict(step=self._step_index(), k=int(it), nd=float(nd), q=float(rate), T=float(T),
                                            j=(math.inf if j == math.inf else int(j)), kpj=kpj, reject=bool(rej)))
                r = self._prow(int(it))
                if r is not None: r.update(exit_T=float(T), exit_j=(math.inf if j == math.inf else int(j)), exit_k_plus_j=kpj)
            return ex0(it, nd, rate, ntol, theta, rs_)

        def begin(kind):
            self._att_begin(kind); return b0(kind)

        def stop(why, k):
            self._att_stop(why, k); return st0(why, k)

        def reject(why):
            self._att_reject(why, rs._cur is not None); return rj0(why)

        def rule_fn(x):
            e = rule0.fn(x); self._full_pass(x, e); return e

        s._step_body = step_body; s._one_step = one_step; s._hl_exit = hl_exit; s._one_step_solve = one_step_solve
        rs.begin = begin; rs.stop = stop; rs.reject = reject
        s._stop_rule = rule0._replace(fn=rule_fn)
        s.opts['ramp_recorder'] = self
        return self

    # ---------------------------------------------------------------- helpers
    def _step_index(self):
        return self._step['step_index'] if self._step is not None else 0

    def _snap(self):
        L = self.s.c.led
        return dict(L.counts), dict(L.bk_kinds)

    @staticmethod
    def _delta(a, b):
        return {k: n - b.get(k, 0) for k, n in a.items() if n - b.get(k, 0)}

    @staticmethod
    def _add(dst, src):
        for k, n in src.items(): dst[k] = dst.get(k, 0) + n

    def _prow(self, k):
        """the open attempt's pass row k (None if absent)"""
        if self._att is None: return None
        return self._att['rows'].get(k)

    # ---------------------------------------------------------------- steps
    def _step_begin(self, t, h):
        s = self.s; c = s.c
        n = len(self.steps) + 1
        self._step = dict(run=self.run_id, step_index=n, time=float(t), h=float(h), outcome='', passes=0, stop_kind='', stop_pass='',
                          reject_reason='', reject_pass='', norm_d0=NAN, norm_d_at_stop=NAN, q_at_stop=NAN, tau_nu=NAN, theta_eref=NAN,
                          eref_existed='', eref_before=(NAN if s.e_prev is None else float(s.e_prev)), eref_after=NAN,
                          estimate_new=NAN, estimate_new_bound=NAN, estimate_new_exact=NAN, carried_rate_start=float(s.crate_p),
                          predictor_kind='rational', guard_fired=0, pieces=0, deepest_level=-1, passes_in_pieces=0)
        self._s0 = dict(nnewton=c.nnewton, nsubfb=c.nsubfb, npredguard=c.npredguard, npredfb=c.npredfb, nelog=len(s.e_log),
                        led=self._snap(), npass_rows=len(self.passes))
        self._step_atts = []

    def _step_end(self, u, exc):
        s = self.s; c = s.c; st = self._step; s0 = self._s0
        fell = c.nsubfb > s0['nsubfb']
        st['outcome'] = 'failed' if exc is not None else ('fell_back' if fell else 'full')
        piece_passes = sum(1 for r in self.passes[s0['npass_rows']:] if r['kind'] == 'piece')
        st['passes'] = (c.nnewton - s0['nnewton']) - piece_passes
        st['passes_in_pieces'] = piece_passes
        st['guard_fired'] = int(c.npredguard > s0['npredguard'])
        if c.npredfb > s0['npredfb']: st['predictor_kind'] = 'rational+fallback'
        st['eref_after'] = NAN if s.e_prev is None else float(s.e_prev)
        if len(s.e_log) > s0['nelog'] and not fell and exc is None:
            e = float(s.e_log[-1][1]); st['estimate_new'] = e; st['estimate_new_exact'] = e
        atts = self._step_atts
        for a in atts:
            if a['reason'] == 'pending': a['reason'] = _reason_of(getattr(s, '_rej_reason', ''))
        if atts:
            a0 = atts[0]
            st['norm_d0'] = a0['nd0']; st['tau_nu'] = a0['tau_nu']; st['theta_eref'] = a0['theta_eref']; st['eref_existed'] = a0['eref_existed']
            acc = [a for a in atts if a['outcome'] == 'accepted']
            rej = [a for a in atts if a['outcome'] == 'rejected']
            if acc and not fell:
                a = acc[-1]; st['stop_kind'] = a['stop_kind']; st['stop_pass'] = a['k_stop']; st['norm_d_at_stop'] = a['nd_stop']; st['q_at_stop'] = a['q_stop']
            if rej:
                a = rej[-1]; st['reject_reason'] = a['reason']; st['reject_pass'] = a['k_reject']
            if fell and not rej:          # accepted attempt but the accept guard failed: inadmissible state
                st['reject_reason'] = 'inadmissible_state' if c.ninadm else _reason_of(getattr(s, '_rej_reason', ''))
        elif fell:
            st['reject_reason'] = _reason_of(getattr(s, '_rej_reason', ''))
        pcs = [p for p in self.pieces if p['step'] == st['step_index']]
        st['pieces'] = len(pcs); st['deepest_level'] = max([p['depth'] for p in pcs], default=-1)
        led1, bkk1 = self._snap(); d = self._delta(led1, s0['led'][0])
        for (comp, key), n in sorted(d.items()):
            self.steps_ledger.append(dict(run=self.run_id, step_index=st['step_index'], component=comp, key=key, count=int(n)))
        st['_bkk'] = self._delta(bkk1, s0['led'][1]); st['_led'] = d
        self.steps.append(st); self._step = None

    # ---------------------------------------------------------------- full-step attempts and passes
    def _att_begin(self, kind):
        s = self.s
        uP = getattr(s, '_att_uP', None)
        nu = 1.0 + _nrm(uP) if (uP is not None and kind == 'main') else NAN
        tau = float(s.hl_tags['tau'])
        self._att = dict(kind=kind, step=self._step_index(), rows={}, outcome='', reason='', k_reject='', k_stop='', stop_kind='',
                         nd_stop=NAN, q_stop=NAN, nd0=NAN, tau_nu=(tau * nu if math.isfinite(nu) else NAN), theta_eref=NAN, eref_existed='',
                         snap=self._snap(), npass0=self.s.c.nnewton)

    def _full_pass(self, x, e):
        a = self._att
        if a is None: return
        k = int(x.k)
        r = dict(run=self.run_id, step=a['step'], kind='full', piece_id='', depth='', h=(self._step['h'] if self._step else NAN), k=k,
                 norm_d=float(x.nd_D), q=float(x.q_phi), F_q_norm_d=float(e.bound), decision='', exit_T=NAN, exit_j=NAN, exit_k_plus_j=NAN,
                 L_reformed='', reformation_count='', gmres_iters_real=NAN, gmres_iters_complex=NAN, gmres_tol=NAN, warm_start=NAN)
        a['rows'][k] = r
        if k == 0:
            a['nd0'] = float(x.nd_D); a['eref_existed'] = int(x.e_prev is not None)
            a['theta_eref'] = float(x.theta) * float(x.e_prev) if x.e_prev is not None else NAN

    def _att_stop(self, why, k):
        a = self._att
        if a is None: return
        a['outcome'] = 'accepted'; a['k_stop'] = '' if k is None else int(k)
        a['stop_kind'] = {'bound': 'theta', 'floor': 'threshold'}.get(why, str(why))
        r = a['rows'].get(int(k)) if k is not None else None
        if r is not None:
            r['decision'] = 'accept_' + a['stop_kind']; a['nd_stop'] = r['norm_d']; a['q_stop'] = r['q']
        self._att_close()

    def _att_reject(self, why, was_open):
        a = self._att; s = self.s
        if a is None or not was_open: return
        al = getattr(s, '_att_last', None) or {}
        k = int(al.get('it', -1))
        fbr = getattr(s, '_fb_reason', None)
        if why == 'rate_gt1' or why == 'slow_cap': reason = 'rate'
        elif why == 'pass_cap': reason = 'other'
        elif fbr and fbr[0] == 'exit_rule' and fbr[1] == k: reason = 'exit_rule'
        elif fbr and fbr[0] == 'rate_nonfinite' and fbr[1] == k: reason = 'non_finite'
        elif fbr and fbr[0] == 'rate' and fbr[1] == k: reason = 'rate'
        else: reason = 'pending'             # an exception closed the attempt: classified from the step's message at the step end
        if k >= 0 and k not in a['rows']:     # the pass raised before the stop rule saw it (rate test / non-finite at the top)
            nd = float(al.get('nd', NAN)); rho = float(al.get('rho', NAN))
            a['rows'][k] = dict(run=self.run_id, step=a['step'], kind='full', piece_id='', depth='', h=(self._step['h'] if self._step else NAN),
                                k=k, norm_d=nd, q=rho, F_q_norm_d=NAN, decision='', exit_T=NAN, exit_j=NAN, exit_k_plus_j=NAN, L_reformed='',
                                reformation_count='', gmres_iters_real=NAN, gmres_iters_complex=NAN, gmres_tol=NAN, warm_start=NAN)
            if k == 0 and not math.isfinite(a['nd0']): a['nd0'] = nd
        a['outcome'] = 'rejected'; a['reason'] = reason; a['k_reject'] = k
        if k in a['rows']: a['rows'][k]['decision'] = 'reject_' + reason
        self._att_close()

    def _att_close(self):
        a = self._att; s = self.s
        npass = s.c.nnewton - a['npass0']
        ks = sorted(a['rows'])
        # rows for passes the hooks did not see (cannot happen on the HERM path; kept explicit so the count check can catch it)
        for k in range(npass):
            if k not in a['rows']:
                a['rows'][k] = dict(run=self.run_id, step=a['step'], kind='full', piece_id='', depth='', h=(self._step['h'] if self._step else NAN),
                                    k=k, norm_d=NAN, q=NAN, F_q_norm_d=NAN, decision='unrecorded', exit_T=NAN, exit_j=NAN, exit_k_plus_j=NAN,
                                    L_reformed='', reformation_count='', gmres_iters_real=NAN, gmres_iters_complex=NAN, gmres_tol=NAN, warm_start=NAN)
        for k in sorted(a['rows']):
            r = a['rows'][k]
            if not r['decision']: r['decision'] = 'continue'
            r['L_reformed'] = int(r['decision'] == 'continue')       # L(u_(k+1)) is formed after every pass that does not end the attempt
            self.passes.append(r)
        led1, bkk1 = self._snap(); d = self._delta(led1, a['snap'][0]); db = self._delta(bkk1, a['snap'][1])
        self._add(self.led_attempts, d); self._add(self.bkk_attempts, db)
        if a['outcome'] == 'rejected': self._add(self.led_rejected, d); self._add(self.bkk_rejected, db)
        a['passes'] = npass; a['led'] = d
        del a['rows']; del a['snap']
        self.attempts.append(a)
        if self._step is not None: self._step_atts.append(a)
        self._att = None

    # ---------------------------------------------------------------- pieces and start sub-steps (one-step solves)
    def _piece_begin(self, t0, h, depth):
        s = self.s; fb = bool(s._in_fb)
        parent = self._pstack[-1] if self._pstack else None
        if fb: self._npiece += 1; pid = f'p{self._npiece}'
        else: self._nstart += 1; pid = f's{self._nstart}'
        p = dict(fb=fb, id=pid, parent=(parent['id'] if parent else ''), t0=float(t0), h=float(h), depth=int(depth), children=0,
                 passes=0, own_led={}, own_bkk={}, solve=None, err='', snap=self._snap(), step=self._step_index() if fb else 0, rows=[])
        if parent is not None:
            parent['children'] += 1
            # the parent's own work ends where its first child begins
            if parent['children'] == 1:
                l1, b1 = self._snap(); parent['own_led'] = self._delta(l1, parent['snap'][0]); parent['own_bkk'] = self._delta(b1, parent['snap'][1])
        self._pstack.append(p)

    def _piece_end(self, u, exc):
        p = self._pstack.pop()
        if p['children'] == 0:
            l1, b1 = self._snap(); p['own_led'] = self._delta(l1, p['snap'][0]); p['own_bkk'] = self._delta(b1, p['snap'][1])
        if p['children'] > 0: outcome, reason = 'halved', (p['err'] or 'RuntimeError: start: inadmissible state')
        elif exc is not None: outcome, reason = 'failed', (p['err'] or f'{type(exc).__name__}: {str(exc)[:120]}')
        else: outcome, reason = 'accepted', ''
        rows = p['rows']
        if rows:
            last = rows[-1]
            if outcome == 'accepted': last['decision'] = 'accept'
            else: last['decision'] = 'reject_' + _piece_reason(reason)
            for r in rows:
                if not r['decision']: r['decision'] = 'continue'
        self.passes.extend(rows)
        rec = dict(run=self.run_id, time=p['t0'], size=p['h'], depth=p['depth'], passes=len(rows), outcome=outcome,
                   reason=reason, cost=NAN, parent_id=p['parent'], _led=p['own_led'], _bkk=p['own_bkk'])
        if p['fb']:
            rec.update(step=p['step'], piece_id=p['id']); self.pieces.append(rec)
            self._add(self.led_pieces, p['own_led']); self._add(self.bkk_pieces, p['own_bkk'])
        else:
            rec.update(substep=p['id']); self.start.append(rec)

    # ramp_recorder protocol (rhem2 _one_step_solve; record only)
    def ramp_begin(self, u0, t0, h):
        p = self._pstack[-1] if self._pstack else None
        if p is not None: p['solve'] = dict(nd_prev=0.0, nu=NAN, refreshed=0, err='')

    def ramp_pass(self, it, u, du, refreshed):
        p = self._pstack[-1] if self._pstack else None
        if p is None: return
        sv = p['solve']
        nd = _nrm(du)
        if it == 0: sv['nu'] = 1.0 + _nrm(u)
        rate = nd / sv['nd_prev'] if (it > 0 and sv['nd_prev'] > 0) else 1.0
        if p['rows'] and refreshed > p['rows'][-1]['reformation_count']: p['rows'][-1]['L_reformed'] = 1
        p['rows'].append(dict(run=self.run_id, step=p['step'], kind=('piece' if p['fb'] else 'start'), piece_id=p['id'], depth=p['depth'],
                              h=p['h'], k=int(it), norm_d=nd, q=min(1.0, rate), F_q_norm_d=min(1.0, rate) * nd, decision='',
                              exit_T=NAN, exit_j=NAN, exit_k_plus_j=NAN, L_reformed=0, reformation_count=int(refreshed),
                              gmres_iters_real=NAN, gmres_iters_complex=NAN, gmres_tol=NAN, warm_start=NAN, _nu=sv['nu']))
        sv['nd_prev'] = nd

    def ramp_end(self, u):
        pass

    def finish(self):
        """after advance (or its exception): an attempt still open (a failed run) is closed as rejected"""
        if self._att is not None: self._att_reject('other', True)
        if self.s is not None and self.s.opts.get('ramp_recorder') is self:
            del self.s.opts['ramp_recorder']      # the hook leaves no trace in the options (run_metrics.arm_opts_json reads them)
        for a in self.attempts:
            if a['reason'] == 'pending': a['reason'] = _reason_of(getattr(self.s, '_rej_reason', ''))
        return self


def _piece_reason(msg):
    m = str(msg or '')
    if 'do not contract' in m: return 'rate'
    if 'diverged' in m or 'non-finite' in m: return 'non_finite'
    if '60 iterations' in m: return 'pass_cap'
    if 'inadmissible' in m: return 'inadmissible_state'
    if 'LinAlgError' in m or 'Newton' in m: return 'solver_failure'
    return 'other'


# ------------------------------------------------------------------------------------------------ pricing
def _price_kept(led, prices, bkk=None):
    """kept charges (no bk, no feat) x prices / pi_f, plus the counted estimate charges (bk kind 'est', norms excluded) when bkk given"""
    from HighOrderIntegration.benchmark import ledger as LG
    pf = float(prices['f']); kept, _fx, _bk = LG.split_cost(led)
    c = sum(n * float(prices[k]) for (_c, k), n in kept.items()) / pf
    if bkk:
        c += sum(n * float(prices[k]) for (kind, k), n in bkk.items() if kind == 'est' and not str(k).startswith('norm[')) / pf
    return c


def einv_action_keys(keys):
    return [k for k in keys if str(k).startswith(('gbtrs[', 'wood_apply[', 'dense_solve[', 'caxpy['))]


def price_fields(s, rec, prices, M):
    """the C columns of a run (rec: the recorder, finished); prices {key: s}. Headline C = hermes_core.price_record (same code)."""
    import hermes_core as CO
    led = s.c.led; tot = dict(led.counts); st0 = dict(s.c.led_start or {})
    raw = dict(ledger=[[c, k, n] for (c, k), n in sorted(tot.items())], ledger_start=[[c, k, n] for (c, k), n in sorted(st0.items())],
               bk_kinds=[[c, k, n] for (c, k), n in sorted(led.bk_kinds.items())],
               bk_kinds_start=[[c, k, n] for (c, k), n in sorted((s.bk_kinds_start or {}).items())], scheme='HERMES')
    pr = CO.price_record(raw, prices)
    pf = float(prices['f'])
    post = {k: n - st0.get(k, 0) for k, n in tot.items() if n - st0.get(k, 0)}
    bk0 = dict(s.bk_kinds_start or {}); bkp = {k: n - bk0.get(k, 0) for k, n in led.bk_kinds.items() if n - bk0.get(k, 0)}
    C_pred = sum(n * float(prices[k]) for (c, k), n in post.items() if c == 'pred') / pf
    C_est = sum(n * float(prices[k]) for (kind, k), n in bkp.items() if kind == 'est' and not str(k).startswith('norm[')) / pf
    C_est += sum(n * float(prices[k]) for (c, k), n in post.items() if c == 'est') / pf
    C_Lf = sum(n * float(prices[k]) for (c, k), n in post.items() if c != 'bk' and str(k).startswith('L_form[')) / pf
    C_att = _price_kept(rec.led_attempts, prices); C_rej = _price_kept(rec.led_rejected, prices); C_pc = _price_kept(rec.led_pieces, prices)
    # the estimate's E^-1 actions (bookkeeping kind 'est'): solve keys + caxpy, plus one axpy per action (counted per complex solve)
    nact = sum(n for (kind, k), n in bkp.items() if kind == 'est' and str(k).startswith(('gbtrs[', 'dense_solve[')) and str(k).endswith(',c]'))
    C_act = sum(n * float(prices[k]) for (kind, k), n in bkp.items() if kind == 'est' and k in einv_action_keys([k])) / pf
    C_act += nact * float(prices.get(f'axpy[n={int(M)}]', NAN)) / pf
    C = float(pr['cost_feq'])
    for p in rec.pieces: p['cost'] = _price_kept(p['_led'], prices)
    for p in rec.start: p['cost'] = _price_kept(p['_led'], prices)
    return dict(C=C, C_start=float(pr['C_start_feq']) + float(pr['C_est_start_feq']), C_predictor=C_pred, C_passes=C_att,
                C_L_formation=C_Lf, C_estimate=C_est, C_rejected_attempts=C_rej, C_pieces=C_pc, C_other=C - C_pred - C_att - C_est - C_pc,
                C_estimate_Einv_action=C_act, _price_record=pr)


# ------------------------------------------------------------------------------------------------ run row
def run_row(s, rec, meta, prices=None):
    """the runs.csv row of one finished run. meta: provenance + case fields (see hl_driver.run_one)."""
    c = s.c; steps = rec.steps
    full_ok = [x for x in steps if x['outcome'] == 'full']
    fell = [x for x in steps if x['outcome'] == 'fell_back']
    rej = {r: 0 for r in REJECT_REASONS}
    for x in steps:
        if x['outcome'] in ('fell_back', 'failed') and x['reject_reason']:
            rr = x['reject_reason'] if x['reject_reason'] in rej else 'other'
            rej[rr] += 1
    full_idx = {x['step_index'] for x in full_ok}
    acc_pass = sum(a['passes'] for a in rec.attempts if a['outcome'] == 'accepted' and a['step'] in full_idx)
    all_full_pass = sum(a['passes'] for a in rec.attempts)
    hist = {'1': 0, '2': 0, '3': 0, '4': 0, '5_9': 0, '10_20': 0}
    for x in full_ok:
        p = int(x['passes'])
        if p <= 4 and p >= 1: hist[str(p)] += 1
        elif 5 <= p <= 9: hist['5_9'] += 1
        elif 10 <= p <= 20: hist['10_20'] += 1
    q = [r['norm_d'] / prev['norm_d'] for prev, r in _consecutive_full(rec.passes) if prev['norm_d'] > 0]
    q = [v for v in q if math.isfinite(v)]
    n_counted = len(steps)
    passes_start = sum(1 for r in rec.passes if r['kind'] == 'start')
    passes_after = c.nnewton - passes_start
    pcs = rec.pieces
    row = dict(meta)
    row.update(scheme='hermLOCKED', dimension='1-D', status=meta.get('status', ''), counted_steps=n_counted,
               full_steps_accepted=len(full_ok), **{f'full_steps_rejected_{r}': n for r, n in rej.items()},
               steps_fell_back=len(fell),
               **{f'pieces_attempted_depth{d}': sum(1 for p in pcs if p['depth'] == d) for d in range(5)},
               **{f'pieces_accepted_depth{d}': sum(1 for p in pcs if p['depth'] == d and p['outcome'] == 'accepted') for d in range(5)},
               **{f'pieces_rejected_depth{d}': sum(1 for p in pcs if p['depth'] == d and p['outcome'] != 'accepted') for d in range(5)},
               deepest_level=max([p['depth'] for p in pcs], default=-1),
               passes_total=int(c.nnewton), passes_accepted_full_steps=acc_pass,
               passes_rejected_attempts=all_full_pass - acc_pass, passes_pieces=sum(1 for r in rec.passes if r['kind'] == 'piece'),
               passes_start=passes_start,
               steps_ended_theta=sum(1 for x in full_ok if x['stop_kind'] == 'theta'),
               steps_ended_threshold=sum(1 for x in full_ok if x['stop_kind'] == 'threshold'),
               **{f'hist_passes_{b}': n for b, n in hist.items()},
               largest_pass_count_full_step_attempt=max([a['passes'] for a in rec.attempts], default=0),
               Nbar_k=(passes_after / n_counted if n_counted else NAN), q_k=(float(np.median(q)) if q else NAN),
               exit_tests=len(rec.exit_tests), exit_rejects=sum(1 for e in rec.exit_tests if e['reject']),
               predictor_guard_events=int(c.npredguard), steps_no_eref=int(getattr(s, 'n_threshold_only_steps', 0)),
               retries_removed=int(getattr(s, 'n_retry_removed', 0)), slow_passes_ignored=int(getattr(s, 'n_slow_ignored', 0)),
               ledger_counts=json.dumps([[cc, k, int(n)] for (cc, k), n in sorted(c.led.counts.items())]))
    for k in ('C', 'C_start', 'C_predictor', 'C_passes', 'C_L_formation', 'C_estimate', 'C_rejected_attempts', 'C_pieces', 'C_other',
              'C_estimate_Einv_action'):
        row[k] = NAN
    if prices is not None:
        pf = price_fields(s, rec, prices, meta['M_or_grid'])
        row.update({k: v for k, v in pf.items() if not k.startswith('_')})
    return row


def _consecutive_full(passes):
    """(previous, current) pairs of consecutive full-step passes of one attempt (k = previous k + 1)"""
    out = []; prev = None
    for r in passes:
        if r['kind'] != 'full': prev = None; continue
        if prev is not None and r['k'] == prev['k'] + 1 and r['step'] == prev['step']: out.append((prev, r))
        prev = r
    return out


# ------------------------------------------------------------------------------------------------ writing
def _fmt(v):
    if isinstance(v, bool): return '1' if v else '0'
    if isinstance(v, float):
        if math.isnan(v): return 'nan'
        if math.isinf(v): return 'inf' if v > 0 else '-inf'
        return repr(v)
    return str(v)


def write_csv(path, cols, rows, append=False):
    import csv
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    new = not (append and os.path.isfile(path))
    with open(path, 'a' if append else 'w', newline='') as fh:
        w = csv.writer(fh)
        if new: w.writerow(cols)
        for r in rows: w.writerow([_fmt(r.get(c, '')) for c in cols])


def write_run(outdir, rec, row):
    """the per-run files: steps.csv, passes.csv, pieces.csv, start.csv, steps_ledger.csv, run_row.json"""
    os.makedirs(outdir, exist_ok=True)
    write_csv(os.path.join(outdir, 'steps.csv'), STEPS_CSV, rec.steps)
    write_csv(os.path.join(outdir, 'passes.csv'), PASSES_CSV, rec.passes)
    write_csv(os.path.join(outdir, 'pieces.csv'), PIECES_CSV, rec.pieces)
    write_csv(os.path.join(outdir, 'start.csv'), START_CSV, rec.start)
    write_csv(os.path.join(outdir, 'steps_ledger.csv'), STEPS_LEDGER_CSV, rec.steps_ledger)
    with open(os.path.join(outdir, 'run_row.json'), 'w') as fh:
        json.dump({k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in row.items()}, fh, indent=1, sort_keys=True)


def readme_columns_md():
    out = ['# hermLOCKED 1-D records: the columns (spec v2 Section 9)', '']
    for name, cols in SEC9.items():
        out.append(f'## {name}.csv'); out.append(''); out.append('| column | definition |'); out.append('|---|---|')
        for c in cols: out.append(f'| {c} | {COLUMN_DEFS.get(c, "(see above)")} |')
        out.append('')
    out.append(f'Piece and start-sub-step outcome: {COLUMN_DEFS_PIECE_OUTCOME}.')
    return '\n'.join(out) + '\n'


# ------------------------------------------------------------------------------------------------ Section 10 checks
def check_run(s, rec, row, T, N, flags, prices=None, lock_tol=None):
    """[(check, ok, detail)] of Section 10 (records; the lock read from the records when every flag is on)"""
    c = s.c; out = []
    def ck(name, ok, detail=''): out.append((name, bool(ok), str(detail)))
    ck('pass rows = passes in the run (Counters.nnewton)', len(rec.passes) == c.nnewton, f'{len(rec.passes)} vs {c.nnewton}')
    completed = row.get('status') == 'ok'
    if completed: ck('step rows = counted steps (N - 3)', len(rec.steps) == N - 3, f'{len(rec.steps)} vs {N - 3}')
    # pieces: 2 per fallback + 2 per halving of a fallback piece
    halv_fb = sum(1 for p in rec.pieces if p['outcome'] == 'halved'); halv_st = sum(1 for p in rec.start if p['outcome'] == 'halved')
    ck('piece rows = 2 x fallbacks + 2 x piece halvings (Counters.nsubfb, nstarthalve)',
       (len(rec.pieces) == 2 * c.nsubfb + 2 * halv_fb or not completed) and halv_fb + halv_st == c.nstarthalve,
       f'{len(rec.pieces)} pieces, nsubfb {c.nsubfb}, halvings fb {halv_fb} + start {halv_st} vs {c.nstarthalve}')
    fell = sum(1 for x in rec.steps if x['outcome'] == 'fell_back')
    steps_with_pieces = len({p['step'] for p in rec.pieces})
    acc_rows = sum(1 for r in rec.passes if r['kind'] == 'full' and r['decision'].startswith('accept'))
    acc_steps = sum(1 for x in rec.steps if x['outcome'] == 'full')
    acc_atts = sum(1 for a in rec.attempts if a['outcome'] == 'accepted')
    ck('accepted / rejected full steps agree across pass, step and piece records',
       fell == steps_with_pieces == c.nsubfb and acc_rows == acc_atts and acc_steps <= acc_atts
       and acc_steps + fell + sum(1 for x in rec.steps if x['outcome'] == 'failed') == len(rec.steps),
       f'fell back {fell}, steps with pieces {steps_with_pieces}, nsubfb {c.nsubfb}, accept rows {acc_rows}, full steps {acc_steps}')
    n_start = sum(1 for r in rec.passes if r['kind'] == 'start'); n_full = sum(1 for r in rec.passes if r['kind'] == 'full')
    n_pc = sum(1 for r in rec.passes if r['kind'] == 'piece')
    ck('per-level passes sum to the total', n_start + n_full + n_pc == c.nnewton and
       n_full + n_pc == sum(int(x['passes']) + int(x['passes_in_pieces']) for x in rec.steps),
       f'start {n_start} + full {n_full} + pieces {n_pc} vs {c.nnewton}')
    st0 = dict(c.led_start or {}); post = {k: n - st0.get(k, 0) for k, n in c.led.counts.items() if n - st0.get(k, 0)}
    sl = {}
    for r in rec.steps_ledger: sl[(r['component'], r['key'])] = sl.get((r['component'], r['key']), 0) + r['count']
    ck('the per-step ledger sums to the run ledger (after the start)', sl == post, f'{len(sl)} keys vs {len(post)}')
    if prices is not None:
        miss = sorted({k for (_c, k) in c.led.counts} - set(prices))
        ck('every ledger key has a price', not miss, miss[:6])
        pf = price_fields(s, rec, prices, row['M_or_grid'])
        ck('C recomputed from the ledger and the price table equals the stored C (1e-9)',
           abs(pf['C'] - float(row['C'])) <= 1e-9 * max(1.0, abs(pf['C'])), f"{pf['C']} vs {row['C']}")
        parts = pf['C_predictor'] + pf['C_passes'] + pf['C_estimate'] + pf['C_pieces'] + pf['C_other']
        ck('C components sum to C', abs(parts - pf['C']) <= 1e-9 * max(1.0, abs(pf['C'])), f'{parts} vs {pf["C"]}')
    hs = {round(x['h'], 15) for x in rec.steps if x['outcome'] != 'failed'}
    ck('one dt per run', len(hs) <= 1, sorted(hs))
    if completed:
        tend = s.hist[-1][0]
        ck('end time = T', abs(tend - T) <= 1e-9 * max(1.0, abs(T)), f'{tend} vs {T}')
    if all(flags[k] for k in s.hl_tags['flags']):
        att_max = max([a['passes'] for a in rec.attempts], default=0)
        ck('lock: no full-step attempt with more than 20 passes', att_max <= 20, att_max)
        bad = [e for e in rec.exit_tests if e['reject'] and not (e['k'] >= 2 and e['kpj'] > 19)]
        ck('lock: every exit reject has k >= 2 and k + j > 19', not bad, bad[:2])
        ck('lock: no exit test on a piece or a start sub-step', all(r['kind'] == 'full' or not math.isfinite(r['exit_T']) for r in rec.passes))
        rs = s._rs
        ck('lock: no retry, no slow-pass reject, no estimate at the predictor',
           rs.n_retry_uQ + rs.n_retry_uH + rs.n_retry_un == 0 and rs.n_reject_slow_cap == 0 and c.nfirstest == 0,
           f'retries {rs.n_retry_uQ + rs.n_retry_uH + rs.n_retry_un}, slow-cap {rs.n_reject_slow_cap}, first-step estimates {c.nfirstest}')
        badfb = [x['step_index'] for x in rec.steps if x['outcome'] == 'fell_back'
                 and not ((math.isnan(x['eref_before']) and math.isnan(x['eref_after'])) or x['eref_before'] == x['eref_after'])]
        ck('lock: e_ref after a fallback equals e_ref before it', not badfb, badfb[:4])
        badno = [x['step_index'] for x in rec.steps if x['outcome'] == 'full' and x['eref_existed'] == 0 and x['stop_kind'] != 'threshold']
        ck('lock: a step with no e_ref stops on the threshold only', not badno, badno[:4])
        ptol = 3e-10 if s.hl_flags.get('piece_tol') else 1e-7
        bt = _tol_violations(rec.start, rec.passes, 3e-10, 'start') + _tol_violations(rec.pieces, rec.passes, ptol, 'piece')
        ck(f'lock: every start sub-step used 3e-10, every piece {ptol:g} (accept value at the stop, not before)', not bt, bt[:3])
    return out


def _tol_violations(units, passes, tol, kind):
    """accepted sub-steps / pieces whose accepting pass value min(1, q)|d| exceeds tol nu, or an earlier pass already met it"""
    bad = []
    by = {}
    for r in passes:
        if r['kind'] == kind: by.setdefault(r['piece_id'], []).append(r)
    for u in units:
        uid = u.get('piece_id') or u.get('substep')
        rows = by.get(uid, [])
        if u['outcome'] != 'accepted' or not rows: continue
        nu = rows[0].get('_nu', NAN)
        if not (rows[-1]['F_q_norm_d'] <= tol * nu) or any(r['F_q_norm_d'] <= tol * nu for r in rows[:-1]): bad.append(uid)
    return bad
