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

Column names: the SAME names as the 3-D code -- section9.py (the 3-D lane's file, copied verbatim) plus three 1-D columns marked ADDED
(spec 3.2 lock counters); the recorder's internal keys are translated by to_run / to_step / to_passes / to_piece / to_start;
readme_columns_md() writes every column with its shared meaning and its 1-D note."""
import os, sys, json, math, hashlib, socket, datetime, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))          # .../HighOrderIntegration (the package dir)

# ------------------------------------------------------------------------------------------------ Section 9 column lists
# THE SAME NAMES IN BOTH CODES: section9.py is the 3-D lane's file (Downloads/herm_locked_gate1_20261118/3d/code/section9.py,
# sha256 54778bd6...323e), copied verbatim. The recorder keeps its own internal keys; to_* below translate every written row.
import section9 as S9
_N = lambda cols: tuple(c for c, _d in cols)
ADDED_1D_RUNS = (('scheme', "ADDED (1-D, spec 3.2): 'hermLOCKED': the lock's counters below are written under this scheme name"),
                 ('retries_removed', 'ADDED (1-D, spec 3.2): rejected full steps that today would have retried (hermlocked.n_retry_removed)'),
                 ('slow_passes_ignored', 'ADDED (1-D, spec 3.2): passes with a rate in (0.98, 1] that today would count as slow (n_slow_ignored)'))
ADDED_1D_PLAN = (('case_words', 'ADDED (1-D): the setting in words'), ('family', 'ADDED (1-D): family code'), ('M', 'ADDED (1-D): grid points'),
                 ('T', 'ADDED (1-D): final time'), ('dt', 'ADDED (1-D): T / rung'), ('short', 'ADDED (1-D): 1 when rung - 3 < 10'),
                 ('stored_job', 'ADDED (1-D): the stored job of the setting (1904765 | 1906611)'),
                 ('stored_rungs_verification', 'ADDED (1-D): how the stored rungs were verified (local JSON | mseas only)'))
STEPS_LEDGER = (('run', 'run id'), ('step', 'counted step index, from 0'), ('component', 'ledger component'), ('key', 'ledger key'),
                ('count', 'charges of that (component, key) in the step'))
ADDED_NET_RUNS = (('net', "ADDED (19 Nov, HERMES on the lock): the pass net ('n2_v3_loop1') or empty (HERM)"),
                  ('net_calls', 'ADDED: network forwards of the run after the start (ledger nn[...] charges)'),
                  ('net_fire_share', 'ADDED: full-step passes on which the net ran / full-step passes'),
                  ('C_net', 'ADDED: cost of the network forwards after the start, f-eq, at the run table price (recost basis: the 1-D net timed on '
                            'the recost package and protocol); part of C'),
                  ('C_net_stored_timed', 'ADDED: the same calls at the stored CPU-timed price (job 1904010 tables), for comparison; not in C'))
ADDED_NET_STEPS = (('C_step', 'ADDED (PLOT_RECORDS item 2): the step cost C_j, f-eq, priced per step (not rescaled): kept charges + counted estimate'),
                   ('C_step_accepted_attempt', 'ADDED: the part of C_j in the accepted full-step attempt and its step overhead (net included)'),
                   ('C_step_rejected_attempt', 'ADDED: the part of C_j in rejected full-step attempts (a step that fell back: all its non-piece work)'),
                   ('C_step_pieces', 'ADDED: the part of C_j in the fallback pieces'),
                   ('C_step_network', 'ADDED: the network forwards of the step (also inside the parts above)'),
                   ('net_calls_step', 'ADDED: network forwards of the step'))
ADDED_NET_PASSES = (('net_fired', 'ADDED (PLOT_RECORDS item 3): 1 when the net ran on this pass (full steps; empty for pieces / start)'),
                    ('applied_update_norm', 'ADDED: |D_k|, the applied update (= |d_k| when the net did not run)'),
                    ('q_stop_rule', 'ADDED: the rate of the stop rule (HERM: q_k; HERMES: q_D = |D_k| / |D_(k-1)|; pass 0: min(1, c)); the exit test reads it'),
                    ('theta_eref', 'ADDED: theta e_ref of the pass (empty without an e_ref)'),
                    ('eps_abs', 'ADDED: the stop rule bound F(q) |.| the theta test compares with theta e_ref (HERMES: on |D_k|)'))
RUNS_CSV = _N(S9.RUNS) + _N(ADDED_1D_RUNS) + _N(ADDED_NET_RUNS)
STEPS_CSV = _N(S9.STEPS) + _N(ADDED_NET_STEPS); PASSES_CSV = _N(S9.PASSES) + _N(ADDED_NET_PASSES); PIECES_CSV = _N(S9.PIECES); START_CSV = _N(S9.START)
PLAN_CSV = _N(S9.PLAN) + _N(ADDED_1D_PLAN); STEPS_LEDGER_CSV = _N(STEPS_LEDGER)
SEC9 = dict(runs=RUNS_CSV, steps=STEPS_CSV, passes=PASSES_CSV, pieces=PIECES_CSV, start=START_CSV, steps_ledger=STEPS_LEDGER_CSV)
NOTES_1D = {   # what a shared column means in the 1-D code where the 3-D text does not say it
    'full_rejected_rate': '1-D: q_k > 1 from k = 1 (ruling R4); all flags off also the slow-pass cap',
    'est_bound': '1-D: empty (the 1-D estimate is the exact one, in est_exact)',
    'est_exact': '1-D: the estimate USED (e = |h E(X)^-1 (3/10) alpha|); its E^-1 action is in C_estimate_Einv_1d',
    'q': '1-D: empty at k = 0 as in 3-D; the 1-D theta test at k = 0 used q_0 = min(1, c), c = steps.carried_rate',
    'Fq_d': '1-D: empty at k = 0 (see q); pieces / start: F(q_k) |d_k| as defined (their own accept value is min(1, q_k) |d_k|)',
    'L_reformed': '1-D full steps: 1 on every pass (L at u_P before pass 0, re-formed after each pass); pieces / start: 1 at k = 0, then 1 '
                  'when the solve re-formed L after the previous pass',
    'predictor': '1-D: rational on every full step (the only branch); linear | u_n when the guard replaced it',
    'C_predictor': "1-D: accepted full steps' charges of ledger component 'pred' (L formations excluded)",
    'C_passes': '1-D: the rest of the accepted full steps (passes, E^-1 set-ups, vector work, history f / J f)',
    'C_estimate': "1-D: accepted full steps' estimate charges: bookkeeping kind 'est' without norms (counted, stored convention) + component 'est'",
    'C_other': '1-D: C minus the parts (0 up to rounding: every charge after the start lies inside a counted step)',
    'flags': '1-D: the six lock flags and the tested switch piece_tol (not in the lock)',
    'preset': '1-D: empty',
    'gmres_its_real': '1-D: empty (banded direct solves)', 'gmres_its_complex': '1-D: empty', 'gmres_tol': '1-D: empty',
    'gmres_warm_used': '1-D: empty', 'gmres_at_cap': '1-D: empty',
    'tol': '1-D: 3e-10 with the start_tol flag on, 1e-7 off',
}

REJECT_REASONS = ('rate', 'exit_rule', 'non_finite', 'solver_failure', 'inadmissible_state', 'pass_cap', 'other')
NAN = float('nan')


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


# the scheme's stop names -> the shared Section 9 kinds (theta | threshold). 'phi_first' (job 1907257, 20 Nov): HERMES's plain pre-test
# before the net, fac(q_Phi) |d_k| <= theta e_ref (hermlocked.py, the pre_stop line; it runs only with an e_ref), i.e. a theta stop
# taken before the net is called; 'accept_phi' (pass_stop='drop_corr' only, not a locked arm) is the same base theta test. Any other
# name still passes through unmapped, so the Section 10 checks see it.
STOP_KIND = {'bound': 'theta', 'floor': 'threshold', 'phi_first': 'theta', 'accept_phi': 'theta'}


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
        b0, st0, rj0, op0 = rs.begin, rs.stop, rs.reject, rs.on_pass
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
            rej, T, j = H.exit_rejects(it, nd, rate, ntol, theta, s.e_prev, budget=getattr(s, 'hl_budget', H.BUDGET))     # pure (no charge): the values the original decides on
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
        def on_pass(net_ran, skip, q_phi, q_D, k):
            r = self._prow(int(k))
            if r is not None: r['net_fired'] = int(bool(net_ran))
            return op0(net_ran, skip, q_phi, q_D, k)

        rs.begin = begin; rs.stop = stop; rs.reject = reject; rs.on_pass = on_pass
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
        self._hist_nm = (s.hist[-1][1], s.hist[-2][1]) if len(getattr(s, 'hist', [])) >= 2 else None     # record only (guard branch)

    def _step_end(self, u, exc):
        s = self.s; c = s.c; st = self._step; s0 = self._s0
        fell = c.nsubfb > s0['nsubfb']
        st['outcome'] = 'failed' if exc is not None else ('fell_back' if fell else 'full')
        piece_passes = sum(1 for r in self.passes[s0['npass_rows']:] if r['kind'] == 'piece')
        st['passes'] = (c.nnewton - s0['nnewton']) - piece_passes
        st['passes_in_pieces'] = piece_passes
        st['guard_fired'] = int(c.npredguard > s0['npredguard'])
        if st['guard_fired'] and self._hist_nm is not None and getattr(s, '_att_uP', None) is not None:
            un, um = self._hist_nm; uP = s._att_uP
            st['predictor_kind'] = 'linear' if np.array_equal(uP, 2 * un - um) else ('u_n' if np.array_equal(uP, un) else 'guard')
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
                st['d_reject'] = a.get('nd_reject', NAN); st['q_reject'] = a.get('q_reject', NAN)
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
                 norm_d=float(x.nd_d), q=float(x.q_phi), F_q_norm_d=float(e.bound), decision='', exit_T=NAN, exit_j=NAN, exit_k_plus_j=NAN,
                 net_fired=0, applied_update_norm=float(x.nd_D), q_stop_rule=float(e.srate),
                 theta_eref=(float(x.theta) * float(x.e_prev) if x.e_prev is not None else NAN), eps_abs=float(e.bound),
                 L_reformed='', reformation_count='', gmres_iters_real=NAN, gmres_iters_complex=NAN, gmres_tol=NAN, warm_start=NAN)
        a['rows'][k] = r
        if k == 0:
            a['nd0'] = float(x.nd_D); a['eref_existed'] = int(x.e_prev is not None)
            a['theta_eref'] = float(x.theta) * float(x.e_prev) if x.e_prev is not None else NAN

    def _att_stop(self, why, k):
        a = self._att
        if a is None: return
        a['outcome'] = 'accepted'; a['k_stop'] = '' if k is None else int(k)
        a['stop_kind'] = STOP_KIND.get(why, str(why))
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
        elif why == 'pass_cap': reason = 'pass_cap'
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
        if k in a['rows']: a['nd_reject'] = a['rows'][k]['norm_d']; a['q_reject'] = a['rows'][k]['q']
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
    # the partition of the shared schema (3-D definitions): accepted full steps -> predictor / L formation / estimate / passes;
    # rejected full-step attempts (the whole non-piece work of a step that fell back, and the rejected attempts of a full step);
    # pieces; other = C - the parts. Built from the per-step ledgers (they sum to the run ledger after the start: Section 10 check).
    from HighOrderIntegration.benchmark import ledger as LG
    P = lambda d: sum(n * float(prices[k]) for (_c, k), n in d.items()) / pf
    estk = lambda b: sum(n * float(prices[k]) for (kind, k), n in b.items() if kind == 'est' and not str(k).startswith('norm[')) / pf
    C_pred = C_Lf = C_est = C_pass = C_rej = C_pc = 0.0
    for st in rec.steps:
        kept, _fx, _bk = LG.split_cost(st['_led'])
        pcs = {}
        for p in rec.pieces:
            if p['step'] == st['step_index']: HLRecorder._add(pcs, LG.split_cost(p['_led'])[0])
        rest = {k: n - pcs.get(k, 0) for k, n in kept.items() if n - pcs.get(k, 0)}
        C_pc += P(pcs)
        bkx = estk(st['_bkk'])
        st['C_step'] = P(kept) + bkx; st['C_step_pieces'] = P(pcs)
        st['C_step_network'] = P({k: n for k, n in kept.items() if str(k[1]).startswith('nn[')})
        st['net_calls_step'] = sum(n for k, n in kept.items() if str(k[1]).startswith('nn['))
        if st['outcome'] == 'full':
            rj0 = {}
            for a in rec.attempts:
                if a['step'] == st['step_index'] and a['outcome'] == 'rejected': HLRecorder._add(rj0, LG.split_cost(a['led'])[0])
            st['C_step_rejected_attempt'] = P(rj0); st['C_step_accepted_attempt'] = st['C_step'] - st['C_step_pieces'] - st['C_step_rejected_attempt']
        else:
            st['C_step_accepted_attempt'] = 0.0; st['C_step_rejected_attempt'] = st['C_step'] - st['C_step_pieces']
        if st['outcome'] == 'full':
            rj = {}
            for a in rec.attempts:
                if a['step'] == st['step_index'] and a['outcome'] == 'rejected': HLRecorder._add(rj, LG.split_cost(a['led'])[0])
            acc = {k: n - rj.get(k, 0) for k, n in rest.items() if n - rj.get(k, 0)}
            C_rej += P(rj)
            C_Lf += P({k: n for k, n in acc.items() if str(k[1]).startswith('L_form[')})
            C_pred += P({k: n for k, n in acc.items() if k[0] == 'pred' and not str(k[1]).startswith('L_form[')})
            C_est += P({k: n for k, n in acc.items() if k[0] == 'est' and not str(k[1]).startswith('L_form[')}) + estk(st['_bkk'])
            C_pass += P({k: n for k, n in acc.items() if k[0] not in ('pred', 'est') and not str(k[1]).startswith('L_form[')})
        else:
            C_rej += P(rest) + estk(st['_bkk'])
    C_att = C_pass
    # the estimate's E^-1 actions (bookkeeping kind 'est'): solve keys + caxpy, plus one axpy per action (counted per complex solve)
    nact = sum(n for (kind, k), n in bkp.items() if kind == 'est' and str(k).startswith(('gbtrs[', 'dense_solve[')) and str(k).endswith(',c]'))
    C_act = sum(n * float(prices[k]) for (kind, k), n in bkp.items() if kind == 'est' and k in einv_action_keys([k])) / pf
    C_act += nact * float(prices.get(f'axpy[n={int(M)}]', NAN)) / pf
    C = float(pr['cost_feq'])
    for p in rec.pieces: p['cost'] = _price_kept(p['_led'], prices)
    for p in rec.start: p['cost'] = _price_kept(p['_led'], prices)
    return dict(C=C, C_start=float(pr['C_start_feq']) + float(pr['C_est_start_feq']), C_predictor=C_pred, C_passes=C_att,
                C_L_formation=C_Lf, C_estimate=C_est, C_rejected_attempts=C_rej, C_pieces=C_pc,
                C_other=C - C_pred - C_att - C_Lf - C_est - C_rej - C_pc, C_estimate_Einv_action=C_act, _price_record=pr,
                C_net=P({k: n for k, n in post.items() if k[0] != 'bk' and str(k[1]).startswith('nn[')}))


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
    hist = {'1': 0, '2': 0, '3': 0, '4': 0, '5_9': 0, '10_20': 0, 'gt20': 0}
    for x in full_ok:
        p = int(x['passes'])
        if p <= 4 and p >= 1: hist[str(p)] += 1
        elif 5 <= p <= 9: hist['5_9'] += 1
        elif 10 <= p <= 20: hist['10_20'] += 1
        elif p > 20: hist['gt20'] += 1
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
               predictor_guard_events=sum(1 for x in steps if x['guard_fired']), run=rec.run_id, steps_no_eref=int(getattr(s, 'n_threshold_only_steps', 0)),
               retries_removed=int(getattr(s, 'n_retry_removed', 0)), slow_passes_ignored=int(getattr(s, 'n_slow_ignored', 0)),
               ledger_counts=json.dumps([[cc, k, int(n)] for (cc, k), n in sorted(c.led.counts.items())]))
    for k in ('C', 'C_start', 'C_predictor', 'C_passes', 'C_L_formation', 'C_estimate', 'C_rejected_attempts', 'C_pieces', 'C_other',
              'C_estimate_Einv_action', 'C_net', 'C_net_stored_timed'):
        row[k] = NAN
    st0 = dict(c.led_start or {})
    ncalls = sum(n - st0.get(k, 0) for k, n in c.led.counts.items() if k[0] != 'bk' and str(k[1]).startswith('nn['))
    nfull = sum(1 for r in rec.passes if r['kind'] == 'full')
    row.update(net=(getattr(s, 'hl_net', None) or ''), net_calls=int(ncalls),
               net_fire_share=(sum(int(r.get('net_fired') or 0) for r in rec.passes if r['kind'] == 'full') / nfull if nfull else NAN))
    if meta.get('net_price_stored') is not None: row['C_net_stored_timed'] = ncalls * float(meta['net_price_stored'])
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


_REASON = {'non_finite': 'nonfinite', 'inadmissible_state': 'inadmissible'}


def _E(v):
    return '' if (v is None or v == '' or (isinstance(v, float) and math.isnan(v))) else v


def _reason(r):
    return _REASON.get(r, r)


def to_run(row):
    """the internal run row -> the shared runs.csv row"""
    st = {'ok': 'completed', 'failed': 'failed', 'unstable': 'failed'}.get(row.get('status', ''), row.get('status', ''))
    led = json.loads(row['ledger_counts']) if isinstance(row.get('ledger_counts'), str) else (row.get('ledger_counts') or [])
    pd = lambda kind: json.dumps({str(d): row[f'pieces_{kind}_depth{d}'] for d in range(5) if row[f'pieces_{kind}_depth{d}']})
    out = dict(run=row.get('run', ''), dimension='1d', case_code=row.get('case_code', ''), case_words=row.get('case_in_words', ''),
               grid=row.get('M_or_grid', ''), N=row.get('N', ''), dt=row.get('dt', ''), t_start=0.0, t_end=row.get('T', ''), status=st,
               status_reason=row.get('reason', '') or ('non-finite or error > 10 at T' if row.get('status') == 'unstable' else ''),
               time_reached=row.get('time_reached', ''), counted_steps=row.get('counted_steps', ''), short=row.get('short', ''),
               full_steps_accepted=row['full_steps_accepted'], full_rejected_rate=row['full_steps_rejected_rate'],
               full_rejected_exit_rule=row['full_steps_rejected_exit_rule'], full_rejected_nonfinite=row['full_steps_rejected_non_finite'],
               full_rejected_solver_failure=row['full_steps_rejected_solver_failure'],
               full_rejected_inadmissible=row['full_steps_rejected_inadmissible_state'], full_rejected_pass_cap=row['full_steps_rejected_pass_cap'],
               full_rejected_other=row['full_steps_rejected_other'], steps_fell_back=row['steps_fell_back'],
               pieces_attempted_by_depth=pd('attempted'), pieces_accepted_by_depth=pd('accepted'), pieces_rejected_by_depth=pd('rejected'),
               deepest_level=('' if row['deepest_level'] < 0 else row['deepest_level']), passes_total=row['passes_total'],
               passes_accepted_full=row['passes_accepted_full_steps'], passes_rejected_attempts=row['passes_rejected_attempts'],
               passes_pieces=row['passes_pieces'], passes_start=row['passes_start'], steps_ended_theta=row['steps_ended_theta'],
               steps_ended_threshold=row['steps_ended_threshold'],
               max_passes_full_attempt=row['largest_pass_count_full_step_attempt'], Nbar_k=row['Nbar_k'], q_k=_E(row['q_k']),
               exit_tests=row['exit_tests'], exit_rejects=row['exit_rejects'], guard_events=row['predictor_guard_events'],
               steps_no_eref=row['steps_no_eref'], C_estimate_Einv_1d=_E(row['C_estimate_Einv_action']),
               ledger_counts=json.dumps({f'{c}|{k}': int(n) for c, k, n in led}, sort_keys=True),
               err_rel_l2=_E(row.get('err_T_rel_l2', NAN)), err_rel_linf=_E(row.get('err_T_rel_linf', NAN)), err_scheme_norm='',
               reference_floor=_E(row.get('reference_floor', NAN)), branch=row.get('branch', ''), commit=row.get('commit', ''),
               sha256_hermlocked=row.get('sha256_hermlocked', ''), sha256_scheme_files=row.get('sha256_scheme_files', ''),
               flags=row.get('flag_states', ''), preset='', backend=row.get('backend', ''), price_table_id=row.get('price_table_id', ''),
               price_table_sha256=row.get('price_table_sha256', ''), reference_id=row.get('reference_id', ''),
               reference_sha256=row.get('reference_sha256', ''), node=row.get('node', ''), date=row.get('date', ''),
               scheme='hermLOCKED', retries_removed=row['retries_removed'], slow_passes_ignored=row['slow_passes_ignored'],
               net=row.get('net', ''), net_calls=row.get('net_calls', ''), net_fire_share=_E(row.get('net_fire_share', NAN)),
               C_net=_E(row.get('C_net', NAN)), C_net_stored_timed=_E(row.get('C_net_stored_timed', NAN)))
    for b in ('1', '2', '3', '4', '5_9', '10_20', 'gt20'): out[f'hist_passes_{b}'] = row[f'hist_passes_{b}']
    for k in ('C', 'C_start', 'C_predictor', 'C_passes', 'C_L_formation', 'C_estimate', 'C_rejected_attempts', 'C_pieces', 'C_other'):
        out[k] = _E(row[k])
    return out


def to_step(x):
    full = x['outcome'] == 'full'
    rr = _reason(x['reject_reason']) if x['reject_reason'] else ''
    if full: q = x['q_at_stop'] if x['stop_pass'] not in (0, '') else NAN
    else: q = x.get('q_reject', NAN) if x['reject_pass'] not in (0, '') else NAN
    return dict(run=x['run'], step=x['step_index'] - 1, t=('' if x['outcome'] == 'failed' else x['time'] + x['h']),
                outcome={'full': 'full', 'fell_back': 'fallback', 'failed': 'failed'}[x['outcome']], passes=x['passes'],
                stop_kind=({'theta': 'theta', 'threshold': 'floor'}.get(x['stop_kind'], x['stop_kind']) if full else ''),
                stop_pass=(x['stop_pass'] if full else ''), reject_reason=rr,
                reject_pass=(x['reject_pass'] if rr and rr not in ('solver_failure', 'inadmissible') else ''),
                d0_norm=_E(x['norm_d0']), d_stop=_E(x['norm_d_at_stop'] if full else x.get('d_reject', NAN)), q_stop=_E(q),
                tau_nu=_E(x['tau_nu']), theta_eref=_E(x['theta_eref']), eref_exists=x['eref_existed'], eref_before=_E(x['eref_before']),
                eref_after=_E(x['eref_after']), est_bound='', est_exact=_E(x['estimate_new_exact']), carried_rate=x['carried_rate_start'],
                predictor={'rational+fallback': 'rational (fallback)'}.get(x['predictor_kind'], x['predictor_kind']),
                guard_fired=x['guard_fired'], pieces=x['pieces'], deepest_level=('' if x['deepest_level'] < 0 else x['deepest_level']),
                passes_pieces=x['passes_in_pieces'], **{k: _E(x.get(k, NAN)) for k in _N(ADDED_NET_STEPS)})


def _F(q):
    qq = min(0.98, q) if (math.isfinite(q) and q >= 0) else 0.98
    return qq / (1.0 - qq)


def to_passes(rows):
    """internal pass rows -> shared rows. q, F(q)|d| empty at k = 0; pieces / start: q = |d_k| / |d_(k-1)| of the same solve"""
    out = []; prev = None
    for r in rows:
        k = r['k']; full = r['kind'] == 'full'
        same = (not full) and prev is not None and prev['piece_id'] == r['piece_id'] and prev['k'] == k - 1
        if full: q = float(r['q']) if k > 0 else NAN
        else: q = (r['norm_d'] / prev['norm_d']) if (same and prev['norm_d'] > 0) else NAN
        d = r['decision']
        if d.startswith('accept_'): dec = 'stop:' + {'theta': 'theta', 'threshold': 'floor'}[d[7:]]
        elif d == 'accept': dec = 'stop'
        elif d.startswith('reject_'): dec = 'reject:' + _reason(d[7:])
        else: dec = d
        Lf = 1 if (full or k == 0) else int(same and prev.get('L_reformed') == 1)
        out.append(dict(run=r['run'], step=('' if r['kind'] == 'start' else r['step'] - 1), kind=r['kind'], piece_id=r['piece_id'],
                        depth=('' if full else r['depth']), h=r['h'], k=k, d_norm=_E(r['norm_d']), q=_E(q),
                        Fq_d=_E(_F(q) * r['norm_d'] if (k > 0 and math.isfinite(q)) else NAN), decision=dec,
                        exit_T=_E(r['exit_T']), exit_j=('inf' if r['exit_j'] == math.inf else _E(r['exit_j'])),
                        exit_k_plus_j=('inf' if r['exit_k_plus_j'] == math.inf else _E(r['exit_k_plus_j'])), L_reformed=Lf,
                        piece_reformations=('' if full else r['reformation_count']), gmres_its_real='', gmres_its_complex='', gmres_tol='',
                        gmres_warm_used='', gmres_at_cap='',
                        net_fired=(r.get('net_fired', '') if full else ''), applied_update_norm=(_E(r.get('applied_update_norm', NAN)) if full else ''),
                        q_stop_rule=(_E(r.get('q_stop_rule', NAN)) if full else ''), theta_eref=(_E(r.get('theta_eref', NAN)) if full else ''),
                        eps_abs=(_E(r.get('eps_abs', NAN)) if full else '')))
        prev = r
    return out


def to_piece(p):
    return dict(run=p['run'], step=p['step'] - 1, piece_id=p['piece_id'], t0=p['time'], size=p['size'], depth=p['depth'], passes=p['passes'],
                outcome=('accepted' if p['outcome'] == 'accepted' else 'rejected'), reason=p['reason'], cost=_E(p['cost']))


def to_start(p, tol):
    return dict(run=p['run'], sub_id=p['substep'], t0=p['time'], size=p['size'], depth=p['depth'], passes=p['passes'],
                outcome=('accepted' if p['outcome'] == 'accepted' else 'rejected'), reason=p['reason'], cost=_E(p['cost']), tol=tol)


def write_run(outdir, rec, row):
    """the per-run files with the shared names: steps.csv, passes.csv, pieces.csv, start.csv, steps_ledger.csv, run_row.json"""
    os.makedirs(outdir, exist_ok=True)
    tol = 3e-10 if (rec.s is not None and rec.s.hl_flags.get('start_tol')) else 1e-7
    write_csv(os.path.join(outdir, 'steps.csv'), STEPS_CSV, [to_step(x) for x in rec.steps])
    write_csv(os.path.join(outdir, 'passes.csv'), PASSES_CSV, to_passes(rec.passes))
    write_csv(os.path.join(outdir, 'pieces.csv'), PIECES_CSV, [to_piece(p) for p in rec.pieces])
    write_csv(os.path.join(outdir, 'start.csv'), START_CSV, [to_start(p, tol) for p in rec.start])
    write_csv(os.path.join(outdir, 'steps_ledger.csv'), STEPS_LEDGER_CSV, [dict(r, step=r['step_index'] - 1) for r in rec.steps_ledger])
    sr = to_run(row)
    with open(os.path.join(outdir, 'run_row.json'), 'w') as fh:
        json.dump({k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in sr.items()}, fh, indent=1, sort_keys=True)
    return sr


def readme_columns_md():
    out = ['# hermLOCKED 1-D records: the columns (spec v2 Section 9; the SAME names as the 3-D code: section9.py)', '']
    files = dict(runs=tuple(S9.RUNS) + ADDED_1D_RUNS + ADDED_NET_RUNS, steps=tuple(S9.STEPS) + ADDED_NET_STEPS,
                 passes=tuple(S9.PASSES) + ADDED_NET_PASSES, pieces=S9.PIECES, start=S9.START,
                 steps_ledger=STEPS_LEDGER, plan=tuple(S9.PLAN) + ADDED_1D_PLAN)
    for name, cols in files.items():
        out += [f'## {name}.csv', '', '| column | meaning (shared) | 1-D note |', '|---|---|---|']
        out += [f'| {c} | {d.replace("|", "/")} | {NOTES_1D.get(c, "")} |' for c, d in cols]
        out.append('')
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
        parts = pf['C_predictor'] + pf['C_passes'] + pf['C_L_formation'] + pf['C_estimate'] + pf['C_rejected_attempts'] + pf['C_pieces'] + pf['C_other']
        ck('C components sum to C; C_other = 0 up to rounding', abs(parts - pf['C']) <= 1e-9 * max(1.0, abs(pf['C']))
           and abs(pf['C_other']) <= 1e-9 * max(1.0, abs(pf['C'])), f'{parts} vs {pf["C"]}, other {pf["C_other"]}')
    ok1, dev1 = one_dt([x['h'] for x in rec.steps if x['outcome'] != 'failed'], T / N)
    ck('one dt per run', ok1, f'every step but the last = T/N exactly; last step |h - T/N| / (T/N) = {dev1:.2e} (tolerance {ONE_DT_LAST_RTOL:g})')
    if completed:
        tend = s.hist[-1][0]
        ck('end time = T', abs(tend - T) <= 1e-9 * max(1.0, abs(T)), f'{tend} vs {T}')
    if all(flags[k] for k in s.hl_tags['flags']):
        att_max = max([a['passes'] for a in rec.attempts], default=0)
        Bd = int(getattr(s, 'hl_budget', 19))
        ck(f'lock: no full-step attempt above B + 1 = {Bd + 1} passes', att_max <= Bd + 1, att_max)
        bad = [e for e in rec.exit_tests if e['reject'] and not (e['k'] >= 2 and e['kpj'] > Bd)]
        ck(f'lock: every exit reject has k >= 2 and k + j > B = {Bd}', not bad, bad[:2])
        bad2 = [e for e in rec.exit_tests if (e['kpj'] > Bd) != e['reject']]
        ck(f'lock: an exit test rejects exactly when k + j > B = {Bd}', not bad2, bad2[:2])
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


ONE_DT_LAST_RTOL = 1e-9


def one_dt(hs, dt, rtol_last=ONE_DT_LAST_RTOL):
    """(ok, relative deviation of the last step): every counted step but the last is EXACTLY dt = T / N, and the last one,
    h = T - t (integrators/base.py:260, t accumulated in floating point), is within rtol_last of dt. Rounding of the accumulated
    time grows with N: at the campaign's T and N <= 512 the last step deviates by at most 6.5e-12 relative (job 1906827, T 2,
    N 48: 0.04166666666666541 vs 0.041666666666666664, 3e-14); a real second step size differs by far more. Replaces the
    15-decimal rounding comparison that called that rounding a second dt (incident 19 Nov, job 1906827)."""
    if not hs: return True, 0.0
    dev = abs(hs[-1] - dt) / dt
    return bool(all(h == dt for h in hs[:-1]) and dev <= rtol_last), dev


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
