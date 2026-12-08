"""hermes_trace.py (10 Nov 2026) -- the per-step, per-attempt, per-pass and per-piece record of every HERMES run of this lane.
RECORD ONLY: nothing here enters the stepping. It is built from the EXISTING record hooks of the pinned package:
  ml/validation/fullT.attach_v3_trace (shadow off)   sys.settrace on rhem3 corrections() at its source anchors: every main-step pass
                                                    (|d_k|, |D_k|, the stop rate, the bound, theta e_prev, the floor decision, which
                                                    test stopped it, the exception that rejected the attempt), every rate test, and
                                                    one row per step (attempts, passes, fallback, refreshes, stop pass, rejects)
  evaluate._attach_trace                            rhem3's pass_trace (the q_map / q_iter / q_attempts of the stored record)
  opts['ramp_recorder']                             rhem2._one_step_solve's record-only pass hook (ramp_begin / ramp_pass / ramp_end):
                                                    every pass of every one-step piece (start ramp and halves fallback)
  instance wrappers of s.step, s._one_step, s._one_step_solve (python wrappers that call the original and only look):
                                                    the step's f count and wall, the piece tree (depth, leaf, outcome)
How it is used (hermes_only_job.py): after hermes_core.run_record has produced a HERMES rung's record exactly as job 1904765 /
1906611 did (1 warm-up + median of 3 timed, untouched), ONE MORE fresh run of the same rung is made with these recorders on. Its
counters, ledger (whole run and end of start), bookkeeping counts, both errors at T, q_map / q_iter / q_attempts, halving depths and
start pass count are compared with the stored record: trace_identical (true = the recorders changed nothing measurable; any
difference is listed in trace_mismatch). The traced run's wall is never a wall of the row (sys.settrace slows it).
The record goes to <work>/traces/<case_id>/HERMES/Nt<8 digits>.trace.json.gz (column tables, null for NaN); the run file gets the
small keys trace_* only (TRACE_KEYS)."""
import os, sys, json, gzip, math, time, hashlib
import numpy as np

TRACE_VERSION = 'hermes_1d_trace_v1_20261110'
TRACE_KEYS = ('trace_version', 'trace_file', 'trace_sha256', 'trace_identical', 'trace_mismatch', 'trace_status', 'trace_wall_s',
              'trace_n_steps', 'trace_n_attempts', 'trace_n_passes_main', 'trace_n_pieces', 'trace_n_piece_passes', 'u_T_sha256')
ROOT_ENV = 'HERMES_TRACE_ROOT'

DEFS = {
    'steps': 'one row per main step (rhem3 step() call, after the start). step = 0-based main-step index; t, h; e_prev_in = the error '
             'estimate the step entered with; first_step = no estimate yet (first step after the start or after a fallback); attempts = '
             'correction attempts of rhem3 (main + retry); passes = correction passes of the step INCLUDING its fallback pieces (nnewton '
             'delta); passes_rhem3 = passes of the rhem3 attempts only; picard; fallback = 1 when the macro step was rejected and redone '
             'as h/2 + h/2 (halves); accepted_main = 1 - fallback; Lrefresh = in-pass L refreshes; stop_pass / stop_by = the pass and test '
             'that accepted the rhem3 attempt (-1 / empty when the step fell back); rejects / exceptions = why attempts were rejected; '
             'nf = f evaluations of the step (Counters.nf delta, pieces included); f_ledger = ledger f charges of the step; '
             'n_pieces / max_depth / leaf_h_min = the fallback piece tree of the step; wall_traced_s = perf_counter of the step '
             'UNDER sys.settrace (inflated; never a cost); state_finite.',
    'attempts': 'one row per rhem3 correction attempt: step, attempt (0-based in the step), kind (main | retry_uQ | retry_uH), passes, '
                'accepted (the attempt returned) or rejected (it raised), stop_by (base_bound | floor | ...), reject (pass_cap | rate_gt1 '
                '| slow_cap | other), exception text.',
    'passes': 'one row per rhem3 correction pass (fullT.attach_v3_trace rows, every column kept) plus: nu = 1 + |u_P| (the floor scale '
              'of the attempt; = floor_tol / newton_tol), D_over_nu = |D_k| / nu, q_raw = |D_k| / |D_{k-1}| (unclipped ratio of the '
              'applied updates of the same attempt, k >= 1), L_refresh_this_pass = an in-pass L refresh happened on this pass, clean = '
              'k >= 2 and no in-pass refresh on passes k - 1 and k (the ratio is of one map Psi(u) = Phi(u; L(u)): L is re-formed at '
              'the iterate after every pass under L_at = iterate), q_clean = q_raw when clean else null; q_raw_d / q_clean_d = the same '
              'with |d_k| in the numerator (= rho, the rate-test ratio of the scheme); aborted = the pass raised before its update (rate > 1, '
              'the slow cap, a guard): it has a rate test (rate_test_rho, rate_test_outcome) but no |D_k|. Names of the fullT columns: '
              'd_norm = |d_k| = |Phi(u_k) - u_k|, dc_norm = |D_k| (the applied update; = |d_k| for plain Picard), q_stop = the rate the '
              'stop rule used (pass 0: min(1, carried rate)), q_resid = |d_k| / |d_{k-1}|, fac = q/(1-q) of the exact stop bound, '
              'base_bound = fac |d_k|, threshold = theta e_prev, floor_tol = newton_tol * nu, floor_ok, stopped, stop_by, exception, reject.',
    'rate_tests': 'one row per rhem3 rate test rho > picard_rate (fullT rows): rho, picard_rate, outcome ok | over | refresh | slow_pass '
                  '| raise, d_norm, d_prev.',
    'pieces': 'one row per one-step piece solve (start ramp and halves fallback; rhem2._one_step_solve): phase start | fallback, parent '
              'step (-1 in the start), t0, h, h_over_dt, depth (0 = h/2 piece of the fallback or a ramp sub-step; +1 per halving), passes, '
              'outcome converged | <exception>, stop = the piece stop test min(1, rate) |du| <= start_tol (1 + |u_P|) or the reason it '
              'failed, admissible_result, leaf = the piece whose state was kept (converged, admissible, not halved), nu = 1 + |u_P|, '
              'du_norms / q_raw / refreshed = per pass of the piece (q_raw = |du_k| / |du_{k-1}|), nf = f evaluations of the piece.',
    'run': 'Nt, dt, T, errors at T (relative l2 and max norm vs the Radau reference), u_T_sha256 = sha256 of the final state bytes, '
           'counters, the identity check against the stored record.',
}


# ------------------------------------------------------------------------------------------------ recorders
class _Pieces:
    """ramp_recorder (rhem2 hook) + the _one_step / _one_step_solve wrappers"""
    def __init__(self, s, dt):
        self.s, self.dt = s, dt; self.rows = []; self.stack = []; self.parent = -1; self.cur = None
    # rhem2._one_step_solve hook (record only)
    def ramp_begin(self, u0, t0, h):
        if self.cur is not None: self.cur['ramp_begin'] = True
    def ramp_pass(self, it, u, du, refreshed):
        c = self.cur
        if c is None: return
        if it == 0: c['nu'] = 1.0 + float(np.linalg.norm(u))
        nd = float(np.linalg.norm(du)); c['du_norms'].append(nd); c['refreshed'].append(int(refreshed))
        c['q_raw'].append(nd / c['du_norms'][-2] if len(c['du_norms']) > 1 and c['du_norms'][-2] > 0 else math.nan)
    def ramp_end(self, u):
        if self.cur is not None: self.cur['outcome'] = 'converged'; self.cur['stop'] = 'stop test min(1, rate) |du| <= start_tol (1 + |u_P|)'
    def wrap(self):
        s = self.s; o_step = s._one_step; o_solve = s._one_step_solve
        def one_step(u0, t0, h, prev=None, depth=0):
            fr = dict(depth=int(depth), rows=[], children=0)
            if self.stack: self.stack[-1]['children'] += 1
            self.stack.append(fr)
            ok = False
            try:
                u = o_step(u0, t0, h, prev=prev, depth=depth); ok = True; return u
            finally:
                self.stack.pop()
                for r in fr['rows']:
                    r['leaf'] = bool(ok and fr['children'] == 0 and r['outcome'] == 'converged')
                    r['halved'] = bool(fr['children'] > 0)
                    if r['outcome'] == 'converged' and fr['children'] > 0 and r['admissible_result'] is None:
                        r['admissible_result'] = False; r['stop'] = 'converged but the result was inadmissible: piece halved'
                    elif r['outcome'] == 'converged' and r['admissible_result'] is None: r['admissible_result'] = bool(ok)
        def one_step_solve(u0, t0, h, prev=None):
            c = dict(piece=len(self.rows), phase=('fallback' if getattr(s, '_in_fb', False) else 'start'), parent_step=int(self.parent),
                     t0=float(t0), h=float(h), h_over_dt=float(h) / self.dt, depth=(self.stack[-1]['depth'] if self.stack else None),
                     passes=0, outcome='', stop='', admissible_result=None, leaf=False, halved=False, nu=math.nan,
                     du_norms=[], q_raw=[], refreshed=[], nf=0, nnewton=0)
            self.rows.append(c)
            if self.stack: self.stack[-1]['rows'].append(c)
            prev_cur = self.cur; self.cur = c; nf0, nn0 = int(s.c.nf), int(s.c.nnewton)
            try:
                u = o_solve(u0, t0, h, prev=prev)
                if not c['outcome']: c['outcome'] = 'converged'; c['stop'] = 'returned (no ramp_end: another solver path)'
                return u
            except BaseException as e:
                c['outcome'] = f'{type(e).__name__}: {str(e)[:120]}'; c['stop'] = c['outcome']; c['admissible_result'] = False
                raise
            finally:
                c['nf'] = int(s.c.nf) - nf0; c['nnewton'] = int(s.c.nnewton) - nn0; c['passes'] = len(c['du_norms'])
                self.cur = prev_cur
        s._one_step = one_step; s._one_step_solve = one_step_solve


def _f_ledger(s):
    return sum(int(n) for (_c, k), n in s.c.led.counts.items() if k == 'f')


def traced_advance(eq, Nt):
    """ONE fresh HERMES run of eq at Nt, built and advanced exactly as hermes_core._one builds it (REGISTRY['HERMES'](eq,
    backend=PR.BACKEND), s.advance(eq.u0(), T/Nt, T, start=PR.START), an exception -> s.c.nfail += 1), with the recorders on.
    Returns (u or None, s, trace dict, probe of evaluate._attach_trace, wall, fail text)."""
    from HighOrderIntegration.integrators.registry import REGISTRY
    from HighOrderIntegration.benchmark import protocols as PR
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as EV
    from HighOrderIntegration.ml.validation import fullT as FT
    import hermes_scheme as HS
    HS.register()
    s = REGISTRY[HS.SCHEME_NAME](eq, backend=PR.BACKEND)
    dt = float(eq.T) / int(Nt)
    pc = _Pieces(s, dt); s.opts['ramp_recorder'] = pc; pc.wrap()
    vrec, on, off = FT.attach_v3_trace(s, shadow=False)
    probe = EV._attach_trace(s)
    steps = []; inner = s.step
    def step(t, h):
        k = len(steps); pc.parent = k
        r = dict(step=k, nf0=int(s.c.nf), fl0=_f_ledger(s), nn0=int(s.c.nnewton), fb0=int(s.c.nsubfb), np0=len(pc.rows), w0=time.perf_counter())
        steps.append(r); ok = False
        try:
            u = inner(t, h); ok = bool(np.all(np.isfinite(u))); return u
        finally:
            r.update(wall_traced_s=time.perf_counter() - r.pop('w0'), nf=int(s.c.nf) - r.pop('nf0'), f_ledger=_f_ledger(s) - r.pop('fl0'),
                     passes=int(s.c.nnewton) - r.pop('nn0'), fallback=int(s.c.nsubfb) - r.pop('fb0'), state_finite=ok)
            pcs = pc.rows[r.pop('np0'):]
            r.update(n_pieces=len(pcs), piece_passes=sum(p['passes'] for p in pcs), max_depth=max([p['depth'] for p in pcs if p['depth'] is not None] or [-1]),
                     leaf_h_min=min([p['h'] for p in pcs if p['leaf']] or [math.nan]), leaf_h=[p['h'] for p in pcs if p['leaf']])
            pc.parent = -1
    s.step = step
    fail = ''; on(); t0 = time.perf_counter()
    try:
        u = s.advance(eq.u0(), dt, eq.T, start=PR.START)
        if u is None: fail = 'advance returned None (non-finite or blow-up guard)'
    except Exception as e:
        u = None; s.c.nfail += 1; fail = f'{type(e).__name__}: {str(e)[:160]}'
    finally:
        off()
    wall = time.perf_counter() - t0
    return u, s, _assemble(s, vrec, steps, pc, dt), probe, wall, fail


def _cols(rows, keys=None):
    """list of dicts -> {column: [values]} (every key of every row; missing -> None)"""
    keys = keys or sorted({k for r in rows for k in r})
    return {k: [r.get(k) for r in rows] for k in keys}


def _assemble(s, vrec, steps, pc, dt):
    tol = float(s.opts.get('newton_tol', 1e-9))
    # every correction pass has exactly one rate-test row (the test line runs once per Picard pass, k = 0 included); a pass that
    # raised before its update (rate > 1, the slow cap, a guard) has no fullT pass row: it is kept as an aborted pass row
    done = {(r['step'], r['attempt'], r['k']): dict(r, aborted=False) for r in vrec['passes']}
    P = []
    for t in vrec['rates']:
        key = (t['step'], t['attempt'], t['k'])
        r = done.pop(key, None)
        if r is None:
            r = dict(step=t['step'], attempt=t['attempt'], k=t['k'], mode='picard', d_norm=t.get('d_norm'), dc_norm=math.nan, aborted=True,
                     stopped=False, stop_by='', exception=t.get('exception', ''), reject='', refreshed_so_far=t.get('refreshed_so_far'),
                     first_step=t.get('first_step'), floor_tol=None)
            if r['exception']:
                from HighOrderIntegration.ml.validation import fullT as FT
                r['reject'] = FT.reject_reason(r['exception'])
        r.update(rate_test_rho=t.get('rho'), rate_test_outcome=t.get('outcome'))
        P.append(r)
    P += sorted(done.values(), key=lambda r: (r['step'], r['attempt'], r['k']))      # passes with no rate row (none expected)
    P.sort(key=lambda r: (r['step'], r['attempt'], r['k']))
    for i, r in enumerate(P):
        pv = P[i - 1] if i > 0 and P[i - 1]['step'] == r['step'] and P[i - 1]['attempt'] == r['attempt'] else None
        pv2 = P[i - 2] if i > 1 and pv is not None and P[i - 2]['step'] == r['step'] and P[i - 2]['attempt'] == r['attempt'] else None
        if r.get('floor_tol') is None and pv is not None: r['floor_tol'] = pv.get('floor_tol')      # aborted pass: nu of its attempt
        if r['aborted'] and pv is not None and pv.get('exception') and r.get('exception') in ('', None, pv['exception']):
            # fullT writes the attempt's exception on the LAST row it has, i.e. the pass BEFORE the aborted one: move it to the pass that raised
            r.update(exception=pv['exception'], reject=pv.get('reject', ''), fb_reason=pv.get('fb_reason', ''))
            pv.update(exception='', reject='', fb_reason='')
        nu = (float(r['floor_tol']) / tol) if r.get('floor_tol') is not None else math.nan
        r['nu'] = nu; r['D_over_nu'] = float(r['dc_norm']) / nu if nu and math.isfinite(nu) else math.nan
        fin = lambda x: x is not None and math.isfinite(float(x))
        r['q_raw'] = (float(r['dc_norm']) / float(pv['dc_norm'])) if (pv is not None and fin(r['dc_norm']) and fin(pv['dc_norm']) and float(pv['dc_norm']) > 0) else math.nan
        r['q_raw_d'] = (float(r['d_norm']) / float(pv['dc_norm'])) if (pv is not None and fin(r['d_norm']) and fin(pv['dc_norm']) and float(pv['dc_norm']) > 0) else math.nan
        r['L_refresh_this_pass'] = bool((r['refreshed_so_far'] or 0) > ((pv['refreshed_so_far'] or 0) if pv is not None else 0))
        r['clean'] = bool(r['k'] >= 2 and pv is not None and pv2 is not None and r['refreshed_so_far'] == pv2['refreshed_so_far'])
        r['q_clean'] = r['q_raw'] if r['clean'] else math.nan
        r['q_clean_d'] = r['q_raw_d'] if r['clean'] else math.nan
    A = {}
    for r in P:
        a = A.setdefault((r['step'], r['attempt']), dict(step=r['step'], attempt=r['attempt'], kind=('retry_' + r['trace_retry_start']) if r.get('trace_retry_start') else 'main',
                                                         passes=0, accepted=None, stop_by='', reject='', exception=''))
        a['passes'] += 1
        if r.get('stopped'): a['accepted'] = True; a['stop_by'] = r['stop_by']
        if r.get('exception'): a['accepted'] = False; a['reject'] = r.get('reject', ''); a['exception'] = r['exception']
    for a in A.values():
        if a['accepted'] is None: a['accepted'] = False; a['exception'] = a['exception'] or 'attempt ended without a recorded stop'
    vs = {r['step']: r for r in vrec['steps']}
    S = []
    for r in steps:
        v = vs.get(r['step'], {})
        S.append(dict(r, t=v.get('t'), h=v.get('h'), e_prev_in=v.get('e_prev_in'), first_step=v.get('first_step'), attempts=v.get('attempts'),
                      passes_rhem3=sum(a['passes'] for a in A.values() if a['step'] == r['step']), picard=v.get('picard'), Lrefresh=v.get('Lrefresh'),
                      stop_pass=v.get('stop_pass'), stop_by=v.get('stop_by'), rejects=v.get('rejects'), exceptions=v.get('exceptions'),
                      accepted_main=int(r['fallback'] == 0)))
    pieces = [{k: v for k, v in p.items()} for p in pc.rows]
    return dict(trace_version=TRACE_VERSION, definitions=DEFS, dt=dt, newton_tol=tol, start_tol=float(s.opts.get('start_tol', 1e-7)),
                picard_rate=float(getattr(s, '_picard_rate', math.nan)), scheme_rules=str(getattr(s, 'rules_v', '')),
                steps=_cols(S), attempts=_cols(sorted(A.values(), key=lambda a: (a['step'], a['attempt']))), passes=_cols(P),
                rate_tests=_cols(vrec['rates']), pieces=_cols(pieces),
                counts=dict(steps=len(S), attempts=len(A), passes_main=len(P), rate_tests=len(vrec['rates']), pieces=len(pieces),
                            piece_passes=sum(p['passes'] for p in pieces)))


# ------------------------------------------------------------------------------------------------ the identity check + file
def _cmp_view(rec):
    import hermes_core as CO
    keys = ('counters', 'ledger', 'ledger_start', 'bk_kinds', 'bk_kinds_start', 'err_T_rel_l2', 'err_T_rel_linf', 'stable', 'status', 'fail',
            'q_map', 'q_iter', 'q_attempts', 'max_halving_depth_start', 'max_halving_depth_fallback', 'nnewton_start', 'start_span_steps')
    return CO.jsafe_back({k: rec.get(k) for k in keys})


def traced_record(case, Nt):
    """the traced run of one HERMES rung -> (fields shaped as hermes_core._one's record for the compared keys, trace dict, u, wall)"""
    import hermes_core as CO
    import hermes_scheme as HS
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as EV
    eq, _refp = CO.case_eq(case)
    u, s, tr, probe, wall, fail = traced_advance(eq, Nt)
    e2, ei = CO.errors(eq, u); stable = math.isfinite(e2)
    c = s.c.as_dict(); cnt = {k: c[k] for k in type(s.c).FIELDS if k not in ('w_ft', 'cost_start')}
    rej = bool(cnt.get('nsubfb', 0) > 0.5 * max(cnt.get('nsteps', 0), 1))
    status = ('rejected_regime' if rej else 'ok') if stable else ('failed' if fail else 'unstable')
    span = int(Nt) - int(cnt.get('nsteps', 0)) if stable else None
    af = EV.attribution_fields(c, probe); rs = getattr(s, '_rs', None)
    out = dict(counters=cnt, ledger=CO._led_list(s.c.led.counts), ledger_start=CO._led_list(s.c.led_start or {}), bk_kinds=CO._led_list(s.c.led.bk_kinds),
               bk_kinds_start=CO._led_list(s.bk_kinds_start or {}), err_T_rel_l2=e2, err_T_rel_linf=ei, stable=stable, status=status, fail=fail,
               q_map=af.get('q_map'), q_iter=af.get('q_iter'), q_attempts=af.get('q_attempts'), max_halving_depth_start=s.max_depth_start,
               max_halving_depth_fallback=s.max_depth_fallback, nnewton_start=(rs.nnewton_start if rs is not None else None), start_span_steps=span)
    sha = hashlib.sha256(np.ascontiguousarray(u, dtype=float).tobytes()).hexdigest() if u is not None else None
    tr['run'] = dict(case_id=case['case_id'], Nt=int(Nt), dt=float(eq.T) / int(Nt), T=float(eq.T), err_T_rel_l2=e2, err_T_rel_linf=ei, stable=stable,
                     status=status, fail=fail, u_T_sha256=sha, counters=cnt, wall_traced_s=wall, scheme=HS.SCHEME_NAME)
    return out, tr, u, wall


def trace_path(root, case_id, Nt):
    return os.path.join(root, 'traces', case_id, 'HERMES', f'Nt{int(Nt):08d}.trace.json.gz')


def attach(rec, case, Nt, root=None):
    """after hermes_core.run_record(case, 'HERMES', Nt, ...): the traced run, its file, the trace_* keys added to rec (in place)"""
    import hermes_core as CO
    root = root or os.environ.get(ROOT_ENV)
    if not root: raise RuntimeError(f'{ROOT_ENV} not set: the trace folder is unknown')
    if rec.get('kind') == 'timed' and rec.get('wall_s') is None and rec.get('wall_warmup') is not None:
        rec.update(trace_version=TRACE_VERSION, trace_status='skipped: warm-up over the wall cap (no timed repeat, no traced run)', trace_identical=None)
        return rec
    try:
        got, tr, u, wall = traced_record(case, Nt)
    except Exception as e:
        rec.update(trace_version=TRACE_VERSION, trace_status=f'trace run failed: {type(e).__name__}: {str(e)[:200]}', trace_identical=None)
        return rec
    a, b = _cmp_view(rec), _cmp_view(got)
    mism = sorted(k for k in a if a[k] != b[k])
    tr['identity'] = dict(identical=not mism, mismatch=mism, compared=sorted(a), stored={k: a[k] for k in mism}, traced={k: b[k] for k in mism})
    p = trace_path(root, case['case_id'], Nt); os.makedirs(os.path.dirname(p), exist_ok=True)
    raw = json.dumps(CO.jsafe(tr), sort_keys=True, allow_nan=False).encode()
    tmp = f'{p}.tmp{os.getpid()}'
    with gzip.GzipFile(tmp, 'wb', mtime=0) as fh: fh.write(raw)
    os.replace(tmp, p)
    cn = tr['counts']
    rec.update(trace_version=TRACE_VERSION, trace_file=os.path.relpath(p, root), trace_sha256=hashlib.sha256(open(p, 'rb').read()).hexdigest(),
               trace_identical=not mism, trace_mismatch=mism, trace_status='ok' if not mism else 'MISMATCH: ' + ', '.join(mism), trace_wall_s=wall,
               trace_n_steps=cn['steps'], trace_n_attempts=cn['attempts'], trace_n_passes_main=cn['passes_main'], trace_n_pieces=cn['pieces'],
               trace_n_piece_passes=cn['piece_passes'], u_T_sha256=tr['run']['u_T_sha256'])
    return rec


def install(CO, HS):
    """wrap hermes_core.run_record: a HERMES rung's record is produced by the original function unchanged, then attach() runs.
    Comparator rungs are untouched (none are run in this lane). Idempotent."""
    if getattr(CO.run_record, '_hermes_trace', False): return
    orig = CO.run_record
    def run_record(case, scheme, Nt, kind='timed', run_wall_cap_s=3600.0, repeats=CO.WALL_REPEATS):
        rec = orig(case, scheme, Nt, kind=kind, run_wall_cap_s=run_wall_cap_s, repeats=repeats)
        if scheme == HS.SCHEME_NAME and kind == 'timed': attach(rec, case, Nt)
        return rec
    run_record._hermes_trace = True; run_record._orig = orig
    CO.run_record = run_record


def read_trace(path):
    with gzip.open(path, 'rb') as fh: return json.loads(fh.read().decode())
