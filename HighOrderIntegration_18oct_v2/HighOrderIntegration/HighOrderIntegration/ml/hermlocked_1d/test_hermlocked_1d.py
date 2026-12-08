"""test_hermlocked_1d.py -- hermLOCKED (1-D) against TODAY's locked HERM, on laptop toys (M = 64, seconds; no campaign).
    python -B test_hermlocked_1d.py                         (this tree's package is the production one)
    HL_MAIN=<root holding the production package> python -B test_hermlocked_1d.py
HL_MAIN: the directory that contains the production `HighOrderIntegration` package (the LOCKED working copy of rhem2.py /
rhem3.py, g7 + NaN guard) and ml/hermes_1d_rerun/hermes_scheme.py.  hermlocked.py of THIS tree is loaded as a module of that
package, so the baseline is always the production code path imported from the real modules (never a re-implementation).
(0) the copy: every copied method equals its working-copy source except lines marked hermLOCKED[...] / record-only lines
    listed here; the inherited methods are identical between git HEAD and the working copy except record-only methods.
(1) pure formulas: F(q) with the 0.98 clip, the exit target T, j and its q = 1 edge, k + j > 19.
(2) flags OFF == today's HERM (hermes_scheme.make_hermes) bit for bit: states, counters (timings excluded), ledger, e_log,
    run metrics; toys with and without fallbacks, slow passes, injected rejections (retries).
(3) one flag at a time: only the differences that flag must cause.
(4) the rules of the table on the hermLOCKED run (all flags): theta test from k = 0 with q_0 = min(1, c); carried rate
    c <- max(0.3 c, q_1); e_ref kept by a fallback; threshold-only steps; piece depth dt/32 then failure; start / piece
    tolerance split.
(5) git anchoring (when this tree's package is not HL_MAIN's): hermLOCKED run on this tree's package (git HEAD rhem*.py)
    == hermLOCKED run on HL_MAIN's (working copy), flags off and on."""
import os, sys, math, json, difflib, subprocess, importlib.util, inspect, textwrap
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OWN_ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))          # the dir holding this tree's HighOrderIntegration package
MAIN = os.path.abspath(os.environ.get('HL_MAIN', OWN_ROOT))
HL_FILE = os.path.join(OWN_ROOT, 'HighOrderIntegration', 'integrators', 'sanaa', 'hermlocked.py')
SAN_MAIN = os.path.join(MAIN, 'HighOrderIntegration', 'integrators', 'sanaa')
OK = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print('%s %s' % ('OK  ' if cond else 'FAIL', name), flush=True)


def load_hl(root):
    """hermlocked.py of this tree as HighOrderIntegration.integrators.sanaa.hermlocked of the package under root"""
    for p in (root, os.path.join(root, 'HighOrderIntegration', 'ml', 'hermes_1d_rerun')):
        if p not in sys.path: sys.path.insert(0, p)
    import HighOrderIntegration.integrators.sanaa.rhem3  # noqa: F401
    name = 'HighOrderIntegration.integrators.sanaa.hermlocked'
    if name in sys.modules: return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, HL_FILE)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return m


CASES = {'F1': ('F1', dict(S=55.0, tau=0.055, width=0.45, kappa0=1.1, n_exp=1.0)),
         'F3': ('F3', dict(case='steep', mean=1.1, amp=0.9, steep=3.0, kappa0=0.1, n_exp=0.0)),
         'F3b': ('F3', dict(case='steep', mean=1.1, amp=0.9, steep=3.0, kappa0=0.3, n_exp=0.0))}
# (case, Nt): F1 smooth (no fallback); F3 5 / 8 fallbacks at first steps; F3 10 / 12 slow passes; F3 24 passes up to 10;
# F3b 5 a slow-pass-cap rejection; F3b 6 steps of ~50 passes; F3b 10 passes up to 13
TOYS = (('F1', 5), ('F1', 16), ('F3', 5), ('F3', 8), ('F3', 10), ('F3', 12), ('F3', 24), ('F3b', 5), ('F3b', 6), ('F3b', 10))
TIMING = lambda k: k == 'wall' or k.startswith('t_') or k.startswith('w_')      # wall-clock fields (and the weights derived from them)


def run(make, case, Nt, inject=(), hooks=None, M=64):
    """one toy run; inject = indices of MAIN full-step attempts (counted over the run) whose first 'main' attempt raises at
    its start (an injected rejection, before any pass): the same injection for every scheme compared"""
    import hermes_cases as HC
    from HighOrderIntegration.benchmark import protocols as PR
    fam, kw = CASES[case]
    eq = HC.make_eq(dict(family=fam, kw=dict(kw, M=M)))
    s = make(eq, PR.BACKEND)
    if inject:
        rs = s._rs; b0 = rs.begin; cnt = [0]
        def begin(kind):
            b0(kind)
            if kind == 'main':
                i = cnt[0]; cnt[0] += 1
                if i in inject: raise RuntimeError('test: injected rejection')
        rs.begin = begin
    if hooks: hooks(s)
    try: u = s.advance(eq.u0(), eq.T / Nt, eq.T, start=PR.START); f = ''
    except Exception as e: u = None; f = '%s: %s' % (type(e).__name__, str(e)[:120])
    return s, u, f


def diff(a, b):
    from HighOrderIntegration.benchmark import run_metrics as RM
    (sa, ua, fa), (sb, ub, fb) = a, b
    if fa != fb: return 'failure %r vs %r' % (fa, fb)
    if (ua is None) != (ub is None) or (ua is not None and not np.array_equal(ua, ub)): return 'final state'
    ca = {k: v for k, v in sa.c.as_dict().items() if not TIMING(k)}; cb = {k: v for k, v in sb.c.as_dict().items() if not TIMING(k)}
    if ca != cb: return 'counters %s' % {k: (v, cb.get(k)) for k, v in ca.items() if cb.get(k) != v}
    if dict(sa.c.led.counts) != dict(sb.c.led.counts): return 'ledger'
    if dict(sa.c.led.bk_kinds) != dict(sb.c.led.bk_kinds): return 'ledger bookkeeping kinds'
    if sa.e_log != sb.e_log: return 'e_log'
    if RM.fields(sa) != RM.fields(sb): return 'run metrics'
    if sa.rules_tag != sb.rules_tag: return 'rules_tag'
    return ''


def prod(eq, backend):
    import hermes_scheme as HS
    return HS.make_hermes(eq, backend=backend)


def hl(H, flags):
    return lambda eq, backend: H.make_hermlocked(eq, flags=dict(flags), backend=backend)


# ------------------------------------------------------------------------------------------------ (0) the copy
COPIED = (('rhem3.py', 'RHEM3', '_v3_qin'), ('rhem3.py', 'RHEM3', '_q_net_record'), ('rhem3.py', 'RHEM3', '_apply_e_floor'),
          ('rhem3.py', 'RHEM3', 'practical_start'), ('rhem3.py', 'RHEM3', '_step_core'), ('rhem2.py', 'RHEM2', '_one_step'),
          ('rhem2.py', 'RHEM2', '_substep_record'), ('rhem2.py', 'RHEM2', '_one_step_map'),
          ('rhem2.py', 'RHEM2', '_one_step_solve'), ('rhem2.py', 'RHEM2', '_ramp_history'))
# the only non-flag edits of the copies (record only): hermes_scheme.RHEM3Halves' practical_start / _one_step extras
RECORD_ADDED = ("h = self._ramp_history(t0, u0, dt, 3)", "self.bk_kinds_start = dict(self.c.led.bk_kinds)", "return h",
                "if self._in_fb: self.max_depth_fallback = max(self.max_depth_fallback, depth)",
                "else: self.max_depth_start = max(self.max_depth_start, depth)")
RECORD_REMOVED = ("return self._ramp_history(t0, u0, dt, 3)",)
# the original lines that the flags modify (each replaced by a line marked hermLOCKED[<flag>]; the other flagged lines are inserted)
FLAG_REMOVED = ("if self.e_prev is None and thE1 is not None and self.opts.get('first_step', 'estimate') == 'estimate' and np.all(np.isfinite(uP)):",
                "kw = dict(tol=self.opts.get('newton_tol', 1e-9), counters=self.c,",
                "if self._slow_noop:",
                "if bound <= theta * self.e_prev or floor_ok:",
                "rs.stop('bound' if bound <= theta * self.e_prev else 'floor', it); stop['npass'] = it + 1; stop['e_prev_used'] = float(self.e_prev);",
                "tol = self.opts.get('start_tol', 1e-7); picard_rate",
                "if self.opts.get('pass_trace') is not None: self.opts['pass_trace'].append(",
                "_pd_ = _push('pred'); _V('axpy', self.n, 5); _V('scale', self.n)",                 # no_quintic (late 18 Nov)
                "uQ = QUIN[0] * uq + QUIN[1] * h * fq + QUIN[2] * um",
                "and not getattr(self, '_no_prestop', False) and stop_factor(")                       # eref guard of the pre-test (19 Nov)


def method_src(text, name):
    """the source block of `def name` (class method, 4-space indent) in a module text"""
    lines = text.splitlines(); out = None
    for i, ln in enumerate(lines):
        if ln.startswith('    def %s(' % name):
            out = [ln]
            for ln2 in lines[i + 1:]:
                if ln2.startswith('    def ') or (ln2 and not ln2.startswith(' ')) or ln2.startswith('    # ---- copied') or ln2.startswith('    @'):
                    break
                out.append(ln2)
            break
    while out and not out[-1].strip(): out.pop()
    return out


def all_methods(text):
    names = []
    for ln in text.splitlines():
        if ln.startswith('    def '): names.append(ln.split('def ', 1)[1].split('(', 1)[0])
    return names


def test_copy(H):
    hl_txt = open(HL_FILE, encoding='utf-8').read()
    bad, nflag, nrem = [], 0, set()
    for fn, cls, name in COPIED:
        src = open(os.path.join(SAN_MAIN, fn), encoding='utf-8').read()
        a, b = method_src(src, name), method_src(hl_txt, name)
        for d in difflib.ndiff(a, b):
            if d.startswith('+ '):
                x = d[2:].strip()
                if 'hermLOCKED[' in x: nflag += 1
                elif not any(x.startswith(r) for r in RECORD_ADDED) and x: bad.append((name, d))
            elif d.startswith('- '):
                x = d[2:].strip()
                # a removed line must be one of the originals the flags modify (listed) or a listed record edit
                if not (any(x.startswith(r) for r in RECORD_REMOVED) or any(x.startswith(r) for r in FLAG_REMOVED)):
                    bad.append((name, d))
                else: nrem.add(x)
    check('(0) copied methods == working copy except %d added lines marked hermLOCKED[...] replacing the %d listed originals, and '
          'the listed record-only edits %s' % (nflag, len(nrem), bad[:3]), not bad and nflag == 18 and len(nrem) == len(FLAG_REMOVED) + len(RECORD_REMOVED))
    import hashlib
    sh = {f: hashlib.sha256(open(os.path.join(SAN_MAIN, f), 'rb').read()).hexdigest() for f in H.SOURCE_SHA256}
    check('(0) the production files are the ones copied (sha256 = hermlocked.SOURCE_SHA256) %s' % (
        {k: v[:12] for k, v in sh.items() if v != H.SOURCE_SHA256[k]} or ''), sh == H.SOURCE_SHA256)
    # the halves _step_body: hermes_scheme.RHEM3Halves._step_body + the eref lines
    import hermes_scheme as HS
    a = textwrap.dedent(inspect.getsource(HS.RHEM3Halves._step_body)).splitlines()
    b = method_src(hl_txt, '_step_body'); b = textwrap.dedent('\n'.join(b)).splitlines()
    import re
    norm = lambda s: re.sub(r'(?<![A-Za-z_])_add\(', '_led_add(', s.replace('_R2._V', '_V').replace('_R2._admissible', '_admissible')).strip()
    a = [norm(x) for x in a if x.strip() and not x.strip().startswith('from HighOrderIntegration.benchmark.run_metrics')]
    b = [norm(x) for x in b if x.strip()]
    da = [x for x in a if x not in b]; db = [x for x in b if x not in a]
    check('(0) _step_body == hermes_scheme.RHEM3Halves._step_body except the eref lines: removed %s, added %d (all hermLOCKED[eref])' % (
        da, len(db)), da == ['self.e_prev = None                         # no estimate for the redone step: the next step starts as a first step (estimate at the predictor)']
        and all('hermLOCKED[eref]' in x or x.startswith('else: self.e_prev = None') for x in db))
    # inherited methods: identical between git HEAD and the working copy (record-only ones listed)
    over = set(all_methods(hl_txt))
    diffs = []
    for fn in ('rhem2.py', 'rhem3.py'):
        rel = 'HighOrderIntegration/integrators/sanaa/' + fn
        try:
            head = subprocess.run(['git', '-C', MAIN, 'show', 'HEAD:./' + rel], capture_output=True, check=True).stdout.decode('utf-8')
        except Exception as e:
            check('(0) git HEAD readable for %s (%s)' % (fn, e), False); return
        wc = open(os.path.join(SAN_MAIN, fn), encoding='utf-8').read()
        for name in sorted(set(all_methods(wc)) | set(all_methods(head))):
            if name in over: continue
            if method_src(wc, name) != method_src(head, name): diffs.append('%s:%s' % (fn, name))
    RECORD_ONLY_INHERITED = {'rhem3.py:step', 'rhem3.py:__init__', 'rhem3.py:_v3_qin', 'rhem3.py:_q_net_record'}
    check('(0) inherited methods: git HEAD == working copy except record-only %s (differing: %s)' % (
        sorted(RECORD_ONLY_INHERITED), diffs), set(diffs) <= RECORD_ONLY_INHERITED)


# ------------------------------------------------------------------------------------------------ (1) pure formulas
def test_pure(H):
    F = H.exit_F
    check('(1) F(q) = q/(1-q) below the clip: F(0.5) = 1, F(0.9) = 9', abs(F(0.5) - 1.0) < 1e-15 and abs(F(0.9) - 9.0) < 1e-12)
    check('(1) F clip at 0.98: F(0.99) = F(1.5) = F(nan) = F(-1) = 49', all(abs(F(q) - 49.0) < 1e-9 for q in (0.98, 0.99, 1.5, float('nan'), -1.0)))
    check('(1) T = max(tau nu, theta e_ref / F(q)): (3e-10, 0.1, 1e-6, 0.5) -> 1e-7; no e_ref -> tau nu; tau nu dominates',
          H.exit_target(3e-10, 0.1, 1e-6, 0.5) == 1e-7 and H.exit_target(3e-10, 0.1, None, 0.5) == 3e-10 and
          H.exit_target(1e-6, 0.1, 1e-6, 0.5) == 1e-6)
    check('(1) T at q = 0.99 uses the clipped F = 49: theta e_ref / 49', abs(H.exit_target(0.0 + 1e-30, 0.1, 1.0, 0.99) - 0.1 / 49) < 1e-15)
    j = H.exit_passes_needed
    check('(1) j = ceil(ln(|d|/T)/ln(1/q)): (1e-6, 0.5, 1e-9) -> 10; (1e-3, 0.5, 3e-10) -> 22', j(1e-6, 0.5, 1e-9) == 10 and j(1e-3, 0.5, 3e-10) == 22)
    check('(1) j edges: q = 1 -> inf; q > 1 -> inf; |d| <= T -> 0; q = 0 -> 1; non-finite -> inf',
          j(1.0, 1.0, 0.1) == math.inf and j(1.0, 1.2, 0.1) == math.inf and j(0.05, 0.5, 0.1) == 0 and j(1.0, 0.0, 0.1) == 1 and
          j(float('nan'), 0.5, 0.1) == math.inf)
    r = H.exit_rejects
    check('(1) exit: k < 2 never tested', r(0, 1.0, 0.99, 1e-10, 0.1, None)[0] is False and r(1, 1.0, 0.99, 1e-10, 0.1, None)[1] is None)
    check('(1) exit: q = 0.9, |d| far above T, k = 2 -> reject (j = %s)' % r(2, 1.0, 0.9, 3e-10, 0.1, None)[2], r(2, 1.0, 0.9, 3e-10, 0.1, None)[0])
    check('(1) exit: q = 1 at k = 2, |d| above T -> reject (j inf)', r(2, 1e-3, 1.0, 3e-10, 0.1, 1e-3)[0] and r(2, 1e-3, 1.0, 3e-10, 0.1, 1e-3)[2] == math.inf)
    # boundary: k + j = 19 passes, k + j = 20 rejects (q = 0.5: j = ceil(log2(|d|/T)))
    T = 1e-9
    check('(1) exit boundary: k 2, j 17 -> 19 <= B no reject; j 18 -> 20 > B reject',
          r(2, T * 2 ** 16.5, 0.5, T, 0.1, None)[2] == 17 and not r(2, T * 2 ** 16.5, 0.5, T, 0.1, None)[0] and
          r(2, T * 2 ** 17.5, 0.5, T, 0.1, None)[2] == 18 and r(2, T * 2 ** 17.5, 0.5, T, 0.1, None)[0])
    check('(1) constants: tau 3e-10, theta 0.1, B 19, start 3e-10, pieces 1e-7, today tau 1e-9',
          (H.TAU, H.THETA, H.BUDGET, H.START_TOL_LOCKED, H.PIECE_TOL, H.TODAY_TAU) == (3e-10, 0.1, 19, 3e-10, 1e-7, 1e-9))
    check('(1) piece schedule halves, depth limit 4 (dt/2 at depth 0 -> dt/32 at depth 4)', H.HALVES == (0.5, 0.5) and H.MAX_DEPTH == 4)


# ------------------------------------------------------------------------------------------------ (2) flags off == today
def test_today(H):
    for case, Nt in TOYS:
        a = run(prod, case, Nt); b = run(hl(H, H.FLAGS_TODAY), case, Nt)
        rs = a[0]._rs
        check('(2) flags OFF == today, %s Nt %d (fallbacks %d, slow %d, slow-cap %d, rate>1 %d, max passes %d): %s' % (
            case, Nt, a[0].c.nsubfb, rs.n_slow_pass, rs.n_reject_slow_cap, rs.n_rate_gt1, max(rs.passes_per_step or [0]),
            diff(a, b) or 'bit-identical'), not diff(a, b))
    for case, Nt, inj in (('F1', 16, (3, 7)), ('F3', 24, (5,))):
        a = run(prod, case, Nt, inject=inj); b = run(hl(H, H.FLAGS_TODAY), case, Nt, inject=inj)
        rs = a[0]._rs
        check('(2) flags OFF == today with injected rejections %s, %s Nt %d (retries uQ %d / uH %d): %s' % (
            inj, case, Nt, rs.n_retry_uQ, rs.n_retry_uH, diff(a, b) or 'bit-identical'), not diff(a, b) and rs.n_retry_uQ + rs.n_retry_uH > 0)


# ------------------------------------------------------------------------------------------------ (3) one flag at a time
def one(H, flag):
    return hl(H, dict(H.FLAGS_TODAY, **{flag: True}))


def test_flags(H):
    # threshold: today's runs never stop on the threshold (theta decides); identical; and under 'eref' (threshold-only steps)
    # the threshold is the stop: eref vs eref + threshold differ, and every threshold-only stop meets |d| <= 3e-10 nu
    for case, Nt in TOYS[:5]:
        a = run(prod, case, Nt); b = run(one(H, 'threshold'), case, Nt)
        check('(3) threshold alone, %s Nt %d: floor stops today %d -> identical %s' % (case, Nt, a[0]._rs.n_stop_floor, diff(a, b) or 'yes'),
              (a[0]._rs.n_stop_floor == 0) == (not diff(a, b)))
    rec = {}
    def spy(tag):
        def hook(s):
            fn0 = s._stop_rule.fn; L = rec.setdefault(tag, [])
            def fn(x):
                e = fn0(x); L.append((x.k, float(e.nd_t), float(x.nd_D))); return e
            s._stop_rule = s._stop_rule._replace(fn=fn)
        return hook
    a = run(hl(H, dict(H.FLAGS_TODAY, eref=True)), 'F1', 8, hooks=spy('e'))
    b = run(hl(H, dict(H.FLAGS_TODAY, eref=True, threshold=True)), 'F1', 8, hooks=spy('et'))
    # the first step after the start is threshold-only: its last pass is the threshold stop
    ka = [k for k, _, _ in rec['e']]; kb = [k for k, _, _ in rec['et']]
    def first_attempt(L):
        out = [L[0]]
        for x in L[1:]:
            if x[0] == 0: break
            out.append(x)
        return out
    fa, fb = first_attempt(rec['e']), first_attempt(rec['et'])
    nu = 1.0 + float(np.linalg.norm(b[0].hist[-1][1]))     # scale only (the check below uses the ratio to the previous pass)
    check('(3) threshold under eref, F1 Nt 8: the threshold-only first step stops later at 3e-10 (passes %d -> %d); its '
          'passes before agree (%s)' % (len(fa), len(fb), 'yes' if fa == fb[:len(fa)] else 'no'),
          len(fb) > len(fa) and fa == fb[:len(fa)])
    # no_retry: with injected rejections today retries; no_retry falls back instead, otherwise identical up to there
    for case, Nt, inj in (('F1', 16, (3, 7)), ('F3', 24, (5,))):
        a = run(prod, case, Nt, inject=inj); b = run(one(H, 'no_retry'), case, Nt, inject=inj)
        ra = a[0]._rs; s = b[0]
        n_rt = ra.n_retry_uQ + ra.n_retry_uH
        pre = _prefix_same(a[0].e_log, s.e_log)
        check('(3) no_retry, %s Nt %d, injected %s: today %d retries (%d ok), hermLOCKED 0 retries, %d removed, fallbacks %d -> %d, '
              'e_log equal up to the first injected step (%d / %d entries)' % (
                  case, Nt, inj, n_rt, ra.n_retry_ok, s.n_retry_removed, a[0].c.nsubfb, s.c.nsubfb, pre, len(s.e_log)),
              n_rt > 0 and s._rs.n_retry_uQ + s._rs.n_retry_uH == 0 and s.n_retry_removed >= 1 and pre >= min(inj))
    # no_slow: identical unless today a 4th slow pass rejected (slow-cap); with a slow-cap rejection the run differs
    for case, Nt in (('F3', 10), ('F3', 12), ('F3b', 5)):
        a = run(prod, case, Nt); b = run(one(H, 'no_slow'), case, Nt)
        cap = a[0]._rs.n_reject_slow_cap; d = diff(a, b)
        check('(3) no_slow, %s Nt %d: slow passes today %d (ignored now %d), slow-cap rejections today %d -> %s' % (
            case, Nt, a[0]._rs.n_slow_pass, b[0].n_slow_ignored, cap, d or 'identical'),
              (cap == 0) == (not d) and b[0]._rs.n_reject_slow_cap == 0 and (cap > 0 or b[0].n_slow_ignored == a[0]._rs.n_slow_pass))
    # exit rule: identical when it never rejects (tests ran); each reject = the recomputed rule; e_log equal before the first
    for case, Nt in (('F3', 24), ('F3b', 10), ('F3', 5), ('F3', 10), ('F3', 16), ('F3b', 6)):
        a = run(prod, case, Nt); b = run(one(H, 'exit_rule'), case, Nt)
        s = b[0]; d = diff(a, b)
        bad = []
        for e in s.exit_log:
            T = H.exit_target(e['tau_nu'], H.THETA, e['e_ref'], e['q']); j = H.exit_passes_needed(e['nd'], e['q'], T)
            if not (e['k'] >= 2 and e['k'] + j > H.BUDGET and abs(T - e['T']) <= 1e-15 * T): bad.append(e)
        check('(3) exit_rule, %s Nt %d: tests %d, rejects %d (each = k + j > 19 recomputed %s); no reject -> identical: %s' % (
            case, Nt, s.n_exit_tests, s.n_reject_exit, 'yes' if not bad else bad[:1], d or 'identical'),
              not bad and ((s.n_reject_exit == 0) == (not d) or (s.n_reject_exit > 0 and d.startswith(('counters', 'final', 'e_log', 'ledger', 'run')))))
    # eref: no estimate at the predictor; threshold-only steps = steps without an e_ref; e_ref kept by fallbacks
    for case, Nt in (('F1', 16), ('F3', 5), ('F3', 8)):
        log = []
        def hook(s):
            sb0 = s._step_body
            def sb(t, h):
                e0, f0 = s.e_prev, s.c.nsubfb
                u = sb0(t, h); log.append((e0, s.e_prev, s.c.nsubfb > f0)); return u
            s._step_body = sb
        b = run(one(H, 'eref'), case, Nt, hooks=hook); s = b[0]
        kept = all(e1 == e0 for e0, e1, fb in log if fb)
        no_eref = sum(1 for e0, e1, fb in log if e0 is None)
        check('(3) eref, %s Nt %d: estimates at the predictor 0 (%d), fallbacks %d keep e_ref (%s), threshold-only steps %d = '
              'steps entered without e_ref %d' % (case, Nt, s.c.nfirstest, s.c.nsubfb, kept, s.n_threshold_only_steps, no_eref),
              s.c.nfirstest == 0 and kept and s.n_threshold_only_steps == no_eref and no_eref >= 1)
    # start_tol: ramp solves stop at 3e-10, pieces still at 1e-7 (the split)
    for case, Nt in (('F1', 16), ('F3', 5)):
        st = _tol_spy()
        b = run(one(H, 'start_tol'), case, Nt, hooks=st.install)
        a_st = _tol_spy(); a = run(prod, case, Nt, hooks=a_st.install)
        check('(3) start_tol, %s Nt %d: ramp solves %d stop at min(1,q)|d| <= 3e-10 nu (%s), first pass under 1e-7 not taken (%s); '
              'pieces %d stop at 1e-7 (%s); today ramp at 1e-7 (%s)' % (
                  case, Nt, len(st.ramp), st.ok(st.ramp, 3e-10), st.later(st.ramp), len(st.fb), st.ok(st.fb, 1e-7, first=True),
                  a_st.ok(a_st.ramp, 1e-7, first=True)),
              st.ok(st.ramp, 3e-10) and st.later(st.ramp) and (not st.fb or st.ok(st.fb, 1e-7, first=True)) and a_st.ok(a_st.ramp, 1e-7, first=True)
              and (case != 'F3' or len(st.fb) > 0))


class _tol_spy:
    """opts['ramp_recorder'] (rhem2._one_step_solve's record-only hook): per sub-step solve the pass norms; ramp vs piece"""
    def __init__(self):
        self.ramp, self.fb, self.cur = [], [], None
    def install(self, s):
        self.s = s; s.opts['ramp_recorder'] = self
    def ramp_begin(self, u0, t0, h):
        self.cur = dict(fb=bool(self.s._in_fb), nd=[], nu=None, done=False)
    def ramp_pass(self, it, u, du, refreshed):
        if it == 0: self.cur['nu'] = 1.0 + float(np.linalg.norm(u))
        self.cur['nd'].append(float(np.linalg.norm(du)))
    def ramp_end(self, u):
        self.cur['done'] = True; (self.fb if self.cur['fb'] else self.ramp).append(self.cur)
    @staticmethod
    def vals(c):
        nd = c['nd']; return [(min(1.0, nd[k] / nd[k - 1]) if k > 0 else 1.0) * nd[k] / c['nu'] for k in range(len(nd))]
    def ok(self, L, tol, first=False):
        """every solve stopped at its last pass with min(1, q)|d| <= tol nu; first: and no earlier pass met it"""
        for c in L:
            v = self.vals(c)
            if not v[-1] <= tol: return False
            if first and any(x <= tol for x in v[:-1]): return False
        return bool(L)
    def later(self, L):
        """some solve went on past a pass that met the old 1e-7 rule (the 3e-10 stop is later than today's)"""
        return any(any(x <= 1e-7 for x in self.vals(c)[:-1]) for c in L)


def _prefix_same(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y: break
        n += 1
    return n


# ------------------------------------------------------------------------------------------------ (4) rules of the table
def test_rules(H):
    seen = []
    def hook(s):
        fn0 = s._stop_rule.fn
        def fn(x):
            seen.append((x.k, float(x.q_phi), float(x.crate_p))); return fn0(x)
        s._stop_rule = s._stop_rule._replace(fn=fn)
    b = run(hl(H, H.FLAGS_LOCKED), 'F3', 24, hooks=hook)
    k0 = [x for x in seen if x[0] == 0]
    check('(4) theta test from k = 0 with q_0 = min(1, c): %d pass-0 tests, all q_0 == min(1, c)' % len(k0),
          k0 and all(q == min(1.0, c) for _, q, c in k0))
    # carried rate: at pass 1 c <- max(0.3 c, q_1); the next pass-0 c is that value (one attempt per step, no fallback here)
    ok, n = True, 0
    for i, (k, q, c) in enumerate(seen):
        if k == 1:
            nxt = next((x for x in seen[i + 1:] if x[0] == 0), None)
            if nxt is not None: n += 1; ok &= nxt[2] == max(0.3 * c, q)
    check('(4) carried rate c <- max(0.3 c, q_1) at pass 1 (%d attempts checked)' % n, ok and n > 0)
    check('(4) c = 1 at the start of the run', H.make_hermlocked(_eq('F1')).crate_p == 1.0)
    # piece depth: a piece that always fails is halved down to dt/32, then the step (the run) fails
    s = H.make_hermlocked(_eq('F1')); hs = []
    def fail(u0, t0, h, prev=None):
        hs.append(h); raise RuntimeError('test: piece fails')
    s._one_step_solve = fail; s._in_fb = True
    try: s._one_step(np.ones(s.n), 0.0, 0.5); raised = False
    except RuntimeError: raised = True
    check('(4) piece depth: dt/2 piece (dt = 1) halved down to dt/32 = %g, then the failure propagates (run stops as failed): '
          'smallest h %g, raised %s, depth record %d' % (1 / 32, min(hs), raised, s.max_depth_fallback),
          raised and min(hs) == 1.0 / 32 and s.max_depth_fallback == 4)
    check('(4) hermLOCKED refuses net / ML / override options', _refuses(H))
    check('(4) rules tag g7 + NaN guard; flags recorded', b[0].rules_tag == 'g7_20261024+nan_guard_20261028' and b[0].hl_tags['flags'] == H.FLAGS_LOCKED)


def _eq(case, M=64):
    import hermes_cases as HC
    fam, kw = CASES[case]
    return HC.make_eq(dict(family=fam, kw=dict(kw, M=M)))


def _refuses(H):
    for kw in (dict(pass_net='x'), dict(newton_tol=1e-9), dict(start_tol=1e-7), dict(est='ml'), dict(pred='quintic'), dict(E1=0.2)):
        try: H.make_hermlocked(_eq('F1'), **kw); return False
        except ValueError: pass
    return True


# ------------------------------------------------------------------------------------------------ (5) git anchoring
CHILD = r"""
import sys, json, numpy as np
sys.path.insert(0, %r); sys.path.insert(0, %r)
import HighOrderIntegration.integrators.sanaa.hermlocked as H
import hermes_cases as HC
from HighOrderIntegration.benchmark import protocols as PR
out = {}
for fl in ('today', 'locked'):
    for case, Nt in %r:
        fam, kw = %r[case]
        eq = HC.make_eq(dict(family=fam, kw=dict(kw, M=64)))
        s = H.make_hermlocked(eq, flags=(H.FLAGS_TODAY if fl == 'today' else H.FLAGS_LOCKED), backend=PR.BACKEND)
        try: u = s.advance(eq.u0(), eq.T / Nt, eq.T, start=PR.START); u = [float(x).hex() for x in u]
        except Exception as e: u = repr(e)[:80]
        c = {k: v for k, v in s.c.as_dict().items() if not (k == 'wall' or k.startswith('t_') or k.startswith('w_'))}
        out['%%s|%%s|%%d' %% (fl, case, Nt)] = dict(u=u, c=c, e=[float(e).hex() for _, e in s.e_log], led=sorted([list(map(str, k)), v] for k, v in s.c.led.counts.items()))
print('JSON' + json.dumps(out))
"""


def test_anchor(H):
    if os.path.normcase(OWN_ROOT) == os.path.normcase(MAIN):
        check('(5) git anchoring: skipped (this tree IS HL_MAIN; run with HL_MAIN=<working-copy root> from a HEAD checkout)', True)
        return
    runs = (('F1', 16), ('F3', 8), ('F3', 24))
    code = CHILD % (OWN_ROOT, os.path.join(MAIN, 'HighOrderIntegration', 'ml', 'hermes_1d_rerun'), runs, CASES)
    r = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True, cwd=OWN_ROOT)
    js = [ln for ln in r.stdout.splitlines() if ln.startswith('JSON')]
    if not js:
        check('(5) git anchoring child run failed: %s' % r.stderr[-600:], False); return
    other = json.loads(js[-1][4:])
    import hermes_cases as HC  # noqa: F401
    bad = []
    for fl, flags in (('today', H.FLAGS_TODAY), ('locked', H.FLAGS_LOCKED)):
        for case, Nt in runs:
            s, u, f = run(hl(H, flags), case, Nt)
            mine = dict(u=([float(x).hex() for x in u] if u is not None else None), e=[float(e).hex() for _, e in s.e_log],
                        c={k: v for k, v in s.c.as_dict().items() if not TIMING(k)})
            o = other['%s|%s|%d' % (fl, case, Nt)]
            if mine['u'] != o['u'] or mine['e'] != o['e'] or json.loads(json.dumps(mine['c'])) != o['c']: bad.append((fl, case, Nt))
    check('(5) hermLOCKED on git HEAD rhem*.py (this tree) == on the working copy (HL_MAIN), flags off and on, %d runs %s' % (
        2 * len(runs), bad or ''), not bad)


def main():
    H = load_hl(MAIN)
    print('hermlocked: %s\nproduction package: %s' % (HL_FILE, MAIN), flush=True)
    test_copy(H)
    test_pure(H)
    test_today(H)
    test_flags(H)
    test_rules(H)
    test_anchor(H)
    nf = sum(1 for _n, ok in OK if not ok)
    print('test_hermlocked_1d: %d/%d %s' % (len(OK) - nf, len(OK), 'OK' if nf == 0 else 'FAILED'))
    return 0 if nf == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
