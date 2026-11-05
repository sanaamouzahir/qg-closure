"""g10_scheme.py -- the 1-D scheme under the rule set "g7 + the applicable g10 changes" (code name g10-1d; spec
experiments/spec/HERM_1D_G10PORT_RERUN_spec.md v1; the per-switch decision with file:line evidence is in LOG.md (b)).

Base: the rerun's HERMES = rHEM3-base under the g7 rules with the halves fallback (ml/hermes_1d_rerun/hermes_scheme.RHEM3Halves,
job 1904765). Every change is a SWITCH (dict `g10` of the constructor); at its default the scheme is bit-identical to RHEM3Halves
(test_g10_port.py: counters, ledger, bookkeeping kinds and the error at T on toy runs).

  switch               default     g10-1d     what (3-D name in brackets, integrators/scheme/rhem3.py at 2e3e65c6)
  jf                   'exact'     'fd'       every J(u) v by [f(u + eps v) - f(u)] / eps, eps = sqrt(eps_mach) (1 + |u|) / |v| (2-norms),
                                              f(u) reused (identity cache of the last 4 f calls; _Jf_ft reuses _fval's f) [jf]
  piece_stop           'abs'       'relative' fallback pieces stop when F(q) |D_k| <= 0.1 e_piece AND min(1, q) |D_k| <= 1e-7 (1 + |u^P|),
                                              or |D_k| <= 1e-9 (1 + |u^P|); e_piece = e_ref (h_piece / dt_ref)^5; e_ref = min(attempt
                                              estimate, last accepted estimate (dt / dt_acc)^5), else carried, else the 1e-7 rule
                                              [piece_stop relative + piece_eref capped + piece_stop_cap 1e-7]
  pred                 'rational'  'quintic'  the quintic Hermite predictor with the existing guard [pred]
  pred_after_fallback  'rational'  'free'     the step after a fallback uses `pred` too (the step after the START stays rational)
  skip_after_fallback  'off'       'on'       after a fallback, go straight to the halves until the 4th step, or earlier when
                                              q_hat = max over the top-level pieces of (dt / h_p) q_(p,1) < 0.5 [skip_after_fallback]
  est_mode             'sharp'     'bound'    e_prev = EW_omega(0) h |alpha| (no E^-1 action); first-step estimate unchanged [est_mode]
  piece_net            'off'       (NN2 arm)  the v3 pass net also in the fallback pieces, k >= 1, gate min(1, q_Phi) > 0.2 [substep_net]
  inexact, warm_start  n/a         n/a        1-D solves are direct banded LU (no tolerance, no guess): not ported (LOG.md (b) 4, 6)

How the two monolithic methods are changed: RHEM3._step_core and RHEM2._one_step_solve are taken from the PINNED package at
import, patched by exact text replacements (each `old` must occur exactly once; asserted), and compiled. _step_core keeps its
file name and line numbers (every replacement is one line for one line), so the ledger's call-site bookkeeping kinds
(benchmark/ledger._site_kind) resolve exactly as in the original. Each replaced line reduces to the original arithmetic when
its switch is at its default."""
import ast, inspect, math, textwrap, gc
import numpy as np
from HighOrderIntegration.integrators.sanaa import rhem2 as R2, rhem3 as R3
from HighOrderIntegration.benchmark import ledger as LG
import hermes_scheme as HS

RULE_SET_G10 = 'g10-1d'
RULE_SET_G7 = 'g7'
SWITCH_DEFAULTS = dict(jf='exact', piece_stop='abs', pred='rational', pred_after_fallback='rational', skip_after_fallback='off',
                       est_mode='sharp', piece_net='off')
SWITCH_VALUES = dict(jf=('exact', 'fd'), piece_stop=('abs', 'relative'), pred=('rational', 'quintic'), pred_after_fallback=('rational', 'free'),
                     skip_after_fallback=('off', 'on'), est_mode=('sharp', 'bound'), piece_net=('off', 'on'))
G10_1D = dict(jf='fd', piece_stop='relative', pred='quintic', pred_after_fallback='free', skip_after_fallback='on', est_mode='bound')
NOT_PORTED = dict(inexact='n/a: every 1-D E^-1 action is a direct banded LU solve (integrators/linear/banded.py:84, 99)',
                  warm_start='n/a: direct solves take no initial guess')
FD_EPS = math.sqrt(2.220446049250313e-16)
FD_CACHE = 4
PIECE_THETA = 0.1
PIECE_FLOOR = 1e-9
PIECE_CAP = 1e-7
PIECE_EST_POWER = 5
SKIP_M = 4
SKIP_QHAT = 0.5
PIECE_GATE = 0.2


def rule_set(sw):
    """'g7' when every switch is at its default, 'g10-1d' when every g10 switch is at its G10_1D value, else 'custom'"""
    s = dict(SWITCH_DEFAULTS, **(sw or {}))
    core = {k: v for k, v in s.items() if k != 'piece_net'}
    if all(core[k] == SWITCH_DEFAULTS[k] for k in core): return RULE_SET_G7
    if all(core[k] == G10_1D.get(k, SWITCH_DEFAULTS[k]) for k in core): return RULE_SET_G10
    return 'custom'


# ------------------------------------------------------------------------------------------------ the source patches
STEP_CORE_PATCHES = (
    # pred_after_fallback 'free': the e_prev-None step right after a fallback keeps the free predictor (rhem3.py:653)
    ("if self.e_prev is None or thE1 is None: pmode = 'rational'",
     "if (self.e_prev is None and not self._g10_free_now) or thE1 is None: pmode = 'rational'"),
    # est_mode 'bound': no E^-1 action for the accepted-step estimate (rhem3.py:1074-1075)
    ("itol('est'); e_vec = h * d['Einv'].apply(self._horner(d['Xv'], self._comb([(EWOM, alpha, 1.0)])))\n"
     "                    self.e_prev = float(np.linalg.norm(e_vec)); self.e_log.append((tn1, self.e_prev)); _V('scale', self.n); _V('norm', self.n)",
     "itol('est'); e_vec = None if self._g10_bound else h * d['Einv'].apply(self._horner(d['Xv'], self._comb([(EWOM, alpha, 1.0)])))\n"
     "                    self.e_prev = float(np.linalg.norm(e_vec)) if e_vec is not None else self._g10_ebound(h, alpha); self.e_log.append((tn1, self.e_prev)); _V('scale', self.n); _V('norm', self.n)"),
)
ONE_STEP_PATCHES = (
    # the piece context (None outside a fallback piece or with every piece switch off)
    ("g = G(u); nd_prev = 0.0; mode = 'picard'; refreshed = 0; want_refresh = False; stalls = 0",
     "g = G(u); nd_prev = 0.0; mode = 'picard'; refreshed = 0; want_refresh = False; stalls = 0; _pc = self._g10_piece_begin(h, nu)"),
    # piece_net: the net on pass k >= 1 (D_k = d_k + c_k, rate on D_k); every piece pass rate recorded (skip q_hat)
    ("                _V('scale', u.size); _V('norm', u.size)\n",
     "                _V('scale', u.size); _V('norm', u.size)\n"
     "                if _pc is not None: du, nd, rate = self._g10_piece_pass(_pc, it, du, nd, rate, u, u0, t1, h)\n"),
    # piece_stop 'relative' (the 'abs' expression unchanged when _pc is None or has no estimate)
    ("if min(1.0, rate) * nd <= tol * nu:",
     "if (min(1.0, rate) * nd <= tol * nu) if _pc is None else self._g10_piece_stop(_pc, rate, nd, nu, tol):"),
)


def patch_source(func, patches, keep_lines):
    """func's source with the exact replacements, compiled in a copy of func's module globals. keep_lines: every replacement
    keeps the line count and the code keeps func's file name and line numbers (call-site bookkeeping kinds unchanged)."""
    lines, first = inspect.getsourcelines(func)
    src = ''.join(lines)                    # the anchors carry the file's own indentation: replaced first, dedented after
    for old, new in patches:
        n = src.count(old)
        if n != 1: raise RuntimeError(f'g10 patch of {func.__qualname__}: anchor found {n} times (pinned package changed?): {old[:90]!r}')
        if keep_lines and old.count('\n') != new.count('\n'): raise RuntimeError(f'g10 patch changes the line count: {old[:60]!r}')
        src = src.replace(old, new)
    src = textwrap.dedent(src)
    tree = ast.parse(src); ast.increment_lineno(tree, first - 1)
    fname = func.__code__.co_filename if keep_lines else f'<g10 patch of {func.__code__.co_filename}>'
    g = dict(func.__globals__); exec(compile(tree, fname, 'exec'), g)
    out = g[func.__name__]; out.__g10_source__ = src
    return out


_STEP_CORE = patch_source(R3.RHEM3._step_core, STEP_CORE_PATCHES, keep_lines=True)
_ONE_STEP_SOLVE = patch_source(R2.RHEM2._one_step_solve, ONE_STEP_PATCHES, keep_lines=False)


class _Skip(Exception):
    """skip_after_fallback 'on': the full-dt attempt of this step is not made"""


class RHEM3G10(HS.RHEM3Halves):
    """RHEM3Halves + the g10-1d switches (module docstring). Record-only extras: self.g10_counts, self.piece_log (one dict per
    fallback piece solve: h, depth, passes, rates, stop kind, e_piece, net passes), self.pass_trace (the main passes)."""
    def __init__(self, problem, g10=None, **kw):
        sw = dict(SWITCH_DEFAULTS)
        for k, v in (g10 or {}).items():
            if k not in SWITCH_DEFAULTS: raise ValueError(f'g10 switch {k!r}: one of {sorted(SWITCH_DEFAULTS)}')
            if v not in SWITCH_VALUES[k]: raise ValueError(f'g10 switch {k}={v!r}: one of {SWITCH_VALUES[k]}')
            sw[k] = v
        if sw['pred'] != 'rational':
            if kw.get('pred', sw['pred']) != sw['pred']: raise ValueError(f"g10 pred={sw['pred']!r} contradicts pred={kw['pred']!r}")
            kw['pred'] = sw['pred']
        HS.RHEM3Halves.__init__(self, problem, **kw)
        self.g10 = sw; self.rule_set = rule_set(sw)
        if sw['piece_net'] == 'on' and not (self.opts.get('pass_net') and getattr(self, '_v3_pass', False)):
            raise ValueError("piece_net 'on' needs a v3 pass net (pass_net=<v3 N_2 model>)")
        self._g10_fd = sw['jf'] == 'fd'; self._g10_bound = sw['est_mode'] == 'bound'
        self._fcache = []
        self._after_fb = False
        self._eref_acc = None; self._eref_last = None; self._fb_eref = None
        self._skip = dict(last_fell_back=False, since=0, qhat=None); self._fb_q1 = []; self._pdepth = 0
        self.piece_log = []
        self.g10_counts = dict(n_jv_fd=0, n_f_fd=0, n_f_fd_base=0, n_fd_zero_v=0, n_fd_nonfinite_eps=0,
                               n_piece_theta=0, n_piece_floor=0, n_piece_abs_noest=0, n_cap_blocked=0,
                               n_eref_attempt=0, n_eref_capped=0, n_eref_carried=0, n_eref_none=0,
                               n_skipped=0, n_retry_m=0, n_retry_qhat=0, n_est_bound=0, n_pred_free_after_fb=0,
                               n_piece_net=0, n_piece_gate_off=0, n_piece_net_nonfinite=0)

    # ---------------------------------------------------------------- the patched monolithic methods
    _step_core = _STEP_CORE

    @property
    def _g10_free_now(self):
        on = self.g10['pred_after_fallback'] == 'free' and self._after_fb
        if on and self.e_prev is None: self.g10_counts['n_pred_free_after_fb'] += 1
        return on

    def _g10_ebound(self, h, alpha):
        self.g10_counts['n_est_bound'] += 1
        return float(self.EWom[0] * h * np.linalg.norm(alpha))

    # ---------------------------------------------------------------- jf 'fd'
    def _f(self, u, t):
        out = HS.RHEM3Halves._f(self, u, t)
        if self._g10_fd:
            self._fcache.insert(0, (u, t, out)); del self._fcache[FD_CACHE:]
        return out

    def _fcache_get(self, u, t):
        for uc, tc, fc in self._fcache:
            if uc is u and (tc is t or float(tc) == float(t)): return fc
        return None

    def _jvp(self, u, v, t):
        if not self._g10_fd: return HS.RHEM3Halves._jvp(self, u, v, t)
        return self._jvp_fd(u, v, t)

    def _jvp_fd(self, u, v, t, f0=None):
        """J(u) v ~ [f(u + eps v) - f(u)] / eps; the two norms are part of the operator (ledger key fdnorm[n=..], counted, priced as
        norm[n=..]); f(u) given, or from the cache, else one more f (key f_fd_base); the f of u + eps v: key f_fd (priced as f)"""
        n = int(np.size(u)); led = LG.active(); c = self.g10_counts; c['n_jv_fd'] += 1
        if led is not None: led.charge(f'fdnorm[n={n}]')
        nv = float(np.linalg.norm(v))
        if nv == 0.0: c['n_fd_zero_v'] += 1; return 0.0 * v
        if led is not None: led.charge(f'fdnorm[n={n}]')
        eps = FD_EPS * (1.0 + float(np.linalg.norm(u))) / nv
        if not (math.isfinite(eps) and eps > 0.0): c['n_fd_nonfinite_eps'] += 1; return v * float('nan')
        if f0 is None: f0 = self._fcache_get(u, t)
        if f0 is None:
            with LG.atomic('f_fd_base'): f0 = self.p.f(u, t)
            c['n_f_fd_base'] += 1
        R2._V('axpy', n); up = u + eps * v
        with LG.atomic('f_fd'): f1 = self.p.f(up, t)
        c['n_f_fd'] += 1
        R2._V('axpy', n); R2._V('scale', n)
        return (f1 - f0) * (1.0 / eps)

    def _Jf_ft(self, u, t):
        if not self._g10_fd: return HS.RHEM3Halves._Jf_ft(self, u, t)
        k = float(t); fu = self._fval(u, t)
        if self._fc[k][1] is None: self._fc[k][1] = self._jvp_fd(u, fu, t, f0=fu) + self._ft(u, t); R2._V('axpy', self.n)
        return self._fc[k][1]

    # ---------------------------------------------------------------- the pieces (piece_stop / piece_net / skip q_hat)
    def _one_step(self, u0, t0, h, prev=None, depth=0):
        self._pdepth = depth
        return HS.RHEM3Halves._one_step(self, u0, t0, h, prev=prev, depth=depth)

    def _one_step_solve(self, u0, t0, h, prev=None):
        self._pc_cur = None; top = self._in_fb and self._pdepth == 0 and self.g10['skip_after_fallback'] == 'on'
        try: u = _ONE_STEP_SOLVE(self, u0, t0, h, prev=prev)
        except BaseException:
            pc = self._pc_cur
            if pc is not None:
                pc['log'].update(ok=False)
                if top: self._fb_q1.append((float(h), max([1.0] + [float(x) for x in pc['rates'] if math.isfinite(x)])))
            raise
        pc = self._pc_cur
        if pc is not None and top:
            q1 = pc['rates'][0] if pc['rates'] else None
            with LG.suppress(): bad = not (np.all(np.isfinite(u)) and self.p.admissible(u))     # record only (the scheme's own test follows)
            if bad: q1 = max(1.0, q1 if q1 is not None else 1.0); pc['log'].update(end_inadmissible=True)
            self._fb_q1.append((float(h), q1))
        return u

    def _g10_piece_begin(self, h, nu):
        """the context of one one-step solve, or None (the start ramp; or every piece switch off -> the original code path)"""
        if not self._in_fb: return None
        sw = self.g10
        if sw['piece_stop'] == 'abs' and sw['piece_net'] == 'off' and sw['skip_after_fallback'] == 'off': return None
        thr = None; log = dict(h=float(h), depth=int(self._pdepth), stop_rule='abs')
        if sw['piece_stop'] == 'relative':
            er = self._fb_eref
            if er is not None and er.get('e_ref') is not None:
                e_piece = float(er['e_ref']) * (float(h) / float(er['dt_ref'])) ** PIECE_EST_POWER; thr = PIECE_THETA * e_piece
                log.update(stop_rule='relative', e_piece=e_piece, e_ref=float(er['e_ref']), dt_ref=float(er['dt_ref']), e_ref_src=er['src'])
            else: log.update(stop_rule='abs (no estimate)', e_ref_src='none')
        pc = dict(thr=thr, nu=nu, rates=[], net=sw['piece_net'] == 'on', d_prev=None, D_prev=None, nD_prev=0.0, prev_net=False,
                  npass=0, n_net=0, log=log)
        self._pc_cur = pc; self.piece_log.append(log)
        return pc

    def _g10_piece_pass(self, pc, it, du, nd, rate, u, u0, t1, h):
        """one piece pass: the net (piece_net 'on', k >= 1, gate min(1, q_Phi) > 0.2, q_Phi = the 3-D piece secant) -> (D, |D|, rate)"""
        d = du; D, nD, net_on = du, nd, False
        if pc['net'] and it > 0:
            n = u.size
            if pc['prev_net']:
                with LG.bookkeeping('secant'):
                    R2._V('axpy', n, 2); R2._V('norm', n)
                    q = float(np.linalg.norm(d - pc['d_prev'] + pc['D_prev'])) / max(float(pc['nD_prev']), 1e-300)
            else: q = float(rate)
            if math.isfinite(float(nd)) and math.isfinite(q) and min(1.0, q) > PIECE_GATE:
                qin = min(1.0, q) if pc['prev_net'] else q
                from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.features import pass_channels as _pc_v3, velocity_field as _vf_v3
                net, meta = self._ml_pass
                ch, sc = self._feat(lambda: _pc_v3(d, pc['d_prev'], u, u0, self._diffusivity(u), _vf_v3(self.p, t1, self.n), h,
                                                   getattr(self.p, 'dx', 1.0), meta.get('consts'), rate=qin))
                c = sc * self._nn_infer(net, ch)[0]; R2._V('scale', n); self.c.nMAC += meta['macs_per_point'] * self.n
                Dn = d + c; R2._V('axpy', n)
                with LG.bookkeeping('tests'): R2._V('norm', n); nDn = float(np.linalg.norm(Dn))
                if math.isfinite(nDn):
                    D, nD, net_on = Dn, nDn, True; rate = nD / pc['nD_prev'] if pc['nD_prev'] > 0 else 1.0
                    self.g10_counts['n_piece_net'] += 1; pc['n_net'] += 1
                else: self.g10_counts['n_piece_net_nonfinite'] += 1
            else: self.g10_counts['n_piece_gate_off'] += 1
        if it > 0: pc['rates'].append(float(rate))
        pc['d_prev'], pc['D_prev'], pc['nD_prev'], pc['prev_net'] = d, D, float(nD), net_on; pc['npass'] = it + 1
        return D, nD, rate

    def _g10_piece_stop(self, pc, rate, nd, nu, tol):
        """the stop of a piece: 'abs' (no estimate / piece_stop 'abs') exactly as the original; 'relative' + cap + floor"""
        if pc['thr'] is None:
            stop = min(1.0, rate) * nd <= tol * nu
            if stop:
                kind = 'abs_noest' if self.g10['piece_stop'] == 'relative' else 'abs'
                if kind == 'abs_noest': self.g10_counts['n_piece_abs_noest'] += 1
                pc['log'].update(ok=True, stop_kind=kind, npass=pc['npass'], rates=list(pc['rates']), n_net=pc['n_net'])
            return stop
        F = R3.stop_factor(rate, 'exact', R3.STOP_QCAP)
        kind = None
        if F * nd <= pc['thr']:
            if min(1.0, rate) * nd <= PIECE_CAP * nu: kind = 'theta'
            else: self.g10_counts['n_cap_blocked'] += 1
        if kind is None and nd <= PIECE_FLOOR * nu: kind = 'floor'
        if kind is None: return False
        self.g10_counts['n_piece_' + kind] += 1
        pc['log'].update(ok=True, stop_kind=kind, npass=pc['npass'], rates=list(pc['rates']), n_net=pc['n_net'], F_q_D=float(F * nd))
        return True

    # ---------------------------------------------------------------- e_ref of the pieces (piece_stop 'relative')
    def _carry_eref(self, e, dt):
        try: e = float(e)
        except (TypeError, ValueError): return
        if math.isfinite(e) and e > 0.0: self._eref_last = (e, float(dt))

    def _piece_eref(self, e_att, dt):
        c = self.g10_counts
        try: e = float(e_att) if e_att is not None else None
        except (TypeError, ValueError): e = None
        if e is not None and math.isfinite(e) and e > 0.0:
            c['n_eref_attempt'] += 1; self._carry_eref(e, dt)
            if self._eref_acc is not None:
                ea = self._eref_acc[0] * (float(dt) / self._eref_acc[1]) ** PIECE_EST_POWER
                if ea < e: c['n_eref_capped'] += 1; return dict(e_ref=ea, dt_ref=float(dt), src='attempt|accepted_cap', e_ref_attempt=e)
                return dict(e_ref=e, dt_ref=float(dt), src='attempt|below_accepted')
            return dict(e_ref=e, dt_ref=float(dt), src='attempt|no_accepted_yet')
        if self._eref_last is not None:
            c['n_eref_carried'] += 1; return dict(e_ref=self._eref_last[0], dt_ref=self._eref_last[1], src='carried')
        c['n_eref_none'] += 1; return dict(e_ref=None, dt_ref=None, src='none')

    # ---------------------------------------------------------------- skip_after_fallback
    def _skip_decide(self):
        if self.g10['skip_after_fallback'] != 'on' or not self._skip['last_fell_back']: return None
        qh = self._skip['qhat']
        if qh is not None and qh < SKIP_QHAT: self.g10_counts['n_retry_qhat'] += 1; return None
        if self._skip['since'] + 1 >= SKIP_M: self.g10_counts['n_retry_m'] += 1; return None
        self.g10_counts['n_skipped'] += 1
        return f"attempt skipped: the previous step fell back ({self._skip['since']} skipped since, q_hat {qh})"

    # ---------------------------------------------------------------- the macro step (RHEM3Halves._step_body + the switches)
    def _step_body(self, t, h):
        """hermes_scheme.RHEM3Halves._step_body; additions only under a switch: the skip decision, the e_ref bookkeeping of the
        relative piece stop, the q_hat state, the after-fallback predictor flag"""
        if not self.opts.get('substep_fallback', True): return self._step_core(t, h)
        if self.n >= 1024: gc.collect()
        c0 = self.c.decision_work(self.n)
        rec = self.opts.get('record'); nrec0 = len(rec) if rec is not None else 0
        rel = self.g10['piece_stop'] == 'relative'
        skip = self._skip_decide(); attempted = skip is None
        if rel: self._e_prev_step = None
        try:
            if skip is not None: raise _Skip(skip)
            k0 = self.c.nnewton; u = self._step_core(t, h); self._auto_record(self.c.decision_work(self.n) - c0, self.c.nnewton - k0)
            with LG.bookkeeping('tests'):
                R2._V('vop', u.size); ok = bool(np.all(np.isfinite(u)))
                if ok: R2._V('norm', u.size, 2); ok = bool(np.linalg.norm(u) <= 1e6 * (1 + np.linalg.norm(self.hist[-1][1])) and R2._admissible(self.p, u))
            if ok:
                if rel:
                    try:
                        ea = float(self.e_prev)
                        if math.isfinite(ea) and ea > 0.0: self._eref_acc = (ea, float(h))
                    except (TypeError, ValueError): pass
                    self._carry_eref(self.e_prev, h)
                if self.g10['skip_after_fallback'] == 'on': self._skip.update(last_fell_back=False, since=0, qhat=None)
                self._after_fb = False
                return u
            self.c.ninadm += 1; self._rej_reason = 'inadmissible accepted state'
        except _Skip as e: self._rej_reason = str(e)
        except (RuntimeError, ValueError, np.linalg.LinAlgError, FloatingPointError) as e: self._rej_reason = f'{type(e).__name__}: {str(e)[:80]}'
        if rec is not None: del rec[nrec0:]
        e_att = getattr(self, '_e_prev_step', None) if attempted else None
        self.c.nsubfb += 1; u = self.hist[-1][1]; tt = t; self._parent_attempt = (float(t), float(h), int(self.c.nsubfb))
        rs = getattr(self, '_rs', None); k0 = self.c.nnewton; l0 = dict(self.c.led.counts) if rs is not None else None
        self._fb_eref = self._piece_eref(e_att, h) if rel else None
        self._fb_q1 = []
        try:
            self._in_fb = True
            with np.errstate(all='ignore'):
                for hh in tuple(f * h for f in HS.HALVES):
                    u = self._one_step(u, tt, hh); tt += hh; self.c.nrampsteps += 1
        finally:
            self._in_fb = False; self._fb_eref = None
            if rs is not None:
                from HighOrderIntegration.benchmark.run_metrics import counts_delta, _add
                rs.n_passes_subfb += self.c.nnewton - k0; _add(rs.led_fallback, counts_delta(self.c.led.counts, l0))
        self._fc = {k: v for k, v in self._fc.items() if k in tuple(float(x[0]) for x in self.hist)}
        self.e_prev = None
        self._after_fb = True
        if self.g10['skip_after_fallback'] == 'on':
            qh = [(float(h) / hp) * q1 for hp, q1 in self._fb_q1 if hp > 0 and q1 is not None]
            self._skip.update(last_fell_back=True, since=(self._skip['since'] + 1) if skip is not None else 0, qhat=max(qh) if qh else None)
        return u


def make(p, g10=None, **kw):
    """the arm scheme: HERMES defaults (rHEM3-base, g7 rules, halves) + kw (pass net options) + the g10 switches"""
    return RHEM3G10(p, g10=g10, **{**HS.HERMES_DEFAULTS, **kw})
