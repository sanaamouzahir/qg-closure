"""hermes_scheme.py -- HERMES = plain Picard (rHEM3-base, no net) under the g7 rules, with the HALVES fallback (Sanaa 1 Nov,
ported from the 3-D scheme, Stable_implicit_.../integrators/scheme/rhem3.py at cf983b31: FALLBACK_SCHEDULES['halves'] =
(1/2, 1/2), the nested halving of a failed piece unchanged, depth <= 4, no ramp).

The 1-D fallback (integrators/sanaa/rhem2.py RHEM2._step_body) redoes a rejected macro step as the one-step-member sub-steps
h/16, h/16, h/8, h/4, h/2. HERMES redoes it as h/2 + h/2; each piece is RHEM2._one_step, which already halves a failed piece
(depth <= 4, counted nstarthalve) and stops on min(1, rate) |du| <= start_tol (1 + |u|), start_tol = 1e-7 -- the 3-D piece
rule (_onestep_1d / _onestep_1d_solve are the 3-D copies of exactly these 1-D functions). The ONLY change against
RHEM2._step_body is the sub-step tuple (test_hermes_1d_rerun.py checks the source text line by line).
The start ramp (the one-step history start of every rHEM3 run) is NOT a fallback and is unchanged; its cost is kept apart
(ruling F3: excluded from the headline cost, recorded in its own column).
The class name starts with 'RHEM' on purpose: evaluate._attach_trace (q_map) only traces classes named RHEM*."""
import numpy as np
from HighOrderIntegration.integrators.sanaa.rhem3 import RHEM3, RULES_G7, G6_RATE
from HighOrderIntegration.integrators.sanaa import rhem2 as _R2
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.benchmark import ledger as LG

SCHEME_NAME = 'HERMES'
FALLBACK_SCHEDULE = 'halves'
HALVES = (0.5, 0.5)
MAX_DEPTH = 4                     # RHEM2._one_step: `if depth >= 4: raise` (unchanged)
HERMES_DEFAULTS = dict(solver='hybrid', picard_rate=G6_RATE, stop_bound='exact', rules_v=RULES_G7)   # = registry 'rHEM3-base' + rules g7 explicit


class RHEM3Halves(RHEM3):
    """rHEM3-base + the halves fallback. Record-only extras: max halving depth reached (start / fallback pieces), the
    bookkeeping-kind counts at the end of the start (so est-kind charges of the start can be separated)."""
    def __init__(self, problem, **kw):
        RHEM3.__init__(self, problem, **kw)
        self.fallback_schedule = FALLBACK_SCHEDULE
        self.max_depth_start = 0; self.max_depth_fallback = 0; self._in_fb = False
        self.bk_kinds_start = None
    def practical_start(self, t0, u0, dt):
        h = RHEM3.practical_start(self, t0, u0, dt)
        self.bk_kinds_start = dict(self.c.led.bk_kinds)            # record only
        return h
    def _one_step(self, u0, t0, h, prev=None, depth=0):
        if self._in_fb: self.max_depth_fallback = max(self.max_depth_fallback, depth)
        else: self.max_depth_start = max(self.max_depth_start, depth)
        return RHEM3._one_step(self, u0, t0, h, prev=prev, depth=depth)
    def _step_body(self, t, h):
        """RHEM2._step_body with the halves schedule (the only change: the sub-step tuple)"""
        if not self.opts.get('substep_fallback', True): return self._step_core(t, h)
        if self.n >= 1024: import gc; gc.collect()          # 1-D harness only: dense operators of the previous step are cyclic garbage (closures); collect before allocating new ones
        c0 = self.c.decision_work(self.n)                 # frozen 18 Oct work measure: decisions never read the accounting (v5 merge)
        rec = self.opts.get('record'); nrec0 = len(rec) if rec is not None else 0
        try:
            k0 = self.c.nnewton; u = self._step_core(t, h); self._auto_record(self.c.decision_work(self.n) - c0, self.c.nnewton - k0)
            with LG.bookkeeping('tests'):     # the accepted-state test (isfinite, 2 norms, admissible): bookkeeping (Sanaa ruling 22 Oct), counting only
                _R2._V('vop', u.size); ok = bool(np.all(np.isfinite(u)))
                if ok: _R2._V('norm', u.size, 2); ok = bool(np.linalg.norm(u) <= 1e6 * (1 + np.linalg.norm(self.hist[-1][1])) and _R2._admissible(self.p, u))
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
                from HighOrderIntegration.benchmark.run_metrics import counts_delta, _add
                rs.n_passes_subfb += self.c.nnewton - k0; _add(rs.led_fallback, counts_delta(self.c.led.counts, l0))
        self._fc = {k: v for k, v in self._fc.items() if k in tuple(float(x[0]) for x in self.hist)}
        self.e_prev = None                         # no estimate for the redone step: the next step starts as a first step (estimate at the predictor)
        return u


def make_hermes(p, **kw):
    return RHEM3Halves(p, **{**HERMES_DEFAULTS, **kw})


def register():
    """REGISTRY['HERMES'] in THIS process (registry.py on disk untouched); idempotent"""
    REGISTRY[SCHEME_NAME] = make_hermes
    return REGISTRY
