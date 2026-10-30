"""ml3d/g7/nn1u_scheme.py -- the scheme with the 3-D NN1 that predicts the starting iterate u0 ITSELF (Sanaa 30 Oct; plan
experiments/S5_3d/spec/NN1_3d_u0_direct_PLAN.md section 9; builder ml3d/nn1u.py).  integrators/scheme/rhem3.py is NOT
edited (the running NN2 jobs sha-gate it): RHEM3U subclasses rhem3.RHEM3 (rules 'g7' + the 28 Oct NaN guard, pred 'nn1')
and overrides only:

  _nn1_start   u0 = nn1u.start(form, g, u_n, u_{n-1}, w): A -> m + sigma g, I -> u_n + s g.  The net output IS the start;
               NO u_R / u_Q / predictor field is added.  The base class's guard (admissible + |u - u_n| <= 3|u_n - u_{n-1}|
               + 0.5|u_n|, rhem3.py:1222-1229) is evaluated here on u0 (uncharged; the base class charges its own call
               right after, on the value returned): a failing or non-finite u0 -> the rational predictor u_R (the RULED
               fallback), then, if u_R fails too, the base class's linear / u_n guard start.  Counted per step.
  einv         input sets 'free' (no E^-1 input): the base class computes u_R before calling _nn1_start (rhem3.py:1203).
               Here that ONE action (the E^-1 solve) is DEFERRED: the right-hand side is kept and not solved.  The
               right-hand side itself (setup L(u_n), 4 N-vectors, Horner sums) is still built and charged by rhem3 before
               the call (removing it needs a rhem3 change): its wall is in rec['nn1u']['pre_nn1_wall'] and reported apart.
               u_R is built lazily (one E^-1 action, L re-formed at u_n first when a failed attempt moved it, ledger
               component 'pred', charged to that step) only when the guard / a non-finite u0 / the first-attempt rate test
               fires (plan 9.4, ruled 30 Oct).  Input sets 'R' pay u_R every step (their inputs need it), as the base.
  _solve_g7    for a deferred u_R: the base class's attempt sequence (rhem3.py:1459-1525) with u_R as a thunk (the plan's
               "_solve_g7 gets a thunk instead of an array"); otherwise the base method itself.  After a guard fallback
               the rate fallback is off (the base class's free_pred = False semantics).
  _step_body   --first-step (Sanaa 30 Oct, ON for the in-loop lanes): on the step right after a sub-step fallback (e_prev
               reset to None by rhem3.py:898-900; the Delta-t-spaced history u_n, u_{n-1}, u_{n-2}, f_n, f_{n-1}, f_{n-2},
               Jf is intact, rhem3.py:831), the base class would force the rational start (rhem3.py:1193-1194) and take the
               first-step estimate at it (rhem3.py:1292-1305).  With the switch on, the step runs as a normal step: NN1 sets
               the start, the first-step estimate (the same formula) is taken at that start and becomes e_prev, and the
               step gets the normal u_R / u_Q / u_H retries (bundled change (a) + (b), recorded per step).  The very first
               formula step after a ramp start is unchanged (rational).
Per formula step the record carries rec['nn1u'] = {after_fallback, nn1_start (a), first_override, retry (b), rate_fb_R,
guard_fb, nonfinite, lazy_uR, start_kind, feat_wall, e_first}; totals in scheme.n1u_tot."""
import math
import time

import numpy as np

from ml3d import nn1u as N1U

FIRST_PLACEHOLDER = 1.0          # e_prev while the first-step override runs; replaced in _nn1_start before any pass reads it
TOT_KEYS = ('nn1_start', 'first_override', 'retry', 'rate_fb_R', 'guard_fb', 'nonfinite', 'lazy_uR', 'lazy_uR_Lreform', 'deferred',
            'after_fallback', 'steps')


def _rhem3():
    from integrators.scheme import rhem3 as R3
    return R3


def _sync(a):
    try:
        a.block_until_ready()
    except AttributeError:
        pass
    return a


def scheme_class():
    R3 = _rhem3()

    class RHEM3U(R3.RHEM3):
        """rhem3.RHEM3, rules 'g7', pred 'nn1' with the u0-direct NN1 (module doc)"""

        def __init__(self, prob, n1u_net=None, arm=None, first_step=True, **opts):
            if n1u_net is None or arm is None:
                raise ValueError('RHEM3U needs n1u_net and arm')
            form, ins = N1U.split_arm(arm)
            m = getattr(n1u_net, 'meta', {}) or {}
            if m.get('nn1u_arm') != arm or m.get('nn1u_version') != N1U.VERSION:
                raise ValueError('RHEM3U: the net is arm %r version %r, asked %r %r (refused: a net of another form or '
                                 'input set must never be fed this builder)' % (m.get('nn1u_arm'), m.get('nn1u_version'),
                                                                                arm, N1U.VERSION))
            if int(m.get('cin', -1)) != N1U.n_channels(arm):
                raise ValueError('RHEM3U: the net has cin %s, arm %s needs %d' % (m.get('cin'), arm, N1U.n_channels(arm)))
            for k in ('pred', 'pred_net', 'rules'):
                if k in opts:
                    raise ValueError('RHEM3U sets %s itself' % k)
            R3.RHEM3.__init__(self, prob, pred='nn1', pred_net=n1u_net, rules='g7', **opts)
            self.arm, self.form, self.ins = arm, form, ins
            self.first_step_on = bool(first_step)
            self._after_fb = False
            self._defer = False
            self._stash = None
            self._uR = None
            self._fl = None
            self._S_cur = None
            self.last_u0 = None
            self.last_start = None
            self.n1u_tot = {k: 0 for k in TOT_KEYS}

        # ---------------------------------------------------------------------------------------- bookkeeping
        def start_ramp1d(self, u0, t0, dt):
            self._after_fb = False
            return R3.RHEM3.start_ramp1d(self, u0, t0, dt)

        def step(self, S, dt, tight=False):
            self._fl = None
            S2, rec = R3.RHEM3.step(self, S, dt, tight)
            fl = dict(self._fl) if self._fl is not None else {}
            lst = getattr(self, '_last_st', None) or {}
            fl['retry'] = int(lst.get('retry') is not None)
            fl['rate_fb_R'] = int(any((a or {}).get('attempt') == 'rational_fallback' for a in (lst.get('attempts') or [])))
            fl['substep_fallback'] = int(rec.get('kind') == 'three_step_substep_fallback')
            rec['nn1u'] = fl
            for k in TOT_KEYS:
                if k == 'steps':
                    self.n1u_tot[k] += 1
                elif k in fl:
                    self.n1u_tot[k] += int(bool(fl[k]))
            self._after_fb = rec.get('kind') == 'three_step_substep_fallback'
            return S2, rec

        # ---------------------------------------------------------------------------------------- the step
        def _step_body(self, S, h, tight):
            fl = self._fl = dict(after_fallback=int(self._after_fb), nn1_start=0, first_override=0, guard_fb=0,
                                 nonfinite=0, lazy_uR=0, lazy_uR_Lreform=0, deferred=0, feat_wall=0.0, pre_nn1_wall=0.0,
                                 start_kind=None, e_first=None)
            self._t_body = time.perf_counter()
            self._uR, self._stash = None, None
            self.last_u0 = self.last_start = None
            first = S.get('e_prev') is None
            hist_ok = all(S.get(k) is not None for k in ('u', 'um', 'uq', 'f', 'fm', 'fq', 'Jf'))
            if first and self.first_step_on and self._after_fb and hist_ok:
                S = dict(S, e_prev=FIRST_PLACEHOLDER)
                fl['first_override'] = 1
                first = False
            self._S_cur = S
            if not first and self.ins == 'free':
                self._defer = True
                fl['deferred'] = 1
            try:
                out = R3.RHEM3._step_body(self, S, h, tight)
            finally:
                self._defer = False
            if fl['first_override'] and fl['e_first'] is None:
                raise AssertionError('first-step override: the start was never set by NN1 (e_prev placeholder used)')
            return out

        def einv(self, v, dt, tan=False):
            if self._defer:                                  # the base class's u_R of this step (rhem3.py:1203): deferred
                self._defer = False
                self._stash = (v, dt, tan)
                return None
            return R3.RHEM3.einv(self, v, dt, tan)

        def _uR_now(self):
            """u_R: the precomputed one (inputs 'R') or the deferred action, built now and charged to this step.  The
            stashed right-hand side was built under L(u_n); E^-1 uses the CURRENT operator (rhem2 solve -> self.L, and the
            3-D problem's shared ops.un), so after a failed attempt (setup at the start + per-pass L re-forms) L is
            re-formed at u_n first (one declared extra L_form, ledger 'pred'; review D1 30 Oct).  On the guard path no
            setup has run since the predictor, self.Lpoint is u_n itself and nothing is re-formed."""
            if self._uR is None:
                if self._stash is None:
                    raise AssertionError('u_R requested with neither a computed nor a deferred rational action')
                v, dt, tan = self._stash
                un = self._S_cur['u']
                with self.led.component('pred'):
                    if self.Lpoint is not un:
                        self.setL(un)
                        self._fl['lazy_uR_Lreform'] += 1
                    self._uR = R3.RHEM3.einv(self, v, dt, tan)
                self._fl['lazy_uR'] += 1
            return self._uR

        def _guard_fails(self, v, un, um):
            """the base class's guard (rhem3.py:1222-1229) on v, uncharged (the base class charges its own call)"""
            p, xp = self.p, self.p.xp
            if v is None or not bool(xp.all(xp.isfinite(v))) or not p.admissible(v):
                return True
            lim = 3.0 * p.norm(un - um) + 0.5 * p.norm(un)
            return p.norm(v - un) > lim

        def _nn1_start(self, uR, uQ, uq, um, un, fq, fm, fn, h, st):
            fl, xp, net = self._fl, self.p.xp, self.pred_net
            _sync(uQ)
            # the step's work before NN1: setup L(u_n), the 4 N-vectors, the Horner sums, the quintic, and for inputs 'R'
            # the u_R action.  For inputs 'free' the u_R right-hand side is still built here by rhem3 (rational_pred,
            # rhem3.py:1178-1189; removing it needs a rhem3 change): reported apart, review D2 30 Oct
            fl['pre_nn1_wall'] = time.perf_counter() - self._t_body
            self._uR = uR                                    # None when deferred (inputs 'free')
            kap, spd = self.kappa(un), self.speed(un)
            t0 = time.perf_counter()
            x, c = self._feat(lambda: N1U.channels(self.arm, uR, uQ, uq, um, un, fq, fm, fn, h, kap, spd, self.fields.dx,
                                                    self.fields.w, crate_p=float(st['crate_p']),
                                                    consts=net.meta.get('consts'), xp=xp),
                              key='feat[nn1u_channels]')
            _sync(x)
            fl['feat_wall'] = time.perf_counter() - t0
            g = self._nn(net, x, c)
            self.cnt.d['n_MAC'] += int(net.meta['macs_per_point']) * R3._cells(x)
            self._V('axpy', R3._size(un))
            u0 = N1U.start(self.form, g, un, um, self.fields.w, xp)
            fl['nn1_start'] = 1
            self.last_u0 = u0
            start, kind = u0, 'nn1u'
            if not bool(xp.all(xp.isfinite(u0))):
                fl['nonfinite'] = 1
            if self._guard_fails(u0, un, um):
                fl['guard_fb'] = 1
                self.cnt.d['n_predfb'] += 1
                start, kind = self._uR_now(), 'rational (fallback of the learned start)'
                if self._guard_fails(start, un, um):     # the base class's last guard (rhem3.py:1244-1252)
                    ul = 2.0 * un - um
                    self._V('axpy', R3._size(un))
                    start, kind = (ul, 'linear') if self.p.admissible(ul) else (un, 'u_n')
                    self.cnt.d['n_predguard'] += 1
            fl['start_kind'] = kind
            if fl['first_override']:
                st['e_prev'] = self._first_estimate(start, h)
                fl['e_first'] = float(st['e_prev'])
            self.last_start = start
            return start

        def _first_estimate(self, uP, h):
            """the base class's first-step estimate at the predictor (rhem3.py:1293-1305, the same formula and charges) at
            the start uP.  The N-vectors at L(u_n) are recomputed (the base class caches them in a local the subclass
            cannot reach): 4 L-applications + 4 axpy, charged here under 'est' (declared overhead of the override)."""
            p, R = self.p, R3
            S = self._S_cur
            un, um, uq, fn, fm, fq, Jfn = (S[k] for k in ('u', 'um', 'uq', 'f', 'fm', 'fq', 'Jf'))
            tn1 = float(S['t']) + h
            n = R._size(un)
            EWOM = R.HEM3['EWom']
            A = R.ALPHA3
            with self._tag('est_first'), self.led.component('est'):
                Nq = fq - self.Lap(uq)
                Nm = fm - self.Lap(um)
                Nn = fn - self.Lap(un)
                Ndn = Jfn - self.Lap(fn)
                self._V('axpy', n, 4)
                fP = self.f(uP, tn1)
                NP_ = fP - self.Lap(uP)
                NdP_ = self.jvp(uP, fP, tn1) + self.ft(uP, tn1) - self.Lap(fP)
                aP = (A[0] * Nq + A[1] * Nm + A[2] * Nn + A[3] * h * Ndn + A[4] * NP_ + A[5] * h * NdP_)
                self._V('axpy', n, 8)
                self._V('scale', n, 2)
                e = float(p.norm(h * self.einv(self._hornerX(h, self._comb([(EWOM, aP, 1.0)])), h)))
            self.cnt.d['n_firstest'] += 1
            return e

        def _solve_g7(self, uP, uR, uQ, st, Sd, setup, use, G, un, um, fn, fm, h, tn, tn1, theta, first_est=False):
            fl = self._fl
            if fl is not None and fl.get('nn1_start'):
                if fl['guard_fb']:
                    uR = None                            # the base class after a guard fallback: free_pred False
                elif self.ins == 'free':
                    return self._solve_g7_lazy(uP, uQ, st, Sd, setup, use, G, un, um, fn, fm, h, tn, tn1, theta, first_est)
            return R3.RHEM3._solve_g7(self, uP, uR, uQ, st, Sd, setup, use, G, un, um, fn, fm, h, tn, tn1, theta,
                                      first_est=first_est)

        def _solve_g7_lazy(self, uP, uQ, st, Sd, setup, use, G, un, um, fn, fm, h, tn, tn1, theta, first_est=False):
            """rhem3.RHEM3._solve_g7 (rhem3.py:1459-1525) with u_R = a thunk: fb is True (a learned start), and u_R is built
            only on the rate fallback (go_R), with L re-formed at u_n first (_uR_now).  Line for line the base method
            otherwise (test (5b): a forced rate fallback in a real toy step, lazy == eager u_R, bit for bit)."""
            p = self.p
            n = R3._size(un)
            st['attempts'] = []
            st['start_used'] = None
            st['retry'] = None
            rej = (R3._Reject, ValueError, FloatingPointError)
            if first_est:
                try:
                    Sd[0] = setup(uP)
                    return self._passes_g7(uP, st, Sd, setup, G, un, h, tn1, theta, 'main', True)
                except (R3._PredFallback,) + rej as ex:
                    self.cnt.d['n_predfb'] += 1
                    self.cnt.d['n_first_step_reject'] += 1
                    raise self._fail3('first step: corrections did not contract (%s)' % (getattr(ex, 'kind', None)
                                                                                         or type(ex).__name__),
                                      {'k': getattr(ex, 'k', None), 'mode': 'picard', 'reject': 'first_step'})
            go_R = False
            try:
                Sd[0] = setup(uP)
                return self._passes_g7(uP, st, Sd, setup, G, un, h, tn1, theta, 'main', True)
            except R3._PredFallback:
                go_R = True
            except rej:
                go_R = True
            if go_R:
                self.cnt.d['n_predfb'] += 1
                uR = self._uR_now()
                st['start_used'], st['start_kind'] = uR, 'rational (fallback of the learned start)'
                try:
                    Sd[0] = setup(uR)
                    return self._passes_g7(uR, st, Sd, setup, G, un, h, tn1, theta, 'rational_fallback', False)
                except rej:
                    pass
            with self.led.component('pred'):
                uH = R3._features3d().hermite_u(un, um, fn, fm, h)
                self._V('axpy', n, 3)
                self._V('scale', n)
                sQ = float(p.norm(uQ - uH))
                thr = R3.RETRY_QTOL * float(h) ** 3 * float(p.norm(un))
                self._V('axpy', n)
            which = 'uQ' if sQ <= thr else 'uH'
            start = uQ if which == 'uQ' else uH
            self.cnt.d['n_retry'] += 1
            self.cnt.d['n_retry_' + which] += 1
            st['retry'] = {'start': which, 's_Q': sQ, 'thr': thr, 'ok': False}
            st['start_used'], st['start_kind'] = start, 'retry from %s' % which
            try:
                Sd[0] = setup(start)
                u = self._passes_g7(start, st, Sd, setup, G, un, h, tn1, theta, 'retry', False)
            except rej as ex:
                raise self._fail3('g7: the retry from %s was rejected too (%s)' % (which, ex),
                                  {'k': getattr(ex, 'k', None), 'mode': 'picard', 'reject': getattr(ex, 'kind', type(ex).__name__)})
            st['retry']['ok'] = True
            self.cnt.d['n_retry_ok'] += 1
            return u
    return RHEM3U


def make_scheme(prob, fields, lane, net=None, arm=None, first_step=True, record=None):
    """'base' = rhem3.RHEM3 rules 'g7', no nets (the Job 1 scheme exactly); 'loop' / 'val' = RHEM3U with the u0-direct NN1"""
    if lane == 'base':
        if net is not None:
            raise ValueError('the base lane has no net')
        return _rhem3().RHEM3(prob, fields=fields, rules='g7', record=record)
    if lane not in ('loop', 'val'):
        raise ValueError('lane %r: base, loop or val' % lane)
    return scheme_class()(prob, n1u_net=net, arm=arm, first_step=first_step, fields=fields, record=record)
