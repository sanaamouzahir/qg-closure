"""s8_hermrp.py -- the members HERM(3,3), HERM(4,4), HERM(6,2), HERM(7,1) (and HERM(3,1) through the same generic path) in the 1-D
code, with the three rule sets RL, R1, R2 and the fallback of the d = 2 code (SPEC_8 section 2 item 2; SPEC.md 2.1-2.3; SPEC_4;
SPEC_3_rev2 2.2).  ADDITIVE: a new folder; no existing file is changed.

SWITCH (off by default): build_scheme(eq, member=None, ...).  member None = OFF = s8_herm31new.build_scheme unchanged (the new
HERM(3,1) of 28 Dec, the package v2 scheme): the generic class is not even constructed, so OFF is bit-identical by construction
(test_s8rp.py also runs it).  member in MEMBERS = ON.

THE MEMBER STEP = the locked 1-D full step (hermlocked._step_core, copied verbatim into s8rp_core.py by make_s8rp_core.py) with the
member-dependent lines replaced (marked '# s8rp[...]'):  E(X) u_{n+1} = P(X) u_n + h sum_j EW_j(X) N_{n+j} + h^2 sum_j EWd_j(X)
Nd_{n+j}, X = h L, N = f - L u, Nd = J f + f_t - L f;  L = the locked 1-D linear part, formed at the iterate and re-formed at every
pass (the lock's L_at 'iterate'); E^-1 by the lock's partial fractions of E (banded back-end: one real banded solve per real zero,
one complex banded solve per conjugate pair: HERM(3,3) 2 complex, Pade (4,5) members 1 real + 2 complex).  Plain fixed point
(no Newton, no Anderson, no relaxation, no preconditioner): the lock's pass loop unchanged; tol 3e-10, tol_p 1e-7, B = 19.
Weights: s8_cheap_coef.py, a byte copy of the d = 2 file (branch section8-combo-20261229, tip 1c32750a; sha256 1dda0c7eef57e469...),
HERM(3,1) from rhem3_Q23.json (byte copy, sha256 be7f263fcfa4f3db...), floats = the correctly rounded rationals.

RULE SETS (SPEC_3_rev2 2.2, as the d = 2 GRID_RULES):
  RL  predictor of Part I 7.1 for the member (polynomial of degree <= r through N_{n+1-r} .. N_n and h Nd_n; s8_cheap_coef.pred_part1),
      theta 0.1, the rate of pass 0 = the 1-D lock's own rule min(1, crate_p) (declared: the 1-D lock carries a rate at pass 0;
      the d = 2 lock uses 1; RL keeps each code's lock so that HERM(3,1) RL IS the lock)
  R1  the three-level predictor of SPEC.md 2.3, theta 1, rate of pass 0 = the last measured rate (pass k >= 1) of the previous
      attempt, clipped to [0.001, 0.98]
  R2  as R1 with theta 2
FALLBACK (as the d = 2 code: "EXACTLY the locked fallback"): the inherited halves fallback of the lock (_step_body: two HERM(1,2)
pieces of h/2, Pade (2,3), halved down to h/32, then the run fails) with the 28 Dec piece exit test ON (s8_herm31new, the budget
rule in the pieces, B = 19), tol_p = 1e-7.  The history stays uniform (the pieces end on the level), so no level is ever missing;
e_ref is kept over a fallback (lock flag eref).
START (SPEC.md 2.1): HERM(3,1) keeps the lock's ramp (it IS the lock).  Every other member: the levels t_1 .. t_(m-1) by the
locked HERM(3,1) (the new HERM(3,1), piece exit on) marched from t_0 with step dt/8, every 8th level kept, f and J f + f_t at each
kept level; all of it is start work (outside C), recorded in s8_start (its own ledger, priced apart)."""
import math
import os
import sys
import time
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import s8_cheap_coef as CF  # noqa: E402  (byte copy of the d = 2 module; WFILE re-pointed to the byte copy of the json)
CF.WFILE = os.path.join(HERE, 'rhem3_Q23.json')

def __getattr__(name):
    """hl_records.HLRecorder looks up exit_rejects / BUDGET in the module of the scheme's class (sys.modules[type(s).__module__]),
    as s8_herm31new re-exports them: the locked ones, unchanged (record only). Lazy, so that importing this module does not import
    the package (fix of 29 Dec: run_one failed with 'module s8_hermrp has no attribute exit_rejects' on every generic run)."""
    if name in ('exit_rejects', 'BUDGET'):
        from HighOrderIntegration.integrators.sanaa import hermlocked as H
        return getattr(H, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


MEMBERS = ('HERM31', 'HERM33', 'HERM44', 'HERM62', 'HERM71')
NEW_MEMBERS = ('HERM33', 'HERM44', 'HERM62', 'HERM71')
RULES = {'RL': dict(pred='part1', theta=0.1, q0='lock'), 'R1': dict(pred='2.3', theta=1.0, q0='carried'),
         'R2': dict(pred='2.3', theta=2.0, q0='carried')}
QCLIP = (0.001, 0.98)
START_SUB = 8


def _ordered_pred(q):
    """{'N': {j: c}, 'D': {j: c}} -> [(kind, j, c)]: values oldest first, then derivatives oldest first (RL: the lock's order)"""
    return [('N', j, float(c)) for j, c in sorted(q['N'].items())] + [('D', j, float(c)) for j, c in sorted(q['D'].items())]


def member_table(member, rules):
    if member not in MEMBERS: raise ValueError(f'member {member!r}: one of {MEMBERS}')
    if rules not in RULES: raise ValueError(f'rules {rules!r}: one of {tuple(RULES)}')
    m = CF.MEMBERS[member](); R = RULES[rules]
    fl = lambda p: [float(x) for x in p]                                        # noqa: E731
    if R['pred'] == 'part1':
        q = CF.pred_part1(int(m['r'])); pN, pD = _ordered_pred(q['N']), _ordered_pred(q['D'])
    else:
        pN = [('N', j, float(c)) for j, c in CF.PRED_N['N'].items()] + [('D', j, float(c)) for j, c in CF.PRED_N['D'].items()]
        pD = [('N', j, float(c)) for j, c in CF.PRED_D['N'].items()] + [('D', j, float(c)) for j, c in CF.PRED_D['D'].items()]
    eta = []
    for j in sorted(set(m['eta_N']) | set(m['eta_D'])):
        if j in m['eta_N']: eta.append(('N', j, float(m['eta_N'][j])))
        if j in m['eta_D']: eta.append(('D', j, float(m['eta_D'][j])))
    jall = [j for j in list(m['EW']) + list(m['EWd']) + list(m['eta_N']) + list(m['eta_D']) + [t[1] for t in pN + pD] if j <= 0]
    jmin = min(jall + [0])
    jd = sorted({j for j in list(m['EWd']) + list(m['eta_D']) + [t[1] for t in pN + pD if t[0] == 'D'] if j <= 0}, reverse=True)
    jw = [j for j in list(m['EW']) + list(m['EWd']) if j <= 0]
    return dict(member=member, rules=rules, name=m['name'], r=int(m['r']), p=int(m['p']), order=int(m['order']), pade=m['pade'],
                E=fl(m['E']), P=fl(m['P']), EW={j: fl(c) for j, c in m['EW'].items()}, EWd={j: fl(c) for j, c in m['EWd'].items()},
                chi=fl(m['chi']), eta=eta, predN=pN, predD=pD, theta=float(R['theta']), q0=R['q0'], pred=R['pred'],
                levels=1 - jmin, jlev=list(range(0, jmin - 1, -1)), jdlev=jd, jr=list(range(0, min(jw + [0]) - 1, -1)))


def _classes():
    import s8_herm31new as S
    from s8rp_core import StepCoreRP
    from HighOrderIntegration.integrators.sanaa import hermlocked as H
    from HighOrderIntegration.benchmark import ledger as LG

    class RHEMrpS8(StepCoreRP, S.RHEM3HermLockedS8):
        """generic HERM(r,p) member on the locked 1-D step (s8rp_core) + the 28 Dec piece exit test (piece_exit)"""
        def __init__(self, problem, member, rules, flags=None, piece_exit=True, **kw):
            S.RHEM3HermLockedS8.__init__(self, problem, flags=flags, piece_exit=piece_exit, **kw)
            self.s8m = member_table(member, rules)
            self.nhist = self.s8m['levels'] - 1                     # the window _advance keeps (instance attribute)
            self.order = self.s8m['order']
            self._s8_qlast = 1.0
            self.s8_start = None
            self.hl_tags = dict(self.hl_tags, s8_member=member, s8_rules=rules, s8_levels=self.s8m['levels'])

        def _s8_q0(self):
            if self.s8m['q0'] == 'lock': return min(1.0, self.crate_p)
            return min(QCLIP[1], max(QCLIP[0], float(self._s8_qlast)))

        def _s8_note_rate(self, it, rate):
            if it > 0: self._s8_qlast = float(rate)

        def practical_start(self, t0, u0, dt):
            if self.s8m['member'] == 'HERM31': return H.RHEM3HermLocked.practical_start(self, t0, u0, dt)   # the lock's ramp
            nlev = self.s8m['levels']; h8 = dt / START_SUB; tic = time.perf_counter()
            sub = S.RHEM3HermLockedS8(self.p, flags=dict(self.hl_flags), piece_exit=bool(self.s8_piece_exit), backend=type(self.lin))
            sub.dt = h8; kept = [(t0, np.array(u0, copy=True))]
            with LG.activate(sub.c.led):
                # the lock's ramp returns the levels t0 + h8, t0 + 2 h8, t0 + 3 h8 (not t0): k = sub-steps done = the index of the last
                # returned level, read from its time (fix of 29 Dec: a counter that assumed (t0, t0 + h8, t0 + 2 h8) labelled every
                # kept level one sub-step early -> an O(dt^2) start error on the heated rod; INCIDENT_LOG 29 Dec)
                sub.hist = list(sub.practical_start(t0, u0, h8))
                ks = [int(round((tt - t0) / h8)) for tt, _u in sub.hist]
                if ks != list(range(ks[-1] - len(ks) + 1, ks[-1] + 1)) or any(abs(tt - (t0 + kk * h8)) > 1e-12 * max(1.0, abs(tt))
                                                                              for (tt, _u), kk in zip(sub.hist, ks)):
                    raise RuntimeError(f's8 start: ramp levels {[tt for tt, _ in sub.hist]} are not consecutive multiples of dt/8')
                for (tt, uu), kk in zip(sub.hist, ks):
                    if kk > 0 and kk % START_SUB == 0: kept.append((t0 + (kk // START_SUB) * dt, uu))
                k = ks[-1]
                while k < START_SUB * (nlev - 1):
                    t = sub.hist[-1][0]; un = sub.step(t, h8)
                    if un is None or not np.all(np.isfinite(un)): raise RuntimeError('s8 start: the dt/8 march of HERM(3,1) failed')
                    k += 1; sub.hist.append((t0 + k * h8, un)); sub.hist = sub.hist[-3:]
                    if k % START_SUB == 0: kept.append((t0 + (k // START_SUB) * dt, un))
            if len(kept) != nlev: raise RuntimeError(f's8 start: {len(kept)} levels, want {nlev}')
            for tk, uk in kept:                                     # f and J f + f_t at every kept level: start work (outside C)
                self._fval(uk, tk); self._Jf_ft(uk, tk)
            self.s8_start = dict(sub_steps=int(k), sub_dt=h8, levels=nlev, wall_s=time.perf_counter() - tic,
                                 sub_counters={f: getattr(sub.c, f) for f in type(sub.c).FIELDS},
                                 sub_ledger=[[str(c), str(kk), int(n)] for (c, kk), n in sorted(sub.c.led.counts.items())],
                                 sub_fallbacks=int(sub.c.nsubfb))
            return kept
    return RHEMrpS8


_CLS = [None]


def scheme_class():
    if _CLS[0] is None: _CLS[0] = _classes()
    return _CLS[0]


def build_scheme(eq, member=None, rules='RL', piece_tol=False, budget=19, piece_exit=True):
    """member None (default) = OFF: s8_herm31new.build_scheme unchanged.  Else the generic member (FLAGS_LOCKED, production back-end)."""
    import s8_herm31new as S
    if member is None: return S.build_scheme(eq, piece_tol=piece_tol, budget=budget, piece_exit=piece_exit)
    from HighOrderIntegration.benchmark import protocols as PR
    from HighOrderIntegration.integrators.sanaa import hermlocked as H
    flags = dict(H.FLAGS_LOCKED, piece_tol=bool(piece_tol), budget=int(budget))
    s = scheme_class()(eq, member, rules, flags=dict(flags), piece_exit=bool(piece_exit), backend=PR.BACKEND)
    return s, dict(s.hl_flags, piece_exit=bool(piece_exit), member=member, rules=rules)


def weight_float_check():
    """the generic path's floats for HERM(3,1) equal the lock's floats (coefficients.py HEM3, ALPHA3, PRED3_N, PRED3_ND) bit for bit"""
    from HighOrderIntegration.integrators.sanaa.coefficients import HEM3, ALPHA3, PRED3_N, PRED3_ND
    mb = member_table('HERM31', 'RL'); rows = []
    def cmp(name, a, b): rows.append(dict(name=name, ok=list(map(float, a)) == list(map(float, b)), generic=list(a), lock=list(b)))
    cmp('E', mb['E'], HEM3['E']); cmp('P', mb['P'], HEM3['P']); cmp('EW1', mb['EW'][1], HEM3['EW1']); cmp('EW0', mb['EW'][0], HEM3['EW0'])
    cmp('EWm1', mb['EW'][-1], HEM3['EWm1']); cmp('EWm2', mb['EW'][-2], HEM3['EWm2']); cmp('EWd', mb['EWd'][1], HEM3['EWd'])
    cmp('chi=EWom', mb['chi'], HEM3['EWom']); cmp('eta=ALPHA3 (lock order)', [c for _k, _j, c in mb['eta']], ALPHA3)
    cmp('predN=PRED3_N', [c for _k, _j, c in mb['predN']], PRED3_N); cmp('predD=PRED3_ND', [c for _k, _j, c in mb['predD']], PRED3_ND)
    order_ok = [(k, j) for k, j, _c in mb['eta']] == [('N', -2), ('N', -1), ('N', 0), ('D', 0), ('N', 1), ('D', 1)] and \
        [(k, j) for k, j, _c in mb['predN']] == [('N', -2), ('N', -1), ('N', 0), ('D', 0)]
    rows.append(dict(name='term order = the lock order', ok=order_ok))
    return dict(ok=all(r['ok'] for r in rows), rows=rows)


def levels_table():
    return {m: {r: dict(levels=member_table(m, r)['levels'], jdlev=member_table(m, r)['jdlev']) for r in RULES} for m in MEMBERS}


def register():
    """REGISTRY['HERM33_R1'] etc. in THIS process only (registry.py on disk untouched)"""
    from HighOrderIntegration.integrators.registry import REGISTRY
    for m in MEMBERS:
        for r in RULES:
            REGISTRY[f'{m}_{r}'] = (lambda m_, r_: (lambda p, **kw: scheme_class()(p, m_, r_, **kw)))(m, r)
    return REGISTRY
