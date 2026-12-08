"""b1_rec.py -- RECORD ONLY: the census and the capture of one hermLOCKED 1-D run (big-training stage 1, d = 1).

THE SCHEME: hl_driver.build_scheme(eq, 'on') unchanged = hermLOCKED 1-D with every lock flag on (FLAGS_LOCKED: threshold 3e-10,
no_retry, no_slow, exit_rule, eref, start_tol 3e-10, no_quintic, no_slow_net), tested switches at their defaults (piece_tol off =
pieces at 1e-7, budget B = 19): the series ptol1e-7_B19 of the campaign (exit rule ON, no net), Banded back-end, ramp start
(benchmark/protocols.START), constant dt = T / N.  Nothing here edits the scheme; the run is the campaign's own.

Hooks (all existing, record only):
  hl_records.HLRecorder (unchanged; the campaign's recorder): the attempt life cycle, per-pass |d_k|, q_k, stop / reject reason,
      exit values, pieces; read here for the census (its rows are what the campaign's passes.csv held);
  opts['nn2_recorder'] (hermlocked.py: begin_step / on_pass): u_k, d_k of every full-step pass production records;
  opts['ramp_recorder'] (rhem2 one-step solve: ramp_begin / ramp_pass / ramp_end): a tee that forwards to the HLRecorder and,
      for the fallback pieces of the wanted steps, keeps u_k, d_k and the state L was last formed at;
  an instance wrapper of s._step_body (as HLRecorder installs one) that closes the step's capture after it returns.
Every recorder entry is guarded: an error inside the recorder breaks the recorder (kept, reported), never the run.
A pass the scheme rejects before nn2_recorder.on_pass sees it (rate test q > 1 at the top of the pass) keeps its iterate u_k
from s._att_last (the scheme's own record-only attribute); its d_k is rebuilt later on the step map (b1_label), and its norm is
checked against the scheme's |d_k| (s._att_last['nd'])."""
import json
import math
import os
import time

import numpy as np

NAN = float('nan')
REASON_3D = {'rate': 'rate_gt1', 'pass_cap': 'pass_cap', 'exit_rule': 'pass_budget', 'non_finite': 'non_finite',
             'inadmissible_state': 'inadmissible_state', 'solver_failure': 'solver_failure', 'other': 'other'}
STOP_3D = {'theta': 'theta', 'threshold': 'floor'}


class StopCapture(BaseException):
    """raised by the capture's step wrapper after the last wanted step (a BaseException: no scheme handler catches it)"""


def _nrm(v):
    return float(np.linalg.norm(v))


def _guard(fn):
    def w(self, *a, **k):
        if self.broken:
            return None
        try:
            return fn(self, *a, **k)
        except Exception as e:                       # noqa: BLE001  a recorder error never reaches the scheme
            import traceback
            self.broken = '%s: %s: %s' % (fn.__name__, type(e).__name__, str(e)[:300])
            self.broken_tb = traceback.format_exc()[-2000:]
            return None
    w.__name__ = fn.__name__
    return w


class _Tee:
    """the ramp_recorder protocol forwarded to the HLRecorder first, then to the capture"""
    def __init__(self, a, b):
        self.a, self.b = a, b

    def ramp_begin(self, u0, t0, h):
        if self.a is not None:
            self.a.ramp_begin(u0, t0, h)
        self.b.ramp_begin(u0, t0, h)

    def ramp_pass(self, it, u, du, refreshed):
        if self.a is not None:
            self.a.ramp_pass(it, u, du, refreshed)
        self.b.ramp_pass(it, u, du, refreshed)

    def ramp_end(self, u):
        if self.a is not None:
            self.a.ramp_end(u)
        self.b.ramp_end(u)


class Capture:
    """arrays of the wanted steps' FIRST full-step attempt (every pass) and of their fallback pieces (every pass)."""
    def __init__(self, s, hl, want=(), pieces_for=(), stop_after=None, all_steps=False):
        self.s, self.hl = s, hl
        self.want, self.pieces_for, self.all = set(int(n) for n in want), set(int(n) for n in pieces_for), bool(all_steps)
        self.stop_after = stop_after
        self.caps = {}                 # n -> step capture
        self.cur = None                # the open step capture
        self.piece = None              # the open piece capture
        self.broken = None
        self.broken_tb = ''
        self.n_second_attempts = 0

    # ---- attach / detach
    def attach(self):
        s = self.s
        if 'nn2_recorder' in s.opts:
            raise RuntimeError('b1_rec: nn2_recorder already set')
        s.opts['nn2_recorder'] = self
        self._tee = _Tee(s.opts.get('ramp_recorder'), self)
        s.opts['ramp_recorder'] = self._tee
        sb = s._step_body
        cap = self

        def step_body(t, h):
            try:
                u = sb(t, h)
            except BaseException:
                cap._after_step(None)
                raise
            cap._after_step(u)
            if cap.stop_after is not None and cap.hl.steps and cap.hl.steps[-1]['step_index'] - 1 >= cap.stop_after:
                raise StopCapture()
            return u
        s._step_body = step_body
        return self

    def detach(self):
        s = self.s
        if s.opts.get('nn2_recorder') is self:
            del s.opts['nn2_recorder']
        if s.opts.get('ramp_recorder') is self._tee:
            del s.opts['ramp_recorder']            # HLRecorder.finish leaves an option it does not own; the run's opts end clean
        return self

    def _n_open(self):
        st = self.hl._step
        return None if st is None else int(st['step_index']) - 1

    def _wanted(self, n):
        return n is not None and (self.all or n in self.want)

    # ---- nn2_recorder protocol (hermlocked.py)
    @_guard
    def begin_step(self, un, um, uq, t, h, tm=None, tq=None, fn=None, fm=None, fq=None, Jfn=None, weights=None):
        n = self._n_open()
        if self.cur is not None and self.cur.get('n') == n:
            self.cur['closed'] = True                # a second full-step attempt of the step: only the first is captured
            self.n_second_attempts += 1
            return
        if not self._wanted(n):
            self.cur = dict(n=n, skip=True)
            return
        s = self.s
        uP = getattr(s, '_att_uP', None)
        self.cur = dict(n=n, skip=False, closed=False, t=float(t), h=float(h), tm=(NAN if tm is None else float(tm)),
                        tq=(NAN if tq is None else float(tq)), un=np.array(un, float), um=np.array(um, float), uq=np.array(uq, float),
                        fn=np.array(fn, float), fm=np.array(fm, float), fq=np.array(fq, float), Jfn=np.array(Jfn, float),
                        W={k: [float(x) for x in np.atleast_1d(v)] for k, v in (weights or {}).items()},
                        uP=np.array(uP, float), nu=1.0 + _nrm(uP),
                        e_ref=(NAN if getattr(s, '_e_prev_step', None) is None else float(s._e_prev_step)),
                        passes=[], pieces=[])

    @_guard
    def on_pass(self, u, d, D_prev=None, d_prev=None, net_called=False, c=None, dropped=False):
        cur = self.cur
        if cur is None or cur.get('skip') or cur.get('closed'):
            return
        k = len(cur['passes'])
        cur['passes'].append(dict(k=k, u=np.array(u, float), d=np.array(d, float), nd=_nrm(d)))

    # rhem3.RHEM3.step calls these after the step (accepted by the corrections / fell back or raised): the step is closed by the
    # _step_body wrapper instead (it sees the HLRecorder's closed step), so both are no-ops here
    @_guard
    def end_step(self, u_accepted, e_sharp=None):
        return None

    @_guard
    def abort_step(self):
        return None

    # ---- ramp_recorder protocol (fallback pieces of wanted steps only)
    @_guard
    def ramp_begin(self, u0, t0, h):
        self.piece = None
        s = self.s
        if not getattr(s, '_in_fb', False):
            return
        n = self._n_open()
        if n is None or not (self.all or n in self.pieces_for) or self.cur is None or self.cur.get('n') != n or self.cur.get('skip'):
            return
        p = self.hl._pstack[-1] if self.hl._pstack else None
        self.piece = dict(pid=(p['id'] if p else ''), depth=(int(p['depth']) if p else -1), parent=(p['parent'] if p else ''),
                          u0=np.array(u0, float), t0=float(t0), h=float(h), passes=[], uL=[np.array(u0, float)], refreshed=0, ok=False,
                          u_end=None)
        self.cur['pieces'].append(self.piece)

    @_guard
    def ramp_pass(self, it, u, du, refreshed):
        p = self.piece
        if p is None:
            return
        if it > 0 and int(refreshed) != p['refreshed']:
            p['refreshed'] = int(refreshed)
            p['uL'].append(np.array(u, float))         # rhem2 _one_step_solve: L re-formed at the iterate before this pass's G
        p['passes'].append(dict(k=int(it), u=np.array(u, float), d=np.array(du, float), nd=_nrm(du), iL=len(p['uL']) - 1))

    @_guard
    def ramp_end(self, u):
        if self.piece is not None:
            self.piece['ok'] = True
            self.piece['u_end'] = np.array(u, float)
            self.piece = None

    # ---- the step closes
    @_guard
    def _after_step(self, u):
        self.piece = None
        cur, self.cur = self.cur, None
        if cur is None or cur.get('skip'):
            return
        hl, s = self.hl, self.s
        st = hl.steps[-1] if hl.steps else None
        if st is None or int(st['step_index']) - 1 != cur['n']:
            return
        atts = [a for a in hl.attempts if int(a['step']) == int(st['step_index'])]
        a0 = atts[0] if atts else None
        al = getattr(s, '_att_last', None) or {}
        cur['att'] = (dict(outcome=a0['outcome'], reason=a0['reason'], k_reject=a0['k_reject'], k_stop=a0['k_stop'],
                           passes=int(a0['passes'])) if a0 else None)
        cur['att_last'] = dict(it=int(al.get('it', -1)), u=(np.array(al['u'], float) if al.get('u') is not None else None),
                               nd=float(al.get('nd', NAN)), rho=float(al.get('rho', NAN)))
        cur['step_outcome'] = st['outcome']
        cur['u_out'] = None if u is None else np.array(u, float)
        pcs = {p['piece_id']: p for p in hl.pieces if int(p.get('step', -1)) == int(st['step_index'])}
        for p in cur['pieces']:
            r = pcs.get(p['pid'])
            p['outcome'] = r['outcome'] if r else ('accepted' if p['ok'] else 'failed')
            p['reason'] = r['reason'] if r else ''
        self.caps[cur['n']] = cur

    def finish(self):
        self.detach()
        return self


# ------------------------------------------------------------------------------------------------ one run
def build_scheme(eq):
    """the campaign's plain-HERM scheme (hl_driver.build_scheme arm 'on', piece_tol False, budget 19, net False)"""
    from b1_cases import hl_modules
    D, _HC = hl_modules()
    s, flags = D.build_scheme(eq, 'on', piece_tol=False, budget=19, net=False)
    return s, flags


def run(cfg, N, want=(), pieces_for=(), stop_after=None, capture=False, all_steps=False):
    """one hermLOCKED run of configuration cfg at rung N -> dict(s, hl, cap, u, fail, wall).  capture=False: the census run
    (HLRecorder only); capture=True: + Capture of the wanted steps (stop after stop_after)."""
    import b1_cases as C
    from b1_cases import hl_modules
    hl_modules()
    import hl_records as R
    from HighOrderIntegration.benchmark import protocols as PR
    eq = C.make_eq(cfg['family'], cfg['kw'])
    s, flags = build_scheme(eq)
    hl = R.HLRecorder('%s_N%d' % (cfg['case'], int(N))).attach(s)
    cap = Capture(s, hl, want, pieces_for, stop_after, all_steps).attach() if capture else None
    T = float(eq.T)
    t0 = time.time()
    fail, u, stopped = '', None, False
    with np.errstate(all='ignore'):
        try:
            u = s.advance(eq.u0(), T / int(N), T, start=PR.START)
            if u is None:
                fail = 'advance returned None'
        except StopCapture:
            stopped = True
        except Exception as e:                       # noqa: BLE001
            fail = '%s: %s' % (type(e).__name__, str(e)[:200])
    hl.finish()
    if cap is not None:
        cap.finish()
    return dict(s=s, hl=hl, cap=cap, u=u, fail=fail, stopped=stopped, wall=time.time() - t0, flags=flags, T=T, eq=eq)


# ------------------------------------------------------------------------------------------------ census (3-D solver format)
SOLVES_COLS = ('kind', 'step', 'attempt', 'npass', 'reason', 'q_phi_list', 'D_list', 'floor', 'nu', 'outcome', 'k_stop', 'k_reject',
               'step_outcome')


def census_rows(cfg, N, r):
    """the run's first-full-attempt rows in the 3-D solver format bn_census.read_solver_dir reads (solves.csv, row.json,
    steps.csv): reason in the 3-D vocabulary (theta | floor | rate_gt1 | pass_cap | pass_budget | non_finite | ...),
    q_phi_list = plain rate per pass (k = 0: None), D_list = |d_k| per pass (= |D_k| without a net), floor = 3e-10, nu = 1 + |u_P|"""
    hl, s = r['hl'], r['s']
    tau = float(s.hl_tags['tau'])
    by_step = {}
    for p in hl.passes:
        if p['kind'] == 'full':
            by_step.setdefault(int(p['step']), []).append(p)
    solves, steps = [], []
    seen = set()
    for a in hl.attempts:
        sid = int(a['step'])
        if sid in seen:
            continue                                  # the FIRST full-step attempt only (bn_classes.classify_solves_csv)
        seen.add(sid)
        st = next((x for x in hl.steps if int(x['step_index']) == sid), None)
        ps = sorted(by_step.get(sid, []), key=lambda x: int(x['k']))
        npass = int(a['passes'])
        ps = [p for p in ps if int(p['k']) < npass]      # passes of THIS attempt (one attempt per step under no_retry)
        q = [None] + [float(p['q']) for p in ps[1:]]
        D = [float(p['norm_d']) for p in ps]
        if a['outcome'] == 'accepted':
            reason = STOP_3D.get(a['stop_kind'], 'accept_' + str(a['stop_kind']))
            if st is not None and st['outcome'] != 'full':
                reason = 'inadmissible_state'        # accepted corrections, the accept guard refused the state -> fallback (W)
        else:
            reason = REASON_3D.get(a['reason'], str(a['reason']))
        nu = a['tau_nu'] / tau if a['tau_nu'] == a['tau_nu'] else NAN
        solves.append(dict(kind='full', step=sid - 1, attempt=0, npass=npass, reason=reason,
                           q_phi_list=json.dumps([None if (x is None or not math.isfinite(x)) else x for x in q]),
                           D_list=json.dumps([x if math.isfinite(x) else None for x in D]), floor=tau, nu=nu, outcome=a['outcome'],
                           k_stop=a['k_stop'], k_reject=a['k_reject'], step_outcome=(st['outcome'] if st else '')))
    for st in hl.steps:
        steps.append(dict(step=int(st['step_index']) - 1, t_from=float(st['time']), t=float(st['time']) + float(st['h']),
                          h=float(st['h']), outcome=st['outcome'], pieces=st['pieces']))
    row = dict(case=cfg['case'], N=int(N), Nt=int(N), T=float(r['T']), dt=float(r['T']) / int(N), status=('failed' if r['fail'] else 'ok'),
               fail=r['fail'], wall_s=r['wall'], n_steps=len(hl.steps), flags=r['flags'])
    return solves, steps, row


def write_census_run(d, cfg, N, r):
    import csv
    os.makedirs(d, exist_ok=True)
    solves, steps, row = census_rows(cfg, N, r)
    with open(os.path.join(d, 'solves.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=SOLVES_COLS)
        w.writeheader()
        w.writerows(solves)
    with open(os.path.join(d, 'steps.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=('step', 't_from', 't', 'h', 'outcome', 'pieces'))
        w.writeheader()
        w.writerows(steps)
    s = r['s']
    row.update(counters={k: v for k, v in s.c.as_dict().items() if not (k == 'wall' or k.startswith('t_') or k.startswith('w_'))},
               ledger=sorted([[c, k, int(n)] for (c, k), n in s.c.led.counts.items()]))
    with open(os.path.join(d, 'row.json'), 'w') as fh:
        json.dump(row, fh, indent=1, default=str)
    return row
