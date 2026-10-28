"""ml3d/g7/tests/g7_trace.py -- a tiny 4^3 toy trace of the g7 pass loop on a GIVEN code tree (test helper of
test_job2_fixes.py; Job 2 fixes spec v1).  Run in its own python so that the 48ad6384 tree (Job 1's code, exported with
git archive) and the working tree can be traced by the same driver:
  python -I g7_trace.py trace <tree> <out.json> <net 0|1> <inject -1|n> [gate (default 0)] [uncap 0|1]
      the toy march under rules 'g7' (ramp start, a few macro steps); every recorder row (scalars, pass log, array
      hashes), every attempt (start, crate_p before / after, measured flag, whether a NaN was injected), every net call
      (the q it was fed, the row it belongs to), the per-step records, the counters and the final state's hash.
      inject n: the n-th attempt that reaches pass 1 gets a NaN pass map at pass 1 (d_1 = NaN; the defect-1 trigger);
      p0:n: the n-th attempt gets d_0 = NaN; net:n: the n-th net call returns a NaN correction.
      With the net (working tree only): every net call's runtime channels (captured inside features.pass_channels as the
      scheme calls it) against the trainer's channels of the SAME pass built from the recorder row by train.n2_record.
  python -I g7_trace.py job1 <tree> <root> <inject n>
      that tree's data.generate on the toy wiring (one train point, one rung, every step stored) with the injection,
      i.e. Job-1-shaped records (candidates.json.gz, steps.json.gz, r_<j>.npz); the attempt truth in <root>/_truth.json.
Laptop CPU, seconds; no physics claim (a wiring / bit-identity test bed)."""
import hashlib
import json
import os
import sys

import numpy as np

TOY = {'N': 4, 'cend_h': 8, 'M': [1.0], 'n_dt': 2}


def _h(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes()).hexdigest()[:20]


def _clean(v):
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, (bool, int, str)) or v is None:
        return v
    if isinstance(v, float):
        return v
    if hasattr(v, 'shape') and np.size(v) > 1:
        return '<arr %s>' % _h(v)
    try:
        return float(v)
    except Exception:                                    # noqa: BLE001
        return str(v)


class Cap:
    """a capture recorder with the data-recorder protocol of rhem3 (record only)"""

    def __init__(self):
        self.rows, self.att = [], None

    def begin(self, attempt, u0=None):
        self.att = attempt

    def row(self, r):
        self.rows.append(dict(r, _attempt=self.att, _ent=r.get('ent')))

    def end(self, accepted, reason):
        pass

    def sub_begin(self, kind, u0, t0, h, uP):
        pass

    def sub_row(self, r):
        pass

    def sub_end(self, accepted, reason, u):
        pass

    def dump(self):
        out = []
        for r in self.rows:
            d = {}
            for k, v in r.items():
                if k in ('ent', '_ent'):
                    continue
                if k in ('u', 'dup', 'dup_prev', 'kappa'):
                    d[k] = None if v is None else _h(v)
                else:
                    d[k] = _clean(v)
            d['ent'] = _clean(dict(r['_ent'] or {}))
            out.append(d)
        return out


def _inj(spec):
    """'-1' none | 'n' the n-th attempt reaching pass 1: d_1 = NaN | 'p0:n' the n-th attempt: d_0 = NaN | 'net:n' the n-th
    net call returns a NaN correction"""
    spec = str(spec)
    if ':' in spec:
        a, b = spec.split(':')
        return a, int(b)
    return ('p1', int(spec)) if int(spec) >= 0 else (None, -1)


def patch(R3, inject, truth, netcalls=None):
    """wrap RHEM3._passes_g7 (attempt truth + the NaN injection) and _nn2_corr (net-call log / the old q)"""
    orig = R3.RHEM3._passes_g7
    where, inject = _inj(inject)
    box = {'reach1': 0, 'att': 0, 'done': False, 'net': 0}

    def passes(self, u0, st, Sd, setup, G, un, h, tn1, theta, attempt, fb):
        cnt = [0]
        inj = [False]

        n_att = box['att']
        box['att'] += 1

        def G2(u):
            cnt[0] += 1
            g = G(u)
            if cnt[0] == 1 and where == 'p0' and n_att == inject and not box['done']:    # pass 0's residual
                box['done'] = inj[0] = True
                return g * float('nan')
            if cnt[0] == 2:                               # the pass-map residual of pass 1
                n = box['reach1']
                box['reach1'] += 1
                if where == 'p1' and n == inject and not box['done']:
                    box['done'] = True
                    inj[0] = True
                    return g * float('nan')
            return g
        a = dict(t_from=float(tn1) - float(h), tn1=float(tn1), attempt=attempt, p_before=float(st['crate_p']),
                 meas_before=bool(self._crate_measured), q_meas_before=self._q_meas)
        try:
            return orig(self, u0, st, Sd, setup, G2, un, h, tn1, theta, attempt, fb)
        except Exception as e:                           # noqa: BLE001
            a['exc'] = '%s:%s' % (type(e).__name__, getattr(e, 'kind', ''))
            raise
        finally:
            a.update(p_after=float(st['crate_p']), meas_after=bool(self._crate_measured), injected=inj[0],
                     reached1=cnt[0] >= 2, q_meas_after=self._q_meas)
            truth.append(a)
    R3.RHEM3._passes_g7 = passes
    if netcalls is not None:
        orig_nn = R3.RHEM3._nn2_corr

        def nn(self, d, d_prev, u, un, h, q_in):
            ent = self._last_st['attempts'][-1]['passes'][-1]
            netcalls.append(dict(k=int(ent['k']), q_in=float(q_in), d=_h(d), d_prev=None if d_prev is None else _h(d_prev),
                                 u=_h(u), un=_h(un), h=float(h), row=len(self.data_recorder.rows) - 1, nan=False,
                                 _un=np.asarray(un)))
            c = orig_nn(self, d, d_prev, u, un, h, q_in)
            n = box['net']
            box['net'] += 1
            if where == 'net' and n == inject:
                netcalls[-1]['nan'] = True
                return c * float('nan')
            return c
        R3.RHEM3._nn2_corr = nn


def tiny_net(F, Mo):
    net = Mo.build('N2', 'dil2t', 23, 5, d=3, seed=0, name='trace')
    P = [(np.asarray(W), np.asarray(b)) for W, b in net.params]
    W, b = P[-1]
    P[-1] = (0.1 * W, 0.1 * b)                           # a tame correction (wiring only)
    net.set_params(P)
    net.meta['features_version'] = F.FEATURES_VERSION
    # standardised constants as a trained manifest carries them (JSON-round-tripped lists): the deployed path
    net.meta['consts'] = json.loads(json.dumps(([-2.1, -1.3, -1.7, -0.6], [0.7, 0.9, 1.1, 0.4])))
    return net


def trace(tree, out, use_net, inject, gate=0.0, uncap=False):
    sys.path.insert(0, tree)
    import jax
    jax.config.update('jax_enable_x64', True)
    from ml3d.toy3d import ToyProb3D
    from integrators.scheme import rhem3 as R3, march3 as M3
    from ml3d.g7 import features as F, models as Mo
    P = ToyProb3D(N=TOY['N'], kappa0=0.05)
    h = float(P.h_explicit())
    T = TOY['cend_h'] * h
    truth, netcalls = [], ([] if use_net else None)
    patch(R3, inject, truth, netcalls)
    rt = []                                              # runtime channels: (rate argument, channels, s) per builder call
    if use_net:
        orig_pc = F.pass_channels

        def pc(*a, **k):
            ch, sc = orig_pc(*a, **k)
            rt.append((k.get('rate'), np.asarray(ch), np.asarray(sc)))
            return ch, sc
        F.pass_channels = pc
    net = tiny_net(F, Mo) if use_net else None
    opts = dict(rules='g7')
    if use_net:
        opts['pass_gate'] = float(gate)                  # 0: the net on every pass; 0.2: the deployed gate (on and off)
    if uncap:                                            # working tree only: the 48ad6384 net q (pass 0 from m, s_k
        R3.g7_q_in = lambda k, crate_p, qphi_u, prev_net: (float(max(min(1.0, float(qphi_u)), 1e-3)) if k == 0  # uncapped):
                                                           else float(qphi_u))     # isolates the defect-1 fix (test 1b)
    sch = R3.RHEM3(P, fields=P.fields(), pass_net=net, **opts)
    cap = Cap()
    sch.data_recorder = cap
    res = M3.march(sch, P.u0, 0.0, T / 8, T, start='ramp1d')
    steps = [dict(kind=r.get('kind'), t=_clean(r.get('t')), crate_p=_clean(r.get('crate_p')), e_est=_clean(r.get('e_est')),
                  npass=r.get('npass'), stop=r.get('stop'), rates=_clean(r.get('rates')),
                  attempt_rates=_clean(r.get('attempt_rates'))) for r in res['records'] if isinstance(r, dict)]
    rep = dict(tree=tree, status=res['status'], u=_h(res['u']), t=float(res['t']), rows=cap.dump(), attempts=truth,
               netcalls=netcalls, steps=steps, counters={k: int(v) for k, v in sch.cnt.d.items()},
               crate_measured=bool(sch._crate_measured), q_meas=sch._q_meas,
               has_g7_q=hasattr(R3, 'g7_q_in'))
    if use_net:                                          # ruling 3: what the net saw, runtime vs record vs trainer
        F.pass_channels = orig_pc
        new = hasattr(R3, 'g7_q_in')
        if new:
            from ml3d.g7 import train as T
        assert len(rt) == len(netcalls), (len(rt), len(netcalls))
        chk = []
        for c, (rate_arg, ch, sc) in zip(netcalls, rt):
            r = cap.rows[c['row']]
            e = dict(k=c['k'], q_in=c['q_in'], q_in_row=float(r['q_in']), rate_arg=float(rate_arg), rate=float(r['rate']),
                     same_d=_h(r['dup']) == c['d'], same_u=_h(r['u']) == c['u'], nan=c['nan'])
            if new and not c['nan']:                     # the trainer's channels of this record (consts None both sides)
                rec = dict(k=int(r['k']), u=np.asarray(r['u']), dup=np.asarray(r['dup']), un=c['_un'],
                           dup_prev=None if r['dup_prev'] is None else np.asarray(r['dup_prev']),
                           kappa=np.asarray(r['kappa']), gamma=float(sch.fields.g), h=float(c['h']),
                           dx=tuple(sch.fields.dx), q_in=r['q_in'], rate=r['rate'], placeholder=0, has_target=1,
                           kind='three', ustar=np.asarray(r['u']))
                o = T.n2_record(rec, net.meta['consts'], None, 'picard')
                x32 = o[1]
                rt32 = np.asarray(ch, dtype=np.float32)
                # the trainer's float64 channels and scale: the SAME call n2_record makes (features.pass_channels on the
                # record's arrays and record_q), numpy -- against the run-time ones (jax), every channel, bit for bit
                ch64, s64 = F.pass_channels(rec['dup'], rec['dup_prev'], rec['u'], rec['un'], rec['kappa'], rec['gamma'],
                                            rec['h'], rec['dx'], net.meta['consts'], rate=T.record_q(rec), xp=np)
                prev = cap.rows[c['row'] - 1] if c['k'] > 0 else None
                e.update(trainer_q=T.record_q(rec), q_channel_equal=bool(np.array_equal(x32[22], rt32[22])),
                         channels32_equal=bool(np.array_equal(x32, rt32)),
                         channels64_equal=bool(np.array_equal(np.asarray(ch64), np.asarray(ch))),
                         scale_equal=bool(np.array_equal(np.asarray(s64), np.asarray(sc))),
                         channels_max_abs_diff=float(np.max(np.abs(np.asarray(ch64) - np.asarray(ch)))),
                         prev_net=None if prev is None else int(prev['net_on']), q_phi_uncapped=float(r['_ent']['q_phi_uncapped']))
            chk.append(e)
        rep['net_vs_row'] = chk
        for c in netcalls:
            c.pop('_un', None)
    with open(out, 'w') as fh:
        json.dump(rep, fh)


def job1(tree, root, inject):
    os.environ['G7_WIRING'] = json.dumps({'splits': {'train': {'toyA': ['r0']}, 'val': {'toyB': ['r0']}},
                                          'toy': dict(TOY, n_dt=1)})     # every step stored: every pass-0 row visible
    sys.path.insert(0, tree)
    import jax
    jax.config.update('jax_enable_x64', True)
    from integrators.scheme import rhem3 as R3
    from ml3d.g7 import data as D
    truth = []
    patch(R3, inject, truth)
    D.generate(root, 'train', 'toyA', 'picard')
    with open(os.path.join(root, '_truth.json'), 'w') as fh:
        json.dump(truth, fh)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'trace':
        trace(a[1], a[2], a[3] == '1', a[4], float(a[5]) if len(a) > 5 else 0.0, len(a) > 6 and a[6] == '1')
    elif a[0] == 'job1':
        job1(a[1], a[2], a[3])
    else:
        raise SystemExit(__doc__)
