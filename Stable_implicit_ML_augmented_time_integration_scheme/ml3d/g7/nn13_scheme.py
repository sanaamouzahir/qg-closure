"""ml3d/g7/nn13_scheme.py -- the schemes of the NN1 / NN3 data lanes of the 3-D g7 port (spec
experiments/S5_3d/spec/NN1_NN3_3d_g7port_spec.md v1; design experiments/S5_3d/g7port/NN1_NN3_DESIGN.md).

integrators/scheme/rhem3.py is NOT edited (Job 2 sha-gates it).  What the lanes need on top of it:
  * the learned estimate (est 'ml') under rules 'g7': rhem3.RHEM3.__init__ asserts est 'exact' under g7 (the 1-D package's
    first g7 lanes had no N3).  RHEM3NN is built with est 'exact' (every assertion of the base class runs) and switched to
    est 'ml' after __init__: the est 'ml' code path of _step_body (the existing 3-D learned-estimate path) is then used as
    it is, e = e_bound 10^min(0, y_hat), with est_check (the exact estimate every est_check steps, record only);
  * the NaN guard of the NN3 output (L016): GuardedNet replaces a non-finite y_hat by 0 (e = e_bound, the 1-D ruled
    fallback) and counts it; the NN1 output is only COUNTED when non-finite (the base class's admissible() guard -- isfinite
    inside -- already falls back to u_R, rhem3.py:1237-1241), so its behaviour is the base class's.
Lanes: 'base' (no nets: rhem3.RHEM3 itself, the Job 1 scheme), 'n3loop' (est 'ml' with NN3_out), 'n1loop' (pred 'nn1' with
NN1_out), 'joint' (pass net = the final NN2, pred 'nn1' with NN1_in, est 'ml' with NN3_in)."""
import math

import numpy as np

LANES = ('base', 'n3loop', 'n1loop', 'joint')
LANE_NETS = {'base': (), 'n3loop': ('n3',), 'n1loop': ('n1',), 'joint': ('n2', 'n1', 'n3')}
EST_CHECK = 1                   # the exact estimate on every step of an est 'ml' lane (record only: the NN3 target)


class GuardedNet:
    """a net wrapper with the scheme contract (.meta, .infer, .name): the output is checked with isfinite (L016).
    kind 'n3': a non-finite y_hat -> 0.0 (e = e_bound 10^0 = e_bound, the 1-D ruled fallback), counted.
    kind 'n1': counted only (the scheme's admissible() guard falls back to u_R).
    capture: a list that receives every call's inputs and output (tests only; None in the jobs)."""

    def __init__(self, net, kind, capture=None):
        if kind not in ('n1', 'n3'):
            raise ValueError(kind)
        self.net, self.kind, self.capture = net, kind, capture
        self.meta = net.meta
        self.name = getattr(net, 'name', None)
        self.n_calls = 0
        self.n_nonfinite = 0

    def __getattr__(self, k):                            # anything else of the contract (macs, macs_per_point, ...)
        return getattr(self.__dict__['net'], k)

    def infer(self, x, c=None):
        self.n_calls += 1
        y = self.net.infer(x) if c is None else self.net.infer(x, c)
        if self.kind == 'n3':
            yf = float(np.asarray(y).reshape(-1)[0])
            ok = math.isfinite(yf)
            out = np.float64(yf) if ok else np.float64(0.0)
        else:                                            # on the device: no host copy of the field (review)
            from ml3d.features3d import xp_of
            ok = bool(xp_of(y).all(xp_of(y).isfinite(y)))
            out = y
        if not ok:
            self.n_nonfinite += 1
        if self.capture is not None:
            self.capture.append(dict(x=np.array(np.asarray(x), dtype=np.float64),
                                     c=None if c is None else np.array(np.asarray(c), dtype=np.float64),
                                     y=np.array(np.asarray(y), dtype=np.float64), finite=ok))
        return out


def _rhem3():
    from integrators.scheme import rhem3 as R3
    return R3


def scheme_class():
    R3 = _rhem3()

    class RHEM3NN(R3.RHEM3):
        """rhem3.RHEM3 with est 'ml' allowed under rules 'g7' (switched after the base __init__; see the module doc)"""

        def __init__(self, prob, est_net=None, **opts):
            want_ml = opts.get('est') == 'ml'
            if want_ml:
                if est_net is None:
                    raise ValueError("est='ml' needs est_net")
                opts = dict(opts, est='exact')
            R3.RHEM3.__init__(self, prob, est_net=est_net, **opts)
            if want_ml:
                assert self.o['rules'] == 'g7', self.o['rules']
                self.o['est'] = 'ml'
            self.cnt.d.setdefault('n_n3_nonfinite', 0)
            self.cnt.d.setdefault('n_nn1_nonfinite', 0)

        def nonfinite_counts(self):
            out = {}
            for k, net in (('n_n3_nonfinite', self.est_net), ('n_nn1_nonfinite', self.pred_net)):
                out[k] = int(getattr(net, 'n_nonfinite', 0)) if isinstance(net, GuardedNet) else 0
                self.cnt.d[k] = out[k]                   # one number in the meta (counters == nonfinite)
            return out
    return RHEM3NN


def make_scheme(prob, fields, lane, nets=None, record=None, capture=None):
    """the lane's scheme (rules 'g7' always).  nets: {'n1': Net3D, 'n3': Net3D, 'n2': g7 Net} as the lane needs
    (LANE_NETS); a missing or extra net is refused.  record: the step-record sink (nn13_data.StepSink).  capture: {'n1':
    list, 'n3': list} (tests)."""
    if lane not in LANES:
        raise ValueError('lane %r: one of %s' % (lane, LANES))
    nets = dict(nets or {})
    need = set(LANE_NETS[lane])
    if set(k for k, v in nets.items() if v is not None) != need:
        raise ValueError('lane %s needs the nets %s, got %s' % (lane, sorted(need), sorted(nets)))
    capture = capture or {}
    if lane == 'base':                                   # the Job 1 scheme exactly (data.py:527 at 48ad6384) + the record sink
        return _rhem3().RHEM3(prob, fields=fields, rules='g7', record=record)
    kw = dict(rules='g7')
    if 'n3' in need:
        kw.update(est='ml', est_check=EST_CHECK, est_net=GuardedNet(nets['n3'], 'n3', capture.get('n3')))
    if 'n1' in need:
        kw.update(pred='nn1', pred_net=GuardedNet(nets['n1'], 'n1', capture.get('n1')))
    if 'n2' in need:
        kw.update(pass_net=nets['n2'])
    return scheme_class()(prob, fields=fields, record=record, **kw)
