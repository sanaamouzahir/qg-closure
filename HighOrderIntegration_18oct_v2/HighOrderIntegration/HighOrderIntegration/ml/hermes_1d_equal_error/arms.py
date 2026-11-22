"""ml/hermes_1d_equal_error/arms.py -- HERMES-on-the-lock ARMS for the 1-D lane of the 22 Nov spec (T4). Additive: no pinned file changes.

An arm = HERMES on the lock (hermlocked.make_hermlocked(..., net=True): all six lock flags, the series switches, HERMES_OPTS
pass_stop='corrected_rate') with two things that may differ from job 1907271's HERMES:
  net   the v3 N_2 net loaded in place of n2_v3_loop1 (same architecture and channels: the run-time path is unchanged).  The
        constructor still loads n2_v3_loop1 (HERMES_OPTS), then _ml_pass is replaced by the arm's (net, meta) from rhem3._v3_load.
  gate  the pass gate. 'prod' = job 1907271's (q > 0.2, from pass 0, q at pass 0 = the carried secant).  Other modes replace the
        float hermlocked reads (self._gate) by a GateBand object that the copied pass loop uses through exactly the two operations
        it applies to the float: math.isinf(gate) (-> __float__) and `gq > gate` (-> GateBand.__lt__(gq)).  The pass index is
        read from s._att_last['it'], which the loop sets at the top of every pass BEFORE the gate decision (hermlocked.py:442).
          'k1'  q > 0.2 from pass 1 (pass 0 never calls the net)                      ("NN2 gate from k = 1")
          'E'   0.4 <= q <= 0.8 from pass 1 (medium steps only)                       (spec arm E, 1-D reading: DECISIONS.md)
Every arm is recorded in s.hl_tags['net'] (record only)."""
import math
from HighOrderIntegration.integrators.sanaa import hermlocked as H
from HighOrderIntegration.integrators.sanaa import rhem3 as R3

PROD_NET = H.HERMES_OPTS['pass_net']
PROD_GATE = float(H.HERMES_OPTS['pass_gate'])
GATES = {'prod': None, 'k1': dict(lo=PROD_GATE, hi=math.inf, kmin=1, strict_lo=True), 'E': dict(lo=0.4, hi=0.8, kmin=1, strict_lo=False)}


class GateBand:
    """the gate threshold object: open on pass k iff k >= kmin and q in the band (lo exclusive when strict_lo, as the production
    'q > 0.2'); counts its decisions (record only)"""
    def __init__(self, scheme, lo, hi, kmin, strict_lo):
        self.s = scheme; self.lo = float(lo); self.hi = float(hi); self.kmin = int(kmin); self.strict_lo = bool(strict_lo)
        self.n_open = 0; self.n_closed = 0
    def __float__(self): return self.lo          # math.isinf(gate) -> False (finite band)
    def __lt__(self, gq):                       # `gq > gate` in the pass loop
        it = int((getattr(self.s, '_att_last', None) or {}).get('it', 0))
        q = float(gq)
        ok = it >= self.kmin and math.isfinite(q) and (q > self.lo if self.strict_lo else q >= self.lo) and q <= self.hi
        if ok: self.n_open += 1
        else: self.n_closed += 1
        return ok
    def __repr__(self): return f'GateBand(lo={self.lo}, hi={self.hi}, kmin={self.kmin}, strict_lo={self.strict_lo})'


def make_arm(eq, net=PROD_NET, gate='prod', piece_tol=True, budget=19, backend=None):
    """HERMES on the lock with the arm's net and gate (series switches as given; default = the twin series ptol3e-10_B19)"""
    from HighOrderIntegration.benchmark import protocols as PR
    if gate not in GATES: raise ValueError(f'gate {gate!r} not in {sorted(GATES)}')
    flags = dict(H.FLAGS_LOCKED, piece_tol=bool(piece_tol), budget=int(budget))
    s = H.make_hermlocked(eq, flags=flags, net=True, backend=backend or PR.BACKEND)
    if not getattr(s, '_v3_pass', False): raise RuntimeError('arm: the HERMES scheme did not load a v3 pass net')
    if net != PROD_NET:
        new = R3._v3_load(net)
        old_meta = s._ml_pass[1]
        for k in ('kind', 'arch', 'cin', 'cout', 'features_version', 'channels', 'macs_per_point'):
            if new[1].get(k) != old_meta.get(k): raise ValueError(f'arm net {net}: {k} {new[1].get(k)!r} != production {old_meta.get(k)!r}')
        s._ml_pass = new
    if GATES[gate] is not None: s._gate = GateBand(s, **GATES[gate])
    s.hl_net = net
    s.hl_tags = dict(s.hl_tags, net=dict(H.HERMES_OPTS, pass_net=net, arm_gate=gate, arm_gate_spec=repr(s._gate)))
    return s


def build_scheme_for(cfg):
    """a drop-in for hl_driver.build_scheme(eq, arm, piece_tol, budget, net) that builds the arm cfg = {net, gate}"""
    def build_scheme(eq, arm, piece_tol=False, budget=19, net=False, **opts):
        if opts: raise ValueError(f'arm build_scheme: no options from the driver (got {sorted(opts)})')
        if arm != 'on' or not net: raise ValueError('arm build_scheme: HERMES on the lock only (arm on, net True)')
        s = make_arm(eq, net=cfg['net'], gate=cfg['gate'], piece_tol=piece_tol, budget=budget)
        return s, dict(s.hl_flags)
    return build_scheme
