"""integrators.scheme.rhem5 -- rhem4.RHEM4 + the in-loop round-1 per-member gate (Sanaa 12 Nov, SPEC inloop1 section 3).
rhem3.py and rhem4.py are NOT touched; this module subclasses RHEM4 and overrides ONLY _v3_net and _v3_hook_pass.

Option (popped here, never seen by RHEM4 / RHEM3's option check):
    il_gate        'off' (DEFAULT) | 'on'.  'off': the class IS rhem4.RHEM4 (both overrides delegate; bit-identical,
                   tested).  'on': the net is called on a pass only when the recorded q_phi (rhem3's gate secant q_gate,
                   = |d_k + c_(k-1)| / |D_(k-1)| after a net pass, |d_k| / |d_(k-1)| after a plain pass) lies in the
                   member's range:
                       full step          pass_gate < q_phi <= il_gate_full_max   (0.2, 2.5]
                       piece (any size)   pass_gate < q_phi <= il_gate_piece_max  (0.2, 1.1]
                   The lower limit is rhem3's own (min(1, q_gate) > pass_gate, pass_gate 0.2 under g10p), the pass >= 2
                   rule is rhem3's own (v21_cross_l: no clean secant before pass 2), the plain-Phi pre-tests come first
                   (rhem3 order).  The upper limit is RHEM4's G1 test (qg > limit -> no net call), with the limit set
                   per call from the member (full / piece) and restored afterwards.  Outside the range: plain pass.
    il_gate_full_max   2.5 (DEFAULT)
    il_gate_piece_max  1.1 (DEFAULT)
Needs g1_gate_max None (the two upper limits are one mechanism).
    il_inputs_fn  None (DEFAULT) | callable(k, member, dt, h, shape, xp, dtype) -> (3, *shape) array: the in-loop round-1
                   new inputs (pass k, member flag, log2(dt/h)) appended to the net's 23 channels on every net call
                   (Sanaa 12 Nov: inputs ON).  None: _nn2_corr is rhem3's own (bit-identical).  The callable (the
                   driver's, il_net.extra_fields of the net's manifest spec) is given the pass k and member of the
                   call (from _v3_net), the macro step dt (from step) and the solve's h; only g7 nets with a
                   manifest target_norm (rhem3's v2.1 branch) are supported; anything else is refused.
Record only (switch on): the pass_hook 'pass' event carries il_member ('full' | 'piece'), il_gate_max (the limit used)
and g1_gate_hi (True when the upper limit closed the gate: nof_core's g1_net_skipped column).  Counters self.ilcnt.
Factory: build(prob, **kw) -> RHEM5."""
import math

from integrators.scheme import rhem3 as R3
from integrators.scheme import rhem4 as R4

_BASE = R4.RHEM4            # bound at import: a driver may rebind R4.RHEM4 to RHEM5 (nof's "rhem4" arm class)
IL_OPTIONS = {"il_gate": "off", "il_gate_full_max": 2.5, "il_gate_piece_max": 1.1, "il_inputs_fn": None}


class RHEM5(_BASE):
    """rhem4.RHEM4 + the per-member q_phi gate (il_gate).  See the module docstring."""

    def __init__(self, prob, **opts):
        il = {k: opts.pop(k) for k in list(opts) if k in IL_OPTIONS}
        self.il = dict(IL_OPTIONS, **il)
        assert self.il["il_gate"] in ("off", "on"), self.il["il_gate"]
        assert self.il["il_inputs_fn"] is None or callable(self.il["il_inputs_fn"]), self.il["il_inputs_fn"]
        self._il_ctx = None                              # (k, member) of the current _v3_net call (il_inputs_fn)
        self._il_dt = None                               # the macro step dt (il_inputs_fn)
        self.il["il_gate_full_max"] = float(self.il["il_gate_full_max"])
        self.il["il_gate_piece_max"] = float(self.il["il_gate_piece_max"])
        for k in ("il_gate_full_max", "il_gate_piece_max"):
            assert math.isfinite(self.il[k]) and self.il[k] > 0.0, (k, self.il[k])
        self.ilcnt = {"n_calls_full": 0, "n_calls_piece": 0, "n_hi_full": 0, "n_hi_piece": 0}
        self._il_last = None
        _BASE.__init__(self, prob, **opts)
        if self.il["il_gate"] == "on":
            assert self.d2["g1_gate_max"] is None, ("il_gate needs g1_gate_max None", self.d2["g1_gate_max"])
        self.il_knobs = dict(self.il, pass_gate=float(self.o["pass_gate"]),
                             il_inputs_fn=(None if self.il["il_inputs_fn"] is None else
                                           getattr(self.il["il_inputs_fn"], "__name__", "callable")))
        self.ilcnt["n_inputs_calls"] = 0

    def step(self, S, dt, tight=False):
        self._il_dt = float(dt)
        return _BASE.step(self, S, dt, tight=tight)

    def _nn2_corr(self, d, d_prev, u, un, h, q_in):
        """il_inputs_fn None: rhem3's own.  Else: rhem3's v2.1 g7 branch (rhem3.py _nn2_corr, the target_norm case)
        with the 3 new input channels appended to its 23; the same scale / MAC / ledger lines"""
        fn = self.il["il_inputs_fn"]
        if fn is None:
            return _BASE._nn2_corr(self, d, d_prev, u, un, h, q_in)
        net, xp = self.pass_net, self.p.xp
        if not (R3._is_g7_net(net) and net.meta.get("target_norm") is not None):
            raise ValueError("il_inputs_fn: only a g7 v2.1 net (manifest target_norm) is supported")
        k, member = self._il_ctx
        kap = self.kappa(u)
        g7f = R3._g7features()
        x, sc = self._feat(lambda: g7f.pass_channels(d, d_prev, u, un, kap, self.fields.g, h, self.fields.dx,
                                                     consts=net.meta.get("consts"), rate=q_in, xp=xp,
                                                     target_norm=net.meta["target_norm"]),
                           key="feat[pass_channels_g7]")
        e = fn(int(k), member, float(self._il_dt), float(h), tuple(x.shape[1:]), xp, x.dtype)
        x = xp.concatenate([x, e], axis=0)
        y = self._nn(net, x)
        self.cnt.d["n_MAC"] += int(net.meta["macs_per_point"]) * R3._cells(x)
        self._V("scale", R3._size(d))
        self.ilcnt["n_inputs_calls"] += 1
        return R3._bcast(xp, sc, y) * y

    def _v3_net(self, it, d, nd, u, un, h, nv, fresh, piece, slog=None, pre_thr=None, pre_floor=None):
        self._il_ctx = (int(it), "piece" if piece else "full")
        if self.il["il_gate"] != "on":
            return _BASE._v3_net(self, it, d, nd, u, un, h, nv, fresh, piece, slog=slog, pre_thr=pre_thr,
                                    pre_floor=pre_floor)
        lim = self.il["il_gate_piece_max"] if piece else self.il["il_gate_full_max"]
        keep, n0 = self.d2["g1_gate_max"], self.d2cnt["n_g1_skip"]
        self.d2["g1_gate_max"] = lim
        try:
            out = _BASE._v3_net(self, it, d, nd, u, un, h, nv, fresh, piece, slog=slog, pre_thr=pre_thr,
                                   pre_floor=pre_floor)
        finally:
            self.d2["g1_gate_max"] = keep
        mem = "piece" if piece else "full"
        hi = self.d2cnt["n_g1_skip"] > n0
        self.ilcnt["n_hi_" + mem] += int(hi)
        self.ilcnt["n_calls_" + mem] += int(bool(out[2].get("net_on")))
        out[2].update(il_member=mem, il_gate_max=lim)
        self._il_last = dict(member=mem, lim=lim, hi=bool(hi))
        return out

    def _v3_hook_pass(self, kind, it, uk, d, D, nds, nu, qs, act, test, ninfo, nv, nd_d, nD, qD):
        ev = _BASE._v3_hook_pass(self, kind, it, uk, d, D, nds, nu, qs, act, test, ninfo, nv, nd_d, nD, qD)
        if self.il["il_gate"] == "on" and ninfo is not None:     # record only
            ev["il_member"] = ninfo.get("il_member")
            ev["il_gate_max"] = ninfo.get("il_gate_max")
            ev["g1_gate_hi"] = bool(ninfo.get("g1_gate_hi", False))
        return ev


def build(prob, **kw):
    return RHEM5(prob, **kw)
