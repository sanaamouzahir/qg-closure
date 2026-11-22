"""v2_passes.py -- HERMES v2 at RUN TIME on the locked twin: the v2 net (v2_net checkpoint: dil2t_w8 cin 26 + saving head)
in the full-step pass loop of ONE locked scheme instance, installed BESIDE the production code exactly as eq_passes
installs its oracle (an instance attribute replaces sch._passes_v3 BEFORE hermlocked.install wraps it, so the lock's exit
rule B 19 acts on HERMES v2 exactly as on HERM).  rhem3.py / hermlocked.py / eq_passes.py are not edited.

The loop IS eq_passes.make_passes (kind 'corr', imported: one source; this file defines only the v2 parts, V2Corr):
  gate      eq_arms.gate_open(arm, k, q_gate) (v2: full steps, k >= 2, 0.4 < q_gate <= 2.5; arm E from k = 1 on medium)
            + G6: the 7 scalar inputs inside the FIT range widened by the margin (manifest v2_gate; closed -> plain pass,
              counted g6_closed)
            + the saving head: s_hat >= c_n / c_p (rulings v2 R2a; c_n / c_p of the case's price table, given)
  c_k       v2_unroll.correction (= the trainer's forward: features, net, zero-mean projection), D_k = d_k + c_k
  charges   per call: ledger 'nn[v2net]' (priced as one net call at the case's measured price, as eq_passes' oracle),
            the projection's norm + axpy, the update's axpy (+ the q_gate secant's 2 axpy after a net pass, as eq_passes)
Pieces: no net (G5 full).  Recording: the scheme's pass_hook gets eq_passes' event (u, d, D, c, net_on, q_gate) so v2_rec
captures in-loop passes unchanged."""
import math
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import v2_unroll as U  # noqa: E402  (sys.path: this tree first; eqerr_20261122 on the path)


def g6_open(z7, g6):
    """z7: the 7 standardised scalars; g6 = manifest v2_gate.G6 {lo, hi, margin}"""
    if g6 is None:
        return True, []
    m = float(g6["margin"])
    bad = [i for i, (v, lo, hi) in enumerate(zip(z7, g6["lo"], g6["hi"]))
           if not (float(lo) - m * (float(hi) - float(lo)) <= float(v) <= float(hi) + m * (float(hi) - float(lo)))]
    return not bad, bad


class V2Corr(object):
    """the v2 parts ONLY, plugged into eq_passes' pass loop (kind 'corr'; the loop, gate secant, pre-tests, q_d rate test,
    stop / reject / ledger bookkeeping are eq_passes' own -- single source)"""
    name = "v2net"

    def __init__(self, sch, net, arm="A", cn_over_cp=None, head_gate=True):
        fl = sch.fields
        self.net, self.arm, self.cn, self.head_gate = net, arm, cn_over_cp, head_gate
        self.g6 = (net.meta.get("v2_gate") or {}).get("G6")
        self.kappa, self.gamma, self.dx = fl.kappa, float(fl.g), tuple(float(x) for x in fl.dx)
        self.cnt = sch.v2_cnt = dict(net_calls=0, g6_closed=0, head_declined=0)

    def gate_open(self, it, qg):
        from eq_arms import gate_open
        return gate_open(self.arm, it, qg, "full")

    def correct(self, sch, it, u, d, nd, nv, qg, un, h, floor_nu):
        from integrators.scheme import rhem3 as R3
        q_in = R3.g7_q_in(it, 1.0, qg, nv["prev_net"])
        dt = float(getattr(sch, "_v2_dt", None) or h)
        c, z7 = U.correction(self.net.params, self.net.spec, self.net.meta, d, nv["d_prev"], u, un, self.kappa(u),
                             self.gamma, float(h), self.dx, q_in, it, dt)
        ok6, bad6 = g6_open([float(x) for x in z7], self.g6)
        sh = None if self.net.head is None else float(U.head_apply(self.net.head, U.head_inputs(z7, nd, floor_nu)))
        if not ok6:
            self.cnt["g6_closed"] += 1
            return None, dict(g6_closed=bad6, head=sh)
        if self.head_gate and (sh is None or self.cn is None or sh < float(self.cn)):
            self.cnt["head_declined"] += 1
            return None, dict(head=sh, head_declined=True)
        self.cnt["net_calls"] += 1
        return c, dict(head=sh, q_in=float(q_in))

    def charge(self, sch, n):
        sch.led.charge("nn[v2net]", 1)                   # priced as one net call (the case's measured price)
        sch._V("norm", n)                                # the zero-mean projection (nzm's charge)
        sch._V("axpy", n, 2)                             # projection axpy + D = d + c


def install_v2(sch, net, arm="A", cn_over_cp=None, head_gate=True):
    """HERMES v2 on ONE scheme instance (before hermlocked.install); a scheme with a production pass net is refused"""
    import eq_passes as EP
    step0 = sch.step

    def step(S, dt, tight=False):
        sch._v2_dt = float(dt)
        return step0(S, dt, tight=tight)
    sch.step = step
    EP.install_corr(sch, V2Corr(sch, net, arm, cn_over_cp, head_gate))
    sch.v2_variant = dict(arm=arm, cn_over_cp=cn_over_cp, head_gate=head_gate, net=net.meta.get("name"),
                          net_weights_sha256=net.meta.get("weights_sha256"))
    return sch


def wrap_lock_patch(spec, built):
    """this process only (eq_job.wrap_lock_patch's pattern): hermlocked.patch_nof_core installs v2 first, then the lock"""
    from integrators.scheme import hermlocked as HL
    hl0 = HL.patch_nof_core

    def patch_nof_core(K, flags=None, allow_net=False):
        b0 = K.build_scheme_class

        def build(orig, cls, R3m, *aa, **kw):
            s = install_v2(b0(orig, cls, R3m, *aa, **kw), spec["net"], spec.get("arm", "A"), spec.get("cn_over_cp"),
                        spec.get("head_gate", True))
            built.append(s)
            return s
        K.build_scheme_class = build
        return hl0(K, flags, allow_net)
    HL.patch_nof_core = patch_nof_core
    return hl0
