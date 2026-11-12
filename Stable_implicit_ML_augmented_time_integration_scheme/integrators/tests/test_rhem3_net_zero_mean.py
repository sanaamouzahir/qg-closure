"""test_rhem3_net_zero_mean.py -- option net_zero_mean of the 3-D scheme (Sanaa 11 Nov, "lock 2"): the pass net's
correction c_k has each field's cell mean removed BEFORE it is added (D_k = d_k + c_k), at every place the net is applied
(rhem3._net_corr: full steps of stop_v3, pieces, the g7 pass loop, the sub-step fallback); default 'on'.
    python -B integrators/tests/test_rhem3_net_zero_mean.py     (needs git: 6ee867e7's rhem3.py and 42fbc36d's nof_core.py)
Production modules only: integrators.scheme.rhem3 (this tree), 6ee867e7's rhem3.py (git show; sha 929b91d5) and the
diagnostic recorder's C2 wrapper (42fbc36d: experiments/S5_3d/nn2_netonoff/code/nof_core.py, git show), marched by
integrators.scheme.march3 on test_bn's toy (24 points, one field) and on test_nof_diag's 320-point toy carried as a
(5, 4, 4, 4) state (fields on axis 0, as the 3-D state).  The net's evaluation _nn2_corr is stubbed on the instance
(c = -0.2 d + a per-field offset, so the raw correction has a non-zero mean in every field).
(a) OFF = 6ee867e7 bit for bit: net_zero_mean 'off', every case (no net; net full steps; net full steps + pieces; the
    non-v3 g7 pass loop + sub-step fallback net): states, counters, ledger, e_log, v3 counters, pass / piece sequences,
    accepted states, floor knobs, the net-call sequence.  No net: 'on' = 'off' = 6ee867e7 (the option is never read).
(b) ON = the C2 wrapper bit for bit: net_zero_mean 'on' on the raw stub == net_zero_mean 'off' + 42fbc36d's
    install_zero_mean on the same raw stub -- two independent code paths -- including the ledger, on (5, 4, 4, 4) and 1-D.
(c) per field: every applied c_k has each field's mean ~0 (<= 1e-15 absolute; the raw means are 0.01 .. 0.05), and
    equals an independent numpy per-field projection of the raw stub output (not one global mean).
(d) ledger: ON vs OFF with an independently pre-projected stub: identical numerics, the ledgers differ by exactly one
    'norm' + one 'axpy' of the state length per net call.
(e) the default is 'on'; an unknown value is refused."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # dense 320 x 320 toy solves: one thread
    os.environ.setdefault(_v, "1")
import copy  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
for _d in (os.path.join(SI, "experiments", "S5_3d", "beat_ark3_night", "code"),):
    if _d not in sys.path:
        sys.path.insert(0, _d)
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
import numpy as np  # noqa: E402
import test_bn as TB  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
from integrators.scheme import march3 as M3  # noqa: E402
from integrators.tools import ledger3d as LG  # noqa: E402
BASE = "6ee867e7"                       # the combined tree; its rhem3.py = sha 929b91d5
C2REV = "42fbc36d"                      # diag-recorder-20261111: nof_core.install_zero_mean (arm C2)
OK = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


def git_show(rev, rel):
    return subprocess.run(["git", "-C", SI, "show", "%s:./%s" % (rev, rel)], capture_output=True, check=True).stdout


def module_of(rev, rel, name):
    m = types.ModuleType(name)
    m.__file__ = os.path.join(SI, rel.replace("/", os.sep))
    exec(compile(git_show(rev, rel).decode("utf-8"), name, "exec"), m.__dict__)
    return m


class StubNet:
    """an object rhem3 recognises as an NN2 v2.1 pass net (g7 features + target_norm); its evaluation is stubbed"""

    def __init__(self):
        self.meta = {"features_version": R3.G7_FEATURES_VERSION, "macs_per_point": 0,
                     "target_norm": {"rule": "dmax", "sigma": [1.0] * 5}}


# ------------------------------------------------------------------------------------------------ toys
class _L5:
    """the toy L on the flat vector, seen through the (5, 4, 4, 4) state shape (= test_nof_diag._L5)"""

    def __init__(self, L, shape):
        self._L, self.shape, self.dS = L, shape, L.dS

    def _f(self, v):
        return v.reshape(-1)

    def _s(self, w):
        return w.reshape(self.shape)

    def apply(self, v):
        return self._s(self._L.apply(self._f(v)))

    def solve(self, g, v, dt, cycles=None):
        w, n = self._L.solve(g, self._f(v), dt, cycles)
        return self._s(w), n

    def solve_x0(self, g, v, dt, x0=None):
        w, n = self._L.solve_x0(g, self._f(v), dt, None if x0 is None else self._f(x0))
        return self._s(w), n

    def solve_tx(self, g, v, dt, tol, x0=None, warm=False):
        w, n = self._L.solve_tx(g, self._f(v), dt, tol, None if x0 is None else self._f(x0), warm)
        return self._s(w), n

    def solve_pair(self, g1, g2, v, dt, tol, x0r=None, x0c=None):
        a, b, r = self._L.solve_pair(g1, g2, self._f(v), dt, tol)
        return self._s(a), self._s(b), r


class Prob5(TB.ToyProb):
    """test_bn's toy on n = 320 points carried as a (5, 4, 4, 4) state (= test_nof_diag.Prob5)"""
    SHAPE = (5, 4, 4, 4)

    def __init__(self):
        TB.ToyProb.__init__(self, n=320, kappa=0.002)

    def f(self, u, t):
        return TB.ToyProb.f(self, u.reshape(-1), t).reshape(u.shape)

    def jvp(self, u, v, t=None):
        return TB.ToyProb.jvp(self, u.reshape(-1), v.reshape(-1), t).reshape(u.shape)

    def hvp(self, u, v, w, t=None):
        return TB.ToyProb.hvp(self, u.reshape(-1), v.reshape(-1), w.reshape(-1), t).reshape(u.shape)

    def Lmake(self, u):
        return _L5(TB.ToyProb.Lmake(self, u.reshape(-1)), u.shape)


def proj_indep(c):
    """independent per-field projection (numpy, keepdims): fields on axis 0; a 1-D state is one field"""
    if c.ndim == 1:
        return c - np.mean(c)
    return c - np.mean(c, axis=tuple(range(1, c.ndim)), keepdims=True)


def offset_of(shape):
    if len(shape) == 1:
        return 0.01
    return 0.01 * np.arange(1.0, shape[0] + 1.0).reshape((shape[0],) + (1,) * (len(shape) - 1))


class Rec:
    """the minimal record object 42fbc36d's install_zero_mean writes to (record only)"""

    def __init__(self):
        self.rec_extra, self.zm = 0.0, []

    def clock(self):
        return 0.0

    def note_zm(self, raw, after):
        self.zm.append((raw, after))


# the cases: (label, problem, options on top of RULES_G7 + halves / warm off, dt, steps, net?)
V3_FULL = dict(preset="g10p", v3_net_stop_reads="D")
V3_PIECES = dict(preset="g10p", substep_net="on", v3_net_stop_reads="D")
G7_LOOP = dict(substep_net="on")                       # rules g7, no preset: _passes_g7 + _subnet_pass
CASES_1D = (("1-D no net, g10p, dt 0.25", dict(preset="g10p"), 0.25, 16, False),
            ("1-D no net, g10p, dt 0.9", dict(preset="g10p"), 0.9, 16, False),
            ("1-D net, g10p full steps, dt 0.25", V3_FULL, 0.25, 16, True),
            ("1-D net, g10p full steps + pieces, dt 0.9", V3_PIECES, 0.9, 16, True),
            ("1-D net, g7 pass loop + sub-step net, dt 0.9", G7_LOOP, 0.9, 16, True))
CASES_5 = (("(5,4,4,4) net, g10p full steps + pieces, dt 0.05", V3_PIECES, 0.05, 8, True),
           ("(5,4,4,4) net, g7 pass loop + sub-step net, dt 0.05", G7_LOOP, 0.05, 8, True))


def run(Rmod, shape, opts, dt, nsteps, net, stub="raw", zm=None, c2=None):
    """one toy march.  stub: 'raw' (c = -0.2 d + offset) | 'proj' (proj_indep of it) | None (no net).  zm: the
    net_zero_mean option (None = not passed: the module's default).  c2: 42fbc36d's nof_core module -> its C2 wrapper
    is installed on the instance's _nn2_corr (as nof does)."""
    prob = Prob5() if len(shape) > 1 else TB.ToyProb()
    o = dict(Rmod.RULES_G7)
    o.update(warm_start="off", fallback_schedule="halves", substep_net="off")
    o.update(opts)
    if zm is not None:
        o["net_zero_mean"] = zm
    sch = Rmod.RHEM3(prob, pass_net=StubNet(), **o) if net else Rmod.RHEM3(prob, **o)
    sch.piece_log = []
    acc, att, calls, applied = [], [], [], []
    sch.stop_hook = lambda e: acc.append((e["kind"], float(e["h"]), np.array(e["u"])))
    off = offset_of(shape)
    if net:
        def _nn2_corr(d, d_prev, u, un, h, q_in):
            fr = sys._getframe(1)                       # the call site: the first frame above the correction wrappers
            while fr.f_code.co_name in ("_net_corr", "_nn2_corr"):
                fr = fr.f_back
            calls.append((fr.f_code.co_name, float(q_in)))
            cc = -0.2 * d + off
            raw = cc
            out = proj_indep(cc) if stub == "proj" else cc
            applied.append([raw, None])
            return out
        sch._nn2_corr = _nn2_corr
        if c2 is not None:
            c2.install_zero_mean(sch, c2.FieldOps(np), Rec())
        if hasattr(sch, "_net_corr"):                   # record only: the correction AS APPLIED (after the projection)
            nc0 = sch._net_corr

            def _net_corr(*a, **k):
                c = nc0(*a, **k)
                applied[-1][1] = np.array(c)
                return c
            sch._net_corr = _net_corr
    body0 = sch._step_body

    def body(S, h, tight):
        try:
            return body0(S, h, tight)
        finally:
            st = getattr(sch, "_last_st", None) or {}
            att.append(copy.deepcopy([[(e.get("k"), e.get("d"), e.get("D"), e.get("test"), e.get("net_on"),
                                        e.get("c"), e.get("stop"), e.get("reject")) for e in a.get("passes", [])]
                                      for a in st.get("attempts", [])]))
    sch._step_body = body
    u0 = TB.u0_of(320).reshape(shape) if len(shape) > 1 else TB.u0_of(prob.n)
    r = M3.march(sch, u0, 0.0, dt, nsteps * dt, start="ramp1d")
    return dict(sch=sch, r=r, acc=acc, att=att, calls=calls, applied=applied)


def pieces(sch):
    return [[(e.get("k"), e.get("D"), e.get("test")) for e in x.get("v3_passes", [])] for x in sch.piece_log]


def same(a, b, ledger=True):
    sa, sb, ra, rb = a["sch"], b["sch"], a["r"], b["r"]
    if not np.array_equal(np.asarray(ra["u"]), np.asarray(rb["u"])):
        return False, "final state"
    if dict(sa.cnt.d) != dict(sb.cnt.d):
        return False, "counters"
    if ledger and dict(sa.led.counts) != dict(sb.led.counts):
        return False, "ledger"
    if [e for _t, e in sa.e_log] != [e for _t, e in sb.e_log]:
        return False, "e_log"
    if getattr(sa, "v3cnt", None) != getattr(sb, "v3cnt", None):
        return False, "v3 counters"
    if getattr(sa, "subnet", None) != getattr(sb, "subnet", None):
        return False, "sub-step net counters"
    if a["att"] != b["att"]:
        return False, "full-step pass sequences"
    if pieces(sa) != pieces(sb):
        return False, "piece pass sequences"
    if len(a["acc"]) != len(b["acc"]) or any(x[0] != y[0] or x[1] != y[1] or not np.array_equal(x[2], y[2])
                                             for x, y in zip(a["acc"], b["acc"])):
        return False, "accepted states"
    if getattr(sa, "floor_knobs", None) != getattr(sb, "floor_knobs", None):
        return False, "floor knobs"
    if a["calls"] != b["calls"]:
        return False, "net calls (site, q_in)"
    if ra["status"] != rb["status"] or ra["t"] != rb["t"]:
        return False, "march status / end time"
    return True, ""


def ledger_diff(a, b):
    la, lb = dict(a["sch"].led.counts), dict(b["sch"].led.counts)
    return {k[-1] if isinstance(k, tuple) else k: lb.get(k, 0) - la.get(k, 0) for k in set(la) | set(lb)
            if lb.get(k, 0) != la.get(k, 0)}


def sites(x):
    return sorted(set(s for s, _q in x["calls"]))


def main():
    try:
        R0 = module_of(BASE, "integrators/scheme/rhem3.py", "rhem3_" + BASE)
        K2 = module_of(C2REV, "experiments/S5_3d/nn2_netonoff/code/nof_core.py", "nof_core_" + C2REV)
    except (OSError, subprocess.SubprocessError) as ex:
        check("git: %s rhem3.py and %s nof_core.py readable (%s)" % (BASE, C2REV, ex), False)
        return finish()
    import hashlib
    sha0 = hashlib.sha256(git_show(BASE, "integrators/scheme/rhem3.py").replace(b"\r\n", b"\n")).hexdigest()
    check("reference rhem3.py of %s is sha256 929b91d5 (%s)" % (BASE, sha0[:12]), sha0.startswith("929b91d5"))
    check("reference has no net_zero_mean option; this tree offers it with default 'on'",
          "net_zero_mean" not in R0.OPTIONS and R3.OPTIONS.get("net_zero_mean") == "on")
    try:
        R3.RHEM3(TB.ToyProb(), pass_net=StubNet(), net_zero_mean="maybe", **dict(R3.RULES_G7, preset="g10p"))
        check("an unknown net_zero_mean value is refused", False)
    except AssertionError:
        check("an unknown net_zero_mean value is refused", True)
    every_site = set()
    for label, opts, dt, n, net in CASES_1D + CASES_5:
        shape = Prob5.SHAPE if label.startswith("(5") else (24,)
        # (a) OFF = 6ee867e7 bit for bit
        ref = run(R0, shape, opts, dt, n, net)
        off = run(R3, shape, opts, dt, n, net, zm="off")
        ok, why = same(ref, off)
        check("(a) %s: net_zero_mean 'off' == %s bit for bit %s (%d net calls, sites %s, %d steps, %d pieces)" % (
            label, BASE, why, len(off["calls"]), sites(off), len(off["acc"]), len(off["sch"].piece_log)), ok)
        if not net:
            on = run(R3, shape, opts, dt, n, net, zm="on")
            dflt = run(R3, shape, opts, dt, n, net)
            ok1, why1 = same(ref, on)
            ok2, why2 = same(ref, dflt)
            check("(a) %s: no net -> 'on' and the default == %s bit for bit %s %s" % (label, BASE, why1, why2),
                  ok1 and ok2)
            continue
        check("(a) %s: the net acts (%d calls)" % (label, len(off["calls"])), len(off["calls"]) > 0)
        # (b) ON (rhem3) == OFF + the C2 wrapper (42fbc36d), raw stub, ledgers included
        on = run(R3, shape, opts, dt, n, net)                                     # the default ('on')
        c2 = run(R3, shape, opts, dt, n, net, zm="off", c2=K2)
        ok, why = same(on, c2)
        every_site |= set(sites(on))
        check("(b) %s: default ('on') == 'off' + the C2 wrapper of %s, bit for bit incl. the ledger %s (%d net calls, "
              "sites %s)" % (label, C2REV, why, len(on["calls"]), sites(on)), ok and len(on["calls"]) > 0)
        # (c) per field: the applied c_k has each field's mean ~0, = proj_indep(raw); raw means are non-zero
        raw_m = max(float(np.max(np.abs(np.mean(r_.reshape(r_.shape[0] if r_.ndim > 1 else 1, -1), axis=1))))
                    for r_, _a in on["applied"])
        aft_m = max(float(np.max(np.abs(np.mean(a_.reshape(a_.shape[0] if a_.ndim > 1 else 1, -1), axis=1))))
                    for _r, a_ in on["applied"])
        dev = max(float(np.max(np.abs(a_ - proj_indep(r_)))) for r_, a_ in on["applied"])
        glob = max(float(np.max(np.abs(a_ - (r_ - np.mean(r_))))) for r_, a_ in on["applied"])
        check("(c) %s: applied c_k per-field mean <= 1e-15 (max %.2e; raw max %.3g), = the independent per-field "
              "projection (max dev %.2e)%s" % (label, aft_m, raw_m, dev,
                                              ", != one global mean (max %.3g)" % glob if len(shape) > 1 else ""),
              aft_m <= 1e-15 and raw_m >= 0.009 and dev <= 1e-15 and (len(shape) == 1 or glob > 1e-3))
        # (d) ON vs OFF with the independently pre-projected stub: same numerics, ledger + (norm, axpy) per net call
        pre = run(R3, shape, opts, dt, n, net, stub="proj", zm="off")
        ok, why = same(pre, on, ledger=False)
        nst = int(np.prod(shape))
        dl = ledger_diff(pre, on)
        want = {LG.vkey("norm", nst): len(on["calls"]), LG.vkey("axpy", nst): len(on["calls"])}
        check("(d) %s: 'on' == 'off' with a pre-projected stub (all but the ledger) %s; ledger 'on' - 'off' = %s "
              "(want one norm + one axpy of %d per net call, %d calls)" % (label, why, dl, nst, len(on["calls"])),
              ok and dl == want)
        dl2 = ledger_diff(pre, c2)
        check("(d) %s: the C2 wrapper charges the same (C2 - pre-projected = %s)" % (label, dl2), dl2 == want)
    check("every place the net is applied was exercised ON (sites %s)" % sorted(every_site),
          {"_v3_net", "_passes_g7", "_subnet_pass"} <= every_site)
    return finish()


def finish():
    n_ok = sum(1 for _n, v in OK if v)
    print("== test_rhem3_net_zero_mean: %d / %d %s" % (n_ok, len(OK), "ALL OK" if n_ok == len(OK) else "FAILURES"),
          flush=True)
    return 0 if n_ok == len(OK) else 1


if __name__ == "__main__":
    sys.exit(main())
