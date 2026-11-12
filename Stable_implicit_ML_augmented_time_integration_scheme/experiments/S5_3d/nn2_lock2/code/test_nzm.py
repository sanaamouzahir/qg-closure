"""test_nzm.py -- lock 2 as a net wrapper (nzm.py); rhem3 and every existing file untouched.
    python -B experiments/S5_3d/nn2_lock2/code/test_nzm.py      (needs git: 6ee867e7's rhem3.py, 42fbc36d's nof_core.py)
Production modules: integrators.scheme.rhem3 (this tree = 6ee867e7, sha 929b91d5), march3, ledger3d, ml3d.g7.models,
the n2d3 record writer's net_input; the diag recorder's C2 wrapper from 42fbc36d (git show).  Toys: test_bn's 24-point
toy (one field) and the 320-point toy carried as a (5, 4, 4, 4) state (fields on axis 0).  The net's evaluation
_nn2_corr is stubbed on the instance (c = -0.2 d + 0.01 (f+1): a non-zero mean in every field).
(0) rhem3.py is byte-identical to 6ee867e7 (sha 929b91d5).
(1) wrapper ON == the C2 arm, bit for bit, ledger included: nzm.install vs 42fbc36d install_zero_mean on the same raw
    stub (v3 full steps + pieces, and the g7 pass loop + sub-step net; 1-D and (5,4,4,4)).
(2) per field: the applied c_k (on_note) has each field's mean ~0 and = an independent numpy projection (not a global
    mean); project_np = the same numbers.
(3) ledger: wrapper ON vs no wrapper with an independently pre-projected stub: identical numerics, ledger + one norm +
    one axpy of the state length per net call.
(4) wrapper OFF: build_scheme with a plain net installs nothing and marches bit-identical to a plain RHEM3 build
    (ledger included); install twice is refused.
(5) guard: a ZeroMeanNet refuses infer outside an installed projection and runs inside one; its ledger key
    nn[<name>] is the inner net's.
(6) checkpoints: stamp_dir re-pickles the same arrays (its own sha) and stamps the manifest; the OLD loader
    (ml3d.g7.models.load_net) refuses the stamped dir; nzm.load_net(d) = the old loader; nzm.load_net(stamped,
    zero_mean=True) = the same parameters, meta + net_zero_mean; the record writer's net_input accepts the stamped dir
    and records it under ITS directory (the stamp), and the in-loop combine key (net dir, sha, stop reads) differs."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import copy  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import types  # noqa: E402

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(HERE))
SI = os.path.dirname(os.path.dirname(S5))
for _d in (os.path.join(S5, "beat_ark3_night", "code"), os.path.join(S5, "nn2_data_v3", "code"), HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
import numpy as np  # noqa: E402
import test_bn as TB  # noqa: E402
import nzm  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
from integrators.scheme import march3 as M3  # noqa: E402
from integrators.tools import ledger3d as LG  # noqa: E402
BASE, C2REV = "6ee867e7", "42fbc36d"
RHEM3_SHA = "929b91d57d75c7687cc45cbd11f36300fd7c8b6a25b847ea79520b4112afb048"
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
    """rhem3 sees an NN2 v2.1 pass net (g7 features + target_norm); its evaluation is stubbed on the instance"""

    def __init__(self, name="stub"):
        self.meta = {"features_version": R3.G7_FEATURES_VERSION, "macs_per_point": 0, "name": name,
                     "target_norm": {"rule": "dmax", "sigma": [1.0] * 5}}

    def infer(self, *x):
        return "inner-out"


class _L5:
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
    if c.ndim == 1:
        return c - np.mean(c)
    return c - np.mean(c, axis=tuple(range(1, c.ndim)), keepdims=True)


def offset_of(shape):
    return 0.01 if len(shape) == 1 else 0.01 * np.arange(1.0, shape[0] + 1.0).reshape((shape[0],) + (1,) * (len(shape) - 1))


class Rec:
    def __init__(self):
        self.rec_extra, self.zm = 0.0, []

    def clock(self):
        return 0.0

    def note_zm(self, raw, after):
        self.zm.append((raw, after))


V3_PIECES = dict(preset="g10p", substep_net="on", v3_net_stop_reads="D")
V3_FULL = dict(preset="g10p", v3_net_stop_reads="D")
G7_LOOP = dict(substep_net="on")
CASES = (("1-D, g10p full steps, dt 0.25", (24,), V3_FULL, 0.25, 16),
         ("1-D, g10p full steps + pieces, dt 0.9", (24,), V3_PIECES, 0.9, 16),
         ("1-D, g7 pass loop + sub-step net, dt 0.9", (24,), G7_LOOP, 0.9, 16),
         ("(5,4,4,4), g10p full steps + pieces, dt 0.05", Prob5.SHAPE, V3_PIECES, 0.05, 8),
         ("(5,4,4,4), g7 pass loop + sub-step net, dt 0.05", Prob5.SHAPE, G7_LOOP, 0.05, 8))


def run(shape, opts, dt, nsteps, arm, factory=None, net=None):
    """arm: 'raw' (no projection) | 'proj' (stub pre-projected, no wrapper) | 'nzm' (nzm.install) | 'c2' (42fbc36d)
    | None (no stub: the net's own path, factory/net given)"""
    prob = Prob5() if len(shape) > 1 else TB.ToyProb()
    o = dict(R3.RULES_G7)
    o.update(warm_start="off", fallback_schedule="halves", substep_net="off")
    o.update(opts)
    net = net if net is not None else StubNet()
    if factory is not None:
        sch = factory(R3.RHEM3, prob, pass_net=net, **o)
    else:
        sch = R3.RHEM3(prob, pass_net=net, **o)
    sch.piece_log = []
    acc, att, calls, notes = [], [], [], []
    sch.stop_hook = lambda e: acc.append((e["kind"], float(e["h"]), np.array(e["u"])))
    off = offset_of(shape)
    if arm is not None:
        def _nn2_corr(d, d_prev, u, un, h, q_in):
            calls.append(float(q_in))
            cc = -0.2 * d + off
            notes.append([cc, None])
            return proj_indep(cc) if arm == "proj" else cc
        sch._nn2_corr = _nn2_corr
        if arm == "nzm":
            def on_note(m, c2):
                notes[-1][1] = np.array(c2)
            nzm.install(sch, on_note=on_note)
        elif arm == "c2":
            K2.install_zero_mean(sch, K2.FieldOps(np), Rec())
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
    return dict(sch=sch, r=r, acc=acc, att=att, calls=calls, notes=notes)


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
        return False, "net calls (q_in)"
    if ra["status"] != rb["status"] or ra["t"] != rb["t"]:
        return False, "march status / end time"
    return True, ""


def ledger_diff(a, b):
    la, lb = dict(a["sch"].led.counts), dict(b["sch"].led.counts)
    return {k[-1] if isinstance(k, tuple) else k: lb.get(k, 0) - la.get(k, 0) for k in set(la) | set(lb)
            if lb.get(k, 0) != la.get(k, 0)}


def march_checks():
    for label, shape, opts, dt, n in CASES:
        w = run(shape, opts, dt, n, "nzm")
        c2 = run(shape, opts, dt, n, "c2")
        ok, why = same(w, c2)
        check("(1) %s: nzm wrapper == the C2 arm (%s), bit for bit incl. the ledger %s (%d net calls)" % (
            label, C2REV, why, len(w["calls"])), ok and len(w["calls"]) > 0)
        raw_m = max(float(np.max(np.abs(np.mean(r_.reshape(r_.shape[0] if r_.ndim > 1 else 1, -1), axis=1))))
                    for r_, _a in w["notes"])
        aft_m = max(float(np.max(np.abs(np.mean(a_.reshape(a_.shape[0] if a_.ndim > 1 else 1, -1), axis=1))))
                    for _r, a_ in w["notes"])
        dev = max(float(np.max(np.abs(a_ - proj_indep(r_)))) for r_, a_ in w["notes"])
        dnp = max(float(np.max(np.abs(a_ - nzm.project_np(r_)))) for r_, a_ in w["notes"])
        glob = max(float(np.max(np.abs(a_ - (r_ - np.mean(r_))))) for r_, a_ in w["notes"])
        check("(2) %s: applied c_k per-field mean max %.2e (raw max %.3g); = independent numpy projection (dev %.1e); "
              "project_np dev %.1e%s" % (label, aft_m, raw_m, dev, dnp,
                                          "; != one global mean (%.3g)" % glob if len(shape) > 1 else ""),
              aft_m <= 1e-15 and raw_m >= 0.009 and dev <= 1e-15 and dnp == 0.0 and (len(shape) == 1 or glob > 1e-3))
        pre = run(shape, opts, dt, n, "proj")
        ok, why = same(pre, w, ledger=False)
        nst = int(np.prod(shape))
        dl = ledger_diff(pre, w)
        want = {LG.vkey("norm", nst): len(w["calls"]), LG.vkey("axpy", nst): len(w["calls"])}
        check("(3) %s: wrapper == pre-projected stub without wrapper (all but the ledger) %s; ledger diff %s (want one "
              "norm + one axpy of %d per call, %d calls)" % (label, why, dl, nst, len(w["calls"])), ok and dl == want)


def off_checks():
    shape, opts, dt, n = (24,), V3_PIECES, 0.9, 16
    a = run(shape, opts, dt, n, "raw")
    b = run(shape, opts, dt, n, "raw", factory=nzm.build_scheme)
    ok, why = same(a, b)
    check("(4) wrapper OFF: build_scheme with a plain net installs nothing (%s) and == a plain RHEM3 build bit for bit "
          "incl. the ledger %s (%d net calls)" % (getattr(b["sch"], "nzm_installed", False), why, len(b["calls"])),
          ok and not getattr(b["sch"], "nzm_installed", False))
    try:
        nzm.install(nzm.install(R3.RHEM3(TB.ToyProb(), pass_net=StubNet(), **dict(R3.RULES_G7, preset="g10p"))))
        check("(4) install twice is refused", False)
    except RuntimeError:
        check("(4) install twice is refused", True)


def guard_checks():
    inner = StubNet(name="guarded")
    zn = nzm.ZeroMeanNet(inner, stamp={"dir": "x"})
    try:
        zn.infer(1)
        check("(5) ZeroMeanNet.infer outside an installed projection is refused", False)
    except RuntimeError:
        check("(5) ZeroMeanNet.infer outside an installed projection is refused", True)
    sch = nzm.build_scheme(R3.RHEM3, TB.ToyProb(), pass_net=zn, **dict(R3.RULES_G7, preset="g10p"))
    got = []
    # the scheme's real wrapper chain: install() wrapped the PRODUCTION _nn2_corr; call it with the production method
    # replaced underneath by one that calls the net (as _nn2_corr does through _nn), to see the guard armed
    sch2 = R3.RHEM3(TB.ToyProb(), pass_net=zn, **dict(R3.RULES_G7, preset="g10p"))

    def corr(d, *a, **k):
        got.append(sch2.pass_net.infer("x"))
        return d * 0.0
    sch2._nn2_corr = corr
    nzm.install(sch2)
    sch2._nn2_corr(np.ones(24), None, None, None, 0.1, 0.5)
    check("(5) inside an installed projection the inner net runs (%s); build_scheme installed on a ZeroMeanNet (%s); "
          "meta net_zero_mean %s; ledger key %s = the inner's %s" % (
              got, getattr(sch, "nzm_installed", False), zn.meta.get("net_zero_mean"), LG.net_key(zn),
              LG.net_key(inner)),
          got == ["inner-out"] and getattr(sch, "nzm_installed", False) and zn.meta.get("net_zero_mean") is True and
          LG.net_key(zn) == LG.net_key(inner) and "net_zero_mean" not in inner.meta)


def checkpoint_checks():
    try:
        from ml3d.g7 import models as Mo
        import n2d3_core as NK
    except Exception as ex:  # noqa: BLE001
        check("(6) ml3d.g7.models / n2d3_core import (%r)" % ex, False)
        return
    tmp = tempfile.mkdtemp(prefix="nzm_test_")
    try:
        src, dst = os.path.join(tmp, "net"), os.path.join(tmp, "net_zm")
        net = Mo.build("N2", arch="tiny", cin=23, cout=5, d=3, seed=0, name="dummy_v21")
        meta = dict(features_version=R3.G7_FEATURES_VERSION, target_norm={"rule": "dmax", "sigma": [1.0e-3] * 5},
                    consts=[np.zeros(4).tolist(), np.ones(4).tolist()], inputs=dict(preset="g10p"), complete=True)
        Mo.save_net(src, net, meta)
        nzm.stamp_dir(src, dst)
        sh = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()   # noqa: E731
        m = json.load(open(os.path.join(dst, "manifest.json")))
        import pickle
        pa, pb = (pickle.load(open(os.path.join(x, "weights.pkl"), "rb")) for x in (src, dst))
        check("(6) stamp_dir: the same parameter arrays, its OWN weights sha (%s vs parent %s, = its manifest), manifest "
              "net_zero_mean %s, framework %r, parent dir + sha recorded" % (
                  sh(os.path.join(dst, "weights.pkl"))[:12], sh(os.path.join(src, "weights.pkl"))[:12],
                  m.get("net_zero_mean"), m.get("framework")),
              sh(os.path.join(dst, "weights.pkl")) != sh(os.path.join(src, "weights.pkl")) and
              m["weights_sha256"] == sh(os.path.join(dst, "weights.pkl")) and
              len(pa["params"]) == len(pb["params"]) and all(np.array_equal(x, y) for (W1, b1), (W2, b2) in
                                                             zip(pa["params"], pb["params"]) for x, y in ((W1, W2), (b1, b2)))
              and m.get("net_zero_mean") is True and m["framework"].endswith("+zero_mean") and
              m["zero_mean_parent"]["dir"] == os.path.abspath(src) and
              m["zero_mean_parent"]["weights_sha256"] == sh(os.path.join(src, "weights.pkl")))
        try:
            Mo.load_net(dst)
            check("(6) the OLD loader refuses the stamped dir", False)
        except ValueError:
            check("(6) the OLD loader refuses the stamped dir", True)
        a = Mo.load_net(src)
        b = nzm.load_net(src)
        c = nzm.load_net(dst, zero_mean=True)
        drop = lambda mm: {k: v for k, v in mm.items() if k not in (                  # noqa: E731
            "net_zero_mean", "zero_mean_parent", "weights_sha256")}
        same_p = lambda x, y: len(x.params) == len(y.params) and all(       # noqa: E731
            np.array_equal(W1, W2) and np.array_equal(b1, b2) for (W1, b1), (W2, b2) in zip(x.params, y.params))
        check("(6) nzm.load_net(d) = the old loader (params, meta); load_net(stamped, zero_mean=True) = ZeroMeanNet with "
              "the same params, inner meta = the parent's, meta + net_zero_mean",
              type(b) is type(a) and same_p(a, b) and b.meta == a.meta and isinstance(c, nzm.ZeroMeanNet) and
              same_p(a, c.inner) and drop(c.inner.meta) == drop(a.meta) and c.meta.get("net_zero_mean") is True and
              drop(c.meta) == drop(a.meta) and c.meta["weights_sha256"] == m["weights_sha256"])
        for bad in ((src, True),):
            try:
                nzm.load_net(*bad)
                check("(6) load_net(unstamped, zero_mean=True) refused", False)
            except ValueError:
                check("(6) load_net(unstamped, zero_mean=True) refused", True)
        r0 = NK.net_input(src, "g10p")
        r1 = NK.net_input(dst, "g10p")
        k0 = (r0["net"], r0["net_weights_sha256"], "D")
        k1 = (r1["net"], r1["net_weights_sha256"], "D")
        check("(6) the record writer (n2d3_core.net_input) accepts the stamped dir and records it under its own dir "
              "(%s vs %s; sha differs %s); the in-loop combine key differs" % (
                  os.path.basename(r1["net"]), os.path.basename(r0["net"]),
                  r1["net_weights_sha256"] != r0["net_weights_sha256"]),
              r1["net"] == os.path.abspath(dst) and r0["net"] == os.path.abspath(src) and k0 != k1 and
              r1["net_weights_sha256"] == m["weights_sha256"] != r0["net_weights_sha256"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    global K2
    with open(os.path.join(SI, "integrators", "scheme", "rhem3.py"), "rb") as fh:
        got = hashlib.sha256(fh.read().replace(b"\r\n", b"\n")).hexdigest()
    check("(0) rhem3.py untouched: sha256 %s = 929b91d5" % got[:12], got == RHEM3_SHA)
    try:
        K2 = module_of(C2REV, "experiments/S5_3d/nn2_netonoff/code/nof_core.py", "nof_core_" + C2REV)
    except (OSError, subprocess.SubprocessError) as ex:
        check("git: %s nof_core.py readable (%s)" % (C2REV, ex), False)
        return finish()
    march_checks()
    off_checks()
    guard_checks()
    checkpoint_checks()
    return finish()


def finish():
    n_ok = sum(1 for _n, v in OK if v)
    print("== test_nzm: %d / %d %s" % (n_ok, len(OK), "ALL OK" if n_ok == len(OK) else "FAILURES"), flush=True)
    return 0 if n_ok == len(OK) else 1


K2 = None
if __name__ == "__main__":
    sys.exit(main())
