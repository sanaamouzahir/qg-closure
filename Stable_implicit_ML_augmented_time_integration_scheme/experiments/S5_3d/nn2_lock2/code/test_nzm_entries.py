"""test_nzm_entries.py -- the lock 2 ENTRY POINTS (nzm_n2d3.py, nzm_nof.py, nzm_n2v2_evalnets.py) on the toy, each against
the diag recorder's C2 arm (42fbc36d nof_core.install_zero_mean, git show) as the independent reference.
    python -B experiments/S5_3d/nn2_lock2/code/test_nzm_entries.py      (needs git; no jax)
The existing drivers run UNCHANGED (n2d3.make_scheme_net, nof.net_input + nof's load / scheme / nof_core.install
sequence, n2v2_train.predictor); only what needs jax or a 64^3 case is replaced by the toy:
  - the scheme: test_bn's toy (24 points, one field) and the 320-point toy as a (5, 4, 4, 4) state; rhem3.RHEM3 is the
    production class with ONE test override, _nn2_corr = self._nn(self.pass_net, d) (the production _nn: ledger key
    nn[<name>], timer, n_NN), because the real feature builder needs the 3-D fields;
  - the net: a real ml3d.g7 checkpoint (models.build / save_net, the n2d3 dummynet recipe) and its stamped copy
    (nzm.stamp_dir); Net.infer is replaced in this process by a numpy stub c = -0.2 x + 0.01 (f+1) (no jax here);
  - the wiring (g10p / hfa): a fake H._CUR + nnj.scheme with the same contract (RULES_G7 + the arm options).
(R) every reference arm runs BEFORE nzm.activate(), with the plain net and C2's wrapper: nothing of nzm in it.
(A) in-loop generator: n2d3.make_scheme_net with the STAMPED net through the activated entry == make_scheme_net with
    the plain net + C2, bit for bit incl. the ledger (full steps + pieces; 1-D and (5,4,4,4)); the scheme is
    projected (installed once), its pass net is the ZeroMeanNet n2d3 cached.
(B) acceptance: nof.net_input('net') accepts the stamped dir (its own sha pinned); nof's load (models.load_net) + scheme
    + nof_core.install (recorder + timing) == the same with the plain net + C2 (C2 installed first, as the diag arm),
    bit for bit incl. the ledger, and the recorder's per-pass rows agree.
(C) scorer: the patched n2v2_train.predictor of the ZeroMeanNet == C2's FieldOps(np).remove_mean of the plain
    prediction, per sample, bit for bit; a plain net's prediction is unchanged; per (sample, field) means ~0.
(D) records: n2d3_core.net_input of the stamped dir (= what the generator writes into provenance and meta.json 'net')
    names the stamped dir with its own sha; n2v2._loop_nets (its source) keys the folders apart and combine's rule (every folder's
    sha = the pinned parent's) refuses mixing in both directions.
(E) refusals: the entries refuse an unstamped net (exit 2); the evalnets entry runs only evalnets; before activation the
    old loader refuses the stamped dir; after activation a plain dir still loads as before."""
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
for _d in (os.path.join(S5, "beat_ark3_night", "code"), os.path.join(S5, "nn2_data_v3", "code"),
           os.path.join(S5, "nn2_netonoff", "code"), os.path.join(S5, "nn2_retrain_v2", "code"), HERE):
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
from ml3d.g7 import models as Mo  # noqa: E402
C2REV = "42fbc36d"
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


def sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


# ------------------------------------------------------------------------------------------------ toy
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


def offset_of(shape):
    return 0.01 if len(shape) == 1 else 0.01 * np.arange(1.0, shape[0] + 1.0).reshape((shape[0],) + (1,) * (len(shape) - 1))


def stub_infer(self, x):                       # TEST ONLY (no jax): the net's forward on the toy
    x = np.asarray(x, dtype=np.float64)
    return -0.2 * x + offset_of(x.shape)


class ToyNetRHEM3(R3.RHEM3):
    """the production class; _nn2_corr = the production _nn on the pass net with d as its input (toy: no 3-D fields)"""

    def _nn2_corr(self, d, d_prev, u, un, h, q_in):
        return self._nn(self.pass_net, d)


class Case:
    def __init__(self, shape):
        self.shape = tuple(shape)
        self.prob = Prob5() if len(shape) > 1 else TB.ToyProb()


class H:
    _CUR = {}


class NJf:
    """nnj.scheme's contract: RULES_G7 + the wiring's arm options (H._CUR) on top; rhem3.RHEM3 looked up at call time"""
    @staticmethod
    def scheme(case, **kw):
        o = dict(R3.RULES_G7)
        o.update(warm_start="off", fallback_schedule="halves")
        o.update(kw.pop("opts", {}))
        o.update(H._CUR.get("arm_opts") or {})
        o["substep_net"] = H._CUR.get("substep_net", "off")
        return R3.RHEM3(case.prob, **kw, **o)


class Rec:
    def __init__(self):
        self.rec_extra, self.zm = 0.0, []

    def clock(self):
        return 0.0

    def note_zm(self, raw, after):
        self.zm.append((raw, after))


def march(sch, case, dt, nsteps):
    sch.piece_log = []
    acc, att = [], []
    sch.stop_hook = lambda e: acc.append((e["kind"], float(e["h"]), np.array(e["u"])))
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
    u0 = TB.u0_of(320).reshape(case.shape) if len(case.shape) > 1 else TB.u0_of(case.prob.n)
    r = M3.march(sch, u0, 0.0, dt, nsteps * dt, start="ramp1d")
    return dict(sch=sch, r=r, acc=acc, att=att)


def pieces(sch):
    return [[(e.get("k"), e.get("D"), e.get("test")) for e in x.get("v3_passes", [])] for x in sch.piece_log]


def same(a, b):
    sa, sb, ra, rb = a["sch"], b["sch"], a["r"], b["r"]
    if not np.array_equal(np.asarray(ra["u"]), np.asarray(rb["u"])):
        return False, "final state"
    if dict(sa.cnt.d) != dict(sb.cnt.d):
        return False, "counters"
    if dict(sa.led.counts) != dict(sb.led.counts):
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
    if ra["status"] != rb["status"] or ra["t"] != rb["t"]:
        return False, "march status / end time"
    return True, ""


GEN_CASES = (((24,), 0.9, 16), (Prob5.SHAPE, 0.05, 8))
STRIP = ("t_", "wall", "_s", "clock", "time")


def rec_rows(rec):
    """the recorder's per-pass rows without wall-clock columns"""
    out = []
    for p in getattr(rec, "passes", []):
        out.append({k: v for k, v in p.items() if not any(s in k for s in ("wall", "_s", "clock", "fwd"))})
    return out


# ------------------------------------------------------------------------------------------------ the arms
def gen_arm(n2d3, NK, case, net_dir, c2):
    n2d3._NET.clear()
    rec = NK.net_input(net_dir, "g10p")
    sch = n2d3.make_scheme_net(None, H, NJf, case, "g10p", rec)
    if c2 is not None:
        c2.install_zero_mean(sch, c2.FieldOps(np), Rec())
    return sch, rec


def nof_arm(nof, K, case, net_dir, c2):
    os.environ["N2D3_NET"] = net_dir
    os.environ["N2D3_NET_SHA256"] = sha(os.path.join(net_dir, "weights.pkl"))
    nrec = nof.net_input("net")
    net = Mo.load_net(nrec["net"])                           # nof.run: `from ml3d.g7 import models as Mo` at call time
    H._CUR["substep_net"] = nof.ARMS["net"]["substep_net"]
    H._CUR["arm_opts"] = {"preset": nof.PRESET, "v3_net_stop_reads": nof.STOP_READS}
    sch = NJf.scheme(case, pass_net=net)                     # nnj.run_arm -> nnj.scheme(case, pass_net=...)
    if c2 is not None:                                       # the diag arm: C2 first, then nof's instrumentation
        c2.install_zero_mean(sch, c2.FieldOps(np), Rec())
    rec = K.PassRecorder(sch, R3.g7_q_in, meta=dict(arm="net", case="TOY", N=0))
    K.install(sch, rec, block=None, guard_finite=lambda u: bool(np.all(np.isfinite(u))))
    return sch, net, nrec, rec


def loop_nets_of_n2v2():
    """n2v2._loop_nets, the production function, compiled from n2v2.py's own source (n2v2.py itself imports the n2sf
    driver chain, which needs the cluster's e19_gpu module: not importable on the laptop; the function uses os / json
    only)"""
    import ast
    p = os.path.join(S5, "nn2_retrain_v2", "code", "n2v2.py")
    with open(p, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), p)
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_loop_nets"]
    assert len(fn) == 1
    ns = {"os": os, "json": json}
    exec(compile(ast.Module(body=fn, type_ignores=[]), p, "exec"), ns)
    return ns["_loop_nets"]


def main():
    global K2
    K2 = module_of(C2REV, "experiments/S5_3d/nn2_netonoff/code/nof_core.py", "nof_core_" + C2REV)
    import n2d3
    import n2d3_core as NK
    import nof
    import nof_core as K
    import n2v2_train as TR
    R3.RHEM3 = ToyNetRHEM3                                   # the one test override (see the docstring)
    Net0 = Mo.Net.infer
    Mo.Net.infer = stub_infer
    tmp = tempfile.mkdtemp(prefix="nzm_entries_")
    try:
        src, dst = os.path.join(tmp, "net"), os.path.join(tmp, "net_zm")
        net = Mo.build("N2", arch="tiny", cin=23, cout=5, d=3, seed=0, name="dummy_v21")
        Mo.save_net(src, net, dict(features_version=R3.G7_FEATURES_VERSION,
                                   target_norm={"rule": "dmax", "sigma": [1.0e-3] * 5},
                                   consts=[np.zeros(4).tolist(), np.ones(4).tolist()], inputs=dict(preset="g10p"),
                                   complete=True))
        nzm.stamp_dir(src, dst)
        # ---------------- (E) before activation: the old loader refuses the stamped dir
        try:
            Mo.load_net(dst)
            check("(E) before activation the old loader refuses the stamped dir", False)
        except ValueError:
            check("(E) before activation the old loader refuses the stamped dir", True)
        # ---------------- (R) the references: plain net + C2, no nzm
        refs = {}
        for shape, dt, n in GEN_CASES:
            case = Case(shape)
            sch, _r = gen_arm(n2d3, NK, case, src, K2)
            refs[("gen", shape)] = march(sch, case, dt, n)
            case = Case(shape)
            sch, _net, _nrec, rec = nof_arm(nof, K, case, src, K2)
            refs[("nof", shape)] = march(sch, case, dt, n)
            refs[("nof", shape)]["rec"] = rec
        check("(R) references built before activation: rhem3.RHEM3 is the test class, models.load_net the original",
              R3.RHEM3 is ToyNetRHEM3 and not getattr(Mo.load_net, "nzm_hook", False))
        # ---------------- (E) entry refusals of an unstamped net
        import nzm_n2d3
        import nzm_nof
        import nzm_n2v2_evalnets
        os.environ["N2D3_NET"] = src
        for lab, fn, argv in (("nzm_n2d3 lane", nzm_n2d3.main, ["lane", "--case", "KHr_64"]),
                              ("nzm_nof run --arm net", nzm_nof.main, ["run", "--arm", "net"])):
            try:
                fn(argv)
                check("(E) %s with an unstamped N2D3_NET is refused (exit 2)" % lab, False)
            except SystemExit as ex:
                check("(E) %s with an unstamped N2D3_NET is refused (exit 2)" % lab, ex.code == 2)
        check("(E) the evalnets entry runs only evalnets (train -> rc 2)", nzm_n2v2_evalnets.main(["train"]) == 2)
        # ---------------- activation (what each entry does before calling the unchanged driver)
        rec_act = nzm.activate()
        a = Mo.load_net(src)
        check("(E) after activation a plain dir loads as before (%s); rhem3.RHEM3 not yet hooked (lazy)" % rec_act,
              type(a) is Mo.Net and R3.RHEM3 is ToyNetRHEM3)
        # ---------------- (A) the in-loop generator entry
        for shape, dt, n in GEN_CASES:
            case = Case(shape)
            sch, rec = gen_arm(n2d3, NK, case, dst, None)
            ok_w = isinstance(sch.pass_net, nzm.ZeroMeanNet) and sch.pass_net is n2d3._NET["net"] and \
                getattr(sch, "nzm_installed", False) and isinstance(sch, ToyNetRHEM3) and R3.RHEM3 is not ToyNetRHEM3
            got = march(sch, case, dt, n)
            ok, why = same(got, refs[("gen", shape)])
            check("(A) in-loop generator %s dt %g: n2d3.make_scheme_net with the stamped net (entry) == plain net + C2, "
                  "bit for bit incl. the ledger %s (%d net calls, %d pieces); projected scheme, ZeroMeanNet pass net %s; "
                  "net input recorded = the stamped dir %s" % (
                      shape, dt, why, got["sch"].cnt.d.get("n_NN", 0), len(got["sch"].piece_log), ok_w,
                      os.path.basename(rec["net"])),
                  ok and ok_w and got["sch"].cnt.d.get("n_NN", 0) > 0 and rec["net"] == os.path.abspath(dst))
        # ---------------- (B) the acceptance entry (nof)
        for shape, dt, n in GEN_CASES:
            case = Case(shape)
            sch, znet, nrec, rec = nof_arm(nof, K, case, dst, None)
            got = march(sch, case, dt, n)
            ref = refs[("nof", shape)]
            ok, why = same(got, ref)
            rows_ok = rec_rows(rec) == rec_rows(ref["rec"])
            check("(B) acceptance (nof) %s dt %g: nof.net_input + load + scheme + nof_core.install with the stamped net "
                  "== plain net + C2 (first) + nof_core.install, bit for bit incl. the ledger %s; recorder pass rows "
                  "equal %s (%d rows); net = ZeroMeanNet %s; nof's pin = the stamped sha %s" % (
                      shape, dt, why, rows_ok, len(rec_rows(rec)), isinstance(znet, nzm.ZeroMeanNet),
                      nrec["net_weights_sha256"][:12]),
                  ok and rows_ok and isinstance(znet, nzm.ZeroMeanNet) and len(rec_rows(rec)) > 0 and
                  nrec["net"] == os.path.abspath(dst) and nrec["net_weights_sha256"] == sha(os.path.join(dst, "weights.pkl")))
        # ---------------- (C) the scorer entry (evalnets' predictor)
        p_orig = TR.predictor
        try:
            rng = np.random.default_rng(1)
            X = rng.standard_normal((3, 23, 4, 4, 4)).astype(np.float32)

            def fake0(net_):                     # TEST ONLY: the predictor contract (numpy; the real one is jax)
                return lambda X_: np.asarray(X_[:, :5], dtype=np.float64) * 1.5 + offset_of((5, 4, 4, 4))[None]
            TR.predictor = fake0
            nzm.patch_predictor(TR)
            zn = Mo.load_net(dst)
            pn = Mo.load_net(src)
            yz = TR.predictor(zn)(X)
            y0 = fake0(pn)(X)
            ref = np.stack([K2.FieldOps(np).remove_mean(y0[i])[0] for i in range(y0.shape[0])])
            mx = float(np.max(np.abs(yz.reshape(3, 5, -1).mean(axis=2))))
            check("(C) scorer: patched predictor of the stamped net == C2's FieldOps.remove_mean of the plain prediction, "
                  "per sample, bit for bit (%s); per (sample, field) mean max %.1e (raw %.3g); a plain net unchanged (%s)" % (
                      np.array_equal(yz, ref), mx, float(np.max(np.abs(y0.reshape(3, 5, -1).mean(axis=2)))),
                      np.array_equal(TR.predictor(pn)(X), y0)),
                  np.array_equal(yz, ref) and mx <= 1e-15 and np.array_equal(TR.predictor(pn)(X), y0) and
                  isinstance(zn, nzm.ZeroMeanNet))
        finally:
            TR.predictor = p_orig
        # ---------------- (D) records: the stamp and the combine key
        r0, r1 = NK.net_input(src, "g10p"), NK.net_input(dst, "g10p")
        root = os.path.join(tmp, "loop_root")
        for sub, r in (("in/KHr_64/N0025_zm", r1), ("in/KHr_64/N0040_zm", r1), ("in/TGVL_64/N0020_plain", r0)):
            os.makedirs(os.path.join(root, sub))
            with open(os.path.join(root, sub, "meta.json"), "w") as fh:
                json.dump({"net": dict(net=r["net"], net_weights_sha256=r["net_weights_sha256"], v3_net_stop_reads="D")}, fh)
        nets = loop_nets_of_n2v2()(root)
        bad_if = lambda par: {k: v for k, v in nets.items() if k[1] != par}   # noqa: E731  (combine_roots' rule)
        check("(D) records: the stamped net is recorded under its own dir and sha (%s, %s); n2v2._loop_nets keys %d "
              "groups; combine's rule refuses the plain folder under the zero-mean parent (%s) and the zero-mean folders "
              "under the plain parent (%s); the two zero-mean folders group together" % (
                  os.path.basename(r1["net"]), r1["net_weights_sha256"][:12], len(nets),
                  sorted(x for v in bad_if(r1["net_weights_sha256"]).values() for x in v),
                  sorted(x for v in bad_if(r0["net_weights_sha256"]).values() for x in v)),
              len(nets) == 2 and r1["net"] == os.path.abspath(dst) and r1["net_weights_sha256"] != r0["net_weights_sha256"]
              and [os.path.basename(x) for v in bad_if(r1["net_weights_sha256"]).values() for x in v] == ["N0020_plain"]
              and sorted(os.path.basename(x) for v in bad_if(r0["net_weights_sha256"]).values() for x in v) ==
              ["N0025_zm", "N0040_zm"])
    finally:
        Mo.Net.infer = Net0
        shutil.rmtree(tmp, ignore_errors=True)
    n_ok = sum(1 for _n, v in OK if v)
    print("== test_nzm_entries: %d / %d %s" % (n_ok, len(OK), "ALL OK" if n_ok == len(OK) else "FAILURES"), flush=True)
    return 0 if n_ok == len(OK) else 1


K2 = None
if __name__ == "__main__":
    sys.exit(main())
