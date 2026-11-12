"""test_nof_diag.py -- laptop tests of the diagnostic job's arms (11 Nov: A, B1, B2, B3, C1, C2, C3, P, P2) on the numpy toy
of test_nof (the REAL rhem3 / rhem4 of this tree, preset g10p, marched by the real march3; the net stubbed on the instance).
    python -B test_nof_diag.py
(1) arm A = today's plain arm: the same options ({'preset': 'g10p'}), and the FULL diag instrumentation (recorder with
    per-field shares / means, inner-solve log, test values, saved states) leaves the run bit-identical (state, counters,
    LEDGER, e_log, v3 counters, pass / piece sequences, accepted states) at dt 0.25 and 0.9 (fallbacks).
(2) every arm's settings take effect on the live scheme (o / floor_knobs / p4: nof_core.arm_expect_check) and every arm
    runs 2 toy steps instrumented; every recorded key exists, every diag value finite.
(3) rhem4 wiring: build_scheme_class gives RHEM4 for P / P2 through a driver-like constructor and restores rhem3.RHEM3;
    P with the option off (no e_piece callable) = arm A bit for bit; P / P2 acting: e_piece / source ('law_C(t)': the
    law at EVERY piece's own t0, no lag -- main's ruling 11 Nov) / theta-fired recorded per pass, P2 = 0.5 x P at every
    piece; the frozen law file matches its pin.
(4) C2: the correction's per-field mean is removed before it is added (D = d + c - mean(c)); the removed mean and the mean
    after are recorded per net pass; the projection is charged (norm + axpy) and nothing else changes.
(6) C2 on a real-shaped (5, 4, 4, 4) state (review B1): FieldOps.remove_mean removes EACH field's cell mean separately
    (= an independent numpy per-field projection, != one global mean); a full toy march on the (5,4,4,4) state: C2 (the
    wrapper on a raw stub net) == C1 whose stub returns the independently projected correction, bit for bit (state,
    counters, e_log, v3 counters, pass / piece sequences, accepted states); the ledgers differ by exactly one norm + one
    axpy of length 320 per net call (the projection's charge).
(5) saved states: one toy fallback step saved complete (macro history S, output state, every solve's start / last
    iterate) with its index.csv."""
import os
# (6) marches a 320-point toy with dense numpy solves: a multi-threaded BLAS makes each 320 x 320 solve ~1 s on the laptop
# (thread contention), single-threaded ~3 ms.  Set before numpy is imported; both arms of every comparison run in this
# same process, so the bit-for-bit checks are unaffected.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv
import json
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import test_nof as TN  # noqa: E402  (paths, toy, march helpers; its main() is not run)
import numpy as np  # noqa: E402
import nof_core as K  # noqa: E402
import nof as NOF  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
from integrators.scheme import rhem4 as R4  # noqa: E402
from integrators.scheme import march3 as M3  # noqa: E402
from integrators.tools import ledger3d as LG  # noqa: E402
TB = TN.TB
OK = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


def toy_law(scale=1.0, C=2e-5):
    # a time-DEPENDENT toy law (log10 C linear in log10 c) so "the law at each piece's own t0" is actually exercised
    return K.PieceLaw([0.0, -0.5, float(np.log10(C))], 0.0, 1.0, 1e-9, 1e9, scale=scale, label="toy")


def arm_opts(arm, law=None):
    o = K.diag_arm_opts(arm)
    dg = K.DIAG_ARMS[arm]
    if dg.get("scheme") == "rhem4" and law is not None:
        o.update(v3_piece_eref=law, v3_piece_F=dg["piece_F"], v3_piece_theta=dg["piece_theta"])
    if dg["net"]:
        o["substep_net"] = "on"
    return o


def march(opts, dt=0.25, nsteps=16, net=False, fac=None, add=0.0, cls=None, instrument=False, saver_dir=None,
          save_steps=(), zero_mean=False, max_steps=None):
    prob = TB.ToyProb()
    o = dict(R3.RULES_G7)
    o.update(warm_start="off", fallback_schedule="halves", substep_net="off")
    o.update(opts)
    C = cls or R3.RHEM3
    sch = C(prob, pass_net=TN.StubNet(), **o) if net else C(prob, **o)
    sch.piece_log = []
    tr = TN.Trace()
    sch.stop_hook = tr.stop_hook
    if fac is not None:
        def _nn2_corr(d, d_prev, u, un, h, q_in):
            return fac * d + add
        sch._nn2_corr = _nn2_corr
    body0 = sch._step_body

    def body(S, h, tight):
        try:
            return body0(S, h, tight)
        finally:
            st = getattr(sch, "_last_st", None) or {}
            tr.att.append([[(e.get("k"), e.get("d"), e.get("D"), e.get("test"), e.get("net_on"))
                            for e in a.get("passes", [])] for a in st.get("attempts", [])])
    sch._step_body = body
    rec = None
    if instrument:
        fops = K.FieldOps(np, getattr(prob, "w", None))
        saver = K.StepSaver(saver_dir, save_steps) if saver_dir else None
        rec = K.PassRecorder(sch, R3.g7_q_in, meta=dict(arm="x", case="TOY", N=nsteps), fac_fn=R3.fac_g7, fops=fops,
                             saver=saver)
        if zero_mean:
            K.install_zero_mean(sch, fops, rec)
        K.install(sch, rec, guard_finite=TN.finite, max_steps=max_steps)
    elif zero_mean:
        raise ValueError("zero_mean needs the recorder")
    try:
        r = M3.march(sch, TB.u0_of(prob.n), 0.0, dt, nsteps * dt, start="ramp1d")
    except K.SmokeStop:
        r = None
    return sch, r, tr, None, rec


# ------------------------------------------------------------------------------------------------ (1)
def arm_a_identity():
    check("(1) arm A options = today's plain arm options {'preset': 'g10p'} (%s)" % K.diag_arm_opts("A"),
          K.diag_arm_opts("A") == {"preset": "g10p"})
    for dt in (0.25, 0.9):
        tmp = tempfile.mkdtemp(prefix="nofdiag_")
        try:
            a = march(K.diag_arm_opts("A"), dt)
            b = march(K.diag_arm_opts("A"), dt, instrument=True, saver_dir=tmp, save_steps=range(0, 40, 3))
            ok, why = TN.same(a, b)
            check("(1) dt %g: arm A fully instrumented (shares, means, solve log, saved states) == the plain run bit for "
                  "bit (state, counters, ledger, e_log, v3 counters, pass / piece sequences, accepted states) %s; %d "
                  "passes, %d pieces, %d files saved" % (dt, why, len(b[4].passes),
                                                         sum(1 for s in b[4].solves if s["kind"] == "piece"),
                                                         b[4].saver.n_files), ok and b[4].saver.n_files > 0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ (2)
def arms_settings_and_smoke():
    for arm in K.ARM_ORDER:
        dg = K.DIAG_ARMS[arm]
        law = toy_law(dg.get("law_scale") or 1.0) if dg.get("scheme") == "rhem4" else None
        cls = R4.RHEM4 if dg.get("scheme") == "rhem4" else R3.RHEM3
        sch, r, tr, _c, rec = march(arm_opts(arm, law), 0.9, net=dg["net"], fac=(-0.2 if dg["net"] else None),
                                    add=(0.01 if dg.get("zero_mean") else 0.0), cls=cls, instrument=True,
                                    zero_mean=bool(dg.get("zero_mean")), max_steps=2)
        ex = K.arm_expect_check(arm, sch)
        check("(2) %s: settings live on the scheme %s" % (arm, {k: (v["live"], v["want"]) for k, v in ex.items()}),
              ex and all(v["ok"] for v in ex.values()))
        check("(2) %s: scheme class %s" % (arm, type(sch).__name__), type(sch) is cls)
        check("(2) %s: 2 toy steps run, finite (%d passes, %d solves)" % (arm, len(rec.passes), len(rec.solves)),
              len(rec.steps) == 2 and all(s.get("finite") for s in rec.steps) and rec.passes)
        miss = [k for p in rec.passes for k in K.PASS_COLS if k not in p and k != "h_over_dt"]
        check("(2) %s: every pass row has every column (%s); diag values finite" % (arm, sorted(set(miss))[:5]),
              not miss and K.diag_finite(rec))
        check("(2) %s: no recorder anomalies %s; recorder = scheme logs" % (arm, rec.anomalies[:2]), not rec.anomalies)
        st = K.step_table(rec, dict(arm=arm, case="TOY", N=16))
        check("(2) %s: step rows carry field means and record-only wall" % arm,
              all(s["field_mean"] and K.fin(s["record_s"]) for s in st))
    # B3 is limited to 16 steps in production (StepLimit, not a smoke stop)
    check("(2) B3 limit_steps 16; StepLimit is a BaseException", K.DIAG_ARMS["B3"]["limit_steps"] == 16 and
          not issubclass(K.StepLimit, Exception))
    try:
        sch = R3.RHEM3(TB.ToyProb(), **dict(R3.RULES_G7, fallback_schedule="halves", warm_start="off"))
        rec = K.PassRecorder(sch, R3.g7_q_in)
        K.install(sch, rec, limit_steps=3)
        M3.march(sch, TB.u0_of(24), 0.0, 0.25, 4.0, start="ramp1d")
        got = None
    except K.StepLimit as ex:
        got = str(ex)
    check("(2) StepLimit stops the march after 3 steps (%s)" % got, got == "step limit: 3 steps done")
    tasks = [(c, arm) for arm in K.ARM_ORDER for c in K.DIAG_ARMS[arm]["cases"]]
    check("(2) task list = SPEC (A, B1, C1, C2, C3 on KH + TGV; B2, B3, P, P2 on KH only): %d tasks" % len(tasks),
          len(tasks) == 14 and all(K.DIAG_ARMS[a]["cases"] == (K.KH,) for a in ("B2", "B3", "P", "P2")))


# ------------------------------------------------------------------------------------------------ (3)
def rhem4_checks():
    calls = []

    def orig(prob, **o):                                  # a driver-like constructor: builds rhem3.RHEM3 BY NAME
        calls.append(1)
        return R3.RHEM3(prob, **o)
    real = R3.RHEM3
    o = dict(R3.RULES_G7, fallback_schedule="halves", warm_start="off", **arm_opts("P", toy_law()))
    sch = K.build_scheme_class(orig, R4.RHEM4, R3, TB.ToyProb(), **o)
    check("(3) build_scheme_class: RHEM4 through the driver's constructor, rhem3.RHEM3 restored",
          type(sch) is R4.RHEM4 and R3.RHEM3 is real and calls)
    sch2 = K.build_scheme_class(orig, R3.RHEM3, R3, TB.ToyProb(), **dict(R3.RULES_G7, **K.diag_arm_opts("A")))
    check("(3) build_scheme_class: rhem3 arms untouched (type RHEM3)", type(sch2) is R3.RHEM3 and R3.RHEM3 is real)
    for dt in (0.25, 0.9):
        a = march(K.diag_arm_opts("A"), dt)
        b = march(K.diag_arm_opts("P"), dt, cls=R4.RHEM4, instrument=True)
        ok, why = TN.same(a, b)
        check("(3) dt %g: P with the option off (rhem4, no e_piece callable) == arm A bit for bit %s" % (dt, why), ok)
    res = {}
    for arm in ("P", "P2"):
        law = toy_law(K.DIAG_ARMS[arm]["law_scale"])
        sch, r, tr, _c, rec = march(arm_opts(arm, law), 0.9, cls=R4.RHEM4, instrument=True)
        pc = [p for p in rec.passes if p["kind"] == "piece"]
        srcs = sorted(set(p["e_piece_src"] for p in pc))
        res[arm] = (law, rec, sch)
        check("(3) %s: every piece pass has e_piece, its source (%s), test value and threshold = theta e_piece" % (
            arm, srcs), pc and all(K.fin(p["e_piece"]) and p["e_piece_src"] == "law_C(t)" and
                                    abs(p["theta_thr"] - p["e_piece"]) <= 1e-15 * p["e_piece"] for p in pc))
        th = [p for p in pc if p["theta_fired"]]
        check("(3) %s: theta stops recorded from the pass test (%d), each with |D| <= theta e_piece; recorder's books = "
              "scheme v3cnt n_stop_theta %s" % (arm, len(th), sch.v3cnt.get("n_stop_theta")),
              all(p["stop"] == "theta" and p["D"] <= p["e_piece"] for p in th) and
              len(th) == int(sch.v3cnt.get("n_stop_theta", 0)))
        check("(3) %s: the law was asked once per piece (%d calls, %d pieces), every source 'law_C(t)' %s" % (
            arm, len(law.log), sum(1 for s in rec.solves if s["kind"] == "piece"),
            sorted(set(x["src"] for x in law.log))), len(law.log) == sum(1 for s in rec.solves if s["kind"] == "piece")
            and all(x["src"] == "law_C(t)" for x in law.log))
        nprev = sum(1 for x in law.log if x["prev_e_piece"] is not None)
        sc = K.DIAG_ARMS[arm]["law_scale"]
        check("(3) %s: EVERY piece (incl. %d with a previous accepted piece) gets scale C(c(t0)) (h/h_RK3)^5 at its own "
              "t0 -- no lag; C differs across pieces (%d distinct)" % (arm, nprev, len(set(x["C"] for x in law.log))),
              nprev > 0 and len(set(x["C"] for x in law.log)) > 1 and
              all(abs(x["e"] - sc * law.C((x["t0"] - law.T0) / law.h_rk3)[0] * (x["h"] / law.h_rk3) ** 5) <= 1e-15 * x["e"]
                  and x["e"] == x["e_law"] for x in law.log))
    lp, lp2 = res["P"][0], res["P2"][0]
    check("(3) P2 = 0.5 x P: at every piece time t0, P2's e = 0.5 C(t0) h^5 (%d P2 pieces)" % len(lp2.log),
          lp2.log and all(abs(x["e"] - 0.5 * lp.C((x["t0"] - lp.T0) / lp.h_rk3)[0] * (x["h"] / lp.h_rk3) ** 5)
                          <= 1e-15 * x["e"] for x in lp2.log))
    check("(3) e_piece is absolute (no division by nu): div_nu False on P and P2", not lp.div_nu and not lp2.div_nu)
    law, rec = K.load_piece_law(NOF.PIECE_LAW, "KHr_64", NOF.PIECE_LAW_SHA256)
    check("(3) frozen law nof_piece_law.json matches its pin (%s); KH C(1000) = %.4g (check 5: ~2.4e-15)" % (
        rec["sha256"][:12], law.C(1000.0)[0]), 1.5e-15 < law.C(1000.0)[0] < 4e-15)
    try:
        K.load_piece_law(NOF.PIECE_LAW, "KHr_64", "0" * 64)
        bad = False
    except ValueError:
        bad = True
    check("(3) a wrong pin is refused", bad)


# ------------------------------------------------------------------------------------------------ (4)
def zero_mean_checks():
    sch, r, tr, _c, rec = march(arm_opts("C2"), 0.25, net=True, fac=-0.2, add=0.01, instrument=True, zero_mean=True)
    on = [p for p in rec.passes if p["net_on"]]
    raw = [json.loads(p["c_mean_raw"]) for p in on]
    aft = [json.loads(p["c_mean_after"]) for p in on]
    check("(4) C2: %d net passes, each with the removed per-field mean and the mean after recorded" % len(on),
          on and all(len(x) == 1 for x in raw) and all(abs(x[0]) < 1e-15 for x in aft))
    check("(4) C2: the removed mean = mean(-0.2 d) + 0.01 (d's recorded mean)",
          all(abs(x[0] - (-0.2 * json.loads(p["d_mean"])[0] + 0.01)) < 1e-12 for x, p in zip(raw, on)))
    led = dict(sch.led.counts)
    check("(4) C2: the projection is charged (norm + axpy keys present in the ledger)",
          any("norm[" in str(k) for k in led) and any("axpy[" in str(k) for k in led))
    sch1, r1, _t, _c, rec1 = march(arm_opts("C1"), 0.25, net=True, fac=-0.2, add=0.01, instrument=True)
    check("(4) C1 (no projection): c_mean_raw empty, the mean of c is not removed",
          all(p["c_mean_raw"] is None for p in rec1.passes) and
          any(abs(json.loads(p["c_mean"])[0]) > 1e-4 for p in rec1.passes if p["net_on"]))


# ------------------------------------------------------------------------------------------------ (5)
def saved_state_checks():
    tmp = tempfile.mkdtemp(prefix="nofdiag_save_")
    try:
        sch, r, tr, _c, rec = march(K.diag_arm_opts("A"), 0.9, instrument=True, saver_dir=tmp, save_steps=range(0, 16))
        fb = [s for s in rec.steps if s.get("fell_back")]
        check("(5) a fallback step exists to save (%d)" % len(fb), fb)
        i = fb[0]["step"]
        z = np.load(os.path.join(tmp, "step_%04d.npz" % i))
        sv = [s for s in rec.solves if s["step"] == i]
        need = {"S_u", "S_um", "S_uq", "S_f", "out_u"}
        for j, s in enumerate(sv):
            need.add("s%02d_u0" % j)
            need.add("s%02d_last" % j)
            if s["kind"] == "piece":
                need.add("s%02d_uP" % j)
        check("(5) step %d saved complete: %d solves (%s), arrays %s missing %s" % (
            i, len(sv), [s["kind"] for s in sv], sorted(z.files)[:6], sorted(need - set(z.files))),
            need <= set(z.files) and all(np.all(np.isfinite(z[k])) for k in z.files if not k.endswith("_last")))
        rows = list(csv.DictReader(open(os.path.join(tmp, "index.csv"), encoding="utf-8")))
        ri = [x for x in rows if int(x["step"]) == i and x["name"].startswith("s")]
        check("(5) index.csv: kind / depth / h / parent / ok / accepted on every solve array of step %d" % i,
              ri and all(x["kind"] and x["h"] and x["ok"] in ("0", "1") and x["accepted"] in ("0", "1") for x in ri))
        acc = [s for s in sv if s.get("accepted_by_step")]
        check("(5) the accepted output equals the last accepted piece's last iterate",
              acc and np.array_equal(z["out_u"], z["s%02d_last" % sv.index(acc[-1])]))
        pcs = [s for s in sv if s["kind"] == "piece"]
        check("(5) piece parents: depth-0 pieces -> the rejected full attempt; deeper -> a failed piece one level up",
              all((s["depth"] == 0 and rec.solves[s["parent"]]["kind"] == "full") or
                  (s["depth"] > 0 and rec.solves[s["parent"]]["depth"] == s["depth"] - 1 and
                   rec.solves[s["parent"]]["ok"] is False) for s in pcs if s["parent"] is not None) and
              all(s["parent"] is not None for s in pcs))
        per = rec.saver.bytes / max(1, rec.saver.n_files)
        check("(5) disk: %d files, %d bytes (%.0f bytes / step on 24 points)" % (rec.saver.n_files, rec.saver.bytes, per),
              rec.saver.bytes > 0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class _L5:
    """the toy L on the flat vector, seen through the (5, 4, 4, 4) state shape"""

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
    """test_bn's toy on n = 320 points, carried as a (5, 4, 4, 4) state (fields on axis 0, as the 3-D state)"""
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
    """independent per-field projection: c minus each field's mean over its own cells (numpy, keepdims)"""
    return c - np.mean(c, axis=(1, 2, 3), keepdims=True)


C2_DT, C2_STEPS = 0.05, 8            # pass rates ~0.3-0.6: the gate opens, the net acts (18 calls)


def c2_real_shape_checks():
    rng = np.random.default_rng(0)
    c = rng.standard_normal((5, 4, 4, 4)) + np.arange(1.0, 6.0).reshape(5, 1, 1, 1)
    fo = K.FieldOps(np)
    got, m = fo.remove_mean(c)
    ind = proj_indep(c)
    glob = c - np.mean(c)
    check("(6) remove_mean on (5,4,4,4): each field's mean removed separately (max |got - per-field| = %.2e, removed "
          "means %s)" % (float(np.max(np.abs(got - ind))), np.round(m, 3).tolist()),
          got.shape == c.shape and np.max(np.abs(got - ind)) <= 1e-15 and
          np.allclose(m, c.reshape(5, -1).mean(axis=1), rtol=0, atol=1e-15) and
          np.max(np.abs(got.reshape(5, -1).mean(axis=1))) <= 1e-15)
    check("(6) ... and NOT one global mean (max |got - global| = %.3f)" % float(np.max(np.abs(got - glob))),
          np.max(np.abs(got - glob)) > 0.5)
    check("(6) FieldOps.mean / share on (5,4,4,4): 5 fields, shares add to 1",
          len(fo.mean(c)) == 5 and abs(sum(fo.share(c)) - 1.0) < 1e-14)
    off = 0.01 * np.arange(1.0, 6.0).reshape(5, 1, 1, 1)

    def run(arm, proj_in_stub):
        prob = Prob5()
        o = dict(R3.RULES_G7)
        o.update(warm_start="off", fallback_schedule="halves", substep_net="off")
        o.update(arm_opts(arm))
        sch = R3.RHEM3(prob, pass_net=TN.StubNet(), **o)
        sch.piece_log = []
        tr = TN.Trace()
        sch.stop_hook = tr.stop_hook
        calls = []

        def _nn2_corr(d, d_prev, u, un, h, q_in):
            calls.append(1)
            cc = -0.2 * d + off
            return proj_indep(cc) if proj_in_stub else cc
        sch._nn2_corr = _nn2_corr
        body0 = sch._step_body

        def body(S, h, tight):
            try:
                return body0(S, h, tight)
            finally:
                st = getattr(sch, "_last_st", None) or {}
                tr.att.append([[(e.get("k"), e.get("d"), e.get("D"), e.get("test"), e.get("net_on"))
                                for e in a.get("passes", [])] for a in st.get("attempts", [])])
        sch._step_body = body
        rec = K.PassRecorder(sch, R3.g7_q_in, fac_fn=R3.fac_g7, fops=K.FieldOps(np))
        if arm == "C2":
            K.install_zero_mean(sch, K.FieldOps(np), rec)
        K.install(sch, rec, guard_finite=TN.finite)
        u0 = TB.u0_of(320).reshape(Prob5.SHAPE)
        r = M3.march(sch, u0, 0.0, C2_DT, C2_STEPS * C2_DT, start="ramp1d")
        return sch, r, tr, calls, rec
    a = run("C1", True)
    b = run("C2", False)
    sa, sb = a[0], b[0]
    la, lb = dict(sa.led.counts), dict(sb.led.counts)
    ok, why = TN.same((sa, a[1], a[2]), (sb, b[1], b[2]))
    ncall = len(b[3])
    if not ok and why == "ledger":                      # the ledger is checked separately below; the rest must hold
        sb.led.counts, keep = sa.led.counts, sb.led.counts
        ok, why = TN.same((sa, a[1], a[2]), (sb, b[1], b[2]))
        sb.led.counts = keep
    check("(6) march on (5,4,4,4): C2 (wrapper) == C1 with the independently projected stub, bit for bit (state, counters, "
          "e_log, v3 counters, pass / piece sequences, accepted states) %s; %d net calls each (%d), %d steps, status %s" % (
              why, ncall, len(a[3]), len(b[4].steps), b[1]["status"]),
          ok and ncall > 0 and ncall == len(a[3]) and b[1]["status"] == a[1]["status"])
    diff = {k[-1] if isinstance(k, tuple) else k: lb.get(k, 0) - la.get(k, 0) for k in set(la) | set(lb)
            if lb.get(k, 0) != la.get(k, 0)}            # ledger keys are (component, key)
    want = {LG.vkey("norm", 320): ncall, LG.vkey("axpy", 320): ncall}
    check("(6) ledger C2 - C1 = exactly one norm + one axpy of length 320 per net call (%s)" % diff, diff == want)
    on = [p for p in b[4].passes if p["net_on"]]
    check("(6) C2 records 5 removed means per net pass, means after ~0 (%d net passes)" % len(on),
          on and all(len(json.loads(p["c_mean_raw"])) == 5 and max(abs(x) for x in json.loads(p["c_mean_after"])) < 1e-15
                     for p in on))


def main():
    arm_a_identity()
    arms_settings_and_smoke()
    rhem4_checks()
    zero_mean_checks()
    c2_real_shape_checks()
    saved_state_checks()
    n_ok = sum(1 for _n, v in OK if v)
    print("== test_nof_diag: %d / %d %s" % (n_ok, len(OK), "ALL OK" if n_ok == len(OK) else "FAILURES"), flush=True)
    return 0 if n_ok == len(OK) else 1


if __name__ == "__main__":
    sys.exit(main())
