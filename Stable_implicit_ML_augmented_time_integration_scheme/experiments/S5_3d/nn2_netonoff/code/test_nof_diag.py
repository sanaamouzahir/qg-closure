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
    for arm in tuple(K.ARM_ORDER) + tuple(K.JOB2_ARMS) + tuple(K.JOB3_ARMS):
        dg = K.DIAG_ARMS[arm]
        law = toy_law(dg.get("law_scale") or 1.0) if dg.get("law_scale") is not None else None
        cls = R4.RHEM4 if dg.get("scheme") == "rhem4" else R3.RHEM3
        try:
            sch, r, tr, _c, rec = march(arm_opts(arm, law), 0.9, net=dg["net"], fac=(-0.2 if dg["net"] else None),
                                        add=(0.01 if dg.get("zero_mean") else 0.0), cls=cls, instrument=True,
                                        zero_mean=bool(dg.get("zero_mean")), max_steps=2)
        except Exception as ex:                       # noqa: BLE001  (placeholder keys: the scheme refuses them)
            check("(2) %s: builds and runs 2 toy steps (%s: %s)" % (arm, type(ex).__name__, str(ex)[:120]), False)
            continue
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


# ------------------------------------------------------------------------------------------------ (7) job 2
ALL_ARMS = tuple(K.ARM_ORDER) + tuple(K.JOB2_ARMS) + tuple(K.JOB3_ARMS)
A_TODAY = dict(net=False, cases=(K.KH, K.TGV), opts={}, save="always",
               expect={"o.newton_tol": K.G10P_FLOOR, "fk.piece_floor": K.G10P_FLOOR, "o.inexact": "on", "o.jf": "fd"},
               words="g10p plain Picard, net off, fully instrumented (= today's plain arm)")


def march_prod(arm, dt=0.9, nsteps=6, ev_extra=None, keep_net=None):
    """one toy march of `arm` the PRODUCTION way: no smoke stop (max_steps None), the arm's own limit_steps (StepLimit),
    rhem4 / net / zero-mean as the arm declares, the hfa-like scheme step record (steps_detail) for the consistency
    check.  ev_extra: {key: value} added to every pass event BEFORE the recorder sees it (switch-recording test only).
    -> (sch, tr, rec, stopped, cls, net)"""
    dg = K.DIAG_ARMS[arm]
    cls = R4.RHEM4 if dg.get("scheme") == "rhem4" else R3.RHEM3
    law = toy_law(dg["law_scale"]) if dg.get("law_scale") is not None else None
    prob = TB.ToyProb()
    o = dict(R3.RULES_G7)
    o.update(warm_start="off", fallback_schedule="halves", substep_net="off")
    o.update(arm_opts(arm, law))
    net = TN.StubNet() if dg["net"] else None
    sch = cls(prob, pass_net=net, **o) if net is not None else cls(prob, **o)
    sch.piece_log = []
    tr = TN.Trace()
    sch.stop_hook = tr.stop_hook
    if net is not None:
        def _nn2_corr(d, d_prev, u, un, h, q_in):
            c = -0.2 * d + 0.01
            if keep_net is not None:                     # job 3 test only: the d handed to the net and its raw c
                keep_net.append((np.array(d), np.array(c)))
            return c
        sch._nn2_corr = _nn2_corr
    step0 = sch.step

    def step_logged(S, h, tight=False):
        n0 = len(sch.piece_log)
        S2, r = step0(S, h, tight=tight)
        st = getattr(sch, "_last_st", None) or {}
        tr.steps.append(dict(i=len(tr.steps), attempts=[dict(attempt=a.get("attempt"), reason=a.get("reason"),
                                                             passes=[dict(e) for e in a.get("passes", [])])
                                                        for a in st.get("attempts", [])],
                             pieces=[dict(npass=p["npass"], t0=p["t0"], ok=p["ok"]) for p in sch.piece_log[n0:]]))
        return S2, r
    sch.step = step_logged
    fops = K.FieldOps(np, getattr(prob, "w", None))
    rec = K.PassRecorder(sch, R3.g7_q_in, meta=dict(arm=arm, case="TOY", N=nsteps), fac_fn=R3.fac_g7, fops=fops)
    if dg.get("zero_mean"):
        K.install_zero_mean(sch, fops, rec)
    K.install(sch, rec, guard_finite=TN.finite, max_steps=None, limit_steps=dg.get("limit_steps"))
    if ev_extra:
        hook = sch.pass_hook

        def hook2(ev):
            if ev.get("ev") == "pass":
                ev = dict(ev, **ev_extra)
            return hook(ev)
        sch.pass_hook = hook2
    stopped = None
    try:
        M3.march(sch, TB.u0_of(prob.n), 0.0, dt, nsteps * dt, start="ramp1d")
    except K.StepLimit:
        stopped = "step_limit"
    return sch, tr, rec, stopped, cls, net


def prod_rc(arm, sch, tr, rec, stopped, cls, net, ref_o, tamper_row=None):
    """nof.run's production rc path on a toy run (no jax): scheme_checks + options_vs_plain + arm_expect_check ->
    chk; plan_fields; consistency; step_table; summarize; finite_outputs; decide_rc.  The toy has no reference, so a
    full run's row carries a stand-in finite error at T (as test_nof (4)); a step-limited row carries none (as on ORCD)."""
    import types
    chk = NOF.scheme_checks(arm, sch, cls, net, R3)
    diff, skip = NOF.options_vs_plain(arm, sch.o, ref_o)
    chk["options_equal_plain_path"] = not diff
    ex = K.arm_expect_check(arm, sch)
    chk["arm_settings_live"] = all(v["ok"] for v in ex.values())
    if stopped == "step_limit":
        row = dict(status="stopped:step_limit", completed=False)
        kind = "step_limit"
    else:
        row = dict(status="ok", completed=True, err_T_scheme_norm=1e-8, err_T_rel_l2=2e-8, h_rk3=0.125, dt=0.9,
                   Nt_planned=len(rec.steps), T=0.9 * len(rec.steps))
        kind = "completed"
    row["steps_detail"] = tr.steps
    N = len(rec.steps)
    NOF.plan_fields(row, types.SimpleNamespace(h=0.125, t0=0.0), 0.9 / 0.125, N, 0.9 / 0.125 * N)
    if tamper_row:
        tamper_row(row, rec)
    meta = dict(arm=arm, case="TOY", N=N)
    steps = K.step_table(rec, meta, row)
    bad = K.consistency(rec, row)
    sm = K.summarize(rec, steps, meta, row, {}, dict(scheme_check=chk, consistency_findings=bad))
    sm["switch_passes"] = K.switch_counts(rec)
    sm.update(NOF.finite_outputs(row, rec, steps, {}, sm))
    rc, kind2, rck = NOF.decide_rc(stopped, kind, chk, bad, sm["finite_guard_ok"], sm["err_T_finite"], len(rec.steps),
                                   K.DIAG_ARMS[arm].get("limit_steps"), [])
    return dict(rc=rc, kind=kind2, rc_checks=rck, chk=chk, diff=diff, skip=skip, row=row, sm=sm, bad=bad)


def job2_checks():
    left = K.placeholders_left()
    check("(7) no PLACEHOLDER left in the job-2 switch keys / arm table (solver READY keys filled in): %s" % left[:4],
          not left)
    check("(7) arm A's table entry = today's A (options {'preset': 'g10p'}, expect, save) -> A's run is today's A",
          K.DIAG_ARMS["A"] == A_TODAY and K.diag_arm_opts("A") == {"preset": "g10p"})
    check("(7) S2 = B3's settings exactly, full window (no limit_steps), KH",
          K.DIAG_ARMS["S2"]["opts"] == K.DIAG_ARMS["B3"]["opts"] and K.DIAG_ARMS["S2"].get("limit_steps") is None
          and K.DIAG_ARMS["S2"]["cases"] == (K.KH,))
    check("(7) G1 / G2 / G3 = C2 (net on, zero-mean projection, stop reads D) + exactly one declared option each",
          all(K.DIAG_ARMS[a]["net"] and K.DIAG_ARMS[a].get("zero_mean") and len(K.DIAG_ARMS[a]["opts"]) == 1 and
              K.diag_arm_opts(a)["v3_net_stop_reads"] == "D" for a in ("G1", "G2", "G3")) and
          K.DIAG_ARMS["G2"]["opts"] == {"pass_gate": 0.4})
    tk = list(K.JOB2_TASKS)
    want = ({(c, n, a) for a in ("A", "B1") for c, ns in ((K.KH, (65, 100)), (K.TGV, (50, 80))) for n in ns} |
            {(c, K.JOB2_DEFAULT_N[c], a) for a in ("S1", "G1", "G2", "G3") for c in (K.KH, K.TGV)} | {(K.KH, 80, "S2")})
    check("(7) job-2 task list = SPEC (A, B1 at KH N 65/100, TGV N 50/80; S1 G1 G2 G3 on KH + TGV; S2 on KH): %d tasks, "
          "net arms first" % len(tk), set(tk) == want and len(tk) == len(want) == 17 and
          [a for _c, _n, a in tk[:6]] == ["G1", "G1", "G2", "G2", "G3", "G3"])
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        NOF.main(["tasks", "--job2"])
    check("(7) `nof.py tasks --job2` prints the 17 tasks '<case> <N> <arm>'",
          buf.getvalue().split("\n")[:-1] == ["%s %d %s" % t for t in tk])
    # the plain production path's options (production: g10p.make_scheme = preset only, no net)
    ref = R3.RHEM3(TB.ToyProb(), **dict(R3.RULES_G7, warm_start="off", fallback_schedule="halves", substep_net="off",
                                        **K.diag_arm_opts("A")))
    ref_o = dict(ref.o)
    for arm in ALL_ARMS:
        dg = K.DIAG_ARMS[arm]
        try:
            nst = 20 if dg.get("limit_steps") else 6
            sch, tr, rec, stopped, cls, net = march_prod(arm, 0.9, nst)
        except Exception as ex:                       # noqa: BLE001  (placeholder keys: the scheme refuses them)
            check("(7) %s: runs on the toy through the production path (%s: %s)" % (arm, type(ex).__name__, str(ex)[:120]),
                  False)
            continue
        r = prod_rc(arm, sch, tr, rec, stopped, cls, net, ref_o)
        lim = dg.get("limit_steps")
        check("(7) %s: PRODUCTION rc path rc 0, kind completed (%s steps, stopped %s); checks %s; scheme %s; options diff "
              "%s; findings %s" % (arm, len(rec.steps), stopped, r["rc_checks"],
                                   {k: v for k, v in r["chk"].items() if not v}, r["diff"], r["bad"][:2]),
              r["rc"] == 0 and r["kind"] == "completed" and (len(rec.steps) == lim if lim else stopped is None))
        check("(7) %s: finite_guard_ok True (0 non-finite outputs), err_T_finite %s (%s)" % (
            arm, r["sm"]["err_T_finite"], "step-limited: no error at T" if lim else "full run"),
            r["sm"]["finite_guard_ok"] and r["sm"]["n_nonfinite_outputs"] == 0 and
            r["sm"]["err_T_finite"] == (lim is None))
        check("(7) %s: row.json has h_rk3 / dt / Nt_planned / T (%s)" % (arm, r["row"].get("h_rk3")),
              all(K.fin(r["row"].get(k)) for k in ("h_rk3", "dt", "Nt_planned", "T")))
        # every check that decides rc skips EXACTLY the arm's declared overrides, and nothing else
        decl = K.declared_overrides(arm, dg["net"])
        sw = R3.preset_switches("g10p")
        ok_decl = True
        for k in sorted(decl & set(sw)):              # a declared preset switch at a non-preset value: still passes
            s2 = __import__("copy").copy(sch)
            s2.o = dict(sch.o, **{k: "DECLARED_DRIFT"})
            ok_decl &= NOF.scheme_checks(arm, s2, cls, net, R3)["preset_switches"]
        und = [k for k in ("pred", "warm_start", "est_mode") if k not in decl]
        s3 = __import__("copy").copy(sch)
        s3.o = dict(sch.o, **{und[0]: "UNDECLARED_DRIFT"})
        c3 = NOF.scheme_checks(arm, s3, cls, net, R3)
        d3, _sk = NOF.options_vs_plain(arm, s3.o, ref_o)
        c3["options_equal_plain_path"] = not d3
        rc3 = NOF.decide_rc(stopped, "step_limit" if lim else "completed", c3, [], True, lim is None, len(rec.steps),
                            lim, [])[0]
        check("(7) %s: skip set = declared overrides %s (same set for preset_switches and options_vs_plain); a declared "
              "switch drift passes, an undeclared one (%s) fails BOTH checks -> rc 2" % (arm, sorted(decl), und[0]),
              ok_decl and r["skip"] == decl and not c3["preset_switches"] and d3 and rc3 == 2)
        # a non-finite value anywhere in the outputs -> finite_guard_ok False -> rc 1 (same on the step-limited path)

        def nan_in_steps_detail(row, rec_):
            row["steps_detail"] = list(row["steps_detail"]) + [dict(i=-1, wall=float("nan"))]
        rn = prod_rc(arm, sch, tr, rec, stopped, cls, net, ref_o, tamper_row=nan_in_steps_detail)
        check("(7) %s: a NaN in row.json -> finite_guard_ok False (%s) -> rc 1" % (arm, rn["sm"]["nonfinite_where"][:1]),
              not rn["sm"]["finite_guard_ok"] and rn["rc"] == 1)
    # B3 FINDINGS defects, on B3 itself: today's B3 got finite_guard_ok False (err_T required) and no h_rk3
    sch, tr, rec, stopped, cls, net = march_prod("B3", 0.9, 20)
    r = prod_rc("B3", sch, tr, rec, stopped, cls, net, ref_o)
    check("(7) B3 (step-limited, %d steps): rc 0 complete, finite_guard_ok True, err_T_finite False (separate, not in "
          "rc), h_rk3 %s in row" % (len(rec.steps), r["row"].get("h_rk3")),
          stopped == "step_limit" and r["rc"] == 0 and r["sm"]["finite_guard_ok"] and not r["sm"]["err_T_finite"]
          and r["row"]["h_rk3"] == 0.125)
    rs = NOF.decide_rc("step_limit", "step_limit", dict(r["chk"]), [], True, False, 15, 16, [])
    check("(7) step-limited with the wrong step count -> rc 1 (end requirement) %s" % (rs[2],), rs[0] == 1)
    rf = NOF.decide_rc(None, "completed", dict(r["chk"]), [], True, False, 80, None, [])
    check("(7) full run without a finite error at T -> rc 1 (err_T_finite is the full run's end requirement)", rf[0] == 1)
    rb = NOF.decide_rc("step_limit", "step_limit", dict(r["chk"]), ["x"], True, False, 16, 16, [])
    rb2 = NOF.decide_rc(None, "completed", dict(r["chk"]), ["x"], True, True, 80, None, [])
    check("(7) a consistency finding -> rc 1 on BOTH paths (one check set)", rb[0] == 1 and rb2[0] == 1)
    rp = NOF.decide_rc("step_limit", "step_limit", dict(r["chk"]), [], True, False, 16, 16, ["unpriced"])
    check("(7) step-limited, unpriced -> rc 6 (as the full run)", rp[0] == 6)
    # G arms = C2 + exactly ONE declared change (Sanaa 11 Nov), from the arm table through the production option path
    # (diag_arm_opts -> the scheme class the arm declares -> the live scheme, zero-mean wrapper as nof.run installs it)
    def live(arm):
        sch_ = march_prod(arm, 0.25, 2)[0]
        lo = dict(sch_.o)
        lo.update({"d2." + k: v for k, v in dict(getattr(R4, "D2_OPTIONS", {}), **(getattr(sch_, "d2", None) or {})).items()})
        lo.update({"p4." + k: v for k, v in dict(R4.P4_OPTIONS, **(getattr(sch_, "p4", None) or {})).items()})
        lo.update({"f3." + k: v for k, v in dict(R4.F3_OPTIONS, **(getattr(sch_, "f3", None) or {})).items()})
        lo.update(net_on=sch_.pass_net is not None, zero_mean=bool(getattr(sch_, "nof_zero_mean", False)),
                  floor_knobs=repr(sorted((getattr(sch_, "floor_knobs", None) or {}).items())))
        return lo
    c2 = live("C2")
    for g in ("G1", "G2", "G3"):
        lg = live(g)
        dif = sorted(k for k in set(lg) | set(c2) if repr(lg.get(k)) != repr(c2.get(k)))
        own = list(K.DIAG_ARMS[g]["opts"])
        check("(7) %s live options = C2's live options except the ONE declared key %s (diff %s); net on, zero-mean on; "
              "baseline %s" % (g, own, dif, K.baseline_of(g)),
              len(own) == 1 and dif in ([own[0]], ["d2." + own[0]]) and own[0] in ("pass_gate", "g1_gate_max", "g3_cap")
              and lg["net_on"] and lg["zero_mean"] and K.baseline_of(g) == "C2")
    for g in K.JOB3_ARMS:
        lg = live(g)
        dif = sorted(k for k in set(lg) | set(c2) if repr(lg.get(k)) != repr(c2.get(k)))
        want = [] if g == "F0" else ["f3.piece_floor_reads"]
        check("(8) %s live options = C2's except %s (diff %s); net on, zero-mean on, stop reads D; rhem4; baseline %s" % (
            g, want, dif, K.baseline_of(g)),
            dif == want and lg["net_on"] and lg["zero_mean"] and lg["v3_net_stop_reads"] == "D" and
            K.baseline_of(g) == "C2" and K.DIAG_ARMS[g]["scheme"] == "rhem4")
    check("(7) baselines: S1 S2 -> A, every old arm -> A", all(K.baseline_of(a) == "A" for a in ALL_ARMS
                                                              if a not in ("G1", "G2", "G3") + K.JOB3_ARMS))
    job3_checks()
    # per-pass switch recording (record only): the event keys land in the pass rows, the run is unchanged
    a0 = march_prod("C2", 0.25, 6)
    a1 = march_prod("C2", 0.25, 6, ev_extra={"s1_tight": True, K.SW["g1_ev"]: False, K.SW["g3_ev"]: 0.5})
    same = (len(a0[1].acc) == len(a1[1].acc) > 0 and all(x[:2] == y[:2] and np.array_equal(x[2], y[2])
                                                          for x, y in zip(a0[1].acc, a1[1].acc)) and
            [(p["d"], p["D"], p["stop"]) for p in a0[2].passes] ==
            [(p["d"], p["D"], p["stop"]) for p in a1[2].passes] and dict(a0[0].led.counts) == dict(a1[0].led.counts))
    sc = K.switch_counts(a1[2])
    check("(7) switch recording: s1_tight / g1_net_skipped / g3_scale per pass from the event keys %s; counts %s; "
          "absent keys -> None (%s); the run unchanged (passes, ledger)" % (
              ("s1_tight", K.SW["g1_ev"], K.SW["g3_ev"]), sc, K.switch_counts(a0[2])["s1_tight"]),
          same and all(p["s1_tight"] == 1 and p["g1_net_skipped"] == 0 and p["g3_scale"] == 0.5 for p in a1[2].passes)
          and sc["s1_tight"]["n_active"] == len(a1[2].passes) and sc["g3_scale"]["n_active"] == len(a1[2].passes)
          and all(p["s1_tight"] is None and p["g3_scale"] is None for p in a0[2].passes))
    # the real switches (once the solver keys are in): each arm's own switch is recorded on its passes
    if not left:
        for arm, col in (("S1", "s1_tight"), ("G1", "g1_net_skipped"), ("G3", "g3_scale")):
            try:
                rec = march_prod(arm, 0.9, 6)[2]
                n = K.switch_counts(rec)[col]["n_recorded"]
            except Exception as ex:                   # noqa: BLE001
                n = "%s: %s" % (type(ex).__name__, ex)
            check("(7) %s: its switch is recorded per pass (%s on %s passes)" % (arm, col, n), isinstance(n, int) and n > 0)


def job3_checks():
    """(8) job 3 (12 Nov): F0 (piece_floor_reads 'D') == C2 bit for bit on the toy through the production march;
    the record-only additions (net_c_mean_raw, net_d_mean, pieces.csv) change nothing and equal an independent numpy
    computation; the per-piece record (net calls per piece; the pass where today's rule would have stopped vs the
    actual one) recomputed by hand from the SOLVER's own piece log (rhem4 v3_passes), FA / FB on the toy."""
    a0, a1 = march_prod("C2", 0.9, 6), march_prod("F0", 0.9, 6)
    same = (len(a0[1].acc) == len(a1[1].acc) > 0 and all(x[:2] == y[:2] and np.array_equal(x[2], y[2])
                                                          for x, y in zip(a0[1].acc, a1[1].acc)) and
            dict(a0[0].led.counts) == dict(a1[0].led.counts) and a0[0].v3cnt == a1[0].v3cnt and
            [{k: p.get(k) for k in K.PASS_COLS if k not in ("arm", "wall_pass_s", "net_fwd_s", "rec_s")} for p in a0[2].passes]
            == [{k: p.get(k) for k in K.PASS_COLS if k not in ("arm", "wall_pass_s", "net_fwd_s", "rec_s")}
                for p in a1[2].passes])
    check("(8) F0 (rhem4, piece_floor_reads 'D') == C2 (rhem3) on the toy: accepted states, ledger, v3 counters, every "
          "pass row (%d passes)" % len(a1[2].passes), same and len(a1[2].passes) > 0)
    tot = dict(net=0, pieces=0, added=0, pieces_net=0)
    for arm in ("C2", "F0", "FA", "FB"):
        for dt in (0.9, 0.25):
            sch, tr, rec = march_prod(arm, dt, 8)[:3]
            on = [p for p in rec.passes if p["net_on"]]
            bad = []
            for p in rec.passes:
                if p["net_on"]:
                    if p["net_c_mean_raw"] != p["c_mean_raw"] or p["net_d_mean"] != p["d_mean"]:
                        bad.append(("cols", p["solve"], p["k"]))
                elif p["net_c_mean_raw"] is not None or p["net_d_mean"] is not None:
                    bad.append(("non-net row carries a net mean", p["solve"], p["k"]))
            tot["net"] += len(on)
            pt = K.piece_table(rec, (getattr(sch, "f3", None) or {}).get("piece_floor_reads"))
            # hand: from the SOLVER's own piece log (v3_passes with D, net_on, test), not from the recorder's rows
            pl = [x for x in sch.piece_log if "v3_passes" in x]
            fl = K.G10P_FLOOR
            hand = []
            for x in pl:
                vp = x["v3_passes"]
                nu = x.get("nu")
                net_calls = sum(1 for e in vp if e.get("net_on"))
                stop = (vp[-1]["k"] + 1) if (x.get("ok") and vp and vp[-1].get("test") in
                                             ("floor", "phi_pre_floor", "theta")) else None
                hand.append((len(vp), net_calls, stop, [e["D"] for e in vp]))
            got = [(r["npass"], r["n_net_calls"], r["stop_pass"]) for r in pt]
            ok_pieces = len(pt) == len(hand) and got == [h[:3] for h in hand]
            for r, h in zip(pt, hand):
                thr = r["floor_thr"]
                tp = next((i + 1 for i, D in enumerate(h[3]) if D <= thr), None)
                ok_pieces &= (r["today_stop_pass"] == tp and abs(thr - fl * r["nu"]) <= 1e-15 * thr and
                              r["passes_added"] == ((r["stop_pass"] - tp) if (tp and r["stop_pass"]) else None))
                tot["added"] += int((r["passes_added"] or 0) > 0)
                tot["pieces_net"] += int(r["n_net_calls"] > 0)
            tot["pieces"] += len(pt)
            if arm in ("C2", "F0"):                      # today's rule IS the rule: never a pass added
                ok_pieces &= all(r["passes_added"] in (None, 0) for r in pt)
            check("(8) %s dt %s: %d net calls carry net_c_mean_raw = c_mean_raw (before the projection) and net_d_mean = "
                  "d_mean, None elsewhere %s; %d pieces: npass / net calls per piece / stop pass / today's stop pass / "
                  "passes added = hand from the solver's piece log %s" % (
                      arm, dt, len(on), bad[:2], len(pt), [(r["npass"], r["n_net_calls"], r["stop_pass"],
                                                             r["today_stop_pass"]) for r in pt][:4]),
                  not bad and ok_pieces)
    check("(8) overall: %s (net calls, pieces, pieces with a net call, pieces with passes added)" % tot,
          tot["net"] > 0 and tot["pieces"] > 0 and tot["pieces_net"] > 0)
    # independent numpy check of the two net means on real arrays: hook the stub to keep its d and raw c
    seen = []
    sch, tr, rec = march_prod("FA", 0.9, 6, keep_net=seen)[:3]
    on = [p for p in rec.passes if p["net_on"]]
    ok = len(seen) == len(on) > 0 and all(
        abs(json.loads(p["net_d_mean"])[0] - float(np.mean(d))) <= 1e-15 * max(1.0, abs(float(np.mean(d)))) and
        abs(json.loads(p["net_c_mean_raw"])[0] - float(np.mean(c))) <= 1e-15 * max(1.0, abs(float(np.mean(c))))
        for p, (d, c) in zip(on, seen))
    check("(8) FA: net_d_mean / net_c_mean_raw on every net call = numpy mean of the d handed to the net / of the net's "
          "raw output (%d calls)" % len(on), ok)
    # record only: the new columns / pieces.csv change nothing (rows equal with the new columns removed vs a run whose
    # recorder never computes them is not separable; the scheme side is: ledger + states equal C2 above, and the
    # recorder has no ledger access -- PassRecorder's norms are uncharged)
    check("(8) pieces.csv columns", K.PIECE_COLS[:3] == ("arm", "case", "N") and "today_stop_pass" in K.PIECE_COLS)


def main():
    job2_checks()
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
