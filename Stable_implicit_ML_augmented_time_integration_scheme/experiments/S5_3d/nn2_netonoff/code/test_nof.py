"""test_nof.py -- laptop tests of the net ON / net OFF recorder (task c of the combined NN2 diagnostic job, 11 Nov).
numpy toy only (beat_ark3_night/code/test_bn.py's 24-point problem), the REAL rhem3 of this tree (preset g10p) marched by
the real march3; the net's evaluation stubbed on the instance (c = fac * d) exactly as test_rhem3_g10p_merge does.
    python -B test_nof.py
(1) default unchanged, bit for bit: the instrumentation (pass hook + recorder, net timing wrapper, step wrapper with the
    finite guard) is record only -- plain g10p and g10p + a stub v2.1 net (full steps and pieces), at dt 0.25 and 0.9
    (fallbacks): the same final state (array_equal), counters, LEDGER (the priced cost), e_log, v3 counters, every
    full-step pass sequence, every piece pass sequence, accepted states, floor knobs, as the same run without it.
    rhem3.py = the pinned plain-Phi pre-test version (sha256 929b91d5, every tree); in a git checkout the only
    difference under integrators/ ml3d/ since 1a020498 is that change (rhem3.py + its test file).
(2) the recorder against the scheme's own logs (nof_core.consistency): pass counts, |D_k| sequences, |c_k|, pieces;
    rates: plain q_phi = q_D = |d_k| / |d_(k-1)|; net: q_D = |D_k| / |D_(k-1)|, q_in fed = g7_q_in(q_phi), net only k >= 2,
    |c| = 0.2 |d| on net passes; net forward timed once per net call; per-pass ledger sums = the solve's ledger;
    the net acts exactly where the gate opens and no plain-Phi pre-test fired (pre-test stops: gate open, no net,
    D = d, their own test held, counted in v3cnt); both pre-test kinds are exercised.
(3) the finite guard: a non-finite accepted state raises FiniteGuard (a BaseException no march / scheme handler catches),
    the last clean step recorded; the smoke stop after max_steps.
(4) tables: per-pass / per-solve / per-step csv with every column, the summary json (finite, right keys), the side-by-side
    table of the two arms."""
import copy
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(HERE))
SI = os.path.dirname(os.path.dirname(S5))
sys.dont_write_bytecode = True
for _d in (os.path.join(S5, "beat_ark3_night", "code"), HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
import numpy as np  # noqa: E402
import test_bn as TB  # noqa: E402
import nof_core as K  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
from integrators.scheme import march3 as M3  # noqa: E402
OK = []
# 11 Nov: the one production change since 1a020498 (nn2-phipre-20261111: plain-Phi pre-tests), pinned
RHEM3_SHA256 = "929b91d57d75c7687cc45cbd11f36300fd7c8b6a25b847ea79520b4112afb048"
ALLOWED_SINCE_1A = ("integrators/scheme/rhem3.py", "integrators/tests/test_rhem3_phi_pretest.py",
                    # diagnostic job 11 Nov (coordinator's order): arm P's rhem3 SUBCLASS and its test, PURE ADDITIONS
                    # (new files; rhem3.py itself stays pinned at 929b91d5 below)
                    "integrators/scheme/rhem4.py", "integrators/tests/test_rhem4_piece_eref.py")
PURE_ADDITIONS = ("integrators/scheme/rhem4.py", "integrators/tests/test_rhem4_piece_eref.py")
PRE_KINDS = ("phi_pre_floor", "phi_pre_theta")      # rhem3's plain-Phi pre-test stop kinds
PRE_SEEN = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


class StubNet:
    def __init__(self):
        self.meta = {"features_version": R3.G7_FEATURES_VERSION, "macs_per_point": 0,
                     "target_norm": {"rule": "dmax", "sigma": [1.0] * 5}}


class Trace:
    def __init__(self):
        self.att, self.acc, self.steps = [], [], []

    def stop_hook(self, e):
        self.acc.append((e["kind"], float(e["h"]), np.array(e["u"])))


def march(opts, dt=0.25, nsteps=16, net=None, fac=None, instrument=False, guard=None, max_steps=None, poison=None):
    """one toy march; instrument=True: nof_core.install (the driver's instrumentation).  The step record is kept like
    hfa._install_log (attempts with their passes, the step's fallback pieces) for the consistency check."""
    prob = TB.ToyProb()
    o = dict(R3.RULES_G7)
    o.update(warm_start="off", fallback_schedule="halves", substep_net="off")
    o.update(opts)
    sch = R3.RHEM3(prob, pass_net=net, **o) if net is not None else R3.RHEM3(prob, **o)
    sch.piece_log = []
    tr = Trace()
    sch.stop_hook = tr.stop_hook
    calls = []
    if fac is not None:
        def _nn2_corr(d, d_prev, u, un, h, q_in):
            calls.append(float(q_in))
            return fac * d
        sch._nn2_corr = _nn2_corr
    body0 = sch._step_body

    def body(S, h, tight):
        try:
            return body0(S, h, tight)
        finally:
            st = getattr(sch, "_last_st", None) or {}
            tr.att.append(copy.deepcopy([[(e.get("k"), e.get("d"), e.get("D"), e.get("test"), e.get("net_on"))
                                          for e in a.get("passes", [])] for a in st.get("attempts", [])]))
    sch._step_body = body
    step0 = sch.step                                      # the hfa-like scheme step record (outside the instrumentation)

    def step_logged(S, h, tight=False):
        n0 = len(sch.piece_log)
        S2, r = step0(S, h, tight=tight)
        st = getattr(sch, "_last_st", None) or {}
        tr.steps.append(dict(i=len(tr.steps), attempts=copy.deepcopy([dict(attempt=a.get("attempt"), reason=a.get("reason"),
                                                                           passes=[dict(e) for e in a.get("passes", [])])
                                                                      for a in st.get("attempts", [])]),
                             pieces=[dict(npass=p["npass"], t0=p["t0"], ok=p["ok"]) for p in sch.piece_log[n0:]],
                             ledger=None))
        return S2, r
    sch.step = step_logged
    rec = None
    if instrument:
        rec = K.PassRecorder(sch, R3.g7_q_in, meta=dict(arm="net" if net is not None else "plain", case="TOY", N=nsteps))
        if poison is not None:                            # (3) only: the step returns a non-finite state at step `poison`
            s1 = sch.step

            def poisoned(S, h, tight=False):
                S2, r = s1(S, h, tight=tight)
                if len(tr.steps) - 1 == poison:
                    S2 = dict(S2, u=S2["u"] * np.nan)
                return S2, r
            sch.step = poisoned
        K.install(sch, rec, block=None, guard_finite=guard, max_steps=max_steps)
    r = M3.march(sch, TB.u0_of(prob.n), 0.0, dt, nsteps * dt, start="ramp1d")
    return sch, r, tr, calls, rec


def pieces(sch):
    return [[(e["k"], e["D"], e["test"]) for e in x.get("v3_passes", [])] for x in sch.piece_log]


def same(a, b):
    sa, ra, ta = a[0], a[1], a[2]
    sb, rb, tb = b[0], b[1], b[2]
    for name, x, y in (("final state", None, None),):
        pass
    if not np.array_equal(np.asarray(ra["u"]), np.asarray(rb["u"])):
        return False, "final state"
    if dict(sa.cnt.d) != dict(sb.cnt.d):
        return False, "counters"
    if dict(sa.led.counts) != dict(sb.led.counts):
        return False, "ledger"
    if [e for _t, e in sa.e_log] != [e for _t, e in sb.e_log]:
        return False, "e_log"
    if sa.v3cnt != sb.v3cnt:
        return False, "v3 counters"
    if ta.att != tb.att:
        return False, "full-step pass sequences"
    if pieces(sa) != pieces(sb):
        return False, "piece pass sequences"
    if len(ta.acc) != len(tb.acc) or any(x[0] != y[0] or x[1] != y[1] or not np.array_equal(x[2], y[2])
                                         for x, y in zip(ta.acc, tb.acc)):
        return False, "accepted states"
    if sa.floor_knobs != sb.floor_knobs:
        return False, "floor knobs"
    if ra["status"] != rb["status"] or ra["t"] != rb["t"]:
        return False, "march status / end time"
    return True, ""


CASES = (("plain, dt 0.25", dict(preset="g10p"), 0.25, None, None),
         ("plain, dt 0.9 (fallbacks)", dict(preset="g10p"), 0.9, None, None),
         ("net, full steps, dt 0.25", dict(preset="g10p", v3_net_stop_reads="D"), 0.25, StubNet, -0.2),
         ("net, full steps + pieces, dt 0.9", dict(preset="g10p", substep_net="on", v3_net_stop_reads="D"), 0.9, StubNet,
          -0.2))


def finite(u):
    return bool(np.all(np.isfinite(u)))


# ------------------------------------------------------------------------------------------------ (1)
def default_unchanged():
    for name, opts, dt, netc, fac in CASES:
        a = march(opts, dt, net=netc() if netc else None, fac=fac)
        b = march(opts, dt, net=netc() if netc else None, fac=fac, instrument=True, guard=finite)
        ok, why = same(a, b)
        npass = len(b[4].passes)
        check("(1) %s: instrumented run bit-identical to the plain run (state, counters, ledger, e_log, v3 counters, "
              "pass / piece sequences, accepted states; %d steps, %d recorded passes, %d pieces) %s" % (
                  name, len(b[4].steps), npass, sum(1 for s in b[4].solves if s["kind"] == "piece"), why),
              ok and npass > 0 and len(b[4].steps) > 0)
        if dt == 0.9:
            check("(1) %s exercises fallback pieces (%d) and rejected full attempts (%d)" % (
                name, len(b[0].piece_log), sum(1 for s in b[4].solves if s["kind"] == "full" and s["ok"] is False)),
                len(b[0].piece_log) > 0 and any(s["kind"] == "full" and s["ok"] is False for s in b[4].solves))
    # 11 Nov (Sanaa): the combined tree carries ONE production change since 1a020498, the plain-Phi pre-tests in rhem3.py
    # (nn2-phipre-20261111), pinned by its sha (LF bytes) in every tree, deployed or git; nothing else under
    # integrators/ or ml3d/ may differ except that change's own test file
    with open(os.path.join(SI, "integrators", "scheme", "rhem3.py"), "rb") as fh:
        got = hashlib.sha256(fh.read().replace(b"\r\n", b"\n")).hexdigest()
    check("(1) rhem3.py is the pinned plain-Phi pre-test version (sha256 %s, want %s)" % (got[:12], RHEM3_SHA256[:12]),
          got == RHEM3_SHA256)
    if not os.path.isdir(os.path.join(os.path.dirname(SI), ".git")) and not os.path.isfile(
            os.path.join(os.path.dirname(SI), ".git")):
        print("SKIP (1) git diff: not a git checkout (a deployed tree: its files are sha-checked at deploy)", flush=True)
        return
    try:
        d = subprocess.run(["git", "-C", SI, "diff", "--name-only", "1a020498", "--", "integrators/", "ml3d/"],
                           capture_output=True, timeout=60, text=True)
        names = sorted(x.strip() for x in d.stdout.split("\n") if x.strip())
        want = sorted(os.path.basename(SI) + "/" + f for f in ALLOWED_SINCE_1A)
        check("(1) production code since 1a020498: exactly the plain-Phi change (+ the diag job's pure additions "
              "rhem4.py, test_rhem4_piece_eref.py) differs under integrators/ ml3d/ (%s)" % names,
              d.returncode == 0 and names == want)
        # the two diag-job files must be NEW files (added, never a modification of a file 1a020498 had)
        a = subprocess.run(["git", "-C", SI, "diff", "--name-only", "--diff-filter=A", "1a020498", "--", "integrators/",
                            "ml3d/"], capture_output=True, timeout=60, text=True)
        added = sorted(x.strip() for x in a.stdout.splitlines() if x.strip())
        pa = [os.path.basename(SI) + "/" + f for f in PURE_ADDITIONS]
        check("(1) rhem4.py and test_rhem4_piece_eref.py are pure additions since 1a020498 (added: %s)" % added,
              a.returncode == 0 and all(f in added for f in pa))
    except (OSError, subprocess.SubprocessError) as ex:
        check("(1) git diff ran (%s)" % ex, False)


# ------------------------------------------------------------------------------------------------ (2)
def recorder_checks():
    for name, opts, dt, netc, fac in CASES:
        sch, r, tr, calls, rec = march(opts, dt, net=netc() if netc else None, fac=fac, instrument=True, guard=finite)
        row = dict(steps_detail=tr.steps)
        bad = K.consistency(rec, row)
        check("(2) %s: recorder = the scheme's own logs (pass counts, |D| sequences, |c|, pieces) %s" % (name, bad[:3]),
              not bad and not rec.anomalies)
        ps = rec.passes
        k1 = [p for p in ps if p["k"] >= 1 and K.fin(p["d"])]
        if netc is None:
            rok = all(p["q_phi"] == p["q_D"] == p["q_stop"] and p["D"] == p["d"] and p["c"] == 0.0 and not p["net_on"]
                      for p in k1)
            qin = all(p["q_in"] == p["q_phi"] for p in k1)       # g7_q_in with no net = the uncapped plain rate
            check("(2) %s: plain rates q_phi = q_D = |d_k|/|d_(k-1)|, D = d, c = 0, q_in = q_phi (%d passes)" % (name, len(k1)),
                  rok and qin and k1)
            # q_D really is the ratio of consecutive |D| inside each solve
            ratio_ok = True
            for s in rec.solves:
                rr = [p for p in ps if p["solve"] == s["solve"]]
                for x, y in zip(rr, rr[1:]):
                    if x["D"] and K.fin(y["q_D"]) and abs(y["q_D"] - y["D"] / x["D"]) > 1e-14 * max(1.0, y["q_D"]):
                        ratio_ok = False
            check("(2) %s: q_D = |D_k| / |D_(k-1)| inside every solve" % name, ratio_ok)
        else:
            on = [p for p in ps if p["net_on"]]
            check("(2) %s: net only at k >= 2 (%d net passes; k %s)" % (name, len(on), sorted(set(p["k"] for p in on))),
                  on and min(p["k"] for p in on) >= 2)
            check("(2) %s: |c_k| = 0.2 |d_k| on net passes, 0 elsewhere; |D| = 0.8 |d|" % name,
                  all(abs(p["c"] - 0.2 * p["d"]) <= 1e-12 * p["d"] and abs(p["D"] - 0.8 * p["d"]) <= 1e-12 * p["d"]
                      for p in on) and all(p["c"] == 0.0 for p in ps if not p["net_on"]))
            check("(2) %s: q_in fed = the recorder's g7_q_in(q_phi) on every net pass; q_in_fed flags exactly the net "
                  "passes" % name, all(p["q_in_fed"] == p["net_on"] for p in ps) and
                  [p["q_in"] for p in on] == calls)
            check("(2) %s: net forward timed once per net call (%d timed, %d calls, %d net passes)" % (
                name, rec.n_net_fwd, len(calls), len(on)), rec.n_net_fwd == len(calls) == len(on))
            # 11 Nov (Sanaa): on a gate-open pass the plain update is tested first (rhem3 v3_phi_pretest /
            # v3_phi_pretest_piece); the net is called only where the gate opens AND neither pre-test fired
            pre = [p for p in ps if p["stop"] in PRE_KINDS]
            fl_full, fl_piece = float(sch.o["newton_tol"]), float(sch.floor_knobs["piece_floor"])

            def flo(p):
                return (fl_full if p["kind"] == "full" else fl_piece) * float(p["nu"])
            check("(2) %s: the net acts exactly where the gate opens and no plain-Phi pre-test fired (net_on = gate_open "
                  "and not pre; %d pre-test stops: %s)" % (name, len(pre), sorted(set(p["stop"] for p in pre))),
                  all(bool(p["net_on"]) == (bool(p["gate_open"]) and p["stop"] not in PRE_KINDS) for p in ps))
            check("(2) %s: every pre-test stop is a gate-open pass at k >= 2 with no net (c = 0, D = d), act stop, the "
                  "last pass of its solve; phi_pre_floor: |d_k| <= floor nu; phi_pre_theta: full steps only, floor not met"
                  % name,
                  all(p["gate_open"] == 1 and p["net_on"] == 0 and p["act"] == "stop" and p["k"] >= 2 and
                      p["c"] == 0.0 and p["D"] == p["d"] and
                      p is [x for x in ps if x["solve"] == p["solve"]][-1] and
                      (p["stop"] != "phi_pre_floor" or p["d"] <= flo(p)) and
                      (p["stop"] != "phi_pre_theta" or (p["kind"] == "full" and p["d"] > flo(p))) for p in pre))
            nfl = sum(1 for p in pre if p["stop"] == "phi_pre_floor")
            nth = sum(1 for p in pre if p["stop"] == "phi_pre_theta")
            check("(2) %s: the scheme's own pre-test counters match the recorder (v3cnt n_stop_phi_pre_floor %s = %d, "
                  "n_stop_phi_pre_theta %s = %d)" % (name, sch.v3cnt.get("n_stop_phi_pre_floor"), nfl,
                                                     sch.v3cnt.get("n_stop_phi_pre_theta"), nth),
                  sch.v3cnt.get("n_stop_phi_pre_floor") == nfl and sch.v3cnt.get("n_stop_phi_pre_theta") == nth)
            check("(2) %s: on every net pass the floor pre-test did not hold (|d_k| > floor nu)" % name,
                  all(p["d"] > flo(p) for p in ps if p["net_on"]))
            PRE_SEEN.extend(p["stop"] for p in pre)
        led_ok = True
        for s in rec.solves:
            tot = json.loads(s["ledger"])
            parts = {}
            for p in [p for p in ps if p["solve"] == s["solve"]]:
                for kk, n in json.loads(p["ledger"]).items():
                    parts[kk] = parts.get(kk, 0) + n
            if any(parts.get(kk, 0) > n for kk, n in tot.items()) or any(kk not in tot for kk in parts):
                led_ok = False
        check("(2) %s: per-pass ledgers are parts of their solve's ledger (no charge invented)" % name, led_ok)
        st = K.step_table(rec, dict(arm="x", case="TOY", N=16), row)
        check("(2) %s: step table: one row per step (%d), passes add up (%d = %d)" % (
            name, len(st), sum(s["passes_total"] for s in st), len(ps)),
            len(st) == len(rec.steps) and sum(s["passes_total"] for s in st) == len(ps))
    check("(2) the plain-Phi pre-tests are exercised on the net cases (%s)" % sorted(
        (k, PRE_SEEN.count(k)) for k in set(PRE_SEEN)), PRE_SEEN.count("phi_pre_floor") > 0 and
        PRE_SEEN.count("phi_pre_theta") > 0)


# ------------------------------------------------------------------------------------------------ (3)
def guard_checks():
    try:
        march(dict(preset="g10p"), 0.25, instrument=True, guard=finite, poison=3)
        raised = None
    except K.FiniteGuard as ex:
        raised = str(ex)
    check("(3) a non-finite accepted state at step 3 -> FiniteGuard past march / scheme (%s)" % raised,
          raised is not None and "step 3" in raised and "last clean step 2" in raised)
    try:
        march(dict(preset="g10p"), 0.25, instrument=True, guard=finite, max_steps=2)
        raised = None
    except K.SmokeStop as ex:
        raised = str(ex)
    check("(3) max_steps 2 -> SmokeStop after 2 steps (%s)" % raised, raised == "smoke: 2 steps done")
    check("(3) FiniteGuard / SmokeStop are BaseExceptions (no 'except Exception' handler swallows them)",
          not issubclass(K.FiniteGuard, Exception) and not issubclass(K.SmokeStop, Exception))


# ------------------------------------------------------------------------------------------------ (4)
def table_checks():
    tmp = tempfile.mkdtemp(prefix="test_nof_")
    try:
        sums = []
        for arm, (name, opts, dt, netc, fac) in (("plain", CASES[1]), ("net", CASES[3])):
            sch, r, tr, calls, rec = march(opts, dt, net=netc() if netc else None, fac=fac, instrument=True, guard=finite)
            for p in rec.passes:
                p["arm"] = arm
            meta = dict(arm=arm, case="TOY", N=16)
            st = K.step_table(rec, meta, dict(steps_detail=tr.steps))
            d = os.path.join(tmp, arm)
            K.write_csv(os.path.join(d, "passes.csv"), rec.passes, K.PASS_COLS)
            K.write_csv(os.path.join(d, "solves.csv"), [dict(s, h_over_dt=s["h"] / dt) for s in rec.solves], K.SOLVE_COLS)
            K.write_csv(os.path.join(d, "steps.csv"), st, K.STEP_COLS)
            sm = K.summarize(rec, st, meta, dict(err_T_scheme_norm=1e-8, err_T_rel_l2=2e-8, completed=True),
                             dict(cost_head=10.0, cost_total=12.0), dict(dt_over_h=25.0))
            K.wjson(os.path.join(d, "summary.json"), sm)
            sums.append(json.load(open(os.path.join(d, "summary.json"))))
            for f, cols, n in (("passes.csv", K.PASS_COLS, len(rec.passes)), ("solves.csv", K.SOLVE_COLS, len(rec.solves)),
                               ("steps.csv", K.STEP_COLS, len(st))):
                with open(os.path.join(d, f), newline="") as fh:
                    rows = list(csv.DictReader(fh))
                check("(4) %s %s: header = every column, %d rows" % (arm, f, n),
                      rows and list(rows[0]) == list(cols) and len(rows) == n)
            fl = [p for p in rec.passes if K.fin(p["d"])]
            check("(4) %s: |d|, |D|, walls finite on every recorded pass (%d)" % (arm, len(fl)),
                  all(K.fin(p["wall_pass_s"]) and K.fin(p["D"]) for p in fl) and fl)
            keys = {"passes_per_step", "full_attempts_rejected", "n_pieces", "net_calls", "rates_full", "rates_pieces",
                    "wall_steps_s", "err_T_scheme_norm", "cost"}
            check("(4) %s: summary keys %s present, passes/step finite" % (arm, sorted(keys)),
                  keys <= set(sm) and K.fin(sm["passes_per_step"]))
        md = K.side_by_side(sums)
        txt = "\n".join(md)
        check("(4) side-by-side table: one (case, N) table, both arm columns, passes/step, rejections, pieces, cost, "
              "wall, error rows", "net OFF (plain)" in txt and "net ON" in txt and "passes / step" in txt and
              "full attempts rejected" in txt and "pieces (ok / failed)" in txt and "cost f-eq head" in txt and
              "wall, steps" in txt and "error at T, scheme norm" in txt and txt.count("### ") == 1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def review_checks():
    """review B1 / B2: the cost gate and the arms' input identity"""
    steps = [dict(step=0, feq_step=1.5), dict(step=1, feq_step=2.0)]
    good = dict(cost_status="ok", cost_head=3.5, cost_total=4.0)
    check("(5) cost_problems: a priced cost passes", K.cost_problems(good, steps) == [])
    for name, c, st in (("cost_status not ok", dict(good, cost_status="price error X"), steps),
                        ("cost_head None", dict(good, cost_head=None), steps),
                        ("cost_total nan", dict(good, cost_total=float("nan")), steps),
                        ("step pricing error", dict(good, step_pricing_error="E"), steps),
                        ("a step feq None", good, [dict(step=0, feq_step=1.0), dict(step=1, feq_step=None)]),
                        ("a step feq '' (csv)", good, [dict(step=0, feq_step="")]),
                        ("no steps", good, [])):
        check("(5) cost_problems flags: %s" % name, bool(K.cost_problems(c, st)))
    base = dict(tree_commit="a" * 40, reference_record_sha256="r", dt_over_h=25.0, window=2000, n_steps_planned=80,
                t0=1.6, start_ledger={"f": 10}, completed=True, n_steps=77)
    check("(5) arms_identity: identical inputs -> []", K.arms_identity(base, dict(base)) == [])
    for k, v in (("tree_commit", "b" * 40), ("reference_record_sha256", "s"), ("dt_over_h", 30.0), ("window", 400),
                 ("n_steps_planned", 79), ("t0", 1.7), ("start_ledger", {"f": 11}), ("n_steps", 76)):
        check("(5) arms_identity flags a different %s" % k, bool(K.arms_identity(base, dict(base, **{k: v}))))
    check("(5) arms_identity flags a missing key", bool(K.arms_identity(base, {k: v for k, v in base.items()
                                                                              if k != "t0"})))


def main():
    review_checks()
    default_unchanged()
    recorder_checks()
    guard_checks()
    table_checks()
    n_ok = sum(1 for _n, v in OK if v)
    print("== test_nof: %d / %d %s" % (n_ok, len(OK), "ALL OK" if n_ok == len(OK) else "FAILURES"), flush=True)
    return 0 if n_ok == len(OK) else 1


if __name__ == "__main__":
    sys.exit(main())
