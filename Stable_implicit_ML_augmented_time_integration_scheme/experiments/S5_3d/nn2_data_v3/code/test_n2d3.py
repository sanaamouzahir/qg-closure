"""test_n2d3.py -- laptop tests of the NN2 data v3 generation (spec NN2_DATA_V3): numpy toy only, real rhem3 / n2d3_core.
    python -B test_n2d3.py                    (optional: N2D3_TRAINER_CODE=<dir with n2v2_data.py, n2v2_train.py, n2v2_names.py
                                               of branch nn2-retrain-v2-20261109> adds the trainer-loader checks)
(1) rhem3 with pass_hook None bit-identical to the parent commit 36b1cc93 (g10, g10s, g10p; forced rejections, fallbacks);
    with a never-stopping Collector attached bit-identical to no hook; (2) the hook's events agree with the scheme's own
    logs; (3) the Collector rules on synthetic event streams; (4) the target continuation and the routing; (5) one
    sampled step end to end on the toy (records, targets checked as fixed points, rerun, assemble); (6) the 3-D feature
    builder against features.pass_channels; (7) the plan; (8) optional: the v2.1 trainer's loader on assembled records."""
import math
import os
import shutil
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
_MAIN = os.path.join("C:" + os.sep, "Users", "mouza", "Downloads", "qg-closure",
                     "Stable_implicit_ML_augmented_time_integration_scheme")
os.environ.setdefault("S5_EXPERIMENTS", os.path.join(_MAIN, "experiments"))
os.environ.setdefault("INTEGRATORS_EXPERIMENTS", os.environ["S5_EXPERIMENTS"])
sys.dont_write_bytecode = True
for _d in (os.path.join(S5, "beat_ark3_night", "code"), HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
import numpy as np  # noqa: E402
import test_bn as TB  # noqa: E402
import n2d3_core as K  # noqa: E402
import n2d3_names as NM  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
BASE = "36b1cc93"
OK = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


def old_module():
    rel = "integrators/scheme/rhem3.py"
    src = subprocess.run(["git", "-C", SI, "show", "%s:./%s" % (BASE, rel)], capture_output=True, check=True).stdout
    m = types.ModuleType("rhem3_old")
    m.__file__ = os.path.join(SI, rel.replace("/", os.sep))
    exec(compile(src.decode("utf-8"), "rhem3_old", "exec"), m.__dict__)
    return m


def march(R3m, opts, dt=0.25, nsteps=16, reject=(), hook=None):
    import importlib
    M3 = importlib.import_module("integrators.scheme.march3")
    prob = TB.ToyProb()
    o = dict(R3m.RULES_G7)
    o.update(warm_start="off", fallback_schedule="halves", substep_net="off")
    o.update(opts)
    sch = R3m.RHEM3(prob, **o)
    sch.piece_log = []
    if hook is not None:
        sch.pass_hook = hook
    body0, cnt = sch._step_body, [0]

    def body(S, h, tight):
        cnt[0] += 1
        if cnt[0] - 1 in reject:
            sch._last_st = dict(getattr(sch, "_last_st", None) or {}, attempts=[])
            raise R3m.StepFail("test: injected rejection")
        return body0(S, h, tight)
    sch._step_body = body
    r = M3.march(sch, TB.u0_of(prob.n), 0.0, dt, nsteps * dt, start="ramp1d")
    return sch, r


def same(a, b):
    if not np.array_equal(np.asarray(a[1]["u"]), np.asarray(b[1]["u"])):
        return False, "state"
    if dict(a[0].cnt.d) != dict(b[0].cnt.d):
        return False, "counters"
    if a[0].led.totals_by_key() != b[0].led.totals_by_key():
        return False, "ledger"
    if [e for _t, e in a[0].e_log] != [e for _t, e in b[0].e_log]:
        return False, "e_est"
    return True, ""


class Spy:
    """every event, arrays copied"""

    def __init__(self):
        self.ev = []

    def __call__(self, e):
        self.ev.append({k: (np.array(v) if isinstance(v, np.ndarray) else v) for k, v in e.items()})


# ------------------------------------------------------------------------------------------------ (1) identity
def identity():
    O = old_module()
    for pre in ("g10", "g10s", "g10p"):
        for rej, dt in (((), 0.25), ((2, 5), 0.25), ((), 0.9)):
            a = march(O, dict(preset=pre), dt, reject=rej)
            b = march(R3, dict(preset=pre), dt, reject=rej)
            s1, w1 = same(a, b)
            check("%s, hook None: bit-identical to %s (reject %s, dt %s, fallbacks %d) %s" % (
                pre, BASE, list(rej), dt, b[0].cnt.d["n_subfb"], w1), s1)
            col = K.Collector(np.array, budget=10 ** 9)
            c = march(R3, dict(preset=pre), dt, reject=rej, hook=col)
            s2, w2 = same(b, c)
            check("%s: a never-stopping Collector attached changes nothing (%d events) %s" % (pre, col.n_events, w2),
                  s2 and (col.n_events > 0) == (pre == "g10p"))


# ------------------------------------------------------------------------------------------------ (2) events
def events():
    spy = Spy()
    sch, r = march(R3, dict(preset="g10p"), 0.9, hook=spy)
    ev = spy.ev
    solves, cur, bad = [], None, []
    for e in ev:
        if e["ev"] == "begin":
            if cur is not None:
                bad.append("begin inside an open solve")
            cur = dict(b=e, p=[], end=None)
            solves.append(cur)
        elif e["ev"] == "pass":
            cur["p"].append(e)
        else:
            cur["end"] = e
            cur = None
    check("g10p toy dt 0.9: every solve has begin ... end, no nesting (%d solves, %d full, %d pieces)" % (
        len(solves), sum(s["b"]["kind"] == "full" for s in solves), sum(s["b"]["kind"] == "piece" for s in solves)),
        not bad and cur is None and all(s["end"] is not None for s in solves))
    chain = all(np.array_equal(s["p"][k]["u"] + s["p"][k]["d"], s["p"][k + 1]["u"])
                for s in solves for k in range(len(s["p"]) - 1))
    check("u_(k+1) = u_k + d_k along every solve's passes", chain)
    qok = all((p_["q"] is None) == (k == 0) and (k == 0 or abs(p_["q"] - p_["nd"] / s["p"][k - 1]["nd"]) < 1e-15)
              for s in solves for k, p_ in enumerate(s["p"]))
    check("q of pass k = |d_k| / |d_(k-1)| (None at pass 0)", qok)
    first = all(np.array_equal(s["p"][0]["u"], s["b"]["uP"] if s["b"]["kind"] == "piece" else s["b"]["u0"])
                for s in solves if s["p"])
    check("pass 0 runs at the solve's initial iterate (predictor / the piece's initial iterate)", first)
    pcs = [s for s in solves if s["b"]["kind"] == "piece"]
    pl = sch.piece_log
    check("pieces: %d hook solves = %d piece_log entries; npass and ok agree" % (len(pcs), len(pl)),
          len(pcs) == len(pl) and all(len(s["p"]) == int(x["npass"]) and bool(s["end"]["ok"]) == bool(x["ok"])
                                      for s, x in zip(pcs, pl)))
    ends = [s["end"] for s in solves if s["end"]["ok"]]
    check("an accepted solve's end state = its last pass's u + d", all(
        np.array_equal(s["end"]["u"], s["p"][-1]["u"] + s["p"][-1]["d"]) for s in solves if s["end"]["ok"]) and ends)
    return solves


# ------------------------------------------------------------------------------------------------ (3) Collector
def stream(col, kind, qs, nd0=1e-4, ok=True, depth=0, raise_ok=False):
    """feed one solve: passes with ratios qs (q of pass k = qs[k-1]); returns True if StopStep was raised"""
    u = np.zeros(4)
    try:
        col(dict(ev="begin", kind=kind, u0=u, uP=u, h=0.1, t0=0.0, t1=0.1, nu=1.0, depth=depth, attempt="main"))
        nd = nd0
        for k in range(len(qs) + 1):
            q = None if k == 0 else qs[k - 1]
            if k:
                nd = nd * q
            col(dict(ev="pass", kind=kind, k=k, u=u + k, d=np.ones(4) * nd, nd=nd, nu=1.0, q=q, act=None, test=None))
        col(dict(ev="end", kind=kind, ok=ok, reason="floor" if ok else "rate_gt1", u=(u if ok else None)))
    except K.StopStep:
        return True
    return False


def collector():
    check("useful: q 0.4 and 1.0 in, 0.3999 / 1.0001 out, k 1 never, |d|/nu at the floor drop out", [
        K.useful(2, 0.4, 1e-6, 1), K.useful(2, 1.0, 1e-6, 1), K.useful(2, 0.3999, 1e-6, 1), K.useful(2, 1.0001, 1e-6, 1),
        K.useful(1, 0.9, 1e-6, 1), K.useful(3, 0.9, 9e-10, 1), K.useful(3, 0.9, 9.1e-10, 1)] ==
        [True, True, False, False, False, False, True])
    col = K.Collector(np.array)
    stream(col, "full", [0.9, 0.5, 0.7, 1.3, 0.8, 0.9], ok=False)
    s = col.solves[0]
    check("recording stops at the first q > 1 (pass 4); passes 2, 3 before it kept, 5, 6 after it not: kept k %s" % (
        [r["k"] for r in s["keep"]]), [r["k"] for r in s["keep"]] == [2, 3] and s["rec_stopped_at"] == 4)
    check("pass 1 (q 0.9) is never useful, never stops recording", s["passes"][1]["useful"] is False)
    check("a kept record carries d_(k-1) = the previous pass's d", np.array_equal(s["keep"][0]["d_prev"],
                                                                               np.ones(4) * 1e-4 * 0.9))
    stop = stream(col, "piece", [0.95] * 30)
    check("pieces fill the remaining budget (10 - 2 = 8) then StopStep inside the piece (raised %s, kept %d, status %s)" % (
        stop, len(col.solves[1]["keep"]), col.solves[1]["status"]), stop and len(col.solves[1]["keep"]) == 8 and
        col.solves[1]["status"] == "cut" and len(col.records()) == 10)
    col = K.Collector(np.array)
    stream(col, "full", [0.9] + [0.95] * 30, ok=True)
    stop = stream(col, "piece", [0.9] * 5)
    col.finish()
    ks = [r["k"] for r in col.solves[0]["keep"]]
    check("full attempt with 30 useful passes: 10 kept, evenly spread (k %s); the first piece is not run (StopStep at its "
          "begin: %s)" % (ks, stop), len(ks) == 10 and ks[0] == 2 and ks[-1] == 31 and stop and len(col.solves) == 1)
    col = K.Collector(np.array)
    stream(col, "full", [0.9, 0.2, 0.1], ok=True)
    stream(col, "piece", [0.5, 0.6, 0.1], ok=True)          # 1 useful (k 2, q 0.6)
    stream(col, "piece", [0.3, 0.3], ok=True)               # none
    col.finish()
    check("a step with fewer than 10 useful passes keeps them all (full 0 + piece 1); no-record piece refs dropped",
          len(col.records()) == 1 and col.solves[2]["_u0"] is None and col.solves[1]["_u0"] is not None)
    col = K.Collector(np.array)
    col(dict(ev="begin", kind="full", u0=np.zeros(4), h=0.1, t1=0.1, nu=1.0, attempt="main"))
    col(dict(ev="pass", kind="full", k=0, u=np.zeros(4), d=np.ones(4), nd=1e-3, nu=1.0, q=None))
    stream(col, "piece", [0.9, 0.9])
    col.finish()
    check("a solve without an end event is closed as diverged (aborted) when the next begins",
          col.solves[0]["status"] == "diverged" and "aborted" in col.solves[0]["reason"])
    check("pick: even keeps first and last; 'first' keeps the head", K.pick(list(range(30)), 10)[0] == 0 and
          K.pick(list(range(30)), 10)[-1] == 29 and K.pick(list(range(30)), 10, "first") == list(range(10)))


# ------------------------------------------------------------------------------------------------ (4) targets
def targets():
    nrm = (lambda v: float(np.linalg.norm(v)))
    xs = np.ones(3)

    def mk(q, noise=0.0, seed=0):
        rng = np.random.default_rng(seed)
        return lambda u: (xs - u) * (1 - q) + noise * rng.standard_normal(3)
    u, i = K.psi_continue(mk(0.5), np.zeros(3), 1.0, nrm)
    check("continuation of a contraction (q 0.5): converged to 1e-12 (%s, %d passes, |u - x*| %.2g)" % (
        i["status"], i["passes"], nrm(u - xs)), i["status"] == "converged" and nrm(u - xs) < 1e-11)
    u, i = K.psi_continue(mk(0.5, 3e-12), np.zeros(3), 1.0, nrm)
    check("noise 3e-12: stalled and accepted (best %.2g <= 1e-11): %s" % (i["best"], i["status"]),
          u is not None and i["status"] == "stalled_accepted")
    u, i = K.psi_continue(mk(0.5, 1e-9), np.zeros(3), 1.0, nrm)
    check("noise 1e-9: stalled above 1e-11 -> no target (%s)" % i["status"], u is None)
    u, i = K.psi_continue(lambda v: (v - xs) * 0.3 + 1e-3, np.zeros(3), 1.0, nrm)
    check("a diverging map: 'diverged', no target (%s)" % i["status"], u is None and i["status"] == "diverged")
    s = dict(id=0, kind="piece", status="converged")
    calls = []

    def cont_ok(_s):
        calls.append("c")
        return xs, dict(status="converged", ok=True)

    def cont_bad(_s):
        calls.append("c")
        return None, dict(status="diverged", ok=False)

    def nw_ok(_s):
        calls.append("n")
        return xs * 2, dict(converged=True)

    def nw_bad(_s):
        calls.append("n")
        return None, dict(converged=False)
    pz = (lambda u: (u, dict(status="converged")))       # ruling 2: Newton labels need a converged polish
    r = [K.solve_target(dict(s), cont_ok, nw_ok, polish=pz)[1]["route"]]
    r.append(K.solve_target(dict(s), cont_bad, nw_ok, polish=pz)[1]["route"])
    r.append(K.solve_target(dict(s, status="diverged"), cont_ok, nw_ok, polish=pz)[1]["route"])
    r.append(K.solve_target(dict(s, status="cut"), cont_ok, nw_ok, polish=pz)[1]["route"])
    u4, i4 = K.solve_target(dict(s, status="diverged"), cont_ok, nw_bad, polish=pz)
    check("routing: converged -> picard; continuation failed -> newton; diverged -> newton only; cut -> picard; no root "
          "-> None: %s, %s" % (r, i4["route"]), r == ["picard_psi", "newton_exact_after_continuation+fd_polish",
                                                     "newton_exact+fd_polish", "picard_psi"] and u4 is None and not i4["ok"])


# ------------------------------------------------------------------------------------------------ (5) one step
def toy_featurize(dup, dup_prev, u, un, kappa, gamma, h, dx, q):
    sd = np.array([max(np.max(np.abs(dup)), 1e-300)])
    su = np.array([max(np.max(np.abs(u - un)), 1e-300)])
    x = np.stack([dup / sd[0], dup_prev / sd[0], (u - un) / su[0]] + [u * 0.0] * 16)
    return x, np.array([math.log10(h), 0.0, 0.0, math.log10(max(q, 1e-3))]), max(q, 1e-3) * sd, sd, su


def toy_step(out, dt=0.9, sid="TOY__N001__s000", c=0, newton_fn=None):
    prob = TB.ToyProb()

    def rk4(u, h, m=64):
        k = h / m
        for _ in range(m):
            a1 = prob.f(u, 0)
            a2 = prob.f(u + 0.5 * k * a1, 0)
            a3 = prob.f(u + 0.5 * k * a2, 0)
            a4 = prob.f(u + k * a3, 0)
            u = u + k / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        return u
    lev = [rk4(TB.u0_of(prob.n), 0.3 * c)] if c else [TB.u0_of(prob.n)]
    for _ in range(2):
        lev.append(rk4(lev[-1], dt))
    o = dict(R3.RULES_G7, preset="g10p", warm_start="off", fallback_schedule="halves", substep_net="off")
    plan = dict(case="KHr_64", N=80, M=dt, c_start=2.0 * dt, c0=0.0, third=0, window=0, split="test_rung", sid=sid, step=0,
                priority="piece", map_full=0, map_piece=3)
    return K.run_step(plan, out, lambda: R3.RHEM3(prob, **o), lambda: R3.RHEM3(prob, **o), lev, 0.0, dt, 1.0, np.array,
                      np.asarray, None, None, R3.StepFail, featurize=toy_featurize, diag_both=True, log=lambda m: None,
                      newton_fn=newton_fn, net=K.net_input("none")), \
        prob, o, lev


def one_step():
    """the pre-ruling end-to-end toy path (records, targets, rerun, assemble, trainer loader).  The toy's FD map stalls at
    ~4e-11, so under ruling 2 its Newton-routed solve has no label (checked in rulings()); here the polish requirement is
    lifted (NEWTON_POLISH_REQUIRED False, restored after) so that the rest of the path is still exercised on records"""
    tmp = tempfile.mkdtemp(prefix="n2d3_")
    keep_req = NM.NEWTON_POLISH_REQUIRED
    NM.NEWTON_POLISH_REQUIRED = False
    try:
        dn, prob, o, lev = toy_step(tmp)
        d = K.step_dir(tmp, dn["sample"])
        check("toy step dt 0.9: outcome '%s', records %d (full %d, piece %d) <= %d, solves %d, dropped %d" % (
            dn["outcome"], dn["n_records"], dn["kept"]["full"], dn["kept"]["piece"], NM.BUDGET, len(dn["solves"]),
            dn["n_dropped"]), 0 < dn["n_records"] <= NM.BUDGET and os.path.exists(os.path.join(d, "DONE.json")))
        recs = [K.read_scalars(os.path.join(d, f)) for f in dn["records"]]
        check("every record: format n2v2-record-4, usable, q_clean in [0.4, 1], k >= 2, |d|/nu > floor drop, arrays",
              all(sc["format"] == NM.FORMAT and sc["usable"] == 1 and 0.4 <= sc["q_clean"] <= 1.0 and sc["k"] >= 2 and
                  sc["nd"] / sc["nu"] > NM.FLOOR_DROP and {"x19", "raw4", "raw4_clean", "s", "sd", "su", "y_fd_tight",
                                                           "y_fd"} <= set(sc["_arrays"]) for sc in recs))
        check("full-attempt records come before piece records (priority)", [sc["kind_v3"] for sc in recs] ==
              sorted([sc["kind_v3"] for sc in recs], key=lambda k: k != "full"))
        # every target is a fixed point of its own map (picard: the scheme's map; newton: exact J.f map)
        sch = R3.RHEM3(prob, **o)
        S, _ = sch.exact_history(lev[0], lev[1], lev[2], 0.0, 0.9)
        keep_fc = sch._fcache
        worst = 0.0
        for f in sorted(set(int(sc["solve_id"].split("solve")[1]) for sc in recs)):
            z = np.load(os.path.join(d, "solve_%03d.npz" % f))
            s = [x for x in dn["solves"] if x["id"] == f][0]
            exact = dn["targets"][str(f)]["route"].startswith("newton")
            sch._fcache, sch.o["jf"] = (None, "exact") if exact else (keep_fc, "fd")    # each target in ITS map
            fn = K._step_fn(sch, dict(s, _u0=z["un"]), S, np.asarray)
            worst = max(worst, prob.norm(fn(z["ustar"])) / s["nu"])
        routes = sorted(set(sc["target_route"] for sc in recs))
        check("each solve's u* is a fixed point of its own map: worst |Psi(u*) - u*| / nu = %.2g (routes %s)" % (
            worst, routes), worst < 1e-10)
        sc0 = recs[0]
        with np.load(os.path.join(d, dn["records"][0])) as z:
            y = z["y_fd"].astype(np.float64)
            yt = z["y_fd_tight"].astype(np.float64)
        check("y_fd - y_fd_tight = (d_tight - d_k) / sd is small (d_tight vs d_k rel %.2g)" % sc0["d_tight_vs_rec"],
              np.all(np.isfinite(y)) and np.all(np.isfinite(yt)) and sc0["d_tight_vs_rec"] < 1e-3)
        dg = [t.get("diag_newton") for t in dn["targets"].values() if t.get("diag_newton")]
        check("pilot diag: the Newton root beside the Picard target (%d solves, gaps / nu %s)" % (
            len(dg), ["%.1e" % (g["gap_over_nu"] or float("nan")) for g in dg]), all(
            g.get("gap_over_nu") is None or g["gap_over_nu"] < 1e-8 for g in dg))
        # rerun: the same step from scratch reproduces the same records (determinism) and replaces the folder
        open(os.path.join(d, "junk.tmp"), "w").close()
        dn2, *_ = toy_step(tmp)
        same_ = dn2["records"] == dn["records"] and all(
            np.array_equal(np.load(os.path.join(d, f))["y_fd_tight"], np.load(os.path.join(d, f))["y_fd_tight"])
            for f in dn2["records"])
        check("rerun of the step: folder rebuilt (no leftover), same records", same_ and not os.path.exists(
            os.path.join(d, "junk.tmp")))
        # a second step, then assemble
        toy_step(tmp, 0.9, "TOY__N001__s001", c=1)
        root = os.path.join(tmp, "root")
        n, groups = K.assemble(tmp, root, log=lambda m: None)
        got = list(K.iter_assembled(root, ("train", "select", "test_rung", "test_both")))
        check("assemble: %d records -> %s; r_0..r_(n-1) and meta n_records consistent; split in scalars = folder" % (
            n, sorted("%s/%s/N%04d" % k for k in groups)), n == len(got) > 0 and all(
            sc["split"] == os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(f)))) for f, sc in got))
        n2, _ = K.assemble(tmp, root, log=lambda m: None)
        check("assemble is rebuilt from scratch (idempotent): %d = %d" % (n2, n), n2 == n)
        return tmp, root
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    finally:
        NM.NEWTON_POLISH_REQUIRED = keep_req


def newton_direct():
    prob = TB.ToyProb()
    o = dict(R3.RULES_G7, preset="g10p", warm_start="off", fallback_schedule="halves", substep_net="off")
    sch = R3.RHEM3(prob, **o)
    u0 = TB.u0_of(prob.n)
    setup, G, uP = sch._onestep_ops(u0, 0.0, 0.5)
    setup(u0)
    u, info = K.newton_exact(sch, dict(kind="one", u0=u0, t0=0.0, h=0.5, uP=uP(), u_acc=None), "t")
    jf_after = sch.o.get("jf")
    setup(u)
    r_fd = prob.norm(G(u)) / (1 + prob.norm(u))                  # in the scheme's own (FD J.f) map
    sch._fcache, sch.o["jf"] = None, "exact"
    setup2, G2, _ = sch._onestep_ops(u0, 0.0, 0.5)
    setup2(u)
    r_ex = prob.norm(G2(u)) / (1 + prob.norm(u))                 # in the exact-J.f map (the one Newton solves)
    check("newton_exact (piece, toy): converged %s; residual in the exact-J.f map %.2g <= 1e-11; jf restored to %s; in "
          "the FD map %.2g (the two maps' gap, declared)" % (info.get("converged"), r_ex, jf_after, r_fd),
          info.get("converged") and r_ex <= 1e-11 and jf_after == "fd")


# ------------------------------------------------------------------------------------------------ (6) features
def features():
    from ml3d.g7 import features as F
    rng = np.random.default_rng(1)
    sh = (5, 6, 6, 6)
    u = 1.0 + 0.1 * rng.standard_normal(sh)
    u[0] = 1.0 + 0.05 * rng.random(sh[1:])
    u[4] = 3.0 + 0.1 * rng.random(sh[1:])
    un = u + 1e-3 * rng.standard_normal(sh)
    d, dp = 1e-6 * rng.standard_normal(sh), 2e-6 * rng.standard_normal(sh)
    kap = 0.01 + 0.001 * rng.random(sh[1:])
    x, raw4, s, sd, su = K.features_3d(d, dp, u, un, kap, 1.4, 0.01, (0.1, 0.1, 0.1), 0.7)
    ch, s_ref = F.pass_channels(d, dp, u, un, kap, 1.4, 0.01, (0.1, 0.1, 0.1), None, rate=0.7, xp=np)
    check("x19 = pass_channels channels 0..18 bit for bit; s = the legacy scale; sd = s / q", np.array_equal(x, ch[:19]) and
          np.array_equal(s, s_ref) and np.allclose(sd * 0.7, s_ref, rtol=1e-15, atol=0))
    check("d_k, d_(k-1), u - u_n recovered from x19 x sd / su (float32 storage)", np.allclose(
        x[0:5].astype(np.float32) * sd[:, None, None, None], d, rtol=1e-6, atol=0) and np.allclose(
        x[10:15].astype(np.float32) * su[:, None, None, None], u - un, rtol=1e-6, atol=1e-12))
    us = u + 3e-6 * rng.standard_normal(sh)
    arrs, why = K.record_arrays(dict(q=0.7, u=u, d=d, d_prev=dp), un, us, d * 1.0001, kap, 1.4, 0.01, (0.1, 0.1, 0.1))
    check("record_arrays: y_fd = (u* - u_k - d_k) / sd (float32)", why is None and np.allclose(
        arrs["y_fd"], (us - u - d) / sd[:, None, None, None], rtol=1e-6) and arrs["x19"].dtype == np.float32)


# ------------------------------------------------------------------------------------------------ (7) plan
def plan():
    rows = K.read_plan(os.path.join(STUDY, "plan", NM.PLAN_CSV))
    n = {c: sum(1 for r in rows if r["case"] == c) for c in NM.CASES}
    check("plan file: every map step of every rung (KH %d = 389, TGV %d = 292)" % (n["KHr_64"], n["TGVL_64"]),
          n == {"KHr_64": 389, "TGVL_64": 292})
    tm = [r for r in rows if r["t_map"] not in ("", None)]
    fit = {}
    for c in NM.CASES:
        rr = [r for r in tm if r["case"] == c]
        A = np.array([[1.0, r["c_start"]] for r in rr])
        t = np.array([float(r["t_map"]) for r in rr])
        sol = np.linalg.lstsq(A, t, rcond=None)[0]
        fit[c] = float(np.max(np.abs(A @ sol - t)))
    check("c_start = (3 + i) M fits the map's step times exactly (max residual %s)" % fit, max(fit.values()) < 1e-8)
    full, red, pil = K.plan_list("full"), K.plan_list("reduced"), K.plan_list("pilot")
    check("full plan: every step with >= 1 useful pass (%d), none with 0; every rung present" % len(full),
          len(full) == sum(1 for r in rows if r["map_tot"] >= 1) and all(r["map_tot"] >= 1 for r in full) and
          set((r["case"], r["N"]) for r in full) == set((c, N) for c in NM.CASES for N in NM.RUNGS[c]))
    check("reduced plan: every rung, every full-first step kept (%d of %d steps)" % (len(red), len(full)),
          set((r["case"], r["N"]) for r in red) == set((r["case"], r["N"]) for r in full) and
          set(r["sid"] for r in full if r["priority"] == "full") <= set(r["sid"] for r in red))
    check("pilot (%d steps) is a subset of the full plan" % len(pil), set(r["sid"] for r in pil) <= set(r["sid"] for r in full))
    o1 = all([r["priority"] for r in full if (r["case"], r["N"]) == k] == sorted(
        [r["priority"] for r in full if (r["case"], r["N"]) == k], key=lambda p: p != "full")
        for k in set((r["case"], r["N"]) for r in full))
    check("lane order: per rung, full-first steps before piece-only steps", o1)
    check("splits: held-out rungs -> test_*; last third -> select / test_both", all(
        r["split"] == K.split_of(r["case"], r["N"], K.third_of(r["c_start"])) for r in full) and
        K.split_of("KHr_64", 80, 0) == "test_rung" and K.split_of("KHr_64", 100, 2) == "select")


# ------------------------------------------------------------------------------------------------ (8) trainer
def trainer(root):
    d = os.environ.get("N2D3_TRAINER_CODE")
    if not d:
        print("SKIP trainer-loader checks (set N2D3_TRAINER_CODE)")
        return
    sys.path.insert(1, d)
    import n2v2_data as V
    import n2v2_train as T
    ok = all(V.split_of(c, N, th, "out") == K.split_of(c, N, th) for c in NM.CASES for N in NM.RUNGS[c] for th in range(3))
    ok2 = all(V.third_of_window(V.window_of(c, 0.0, NM.WINDOW)) == K.third_of(c) for c in np.linspace(0, 2000, 4001))
    check("trainer split_of / window_of / third agree with n2d3 on every rung and c", ok and ok2)
    a = [f for f, _ in V.iter_records(root, ("train", "select", "test_rung", "test_both"))]
    b = [f for f, _ in K.iter_assembled(root, ("train", "select", "test_rung", "test_both"))]
    check("the trainer's iter_records reads the assembled tree in the same order (%d records)" % len(a), a == b and a)
    why = [T.usable_reason(sc, NM.TARGET_COLUMN) for _f, sc in V.iter_records(root, ("train", "select", "test_rung",
                                                                                     "test_both"))]
    check("every assembled record is usable by the trainer (usable_reason): %s" % sorted(set(w for _o, w in why)),
          all(o for o, _w in why))


# ------------------------------------------------------------------------------------------------ (9) rulings 9 Nov night
def rulings():
    # ruling 1: reduced first
    red, full = K.plan_list("reduced"), K.plan_list("full")
    check("ruling 1: the default plan is the REDUCED set (%d steps = 404) and the driver's --which default is reduced" % len(
        K.plan_list()), NM.DEFAULT_WHICH == "reduced" and [r["sid"] for r in K.plan_list()] == [r["sid"] for r in red]
        and len(red) == 404 and 'default=NM.DEFAULT_WHICH' in open(os.path.join(HERE, "n2d3.py"), encoding="utf-8").read())
    body = open(os.path.join(HERE, "n2d3_body.sh"), encoding="utf-8").read()
    check("ruling 1: the job body defaults to reduced and refuses full without N2D3_FULL_APPROVED=1",
          "WHICH=${N2D3_WHICH:-reduced}" in body and '"${N2D3_FULL_APPROVED:-0}" != "1"' in body)
    # ruling 3 / 4: kept defaults
    check("ruling 3: near-floor exclusion kept (|d_k| / nu <= 9e-10 not useful): FLOOR_DROP %.3g" % NM.FLOOR_DROP,
          abs(NM.FLOOR_DROP - 9e-10) < 1e-24 and not K.useful(2, 0.5, 9e-10, 1.0) and K.useful(2, 0.5, 9.0001e-10, 1.0))
    ev = K.pick(list(range(23)), 10)
    check("ruling 4: > 10 useful full-attempt passes -> 10 EVENLY SPREAD (default 'even'): of 23 -> %s" % ev,
          NM.FULL_PICK == "even" and len(ev) == 10 and ev[0] == 0 and ev[-1] == 22 and
          max(b - a for a, b in zip(ev, ev[1:])) - min(b - a for a, b in zip(ev, ev[1:])) <= 1)
    # ruling 5: split by whole step; held out ~ half
    exp = lambda rows, sp: sum(min(NM.BUDGET, r["map_tot"]) for r in rows if r["split"] in sp)   # noqa: E731
    fr = {w: exp(rows, ("test_rung", "test_both")) / float(max(exp(rows, ("train", "select", "test_rung", "test_both")), 1))
          for w, rows in (("reduced", red), ("full", full))}
    check("ruling 5: held-out share of the expected records ~ half (reduced %.2f, full %.2f; within 0.35-0.65); the split "
          "is a property of the step (one per sample id)" % (fr["reduced"], fr["full"]),
          all(0.35 <= v <= 0.65 for v in fr.values()) and NM.SPLIT_UNIT == "step" and
          len(set(r["sid"] for r in full)) == len(full))
    tmp = tempfile.mkdtemp(prefix="n2d3_split_")
    try:
        d = K.step_dir(tmp, "X__N080__s000")
        os.makedirs(d)
        for j, sp in enumerate(("test_rung", "train")):
            np.savez(os.path.join(d, "r_%03d.npz" % j), x=np.zeros(1), _scalars=np.array(
                '{"split": "%s", "case": "KHr_64", "N": 80, "v2kind": "piece", "third": 0}' % sp))
        K.wjson(os.path.join(d, "DONE.json"), dict(plan=dict(split="test_rung"), records=["r_000.npz", "r_001.npz"]))
        try:
            K.assemble(tmp, os.path.join(tmp, "root"), log=lambda m: None)
            refused = False
        except RuntimeError as ex:
            refused = "two splits" in str(ex)
        check("ruling 5: assemble REFUSES a sample whose records name two splits", refused)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # ruling 6: Newton from the last useful iterate
    col = K.Collector(np.array)
    stream(col, "full", [0.9, 0.5, 0.7, 1.3, 0.8], ok=False)       # useful k 2, 3; first q > 1 at k 4
    col.finish()
    s0 = col.solves[0]
    u_s, name, k_s = K.newton_start(s0)
    check("ruling 6: the Newton start = u_k of the LAST useful pass (k %s = 3, before the first q > 1; not a later "
          "pass, not the predictor): %s" % (k_s, name), NM.NEWTON_START == "last_useful" and k_s == 3 and
          name == "last useful iterate" and np.array_equal(u_s, np.zeros(4) + 3))
    check("ruling 6: 'predictor' rule (old ruling c) still selectable; no useful pass -> predictor",
          K.newton_start(s0, "predictor")[1] == "predictor" and
          K.newton_start(dict(s0, _uuse=None), "last_useful")[1] == "predictor")
    # Sanaa 10 Nov (supersedes ruling 2): no polish requirement; label = the converged Newton ROOT itself unless the
    # polish CONVERGED to 1e-12 (then the polished root); never a partially polished (stalled / accepted) map iterate
    xs = np.ones(3)
    s = dict(id=0, kind="full", status="diverged")

    def nw(_s):
        return xs, dict(converged=True, res=1e-13)

    def nw_nc(_s):                                    # a non-converged Newton that still hands back its last iterate
        return xs * 3.0, dict(converged=False, res=1e-6)

    def pol(status):                                  # the polish moves the iterate (0.5 u): distinguishable from u
        return lambda u: ((0.5 * u if status in ("converged", "stalled_accepted", "cap_accepted") else None),
                          dict(status=status, best=(1e-13 if status == "converged" else 2e-11), gap_over_nu=1e-12))
    sts = ("converged", "stalled_accepted", "cap_accepted", "stalled", "failed")
    rs = {st: K.solve_target(dict(s), lambda _s: (None, {}), nw, polish=pol(st)) for st in sts}
    check("10 Nov ruling: NEWTON_POLISH_REQUIRED is False", NM.NEWTON_POLISH_REQUIRED is False)
    check("10 Nov ruling: polish CONVERGED -> the polished root (route +fd_polish) (%s)" % rs["converged"][1]["route"],
          rs["converged"][1]["ok"] and np.array_equal(rs["converged"][0], 0.5 * xs) and
          rs["converged"][1]["route"] == "newton_exact+fd_polish")
    check("10 Nov ruling: polish not converged (stalled / cap accepted at 1e-11, stalled, failed) -> the Newton ROOT itself "
          "is kept, never the polish iterate (%s)" % {k: (v[1]["route"], None if v[0] is None else float(v[0][0]))
                                                       for k, v in rs.items()},
          all(rs[k][1]["ok"] and np.array_equal(rs[k][0], xs) and rs[k][1]["route"] == "newton_exact+newton_root" and
              rs[k][1]["map"] == "exact J.f" and "dropped_reason" not in rs[k][1] for k in sts[1:]))
    check("10 Nov ruling: the polish status and reached level are kept in the target info (%s)" % {
        k: (v[1]["polish"].get("status"), v[1]["polish"].get("best")) for k, v in rs.items()},
          all(rs[k][1]["polish"]["status"] == k and rs[k][1]["polish_gap_over_nu"] == 1e-12 for k in sts))
    u_np, i_np = K.solve_target(dict(s), lambda _s: (None, {}), nw, polish=None)
    check("10 Nov ruling: no polish available -> the converged Newton root (%s)" % i_np["route"],
          i_np["ok"] and np.array_equal(u_np, xs) and i_np["route"] == "newton_exact+newton_root")
    u_nc, i_nc = K.solve_target(dict(s), lambda _s: (None, {}), nw_nc, polish=pol("converged"))
    check("10 Nov ruling: Newton NOT converged -> no label, dropped with a reason (even if it returned an iterate): %s" %
          i_nc.get("dropped_reason"), u_nc is None and not i_nc["ok"] and "not converged" in i_nc["dropped_reason"])
    u_nb, i_nb = K.solve_target(dict(s), lambda _s: (None, {}), lambda _s: (None, dict(converged=False)),
                                polish=pol("converged"))
    check("10 Nov ruling: Newton found no root -> dropped", u_nb is None and not i_nb["ok"])
    cb = np.ones(3) * 1.1                            # continuation failed but had a best iterate: gap reported
    u_g, i_g = K.solve_target(dict(s, status="converged"), lambda _s: (None, dict(status="stalled", best=2e-11,
                                                                                    _best_u=cb)),
                              nw, polish=pol("stalled"), gap=lambda a, b: float(np.abs(a - b).max()))
    check("10 Nov ruling: continuation stalled -> Newton root, gap to the continuation's best iterate recorded (%s, %s)"
          % (i_g["route"], i_g.get("cont_gap_over_nu")),
          i_g["route"] == "newton_exact_after_continuation+newton_root" and abs(i_g["cont_gap_over_nu"] - 0.1) < 1e-12
          and "_best_u" not in i_g["cont"] and np.array_equal(u_g, xs))
    keep_req = NM.NEWTON_POLISH_REQUIRED
    NM.NEWTON_POLISH_REQUIRED = True
    try:
        r2 = {st: K.solve_target(dict(s), lambda _s: (None, {}), nw, polish=pol(st)) for st in sts}
    finally:
        NM.NEWTON_POLISH_REQUIRED = keep_req
    check("ruling 2 still selectable (NEWTON_POLISH_REQUIRED True): only a CONVERGED polish labels, else dropped",
          r2["converged"][1]["ok"] and all(r2[k][0] is None and "not polished" in r2[k][1]["dropped_reason"]
                                           for k in sts[1:]))
    # ruling 6 wired through run_step: the Newton solver receives the last useful iterate (pilot diag path)
    seen = []

    def spy(ts, ctx, key):
        seen.append((ctx.get("start_name"), ctx.get("start_k"), key))
        return K.newton_exact(ts, ctx, key)
    tmp = tempfile.mkdtemp(prefix="n2d3_r6_")
    try:
        dn, *_ = toy_step(tmp, newton_fn=spy)
        klu = {sv["id"]: sv["k_last_useful"] for sv in dn["solves"]}
        ok = bool(seen) and all(nm == "last useful iterate" and k_ is not None and k_ >= 2 and
                                k_ == klu[int(key.split("solve")[1][:3])] for nm, k_, key in seen)
        check("ruling 6 in run_step: every Newton call starts from its solve's last useful iterate (%s)" % seen, ok)
        rt = {k: v.get("route") for k, v in dn["targets"].items()}
        dr = [x for x in dn["dropped"] if "not polished" in str(x.get("reason"))]
        nr = [k for k, v in rt.items() if (v or "").endswith("+newton_root")]
        recs = [K.read_scalars(os.path.join(K.step_dir(tmp, dn["sample"]), f)) for f in dn["records"]]
        rn = [r for r in recs if str(r.get("target_route")).endswith("+newton_root")]
        check("10 Nov ruling end to end (toy, FD-map floor ~4e-11 cannot reach 1e-12): the Newton-routed solves are "
              "labelled by the converged Newton root (routes %s, newton_root records %d of %d, 'not polished' drops %d)" % (
                  rt, len(rn), len(recs), len(dr)),
              not dr and nr and rn and all((v or "").startswith("picard") or v.endswith("+fd_polish") or
                                           v.endswith("+newton_root") for v in rt.values()) and
              dn["n_records"] + dn["n_dropped"] == dn["kept"]["full"] + dn["kept"]["piece"])
        check("10 Nov ruling: every Newton-root record stores route, Newton residual (<= tol), polish status + level and "
              "the polish gap (%s)" % [(r.get("target_newton_res"), r.get("target_polish_status"),
                                        r.get("target_polish_best"), r.get("target_polish_gap_over_nu")) for r in rn[:2]],
              all(r.get("target_newton_converged") and r.get("target_newton_res") is not None and
                  r["target_newton_res"] <= r["target_newton_tol"] and r.get("target_polish_status") is not None and
                  r.get("target_polish_best") is not None and r.get("target_polish_status") != "converged" and
                  r.get("newton_polish_required") is False and "target_label" in r for r in rn))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def dynamic_split():
    """10 Nov: the dynamic re-split.  (a) next_case: the case with the largest todo seconds per (running + 1) worker;
    'none' when no todo is left.  (b) end to end through the REAL n2d3_sched.sh (bash) with fake workers that run
    n2d3_core.worker_loop (the production claim / finish) on a real queue_build queue: KH has 1 group, TGV 6 groups;
    P 3 started as KH 2 + TGV 1.  Checks: every group run exactly once, queue drained; once KH's todo is empty the freed
    slots start NEW TGV workers (> 1 TGV worker over the run); never more than P alive; worst rc propagated (one
    fake worker exits 3 -> SCHED_RC 3); the restart semantics (queue_build on a partly DONE plan) unchanged."""
    import json
    import time as _t
    tmp = tempfile.mkdtemp(prefix="n2d3_ds_")
    try:
        out = os.path.join(tmp, "out")
        rows = ([dict(sid="KHr_64__N100__s%03d" % i, case="KHr_64", N=100, c0=10.0 + i, map_full=0, map_tot=2)
                 for i in range(2)] +
                [dict(sid="TGVL_64__N020__s%03d" % i, case="TGVL_64", N=20, c0=100.0 * i, map_full=1, map_tot=10)
                 for i in range(6)])
        qd = os.path.join(out, "queue_reduced")
        groups = K.queue_build(qd, rows, out, log=lambda m: None)
        nk = sum(1 for g in groups if g["case"] == "KHr_64")
        nt = sum(1 for g in groups if g["case"] == "TGVL_64")
        c1 = K.next_case(qd, {"KHr_64": 0, "TGVL_64": 0})
        c2 = K.next_case(qd, {"KHr_64": 0, "TGVL_64": 50})
        check("dynamic split (a): next_case picks the most todo seconds per worker (%s; with 50 TGV workers %s); "
              "KH %d group(s), TGV %d" % (c1, c2, nk, nt), c1 == "TGVL_64" and c2 == "KHr_64" and nk == 1 and nt == 6)
        os.makedirs(os.path.join(out, "log"), exist_ok=True)
        ran = os.path.join(tmp, "ran.txt")
        alive = os.path.join(tmp, "alive")
        os.makedirs(alive)
        fake = os.path.join(tmp, "fake_worker.py")
        with open(fake, "w") as fh:
            fh.write("import os, sys, time\nsys.path.insert(0, %r)\nimport n2d3_core as K\n"
                     "qd, case, wid, ran, alive = sys.argv[1:6]\n"
                     "open(os.path.join(alive, wid), 'w').close()\n"
                     "def rg(g):\n    n = len(os.listdir(alive))\n"
                     "    open(ran, 'a').write('%%s %%s %%s %%d\\n' %% (wid, case, g['gid'], n))\n"
                     "    time.sleep(1.5 if case == 'TGVL_64' else 0.3)\n    return 0\n"
                     "rc = K.worker_loop(qd, case, wid, rg, log=lambda m: None)\n"
                     "os.remove(os.path.join(alive, wid))\n"
                     "sys.exit(3 if wid == 't4' else rc)\n" % HERE)
        py = sys.executable.replace("\\", "/")
        sh = ("set -u; PIDS=''; export N2D3_OUT='%s' N2D3_SCHED_POLL=0.3\n"
              "n2d3_launch() { '%s' -B '%s' '%s' \"$1\" \"$2\" '%s' '%s' & }\n"
              "n2d3_nextcase() { '%s' -B '%s' nextcase --which reduced --running \"$1\" | tail -1; }\n"
              "source '%s'\nn2d3_schedule 3 3 1\necho \"SCHED_RC=$SCHED_RC STARTED=$SCHED_STARTED\"\n") % (
            out.replace("\\", "/"), py, fake.replace("\\", "/"), qd.replace("\\", "/"), ran.replace("\\", "/"),
            alive.replace("\\", "/"), py, os.path.join(HERE, "n2d3.py").replace("\\", "/"),
            os.path.join(HERE, "n2d3_sched.sh").replace("\\", "/"))
        t0 = _t.time()
        gb = "C:/Program Files/Git/bin/bash.exe"           # Windows: Git Bash, not the WSL bash.exe
        r = subprocess.run([gb if os.name == "nt" and os.path.exists(gb) else "bash", "-c", sh], capture_output=True,
                           text=True, timeout=300)
        if r.returncode != 0 or "SCHED_RC" not in r.stdout:
            print(r.stdout[-2000:], r.stderr[-2000:])
        lines = [ln.split() for ln in open(ran).read().splitlines()] if os.path.exists(ran) else []
        gids = [ln[2] for ln in lines]
        tw = sorted(set(ln[0] for ln in lines if ln[1] == "TGVL_64"))
        mx = max([int(ln[3]) for ln in lines] or [0])
        _td, cl, fi = K.queue_dirs(qd)
        left = [f for c in ("KHr_64", "TGVL_64") for f in os.listdir(K.queue_dirs(qd, c)[0])]
        check("dynamic split (b): real n2d3_sched.sh, P 3 asked as KH 3 + TGV 1 (initial starts capped at P): %d group runs, %d distinct of %d; TGV "
              "workers over the run %s (> 1: freed KH slots re-split to TGV); max alive %d <= 3; todo left %d, claimed "
              "%d, finished %d; %s (%.1f s)" % (len(gids), len(set(gids)), len(groups), tw, mx, len(left),
                                               len(os.listdir(cl)), len(os.listdir(fi)), r.stdout.strip().splitlines()[-1:],
                                               _t.time() - t0),
              sorted(gids) == sorted(g["gid"] for g in groups) and len(tw) > 1 and mx <= 3 and not left and
              not os.listdir(cl) and len(os.listdir(fi)) == len(groups) and "SCHED_RC=3" in r.stdout)
        # restart semantics unchanged: a rebuild skips DONE samples and drops stale claims
        os.makedirs(K.step_dir(out, rows[2]["sid"]), exist_ok=True)
        with open(os.path.join(K.step_dir(out, rows[2]["sid"]), "DONE.json"), "w") as fh:
            json.dump({}, fh)
        g2 = K.queue_build(qd, rows, out, log=lambda m: None)
        check("dynamic split (c): a restart rebuild skips the DONE sample and leaves no stale claim",
              all(rows[2]["sid"] not in g["sids"] for g in g2) and not os.listdir(K.queue_dirs(qd)[1]) and
              sum(len(g["sids"]) for g in g2) == len(rows) - 1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def restart_toy():
    """the restart test's toy lane (n2d3_restart_test.lane, in-process) must yield MORE records than its kill triggers
    (phase A kills after 13, D2 after 3), else the kills never fire and phases R / A / C / D2 fail (dry run 28557066:
    ruling 2 dropped every toy solve -> 0 records); and the lane must leave the production polish ruling switched on"""
    import json
    import n2d3_restart_test as RT
    tmp = tempfile.mkdtemp(prefix="n2d3_rt_")
    try:
        keep = NM.NEWTON_POLISH_REQUIRED
        rc = RT.lane(tmp)
        n = sum(json.load(open(os.path.join(K.step_dir(tmp, p["sid"]), "DONE.json")))["n_records"] for p in RT.PLAN)
        check("restart-test toy lane: rc %d, %d records > 13 (the phase-A kill trigger); polish ruling restored (%s)" % (
            rc, n, NM.NEWTON_POLISH_REQUIRED), rc == 0 and n > 13 and NM.NEWTON_POLISH_REQUIRED is keep)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    identity()
    events()
    collector()
    targets()
    newton_direct()
    features()
    plan()
    rulings()
    restart_toy()
    dynamic_split()
    tmp, root = one_step()
    try:
        trainer(root)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    n_ok = sum(1 for _n, v in OK if v)
    print("test_n2d3: %d / %d OK" % (n_ok, len(OK)))
    sys.exit(0 if n_ok == len(OK) else 1)
