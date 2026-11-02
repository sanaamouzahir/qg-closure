"""test_a3c.py -- laptop tests of the 3-D ARK3 comparator job (spec experiments/S5_3d/spec/ARK3_COMPARATOR_3D_spec.md v2,
section 3): tiny toys (ml3d/toy3d 4^3) and the 16^3 laptop wiring case TGV16 against the REAL modules (rhem3, march3,
ark3, rk3, s5_run, nnj, ft3d, c3d, c3d_report, fbs, ml3d/g7 nets); no stub.  Every artefact goes to one temporary folder
under %TEMP%/claude, deleted at the end (its content is listed).

    <jax venv python> -B experiments/S5_3d/ark3_comparator/code/test_a3c.py
(1) plan: the pre-registered ladders start at 1 h_RK3 and hold EVERY Picard rung of the full-T job; part B / C cells = the
    8 high-q cells; the RK3 probe rungs.
(2) switches off => BYTE-IDENTICAL to e358c11c: a toy march with sub-step fallbacks (net in the loop, recorder on) with
    e358c11c's rhem3.py (git show) and this rhem3.py (default, explicit 'ramp' / 'substep_1d', piece log ON): every state
    bit for bit, every step record, ledger, counters; c3d.completed_step default output = explicit defaults.
(3) halves acts: fallback pieces dt/2 + dt/2 at depth 0 (a failed piece -> two halves, the other untouched); the piece
    log records size, depth, passes, rates, net passes, rule, ledger, wall; the ramp's pieces 1/16 .. 1/2; the
    'rate_gt1' rule is a valid named choice and its rejections are recorded by name.
(4) NaN safety: a NaN net with halves + net in the pieces: corrections set to 0 and counted, states finite, no crash.
(5) FRESH-PROCESS stages (each stage its own interpreter, JAX_ENABLE_X64 unset, as the job runs): the old-pipeline
    stand-in (c3d select + measure on the toy = job 27483236; ft3d run on TGV16 = job 27564772), then a3c fullt ark3 +
    rk3probe (TGV16), a3c perstep and a3c halves (toy), each asserting float64 in its records; pairing with the stand-in
    step by step; resume skips; the ARK3 gate refuses without --allow-ark3 and inside Slurm without C3D_ARK3_RULED.
(6) report (no jax): every table, the all-columns csv, NOT_RECORDED, PNG + CAPTIONS.md per folder, equal-error text
    outside the measured range, a NaN row does not crash; eq_cost never extrapolates.
(7) the sha gates of a3c.slurm match the files (a3c_stamp --check)."""
import hashlib
import importlib.util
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
for _d in (SI, os.path.join(S5, "code"), os.path.join(S5, "nn12_job", "code"), os.path.join(S5, "cost_like_1d", "code"),
           os.path.join(S5, "fullT_group_meeting_plots_3d", "code"), os.path.join(S5, "fallback_study", "code"), HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
sys.dont_write_bytecode = True
_MAINEXP = os.environ.get("C3D_MAIN_EXPERIMENTS", os.path.join(
    "C:" + os.sep, "Users", "mouza", "Downloads", "qg-closure", "Stable_implicit_ML_augmented_time_integration_scheme",
    "experiments"))
os.environ.setdefault("S5_EXPERIMENTS", _MAINEXP)
os.environ.setdefault("INTEGRATORS_EXPERIMENTS", _MAINEXP)
import numpy as np  # noqa: E402

import a3c as A  # noqa: E402
import c3d as C  # noqa: E402
import nnj  # noqa: E402,F401  (asserts jax is not yet imported: imported here, before __main__ enables x64)

BASE = "e358c11c"
TOY = {"N": 4, "M": [6.0], "Nt": 5, "kappa0": 0.05}       # the fallback study's toy: falls back, multi-pass sub-steps
TMP = tempfile.mkdtemp(prefix="a3c_test_", dir=os.path.join(tempfile.gettempdir(), "claude"))
CELL = "toy:toyA:0"


def toy_cx():
    os.environ["C3D_TOY"] = json.dumps(TOY)
    cx = C.context(CELL, None)
    cx["cell"] = CELL
    return cx


def toy_net(nan=False):
    from ml3d.g7 import models as Mo
    d = os.path.join(TMP, "models", "n2_toy_%s" % ("nan" if nan else "ok"))
    if os.path.isdir(d):
        return d
    net = Mo.build("N2", "dil2t", 23, 5, form="sep", name="n2_toy")
    consts = [[-2.2300746529412754, 1.301324179513963, 0.13735315277486473, -0.46999426802396826],
              [0.5819412996412253, 0.389915467272832, 0.5015522498529458, 0.5597939229268585]]
    net.set_params([((W * float("nan")) if nan else (W * 1e-1), b * 0.0) for W, b in net.params])
    Mo.save_net(d, net, dict(variant="picard", complete=True, features_version="A-N.2-g7port-3d", consts=consts, loop=0))
    return d


def sha_of(d):
    return hashlib.sha256(open(os.path.join(d, "weights.pkl"), "rb").read()).hexdigest()


def old_rhem3():
    rel = "Stable_implicit_ML_augmented_time_integration_scheme/integrators/scheme/rhem3.py"
    top = subprocess.check_output(["git", "-C", SI, "rev-parse", "--show-toplevel"], text=True).strip()
    src = subprocess.check_output(["git", "-C", top, "show", "%s:%s" % (BASE, rel)])
    sd = os.path.join(TMP, "e358", "scheme")
    os.makedirs(sd, exist_ok=True)
    shutil.copytree(os.path.join(SI, "integrators", "weights"), os.path.join(TMP, "e358", "weights"))
    p = os.path.join(sd, "rhem3_e358.py")
    with open(p, "wb") as fh:
        fh.write(src)
    spec = importlib.util.spec_from_file_location("rhem3_e358", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m, hashlib.sha256(src).hexdigest()


def march(cx, sch, logs=True):
    out = []
    if logs:
        sch.sub_log = []
    res = C.march_with(cx, sch, C.Grab(sel=()), lambda i, S, S2, r, a: out.append((np.asarray(S2["u"]).copy(), r)))
    return res, out


def strip(r):
    return {k: v for k, v in r.items() if "wall" not in k and "time" not in k}


def same_rec(a, b):
    return json.dumps(C.jsonable(strip(a)), sort_keys=True, default=str) == json.dumps(C.jsonable(strip(b)),
                                                                                       sort_keys=True, default=str)


def _fb(steps):
    return [j for j, (_, r) in enumerate(steps) if r.get("kind") == "three_step_substep_fallback"]


# ------------------------------------------------------------------------------------------------ (1)
def test_plan():
    import nnj as NJ
    import ft3d as F
    for c in A.A_CASES:
        pic = [float(m) for m in (F.HOT_M if c == "HOT_64" else NJ.EVAL_M[c])]
        lad = [float(m) for m in A.A_FIXED[c]]
        assert lad[0] == 1.0 and lad == sorted(lad), (c, lad)
        assert all(m in lad for m in pic), (c, pic, lad)
        assert min(A.A_EXT[c]) > max(pic) and A.A_EXT[c] == sorted(A.A_EXT[c]), c
        assert max(A.A_EXT[c]) <= F.ladder(c)[2], c                 # N_t >= 1
    assert A.B_CELLS == tuple(x["cell"] for x in C.HQ_CELLS) and len(A.B_CELLS) == 8
    assert set(A.RK3_PROBE) == {"H1_64", "Q1a_64", "HOT_64"} and all(v == [2.5, 3, 4, 6] for v in A.RK3_PROBE.values())
    assert A.main(["plan"]) == 0
    print("(1) plan: ladders from 1 h_RK3 hold every Picard rung, extensions beyond (N_t >= 1); 8 high-q cells; RK3 probe")


# ------------------------------------------------------------------------------------------------ (2)
def test_off_identical():
    from ml3d.g7 import models as Mo
    R3o, sh = old_rhem3()
    net = Mo.load_net(toy_net())
    cx = toy_cx()
    so = R3o.RHEM3(cx["prob"], fields=cx["fields"], pass_net=net, rules="g7")
    ro, A0 = march(cx, so)
    fb = _fb(A0)
    assert fb, "the toy must fall back (else the test proves nothing)"
    subl = {}
    for lab, kw, plog in (("default", {}, False), ("explicit defaults", {"fallback_schedule": "ramp", "piece_reject":
                                                                           "substep_1d", "substep_net": "off"}, False),
                          ("default + piece log on", {}, True)):
        cx = toy_cx()
        from integrators.scheme import rhem3 as R3
        s = R3.RHEM3(cx["prob"], fields=cx["fields"], pass_net=net, rules="g7", **kw)
        if plog:
            s.piece_log = []
        rn, B = march(cx, s)
        assert ro["status"] == rn["status"] and len(A0) == len(B), lab
        for (ua, ra), (ub, rb) in zip(A0, B):
            assert np.array_equal(ua, ub), lab
            assert same_rec(ra, rb), lab
        assert so.cnt.d == s.cnt.d, lab
        assert so.led.snapshot() == s.led.snapshot(), lab
        subl[lab] = [dict(x) for x in s.sub_log]          # e358c11c has no sub_log (6e6a7660 added it): new vs new
        if plog:
            assert s.piece_log and all(p["schedule"] == "ramp" for p in s.piece_log), lab
    assert subl["default"] == subl["explicit defaults"] == subl["default + piece log on"] and subl["default"]
    # completed_step: default = explicit defaults (pieces only added on request)
    sch = C.make_scheme(toy_cx(), net)
    cx = toy_cx()
    sch = C.make_scheme(cx, net)
    box = {"S": []}
    s0 = sch.step

    def hook(S, dt, tight=False):
        box["S"].append((S, C.hidden_of(sch)))
        return s0(S, dt, tight=tight)
    sch.step = hook
    C.march_with(cx, sch, C.Grab(sel=()), lambda *a: None)
    S, hid = box["S"][-1]
    keep = C.REPLAY_REPS
    C.REPLAY_REPS = 1
    try:
        a = C.completed_step(cx, net, S, float(cx["dt"]), hid, None, None, cx["prob"].norm, cx["prob"].norm)
        b = C.completed_step(cx, net, S, float(cx["dt"]), hid, None, None, cx["prob"].norm, cx["prob"].norm,
                             fallback_schedule="ramp", pieces=False, substep_net="off")
    finally:
        C.REPLAY_REPS = keep
    nz = lambda d: {k: v for k, v in d.items() if "wall" not in k and k != "compile_s"}   # noqa: E731
    assert json.dumps(C.jsonable(nz(a)), sort_keys=True) == json.dumps(C.jsonable(nz(b)), sort_keys=True)
    assert "pieces" not in a
    print("(2) switches off = e358c11c byte for byte (rhem3 at %s sha %s): %d steps (%d fell back): states, records, "
          "ledger, counters, sub-step log equal (default, explicit defaults, piece log on); completed_step default = "
          "explicit" % (BASE, sh[:12], len(A0), len(fb)))


# ------------------------------------------------------------------------------------------------ (3)
def test_halves_acts():
    from ml3d.g7 import models as Mo
    from integrators.scheme import rhem3 as R3
    net = Mo.load_net(toy_net())
    out = {}
    for lab, kw in (("ramp", {}), ("halves", {"fallback_schedule": "halves"}),
                    ("halves_subnet", {"fallback_schedule": "halves", "substep_net": "on"}),
                    ("halves_rate_gt1", {"fallback_schedule": "halves", "piece_reject": "rate_gt1"})):
        cx = toy_cx()
        s = R3.RHEM3(cx["prob"], fields=cx["fields"], pass_net=net, rules="g7", **kw)
        s.piece_log = []
        res, B = march(cx, s)
        out[lab] = (res, B, s)
    _, Br, sr = out["ramp"]
    fbr = _fb(Br)
    top = [round(p["h"] / float(toy_cx()["dt"]), 12) for p in sr.piece_log if p["depth"] == 0]
    assert top[:5] == [1 / 16, 1 / 16, 1 / 8, 1 / 4, 1 / 2], top[:5]
    for lab in ("halves", "halves_subnet", "halves_rate_gt1"):
        res, B, s = out[lab]
        fb = _fb(B)
        assert fb == fbr[:len(fb)] and fb, (lab, fb, fbr)
        for j in range(fb[0]):
            assert np.array_equal(Br[j][0], B[j][0]), lab           # before the first fallback nothing differs
        dt = float(toy_cx()["dt"])
        d0 = [p for p in s.piece_log if p["depth"] == 0]
        assert all(abs(p["h"] / dt - 0.5) < 1e-12 for p in d0), (lab, [p["h"] / dt for p in d0])
        for p in s.piece_log:
            assert {"h", "t0", "depth", "npass", "rates", "n_net", "net_passes", "ok", "rule", "ledger", "wall_s",
                    "rule_set", "map"} <= set(p), sorted(p)
            assert (p["rule"] is None) == bool(p["ok"]), p
            assert len(p["net_passes"]) == p["n_net"] and all(k >= 1 for k in p["net_passes"]), p
            assert p["ledger"], "a piece with no counted work"
            assert p["rule"] in (None,) + tuple(R3.PIECE_RULE_WORDS), p["rule"]
            # a failed piece at depth d is followed by its two halves at depth d + 1
        for k, p in enumerate(s.piece_log):
            if not p["ok"] and p["depth"] < 4:
                ch = [q for q in s.piece_log[k + 1:] if q["depth"] == p["depth"] + 1][:2]
                assert len(ch) == 2 and all(abs(q["h"] - p["h"] / 2) < 1e-15 for q in ch), (lab, p, ch)
        assert all("fallback_schedule" in B[j][1] for j in fb)
        assert all(np.all(np.isfinite(u)) for u, _ in B)
    nnet = sum(p["n_net"] for p in out["halves_subnet"][2].piece_log)
    rules = {}
    for p in out["halves_rate_gt1"][2].piece_log:
        if p["rule"]:
            rules[p["rule"]] = rules.get(p["rule"], 0) + 1
    print("(3) halves: depth-0 pieces dt/2 + dt/2 on %d fallback step(s), ramp 1/16..1/2; halving children correct; piece "
          "records complete; net in the halves: %d net passes; rate_gt1 rejections by rule %s" % (
              len(_fb(out["halves"][1])), nnet, rules or "none on this toy"))


def test_halves_sequences():
    """arm 4 (halves + NN2 in the pieces): the piece sequence of the first fallback step, with chosen piece solves made
    to fail (an injected _OneStepFail BEFORE the real solve of exactly that (start, size) piece of that step; every
    other piece is the real solve): (i) none fails -> [1/2, 1/2]; (ii) the first half fails once -> [1/4, 1/4, 1/2];
    (iii) the second half fails, then its second quarter -> [1/2, 1/4, 1/8, 1/8].  No ramp piece anywhere."""
    from ml3d.g7 import models as Mo
    from integrators.scheme import rhem3 as R3
    net = Mo.load_net(toy_net())
    res = {}
    for lab, fails, want in (("(i) no piece fails", (), [0.5, 0.5]),
                             ("(ii) first half fails once", ((0.0, 0.5),), [0.25, 0.25, 0.5]),
                             ("(iii) second half fails twice", ((0.5, 0.5), (0.75, 0.25)), [0.5, 0.25, 0.125, 0.125])):
        cx = toy_cx()
        s = R3.RHEM3(cx["prob"], fields=cx["fields"], pass_net=net, rules="g7", fallback_schedule="halves",
                     substep_net="on")
        s.piece_log = []
        dt = float(cx["dt"])
        box = {"t": None, "n_fb": 0, "mark": None}
        real_step, real_solve = s._step_1d, s._onestep_1d_solve

        def step_1d(S, dt_, s0, l0, t0w):
            box["t"] = float(S["t"])
            return real_step(S, dt_, s0, l0, t0w)

        def solve(u0, t0, h):
            if s._subnet_live and box["mark"] is None:  # the first fallback step: its pieces start here
                box["mark"] = (box["t"], len(s.piece_log))
            if s._subnet_live and box["mark"][0] == box["t"]:
                key = (round((float(t0) - box["t"]) / dt, 9), round(float(h) / dt, 9))
                if key in fails:
                    raise R3._OneStepFail("test: injected rejection of piece %s" % (key,))
            return real_solve(u0, t0, h)
        s._step_1d, s._onestep_1d_solve = step_1d, solve
        march(cx, s)
        assert box["mark"] is not None, "no fallback on the toy"
        t1 = box["mark"][0]
        ps = [p for p in s.piece_log[box["mark"][1]:] if abs(p["t0"] - t1) < 1.0001 * dt and p["t0"] < t1 + dt - 1e-15]
        seq = [round(p["h"] / dt, 9) for p in ps if p["ok"]]
        seq = seq[:len(want)]
        assert seq == want, (lab, seq, want)
        assert all(p["schedule"] == "halves" for p in ps)
        res[lab] = (seq, [(round(p["h"] / dt, 4), p["depth"], p["npass"], p["net_passes"],
                           [round(g[1], 3) for g in p.get("gate", [])]) for p in ps if p["ok"]][:len(want)])
    for lab, (seq, det) in res.items():
        print("(3b) %s: pieces %s; (size, depth, passes, net passes, gate q per pass) %s" % (lab, seq, det))


def test_hooks_and_starts():
    """the two hooks act when overridden (the defaults are the bit-identical path, test (2)); S1 / S2 build their
    candidate on piece 1 / piece 2 only, judged by the guard, recorded"""
    from ml3d.g7 import models as Mo
    from integrators.scheme import rhem3 as R3
    net = Mo.load_net(toy_net())
    cx = toy_cx()
    s = R3.RHEM3(cx["prob"], fields=cx["fields"], pass_net=net, rules="g7", fallback_schedule="halves", substep_net="on")
    s.piece_log = []
    s._piece_net_history = lambda u0, t0, h: (None, None, 0.0, False, True)
    march(cx, s)
    p0 = [p for p in s.piece_log if 0 in p["net_passes"]]
    assert p0, "the overridden pass-0 hook changed nothing"
    cx = toy_cx()
    s2 = R3.RHEM3(cx["prob"], fields=cx["fields"], pass_net=net, rules="g7", fallback_schedule="halves")
    s2.piece_log = []
    s2._piece_initial_iterate = lambda u0, t0, h, uP0: u0
    march(cx, s2)
    assert s2.piece_log and all(not p["start"] for p in s2.piece_log)     # the override ran instead of the default
    out = {}
    for ps in ("uq_half", "hermite3"):
        cx = toy_cx()
        s3 = R3.RHEM3(cx["prob"], fields=cx["fields"], pass_net=net, rules="g7", fallback_schedule="halves",
                      substep_net="on", piece_start=ps)
        s3.piece_log = []
        march(cx, s3)
        dt = float(cx["dt"])
        judged = [p for p in s3.piece_log if "guard_fallback" in (p.get("start") or {})]
        assert judged, (ps, [p.get("start") for p in s3.piece_log])
        for p in judged:
            assert p["depth"] == 0 and abs(p["h"] / dt - 0.5) < 1e-12, p
        out[ps] = sorted({p["start"]["start"] for p in judged})
    print("(3c) hooks: the pass-0 override makes the net act on pass 0 in %d piece(s); the initial-iterate override is "
          "used; S1 / S2 candidates built on their piece only and judged by the guard: %s" % (len(p0), out))


# ------------------------------------------------------------------------------------------------ (4)
def test_nan_net():
    from ml3d.g7 import models as Mo
    from integrators.scheme import rhem3 as R3
    net = Mo.load_net(toy_net(nan=True))
    cx = toy_cx()
    s = R3.RHEM3(cx["prob"], fields=cx["fields"], pass_net=net, rules="g7", fallback_schedule="halves",
                 substep_net="on")
    s.piece_log = []
    res, B = march(cx, s)
    assert s.subnet["n_nonfinite"] > 0 and s.subnet["n_pass"] == 0, s.subnet
    assert all(np.all(np.isfinite(u)) for u, _ in B) and res["status"] == "ok"
    cx = toy_cx()
    s2 = R3.RHEM3(cx["prob"], fields=cx["fields"], pass_net=net, rules="g7", fallback_schedule="halves")
    _, B2 = march(cx, s2)
    assert all(np.array_equal(a[0], b[0]) for a, b in zip(B, B2))
    print("(4) NaN net, halves + net in the pieces: %d non-finite corrections -> 0, counted; states = net-off halves bit "
          "for bit; finite, status ok" % s.subnet["n_nonfinite"])


# ------------------------------------------------------------------------------------------------ (5)
def fresh(args, env_extra=None):
    """one stage in its own interpreter, JAX_ENABLE_X64 unset (as the job runs)"""
    env = {k: v for k, v in os.environ.items() if k != "JAX_ENABLE_X64"}
    env.update(env_extra or {})
    p = subprocess.run([sys.executable, "-B"] + args, capture_output=True, text=True, env=env)
    return p.returncode, p.stdout, p.stderr


def _toy_prices(n):
    P = {"f": 1e-3, "jv": 2e-3, "hv": 4e-3, "L_apply": 5e-4, "L_form[3d]": 1e-3, "solve_r": 1e-4, "solve_c": 2e-4,
         "gmres_it_r": 5e-4, "gmres_it_c": 1e-3, "solve_setup_r": 1e-4, "solve_setup_c": 2e-4, "kappa": 3e-4,
         "speed": 3e-4, "admissible": 1e-5, "dL_apply": 2e-3, "feat[pass_channels_g7]": 7e-3, "nn[n2_toy]": 9e-3}
    for kind in ("axpy", "scale", "vop", "norm", "dot"):
        for div in (1, 2, 4, 8):
            P["%s[n=%d]" % (kind, n // div)] = 1e-5 + (n // div) * 1e-8
    return P


STAGE = {}


def test_fresh_stages():
    old, new, oldf = os.path.join(TMP, "old"), os.path.join(TMP, "new"), os.path.join(TMP, "oldf")
    nd = toy_net()
    sha = sha_of(nd)
    A3C = os.path.join(HERE, "a3c.py")
    env = {"C3D_TOY": json.dumps(TOY), "A3C_TEST_REPS": "1"}   # laptop: 1 timing repeat (refused in Slurm)
    # the old-pipeline stand-ins: job 27483236 (c3d select + measure, toy), job 27564772 (ft3d run, TGV16)
    smoke = os.path.join(TMP, "c3d_standin.py")
    with open(smoke, "w") as fh:
        fh.write("import sys, os\nsys.path[:0] = %r\nimport c3d as C\nC.PICARD_PASSES, C.WALL_REPS, C.NEWTON_REPS, "
                 "C.REPLAY_REPS = 12, 1, 1, 1\nassert C.main(['select', '--out', %r, '--cell', %r]) == 0\n"
                 "rc = C.main(['measure', '--out', %r, '--cell', %r, '--arm', 'picard_loop1', '--net', %r, '--force', "
                 "'--all-steps'])\nsys.exit(0 if rc in (0, 1) else rc)\n" % (
                     [SI, os.path.join(S5, "code"), os.path.join(S5, "cost_like_1d", "code")], old, CELL, old, CELL, nd))
    rc, so, se = fresh([smoke], env)
    assert rc == 0, se[-3000:]
    rc, so, se = fresh([os.path.join(S5, "fullT_group_meeting_plots_3d", "code", "ft3d.py"), "run", "--out", oldf,
                        "--case", "TGV16", "--Ms", "3,6", "--cend", "24", "--arms", "plain_picard,rk3", "--repeats", "1"])
    assert rc == 0, se[-3000:]
    # the gate
    rc, _, se = fresh([A3C, "perstep", "--out", new, "--old", old, "--cell", CELL, "--net", nd, "--expect-sha", sha], env)
    assert rc == 2 and "allow-ark3" in se, se[-500:]
    rc, _, se = fresh([A3C, "perstep", "--out", new, "--old", old, "--cell", CELL, "--net", nd, "--expect-sha", sha,
                       "--allow-ark3"], dict({k: v for k, v in env.items() if k != "A3C_TEST_REPS"}, SLURM_JOB_ID="1"))
    assert rc == 2 and "C3D_ARK3_RULED" in se, se[-500:]
    rc, _, se = fresh([A3C, "plan"], dict(env, SLURM_JOB_ID="1"))       # the test switch is refused inside Slurm
    assert rc != 0 and "A3C_TEST_REPS" in se, se[-500:]
    # part A (TGV16, own small ladder; the extension rule with a Picard maximum from the stand-in rows)
    rc, so, se = fresh([A3C, "fullt", "--out", new, "--case", "TGV16", "--method", "ark3", "--Ms", "1,3", "--ext", "6,12",
                        "--cend", "24", "--old-fullt", oldf, "--repeats", "1", "--allow-ark3"])
    assert rc == 0, (so[-2000:], se[-3000:])
    rc, so, se = fresh([A3C, "fullt", "--out", new, "--case", "TGV16", "--method", "rk3probe", "--Ms", "2.5,6",
                        "--cend", "24", "--repeats", "1"])
    assert rc == 0, se[-3000:]
    lad = json.load(open(os.path.join(new, "json", A.CAMPAIGN, "fullt", "ladders", "TGV16.json")))
    assert lad["complete"] and lad["stop"] and set(lad["bracketed"]) == {"rel_l2", "scheme_norm"}, lad
    for f in ("ark3", "rk3_probe"):
        for p in os.listdir(os.path.join(new, "json", A.CAMPAIGN, "fullt", f)):
            if p.endswith(".attempts.json"):
                continue
            r = json.load(open(os.path.join(new, "json", A.CAMPAIGN, "fullt", f, p)))
            assert r["dtype"] == "float64" and r["x64"] is True and not p.endswith(".error.json"), (p, r.get("error"))
            if r.get("stable"):
                assert math.isfinite(r["err_T_rel_l2"]) and math.isfinite(r["err_T_scheme_norm"]), p
            else:
                assert r["blowup"] != "none", p
    # part B and C (toy)
    for cmd, extra in (("perstep", ["--allow-ark3"]), ("halves", [])):
        rc, so, se = fresh([A3C, cmd, "--out", new, "--old", old, "--cell", CELL, "--net", nd, "--expect-sha", sha] +
                           extra, env)
        assert rc == 0, (cmd, so[-3000:], se[-3000:])
        m = C.load(os.path.join(new, "json", A.CAMPAIGN, cmd, "march", "toy__toyA__0.json"))
        assert m["complete"] and m["paired_with_27483236"] is True and m["dtype"] == "float64", (cmd, m.get("errors"))
        rc, so, _ = fresh([A3C, cmd, "--out", new, "--old", old, "--cell", CELL, "--net", nd, "--expect-sha", sha] +
                          extra, env)
        assert rc == 0 and "SKIP" in so, (cmd, so[-500:])               # resume
    nform = m["n_formula_planned"]
    for i in range(nform):
        b = C.load(A.b_item_path(new, CELL, i))
        assert [r["n_sub"] for r in b["competitors"]] == list(A.B_SUBS) and b["pairing"]["paired"], b["pairing"]
        for arm in A.C_ARMS:
            it = C.load(A.c_item_path(new, arm, CELL, i))
            if arm in A.PAIR_WITH:
                assert it["pairing"]["paired"], (arm, i, it["pairing"])
            for p in it["completed"].get("pieces") or []:
                assert "u_end" not in p and (p["e_ref"] is None) == (not p["ok"]), p
                assert p["wall_n"] == 1, p                              # every extra piece-wall replay matched (1 rep)
                assert len(p["d"]) == p["npass"] and len(p["D"]) == p["npass"], p
            if arm == "nn2_halves_subnet":
                for p in it["completed"].get("pieces") or []:
                    dg = p["diag"]
                    assert dg["status"] == "ok", dg
                    if dg["root"]["converged"]:
                        assert abs(dg["rho"]["auto"] - 1.0) < 1e-12 and "uq" in dg["rho"], dg
            if arm in A.S_ARMS:
                for p in it["completed"].get("pieces") or []:
                    st = p.get("start") or {}
                    want = {"nn2_halves_subnet_S1": 0.0, "nn2_halves_subnet_S2": 0.5}[arm]
                    if p["depth"] == 0 and abs((p["t0"] - it["t"]) / it["dt"] - want) < 1e-9:
                        assert "guard_fallback" in st, (arm, st)      # the candidate was built and judged
                    else:
                        assert "guard_fallback" not in st, (arm, st)
    STAGE.update(old=old, new=new, oldf=oldf, nform=nform, ladder=lad)
    print("(5) fresh-process stages (JAX_ENABLE_X64 unset): stand-ins, fullt ark3 (ladder %s, extension %s, stop: %s) "
          "+ rk3probe on TGV16, perstep + halves on the toy: float64 everywhere, paired with the stand-in at every step "
          "(%d), resume skips, the ARK3 gate refuses" % (lad["fixed"], lad["extension_run"], lad["stop"][:60], nform))


# ------------------------------------------------------------------------------------------------ (6)
def write_tgv16_prices(oldf):
    import glob
    from integrators.tools import cost3d as CO, ledger3d as LG
    keys, dev = set(), None
    for p in glob.glob(os.path.join(oldf, "json", "cells", "*", "*.json")) + glob.glob(
            os.path.join(STAGE["new"], "json", A.CAMPAIGN, "fullt", "*", "*.json")):
        r = json.load(open(p))
        if "ledger" in r or "ledger_by_comp" in r:
            keys |= {k for (_c, k), n in CO.counts_of(r).items() if n}
            dev = r.get("device") or dev
    n = 5 * 16 ** 3
    P = {k: 1e-4 for k in keys if k not in LG.INFO_KEYS}
    P["f"] = 1e-3
    for d in (1, 2, 4, 8):
        P[LG.vkey("axpy", n // d)] = 1e-6 + 1e-9 * (n // d)
    path = LG.price_table_path(os.path.join(oldf, "prices", C.CAMPAIGN), "TGV16", 16, dev)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    import csv
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "median_s", "gpu"])
        w.writeheader()
        for k, v in sorted(P.items()):
            w.writerow(dict(key=k, median_s=v, gpu=dev))


def test_report():
    import a3c_report as RP
    new, old, oldf = STAGE["new"], STAGE["old"], STAGE["oldf"]
    write_tgv16_prices(oldf)
    # a NaN / blown-up ARK3 row beside the real ones
    src = os.path.join(new, "json", A.CAMPAIGN, "fullt", "ark3")
    p0 = sorted(x for x in os.listdir(src) if x.endswith(".json") and not x.endswith((".attempts.json",
                                                                                      ".error.json")))[0]
    j = json.load(open(os.path.join(src, p0)))
    j.update(M=99.0, dt=99.0 * j["h_rk3"], status="nonfinite", err_T=float("nan"), err_T_rel_l2=float("nan"),
             err_T_scheme_norm=float("nan"), finite_end=False, stable=False, blowup="run status nonfinite")
    A.wjson(os.path.join(src, "TGV16_M99.json"), j)
    # the report's case scope is the 5 full-T cases: TGV16 rows are tabled under their own name
    keep = A.A_CASES
    A.A_CASES = keep + ("TGV16",)
    try:
        rc = RP.report(new, oldf, old, None, prices_for=lambda it: _toy_prices(int(it["n_vec"])),
                       cond_root=STAGE.get("cond"), cond_cells=("KH:4",), cond_h_ratio_root=REAL_COND,
                       cond_prices_for=lambda cell: _cond_prices(STAGE["cond"], cell))
    finally:
        A.A_CASES = keep
    assert rc == 0, rc
    md = os.path.join(new, "md", A.CAMPAIGN)
    for f in ("FULLT_ROWS.md", "FULLT_EQUAL_ERROR.md", "PERSTEP_EQUAL_ERROR.md", "HALVES.md", "COND_EQUAL_ERROR.md",
              "COMPLETENESS.md"):
        t = open(os.path.join(md, f), encoding="utf-8").read()
        assert len(t) > 500, f
    rows = open(os.path.join(md, "FULLT_ROWS.md"), encoding="utf-8").read()
    assert "unstable" in rows and "ARK3" in rows and "plain Picard" in rows
    ct = open(os.path.join(md, "COND_EQUAL_ERROR.md"), encoding="utf-8").read()
    assert "REPORT FAILED" not in ct and "| ARK3 |" in ct and "| RK3 |" in ct and "| plain Picard |" in ct, ct[-2000:]
    ht = open(os.path.join(md, "HALVES.md"), encoding="utf-8").read()
    assert "REPORT FAILED" not in ht and "S1 / S2 against arm (4)" in ht, ht[-1500:]
    eqt = open(os.path.join(md, "FULLT_EQUAL_ERROR.md"), encoding="utf-8").read()
    assert ("not run at an error this" in eqt) or ("interpolated" in eqt), eqt[:2000]
    cd = os.path.join(new, "csv", A.CAMPAIGN)
    for f in ("FULLT_ALLCOLUMNS.csv", "FULLT_EQUAL_ERROR.csv", "PERSTEP_ALLCOLUMNS.csv", "HALVES_STEPS.csv",
              "HALVES_PIECES.csv", "NOT_RECORDED.md", "COND_ALLCOLUMNS.csv"):
        assert os.path.getsize(os.path.join(cd, f)) > 50, f
    png = os.path.join(new, "png", A.CAMPAIGN)
    kinds = [k for k in os.listdir(png)]
    for k in kinds:
        fs = os.listdir(os.path.join(png, k))
        assert "CAPTIONS.md" in fs and any(f.endswith(".png") for f in fs), (k, fs)
    assert {"fullT_cost_vs_error", "fullT_error_vs_dt", "perstep_cost_vs_error", "halves_cost_vs_error"} <= set(kinds), kinds
    # eq_cost: never extrapolates
    L = [dict(dt=1.0, err=1e-6, cost=10.0, stable=True), dict(dt=2.0, err=8e-6, cost=5.0, stable=True),
         dict(dt=4.0, err=float("nan"), cost=2.0, stable=False)]
    assert math.isnan(RP.eq_cost(L, 1e-5, "ARK3")[0]) and "this large" in RP.eq_cost(L, 1e-5, "ARK3")[1]
    assert "this small" in RP.eq_cost(L, 1e-7, "ARK3")[1]
    v, how = RP.eq_cost(L, 2e-6, "ARK3")
    assert 5.0 < v < 10.0 and "interpolated" in how, (v, how)
    assert "no finite" in RP.eq_cost(L, float("nan"), "ARK3")[1]
    print("(6) report: 4 tables, csv (all columns, equal error, per step, halves steps + pieces, not recorded), PNG kinds "
          "%s with CAPTIONS.md; a NaN row tabled as unstable; eq_cost never extrapolates" % sorted(kinds))


REAL_COND = os.path.join(_MAINEXP, "S5_3d", "conduction_sweep", "run_20261101")


def test_hunits():
    """the ONE dt / h_RK3 definition: the two stored h of the SAME states at t = 0.3 (the sweep's prep.json at kappa0 x 1,
    the P3 / E31 stored h in cond3d.P3_T03) convert consistently: KH and TGV give the same ratio; the sweep's own check
    file CHECKS_3D.md states 1.96 for both; full-T rows convert by identity"""
    import a3c_hunits as HU
    r, det = HU.ratio_cond3d_over_fullT(REAL_COND)
    assert abs(det["KH"]["ratio"] - det["TGV"]["ratio"]) < 0.005 and 1.95 < r < 1.97, det
    chk = open(os.path.join(REAL_COND, "md", "conduction_sweep_3d", "CHECKS_3D.md"), encoding="utf-8").read()
    assert chk.count("ratio 1.96") >= 2, chk[:800]                    # the stored artefact, read independently (L008)
    assert HU.dt_over_h_fullT(2e-3, 1e-3, "fullT") == 2.0
    assert abs(HU.dt_over_h_fullT(2e-3, 1e-3, "cond3d", r) - 2.0 * r) < 1e-12
    try:
        HU.dt_over_h_fullT(2e-3, 1e-3, "cond3d")
        raise AssertionError("a cond3d h without the ratio must be refused")
    except ValueError:
        pass
    print("(8) h_RK3 units: cond3d / full-T definition ratio %.4f (KH %.4f, TGV %.4f), = the sweep's CHECKS_3D 1.96; "
          "full-T rows by identity; a cond3d h without the ratio refused" % (r, det["KH"]["ratio"], det["TGV"]["ratio"]))


def _cond_prices(root, cell):
    import cond3d as CD
    from integrators.tools import cost3d as CO
    keys = set()
    for p in __import__("glob").glob(os.path.join(root, "json", CD.CAMPAIGN, CD.tag(cell), "picard", "r*.json")) + \
            __import__("glob").glob(os.path.join(STAGE["new"], "json", A.CAMPAIGN, "cond", "*", "*.json")):
        r = json.load(open(p))
        keys |= {k.split("|")[-1] for k in (r.get("counts") or {})}
    P = {k: 1e-4 for k in keys}
    P["f"] = 1e-3
    return P


def test_cond_fresh():
    """the conduction-cell stages in FRESH interpreters (JAX_ENABLE_X64 unset): a tiny sweep run built by the REAL
    cond3d (KH kappa0 x 4 at 8^3, its own test settings: spin-up, rebuilt context, reference, Picard) = the stand-in of
    run_20261101, then a3c cond ark3 and rk3 on it: float64, the stored state / reference sha-checked, errors finite,
    the h ratio from the real stored preps"""
    croot = os.path.join(TMP, "condrun")
    nd = toy_net()
    b = os.path.join(TMP, "cond_standin.py")
    with open(b, "w") as fh:
        fh.write("import os, sys\nsys.path[:0] = %r\nos.environ['COND3D_N'] = '8'\nos.environ['COND3D_TEST_NET'] = '1'\n"
                 "import cond3d as K\nimport c3d\nK.T0, K.TWIN, K.LADDER, K.RK3_MULTS, K.SPIN_CHUNK = 0.01, "
                 "{'KH': 0.06, 'TGV': 0.06}, {'KH': (0.012, 0.015), 'TGV': (0.012, 0.015)}, (1.0, 2.5), 7\n"
                 "assert K.main(['base', '--out', %r, '--cell', 'KH:4', '--net', %r]) == 0\n"
                 "assert K.main(['march', '--out', %r, '--cell', 'KH:4', '--arm', 'picard']) == 0\n" % (
                     [SI, os.path.join(S5, "code"), os.path.join(S5, "cost_like_1d", "code"),
                      os.path.join(S5, "conduction_sweep", "code")], croot, nd, croot))
    rc, so, se = fresh([b], {"COND3D_N": "8"})
    assert rc == 0, (so[-2000:], se[-3000:])
    A3C = os.path.join(HERE, "a3c.py")
    new = STAGE["new"]
    for meth, extra in (("ark3", ["--allow-ark3"]), ("rk3", [])):
        rc, so, se = fresh([A3C, "cond", "--out", new, "--cell", "KH:4", "--method", meth, "--cond-root", croot,
                            "--h-ratio-root", REAL_COND, "--cond-test", "--repeats", "1"] + extra, {"COND3D_N": "8"})
        assert rc == 0, (meth, so[-2500:], se[-3000:])
    rows = []
    for meth in ("ark3", "rk3"):
        d = os.path.join(new, "json", A.CAMPAIGN, "cond", meth)
        for f in os.listdir(d):
            if f.endswith(".json") and not f.endswith((".attempts.json", ".error.json")):
                r = json.load(open(os.path.join(d, f)))
                assert r["dtype"] == "float64" and r["x64"] is True, r
                assert (math.isfinite(r["err"]) and math.isfinite(r["err_raw"])) or not r["stable"], r
                assert abs(r["dt_over_h_rk3"] / r["dt_over_h_cond3d"] - r["h_ratio_cond3d_over_fullT"]) < 1e-12
                rows.append((meth, round(r["dt_over_h_rk3"], 3), r["stable"], "%.3g" % r["err"]))
    lad = json.load(open(os.path.join(new, "json", A.CAMPAIGN, "cond", "ladders", "KH_F4.json")))
    assert lad["complete"] and lad["stop"], lad
    STAGE["cond"] = croot
    print("(5b) conduction cells, FRESH processes: stand-in sweep (REAL cond3d, KH kappa0 x 4, 8^3) -> a3c cond ark3 + rk3: "
          "float64, sha-checked state / reference, finite errors, shared dt / h_RK3; rows %s; ARK3 ladder stop: %s" % (
              sorted(rows), lad["stop"]))


def test_stamp():
    import a3c_stamp as ST
    assert ST.main(["--check"]) == 0
    print("(7) a3c.slurm sha gates match the files")


if __name__ == "__main__":
    import jax
    jax.config.update("jax_enable_x64", True)            # the in-process toys (2)-(4); the stages (5) run fresh, unset
    try:
        ALL = (test_plan, test_off_identical, test_halves_acts, test_halves_sequences, test_hooks_and_starts, test_nan_net,
               test_hunits, test_fresh_stages, test_cond_fresh, test_report, test_stamp)
        want = [x for x in os.environ.get("A3C_TESTS", "").split(",") if x]     # optional subset (names), default all
        run = [t for t in ALL if not want or t.__name__ in want]
        for t in run:
            t()
        print("ALL PASS" if len(run) == len(ALL) else "PASS (subset: %s)" % ", ".join(t.__name__ for t in run))
    finally:
        listing = []
        for d, _ds, fs in os.walk(TMP):
            listing += [os.path.relpath(os.path.join(d, f), TMP) for f in fs]
        shutil.rmtree(TMP, ignore_errors=True)
        print("deleted test artefacts: %s (%d files, e.g. %s; exists after cleanup: %s)" % (
            TMP, len(listing), ", ".join(sorted(listing)[:6]), os.path.exists(TMP)))
