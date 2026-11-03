"""test_n2rt_halves.py -- laptop tests of the 2 Nov changes of the 3-D NN2 retrain (the halves strategy): tiny toys, the
REAL modules (ml3d/g7 data / n2rt / train / models / features, integrators/scheme/rhem3 + march3, ml3d/toy3d, the ARK3
comparator's a3c / a3c_report / a3c_metrics, c3d), NaN-safe, and the stages each in a FRESH process with JAX_ENABLE_X64
unset (the 1 Nov incident rule).  Artefacts in a temp folder under %TEMP%/claude, deleted (and listed) at the end.
(1) the data checks' small-sample rule on the REAL check_valx.json of job 27590366 (1 of 1 accepted-attempt records
    without a root: recorded, not judged, the split goes on) and check_trainx.json (still ok); the rule on fixed numbers
    (>= 5 judged, < 5 recorded, both share gates; a would-exceed flag);
(2) an arm-B net (the 23-channel parent + 12 zero-weight inputs) INSIDE the halves pieces (substep_net 'on'): before the
    fix _subnet_pass gave no pass index (ValueError); now the march runs and equals the parent's bit for bit, with the same
    net passes in the pieces; switches off = the scheme as before (bit for bit vs the branch base 1191d67f);
(3) Anderson in the pieces (substep_accel 'anderson' + pass_accel): the toy halves march runs, finite, accelerated piece
    passes counted, it acts (state differs from plain halves); refused with a net / with substep_net 'on';
(4) the piece data (prepared, off): refused while off; on the toy (falls back at M = 6) the halves pieces are drawn as
    records -- every record a fallback piece pass of dt/2 or dt/4 with k >= 1, q_in and D_(k-1) stored, Newton targets;
    check_pieces ok; arm P trains on A's pool + the piece records (step-0 assert 0), the old arms untouched;
(5) fresh-process stages: the 27483236 stand-in (c3d select + measure), part C's reference arms on the toy (a3c halves),
    then n2rt_halves measure (arms A, B, Anderson; resume skips) and report: items float64, every piece recorded, net
    calls in the pieces, the acceptance table; the accept rule on fixed numbers (vs plain_halves AND nn2_halves_subnet,
    NaN / other steps = a loss)."""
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
A3C_CODE = os.path.join(S5, "ark3_comparator", "code")
for _d in (SI, os.path.join(S5, "code"), os.path.join(S5, "nn12_job", "code"), os.path.join(S5, "cost_like_1d", "code"),
           os.path.join(S5, "fullT_group_meeting_plots_3d", "code"), os.path.join(S5, "fallback_study", "code"),
           A3C_CODE, HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
sys.dont_write_bytecode = True
_MAINEXP = os.environ.get("C3D_MAIN_EXPERIMENTS", os.path.join(
    "C:" + os.sep, "Users", "mouza", "Downloads", "qg-closure", "Stable_implicit_ML_augmented_time_integration_scheme",
    "experiments"))
os.environ.setdefault("S5_EXPERIMENTS", _MAINEXP)
os.environ.setdefault("INTEGRATORS_EXPERIMENTS", _MAINEXP)
import numpy as np  # noqa: E402

import a3c  # noqa: E402,F401  (imports c3d -> s5_run, which asserts jax is not yet imported: before any test imports jax)
import nnj  # noqa: E402,F401

TMP = tempfile.mkdtemp(prefix="n2rth_test_", dir=os.path.join(tempfile.gettempdir(), "claude"))
BASE = os.environ.get("N2RTH_BASE", "1191d67f")          # the branch base (the retrain before 2 Nov)
REAL_RUN = os.path.join(_MAINEXP, "S5_3d", "nn2_retrain_3d", "run_20261101", "json")
CONSTS = [[-2.2300746529412754, 1.301324179513963, 0.13735315277486473, -0.46999426802396826],
          [0.5819412996412253, 0.389915467272832, 0.5015522498529458, 0.5597939229268585]]
TOY = {"N": 4, "M": [6.0], "Nt": 5, "kappa0": 0.05}       # part C's toy: every step falls back, multi-pass pieces
CELL = "toy:toyA:0"


def jx():
    import jax
    jax.config.update("jax_enable_x64", True)
    return jax


def sha_of(d):
    return hashlib.sha256(open(os.path.join(d, "weights.pkl"), "rb").read()).hexdigest()


def toy_net(name, scale=1e-1, where=None):
    from ml3d.g7 import models as Mo
    d = os.path.join(where or os.path.join(TMP, "models"), name)
    if os.path.isdir(d):
        return d
    net = Mo.build("N2", "dil2t", 23, 5, form="sep", name=name)
    net.set_params([(W * scale, b * 0.0) for W, b in net.params])
    Mo.save_net(d, net, dict(variant="picard", complete=True, features_version="A-N.2-g7port-3d", consts=CONSTS, loop=0))
    return d


def toy_net_x(parent_dir, name, where=None):
    """the arm-B form of a 23-channel net: + 12 zero-weight inputs (n2rt.arm_net's rule)"""
    from ml3d.g7 import features as F, models as Mo
    d = os.path.join(where or os.path.join(TMP, "models"), name)
    if os.path.isdir(d):
        return d
    x = Mo.extend_inputs(Mo.load_net(parent_dir), F.NX, F.FEATURES_VERSION_X, name=name)
    Mo.save_net(d, x, dict(complete=True, variant="picard", aux_consts=[[0.0] * 5, [1.0] * 5]))
    return d


# ------------------------------------------------------------------------------------------------ (1)
def test_1_small_sample_rule():
    from ml3d.g7 import data as D
    real = json.load(open(os.path.join(REAL_RUN, "check_valx.json")))
    assert real["ok"] is False and real["accepted"] == 1 and real["no_root_accepted"] == 1, real   # the 2 Nov stop
    rep = {k: v for k, v in real.items() if k not in ("problems", "ok", "small_sample")}
    rep["problems"] = []
    D.ratio_gates(rep)
    assert rep["problems"] == [], rep["problems"]
    ss = rep["small_sample"]
    assert len(ss) == 1 and ss[0]["gate"] == "no_root_accepted" and ss[0]["numerator"] == 1 and \
        ss[0]["n_denominator"] == 1 and ss[0]["would_exceed"] is True and ss[0]["judged"] is False, ss
    tr = json.load(open(os.path.join(REAL_RUN, "check_trainx.json")))
    rep = {k: v for k, v in tr.items() if k not in ("problems", "ok")}
    rep["problems"] = []
    D.ratio_gates(rep)
    assert rep["problems"] == [] and len(rep["small_sample"]) == 1 and rep["small_sample"][0]["n_denominator"] == 4, rep
    cases = [  # (accepted, no_root_accepted, with_target_three, newton_unconverged) -> (n problems, n small-sample notes)
        ((20, 2, 100, 0), (1, 0)),            # 10 % > 5 % on 20: judged -> a problem
        ((20, 1, 100, 0), (0, 0)),            # 5 % = the limit: no problem
        ((4, 4, 100, 0), (0, 1)),             # 4 of 4 on < 5: recorded, not judged
        ((5, 1, 100, 0), (1, 0)),             # 1 of 5 = 20 %: judged
        ((0, 0, 100, 0), (0, 0)),             # no accepted record: nothing to judge
        ((10, 0, 3, 3), (0, 1)),              # the Newton gate on 3 records: recorded
        ((10, 0, 10, 2), (1, 0)),             # 20 % > 10 % on 10: a problem
    ]
    for (acc, nra, wt3, nun), (np_, ns_) in cases:
        r = dict(split="toy", accepted=acc, no_root_accepted=nra, with_target_three=wt3, newton_unconverged=nun,
                 problems=[])
        D.ratio_gates(r)
        assert (len(r["problems"]), len(r["small_sample"])) == (np_, ns_), ((acc, nra, wt3, nun), r)
    print("(1) small-sample rule: the real check_valx.json (1 of 1) -> no problem, 1 note (would exceed, not judged); "
          "check_trainx.json still ok; 7 fixed cases (>= %d judged)" % D.MIN_RATIO_DENOM)


# ------------------------------------------------------------------------------------------------ (2) (3)
def _toy_march(net, opts, Nt=5):
    jx()
    from ml3d.toy3d import ToyProb3D
    from integrators.scheme import rhem3 as R3, march3 as M3
    P = ToyProb3D(N=4, kappa0=0.05)
    h = float(P.h_explicit())
    sch = R3.RHEM3(P, fields=P.fields(), pass_net=net, rules="g7", **opts)
    res = M3.march(sch, P.u0, 0.0, 6.0 * h, Nt * 6.0 * h, start="ramp1d")
    return np.asarray(res["u"]), res, sch


def _base_rhem3():
    """rhem3 of the branch base (git show BASE), importable as its own module"""
    import importlib.util
    rel = "Stable_implicit_ML_augmented_time_integration_scheme/integrators/scheme/rhem3.py"
    top = subprocess.check_output(["git", "-C", SI, "rev-parse", "--show-toplevel"], text=True).strip()
    src = subprocess.check_output(["git", "-C", top, "show", "%s:%s" % (BASE, rel)])
    sd = os.path.join(TMP, "base", "scheme")
    os.makedirs(sd, exist_ok=True)
    if not os.path.isdir(os.path.join(TMP, "base", "weights")):
        shutil.copytree(os.path.join(SI, "integrators", "weights"), os.path.join(TMP, "base", "weights"))
    p = os.path.join(sd, "rhem3_base.py")
    with open(p, "wb") as fh:
        fh.write(src)
    spec = importlib.util.spec_from_file_location("rhem3_base", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_2_armB_in_pieces():
    jx()
    from ml3d.g7 import models as Mo
    from ml3d.toy3d import ToyProb3D
    from integrators.scheme import march3 as M3
    nd = toy_net("n2_toy")
    dx = toy_net_x(nd, "n2_toy_x")
    parent, xnet = Mo.load_net(nd), Mo.load_net(dx)
    opts = dict(fallback_schedule="halves", substep_net="on")
    u_p, r_p, s_p = _toy_march(parent, opts)
    u_x, r_x, s_x = _toy_march(xnet, opts)
    assert r_p["status"] == r_x["status"] == "ok" and np.all(np.isfinite(u_x))
    assert s_p.subnet["n_pass"] > 0, s_p.subnet                       # the net acted in the pieces
    assert np.array_equal(u_p, u_x) and s_p.subnet == s_x.subnet, (float(np.max(np.abs(u_p - u_x))), s_p.subnet, s_x.subnet)
    P0 = ToyProb3D(N=4, kappa0=0.05)
    try:                                                              # the pre-fix call (no pass index): refused
        s_x._nn2_corr(1e-3 * P0.u0, None, P0.u0, P0.u0, 1e-3, 0.5)
        raise AssertionError("an arm-B net ran without its pass index")
    except ValueError as e:
        assert "pass index" in str(e), e
    # switches off: this tree = the branch base, bit for bit (no net and the 23-channel net)
    B3 = _base_rhem3()
    for net in (None, parent):
        P = ToyProb3D(N=4, kappa0=0.05)
        h = float(P.h_explicit())
        sb = B3.RHEM3(P, fields=P.fields(), pass_net=net, rules="g7")
        rb = M3.march(sb, P.u0, 0.0, 6.0 * h, 5 * 6.0 * h, start="ramp1d")
        u_n, r_n, s_n = _toy_march(net, {})
        assert rb["status"] == r_n["status"] == "ok"
        assert np.array_equal(np.asarray(rb["u"]), u_n), float(np.max(np.abs(np.asarray(rb["u"]) - u_n)))
        cb = {k: v for k, v in sb.cnt.d.items()}
        cn = {k: v for k, v in s_n.cnt.d.items()}
        assert cb == cn, {k: (cb.get(k), cn.get(k)) for k in set(cb) | set(cn) if cb.get(k) != cn.get(k)}
    print("(2) arm-B net in the halves pieces: runs, = the parent bit for bit (%d net passes in the pieces); switches "
          "off = the branch base %s bit for bit, counters equal (no net, 23-channel net)" % (s_p.subnet["n_pass"], BASE))


def test_3_anderson_in_pieces():
    jx()
    from ml3d.toy3d import ToyProb3D
    from integrators.scheme import rhem3 as R3
    aa = dict(pass_accel="anderson", aa_depth=3, aa_mix=1.0)
    u_h, r_h, s_h = _toy_march(None, dict(aa, fallback_schedule="halves"))
    u_a, r_a, s_a = _toy_march(None, dict(aa, fallback_schedule="halves", substep_accel="anderson"))
    assert r_h["status"] == r_a["status"] == "ok" and np.all(np.isfinite(u_a))
    assert s_a.subnet["n_pass"] > 0 and s_h.subnet["n_pass"] == 0, (s_a.subnet, s_h.subnet)
    assert not np.array_equal(u_h, u_a)                               # it acts
    fb = [r for r in r_a["records"] if r.get("kind") == "three_step_substep_fallback"]
    assert fb and all(r["substep_accel"]["method"] == "anderson" for r in fb), fb[:1]
    assert sum(r["substep_accel"]["n_pass"] for r in fb) == s_a.subnet["n_pass"]
    P = ToyProb3D(N=4)
    from ml3d.g7 import models as Mo
    net = Mo.load_net(toy_net("n2_toy"))
    for kw in (dict(pass_net=net, substep_accel="anderson"), dict(substep_accel="anderson", substep_net="on"),
               dict(substep_accel="aa")):
        try:
            R3.RHEM3(P, fields=P.fields(), rules="g7", **kw)
            raise RuntimeError("accepted %s" % kw)
        except AssertionError:
            pass
    print("(3) Anderson in the pieces: toy halves march ok, %d accelerated piece passes (0 without the switch), the "
          "state changes; per-step counts in the fallback records; refused with a net / substep_net 'on' / a bad value"
          % s_a.subnet["n_pass"])


# ------------------------------------------------------------------------------------------------ (4)
WIR = {"splits": {"train": {"toyA": ["r0"]}, "val": {"toyB": ["r0"]}, "trainx": {"toyC": ["r0", "r1"]},
                  "valx": {"toyD": ["r0", "r1"]}, "trainp": {"toyC": ["r2"]}, "valp": {"toyD": ["r2"]}},
       "toy": {"N": 4, "cend_h": 24, "M": [2.0, 3.0, 6.0], "n_dt": 1}}     # r2: dt = 6 h_explicit (Nt >= 4 rule)


def _wiring():
    os.environ["G7_WIRING"] = json.dumps(WIR)
    import importlib
    from ml3d.g7 import data as D
    importlib.reload(D)
    import ml3d.g7.n2rt as N
    importlib.reload(N)
    N.HELD_OUT = (("toyD", "r0"), ("toyD", "r1"))
    N.PIECE_SPLITS = {"trainp": {"toyC": ("r2",)}, "valp": {"toyD": ("r2",)}}
    return D, N


def test_4_piece_data():
    jx()
    D, N = _wiring()
    from ml3d.g7 import models as Mo
    old, new = os.path.join(TMP, "old_root"), os.path.join(TMP, "new_root")
    oof = toy_net("n2_oof", 1e-3)
    warm = toy_net("n2_warm", 2e-2)
    want = N.sha256_file(os.path.join(warm, "weights.pkl"))
    os.environ.pop("N2RT_PIECE_DATA", None)
    try:
        N.generate("trainp", "toyC", new)
        raise AssertionError("piece data generated while off")
    except SystemExit as e:
        assert "N2RT_PIECE_DATA" in str(e), e
    for sp, c in (("train", "toyA"), ("val", "toyB")):
        D.generate(old, sp, c, "picard")
    for sp, c in (("train_loop", "toyA"), ("val_loop", "toyB")):
        D.generate(old, sp, c, "picard", oof, train_draw="qquota")
    for sp, c in (("trainx", "toyC"), ("valx", "toyD")):
        N.generate(sp, c, new)
    for sp, c in (("trainx_loop", "toyC"), ("valx_loop", "toyD")):
        N.generate(sp, c, new, warm=warm, want_sha=want)
    os.environ["N2RT_PIECE_DATA"] = "on"
    for sp, c in (("trainp", "toyC"), ("valp", "toyD")):
        N.generate(sp, c, new)
        assert N.case_done(sp, c, new)
    for sp, c in (("trainp_loop", "toyC"), ("valp_loop", "toyD")):
        N.generate(sp, c, new, warm=warm, want_sha=want)
    n_rec, sizes, nets_on = 0, set(), 0
    for sp in N.PIECE_TRAIN + N.PIECE_VAL:
        ok, rep = N.check(sp, new, want_sha=want)
        assert ok, (sp, rep["problems"][:5])
        for _, _, dd, m in D.runs(new, sp):
            assert m["n_selected"] == 0 and m["n_selected_sub"] > 0 and m["piece_draw"] == {"sizes": [0.5, 0.25], "kmin": 1}
            assert m["scheme_opts"]["fallback_schedule"] == "halves"
            assert (m["scheme_opts"].get("substep_net") == "on") == sp.endswith("_loop")
        for r in N.iter_piece_records(new, sp):
            n_rec += 1
            f = float(r["h"]) / float(r["parent_dt"])
            sizes.add(round(f, 9))
            assert r["kind"] == "one" and r["sub_kind"] == "fallback" and int(r["k"]) >= 1 and r["q_in"] is not None
            assert "D_prev" in r and np.all(np.isfinite(r["D_prev"])), sorted(r)
            if not sp.endswith("_loop"):
                assert np.array_equal(r["D_prev"], r["dup_prev"])          # no net in the pieces: D = d
            nets_on += int(r.get("net_on", 0))
    assert n_rec > 0 and sizes <= {0.5, 0.25} and 0.5 in sizes, (n_rec, sizes)
    ok, rep = N.check("trainx", new, want_sha=want)                     # the out-of-piece splits: unchanged rules
    assert ok, rep["problems"]
    tab = N.counts(new, os.path.join(TMP, "counts.json"))
    assert any("piece h/dt=0.5" in r["pass_band"] for r in tab), [r["pass_band"] for r in tab]
    models, out = os.path.join(TMP, "models_rt"), os.path.join(TMP, "out_rt")
    log = open(os.devnull, "w")
    reps = N.train(["A", "P"], old, new, models, warm, out, epochs=2, log=log, want_sha=want)
    pool = json.load(open(os.path.join(out, "pool.json")))
    assert pool["n_train_piece"] > 0 and pool["n_by_group"]["piece train"] == pool["n_train_piece"], pool
    for a in ("A", "P"):
        s0 = json.load(open(os.path.join(out, "step0_assert_arm_%s.json" % a)))
        assert s0["max_abs_difference"] == 0.0 and reps[a]["ok"], (a, s0)
    mA = Mo.load_manifest(os.path.join(models, N.ARM_NAME["A"]))
    mP = Mo.load_manifest(os.path.join(models, N.ARM_NAME["P"]))
    assert mP["cin"] == 23 and mP["data"]["pieces"]["n"] == pool["n_train_piece"] and mA["data"]["pieces"] is None
    assert mP["data"]["n_train"] == mA["data"]["n_train"]               # one change: the same base pool + pieces
    # the held-out pieces: their own tables (review 2 Nov), never in the arms' main validation population
    assert not any(r["split"] in N.PIECE_VAL for a in ("parent", "A", "P") for r in reps[a]["records"])
    for k in ("pieces_parent_66884ca4", "pieces_arm_A", "pieces_arm_P"):
        assert reps[k]["records"] and all(r["split"] in N.PIECE_VAL for r in reps[k]["records"]), k
    os.environ.pop("N2RT_PIECE_DATA", None)
    try:
        N.train(["A", "P"], old, new, models, warm, out, epochs=2, log=log, want_sha=want)
        raise AssertionError("arm P trained with the piece data off")
    except SystemExit as e:
        assert "N2RT_PIECE_DATA" in str(e), e
    os.environ.pop("G7_WIRING", None)
    print("(4) piece data: refused while off; on the toy %d piece records (sizes %s, k >= 1, q_in + D_(k-1) stored, "
          "%d with the net on), check_pieces ok, counts per piece size; arm P trained on A's pool + %d piece records "
          "(step-0 0.0), refused with the switch off" % (n_rec, sorted(sizes), nets_on, pool["n_train_piece"]))


# ------------------------------------------------------------------------------------------------ (5)
def fresh(args, env_extra=None):
    env = {k: v for k, v in os.environ.items() if k != "JAX_ENABLE_X64"}
    env.update(env_extra or {})
    p = subprocess.run([sys.executable, "-B"] + args, capture_output=True, text=True, env=env)
    return p.returncode, p.stdout, p.stderr


def _toy_prices(n):
    P = {"f": 1e-3, "jv": 2e-3, "hv": 4e-3, "L_apply": 5e-4, "L_form[3d]": 1e-3, "solve_r": 1e-4, "solve_c": 2e-4,
         "gmres_it_r": 5e-4, "gmres_it_c": 1e-3, "solve_setup_r": 1e-4, "solve_setup_c": 2e-4, "kappa": 3e-4,
         "speed": 3e-4, "admissible": 1e-5, "dL_apply": 2e-3, "feat[pass_channels_g7]": 7e-3,
         "feat[pass_channels_g7x]": 9e-3}
    for kind in ("axpy", "scale", "vop", "norm", "dot"):
        for div in (1, 2, 4, 8):
            P["%s[n=%d]" % (kind, n // div)] = 1e-5 + (n // div) * 1e-8
    return P


def test_5_fresh_stages_and_report():
    import n2rt_halves as NH
    old, partc, out = os.path.join(TMP, "h_old"), os.path.join(TMP, "h_partc"), os.path.join(TMP, "h_out")
    models = os.path.join(TMP, "h_models")
    from ml3d.g7 import n2rt as N
    march_net = toy_net("n2_toy")
    sha = sha_of(march_net)
    toy_net("n2_toyA", 5e-2, where=None)
    shutil.copytree(os.path.join(TMP, "models", "n2_toyA"), os.path.join(models, N.ARM_NAME["A"]))
    toy_net_x(os.path.join(models, N.ARM_NAME["A"]), N.ARM_NAME["B"], where=models)
    env = {"C3D_TOY": json.dumps(TOY), "A3C_TEST_REPS": "1"}
    smoke = os.path.join(TMP, "c3d_standin.py")
    with open(smoke, "w") as fh:
        fh.write("import sys, os\nsys.path[:0] = %r\nimport c3d as C\nC.PICARD_PASSES, C.WALL_REPS, C.NEWTON_REPS, "
                 "C.REPLAY_REPS = 12, 1, 1, 1\nassert C.main(['select', '--out', %r, '--cell', %r]) == 0\n"
                 "rc = C.main(['measure', '--out', %r, '--cell', %r, '--arm', 'picard_loop1', '--net', %r, '--force', "
                 "'--all-steps'])\nsys.exit(0 if rc in (0, 1) else rc)\n" % (
                     [SI, os.path.join(S5, "code"), os.path.join(S5, "cost_like_1d", "code")], old, CELL, old, CELL,
                     march_net))
    rc, so, se = fresh([smoke], env)
    assert rc == 0, se[-3000:]
    rc, so, se = fresh([os.path.join(A3C_CODE, "a3c.py"), "halves", "--out", partc, "--old", old, "--cell", CELL,
                        "--net", march_net, "--expect-sha", sha, "--arms", ",".join(NH.REF_ARMS)], env)
    assert rc == 0, (so[-2000:], se[-3000:])
    NHP = os.path.join(HERE, "n2rt_halves.py")
    rc, so, se = fresh([NHP, "arms", "--models", models])
    assert rc == 0 and so.split() == ["rtA_halves_subnet", "anderson_halves", "rtB_halves_subnet"], (so, se[-500:])
    args = [NHP, "measure", "--out", out, "--old", old, "--cell", CELL, "--net", march_net, "--expect-sha", sha,
            "--models", models]
    rc, so, se = fresh(args, env)
    assert rc == 0, (so[-3000:], se[-3000:])
    rc, so2, se = fresh(args, env)
    assert rc == 0 and "SKIP" in so2, so2[-800:]                         # resume
    m = json.load(open(os.path.join(out, "json", "ark3_comparator_3d", "halves", "march", "toy__toyA__0.json")))
    assert m["complete"] and m["dtype"] == "float64" and m["paired_with_27483236"] is True, m.get("errors")
    import a3c as A
    nform = m["n_formula_planned"]
    n_piece_net = {}
    for arm in NH.ARMS:
        if arm in ("rtP_halves_subnet", "rtBP_halves_subnet"):   # not trained here (n2p adds BP, 2 Nov)
            assert not os.path.isdir(os.path.join(out, "json", A.CAMPAIGN, "halves", arm)), arm   # not trained: none
            continue
        for i in range(nform):
            it = json.load(open(A.c_item_path(out, arm, CELL, i)))
            c_ = it["completed"]
            assert it["fallback_schedule"] == "halves" and it["march_net"]["sha256"] == sha
            assert math.isfinite(c_["e_ref"]) and math.isfinite(c_["e_ref_raw"]), (arm, i)
            if arm == "anderson_halves":
                assert it["net"] is None and it["scheme_opts"]["substep_accel"] == "anderson"
            else:
                assert it["net"]["sha256"] == sha_of(os.path.join(models, N.ARM_NAME[NH.MODEL_OF[arm]]))
            for p in c_.get("pieces") or []:
                assert "u_end" not in p and len(p["d"]) == p["npass"] and p["schedule"] == "halves", p
                n_piece_net[arm] = n_piece_net.get(arm, 0) + int(p["n_net"])
    assert n_piece_net.get("rtA_halves_subnet", 0) > 0 and n_piece_net.get("anderson_halves", 0) > 0, n_piece_net
    # arm B = its zero-extended parent A, step for step (the arm-B net in the pieces)
    for i in range(nform):
        ca = json.load(open(A.c_item_path(out, "rtA_halves_subnet", CELL, i)))["completed"]
        cb = json.load(open(A.c_item_path(out, "rtB_halves_subnet", CELL, i)))["completed"]
        assert ca["e_ref"] == cb["e_ref"] and [p["npass"] for p in ca["pieces"]] == [p["npass"] for p in cb["pieces"]]
    # review 2 Nov (blocker): a reused nn2_halves_subnet item with a COUNTED net key must be priced with its own net's
    # spec, never the measured arm's (else PricingError -> every cell "REPORT FAILED"): make sure one has such a key
    p4 = A.c_item_path(partc, "nn2_halves_subnet", CELL, 0)
    it4 = json.load(open(p4))
    if not any("nn[" in k for k in (it4["completed"].get("counts") or {})):
        it4["completed"]["counts"]["picard|nn[%s]" % it4["net"]["name"]] = 1
        A.wjson(p4, it4)
    rc = NH.report(out, partc, old, prices_for=lambda it: _toy_prices(int(it["n_vec"])), cells=[CELL])
    assert rc == 0
    t = open(os.path.join(out, "md", "n2rt_halves", "HALVES_RETRAIN.md"), encoding="utf-8").read()
    assert "REPORT FAILED" not in t and "Acceptance (pre-registered, 2 Nov)" in t and "rtA_halves_subnet" in t, t[-2000:]
    for arm in NH.REF_ARMS:
        assert ("| %s |" % NH.spec_for(out, partc)["words"][arm]) in t, arm               # the reused arms tabled
    acc = json.load(open(os.path.join(out, "json", "acceptance_halves.json")))
    assert set(acc["verdict"]) == set(NH.ARMS) and acc["verdict"]["rtP_halves_subnet"]["cells_measured"] == 0 and \
        acc["verdict"]["rtBP_halves_subnet"]["cells_measured"] == 0
    for f in ("HALVES_RETRAIN_STEPS.csv", "HALVES_RETRAIN_PIECES.csv"):
        assert os.path.getsize(os.path.join(out, "csv", "n2rt_halves", f)) > 100, f
    # the accept rule on fixed numbers
    def rows(arm, cell, fs, es, kind="three_step"):
        return [dict(cell=cell, arm=arm, step=j, f=f, e_ref=e, kind=kind) for j, (f, e) in enumerate(zip(fs, es))]
    cells = ["c%d" % j for j in range(8)]
    R = []
    for j, c in enumerate(cells):
        R += rows("plain_halves", c, [10, 10], [1.0, 1.0]) + rows("nn2_halves_subnet", c, [9, 9], [1.0, 1.0])
        if j < 4:
            R += rows("rtA_halves_subnet", c, [8, 8], [1.2, 1.2])                 # wins: < both, error 1.2x
        elif j == 4:
            R += rows("rtA_halves_subnet", c, [9.5, 9.5], [1.0, 1.0])             # < plain, NOT < 66884ca4
        elif j == 5:
            R += rows("rtA_halves_subnet", c, [8, float("nan")], [1.0, 1.0])      # NaN cost: a loss
        elif j == 6:
            R += rows("rtA_halves_subnet", c, [8], [1.0])                         # another step set: a loss
        else:
            R += rows("rtA_halves_subnet", c, [8, 8], [1.6, 1.6])                 # error 1.6x: a loss
    tab, ver = NH.accept_table(R, cells)
    assert ver["rtA_halves_subnet"] == dict(cells_won=4, cells_measured=8, cells=8, accept=True), ver
    R2 = [r for r in R if not (r["arm"] == "rtA_halves_subnet" and r["cell"] == "c0")]
    assert NH.accept_table(R2, cells)[1]["rtA_halves_subnet"]["accept"] is False
    print("(5) fresh-process stages: stand-in + part C reference arms (toy), n2rt_halves measure A / Anderson / B "
          "(resume skips; %d steps; net / Anderson in the pieces %s; arm B = its zero-extended parent step for step), "
          "report tables the reused arms + acceptance; accept rule on fixed numbers (4 of 8, NaN / other steps / 1.6x "
          "error / not below 66884ca4 = losses)" % (nform, n_piece_net))


ALL = (test_1_small_sample_rule, test_2_armB_in_pieces, test_3_anderson_in_pieces, test_5_fresh_stages_and_report,
       test_4_piece_data)

if __name__ == "__main__":
    try:
        want = [x for x in os.environ.get("N2RTH_TESTS", "").split(",") if x]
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
