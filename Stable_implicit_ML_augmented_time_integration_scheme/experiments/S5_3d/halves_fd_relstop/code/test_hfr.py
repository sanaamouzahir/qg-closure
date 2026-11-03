"""test_hfr.py -- laptop tests of the FD J.f + relative piece stop + quintic + inexact + skip + warm job (spec
HALVES_FD_RELSTOP v1 + Sanaa's additions 3 Nov).  REAL modules on the 16^3 laptop wiring case TGV16 (the hfa test case),
every stage in a FRESH interpreter with JAX_ENABLE_X64 unset; the main-tree E31 chain read from an overlay (HFR_OVERLAY:
the laptop main tree with the ORCD copy of every manifest file that differs).  Artefacts in one folder under
%TEMP%/claude, deleted at the end (path printed).

    <jax venv python> -B experiments/S5_3d/halves_fd_relstop/code/test_hfr.py [step ...]
 (1) plan / option defaults (every new rhem3 option off by default);
 (2) FD J.f vs the exact jvp: an analytic numpy toy (relative difference ~ sqrt(eps)) and the real 3-D f on TGV16 (fresh
     process); f(u) reused (no base recompute after f(u)), |v| = 0 -> 0;
 (3) switches off => byte-identical to d65444c6: the same stages (ref, both arms, ARK3) run with the d65444c6 tree
     (git archive) and with this tree; every row equal field by field (only the recorded additions differ: the option
     names with their default values, arm_options, reference_key, code_commit);
 (4) every new arm (all + 6 single-change ablations) on TGV16 with forced rejections: options recorded; FD -> no exact
     J.f, f_fd counted; relative stop -> e_piece = e_ref (h / dt_ref)^5 and the stop rule hold on every piece; inexact ->
     every logged tolerance in [1e-12, 1e-6], pass-0 solves not inexact; skip -> attempts skipped after a fallback and
     re-tried every 4th step; warm -> warm guesses tried; quintic -> the quintic predictor fires after a fallback;
 (5) reuse / identity (PASS on the toy; a tampered stored row -> FAIL rc 3, unreuse moves it aside) / ark3stored (stored
     runs only, a foreign ARK3 file refused) / match_stored rules on synthetic err(N);
 (6) report: counts x unit prices (FD f priced as f), checks pass, md / csv;
 (7) the sha gates of hfr.slurm and hfa.slurm match the files."""
import csv
import glob
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
S5 = os.path.join(SI, "experiments", "S5_3d")
HFA_CODE = os.path.join(S5, "halves_fullT_vs_ark3", "code")
for _d in (SI, HERE, HFA_CODE, os.path.join(S5, "code"), os.path.join(S5, "nn12_job", "code"),
           os.path.join(S5, "cost_like_1d", "code"), os.path.join(S5, "ark3_comparator", "code"),
           os.path.join(S5, "fullT_group_meeting_plots_3d", "code")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
sys.dont_write_bytecode = True
OVER = os.environ.get("HFR_OVERLAY")
_MAINEXP = os.path.join(OVER, "experiments") if OVER else os.environ.get("C3D_MAIN_EXPERIMENTS", os.path.join(
    "C:" + os.sep, "Users", "mouza", "Downloads", "qg-closure", "Stable_implicit_ML_augmented_time_integration_scheme",
    "experiments"))
os.environ["S5_EXPERIMENTS"] = _MAINEXP
os.environ["INTEGRATORS_EXPERIMENTS"] = _MAINEXP
REPO = os.environ.get("HFR_REPO", os.path.join("C:" + os.sep, "Users", "mouza", "Downloads", "qg-closure"))
BASE_COMMIT = "d65444c64e4df18f2af81641d6e33cae1baa8840"
SIREL = "Stable_implicit_ML_augmented_time_integration_scheme"

TMP = None
TOY = ["--window", "24", "--grid-every", "4"]
FORCE = {"picard_rate": 0.3, "max_slow": 0}
FORCE4 = {"picard_rate": 0.1, "max_slow": 0}                # test (4): stronger (attempt rates ~0.17 at N 8)                 # any attempt pass rate > 0.3 rejects -> the halves fallback
NEW = ["nn2_halves_all", "nn2_halves_fd", "nn2_halves_rel", "nn2_halves_q", "nn2_halves_inx", "nn2_halves_skip",
       "nn2_halves_warm"]


def tmp(*p):
    return os.path.join(TMP, *p)


def env_base(extra=None):
    env = dict(os.environ)
    env.pop("JAX_ENABLE_X64", None)
    env.pop("SLURM_JOB_ID", None)
    env.update(extra or {})
    return env


def run(script, args, env_extra=None, expect=0, cwd=None):
    p = subprocess.run([sys.executable, "-B", script] + args, capture_output=True, text=True, env=env_base(env_extra),
                       cwd=cwd)
    if expect is not None and p.returncode != expect:
        raise AssertionError("%s %s: rc %d (expected %d)\n%s\n%s" % (os.path.basename(script), args[:3], p.returncode,
                                                                    expect, p.stdout[-3000:], p.stderr[-4000:]))
    return p


def hfa_of(tree):
    return os.path.join(tree, "experiments", "S5_3d", "halves_fullT_vs_ark3", "code", "hfa.py")


HFR = os.path.join(HERE, "hfr.py")


def toy_net(d, scale=1e-3):
    from ml3d.g7 import models as Mo
    net = Mo.build("N2", "dil2t", 23, 5, form="sep", name="n2_toy_picard")
    consts = [[-2.2300746529412754, 1.301324179513963, 0.13735315277486473, -0.46999426802396826],
              [0.5819412996412253, 0.389915467272832, 0.5015522498529458, 0.5597939229268585]]
    net.set_params([(W * scale, b * 0.0) for W, b in net.params])
    Mo.save_net(d, net, dict(variant="picard", complete=True, features_version="A-N.2-g7port-3d", consts=consts, loop=1))
    return d, hashlib.sha256(open(os.path.join(d, "weights.pkl"), "rb").read()).hexdigest()


# ------------------------------------------------------------------------------------------------ (1)
def test_plan():
    from integrators.scheme import rhem3 as R3
    for k, v in (("jf", "exact"), ("piece_stop", "abs"), ("pred_after_fallback", "rational"), ("inexact", "off"),
                 ("skip_after_fallback", "off"), ("warm_start", "off"), ("pred", "rational")):
        assert R3.OPTIONS[k] == v, (k, R3.OPTIONS[k])
    import hfa as H
    for a in NEW:
        assert a in H.ARMS and H.ARMS[a]["net"] and H.ARMS[a]["substep_net"] == "on", a
    assert H.ARMS["nn2_halves_all"]["opts"] == H.OPTS_ALL and len(H.OPTS_ALL) == 7
    one = {"nn2_halves_fd": {"jf"}, "nn2_halves_rel": {"piece_stop"}, "nn2_halves_q": {"pred", "pred_after_fallback"},
           "nn2_halves_inx": {"inexact"}, "nn2_halves_skip": {"skip_after_fallback"}, "nn2_halves_warm": {"warm_start"}}
    for a, ks in one.items():
        assert set(H.ARMS[a]["opts"]) == ks, (a, H.ARMS[a]["opts"])
    assert set().union(*one.values()) == set(H.OPTS_ALL)
    p = run(HFR, ["plan"])
    assert "identity rung N 65" in p.stdout, p.stdout
    assert "SCHEDULED arm 3: nn2_halves_all, net 66884ca4" in p.stdout and "SCHEDULED arm 4: nn2_halves_all, net " \
        "14ac168d" in p.stdout and p.stdout.count("SCHEDULED") == 2, p.stdout
    print("(1) plan: scheduled = arm 3 and arm 4 (nn2_halves_all, nets 66884ca4 / 14ac168d); the 6 single-change "
          "ablation arms exist as options only (covering the 7 switches); every switch off by default")


# ------------------------------------------------------------------------------------------------ (2)
class ToyProb:
    """numpy toy: f(u) = u^2 sin(u) + 0.3 u, exact J v = (2 u sin u + u^2 cos u + 0.3) v"""
    import numpy as _np
    xp = _np

    def f(self, u, t):
        return u * u * self._np.sin(u) + 0.3 * u

    def jvp(self, u, v, t=None):
        return (2 * u * self._np.sin(u) + u * u * self._np.cos(u) + 0.3) * v

    def ft(self, u, t):
        return 0.0

    def dot(self, a, b):
        return float(self._np.sum(a * b))

    def norm(self, a):
        return math.sqrt(self.dot(a, a))

    def admissible(self, u):
        return True


def test_fd_toy():
    import numpy as np
    from integrators.scheme import rhem3 as R3
    rng = np.random.default_rng(0)
    u = rng.normal(size=4000)
    v = rng.normal(size=4000) * 3.0
    s_fd = R3.RHEM3(ToyProb(), rules="g7", jf="fd")
    s_ex = R3.RHEM3(ToyProb(), rules="g7")
    fu = s_fd.f(u, 0.0)
    jfd = s_fd.jvp(u, fu, 0.0)
    jex = s_ex.jvp(u, fu, 0.0)
    rel = float(np.linalg.norm(jfd - jex) / np.linalg.norm(jex))
    assert rel < 1e-6, rel
    assert s_fd.fdjv["n_f_fd"] == 1 and s_fd.fdjv["n_f_fd_base"] == 0, s_fd.fdjv   # f(u) reused
    jv2 = s_fd.jvp(u, v, 0.0)                                                     # f(u) still cached (same object)
    rel2 = float(np.linalg.norm(jv2 - s_ex.jvp(u, v, 0.0)) / np.linalg.norm(s_ex.jvp(u, v, 0.0)))
    assert rel2 < 1e-6 and s_fd.fdjv["n_f_fd_base"] == 0, (rel2, s_fd.fdjv)
    s_fd.jvp(u.copy(), v, 0.0)                                                    # another object: base recomputed
    assert s_fd.fdjv["n_f_fd_base"] == 1, s_fd.fdjv
    z = s_fd.jvp(u, 0.0 * v, 0.0)
    assert float(np.max(np.abs(z))) == 0.0 and s_fd.fdjv["n_zero_v"] == 1
    led = s_fd.led.totals_by_key()
    assert led.get("f_fd") == 3 and led.get("f_fd_base") == 1 and "jv" not in led and led.get("f") == 1, led
    assert "jv" in s_ex.led.totals_by_key() and "f_fd" not in s_ex.led.totals_by_key()
    zn = s_fd.jvp(u, v * float("nan"), 0.0)               # NaN safety: a non-finite v -> NaN (as the exact J.f), counted
    assert not np.any(np.isfinite(zn)) and s_fd.fdjv["n_nonfinite_eps"] == 1, s_fd.fdjv
    s_in = R3.RHEM3(ToyProb(), rules="g7", inexact="on")    # NaN safety: a non-finite update -> the tolerance floor
    seen = []
    s_in._G_at(lambda x: seen.append(s_in._itol), u, float("nan"), 1.0)
    s_in._G_at(lambda x: seen.append(s_in._itol), u, 1.0, 1.0)
    s_in._G_at(lambda x: seen.append(s_in._itol), u, 1e-20, 1.0)
    assert seen == [R3.INEXACT_FLOOR, R3.INEXACT_CAP, R3.INEXACT_FLOOR] and s_in._itol is None, seen
    # q_hat (review 3 Nov): a top-level piece that stopped (q_1 0.1 logged) but whose end state is non-finite -> q >= 1
    s_sk = R3.RHEM3(ToyProb(), rules="g7", skip_after_fallback="on")
    s_sk._subnet_live = True
    s_sk._onestep_1d_solve = lambda u0, t0, h: ((s_sk._fb_q1.append((h, 0.1)) if s_sk._pdepth == 0 else None)
                                                or u0 * float("nan"))
    try:
        s_sk._onestep_1d(u.copy(), 0.0, 0.1)
    except Exception:                                   # noqa: BLE001  (4 halvings, then the run's StepFail)
        pass
    assert s_sk._fb_q1 and s_sk._fb_q1[0][1] >= 1.0, s_sk._fb_q1
    # the relative piece stop vs the old absolute one (hand values; nu = 1.64 as |u| ~ 0.64 in the 64^3 runs):
    # |D| 1e-7, rate 0.5: abs stops (0.5e-7 <= 1.64e-7); relative with theta e_piece 1e-9 does not (F 1 x 1e-7 > 1e-9)
    nu = 1.64
    assert min(1.0, 0.5) * 1e-7 <= R3.START_TOL_1D * nu and R3.piece_stop_relative(0.5, 1e-7, 1e-9, nu) == (False, None)
    assert R3.piece_stop_relative(0.5, 5e-10, 1e-9, nu) == (True, "theta")            # F(0.5) = 1: 5e-10 <= 1e-9
    assert R3.piece_stop_relative(0.98, 1e-8, 1e-9, nu) == (False, None)              # F(0.98) = 49, |D| > floor
    assert R3.piece_stop_relative(1.5, 1e-12, 1e-15, nu) == (True, "floor")           # q capped 0.98; floor 1e-9 nu
    assert R3.piece_stop_relative(1.0, 1e-9, 49e-9, nu) == (True, "theta")            # pass 0: rate 1 -> q 0.98
    assert R3.piece_stop_relative(float("nan"), 1e-9, 49e-9, nu) == (True, "theta")   # NaN rate -> the cap (as fac_g7)
    # eps formula: sqrt(eps_mach) (1 + |u|) / |v|
    assert abs(R3.FD_EPS - 2.0 ** -26) < 1e-30
    p = run(os.path.abspath(__file__), ["--child-fd"], {"HFR_TEST_TMP": TMP})
    line = [x for x in p.stdout.splitlines() if x.startswith("FD3D")][-1]
    print("(2) FD J.f vs exact jvp: numpy toy rel diff %.2e (f(u) reused, v-varied %.2e, cache miss counted, |v| = 0 -> "
          "0, ledger f_fd / f_fd_base apart from f, no jv); 3-D TGV16 (fresh process): %s" % (rel, rel2, line))


def child_fd():
    import nnj as NJ
    import jax.numpy as jnp
    case = NJ.case_of("TGV16")
    s_fd = NJ.scheme(case, opts={"warm_start": "off", "jf": "fd"})
    s_ex = NJ.scheme(case, opts={"warm_start": "off"})
    import jax
    from integrators.baseline import rk3 as RK
    step = RK.make_rk3(case.prob._f, jit=jax.jit)
    u1 = case.u0
    for _ in range(40):                                # a later state (40 RK3 steps of h): not only u0
        u1 = step(u1, case.h)
    rel1 = None
    for u in (u1, case.u0):
        out = []
        for s in (s_fd, s_ex):
            f = s.f(u, case.t0)
            out.append(s.jvp(u, f, case.t0))
        if rel1 is None:
            import numpy as np
            rel1 = float(np.linalg.norm(np.asarray(out[0]) - np.asarray(out[1])) / np.linalg.norm(np.asarray(out[1])))
            assert rel1 < 1e-5, rel1
    import numpy as np
    a, b = np.asarray(out[0]), np.asarray(out[1])
    assert a.dtype == np.float64, a.dtype
    rel = float(np.linalg.norm(a - b) / np.linalg.norm(b))
    w = float(s_ex.p.norm(out[0] - out[1])) / float(s_ex.p.norm(out[1]))
    assert rel < 1e-5 and w < 1e-5, (rel, w)
    assert s_fd.fdjv["n_f_fd_base"] == 0, s_fd.fdjv
    print("FD3D rel l2 %.2e at u0, %.2e after 40 RK3 steps; scheme norm %.2e; float64, f(u) reused" % (rel, rel1, w))
    _ = jnp


# ------------------------------------------------------------------------------------------------ (3)
def base_tree():
    """the d65444c6 tree (committed bytes, git archive; read-only use of the repository)"""
    d = tmp("base")
    if os.path.isdir(os.path.join(d, SIREL)):
        return os.path.join(d, SIREL)
    paths = ["%s/%s" % (SIREL, p) for p in ("integrators", "ml3d", "experiments/S5_3d",
                                             "experiments/P3_physics_variety/shared_code")]
    tb = subprocess.run(["git", "-C", REPO, "archive", "--format=tar", BASE_COMMIT] + paths, capture_output=True,
                        check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tb)) as tf:
        tf.extractall(d, filter="data")
    return os.path.join(d, SIREL)


VOLATILE = ("utc", "code_commit", "job", "node", "_file", "path", "traceback",   # exact key names; + every wall* key;
            "record_sha256")   # = the sha of the reference record, which itself carries utc / code_commit


def _vol(kk):
    return kk in VOLATILE or str(kk).startswith("wall")


def _scrub(x, k=""):
    if isinstance(x, dict):
        return {kk: _scrub(v, kk) for kk, v in x.items() if not _vol(kk)}
    if isinstance(x, list):
        return [_scrub(v, k) for v in x]
    return x


NEW_OPT_KEYS = ("jf", "piece_stop", "pred_after_fallback", "inexact", "skip_after_fallback")
NEW_ROW_KEYS = ("arm_options", "reference_key")


def compare_tree_rows(pb, pn):
    """the base run's row with its own folders mapped onto the new run's (ob -> on, wb -> wn: absolute paths such as
    the toy reference's base_dir are the only expected string difference), then equal field by field"""
    tb = open(pb, encoding="utf-8").read()
    for a_, b_ in ((tmp("wb"), tmp("wn")), (tmp("ob"), tmp("on"))):
        for f_ in (lambda s: s, lambda s: s.replace("\\", "/")):
            tb = tb.replace(json.dumps(f_(a_))[1:-1], json.dumps(f_(b_))[1:-1])
    rb, rn = json.loads(tb), json.load(open(pn))
    so = rn.get("scheme_options") or {}
    for k in NEW_OPT_KEYS:                           # the new options are present with their default values only
        if so:
            assert k in so, (k, pn)
        if k in so:
            so.pop(k)
    for k in NEW_ROW_KEYS:
        rn.pop(k, None)
    rb2, rn2 = _scrub(rb), _scrub(rn)
    if rb2 != rn2:
        bad = sorted(k for k in set(rb2) | set(rn2) if rb2.get(k) != rn2.get(k))
        det = {k: (rb2.get(k), rn2.get(k)) for k in bad[:3]}
        raise AssertionError("%s vs %s: fields differ: %s; %s" % (pb, pn, bad[:20], str(det)[:1500]))


def stages_for(tree, out, work, nd, sha, env):
    hfa = hfa_of(tree)
    run(hfa, ["ref", "--out", out, "--work", work, "--case", "TGV16", "--toy-base", "12"] + TOY, env)
    run(hfa, ["arms", "--out", out, "--work", work, "--case", "TGV16", "--arm", "plain_halves", "--Ns", "6,4"] + TOY, env)
    run(hfa, ["arms", "--out", out, "--work", work, "--case", "TGV16", "--arm", "nn2_halves", "--Ns", "6,4", "--net", nd,
              "--expect-sha", sha] + TOY, dict(env, HFA_TEST_OPTS=json.dumps(dict(FORCE, pass_gate=0.0))))
    run(hfa, ["ark3", "--out", out, "--work", work, "--case", "TGV16", "--allow-ark3", "--nmax", "96"] + TOY, env)


def test_identical(nd, sha):
    bt = base_tree()
    env = {"HFA_TEST_OPTS": json.dumps(FORCE)}
    stages_for(bt, tmp("ob"), tmp("wb"), nd, sha, env)
    stages_for(SI, tmp("on"), tmp("wn"), nd, sha, env)
    n = 0
    for pb in sorted(glob.glob(os.path.join(tmp("ob"), "json", "*", "*", "*", "*.json")) +
                     glob.glob(os.path.join(tmp("ob"), "json", "*", "*", "*.json"))):
        rel = os.path.relpath(pb, tmp("ob"))
        if "provenance" in rel:
            continue
        pn = os.path.join(tmp("on"), rel)
        assert os.path.exists(pn), pn
        compare_tree_rows(pb, pn)
        n += 1
    nb = sum(1 for _ in glob.glob(os.path.join(tmp("ob"), "json", "*", "runs", "*", "*.json")))
    assert n >= 10 and nb == 4, (n, nb)
    # the toy reference files are bit-identical too
    for pb in glob.glob(os.path.join(tmp("wb"), "*", "*", "*.npy")):
        pn = os.path.join(tmp("wn"), os.path.relpath(pb, tmp("wb")))
        assert open(pb, "rb").read() == open(pn, "rb").read(), pn
    r = json.load(open(glob.glob(os.path.join(tmp("on"), "json", "*", "runs", "plain_halves", "*.json"))[0]))
    assert r["code_commit"] is None or len(r["code_commit"]) == 40, r["code_commit"]
    assert r["reference_key"]["case"] == "TGV16" and "source" in r["reference_key"], r["reference_key"]
    print("(3) switches off => byte-identical to d65444c6: %d rows (ref, 4 arm runs, ARK3 runs, matches) equal field "
          "by field (walls / times / commit excepted; the new rows carry the 5 new option names at their defaults, "
          "arm_options {} and the reference key); reference files bit-identical" % n)


# ------------------------------------------------------------------------------------------------ (4)
def test_new_arms(nets):
    """arm 3 and arm 4 = nn2_halves_all with two different nets (the job's two weight sets stand-ins); N 8 (5 formula
    steps: attempt, 2 skipped, the re-attempt after the fallback (quintic), skipped) and N 6"""
    import hfa as H
    out, work = tmp("on"), tmp("wn")
    # at N 8 (dt 3 h) the attempt rates are ~0.17 (< FORCE's 0.3, no fallback: found 3 Nov); FORCE4 rejects every attempt
    # at its first rate test, so the fallback, the relative piece stop, the skip rule and the quintic re-attempt all run
    env = {"HFA_TEST_OPTS": json.dumps(dict(FORCE4, pass_gate=0.0))}
    rows = {}
    for nd, sha in nets:
        run(hfa_of(SI), ["arms", "--out", out, "--work", work, "--case", "TGV16", "--arm", "nn2_halves_all", "--Ns", "8,6",
                         "--net", nd, "--expect-sha", sha] + TOY, env)
        rows[("nn2_halves_all", sha)] = [json.load(open(H.run_path(out, H.arm_id("nn2_halves_all", sha), "TGV16", N)))
                                         for N in (8, 6)]
    assert len({r["net"]["sha256"] for rr in rows.values() for r in rr}) == 2
    nfb = sum(1 for rr in rows.values() for r in rr for s in r["steps_detail"] if s["fell_back"])
    assert nfb > 0, "test (4) must exercise the fallback"
    import hfr_report as RP
    summary = {}
    for (arm, sha_), rr in rows.items():
        opts = H.ARMS[arm]["opts"]
        for r in rr:
            so = r["scheme_options"]
            for k, v in opts.items():
                assert so[k] == v, (arm, k, so[k])
            assert r["arm_options"] == opts and r["x64"] is True
            led = {}
            for d in (r.get("ledger_by_comp") or {}).values():
                for k, n in d.items():
                    led[k] = led.get(k, 0) + n
            sd = r["steps_detail"]
            pcs = [pc for s in sd for pc in s["pieces"]]
            s_ = summary.setdefault(arm + "__" + sha_[:8], {})
            if opts.get("jf") == "fd":
                assert "jv" not in led and led.get("f_fd", 0) > 0, (arm, sorted(led))
                assert r["fd_jv"]["n_jv_fd"] == led["f_fd"] and r["fd_jv"]["n_f_fd_base"] == led.get("f_fd_base", 0)
                s_["f_fd"] = s_.get("f_fd", 0) + led["f_fd"]
                s_["f_fd_base"] = s_.get("f_fd_base", 0) + led.get("f_fd_base", 0)
            else:
                assert "f_fd" not in led and led.get("jv", 0) > 0, arm
            if opts.get("piece_stop") == "relative":
                n_, bad = RP.piece_checks(r)
                assert n_ > 0 and not bad, (arm, n_, bad[:3])
                kinds = {pc.get("stop_kind") for pc in pcs if pc.get("ok")}
                assert kinds <= {"theta", "floor", "abs_noest"}, kinds
                srcs = {pc.get("e_ref_src") for pc in pcs}
                s_["stops"] = sorted(kinds)
                s_["e_ref_src"] = sorted(str(x) for x in srcs)
            else:
                assert not any("stop_rule" in pc for pc in pcs), arm
            if opts.get("inexact") == "on":
                L = [x for s in sd for x in s.get("solves_inexact") or []]
                assert L and all(1e-12 <= x[2] <= 1e-6 for x in L), (arm, L[:3])
                ntot = int(led.get("solve_r", 0)) + int(led.get("solve_c", 0))
                assert len(L) < ntot, (len(L), ntot)          # pass 0 / predictor / estimate / ramp: not inexact
                roles = {x[0] for x in L}
                assert roles <= {"pass", "substep"}, roles     # never est / est_first / pred / start / refresh
                s_["inexact_solves"] = "%d of %d, tol %.1e..%.1e" % (len(L), ntot, min(x[2] for x in L),
                                                                   max(x[2] for x in L))
            if opts.get("skip_after_fallback") == "on":
                sk = [s.get("skip_counts", {}).get("n_skipped", 0) for s in sd]
                assert sum(sk) > 0 or r["N"] != 8, (arm, sk)
                if r["N"] == 8 and all((s.get("skip_state_after") or {}).get("qhat") is None or
                                       s["skip_state_after"]["qhat"] >= 0.5 for s in sd):
                    # hand-written: every attempt is forced to fall back -> attempt, skip, skip, skip, attempt
                    assert [bool(s["attempts"]) for s in sd] == [True, False, False, False, True], [
                        bool(s["attempts"]) for s in sd]
                    s_["skip_sequence_N8"] = "attempt, skip, skip, skip, attempt (hand-written expectation met)"
                for i, s in enumerate(sd):                     # a skipped step has no attempt record
                    if s.get("skip_counts", {}).get("n_skipped"):
                        assert s["fell_back"] and not s["attempts"], s
                s_["skipped"] = s_.get("skipped", 0) + sum(sk)
            else:
                assert not any(s.get("skip_counts", {}).get("n_skipped") for s in sd)
            if opts.get("warm_start") == "on":
                assert led.get("warm_resid_r", 0) + led.get("warm_resid_c", 0) > 0, (arm, sorted(led))
                s_["warm_resid"] = s_.get("warm_resid", 0) + led.get("warm_resid_r", 0) + led.get("warm_resid_c", 0)
            if opts.get("pred") == "quintic":
                pr = [s.get("predictor") for s in sd]
                s_.setdefault("predictor", set()).update(str(x) for x in pr)
            pr = [s.get("predictor") for s in sd]
            assert pr[0] == "rational", pr                 # the first step after the start: rational (no history)
            for i in range(1, len(sd)):                    # the skip rule replayed from the recorded state
                st0 = sd[i - 1]["skip_state_after"]
                want = bool(st0["last_fell_back"] and not (st0["qhat"] is not None and st0["qhat"] < 0.5) and
                            st0["since"] + 1 < 4)
                assert (not sd[i]["attempts"]) == want, (i, st0, sd[i]["attempts"][:1])
                if sd[i]["attempts"] and sd[i - 1]["fell_back"]:
                    assert str(pr[i]).startswith(("quintic", "rational (fallback)", "linear", "u_n")), (i, pr)
    for s_ in summary.values():
        assert s_.get("predictor", set()) - {"rational", "None"}, s_  # the free predictor ran after a fallback
    print("(4) new arms on TGV16 (forced rejections): %s" % json.dumps({a: {k: (sorted(v) if isinstance(v, set) else v)
                                                                          for k, v in s.items()}
                                                                      for a, s in summary.items()}))
    return rows


# ------------------------------------------------------------------------------------------------ (5)
def test_reuse(nd, sha):
    import hfr as R
    env = {"HFR_TEST_CASES": "TGV16", "HFR_TEST_IDENTITY_N": "TGV16:6", "HFR_TEST_NET_SHA": sha,
           "HFA_TEST_OPTS": json.dumps(FORCE)}
    out = tmp("or")
    run(HFR, ["reuse", "--old-out", tmp("ob"), "--out", out], env)
    man = json.load(open(R.manifest_path(out)))
    assert man["n_items"] >= 10 and all(len(it["sha256"]) == 64 for it in man["items"]), man["counts"]
    run(HFR, ["reuse", "--old-out", tmp("ob"), "--out", out], env)                  # idempotent
    run(HFR, ["identity", "--out", out, "--work", tmp("wb"), "--case", "TGV16", "--arm", "plain_halves"] + TOY, env)
    run(HFR, ["identity", "--out", out, "--work", tmp("wb"), "--case", "TGV16", "--arm", "nn2_halves", "--net", nd,
              "--expect-sha", sha] + TOY, dict(env, HFA_TEST_OPTS=json.dumps(dict(FORCE, pass_gate=0.0))))
    ids = [json.load(open(p)) for p in glob.glob(os.path.join(out, "json", "*", "identity", "*.json"))]
    assert len(ids) == 2 and all(i["verdict"] == "PASS" for i in ids), [(i["arm_id"], i["verdict"], i["diffs"][:2])
                                                                         for i in ids]
    bit = [i["errors_bit_equal"] for i in ids]
    # tamper: a stored error changed by 1e-9 relative -> FAIL (rc 3) -> unreuse moves the rows aside
    out2, ob2 = tmp("or2"), tmp("ob2")                 # a tampered copy of the stored outputs (the source)
    shutil.copytree(tmp("ob"), ob2)
    ps = os.path.join(ob2, "json", "halves_fullT_vs_ark3_3d", "runs", "plain_halves", "TGV16_N0006.json")
    j = json.load(open(ps))
    j["err_T_rel_l2"] *= (1.0 + 1e-9)
    json.dump(j, open(ps, "w"))
    run(HFR, ["reuse", "--old-out", ob2, "--out", out2], env)
    p = os.path.join(out2, "json", "halves_fullT_vs_ark3_3d", "runs", "plain_halves", "TGV16_N0006.json")
    run(HFR, ["identity", "--out", out2, "--work", tmp("wb"), "--case", "TGV16", "--arm", "plain_halves"] + TOY, env,
        expect=3)
    run(HFR, ["unreuse", "--out", out2, "--case", "TGV16", "--arm-id", "plain_halves"], env)
    assert not os.path.exists(p) and glob.glob(os.path.join(out2, "json", "*", "reuse_failed", "runs", "plain_halves",
                                                            "*.json"))
    # requeue after the FAIL: reuse does not copy the set-aside rows back, unreuse is a no-op, a rerun row survives
    open(p, "w").write("{}")                                   # stands in for the arm's rerun row
    run(HFR, ["reuse", "--old-out", ob2, "--out", out2], env)
    assert open(p).read() == "{}", "reuse overwrote a rerun row"
    run(HFR, ["unreuse", "--out", out2, "--case", "TGV16", "--arm-id", "plain_halves"], env)
    assert open(p).read() == "{}", "unreuse moved a rerun row"
    run(HFR, ["unreuse", "--out", out, "--case", "TGV16", "--arm-id", "plain_halves"], env, expect=2)   # PASS: refused
    # a new arm into the reused OUT, then the stored-ARK3 match
    run(hfa_of(SI), ["arms", "--out", out, "--work", tmp("wb"), "--case", "TGV16", "--arm", "nn2_halves_all", "--Ns",
                     "6,4", "--net", nd, "--expect-sha", sha] + TOY, dict(env, HFA_TEST_OPTS=json.dumps(dict(
                         FORCE, pass_gate=0.0))))
    run(HFR, ["ark3stored", "--out", out, "--case", "TGV16"], env)
    ms = [json.load(open(p)) for p in glob.glob(os.path.join(out, "json", "*", "match_stored", "*", "*.json"))]
    assert ms and all(m["arm_id"].startswith("nn2_halves_all") for m in ms), ms
    for m in ms:
        assert m["verdict"].startswith(("exact (stored runs)", "no stored ARK3 run brackets this error")), m["verdict"]
    nark = len(glob.glob(os.path.join(out, "json", "*", "ark3", "TGV16", "*.json")))
    assert nark == len(glob.glob(os.path.join(tmp("ob"), "json", "*", "ark3", "TGV16", "N*.json")))
    # a foreign ARK3 file -> refused
    out3 = tmp("or3")
    run(HFR, ["reuse", "--old-out", tmp("ob"), "--out", out3], env)
    fp = os.path.join(out3, "json", "halves_fullT_vs_ark3_3d", "ark3", "TGV16", "N09999.json")
    shutil.copyfile(glob.glob(os.path.join(out3, "json", "*", "ark3", "TGV16", "N*.json"))[0], fp)
    pr = run(HFR, ["ark3stored", "--out", out3, "--case", "TGV16"], env, expect=2)
    assert "not a stored 27728303 ARK3 run" in pr.stderr, pr.stderr
    # match_stored on synthetic err(N) (no jax)
    def mk(d):
        return {N: ((e, True, {}) if e is not None else (None, False, {})) for N, e in d.items()}
    m = R.match_stored(mk({10: 1e-5, 11: 8e-6, 20: 1e-6}), 9e-6)
    assert m["exact"] and m["N_star"] == 11 and m["N_star_minus_1"] == 10, m
    m = R.match_stored(mk({10: 1e-5, 20: 1e-6}), 9e-6)
    assert not m["exact"] and m["nearest_meet"]["N"] == 20 and m["nearest_miss"]["N"] == 10, m
    assert m["verdict"] == "no stored ARK3 run brackets this error"
    m = R.match_stored(mk({10: None, 11: 1e-6}), 9e-6)
    assert m["exact"] and m["broke_N_star_minus_1"], m
    m = R.match_stored(mk({10: 1e-5, 11: 8e-6, 12: 1e-5, 20: 1e-6}), 9e-6)
    assert m["exact"] and m["non_monotone"] and 12 in m["non_monotone_N"], m
    m = R.match_stored(mk({10: 1e-5, 20: 2e-5}), 1e-7)
    assert not m["exact"] and m["nearest_meet"] is None, m
    print("(5) reuse %s; identity PASS x2 (errors bit-equal %s); a 1e-9-tampered stored error -> FAIL (rc 3), unreuse "
          "moves it aside (refused after a PASS); new arm -> %d stored-ARK3 matches (%s); ARK3 files = the stored ones "
          "only, a foreign one refused; match_stored rules (exact / none brackets / break / non-monotone / never)" % (
              man["counts"], bit, len(ms), sorted({m["verdict"][:40] for m in ms})))
    return out


# ------------------------------------------------------------------------------------------------ (6)
def write_prices(out, pr):
    from integrators.tools import cost3d as CO, ledger3d as LG
    keys, dev = set(), None
    for p in glob.glob(os.path.join(out, "json", "*", "*", "*", "*.json")):
        if p.endswith((".attempts.json", ".error.json")):
            continue
        r = json.load(open(p))
        if "ledger" not in r:
            continue
        dev = r.get("device") or dev
        keys |= {k for (_c, k), n in CO.counts_of(r).items() if n}
    n = 5 * 16 ** 3
    P = {k: 1e-4 for k in keys if k not in LG.INFO_KEYS and k not in ("f_fd", "f_fd_base")}   # FD f: priced AS f
    P["f"] = 1e-3
    for d in (1, 2, 4, 8):
        P[LG.vkey("axpy", n // d)] = 1e-6 + 1e-9 * (n // d)
    path = LG.price_table_path(pr, "TGV16", 16, dev)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "median_s", "gpu"])
        w.writeheader()
        for k, v in sorted(P.items()):
            w.writerow(dict(key=k, median_s=v, gpu=dev))


def test_report(out):
    pr = tmp("p")
    write_prices(out, pr)
    import hfa as H                                            # NaN safety: a broken new-arm row beside the real ones
    src = sorted(glob.glob(os.path.join(out, "json", H.CAMPAIGN, "runs", "nn2_halves_all__w*", "TGV16_N0006.json")))[0]
    j = json.load(open(src))
    j.update(N=5, completed=False, status="failed_run", err_T_rel_l2=float("nan"), broke_reason="test NaN row",
             steps_detail=[], finite_end=False)
    H.wjson(src.replace("N0006", "N0005"), j)
    env = {"HFR_TEST_CASES": "TGV16", "HFR_TEST_IDENTITY_N": "TGV16:6", "HFR_TEST_NET_SHA": os.environ["_HFR_SHA"]}
    p = run(os.path.join(HERE, "hfr_report.py"), ["--out", out, "--price-root", pr], env, expect=None)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    for f in ("md/HFR_RESULTS.md", "md/HFA_RESULTS.md", "csv/hfr_side_by_side.csv", "csv/hfr_pairs_same_dt.csv",
              "csv/hfr_ark3_stored.csv", "csv/hfa_runs.csv"):
        assert os.path.isfile(os.path.join(out, f)), f
    side = list(csv.DictReader(open(os.path.join(out, "csv", "hfr_side_by_side.csv"), encoding="utf-8")))
    new = [x for x in side if x["arm_id"].startswith("nn2_halves_all")]
    assert new and all(int(x["n_f_fd"]) > 0 and int(x["n_Jf_exact"]) == 0 for x in new), new
    runs = list(csv.DictReader(open(os.path.join(out, "csv", "hfa_runs.csv"), encoding="utf-8")))
    assert all(r["cost_status"] == "ok" for r in runs), [r["cost_status"] for r in runs]
    md = open(os.path.join(out, "md", "HFR_RESULTS.md"), encoding="utf-8").read()
    assert "Consistency check failures" not in md and "$" not in md
    print("(6) report: %d runs priced (FD f as f, no price row for f_fd), side-by-side / pairs / stored-ARK3 csv + md, "
          "checks pass" % len(runs))


def test_scheduled():
    """the deployed job's arm list is exactly [arm 3, arm 4] = nn2_halves_all with 66884ca4 and with 14ac168d (Sanaa's
    ruling 3 Nov): hfr.slurm pins ARMS (no override), and hfr_stages.sh in DRY mode schedules only those arm runs (plus
    the identity reruns of the two REUSED arms); no ablation arm, no ARK3 run"""
    import re
    sl = open(os.path.join(os.path.dirname(HERE), "hfr.slurm"), encoding="utf-8").read()
    assert re.search(r"^ARMS=nn2_halves_all$", sl, re.M) and "HFR_ARMS" not in sl.replace("# ", ""), "ARMS not pinned"
    v = {k: re.search(r"^%s=(\S+)" % k, sl, re.M).group(1) for k in ("NET0", "NETSHA0", "NETA", "NETSHAA")}
    assert v["NETSHA0"].startswith("66884ca4") and v["NETSHAA"].startswith("14ac168d"), v
    bash = next((b for b in (r"C:\Program Files\Git\bin\bash.exe", shutil.which("bash")) if b and os.path.exists(b)),
                None)
    env = env_base(dict(DRYRUN="1", PY=sys.executable.replace(os.sep, "/"), D=SI.replace(os.sep, "/"), OUT=tmp("dry"), WORK=tmp("dryw"), OLDOUT=tmp("dryo"),
                        OLDF=tmp("dryf"), NET0="NET0DIR", NETSHA0=v["NETSHA0"], NETA="NETADIR", NETSHAA=v["NETSHAA"],
                        ARMS="nn2_halves_all"))
    script = "source " + os.path.join(HERE, "hfr_stages.sh").replace("\\", "/") + "; echo RC=$rc"
    p = subprocess.run([bash, "-c", script], capture_output=True, text=True, env=env)
    assert "RC=0" in p.stdout, p.stdout[-2000:] + p.stderr[-2000:]
    runs = [x for x in p.stdout.splitlines() if x.startswith("== RUN") and "hfa.py arms" in x]
    got = set()
    for x in runs:
        a = x.split()
        got.add((a[a.index("--case") + 1], a[a.index("--arm") + 1], a[a.index("--expect-sha") + 1][:8]))
    want = {(c, "nn2_halves_all", s[:8]) for c in ("KHr_64", "TGVL_64") for s in (v["NETSHA0"], v["NETSHAA"])}
    assert got == want, (got, want)
    assert not any("ark3 " in x and "hfa.py" in x for x in p.stdout.splitlines()), "an ARK3 run is scheduled"
    ids = [x for x in p.stdout.splitlines() if x.startswith("== RUN") and "hfr.py identity" in x]
    assert len(ids) == 4 and all("--arm nn2_halves " in x or "--arm plain_halves" in x for x in ids), ids
    print("(8) scheduled arm list = [arm 3, arm 4] = nn2_halves_all x {%s, %s} on both cases (ARMS pinned in "
          "hfr.slurm, no override); identity reruns of the 2 reused arms only; no ablation arm, no ARK3 run" % (
              v["NETSHA0"][:8], v["NETSHAA"][:8]))


def test_stamp():
    import hfr_stamp as ST
    assert ST.main(["--check"]) == 0
    sys.path.insert(0, HFA_CODE)
    import hfa_stamp as HS
    assert HS.main(["--check"]) == 0
    print("(7) hfr.slurm and hfa.slurm sha gates match the files")


if __name__ == "__main__":
    if "--child-fd" in sys.argv:
        child_fd()
        sys.exit(0)
    steps = [a.split("=", 1)[1].split(",") for a in sys.argv[1:] if a.startswith("steps=")]
    if steps:                                            # chunked mode (the laptop's memory reaper stops long background
        # runs): HFR_TMP = one persistent folder, the named steps only; every hfa / hfr stage resumes (finished rows
        # skipped), so a step may be repeated until it passes; 'cleanup' deletes the folder
        TMP = os.environ["HFR_TMP"]
        os.makedirs(TMP, exist_ok=True)
        st_ = steps[0]
        nd, sha = toy_net(tmp("models", "n2_toy_picard"))
        nd2, sha2 = toy_net(tmp("models", "n2_toy_picard_b"), scale=3e-3)
        os.environ["_HFR_SHA"] = sha
        if "3" in st_:
            test_identical(nd, sha)
        if "4" in st_:
            test_new_arms([(nd, sha), (nd2, sha2)])
        if "5" in st_:
            test_reuse(nd, sha)
        if "6" in st_:
            test_report(tmp("or"))
        if "cleanup" in st_:
            shutil.rmtree(("\\\\?\\" + os.path.abspath(TMP)) if os.name == "nt" else TMP, ignore_errors=True)
            print("deleted test artefacts: %s (exists after cleanup: %s)" % (TMP, os.path.exists(TMP)))
        print("STEPS PASSED %s" % st_)
        sys.exit(0)
    TMP = tempfile.mkdtemp(prefix="hfr_", dir=os.path.join(tempfile.gettempdir(), "claude"))
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    try:
        test_plan()
        test_fd_toy()
        if not only or "jax" in only:
            nd, sha = toy_net(tmp("models", "n2_toy_picard"))
            nd2, sha2 = toy_net(tmp("models", "n2_toy_picard_b"), scale=3e-3)
            assert sha2 != sha
            os.environ["_HFR_SHA"] = sha
            test_identical(nd, sha)
            test_new_arms([(nd, sha), (nd2, sha2)])
            out = test_reuse(nd, sha)
            test_report(out)
        test_scheduled()
        test_stamp()
        print("ALL TESTS PASSED")
    finally:
        shutil.rmtree(("\\\\?\\" + os.path.abspath(TMP)) if os.name == "nt" else TMP, ignore_errors=True)
        print("deleted test artefacts: %s (exists after cleanup: %s)" % (TMP, os.path.exists(TMP)))
