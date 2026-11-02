"""test_fbs.py -- laptop tests of the 3-D fallback study (spec experiments/S5_3d/spec/FALLBACK_STUDY_3D_spec.md v1, 3): tiny
toys (ml3d/toy3d, 4^3) against the REAL modules (integrators/scheme/rhem3.py, march3, c3d.py, ml3d/g7 nets; no stub).
Every artefact goes to one temporary folder under %TEMP%/claude, deleted at the end (the list is printed).

    <jax venv python> -B experiments/S5_3d/fallback_study/code/test_fbs.py
(1) switch off => BYTE-IDENTICAL to e358c11c: the same toy march (with sub-step fallbacks, net in the loop, recorder on)
    with e358c11c's rhem3.py (git show) and with this rhem3.py, default and substep_net='off': every state bit for bit,
    every step record (wall / timing keys apart), ledger and counters equal; c3d.completed_step default = explicit 'off'.
(2) switch on acts only where it should: net calls inside the fallback sub-steps (ledger nn key, rec['substep_net']),
    never in the start ramp; steps without a fallback identical to off; states finite.
(3) NaN safety: a net that returns NaN -> every sub-step correction set to 0 and counted; the sub-step states equal the
    switch-off states bit for bit; no failure, no halving caused.
(4) end to end: c3d select + measure on the toy (the stand-in for job 27483236), then fbs run (paired step by step, every
    paired replay equal), the wrong net sha refused, resume skips, fbs report (tables, csv, 3 figures per cell,
    captions, consistency checks ok)."""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(HERE))
SI = os.path.dirname(os.path.dirname(S5))
for _d in (SI, os.path.join(S5, "code"), os.path.join(S5, "cost_like_1d", "code"), HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
sys.dont_write_bytecode = True
_MAINEXP = os.environ.get("C3D_MAIN_EXPERIMENTS", os.path.join(
    "C:" + os.sep, "Users", "mouza", "Downloads", "qg-closure", "Stable_implicit_ML_augmented_time_integration_scheme",
    "experiments"))
os.environ.setdefault("S5_EXPERIMENTS", _MAINEXP)
os.environ.setdefault("INTEGRATORS_EXPERIMENTS", _MAINEXP)
import numpy as np  # noqa: E402

import c3d as C  # noqa: E402
import fbs  # noqa: E402
import fbs_report as FR  # noqa: E402

BASE = "e358c11c"
TOY = {"N": 4, "M": [6.0], "Nt": 7, "kappa0": 0.05}       # set from the probe: falls back, multi-pass sub-steps
TMP = tempfile.mkdtemp(prefix="fbs_test_", dir=os.path.join(tempfile.gettempdir(), "claude"))
MADE = []


def toy_cx():
    os.environ["C3D_TOY"] = json.dumps(TOY)
    cx = C.context("toy:toyA:0", None)
    cx["cell"] = "toy:toyA:0"
    return cx


def toy_net(nan=False):
    from ml3d.g7 import models as Mo
    d = os.path.join(TMP, "models", "n2_toy_%s" % ("nan" if nan else "ok"))
    net = Mo.build("N2", "dil2t", 23, 5, form="sep", name="n2_toy")
    consts = [[-2.2300746529412754, 1.301324179513963, 0.13735315277486473, -0.46999426802396826],
              [0.5819412996412253, 0.389915467272832, 0.5015522498529458, 0.5597939229268585]]
    P = [((W * float("nan")) if nan else (W * 1e-1), b * 0.0) for W, b in net.params]
    net.set_params(P)
    Mo.save_net(d, net, dict(variant="picard", complete=True, features_version="A-N.2-g7port-3d", consts=consts, loop=0))
    if d not in MADE:
        MADE.append(d)
    return d


def old_rhem3():
    """e358c11c's rhem3.py (git show), imported under another name; everything it imports is unchanged at this branch"""
    rel = "Stable_implicit_ML_augmented_time_integration_scheme/integrators/scheme/rhem3.py"
    top = subprocess.check_output(["git", "-C", SI, "rev-parse", "--show-toplevel"], text=True).strip()
    src = subprocess.check_output(["git", "-C", top, "show", "%s:%s" % (BASE, rel)])
    sd = os.path.join(TMP, "e358", "scheme")            # rhem3 reads its coefficients from <its dir>/../weights
    os.makedirs(sd, exist_ok=True)
    shutil.copytree(os.path.join(SI, "integrators", "weights"), os.path.join(TMP, "e358", "weights"))
    p = os.path.join(sd, "rhem3_e358.py")
    with open(p, "wb") as fh:
        fh.write(src)
    MADE.append(os.path.join(TMP, "e358"))
    spec = importlib.util.spec_from_file_location("rhem3_e358", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m, hashlib.sha256(src).hexdigest()


def march(cx, sch):
    out = []
    if hasattr(sch, "sub_log") and sch.sub_log is None:
        sch.sub_log = []                                 # the record-only per-solve log (off by default)
    res = C.march_with(cx, sch, C.Grab(sel=()), lambda i, S, S2, r, a: out.append((np.asarray(S2["u"]).copy(), r)))
    return res, out


def strip(r):
    return {k: v for k, v in r.items() if "wall" not in k and "time" not in k and k != "substep_net"}


def same_rec(a, b):
    return json.dumps(C.jsonable(strip(a)), sort_keys=True, default=str) == json.dumps(C.jsonable(strip(b)),
                                                                                       sort_keys=True, default=str)


def _fb(steps):
    return [j for j, (_, r) in enumerate(steps) if r.get("kind") == "three_step_substep_fallback"]


# ------------------------------------------------------------------------------------------------ (1)
def test_off_identical():
    from ml3d.g7 import models as Mo
    R3o, sh = old_rhem3()
    net = Mo.load_net(toy_net())
    cx = toy_cx()
    so = R3o.RHEM3(cx["prob"], fields=cx["fields"], pass_net=net, rules="g7")
    ro, A = march(cx, so)
    runs = {}
    for lab, kw in (("default", {}), ("explicit off", {"substep_net": "off"})):
        cx = toy_cx()
        s = C.make_scheme(cx, net, **kw)
        runs[lab] = (march(cx, s), s)
    fb = _fb(A)
    assert fb, "the toy must fall back (else the test proves nothing): %s" % [r.get("kind") for _, r in A]
    for lab, ((rn, B), sn) in runs.items():
        assert ro["status"] == rn["status"] and len(A) == len(B), (lab, ro["status"], rn["status"])
        for (ua, ra), (ub, rb) in zip(A, B):
            assert np.array_equal(ua, ub), lab
            assert "substep_net" not in rb and same_rec(ra, rb), lab
        assert so.cnt.d == sn.cnt.d, lab
        assert so.led.snapshot() == sn.led.snapshot(), lab
    print("(1) switch off = e358c11c byte for byte (rhem3 at %s sha %s): %d steps (%d fell back), states, records, "
          "ledger, counters equal (default and explicit 'off')" % (BASE, sh[:12], len(A), len(fb)))


def test_completed_step_default():
    from ml3d.g7 import models as Mo
    net = Mo.load_net(toy_net())
    cx = toy_cx()
    sch = C.make_scheme(cx, net)
    box = {"hid": None, "S": []}
    s0 = sch.step

    def hook(S, dt, tight=False):
        box["hid"] = C.hidden_of(sch)
        box["S"].append((S, box["hid"]))
        return s0(S, dt, tight=tight)
    sch.step = hook
    C.march_with(cx, sch, C.Grab(sel=()), lambda *a: None)
    S, hid = box["S"][-1]
    h = float(cx["dt"])
    keep = C.REPLAY_REPS
    C.REPLAY_REPS = 1
    try:
        a = C.completed_step(cx, net, S, h, hid, None, None, cx["prob"].norm, cx["prob"].norm)
        b = C.completed_step(cx, net, S, h, hid, None, None, cx["prob"].norm, cx["prob"].norm, substep_net="off",
                             detail=True)
    finally:
        C.REPLAY_REPS = keep
    nz = lambda d: {k: v for k, v in d.items() if "wall" not in k and k not in ("compile_s", "detail")}   # noqa: E731
    assert json.dumps(C.jsonable(nz(a)), sort_keys=True) == json.dumps(C.jsonable(nz(b)), sort_keys=True)
    assert "detail" not in a and "sub_log" in b["detail"]
    print("(1b) c3d.completed_step: default output = explicit 'off' (detail only added on request; kind %s)" % a["kind"])


# ------------------------------------------------------------------------------------------------ (2)
def test_on_acts():
    from ml3d.g7 import models as Mo
    net = Mo.load_net(toy_net())
    cx = toy_cx()
    s_off = C.make_scheme(cx, net)
    _, A = march(cx, s_off)
    cx = toy_cx()
    s_on = C.make_scheme(cx, net, substep_net="on")
    res, B = march(cx, s_on)
    fb = _fb(B)
    assert fb and res["status"] == "ok", (res, [r.get("kind") for _, r in B])
    assert s_on.subnet["n_pass"] > 0, s_on.subnet
    assert all(x["n_net"] == 0 for x in s_on.sub_log if x["kind"] == "ramp"), "net in the start ramp"
    assert all("substep_net" in B[j][1] for j in fb)
    assert sum(B[j][1]["substep_net"]["n_pass"] for j in fb) == s_on.subnet["n_pass"]
    nnk = [k for k in s_on.led.snapshot() if "nn[" in str(k)]
    assert nnk, "net charges missing"
    first = fb[0]
    for j in range(first):                               # before the first fallback nothing can differ
        assert np.array_equal(A[j][0], B[j][0]) and same_rec(A[j][1], B[j][1])
    assert not np.array_equal(A[first][0], B[first][0]), "switch A changed nothing on a fallback step"
    assert all(np.all(np.isfinite(u)) for u, _ in B)
    print("(2) switch on: %d net passes in the sub-steps of %d fallback step(s), none in the start ramp; steps before "
          "the first fallback identical; the fallback state changes; finite" % (s_on.subnet["n_pass"], len(fb)))


# ------------------------------------------------------------------------------------------------ (3)
def test_nan_net():
    from ml3d.g7 import models as Mo
    net = Mo.load_net(toy_net(nan=True))
    cx = toy_cx()
    s_off = C.make_scheme(cx, net)
    r_off, A = march(cx, s_off)
    cx = toy_cx()
    s_on = C.make_scheme(cx, net, substep_net="on")
    r_on, B = march(cx, s_on)
    assert r_off["status"] == r_on["status"] and len(A) == len(B)
    assert s_on.subnet["n_nonfinite"] > 0 and s_on.subnet["n_pass"] == 0, s_on.subnet
    for (ua, ra), (ub, rb) in zip(A, B):
        assert np.array_equal(ua, ub)
        assert ra.get("kind") == rb.get("kind")
    assert s_on.cnt.d["n_starthalve"] == s_off.cnt.d["n_starthalve"]
    print("(3) NaN net: %d sub-step corrections non-finite -> c = 0, counted; states equal switch off bit for bit (%d "
          "steps), no extra halving" % (s_on.subnet["n_nonfinite"], len(B)))


# ------------------------------------------------------------------------------------------------ (4)
def _prices(n):
    P = {"f": 1e-3, "jv": 2e-3, "hv": 4e-3, "L_apply": 5e-4, "L_form[3d]": 1e-3, "solve_r": 1e-4, "solve_c": 2e-4,
         "gmres_it_r": 5e-4, "gmres_it_c": 1e-3, "solve_setup_r": 1e-4, "solve_setup_c": 2e-4, "kappa": 3e-4,
         "speed": 3e-4, "admissible": 1e-5, "dL_apply": 2e-3, "feat[pass_channels_g7]": 7e-3, "nn[n2_toy]": 9e-3}
    for kind in ("axpy", "scale", "vop", "norm", "dot"):
        for div in (1, 2, 4, 8):
            P["%s[n=%d]" % (kind, n // div)] = 1e-5 + (n // div) * 1e-8
    return P


def test_end_to_end():
    old, new = os.path.join(TMP, "old"), os.path.join(TMP, "new")
    MADE.extend([old, new])
    os.environ["C3D_TOY"] = json.dumps(TOY)
    nd = toy_net()
    sha = hashlib.sha256(open(os.path.join(nd, "weights.pkl"), "rb").read()).hexdigest()
    keep = (C.PICARD_PASSES, C.WALL_REPS, C.NEWTON_REPS, C.REPLAY_REPS)
    C.PICARD_PASSES, C.WALL_REPS, C.NEWTON_REPS, C.REPLAY_REPS = 12, 1, 1, 1
    try:
        assert C.main(["select", "--out", old, "--cell", "toy:toyA:0"]) == 0
        rc = C.main(["measure", "--out", old, "--cell", "toy:toyA:0", "--arm", "picard_loop1", "--net", nd, "--force",
                     "--all-steps"])
        assert rc in (0, 1), rc
        assert fbs.main(["run", "--out", new, "--old", old, "--cell", "toy:toyA:0", "--net", nd,
                         "--expect-sha", "0" * 64]) == 2, "a wrong net sha must be refused"
        rc = fbs.main(["run", "--out", new, "--old", old, "--cell", "toy:toyA:0", "--net", nd, "--expect-sha", sha])
        assert rc == 0, rc
        assert fbs.main(["run", "--out", new, "--old", old, "--cell", "toy:toyA:0", "--net", nd,
                         "--expect-sha", sha]) == 0
    finally:
        C.PICARD_PASSES, C.WALL_REPS, C.NEWTON_REPS, C.REPLAY_REPS = keep
    m = C.load(fbs.march_path(new, "toy:toyA:0"))
    assert m["paired_with_27483236"] is True, [x.get("paired_with_27483236") for x in m["per_step"]]
    nform = m["n_formula_planned"]
    nfb = sum(1 for x in m["per_step"] if x["kind"] == "three_step_substep_fallback")
    for arm in fbs.ARMS:
        for i in range(nform):
            it = C.load(fbs.item_path(new, arm, "toy:toyA:0", i))
            assert "detail" in it["completed"] and C._fin(it["completed"]["e_ref"]), (arm, i)
            if arm != "picard_nn2_substep_net" and it["pairing"] is not None:
                assert it["pairing"]["paired"], (arm, i, it["pairing"])
    pf = lambda it: _prices(int(it["n_vec"]))            # noqa: E731
    rc = FR.report(new, old, prices_for=pf)
    md = open(os.path.join(new, "md", fbs.CAMPAIGN, "FALLBACK_STUDY_3D.md"), encoding="utf-8").read()
    assert rc == 0, md[-2000:]
    rows_a = [ln for ln in md.splitlines() if ln.startswith("| Picard + NN2, net also in the sub-step fallback |")]
    assert "FAIL" not in md and len(rows_a) == 2, md[-2500:]                   # the summary row + the ratio row
    assert md.count("- ok ") == 4, md[-800:]                                   # checks (a) (b) (c) (d)
    for k in FR.KINDS:
        assert os.path.exists(os.path.join(new, "png", fbs.CAMPAIGN, k, "toy__toyA__0.png")), k
    assert os.path.exists(os.path.join(new, "png", fbs.CAMPAIGN, "CAPTIONS.md"))
    assert os.path.exists(os.path.join(new, "csv", fbs.CAMPAIGN, "steps.csv"))
    print("(4) end to end: old-pipeline stand-in measured; fbs run paired step by step (%d steps, %d fell back), every "
          "paired replay equal, wrong sha refused, resume skips; report rc 0, consistency checks ok, 3 figures + captions "
          "+ csv" % (nform, nfb))


if __name__ == "__main__":
    import jax
    jax.config.update("jax_enable_x64", True)
    try:
        for t in (test_off_identical, test_completed_step_default, test_on_acts, test_nan_net, test_end_to_end):
            t()
        print("ALL PASS")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
        print("deleted test artefacts: %s (%s)" % (TMP, ", ".join(os.path.relpath(m, TMP) for m in MADE) or "nothing else"))
