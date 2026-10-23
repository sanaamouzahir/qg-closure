"""16^3 Taylor-Green wiring test of the NK initial-guess option and the nk_guess driver on the REAL 3-D stack (laptop JAX
venv, CPU; lesson 22 Oct: stubs passed, jobs failed -> real modules):

    set INTEGRATORS_EXPERIMENTS=<read-only copy of the ORCD experiments/ tree>
    V:\\vj\\Scripts\\python.exe -B experiments/S5_3d/nk_guess/code/test_nk_guess16.py [--keep DIR]

  1. nk_guess='off' is the committed rhem3_nk (git HEAD) bit for bit: end state, counters, ledger, NK loop summaries.
  2. nk_guess='dup' and 'net' (an untrained net): every step accepted by the NK stop, no fallback; r0 recorded per solve;
     the end state within 1e-6 (relative) of the 'off' run (same stop test, same tolerance: the guess only moves the
     iterate inside the solve tolerance); the guess's action is counted (actions/step = off + NK iterations).
  3. driver end to end (subprocesses, as the job runs them): nk_pilot.py run (recorder) -> nk_guess.py audit -> train (3
     epochs, wiring-only override) -> inloop base/dup/net -> table; outputs present, the verdict line written, and
     `train` REFUSES test-split data without the 16^3 wiring override.
"""
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import nk_guess as NG  # noqa: E402

ROOT = NG.ROOT
PY = sys.executable


def head_module():
    src = subprocess.run(["git", "-C", ROOT, "show", "HEAD:./"
                          "integrators/scheme/rhem3_nk.py"], capture_output=True, check=True).stdout
    d = tempfile.mkdtemp(prefix="nkhead_")
    p = os.path.join(d, "rhem3_nk_head.py")
    open(p, "wb").write(src)
    spec = importlib.util.spec_from_file_location("rhem3_nk_head", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run(case, M, cls, cend=20, **kw):
    from integrators.scheme import rhem3 as R3, march3 as M3
    nint, dt, _ = NG.S5R.rung(case, M, 3)
    t_end = case.t0 + nint * dt
    o = dict(R3.RULES_1D)
    o.update(NG.NP.NK_OPTS)
    o.update(kw)
    sch = cls(case.prob, **o)
    res = M3.march(sch, case.u0, case.t0, dt, t_end, start="ramp1d", on_step=lambda S, r, u: case.prob.take(),
                   on_start=lambda S, r: case.prob.take())
    return np.asarray(res["u"]), sch, res


def part12(M=4, cend=20):
    from integrators.scheme import rhem3_nk as NK
    from ml3d import models3d as M3D
    case = NG.case_of("TGV16")
    case.spec = dict(case.spec, cend=cend)
    old = head_module()
    ua, sa, ra = run(case, M, old.RHEM3NK)
    ub, sb, rb = run(case, M, NK.RHEM3NK)
    assert ra["status"] == rb["status"] == "ok", (ra["status"], rb["status"])
    assert np.array_equal(ua, ub), "nk_guess='off' differs from the committed rhem3_nk"
    assert sa.cnt.d == sb.cnt.d and sa.led.counts == sb.led.counts, "counters / ledger differ"
    strip = lambda L: [{k: v for k, v in x.items() if k not in ("wall_s", "r0", "proj_ratio")} for x in L]  # noqa: E731
    assert strip(sa.nk_steps) == strip(sb.nk_steps), "NK loop summaries differ"
    print("1. nk_guess='off' == committed rhem3_nk (HEAD) bit for bit on TGV16 M=%s: end state, counters, ledger, NK loops"
          % M)
    nrm = float(np.linalg.norm(ub))
    for arm in ("dup", "net"):
        kw = {"nk_guess": arm}
        if arm == "net":
            net = M3D.build("N2", arch="dil4", variant="sep", seed=0, name="untrained")
            kw.update(guess_net=net, fields=NG.fields_of(case))
        uc, sc, rc = run(case, M, NK.RHEM3NK, **kw)
        assert rc["status"] == "ok" and sc.cnt.d["n_subfb"] == 0, (arm, rc["status"], sc.cnt.d["n_subfb"])
        assert all(L["status"] == "ok" for L in sc.nk_steps), [L["clause"] for L in sc.nk_steps]
        r0 = [x for L in sc.nk_steps for x in L["r0"]]
        assert r0 and all(x is not None and np.isfinite(x) for x in r0), r0
        rel = float(np.linalg.norm(uc - ub)) / nrm
        assert rel <= 1e-6, (arm, rel)
        nit = sum(L["npass"] for L in sc.nk_steps)
        assert sc.cnt.d["n_actions"] == sb.cnt.d["n_actions"] + nit, (arm, sc.cnt.d["n_actions"], sb.cnt.d["n_actions"],
                                                                      nit)
        if arm == "net":
            assert sc.cnt.d["n_NN"] == nit and sc.cnt.d["n_MAC"] > 0, (sc.cnt.d["n_NN"], nit)
        print("2. arm %s on TGV16 M=%s: ok, r0 per solve %s, vectors/pass off %s vs %s, |u - u_off|/|u_off| = %.2e, "
              "actions %d = off %d + %d NK iterations" % (
                  arm, M, ["%.3g" % x for x in r0], [L["vectors_per_pass"] for L in sb.nk_steps],
                  [L["vectors_per_pass"] for L in sc.nk_steps], rel, sc.cnt.d["n_actions"], sb.cnt.d["n_actions"], nit))


def sh(args, ok=True):
    env = dict(os.environ, NK_NO_REFS="1")
    p = subprocess.run([PY, "-B"] + args, capture_output=True, text=True, env=env)
    if ok and p.returncode != 0:
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise AssertionError("failed: %s (rc %d)" % (" ".join(args), p.returncode))
    return p


def part3(keep=None):
    d = keep or tempfile.mkdtemp(prefix="nkguess16_")
    out, data = os.path.join(d, "out"), os.path.join(d, "data")
    NPY = os.path.join(NG.NKP_CODE, "nk_pilot.py")
    NGY = os.path.join(CODE, "nk_guess.py")
    for M in (4,):
        sh([NPY, "run", "--case", "TGV16", "--M", str(M), "--out", os.path.join(out, "datacells"), "--data", data,
            "--campaign", NG.CAMPAIGN])
    meta_ok = False
    for f in os.listdir(os.path.join(data, "TGV16__TEST_SPLIT_not_for_training", "M4")):
        if f.endswith(".npz") and not f.endswith(".pending.npz"):
            z = np.load(os.path.join(data, "TGV16__TEST_SPLIT_not_for_training", "M4", f))
            meta_ok = json.loads(str(z["meta_json"]))["campaign"] == NG.CAMPAIGN
            break
    assert meta_ok, "the --campaign label did not reach the data files"
    sh([NGY, "audit", "--out", out, "--data-roots", data])
    p = sh([NGY, "train", "--out", out, "--data-roots", data, "--train", "TGV16:4", "--val", "TGV16:4", "--epochs", "2",
            "--variants", "sep"], ok=False)
    assert p.returncode != 0 and "REFUSED" in (p.stdout + p.stderr), "train accepted test-split data"
    sh([NGY, "train", "--out", out, "--data-roots", data, "--train", "TGV16:4", "--val", "TGV16:4", "--test", "TGV16:4",
        "--epochs", "2", "--variants", "sep", "--batch", "1", "--patience", "2", "--wiring-allow-test"])
    for arm in NG.ARMS:
        sh([NGY, "inloop", "--out", out, "--case", "TGV16", "--M", "4", "--arm", arm])
    sh([NGY, "table", "--out", out])
    md = open(os.path.join(out, "md", "NK_GUESS_TABLE.md"), encoding="utf-8").read()
    for s in ("## 1. Audit", "## 2. A-priori", "## 3. In-loop", "Pre-registered verdict"):
        assert s in md, s
    T = json.load(open(os.path.join(out, "json", "train.json")))
    assert T["selected"] in T["nets"] and os.path.exists(os.path.join(out, "models", T["selected"], "weights.pkl"))
    for arm in NG.ARMS:
        r = json.load(open(os.path.join(out, "json", "inloop_TGV16__M4__%s.json" % arm)))
        assert r["status"] == "ok", (arm, r.get("error"))
    print("3. driver end to end on TGV16 (data M4 -> audit -> train sep (2 epochs, batch 1) -> inloop base/dup/net -> table): ok; "
          "test-split refusal ok; outputs in %s" % d)
    print(md[md.index("## 3. In-loop"):][:3000])
    if keep is None:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", default=None)
    ap.add_argument("--only", default="123")
    a = ap.parse_args()
    if "1" in a.only or "2" in a.only:
        part12()
    if "3" in a.only:
        part3(a.keep)
    print("ALL PASS")
