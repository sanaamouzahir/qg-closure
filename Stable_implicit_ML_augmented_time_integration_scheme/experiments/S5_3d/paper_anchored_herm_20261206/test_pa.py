"""test_pa.py -- laptop tests of the paper-anchored campaign on the REAL modules (JAX-Fluids of the ORCD env, e2 / e6 /
integrators, lk_* / d1_run unchanged), CPU, float64, at reduced grids (PA_TEST_NSCALE), THROUGH the real phases
(pa_run stage / smoke / child / pool writers; nothing hand-made):
  c0_equals_lk   C0's f(u0) built by pa_ctx == lk_ctx's (d1_case drho 1, chi 2e-5) bit for bit (same physics path)
  smoke_2d       stage + smoke --only C0,C3,V1 (+ the TERM / resume test): D measured within 2 % of target after the
                 rescale, IC == the paper's formulas (<= 1e-12), HERM steps ok, RK3 finite, scaled.json written
  smoke_3d       stage + smoke --only A0,A1,V2
  pool_2d        the pool on C0 with T_END 0.3: every task ends, states at t 0 / 0.3-grid, records written
    <jax py> -B test_pa.py --out DIR [--only name,...]"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = {}


def check(name, ok, **info):
    RES[name] = dict(ok=bool(ok), **info)
    print("  %-14s %s  %s" % (name, "ok  " if ok else "FAIL", info), flush=True)


def run(args, env=None, timeout=7200):
    p = subprocess.run([sys.executable, "-B", os.path.join(HERE, "pa_run.py")] + args, env=env, timeout=timeout,
                       capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr)[-2500:]


def rj(p):
    try:
        return json.load(open(p))
    except Exception:  # noqa: BLE001
        return {}


def c0_equals_lk():
    code = r"""
import sys, os, numpy as np
sys.path.insert(0, %r); sys.path.insert(0, %r)
import pa_ctx as X, lk_ctx as LC
mode = sys.argv[1]
if mode == "pa":
    cx = X.make_ctx("C0", 2e-5, n_scale=0.25)
else:
    sys.path.insert(0, %r); import d1_case as C; C.install()
    cx = LC.make_ctx(64, 2e-5, flux="smooth")
np.save(sys.argv[2], np.asarray(cx.ops._f(cx.S.u)))
""" % (HERE, os.path.join(os.path.dirname(HERE), "lecoanet_kh2d"),
       os.path.join(os.path.dirname(HERE), "lecoanet_kh2d_drho1_20261206"))
    import numpy as np
    out = {}
    for m in ("pa", "lk"):
        p = os.path.join(A.out, "f_%s.npy" % m)
        r = subprocess.run([sys.executable, "-B", "-c", code, m, p], capture_output=True, text=True)
        if r.returncode:
            check("c0_equals_lk", False, err=(r.stdout + r.stderr)[-800:])
            return
        out[m] = np.load(p)
    d = float(np.max(np.abs(out["pa"] - out["lk"])))
    check("c0_equals_lk", d == 0.0, max_abs_diff=d, shape=list(out["pa"].shape))


def smoke(part, only):
    o = os.path.join(A.out, "run_" + part)
    env = dict(os.environ, PA_TEST_NSCALE="0.25")
    rc, tail = run(["stage", "--out", o, "--part", part], env)
    if rc:
        check("smoke_" + part, False, stage_rc=rc, tail=tail)
        return
    rc, tail = run(["smoke", "--out", o, "--part", part, "--only", only], env)
    s = rj(os.path.join(o, "smoke", "smoke_%s.json" % part))
    sc = rj(os.path.join(o, "scaled.json"))
    info = {c: dict(ok=r.get("ok"), D=r.get("D_measured"), Dt=r.get("D_target"), coef=r.get("coef_final"))
            for c, r in (s.get("cases") or {}).items()}
    check("smoke_" + part, rc == 0 and all(c in sc for c in only.split(",")), rc=rc, cases=info,
          tail=None if rc == 0 else tail)


def resume_2d():
    o = os.path.join(A.out, "run_2d")
    env = dict(os.environ, PA_TEST_NSCALE="0.25")
    sys.path.insert(0, HERE)
    import pa_run as R

    class Ns(object):
        pass
    a = Ns()
    a.out, a.part = o, "2d"
    os.environ["PA_TEST_NSCALE"] = "0.25"
    r = R.resume_test(a)
    check("resume_2d", r.get("ok"), result=r)


def pool_2d():
    o = os.path.join(A.out, "run_2d")
    env = dict(os.environ, PA_TEST_NSCALE="0.25", PA_TEST_TEND="0.3")
    import shutil
    ok_case = rj(os.path.join(o, "scaled.json"))
    sub = os.path.join(A.out, "pool_2d")
    os.makedirs(os.path.join(sub, "done"), exist_ok=True)
    os.makedirs(os.path.join(sub, "inputs"), exist_ok=True)
    json.dump({"C0": ok_case["C0"]}, open(os.path.join(sub, "scaled.json"), "w"))
    shutil.copy(os.path.join(o, "inputs", "herm_scheme_options.json"), os.path.join(sub, "inputs"))
    json.dump(dict(ok=True), open(os.path.join(sub, "done", "phase_smoke_2d.json"), "w"))
    # the pool with the 2-D order cut to C0 (children are fresh processes: they only read RUN files)
    code = ("import sys; sys.path.insert(0, %r); import pa_run as R, pa_spec as P; P.ORDER_2D = ('C0',); "
            "sys.exit(R.main(['pool', '--out', %r, '--part', '2d']))" % (HERE, sub))
    r = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, timeout=7200)
    done = rj(os.path.join(sub, "done", "phase_pool_2d.json"))
    ends = sorted(os.path.relpath(os.path.join(dp, f), sub) for dp, _, fs in os.walk(sub) for f in fs
                  if f in ("end.json", "fail.json") or f.startswith("state_t"))
    recs = [os.path.relpath(os.path.join(dp, f), sub) for dp, _, fs in os.walk(sub) for f in fs if f == "steps.csv"]
    check("pool_2d", r.returncode == 0 and done.get("ok"), rc=r.returncode, done=done, files=ends, records=recs,
          tail=(r.stdout + r.stderr)[-1500:] if r.returncode else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="c0_equals_lk,smoke_2d,resume_2d,pool_2d,smoke_3d")
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    os.environ.setdefault("PA_TEST_NO_OPTS", "")
    for name in A.only.split(","):
        if name == "c0_equals_lk":
            c0_equals_lk()
        elif name == "smoke_2d":
            smoke("2d", "C0,C3,V1")
        elif name == "smoke_3d":
            smoke("3d", "A0,A1,V2")
        elif name == "resume_2d":
            resume_2d()
        elif name == "pool_2d":
            pool_2d()
    json.dump(RES, open(os.path.join(A.out, "test_pa.json"), "w"), indent=1, default=str)
    bad = [k for k, v in RES.items() if not v["ok"]]
    print("test_pa: %d/%d ok%s" % (len(RES) - len(bad), len(RES), (" FAILED " + ",".join(bad)) if bad else ""))
    sys.exit(1 if bad else 0)
