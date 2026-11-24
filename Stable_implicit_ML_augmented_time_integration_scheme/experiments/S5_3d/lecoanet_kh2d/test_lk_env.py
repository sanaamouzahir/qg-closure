"""test_lk_env.py -- the regression test of job 30355373 (V_2: every smoke child died on make_ctx's float64 assert,
because the laptop wrapper exported JAX_ENABLE_X64=1 and the ORCD job does not).  The V children are launched here the
way lk_valid.launch does on ORCD, with the laptop-only variables REMOVED from their environment (JAX_ENABLE_X64,
JAX_PLATFORMS is kept to stay on the CPU), shrunk grids (LK_TEST_SCALE 16):
  x64       lk_ctx.enable_x64() in a fresh interpreter without JAX_ENABLE_X64: float64 on
  child     `lk_valid.py child --task rk3_s_16 --smoke` and `--task rk3_h_16 --smoke` without JAX_ENABLE_X64: rc 0, smoke.json
            ok, the state finite
    <jax py> -B test_lk_env.py OUT_DIR"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STRIP = ("JAX_ENABLE_X64",)
RES = {}


def check(name, ok, **info):
    RES[name] = dict(ok=bool(ok), **info)
    print("  %-6s %s  %s" % (name, "ok  " if ok else "FAIL", info), flush=True)


def env():
    e = {k: v for k, v in os.environ.items() if k not in STRIP}
    e.update(LK_TEST_SCALE="16")
    e.pop("SLURM_JOB_ID", None)
    return e


def main():
    out = os.path.abspath(sys.argv[1])
    os.makedirs(out, exist_ok=True)
    code = "import sys; sys.path.insert(0, %r); import lk_ctx; j = lk_ctx.enable_x64(); " \
           "import jax.numpy as jnp; print(jnp.zeros(1).dtype)" % HERE
    p = subprocess.run([sys.executable, "-B", "-c", code], env=env(), capture_output=True, text=True)
    check("x64", p.returncode == 0 and p.stdout.strip().endswith("float64"), rc=p.returncode, out=p.stdout.strip()[-40:],
          err=p.stderr.strip()[-200:])
    for tid in ("rk3_s_16", "rk3_h_16"):
        p = subprocess.run([sys.executable, "-B", os.path.join(HERE, "lk_valid.py"), "child", "--task", tid, "--out", out,
                            "--smoke"], env=env(), capture_output=True, text=True)
        try:
            s = json.load(open(os.path.join(out, "smoke", tid, "smoke.json")))
        except (OSError, ValueError):
            s = {}
        check("c_" + tid[:5], p.returncode == 0 and s.get("ok") and s.get("finite"), task=tid, rc=p.returncode,
              err=p.stderr.strip()[-300:] if p.returncode else "")
    bad = [k for k, v in RES.items() if not v["ok"]]
    print("test_lk_env: %d checks, failed %s" % (len(RES), bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
