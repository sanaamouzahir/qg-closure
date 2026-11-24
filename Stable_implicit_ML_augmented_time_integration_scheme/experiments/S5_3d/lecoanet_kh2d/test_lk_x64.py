"""test_lk_x64.py -- job 30355373 (V_2) regression for the SWEEP chain: a child launched through `lk_chain.py entry`
with JAX_ENABLE_X64 REMOVED from the environment runs in float64 (a probe script: jax's x64 flag and a fresh array's
dtype).  One small process (jax import only).
    <py with jax> -B test_lk_x64.py"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    d = tempfile.mkdtemp()
    probe = os.path.join(d, "probe_x64.py")
    with open(probe, "w") as fh:
        fh.write("import jax, jax.numpy as jnp\nprint('X64', jax.config.read('jax_enable_x64'), jnp.zeros(1).dtype)\n")
    env = {k: v for k, v in os.environ.items() if k != "JAX_ENABLE_X64"}
    env["JAX_PLATFORMS"] = "cpu"
    out = subprocess.run([sys.executable, "-B", os.path.join(HERE, "lk_chain.py"), "entry", probe], env=env,
                         capture_output=True, text=True, timeout=600)
    line = [x for x in out.stdout.splitlines() if x.startswith("X64")]
    ok = out.returncode == 0 and line == ["X64 True float64"]
    print("  entry_without_JAX_ENABLE_X64  %s  rc %s %s %s" % ("ok  " if ok else "FAIL", out.returncode, line,
                                                              out.stderr[-300:] if not ok else ""))
    print("test_lk_x64: 1 check, failed %s" % ([] if ok else ["entry_without_JAX_ENABLE_X64"]))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
