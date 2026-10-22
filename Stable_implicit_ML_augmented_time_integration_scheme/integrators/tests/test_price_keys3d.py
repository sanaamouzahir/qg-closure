"""Key coverage of the 3-D cost lane (the 3-D analogue of HOI tests/test_price_key_coverage.py): every ledger key that ANY
3-D path charges -- the three-step scheme with its defaults, with the measured-rate fallback and L at every iterate, with
untrained pass / estimator / predictor nets; ARK3; RK3 -- must be priced by tools/prices3d.price_keys + ml3d/nnprice on
the same case.  Runs experiments/S5_3d/code/s5_cost.py keys on the 16^3 Taylor-Green wiring context (jax; laptop JAX venv
or the ORCD GPU job; skipped without jax or without the main-tree experiments read by ctx16).

    python -B integrators/tests/test_price_keys3d.py
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SIROOT = os.path.dirname(os.path.dirname(HERE))
COST = os.path.join(SIROOT, "experiments", "S5_3d", "code", "s5_cost.py")


def _skip(msg):
    if __name__ != "__main__" and "pytest" in sys.modules:
        import pytest
        pytest.skip(msg)
    print("SKIP", msg)
    raise SystemExit(0)


def test_every_charged_key_is_priced(case="TGV16"):
    try:
        import jax  # noqa: F401
    except ImportError:
        _skip("jax not installed")
    if not os.path.exists(COST):
        _skip("experiments/S5_3d not checked out")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-B", COST, "keys", "--case", case], capture_output=True, text=True, env=env)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("==")]
    print("\n".join(lines))
    assert r.returncode == 0, ("unpriced keys or a failed path", lines, r.stderr[-2000:])
    assert sum("unpriced none" in ln for ln in lines) == 5, lines


if __name__ == "__main__":
    test_every_charged_key_is_priced()
    print("ALL PASS")
