"""test_cs.py -- pure-python checks of the conduction sweep's rules (no jax): labels, the v2 spin-up step factor, the
checkpoint resume rule (v1 -> v2, nothing else), the high-k energy fraction, the stage-1 task list.
    python -B test_cs.py"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cs_case as CC  # noqa: E402
import cs  # noqa: E402


def test_labels():
    assert len(CC.CASES) == 12
    assert CC.label_of("KH", 0.0101) == "KHk0p0101_64" and CC.label_of("TGV", 0.8) == "TGVk0p8_64"
    assert set(cs.STAGE1) <= set(CC.CASES) and "KHk0p373_64" not in cs.STAGE1 and "KHk0p112_64" not in cs.STAGE1


def test_step_factor():
    assert abs(CC.SPIN_STEP_FAC - math.sqrt(3.0) / 2.51) < 1e-15
    assert abs(CC.SPIN_STEP_FAC * CC.ljc.H_FAC - 0.9 * math.sqrt(3.0)) < 1e-12      # step = 0.9 sqrt(3) / |lambda|
    assert 0.68 < CC.SPIN_STEP_FAC < 0.70


def test_resume_rule():
    key = dict(kappa_repr="0.0101", t0_repr="1.6", chunk=1000, regrow=1.1, rule="adaptive v2", case_sha256="ab")
    assert CC.ckpt_resumable(dict(key, rule="adaptive v1"), key)
    assert CC.ckpt_resumable(dict(key), key)
    assert not CC.ckpt_resumable(dict(key, rule="adaptive v0"), key)
    assert not CC.ckpt_resumable(dict(key, rule="adaptive v1", kappa_repr="0.0336"), key)
    assert not CC.ckpt_resumable(dict(key, rule="adaptive v1", case_sha256="cd"), key)
    assert not CC.ckpt_resumable(None, key)


def test_hf_fraction():
    import numpy as np
    n = 64
    x = (np.arange(n) + 0.5) / n
    X = np.meshgrid(x, x, x, indexing="ij")[0]
    smooth = np.stack([1.0 + 0.1 * np.sin(2 * np.pi * X)] * 5)
    rough = smooth + 1e-3 * np.stack([np.cos(2 * np.pi * 30 * X)] * 5)
    fs, fr = CC.hf_fraction(smooth, np), CC.hf_fraction(rough, np)
    assert max(fs) < 1e-20 and min(fr) > 1e-5


def test_stage1_tasks():
    T = cs.build_tasks("/tmp/x", list(cs.STAGE1), 3)
    assert len(T) == 10 * (4 + 13)
    tt = cs.table_tasks("/tmp/x", ["KHk0p075_64"])
    assert tt[0].cmd[-1] == "hermes:20,160,1280"


if __name__ == "__main__":
    n = 0
    for k, f in sorted(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            n += 1
            print("ok", k)
    print("%d tests passed" % n)
