"""test_cs3.py -- pure-python checks of cs_spinguard (no jax): the restart override moves (never deletes) the v1
checkpoint once; the high-k guard records every check, passes clean / slow growth and stops a > 10x jump.
    python -B test_cs3.py"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import cs_spinguard as G  # noqa: E402

LAB = "KHk0p075_64"


def test_override():
    root = tempfile.mkdtemp()
    d = G.spin_dir(root, LAB)
    os.makedirs(d)
    for f in ("ckpt.json", "ckpt.npy"):
        open(os.path.join(d, f), "w").write("x")
    ov = os.path.join(root, "ov.json")
    json.dump({LAB: {"action": "restart", "why": "test"}}, open(ov, "w"))
    r = G.apply_override(root, LAB, ov)
    assert sorted(r["moved"]) == ["ckpt.json", "ckpt.npy"]
    assert not os.path.exists(os.path.join(d, "ckpt.npy"))
    assert os.path.exists(os.path.join(d, "superseded_ckpt_v1", "ckpt.npy"))
    open(os.path.join(d, "ckpt.npy"), "w").write("v2")                    # a later v2 checkpoint is kept
    r2 = G.apply_override(root, LAB, ov)
    assert r2.get("already") and os.path.exists(os.path.join(d, "ckpt.npy"))
    assert G.apply_override(root, "KHk0p0336_64", ov) is None


def _field(eps):
    n = 64
    x = (np.arange(n) + 0.5) / n
    X = np.meshgrid(x, x, x, indexing="ij")[0]
    base = np.stack([1.0 + 0.1 * np.sin(2 * np.pi * X)] * 5)
    return base + eps * np.stack([np.cos(2 * np.pi * 30 * X)] * 5)


def test_guard():
    calls = []
    G.ljc._power = lambda jv, u, n=40: calls.append(1) or 1.0
    G.install()
    root = tempfile.mkdtemp()
    G.STATE.update(on=True, label=LAB, dir=G.spin_dir(root, LAB), prev=None, series=[])
    os.makedirs(G.STATE["dir"])
    G.ljc._power(None, _field(1e-2))
    G.ljc._power(None, _field(2e-2))                                       # x4 in energy: passes
    try:
        G.ljc._power(None, _field(2e-1))                                   # x100: stops
        raise AssertionError("guard did not fire")
    except G.ljc.Refused as ex:
        assert "HF GUARD" in str(ex)
    rec = json.load(open(os.path.join(G.STATE["dir"], "hf_guard.json")))
    assert len(rec["series"]) == 3 and "FLAG" in rec["series"][-1] and len(calls) == 2
    G.STATE["on"] = False


if __name__ == "__main__":
    test_override()
    print("ok test_override")
    test_guard()
    print("ok test_guard")
    print("2 tests passed")
