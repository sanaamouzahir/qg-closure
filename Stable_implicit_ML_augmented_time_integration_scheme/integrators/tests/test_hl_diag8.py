"""test_hl_diag8.py -- the item-7 NaN diagnostic hook (experiments/S5_3d/hermlocked/hl_diag8.py), laptop, no jax:
  (1) OFF by default: install() without HL_DIAG_NET=1 touches nothing;
  (2) armed: it only OBSERVES -- the scheme's _nn / _nn2_corr results pass through unchanged (bit for bit);
  (3) the numpy replay reproduces ml3d/g7/features.pass_channels' channels exactly on a random state;
  (4) it names the first non-finite operation (a NaN in the iterate u -> the input itself) and flags channels
      beyond the float32 range (a field with d = 0 and d_prev = 1e-20: d_prev / sd = 1e280, features.py:90).
    python integrators/tests/test_hl_diag8.py"""
import os
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, SI)
sys.path.insert(1, os.path.join(SI, "experiments", "S5_3d", "hermlocked"))
import hl_diag8 as G  # noqa: E402
from ml3d.g7 import features as g7f  # noqa: E402

OK = []


def check(name, ok):
    OK.append((name, bool(ok)))
    print("%s %s" % ("OK  " if ok else "FAIL", name), flush=True)


def state(seed=0, n=6):
    r = np.random.default_rng(seed)
    u = np.empty((5, n, n, n))
    u[0] = 1.0 + 0.1 * r.random((n, n, n))
    u[1:4] = 0.1 * r.standard_normal((3, n, n, n))
    u[4] = 2.5 + 0.1 * r.random((n, n, n))
    un = u + 1e-3 * r.standard_normal(u.shape)
    d = 1e-8 * r.standard_normal(u.shape)
    dp = 3e-8 * r.standard_normal(u.shape)
    kap = 0.003 * (1.0 + r.random((n, n, n)))
    return u, un, d, dp, kap


def main():
    fake = types.SimpleNamespace(_nn=lambda net, x: x * 2.0, _nn2_corr=lambda *a: a[0] + 1.0)
    os.environ.pop("HL_DIAG_NET", None)
    n0, c0 = fake._nn, fake._nn2_corr
    check("(1) off by default: install returns None and the scheme's methods are untouched",
          G.install(fake, tempfile.mkdtemp()) is None and fake._nn is n0 and fake._nn2_corr is c0)
    os.environ["HL_DIAG_NET"] = "1"
    D = G.install(fake, tempfile.mkdtemp(), max_dumps=0)
    a = np.arange(5.0)
    check("(2) armed with no dumps: results pass through unchanged",
          D is not None and np.array_equal(fake._nn(None, a), a * 2.0) and
          np.array_equal(fake._nn2_corr(a, None, a, a, 0.1, 0.3), a + 1.0) and D.ncall == 1)
    os.environ.pop("HL_DIAG_NET", None)
    u, un, d, dp, kap = state()
    g, h, dx, q = 5.0 / 3.0, 0.01, (0.1, 0.1, 0.1), 0.31
    ch, _s = g7f.pass_channels(d, dp, u, un, kap, g, h, dx, consts=None, rate=q, xp=np)
    ops, first, over, per = G.replay(d, dp, u, un, kap, g, h, list(dx), None, q, None)
    AX = (1, 2, 3)
    sd = np.maximum(np.max(np.abs(d), axis=AX), 1e-300)
    check("(3) replay == pass_channels: d/sd, d_prev/sd maxima and sd per field; no non-finite op (%s)" % (first,),
          first is None and not over and np.allclose(per["d_over_sd"], np.max(np.abs(ch[0:5]), axis=AX), rtol=0, atol=0)
          and np.allclose(per["dprev_over_sd"], np.max(np.abs(ch[5:10]), axis=AX), rtol=0, atol=0) and
          np.array_equal(per["sd"], sd))
    u2 = u.copy()
    u2[0, 0, 0, 0] = np.nan
    _o, first2, _ov, _p = G.replay(d, dp, u2, un, kap, g, h, list(dx), None, q, None)
    check("(4a) NaN density: first non-finite op %s at %s" % (first2 and first2["op"], first2 and first2["line"]),
          first2 is not None and first2["op"] == "input u (iterate)")
    d3, dp3 = d.copy(), dp.copy()
    d3[3] = 0.0
    dp3[3] = 1e-20
    _o, first3, over3, per3 = G.replay(d3, dp3, u, un, kap, g, h, list(dx), None, q, None)
    check("(4b) field 3 with d = 0, d_prev = 1e-20: d_prev/sd max %.3g beyond float32 -> flagged %s; finite in float64 "
          "(%s)" % (per3["dprev_over_sd"][3], over3 and over3[0]["op"], first3),
          first3 is None and per3["dprev_over_sd"][3] > G.F32_MAX and [o["op"] for o in over3] == ["d_prev / sd"])
    nf = [n for n, ok in OK if not ok]
    print("test_hl_diag8: %d/%d %s" % (len(OK) - len(nf), len(OK), "OK" if not nf else "FAILED: %s" % nf))
    return 0 if not nf else 1


if __name__ == "__main__":
    sys.exit(main())
