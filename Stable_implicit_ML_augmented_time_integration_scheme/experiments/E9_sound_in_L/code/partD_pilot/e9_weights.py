"""E9 pilot: the relaxed option-2 weight numerators (sound in L), with import-time checks.  Pure python + numpy.
Source: e9_relaxed_weights.json = verbatim copy of results/partE/partE_b4_4_0.json (sha256 de70d6b5...831c).
E, P, gamma are the production ones (e8_weights), unchanged.  Checks (fail loud):
  - the 10 joint 4th-order conditions (E7b report 7.1) hold to <= 1e-13;
  - W_d < 0 on x in [-100, 0) and no growing-mode pole there (E7b criterion), on 200000 points;
  - x = 0 values 29/48, 5/12, -1/48, -1/8.
install(W) writes the numerators into an imported production weights module object IN MEMORY (no file is edited)."""
import hashlib
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
JS = os.path.join(HERE, "e9_relaxed_weights.json")
SHA = "de70d6b5c8597bfba500f00380476bbf9e49b92fe7f97c4cb6396e4c875a831c"
assert hashlib.sha256(open(JS, "rb").read()).hexdigest() == SHA, "relaxed weights json changed"
CO = json.load(open(JS))["coeffs"]
WNP1, WN, WNM1, WD = (tuple(float(x) for x in CO[k]) for k in ("n1", "nn", "nm", "nd"))
assert json.load(open(JS))["gamma_free"] is False


def _check(gamma):
    K = 10
    E = np.array([math.comb(5, k) * (-gamma) ** k for k in range(6)] + [0.0] * (K - 6))
    psi = [np.array([1.0 / (math.factorial(j) * math.factorial(m) * (m + j + 1)) for j in range(K)]) for m in range(4)]
    Ep = [np.convolve(E, p)[:K] for p in psi]
    pad = lambda c: np.pad(np.array(c), (0, K - len(c)))
    n1, nn, nm, nd = pad(WNP1), pad(WN), pad(WNM1), pad(WD)
    r = max(np.max(np.abs((n1 + nn + nm - Ep[0])[:4])), np.max(np.abs((-nn - 2 * nm + nd + Ep[1])[:3])),
            np.max(np.abs(((nn + 4 * nm) / 2 - Ep[2])[:2])), abs((-nn[0] - 8 * nm[0]) / 6 + Ep[3][0]))
    assert r < 1e-13, ("joint order conditions", r)
    x = -np.linspace(1e-4, 100, 200000)
    Ex = np.polyval(E[:6][::-1], x)
    Wd = np.polyval(nd[:5][::-1], x) / Ex
    Wp = np.polyval(n1[:5][::-1], x) / Ex
    assert np.all(Wd < 0), "W_d >= 0 somewhere on x < 0"
    b = Wp + Wd * x
    assert not np.any((b > 0) & (b * b + 4 * Wd >= 0)), "growing-mode pole on [-100, 0)"
    assert abs(WNP1[0] - 29 / 48) < 1e-14 and abs(WN[0] - 5 / 12) < 1e-14 and abs(WNM1[0] + 1 / 48) < 1e-14 \
        and abs(WD[0] + 0.125) < 1e-14
    return float(r)


def install(W):
    """W = the imported production weights module (e8_weights).  Checks against its gamma, then overwrites the four
    numerators in memory.  Returns the previous numerators (for restore)."""
    res = _check(float(W.GAMMA))
    old = (W.WNP1, W.WN, W.WNM1, W.WD)
    W.WNP1, W.WN, W.WNM1, W.WD = WNP1, WN, WNM1, WD
    return old, res


def restore(W, old):
    W.WNP1, W.WN, W.WNM1, W.WD = old
