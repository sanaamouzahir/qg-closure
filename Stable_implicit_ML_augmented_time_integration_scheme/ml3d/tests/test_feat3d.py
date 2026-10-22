"""ml3d features vs the 1-D definitions (numpy, laptop).  The 1-D reduction: every 3-D field varies along the LAST axis
only (constant along the other two, N1 = N2 = 4 copies), the spacings of the two constant axes are 1e30 (so
sum_d 4/dx_d^2 and min_d dx_d reduce to the 1-D values); then every channel / scalar whose definition coincides with 1-D
must equal the 1-D value to rounding; the ones that generalise (norms of replicated fields, flatness over 5 fields) are
checked against their closed form.

  python -B ml3d/tests/test_feat3d.py"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _t3d  # noqa: E402
from ml3d import features3d as F  # noqa: E402
from ml3d import io3d  # noqa: E402
from ml3d.fields3d import Fields, synthetic_state  # noqa: E402

n, R = 32, 4
dx1 = 1.0 / n
DX = (1e30, 1e30, dx1)
rng = np.random.default_rng(3)
x1 = np.arange(n) * dx1


def prof(seed, amp=1.0, off=0.0):
    r = np.random.default_rng(seed)
    a, b, c = r.uniform(0.5, 1.5, 3)
    return off + amp * (a * np.sin(2 * np.pi * x1 + b) + 0.3 * c * np.cos(6 * np.pi * x1) + 0.05 * r.standard_normal(n))


def lift(p, fields=5, scale=None):
    """1-D profile -> (5, R, R, n) (or (R, R, n) with fields=None), field f scaled by scale[f]"""
    a = np.broadcast_to(p, (R, R, n)).copy()
    if fields is None:
        return a
    s = scale if scale is not None else np.arange(1, fields + 1, dtype=float)
    return np.stack([si * a for si in s])


def test_pass_channels_1d_reduction():
    V3 = _t3d.hoi('ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.features')
    dup, dpp, u, un = prof(1, 1e-3), prof(2, 1e-3), prof(3, 1.0, 2.0), prof(4, 1.0, 2.0)
    kap = np.abs(prof(5, 1.0, 3.0)) * 1e-2
    vel = prof(6, 0.5)
    h, q = 2.5e-4, 0.37
    ch1, s1 = V3.pass_channels(dup, dpp, u, un, kap, vel, h, dx1, None, rate=q)
    x, c, s = F.pass_channels(lift(dup), lift(dpp), lift(u), lift(un), lift(kap, None), lift(vel, None), h, DX, None, rate=q)
    assert x.shape == (17, R, R, n) and c.shape == (4,) and s.shape == (5,)
    for f in range(5):
        for j, base in enumerate((0, 5, 10)):
            assert np.allclose(x[base + f][0, 0], ch1[j], rtol=1e-13, atol=1e-15), (f, j)
        assert abs(s[f] - (f + 1) * s1) <= 1e-13 * (f + 1) * s1, (f, s[f], s1)   # field f is (f+1) x the profile
    assert np.allclose(x[15][0, 0], ch1[3], rtol=1e-13)
    assert np.allclose(x[16][0, 0], ch1[4], rtol=1e-13)
    assert np.allclose(c, ch1[5:9, 0], rtol=1e-12, atol=1e-12), (c, ch1[5:9, 0])
    # consts = (mu, sd) path
    mu, sd = np.array([1.0, -2.0, 0.5, 0.1]), np.array([2.0, 3.0, 0.5, 1.5])
    ch1b, _ = V3.pass_channels(dup, None, u, un, kap, vel, h, dx1, (mu, sd), rate=q)
    xb, cb, _ = F.pass_channels(lift(dup), None, lift(u), lift(un), lift(kap, None), lift(vel, None), h, DX, (mu, sd), rate=q)
    assert np.allclose(cb, ch1b[5:9, 0], rtol=1e-12, atol=1e-12)
    assert np.all(xb[5:10] == 0.0) and np.allclose(xb[0][0, 0], ch1b[0], rtol=1e-13)


def test_est_features_1d_reduction():
    V3 = _t3d.hoi('ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.features')
    a1 = prof(7, 1e-6)
    kap = np.abs(prof(8, 1.0, 3.0)) * 5e-3
    h = 3e-4
    f1, eb1, es1 = V3.est_features(a1, h, kap, dx1, ewom=0.3)
    al = np.zeros((5, R, R, n))
    al[F.ENERGY] = lift(a1, None)
    f3, eb3, es3 = F.est_features(al, h, lift(kap, None), DX, None, ewom=0.3)
    assert abs(eb3 - R * eb1) <= 1e-12 * eb3                 # |alpha| of R^2 copies = R |alpha_1|
    assert abs(es3 - R * es1) <= 1e-11 * es3, (es3, R * es1)  # the same filter, the same copies
    for i in (1, 2, 3, 4, 6, 7, 8):                          # e_spec/e_bound, h, x_max, x_mean, three bands
        assert abs(f3[i] - f1[i]) <= 1e-10 * max(1.0, abs(f1[i])), (i, f3[i], f1[i])
    assert abs(f3[0] - (f1[0] + math.log10(R))) <= 1e-12
    # flatness: |alpha|_2 / (sqrt(n_total) max|alpha|) with n_total = 5 R^2 n
    flat = R * np.linalg.norm(a1) / (math.sqrt(5 * R * R * n) * np.abs(a1).max())
    assert abs(f3[5] - math.log10(flat + 1e-12)) <= 1e-12


def test_est_features_q23_and_fields():
    """poly='q23' changes only e_spec; non-energy fields enter e_spec through the constant EW_om(0)/E(0)"""
    al = np.zeros((5, R, R, n))
    al[1] = lift(prof(9, 1e-6), None)
    kap = lift(np.full(n, 1e-3), None)
    fa, eba, esa = F.est_features(al, 1e-3, kap, DX, None, ewom=0.3, poly='as_1d')
    fq, ebq, esq = F.est_features(al, 1e-3, kap, DX, None, ewom=0.3, poly='q23')
    assert abs(eba - ebq) == 0.0
    assert abs(esa - 1e-3 * (7.0 / 48.0) * np.linalg.norm(al)) <= 1e-13 * esa
    assert abs(esq - 1e-3 * 0.3 * np.linalg.norm(al)) <= 1e-13 * esq
    assert np.allclose(fa[[0, 2, 3, 4, 5, 6, 7, 8]], fq[[0, 2, 3, 4, 5, 6, 7, 8]])


def test_pred_channels3_1d_reduction():
    MF = _t3d.hoi('ml.features')
    uq, um, un = prof(10, 1.0, 2.0), prof(11, 1.0, 2.0), prof(12, 1.0, 2.0)
    fq, fm, fn = prof(13, 3.0), prof(14, 3.0), prof(15, 3.0)
    kap = np.abs(prof(16, 1.0, 3.0)) * 1e-2
    h = 1e-3
    ch1, sQ1 = MF.pred_channels3(uq, um, un, fq, fm, fn, h, kap, dx1)
    L = lambda p: lift(p)                                     # noqa: E731
    x, c, sQ = F.pred_channels3(L(uq), L(um), L(un), L(fq), L(fm), L(fn), h, lift(kap, None), None, DX)
    assert x.shape == (32, R, R, n) and c.shape == (7,) and sQ.shape == (5,)
    for f in range(5):
        for j in range(6):
            assert np.allclose(x[5 * j + f][0, 0], ch1[j], rtol=1e-12, atol=1e-14), (f, j)
        assert abs(sQ[f] - (f + 1) * sQ1) <= 1e-12 * (f + 1) * sQ1
        assert abs(c[2 + f] - ch1[9, 0]) <= 1e-12
    assert np.allclose(x[30][0, 0], ch1[6], rtol=1e-13)
    assert np.all(x[31] == 0.0)
    assert abs(c[0] - ch1[7, 0]) <= 1e-13 and abs(c[1] - ch1[8, 0]) <= 1e-12
    uQ = F.quintic_u(L(uq), L(um), L(un), L(fq), L(fm), L(fn), h)
    assert np.allclose(uQ[0][0, 0], MF.quintic_u(uq, um, un, fq, fm, fn, h), rtol=1e-14)


def test_crop_equals_full():
    """channels built on a crop with the stored full-field scales == the full-field channels on those cells"""
    N = 12
    u = synthetic_state(N, 1)
    un = synthetic_state(N, 2)
    dup = 1e-4 * (synthetic_state(N, 3) - synthetic_state(N, 4))
    dpp = 1e-4 * (synthetic_state(N, 5) - synthetic_state(N, 6))
    fl = Fields.from_constants(5.0 / 3.0, 1.0, lambda T: 0.02 * T ** 3, (1.0 / N,) * 3)
    kap, spd = fl.kappa(u), fl.speed(u)
    h, q = 1e-3, 0.2
    xf, cf, sf = F.pass_channels(dup, dpp, u, un, kap, spd, h, fl.dx, rate=q)
    sc = F.pass_scales(dup, u, un, kap, spd, h, fl.dx, rate=q)
    o, cs = (9, 3, 10), 6
    C = lambda a: io3d.crop(a, o, cs)                         # noqa: E731
    xc, cc, scr = F.pass_channels(C(dup), C(dpp), C(u), C(un), C(kap), C(spd), h, fl.dx, rate=q, scales=sc)
    assert np.array_equal(xc, C(xf)) and np.array_equal(cc, cf) and np.array_equal(scr, sf)
    assert np.all(np.isfinite(xf)) and np.all(kap > 0) and np.all(spd > 0)


def test_zero_field_no_nan():
    N = 6
    u = synthetic_state(N, 1)
    dup = np.zeros_like(u)
    dup[4] = 1e-6
    fl = Fields.from_constants(5.0 / 3.0, 1.0, lambda T: 0.02 * T ** 3, (1.0 / N,) * 3)
    x, c, s = F.pass_channels(dup, None, u, u, fl.kappa(u), None, 1e-3, fl.dx, rate=0.5)
    assert np.all(np.isfinite(x)) and np.all(np.isfinite(c)) and np.all(x[:4] == 0.0) and np.all(x[10:15] == 0.0)
    assert s[0] == 0.5 * 1e-300


if __name__ == '__main__':
    sys.exit(_t3d.run(sys.modules[__name__]))
