"""shells, SVD, Aitken / AA formulas, the S-measure, the Pareto envelope (CPU, small synthetic arrays)"""
import math
import os
import sys

import numpy as np

import _cfg
from p2d import envelope as EN
from p2d import numerics as NU

W = np.array([1.0, 0.5, 0.5, 0.5, 0.25])


def test_inner_and_norm():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(5, 4, 4, 4)), rng.normal(size=(5, 4, 4, 4))
    wb = W.reshape((5, 1, 1, 1))
    assert abs(NU.inner_S(x, y, W) - float(np.sum((wb * x) * (wb * y)))) < 1e-12
    assert abs(NU.norm_S(x, W) ** 2 - NU.inner_S(x, x, W)) < 1e-12
    assert abs(NU.norm_2(x) - np.linalg.norm(x)) < 1e-12
    ok, a, b = NU.check_norm_identity(lambda v: math.sqrt(float(np.sum((wb * v) ** 2))), x, W, 1e-12)
    assert ok
    c = 0.3 * x
    assert abs(NU.h_gain(c, x, W) - 0.3) < 1e-12
    assert abs(NU.cos_S(x, -2 * x, W) + 1.0) < 1e-12


def test_shell_single_mode_and_parseval():
    N = 8
    i = np.arange(N)
    X, Y, Z = np.meshgrid(i, i, i, indexing="ij")
    x = np.zeros((5, N, N, N))
    x[0] = np.cos(2 * np.pi * (3 * X) / N)                       # |m| = 3 (modes +-3 along x)
    E = NU.shell_spectrum(x, W)
    assert len(E) == N // 2 + 1
    assert np.argmax(E) == 3 and E[3] > 0 and np.sum(E) - E[3] < 1e-14
    rng = np.random.default_rng(1)
    r = rng.normal(size=(5, N, N, N))
    wb = W.reshape((5, 1, 1, 1))
    assert abs(NU.shell_spectrum(r, W).sum() - np.sum((wb * r) ** 2) / N ** 3) < 1e-10   # Parseval, 1/N^3 norm
    s = NU.shell_index(N)
    assert s.max() == N // 2 and s[0, 0, 0] == 0 and s[N // 2, N // 2, N // 2] == N // 2   # corner lumped into N/2
    assert s[1, 0, 0] == 1 and s[N - 1, 0, 0] == 1                                       # m = -1 is shell 1
    assert s[1, 1, 0] == 1 and s[2, 2, 2] == 3                                           # round(sqrt 2) = 1, round(sqrt 12) = 3


def test_history_svd():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(5, 4, 4, 4))
    m, sv = NU.history_svd([a, 2 * a, -a], W)
    assert m == 3 and abs(sv[0] - math.sqrt(3)) < 1e-12 and sv[1] < 1e-12               # rank one
    ds = [rng.normal(size=(5, 4, 4, 4)) for _ in range(11)]
    m, sv = NU.history_svd(ds, W, m_max=8)
    assert m == 8 and len(sv) == 8 and all(b <= a_ + 1e-15 for a_, b in zip(sv, sv[1:]))
    # weights applied before the SVD: |each column|_S = 1 -> sum sv^2 = m
    assert abs(np.sum(sv ** 2) - 8) < 1e-10


def test_aitken():
    assert NU.aitken_omega(None, np.ones(3), 1.0, None, True) == 1.0
    # linear scalar map u <- a u + b: d_k = (a - 1) u_k + b; Aitken's omega from two residuals is the exact secant
    a_, b_ = 0.8, 1.0
    u0 = 0.0
    d0 = np.array([(a_ - 1) * u0 + b_])
    u1 = u0 + d0[0]
    d1 = np.array([(a_ - 1) * u1 + b_])
    om = NU.aitken_omega(d0, d1, 1.0, None, False)
    assert abs(om - 1.0 / (1.0 - a_)) < 1e-12                    # = -<d0, d1 - d0> / |d1 - d0|^2
    assert abs(u1 + om * d1[0] - b_ / (1 - a_)) < 1e-12          # lands on the fixed point
    assert NU.aitken_omega(d0, d1 * 1e9, 1.0, None, False) <= 10.0   # clip


def test_anderson_matches_least_squares_and_converges():
    rng = np.random.default_rng(3)
    n = 12
    A = 0.9 * np.diag(rng.uniform(0.1, 1.0, n))
    b = rng.normal(size=n)
    G = lambda u: A @ u + b                                        # noqa: E731
    ustar = np.linalg.solve(np.eye(n) - A, b)
    w = None
    u = np.zeros(n)
    X, F = [], []
    for k in range(6):
        d = G(u) - u
        X.append(u.copy())
        F.append(d)
        D, cols, cond, work = NU.anderson(X[-3:], F[-3:], 1.0, w)
        # the same gamma by a direct least-squares solve
        dF = np.stack([F[-3:][i + 1] - F[-3:][i] for i in range(len(F[-3:]) - 1)], axis=1) if len(F) > 1 else None
        if dF is not None:
            g = np.linalg.lstsq(dF, d, rcond=None)[0]
            dX = np.stack([X[-3:][i + 1] - X[-3:][i] for i in range(len(X[-3:]) - 1)], axis=1)
            assert np.allclose(D, d - (dX + dF) @ g, rtol=1e-10, atol=1e-12)
        u = u + D
    plain = np.zeros(n)
    for k in range(6):
        plain = G(plain)
    assert np.linalg.norm(u - ustar) < np.linalg.norm(plain - ustar)
    # beta = 0: u+ = u - dX gamma; no column -> D = beta d
    D0, cols0, _c, _w = NU.anderson([np.zeros(n)], [np.ones(n)], 0.0, None)
    assert cols0 == 0 and np.all(D0 == 0)
    # cond guard: two parallel columns -> the oldest dropped
    v = rng.normal(size=n)
    Xs = [np.zeros(n), v, 2 * v]
    Fs = [np.zeros(n), v, 2 * v + 1e-14 * rng.normal(size=n)]
    _D, cols, cond, _w = NU.anderson(Xs, Fs, 1.0, None, cond_max=1e8)
    assert cols == 1


def test_envelope_ruling():
    runs = [dict(N=20, completed=True, eps=1e-6, C=1000.0), dict(N=40, completed=True, eps=1e-8, C=4000.0),
            dict(N=80, completed=True, eps=2e-9, C=3000.0),         # cheaper AND more accurate than N 40: N 40 dominated
            dict(N=160, completed=True, eps=1e-10, C=9000.0), dict(N=320, completed=False, eps=1e-12, C=1.0)]
    pts = EN.points(runs, "eps", "C")
    fr = EN.front(pts)
    assert [p["N"] for p in fr] == [160, 80, 20]
    c, rule, p, q, below = EN.envelope(pts, 1e-8)
    f = math.log(1e-8 / 2e-9) / math.log(1e-6 / 2e-9)
    assert rule == "pareto_interp" and p["N"] == 80 and q["N"] == 20
    assert abs(c - math.exp(math.log(3000.0) + f * math.log(1000.0 / 3000.0))) < 1e-9
    assert EN.envelope(pts, 1e-11)[:2] == (None, "extrap_none")    # no run at or below the target: never extrapolated
    c, rule, p, q, below = EN.envelope(pts, 1e-4)
    assert rule == "pareto_point" and c == 1000.0 and below          # the cheapest run meeting eps (ruling 1)
    # the superseded bracket rule = wp_report.interp (production) on the same ladder
    sys.path.insert(0, os.path.join(_cfg.SI, "experiments", "S5_3d", "nn2_inloop1", "wp16"))
    import wp_report as WR
    for eps in (5e-7, 1e-8, 5e-10):
        cb, _rb = EN.bracket(runs, eps, "eps", "C")
        cw, _why, _u = WR.interp(runs, eps, "eps", "C")
        assert (cb is None and cw is None) or abs(cb - cw) < 1e-9 * cw
    # the production wp_report6 envelope agrees wherever it gives a number
    import wp_report6 as W6
    pts6, fr6 = W6.front([dict(r, completed=str(r["completed"])) for r in runs], "eps", "C")
    for eps in (5e-7, 1e-8, 3e-9, 5e-10):
        c6 = W6.envelope(pts6, fr6, eps)[0]
        c = EN.envelope(pts, eps)[0]
        assert (c6 is None) or abs(c - c6) < 1e-9 * c6
