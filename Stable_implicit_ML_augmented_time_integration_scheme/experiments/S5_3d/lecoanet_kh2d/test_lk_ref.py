"""test_lk_ref.py -- the reference reduction of lk_ref (numpy only, laptop): a band-limited series stored on a 3/2
dealiased grid (as Dedalus stores the 2048 x 4096 modes on 3072 x 6144) is SAMPLED exactly at our cell centres.
  sample    random modes |m_x| < 32, |m_z| < 64 on [0,1) x [0,2), stored on 96 x 192 points (x0 = 0, and a shifted
            x0 = 0.3 dx_fine): to_grid(N) == the analytic series at ((i + 1/2)/N, (j + 1/2)/N) for N = 16, 32, 128 (N > the
            modes too: plain evaluation), max abs error <= 1e-12 x the field's max
  names     the Dedalus task-name matcher on plausible layouts"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lk_ref as R  # noqa: E402

RES = {}


def check(name, ok, **info):
    RES[name] = dict(ok=bool(ok), **info)
    print("  %-7s %s  %s" % (name, "ok  " if ok else "FAIL", info), flush=True)


def series(rng, mx, mz):
    kx = rng.integers(-mx + 1, mx, 12)
    kz = rng.integers(-mz + 1, mz, 12)
    a = rng.standard_normal(12)
    ph = rng.uniform(0, 2 * np.pi, 12)
    return lambda X, Z: sum(a[i] * np.cos(2 * np.pi * (kx[i] * X + kz[i] * Z / 2.0) + ph[i]) for i in range(12))


def main():
    rng = np.random.default_rng(4)
    f = series(rng, 32, 64)            # 64 x 128 modes (|m| < 32, 64), stored on 96 x 192: the 3/2 grid
    worst = 0.0
    for off in (0.0, 0.3):
        xf = (np.arange(96) + off) / 96.0
        zf = 2.0 * (np.arange(192) + off) / 192.0
        XF, ZF = np.meshgrid(xf, zf, indexing="ij")
        a = f(XF, ZF)
        for N in (16, 32, 128):
            g = R.to_grid(np, a, xf, zf, N)
            x = (np.arange(N) + 0.5) / N
            z = (np.arange(2 * N) + 0.5) / N
            X, Z = np.meshgrid(x, z, indexing="ij")
            worst = max(worst, float(np.max(np.abs(g - f(X, Z))) / np.max(np.abs(a))))
    check("sample", worst <= 1e-12, worst_rel=worst)
    m1 = R._match(["T", "c", "rho", "u", "w"])
    m2 = R._match(["Density", "dye", "temperature", "ux", "uz"])
    check("names", len(m1) == 5 and len(m2) == 5, m1=m1, m2=m2)
    bad = [k for k, v in RES.items() if not v["ok"]]
    print("test_lk_ref: %d checks, failed %s" % (len(RES), bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
