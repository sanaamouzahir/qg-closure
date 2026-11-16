"""test_tgvh_np.py -- numpy-only tests of the high-Re TGV additions (laptop and ORCD).   python -B test_tgvh_np.py
Independent analytic answers; the post-processing is run end to end on a synthetic campaign (known decay exponents)."""
import json
import math
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import tgvh_cases as TC   # noqa: E402
import tgvh_diag as H     # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print("%-62s %s %s" % (name, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(name)


def ic(N, Ms):
    h = 2 * math.pi / N
    x = (np.arange(N) + 0.5) * h
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    p0 = TC.p0_of(Ms)
    p = p0 + (1 / 16.0) * (2 + np.cos(2 * Z)) * (np.cos(2 * X) + np.cos(2 * Y))
    return np.stack([np.ones_like(X), np.sin(X) * np.cos(Y) * np.cos(Z), -np.cos(X) * np.sin(Y) * np.cos(Z), 0 * X, p]), h


def test_setup():
    check("p0(0.28) = 9.110787172", abs(TC.p0_of(0.28) - 9.110787172) < 1e-9, "%.10f" % TC.p0_of(0.28))
    check("p0(0.35) = 5.830903790", abs(TC.p0_of(0.35) - 5.830903790) < 1e-9, "%.10f" % TC.p0_of(0.35))
    c = TC.case_json("TH1", "/x")
    G = {"jnp": np}
    pf = eval(c["initial_condition"]["p"], G)          # noqa: S307
    check("case p lambda = Goffrey Eq. 21", abs(pf(0.3, 0.7, 1.1) - (TC.p0_of(0.28) + (2 + math.cos(2.2)) *
                                                                    (math.cos(0.6) + math.cos(1.4)) / 16)) < 1e-14)
    nd = TC.numerics_diff("TH5")
    check("TH5 numerics = truth + Euler + CFL 0.25", len(nd) == 3 and "CFL: 0.5 -> 0.25" in nd[-1], str(nd))
    check("TH1 numerics = truth + Euler only", len(TC.numerics_diff("TH1")) == 2)
    s = TC.schedule("TH1")
    check("2001 scalar rows, 21 spectra (incl. 9, 10), 11 snaps, 10 planes",
          len(s) == 2001 and sum("spectra" in v for v in s.values()) == 21 and "spectra" in s[900] and "spectra" in
          s[1000] and sum("snap64" in v for v in s.values()) == 11 and sum("planes" in v for v in s.values()) == 10)
    check("TH5/TH6 have no planes (spec 4.3: TH1-TH4)", not any("planes" in v for v in TC.schedule("TH5").values()))


def test_t0_and_planes():
    for Ms in (0.28, 0.35):
        P, h = ic(32, Ms)
        s = H.scalars(np, P, h, 1.4)
        check("t0 K = 0.125 (Ms %.2f)" % Ms, abs(s["K"] - 0.125) < 1e-14, "%.15f" % s["K"])
        check("t0 <p> = p0 (Ms %.2f)" % Ms, abs(s["p_mean"] - TC.p0_of(Ms)) < 1e-12)
        dev = (s["mach_max"] - Ms) / Ms
        check("t0 max|u|/c = Ms within 3 %% (Ms %.2f)" % Ms, abs(dev) < 0.03, "%+.3f %%" % (100 * dev))
        check("t0 enstrophy = 3/8 (exact 0.375, CENTRAL4 at 32^3)", abs(s["enstrophy"] - 0.375) < 1e-3,
              "%.6f" % s["enstrophy"])
        check("t0 theta = 0", s["theta_rms"] < 1e-12)
    N = 8
    f = np.arange(N, dtype=float)[None, None, :] * np.ones((N, N, N))           # f = k (z index)
    check("z = pi/2 plane = mean of layers N/4-1, N/4", np.allclose(H.plane_quarter(np, f, 2), N / 4 - 0.5))
    check("z = 0 face = mean of layers N-1, 0", np.allclose(H.plane_zero(np, f, 2), (N - 1) / 2.0))
    P, h = ic(16, 0.28)
    pl = H.planes(np, P, h)
    check("planes: 15 arrays (5 fields x 3 planes), N x N", len(pl) == 15 and all(v.shape == (16, 16) for v in pl.values()))


def test_post_synthetic():
    import tgvh_post as TP
    n1, n2 = 1.27, 1.86
    root = tempfile.mkdtemp(prefix="tgvh_post_test_")
    try:
        t = np.round(np.arange(0, 2001) * 0.01, 2)
        tp = np.maximum(t, 1e-3)
        for rid in TC.RUNS:
            d = os.path.join(root, "TGVH", rid)
            os.makedirs(d)
            K = np.where(t < 8.4, 0.125, 0.125 * (tp / 8.4) ** -n1)
            K = np.where(t > 10, 0.125 * (10 / 8.4) ** -n1 * (tp / 10) ** -n2, K)
            K = K * (1 + (0.01 if rid == "TH3" else 0.0))
            eps = np.exp(-((t - 9.0) / 1.0) ** 2) + 0.8 * np.exp(-((t - 6.5) / 0.4) ** 2)
            with open(os.path.join(d, "TGVH_%s_scalars.csv" % rid), "w") as fh:
                fh.write("# synthetic\nt,K,eps_num,enstrophy\n")
                for i in range(len(t)):
                    fh.write("%.17g,%.17g,%.17g,%.17g\n" % (t[i], K[i], eps[i], 10 * eps[i]))
            arr = {"%s_t%sp0" % (v, k): np.full((4, 4, 4), 1.0 + (0.1 if rid == "TH3" else 0), np.float32)
                   for v in ("rho", "u", "v", "w", "p") for k in (0, 2)}
            np.savez(os.path.join(d, "TGVH_%s_snap64.npz" % rid), **arr)
            json.dump(dict(wall_s=1.0, peak_GB=1.0, steps=1, dt_min=1e-3, dt_max=1e-3, final_t=20.0,
                           t0_checks=dict(K_t0=0.125, mach_max_t0=0.28, mach_rel_dev=0.0, p_mean_t0=9.1, p0=9.1)),
                      open(os.path.join(d, "DONE.json"), "w"))
        rc = TP.main(["--out", root])
        check("post rc 0 on a synthetic campaign", rc == 0)
        fits = [ln.split(",") for ln in open(os.path.join(root, "post", "TGVH_decay_fits.csv")) if ln.startswith("TH1,")]
        got = sorted(float(f[5]) for f in fits)
        check("decay fits recover n = 1.27 and 1.86", abs(got[0] - n1) < 1e-9 and abs(got[1] - n2) < 1e-9, str(got))
        pk = [ln for ln in open(os.path.join(root, "post", "TGVH_peaks.csv")) if ln.startswith("TH1,")][0]
        check("peaks: max eps at t = 9, double peak found", ",9," in pk and pk.strip().endswith(",2"), pk.strip())
        er = [ln for ln in open(os.path.join(root, "post", "TGVH_errors.csv")) if ln.startswith("TH3,TH1,0,rho")]
        check("errors: TH3 - TH1 = 0.1 in L2 and Linf", len(er) == 1 and abs(float(er[0].split(",")[4]) - 0.1) < 1e-6,
              er[0].strip() if er else "")
        check("REPORT.md written", os.path.exists(os.path.join(root, "REPORT.md")))
        check("lock: second post is a no-op", TP.main(["--out", root]) == 0)
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    test_setup()
    test_t0_and_planes()
    test_post_synthetic()
    print("FAILED: %s" % FAILS if FAILS else "ALL PASS")
    sys.exit(1 if FAILS else 0)
