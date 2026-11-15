"""test_repro_np.py -- numpy-only unit tests of the diagnostics (laptop and ORCD).   python -B test_repro_np.py
Each check uses an independent analytic answer."""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import repro_cases as RC   # noqa: E402
import repro_diag as D     # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print("%-58s %s %s" % (name, "PASS" if ok else "FAIL", detail))
    if not ok:
        FAILS.append(name)


def rand_prim(N, seed=0):
    r = np.random.default_rng(seed)
    rho = 1.0 + 0.3 * r.random((N, N, N))
    vel = r.standard_normal((3, N, N, N))
    p = 1.0 + 0.2 * r.random((N, N, N))
    return np.concatenate([rho[None], vel, p[None]])


def test_parseval_and_helmholtz():
    for case in ("TGV", "KH"):
        P = rand_prim(16, 1)
        s = D.spectra(np, P, case)
        tot = float(np.sum(s["E_u"]))
        check("Parseval E_u all shells (%s)" % case, abs(tot - s["parseval_u"]) < 1e-12 * s["parseval_u"],
              "%.3e vs %.3e" % (tot, s["parseval_u"]))
        tw = float(np.sum(s["E_sqrtrho_u"]))
        check("Parseval E_sqrtrho_u (%s)" % case, abs(tw - s["parseval_sqrtrho_u"]) < 1e-12 * tw)
        check("E_uc + E_us = E_u per shell (%s)" % case, np.max(np.abs(s["E_uc"] + s["E_us"] - s["E_u"])) < 1e-13)
        k = "E_rho" if case == "TGV" else "Gamma_rho"
        check("Parseval %s" % k, abs(float(np.sum(s[k])) - s["parseval_rho"]) < 1e-12 * s["parseval_rho"])
    N = 16
    P = rand_prim(N, 2)
    KX, KY, KZ = D.kgrid(np, N)
    uh = np.fft.fftn(P[1:4], axes=(1, 2, 3))
    c, so = D.helmholtz(np, uh, KX, KY, KZ)
    curl = np.stack([KY * c[2] - KZ * c[1], KZ * c[0] - KX * c[2], KX * c[1] - KY * c[0]])
    div = KX * so[0] + KY * so[1] + KZ * so[2]
    check("Helmholtz: k x u_c = 0", np.max(np.abs(curl)) < 1e-10 * np.max(np.abs(uh)))
    check("Helmholtz: k . u_s = 0", np.max(np.abs(div)) < 1e-10 * np.max(np.abs(uh)))
    # a pure gradient field is all compressive; a TG field all solenoidal
    x = (np.arange(N) + 0.5) * 2 * math.pi / N
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    g = np.stack([np.cos(X) * np.sin(Y), np.sin(X) * np.cos(Y), 0 * Z])        # grad of sin x sin y
    tg = np.stack([np.sin(X) * np.cos(Y) * np.cos(Z), -np.cos(X) * np.sin(Y) * np.cos(Z), 0 * Z])
    for nm, f, want in (("gradient", g, "c"), ("TG", tg, "s")):
        Pf = np.concatenate([np.ones((1, N, N, N)), f, np.ones((1, N, N, N))])
        s = D.spectra(np, Pf, "TGV")
        frac = np.sum(s["E_uc"]) / np.sum(s["E_u"])
        check("Helmholtz %s field -> u_%s" % (nm, want), (frac > 1 - 1e-12) if want == "c" else (frac < 1e-12),
              "E_uc/E_u = %.3e" % frac)
    # shell placement: a single mode |k| = 3 lands in shell 3
    f = np.stack([np.cos(3 * X), 0 * X, 0 * X])
    Pf = np.concatenate([np.ones((1, N, N, N)), f, np.ones((1, N, N, N))])
    s = D.spectra(np, Pf, "TGV")
    check("single mode k=3 in shell 3 only", abs(s["E_u"][3] - 0.25) < 1e-14 and abs(np.sum(s["E_u"]) - 0.25) < 1e-14)


def test_tgv_t0():
    for N, Ma in ((32, 0.5), (32, 2.0)):
        x = (np.arange(N) + 0.5) * 2 * math.pi / N
        X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
        pert = (1.0 / 16.0) * (np.cos(2 * X) + np.cos(2 * Y)) * (np.cos(2 * Z) + 2.0)
        R = RC.R_gas(Ma)
        p = (1.0 + pert) / (1.4 * Ma ** 2)
        rho = 1.0 + pert
        P = np.stack([rho, np.sin(X) * np.cos(Y) * np.cos(Z), -np.cos(X) * np.sin(Y) * np.cos(Z), 0 * X, p])
        s = D.tgv_scalars(np, P, 2 * math.pi / N, 1.4, R)
        check("TGV t0 Ek ~ 0.125 (Ma %g)" % Ma, abs(s["Ek"] - 0.125) < 2e-3, "%.6f" % s["Ek"])
        check("TGV t0 mean rho = 1 (Ma %g)" % Ma, abs(s["rho_mean"] - 1.0) < 1e-14)
        check("TGV t0 T = 1 (Ma %g)" % Ma, abs(s["T_min"] - 1) < 1e-13 and abs(s["T_max"] - 1) < 1e-13)
        mx = np.max(np.sqrt(P[1] ** 2 + P[2] ** 2)) * Ma
        check("TGV t0 mach_max = max|u| Ma (Ma %g)" % Ma, abs(s["mach_max"] - mx) < 1e-12, "%.4f" % s["mach_max"])
        # CENTRAL4 enstrophy vs exact: omega of TG = (-cos x sin y sin z... ) <|w|^2> = 3/4 ... exact value 0.75
        check("TGV t0 <|omega|^2> -> 0.75 (4th order, N %d)" % N, abs(s["omega2"] - 0.75) < 1e-3, "%.6f" % s["omega2"])
        check("TGV t0 theta = 0 (TG is solenoidal)", s["theta2"] < 1e-24)
    check("mu(T=1) = 1/400", abs(D.mu_sutherland(np, 1.0) - 1 / 400) < 1e-18)


def test_central4_order():
    errs = []
    for N in (16, 32):
        h = 2 * math.pi / N
        x = (np.arange(N) + 0.5) * h
        f = np.sin(x)[:, None, None] * np.ones((N, N, N))
        d = D.d4(np, f, 0, h)
        errs.append(np.max(np.abs(d - np.cos(x)[:, None, None])))
    o = math.log(errs[0] / errs[1], 2)
    check("CENTRAL4 observed order ~ 4", 3.9 < o < 4.1, "%.3f" % o)


def test_kh_t0_and_M():
    for N in (32, 64):
        a = 0.5
        yc = -0.5 + (np.arange(N) + 0.5) / N
        X, Y, Z = np.meshgrid(yc, yc, yc, indexing="ij")
        rho = np.where(np.abs(Y) < 0.25, 2.0, 1.0)
        P = np.stack([rho, np.where(np.abs(Y) < 0.25, -a, a), 0.01 * np.sin(4 * np.pi * X), 0.01 * np.sin(4 * np.pi * Z),
                      2.5 + 0 * X])
        s = D.kh_scalars(np, P, 1.0 / N, 1.4)
        want = 0.75 * a * a + 7.5e-5
        check("KH t0 Ek = 0.75a^2 + 7.5e-5 (N %d)" % N, abs(s["Ek"] - want) < 1e-14, "%.12f vs %.12f" % (s["Ek"], want))
        check("KH t0 M = lambda = 0.01 (N %d)" % N, abs(s["M"] - 0.01) < 1e-14, "%.15f" % s["M"])
        check("KH t0 mix = 0", abs(s["mix"]) < 1e-15)
        check("KH grid: 3N/4 integer, |y|=1/4 on faces (N %d)" % N, (3 * N) % 4 == 0 and
              np.min(np.abs(np.abs(yc) - 0.25)) * N > 0.49)
        # M of a cos-seed: phase-independent
        P2 = P.copy()
        P2[2] = 0.02 * np.cos(4 * np.pi * X)
        check("KH M phase-invariant (cos seed 0.02)", abs(D.kh_scalars(np, P2, 1.0 / N, 1.4)["M"] - 0.02) < 1e-14)


def test_planes_blocks_sf():
    N = 8
    x = np.arange(N, dtype=float)
    f = x[:, None, None] + 10 * x[None, :, None] + 100 * x[None, None, :]
    pl = D.face_plane(np, f, 0)
    check("face plane = mean of layers N/2-1, N/2", np.allclose(pl, 3.5 + 10 * x[:, None] + 100 * x[None, :]))
    ln = D.centre_line_z(np, f)
    check("centre line = mean of 4 cells", np.allclose(ln, 3.5 + 35 + 100 * x))
    b = D.block_mean(np, f, 4)
    check("block mean 2x2x2", np.allclose(b[0, 0, 0], np.mean(f[:2, :2, :2])) and b.shape == (4, 4, 4))
    N = 32
    xc = (np.arange(N) + 0.5) / N
    vel = np.zeros((3, N, N, N))
    vel[0] = np.sin(2 * np.pi * xc)[:, None, None]
    ok = True
    for m in (1, 5, 16):
        sl, st = D.structure_m(np, vel, m)
        want = (1 - math.cos(2 * math.pi * m / N)) / 3.0
        ok &= abs(sl - want) < 1e-14 and abs(st) < 1e-14
    check("structure function S2_L of sin(2 pi x) = (1-cos 2 pi r)/3, S2_T = 0", ok)
    vel2 = np.zeros((3, N, N, N))
    vel2[1] = np.sin(2 * np.pi * xc)[:, None, None]           # v varies along x: transverse
    sl, st = D.structure_m(np, vel2, 4)
    check("transverse SF: v(x) gives S2_T = (1-cos)/6", abs(st - (1 - math.cos(2 * math.pi * 4 / N)) / 6) < 1e-14
          and abs(sl) < 1e-14)
    eu, ew = D.transverse_spectra(np, np.concatenate([np.ones((1, N, N, N)), vel, np.ones((1, N, N, N))]))
    check("transverse spectra Parseval (z-avg)", abs(np.sum(eu) - 0.5 * np.mean(vel[0] ** 2)) < 1e-14 and
          abs(eu[1] - 0.25) < 1e-14)


def test_schedule_and_cases():
    s = RC.schedule("TP1")
    check("TGV 1001 scalar times, 21 spectra, t=7 spectrum", len(s) == 1001 and
          sum("spectra" in v for v in s.values()) == 21 and "spectra" in s[700])
    s = RC.schedule("KS1")
    check("KH 501 scalar times, 11 spectra, sf at t=5", len(s) == 501 and sum("spectra" in v for v in s.values()) == 11
          and "sf" in s[500] and "spectra_transverse" in s[500])
    check("tkey", RC.tkey(2.2) == "t2p2" and RC.tkey(5.0) == "t5p0" and RC.tkey(10.0) == "t10p0" and RC.tkey(0.5) == "t0p5")
    check("numerics: TP1 identical to truth", RC.numerics_diff("TP1") == [])
    check("numerics: KS6 diff = Euler + CFL", len(RC.numerics_diff("KS6")) == 3, str(RC.numerics_diff("KS6")))
    check("numerics: TP7 diff = fixed_timestep only", RC.numerics_diff("TP7") == [
        "/conservatives/time_integration/fixed_timestep: None -> 0.0005"], str(RC.numerics_diff("TP7")))
    # the truth numerical_setup.json in the repo, byte content compared as json
    p = os.path.join(os.environ.get("REPRO_MAIN_EXPERIMENTS", os.path.join(HERE, "..", "..")), "P3_physics_variety", "cases", "TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6",
                     "runs", "N64_t4.5", "setup", "numerical_setup.json")
    if os.path.exists(p):
        check("TRUTH_NUMERICAL_SETUP == P3 TGV numerical_setup.json", json.load(open(p)) == RC.TRUTH_NUMERICAL_SETUP)
    else:
        print("(P3 numerical_setup.json not in this tree: identity checked on the laptop)")
    c = RC.case_json("TP4", "/x")
    R = c["material_properties"]["equation_of_state"]["specific_gas_constant"]
    check("TP4 R = 0.17857142857142858", R == 0.17857142857142858, repr(R))
    kap = eval(c["material_properties"]["transport"]["thermal_conductivity"]["value"])     # noqa: S307
    mu = eval(c["material_properties"]["transport"]["dynamic_viscosity"]["value"])        # noqa: S307
    cp = 1.4 * R / 0.4
    check("TP4 kappa = mu cp / 0.7", abs(kap(1.3) - mu(1.3) * cp / 0.7) < 1e-15 * kap(1.3))
    c8 = RC.case_json("TP8", "/x")
    G = {"jnp": np}
    p8 = eval(c8["initial_condition"]["p"], G)                                       # noqa: S307
    r8 = eval(c8["initial_condition"]["rho"], G)                                     # noqa: S307
    check("TP8: rho = gamma Ma^2 p (T = 1), mean p = 1/(gamma Ma^2)",
          abs(r8(0.3, 0.2, 0.1) - 1.4 * 0.25 * p8(0.3, 0.2, 0.1)) < 1e-15 and abs(p8(math.pi / 4, math.pi / 4, 0)
                                                                                - 1 / 0.35) < 1e-14)


if __name__ == "__main__":
    test_parseval_and_helmholtz()
    test_tgv_t0()
    test_central4_order()
    test_kh_t0_and_M()
    test_planes_blocks_sf()
    test_schedule_and_cases()
    print("FAILED: %s" % FAILS if FAILS else "ALL PASS")
    sys.exit(1 if FAILS else 0)
