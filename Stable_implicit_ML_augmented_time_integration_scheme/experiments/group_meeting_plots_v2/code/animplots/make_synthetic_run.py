"""Write a small synthetic run in the expected layout (run.json, domain/data_<t>.h5, diagnostics.csv) to test the pipeline.

The fields are the exact Sedov solution sampled on the grid (smoothed over 1.5 cells, optional cubic grid imprint and
optional hot conduction core), so the collapse animation must show the symbols on the exact curve.

    python -m animplots.make_synthetic_run <run_dir> [--case sedov|tgv] [--N 48] [--nout 12] [--conduction] [--imprint 0.02]

--case tgv writes a Taylor–Green-like field instead (TGV modes plus a solenoidal random field with E(k) ~ k^-5/3 whose
amplitude grows in time), with kappa0 = 0.05, for testing the Q-surface animation.
"""
import argparse
import json
import os

import h5py
import numpy as np

from . import sedov

GAMMA, R, T0, RHO0, E0, KAPPA0, MU = 5.0 / 3.0, 0.6, 1e-3, 1.0, 1.93e-3, 0.216, 1e-6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--N", type=int, default=48)
    ap.add_argument("--nout", type=int, default=12)
    ap.add_argument("--t_end", type=float, default=1.2)
    ap.add_argument("--conduction", action="store_true", help="add a flat hot core (thermal-wave mock) and kappa0 > 0")
    ap.add_argument("--imprint", type=float, default=0.02, help="relative cubic-harmonic perturbation of the shock radius")
    ap.add_argument("--case", choices=["sedov", "tgv"], default="sedov")
    a = ap.parse_args()
    N = a.N
    if a.case == "tgv":
        return write_tgv(a)
    S = sedov.solve(GAMMA)
    xi0 = S["xi0"]
    x = (np.arange(N) + 0.5) / N
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    r = np.sqrt((X - 0.5) ** 2 + (Y - 0.5) ** 2 + (Z - 0.5) ** 2) + 1e-12
    nx, ny, nz = (X - 0.5) / r, (Y - 0.5) / r, (Z - 0.5) / r
    cubic = (nx ** 4 + ny ** 4 + nz ** 4 - 0.6) / 0.4
    os.makedirs(os.path.join(a.run_dir, "domain"), exist_ok=True)
    kappa0 = KAPPA0 if a.conduction else 0.0
    run = dict(name="synthetic_sedov", lane="S" if not a.conduction else "C3", gamma=GAMMA, R=R, kappa0=kappa0, kappa_exponent=3,
               mu=MU, N=N, T0=T0, E0=E0, rho0=RHO0, xi0=float(xi0))
    json.dump(run, open(os.path.join(a.run_dir, "run.json"), "w"), indent=1)
    rows = []
    dx = 1.0 / N
    cv = R / (GAMMA - 1)
    for t in np.linspace(a.t_end / a.nout, a.t_end, a.nout):
        rs = xi0 * (E0 * t ** 2 / RHO0) ** 0.2
        rs_loc = rs * (1 + a.imprint * cubic)
        xi = np.clip(r / rs_loc, 1e-3, None)
        G = np.interp(xi, S["xi"], S["G"], right=S["G"][-1]); U = np.interp(xi, S["xi"], S["U"], right=S["U"][-1]); P = np.interp(xi, S["xi"], S["P"], right=S["P"][-1])
        rho_in = RHO0 * G; u_in = (r / t) * U; p_in = RHO0 * (r / t) ** 2 * P
        s = 0.5 * (1 - np.tanh((r - rs_loc) / (0.8 * dx)))
        rho = s * rho_in + (1 - s) * RHO0; p = s * p_in + (1 - s) * RHO0 * R * T0; vr = s * u_in
        rho = np.maximum(rho, 1e-3 * RHO0)
        T = p / (rho * R)
        if a.conduction:
            rT = 0.7 * rs
            Tpl = max(0.3 * np.exp(-t / 1.5), 2 * T0)
            sT = 0.5 * (1 - np.tanh((r - rT) / (2 * dx)))
            T = sT * Tpl + (1 - sT) * T
            rho = p / (R * T)
        vel = np.stack([vr * nx, vr * ny, vr * nz])
        fn = os.path.join(a.run_dir, "domain", "data_%.6f.h5" % t)
        with h5py.File(fn, "w") as h:
            h.create_dataset("primitives/density", data=rho); h.create_dataset("primitives/pressure", data=p)
            h.create_dataset("primitives/temperature", data=T); h.create_dataset("primitives/velocity", data=vel)
            h.create_dataset("domain/gridX", data=x); h.create_dataset("domain/gridY", data=x); h.create_dataset("domain/gridZ", data=x)
        c = np.sqrt(GAMMA * p / rho); vabs = np.abs(vr)
        lam_ac = 3 * (vabs + c).max() / dx
        lam_diff = 12 * (kappa0 * T ** 3 / (rho * cv)).max() / dx ** 2
        axes = [rho[N // 2:, N // 2, N // 2], rho[:N // 2, N // 2, N // 2][::-1], rho[N // 2, N // 2:, N // 2], rho[N // 2, :N // 2, N // 2][::-1],
                rho[N // 2, N // 2, N // 2:], rho[N // 2, N // 2, :N // 2][::-1]]
        paxes = [p[N // 2:, N // 2, N // 2], p[:N // 2, N // 2, N // 2][::-1], p[N // 2, N // 2:, N // 2], p[N // 2, :N // 2, N // 2][::-1],
                 p[N // 2, N // 2, N // 2:], p[N // 2, N // 2, :N // 2][::-1]]
        rr = (np.arange(N // 2) + 0.5) * dx
        r_shock = np.mean([rr[np.where(pa >= 2 * RHO0 * R * T0)[0].max()] if (pa >= 2 * RHO0 * R * T0).any() else 0.0 for pa in paxes])
        rows.append((t, lam_ac, lam_diff, lam_diff / lam_ac, (vabs / c).max(), r_shock))
    with open(os.path.join(a.run_dir, "diagnostics.csv"), "w") as f:
        f.write("t,lam_ac,lam_diff_cv,ratio_cv,max_mach,r_shock\n")
        for row in rows:
            f.write(",".join("%.8g" % v for v in row) + "\n")
    print("wrote", a.nout, "outputs at N =", N, "in", a.run_dir, "(xi0 = %.4f)" % xi0)


def write_tgv(a, U0=0.3, kappa0=0.05):
    N = a.N
    x = (np.arange(N) + 0.5) / N
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    k0 = 2 * np.pi
    dx = 1.0 / N
    os.makedirs(os.path.join(a.run_dir, "domain"), exist_ok=True)
    run = dict(name="synthetic_tgv", lane="TGV_k2", gamma=GAMMA, R=R, kappa0=kappa0, kappa_exponent=3, mu=MU, N=N, T0=1.0, rho0=RHO0)
    json.dump(run, open(os.path.join(a.run_dir, "run.json"), "w"), indent=1)
    rng = np.random.default_rng(1)
    kk = np.fft.fftfreq(N, d=1.0 / N)
    KX, KY, KZ = np.meshgrid(kk, kk, kk, indexing="ij")
    K = np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2); K[0, 0, 0] = 1
    band = (K >= 2) & (K <= 12)
    ph = (rng.standard_normal((3, N, N, N)) + 1j * rng.standard_normal((3, N, N, N))) * band * K ** (-11.0 / 6.0)
    kdotv = (KX * ph[0] + KY * ph[1] + KZ * ph[2]) / K ** 2
    ph[0] -= kdotv * KX; ph[1] -= kdotv * KY; ph[2] -= kdotv * KZ
    ur = np.array([np.fft.ifftn(ph[i]).real for i in range(3)])
    ur *= U0 / np.sqrt((ur ** 2).sum(0).mean())
    cv = R / (GAMMA - 1)
    rows = []
    for t in np.linspace(a.t_end / a.nout, a.t_end, a.nout):
        amp = 0.5 * (1 - np.exp(-t / 0.4)); dec = np.exp(-0.1 * t)
        u = dec * U0 * np.sin(k0 * X) * np.cos(k0 * Y) * np.cos(k0 * Z) + amp * ur[0]
        v = -dec * U0 * np.cos(k0 * X) * np.sin(k0 * Y) * np.cos(k0 * Z) + amp * ur[1]
        w = amp * ur[2]
        p = 0.6 + dec * (U0 ** 2 / 16) * (np.cos(2 * k0 * X) + np.cos(2 * k0 * Y)) * (np.cos(2 * k0 * Z) + 2)
        rho = 1.0 + 0.6 * (p - 0.6)
        T = np.clip(p / (rho * R) * (1 + 0.05 * np.sin(k0 * X) * np.sin(k0 * Y)), 0.85, 1.2)
        p = rho * R * T
        fn = os.path.join(a.run_dir, "domain", "data_%.6f.h5" % t)
        with h5py.File(fn, "w") as h:
            h.create_dataset("primitives/density", data=rho); h.create_dataset("primitives/pressure", data=p)
            h.create_dataset("primitives/temperature", data=T); h.create_dataset("primitives/velocity", data=np.stack([u, v, w]))
            h.create_dataset("domain/gridX", data=x); h.create_dataset("domain/gridY", data=x); h.create_dataset("domain/gridZ", data=x)
        c = np.sqrt(GAMMA * p / rho); vabs = np.sqrt(u ** 2 + v ** 2 + w ** 2)
        lam_ac = 3 * (vabs + c).max() / dx; lam_diff = 12 * (kappa0 * T ** 3 / (rho * cv)).max() / dx ** 2
        rows.append((t, lam_ac, lam_diff, lam_diff / lam_ac, (vabs / c).max()))
    with open(os.path.join(a.run_dir, "diagnostics.csv"), "w") as f:
        f.write("t,lam_ac,lam_diff_cv,ratio_cv,max_mach\n")
        for row in rows:
            f.write(",".join("%.8g" % v for v in row) + "\n")
    print("wrote", a.nout, "Taylor-Green-like outputs at N =", N, "in", a.run_dir)


if __name__ == "__main__":
    main()
