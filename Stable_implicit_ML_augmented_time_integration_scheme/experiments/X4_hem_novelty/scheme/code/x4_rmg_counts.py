"""X4R laptop multigrid solve counts for the rHEM2(E3) shifted solves (spec section 3), numpy twin.

The 3-D operator (temperature form, as e6_core EnergyRow): unknown y (T-perturbation), shifted energy-row system
    S_ex y = D y - gamma dt K_ex y = b,      w = D y,     K_ex y = d/dT [Lk(kappa_faces(T), T)] [y]
                                                          = Lk(kf(T), y) + Lk(kappa'(Tf) face_T(y), T)   (exact, incl. kappa')
with the production 4th-order face gradient / face interpolation (e6_core ScalarAny) and kappa(T) = T^3 on a periodic
cube; hot spot T = 1 + 3 exp(-|r - c|^2 / w^2) (kappa ratio 64, the spec's 64x), D = 1 (rho c_v = 1).
gamma = the two rHEM2(E3) shifts g1 = 0.3465 (real), g2 = 0.1705 - 0.2472 i (complex128 V-cycle, spec 3(2)(a)).

Solvers, each to relative TRUE residual <= 1e-10 (spec 3(1)), V-cycles counted:
  mg_gmres   right-preconditioned GMRES (no restart, complex for g2) on the EXACT S_ex, preconditioner = ONE X3 V-cycle
             (x3_heatpc.build_levels / mg_setup / vcycle, production constants, fine op S2) of the FROZEN operator
             D y - gamma dt K2 y at the same kappa faces: cycles = GMRES iterations
  mg_stat    stationary V-cycle iteration y <- y + V(b - S y) on the FROZEN 4th-order operator S4 (no kappa'): the pure
             'multigrid as a solver' count for the frozen-coefficient operator
|x|max = dt * rho(K_ex) estimated by 30 power iterations; dt chosen for |x|max in {1e1, 1e2, 1e3, 2.6e3, 1e4}.
Run:  python -I x4_rmg_counts.py <n> <out.json>       (n = 32 or 64; 64^3 peak ~0.6 GB)
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
X3 = os.path.abspath(os.path.join(HERE, "..", "..", "..", "X3_numerics_lane", "code", "item1_heatpc"))
sys.path.insert(0, X3)
sys.path.insert(0, HERE)
import x3_heatpc as X  # noqa: E402
import x4_rhem2 as R  # noqa: E402

TOL = 1e-10
MAXIT = 200


def face_T(T, a):
    return (-np.roll(T, 1, a) + 9.0 * T + 9.0 * np.roll(T, -1, a) - np.roll(T, -2, a)) / 16.0


def kappa(T):
    return T ** 3


def dkappa(T):
    return 3.0 * T ** 2


def setup(n, L=1.0):
    dx = (L / n,) * 3
    g = (np.arange(n) + 0.5) / n * L
    X_, Y_, Z_ = np.meshgrid(g, g, g, indexing="ij")
    r2 = (X_ - 0.5 * L) ** 2 + (Y_ - 0.5 * L) ** 2 + (Z_ - 0.5 * L) ** 2
    T = 1.0 + 3.0 * np.exp(-r2 / (0.12 * L) ** 2)
    Tf = [face_T(T, a) for a in range(3)]
    kf = tuple(kappa(t) for t in Tf)
    dkf = tuple(dkappa(t) for t in Tf)
    D = np.ones_like(T)
    return T, kf, dkf, D, dx


def Kex(T, kf, dkf, dx, y):
    acc = X.K4(np, kf, dx, y)
    for a in range(3):                                   # kappa' term: Lk(kappa'(Tf) face_T(y), T), axis a only
        g = (np.roll(T, 1, a) - 27.0 * T + 27.0 * np.roll(T, -1, a) - np.roll(T, -2, a)) / (24.0 * dx[a])
        fl = dkf[a] * face_T(y, a) * g
        acc = acc + (fl - np.roll(fl, 1, a)) / dx[a]
    return acc


def rho_K(T, kf, dkf, dx):
    v = np.cos(np.arange(T.size).reshape(T.shape) * 1.7 + 0.3)
    lam = 0.0
    for _ in range(30):
        w = Kex(T, kf, dkf, dx, v)
        lam = np.linalg.norm(w) / np.linalg.norm(v)
        v = w / np.linalg.norm(w)
    return float(lam)


def gmres_right(A, M, b, tol, maxit):
    bn = np.linalg.norm(b)
    V = [b / bn]
    Z = []
    H = np.zeros((maxit + 1, maxit), dtype=complex)
    g = np.zeros(maxit + 1, dtype=complex)
    g[0] = bn
    for k in range(maxit):
        z = M(V[k])
        Z.append(z)
        w = A(z)
        for _ in range(2):
            for i in range(k + 1):
                h = np.vdot(V[i], w)
                H[i, k] += h
                w = w - h * V[i]
        H[k + 1, k] = np.linalg.norm(w)
        y = np.linalg.lstsq(H[:k + 2, :k + 1], g[:k + 2], rcond=None)[0]
        res = np.linalg.norm(g[:k + 2] - H[:k + 2, :k + 1] @ y) / bn
        if res <= 0.5 * tol or H[k + 1, k] == 0.0:
            break
        V.append(w / H[k + 1, k])
    x = sum(yi * zi for yi, zi in zip(y, Z))
    return x, k + 1


def main(n, out):
    T, kf, dkf, D, dx = setup(n)
    rK = rho_K(T, kf, dkf, dx)
    levs = X.build_levels(np, kf, D, dx)
    rng = np.random.default_rng(1)
    rows = []
    for xmax in (1e1, 1e2, 1e3, 2.6e3, 1e4):
        dt = xmax / rK
        for gname, gam in (("g1_real", R.G1), ("g2_complex", R.G2)):
            cplx = isinstance(gam, complex)
            c0, c1dt = 1.0, -gam * dt
            st = X.mg_setup(np, levs, c0, c1dt)               # frozen K2 hierarchy, fine op S2 (production default)
            V = lambda r, st=st: X.vcycle(np, st, r)          # noqa: E731
            b = rng.standard_normal(T.shape) + (1j * rng.standard_normal(T.shape) if cplx else 0.0)
            Aex = lambda y, c1dt=c1dt: D * y + c1dt * Kex(T, kf, dkf, dx, y)        # noqa: E731
            t1 = time.perf_counter()
            y, its = gmres_right(Aex, V, b.astype(complex), TOL, MAXIT)
            rel = float(np.linalg.norm(b - Aex(y)) / np.linalg.norm(b))
            tg = time.perf_counter() - t1
            # stationary V-cycle iteration on the frozen 4th-order operator S4
            S4 = lambda y, c1dt=c1dt: D * y + c1dt * X.K4(np, kf, dx, y)             # noqa: E731
            st4 = X.mg_setup(np, levs, c0, c1dt, fine_S=S4, fine_diag=c0 * D + c1dt * X.K4diag(np, kf, dx),
                             fine_op="S4")
            ys = np.zeros_like(b, dtype=complex)
            bn = np.linalg.norm(b)
            k_stat, rel_s = 0, 1.0
            hist = []
            while k_stat < 60:
                r = b - S4(ys)
                rel_s = float(np.linalg.norm(r) / bn)
                hist.append(rel_s)
                if rel_s <= TOL or not math.isfinite(rel_s) or (k_stat > 5 and rel_s > hist[-2]):
                    break
                ys = ys + X.vcycle(np, st4, r)
                k_stat += 1
            rows.append({"n": n, "xmax": xmax, "dt": dt, "shift": gname, "gamma": str(gam),
                         "mg_gmres_vcycles": its, "mg_gmres_true_rel": rel, "mg_gmres_wall_s": tg,
                         "mg_stat_S4_vcycles": k_stat, "mg_stat_final_rel": rel_s,
                         "mg_stat_conv_factor": (hist[-1] / hist[0]) ** (1.0 / max(1, len(hist) - 1)) if hist[0] > 0
                         else None, "mg_stat_converged": rel_s <= TOL})
            print(rows[-1], flush=True)
    res = {"what": __doc__.split("\n")[0], "n": n, "rho_Kex": rK, "kappa_ratio": float(kappa(T.max()) / kappa(T.min())),
           "constants": X.constants(), "x3_sha256": X.sha_self(), "rows": rows,
           "vcycle_level_apps": X.vcycle_level_apps(X.mg_nlev(n)), "vcycle_fine_eq": X.vcycle_cost(X.mg_nlev(n))}
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
