"""E28 T4 task 1: w_S = wall of ONE scalar-operator product (the S matvec of a complex-shifted solve) / wall of ONE f.

What it measures (numpy, float64 / complex128, laptop CPU, BLAS/OMP threads fixed by the caller's env, default 1):
  1D (N = 128, 256; E13 PART_E gas gamma = 5/3, R = 0.6; state = the heated sound wave at rest 'wave', heat ratio 30,
      and the heated moving spot 'spot' (Mach 0.3)):
      f        = euler1dh.f_full (production mirror: WENO5-Z on characteristic-primitive variables + HLLC/Einfeldt +
                 the heat term)  [the denominator];  also f_lin = the same f with LINEAR weights (euler1dh.linear5_left,
                 the T1 chord's f), reported separately.
      S_F1     = the F1 shifted-solve scalar operator (E18 mu_shift1d momentum elimination):
                 S m = m - g^2 D6(alpha D6 m + beta D6(eta m)),  g = dt / r (complex), r = ws.mu_roots[0]
                 (3 D6 applications on a complex vector).
      also: rhs+back = the elimination's right-hand side and back-substitution per shifted solve; S_real = the same
      operator with a real g (the real-shifted surrogate); FFT apply = the constant-coefficient periodic inverse.
  3D (16^3, 5 fields; the E13 base3d 16^3 toy f written in numpy: global Lax-Friedrichs flux splitting + componentwise
      WENO5-Z (eps 1e-30) + conservative difference, periodic, + an energy-row heat term kappa = kcoef T^3 with the
      1D mirror's stencil (CENTRAL4 face T, 4th-order face gradient) along each axis.  DECLARED: numpy toy f, not
      JAX-Fluids; the toy f is LIGHTER than JAX-Fluids' characteristic-primitive WENO5-Z + HLLC, so this w_S is an
      upper (conservative) estimate of the production ratio.)
      S3_F1    = the 3D F1 scalar operator in the pressure-like unknown q = alpha drho + beta dE (3D elimination):
                 S q = q - g^2 sum_a [alpha D_a D_a q + beta D_a(eta D_a q)]   (9 D6 per matvec, complex).
Every timing = median over many repeats (after warm-up) of time.perf_counter around one call.
Usage: python t4_ws.py [--reps 400] -> results/T4/t4_ws.json (+ printed table)."""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E28 = os.path.dirname(HERE)
EXP = os.path.dirname(E28)
E13C = os.path.join(EXP, "E13_sound_in_L_team", "code")
for p in (os.path.join(E13C, "base"), os.path.join(E13C, "E")):
    if p not in sys.path:
        sys.path.append(p)
sys.path.insert(0, HERE)
import euler1dh as EH  # noqa: E402  (read-only)
import problems as PB  # noqa: E402  (read-only)
import lac1d as LA  # noqa: E402  (read-only)
from e28_weights import WeightSet  # noqa: E402

RES = os.path.join(E28, "results", "T4")
os.makedirs(RES, exist_ok=True)
GAM = EH.GAM
C6 = LA.C6


def timeit(fn, reps, warm=20):
    for _ in range(warm):
        fn()
    ts = np.empty(reps)
    for i in range(reps):
        t0 = time.perf_counter()
        fn()
        ts[i] = time.perf_counter() - t0
    return {"median": float(np.median(ts)), "p10": float(np.percentile(ts, 10)), "p90": float(np.percentile(ts, 90)),
            "reps": reps}


# ----------------------------------------------------------------------------------------------- 1D operators
def coeffs_1d(U, dx, dt, kap0, w_mode="hc"):
    """F1 heat-consistent at-rest coefficients (E18 mu_shift1d.coeffs)."""
    rho, u, p = EH.prim(U)
    N = U.shape[1]
    if w_mode == "hc" and kap0 > 0:
        hj = EH.HeatJac(U, dx, kap0)
        s = dt * np.abs(LA.diagLk(hj.kf, dx) / (rho * EH.CV))
        w = s / (1 + s)
    else:
        w = np.full(N, float(w_mode)) if not isinstance(w_mode, str) else np.zeros(N)
    cT2, e, h = p / rho, p / ((GAM - 1) * rho), GAM * p / ((GAM - 1) * rho)
    return w * cT2, (1 - w) * (GAM - 1), (1 - w) * h + w * e, w


def make_S1(al, be, et, dx, g):
    g2 = g * g

    def S(m):
        return m - g2 * LA.D6(al * LA.D6(m, dx) + be * LA.D6(et * m, dx), dx)
    return S


def make_rhs_back_1d(al, be, et, dx, dt, r):
    def rhs(p):
        return -p[1] / r + (dt / r ** 2) * LA.D6(al * p[0] + be * p[2], dx)

    def back(p, m):
        return np.stack([-(p[0] + dt * LA.D6(m, dx)) / r, m, -(p[2] + dt * LA.D6(et * m, dx)) / r])
    return rhs, back


def make_fft_1d(al, be, et, dx, g, N):
    th = 2 * np.pi * np.fft.fftfreq(N)
    s6 = sum(2 * c * np.sin(k * th) for k, c in enumerate(C6, start=1))
    cbar = float(np.mean(al + be * et))
    sym = 1.0 + g * g * cbar * (s6 / dx) ** 2

    def P(v):
        return np.fft.ifft(np.fft.fft(v) / sym)
    return P


# ----------------------------------------------------------------------------------------------- 3D toy (numpy)
def d6_3(v, ax, dx):
    out = c6sum = None
    for k, c in enumerate(C6, start=1):
        t = c * (np.roll(v, -k, ax) - np.roll(v, k, ax))
        out = t if out is None else out + t
    return out / dx


def weno_face(v0, v1, v2, v3, v4):
    b0 = 13.0 / 12.0 * (v0 - 2 * v1 + v2) ** 2 + 0.25 * (v0 - 4 * v1 + 3 * v2) ** 2
    b1 = 13.0 / 12.0 * (v1 - 2 * v2 + v3) ** 2 + 0.25 * (v1 - v3) ** 2
    b2 = 13.0 / 12.0 * (v2 - 2 * v3 + v4) ** 2 + 0.25 * (3 * v2 - 4 * v3 + v4) ** 2
    t5 = np.abs(b0 - b2)
    eps = 1e-30
    a0 = 0.1 * (1 + t5 / (b0 + eps)); a1 = 0.6 * (1 + t5 / (b1 + eps)); a2 = 0.3 * (1 + t5 / (b2 + eps))
    s = a0 + a1 + a2
    return ((a0 / s) * (2 * v0 - 7 * v1 + 11 * v2) + (a1 / s) * (-v1 + 5 * v2 + 2 * v3)
            + (a2 / s) * (2 * v2 + 5 * v3 - v4)) / 6.0


class Toy3D:
    """numpy mirror of the E13 base3d 16^3 toy f (e9_toy.make_conv + an energy-row heat term)."""
    GAM = 1.4

    def __init__(self, N=16, mach=0.0, amp=1e-4, kcoef=1e-6):
        self.N, self.dx = N, 1.0 / N
        x = (np.arange(N) + 0.5) / N
        X = x[:, None, None] * np.ones((1, N, N))
        g = self.GAM
        p0, rho0 = 1.0 / g, 1.0
        ph = np.cos(2 * np.pi * X)
        rho = rho0 + amp * ph
        vx = mach + amp * ph
        p = p0 + amp * ph
        self.u = np.stack([rho, rho * vx, 0 * rho, 0 * rho, p / (g - 1) + 0.5 * rho * vx ** 2])
        self.alpha = 1.3 * (1.0 + mach)
        self.kcoef = kcoef
        self.cv = 1.0 / (g - 1)                          # R = 1

    def flux(self, u, a):
        g = self.GAM
        rho = u[0]
        vel = u[1 + a] / rho
        p = (g - 1.0) * (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho)
        F = np.stack([u[1 + a], u[1] * vel, u[2] * vel, u[3] * vel, (u[4] + p) * vel])
        F[1 + a] += p
        return F

    def heat(self, u):
        rho = u[0]
        T = (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho) / (rho * self.cv)
        out = np.zeros_like(T)
        dx = self.dx
        for a in range(3):
            r = lambda q, k: np.roll(q, k, a)
            tf = (-r(T, 1) + 9.0 * T + 9.0 * r(T, -1) - r(T, -2)) / 16.0
            kf = self.kcoef * tf ** 3
            fl = kf * (r(T, 1) - 27.0 * T + 27.0 * r(T, -1) - r(T, -2)) / (24.0 * dx)
            out += (fl - r(fl, 1)) / dx
        return out

    def f(self, u):
        out = np.zeros_like(u)
        al = self.alpha
        for a in range(3):
            ax = a + 1
            F = self.flux(u, a)
            Fp, Fm = 0.5 * (F + al * u), 0.5 * (F - al * u)
            sh = lambda q, k: np.roll(q, -k, ax)
            fp = weno_face(sh(Fp, -2), sh(Fp, -1), Fp, sh(Fp, 1), sh(Fp, 2))
            fm = weno_face(sh(Fm, 3), sh(Fm, 2), sh(Fm, 1), Fm, sh(Fm, -1))
            Fh = fp + fm
            out -= (Fh - np.roll(Fh, 1, ax)) / self.dx
        out[4] += self.heat(u)
        return out

    def coeffs(self, w):
        g = self.GAM
        u = self.u
        rho = u[0]
        p = (g - 1.0) * (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho)
        cT2, e, h = p / rho, p / ((g - 1) * rho), g * p / ((g - 1) * rho)
        return w * cT2, (1 - w) * (g - 1) * np.ones_like(rho), (1 - w) * h + w * e


def make_S3(al, be, et, dx, g):
    g2 = g * g

    def S(q):
        acc = None
        for a in range(3):
            d = d6_3(q, a, dx)
            t = al * d6_3(d, a, dx) + be * d6_3(et * d, a, dx)
            acc = t if acc is None else acc + t
        return q - g2 * acc
    return S


def make_rhs_back_3d(al, be, et, dx, dt, r):
    """(B - r I) v = p in 3D, v = (drho, m_x, m_y, m_z, dE), L_ac = (-div m, -grad(al drho + be dE), -div(eta m))."""
    def rhs(p):
        div_m = sum(d6_3(p[1 + a], a, dx) for a in range(3))
        div_em = sum(d6_3(et * p[1 + a], a, dx) for a in range(3))
        return -(al * p[0] + be * p[4]) / r + (dt / r ** 2) * (al * div_m + be * div_em)

    def back(p, q):
        m = [-(p[1 + a] + dt * d6_3(q, a, dx)) / r for a in range(3)]
        drho = -(p[0] + dt * sum(d6_3(m[a], a, dx) for a in range(3))) / r
        dE = -(p[4] + dt * sum(d6_3(et * m[a], a, dx) for a in range(3))) / r
        return np.stack([drho, m[0], m[1], m[2], dE])
    return rhs, back


def verify_3d_elim(N=6, seed=0):
    """Dense check of the 3D elimination on a small grid: (B - r I) v = p to round-off."""
    toy = Toy3D(N, amp=0.05)
    rng = np.random.default_rng(seed)
    w = 0.3 + 0.4 * rng.random((N, N, N))
    al, be, et = toy.coeffs(w)
    dx, dt = toy.dx, 4.0 * toy.dx
    ws = WeightSet.from_env()
    r = ws.mu_roots[0]
    rhs, back = make_rhs_back_3d(al, be, et, dx, dt, r)
    S = make_S3(al, be, et, dx, dt / r)
    n = N ** 3
    Sm = np.zeros((n, n), complex)
    for j in range(n):
        e = np.zeros(n, complex); e[j] = 1
        Sm[:, j] = S(e.reshape(N, N, N)).ravel()

    def Lac(v):
        return np.stack([-sum(d6_3(v[1 + a], a, dx) for a in range(3))]
                        + [-d6_3(al * v[0] + be * v[4], a, dx) for a in range(3)]
                        + [-sum(d6_3(et * v[1 + a], a, dx) for a in range(3))])
    p = rng.standard_normal((5, N, N, N)) + 0j
    q = np.linalg.solve(Sm, rhs(p).ravel()).reshape(N, N, N)
    v = back(p, q)
    res = dt * Lac(v) - r * v - p
    return float(np.linalg.norm(res) / np.linalg.norm(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=400)
    a = ap.parse_args()
    ws = WeightSet.from_env()
    r1 = ws.mu_roots[0]
    thr = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    out = {"doc": __doc__, "weights": ws.name, "mu_roots": [[r.real, r.imag] for r in ws.mu_roots],
           "hardware": {"cpu": "Intel(R) Core(TM) Ultra 7 255U (12 cores / 14 logical), 16 GB, Windows 11",
                        "platform": platform.platform(), "python": platform.python_version(),
                        "numpy": np.__version__, "threads_env": thr},
           "rows": []}
    rows = out["rows"]
    print("weights", ws.name, "threads", thr)
    # ---------------- 1D
    for N in (128, 256):
        for name in ("wave", "spot"):
            P = PB.build(name, N)
            U, dx, kap0 = P["U0"], P["dx"], P["kap0"]
            cfl = 8.0
            dt = cfl * dx / P["smax"]
            al, be, et, w = coeffs_1d(U, dx, dt, kap0, "hc")
            S = make_S1(al, be, et, dx, dt / r1)
            Sr = make_S1(al, be, et, dx, dt / abs(r1))
            rhs, back = make_rhs_back_1d(al, be, et, dx, dt, r1)
            Pf = make_fft_1d(al, be, et, dx, dt / r1, N)
            rng = np.random.default_rng(1)
            m = rng.standard_normal(N) + 1j * rng.standard_normal(N)
            mr = rng.standard_normal(N)
            pv = rng.standard_normal((3, N)) + 0j
            t_f = timeit(lambda: EH.f_full(U, dx, kap0), a.reps)
            t_fl = timeit(lambda: EH.f_full(U, dx, kap0, EH.linear5_left), a.reps)
            t_S = timeit(lambda: S(m), a.reps * 5)
            t_Sr = timeit(lambda: Sr(mr), a.reps * 5)
            t_rb = timeit(lambda: back(pv, rhs(pv)), a.reps * 5)
            t_fft = timeit(lambda: Pf(m), a.reps * 5)
            row = {"dim": "1D", "N": N, "state": name, "cfl_c_plus_u": cfl, "w_mean": float(w.mean()),
                   "t_f": t_f, "t_f_lin": t_fl, "t_S": t_S, "t_S_real": t_Sr, "t_rhs_back": t_rb, "t_fft": t_fft,
                   "w_S": t_S["median"] / t_f["median"], "w_S_vs_flin": t_S["median"] / t_fl["median"],
                   "w_S_real": t_Sr["median"] / t_f["median"], "w_rhs_back": t_rb["median"] / t_f["median"],
                   "w_fft": t_fft["median"] / t_f["median"]}
            rows.append(row)
            print("1D N=%d %-5s f %.3es  f_lin %.3es  S %.3es  w_S %.4f (vs f_lin %.4f)  S_real %.4f  rhs+back %.4f  fft %.4f"
                  % (N, name, t_f["median"], t_fl["median"], t_S["median"], row["w_S"], row["w_S_vs_flin"],
                     row["w_S_real"], row["w_rhs_back"], row["w_fft"]), flush=True)
    # ---------------- 3D
    err3 = verify_3d_elim()
    out["verify_3d_elimination_rel_residual_N6"] = err3
    print("3D elimination check (dense, N=6): rel residual %.2e" % err3)
    for mach in (0.0, 0.35):
        toy = Toy3D(16, mach=mach)
        dx = toy.dx
        dt = 8.0 * dx / (1.0 + mach)
        w = 0.5 * np.ones((16, 16, 16))
        al, be, et = toy.coeffs(w)
        S = make_S3(al, be, et, dx, dt / r1)
        Sr = make_S3(al, be, et, dx, dt / abs(r1))
        rhs, back = make_rhs_back_3d(al, be, et, dx, dt, r1)
        rng = np.random.default_rng(2)
        q = rng.standard_normal((16, 16, 16)) + 1j * rng.standard_normal((16, 16, 16))
        qr = q.real.copy()
        pv = rng.standard_normal((5, 16, 16, 16)) + 0j
        th = 2 * np.pi * np.fft.fftfreq(16)
        s6 = sum(2 * c * np.sin(k * th) for k, c in enumerate(C6, start=1)) / dx
        K2 = s6[:, None, None] ** 2 + s6[None, :, None] ** 2 + s6[None, None, :] ** 2
        sym = 1.0 + (dt / r1) ** 2 * float(np.mean(al + be * et)) * K2
        Pf = lambda v: np.fft.ifftn(np.fft.fftn(v) / sym)
        t_f = timeit(lambda: toy.f(toy.u), max(a.reps // 4, 50))
        t_S = timeit(lambda: S(q), a.reps)
        t_Sr = timeit(lambda: Sr(qr), a.reps)
        t_rb = timeit(lambda: back(pv, rhs(pv)), a.reps)
        t_fft = timeit(lambda: Pf(q), a.reps)
        row = {"dim": "3D", "N": 16, "state": "toy wave, Mach %.2f" % mach, "w_blend": 0.5, "t_f": t_f, "t_S": t_S,
               "t_S_real": t_Sr, "t_rhs_back": t_rb, "t_fft": t_fft,
               "w_S": t_S["median"] / t_f["median"], "w_S_real": t_Sr["median"] / t_f["median"],
               "w_rhs_back": t_rb["median"] / t_f["median"], "w_fft": t_fft["median"] / t_f["median"]}
        rows.append(row)
        print("3D 16^3 Mach %.2f  f %.3es  S %.3es  w_S %.4f  S_real %.4f  rhs+back %.4f  fft %.4f"
              % (mach, t_f["median"], t_S["median"], row["w_S"], row["w_S_real"], row["w_rhs_back"], row["w_fft"]),
              flush=True)
    tag = os.environ.get("T4_TAG", "t1")
    json.dump(out, open(os.path.join(RES, "t4_ws_%s.json" % tag), "w"), indent=1)


if __name__ == "__main__":
    main()
