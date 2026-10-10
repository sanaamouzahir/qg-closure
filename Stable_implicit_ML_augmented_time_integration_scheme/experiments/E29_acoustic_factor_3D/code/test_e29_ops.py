"""E29 unit tests for e29_ops (laptop CPU, small grids).  Run: python test_e29_ops.py  -> prints PASS/FAIL per check and
writes results/unit/test_e29_ops.json.  Checks:
  T1 |A_d| v by the quadratic polynomial == R |Lambda| R^-1 v by numpy eig, cellwise, random states incl. supersonic.
  T2 A_d v by jvp == the analytic Euler flux Jacobian (numpy) times v.
  T3 L_conv on a UNIFORM state == its Fourier symbol -(i s6 A + d6 |A|)/dx on a plane wave (constant-coefficient identity).
  T4 B_P matvec vs the dense matrix assembled by unit vectors (6^3), and (B_P - a I)^-1 by the pi-elimination
     (exact: dense solve of S) vs the dense 5N^3 complex solve, random smooth state, w heat-consistent and 0.
  T5 COCG (+FFT conditioner) to 1e-12 vs dense; breakdown flag.
  T6 mu^-1: one-solve == two-solve to round-off, and mu(B) z == q (backward error) with B dense.
  T7 A_lin matvec vs dense polynomial assembly (small 4^3, with a dense random 'L' standing in for the heat Jacobian).
  T8 InnerGMRES with k = 5n (n = dim) and Pinv = I reproduces A_lin^-1 r (sanity of the inner Krylov)."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E29 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(E29), "E28_acoustic_factor_F123", "code"))
import e29_ops as O  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from e28_weights import WeightSet  # noqa: E402

GAS = O.Gas(5.0 / 3.0, 0.6)
RES = {}


def report(name, val, tol):
    ok = bool(val <= tol)
    RES[name] = {"value": float(val), "tol": tol, "pass": ok}
    print("%-60s %.2e (tol %.0e) %s" % (name, val, tol, "PASS" if ok else "FAIL"), flush=True)


def smooth_state(N, rng, mach=0.0, amp=0.1):
    x = (np.arange(N) + 0.5) / N
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")

    def f():
        k = rng.integers(1, 3, 3)
        ph = rng.uniform(0, 2 * np.pi, 3)
        return np.sin(2 * np.pi * k[0] * X + ph[0]) * np.cos(2 * np.pi * k[1] * Y + ph[1]) * np.sin(2 * np.pi * k[2] * Z + ph[2])
    rho = 1 + amp * f()
    p = 0.6 * (1 + amp * f())
    c = np.sqrt(GAS.gamma * 0.6)
    vel = [mach * c * (0.6, 0.5, 0.4)[d] + amp * c * f() for d in range(3)]
    E = p / (GAS.gamma - 1) + 0.5 * rho * sum(v * v for v in vel)
    return np.stack([rho, rho * vel[0], rho * vel[1], rho * vel[2], E])


def euler_jac(u, d):
    g = GAS.gamma
    rho = u[0]
    vel = u[1:4] / rho
    p = (g - 1) * (u[4] - 0.5 * rho * np.sum(vel ** 2))
    H = (u[4] + p) / rho
    q2 = np.sum(vel ** 2)
    A = np.zeros((5, 5))
    A[0, 1 + d] = 1
    for i in range(3):
        A[1 + i, 0] = -vel[i] * vel[d] + (d == i) * (g - 1) * 0.5 * q2
        for j in range(3):
            A[1 + i, 1 + j] = (i == j) * vel[d] + (j == d) * vel[i] - (i == d) * (g - 1) * vel[j]
        A[1 + i, 4] = (i == d) * (g - 1)
    A[4, 0] = vel[d] * ((g - 1) * 0.5 * q2 - H)
    for j in range(3):
        A[4, 1 + j] = (j == d) * H - (g - 1) * vel[d] * vel[j]
    A[4, 4] = g * vel[d]
    return A


def dense_of(op, shape):
    n = int(np.prod(shape))
    M = np.zeros((n, n), dtype=complex)
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        M[:, j] = np.asarray(op(jnp.asarray(e.reshape(shape)))).ravel()
    return M


def main():
    rng = np.random.default_rng(29)
    ws = WeightSet.from_env()
    # T1 / T2
    N = 4
    errs1, errs2 = [], []
    for mach in (0.0, 0.5, 1.6):
        u = smooth_state(N, rng, mach=mach, amp=0.2)
        cl = O.ConvLin(GAS, jnp.asarray(u), 1.0 / N)
        v = rng.standard_normal(u.shape)
        for d in range(3):
            Av = np.asarray(cl.Av(jnp.asarray(v), d))
            aAv = np.asarray(cl.absAv(jnp.asarray(v), d))
            for idx in [(0, 0, 0), (1, 2, 3), (3, 1, 2)]:
                uc = u[(slice(None),) + idx]
                A = euler_jac(uc, d)
                lam, R = np.linalg.eig(A)
                absA = np.real(R @ np.diag(np.abs(lam)) @ np.linalg.inv(R))
                vc = v[(slice(None),) + idx]
                errs2.append(np.max(np.abs(Av[(slice(None),) + idx] - A @ vc)) / np.max(np.abs(A @ vc)))
                errs1.append(np.max(np.abs(aAv[(slice(None),) + idx] - absA @ vc)) / np.max(np.abs(absA @ vc)))
    report("T1 |A|v polynomial vs eig (Mach 0/0.5/1.6)", max(errs1), 1e-12)
    report("T2 A v jvp vs analytic Euler Jacobian", max(errs2), 1e-13)
    # T3 uniform state symbol
    N = 16
    dx = 1.0 / N
    ub = np.array([1.0, 0.3, -0.2, 0.15, 0.6 / (GAS.gamma - 1) + 0.5 * (0.09 + 0.04 + 0.0225)])
    u = np.broadcast_to(ub[:, None, None, None], (5, N, N, N)).copy()
    cl = O.ConvLin(GAS, jnp.asarray(u), dx)
    x = (np.arange(N) + 0.5) * dx
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    kv = np.array([3, -2, 5])
    ph = 2 * np.pi * (kv[0] * X + kv[1] * Y + kv[2] * Z)
    vh = rng.standard_normal(5)
    v = np.real(vh[:, None, None, None] * np.exp(1j * ph))
    Lv = np.asarray(cl.apply(jnp.asarray(v)))
    sym = np.zeros((5, 5), complex)
    for d in range(3):
        th = 2 * np.pi * kv[d] / N
        s6 = sum(2 * c * np.sin(k * th) for k, c in enumerate(O.C6, start=1))
        d6 = 64 * np.sin(th / 2) ** 6 / 60.0
        A = euler_jac(ub, d)
        lam, R = np.linalg.eig(A)
        absA = np.real(R @ np.diag(np.abs(lam)) @ np.linalg.inv(R))
        sym += -(1j * s6 * A + d6 * absA) / dx
    ref = np.real((sym @ vh)[:, None, None, None] * np.exp(1j * ph))
    report("T3 L_conv uniform state vs symbol", np.max(np.abs(Lv - ref)) / np.max(np.abs(ref)), 1e-12)
    # T4-T6 acoustic operator, 6^3
    N = 6
    dx = 1.0 / N
    u = smooth_state(N, rng, mach=0.0, amp=0.2)
    rho = u[0]
    for wmode in ("hc", "ad"):
        dt = 4.0 * dx
        diag = (30.0 * (1 + 0.3 * rng.uniform(size=rho.shape))) if wmode == "hc" else None
        ac = O.AcRest(GAS, jnp.asarray(u), dx, dt, diagLEE=None if diag is None else jnp.asarray(diag))
        Bd = dense_of(ac.apply, u.shape)
        v = rng.standard_normal(u.shape)
        report("T4 B_P matvec vs dense [%s]" % wmode,
               np.linalg.norm(np.asarray(ac.apply(jnp.asarray(v))).ravel() - Bd @ v.ravel()) / np.linalg.norm(Bd @ v.ravel()),
               1e-14)
        a = ws.mu_roots[0]
        n = Bd.shape[0]
        xd = np.linalg.solve(Bd - a * np.eye(n), v.ravel())
        # exact elimination: dense S
        Sd = dense_of(lambda q: ac.S(q, a), u.shape[1:])
        b = np.asarray(ac.rhs(jnp.asarray(v, dtype=complex), a)).ravel()
        pi = np.linalg.solve(Sd, b).reshape(u.shape[1:])
        xe = np.asarray(ac.back(jnp.asarray(v, dtype=complex), jnp.asarray(pi), a)).ravel()
        report("T4 pi-elimination (exact S) vs dense shifted solve [%s]" % wmode,
               np.linalg.norm(xe - xd) / np.linalg.norm(xd), 1e-12)
        sol = O.make_shift_solver(ac, a, 1e-12, maxit=400)
        xk, its, rel, brk = sol(jnp.asarray(v))
        report("T5 COCG+FFT (1e-12) vs dense [%s] its=%d brk=%s" % (wmode, its, brk),
               np.linalg.norm(np.asarray(xk).ravel() - xd) / np.linalg.norm(xd), 1e-9)
        muB = np.eye(n) - ws.a1 * Bd + ws.a2 * Bd @ Bd
        m1 = O.MuInv(ac, ws, 1e-13, mode="one", maxit=400)
        m2 = O.MuInv(ac, ws, 1e-13, mode="two", maxit=400)
        z1 = np.asarray(m1(jnp.asarray(v))).ravel()
        z2 = np.asarray(m2(jnp.asarray(v))).ravel()
        report("T6 mu^-1 one vs two [%s]" % wmode, np.max(np.abs(z1 - z2)) / np.max(np.abs(z2)), 1e-14)
        report("T6 mu(B) z - q backward error, one [%s]" % wmode,
               np.linalg.norm(muB @ z1 - v.ravel()) / np.linalg.norm(v), 1e-11)
        report("T6 cost: S matvecs one=%d two=%d [%s]" % (m1.cnt["S"], m2.cnt["S"], wmode),
               abs(2 * m1.cnt["S"] - m2.cnt["S"]) / max(m2.cnt["S"], 1), 1e-12)
    # T7 / T8 A_lin at 4^3 with a dense SPD-negative stand-in for L
    N = 4
    dx = 1.0 / N
    u = smooth_state(N, rng, mach=0.3, amp=0.1)
    n = u.size
    G = rng.standard_normal((n, n))
    Lm = -(G @ G.T) / n * 5.0
    Lfun = lambda v: jnp.asarray((Lm @ np.asarray(v).ravel()).reshape(u.shape))  # noqa: E731
    cl = O.ConvLin(GAS, jnp.asarray(u), dx)
    dt = 0.05
    al = O.ALin(ws, dt, Lfun, cl.apply)
    Lld = np.real(dense_of(cl.apply, u.shape))
    X = dt * Lm
    B = dt * Lld
    I = np.eye(n)

    def pm(cs, Xm):
        acc = cs[-1] * I
        for c in cs[-2::-1]:
            acc = Xm @ acc + c * I
        return acc
    Ad = pm(ws.E, X) - pm(ws.Wnp1, X) @ B - pm(ws.Wd, X) @ B @ (X + B)
    v = rng.standard_normal(u.shape)
    report("T7 A_lin matvec vs dense", np.linalg.norm(np.asarray(al(jnp.asarray(v))).ravel() - Ad @ v.ravel())
           / np.linalg.norm(Ad @ v.ravel()), 1e-12)
    ig = O.InnerGMRES(al, lambda q: q, k=n)
    z = np.asarray(ig(jnp.asarray(v))).ravel()
    report("T8 InnerGMRES k=n vs dense A_lin^-1", np.linalg.norm(z - np.linalg.solve(Ad, v.ravel()))
           / np.linalg.norm(np.linalg.solve(Ad, v.ravel())), 1e-8)
    os.makedirs(os.path.join(E29, "results", "unit"), exist_ok=True)
    json.dump({"weights": ws.name, "checks": RES, "all_pass": all(r["pass"] for r in RES.values())},
              open(os.path.join(E29, "results", "unit", "test_e29_ops.json"), "w"), indent=1)
    print("ALL PASS" if all(r["pass"] for r in RES.values()) else "SOME FAILED")


if __name__ == "__main__" and not os.environ.get("E29_TEST_A") and not os.environ.get("E29_TEST_F2"):
    main()


def test_a():
    """T9: candidate-(a) at-rest B_P: matvec vs dense; pi-elimination with nested K_d^-1 (exact S by dense) vs dense
    shifted solve; COCG/GMRES path; mu^-1 one vs two; symbol check of the uniform-state B_P(a) against
    -(i s6 Ahat + d6 |Ahat|) per direction."""
    rng = np.random.default_rng(31)
    ws = WeightSet.from_env()
    N = 6
    dx = 1.0 / N
    u = smooth_state(N, rng, mach=0.0, amp=0.2)
    for wmode in ("hc", "ad", "hc-c"):
        dt = 4.0 * dx
        diag = (30.0 * (1 + 0.3 * rng.uniform(size=u[0].shape))) if wmode != "ad" else None
        ac = O.AcRestA(GAS, jnp.asarray(u), dx, dt, diagLEE=None if diag is None else jnp.asarray(diag),
                       diss_speed="c" if wmode == "hc-c" else "ce")
        Bd = dense_of(ac.apply, u.shape)
        n = Bd.shape[0]
        v = rng.standard_normal(u.shape)
        a = ws.mu_roots[0]
        xd = np.linalg.solve(Bd - a * np.eye(n), v.ravel())
        Sd = dense_of(lambda q: ac.S(q, a), u.shape[1:])
        b = np.asarray(ac.rhs(jnp.asarray(v, dtype=complex), a)).ravel()
        pi = np.linalg.solve(Sd, b).reshape(u.shape[1:])
        xe = np.asarray(ac.back(jnp.asarray(v, dtype=complex), jnp.asarray(pi), a)).ravel()
        report("T9 (a) pi-elimination (exact S, nested K) vs dense [%s]" % wmode, np.linalg.norm(xe - xd) / np.linalg.norm(xd), 1e-11)
        sol = O.make_shift_solver(ac, a, 1e-12, maxit=400)
        xk, its, rel, brk = sol(jnp.asarray(v))
        report("T9 (a) Krylov 1e-12 vs dense [%s] its=%d brk=%s" % (wmode, its, brk),
               np.linalg.norm(np.asarray(xk).ravel() - xd) / np.linalg.norm(xd), 1e-9)
        m1 = O.MuInv(ac, ws, 1e-13, mode="one", maxit=400)
        m2 = O.MuInv(ac, ws, 1e-13, mode="two", maxit=400)
        z1 = np.asarray(m1(jnp.asarray(v))).ravel()
        z2 = np.asarray(m2(jnp.asarray(v))).ravel()
        muB = np.eye(n) - ws.a1 * Bd + ws.a2 * Bd @ Bd
        report("T9 (a) mu^-1 one vs two [%s]" % wmode, np.max(np.abs(z1 - z2)) / np.max(np.abs(z2)), 1e-13)
        report("T9 (a) mu(B) z - q backward error [%s]" % wmode, np.linalg.norm(muB @ z1 - v.ravel()) / np.linalg.norm(v), 1e-10)
    # uniform state symbol (adiabatic, at rest): compare with ConvLin of the same uniform state at rest (= J's block)
    N = 8
    dx = 1.0 / N
    ub = np.array([1.0, 0.0, 0.0, 0.0, 0.6 / (GAS.gamma - 1)])
    uu = np.broadcast_to(ub[:, None, None, None], (5, N, N, N)).copy()
    ac = O.AcRestA(GAS, jnp.asarray(uu), dx, 1.0)
    cl = O.ConvLin(GAS, jnp.asarray(uu), dx)
    v = rng.standard_normal(uu.shape)
    report("T9 (a) at rest adiabatic uniform == L_conv (J's convective block)",
           float(jnp.linalg.norm(ac.apply(jnp.asarray(v)) - cl.apply(jnp.asarray(v))) / jnp.linalg.norm(cl.apply(jnp.asarray(v)))), 1e-13)


if __name__ == "__main__" and os.environ.get("E29_TEST_A"):
    test_a()
    print("ALL PASS" if all(r["pass"] for r in RES.values()) else "SOME FAILED")


def test_f2():
    """T10: AcF2A at u = 0 == AcRestA; at w = 0 == ConvLin (exact Euler, incl. dissipation); MuInvF2 vs dense
    mu(B)^-1 backward error (random smooth moving state, 6^3)."""
    rng = np.random.default_rng(41)
    ws = WeightSet.from_env()
    N = 6
    dx = 1.0 / N
    u0 = smooth_state(N, rng, mach=0.0, amp=0.2)
    u0[1:4] = 0.0
    u0[4] = u0[4]  # kinetic energy zero now; E still positive (p from E)
    diag = jnp.asarray(30.0 * (1 + 0.3 * rng.uniform(size=u0[0].shape)))
    f2 = O.AcF2A(GAS, jnp.asarray(u0), dx, 0.3, diagLEE=diag)
    ra = O.AcRestA(GAS, jnp.asarray(u0), dx, 0.3, diagLEE=diag)
    v = jnp.asarray(rng.standard_normal(u0.shape))
    report("T10 F2(a) at u=0 == rest (a)", float(jnp.linalg.norm(f2.apply(v) - ra.apply(v)) / jnp.linalg.norm(ra.apply(v))), 1e-13)
    um = smooth_state(N, rng, mach=0.5, amp=0.2)
    f2 = O.AcF2A(GAS, jnp.asarray(um), dx, 0.3, diagLEE=None)
    cl = O.ConvLin(GAS, jnp.asarray(um), dx)
    report("T10 F2(a) at w=0 == exact Euler L_conv", float(jnp.linalg.norm(f2.apply(v) - 0.3 * cl.apply(v)) / jnp.linalg.norm(0.3 * cl.apply(v))), 1e-13)
    f2 = O.AcF2A(GAS, jnp.asarray(um), dx, 0.3, diagLEE=diag)
    Bd = np.real(dense_of(f2.apply, um.shape))
    n = Bd.shape[0]
    muB = np.eye(n) - ws.a1 * Bd + ws.a2 * Bd @ Bd
    m = O.MuInvF2(f2, ws, 1e-12)
    z = np.asarray(m(v)).ravel()
    report("T10 mu(B_F2)^-1 by one Krylov shifted solve, backward error (its %s)" % m.its,
           np.linalg.norm(muB @ z - np.asarray(v).ravel()) / np.linalg.norm(v), 1e-9)


if __name__ == "__main__" and os.environ.get("E29_TEST_F2"):
    test_f2()
    print("ALL PASS" if all(r["pass"] for r in RES.values()) else "SOME FAILED")
