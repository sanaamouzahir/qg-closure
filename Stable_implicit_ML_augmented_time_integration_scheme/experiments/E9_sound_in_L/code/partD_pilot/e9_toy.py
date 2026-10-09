"""E9 pilot laptop toy (CPU jax, venv C:/Users/mouza/u1venv).  Runs the SAME e9_step.Step9 the GPU pilot will run,
on a 3D toy context whose f has real acoustics and a real WENO5-Z nonlinearity:
    f(u) = heat term H(T) (production e6_core.ScalarAny, kappa = coef T^3)
         + convective term: global Lax-Friedrichs flux splitting (fixed alpha), componentwise WENO5-Z (eps 1e-30, the
           lane's value), conservative flux difference, periodic, 16^3.
    jvp_frozen(u, v) = jax.jvp of the same f with the WENO5-Z nonlinear weights under stop_gradient (the toy analogue
           of the GPU lever-3a frozen-weight JVP).
Checks:
  (a) L_ac (JAX, 3D) against an independent numpy implementation;
  (b) the elimination factor solve against a dense direct solve of (I - g(L_ac + K_E)) (8^3 sub-toy), with and
      without heat; SPD of the scalar operator (symmetry error, min eigenvalue);
  (c) relaxed weights install / restore;
  (d) marches, 5 steps each: sound wave at rest (y = 1, 3.5, 7) and against a Mach-0.3 flow (y = 2), for
      V0 = production step (option B, heat-only M, full residual), V1 = Step9 full residual, V2 = Step9 'Glin', V3 = V2 + floored momentum norm.
Usage: C:/Users/mouza/u1venv/Scripts/python.exe e9_toy.py   -> results/partD_pilot/e9_toy.json"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
E9 = os.path.dirname(os.path.dirname(HERE))
EXP = os.path.dirname(E9)
sys.path.insert(0, os.path.join(EXP, "E8b_order_diagnosis", "code"))
import e8b_toy as TOY  # noqa: E402  (imports E8 code read-only; CPU jax)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import e9_ac as AC  # noqa: E402
import e9_weights as W9  # noqa: E402
import e9_step as ST  # noqa: E402

C, S6, S8, WK, P = TOY.C, TOY.S6, TOY.S8, TOY.WK, TOY.P
import e8_weights as W8  # noqa: E402
OUT = os.path.join(E9, "results", "partD_pilot")
os.makedirs(OUT, exist_ok=True)
GAM, RG = 1.4, 1.0


class ToyState:
    def __init__(self, N, Mach=0.0, amp=1e-4, kcoef=1e-6, direction=1, t=0.0):
        self.grid = N
        self.case = {"material_properties": {"equation_of_state": {"model": "IdealGas", "specific_heat_ratio": GAM,
                                                                   "specific_gas_constant": RG},
                                             "transport": {"thermal_conductivity": {
                                                 "model": "CUSTOM", "value": "lambda T: %r*T**3" % kcoef}}},
                     "boundary_conditions": {"x": {"type": "PERIODIC"}},
                     "domain": {a: {"range": [0.0, 1.0], "cells": N} for a in "xyz"}}
        x = (np.arange(N) + 0.5) / N
        X = x[:, None, None] * np.ones((1, N, N))
        c0 = 1.0
        p0, rho0 = 1.0 / GAM, 1.0
        ph = np.cos(2 * np.pi * (X - (Mach * c0 + direction * c0) * t))   # exact linear wave at time t
        rho = rho0 + amp * ph
        vx = Mach * c0 + direction * amp * c0 / rho0 * ph
        p = p0 + amp * c0 ** 2 * ph
        self.u = jnp.asarray(np.stack([rho, rho * vx, 0 * rho, 0 * rho, p / (GAM - 1) + 0.5 * rho * vx ** 2]))
        self.ubg = jnp.asarray(np.stack([rho0 + 0 * X, rho0 * Mach * c0 + 0 * X, 0 * X, 0 * X,
                                         p0 / (GAM - 1) + 0.5 * rho0 * (Mach * c0) ** 2 + 0 * X]))
        self.h_rk3 = 0.3 / N / (1.0 + Mach)
        self.meta = {}
        self.t = 0.0
        self.dx = [1.0 / N] * 3


def weno_face(v0, v1, v2, v3, v4, frozen):
    b0 = 13.0 / 12.0 * (v0 - 2 * v1 + v2) ** 2 + 0.25 * (v0 - 4 * v1 + 3 * v2) ** 2
    b1 = 13.0 / 12.0 * (v1 - 2 * v2 + v3) ** 2 + 0.25 * (v1 - v3) ** 2
    b2 = 13.0 / 12.0 * (v2 - 2 * v3 + v4) ** 2 + 0.25 * (3 * v2 - 4 * v3 + v4) ** 2
    t5 = jnp.abs(b0 - b2)
    eps = 1e-30
    a0 = 0.1 * (1 + t5 / (b0 + eps)); a1 = 0.6 * (1 + t5 / (b1 + eps)); a2 = 0.3 * (1 + t5 / (b2 + eps))
    s = a0 + a1 + a2
    w0, w1, w2 = a0 / s, a1 / s, a2 / s
    if frozen:
        w0, w1, w2 = jax.lax.stop_gradient(w0), jax.lax.stop_gradient(w1), jax.lax.stop_gradient(w2)
    return (w0 * (2 * v0 - 7 * v1 + 11 * v2) + w1 * (-v1 + 5 * v2 + 2 * v3) + w2 * (2 * v2 + 5 * v3 - v4)) / 6.0


def make_conv(N, alpha, frozen):
    dx = 1.0 / N

    def flux(u, a):
        rho = u[0]
        vel = u[1 + a] / rho
        p = (GAM - 1.0) * (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho)
        F = jnp.stack([u[1 + a], u[1] * vel, u[2] * vel, u[3] * vel, (u[4] + p) * vel])
        return F.at[1 + a].add(p)

    def conv(u):
        out = jnp.zeros_like(u)
        for a in range(3):
            ax = a + 1
            F = flux(u, a)
            Fp, Fm = 0.5 * (F + alpha * u), 0.5 * (F - alpha * u)
            sh = lambda q, k: jnp.roll(q, -k, ax)
            fp = weno_face(sh(Fp, -2), sh(Fp, -1), Fp, sh(Fp, 1), sh(Fp, 2), frozen)
            fm = weno_face(sh(Fm, 3), sh(Fm, 2), sh(Fm, 1), Fm, sh(Fm, -1), frozen)
            Fh = fp + fm
            out = out - (Fh - jnp.roll(Fh, 1, ax)) / dx
        return out
    return conv


class ToyOps:
    def __init__(self, S, alpha):
        self.S = S
        self.sc = C.ScalarAny(S)
        sc = self.sc
        conv = make_conv(S.grid, alpha, False)
        convz = make_conv(S.grid, alpha, True)

        def fG(u):
            return jnp.zeros_like(u).at[4].set(sc.H_pure(sc.temperature_pure(u)))
        f = lambda u: fG(u) + conv(u)
        fz = lambda u: fG(u) + convz(u)
        self.RC = type("R", (), {"f": staticmethod(f)})
        self.RG = type("R", (), {"f": staticmethod(fG)})
        self._f = jax.jit(f)
        self._fG = jax.jit(fG)
        self._jC = jax.jit(lambda u, v: jax.jvp(f, (u,), (v,))[1])
        self._jG = jax.jit(lambda u, v: jax.jvp(fG, (u,), (v,))[1])
        self.jvp_frozen = jax.jit(lambda u, v: jax.jvp(fz, (u,), (v,))[1])
        self.n = {"f": 0, "full_jvp": 0, "heat_jvp": 0, "energy_row_ops": 0, "temp_jvp": 0, "vector_ops": 0}
        self.un = self.uP = None
        self.force_exact_5field = False
        self.jvp_rule = "toy"
        self.scalar_error = None

    def L(self, v):
        return self._jG(self.un, v)


class ToyCtx(TOY.FakeCtx):
    def __init__(self, N=16, Mach=0.0, amp=1e-4, kcoef=1e-6, direction=1):
        self.state, self.grid, self.variant = "E9TOY", N, None
        self.S = ToyState(N, Mach, amp, kcoef, direction)
        self.ops = ToyOps(self.S, alpha=1.3 * (1.0 + Mach))
        C.install_temperature_jvp(self.ops.sc)
        self.gas = (GAM, RG)
        self.rk3 = C.make_rk3(self.ops)
        self.t_f = 1.0
        self.unit = {"t_fG_ms": 0.5}
        self.patch = None
        self.ctx = {}
        self.jvp_frozen = self.ops.jvp_frozen


# ------------------------------------------------------------------------------------------- checks (a), (b), (c)
def np_D6(v, ax, dx):
    c6 = (45 / 60, -9 / 60, 1 / 60)
    return sum(c * (np.roll(v, -k, ax) - np.roll(v, k, ax)) for k, c in enumerate(c6, start=1)) / dx


def check_operator():
    out = {}
    cx = ToyCtx(N=8, kcoef=0.05)
    rng = np.random.default_rng(0)
    un = np.asarray(cx.S.u) * (1 + 0.05 * rng.standard_normal(cx.S.u.shape))
    un[1:4] *= 0.0
    un = jnp.asarray(un)
    ac = AC.AcFactor(cx.ops, un, GAM)
    v = rng.standard_normal(un.shape)
    rho, p, h = [np.asarray(q) for q in AC.background(un, GAM)]
    dx = 1.0 / 8
    ref = np.stack([-(np_D6(v[1], 0, dx) + np_D6(v[2], 1, dx) + np_D6(v[3], 2, dx)),
                    -(GAM - 1) * np_D6(v[4], 0, dx), -(GAM - 1) * np_D6(v[4], 1, dx), -(GAM - 1) * np_D6(v[4], 2, dx),
                    -(np_D6(h * v[1], 0, dx) + np_D6(h * v[2], 1, dx) + np_D6(h * v[3], 2, dx))])
    got = np.asarray(ac.L(jnp.asarray(v)))
    out["Lac_jax_vs_numpy_rel"] = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
    n = v.size
    shape = v.shape
    for heat in (True, False):
        ac = AC.AcFactor(cx.ops, un, GAM)            # fresh per case
        if not heat:
            ac.kf = tuple(jnp.zeros_like(k) for k in ac.kf)
            ac.dK_over_D = jnp.zeros_like(ac.dK_over_D)
            ac._dS = {}
        out["heat_number_max_" + ("heat" if heat else "noheat")] = None
        g = 5.0 * dx / float(np.sqrt(GAM * p / rho).max())
        # dense operator (I - g (L_ac + K_E)) by unit vectors
        cols = []
        for j in range(n):
            e = np.zeros(n); e[j] = 1.0
            ej = jnp.asarray(e.reshape(shape))
            Le = ac.L(ej)
            cols.append(np.asarray(ej - g * Le).ravel())
        A = np.stack(cols, axis=1)
        if heat:
            # add the energy-row heat block -g K_E (symmetric form) column by column on the E rows
            N3 = n // 5
            sD = np.asarray(ac.sD).ravel()
            for j in range(N3):
                e = np.zeros(N3); e[j] = 1.0
                ke = np.asarray(cx.ops.sc.Lk_pure(ac.kf, jnp.asarray((e / sD).reshape(shape[1:])))).ravel() / sD
                A[4 * N3:, 4 * N3 + j] -= g * ke
        r = rng.standard_normal(n)
        xd = np.linalg.solve(A, r)
        xe, its, rel = ac.solve(jnp.asarray(r.reshape(shape)), g, 1e-14, maxit=5000)
        key = "heat" if heat else "noheat"
        out["elim_vs_dense_rel_" + key] = float(np.linalg.norm(np.asarray(xe).ravel() - xd) / np.linalg.norm(xd))
        out["cg_its_" + key] = its
        # scalar operator SPD
        N3 = n // 5
        Sm = np.stack([np.asarray(ac.S_f(ac.h, ac.kf, ac.sD, g, jnp.asarray(np.eye(N3)[j].reshape(shape[1:])))).ravel()
                       for j in range(N3)], axis=1)
        out["S_sym_err_" + key] = float(np.linalg.norm(Sm - Sm.T) / np.linalg.norm(Sm))
        out["S_min_eig_sym_part_" + key] = float(np.linalg.eigvalsh(0.5 * (Sm + Sm.T)).min())
        out["heat_number_max_" + key] = float(np.max(g * np.asarray(ac.kf[0]) / np.asarray(ac.D) / dx ** 2)) if heat else 0.0
    old, res = W9.install(W8)
    out["weights_install_order_residual"] = res
    out["weights_installed"] = bool(W8.WD == W9.WD)
    W9.restore(W8, old)
    out["weights_restored"] = bool(W8.WD != W9.WD)
    return out


# ------------------------------------------------------------------------------------------- (d) marches
def amp_of(u, ubg):
    d = np.asarray(u - ubg).mean(axis=(2, 3))
    return float(np.linalg.norm(np.fft.fft(d, axis=1)[:, 1]))


def march(variant, y, Mach=0.0, direction=1, nsteps=5, N=16):
    cx = ToyCtx(N=N, Mach=Mach, direction=direction)
    th = 2 * np.pi / N
    s6 = (np.sin(3 * th) - 9 * np.sin(2 * th) + 45 * np.sin(th)) / 30.0
    dt = y / s6 / N
    u0 = cx.S.u
    um1 = ToyState(N, Mach, 1e-4, 1e-6, direction, t=-dt).u     # exact linear solution at t = -dt
    hist = cx.start_hist(um1, u0)
    cfg = dict(P.NEW)
    rows, amps = [], [amp_of(u0, cx.S.ubg)]
    status = "ok"
    t0 = time.time()
    for k in range(nsteps):
        if variant == "V0":
            st = S8.Step8(cx, hist, dt, cfg)
            u1, f1, _, info = st.run()
        else:
            cfg9 = dict(cfg, resid="full" if variant == "V1" else "Glin", mfloor=(variant == "V3"))
            st = ST.make_step_class()(cx, hist, dt, cfg9)
            u1, f1, _, info = st.run()
        rows.append({"passes": info["m_outer"], "inner": [o["fgmres_its"] for o in info["outer"]],
                     "capped": info["capped"], "stop": info["stop_fired"], "status": info["status"],
                     "pred_its": info["pred"].get("fgmres_its"), "n_f": info["n_f"]})
        if info["status"] == "nonfinite" or not bool(S6._isfin(u1)):
            status = "nonfinite at step %d" % (k + 1)
            break
        amps.append(amp_of(u1, cx.S.ubg))
        hist = {"un1": hist["un"], "un": u1, "fn1": hist["fn"], "fn": f1, "Jfn": cx.jf(u1, f1)}
    rat = np.array(amps[1:]) / np.array(amps[:-1])
    inner = [i for r in rows for i in r["inner"]]
    try:
        import bc_common as BC  # noqa
    except Exception:
        BC = None
    return {"variant": variant, "y": y, "Mach": Mach, "direction": direction, "CFL_ac": y / s6, "status": status,
            "steps": len(rows), "amp_ratios": rat.tolist(),
            "inner_its_per_pass_mean": float(np.mean(inner)) if inner else None,
            "passes_mean": float(np.mean([r["passes"] for r in rows])), "capped_steps": int(sum(r["capped"] for r in rows)),
            "stops": sorted(set(r["stop"] for r in rows)), "wall_s": time.time() - t0, "rows": rows}


if __name__ == "__main__":
    res = {"doc": __doc__, "jax": jax.__version__, "devices": str(jax.devices())}
    t0 = time.time()
    res["operator_checks"] = check_operator()
    print("operator checks:", res["operator_checks"], round(time.time() - t0), flush=True)
    json.dump(res, open(os.path.join(OUT, "e9_toy.json"), "w"), indent=1, default=str)
    res["marches"] = []
    for (y, Ma, d) in ((1.0, 0.0, 1), (2.0, 0.0, 1), (3.5, 0.0, 1), (7.0, 0.0, 1), (1.0, 0.3, -1), (2.0, 0.3, -1)):
        for v in ("V0", "V1", "V2", "V3"):
            try:
                r = march(v, y, Ma, d)
            except Exception as ex:
                r = {"variant": v, "y": y, "Mach": Ma, "status": "error: %r" % ex}
            res["marches"].append(r)
            print(v, y, Ma, r.get("status"), r.get("amp_ratios"), r.get("inner_its_per_pass_mean"), r.get("passes_mean"),
                  r.get("capped_steps"), round(r.get("wall_s", 0)), flush=True)
            json.dump(res, open(os.path.join(OUT, "e9_toy.json"), "w"), indent=1, default=str)
    print("done", time.time() - t0)
