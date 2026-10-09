"""E13 PART_D, tasks D1/D2: the 16^3 CPU-JAX toy of base3d/e9_toy.py with the frozen-at-u_n residual ('Gwn') as a
first-class pilot arm, built with the PORTABLE v2 frozen primal (e9_frozen_primal_v2: uses only s_, _dr, eps, _cr).

Toy f (unchanged from e9_toy): production heat term H(T) (kappa = kcoef T^3) + global Lax-Friedrichs flux splitting
(alpha = 1.3 (1 + Mach)), componentwise WENO5-Z (eps 1e-30), conservative difference, periodic 16^3, gamma 1.4.
Change vs e9_toy (E13-D): the WENO5-Z face reconstruction is a stencil OBJECT (WZ: s_, _dr, eps, _cr,
reconstruct_xi) so the v2 wrapper patches it exactly as it patches the JAX-Fluids WENO5Z on the GPU.  The production f
uses an unpatched instance; the frozen primal a separate patched instance (GPU precedent: separate residual).
Arms (one comparison per norm setting; tolerances/caps = production e8_paths.NEW throughout):
  V0  production Step8 (option-B weights, heat-only M, full residual)
  V1  Step9 full residual       V2  Step9 'Glin' (linearised about u^P)       V4  Step9 'Gwn' (frozen at u_n)
  each with suffix 'f' = floored momentum norm (rho_bar c_bar).  Step9 = d_step (relaxed weights, sound in L).
Cells: rest wave (16 cells/wavelength) y = 1, 2, 3.5, 7; counter-flow Mach 0.3 y = 1, 2, 3.5 (exact linear history);
       driver cells M = 20, 60 (rest wave, history u_{n-1} = u0, u_n = RK3(u0, dt); as e9_pilot.run_toy).
Per step: amplitude ratio (x-mode 1), linear prediction (companion on the toy's Fourier symbols), |R(iy)|, passes,
inner its, caps, stop clause, G/G0 per pass, checkerboard energy, f / frozen-JVP / fwn counts, one-step error vs RK3
(substeps h <= h_RK3 from the same u_n) relative to the step change.  Step 1 (identical start for all arms) also gets
a TIGHT full-G solve (stop only at |G| <= 1e-8 |G0|, tau_in 1e-9, caps 15/200) = the true-G answer when reached; every
Step9 arm's step-1 distance from it is reported in units of the one-step error.
Usage: python d_toy.py [--cells a,b] [--arms V0,V4f] [--nsteps 10]   -> results/D/d_toy.json (resumable)"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
E13 = os.path.dirname(os.path.dirname(HERE))
EXP = os.path.dirname(E13)
sys.path.insert(0, os.path.join(EXP, "E8b_order_diagnosis", "code"))
import e8b_toy as TOY  # noqa: E402  (imports E8 code read-only; CPU jax; x64 via kb_common)
sys.path.insert(0, HERE)
sys.path.append(os.path.join(E13, "code", "base3d"))
import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
jax.config.update("jax_enable_x64", True)
import e9_ac as AC  # noqa: E402
import e9_weights as W9  # noqa: E402
import e9_frozen_primal_v2 as FP2  # noqa: E402
import d_step as ST  # noqa: E402

C, S6, S8, WK, P = TOY.C, TOY.S6, TOY.S8, TOY.WK, TOY.P
import e8_weights as W8  # noqa: E402
OUT = os.path.join(E13, "results", "D")
os.makedirs(OUT, exist_ok=True)
# E13-D: stop rule.  Default = the USER RULING (code/tools/stop_rule.RulingRule, mirrored as d_step.PilotRulingRule,
# unit-tested on identical histories at import).  E13D_RULE=old -> production e8_step.S0Rule (label "old stop rule").
RULE = os.environ.get("E13D_RULE", "ruling")
assert RULE in ("ruling", "old"), RULE
if RULE == "ruling":
    assert ST.ruling_unit_test(500)
    ST.install_ruling(S8)
assert (S8.S0Rule.__name__ == "PilotRulingRule") == (RULE == "ruling"), S8.S0Rule
GAM, RG = 1.4, 1.0
WALL = 420.0          # per-march wall limit (s), checked between steps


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
        c0, p0, rho0 = 1.0, 1.0 / GAM, 1.0
        ph = np.cos(2 * np.pi * (X - (Mach * c0 + direction * c0) * t))
        rho = rho0 + amp * ph
        vx = Mach * c0 + direction * amp * c0 / rho0 * ph
        p = p0 + amp * c0 ** 2 * ph
        self.u = jnp.asarray(np.stack([rho, rho * vx, 0 * rho, 0 * rho, p / (GAM - 1) + 0.5 * rho * vx ** 2]))
        self.ubg = jnp.asarray(np.stack([rho0 + 0 * X, rho0 * Mach * c0 + 0 * X, 0 * X, 0 * X,
                                         p0 / (GAM - 1) + 0.5 * rho0 * (Mach * c0) ** 2 + 0 * X]))
        self.h_rk3 = 0.3 / N / (1.0 + Mach)
        self.meta, self.t, self.dx = {}, 0.0, [1.0 / N] * 3


class WZ:
    """WENO5-Z face value with the JAX-Fluids WENO5Z attribute structure (s_, _dr, eps, _cr, reconstruct_xi); the
    'buffer' is the list of the five stencil arrays.  Formula identical to e9_toy.weno_face (frozen=False)."""
    _dr = (0.1, 0.6, 0.3)
    eps = 1e-30
    _cr = ((1.0 / 3.0, -7.0 / 6.0, 11.0 / 6.0), (-1.0 / 6.0, 5.0 / 6.0, 1.0 / 3.0), (1.0 / 3.0, 5.0 / 6.0, -1.0 / 6.0))

    def __init__(self):
        self.s_ = [[(0, 1, 2, 3, 4)] * 3, [(0, 1, 2, 3, 4)] * 3]

    def reconstruct_xi(self, buffer, axis, j, dx=None, **kw):
        return weno_face(*[buffer[s] for s in self.s_[j][axis]], frozen=False)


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


def make_conv(N, alpha, recon):
    """recon(list_of_5, j) -> face value; j = 0 for the F+ (left-biased) face, 1 for F- (right-biased)."""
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
            fp = recon([sh(Fp, -2), sh(Fp, -1), Fp, sh(Fp, 1), sh(Fp, 2)], 0, a)
            fm = recon([sh(Fm, 3), sh(Fm, 2), sh(Fm, 1), Fm, sh(Fm, -1)], 1, a)
            Fh = fp + fm
            out = out - (Fh - jnp.roll(Fh, 1, ax)) / dx
        return out
    return conv


class ToyOps:
    def __init__(self, S, alpha):
        self.S = S
        self.sc = C.ScalarAny(S)
        sc = self.sc
        N = S.grid
        rs0, rs1 = WZ(), WZ()                    # production instance / separate instance for the frozen primal
        conv = make_conv(N, alpha, lambda b, j, a: rs0.reconstruct_xi(b, a, j))
        convz = make_conv(N, alpha, lambda b, j, a: weno_face(*b, frozen=True))
        holder = FP2.patch_stencil(rs1)
        conv1 = make_conv(N, alpha, lambda b, j, a: rs1.reconstruct_xi(b, a, j))

        def fG(u):
            return jnp.zeros_like(u).at[4].set(sc.H_pure(sc.temperature_pure(u)))
        f = lambda u: fG(u) + conv(u)
        fz = lambda u: fG(u) + convz(u)
        f1 = lambda u: fG(u) + conv1(u)
        self.RC = type("R", (), {"f": staticmethod(f)})
        self.RG = type("R", (), {"f": staticmethod(fG)})
        self._f = jax.jit(f)
        self._fG = jax.jit(fG)
        self._jC = jax.jit(lambda u, v: jax.jvp(f, (u,), (v,))[1])
        self._jG = jax.jit(lambda u, v: jax.jvp(fG, (u,), (v,))[1])
        self.jvp_frozen = jax.jit(lambda u, v: jax.jvp(fz, (u,), (v,))[1])
        self.fp = FP2.make_from_residual_fn(f1, holder)
        self.n = {"f": 0, "full_jvp": 0, "heat_jvp": 0, "energy_row_ops": 0, "temp_jvp": 0, "vector_ops": 0}
        self.un = self.uP = None
        self.force_exact_5field = False
        self.jvp_rule = "toy"
        self.scalar_error = None

    def L(self, v):
        return self._jG(self.un, v)


class ToyCtx(TOY.FakeCtx):
    def __init__(self, N=16, Mach=0.0, amp=1e-4, kcoef=1e-6, direction=1):
        self.state, self.grid, self.variant = "E13DTOY", N, None
        self.S = ToyState(N, Mach, amp, kcoef, direction)
        self.ops = ToyOps(self.S, alpha=1.3 * (1.0 + Mach))
        C.install_temperature_jvp(self.ops.sc)
        self.gas = (GAM, RG)
        self.rk3 = C.make_rk3(self.ops)
        self.t_f, self.unit, self.patch, self.ctx = 1.0, {"t_fG_ms": 0.5}, None, {}
        self.jvp_frozen = self.ops.jvp_frozen
        self.frozen_primal = self.ops.fp


# ------------------------------------------------------------------------------------------- checks
def rel(a, b):
    return float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b))


def self_checks(cx, un):
    fp = cx.frozen_primal
    y, W = fp["capture"](un)
    f0 = cx.ops._f(un)
    v = jnp.asarray(np.random.default_rng(3).standard_normal(un.shape)) * 1e-4
    out = {"capture_vs_production_f": rel(y, f0), "fwn_at_capture_point_vs_f": rel(fp["fwn"](un, W), f0),
           "frozen_primal_jvp_vs_stopgradient_jvp": rel(fp["jvp"](un, v, W), cx.ops.jvp_frozen(un, v)),
           "n_weight_arrays": len(W)}
    a = v; b = jnp.roll(v, 3, 1)
    f00 = fp["fwn"](un, W)
    out["fwn_additivity_at_1e-4"] = rel(fp["fwn"](un + a + b, W) - f00, (fp["fwn"](un + a, W) - f00) + (fp["fwn"](un + b, W) - f00))
    return out


# ------------------------------------------------------------------------------------------- linear prediction
def pv(cs, z):
    acc = np.zeros_like(np.asarray(z, dtype=complex)) + cs[-1]
    for c in cs[-2::-1]:
        acc = acc * z + c
    return acc


def pm(cs, X):
    acc = cs[-1] * np.eye(X.shape[0], dtype=complex)
    for c in cs[-2::-1]:
        acc = acc @ X + c * np.eye(X.shape[0])
    return acc


COMP = (0, 1, 4)          # rho, m_x, E: the x-wave block (m_y, m_z decouple)


def toy_symbols(cx, ubg, with_ac, amp=1e-4, kbin=1):
    N = cx.grid
    x = (np.arange(N) + 0.5) / N
    cosk = np.cos(2 * np.pi * kbin * x)
    den = np.fft.fft(cosk)[kbin]
    f0 = cx.ops._f(ubg)
    ac = AC.AcFactor(cx.ops, ubg, GAM) if with_ac else None
    J = np.zeros((3, 3), complex)
    Lh = np.zeros((3, 3), complex)
    for jj, j in enumerate(COMP):
        e = np.zeros(ubg.shape); e[j] = cosk[:, None, None]
        e = jnp.asarray(e)
        df = np.asarray((cx.ops._f(ubg + amp * e) - f0) / amp)[:, :, 0, 0]
        J[:, jj] = np.fft.fft(df[list(COMP)], axis=1)[:, kbin] / den
        Le = cx.ops._jG(ubg, e)
        if ac is not None:
            Le = Le + ac.L(e)
        Lh[:, jj] = np.fft.fft(np.asarray(Le)[list(COMP), :, 0, 0], axis=1)[:, kbin] / den
    return J, Lh


def companion(J, Lh, dt, nums):
    n1, nn, nm, nd = nums
    X, ZN, ZJ = dt * Lh, dt * (J - Lh), dt * J
    lhs = pm(W8.ECO, X) - pm(n1, X) @ ZN - pm(nd, X) @ ZN @ ZJ
    A1 = np.linalg.solve(lhs, pm(W8.PCO, X) + pm(nn, X) @ ZN)
    A2 = np.linalg.solve(lhs, pm(nm, X) @ ZN)
    return np.block([[A1, A2], [np.eye(3), np.zeros((3, 3))]])


def kvec(u, ubg, kbin=1):
    d = np.asarray(u - ubg).mean(axis=(2, 3))
    return np.fft.fft(d[list(COMP)], axis=1)[:, kbin]


def amp_of(u, ubg):
    d = np.asarray(u - ubg).mean(axis=(2, 3))
    return float(np.linalg.norm(np.fft.fft(d, axis=1)[:, 1]))


def checkerboard_energy(q):
    q = np.asarray(q)
    q = q - q.mean()
    out = []
    for a in range(q.ndim):
        sgn = (-1.0) ** np.arange(q.shape[a])
        shape = [1] * q.ndim
        shape[a] = -1
        out.append(abs(np.sum(q * sgn.reshape(shape))) / q.size)
    rms = float(np.sqrt(np.mean(q * q)))
    return float(np.sqrt(np.mean(np.square(out)))) / rms if rms > 0 else 0.0


# ------------------------------------------------------------------------------------------- cells / arms
def s6_of(N, nper=16):
    th = 2 * np.pi / nper
    return (np.sin(3 * th) - 9 * np.sin(2 * th) + 45 * np.sin(th)) / 30.0


CELLS = {"rest_y1": ("wave", 1.0, 0.0, 1), "rest_y2": ("wave", 2.0, 0.0, 1), "rest_y3.5": ("wave", 3.5, 0.0, 1),
         "rest_y7": ("wave", 7.0, 0.0, 1), "cf_y1": ("wave", 1.0, 0.3, -1), "cf_y2": ("wave", 2.0, 0.3, -1),
         "cf_y3.5": ("wave", 3.5, 0.3, -1), "drv_M20": ("driver", 20.0, 0.0, 1), "drv_M60": ("driver", 60.0, 0.0, 1)}
ARMS = ["V0", "V0f", "V1", "V1f", "V2", "V2f", "V4", "V4f"]
RESID = {"V1": "full", "V2": "Glin", "V4": "Gwn"}


def make_cell(name, N=16):
    kind, a, Mach, d = CELLS[name]
    cx = ToyCtx(N=N, Mach=Mach, direction=d)
    s6 = s6_of(N)
    if kind == "wave":
        y = a
        dt = y / s6 / N                                       # c = 1, dx = 1/N
        u0 = cx.S.u
        um1 = ToyState(N, Mach, 1e-4, 1e-6, d, t=-dt).u
        hist = cx.start_hist(um1, u0)
    else:
        dt = a * cx.S.h_rk3
        y = dt * s6 * N
        ns = WK.nsub_of(a)
        hist = cx.start_hist(cx.S.u, cx.march_rk3(cx.S.u, ns, dt / ns))
    return cx, hist, dt, y


class Step8F(S8.Step8):
    """Production step with the floored momentum norm (E13-D; norm only)."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        ST.floor_norm(self)


def make_step(arm, cx, hist, dt, c=None):
    c = dict(P.NEW) if c is None else c
    if arm in ("V0", "V0f"):
        return (Step8F if arm == "V0f" else S8.Step8)(cx, hist, dt, c)
    return ST.make_step_class()(cx, hist, dt, dict(c, resid=RESID[arm[:2]], mfloor=arm.endswith("f")))


class TightS0:
    def __init__(self, g0, rel=1e-8, fac=10.0):
        self.g0, self.rel, self.fac, self.floor, self.stall_pass = float(g0), rel, fac, None, None
        self.hist = [float(g0)]

    def update(self, g):
        self.hist.append(float(g))
        thr = self.rel * self.g0
        if not np.isfinite(g):
            return False, None, thr
        return (True, "tight_rel1e-8", thr) if g <= thr else (False, None, thr)


def tight_full(cx, hist, dt):
    saved, ow = S8.S0Rule, C.OUTER_WALL
    S8.S0Rule, C.OUTER_WALL = TightS0, 120.0
    try:
        c = dict(P.NEW, tau_in=1e-9, inner_cap=200, outer_cap=15)
        st = ST.make_step_class()(cx, hist, dt, dict(c, resid="full", mfloor=True))
        u, _, _, info = st.run(phase_diag=False)
    finally:
        S8.S0Rule, C.OUTER_WALL = saved, ow
    assert S8.S0Rule is saved and S8.S0Rule.__name__ != "TightS0"      # E9 U10 lesson: the restore must be real
    return u, {"stop": info["stop_fired"], "passes": info["m_outer"], "G_final_over_G0": info["G_final_over_G0"],
               "G_over_G0_per_pass": [o["G_over_G0"] for o in info["outer"]],
               "inner": [o["fgmres_its"] for o in info["outer"]], "reached_1e-6": bool(
                   info["G_final_over_G0"] is not None and info["G_final_over_G0"] <= 1e-6)}


def predict(cx, hist, dt, arm, nsteps):
    ubg = cx.S.ubg
    J, Lh = toy_symbols(cx, ubg, with_ac=not arm.startswith("V0"))
    nums = (W8.WNP1, W8.WN, W8.WNM1, W8.WD) if arm.startswith("V0") else (W9.WNP1, W9.WN, W9.WNM1, W9.WD)
    Cm = companion(J, Lh, dt, nums)
    v = np.concatenate([kvec(hist["un"], ubg), kvec(hist["un1"], ubg)])
    amps = [np.linalg.norm(v[:3])]
    for _ in range(nsteps):
        v = Cm @ v
        amps.append(np.linalg.norm(v[:3]))
    return {"pred_ratios": (np.array(amps[1:]) / np.array(amps[:-1])).tolist(),
            "rho_companion": float(np.max(np.abs(np.linalg.eigvals(Cm))))}


def march(name, arm, nsteps, tight_ref=None):
    cx, hist, dt, y = make_cell(name)
    s6 = s6_of(cx.grid)
    M = dt / cx.S.h_rk3
    ns = WK.nsub_of(M)
    hs = dt / ns
    R = abs(pv(W8.PCO, 1j * y) / pv(W8.ECO, 1j * y))
    out = {"stop_rule": RULE, "cell": name, "arm": arm, "y": y, "dt": dt, "M_over_hRK3": M, "CFL_ac": y / s6, "R_iy": float(R)}
    out.update(predict(cx, hist, dt, arm, nsteps))
    ubg = cx.S.ubg
    amps = [amp_of(hist["un"], ubg)]
    rows, status = [], "ok"
    t0 = time.time()
    for k in range(nsteps):
        if time.time() - t0 > WALL:
            status = "wall limit after %d steps" % k
            break
        if amps[-1] > 1e3 * amps[0]:
            status = "amplitude > 1e3x after %d steps" % k
            break
        un = hist["un"]
        uref = cx.march_rk3(un, ns, hs)
        ts = time.time()
        st = make_step(arm, cx, hist, dt)
        u1, f1, _, info = st.run(phase_diag=False)
        e9 = info.get("e9") or {}
        fin = bool(S6._isfin(u1))
        row = {"k": k + 1, "wall_s": time.time() - ts, "status": info["status"], "stop": info["stop_fired"],
               "passes": info["m_outer"], "inner": [o["fgmres_its"] for o in info["outer"]],
               "capped": bool(info["capped"]), "stalled": bool(info.get("stalled")),
               "G_over_G0": [o["G_over_G0"] for o in info["outer"]], "G0": info["G0"],
               "n_f": info["n_f"], "n_A": info["n_A"], "n_jvp_frozen": e9.get("n_jvp_frozen", 0),
               "n_fwn": e9.get("n_fwn", 0), "pred_its": info["pred"].get("fgmres_its"),
               "cg_its_total": info.get("cg_its_total")}
        if fin:
            ds = float(jnp.linalg.norm(uref - un))
            row["one_step_err"] = float(jnp.linalg.norm(u1 - uref)) / ds
            p = (GAM - 1.0) * (u1[4] - 0.5 * (u1[1] ** 2 + u1[2] ** 2 + u1[3] ** 2) / u1[0])
            row["checkerboard_p"] = checkerboard_energy(p)
            row["checkerboard_rho"] = checkerboard_energy(u1[0])
            if k == 0 and tight_ref is not None and tight_ref[0] is not None and bool(S6._isfin(tight_ref[0])):
                row["dist_to_tight_fullG_over_err"] = float(jnp.linalg.norm(u1 - tight_ref[0])) / ds / row["one_step_err"]
                row["tight_fullG_err"] = float(jnp.linalg.norm(tight_ref[0] - uref)) / ds
        rows.append(row)
        if info["status"] == "nonfinite" or not fin:
            status = "nonfinite at step %d" % (k + 1)
            break
        if info["stop_fired"] == ST.FAIL_KIND:
            status = "failed_stop_rule at step %d" % (k + 1)
            break
        amps.append(amp_of(u1, ubg))
        hist = {"un1": hist["un"], "un": u1, "fn1": hist["fn"], "fn": f1, "Jfn": cx.jf(u1, f1)}
    rat = (np.array(amps[1:]) / np.array(amps[:-1])).tolist()
    out.update({"status": status, "steps": len(rows), "amp_ratios": rat, "rows": rows, "wall_s": time.time() - t0})
    return out


def summarize(r):
    rows = r.get("rows", [])
    rat = r.get("amp_ratios", [])
    w = rat[2:] if len(rat) > 3 else rat
    inner = [i for x in rows for i in x["inner"] if i is not None]
    return {"status": r["status"], "ratio_mean_steps3+": float(np.mean(w)) if w else None,
            "pred_mean_steps3+": float(np.mean(r["pred_ratios"][2:len(rat)])) if len(rat) > 3 else None,
            "passes_mean": float(np.mean([x["passes"] for x in rows])) if rows else None,
            "inner_mean": float(np.mean(inner)) if inner else None, "capped": sum(x["capped"] for x in rows),
            "stops": {s: sum(1 for x in rows if x["stop"] == s) for s in sorted(set(x["stop"] for x in rows))},
            "err1": rows[0].get("one_step_err") if rows else None,
            "err_med": float(np.median([x["one_step_err"] for x in rows if "one_step_err" in x])) if rows else None,
            "cb_p_last": rows[-1].get("checkerboard_p") if rows else None,
            "dist_tight_over_err": rows[0].get("dist_to_tight_fullG_over_err") if rows else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=",".join(CELLS))
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--nsteps", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(OUT, "d_toy.json"))
    ap.add_argument("--checks-only", action="store_true")
    a = ap.parse_args()
    res = json.load(open(a.out)) if os.path.exists(a.out) else {"doc": __doc__, "marches": {}, "tight": {}}
    assert res.get("stop_rule", RULE) == RULE, ("output file was written under another stop rule", res.get("stop_rule"))
    res["stop_rule"] = RULE
    if "checks" not in res:
        for nm in ("rest_y2", "cf_y2"):
            cx, hist, dt, y = make_cell(nm)
            res.setdefault("checks", {})[nm] = self_checks(cx, hist["un"])
        print("checks", res["checks"], flush=True)
        json.dump(res, open(a.out, "w"), indent=1, default=str)
    if a.checks_only:
        return
    for cell in a.cells.split(","):
        if cell not in res["tight"]:
            cx, hist, dt, y = make_cell(cell)
            t0 = time.time()
            u, inf = tight_full(cx, hist, dt)
            inf["wall_s"] = time.time() - t0
            res["tight"][cell] = inf
            np.save(os.path.join(OUT, "d_toy_tight_%s.npy" % cell), np.asarray(u))
            print("tight", cell, inf, flush=True)
            json.dump(res, open(a.out, "w"), indent=1, default=str)
        tp = os.path.join(OUT, "d_toy_tight_%s.npy" % cell)
        tref = (jnp.asarray(np.load(tp)),) if os.path.exists(tp) else None
        for arm in a.arms.split(","):
            key = "%s|%s" % (cell, arm)
            if key in res["marches"]:
                continue
            try:
                r = march(cell, arm, a.nsteps, tight_ref=tref if arm[:2] != "V0" else None)
            except Exception as ex:
                import traceback
                r = {"cell": cell, "arm": arm, "status": "error: %r" % ex, "trace": traceback.format_exc()}
            if "rows" in r:
                r["summary"] = summarize(r)
            res["marches"][key] = r
            print(key, r.get("summary", r.get("status")), round(r.get("wall_s", 0)), flush=True)
            json.dump(res, open(a.out, "w"), indent=1, default=str)
    print("done", flush=True)


if __name__ == "__main__":
    main()
