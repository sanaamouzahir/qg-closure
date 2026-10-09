"""E13 PART_D task D3(a): the JAX-Fluids-faithful 1D-equivalent toy of base3d/e9_toy_g.py (64 x 2 x 2, x-only states;
JAX port of the 1D flux: WENO5-Z on characteristic primitive variables + HLLC/Einfeldt, eps 1e-40, gamma 5/3) with
the same arms and cells as the 16^3 toy (d_toy.py), Gwn built by the PORTABLE v2 frozen primal.
Change vs e9_toy_g (E13-D): StencilObj gains _cr (needed by v2), v2 replaces v1; ScalarAny with kappa = 0 is attached
(as base3d/smoke_toy.py) so the production Step8 arm (heat-only M, exact-L predictor) can run.
Cells: rest wave (16 cells/wavelength on 64 cells, amplitude 1e-4) y = 1, 2, 3.5, 7; counter-flow Mach 0.3 y = 1, 2,
3.5 (exact linear history); driver cells at acoustic CFL 6 and 18 (= the 16^3 toy's M = 20, 60: y = 2.356, 7.07),
history u_{n-1} = u0, u_n = RK3(u0, dt).  Arms V0/V1/V2/V4 +- floored norm, production tolerances (e8_paths.NEW).
Usage: python d_toy_g.py [--cells ..] [--arms ..] [--nsteps 10]  -> results/D/d_toy_g.json (resumable)"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d_toy as DT  # noqa: E402  (E8 imports, CPU jax x64, d_step, v2 wrapper)
import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

C, S6, S8, WK, P, ST, AC, W8, W9, FP2 = DT.C, DT.S6, DT.S8, DT.WK, DT.P, DT.ST, DT.AC, DT.W8, DT.W9, DT.FP2
OUT = DT.OUT
GAM1D, R1D = 1.6666666666666667, 0.6
RHO0, P0, C0 = 1.0, 0.6, 1.0
N1, NPER, AMP = 64, 16, 1e-4


class StencilObj:
    _dr = (0.1, 0.6, 0.3)
    eps = 1e-40
    _cr = ((1.0 / 3.0, -7.0 / 6.0, 11.0 / 6.0), (-1.0 / 6.0, 5.0 / 6.0, 1.0 / 3.0), (1.0 / 3.0, 5.0 / 6.0, -1.0 / 6.0))

    def __init__(self):
        self.s_ = [[(0, 1, 2, 3, 4)] * 3, [(0, 1, 2, 3, 4)] * 3]

    def polynomials(self, v0, v1, v2, v3, v4):
        return (2 * v0 - 7 * v1 + 11 * v2) / 6.0, (-v1 + 5 * v2 + 2 * v3) / 6.0, (2 * v2 + 5 * v3 - v4) / 6.0

    def weno5z(self, v0, v1, v2, v3, v4):
        b0 = 13.0 / 12.0 * (v0 - 2 * v1 + v2) ** 2 + 0.25 * (v0 - 4 * v1 + 3 * v2) ** 2
        b1 = 13.0 / 12.0 * (v1 - 2 * v2 + v3) ** 2 + 0.25 * (v1 - v3) ** 2
        b2 = 13.0 / 12.0 * (v2 - 2 * v3 + v4) ** 2 + 0.25 * (3 * v2 - 4 * v3 + v4) ** 2
        t5 = jnp.abs(b0 - b2)
        a0 = 0.1 * (1 + t5 / (b0 + self.eps)); a1 = 0.6 * (1 + t5 / (b1 + self.eps)); a2 = 0.3 * (1 + t5 / (b2 + self.eps))
        s = a0 + a1 + a2
        om = (a0 / s, a1 / s, a2 / s)
        p0, p1, p2 = self.polynomials(v0, v1, v2, v3, v4)
        return om[0] * p0 + om[1] * p1 + om[2] * p2, om

    def reconstruct_xi(self, buffer, axis, j, dx=None, **kw):
        return self.weno5z(*[buffer[s] for s in self.s_[j][axis]])[0]


def make_flux1d(N, rs, frozen_sg=False):
    """x-direction flux of the 1D scheme on x-only 3D states (verbatim e9_toy_g.make_flux1d); frozen_sg=True puts the
    WENO weights under stop_gradient (the lever-3a analogue, for the 'Glin' arm's frozen JVP)."""
    g = GAM1D
    dx = 1.0 / N

    def recon(lst, j):
        if not frozen_sg:
            return rs.reconstruct_xi(lst, 0, j)
        v0, v1, v2, v3, v4 = lst
        _, om = rs.weno5z(v0, v1, v2, v3, v4)
        om = tuple(jax.lax.stop_gradient(o) for o in om)
        p0, p1, p2 = rs.polynomials(v0, v1, v2, v3, v4)
        return om[0] * p0 + om[1] * p1 + om[2] * p2

    def prim(U):
        rho = U[0]; u = U[1] / rho
        return rho, u, (g - 1.0) * (U[4] - 0.5 * rho * u * u)

    def cons(r, u, p):
        return r, r * u, p / (g - 1.0) + 0.5 * r * u * u

    def f(U):
        r, u, p = prim(U)
        W = jnp.stack([r, u, p])
        Wf = 0.5 * (W + jnp.roll(W, -1, 1))
        c = jnp.sqrt(g * Wf[2] / Wf[0])
        rf = Wf[0]
        z, o = jnp.zeros_like(c), jnp.ones_like(c)
        Rm = jnp.stack([jnp.stack([o, o, o]), jnp.stack([-c / rf, z, c / rf]), jnp.stack([c * c, z, c * c])])
        Lm = jnp.stack([jnp.stack([z, -rf / (2 * c), 1 / (2 * c * c)]), jnp.stack([o, z, -1 / (c * c)]),
                        jnp.stack([z, rf / (2 * c), 1 / (2 * c * c)])])
        ch = {k: jnp.einsum("ab...,b...->a...", Lm, jnp.roll(W, -k, 1)) for k in range(-2, 4)}
        cl = recon([ch[-2], ch[-1], ch[0], ch[1], ch[2]], 0)
        cr = recon([ch[3], ch[2], ch[1], ch[0], ch[-1]], 1)
        WL = jnp.einsum("ab...,b...->a...", Rm, cl)
        WR = jnp.einsum("ab...,b...->a...", Rm, cr)
        rL, uL, pL = WL; rR, uR, pR = WR
        cL = jnp.sqrt(g * pL / rL); cR = jnp.sqrt(g * pR / rR)
        sL, sR = jnp.sqrt(rL), jnp.sqrt(rR)
        ub = (sL * uL + sR * uR) / (sL + sR)
        eta2 = 0.5 * sL * sR / (sL + sR) ** 2
        db = jnp.sqrt((sL * cL * cL + sR * cR * cR) / (sL + sR) + eta2 * (uR - uL) ** 2)
        SL = jnp.minimum(uL - cL, ub - db); SR = jnp.maximum(uR + cR, ub + db)

        def phys(r_, u_, p_):
            E = p_ / (g - 1.0) + 0.5 * r_ * u_ * u_
            return jnp.stack([r_ * u_, r_ * u_ * u_ + p_, u_ * (E + p_)]), E
        FL, EL = phys(rL, uL, pL); FR, ER = phys(rR, uR, pR)
        Ss = (pR - pL + rL * uL * (SL - uL) - rR * uR * (SR - uR)) / (rL * (SL - uL) - rR * (SR - uR))

        def ustar(r_, u_, p_, E_, S_):
            fct = r_ * (S_ - u_) / (S_ - Ss)
            return jnp.stack([fct, fct * Ss, fct * (E_ / r_ + (Ss - u_) * (Ss + p_ / (r_ * (S_ - u_))))])
        UL = jnp.stack(cons(rL, uL, pL)); UR = jnp.stack(cons(rR, uR, pR))
        FsL = FL + SL * (ustar(rL, uL, pL, EL, SL) - UL)
        FsR = FR + SR * (ustar(rR, uR, pR, ER, SR) - UR)
        F = jnp.where(SL >= 0, FL, jnp.where(Ss >= 0, FsL, jnp.where(SR > 0, FsR, FR)))
        div = -(F - jnp.roll(F, 1, 1)) / dx
        zz = jnp.zeros_like(div[0])
        return jnp.stack([div[0], div[1], zz, zz, div[2]])
    return f


def to3d(U3, ny=2):
    U3 = np.asarray(U3)
    z = np.zeros_like(U3[0])
    U = np.stack([U3[0], U3[1], z, z, U3[2]])
    return jnp.asarray(np.repeat(np.repeat(U[:, :, None, None], ny, 2), ny, 3))


def to1d(U):
    U = np.asarray(U)[:, :, 0, 0]
    return np.stack([U[0], U[1], U[4]])


def wave_state(N, t, Uflow, direction, amp=AMP, n_per=NPER):
    x = (np.arange(N) + 0.5) / N
    k = 2 * np.pi * (N // n_per)
    ph = np.cos(k * (x - (Uflow + direction * C0) * t))
    r, u, p = RHO0 + amp * ph, Uflow + direction * amp * C0 / RHO0 * ph, P0 + amp * C0 * C0 * ph
    return np.stack([r, r * u, p / (GAM1D - 1.0) + 0.5 * r * u * u])


class State1D:
    def __init__(self, U3, Uflow):
        N = U3.shape[1]
        self.grid = N
        self.case = {"material_properties": {"equation_of_state": {"model": "IdealGas", "specific_heat_ratio": GAM1D,
                                                                   "specific_gas_constant": R1D},
                                             "transport": {"thermal_conductivity": {"model": "CUSTOM",
                                                                                    "value": "lambda T: 0.0*T**3"}}},
                     "boundary_conditions": {"x": {"type": "PERIODIC"}},
                     "domain": {a: {"range": [0.0, 1.0], "cells": N} for a in "xyz"}}   # cubic for ScalarAny
        self.u = to3d(U3)
        ub = np.stack([RHO0 * np.ones(N), RHO0 * Uflow * np.ones(N), P0 / (GAM1D - 1) + 0.5 * RHO0 * Uflow ** 2 * np.ones(N)])
        self.ubg = to3d(ub)
        self.h_rk3 = 0.1 / N
        self.meta, self.t = {}, 0.0
        self.dx = [1.0 / N] * 3


class Ops1D:
    def __init__(self, S):
        self.S = S
        N = S.grid
        rs0, rs1 = StencilObj(), StencilObj()
        holder = FP2.patch_stencil(rs1)
        conv = make_flux1d(N, rs0)
        convz = make_flux1d(N, rs0, frozen_sg=True)
        conv1 = make_flux1d(N, rs1)
        self.RC = type("R", (), {"f": staticmethod(conv)})
        self.RG = type("R", (), {"f": staticmethod(lambda u: jnp.zeros_like(u))})
        self._f = jax.jit(conv)
        self._fG = jax.jit(lambda u: jnp.zeros_like(u))
        self._jC = jax.jit(lambda u, v: jax.jvp(conv, (u,), (v,))[1])
        self._jG = jax.jit(lambda u, v: jnp.zeros_like(v))
        self.jvp_frozen = jax.jit(lambda u, v: jax.jvp(convz, (u,), (v,))[1])
        self.fp = FP2.make_from_residual_fn(conv1, holder)
        self.n = {"f": 0, "full_jvp": 0, "heat_jvp": 0, "energy_row_ops": 0, "temp_jvp": 0, "vector_ops": 0}
        self.un = self.uP = None
        self.force_exact_5field = False
        self.jvp_rule = "toy1d"
        self.sc = C.ScalarAny(S)                 # kappa = 0 (smoke_toy precedent): lets Step8's heat-only path run
        self.scalar_error = None

    def L(self, v):
        return jnp.zeros_like(v)


class Ctx1D(DT.TOY.FakeCtx):
    def __init__(self, U3, Uflow=0.0):
        self.state, self.variant = "E13D_TOY1D", None
        self.S = State1D(U3, Uflow)
        self.grid = self.S.grid
        self.ops = Ops1D(self.S)
        C.install_temperature_jvp(self.ops.sc)
        self.gas = (GAM1D, R1D)
        self.rk3 = C.make_rk3(self.ops)
        self.t_f, self.unit, self.patch, self.ctx = 1.0, {"t_fG_ms": 0.5}, None, {}
        self.jvp_frozen = self.ops.jvp_frozen
        self.frozen_primal = self.ops.fp


CELLS = {"rest_y1": ("wave", 1.0, 0.0, 1), "rest_y2": ("wave", 2.0, 0.0, 1), "rest_y3.5": ("wave", 3.5, 0.0, 1),
         "rest_y7": ("wave", 7.0, 0.0, 1), "cf_y1": ("wave", 1.0, 0.3, -1), "cf_y2": ("wave", 2.0, 0.3, -1),
         "cf_y3.5": ("wave", 3.5, 0.3, -1), "drv_M20": ("driver", 6.0, 0.0, 1), "drv_M60": ("driver", 18.0, 0.0, 1)}


def make_cell(name):
    kind, a, Uf, d = CELLS[name]
    s6 = DT.s6_of(NPER)
    dx = 1.0 / N1
    if kind == "wave":
        y = a
        dt = y / s6 * dx / C0
        un1, un = wave_state(N1, -dt, Uf, d), wave_state(N1, 0.0, Uf, d)
        cx = Ctx1D(un, Uf)
        hist = cx.start_hist(to3d(un1), to3d(un))
    else:
        dt = a * dx / C0
        y = a * s6
        u0 = wave_state(N1, 0.0, Uf, d)
        cx = Ctx1D(u0, Uf)
        ns = WK.nsub_of(dt / cx.S.h_rk3)
        hist = cx.start_hist(cx.S.u, cx.march_rk3(cx.S.u, ns, dt / ns))
    return cx, hist, dt, y


def toy_symbols(cx, ubg, with_ac, amp=1e-4):
    N = cx.grid
    kbin = N // NPER
    x = (np.arange(N) + 0.5) / N
    cosk = np.cos(2 * np.pi * kbin * x)
    den = np.fft.fft(cosk)[kbin]
    f0 = cx.ops._f(ubg)
    ac = AC.AcFactor(cx.ops, ubg, GAM1D) if with_ac else None
    J = np.zeros((3, 3), complex)
    Lh = np.zeros((3, 3), complex)
    for jj, j in enumerate(DT.COMP):
        e = np.zeros(ubg.shape); e[j] = cosk[:, None, None]
        e = jnp.asarray(e)
        df = np.asarray((cx.ops._f(ubg + amp * e) - f0) / amp)[:, :, 0, 0]
        J[:, jj] = np.fft.fft(df[list(DT.COMP)], axis=1)[:, kbin] / den
        if ac is not None:
            Lh[:, jj] = np.fft.fft(np.asarray(ac.L(e))[list(DT.COMP), :, 0, 0], axis=1)[:, kbin] / den
    return J, Lh


def kvec(u, ubg):
    d = np.asarray(u - ubg)[:, :, 0, 0]
    return np.fft.fft(d[list(DT.COMP)], axis=1)[:, N1 // NPER]


def amp_of(u, ubg):
    d = np.asarray(u - ubg)[:, :, 0, 0]
    return float(np.linalg.norm(np.fft.fft(d, axis=1)[:, N1 // NPER]))


def install():
    """Re-point d_toy's march machinery at this toy (same march / summary code for both toys)."""
    DT.make_cell = make_cell
    DT.toy_symbols = toy_symbols
    DT.kvec = kvec
    DT.amp_of = amp_of
    DT.CELLS = CELLS
    DT.s6_of = lambda N, nper=NPER: (np.sin(3 * 2 * np.pi / nper) - 9 * np.sin(2 * 2 * np.pi / nper)
                                     + 45 * np.sin(2 * np.pi / nper)) / 30.0
    DT.GAM = GAM1D


def self_checks():
    cx, hist, dt, y = make_cell("rest_y2")
    out = DT.self_checks(cx, hist["un"])
    # the toy flux equals the 1D numpy flux (code/base euler1d) on the same state
    sys.path.insert(0, os.path.join(DT.E13, "code", "base"))
    import euler1d as EU
    U3 = wave_state(N1, 0.0, 0.0, 1)
    out["toy_flux_vs_euler1d_rel"] = float(np.linalg.norm(to1d(cx.ops._f(to3d(U3))) - EU.f_euler(U3, 1.0 / N1))
                                           / np.linalg.norm(EU.f_euler(U3, 1.0 / N1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=",".join(CELLS))
    ap.add_argument("--arms", default=",".join(DT.ARMS))
    ap.add_argument("--nsteps", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(OUT, "d_toy_g.json"))
    a = ap.parse_args()
    install()
    res = json.load(open(a.out)) if os.path.exists(a.out) else {"doc": __doc__, "marches": {}, "tight": {}}
    assert res.get("stop_rule", DT.RULE) == DT.RULE, ("output file written under another stop rule", res.get("stop_rule"))
    res["stop_rule"] = DT.RULE
    if "checks" not in res:
        res["checks"] = self_checks()
        print("checks", res["checks"], flush=True)
        json.dump(res, open(a.out, "w"), indent=1, default=str)
    for cell in a.cells.split(","):
        tp = os.path.join(OUT, "d_toy_g_tight_%s.npy" % cell)
        if cell not in res["tight"]:
            cx, hist, dt, y = make_cell(cell)
            t0 = time.time()
            u, inf = DT.tight_full(cx, hist, dt)
            inf["wall_s"] = time.time() - t0
            res["tight"][cell] = inf
            np.save(tp, np.asarray(u))
            print("tight", cell, inf, flush=True)
            json.dump(res, open(a.out, "w"), indent=1, default=str)
        tref = (jnp.asarray(np.load(tp)),) if os.path.exists(tp) else None
        for arm in a.arms.split(","):
            key = "%s|%s" % (cell, arm)
            if key in res["marches"]:
                continue
            try:
                r = DT.march(cell, arm, a.nsteps, tight_ref=tref if arm[:2] != "V0" else None)
            except Exception as ex:
                import traceback
                r = {"cell": cell, "arm": arm, "status": "error: %r" % ex, "trace": traceback.format_exc()}
            if "rows" in r:
                r["summary"] = DT.summarize(r)
            res["marches"][key] = r
            print(key, r.get("summary", r.get("status")), round(r.get("wall_s", 0)), flush=True)
            json.dump(res, open(a.out, "w"), indent=1, default=str)
    print("done", flush=True)


if __name__ == "__main__":
    main()
