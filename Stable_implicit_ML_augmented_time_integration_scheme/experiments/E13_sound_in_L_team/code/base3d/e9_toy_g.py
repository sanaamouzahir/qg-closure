"""E9 Part G laptop toy (CPU jax, venv C:/Users/mouza/u1venv): checks of the frozen-at-u_n PRIMAL wrapper.
(A) unit test on a REAL JAX-Fluids WENO5Z instance (standalone stencil, nh = 5, 3D buffer): capture-mode output ==
    original method; use-mode with the captured weights == original at the capture point; use-mode is linear in the
    buffer; no recompilation when the weights change.
(B) 1D-equivalence: a JAX port of the part-C 1D flux (WENO5-Z on characteristic primitive variables, HLLC + Einfeldt;
    its WENO is a stencil object so e9_frozen_primal.patch_stencil applies unchanged) acting along x on x-only 3D states
    (64 x 2 x 2; y, z fluxes of such states vanish identically and every Krylov iterate stays x-only).  One step from
    IDENTICAL states, tight solves: pilot Step9 'Gwn' vs the 1D part-F step 'G frozen at u_n'; Step9 'Glin' vs the 1D
    'G linearised about u^P'; plus 5-step marches at y = 2 and 3.5 (pass/fail pattern vs part F).
Usage: C:/Users/mouza/u1venv/Scripts/python.exe e9_toy_g.py  -> results/partD_pilot/e9_toy_g.json"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e9_toy as T0  # noqa: E402  (imports E8 code read-only and sets up jax)
import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import e9_frozen_primal as FP  # noqa: E402
import e9_step as ST  # noqa: E402

C, S6, S8, WK, P = T0.C, T0.S6, T0.S8, T0.WK, T0.P
E9 = T0.E9
OUT = T0.OUT
sys.path.insert(0, os.path.join(E9, "code", "partG"))
GAM1D = 1.6666666666666667
R1D = 0.6


# ------------------------------------------------------------------------------------------- (A) real JAX-Fluids
def unit_test_jaxfluids():
    from jaxfluids.stencils.reconstruction.shock_capturing.weno.weno5_z import WENO5Z
    rs = WENO5Z(nh=5, inactive_axes=[])
    holder = FP.patch_stencil(rs)
    rng = np.random.default_rng(0)
    N = 8
    x = (np.arange(N + 10) + 0.5) / N
    buf = jnp.asarray(1.0 + 1e-3 * np.cos(2 * np.pi * x)[None, :, None, None] * np.ones((5, N + 10, N + 10, N + 10))
                      + 1e-6 * rng.standard_normal((5, N + 10, N + 10, N + 10)))

    def fres(b):
        return jnp.concatenate([rs.reconstruct_xi(b, ax, j).ravel() for ax in range(3) for j in range(2)])
    d = FP.make_from_residual_fn(fres, holder)
    y_orig = jnp.concatenate([holder.orig(buf, ax, j).ravel() for ax in range(3) for j in range(2)])
    y_cap, W = d["capture"](buf)
    y_use = d["fwn"](buf, W)
    v = jnp.asarray(rng.standard_normal(buf.shape))
    w = jnp.asarray(rng.standard_normal(buf.shape))
    lin = d["fwn"](buf + v + w, W) - d["fwn"](buf + v, W) - d["fwn"](buf + w, W) + d["fwn"](buf, W)
    n0 = d["fwn"]._cache_size()
    W2 = tuple(0.5 * (Wi + Wi[::-1]) for Wi in W)
    _ = d["fwn"](buf, W2)
    n1 = d["fwn"]._cache_size()
    return {"capture_vs_original_maxabs": float(jnp.max(jnp.abs(y_cap - y_orig))),
            "use_at_capture_point_vs_original_maxabs": float(jnp.max(jnp.abs(y_use - y_orig))),
            "use_mode_nonlinearity_rel": float(jnp.linalg.norm(lin) / jnp.linalg.norm(d["fwn"](buf + v, W))),
            "n_weight_arrays": len(W), "jit_cache_entries_before_after_new_W": [n0, n1]}


# ------------------------------------------------------------------------------------------- (B) 1D-equivalent toy
class StencilObj:
    """WENO5-Z with the JAX-Fluids method structure (s_, weno5z, polynomials, reconstruct_xi) acting on a 'buffer'
    that is the list of the five stencil arrays (s_[j][axis] = 0..4)."""
    _dr = (0.1, 0.6, 0.3)
    eps = 1e-40                         # the 1D mirror's value (part C), to reproduce its results exactly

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


def make_flux1d(N, rs):
    """x-direction flux of the part-C 1D scheme on x-only 3D states; returns f(U) of shape (5, N, ny, nz)."""
    g = GAM1D
    dx = 1.0 / N

    def prim(U):
        rho = U[0]; u = U[1] / rho
        return rho, u, (g - 1.0) * (U[4] - 0.5 * rho * u * u)

    def cons(r, u, p):
        return r, r * u, p / (g - 1.0) + 0.5 * r * u * u

    def f(U):
        r, u, p = prim(U)
        W = jnp.stack([r, u, p])                                        # (3, N, ny, nz)
        Wf = 0.5 * (W + jnp.roll(W, -1, 1))
        c = jnp.sqrt(g * Wf[2] / Wf[0])
        rf = Wf[0]
        z, o = jnp.zeros_like(c), jnp.ones_like(c)
        Rm = jnp.stack([jnp.stack([o, o, o]), jnp.stack([-c / rf, z, c / rf]), jnp.stack([c * c, z, c * c])])
        Lm = jnp.stack([jnp.stack([z, -rf / (2 * c), 1 / (2 * c * c)]), jnp.stack([o, z, -1 / (c * c)]),
                        jnp.stack([z, rf / (2 * c), 1 / (2 * c * c)])])
        ch = {k: jnp.einsum("ab...,b...->a...", Lm, jnp.roll(W, -k, 1)) for k in range(-2, 4)}
        cl = rs.reconstruct_xi([ch[-2], ch[-1], ch[0], ch[1], ch[2]], 0, 0)
        cr = rs.reconstruct_xi([ch[3], ch[2], ch[1], ch[0], ch[-1]], 0, 1)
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
        div = -(F - jnp.roll(F, 1, 1)) / dx                              # (3, N, ny, nz): rho, m_x, E
        zz = jnp.zeros_like(div[0])
        return jnp.stack([div[0], div[1], zz, zz, div[2]])
    return f


class State1D:
    def __init__(self, U3):              # U3: (3, N) numpy conserved 1D state
        N = U3.shape[1]
        self.grid = N
        self.case = {"material_properties": {"equation_of_state": {"model": "IdealGas", "specific_heat_ratio": GAM1D,
                                                                   "specific_gas_constant": R1D},
                                             "transport": {"thermal_conductivity": {"model": "CUSTOM",
                                                                                    "value": "lambda T: 0.0*T**3"}}},
                     "boundary_conditions": {"x": {"type": "PERIODIC"}},
                     "domain": {"x": {"range": [0.0, 1.0], "cells": N}, "y": {"range": [0.0, 2.0 / N], "cells": N},
                                "z": {"range": [0.0, 2.0 / N], "cells": N}}}
        self.u = to3d(U3)
        self.h_rk3 = 0.1 / N
        self.meta, self.t = {}, 0.0


def to3d(U3, ny=2):
    U3 = np.asarray(U3)
    z = np.zeros_like(U3[0])
    U = np.stack([U3[0], U3[1], z, z, U3[2]])
    return jnp.asarray(np.repeat(np.repeat(U[:, :, None, None], ny, 2), ny, 3))


def to1d(U):
    U = np.asarray(U)[:, :, 0, 0]
    return np.stack([U[0], U[1], U[4]])


class Ops1D:
    def __init__(self, S):
        self.S = S
        self.sc = None
        self.scalar_error = "no heat in the 1D-equivalent toy"
        N = S.grid
        rs = StencilObj()
        holder = FP.patch_stencil(rs)
        conv = make_flux1d(N, rs)
        self.RC = type("R", (), {"f": staticmethod(conv)})
        self.RG = type("R", (), {"f": staticmethod(lambda u: jnp.zeros_like(u))})
        self._f = jax.jit(conv)
        self._fG = jax.jit(lambda u: jnp.zeros_like(u))
        self._jC = jax.jit(lambda u, v: jax.jvp(conv, (u,), (v,))[1])
        self._jG = jax.jit(lambda u, v: jnp.zeros_like(v))
        self.fp = FP.make_from_residual_fn(conv, holder)
        fp = self.fp
        self.jvp_frozen = lambda u, v: fp["jvp"](u, v, fp["capture"](u)[1])
        self.n = {"f": 0, "full_jvp": 0, "heat_jvp": 0, "energy_row_ops": 0, "temp_jvp": 0, "vector_ops": 0}
        self.un = self.uP = None
        self.force_exact_5field = False
        self.jvp_rule = "toy1d"

    def L(self, v):
        return jnp.zeros_like(v)


class Ctx1D(T0.TOY.FakeCtx):
    def __init__(self, U3):
        self.state, self.variant = "E9TOY1D", None
        self.S = State1D(U3)
        self.grid = self.S.grid
        self.S.dx = [1.0 / self.grid] * 3
        self.ops = Ops1D(self.S)
        self.gas = (GAM1D, R1D)
        self.rk3 = C.make_rk3(self.ops)
        self.t_f, self.unit, self.patch, self.ctx = 1.0, {"t_fG_ms": 0.5}, None, {}
        self.jvp_frozen = self.ops.jvp_frozen
        self.frozen_primal = self.ops.fp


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


def equivalence():
    import gcommon as G1
    src = open(os.path.join(G1.SF.PBC, "partC4.py")).read().split("def march_wave")[0]
    ns = {"__file__": os.path.join(G1.SF.PBC, "partC4.py")}
    exec(compile(src, "partC4.py", "exec"), ns)
    wave_state = ns["wave_state"]
    EU = G1.EU
    out = {}
    N = 64; dx = 1.0 / N
    th = 2 * np.pi / 16
    s6 = (np.sin(3 * th) - 9 * np.sin(2 * th) + 45 * np.sin(th)) / 30.0
    # the 1D flux of the toy must equal euler1d.f_euler
    U3 = wave_state(N, dx, 0.0, 0.0, 1, 1e-4, 16)
    cx = Ctx1D(U3)
    out["toy_flux_vs_1D_flux_rel"] = float(np.linalg.norm(to1d(cx.ops._f(to3d(U3))) - EU.f_euler(U3, dx))
                                           / np.linalg.norm(EU.f_euler(U3, dx)))
    W8 = __import__("e8_weights")
    S8.S0Rule = TightS0                                   # test only, in memory
    G1.use_tight(True)
    tight8 = dict(P.NEW, tau_in=1e-9, inner_cap=300, outer_cap=15, tau_cg=1e-10, tau_cg_pred=1e-10)
    for (y, Uf, d) in ((1.0, 0.0, 1), (2.0, 0.0, 1), (2.0, 0.3, -1)):
        dt = y / s6 * dx
        un1, un = wave_state(N, dx, -dt, Uf, d, 1e-4, 16), wave_state(N, dx, 0.0, Uf, d, 1e-4, 16)
        fn1, fn = EU.f_euler(un1, dx), EU.f_euler(un, dx)
        cx = Ctx1D(un)
        hist = {"un1": to3d(un1), "un": to3d(un), "fn1": cx.ops._f(to3d(un1)), "fn": cx.ops._f(to3d(un))}
        hist["Jfn"] = cx.jf(hist["un"], hist["fn"])
        ent = {}
        for form9, form1 in (("Gwn", "frozen_un"), ("Glin", "lin_uP")):
            st9 = ST.make_step_class()(cx, hist, dt, dict(tight8, resid=form9, mfloor=True))
            u9, _, _, i9 = st9.run()
            S1 = G1.with_predictor(G1.RESIDUALS[form1](), "tauP1e-3")
            u1, _, i1 = S1(un, un1, fn, fn1, dt, dx, mfloor=1.0).run()
            step = np.linalg.norm(u1 - un)
            ent[form9] = {"pilot_vs_1D_rel_to_step_change": float(np.linalg.norm(to1d(u9) - u1) / step),
                          "pilot_stop": i9["stop_fired"], "pilot_passes": i9["m_outer"],
                          "pilot_final_G": i9["G_norms"][-1] / i9["G0"], "oneD_stop": i1["stop"], "oneD_passes": i1["passes"],
                          "oneD_final_G": i1["outer"][-1]["G_over_G0"]}
        out["y=%g Mach %g" % (y, Uf)] = ent
        print("equivalence", y, Uf, ent, flush=True)
    G1.use_tight(False)
    return out


def marches():
    import gcommon as G1
    G1.use_tight(False)
    src = open(os.path.join(G1.SF.PBC, "partC4.py")).read().split("def march_wave")[0]
    ns = {"__file__": os.path.join(G1.SF.PBC, "partC4.py")}
    exec(compile(src, "partC4.py", "exec"), ns)
    wave_state = ns["wave_state"]
    EU = G1.EU
    S8.S0Rule = S8.S0Rule if S8.S0Rule.__name__ == "S0Rule" else __import__("e8_step").S0Rule
    N = 64; dx = 1.0 / N
    th = 2 * np.pi / 16
    s6 = (np.sin(3 * th) - 9 * np.sin(2 * th) + 45 * np.sin(th)) / 30.0
    res = []
    for (y, Uf, d) in ((2.0, 0.0, 1), (3.5, 0.0, 1), (2.0, 0.3, -1)):
        dt = y / s6 * dx
        for form in ("full", "Glin", "Gwn"):
            un1, un = wave_state(N, dx, -dt, Uf, d, 1e-4, 16), wave_state(N, dx, 0.0, Uf, d, 1e-4, 16)
            cx = Ctx1D(un)
            hist = {"un1": to3d(un1), "un": to3d(un), "fn1": cx.ops._f(to3d(un1)), "fn": cx.ops._f(to3d(un))}
            hist["Jfn"] = cx.jf(hist["un"], hist["fn"])
            rows, status = [], "ok"
            for k in range(5):
                st = ST.make_step_class()(cx, hist, dt, dict(P.NEW, resid=form, mfloor=True))
                u1, f1, _, info = st.run()
                rows.append({"passes": info["m_outer"], "inner": [o["fgmres_its"] for o in info["outer"]],
                             "capped": info["capped"], "stop": info["stop_fired"]})
                if info["status"] == "nonfinite" or not bool(S6._isfin(u1)):
                    status = "nonfinite at step %d" % (k + 1)
                    break
                hist = {"un1": hist["un"], "un": u1, "fn1": hist["fn"], "fn": f1, "Jfn": cx.jf(u1, f1)}
            r = {"y": y, "Mach": Uf, "form": form, "status": status, "steps": rows,
                 "capped_steps": sum(x["capped"] for x in rows)}
            res.append(r)
            print("march", y, Uf, form, status, [(x["passes"], x["inner"], x["capped"]) for x in rows], flush=True)
    return res


if __name__ == "__main__":
    out = {"doc": __doc__}
    t0 = time.time()
    out["A_jaxfluids_unit"] = unit_test_jaxfluids()
    print("A", out["A_jaxfluids_unit"], flush=True)
    json.dump(out, open(os.path.join(OUT, "e9_toy_g_v2.json"), "w"), indent=1, default=str)
    out["B_equivalence"] = equivalence()
    json.dump(out, open(os.path.join(OUT, "e9_toy_g_v2.json"), "w"), indent=1, default=str)
    out["B_marches"] = marches()
    json.dump(out, open(os.path.join(OUT, "e9_toy_g_v2.json"), "w"), indent=1, default=str)
    print("done", time.time() - t0)
