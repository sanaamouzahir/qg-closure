"""E5d: two-level Hermite scheme with a single real implicit factor (E5d spec 2-3; decisions E1-E7).  Imports jax ->
Slurm only.  The scheme replaces E5 section 2 for all remaining E5/E5b/E5c work (E1, E5 D14).

One step (spec 3), X = dt L, L = J_G(u_n):
  u^P = u_n + dt (3/2 f_n - 1/2 f_{n-1});  f^P = f(u^P);  N^P = f^P - L u^P
  g = f'(u^P)[f^P];  Ndot = g - L f^P
  N2H = (-(7/2) N^P + 4 N_n - (1/2) N_{n-1}) / dt^2 + 3 Ndot / dt
  N3H = (-(9/2) N^P + 6 N_n - (3/2) N_{n-1}) / dt^3 + 3 Ndot / dt^2
  u1 = f^P; u2 = L f^P + Ndot; u3 = L u2 + N2H; u4 = L u3 + N3H;  N4 = f'(u^P)[u4] - L u4 (+ R, R = 0 in cost rows)
  S = dt Q(X) N^P + dt a(X) N_n + dt b(X) N_{n-1} + dt^2 c(X) Ndot + dt^5 d(X) N4        (one Horner pass, degree 4)
  r = P(X)(u_n + S) - E(X) u^P,  E(x) = (1 - gamma x)^5                                    (one Horner pass, degree 5)
  A v = E(X) v - dt (PQ)(X) h,  h = f'(u^P)[v] - L v                                       (one Horner pass, degree 8)
  u_{n+1} = u^P + delta,  f_{n+1} = f(u_{n+1})
Preconditioners M8 (spec 3.9): (I - gamma dt L)^5 by ADI line sweeps (E5b machinery, H4/H2) x optional Beam-Warming
flow factor prod_d (I - q0 dt A_d), q0 = 29/48 (M8a with flow, M8b without), or by energy-row CG at 1e-3 (M8c, E5
section 2.5 reduction), with or without the flow factor.  Outer FGMRES (delta = Z y), stopping rule of E5c.
"""
import sys
import time
from math import comb

import numpy as np

import e5d_paths as DP

sys.path.insert(0, DP.E5_CODE)
sys.path.insert(0, DP.E5B_CODE)
sys.path.insert(0, DP.E5E_CODE)
sys.path.insert(0, DP.E5C_CODE)
import e5_core as C  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

E_ = C.E
GAM = 0.278053841136
PCO = (1.0, -0.390269205682, -0.117129819975, 0.0296970736031, 0.0114376747968)
QCO = (29 / 48, -47 / 120, 11 / 80, -1 / 24, 1 / 120)
ACO = (5 / 12, -7 / 60, 1 / 30)
BCO = (-1 / 48, 1 / 120, -1 / 240)
CCO = (-1 / 8, 1 / 15, -1 / 60, 1 / 120)
DCO = (7 / 1440, -1 / 1440, 1 / 720)
ECO = tuple(comb(5, k) * (-GAM) ** k for k in range(6))
PQCO = tuple(float(v) for v in np.polynomial.polynomial.polymul(PCO, QCO))       # degree 8
PQ_SPEC = (0.604166666667, -0.627454311766, 0.219589505991, -0.0315108543226, 0.00376810801871, 0.00123175744329,
           -0.000640779615365, -0.000229094169839, 9.53139566396e-5)
Q0 = 29 / 48
OUTER_CAP = 600                 # outer-iteration cap for every E5d/E5e/E5f solve (deviation E5d-10)


def _c(cs, k):
    return cs[k] if k < len(cs) else 0.0


def horner(L, vecs, dt):
    """sum_k X^k vecs[k], X = dt L, by Horner (len(vecs) - 1 applications of L)."""
    acc = vecs[-1]
    for v in vecs[-2::-1]:
        acc = v + dt * L(acc)
    return acc


class Scheme2:
    """One E5d step on a history dict with un, un1, fn, fn1 (and uref)."""

    def __init__(self, ops, hist, dt, Lzero=False, fd=None):
        self.ops, self.h, self.dt = ops, hist, float(dt)
        if Lzero:
            self.L = lambda v: jnp.zeros_like(v)
        else:
            self.L = ops.L
        self.fd = fd or {"mode": "none"}                 # E5f: {"mode": none|rungs|all, "eps": e, "kind": one|central}
        self.fP = None
        self.uPn = None

    def jfd(self, v):
        """E5f: f'(u^P)[v] by a one-sided ((f(u^P + h v) - f^P)/h) or central difference, h = eps (1 + ||u^P||)/||v||
        (stacked 2-norm, Knoll & Keyes 2004)."""
        ops = self.ops
        uP = ops.uP
        nv = C._f(C._norm(v))
        if nv == 0.0:
            return jnp.zeros_like(v)
        if self.uPn is None:
            self.uPn = C._f(C._norm(uP))
        hh = float(self.fd["eps"]) * (1.0 + self.uPn) / nv
        self.last_h = hh
        if self.fd.get("kind", "one") == "central":
            return (ops.f(uP + hh * v) - ops.f(uP - hh * v)) / (2.0 * hh)
        fP = self.fP if self.fP is not None else ops.f(uP)
        return (ops.f(uP + hh * v) - fP) / hh

    def J(self, v):                                      # the rung / slope products
        if self.fd.get("mode", "none") in ("rungs", "all"):
            return self.jfd(v)
        return self.ops.J(v)

    def JA(self, v):                                     # the product inside A v
        if self.fd.get("mode", "none") == "all":
            return self.jfd(v)
        return self.ops.J(v)

    def predictor(self):
        h, dt = self.h, self.dt
        return h["un"] + dt * (1.5 * h["fn"] - 0.5 * h["fn1"])

    def slope(self, uP, fP):
        """Ndot at the new level (one full JVP g = f'(u^P)[f^P])."""
        g = self.J(fP)
        return g - self.L(fP)

    def rungs(self, uP, fP, Ndot):
        h, dt, L = self.h, self.dt, self.L
        NP = fP - L(uP)
        Nn = h["fn"] - L(h["un"])
        Nn1 = h["fn1"] - L(h["un1"])
        N2H = (-3.5 * NP + 4.0 * Nn - 0.5 * Nn1) / dt ** 2 + 3.0 * Ndot / dt
        N3H = (-4.5 * NP + 6.0 * Nn - 1.5 * Nn1) / dt ** 3 + 3.0 * Ndot / dt ** 2
        u1 = fP
        u2 = L(fP) + Ndot
        u3 = L(u2) + N2H
        u4 = L(u3) + N3H
        return {"NP": NP, "Nn": Nn, "Nn1": Nn1, "N2H": N2H, "N3H": N3H, "u1": u1, "u2": u2, "u3": u3, "u4": u4}

    def toprung(self, rg, R=None):
        N4 = self.J(rg["u4"]) - self.L(rg["u4"])
        if R is not None:
            N4 = N4 + R
        return N4

    def S_horner(self, rg, Ndot, N4):
        dt = self.dt
        vecs = []
        for k in range(5):
            v = dt * _c(QCO, k) * rg["NP"]
            if k < 3:
                v = v + dt * ACO[k] * rg["Nn"] + dt * BCO[k] * rg["Nn1"] + dt ** 5 * DCO[k] * N4
            if k < 4:
                v = v + dt ** 2 * CCO[k] * Ndot
            vecs.append(v)
        return horner(self.L, vecs, dt)

    def S_term(self, rg, Ndot, N4):
        dt, L = self.dt, self.L
        return (dt * horner(L, [c * rg["NP"] for c in QCO], dt) + dt * horner(L, [c * rg["Nn"] for c in ACO], dt)
                + dt * horner(L, [c * rg["Nn1"] for c in BCO], dt) + dt ** 2 * horner(L, [c * Ndot for c in CCO], dt)
                + dt ** 5 * horner(L, [c * N4 for c in DCO], dt))

    def r_horner(self, S, uP):
        b = self.h["un"] + S
        vecs = [_c(PCO, k) * b - ECO[k] * uP for k in range(6)]
        return horner(self.L, vecs, self.dt)

    def r_term(self, S, uP):
        b = self.h["un"] + S
        L, dt = self.L, self.dt
        return horner(L, [c * b for c in PCO], dt) - horner(L, [c * uP for c in ECO], dt)

    def A_horner(self, v):
        dt = self.dt
        hh = self.JA(v) - self.L(v)
        vecs = [_c(ECO, k) * v - dt * PQCO[k] * hh for k in range(9)]
        return horner(self.L, vecs, dt)

    def A_term(self, v):
        dt, L = self.dt, self.L
        hh = self.J(v) - L(v)
        return horner(L, [c * v for c in ECO], dt) - dt * horner(L, [c * hh for c in PQCO], dt)

    def e_est_vecs(self, N4):
        dt = self.dt
        e0 = dt ** 5 * horner(self.L, [c * N4 for c in DCO], dt)
        eP = horner(self.L, [c * e0 for c in PCO], dt)
        return e0, eP

    def floor(self, S, uP):
        """C5 analogue for the E5d right side: 10 eps sum_k ||X^k (|p_k||b| + |e_k||u^P|)||."""
        b = self.h["un"] + S
        tot = 0.0
        for k in range(6):
            v = abs(_c(PCO, k)) * jnp.abs(b) + abs(ECO[k]) * jnp.abs(uP)
            for _ in range(k):
                v = self.dt * self.L(v)
            tot += C._f(C._norm(v))
        return 10.0 * float(np.finfo(np.float64).eps) * tot, tot


# ---------------------------------------------------------------------------------------------- preconditioners M8
class M8:
    """kind 'a' (ADI heat x flow), 'b' (ADI heat only), 'c' (energy-row CG heat [x flow]); stencil H4/H2; flux
    rus/hllc/None."""

    def __init__(self, cx, m, dt, kind, stencil="H4", flux=None, flow_c=Q0):
        import e5b_m7 as M7
        self.kind, self.dt = kind, float(dt)
        ops = cx.ops
        self.times = {}
        t0 = time.perf_counter()
        self.flow = None
        if flux is not None:
            self.flow = M7.M7(ops, cx.S, ops.un, ops.uP, dt, "flow", flux=flux, flow_c=flow_c)
        self.heat_adi = None
        self.fs = None
        if kind == "f":                                          # flow factor only (E5b-style split on the new scheme)
            pass
        elif kind in ("a", "b"):
            self.heat_adi = M7.M7(ops, cx.S, ops.un, ops.uP, dt, "heat", heat="g5", stencil=stencil)
        else:
            er, kern = cx.er(m, "exact", 4)
            self.fs = C.FactorSolver(ops, er, kern, dt)
        self.times["build_s"] = time.perf_counter() - t0
        self.log = []

    def apply(self, v):
        z = v
        if self.flow is not None:
            z = self.flow.flow_inv(z)                           # flow factor first (M = F H, M^-1 = H^-1 F^-1; B1)
        if self.heat_adi is not None:
            return self.heat_adi.heat_inv(z)
        if self.fs is None:
            return z
        for i in range(5):
            z, w, rec = self.fs.solve(z, (1.0, -GAM), "cg_diag", 1e-3)
            rec["slot"] = i
            self.log.append(rec)
        return z


from e5d_naming import d_cfg_name  # noqa: E402,F401  (pure-python names, shared with the planner)


PREC_KIND = {"M8a": "a", "M8b": "b", "M8c": "c", "M8f": "f"}


# ---------------------------------------------------------------------------------------------- one step
def one_step_d(cx, m, cfg, hist=None, dt=None, R=None, Ndot_override=None, Lzero=False, keep_log=False,
               delta0=None, recycle=None, Mprebuilt=None, fd=None):
    """One timed-phase E5d step.  Phases: predictor + f(u^P); slope JVP; top rung (rungs + N4); S; r; e_est;
    preconditioner build; outer solve (M^-1 / A v / bookkeeping); update; f(u_{n+1})."""
    ops = cx.ops
    if hist is None:
        hist, _ = cx.hist(m, 4)
    dt = float(m * cx.S.h_rk3 if dt is None else dt)
    ops.un = hist["un"]
    ops.reset_counts()
    sch = Scheme2(ops, hist, dt, Lzero=Lzero, fd=fd if fd is not None else cfg.get("fd"))
    tm = {}
    nA, nM, tA, tM = [0], [0], [0.0], [0.0]
    T0 = time.perf_counter()
    t = time.perf_counter()
    uP = sch.predictor()
    fP = C.sync(ops.f(uP))
    ops.uP = uP
    sch.fP = fP
    tm["a_predictor_fP"] = time.perf_counter() - t
    t = time.perf_counter()
    Ndot = C.sync(sch.slope(uP, fP)) if Ndot_override is None else Ndot_override
    tm["b_slope_jvp"] = time.perf_counter() - t
    t = time.perf_counter()
    rg = sch.rungs(uP, fP, Ndot)
    N4 = C.sync(sch.toprung(rg, R=R(rg, uP) if callable(R) else R))
    tm["c_toprung"] = time.perf_counter() - t
    t = time.perf_counter()
    S = C.sync(sch.S_horner(rg, Ndot, N4))
    tm["d_S"] = time.perf_counter() - t
    t = time.perf_counter()
    r = C.sync(sch.r_horner(S, uP))
    tm["e_r"] = time.perf_counter() - t
    rn = C._f(C._norm(r))
    eta = cfg.get("eta")
    eest = eestP = thr = None
    tol = float(cfg.get("tol") or 1e-8)
    t = time.perf_counter()
    if eta is not None:
        e0, eP = sch.e_est_vecs(N4)
        eest, eestP = C._f(C._norm(e0)), C._f(C._norm(eP))
        fl = cx.e5d_cache.get(("floor", m, id(hist)))
        if fl is None:
            fl, _ = sch.floor(S, uP)
            cx.e5d_cache[("floor", m, id(hist))] = fl
        thr = max(float(eta) * eestP, fl)
        tol = thr / rn if rn > 0 else 1.0
    tm["e_e_est"] = time.perf_counter() - t
    t = time.perf_counter()
    if Mprebuilt is not None:                                # rebuild-frequency runs (O4): reuse an older M
        Mp = Mprebuilt
    elif cfg["prec"] == "none":
        Mp = None
    else:
        Mp = M8(cx, m, dt, PREC_KIND[cfg["prec"]], stencil=cfg.get("stencil") or "H4", flux=cfg.get("flux"),
                flow_c=cfg.get("flow_c") if cfg.get("flow_c") is not None else Q0)
    tm["f_build"] = time.perf_counter() - t

    def A_t(v):
        t1 = time.perf_counter()
        out = C.sync(sch.A_horner(v))
        tA[0] += time.perf_counter() - t1
        nA[0] += 1
        return out

    def M_t(v):
        t1 = time.perf_counter()
        out = C.sync(v if Mp is None else Mp.apply(v))
        tM[0] += time.perf_counter() - t1
        nM[0] += 1
        return out
    t = time.perf_counter()
    outer = cfg.get("outer", "fgmres")
    b_sys, tol_sys = r, tol
    if delta0 is not None:                                     # O2: solve for the correction to delta0
        b_sys = r - A_t(delta0)
        nb = C._f(C._norm(b_sys))
        tol_sys = tol * rn / nb if nb > 0 else 1.0
    tm_final = 0.0
    if tol_sys >= 1.0:
        d = jnp.zeros_like(r)
        orec = {"status": "ok", "its": 0, "true_final_residual": 0.0, "note": "delta0 already within tolerance"}
    elif outer == "fgmres":
        d, orec = C.K4.fgmres(A_t, M_t, b_sys, restart=int(cfg["restart"]), tol=tol_sys, maxiter=int(cfg.get("maxiter", OUTER_CAP)),
                              wall_limit_s=C.OUTER_WALL, warmup=False)
    elif outer == "gcr":
        import e5e_krylov as KE
        d, orec = KE.gcr(A_t, M_t, b_sys, restart=int(cfg["restart"]), tol=tol_sys, maxiter=int(cfg.get("maxiter", OUTER_CAP)),
                         wall_limit_s=C.OUTER_WALL)
    elif outer in ("bicgstab", "gcrodr"):
        import e5e_krylov as KE
        if outer == "bicgstab":
            y, orec = C.K4.bicgstab(lambda yy: A_t(M_t(yy)), b_sys, tol=tol_sys, maxiter=int(cfg.get("maxiter", OUTER_CAP)),
                                    wall_limit_s=C.OUTER_WALL, warmup=False)
        else:
            y, orec = KE.gcrodr(lambda yy: A_t(M_t(yy)), b_sys, m=int(cfg["restart"]), k=int(cfg["k"]), tol=tol_sys,
                                maxiter=int(cfg.get("maxiter", OUTER_CAP)), wall_limit_s=C.OUTER_WALL, recycle=recycle)
        tf0 = time.perf_counter()
        d = M_t(y)                                              # the final M^-1 (right preconditioning)
        tm_final = time.perf_counter() - tf0
    else:
        raise ValueError(outer)
    delta = C.sync(d if delta0 is None else delta0 + d)
    tm["g_outer_solve"] = time.perf_counter() - t - tm_final
    tm["g_final_Minv"] = tm_final
    t = time.perf_counter()
    un1 = C.sync(uP + delta)
    tm["h_update"] = time.perf_counter() - t
    t = time.perf_counter()
    fn1 = C.sync(ops.f(un1))
    tm["i_final_f"] = time.perf_counter() - t
    t_step = time.perf_counter() - T0
    tm["g_Minv_in_loop"] = tM[0] - tm_final
    tm["g_Av_in_loop"] = tA[0]
    tm["g_book_in_loop"] = tm["g_outer_solve"] - tm["g_Minv_in_loop"] - tA[0]
    info = {"t_step_s": t_step, "phases_s": tm, "outer": orec, "n_A": nA[0], "n_Minv": nM[0], "counts": ops.counts(),
            "e_est": eest, "e_est_P": eestP, "threshold_abs": thr, "tol_rel_used": tol, "r_norm": rn,
            "inner_log": (list(Mp.log) if (Mp is not None and keep_log) else None), "M": Mp}
    return (un1, fn1, uP, r, delta, sch, rg, N4, S), info
