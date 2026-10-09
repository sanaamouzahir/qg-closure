"""E8 (copy of E7's e7_scheme.py, sha in PROVENANCE.txt).  E8 changes (instructions file Section 0, SPEC.md):
  Step8 (new class, in e8_step.py): the implicit-slope scheme -- slope Ndot at the unknown u_{n+1}, NO top rung, option-B
        EW_d, chord matrix frozen at u_n with two FD products (f'' dropped), heat-only M, arms S0 (tight), S1, S2;
        algebra in e8_formulas (laptop-checked by e8_localcheck.py).
  pred_exactL_pc (new, e8_step.py): exact-L SBDF2 predictor solved by FGMRES(10) on the energy-row reduction, right-preconditioned
        by the energy-row Jacobi-CG of (I - (2/3) dt L_kappa) (tau_P, tau_CG from the configuration).
  Step6 (today's scheme = the controls): + pred 'exactL_pc' and stop 'S0'; + capped flags and cost counters.
  S0Rule (new, e8_step.py): ||G|| <= max(1e-6 ||G0||, 10 floor), floor = min ||G|| registered at the first stall (a pass with
        ||G_k|| >= 0.9 ||G_{k-1}||).
Below: E7's description.
E7 (copy of E6b's e6b_scheme.py, sha in PROVENANCE.txt) with three E7 switches + step logging (E7 SPEC):
  c["pred"] = "sbdf2_exact" (E7 run X): ((3/2) I - dt L) u^P = 2 u_n - u_{n-1}/2 + dt (2 Nbar_n - Nbar_{n-1}),
              Nbar = f - L u with L = J_G(u_n) the EXACT heat Jacobian (five-field, incl. the kappa'(T) part and the
              rho/m coupling), solved by the E5 energy-row reduction (FactorSolver, family 'exact', coefficients
              (1, -2/3)) with GMRES(10) to tau_P; the five-field residual is re-checked with the step's exact L
  c["stop"] = "rel1e-8" (E7 run T): stop at the first k (>= 1 solve) with |G(u^{k+1})| <= 1e-8 |G(u^0)|; cap from cfg
  c["pred"] = "ab2" with c["w4"] = "poly" = the E6 control (unchanged E6b code path, E7 runs C and C0)
  logging: per outer pass |G|/|G0|, e_est, threshold, FGMRES its, CG its; phys (min rho, p, T + cells) of u^P and of
  every u^k (already in phase_diag); non-finite detection added for the residual G(u^k) and inside the Krylov solve
  (every A v and M^-1 v), with the outer pass and call number.
Below: E6b's description.
E6b (copy of E6's e6_scheme.py, sha in PROVENANCE.txt) with the two E6b changes, selectable per configuration:
  c["pred"] = "sbdf2" (E6b 2.1: ((3/2) I - dt L_k) u^P = 2 u_n - u_{n-1}/2 + dt (2 Nbar_n - Nbar_{n-1}), Nbar = f - L_k u,
              L_k = the frozen-kappa energy-row operator (J6), solved as (I - (2/3) dt L_k,EE) by Jacobi-CG to tau_P,
              rows rho, m passed through)  |  "ab2" (E6)
  c["w4"]   = "const" (E6b 2.2: dt^5 (7/1440) N4 in F, e_est = |dt^5 (7/1440) N4|)  |  "poly" (E6: dt^5 (EW_4)(dt L) N4)
Below: E6's description (unchanged parts).
E6: the ML-free scheme of E6_SPEC section 2 (with COORDINATOR_DECISIONS H1-H10).  Imports jax -> Slurm only.

One step, X = dt L (L frozen for the step; 'exact' = heat JVP J_G at u_n, 'frozen' = frozen-kappa energy-row operator
(T6), 'zero' = L = 0 (W1 check)); polynomial numerators applied by Horner, never divided by E:
  history  N_n = f_n - L u_n,  N_{n-1} = f_{n-1} - L u_{n-1}                                   (same L)
  predict  u^P = u_n + dt (3/2 f_n - 1/2 f_{n-1}),  f^P = f(u^P),  N^P = f^P - L u^P
  slope    Ndot^P = (f(u^P + e f^P) - f^P)/e - L f^P,  e = 1e-7 (1 + |u^P|_2) / |f^P|_2           (FD of f, H7 norm)
  rungs    N2 = (-(7/2) N^P + 4 N_n - (1/2) N_{n-1})/dt^2 + 3 Ndot/dt,  N3 = (-(9/2) N^P + 6 N_n - (3/2) N_{n-1})/dt^3
           + 3 Ndot/dt^2;  u2 = L f^P + Ndot, u3 = L u2 + N2, u4 = L u3 + N3
  top      N4 = J_FD[u4] - L u4  (R = 0),  J_FD[v] = (f(u^P + e_v v) - f^P)/e_v,  e_v = 1e-7 (1 + |u^P|_2)/|v|_2
  F        = dt^2 (EW_d) Ndot + dt^5 (EW_4) N4 + P u_n + dt (EW_n) N_n + dt (EW_{n-1}) N_{n-1}   (one Horner pass)
  G(u)     = -E u + dt (EW_{n+1}) (f(u) - L u) + F                                              (true f)
  A v      = E v - dt (EW_{n+1}) (J_FD[v] - L v)                                                (frozen at u^P)
  chord    u^0 = u^P; solve A d = G(u^k) by right-preconditioned FGMRES(10) (delta = Z y), tol tau_in, <= inner_cap
           iterations; u^{k+1} = u^k + d; stop when ||G(u^{k+1})|| <= min(eta e_est, 0.1 ||G(u^0)||)
           (e_est = ||dt^5 (EW_4) N4||), cap outer_cap -> accept, flag 'not_converged'.
  M^-1 v   = M_heat^-1 (M_flow^-1 v);  M_heat = (I - gamma dt L_P,EE)^5 by five energy-row CG solves (Picard frozen
           kappa at u_n, unknown rho c_v T, Jacobi, tol tau_CG, other rows pass through, no coupling: H5);
           M_flow = prod_d (I - (29/48) dt B_d), B_d = first-order Rusanov block Jacobian at u^P (E5b machinery).
Norm (spec 2.9): RMS over cells of each field / max|field at u_n|, then RMS over fields -- the FGMRES solve runs in
those scaled variables, so tau_in is a relative tolerance in the same norm (H7 'same norm everywhere').
Timers wrap the scheme work only (block_until_ready at each boundary); every diagnostic runs outside the timers.
"""
import time

import numpy as np

import e6_core as C
import e6_weights as W
import jax
import jax.numpy as jnp

E = C.E
EPS = float(np.finfo(np.float64).eps)
Q0 = 29.0 / 48.0
GAMMA = W.GAMMA
_n2 = jax.jit(lambda x: jnp.sqrt(jnp.sum(x * x)))
_isfin = jax.jit(lambda x: jnp.all(jnp.isfinite(x)))
_KERN = {}


def sync(x):
    return jax.block_until_ready(x)


def f_(x):
    return float(np.asarray(x))


class Norm:
    """Spec 2.9 norm with the field scales of u_n (s_i = max|u_n,i|; s_i = 0 -> 1, recorded)."""

    def __init__(self, un):
        s = np.asarray(jnp.max(jnp.abs(un.reshape(5, -1)), axis=1))
        self.zero_fields = [int(i) for i in range(5) if s[i] == 0.0]
        s = np.where(s == 0.0, 1.0, s)
        self.scales = [float(x) for x in s]
        ncell = int(np.prod(un.shape[1:]))
        w = 1.0 / (s * np.sqrt(5.0 * ncell))
        self.w = jnp.asarray(w).reshape((5,) + (1,) * (un.ndim - 1))

    def __call__(self, x):
        return f_(_n2(x * self.w))


def horner(L, vecs, dt):
    """sum_k X^k vecs[k], X = dt L (len(vecs) - 1 applications of L)."""
    acc = vecs[-1]
    for v in vecs[-2::-1]:
        acc = v + dt * L(acc)
    return acc


def _c(cs, k):
    return cs[k] if k < len(cs) else 0.0


def Fpoly(L, dt, un, Nn, Nn1, Nd, N4, w4=None):
    """F = dt^2 (EW_d) Ndot + dt^5 (EW_4) N4 + P u_n + dt (EW_n) N_n + dt (EW_{n-1}) N_{n-1}, one Horner pass (4 L)."""
    vecs = []
    for k in range(5):
        v = _c(W.PCO, k) * un + dt * _c(W.WN, k) * Nn + dt * _c(W.WNM1, k) * Nn1
        v = v + dt ** 2 * _c(W.WD, k) * Nd + dt ** 5 * _c(W.W4 if w4 is None else w4, k) * N4
        vecs.append(v)
    return horner(L, vecs, dt)


W4_CONST = (7.0 / 1440.0,)


def Eest_vec(L, dt, N4, w4=None):
    cs = W.W4 if w4 is None else w4
    return dt ** 5 * horner(L, [x * N4 for x in cs], dt)


class Pred:
    """SBDF2 predictor solve (E6b 2.1, J6): (I - (2/3) dt L_k,EE) on the energy row by Jacobi-CG (tau_P), rows rho, m
    passed through; L_k = frozen-kappa operator at u_n (the M_heat/T6 operator)."""

    def __init__(self, ops, un, dt):
        er = C.EnergyRow(ops, un, "picard")
        if "kern_picard" not in _KERN:
            _KERN["kern_picard"] = C.Kernels(er)
        self.kern = _KERN["kern_picard"]
        self.kern.er = er
        self.er, self.dt = er, float(dt)
        self.c = jnp.asarray([1.0, -2.0 / 3.0])
        self.dS = jnp.asarray(C.jacobi_diag(er, np.asarray([1.0, -2.0 / 3.0]), self.dt))

    def solve(self, b, tau):
        er = self.er
        y, its, rel = self.kern.cg(er.params, self.c, self.dt, b[4], jnp.zeros_like(b[4]), jnp.asarray(float(tau)),
                                   jnp.asarray(C.INNER_MAXIT), self.dS, jnp.asarray(True))
        return b.at[4].set(er.D * y), int(its), f_(rel)


def Gpoly(L, dt, u, fu, F):
    """G(u) = -E u + dt (EW_{n+1})(f(u) - L u) + F, one Horner pass (5 L) + L u."""
    Nu = fu - L(u)
    return horner(L, [-_c(W.ECO, k) * u + dt * _c(W.WNP1, k) * Nu for k in range(6)], dt) + F


def Apoly(L, dt, v, Jv):
    """A v = E v - dt (EW_{n+1})(J v - L v), one Horner pass (5 L) + L v."""
    hh = Jv - L(v)
    return horner(L, [_c(W.ECO, k) * v - dt * _c(W.WNP1, k) * hh for k in range(6)], dt)


# ---------------------------------------------------------------------------------------------- the operator L
class Lop:
    def __init__(self, ops, un, mode):
        self.ops, self.mode, self.n = ops, mode, 0
        if mode == "exact":
            self._jG = ops._jG
            self.un = un
        elif mode == "frozen":
            sc = ops.sc
            assert sc is not None, "frozen L needs the scalar heat term"
            Tn = sc.temperature(un)
            self.kf = sc.kappa_faces(Tn)
            self.D = un[0] * sc.cv
            if "frozen" not in _KERN:
                Lk = sc.Lk_pure
                _KERN["frozen"] = jax.jit(lambda kf, D, v: jnp.zeros_like(v).at[4].set(Lk(kf, v[4] / D)))
            self._fz = _KERN["frozen"]
        elif mode != "zero":
            raise ValueError(mode)

    def __call__(self, v):
        self.n += 1
        if self.mode == "exact":
            return self._jG(self.un, v)
        if self.mode == "frozen":
            return self._fz(self.kf, self.D, v)
        return jnp.zeros_like(v)


# ---------------------------------------------------------------------------------------------- preconditioner
class MHeat:
    """(I - gamma dt L_k,EE)^5 by five energy-row Jacobi-CG solves (H5: frozen-kappa operator L_k, ONE linear CG solve
    per factor, no Picard iteration; other rows pass through, no rho/m coupling term). The EnergyRow mode label
    "picard" below only names the frozen-kappa operator (KB's A_P); nothing is iterated."""

    def __init__(self, ops, un, dt, tau):
        er = C.EnergyRow(ops, un, "picard")
        if "kern_picard" not in _KERN:
            _KERN["kern_picard"] = C.Kernels(er)
        self.kern = _KERN["kern_picard"]
        self.kern.er = er
        self.er, self.dt, self.tau = er, float(dt), float(tau)
        self.c = jnp.asarray([1.0, -GAMMA])
        self.dS = jnp.asarray(C.jacobi_diag(er, np.asarray([1.0, -GAMMA]), self.dt))
        self.log = []                      # one list of 5 (its, rel) per application

    def apply(self, v, tau=None):
        tau = self.tau if tau is None else float(tau)
        er, kern = self.er, self.kern
        z = v
        rec = []
        for _ in range(5):
            rhs = z[4]
            y, its, rel = kern.cg(er.params, self.c, self.dt, rhs, jnp.zeros_like(rhs), jnp.asarray(tau),
                                  jnp.asarray(C.INNER_MAXIT), self.dS, jnp.asarray(True))
            z = z.at[4].set(er.D * y)
            rec.append([int(its), f_(rel)])
        self.log.append(rec)
        return z


class MFlow:
    """prod_d (I - q0 dt B_d), Rusanov blocks at u^P, cyclic block-tridiagonal line solves (E5b M7 'flow' kind).
    Memory plan (H8c): the raw blocks are released after factorisation; the factor storage is measured."""

    def __init__(self, ops, S, un, uP, dt):
        import e6_m7 as M7
        self.m7 = M7.M7(ops, S, un, uP, dt, "flow", flux="rus", flow_c=Q0)
        self.m7.fl.blocks = None
        self.factor_bytes = int(sum(int(np.prod(a.shape)) * a.dtype.itemsize
                                    for fac in self.m7.flow_facs for a in jax.tree_util.tree_leaves(fac)))
        self.times = dict(self.m7.times)

    def apply(self, v):
        return self.m7.flow_inv(v)


# ---------------------------------------------------------------------------------------------- physical checks
def phys(u, g, R):
    """min rho, p, T with flat index -> (i, j, k); mass and total energy sums."""
    rho = u[0]
    p = (g - 1.0) * (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho)
    T = p / (rho * R)
    out = {}
    for nm, a in (("rho", rho), ("p", p), ("T", T)):
        i = int(jnp.argmin(a))
        out["min_" + nm] = f_(a.reshape(-1)[i])
        out["argmin_" + nm] = [int(x) for x in np.unravel_index(i, a.shape)]
    out["mass"] = f_(jnp.sum(rho))
    out["energy"] = f_(jnp.sum(u[4]))
    return out


def first_nonfinite(x):
    a = np.asarray(x)
    bad = ~np.isfinite(a)
    if not bad.any():
        return None
    idx = np.argwhere(bad)[0]
    return {"field": int(idx[0]), "cell": [int(v) for v in idx[1:]], "n_nonfinite": int(bad.sum())}


# ---------------------------------------------------------------------------------------------- E7 X predictor
def pred_sbdf2_exact(ops, un, un1, fn, fn1, dt, tau):
    """((3/2) I - dt L) u^P = 2 u_n - u_{n-1}/2 + dt (2 (f_n - L u_n) - (f_{n-1} - L u_{n-1})), L = J_G(u_n) exact.
    Solved as (I - (2/3) dt L) u^P = (2/3) rhs by the energy-row reduction (rho, m rows pass through; energy row
    (I - (2/3) dt L_EE) w = b_E + (2/3) dt (L [b_rho, b_m, 0])_E, the e6_core D1.6 identity) with GMRES(10) to tau.
    Returns (u^P, info) with the five-field relative residual recomputed with the exact five-field L (independent of
    the energy-row path: Lop('exact') = ops._jG(u_n, .) on all five fields)."""
    Lx = Lop(ops, un, "exact")
    rhs = 2.0 * un - 0.5 * un1 + dt * (2.0 * (fn - Lx(un)) - (fn1 - Lx(un1)))
    b = (2.0 / 3.0) * rhs
    ops.un = un                                     # EnergyRow('exact').coupling uses ops.L -> J_G at ops.un
    er = C.EnergyRow(ops, un, "exact")
    key = "kern_exact_" + er.mode
    if key not in _KERN:
        _KERN[key] = C.Kernels(er)
    kern = _KERN[key]
    kern.er = er
    fs = C.FactorSolver(ops, er, kern, dt)
    uP, _, rec = fs.solve(b, (1.0, -2.0 / 3.0), "gmres10", tau)
    r5 = uP - (2.0 / 3.0) * dt * Lx(uP) - b
    rel5 = f_(_n2(r5)) / max(f_(_n2(b)), 1e-300)
    rel5E = f_(_n2(r5[4])) / max(f_(_n2(b[4])), 1e-300)
    info = {"kind_detail": "SBDF2, exact heat Jacobian L = J_G(u_n), energy-row reduction + GMRES(10)",
            "energy_row_mode": er.mode, "gmres_its": rec.get("its"), "gmres_status": rec.get("status"),
            "gmres_rel_residual": rec.get("rel_residual"), "tau_P": tau, "matvecs": rec.get("matvecs"),
            "five_field_rel_residual": rel5, "energy_row_rel_residual_5field_check": rel5E}
    return uP, info


# ---------------------------------------------------------------------------------------------- one step
class Step6:
    def __init__(self, cx, hist, dt, c, Lmode=None):
        self.cx, self.ops, self.S = cx, cx.ops, cx.S
        self.h, self.dt, self.c = hist, float(dt), dict(c)
        self.Lmode = Lmode or c.get("L", "exact")
        self.g, self.R = cx.gas
        self.nf = 0
        self.nJ = 0

    def f(self, u):
        self.nf += 1
        return self.ops._f(u)

    def jfd(self, v, eps_c=1e-7):
        nv = f_(_n2(v))
        if nv == 0.0:
            return jnp.zeros_like(v), 0.0
        e = eps_c * (1.0 + self.uPn) / nv
        return (self.f(self.uP + e * v) - self.fP) / e, e

    def jex(self, v):
        self.nJ += 1
        return self.ops._jC(self.uP, v)

    def run(self, keep=False, phase_diag=True, Mprebuilt=None):
        """keep=True returns the internals T3 needs.  Returns (u_{n+1}, f_{n+1}, info, internals)."""
        import e8_step as S8                                     # E8 helpers (lazy: e8_step imports this module)
        c, h, dt, ops = self.c, self.h, self.dt, self.ops
        swap = c.get("swap")
        un, un1, fn, fn1 = h["un"], h["un1"], h["fn"], h["fn1"]
        nrm = Norm(un)
        self.norm = nrm
        L = Lop(ops, un, self.Lmode)
        self.L = L
        tm = {}
        pdiag = []
        nonfin = [None]

        def T(name, fn_):
            t0 = time.perf_counter()
            out = sync(fn_())
            tm[name] = tm.get(name, 0.0) + time.perf_counter() - t0
            return out

        def chk(phase, x, state_like=False):
            fin = bool(_isfin(x))
            if fin and not phase_diag:
                return
            d = {"phase": phase, "finite": fin}
            if fin and state_like:
                d.update(phys(x, self.g, self.R))
            elif fin:
                d["max_abs_per_field"] = [f_(v) for v in jnp.max(jnp.abs(x.reshape(5, -1)), axis=1)]
            else:
                d["first_nonfinite"] = first_nonfinite(x)
                if nonfin[0] is None:
                    nonfin[0] = dict(d["first_nonfinite"], phase=phase)
            pdiag.append(d)

        # history update
        Nn, Nn1 = T("a_history", lambda: (fn - L(un), fn1 - L(un1)))
        # predictor
        pred_kind = c.get("pred", "sbdf2")
        self.pred_info = {}

        def _pred():
            if pred_kind == "ab2":
                uP = un + dt * (1.5 * fn - 0.5 * fn1)
            elif pred_kind == "exactL_pc":                                  # E8: exact L, preconditioned FGMRES
                uP, self.pred_info, _b = S8.pred_exactL_pc(ops, un, un1, Nn, Nn1, dt, float(c.get("tau_P", 1e-3)),
                                                           float(c.get("tau_cg_pred", 1e-3)))
            elif pred_kind == "sbdf2_exact":                                # E7 X: exact heat Jacobian L
                uP, self.pred_info = pred_sbdf2_exact(ops, un, un1, fn, fn1, dt, float(c.get("tau_P", 1e-6)))
            elif pred_kind == "sbdf2":
                Lk = Lop(ops, un, "frozen")
                pr = Pred(ops, un, dt)
                rhs = 2.0 * un - 0.5 * un1 + dt * (2.0 * (fn - Lk(un)) - (fn1 - Lk(un1)))
                uP, its, rel = pr.solve((2.0 / 3.0) * rhs, c.get("tau_P", 1e-6))
                self.pred_info = {"cg_its": its, "cg_rel": rel, "tau_P": float(c.get("tau_P", 1e-6))}
            else:
                raise ValueError("pred %r" % pred_kind)
            fP = self.f(uP)
            return uP, fP, fP - L(uP)
        uP, fP, NP = T("b_predictor", _pred)
        self.uP_ab2 = un + dt * (1.5 * fn - 0.5 * fn1)                # J1: comparison only, never used
        self.uP, self.fP = uP, fP
        ops.uP = uP
        self.uPn = f_(_n2(uP))
        chk("u^P", uP, True)
        chk("f^P", fP)
        # slope
        eps_s = float(c.get("eps_slope", 1e-7))

        def _slope():
            if swap == "slope_exact":
                return self.jex(fP) - L(fP)
            g, e = self.jfd(fP, eps_s)
            self.eps_slope_abs = e
            return g - L(fP)
        Nd = T("c_slope", _slope)
        chk("Ndot^P", Nd)

        # rungs and ladder
        def _rungs():
            N2 = (-3.5 * NP + 4.0 * Nn - 0.5 * Nn1) / dt ** 2 + 3.0 * Nd / dt
            N3 = (-4.5 * NP + 6.0 * Nn - 1.5 * Nn1) / dt ** 3 + 3.0 * Nd / dt ** 2
            u2 = L(fP) + Nd
            u3 = L(u2) + N2
            u4 = L(u3) + N3
            return N2, N3, u2, u3, u4
        N2, N3, u2, u3, u4 = T("d_rungs", _rungs)
        chk("rungs N2", N2)
        chk("rungs N3", N3)
        chk("u4", u4)

        # top rung
        def _top():
            if swap == "top_exact":
                return self.jex(u4) - L(u4)
            j, e = self.jfd(u4)
            return j - L(u4)
        N4 = T("e_toprung", _top)
        chk("N4 (top rung)", N4)

        # fixed part F and e_est
        w4 = W4_CONST if c.get("w4", "const") == "const" else None
        F = T("f_F", lambda: Fpoly(L, dt, un, Nn, Nn1, Nd, N4, w4))
        evec = T("f_e_est", lambda: Eest_vec(L, dt, N4, w4))
        e_est = nrm(evec)
        chk("F", F, True)

        # preconditioner build
        prec = c.get("prec", "both")
        tau_cg = float(c.get("tau_cg", 1e-3)) if swap != "Mheat_tight" else 1e-10

        def _build():
            mh = S8.mheat_class(c)(ops, un, dt, tau_cg) if prec in ("both", "heat") else None
            mf = MFlow(ops, self.S, un, uP, dt) if prec in ("both", "flow") else None
            return mh, mf
        t0 = time.perf_counter()
        if Mprebuilt is not None:
            mh, mf = Mprebuilt
        else:
            mh, mf = _build()
            if mh is not None:
                sync((mh.dS, mh.er.D, mh.er.kf))
        tm["g_build"] = time.perf_counter() - t0
        self.mh, self.mf = mh, mf
        tA, tM, nA, nM = [0.0], [0.0], [0], [0]
        capture = []
        kry = {"outer": 0, "nA": 0, "nM": 0}                       # E7: Krylov-stage non-finite detection

        def kchk(what, key, x):
            # record-only: the E6b control flow (break on non-finite u/G/delta) is NOT changed by this check, so
            # the control runs exactly the E6b/E6 decisions; the first Krylov-stage non-finite is logged separately
            if kry.get("first") is not None or bool(_isfin(x)):
                return
            d = {"phase": "Krylov %s (outer pass %d, call %d)" % (what, kry["outer"], kry[key]),
                 "finite": False, "first_nonfinite": first_nonfinite(x)}
            pdiag.append(d)
            kry["first"] = dict(d["first_nonfinite"], phase=d["phase"])

        def Jin(v):                                      # the product inside A v
            if swap == "A_exact":
                return self.jex(v)
            return self.jfd(v)[0]

        def A(v):
            t1 = time.perf_counter()
            if keep and len(capture) < 3:
                capture.append(v)
            out = sync(Apoly(L, dt, v, Jin(v)))
            tA[0] += time.perf_counter() - t1
            nA[0] += 1
            kry["nA"] += 1
            kchk("A v", "nA", out)
            return out

        def Minv(v):
            t1 = time.perf_counter()
            z = v
            if mf is not None:
                z = mf.apply(z)
            if mh is not None:
                z = mh.apply(z)
            z = sync(z)
            tM[0] += time.perf_counter() - t1
            nM[0] += 1
            kry["nM"] += 1
            kchk("M^-1 v", "nM", z)
            return z

        def G(u, fu):
            return Gpoly(L, dt, u, fu, F)

        # chord iteration
        u, fu = uP, fP
        Gk = T("h_G0", lambda: G(u, fu))
        g0 = nrm(Gk)
        G0vec = Gk
        chk("G(u^0)", Gk)
        stop = c.get("stop", "rule")
        if stop == "tight":
            thr, which_thr = 1e-10 * g0, "tight_1e-10"
        elif stop == "rel1e-2":                                    # J9 S2: fixed relative reduction, e_est unused
            thr, which_thr = 1e-2 * g0, "rel1e-2*|G(u0)|"
        elif stop == "rel2e-2":                                    # J9-4: replaces rel1e-2 in tier 2
            thr, which_thr = 2e-2 * g0, "rel2e-2*|G(u0)|"
        elif stop == "rel1e-8":                                    # E7 T: fixed tight rule, e_est recorded only
            thr, which_thr = 1e-8 * g0, "rel1e-8*|G(u0)|"
        elif stop == "S0":                                         # E8 tight arm (instructions 0.5)
            s0 = S8.S0Rule(g0)
            thr, which_thr = s0.rel * g0, "S0: max(1e-6*|G0|, 10*floor)"
        elif stop != "rule":
            raise ValueError("stop %r" % stop)
        else:
            a, b = float(c.get("eta", 0.1)) * e_est, 0.1 * g0
            thr, which_thr = (a, "eta*e_est") if a <= b else (b, "0.1*|G(u0)|")
        cap = int(c.get("outer_cap", 10))
        w = nrm.w
        outer, Gn, dnorms, lin = [], [g0], [], []
        delta1 = None
        status, fired = "not_converged", "cap_hit"
        if nonfin[0] is not None or not np.isfinite(g0):     # non-finite before the solve: record, do not iterate
            cap = 0
            status, fired = "nonfinite", "nonfinite_before_solve"
        n_refresh = 0
        for k in range(cap):
            kry["outer"] = k + 1
            if c.get("chord_refresh") == "every" and k > 0:          # E8 decide2 (blast): A at the current iterate
                self.uP, self.fP, self.uPn = u, fu, f_(_n2(u))
                n_refresh += 1
            mh_log0 = len(mh.log) if mh is not None else 0
            tA0, tM0 = tA[0], tM[0]
            t0 = time.perf_counter()
            xs, orec = C.K4.fgmres(lambda x: A(x / w) * w, lambda y: Minv(y / w) * w, Gk * w,
                                   restart=int(c.get("restart", 10)), tol=float(c.get("tau_in", 1e-2)),
                                   maxiter=int(c.get("inner_cap", 100)), wall_limit_s=C.OUTER_WALL, warmup=False)
            d = sync(xs / w)
            wall = time.perf_counter() - t0
            tm["i_solve"] = tm.get("i_solve", 0.0) + wall
            dA, dM = tA[0] - tA0, tM[0] - tM0
            if k == 0:
                delta1 = d
            u1, f1 = T("j_update_f", lambda: (lambda uu: (uu, self.f(uu)))(u + d))
            G1 = T("k_G", lambda: G(u1, f1))
            g1 = nrm(G1)
            chk("u^%d" % (k + 1), u1, True)
            chk("f(u^%d)" % (k + 1), f1)
            chk("delta_%d" % (k + 1), d)
            chk("residual G(u^%d)" % (k + 1), G1)
            # diagnostics (outside the timers)
            jd = self.jfd(d)[0] if bool(_isfin(d)) else None
            df = f1 - fu
            lin_err = (nrm(df - jd) / nrm(df)) if (jd is not None and nrm(df) > 0) else None
            lin.append(lin_err)
            dnorms.append(nrm(d))
            Gn.append(g1)
            outer.append({"k": k + 1, "fgmres_its": orec.get("its"), "fgmres_restarts": orec.get("restarts"),
                          "fgmres_status": orec.get("status"), "fgmres_cap_hit": orec.get("status") == "not_converged"
                          and (orec.get("its") or 0) >= int(c.get("inner_cap", 100)),
                          "fgmres_true_final": orec.get("true_final_residual"), "fgmres_history": orec.get("history"),
                          "fgmres_true_residuals": orec.get("true_residuals"), "n_A": orec.get("n_operator_applications"),
                          "n_Minv": orec.get("n_precond_applications"), "wall_s": wall, "A_s": dA, "Minv_s": dM,
                          "book_s": wall - dA - dM, "cg_its": ([r for r in mh.log[mh_log0:]] if mh is not None else None),
                          "G_norm": g1, "ratio": g1 / Gn[-2] if Gn[-2] > 0 else None, "delta_norm": dnorms[-1],
                          "lin_err": lin_err, "G_over_G0": (g1 / g0) if g0 > 0 else None, "e_est": e_est,
                          "threshold": thr, "threshold_kind": which_thr})
            u, fu, Gk = u1, f1, G1
            if not bool(_isfin(u1)) or not np.isfinite(g1) or nonfin[0] is not None:
                status, fired = "nonfinite", "nonfinite"
                break
            if stop == "S0":
                st0, kind0, thr = s0.update(g1)
                outer[-1]["threshold"] = thr
                outer[-1]["S0_floor"] = s0.floor
                if st0:
                    status, fired = "ok", kind0
                    break
            elif g1 <= thr:
                status, fired = "ok", which_thr
                break
        un_next, fn_next = u, fu
        # diagnostics on the accepted step (outside the timers)
        Fterms = None
        if phase_diag and nonfin[0] is None:
            Fterms = {"dt2_Wd_Ndot": nrm(dt ** 2 * horner(L, [x * Nd for x in W.WD], dt)), "w4": c.get("w4", "const"),
                      "dt5_W4_N4": e_est,
                      "P_un": nrm(horner(L, [x * un for x in W.PCO], dt)),
                      "dt_Wn_Nn": nrm(dt * horner(L, [x * Nn for x in W.WN], dt)),
                      "dt_Wnm1_Nnm1": nrm(dt * horner(L, [x * Nn1 for x in W.WNM1], dt)),
                      "F_total": nrm(F)}
            Fterms["G_u0_minus_E_u0"] = nrm(horner(L, [x * uP for x in W.ECO], dt))
            Fterms["G_u0_dt_Wnp1_N"] = nrm(dt * horner(L, [x * NP for x in W.WNP1], dt))
            Fterms["roundoff_floor_10eps_sum"] = 10.0 * EPS * (Fterms["dt2_Wd_Ndot"] + e_est + Fterms["P_un"] +
                                                               Fterms["dt_Wn_Nn"] + Fterms["dt_Wnm1_Nnm1"])
        t_step = sum(v for kk, v in tm.items())
        info = {"status": status, "stop_fired": fired, "threshold": thr, "threshold_kind": which_thr,
                "outer_cap": cap, "cap_bound": bool(fired == "cap_hit" and len(outer) == cap and cap > 0),
                "m_outer": len(outer), "G_norms": Gn, "outer": outer, "e_est": e_est, "G0": g0,
                "dist_uP": nrm(un_next - uP), "delta_norms": dnorms, "lin_err": lin, "F_terms": Fterms,
                "phase_diag": pdiag, "first_nonfinite": nonfin[0], "first_nonfinite_krylov": kry.get("first"),
                "first_nonfinite_any": next((dict(d.get("first_nonfinite") or {}, phase=d["phase"]) for d in pdiag
                                             if d.get("finite") is False), None), "phases_s": tm, "t_step_s": t_step,
                "n_f": self.nf, "n_L": L.n, "n_A": nA[0], "n_Minv": nM[0], "n_exact_jvp": self.nJ,
                "A_s": tA[0], "Minv_s": tM[0], "norm_scales": nrm.scales, "norm_zero_fields": nrm.zero_fields,
                "eps_slope_abs": getattr(self, "eps_slope_abs", None),
                "flow_factor_bytes": mf.factor_bytes if mf is not None else None,
                "flow_build_times": mf.times if mf is not None else None,
                "heat_cg_log_build": None, "pred": dict(self.pred_info, kind=pred_kind)}
        info.update(S8.cap_flags(info, c, s0 if stop == "S0" else None))                # E8
        info["n_Lk"] = S8.lk_count(mh, self.pred_info)
        info["chord_refresh"] = c.get("chord_refresh", "none")
        info["n_refresh"] = n_refresh
        info["prec_heat"] = c.get("prec_heat", "cg1e-3")
        info["n_L_exact_prec"] = int(getattr(mh, "n_Lx", 0)) if mh is not None else 0
        info["n_L"] = info["n_L"] + info["n_L_exact_prec"]
        if nonfin[0] is None and bool(_isfin(un_next)):
            info["phys_u_next"] = phys(un_next, self.g, self.R)
        internals = None
        if keep:
            internals = {"uP": uP, "fP": fP, "NP": NP, "Nn": Nn, "Nn1": Nn1, "Nd": Nd, "N2": N2, "N3": N3, "u2": u2,
                         "u3": u3, "u4": u4, "N4": N4, "F": F, "G0": G0vec, "Mh": mh, "Mf": mf, "evec": evec, "delta1": delta1, "krylov3": capture,
                         "L": L, "norm": nrm}
        return un_next, fn_next, info, internals
