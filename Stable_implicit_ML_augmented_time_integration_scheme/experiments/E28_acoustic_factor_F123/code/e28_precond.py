"""E28 shared library (owner: stream T1).  Other streams IMPORT this module read-only; the API below is kept stable.

Everything float64 / complex128; no positivity clipping anywhere.  Weights ONLY via code/e28_weights.py
(WeightSet.from_env(); env E28_WEIGHTS=<json> selects another set, unset = option B).  Base code imported READ-ONLY:
E13 PART_E (euler1dh: linear-weight / WENO5-Z Euler + heat; lac1d: D6, heat stencil; problems: E13 states),
E18 stepA (cell_jacobians, flux_ad, E1Rule1D), E13 c4_step (production Norm).  No other study folder is written.

=====================================================================================================================
API SUMMARY
---------------------------------------------------------------------------------------------------------------------
ws = get_ws()                                   WeightSet.from_env(); ws.name goes into every result file.

States (E13 PART_E 1D setup: periodic [0,1), N = 128, dx = 1/128, gas gamma = 5/3, R = 0.6, kappa = kap0 T^3)
  STATE_NAMES                                   tuple of the 9 T1/T2 state names (see describe_state / STATE_DOC)
  st = build_state(name, N=128)                 dict: name, desc, U0 (3,N), dx, kap0, heat_ratio, mach, smax
                                                (= max(|u|+c) at U0), h_ac, h_heat, h_rk3, lambda_heat_max, tau_in
                                                (production: 3e-2 at rest, 3e-3 flowing), moving (bool)
  dt = dt_of_cfl(st, cfl)                       acoustic CFL convention: dt = cfl * dx / max(|u| + c)
  un1, un, nf = start_pair(st, dt)              u_{n-1} = U0, u_n = SSP-RK3 (linear-weight f) over dt in substeps
                                                <= h_rk3/2 (as E13/E18 rk3_sub); nf = f-calls spent.
  f_lin(U, dx, kap0)                            the linear-weight f (omega_k = d_k = 1/10, 6/10, 3/10; euler1dh.linear5_left
                                                inside the char-primitive reconstruction, HLLC flux) + heat (energy row).

Step object (one implicit-slope step at u_n, everything the inner solve and a march need)
  s = Step28(un, un1, fn, fn1, dt, dx, kap0, ws, cfg=None, un2=None, fn2=None)
     s.f(u)          counted linear-weight f            s.L(v)    exact heat Jacobian at u_n (counted 'Lx')
     s.A(v)          chord on FD products of the linear-weight f at u_n, c = 1e-7 (production A8 algebra, ws coefficients)
     s.Adense()      the chord as a dense 3N x 3N matrix from the DENSE linear-weight Jacobian (labelled check)
     s.norm, s.w     production norm (per-field max of u_n, RMS) and its weights (Krylov runs in scaled variables)
     s.first_residual() -> (G0, uP, F)   predictor (exact-L SBDF2, tau_P 1e-3) and the step's first residual G0
     s.make_prec(form, **opts) -> Precond   (see below)
     s.inner_solve(prec, tau, cap=100, b=None, true_check=None (monitor by default)) -> (delta, rec)   ONE GCRO(10) solve of A delta = G0 (kept space
                     empty at start = production pass 1), rec has 'its', 'status', 'ritz', 'harm_ritz', timings.
     s.run(prec_form, prec_opts, wall_limit=None) -> (u, fu, info)   the full guarded-E1 step (march use): predictor,
                     GCRO(10) passes with the kept space carried across the step's passes (reuse item 2 OFF: every
                     pass right side is the true G), E1 may accept only if |G_k| <= 1e-3 |G0| (E25 guard), ruled
                     fail-safe, caps 10 passes / 100 inner.
     s.cnt           counters: f, Lx, Sh (heat CG matvecs), heat_fac (heat factor applies), H (heat-block applies),
                     shift (complex shifted solves), S (scalar shifted-operator matvecs), Bmv (L_ac matvecs),
                     Alin (A_lin matvecs inside F3), lu_c (complex sparse LU solves; F2-direct / fallbacks), Minv
     s.tim           wall seconds per component (perf_counter): f, Lx, heat, shift, alin, Minv, A

Preconditioners  prec = s.make_prec(form, ac=None, order='spec', k=2, base='F1', scalar='cocg', tau_S=1e-3,
                                    tau_cg=1e-3, f2_route='auto')
  form 'H'    heat-only kappa' 6c (E18 stepA 'l6c'): one factor per pole of E (option B: five (I - gamma dt L)),
              each = frozen-kappa energy-row Jacobi-CG (tau_cg) + ONE exact-L Richardson correction; rho, m pass.
              kap0 = 0: H = identity (E(0) = I; nothing counted).
  form 'F1'   mu(B)^-1 [H^-1 r]; B = dt L_ac at rest, heat-consistent (ac='hc': w = s/(1+s), s = dt |diag L_EE|).
  form 'F2'   same, L_ac Doppler-aware (ac='dop'): the T6 stream's definition (t6_f2_elim.build_lac 'F2': the at-rest
              heat-consistent Ahat0 boosted to the local velocity, T(u)^-1 (Ahat0 + u I) T(u); reduces to F1 at u = 0
              and to the exact Euler flux Jacobian at w = 0).  NOT E18's 'dop' (whose isothermal energy row differs).
  form 'F3'   k inner GMRES iterations (x0 = 0, right-preconditioned by base='F1'|'F2', scaled variables) on
              A_lin = E(X) - EW_{n+1}(X) B - EW_d(X) B (X + B), X = dt L (exact heat), B as in the base.  VARIABLE
              preconditioner: the outer GCRO is flexible (stores Z), as required.
  F3 option alin_ac='ad'|'dop_ad' (coordinator ruling): the ADIABATIC B (w = 0) inside A_lin only, label
              "F3ad[...]-k-..." (heat enters only through X); the inner preconditioner is unchanged.
  B_fn=callable(step) -> sparse 3N x 3N B (= dt L_ac): pluggable acoustic operator (T7 hook) for F1/F2 and F3 bases;
              mu^-1 then by the two shifted solves with exact sparse complex LU (label "-userB[direct]"); F3's A_lin uses
              that B unless alin_ac is given.  Default None = existing behaviour unchanged.
  form 'ALIN' A_lin^-1 by dense LU (labelled VERIFICATION reference = F3 with k -> infinity; not 3D-portable).
  controls (T2): ac='ad' (pure adiabatic, w = 0), ac='iso' (pure isothermal, w = 1), Doppler versions 'dop_ad',
              'dop_iso'; order='rev' (mu^-1 applied BEFORE the heat block).
  mu^-1 is ALWAYS the two complex-shifted solves combined by partial fractions over r1,2 = ws.mu_roots:
              mu(B)^-1 q = [(B - r1)^-1 q - (B - r2)^-1 q] / (a2 (r1 - r2)).
     F1 kinds ('hc','ad','iso'): each shifted solve eliminated to ONE complex scalar equation on the momentum
              (E18 mu_shift1d port): S m = rhs, S = I - g^2 D(alpha D + beta D eta), g = dt/r; scalar solver
              scalar='cocg' (Jacobi COCG to tau_S; breakdown -> sparse LU of S, counted 'lu_c', flagged) or 'lu'.
     F2 kinds ('dop',...): f2_route='t6' = T6's elimination (Schur complement on m, nested advection-shift P^-1,
              scalar GMRES to tau_S; scalar='lu' -> T6 direct); 'direct' = exact sparse complex LU of (B - r I) (3N x 3N),
              labelled "F2-direct"; 'auto' (default) = t6 once "T6 F2 ELIM READY" is in the LOG, else direct.
  prec.apply(v) -> z (physical variables); prec.label (string for result files).

Krylov
  GCRO(As, Ms, restart=10, tol, maxnew=100, cap_pairs=200).solve(b, kept) -> (delta, r, rec)  numpy port of the
              production E10 GCRO (de Sturler / Parks et al. 2006 without truncation): kept space (U, C), A U = C,
              C orthonormal; every cycle appended; cycle-end residual explicit r - V Hbar y; flexible (Z stored).
              rec['ritz'] / rec['harm_ritz'] = Ritz / harmonic Ritz values of each cycle's Hessenberg (deflated
              operator (I - CC^T) A M^-1); rec['its'] = new vectors (= production inner iterations).
  Kept()                                         the kept space object (per step; carried across the step's passes).
  arnoldi_ritz(As, Ms, b, m=40)                  plain m-step Arnoldi of A M^-1 from b: (ritz, harm_ritz) for extremes.
  dense_op(op, n, shape)                         dense matrix of a linear operator by unit vectors.

Costs
  unit_costs(st, dt)                             measured wall of one f, Lx, Sh, S (complex scalar) matvec, F2-direct
                                                 LU solve, B matvec, by repetition (median) -> dict (seconds and f units).
=====================================================================================================================
"""
import math
import os
import sys
import time

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
E28 = os.path.dirname(HERE)
EXP = os.path.dirname(E28)
sys.path.insert(0, HERE)
import e28_weights as EW  # noqa: E402

_E18C = os.path.join(EXP, "E18_candidate_A_acoustic_factor", "code")
if _E18C not in sys.path:
    sys.path.append(_E18C)
import stepA as SA  # noqa: E402  (read-only: cell_jacobians, flux_ad, E1Rule1D; also puts E13 code on sys.path)

EH, LA, CS = SA.EH, SA.LA, SA.CS
_E13E = os.path.join(SA.E13C, "E")
if _E13E not in sys.path:
    sys.path.append(_E13E)
import problems as PB  # noqa: E402  (read-only)

GAS_GAMMA = EH.GAM
TRUE_CHECK_MODE = os.environ.get("E28_TRUE_CHECK", "monitor")   # "monitor" (default from 2026-10-10) | "restart" | "off"
MU_MODE = os.environ.get("E28_MU_MODE", "one")   # "one" (default from 2026-10-10) | "two" (pre-switch tables)
EPS_C = 1e-7                       # production FD slope constant
RECON_LIN = EH.linear5_left
GUARD_C = 1e-3                     # E25 amended guard: E1 accepts only if |G_k| <= 1e-3 |G0|
PROD = {"tau_P": 1e-3, "tau_cg_pred": 1e-3, "tau_cg": 1e-3, "inner_cap": 100, "outer_cap": 10, "restart": 10,
        "cg_maxit": 3000, "pred_maxit": 3000}


def get_ws():
    return EW.WeightSet.from_env()


def f_lin(U, dx, kap0):
    return EH.f_full(U, dx, kap0, recon=RECON_LIN)


# ===================================================================================================== states
STATE_NAMES = ("wave_rest_h0", "wave_rest_h30", "wave_rest_h1000", "spot_rest_h30",
               "wave_m03_h0", "wave_m03_h30", "wave_m07_h0", "wave_m07_h30", "spot_m03_h30")
STATE_DOC = {
    "wave_rest_h0": "smooth right-going sound wave in gas at rest (rho=1, p=0.6, c=1), amplitude 1e-2, 32 cells per "
                    "wavelength (E18 'wave2'), no heat conduction (kap0 = 0)",
    "wave_rest_h30": "the same wave at rest with uniform heat conduction, heat ratio h_ac/h_heat = 30 (E13 convention)",
    "wave_rest_h1000": "the same wave at rest, heat ratio 1000",
    "spot_rest_h30": "entropy (density) spot rho = 1 + 0.2 exp(-((x-0.5)/0.05)^2), p = 0.6, gas AT REST (u = 0), "
                     "heat ratio 30 (E13 'spot' with the flow removed)",
    "wave_m03_h0": "the smooth wave carried by a uniform Mach-0.3 flow (u = 0.3; E18 'wave2m'), no heat",
    "wave_m03_h30": "the Mach-0.3 flowing wave with heat ratio 30",
    "wave_m07_h0": "the smooth wave carried by a uniform Mach-0.7 flow (u = 0.7), no heat",
    "wave_m07_h30": "the Mach-0.7 flowing wave with heat ratio 30",
    "spot_m03_h30": "heated MOVING spot: E13 'spot' (density spot advected at u = 0.3, Mach 0.3), heat ratio 30",
}


def describe_state(name):
    return STATE_DOC[name]


def _kap0_for_ratio(U, dx, ratio):
    if ratio == 0:
        return 0.0
    lm1 = PB.heat_lmax(U, dx, 1.0)               # heat eigenvalue is linear in kap0
    h_ac = 0.9 * dx / PB.smax(U)
    return float(0.9 * 2.51 * ratio / (h_ac * lm1))


def build_state(name, N=128):
    kind, flow, heat = name.split("_")
    ratio = float(heat[1:])
    mach = {"rest": 0.0, "m03": 0.3, "m07": 0.7}[flow]
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    d = np.minimum(np.abs(x - 0.5), 1 - np.abs(x - 0.5))
    if kind == "wave":
        k = 2 * np.pi * (N // 32)
        ph = np.cos(k * x)
        a, c0 = 1e-2, 1.0
        U = EH.cons(1.0 + a * ph, mach + a * c0 * ph, 0.6 + a * c0 * c0 * ph)
    elif kind == "spot":
        U = EH.cons(1 + 0.2 * np.exp(-(d / 0.05) ** 2), mach * np.ones(N), 0.6 * np.ones(N))
    else:
        raise ValueError(name)
    kap0 = _kap0_for_ratio(U, dx, ratio)
    h_ac, h_heat, h_rk3, lm = PB.steps(U, dx, kap0)
    return {"name": name, "desc": STATE_DOC[name], "N": N, "dx": dx, "U0": U, "kap0": kap0, "heat_ratio": ratio,
            "mach": mach, "moving": mach > 0, "smax": PB.smax(U), "h_ac": h_ac, "h_heat": h_heat, "h_rk3": h_rk3,
            "lambda_heat_max": lm, "tau_in": 3e-3 if mach > 0 else 3e-2}


def dt_of_cfl(st, cfl):
    return float(cfl) * st["dx"] / st["smax"]


def rk3_lin(U, dt, dx, kap0):
    u1 = U + dt * f_lin(U, dx, kap0)
    u2 = 0.75 * U + 0.25 * (u1 + dt * f_lin(u1, dx, kap0))
    return U / 3.0 + 2.0 / 3.0 * (u2 + dt * f_lin(u2, dx, kap0))


def start_pair(st, dt):
    """u_{n-1} = U0; u_n = SSP-RK3 (linear-weight f) over dt in ns = ceil(dt / (h_rk3/2)) substeps (E13/E18 rk3_sub)."""
    ns = max(1, int(np.ceil(dt / (0.5 * st["h_rk3"]))))
    u = st["U0"].copy()
    for _ in range(ns):
        u = rk3_lin(u, dt / ns, st["dx"], st["kap0"])
    return st["U0"].copy(), u, 3 * ns


# ===================================================================================================== step algebra
def _c(cs, k):
    return cs[k] if k < len(cs) else 0.0


def horner(L, vecs, dt):
    acc = vecs[-1]
    for v in vecs[-2::-1]:
        acc = v + dt * L(acc)
    return acc


def F8w(ws, L, dt, un, Nn, Nn1):
    n = max(len(ws.P), len(ws.Wn), len(ws.Wnm1))
    return horner(L, [_c(ws.P, k) * un + dt * _c(ws.Wn, k) * Nn + dt * _c(ws.Wnm1, k) * Nn1 for k in range(n)], dt)


def Lhs8w(ws, L, dt, u, Nu, Ndu):
    n = max(len(ws.E), len(ws.Wnp1), len(ws.Wd))
    return horner(L, [_c(ws.E, k) * u - dt * _c(ws.Wnp1, k) * Nu - dt ** 2 * _c(ws.Wd, k) * Ndu for k in range(n)], dt)


def A8w(ws, L, dt, v, Jv, JJv):
    h1 = Jv - L(v)
    h2 = JJv - L(Jv)
    n = max(len(ws.E), len(ws.Wnp1), len(ws.Wd))
    return horner(L, [_c(ws.E, k) * v - dt * _c(ws.Wnp1, k) * h1 - dt ** 2 * _c(ws.Wd, k) * h2 for k in range(n)], dt)


def heat_factor_shifts(ws, dt):
    """g_j of the heat factors (I - g_j L): repeated pole -> [gamma dt]*5; distinct poles p_j -> dt / p_j."""
    if ws.gamma is not None:
        return [ws.gamma * dt] * (len(ws.E) - 1)
    return [dt / p for p in ws.poles]


# ===================================================================================================== acoustic operators
def lac_coeffs(un, dt, dx, kap0, kf, kind):
    """Cellwise blend and coefficients of L_ac at u_n.  s = dt |diag L_EE| (frozen-kappa heat stencil diagonal / D_cv),
    w = s/(1+s) ('hc'), 0 ('ad'), 1 ('iso'); alpha = w cT^2, beta = (1-w)(gamma-1), eta = (1-w) h + w e."""
    N = un.shape[1]
    rho, u, p = EH.prim(un)
    base = kind.replace("dop_", "").replace("dop", "hc")
    if base == "hc":
        s = dt * np.abs(LA.diagLk(kf, dx) / (rho * EH.CV)) if kap0 > 0 else np.zeros(N)
        w = s / (1.0 + s)
    elif base == "ad":
        w = np.zeros(N)
    elif base == "iso":
        w = np.ones(N)
    else:
        raise ValueError(kind)
    g = GAS_GAMMA
    cT2, e, h = p / rho, p / ((g - 1) * rho), g * p / ((g - 1) * rho)
    return {"w": w, "al": w * cT2, "be": (1 - w) * (g - 1), "et": (1 - w) * h + w * e, "cT2": cT2, "e": e, "h": h,
            "u": u, "kind": kind, "doppler": kind.startswith("dop")}


def lac_matrix(un, dx, co):
    """Sparse 3N x 3N L_ac (E18 stepA.Lac_matrix logic, for the given coefficient object)."""
    N = un.shape[1]
    Dm = LA.D6mat(N, dx)
    Z = sp.csr_matrix((N, N))
    if not co["doppler"]:
        L = sp.bmat([[Z, -Dm, Z], [-Dm @ sp.diags(co["al"]), Z, -Dm @ sp.diags(co["be"])],
                     [Z, -Dm @ sp.diags(co["et"]), Z]])
    else:                                   # E18 'dop' operator (kept for reference only; F2 uses T6's definition)
        w, u, cT2, e = co["w"], co["u"], co["cT2"], co["e"]
        A_ad = SA.cell_jacobians(un, SA.flux_ad)
        A_iso = np.zeros((N, 3, 3))
        A_iso[:, 0, 1] = 1.0
        A_iso[:, 1, 0] = -u * u + cT2
        A_iso[:, 1, 1] = 2 * u
        A_iso[:, 2, 0] = -u ** 3
        A_iso[:, 2, 1] = e + 1.5 * u * u + cT2
        Ah = (1 - w)[:, None, None] * A_ad + w[:, None, None] * A_iso
        L = sp.bmat([[-Dm @ sp.diags(Ah[:, a, b]) for b in range(3)] for a in range(3)])
    return L.tocsr()


class ShiftedElim:
    """(B - r I) v = p, B = dt L_ac (at-rest kinds), eliminated to ONE complex scalar equation on the momentum
    (E18 mu_shift1d.Shifted, ported):  S m = rhs, S = I - g^2 D(alpha D + beta D eta), g = dt/r,
    rhs = -p_m/r + (dt/r^2) D(alpha p_rho + beta p_E);  drho = -(p_rho + dt D m)/r, dE = -(p_E + dt D(eta m))/r."""

    def __init__(self, co, dx, dt, r, cnt):
        self.al, self.be, self.et = co["al"], co["be"], co["et"]
        self.dx, self.dt, self.r = dx, dt, complex(r)
        self.g = dt / self.r
        self.N = self.al.size
        self.cnt = cnt
        s_a = np.zeros(self.N)
        s_b = np.zeros(self.N)
        for k, c in enumerate(LA.C6, start=1):
            s_a += (c / dx) ** 2 * (np.roll(self.al, -k) + np.roll(self.al, k))
            s_b += (c / dx) ** 2 * (np.roll(self.be, -k) + np.roll(self.be, k))
        self.diag = 1.0 + self.g ** 2 * (s_a + self.et * s_b)
        self._lu = None

    def D(self, v):
        return LA.D6(v, self.dx)

    def S(self, m):
        self.cnt["S"] += 1
        return m - self.g ** 2 * self.D(self.al * self.D(m) + self.be * self.D(self.et * m))

    def Smat(self):
        Dm = LA.D6mat(self.N, self.dx).astype(complex)
        return (sp.identity(self.N, dtype=complex) - self.g ** 2 * (Dm @ (sp.diags(self.al) @ Dm + sp.diags(self.be) @ Dm
                                                                          @ sp.diags(self.et)))).tocsc()

    def rhs(self, p):
        return -p[1] / self.r + (self.dt / self.r ** 2) * self.D(self.al * p[0] + self.be * p[2])

    def back(self, p, m):
        drho = -(p[0] + self.dt * self.D(m)) / self.r
        dE = -(p[2] + self.dt * self.D(self.et * m)) / self.r
        return np.stack([drho, m, dE])

    def solve_lu(self, b):
        if self._lu is None:
            self._lu = spla.splu(self.Smat())
        self.cnt["lu_c"] += 1
        return self._lu.solve(b)

    def solve_cocg(self, b, tol, maxit=2000):
        d = self.diag
        x = np.zeros_like(b)
        r = b.copy()
        z = r / d
        p = z.copy()
        rz = r @ z
        bn = np.linalg.norm(b)
        its = 0
        if bn == 0:
            return x, 0
        while its < maxit and np.linalg.norm(r) > tol * bn:
            q = self.S(p)
            its += 1
            pq = p @ q
            if abs(pq) < 1e-300 or not np.isfinite(pq) or abs(rz) < 1e-300:
                return x, -its
            al = rz / pq
            x = x + al * p
            r = r - al * q
            z = r / d
            rz2 = r @ z
            p = z + (rz2 / rz) * p
            rz = rz2
        return x, its

    def solve(self, p, scalar, tol):
        b = self.rhs(p)
        if scalar == "lu":
            m, its = self.solve_lu(b), 0
        else:
            m, its = self.solve_cocg(b, tol)
            if its < 0 or not np.all(np.isfinite(m)):
                self.cnt["cocg_breakdown"] = self.cnt.get("cocg_breakdown", 0) + 1
                m = self.solve_lu(b)
        self.cnt["shift"] += 1
        return self.back(p, m), abs(its)


class ShiftedDirect:
    """F2-direct: exact sparse complex LU of (B - r I), 3N x 3N (labelled reference route until T6's elimination)."""

    def __init__(self, Bm, r, cnt):
        n = Bm.shape[0]
        self.lu = spla.splu((Bm.astype(complex) - complex(r) * sp.identity(n, dtype=complex, format="csc")).tocsc())
        self.cnt = cnt
        self.shape = None

    def solve(self, p, scalar=None, tol=None):
        self.cnt["shift"] += 1
        self.cnt["lu_c"] += 1
        return self.lu.solve(p.ravel().astype(complex)).reshape(p.shape), 0


def _t6():
    """The T6 stream's module (single source of the F2 = Doppler-aware L_ac definition)."""
    import t6_f2_elim as T6  # noqa
    return T6


def t6_ready():
    """True once the T6 stream has posted 'T6 F2 ELIM READY' in the LOG (the gate for the t6 elimination route)."""
    try:
        return "T6 F2 ELIM READY" in open(os.path.join(E28, "LOG.md"), encoding="utf-8").read()
    except OSError:
        return False


class ShiftedT6:
    """F2 shifted solve by the T6 elimination (Schur complement on m with the nested advection-shift P^-1), one
    object per shift (P LU built once); scalar Krylov = T6 solve_shifted(inner='krylov', GMRES, tol)."""

    def __init__(self, T6, co, r, cnt, tol, inner="krylov"):
        self.T6, self.co, self.r, self.cnt, self.tol, self.inner = T6, co, r, cnt, tol, inner
        self.sh = T6._Shift(co, r)

    def solve(self, p, scalar=None, tol=None):
        x, info = self.T6.solve_shifted(self.co, self.r, p, inner=self.inner, tol=self.tol, shift_obj=self.sh)
        self.cnt["shift"] += 1
        self.cnt["S"] += info["n_S"]
        self.cnt["P_inv"] = self.cnt.get("P_inv", 0) + info["n_P"]
        return x, info["its"]


# ===================================================================================================== preconditioners
class Precond:
    def __init__(self, step, form, ac=None, order="spec", k=2, base="F1", scalar="cocg", tau_S=1e-3, tau_cg=None,
                 f2_route="auto", alin_ac=None, B_fn=None):
        self.alin_ac = alin_ac
        self.B_fn = B_fn
        self.s, self.form, self.order, self.k, self.base = step, form, order, int(k), base
        self.scalar, self.tau_S = scalar, float(tau_S)
        self.tau_cg = step.c["tau_cg"] if tau_cg is None else float(tau_cg)
        ws, dt = step.ws, step.dt
        self.ws = ws
        self.r1, self.r2 = ws.mu_roots
        self.pf = 1.0 / (ws.a2 * (self.r1 - self.r2))
        self.S_its = []
        self.n_apply, self.m_wall, self.m_cnt = 0, 0.0, {}       # top-level M^-1 applications: count, wall, counters
        self.f2_route_used = None
        self.inner = None
        if form in ("F1", "F2") and B_fn is not None:     # T7 hook: user-supplied B = dt L_ac (sparse 3N x 3N)
            self.ac = "user"
            t0 = time.perf_counter()
            self.Bm = sp.csr_matrix(B_fn(step))
            self.co = None
            self.sh = [ShiftedDirect(self.Bm, r, step.cnt) for r in (self.r1, self.r2)]
            self.f2_route_used = "user-direct"
            step.tim["build"] += time.perf_counter() - t0
        elif form in ("F1", "F2"):
            ac = ac or ("hc" if form == "F1" else "dop")
            self.ac = ac
            self._build_ac(ac, f2_route)
        elif form == "F3":
            self.inner = Precond(step, base, ac=ac, order=order, scalar=scalar, tau_S=tau_S, tau_cg=tau_cg,
                                 f2_route=f2_route, B_fn=B_fn)
            self.ac = self.inner.ac
            self.co, self.Bm = self.inner.co, self.inner.Bm
            if alin_ac is not None:                       # F3ad: a different B inside A_lin only (one named change)
                self.Bm = self._bmat_of(alin_ac)
        elif form == "ALIN":
            self.ac = ac or "hc"
            self.Bm = self._bmat_of(self.ac)
            self._build_alin_dense()
        elif form == "H":
            self.ac = None
        else:
            raise ValueError(form)
        self.label = self._label()

    def _label(self):
        lab = self._label0()
        if self.form != "F3":
            if self.scalar == "lu" and self.form in ("F1", "F2"):
                lab += "-exS"
            elif self.form in ("F1", "F2") or (self.form == "F1" and False):
                lab += "(S%g)" % self.tau_S
            if self.tau_cg < 1e-3:
                lab += "-exH(%g)" % self.tau_cg
        return lab

    def _label0(self):
        f = self.form
        if f == "H":
            return "H"
        if f in ("F1", "F2") and self.ac == "user":
            return f + "-userB[direct]"
        if f in ("F1", "F2"):
            lab = f + ("" if self.ac in ("hc", "dop") else "-" + self.ac) + ("-rev" if self.order == "rev" else "")
            if self.ac and self.ac.startswith("dop"):
                lab += "" if self.f2_route_used == "t6" else "[F2-direct]"
            return lab
        if f == "F3":
            if self.alin_ac is not None:
                return "F3ad[%s]-k%d-%s" % (self.alin_ac, self.k, self.inner.label)
            return "F3k%d-%s" % (self.k, self.inner.label)
        return "ALIN(denseLU,%s)" % self.ac

    def _build_ac(self, ac, f2_route):
        """At-rest kinds (hc/ad/iso): own coefficients + E18 mu_shift1d elimination.  Doppler kinds (dop, dop_ad,
        dop_iso): the operator is ALWAYS T6's F2 definition (t6_f2_elim.build_lac 'F2', Galilean-boosted Ahat; w
        heat-consistent / 0 / 1); the shifted solve is T6's elimination once T6 posted READY ('t6' route, also forced by
        f2_route='t6'), otherwise the exact sparse complex LU of (B - r I) ('direct', labelled F2-direct)."""
        s = self.s
        t0 = time.perf_counter()
        self.co = lac_coeffs(s.un, s.dt, s.dx, s.kap0, s.hj.kf, ac)
        self.w_mean = float(np.mean(self.co["w"]))
        if not self.co["doppler"]:
            self.Bm = (s.dt * lac_matrix(s.un, s.dx, self.co)).tocsr()
            self.sh = [ShiftedElim(self.co, s.dx, s.dt, r, s.cnt) for r in (self.r1, self.r2)]
            self.f2_route_used = "elim"
        else:
            T6 = _t6()
            wo = {"dop": None, "dop_ad": 0.0, "dop_iso": 1.0}[ac]
            self.t6co = T6.build_lac(s.un, s.dt, s.dx, "F2", self.ws, kap0=s.kap0, w=wo)
            self.w_mean = float(np.mean(self.t6co.w))
            self.Bm = T6.B_sparse(self.t6co).tocsr()
            use_t6 = f2_route == "t6" or (f2_route == "auto" and t6_ready())
            if use_t6:
                inner = "direct" if self.scalar == "lu" else "krylov"
                self.sh = [ShiftedT6(T6, self.t6co, r, s.cnt, self.tau_S, inner) for r in (self.r1, self.r2)]
                self.f2_route_used = "t6"
            else:
                self.sh = [ShiftedDirect(self.Bm, r, s.cnt) for r in (self.r1, self.r2)]
                self.f2_route_used = "direct"
        s.tim["build"] += time.perf_counter() - t0

    def _bmat_of(self, ac):
        """Sparse B = dt L_ac for a kind (at rest: own coefficients; Doppler kinds: T6's F2 definition)."""
        s = self.s
        if ac.startswith("dop"):
            T6 = _t6()
            wo = {"dop": None, "dop_ad": 0.0, "dop_iso": 1.0}[ac]
            return T6.B_sparse(T6.build_lac(s.un, s.dt, s.dx, "F2", self.ws, kap0=s.kap0, w=wo)).tocsr()
        return (s.dt * lac_matrix(s.un, s.dx, lac_coeffs(s.un, s.dt, s.dx, s.kap0, s.hj.kf, ac))).tocsr()

    def _build_alin_dense(self):
        s = self.s
        t0 = time.perf_counter()
        n = s.un.size
        X = s.dt * s.Ldense()
        Bd = self.Bm.toarray()
        ws = self.ws
        E, W1, Wd = (EW.polymat_asc(c, X, np.eye(n)) for c in (ws.E, ws.Wnp1, ws.Wd))
        self.Alin = E - W1 @ Bd - Wd @ Bd @ (X + Bd)
        self.alin_lu = sla.lu_factor(self.Alin)
        s.tim["build"] += time.perf_counter() - t0

    # ---------------------------------------------------------------- pieces
    def heat_inv(self, v):
        s = self.s
        if s.kap0 == 0.0:
            return v
        t0 = time.perf_counter()
        s.cnt["H"] += 1
        z = v
        for g in heat_factor_shifts(self.ws, s.dt):
            z = s.factor_6c(z, g, self.tau_cg)
        if np.iscomplexobj(z):
            z = np.real(z)
        s.tim["heat"] += time.perf_counter() - t0
        return z

    def mu_inv(self, q):
        """mu(B)^-1 q.  Default since 2026-10-10 (Sanaa's ruling, switched by the coordinator after the T2/T4 sweeps
        finished): ONE complex shifted solve, mu^-1 q = Im[(B - r1)^-1 q] / (a2 Im r1), valid for real B and real q
        (r2 = conj r1, so y2 = conj y1).  E28_MU_MODE=two restores the two-solve partial-fraction form used by every
        table written before the switch (labelled 'two-solve' there)."""
        s = self.s
        t0 = time.perf_counter()
        if MU_MODE == "one" and not np.iscomplexobj(q):
            r1 = self.r1
            y1, i1 = self.sh[0].solve(q.astype(complex), self.scalar, self.tau_S)
            self.S_its.append((i1, 0))
            out = np.imag(y1) / (self.ws.a2 * r1.imag)
            self.imag_ratio = 0.0
        else:
            qc = q.astype(complex)
            y1, i1 = self.sh[0].solve(qc, self.scalar, self.tau_S)
            y2, i2 = self.sh[1].solve(qc, self.scalar, self.tau_S)
            self.S_its.append((i1, i2))
            z = (y1 - y2) * self.pf
            self.imag_ratio = float(np.max(np.abs(z.imag)) / max(np.max(np.abs(z.real)), 1e-300))
            out = np.real(z)
        s.tim["shift"] += time.perf_counter() - t0
        return out

    def Bmv(self, v):
        self.s.cnt["Bmv"] += 1
        return (self.Bm @ v.ravel()).reshape(v.shape)

    def Alin_mv(self, v):
        """A_lin v = E(X) v - EW_{n+1}(X) B v - EW_d(X) B (X v + B v), matrix-free Horner, X = dt L."""
        s, ws = self.s, self.ws
        s.cnt["Alin"] += 1
        X = lambda y: s.dt * s.L(y)
        Bv = self.Bmv(v)
        t = self.Bmv(X(v) + Bv)
        return EW.polymat_asc(ws.E, X, v) - EW.polymat_asc(ws.Wnp1, X, Bv) - EW.polymat_asc(ws.Wd, X, t)

    def apply(self, v):
        s = self.s
        t0 = time.perf_counter()
        top = not s._in_minv
        if top:
            s._in_minv = True
            c0 = dict(s.cnt)
        s.cnt["Minv"] += 1
        f = self.form
        if f == "H":
            z = self.heat_inv(v)
        elif f in ("F1", "F2"):
            if self.order == "rev":
                z = self.heat_inv(self.mu_inv(v))
            else:
                z = self.mu_inv(self.heat_inv(v))
        elif f == "ALIN":
            z = sla.lu_solve(self.alin_lu, v.ravel()).reshape(v.shape)
        else:
            z = self._f3(v)
        dtw = time.perf_counter() - t0
        s.tim["Minv"] += dtw
        if top:
            s._in_minv = False
            self.n_apply += 1
            self.m_wall += dtw
            for kk in s.cnt:
                self.m_cnt[kk] = self.m_cnt.get(kk, 0) + s.cnt[kk] - c0.get(kk, 0)
        return z

    def _f3(self, v):
        """k GMRES iterations (x0 = 0) on A_lin z = v, right-preconditioned by the base form, in scaled variables."""
        s, w, k = self.s, self.s.w, self.k
        t0 = time.perf_counter()
        b = v * w
        bn = np.linalg.norm(b)
        if bn == 0:
            return np.zeros_like(v)
        V = [b / bn]
        Z = []
        H = np.zeros((k + 1, k))
        kk = 0
        for j in range(k):
            zj = self.inner.apply(V[j] / w) * w
            Z.append(zj)
            ta = time.perf_counter()
            q = self.Alin_mv(zj / w) * w
            s.tim["alin"] += time.perf_counter() - ta
            for i in range(j + 1):
                H[i, j] = np.vdot(V[i], q)
                q = q - H[i, j] * V[i]
            H[j + 1, j] = np.linalg.norm(q)
            kk = j + 1
            if H[j + 1, j] <= 1e-14 * bn:
                break
            V.append(q / H[j + 1, j])
        e1 = np.zeros(kk + 1)
        e1[0] = bn
        y, *_ = np.linalg.lstsq(H[:kk + 1, :kk], e1, rcond=None)
        x = sum(y[i] * Z[i] for i in range(kk))
        return x / w


# ===================================================================================================== GCRO(10)
class Kept:
    def __init__(self):
        self.U, self.C = [], []
        self.cap_hit = False

    @property
    def n(self):
        return len(self.C)


def _ritz_from_H(Hb, k):
    """Ritz (eig H_k) and harmonic Ritz (eig H_k + h^2 H_k^-H e_k e_k^T) of a (k+1) x k Hessenberg."""
    Hk = Hb[:k, :k]
    try:
        rz = np.linalg.eigvals(Hk)
    except np.linalg.LinAlgError:
        rz = np.array([])
    try:
        ek = np.zeros(k)
        ek[-1] = 1.0
        f = np.linalg.solve(Hk.conj().T, ek)
        hz = np.linalg.eigvals(Hk + (Hb[k, k - 1] ** 2) * np.outer(f, ek))
    except np.linalg.LinAlgError:
        hz = np.array([])
    return rz, hz


class GCRO:
    """GCRO(m) with kept-space deflation and recycling of every cycle (numpy port of the production E10 GCRO;
    reuse item 2 OFF lives in the caller: every pass right side is the true G).  As(z) -> A z, Ms(v) -> M^-1 v, both
    in the solve's scaled space.  tol relative to |b|; maxnew caps the NEW vectors of one solve (inner cap)."""

    def __init__(self, As, Ms, restart=10, tol=1e-3, maxnew=100, cap_pairs=200, true_check=None):
        # True-residual check at every convergence claim (1 extra A per claim).  Modes:
        #   "monitor" (DEFAULT since 2026-10-10, main-thread rule): compute and log |b - A delta|/|b|, count claims whose
        #             true residual exceeds 1.5 tol as 'false_claims', but do NOT restart (status stays 'ok').
        #   "restart" (= the old true_check=True): on mismatch continue from the true residual.
        #   "off"     (= the old true_check=False): no check.
        # None -> module default TRUE_CHECK_MODE (env E28_TRUE_CHECK).  Reason for the switch: lane O2 found the restart
        # harmless and useless on the 3D GPU production cells; T9 showed it can diverge in 1D (heated wave at rest, CFL 4).
        if true_check is None:
            true_check = TRUE_CHECK_MODE
        self.tc_mode = {True: "restart", False: "off"}.get(true_check, true_check)
        assert self.tc_mode in ("monitor", "restart", "off"), true_check
        self.true_check = self.tc_mode != "off"
        self.As, self.Ms = As, Ms
        self.m, self.tol, self.maxnew, self.cap_pairs = int(restart), float(tol), int(maxnew), int(cap_pairs)

    def solve(self, b, kept):
        m, tol = self.m, self.tol
        bn = float(np.linalg.norm(b))
        rec = {"bnorm": bn, "its": 0, "cycles": 0, "kept_at_start": kept.n, "status": None, "ritz": [],
               "harm_ritz": [], "est_hist": []}
        delta = np.zeros_like(b)
        r = b
        if kept.n:
            cb = np.array([np.vdot(c, b) for c in kept.C])
            delta = sum(cb[i] * kept.U[i] for i in range(kept.n))
            r = b - sum(cb[i] * kept.C[i] for i in range(kept.n))
        rn = float(np.linalg.norm(r))
        rec["proj_ratio"] = rn / bn if bn > 0 else None
        if bn == 0 or rn <= tol * bn:
            rec["status"] = "ok"
        elif not np.isfinite(rn):
            rec["status"] = "nonfinite"
        while rec["status"] is None:
            if rec["its"] >= self.maxnew:
                rec["status"] = "inner_cap"
                break
            rec["cycles"] += 1
            beta = rn
            V = [r / beta]
            Z = []
            nk = kept.n
            Hb = np.zeros((m + 1, m))
            Bm = np.zeros((nk, m))
            k = 0
            bad = False
            for j in range(m):
                if rec["its"] >= self.maxnew:
                    break
                z = self.Ms(V[j])
                Z.append(z)
                w = self.As(z)
                rec["its"] += 1
                for i in range(nk):
                    s_ = np.vdot(kept.C[i], w)
                    w = w - s_ * kept.C[i]
                    Bm[i, j] = s_
                for i in range(j + 1):
                    s_ = np.vdot(V[i], w)
                    w = w - s_ * V[i]
                    Hb[i, j] = s_
                hn = float(np.linalg.norm(w))
                Hb[j + 1, j] = hn
                k = j + 1
                if not (np.isfinite(hn) and np.all(np.isfinite(Hb[:k + 1, :k]))):
                    bad = True
                    break
                V.append(w / hn if hn > 0 else np.zeros_like(w))
                e1 = np.zeros(k + 1)
                e1[0] = beta
                y, *_ = np.linalg.lstsq(Hb[:k + 1, :k], e1, rcond=None)
                est = float(np.linalg.norm(e1 - Hb[:k + 1, :k] @ y))
                rec["est_hist"].append(est / bn)
                if hn == 0.0 or est <= tol * bn:
                    break
            if bad or k == 0:
                rec["status"] = "nonfinite" if bad else "inner_cap"
                break
            e1 = np.zeros(k + 1)
            e1[0] = beta
            y, *_ = np.linalg.lstsq(Hb[:k + 1, :k], e1, rcond=None)
            rz, hz = _ritz_from_H(Hb[:k + 1, :k], k)
            rec["ritz"].append(rz)
            rec["harm_ritz"].append(hz)
            delta = delta + sum(y[i] * Z[i] for i in range(k))
            if nk:
                By = Bm[:, :k] @ y
                delta = delta - sum(By[i] * kept.U[i] for i in range(nk))
            Hy = Hb[:k + 1, :k] @ y
            r = r - sum(Hy[i] * V[i] for i in range(k + 1))
            rn = float(np.linalg.norm(r))
            self._append(kept, V[:k + 1], Z, Hb[:k + 1, :k], Bm[:, :k], rec)
            if not np.isfinite(rn):
                rec["status"] = "nonfinite"
            elif rn <= tol * bn:
                rec["status"] = "ok"
                if self.true_check:
                    rt = b - self.As(delta)
                    rtn = float(np.linalg.norm(rt))
                    rec.setdefault("true_checks", []).append([rn / bn, rtn / bn])
                    if self.tc_mode == "monitor":
                        if not (rtn <= 1.5 * tol * bn):
                            rec["false_claims"] = rec.get("false_claims", 0) + 1
                    elif not (rtn <= tol * bn):
                        rec["status"] = None                  # false convergence: continue from the true residual
                        rec["true_restarts"] = rec.get("true_restarts", 0) + 1
                        r, rn = rt, rtn
        rec["final_rel"] = rn / bn if bn > 0 else None
        return delta, r, rec

    def _append(self, kept, V, Z, Hb, Bm, rec):
        k = Hb.shape[1]
        if kept.n + k > self.cap_pairs:
            kept.cap_hit = True
            return
        Q, R = np.linalg.qr(Hb)
        if not np.all(np.isfinite(R)) or np.min(np.abs(np.diag(R))) <= 1e-14 * np.max(np.abs(np.diag(R))):
            rec["append_skipped_singular"] = True
            return
        Ri = np.linalg.inv(R)
        nk = kept.n
        Zt = [Z[j] - sum(Bm[i, j] * kept.U[i] for i in range(nk)) if nk else Z[j] for j in range(k)]
        newC = [sum(Q[i, l_] * V[i] for i in range(k + 1)) for l_ in range(k)]
        newU = [sum(Ri[i, l_] * Zt[i] for i in range(k)) for l_ in range(k)]
        for l_ in range(k):                                       # re-orthogonalise (same transform on U)
            for i in range(nk):
                s_ = -np.vdot(kept.C[i], newC[l_])
                newC[l_] = newC[l_] + s_ * kept.C[i]
                newU[l_] = newU[l_] + s_ * kept.U[i]
            for i in range(l_):
                if newC[i] is None:
                    continue
                s_ = -np.vdot(newC[i], newC[l_])
                newC[l_] = newC[l_] + s_ * newC[i]
                newU[l_] = newU[l_] + s_ * newU[i]
            nn = float(np.linalg.norm(newC[l_]))
            if not (np.isfinite(nn) and nn > 1e-10):
                newC[l_] = newU[l_] = None
                continue
            newC[l_] = newC[l_] / nn
            newU[l_] = newU[l_] / nn
        for l_ in range(k):
            if newC[l_] is not None:
                kept.C.append(newC[l_])
                kept.U.append(newU[l_])


def arnoldi_ritz(As, Ms, b, m=40):
    """Plain m-step Arnoldi of A M^-1 from b (MGS); returns (ritz, harm_ritz, k)."""
    bn = np.linalg.norm(b)
    V = [b / bn]
    H = np.zeros((m + 1, m))
    k = 0
    for j in range(m):
        w = As(Ms(V[j]))
        for i in range(j + 1):
            H[i, j] = np.vdot(V[i], w)
            w = w - H[i, j] * V[i]
        H[j + 1, j] = np.linalg.norm(w)
        k = j + 1
        if not np.isfinite(H[j + 1, j]) or H[j + 1, j] <= 1e-13 * bn:
            break
        V.append(w / H[j + 1, j])
    rz, hz = _ritz_from_H(H[:k + 1, :k], k)
    return rz, hz, k


def dense_op(op, n, shape):
    Mx = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        Mx[:, j] = op(e.reshape(shape)).ravel()
    return Mx


def ritz_extremes(vals):
    v = np.concatenate([np.asarray(x).ravel() for x in vals]) if len(vals) else np.array([])
    v = v[np.isfinite(v)] if v.size else v
    if v.size == 0:
        return {"minRe": None, "maxabs": None, "n": 0}
    return {"minRe": float(v.real.min()), "maxabs": float(np.abs(v).max()), "maxRe": float(v.real.max()),
            "maxImag": float(np.abs(v.imag).max()), "n": int(v.size)}


# ===================================================================================================== guarded E1 rule
class E1Guard(SA.E1Rule1D):
    """E18 E1Rule1D (stop E1 with the ruled fail-safe) + the E25 amended guard: E1 accepts only if |G_k| <= 1e-3 |G0|;
    otherwise the ruled clauses decide (same logic as E27 E1Guard1D, re-implemented here without monkey-patching)."""

    def __init__(self, g0, e0):
        super().__init__(g0, e0)
        self.refusals = 0

    def update(self, g, d, e):
        st, kind = super().update(g, d, e)
        if kind == "E1" and not (math.isfinite(g) and g <= GUARD_C * self.g0):
            self.refusals += 1
            kind = None
            if g <= self.rel0 * self.g0:
                kind = "S0_rel1e-6"
            elif self.floor is not None:
                if self.floor <= self.FLOOR_MAX * self.g0:
                    if g <= self.fac * self.floor:
                        kind = "S0_floor_passes"
                else:
                    kind = "FAIL_floor_gt_1e-3"
                    self.failed = True
            self.log[-1]["clause"] = kind
            self.log[-1]["guard_refused"] = True
            st = kind is not None
        return st, kind


# ===================================================================================================== the step
CNT_KEYS = ("f", "Lx", "Sh", "heat_fac", "H", "shift", "S", "P_inv", "Bmv", "Alin", "lu_c", "Minv", "A", "LEE", "cocg_breakdown")
TIM_KEYS = ("f", "Lx", "heat", "shift", "alin", "Minv", "A", "build", "solve")


class Step28:
    def __init__(self, un, un1, fn, fn1, dt, dx, kap0, ws, cfg=None, un2=None, fn2=None):
        self.c = dict(PROD, **(cfg or {}))
        self.ws = ws
        self.un, self.un1, self.fn, self.fn1, self.un2, self.fn2 = un, un1, fn, fn1, un2, fn2
        self.dt, self.dx, self.kap0 = float(dt), float(dx), float(kap0)
        self.cnt = {k: 0 for k in CNT_KEYS}
        self.tim = {k: 0.0 for k in TIM_KEYS}
        self.hj = EH.HeatJac(un, dx, self.kap0)
        rho = un[0]
        self.Dcv = rho * EH.CV
        self.kf = self.hj.kf
        self.dK = LA.diagLk(self.kf, dx)
        self.norm = CS.Norm(un)
        self.w = self.norm.w
        self.unl2 = float(np.linalg.norm(un))
        self.cg_its = []
        self._in_minv = False

    # ---------------------------------------------------------------- operators
    def f(self, u):
        t0 = time.perf_counter()
        self.cnt["f"] += 1
        out = f_lin(u, self.dx, self.kap0)
        self.tim["f"] += time.perf_counter() - t0
        return out

    def L(self, v):
        t0 = time.perf_counter()
        self.cnt["Lx"] += 1
        if self.kap0 == 0.0:
            out = np.zeros_like(v)
        else:
            out = self.hj.apply(v)
        self.tim["Lx"] += time.perf_counter() - t0
        return out

    def Ldense(self):
        n = self.un.size
        return dense_op(lambda v: self.hj.apply(v) if self.kap0 > 0 else np.zeros_like(v), n, self.un.shape)

    def jfd_n(self, v):
        nv = np.linalg.norm(v)
        if nv == 0.0:
            return np.zeros_like(v)
        e = EPS_C * (1.0 + self.unl2) / nv
        return (self.f(self.un + e * v) - self.fn) / e

    def A(self, v):
        t0 = time.perf_counter()
        self.cnt["A"] += 1
        Jv = self.jfd_n(v)
        out = A8w(self.ws, self.L, self.dt, v, Jv, self.jfd_n(Jv))
        self.tim["A"] += time.perf_counter() - t0
        return out

    def Jdense(self, eps=1e-6):
        """Dense linear-weight Jacobian at u_n by CENTRAL FD columns (labelled check; not the production product)."""
        n = self.un.size
        Jm = np.zeros((n, n))
        sc = eps * (1.0 + self.unl2)
        for j in range(n):
            d = np.zeros(n)
            d[j] = sc
            dd = d.reshape(self.un.shape)
            Jm[:, j] = ((f_lin(self.un + dd, self.dx, self.kap0) - f_lin(self.un - dd, self.dx, self.kap0)) / (2 * sc)).ravel()
        return Jm

    def Adense(self):
        """Dense chord from the dense Jacobian (labelled check): E(X) - EW1(X) dt(J - L) - EWd(X) dt^2 (J - L) J."""
        n = self.un.size
        J = self.Jdense()
        Lm = self.Ldense()
        X = self.dt * Lm
        I = np.eye(n)
        E, W1, Wd = (EW.polymat_asc(c, X, I) for c in (self.ws.E, self.ws.Wnp1, self.ws.Wd))
        return E - self.dt * W1 @ (J - Lm) - self.dt ** 2 * Wd @ (J - Lm) @ J

    # ---------------------------------------------------------------- heat pieces (E13 stepE.cg_heat / E18 factor_6c)
    def cg_heat(self, b, g, tol):
        """Production energy-row Jacobi-CG on S y = D_cv y - g Lk y (frozen kappa); complex g -> the same recurrence
        without conjugation (COCG)."""
        D, kf, dx = self.Dcv, self.kf, self.dx

        def S(y):
            self.cnt["Sh"] += 1
            return D * y - g * LA.Lk(kf, y, dx)
        dS = D - g * self.dK
        y = np.zeros_like(b) + 0 * g
        bn = np.linalg.norm(b)
        r = b - S(y)
        z = r / dS
        p = z.copy()
        rz = r @ z
        rn = np.linalg.norm(r)
        k = 0
        while k < self.c["cg_maxit"] and rn > tol * bn and np.isfinite(rn):
            q = S(p)
            al = rz / (p @ q)
            y = y + al * p
            r = r - al * q
            z = r / dS
            rz2 = r @ z
            p = z + (rz2 / rz) * p
            rz = rz2
            rn = np.linalg.norm(r)
            k += 1
        self.cg_its.append(k)
        return y

    def factor_6c(self, r, g, tol):
        self.cnt["heat_fac"] += 1
        z = r.astype(np.result_type(r, g)).copy()
        z[2] = self.Dcv * self.cg_heat(r[2], g, tol)
        Fz = z.copy()
        Fz[2] = z[2] - g * self.L(z)[2] if not np.iscomplexobj(z) else z[2] - g * (self.L(z.real)[2] + 1j * self.L(z.imag)[2])
        corr = r - Fz
        z[2] = z[2] + self.Dcv * self.cg_heat(corr[2], g, tol)
        return z

    # ---------------------------------------------------------------- residual
    def predictor(self, Nn, Nn1):
        """Exact-L SBDF2 on the energy-row reduction (production 'er' predictor, E13 stepE.predictor)."""
        dt = self.dt
        b = (2.0 / 3.0) * (2.0 * self.un - 0.5 * self.un1 + dt * (2.0 * Nn - Nn1))
        if self.kap0 == 0.0:
            return b, {"fgmres_its": 0, "status": "ok"}
        g = (2.0 / 3.0) * dt
        rhsE = b[2] + g * self.hj.coupling(b)
        self.cnt["LEE"] += 1

        def Bop(w):
            self.cnt["LEE"] += 1
            return w - g * self.hj.LEE(w)
        x, rec = CS.fgmres(Bop, lambda r: self.Dcv * self.cg_heat(r, g, self.c["tau_cg_pred"]), rhsE, 10,
                           self.c["tau_P"], self.c["pred_maxit"])
        uP = b.copy()
        uP[2] = x
        return uP, {"fgmres_its": rec["its"], "status": rec["status"]}

    def Geval(self, u, F):
        fu = self.f(u)
        nfu = np.linalg.norm(fu)
        e = EPS_C * (1.0 + np.linalg.norm(u)) / nfu if nfu > 0 else 0.0
        Jfu = (self.f(u + e * fu) - fu) / e if e > 0 else np.zeros_like(fu)
        N, Nd = fu - self.L(u), Jfu - self.L(fu)
        return F - Lhs8w(self.ws, self.L, self.dt, u, N, Nd), fu, N, Nd

    def first_residual(self):
        Nn, Nn1 = self.fn - self.L(self.un), self.fn1 - self.L(self.un1)
        uP, pinfo = self.predictor(Nn, Nn1)
        F = F8w(self.ws, self.L, self.dt, self.un, Nn, Nn1)
        G0, fu, N, Nd = self.Geval(uP, F)
        self._pred = pinfo
        return G0, uP, F

    def make_prec(self, form, **opts):
        return Precond(self, form, **opts)

    # ---------------------------------------------------------------- isolated inner solve
    def inner_solve(self, prec, tau, cap=100, b=None, kept=None, true_check=None):
        w = self.w
        if b is None:
            b, _, _ = self.first_residual()
        c0 = dict(self.cnt)
        t0 = dict(self.tim)
        As = lambda z: self.A(z / w) * w
        Ms = lambda v: prec.apply(v / w) * w
        solver = GCRO(As, Ms, self.c["restart"], tau, cap, 200, true_check=true_check)
        tt = time.perf_counter()
        d, r, rec = solver.solve(b * w, kept if kept is not None else Kept())
        rec["wall_s"] = time.perf_counter() - tt
        rec["cnt"] = {k: self.cnt[k] - c0[k] for k in self.cnt}
        rec["tim"] = {k: self.tim[k] - t0[k] for k in self.tim}
        rec["true_rel"] = float(np.linalg.norm(b * w - As(d)) / np.linalg.norm(b * w))
        return d / w, rec

    # ---------------------------------------------------------------- the full guarded step (march use)
    def eest(self, u, Nu, Ndu, Nn, Nn1):
        dt = self.dt
        if self.un2 is not None:
            Nn2 = self.fn2 - self.L(self.un2)
            e, _ = SA.FM.eest2_vec(dt, Nu, Ndu, Nn, Nn1, Nn2=Nn2)
        else:
            e, _ = SA.FM.eest2_vec(dt, Nu, Ndu, Nn, Nn1, Ndn=self.Ndn)
        return self.norm(e)

    def run(self, prec_form="H", prec_opts=None, wall_limit=None):
        t0 = time.perf_counter()
        c, dt, L, nrm, w = self.c, self.dt, self.L, self.norm, self.w
        Nn, Nn1 = self.fn - L(self.un), self.fn1 - L(self.un1)
        if self.un2 is None:
            fn = self.fn
            e = EPS_C * (1.0 + self.unl2) / np.linalg.norm(fn)
            self.Ndn = (self.f(self.un + e * fn) - fn) / e - L(fn)
        uP, pinfo = self.predictor(Nn, Nn1)
        F = F8w(self.ws, L, dt, self.un, Nn, Nn1)
        u = uP
        Gk, fu, Nu, Ndu = self.Geval(u, F)
        g0 = nrm(Gk)
        e0 = self.eest(u, Nu, Ndu, Nn, Nn1) if np.isfinite(g0) else None
        rule = E1Guard(g0, e0)
        prec = self.make_prec(prec_form, **(prec_opts or {}))
        As = lambda z: self.A(z / w) * w
        Ms = lambda v: prec.apply(v / w) * w
        solver = GCRO(As, Ms, c["restart"], c["tau_in"], c["inner_cap"], 200)
        kept = Kept()
        outer = []
        status, fired = "not_converged", "cap_hit"
        if not np.isfinite(g0):
            status, fired = "nonfinite", "nonfinite_before_solve"
        else:
            for k in range(c["outer_cap"]):
                xs, _, rec = solver.solve(Gk * w, kept)
                dk = float(np.linalg.norm(xs))
                u = u + xs / w
                Gk, fu, Nu, Ndu = self.Geval(u, F)
                g1 = nrm(Gk)
                ek = self.eest(u, Nu, Ndu, Nn, Nn1) if np.isfinite(g1) else None
                st, kind = rule.update(g1, dk, ek)
                outer.append({"k": k + 1, "its": rec["its"], "status": rec["status"], "G_over_G0": g1 / g0 if g0 > 0 else None,
                              "d": dk, "e_est": ek, "kept": kept.n})
                if not np.all(np.isfinite(u)) or not np.isfinite(g1):
                    status, fired = "nonfinite", "nonfinite"
                    break
                if st:
                    status, fired = ("failed_stop_rule" if rule.failed else "ok"), kind
                    break
                if wall_limit is not None and time.perf_counter() - t0 > wall_limit:
                    fired = "wall_limit"
                    break
        inner_hit = any(o["its"] >= c["inner_cap"] and o["status"] != "ok" for o in outer)
        capped = bool(inner_hit or fired in ("cap_hit", "wall_limit"))
        if fired == "cap_hit":
            status = "failed_stop_rule"
        info = {"status": status, "stop": fired, "passes": len(outer), "capped": capped, "inner_cap_hit": inner_hit,
                "G0": g0, "e0": e0, "final_G_over_G0": outer[-1]["G_over_G0"] if outer else None,
                "inner_its": [o["its"] for o in outer], "Ghist": [o["G_over_G0"] for o in outer],
                "dhist": [o["d"] for o in outer], "ehist": [o["e_est"] for o in outer], "guard_refusals": rule.refusals,
                "rule_floor_over_G0": (rule.floor / g0) if (rule.floor is not None and g0 > 0) else None,
                "pred_its": pinfo["fgmres_its"], "prec": prec.label, "w_mean": getattr(prec, "w_mean", None),
                "cnt": dict(self.cnt), "tim": dict(self.tim), "wall_s": time.perf_counter() - t0, "ws": self.ws.name}
        return u, fu, info


# ===================================================================================================== unit costs
def _med_time(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def unit_costs(st, dt=None, reps=200):
    """Measured wall (median of reps) of one: linear-weight f, heat Jacobian apply (Lx), heat CG matvec (Sh),
    complex scalar shifted matvec (S), F2-direct complex LU solve (3N), sparse L_ac matvec (Bmv); plus in f units."""
    ws = get_ws()
    dt = dt if dt is not None else dt_of_cfl(st, 4.0)
    un1, un, _ = start_pair(st, dt)
    dx, k0 = st["dx"], st["kap0"]
    fn, fn1 = f_lin(un, dx, k0), f_lin(un1, dx, k0)
    s = Step28(un, un1, fn, fn1, dt, dx, k0, ws)
    v = np.random.default_rng(0).standard_normal(un.shape)
    out = {"t_f": _med_time(lambda: f_lin(un, dx, k0), reps)}
    hj = EH.HeatJac(un, dx, max(k0, 1e-3))
    out["t_Lx"] = _med_time(lambda: hj.apply(v), reps)
    kf = s.kf if k0 > 0 else hj.kf
    out["t_Sh"] = _med_time(lambda: s.Dcv * v[2] - 0.1 * LA.Lk(kf, v[2], dx), reps)
    co = lac_coeffs(un, dt, dx, k0, s.kf, "hc")
    sh = ShiftedElim(co, dx, dt, ws.mu_roots[0], {"S": 0, "shift": 0, "lu_c": 0})
    mc = v[1].astype(complex)
    out["t_S"] = _med_time(lambda: sh.S(mc), reps)
    Bm = (dt * lac_matrix(un, dx, lac_coeffs(un, dt, dx, k0, s.kf, "dop"))).tocsr()
    sd = ShiftedDirect(Bm, ws.mu_roots[0], {"shift": 0, "lu_c": 0})
    out["t_lu_c"] = _med_time(lambda: sd.solve(v.astype(complex)), max(20, reps // 4))
    out["t_Bmv"] = _med_time(lambda: Bm @ v.ravel(), reps)
    for k in list(out):
        out[k.replace("t_", "w_")] = out[k] / out["t_f"]
    out["state"] = st["name"]
    out["dt"] = dt
    return out


def counted_cost(cnt, uc):
    """Counted cost of a counter dict in f units (weights = measured unit walls / wall of one f; stated separately)."""
    return (cnt.get("f", 0) + cnt.get("Lx", 0) * uc["w_Lx"] + cnt.get("Sh", 0) * uc["w_Sh"] + cnt.get("S", 0) * uc["w_S"]
            + cnt.get("lu_c", 0) * uc["w_lu_c"] + cnt.get("Bmv", 0) * uc["w_Bmv"])


if __name__ == "__main__":
    ws = get_ws()
    print("weights:", ws.name, "mu roots", ws.mu_roots)
    for nm in STATE_NAMES:
        st = build_state(nm)
        print(nm, "kap0 %.4g smax %.3f h_rk3 %.3e h_ac %.3e h_heat %.3e" % (st["kap0"], st["smax"], st["h_rk3"],
                                                                               st["h_ac"], st["h_heat"]))
