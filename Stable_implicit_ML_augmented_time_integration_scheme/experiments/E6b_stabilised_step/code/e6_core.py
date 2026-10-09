"""E5 core: the ML-free scheme (spec 2), its energy-row factor solves, preconditioners M0-M6 (+ Picard family) and outer
solvers.  Imports jax -> Slurm GPU jobs only, never the ORCD login node.

Reuse (READ-ONLY imports; sha256 in code/PROVENANCE.txt and in every entry's reused_sha256):
  KB kb_common.State            verified E2/E4 state, residual(term_set, stable_tangent) builder (E2 wrapper)
  KB m_tarm.Scalar (copied+generalised below as ScalarAny, sha in PROVENANCE): CENTRAL4 temperature-only heat term H(T),
                                frozen-kappa operator L_k, analytic Picard diagonal (diag_pure)
  E4 e4_krylov.fgmres / gmres / bicgstab   (complex-capable; FGMRES = Saad Alg. 9.6)
  E2 e2_krylov.gmres / power_iteration
  E3 e3_common.rms              the ONE rms metric (L009)

Conventions (COORDINATOR_DECISIONS I2-I9):
  L v      = J_G(u_n) v            fresh jax.jvp of the E2 heat residual (set G) at u_n           [n_heat_jvp]
  J v      = f'(u^P) v             fresh jax.jvp of the E2 full residual (set C, stable tangent) [n_full_jvp]
  N'(u^P)v = J v - L v
  energy row (scalar fields): D = rho_n c_v;  L_EE w = K(w / D);  exact K y = H'(T_n)[y] (JVP of the scalar heat term),
  Picard K y = L_k(kappa_f(T_n)) y;  coupling c0(b) = (L [b_rho, b_m, 0])_E (exact: five-field heat JVP; Picard:
  L_k(kappa_f(T_n)) [T'(u_n) (b_rho, b_m, 0)]).
  factor p(x) = sum_k c_k x^k (c_0 = 1, x = dt L) on a five-field b:  z_rho,m = b_rho,m ;
  p(dt L_EE) z_E = b_E - dt q(dt L_EE) c0(b),  q(x) = sum_{k>=1} c_k x^(k-1)   (D1.6 verified)
"""
import inspect
import math
import sys
import time

import numpy as np

import e6b_paths as P

sys.path.insert(0, P.KB_CODE)            # read-only (kb_common inserts E1/E2 code, appends E4 code)
sys.path.append(P.E3_CODE)               # read-only, appended: only e3_common is imported from here

import kb_common as E  # noqa: E402  (x64 enabled first, via e2_common)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402
import m_tarm as MT  # noqa: E402
import e2_krylov as K2  # noqa: E402
import e4_krylov as K4  # noqa: E402
import e3_common as C3  # noqa: E402

assert jax.config.read("jax_enable_x64")
assert "/krylov_builtin_vs_own/" in MT.__file__.replace("\\", "/"), MT.__file__
assert "/E4_followups/" in K4.__file__.replace("\\", "/"), K4.__file__
assert "/E3_step_size_resolution/" in C3.__file__.replace("\\", "/"), C3.__file__

# L012: pin the signatures of every cross-module solver we call
_SIGS = {
    "K4.fgmres": (K4.fgmres, ["apply", "precond", "b", "restart", "tol", "maxiter", "wall_limit_s", "warmup",
                              "thresholds"]),
    "K4.gmres": (K4.gmres, ["apply", "b", "restart", "tol", "maxiter", "wall_limit_s", "x0", "warmup", "thresholds",
                            "stagnation_cycles"]),
    "K4.bicgstab": (K4.bicgstab, ["apply", "b", "tol", "maxiter", "wall_limit_s", "warmup", "thresholds"]),
    "K2.gmres": (K2.gmres, ["apply", "b", "restart", "tol", "maxiter", "wall_limit_s", "x0", "warmup", "thresholds"]),
    "K2.power_iteration": (K2.power_iteration, ["apply", "v0", "rtol", "maxit"]),
}
for _k, (_fn, _ps) in _SIGS.items():
    assert list(inspect.signature(_fn).parameters) == _ps, (_k, inspect.signature(_fn))

OUTER_MAXIT, OUTER_WALL = 3000, 1800.0
INNER_MAXIT, INNER_WALL = 3000, 600.0
EPS = float(jnp.finfo(jnp.float64).eps)

# T5 factorisation (D1.1 verified; gamma_i = -1/x_i, x_i roots of T5)
_X = np.roots([1 / 120, 1 / 24, 1 / 6, 1 / 2, 1, 1])
_G = -1.0 / _X
G1 = float(sorted([g for g in _G if abs(g.imag) < 1e-12], key=lambda v: v.real)[0].real)
_GC = sorted([g for g in _G if g.imag > 1e-12], key=lambda v: -v.real)
G23, G45 = complex(_GC[0]), complex(_GC[1])
Q23 = (1.0, -2.0 * G23.real, abs(G23) ** 2)          # (I - g dtL)(I - conj g dtL) = I - 2Re g dtL + |g|^2 dt^2L^2
Q45 = (1.0, -2.0 * G45.real, abs(G45) ** 2)          # NB: +0.10158 dt^2 L^2 (spec printed -0.10158; deviation 1)
T5NEG = (1.0, -1.0, 0.5, -1.0 / 6.0, 1.0 / 24.0, -1.0 / 120.0)
QPOLY = (3.0 / 8.0, -97.0 / 360.0, 77.0 / 720.0, -19.0 / 720.0, 1.0 / 120.0)
ALT_P = (1.0, -5.0 / 8.0, 83.0 / 360.0, -43.0 / 720.0, 11.0 / 720.0)


def _f(x):
    return float(np.asarray(x))


_norm = jax.jit(lambda x: jnp.sqrt(jnp.real(jnp.vdot(x, x))))
_sub = jax.jit(lambda x, y: x - y)
_add = jax.jit(lambda x, y: x + y)
_axpby = jax.jit(lambda a, x, b, y: a * x + b * y)
_real = jax.jit(lambda x: jnp.real(x))
_imagnorm = jax.jit(lambda x: jnp.sqrt(jnp.sum(jnp.imag(x) ** 2)))


def sync(x):
    return jax.block_until_ready(x)


# ---------------------------------------------------------------------------------------------- scalar heat term
class ScalarAny:
    """Copy of KB m_tarm.Scalar (sha in PROVENANCE) with kappa generalised to JAX-Fluids' PRANDTL model
    (kappa = c_p mu(T) / Pr, mu the case's CUSTOM viscosity lambda) for T1.  Everything else is identical: CENTRAL4
    face temperature with the same clamp, 4th-order face gradient, FV flux difference, periodic halos (asserted)."""

    def __init__(self, S):
        mp = S.case["material_properties"]
        eos = mp["equation_of_state"]
        assert eos["model"] == "IdealGas", eos
        self.g = float(eos["specific_heat_ratio"])
        self.R = float(eos["specific_gas_constant"])
        self.cv = self.R / (self.g - 1.0)
        self.cp = self.g * self.cv
        tc = mp["transport"]["thermal_conductivity"]
        if tc["model"] == "CUSTOM":
            assert isinstance(tc["value"], str) and tc["value"].startswith("lambda"), tc
            self.kappa_src = tc["value"]
            self.kappa = eval(tc["value"], {"jnp": jnp, "np": np})
        elif tc["model"] == "PRANDTL":
            mu = mp["transport"]["dynamic_viscosity"]
            assert mu["model"] == "CUSTOM" and isinstance(mu["value"], str) and mu["value"].startswith("lambda"), mu
            pr = float(tc["prandtl_number"])
            mu_f = eval(mu["value"], {"jnp": jnp, "np": np})
            cp = self.cp
            self.kappa_src = "PRANDTL: cp*(%s)(T)/%g, cp=%r" % (mu["value"], pr, cp)
            self.kappa = (lambda T, _m=mu_f, _c=cp, _p=pr: _c * _m(T) / _p)
        else:
            raise AssertionError("thermal conductivity model %s not supported" % tc["model"])
        bc = S.case["boundary_conditions"]
        assert all(v.get("type") == "PERIODIC" for v in bc.values()), bc
        dom = S.case["domain"]
        self.dx = []
        for ax in ("x", "y", "z"):
            lo, hi = dom[ax]["range"]
            n = int(dom[ax]["cells"])
            assert n == S.grid
            self.dx.append((float(hi) - float(lo)) / n)
        try:
            from jaxfluids.config import precision
            self.clamp = float(precision.get_eps())
        except Exception:
            self.clamp = EPS
        dx, kap, clamp, g, R = self.dx, self.kappa, self.clamp, self.g, self.R

        def temperature(U):
            rho = U[0]
            ke = 0.5 * (U[1] ** 2 + U[2] ** 2 + U[3] ** 2) / rho
            return (g - 1.0) * (U[4] - ke) / (rho * R)

        def face_T(T, a):
            return (-jnp.roll(T, 1, a) + 9.0 * T + 9.0 * jnp.roll(T, -1, a) - jnp.roll(T, -2, a)) / 16.0

        def grad4(T, a):
            return (jnp.roll(T, 1, a) - 27.0 * T + 27.0 * jnp.roll(T, -1, a) - jnp.roll(T, -2, a)) / (24.0 * dx[a])

        def kappa_faces(T):
            out = []
            for a in range(3):
                tf = face_T(T, a)
                tf = jnp.where(tf <= 0.0, clamp, tf)
                out.append(kap(tf))
            return tuple(out)

        def Lk(kf, v):
            acc = jnp.zeros_like(v)
            for a in range(3):
                fl = kf[a] * grad4(v, a)
                acc = acc + (fl - jnp.roll(fl, 1, a)) / dx[a]
            return acc

        def H(T):
            return Lk(kappa_faces(T), T)

        def flux_scale(T):
            kf = kappa_faces(T)
            aT = jnp.abs(T)
            acc = jnp.zeros_like(T)
            for a in range(3):
                m = jnp.abs(kf[a]) * (jnp.roll(aT, 1, a) + 27.0 * aT + 27.0 * jnp.roll(aT, -1, a)
                                      + jnp.roll(aT, -2, a)) / (24.0 * dx[a])
                acc = acc + (m + jnp.roll(m, 1, a)) / dx[a]
            return acc

        def diagK(kf):            # diag(L_k) = -(27/24) sum_ax (kf(i+1/2) + kf(i-1/2)) / dx^2  (KB diag_pure)
            acc = jnp.zeros_like(kf[0])
            for a in range(3):
                acc = acc + (kf[a] + jnp.roll(kf[a], 1, a)) / (dx[a] ** 2)
            return -(27.0 / 24.0) * acc

        self.temperature_pure = temperature
        self.temperature = jax.jit(temperature)
        self.kappa_faces_pure = kappa_faces
        self.kappa_faces = jax.jit(kappa_faces)
        self.Lk_pure = Lk
        self.Lk = jax.jit(Lk)
        self.H_pure = H
        self.H = jax.jit(H)
        self.flux_scale = jax.jit(flux_scale)
        self.diagK = jax.jit(diagK)


# ---------------------------------------------------------------------------------------------- the operators
class Ops:
    """Per-(state, grid) operators with call counters.  set_point(u_n, u_P) fixes L's and J's linearisation points."""

    def __init__(self, S):
        self.S = S
        self.RC = S.residual("C", True)                     # full f, lane limiters, heater on H states, stable tangent
        self.RG = S.residual("G", False)                    # heat term only
        fC, fG = self.RC.f, self.RG.f
        self._f = jax.jit(fC)
        self._fG = jax.jit(fG)
        self._jC = jax.jit(lambda u, v: jax.jvp(fC, (u,), (v,))[1])
        self._jG = jax.jit(lambda u, v: jax.jvp(fG, (u,), (v,))[1])
        self.jvp_rule = self.RC.jvp_rule
        self.sc = None
        self.scalar_error = None
        try:
            self.sc = ScalarAny(S)
        except AssertionError as ex:
            self.scalar_error = str(ex)
        self.reset_counts()
        self.un = self.uP = None
        self.force_exact_5field = False      # set by the worker when the scalar-operator gate fails (I2)

    def reset_counts(self):
        self.n = {"f": 0, "full_jvp": 0, "heat_jvp": 0, "energy_row_ops": 0, "temp_jvp": 0, "vector_ops": 0}

    def counts(self):
        return dict(self.n)

    # -- residual and Jacobians
    def f(self, u):
        self.n["f"] += 1
        return self._f(u)

    def J(self, v):
        self.n["full_jvp"] += 1
        return self._jC(self.uP, v)

    def L(self, v):
        if jnp.iscomplexobj(v):
            self.n["heat_jvp"] += 2
            return self._jG(self.un, jnp.real(v)) + 1j * self._jG(self.un, jnp.imag(v))
        self.n["heat_jvp"] += 1
        return self._jG(self.un, v)

    def Nprime(self, v):
        return _sub(self.J(v), self.L(v))


# ---------------------------------------------------------------------------------------------- energy row
class EnergyRow:
    """Energy-row operators at u_n for one family: 'exact' (Newton J_G) or 'picard' (frozen kappa)."""

    def __init__(self, ops, un, family):
        self.ops, self.family = ops, family
        sc = ops.sc
        self.mode = None
        if family == "exact":
            self.mode = "exact_scalar" if (sc is not None and not ops.force_exact_5field) else "exact_5field"
        elif family == "picard":
            if sc is None:
                raise RuntimeError("not_applicable: Picard operator needs the scalar heat term (%s)" % ops.scalar_error)
            self.mode = "picard"
        else:
            raise ValueError(family)
        self.un = un
        if sc is not None:
            Tn = sc.temperature(un)
            self.Tn = Tn
            self.D = un[0] * sc.cv
            self.kf = sc.kappa_faces(Tn)
            self.dK = sc.diagK(self.kf)
        else:
            cv = ops.S.case["material_properties"]["equation_of_state"]
            g, R = float(cv["specific_heat_ratio"]), float(cv["specific_gas_constant"])
            self.Tn = None
            self.D = un[0] * (R / (g - 1.0))
            self.kf = None
            self.dK = None
        self.params = self._params()
        self._K = self._make_K()

    def _params(self):
        if self.mode == "exact_scalar":
            return (self.Tn, self.D)
        if self.mode == "picard":
            return (self.kf, self.D)
        return (self.un, self.D)

    def _make_K(self):
        sc, ops = self.ops.sc, self.ops
        if self.mode == "exact_scalar":
            H = sc.H_pure

            def Kr(Pm, y):
                return jax.jvp(H, (Pm[0],), (y,))[1]
        elif self.mode == "picard":
            Lk = sc.Lk_pure

            def Kr(Pm, y):
                return Lk(Pm[0], y)
        else:
            fG = ops.RG.f

            def Kr(Pm, y):
                v = jnp.zeros((5,) + y.shape, dtype=y.dtype).at[4].set(Pm[1] * y)
                return jax.jvp(fG, (Pm[0],), (v,))[1][4]
            # exact_5field: K y = (J_G [0,0,0,0, D y])_E, so L_EE w = K(w/D) = (J_G[0,0,0,0,w])_E

        def K(Pm, y):
            if jnp.iscomplexobj(y):
                return Kr(Pm, jnp.real(y)) + 1j * Kr(Pm, jnp.imag(y))
            return Kr(Pm, y)
        return K

    def ops_per_K(self, cplx):
        return 2 if (cplx and self.mode != "picard") else 1

    def coupling(self, b5):
        """c0 = (L [b_rho, b_m, 0])_E for this family (the right side of every factor's energy row)."""
        ops = self.ops
        bm = b5.at[4].set(0.0)
        if self.family == "exact":
            return ops.L(bm)[4]
        sc = ops.sc
        jT = _JT[0]
        if jnp.iscomplexobj(bm):
            ops.n["temp_jvp"] += 2
            dT = jT(self.un, jnp.real(bm)) + 1j * jT(self.un, jnp.imag(bm))
        else:
            ops.n["temp_jvp"] += 1
            dT = jT(self.un, bm)
        ops.n["energy_row_ops"] += 1
        return sc.Lk(self.kf, dT)


_JT = [None]


def install_temperature_jvp(sc):
    _JT[0] = jax.jit(lambda u, v: jax.jvp(sc.temperature_pure, (u,), (v,))[1])


# ---------------------------------------------------------------------------------------------- jitted energy-row kernels
def _poly_B(K, Pm, c, dt, w):
    """B w = sum_k c_k (dt L_EE)^k w, L_EE w = K(w / D), Horner; c = (deg+1,) array (static shape)."""
    D = Pm[1]
    deg = c.shape[0] - 1
    acc = c[deg] * w
    for k in range(deg - 1, -1, -1):
        acc = c[k] * w + dt * K(Pm, acc / D)
    return acc


def _poly_q(K, Pm, c, dt, w):
    """dt q(dt L_EE) w, q(x) = sum_{k>=1} c_k x^(k-1)."""
    D = Pm[1]
    deg = c.shape[0] - 1
    acc = c[deg] * w
    for k in range(deg - 1, 0, -1):
        acc = c[k] * w + dt * K(Pm, acc / D)
    return dt * acc


class Kernels:
    """Compiled energy-row programs for one EnergyRow (K fixed; coefficients, dt, tolerances are traced arguments)."""

    def __init__(self, er):
        K = er._K
        self.er = er
        self.B = jax.jit(lambda Pm, c, dt, w: _poly_B(K, Pm, c, dt, w))
        self.q = jax.jit(lambda Pm, c, dt, w: _poly_q(K, Pm, c, dt, w))

        def cg(Pm, c, dt, b, y0, tol, maxit, dS, use_M):
            """(CO)CG on S y = b, S y = B(D y) (symmetric form, I3); bilinear products (COCG for complex, = CG for real).
            Recursive-residual stop ||r|| <= tol ||b||.  Returns (y, its, ||r||/||b||)."""
            D = Pm[1]

            def S(y):
                return _poly_B(K, Pm, c, dt, D * y)

            def M(r):
                return jnp.where(use_M, r / dS, r)

            def dot(a, bb):
                return jnp.sum(a * bb)
            bn = jnp.sqrt(jnp.real(jnp.vdot(b, b)))
            r = b - S(y0)
            z = M(r)
            p = z
            rz = dot(r, z)
            rn = jnp.sqrt(jnp.real(jnp.vdot(r, r)))

            def cond(st):
                y, r, z, p, rz, rn, k = st
                return (k < maxit) & (rn > tol * bn) & jnp.isfinite(rn)

            def body(st):
                y, r, z, p, rz, rn, k = st
                q = S(p)
                alpha = rz / dot(p, q)
                y = y + alpha * p
                r = r - alpha * q
                z = M(r)
                rz2 = dot(r, z)
                p = z + (rz2 / rz) * p
                rn = jnp.sqrt(jnp.real(jnp.vdot(r, r)))
                return (y, r, z, p, rz2, rn, k + 1)
            y, r, z, p, rz, rn, k = lax.while_loop(cond, body, (y0, r, z, p, rz, rn, jnp.asarray(0)))
            return y, k, rn / bn
        self.cg = jax.jit(cg)

        def cheb(Pm, c, dt, b, lo, hi, d):
            """Chebyshev semi-iteration (Saad Alg. 12.1) for B x = b on [lo, hi], x0 = 0: x_1 = b/theta, then d
            residual updates -> a polynomial of degree d in B applied to b, exactly d applications of B, no inner
            products.  d static."""
            theta, delta = 0.5 * (hi + lo), 0.5 * (hi - lo)
            sigma = theta / delta
            rho0 = 1.0 / sigma
            dvec = b / theta
            x = dvec

            def body(i, st):
                x, dvec, rho = st
                r = b - _poly_B(K, Pm, c, dt, x)
                rho2 = 1.0 / (2.0 * sigma - rho)
                dvec = rho2 * rho * dvec + (2.0 * rho2 / delta) * r
                return (x + dvec, dvec, rho2)
            x, dvec, rho = lax.fori_loop(0, d, body, (x, dvec, rho0))
            return x
        self.cheb = jax.jit(cheb, static_argnums=(6,))


def jacobi_diag(er, c, dt):
    """I3 diagonal of S = B D: c0 D + c1 dt diag(K_P) + c2 dt^2 diag(K_P)^2 / D (Picard analytic diagonal)."""
    if er.dK is None:
        return er.D * c[0]
    out = c[0] * er.D + c[1] * dt * er.dK
    if len(c) > 2:
        out = out + c[2] * dt ** 2 * er.dK ** 2 / er.D
    return out


class FactorSolver:
    """Solve p(dt L) z = b for a five-field b by the energy-row reduction (D1.6), one family + inner solver."""

    def __init__(self, ops, er, kern, dt):
        self.ops, self.er, self.kern, self.dt = ops, er, kern, float(dt)
        self.log = []                    # per-solve records (warm-up run histories)
        self.keep_log = False

    def solve(self, b5, coefs, inner, tol, x0=None, cheb=None):
        ops, er, kern = self.ops, self.er, self.kern
        cplx = jnp.iscomplexobj(b5) or any(isinstance(cc, complex) for cc in coefs)
        dtype = jnp.complex128 if cplx else jnp.float64
        c = jnp.asarray(np.asarray(coefs, dtype=np.complex128 if cplx else np.float64))
        if cplx and not jnp.iscomplexobj(b5):
            b5 = b5.astype(jnp.complex128)
        deg = len(coefs) - 1
        kops = er.ops_per_K(cplx)
        t0 = time.perf_counter()
        c0 = er.coupling(b5)
        rhs = b5[4]
        if deg >= 1:
            rhs = rhs - kern.q(er.params, c, self.dt, c0)
            ops.n["energy_row_ops"] += (deg - 1) * kops
        rec = {"inner": inner, "deg": deg, "complex": bool(cplx)}
        Bw = (lambda w: kern.B(er.params, c, self.dt, w))
        if inner == "cheb":
            lo, hi, d = cheb
            w = kern.cheb(er.params, c, self.dt, rhs, lo, hi, int(d))
            rec.update(its=int(d), matvecs=int(d), status="fixed_degree", lo=lo, hi=hi)
            ops.n["energy_row_ops"] += int(d) * deg * kops
        elif inner in ("cg", "cg_diag"):
            D = er.D
            y0 = jnp.zeros_like(rhs) if x0 is None else (x0 / D).astype(rhs.dtype)
            dS = jacobi_diag(er, np.asarray(coefs), self.dt) if inner == "cg_diag" else jnp.ones_like(D)
            dS = jnp.asarray(dS).astype(rhs.dtype)
            y, its, rel = kern.cg(er.params, c, self.dt, rhs, y0, jnp.asarray(tol, dtype=jnp.float64),
                                  jnp.asarray(INNER_MAXIT), dS, jnp.asarray(inner == "cg_diag"))
            its, rel = int(its), _f(rel)
            w = D * y
            st = "ok" if (np.isfinite(rel) and rel <= tol) else ("nonfinite" if not np.isfinite(rel) else "not_converged")
            rec.update(its=its, matvecs=its + 1, rel_residual=rel, status=st)
            ops.n["energy_row_ops"] += (its + 1) * deg * kops
        elif inner in ("gmres10", "bicgstab"):
            bb, tol_eff = rhs, tol
            if x0 is not None:
                bb = rhs - Bw(x0.astype(rhs.dtype))
                ops.n["energy_row_ops"] += deg * kops
                nb, nr = _f(_norm(rhs)), _f(_norm(bb))
                tol_eff = tol * nb / nr if nr > 0 else 1.0
            if tol_eff >= 1.0:
                d = jnp.zeros_like(bb)
                r2 = {"status": "ok", "its": 0, "n_operator_applications": 0, "true_final_residual": 0.0}
            elif inner == "gmres10":
                d, r2 = K4.gmres(Bw, bb, restart=10, tol=tol_eff, maxiter=INNER_MAXIT, wall_limit_s=INNER_WALL,
                                 warmup=False)
            else:
                d, r2 = K4.bicgstab(Bw, bb, tol=tol_eff, maxiter=INNER_MAXIT, wall_limit_s=INNER_WALL, warmup=False)
            w = d if x0 is None else x0.astype(rhs.dtype) + d
            mv = int(r2.get("n_operator_applications") or 0)
            rec.update(its=int(r2.get("its") or 0), matvecs=mv, status=r2.get("status"),
                       rel_residual=r2.get("true_final_residual"), tol_eff=tol_eff)
            if self.keep_log:
                rec["history"] = r2.get("history")
            ops.n["energy_row_ops"] += mv * deg * kops
        else:
            raise ValueError(inner)
        z = b5.at[4].set(w.astype(b5.dtype))
        rec["wall_s"] = time.perf_counter() - t0
        self.log.append(rec)
        return z, w, rec


# ---------------------------------------------------------------------------------------------- preconditioners
class Precond:
    """M^-1 for one configuration.  apply(y5) -> M^-1 y5 (real).  Warm start (C2) keeps the last energy-row solution
    of each factor slot."""

    def __init__(self, ops, cfg, dt, er=None, kern=None, zL=None, A_apply=None):
        self.ops, self.cfg, self.dt = ops, cfg, float(dt)
        self.p = cfg["precond"]
        self.inner, self.tol, self.warm = cfg["inner"], cfg["inner_tol"], bool(cfg["warm"])
        self.fs = FactorSolver(ops, er, kern, dt) if er is not None else None
        self.slots = {}
        self.zL = zL
        self.imag_leak = 0.0
        self.setup_s = 0.0
        self.setup_A_applications = 0
        self.diag = None
        if self.p == "M1":
            self.factors = [(1.0, -G1), (1.0, -G23), (1.0, -G23.conjugate()), (1.0, -G45), (1.0, -G45.conjugate())]
            self.realify_after = (2, 4)
        elif self.p == "M2":
            self.factors = [(1.0, -G1), Q23, Q45]
            self.realify_after = ()
        elif self.p in ("M3", "M4"):
            g = float(cfg["gamma"])
            self.factors = [(1.0, -g)] * 5
            self.realify_after = ()
        elif self.p == "M5":
            self.factors = [(1.0, -1.0)]
            self.realify_after = ()
        else:
            self.factors = []
            self.realify_after = ()
        if self.p == "M6":
            t0 = time.perf_counter()
            self.diag = probe_diag(ops, A_apply, 16)
            self.setup_A_applications = 16
            self.setup_s = time.perf_counter() - t0
        self.m7 = None
        if self.p == "M7":                                          # E5b (D12): ADI-heat x Beam-Warming-flow
            if P.E5B_CODE not in sys.path:
                sys.path.insert(0, P.E5B_CODE)
            import e5b_m7
            t0 = time.perf_counter()
            self.m7 = e5b_m7.M7(ops, ops.S, ops.un, ops.uP, dt, cfg["m7kind"], heat=cfg.get("heat") or "a",
                                stencil=cfg.get("stencil") or "H4", flux=cfg.get("flux") or "rus",
                                order=cfg.get("order") or "fh")
            self.setup_s = time.perf_counter() - t0

    def apply(self, y5):
        if self.p == "M0":
            return y5
        if self.p == "M7":
            return self.m7.apply(y5)
        if self.p == "M6":
            self.ops.n["vector_ops"] += 1
            return y5 / self.diag
        z = y5
        for i, coefs in enumerate(self.factors):
            x0 = self.slots.get(i) if self.warm else None
            cheb = None
            if self.p == "M4":
                lo, hi = 1.0, 1.0 + float(self.cfg["gamma"]) * float(self.zL)
                cheb = (lo, hi, int(self.cfg["degree"]))
            z, w, rec = self.fs.solve(z, coefs, "cheb" if self.p == "M4" else self.inner, self.tol, x0=x0, cheb=cheb)
            rec["slot"] = i
            if self.warm:
                self.slots[i] = w
            if i in self.realify_after:
                self.imag_leak = max(self.imag_leak, _f(_imagnorm(z)) / max(_f(_norm(z)), 1e-300))
                z = _real(z)
        if jnp.iscomplexobj(z):
            z = _real(z)
        return z


def probe_diag(ops, A_apply, nprobe):
    """Hutchinson diagonal estimate of A with Rademacher probes (I6); entries with |d| < 1e-12 max|d| -> 1."""
    shape = ops.un.shape
    num = jnp.zeros(shape)
    den = jnp.zeros(shape)
    for s in range(nprobe):
        v = jnp.where(jax.random.bernoulli(jax.random.PRNGKey(7300 + s), 0.5, shape), 1.0, -1.0)
        num = num + v * A_apply(v)
        den = den + v * v
    d = num / den
    amax = _f(jnp.max(jnp.abs(d)))
    return jnp.where(jnp.abs(d) < 1e-12 * amax, 1.0, d)


# ---------------------------------------------------------------------------------------------- the scheme
def _poly5(L, coefs, v, dt):
    """sum_k coefs[k] (dt L)^k v by Horner (len(coefs)-1 applications of L)."""
    acc = coefs[-1] * v
    for ck in coefs[-2::-1]:
        acc = ck * v + dt * L(acc)
    return acc


class Scheme:
    """One step of the ML-free scheme from a history (spec 2.2-2.4)."""

    def __init__(self, ops, hist, dt):
        self.ops, self.h, self.dt = ops, hist, float(dt)

    # -- predictors
    def predictor(self, kind, inner_cfg=None):
        h, dt, ops = self.h, self.dt, self.ops
        if kind in ("ext3", "ext3h4"):
            ops.n["vector_ops"] += 1
            return 3.0 * h["un"] - 3.0 * h["un1"] + h["un2"], {}
        if kind == "ext4":
            ops.n["vector_ops"] += 1
            return 4.0 * h["un"] - 6.0 * h["un1"] + 4.0 * h["un2"] - h["un3"], {}
        if kind == "sbdf4":
            N = [_sub(h[fk], ops.L(h[uk])) for fk, uk in (("fn", "un"), ("fn1", "un1"), ("fn2", "un2"), ("fn3", "un3"))]
            rhs = (4.0 * h["un"] - 3.0 * h["un1"] + (4.0 / 3.0) * h["un2"] - 0.25 * h["un3"]
                   + dt * (4.0 * N[0] - 6.0 * N[1] + 4.0 * N[2] - N[3])) * (12.0 / 25.0)
            ops.n["vector_ops"] += 2
            er, kern = inner_cfg
            fs = FactorSolver(ops, er, kern, dt)
            z, w, rec = fs.solve(rhs, (1.0, -12.0 / 25.0), "cg", 1e-8)
            info = {"sbdf4_inner": rec}
            if rec.get("status") != "ok":                      # CG stalled on the exact-L factor -> GMRES(10), recorded
                z, w, rec2 = fs.solve(rhs, (1.0, -12.0 / 25.0), "gmres10", 1e-8)
                info["sbdf4_inner_fallback_gmres10"] = rec2
            return z, info
        raise ValueError(kind)

    def toprung(self, uP, fP, kind, R=None):
        h, dt, ops = self.h, self.dt, self.ops
        fd = (fP - 3.0 * h["fn"] + 3.0 * h["fn1"] - h["fn2"]) / dt ** 3
        ops.n["vector_ops"] += 1
        info = {}
        if kind in ("ext4", "sbdf4"):
            u3 = (uP - 3.0 * h["un"] + 3.0 * h["un1"] - h["un2"]) / dt ** 3
            N3 = fd - ops.L(u3)                       # (N^P - 3N_n + 3N_{n-1} - N_{n-2})/dt^3 with N = f - L u
            u4 = _add(ops.L(u3), N3)                  # spec C5: u4 = L u3 + N3_FD (one extra heat JVP)
            info["u4_minus_fdiff_rel"] = _f(_norm(_sub(u4, fd))) / max(_f(_norm(fd)), 1e-300)
            ops.n["vector_ops"] += 2
        else:
            u4 = fd
        N4 = ops.Nprime(u4)
        if R is not None:                             # S5 only: the exact remainder (R = 0 in every cost entry)
            N4 = _add(N4, R)
        return N4, info

    def rungs12(self, uP):
        h, dt = self.h, self.dt
        u1 = ((11.0 / 6.0) * uP - 3.0 * h["un"] + 1.5 * h["un1"] - (1.0 / 3.0) * h["un2"]) / dt
        u2 = (2.0 * uP - 5.0 * h["un"] + 4.0 * h["un1"] - h["un2"]) / dt ** 2
        return u1, u2

    def rhs_horner(self, uP, fP, N4):
        h, dt, L = self.h, self.dt, self.ops.L
        un, un1, un2, fn, fn1, fn2 = h["un"], h["un1"], h["un2"], h["fn"], h["fn1"], h["fn2"]
        d5 = dt ** 5
        w0 = (-2.0 * un + 3.0 * un1 - un2 + dt * (3 / 8 * fP + 19 / 24 * fn - 5 / 24 * fn1 + 1 / 24 * fn2)
              - 19 / 720 * d5 * N4)
        w1 = (13 / 12 * un - 5 / 3 * un1 + 7 / 12 * un2 - dt * (97 / 360 * fP + 19 / 60 * fn - 13 / 120 * fn1
                                                                + 1 / 45 * fn2) + 1 / 288 * d5 * N4)
        w2 = (-3 / 8 * un + 7 / 12 * un1 - 5 / 24 * un2 + dt * (77 / 720 * fP + 1 / 12 * fn - 7 / 240 * fn1
                                                                + 1 / 180 * fn2) - 1 / 96 * d5 * N4)
        w3 = 23 / 240 * un - 3 / 20 * un1 + 13 / 240 * un2 - dt * (19 / 720 * fP + 1 / 40 * fn - 1 / 80 * fn1
                                                                     + 1 / 360 * fn2)
        w4 = -1 / 48 * un + 1 / 30 * un1 - 1 / 80 * un2 + 1 / 120 * dt * fP
        self.ops.n["vector_ops"] += 5 + 4
        acc = w4
        for w in (w3, w2, w1, w0):
            acc = w + dt * L(acc)
        return acc

    def rhs_term(self, uP, fP, N4):
        """Spec 2.3 term by term (each bracket by Horner on its own vector)."""
        h, dt, L = self.h, self.dt, self.ops.L
        NP = _sub(fP, L(uP))
        Nn, Nn1, Nn2 = (_sub(h["fn"], L(h["un"])), _sub(h["fn1"], L(h["un1"])), _sub(h["fn2"], L(h["un2"])))
        r = h["un"] - _poly5(L, T5NEG, uP, dt)
        r = r + dt * _poly5(L, QPOLY, NP, dt)
        r = r + dt * _poly5(L, (19 / 24, -19 / 60, 1 / 12, -1 / 40), Nn, dt)
        r = r + dt * _poly5(L, (-5 / 24, 13 / 120, -7 / 240, 1 / 80), Nn1, dt)
        r = r + dt * _poly5(L, (1 / 24, -1 / 45, 1 / 180, -1 / 360), Nn2, dt)
        r = r + dt ** 5 * _poly5(L, (-19 / 720, 1 / 288, -1 / 96), N4, dt)
        return r

    # -- matrix forms
    def A_horner(self, v):
        dt, L = self.dt, self.ops.L
        g = self.ops.Nprime(v)
        a = (v - 3 / 8 * dt * g, -v + 97 / 360 * dt * g, v / 2 - 77 / 720 * dt * g, -v / 6 + 19 / 720 * dt * g,
             v / 24 - 1 / 120 * dt * g, -v / 120)
        self.ops.n["vector_ops"] += 6 + 5
        acc = a[5]
        for ak in a[4::-1]:
            acc = ak + dt * L(acc)
        return acc

    def A_alt4(self, v):
        dt, L = self.dt, self.ops.L
        fp = self.ops.J(v)
        acc = ALT_P[4] * v - dt * QPOLY[4] * fp
        for k in range(3, -1, -1):
            acc = ALT_P[k] * v - dt * QPOLY[k] * fp + dt * L(acc)
        self.ops.n["vector_ops"] += 5 + 4
        return acc

    def A_term(self, v):
        dt, L = self.dt, self.ops.L
        g = self.ops.Nprime(v)
        return _sub(_poly5(L, T5NEG, v, dt), dt * _poly5(L, QPOLY, g, dt))

    def A_heat_only(self, v):
        self.ops.n["vector_ops"] += 6
        return _poly5(self.ops.L, T5NEG, v, self.dt)


# ---------------------------------------------------------------------------------------------- history
def make_rk3(ops):
    f = ops.RC.f

    def rk3(u, dt):
        u1 = u + dt * f(u)
        u2 = 0.75 * u + 0.25 * (u1 + dt * f(u1))
        return u / 3.0 + (2.0 / 3.0) * (u2 + dt * f(u2))
    return jax.jit(rk3)


def build_history(ops, rk3, m, levels, h_rk3, dt_override=None):
    """levels = 4 (u_{n-2}, u_{n-1}, u_n, u_ref) or 5 (+ u_{n-3} first, C5).  RK3 at fixed step h_rk3 (or dt_override
    for S1's dt -> 0 test, where m is then the number of steps per level).  Finite guard per level (L018)."""
    dt = float(h_rk3 if dt_override is None else dt_override)
    u = ops.S.u
    lv = [u]
    t0 = time.perf_counter()
    for j in range(levels - 1):
        for _ in range(int(m)):
            u = rk3(u, dt)
        u = sync(u)
        if not E.finite(u):
            raise FloatingPointError("history: non-finite state after level %d (m=%d)" % (j + 1, m))
        lv.append(u)
    wall = time.perf_counter() - t0
    if levels == 4:
        names = ("un2", "un1", "un", "uref")
    else:
        names = ("un3", "un2", "un1", "un", "uref")
    h = dict(zip(names, lv))
    for k in ("un3", "un2", "un1", "un"):
        if k in h:
            h["f" + k[1:]] = sync(ops._f(h[k]))
    return h, {"rk3_steps": (levels - 1) * int(m), "rk3_dt": dt, "wall_s": wall}


# ---------------------------------------------------------------------------------------------- metrics
def rms_fields(x):
    a = np.asarray(x)
    full = np.ones(a.shape[1:], bool)
    return {"rho": C3.rms(a[0:1], full), "mom": C3.rms(a[1:4], full), "E": C3.rms(a[4:5], full)}


def step_error(u, uref):
    d = _sub(u, uref)
    return {"abs_rms": rms_fields(d), "rel_l2": _f(_norm(d)) / _f(_norm(uref))}
