"""s8_linear.py -- the linear parts of Section 8 for d = 2, 3 (spec section 2): L_lambda0 (exists: the conduction Jacobian,
rhs/jaxfluids_heat.L3D), L_mu (NEW: the Jacobian of the viscous term) and L_lambda0 + L_mu (NEW).  Additive: wraps the
locked adapter (Prob3D / L3D are imported, never edited); JAX on import of a context only.

HOW THE JACOBIAN ACTION IS FORMED.  The JAX-Fluids residual of the case with ONLY the viscous flux switched on (e2_wrapper
term set "V" = (convective False, viscous True, heat False), the same builder and numerical set-up as the "G" residual of
L_lambda0) gives f_V; L_mu v = jax.jvp(f_V, (u_n,), (v,))[1] (exact forward-mode tangent, jitted, linearised at u_n and
frozen over the step, like L_lambda0 = jvp(f_G)).  L_lambda0 + L_mu v = jvp(f_G) v + jvp(f_V) v (two tangents; the sum is
exact because the residual is additive in its flux terms).  Complex v: real and imaginary parts apart (as ops.L).

STRUCTURE (constant mu, the viscous family: mu does not depend on T).  The viscous flux depends on (rho, m) only (u = m/rho,
tau(u), the work tau.u in the energy row); the conduction flux on T(rho, m, E) in the energy row only.  So, in the field
blocks (rho | m | E):
    L_mu         = [[0, 0, 0], [V_mr, V_mm, 0], [V_Er, V_Em, 0]]
    L_lambda0    = [[0, 0, 0], [0, 0, 0], [G_Er, G_Em, G_EE]]
both block LOWER-TRIANGULAR, and so is their sum.  The shifted solve (I - g dt L) y = b is then exact block substitution:
    y_rho = b_rho
    (I - g dt V_mm) y_m = b_m + g dt (L_mu [y_rho, 0, 0])_m                 momentum block: GMRES (below)
    (I - g dt G_EE) y_E = b_E + g dt (L_mu [y_rho, y_m, 0])_E + g dt (L_lambda0 [y_rho, y_m, 0])_E
the last line is EXACTLY the existing L_lambda0 solve (L3D.solve: rows rho, m of its input kept, energy row solved by the
HERM(3,1) multigrid-preconditioned GMRES with the J_G coupling of the input's rho, m rows) applied to
v' = [y_rho, y_m, b_E + g dt (L_mu [y_rho, y_m, 0])_E].  For L_mu alone (no conduction) the energy row is y_E = v'_E.
A test checks (I - g dt L) y = b to the GMRES tolerance with the FULL tangent sum (test_s8_linear.py), so the triangular
claim is verified, not assumed (mu(T) would break it: then the E-column of L_mu is non-zero and the test fails).

MOMENTUM-BLOCK PRECONDITIONER.  M^-1 r = IFFT[(I - g dt S(k))^-1 FFT r], S(k) the 3 x 3 symbol of V_mm at the UNIFORM state
(mean rho of u_n, m = 0, mean pressure): S(k)_ba = FFT of (L_mu[0, delta e_a, 0])_b, delta a unit impulse at cell 0 --
the discrete operator's own symbol (same stencil, not a continuous approximation).  For constant mu, V_mm v = mu-weighted
stencil of v / rho: the only approximation of the preconditioner is rho -> mean rho.  GMRES: rhs/jaxfluids_heat._gmres_right
(right-preconditioned, flexible, TRUE relative residual stop), tolerance SOLVE_TOL (env S5_SOLVE_TOL; 1e-12 in the ARK and
Section-8 runs), cap SOLVE_MAXIT.  Warm guesses (x0): the scheme passes the previous energy-row unknown; it is passed to the
energy-row solve only (the momentum block starts cold) -- recorded.

mu PER CASE: today mu is the case file's dynamic_viscosity (CUSTOM constant); changing it needs no code: set_transport(case,
mu=..., lambda0=...) edits the in-memory case dict before the residuals are built (the files are not touched).
"""
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
LINEAR_PARTS = ("lambda0", "mu", "lambda0+mu")


def set_transport(case, mu=None, lambda0=None, law_T0=None):
    """in-memory override of the case's transport: mu (constant), lambda0 (kappa = lambda0 T^3, or lambda0 (T / T0)^3)"""
    tr = case["material_properties"]["transport"]
    if mu is not None:
        tr["dynamic_viscosity"] = {"model": "CUSTOM", "value": float(mu)}
    if lambda0 is not None:
        lam = repr(float(lambda0))
        tr["thermal_conductivity"] = {"model": "CUSTOM", "value": (
            "lambda T: %s * T**3" % lam if law_T0 is None else "lambda T: %s * (T / %r)**3" % (lam, float(law_T0)))}
    return case


def viscous_residual(ops):
    """f_V: the case's residual with only the viscous flux (term set 'V'), same builder / set-up as ops.RG"""
    return ops.S.residual("V", False)


class LinOps:
    """the tangent actions of one context: G (conduction), V (viscous); built once per context"""

    def __init__(self, prob):
        jax, jnp = prob.jax, prob.jnp
        self.p, self.jax, self.jnp = prob, jax, jnp
        self.RV = viscous_residual(prob.ops)
        fV = self.RV.f
        self._jV = jax.jit(lambda u, v: jax.jvp(fV, (u,), (v,))[1])
        self._jG = prob._jG
        self.n = {"jG": 0, "jV": 0}

    def _c(self, fn, key, u, v):
        jnp = self.jnp
        if jnp.iscomplexobj(v):
            self.n[key] += 2
            return fn(u, jnp.real(v)) + 1j * fn(u, jnp.imag(v))
        self.n[key] += 1
        return fn(u, v)

    def G(self, u, v):
        return self._c(self._jG, "jG", u, v)

    def V(self, u, v):
        return self._c(self._jV, "jV", u, v)


class LS8:
    """the linear part 'mu' or 'lambda0+mu' at uP, with the L3D interface (apply, solve, solve_x0, solve_tx)"""

    def __init__(self, prob, uP, part, lin):
        import jaxfluids_heat as JH
        assert part in ("mu", "lambda0+mu"), part
        self.p, self.uP, self.part, self.lin, self.JH = prob, uP, part, lin, JH
        self.jnp, self.jax = prob.jnp, prob.jax
        self.LG = JH.L3D(prob, uP) if part == "lambda0+mu" else None
        self._sym = None
        self.dS = {}

    # -- action
    def apply(self, v):
        y = self.lin.V(self.uP, v)
        if self.LG is not None:
            y = y + self.lin.G(self.uP, v)
        return y

    # -- momentum-block preconditioner: the symbol of V_mm at the uniform state
    def symbol(self):
        if self._sym is None:
            jnp = self.jnp
            u = self.uP
            g = float(self.p.cx.gas[0])
            rho = jnp.mean(u[0])
            ke = 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / u[0]
            pbar = jnp.mean((g - 1.0) * (u[4] - ke))
            ub = jnp.zeros_like(u).at[0].set(rho).at[4].set(pbar / (g - 1.0))
            sp = u.shape[1:]
            cols = []
            for a in range(3):
                d = jnp.zeros_like(u).at[1 + a].set(jnp.zeros(sp).at[(0,) * len(sp)].set(1.0))
                r = self.lin.V(ub, d)[1:4]
                cols.append(jnp.fft.fftn(r, axes=tuple(range(1, 1 + len(sp)))))
            self._sym = jnp.stack(cols, axis=1)                        # S[b, a, k...]
        return self._sym

    def _minv(self, g, dt):
        key = (complex(g), float(dt))
        if key not in self.dS:
            jnp = self.jnp
            S = self.symbol()
            A = jnp.moveaxis(jnp.eye(3).reshape(3, 3, *([1] * (S.ndim - 2))) - complex(g) * float(dt) * S,
                             (0, 1), (-2, -1))
            self.dS[key] = jnp.linalg.inv(A)                           # (k..., 3, 3)
        return self.dS[key]

    def _mom(self, g, b, dt, tol, rec):
        jnp, JH = self.jnp, self.JH
        Ai = self._minv(g, dt)
        ax = tuple(range(1, b.ndim))
        cz = jnp.iscomplexobj(b) or isinstance(g, complex)

        def M(r):
            R = jnp.moveaxis(jnp.fft.fftn(r, axes=ax), 0, -1)[..., None]
            Z = jnp.moveaxis((Ai @ R)[..., 0], -1, 0)
            Z = jnp.fft.ifftn(Z, axes=ax)
            return Z if cz else jnp.real(Z)
        z5 = jnp.zeros_like(self.uP, dtype=b.dtype)

        def A(w):
            return w - g * dt * self.lin.V(self.uP, z5.at[1:4].set(w))[1:4]
        w, its, rel, nA = JH._gmres_right(jnp, A, M, b, float(tol), JH.SOLVE_MAXIT)
        rec.update(mom_its=int(its), mom_rel=rel, mom_nA=int(nA))
        return w

    def _solve(self, g, v, dt, tol, x0, how):
        jnp, jax, JH = self.jnp, self.jax, self.JH
        t1 = time.perf_counter()
        cz = isinstance(g, complex) or jnp.iscomplexobj(v)
        b = v.astype(jnp.complex128) if cz else v
        rec = {"g": "c" if (isinstance(g, complex) and g.imag != 0.0) else "r", "part": self.part, "x0_energy": x0 is not None}
        yr = b[0]
        z = jnp.zeros_like(b)
        bm = b[1:4] + g * dt * self.lin.V(self.uP, z.at[0].set(yr))[1:4]
        ym = self._mom(g, bm, dt, tol, rec)
        y = z.at[0].set(yr).at[1:4].set(ym)
        vE = b[4] + g * dt * self.lin.V(self.uP, y)[4]
        vp = y.at[4].set(vE)
        if self.LG is None:
            out, eits = vp, 0
        else:
            n0 = len(self.p.solves)
            if how == "tx":
                out, eits = self.LG.solve_tx(g, vp, dt, tol, x0=x0, warm=x0 is not None)
            elif x0 is not None:
                out, eits = self.LG.solve_x0(g, vp, dt, x0)
            else:
                out, eits = self.LG.solve(g, vp, dt)
            er = self.p.solves[n0:]
            del self.p.solves[n0:]
            rec["energy"] = er[-1] if er else None
        jax.block_until_ready(out)
        rec.update(vcycles=int(rec["mom_its"]) + int(eits), energy_its=int(eits), wall_s=time.perf_counter() - t1,
                   rel_true=(rec["energy"] or {}).get("rel_true") if self.LG is not None else rec["mom_rel"], fixed=False)
        self.p.solves.append(rec)
        return out, rec["vcycles"]

    def solve(self, g, v, dt, cycles=None):
        assert cycles is None, "fixed-cycle solves are not defined for L_mu"
        return self._solve(g, v, dt, self.JH.SOLVE_TOL, None, "plain")

    def solve_x0(self, g, v, dt, x0=None):
        return self._solve(g, v, dt, self.JH.SOLVE_TOL, x0, "x0")

    def solve_tx(self, g, v, dt, tol, x0=None, warm=False):
        return self._solve(g, v, dt, tol, x0, "tx")


def make_prob(cx, part="lambda0"):
    """Prob3D with Lmake selecting the linear part ('lambda0' = the locked L3D, unchanged)"""
    import jaxfluids_heat as JH
    assert part in LINEAR_PARTS, part

    class ProbS8(JH.Prob3D):
        linear_part = part

        def Lmake(self, u):
            if part == "lambda0":
                return JH.L3D(self, u)
            if getattr(self, "_lin", None) is None:
                self._lin = LinOps(self)
            return LS8(self, u, part, self._lin)
    return ProbS8(cx, cx.norm_weights)


def power_rho(apply, u_shape, jnp, n=60, seed=7001):
    """spectral-radius estimate |L v| / |v| by power iteration (the records' rule, 40-60 iterations)"""
    import numpy as np
    v = jnp.asarray(np.random.default_rng(seed).standard_normal(u_shape))
    lam = 0.0
    for _ in range(int(n)):
        w = apply(v)
        nw = float(jnp.linalg.norm(w))
        if nw == 0.0:
            return 0.0
        lam = nw / float(jnp.linalg.norm(v))
        v = w / nw
    return lam
