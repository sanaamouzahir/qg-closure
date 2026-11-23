"""v2_ops3d.py -- v2_unroll.Ops of the REAL 3-D problem (integrators/rhs/jaxfluids_heat.Prob3D + L3D) of a live scheme.
  f(u)            prob._f (the scheme's f: full residual, autonomous)
  jG(uP, v)       prob._jG (the exact heat Jacobian L(uP) v; pure jax, differentiable in uP)
  solve           L3D(prob, uP).solve_tx(g, y, h, tol): the production energy-row reduction + MG-preconditioned GMRES at
                  an EXPLICIT tolerance (spec v1 9: tight 1e-12); one L3D per iterate (cached for the pass's two solves)
  solve_T         (I - gT h L(uP)^T) mu = b.  L(uP) has non-zero OUTPUT rows only in the energy row (L3D.solve keeps
                  rows 0-3 of the right side), so L^T mu = J^T (e4 mu4): the scalar system
                      mu4 - gT h [J^T (e4 mu4)]_4 = b4         (right-preconditioned GMRES, jaxfluids_heat._gmres_right)
                  then mu_(0:4) = b_(0:4) + gT h [J^T (e4 mu4)]_(0:4).  J^T by jax.vjp of v -> jG(uP, v).
                  Preconditioner: the forward one is M(r) = D mg(r) ~ B^-1 (B = I - g h L_EE, Picard part K_P
                  symmetric: B_P = (D - g h K_P) D^-1); B_P^T = D^-1 B_P D, so M_T(r) = mg(D r) ~ (B^T)^-1.
  w, kappa, gamma, dx   the stop-norm weights (prob.w), sch.fields.kappa, sch.fields.g, sch.fields.dx
Checked on the GPU by the stage-C smoke: phi_forward vs rhem3.phi_increment (tight), the dot test vs
rhem3.pass_map_full, the transposed solve's true residual."""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import v2_unroll as U  # noqa: E402
from v2_guard import guarded  # noqa: E402

TIGHT = 1.0e-12
TOL_T = 1.0e-9
MAXIT = 80
MAXIT_T = 200


class Ops3D(U.Ops):
    def __init__(self, sch, tol=TIGHT, tol_T=TOL_T, maxit=MAXIT_T):
        import jax
        import jax.numpy as jnp
        pr = sch.prob_raw
        self.sch, self.pr, self.tol, self.tol_T, self.maxit = sch, pr, float(tol), float(tol_T), int(maxit)
        self._L = (None, None)
        self.stats = dict(n_solve=0, n_solve_T=0, its_T=0, worst_rel_T=0.0)
        jG = pr._jG
        self._JT = jax.jit(lambda uP, m: jax.vjp(lambda v: jG(uP, v), jnp.zeros_like(uP))[1](m)[0])
        fl = sch.fields
        U.Ops.__init__(self, pr._f, jG, self._solve, self._solve_T, w=pr.w,
                       kappa=(lambda u: fl.kappa(u)), gamma=float(fl.g), dx=tuple(float(x) for x in fl.dx))

    def _Lof(self, uP):
        """ONLY inside guarded(self.pr): builds / re-arms this iterate's L (L3D writes ops.un, force_exact_5field and
        the cached kernels' er: re-asserted for THIS L before every use, restored by the guard afterwards)"""
        if self._L[0] is not uP:
            self._L = (uP, self.pr.Lmake(uP))
        L = self._L[1]
        self.pr.ops.un = uP                              # EnergyRow('exact').coupling reads J_G at ops.un
        self.pr.ops.force_exact_5field = True
        L.kern.er = L.er
        return L

    def _solve(self, g, uP, y, h):
        with guarded(self.pr):
            L = self._Lof(uP)
            w, _ = L.solve_tx(g, y, float(h), self.tol)
        self.stats["n_solve"] += 1
        return w

    def JT(self, uP, m5):
        import jax.numpy as jnp
        if jnp.iscomplexobj(m5):
            return self._JT(uP, jnp.real(m5)) + 1j * self._JT(uP, jnp.imag(m5))
        return self._JT(uP, m5)

    def _solve_T(self, gT, uP, b, h):
        import jax.numpy as jnp
        from integrators.rhs import jaxfluids_heat as JH
        with guarded(self.pr):
            return self._solve_T_in(JH, gT, uP, b, h)

    def _solve_T_in(self, JH, gT, uP, b, h):
        import jax.numpy as jnp
        L = self._Lof(uP)
        h = float(h)
        cz = isinstance(gT, complex) or bool(jnp.iscomplexobj(b))
        b = b.astype(jnp.complex128) if cz else b
        c, dS = L._setup(gT, h)
        if cz:
            c = c.astype(jnp.complex128)
        D = L.erp.D
        z5 = jnp.zeros_like(b)

        def T(m):
            return m - (gT * h) * self.JT(uP, z5.at[4].set(m))[4]

        def MT(r):
            return L.x3k["mg_apply"](L.erp.params, c, h, dS, D * r)
        m4, its, rel, _ = JH._gmres_right(jnp, T, MT, b[4], self.tol_T, self.maxit)
        full = self.JT(uP, z5.at[4].set(m4))
        mu = (b + (gT * h) * full).at[4].set(m4)
        self.stats["n_solve_T"] += 1
        self.stats["its_T"] += int(its)
        self.stats["worst_rel_T"] = max(self.stats["worst_rel_T"], float(rel))
        return mu

    def residual_T(self, gT, uP, b, h, mu):
        """|(I - gT h L^T) mu - b| / |b| (Euclidean), the independent check of the transposed solve"""
        import jax.numpy as jnp
        r = mu - (gT * float(h)) * self.JT(uP, mu) - b
        return float(jnp.linalg.norm(r) / jnp.linalg.norm(b))
