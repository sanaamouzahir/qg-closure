"""equations/base.py — the Equation contract every integrator sees: f(u,t) [alias rhs], L(u) [the stiff split operator,
dense n x n in 1-D], jvp (exact tangent by complex step), ft, jac, u0() [alias initial_state], admissible(u), T, n, name,
params (dict) and label (the run-name convention of io/naming.py). All right-hand sides are complex-step safe."""
import numpy as np

class Equation:
    """Autonomous-or-not ODE system u' = f(u, t) with a designated stiff split operator L(u) (dense n x n).
    Subclasses implement f, L, and optionally jac (default: complex-step), u0, T, name."""
    name = 'problem'; n = 0; T = 1.0
    def f(self, u, t): raise NotImplementedError
    def L(self, u): raise NotImplementedError
    def u0(self): raise NotImplementedError
    def f_stiff(self, u, t):
        """the NONLINEAR stiff part of f (what L linearises): f = f_stiff + f_rest. Needed by competitors that treat the
        stiff term implicitly with Newton (ARK3-NI). Default: the linear part L(u) u (exact for linear stiff terms);
        the families override it with their conduction term."""
        return self.L(u) @ u
    def jvp_stiff(self, u, v, t, h=1e-30):
        """exact tangent of f_stiff by complex step"""
        return np.imag(self.f_stiff(u.astype(complex) + 1j * h * v, t)) / h
    def admissible(self, u):
        """physical admissibility of a state (used only to guard initial guesses / predictors); default: finite."""
        return bool(np.all(np.isfinite(u)))
    # exact tangent by complex-step differentiation (f must be complex-safe: no abs/max on the state)
    def jvp(self, u, v, t, h=1e-30):
        return np.imag(self.f(u.astype(complex) + 1j * h * v, t)) / h
    def ft(self, u, t, h=1e-30):
        """partial derivative of f with respect to t (complex step); zero for autonomous problems."""
        if getattr(self, 'autonomous', True): return np.zeros_like(u)
        return np.imag(self.f(u, t + 1j * h)) / h
    jac_bw = None       # half-bandwidth of the FULL Jacobian of f when f is a local stencil (then _jac probes it with
                        # comb_period(n, jac_bw) tangents, v5); None = global coupling (F5: the diagnostic velocity is a cumulative
                        # sum of the whole field; acoustics: the two fields sit M apart) -> dense Jacobian by n tangents
    def jac(self, u, t):
        n = u.size; J = np.empty((n, n))
        for j in range(n):
            e = np.zeros(n); e[j] = 1.0
            J[:, j] = self.jvp(u, e, t)
        return J
    def dt_explicit(self, u, t=0.0, C=2.51):
        ev = np.linalg.eigvals(self.jac(u, t)); return C / np.max(np.abs(ev))
    def reference(self, T=None, rtol=1e-12, atol=1e-13):
        """High-accuracy reference by Radau (scipy) on the identical semi-discretisation."""
        from scipy.integrate import solve_ivp
        T = self.T if T is None else T
        key = ('ref', T, rtol)
        if not hasattr(self, '_cache'): self._cache = {}
        if key not in self._cache:
            sol = solve_ivp(lambda t, u: self.f(u, t), (0.0, T), self.u0(), method='Radau', rtol=rtol, atol=atol,
                            jac=lambda t, u: self.jac(u, t), dense_output=True)
            assert sol.success, sol.message
            self._cache[key] = sol
        return self._cache[key]
    def ref_at(self, t):
        return self.reference().sol(t)
    # ---- naming / parameters ----
    params = {}
    def label(self, N=None, Nt=None, tol=None):
        from ..io.naming import run_label
        return run_label(self, N=N, Nt=Nt, tol=tol)
    # ---- aliases (JAX-Fluids-style names) ----
    def rhs(self, u, t): return self.f(u, t)
    def initial_state(self): return self.u0()

def rel_err(u, uref):
    return np.linalg.norm(u - uref) / max(np.linalg.norm(uref), 1e-300)

Problem = Equation
