"""IMEX competitors: _Split convention (L_n = L(u_n) frozen over the step, N = f - L_n u), SBDF2, CNAB2, ARK3 (+ embedded estimate)."""
import numpy as np, math
from fractions import Fraction as Fr
from ..base import Integrator
from ..linear.solvers import newton

class _Split:
    """mixin: split quantities with the frozen L_n."""
    def _split(self, un):
        Ln = self._L(un); return Ln
    def _N(self, Ln, u, t):
        return self._f(u, t) - self._Lv(Ln, u)

class SBDF2(Integrator, _Split):
    name = 'SBDF2'; family = 'imex'; order = 2; nhist = 1
    def step(self, t, h):
        (tn, un), (tm, um) = self.hist[-1], self.hist[-2]; Ln = self._split(un); I = self._eye()
        Nn, Nm = self._N(Ln, un, tn), self._N(Ln, um, tm)
        rhs = (4 * un - um) / 3 + 2 / 3 * h * (2 * Nn - Nm)
        return self.lin.heat_solve(I - 2 / 3 * h * Ln, rhs)

class CNAB2(Integrator, _Split):
    name = 'CNAB2'; family = 'imex'; order = 2; nhist = 1
    def step(self, t, h):
        (tn, un), (tm, um) = self.hist[-1], self.hist[-2]; Ln = self._split(un); I = self._eye()
        Nn, Nm = self._N(Ln, un, tn), self._N(Ln, um, tm)
        rhs = un + 0.5 * h * self._Lv(Ln, un) + h * (1.5 * Nn - 0.5 * Nm)
        return self.lin.heat_solve(I - 0.5 * h * Ln, rhs)

class ARK3(Integrator, _Split):
    """ARS(3,4,3) of Ascher-Ruuth-Spiteri (1997): implicit (SDIRK, gamma) for L_n u, explicit for N."""
    name = 'ARK3'; family = 'imex'; order = 3; nhist = 0
    g = 0.4358665215
    b1 = -1.5 * g * g + 4 * g - 0.25; b2 = 1.5 * g * g - 5 * g + 1.25
    AI = [[0, 0, 0, 0], [0, g, 0, 0], [0, (1 - g) / 2, g, 0], [0, b1, b2, g]]
    AE = [[0, 0, 0, 0], [g, 0, 0, 0], [0.3212788860, 0.3966543747, 0, 0], [-0.105858296, 0.5529291479, 0.5529291479, 0]]
    cn = [0, g, (1 + g) / 2, 1.0]; b = [0, b1, b2, g]
    def step(self, t, h):
        un = self.hist[-1][1]; Ln = self._split(un); I = self._eye(); g = self.g
        U = [un]; NN = [self._N(Ln, un, t)]; LU = [self._Lv(Ln, un)]
        for i in range(1, 4):
            rhs = un + h * sum(self.AE[i][j] * NN[j] for j in range(i)) + h * sum(self.AI[i][j] * LU[j] for j in range(1, i))
            Ui = self.lin.heat_solve(I - h * g * Ln, rhs)
            U.append(Ui); NN.append(self._N(Ln, Ui, t + self.cn[i] * h)); LU.append(self._Lv(Ln, Ui))
        return un + h * sum(self.b[i] * (NN[i] + LU[i]) for i in range(4))
    order_est = 2
    def step_est(self, t, h):
        """the step plus an embedded second-order estimate: bhat on the same stages with bhat_3 = 0, sum bhat = 1,
        sum bhat c = 1/2 (one linear combination of vectors already in hand; no extra stage)."""
        un = self.hist[-1][1]; Ln = self._split(un); I = self._eye(); g = self.g
        U = [un]; NN = [self._N(Ln, un, t)]; LU = [self._Lv(Ln, un)]
        for i in range(1, 4):
            rhs = un + h * sum(self.AE[i][j] * NN[j] for j in range(i)) + h * sum(self.AI[i][j] * LU[j] for j in range(1, i))
            Ui = self.lin.heat_solve(I - h * g * Ln, rhs)
            U.append(Ui); NN.append(self._N(Ln, Ui, t + self.cn[i] * h)); LU.append(self._Lv(Ln, Ui))
        c1, c2 = self.cn[1], self.cn[2]; bh2 = (0.5 - c1) / (c2 - c1); bh1 = 1.0 - bh2; bhat = [0.0, bh1, bh2, 0.0]
        u1 = un + h * sum(self.b[i] * (NN[i] + LU[i]) for i in range(4)); u2 = un + h * sum(bhat[i] * (NN[i] + LU[i]) for i in range(4))
        return u1, float(np.linalg.norm(u1 - u2))

# ============================================================ exponential (exact phi via the backend) ============

class ARK3NI(Integrator, _Split):
    """ARK3-NI: ARS(3,4,3) with NONLINEAR implicit stages — the implicit part is the full stiff term f_stiff(u) (the
    conduction term with its state-dependent kappa), solved by Newton in every implicit stage; the explicit part is
    f - f_stiff. Same tableau as ARK3. Unlike ARK3 (linearly implicit: L_n u implicit, f - L_n u explicit, hence a
    stability limit that shrinks with kappa_max/dx^2), ARK3-NI has no M-dependent stability limit, so the large-M claim
    is made against IMEX in both of its common forms (decision 18 Oct 18:55).
    Newton: same helper, same tolerance policy as SDIRK3 (newton_tol 1e-9), modified Newton frozen at u_n with refresh
    (opts chord=True) or full Newton (default), preconditioner = one heat solve with L_n (the frozen conduction Jacobian).
    Counting: f_stiff = 1 f, its tangent = 1 J (base._fs/_jvps); the Newton preconditioner solves = nS."""
    name = 'ARK3-NI'; family = 'imex'; order = 3; nhist = 0
    g = ARK3.g; AI = ARK3.AI; AE = ARK3.AE; cn = ARK3.cn; b = ARK3.b
    def _stages(self, t, h):
        un = self.hist[-1][1]; Ln = self._split(un); I = self._eye(); g = self.g
        fs0 = self._fs(un, t); U = [un]; S = [fs0]; NN = [self._f(un, t) - fs0]
        for i in range(1, 4):
            base = un + h * sum(self.AE[i][j] * NN[j] for j in range(i)) + h * sum(self.AI[i][j] * S[j] for j in range(1, i))
            ti = t + self.cn[i] * h
            G = lambda V, base=base, ti=ti: V - base - h * g * self._fs(V, ti)
            Jg = lambda V, ti=ti: I - h * g * self._jac_stiff(V, ti)
            jmv = lambda V, v, ti=ti: v - h * g * self._jvps(V, v, ti)
            guess = self._guess(U[-1] + h * g * S[-1] if i > 1 else un + h * g * fs0, un)
            Lg = Ln if self.opts.get('precond_at', 'guess') == 'un' else self._L(guess)      # preconditioner: the conduction Jacobian at the stage guess (forming L is free, as for every scheme)
            Ui, _ = newton(G, Jg, guess, self.lin, tol=self.opts.get('newton_tol', 1e-9), counters=self.c, precond=('shiftL', h * g, Lg), jmv=jmv, chord_at=self._chord(un))
            fsi = self._fs(Ui, ti); U.append(Ui); S.append(fsi); NN.append(self._f(Ui, ti) - fsi)
        return un, U, S, NN
    def _jac_stiff(self, u, t):
        """dense Jacobian of f_stiff (dense backend only; charged the n tangents it evaluates)"""
        n = u.size; J = np.empty((n, n))
        for j in range(n):
            e = np.zeros(n); e[j] = 1.0; J[:, j] = self.p.jvp_stiff(u, e, t); self.c.nJ += 1     # one tangent per evaluation (measured)
        return J
    def step(self, t, h):
        un, U, S, NN = self._stages(t, h)
        return un + h * sum(self.b[i] * (NN[i] + S[i]) for i in range(4))
    order_est = 2
    def step_est(self, t, h):
        """the step plus the same embedded second-order combination as ARK3 (no extra stage)"""
        un, U, S, NN = self._stages(t, h)
        c1, c2 = self.cn[1], self.cn[2]; bh2 = (0.5 - c1) / (c2 - c1); bh1 = 1.0 - bh2; bhat = [0.0, bh1, bh2, 0.0]
        u1 = un + h * sum(self.b[i] * (NN[i] + S[i]) for i in range(4)); u2 = un + h * sum(bhat[i] * (NN[i] + S[i]) for i in range(4))
        return u1, float(np.linalg.norm(u1 - u2))
