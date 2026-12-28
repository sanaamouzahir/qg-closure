"""s8_methods.py -- the NEW Section-8 comparators for d = 1, 2, 3 (spec HERM Part I Section 8, Stage 0): SBDF4, SBDF5,
ARK5(4)8L[2]SA, Adams-Pade five-step (both Thm. 4.1 propagators), Enright k = 3 (full implicit, Newton-Krylov).

Framework: the one of integrators/baseline/ark4.py (the existing 3-D ARK3 / ARK4 comparators): RHS only, the problem
interface of integrators/scheme/rhem2.py / rhs/jaxfluids_heat.Prob3D:
    p.f(u, t), p.jvp(u, v, t), p.ft(u, t), p.norm(v), p.admissible(u), p.Lmake(u) -> L with L.apply(v) and
    L.solve(g, v, dt) -> (w, its) solving (I - g dt L) w = v (g real or complex; complex v allowed), p.solves (list of
    per-solve records, optional).  numpy or jax.numpy arrays: the SAME classes run the scalar / 1-D verification on numpy
    problems and the 2-D / 3-D cases on Prob3D (L = L_lambda0, or L_lambda0 + L_mu of s8_linear.py).
Split (spec rule 1.1, = ark4.py): L_n = p.Lmake(u_n), frozen over the step; explicit part N_n(u) = f(u) - L_n u, evaluated
with the CURRENT L_n also at the stored past levels (multistep methods); Adams-Pade uses the same L_n in Z = h L_n.
Counting: integrators.tools.ledger3d keys as ark4.py (f, L_form[3d], L_apply, solve_r / solve_c + gmres_it_* /
solve_setup_* from the adapter's per-solve record, vector ops '<kind>[n=<n>]'), plus 'jv' (Enright J actions).  Counters
self.c: n_f, n_L, n_Lform, n_S_real, n_S_cplx, n_J, n_steps (+ Enright n_newton, n_gmres_outer).
Start of the multistep methods (spec rule 1.4 as RULED 28 Dec): the starting levels are handed in by the caller
(march_multistep(..., levels=[(t0,u0), (t1,u1), ...])).  Two providers in this package: s8_herm31new.ramp_levels (the
HERM(1,2) start-up ramp of the locked rhem3 scheme, DEFAULT for production, start-up work recorded apart) and
'reference' values (switch, OFF by default; used only in the order verification of test_s8_verify.py, stated there).
Pure python at import (numpy imported lazily for the small dense work of Adams-Pade roots)."""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
if SI not in sys.path:
    sys.path.append(SI)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from integrators.tools import ledger3d as LG  # noqa: E402
import s8_coef as K  # noqa: E402

START_PROVIDERS = ("herm12_ramp", "reference")
START_DEFAULT = "herm12_ramp"            # Sanaa 28 Dec: same start-up as HERM(3,1); the reference switch stays OFF


def _size(v):
    s = getattr(v, "size", None)
    return int(s) if s is not None else 1


class _Base:
    """counted primitives (ark4.ARK4's, plus complex solves and J actions)"""
    name = "base"
    order = None
    steps_needed = 1                      # levels the method needs (u_n, u_n-1, ...)

    def __init__(self, prob, ledger=None, timer=None):
        self.p = prob
        self.led = ledger if ledger is not None else LG.Ledger()
        self.timer = timer if timer is not None else LG.SyncTimer(False)
        self.c = {"n_f": 0, "n_L": 0, "n_Lform": 0, "n_S_real": 0, "n_S_cplx": 0, "n_J": 0, "n_steps": 0}

    def _f(self, u, t):
        self.c["n_f"] += 1
        with self.led.atomic("f"):
            return self.timer.time("f", self.p.f, u, t)

    def _Lform(self, u):
        self.c["n_Lform"] += 1
        with self.led.atomic("L_form[3d]"):
            return self.timer.time("L_form[3d]", self.p.Lmake, u)

    def _Lv(self, L, v):
        self.c["n_L"] += 1
        with self.led.atomic("L_apply"):
            return self.timer.time("L_apply", L.apply, v)

    def _Jv(self, u, v, t):
        self.c["n_J"] += 1
        with self.led.atomic("jv"):
            return self.timer.time("jv", self.p.jvp, u, v, t)

    def _solve(self, L, g, v, h):
        cplx = isinstance(g, complex)
        kind = "c" if cplx else "r"
        self.c["n_S_cplx" if cplx else "n_S_real"] += 1
        ss = getattr(self.p, "solves", None)
        n0 = len(ss) if isinstance(ss, list) else None
        fresh = LG.setup_is_fresh(L, g, h)
        with self.led.atomic("solve_" + kind):
            w, _ = self.timer.time("solve_" + kind, L.solve, g, v, h)
        ss = getattr(self.p, "solves", None)
        rec = ss[-1] if (n0 is not None and isinstance(ss, list) and len(ss) > n0) else None
        LG.charge_solve_inner(self.led, kind, rec, fresh)
        return w

    def _V(self, kind, n, k=1):
        if k:
            self.led.charge(LG.vkey(kind, n), int(k))


# ================================================================================================ ARK5(4)8L[2]SA
class ARK5(_Base):
    """ARK5(4)8L[2]SA (Kennedy-Carpenter), exactly the structure of ark4.ARK4 with S = 8, gamma = 41/200: stage 1
    explicit; stages i = 2..8 U_i = (I - gamma h L_n)^-1 [u_n + h sum_{j<i} AE_ij N(U_j) + h sum_{j<i} AI_ij L_n U_j];
    u_n+1 = u_n + h sum b_i (N(U_i) + L_n U_i).  Per step: 8 f, 1 L form, 16 L applications, 7 real solves."""
    name = "ARK5"
    order = 5
    S = 8
    G = float(K.ARK5_GAMMA)
    AE = K.to_float(K.ARK5_AE)
    AI = K.to_float(K.ARK5_AI)
    BW = K.to_float(K.ARK5_B)
    BHAT = K.to_float(K.ARK5_BHAT)
    CN = K.to_float(K.ARK5_C)

    def _N(self, L, u, t):
        self._V("axpy", _size(u))
        return self._f(u, t) - self._Lv(L, u)

    def _stages(self, un, t, h):
        n = _size(un)
        L = self._Lform(un)
        NN = [self._N(L, un, t)]
        LU = [self._Lv(L, un)]
        for i in range(1, self.S):
            rhs = un + h * sum(self.AE[i][j] * NN[j] for j in range(i)) + h * sum(self.AI[i][j] * LU[j] for j in range(i))
            self._V("axpy", n, 2 * i + 2)
            Ui = self._solve(L, self.G, rhs, h)
            NN.append(self._N(L, Ui, t + self.CN[i] * h))
            LU.append(self._Lv(L, Ui))
        return NN, LU

    def step(self, un, t, h):
        NN, LU = self._stages(un, t, h)
        self._V("axpy", _size(un), 2 * self.S + 1)
        self.c["n_steps"] += 1
        return un + h * sum(self.BW[i] * (NN[i] + LU[i]) for i in range(self.S))

    def step_est(self, un, t, h):
        NN, LU = self._stages(un, t, h)
        u1 = un + h * sum(self.BW[i] * (NN[i] + LU[i]) for i in range(self.S))
        u2 = un + h * sum(self.BHAT[i] * (NN[i] + LU[i]) for i in range(self.S))
        self._V("axpy", _size(un), 2 * (2 * self.S + 1) + 1)
        self._V("norm", _size(un))
        self.c["n_steps"] += 1
        return u1, self.p.norm(u1 - u2)


# ================================================================================================ multistep base
class _Multistep(_Base):
    """history H = [(t, u, f(u,t)), ...] newest first, kept at length steps_needed; f of every level stored once"""

    def init_history(self, levels):
        """levels: [(t0, u0), (t1, u1), ...] oldest first, at least steps_needed; f evaluated here is START-UP work
        (charged under component 'start', counted in self.c_start, never in C)"""
        if len(levels) < self.steps_needed:
            raise ValueError("%s needs %d starting levels, got %d" % (self.name, self.steps_needed, len(levels)))
        lv = levels[-self.steps_needed:]
        c0 = dict(self.c)
        with self.led.component("start", sticky=True):
            self.H = [(t, u, self._f(u, t)) for (t, u) in reversed(lv)]
        self.c_start = {k: self.c[k] - c0[k] for k in self.c}
        self.c = c0
        return self.H[0][0], self.H[0][1]

    def push(self, t, u):
        self.H = [(t, u, self._f(u, t))] + self.H[:self.steps_needed - 1]


class SBDF(_Multistep):
    """SBDF-k: alpha_0 u+ = sum_{j>=1} (-alpha_j) u_{n+1-j} + h (L_n u+ + sum_j beta_j N_n(u_{n+1-j})) with
    N_n(u) = f(u) - L_n u (current L_n on every stored level).  Since N_n is affine in u, the explicit part is
    h (sum_j beta_j f_{n+1-j}) - h L_n (sum_j beta_j u_{n+1-j}): ONE L application per step.  Step:
    u+ = (I - (h / alpha_0) L_n)^-1 [ (1 / alpha_0) (sum_j -alpha_j u_{n+1-j} + h sum_j beta_j f_{n+1-j}
                                                   - h L_n sum_j beta_j u_{n+1-j}) ]
    Per step: 1 f (new level), 1 L form, 1 L application, 1 real solve with g = 1 / alpha_0."""

    def __init__(self, prob, k, **kw):
        super().__init__(prob, **kw)
        a, b = K.sbdf(k)
        self.k = k
        self.name = "SBDF%d" % k
        self.order = k
        self.steps_needed = k
        self.alpha, self.beta = K.to_float(a), K.to_float(b)
        self.g = 1.0 / self.alpha[0]

    def step(self, h):
        (tn, un, fn) = self.H[0]
        n = _size(un)
        L = self._Lform(un)
        xu = sum(self.beta[j] * self.H[j - 1][1] for j in range(1, self.k + 1))
        xf = sum(self.beta[j] * self.H[j - 1][2] for j in range(1, self.k + 1))
        bd = sum(-self.alpha[j] * self.H[j - 1][1] for j in range(1, self.k + 1))
        rhs = self.g * (bd + h * xf - h * self._Lv(L, xu))
        self._V("axpy", n, 3 * self.k + 3)
        u1 = self._solve(L, self.g, rhs, h)
        self.c["n_steps"] += 1
        self.push(tn + h, u1)
        return u1


# ================================================================================================ Adams-Pade
class AdamsPade(_Multistep):
    """p-step Adams-Pade method of Auzinger-Lapinska (2012) (3.8): Q(Z) u+ = P(Z) u_n + h sum_{k<p} P_k(Z) (nabla^k G)_n,
    Z = h L_n, G_{n-j} = f(u_{n-j}) - L_n u_{n-j}, R = P/Q = Pade(mu, nu), (mu, nu) = Thm. 4.1 variant 'i' (p-2, p-1) or
    'ii' (p-1, p).  deg P = mu < nu and deg P_k = nu - 1 (checked), so every P./Q is a PROPER rational function and the
    step is evaluated POLEWISE (no power of Z is ever applied):  with Q(z) = prod_i (1 - g_i z),
        P(z)/Q(z) = sum_i a_i / (1 - g_i z),  P_k(z)/Q(z) = sum_i b_ki / (1 - g_i z)   (residues at z = 1/g_i),
        u+ = sum_i (I - g_i Z)^-1 [ a_i u_n + h sum_k b_ki (nabla^k F)_n - h L_n (sum_k b_ki (nabla^k U)_n) ],
    a conjugate pair of poles = ONE complex solve, contribution 2 Re(.).  Per step: 1 f, 1 L form, one L application
    per real pole and two per complex pole (real and imaginary part), one solve per real pole / conjugate pair.
    Poles: numpy roots of Q in float64, then the residues by exact evaluation of P, P_k and Q' at the float pole."""

    def __init__(self, prob, p=5, variant="i", **kw):
        super().__init__(prob, **kw)
        import numpy as np
        if variant not in K.AP_VARIANTS:
            raise ValueError("Adams-Pade variant must be one of %s (Thm. 4.1)" % list(K.AP_VARIANTS))
        mu, nu = K.AP_VARIANTS[variant](p)
        P, Q, Pk = K.adams_pade(p, mu, nu)
        assert len(P) - 1 == mu and len(Q) - 1 == nu and all(len(x) - 1 <= nu - 1 for x in Pk)
        self.p_steps, self.mu, self.nu, self.variant = p, mu, nu, variant
        self.name = "AdamsPade%d_%s_P%d%d" % (p, variant, mu, nu)
        self.order = p
        self.steps_needed = p
        dQ = [Q[j] * j for j in range(1, len(Q))]
        try:                                                         # poles and residues at 50 digits, then rounded:
            import mpmath as mp                                      # np.roots alone left |sum a_i - R(0)| = 8e-13 for
            mp.mp.dps = 50                                           # Pade(4,5), a consistency defect that grows ~N
            roots = mp.polyroots([mp.mpf(c.numerator) / c.denominator for c in reversed(Q)], maxsteps=200, extraprec=200)
            cx = lambda c: mp.mpf(c.numerator) / c.denominator       # noqa: E731
            self.pole_precision = "mpmath %s, 50 digits" % mp.__version__
        except ImportError:
            mp = None
            roots = np.roots([float(c) for c in reversed(Q)])
            cx = complex                                             # noqa: E731
            self.pole_precision = "numpy float64 (mpmath not importable)"

        def ev(poly, z):
            s = 0
            for c in reversed(poly):
                s = s * z + cx(c)
            return s
        poles = []
        for z in roots:
            if complex(z).imag < -1e-12:
                continue                                             # its conjugate carries the pair
            g = 1 / z
            # 1/(1 - g w) has residue -1/g at w = z; P/Q has residue P(z)/Q'(z) -> coefficient a = -g P(z)/Q'(z)
            a = complex(-g * ev(P, z) / ev(dQ, z))
            b = [complex(-g * ev(x, z) / ev(dQ, z)) for x in Pk]
            g = complex(g)
            pair = abs(complex(z).imag) > 1e-12
            poles.append(dict(g=(g if pair else g.real), a=(a if pair else a.real), b=[(x if pair else x.real) for x in b],
                              pair=pair))
        self.poles = poles
        # consistency defects of the float coefficients (record; test_s8_coef asserts them): sum of the residues of P/Q
        # = R(0) = 1 and of P_k/Q = gamma_k(0) (the Adams-Bashforth weights)
        sa = sum((2 * pl["a"].real if pl["pair"] else pl["a"]) for pl in poles)
        sb = [sum((2 * pl["b"][k].real if pl["pair"] else pl["b"][k]) for pl in poles) for k in range(p)]
        self.consistency = dict(R0=abs(sa - 1.0), gamma=[abs(sb[k] - float(K.ADAMS_GAMMA[k])) for k in range(p)])
        self.Pc, self.Qc, self.Pkc = K.to_float(P), K.to_float(Q), [K.to_float(x) for x in Pk]

    def _nabla(self, X):
        """backward differences (nabla^k X)_n, k = 0 .. p-1, of the newest-first list X"""
        out, cur = [], list(X)
        for k in range(self.p_steps):
            out.append(cur[0])
            cur = [cur[i] - cur[i + 1] for i in range(len(cur) - 1)]
        return out

    def step(self, h):
        (tn, un, fn) = self.H[0]
        n = _size(un)
        L = self._Lform(un)
        dU = self._nabla([x[1] for x in self.H])
        dF = self._nabla([x[2] for x in self.H])
        self._V("axpy", n, self.p_steps * (self.p_steps - 1))        # the two difference tables
        u1 = 0.0 * un
        for pl in self.poles:
            xu = sum(pl["b"][k] * dU[k] for k in range(self.p_steps))
            xf = sum(pl["b"][k] * dF[k] for k in range(self.p_steps))
            if pl["pair"]:
                Lx = self._Lv(L, xu.real) + 1j * self._Lv(L, xu.imag)
            else:
                Lx = self._Lv(L, xu)
            rhs = pl["a"] * un + h * xf - h * Lx
            self._V("caxpy" if pl["pair"] else "axpy", n, 2 * self.p_steps + 3)
            w = self._solve(L, pl["g"], rhs, h)
            u1 = u1 + (2.0 * w.real if pl["pair"] else w)
            self._V("axpy", n, 1)
        self.c["n_steps"] += 1
        self.push(tn + h, u1)
        return u1


# ================================================================================================ Enright k = 3
ENR_NEWTON_TOL = 3.0e-10      # = HERM's floor tau (g10p newton_tol / piece_floor): |delta_l| <= tol (1 + |y_l|)
ENR_NEWTON_MAXIT = 60         # = HERM's pass cap
ENR_GMRES_TOL = 1.0e-12       # = the existing ARK runs' linear tolerance (spec rule 1.3)
ENR_GMRES_MAXIT = 200


class StepFailed(Exception):
    pass


class Enright3(_Multistep):
    """Enright (1974) k = 3, order 5, FULL right-hand side implicit (no L in the formula), eq. (15):
        y+ = y_n + h (b0 f(y+) + b1 f_n + b2 f_n-1 + b3 f_n-2) + h^2 g0 y''(y+),   y'' = J(y) f(y) + f_t(y).
    Newton (Enright's modified Newton-Raphson, eq. (16)):  W (y_{l+1} - y_l) = -y_l + h b0 f(y_l) + h^2 g0 y''(y_l) + c,
        c = y_n + h (b1 f_n + b2 f_n-1 + b3 f_n-2),   W = I - h b0 J - h^2 g0 J^2,   J = J(y_0) FROZEN over the step's
    Newton iterations (Enright re-forms W only on convergence difficulty; here once per step, matrix-free).
    Matrix action: W v = v - h b0 (J v) - h^2 g0 J (J v): TWO J actions (jax.jvp of f at y_0) per GMRES iteration.
    Residual: f(y_l) (1 f) and y''(y_l) = J(y_l) f(y_l) + f_t (1 J action at the iterate) per Newton iteration.
    Linear solver: flexible right-preconditioned GMRES (rhs/jaxfluids_heat._gmres_right: it keeps Z = M V, i.e. FGMRES),
    stop on the TRUE relative residual <= ENR_GMRES_TOL, cap ENR_GMRES_MAXIT.
    Preconditioner (switch precond): 'L' = (I - a h L)(I - conj(a) h L) with 1 - b0 z - g0 z^2 = (1 - a z)(1 - conj(a) z)
        (b0^2 + 4 g0 < 0: a conjugate pair), L = prob.Lmake(y_0) (3-D: L_lambda0 + L_mu of s8_linear, or L_lambda0),
        applied as 2 Re[ a/(a - conj a) (I - a h L)^-1 v ]: ONE complex shifted solve (the HERM(3,1) MG path); 'none'.
    Newton stop: |delta_l| <= ENR_NEWTON_TOL (1 + |y_{l+1}|); fail (StepFailed, the run stops: fixed steps) at a
    contraction ratio |delta_l| / |delta_{l-1}| > 1 for l >= 2, a non-finite iterate, or ENR_NEWTON_MAXIT iterations.
    Predictor y_0 = 3 y_n - 3 y_n-1 + y_n-2 (quadratic extrapolation of the stored levels; no extra work).
    Counted: every f, every J action (n_J, incl. those inside GMRES), every shifted solve (n_S_cplx), GMRES iterations
    (n_gmres_outer), Newton iterations (n_newton)."""
    name = "Enright3"
    order = 5
    steps_needed = 3

    def __init__(self, prob, precond="L", gmres=None, **kw):
        super().__init__(prob, **kw)
        e = K.ENRIGHT3_TABLE1
        self.b = K.to_float(e["beta"])
        self.g0 = float(e["gamma0"])
        if precond not in ("L", "none"):
            raise ValueError(precond)
        self.precond = precond
        disc = complex(self.b[0] ** 2 + 4.0 * self.g0)
        assert disc.real < 0, "Enright k=3: expected a conjugate pair of factor roots"
        # 1 - b0 z - g0 z^2 = (1 - a z)(1 - abar z): a + abar = b0, a abar = -g0
        self.a = complex(self.b[0] / 2.0, math.sqrt(-disc.real) / 2.0)
        self.gm = gmres
        self.c.update(n_newton=0, n_gmres_outer=0)
        self.newton_log = []

    def _gmres(self):
        if self.gm is not None:
            return self.gm
        from integrators.rhs.jaxfluids_heat import _gmres_right
        return _gmres_right

    def step(self, h):
        (tn, yn, fn), (_, ym, fm), (_, yq, fq) = self.H
        t1 = tn + h
        p = self.p
        xp = getattr(p, "xp", None)
        if xp is None:
            import numpy as xp
        n = _size(yn)
        c = yn + h * (self.b[1] * fn + self.b[2] * fm + self.b[3] * fq)
        y = 3.0 * yn - 3.0 * ym + yq
        self._V("axpy", n, 6)
        y0 = y
        b0h, g0h2 = self.b[0] * h, self.g0 * h * h
        L = self._Lform(y0) if self.precond == "L" else None
        A = self.a / (self.a - self.a.conjugate())

        def Wv(v):
            jv = self._Jv(y0, v, t1)
            jjv = self._Jv(y0, jv, t1)
            return v - b0h * jv - g0h2 * jjv

        def M(v):
            if L is None:
                return v
            w = self._solve(L, self.a, v.astype(complex) if hasattr(v, "astype") else complex(v), h)
            return 2.0 * (A * w).real

        gm = self._gmres()
        nd_prev, rec = None, dict(t=t1, it=[])
        for it in range(ENR_NEWTON_MAXIT):
            fy = self._f(y, t1)
            ypp = self._Jv(y, fy, t1) + p.ft(y, t1)
            res = -y + b0h * fy + g0h2 * ypp + c
            self._V("axpy", n, 4)
            delta, its, rel, nA = gm(xp, Wv, M, res, ENR_GMRES_TOL, ENR_GMRES_MAXIT)
            self.c["n_gmres_outer"] += int(its)
            self.c["n_newton"] += 1
            if rel is not None and rel > ENR_GMRES_TOL * 10:
                rec["gmres_not_converged"] = float(rel)
            y = y + delta
            nd = float(p.norm(delta))
            rec["it"].append(dict(nd=nd, gmres_its=int(its), gmres_rel=rel))
            if not math.isfinite(nd) or not bool(xp.all(xp.isfinite(y))):
                self.newton_log.append(dict(rec, fail="nonfinite"))
                raise StepFailed("Enright: non-finite Newton iterate at t %.6g" % t1)
            if nd <= ENR_NEWTON_TOL * (1.0 + float(p.norm(y))):
                break
            if it >= 1 and nd_prev is not None and nd > nd_prev:
                self.newton_log.append(dict(rec, fail="ratio_gt1"))
                raise StepFailed("Enright: Newton ratio > 1 at t %.6g" % t1)
            nd_prev = nd
        else:
            self.newton_log.append(dict(rec, fail="maxit"))
            raise StepFailed("Enright: Newton did not converge in %d iterations at t %.6g" % (ENR_NEWTON_MAXIT, t1))
        self.newton_log.append(rec)
        self.c["n_steps"] += 1
        self.push(t1, y)
        return y


# ================================================================================================ marches
def march_onestep(sch, u0, t0, h, nsteps, guard=1e6):
    """constant-step march of a one-step comparator (ARK5): ark3.march's guards (non-finite, blow-up, inadmissible)"""
    p = sch.p
    u, t = u0, t0
    n0 = p.norm(u0)
    for k in range(1, nsteps + 1):
        u1 = sch.step(u, t, h)
        nu = p.norm(u1)
        if not math.isfinite(nu):
            return {"status": "nonfinite", "u": u, "t": t, "steps": k - 1}
        if nu > guard * (1.0 + n0):
            return {"status": "blowup", "u": u, "t": t, "steps": k - 1}
        if not p.admissible(u1):
            return {"status": "inadmissible", "u": u, "t": t, "steps": k - 1}
        u, t = u1, t0 + k * h
    return {"status": "ok", "u": u, "t": t, "steps": nsteps}


def march_multistep(sch, levels, h, nsteps_total, guard=1e6):
    """levels [(t0, u0), ..., (t_{s-1}, u_{s-1})] at spacing h (oldest first; s = sch.steps_needed); march to
    t0 + nsteps_total h.  The steps that produced the levels are START-UP (not counted here).  Same guards as
    march_onestep; Enright's StepFailed -> status 'step_failed'."""
    p = sch.p
    t, u = sch.init_history(levels)
    t0 = levels[0][0]
    n0 = p.norm(levels[0][1])
    k0 = sch.steps_needed - 1
    for k in range(k0 + 1, nsteps_total + 1):
        try:
            u1 = sch.step(h)
        except StepFailed as ex:
            return {"status": "step_failed", "reason": str(ex), "u": u, "t": t, "steps": k - 1}
        nu = p.norm(u1)
        if not math.isfinite(nu):
            return {"status": "nonfinite", "u": u, "t": t, "steps": k - 1}
        if nu > guard * (1.0 + n0):
            return {"status": "blowup", "u": u, "t": t, "steps": k - 1}
        if not p.admissible(u1):
            return {"status": "inadmissible", "u": u, "t": t, "steps": k - 1}
        u, t = u1, t0 + k * h
    return {"status": "ok", "u": u, "t": t, "steps": nsteps_total}


def make(name, prob, **kw):
    """the registry of the NEW comparators"""
    if name == "ARK5":
        return ARK5(prob, **kw)
    if name == "SBDF4":
        return SBDF(prob, 4, **kw)
    if name == "SBDF5":
        return SBDF(prob, 5, **kw)
    if name == "AdamsPade5_i":
        return AdamsPade(prob, 5, "i", **kw)
    if name == "AdamsPade5_ii":
        return AdamsPade(prob, 5, "ii", **kw)
    if name == "Enright3":
        return Enright3(prob, **kw)
    raise KeyError(name)


NAMES = ("ARK5", "SBDF4", "SBDF5", "AdamsPade5_i", "AdamsPade5_ii", "Enright3")
