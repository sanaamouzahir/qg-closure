"""s8_methods.py -- the NEW 1-D comparators of Section 8 (spec HERM_partI_section8_spec_20261228, Sec. 1): ARK4, ARK5 (Kennedy &
Carpenter 2003), SBDF4, SBDF5, Adams-Pade five-step (Auzinger & Lapinska 2012). Coefficients: s8_coeffs.py (sources there).

CONVENTIONS (the lab's, unchanged; spec Sec. 1 rule 1)
  * Integrator subclasses of integrators/base.py: the problem is touched ONLY through the counted primitives (_f, _L, _Lv, the
    back-end's heat_solve), so n_k, the ledger and the pricing (hermes_core.price_record) are those of every 1-D comparator.
  * IMEX split as integrators/competitors/imex.py _Split: L_n = L(u_n) (here: the exact Jacobian of the diffusion term, Equation.L,
    'Lexact' settings) formed once per step and frozen over the step; L_n u implicit, N = f(u, t) - L_n u explicit.  Adams-Pade
    uses the same L_n in its rational coefficients (Z = h L_n) and G_m = f(u_m, t_m) - L_n u_m.
  * Multistep methods (SBDF4, SBDF5, Adams-Pade): the past N / G are re-formed with the CURRENT L_n every step (as SBDF2 / CNAB2 of
    the lab), one L application per past level; f(u_m, t_m) of a past level is kept from the step that produced it (one new f per
    step; SBDF2 of the lab re-evaluates it: same arithmetic, fewer counted f -- declared in the Stage 0 report).
  * One linear solve family: every implicit stage / step is the back-end's heat_solve on I - c h L_n (a direct cyclic-banded solve
    on the production back-end 'banded'); a complex shift is one complex solve counted nfactors = 2 (the convention of the lab's
    partial-fraction solves, Banded.rational_action / HERM's E^-1).
START (spec Sec. 1 rule 4 as decided by Sanaa 28 Dec, NEW_HERM31_AND_STARTUP_AS_PASTED.md)
  * multistep methods: option start_values = 'herm_ramp' (DEFAULT): the starting levels u(dt), ..., u(k dt) (k = nhist + 1, as many
    as the method needs) come from the start-up ramp of HERM(1,2) -- the LOCKED code path hermlocked.RHEM3HermLocked._ramp_history
    (substeps dt/16, dt/16, dt/8, dt/4, dt/2 to the first level, then two half-steps per further level, each a one-step-member
    solve with the ramp tolerance, halved on failure), run on a private hermLOCKED object (FLAGS_LOCKED) of the same problem and
    back-end.  The ramp is deterministic and level j does not depend on how many levels are asked, so every multistep method of
    the same case and dt receives the same starting values (test_s8.py checks it).  Its work is merged into this run's counters
    and ledger INSIDE the start (component 'start'), so Counters.start_counts / led_start hold it and hermes_core.price_record
    keeps it out of C (C_start column), exactly as the HERM ramp; the full ramp counters are kept in self.start_info.
    start_values = 'reference' (switch, OFF by default): the reference values (base.Integrator.practical_start -> start).
  * one-step methods (ARK4, ARK5): the lab protocol unchanged (PR.START 'ramp': the scheme's own substeps dt/16 ... dt/2)."""
import math
import numpy as np
from fractions import Fraction as Fr
from HighOrderIntegration.integrators.base import Integrator, Counters
from HighOrderIntegration.integrators.competitors.imex import _vec, _shift_ops
from HighOrderIntegration.benchmark import ledger as LG
import s8_coeffs as K

START_DEFAULT = 'herm_ramp'
START_CHOICES = ('herm_ramp', 'reference')


# ------------------------------------------------------------------ the start-up shared by the multistep methods
def herm_ramp_levels(problem, t0, u0, dt, nlevels, backend, piece_tol=False, budget=19):
    """the HERM(1,2) start-up ramp of hermLOCKED (locked code, private scheme object) -> (levels [(t, u)], helper scheme).
    piece_tol / budget do not enter the ramp (the ramp uses the ramp tolerance; the budget is the full-step exit rule); they are
    passed only so the helper is built exactly as the case's HERM(3,1)."""
    from HighOrderIntegration.integrators.sanaa import hermlocked as H
    flags = dict(H.FLAGS_LOCKED, piece_tol=bool(piece_tol), budget=int(budget))
    s = H.RHEM3HermLocked(problem, flags=flags, backend=backend)
    with LG.activate(s.c.led):
        with s.c.led.component('start'):
            lev = s._ramp_history(t0, np.asarray(u0, dtype=float).copy(), dt, int(nlevels))
    return [(float(t), np.array(u, dtype=float, copy=True)) for t, u in lev], s


class _MultistepStart:
    """practical_start of the multistep methods (the switch start_values)"""
    def practical_start(self, t0, u0, dt):
        mode = self.opts.get('start_values', START_DEFAULT)
        if mode not in START_CHOICES: raise ValueError(f'start_values {mode!r} not in {START_CHOICES}')
        if mode == 'reference':
            self.start_info = dict(start_values='reference')
            return Integrator.practical_start(self, t0, u0, dt)
        lev, s = herm_ramp_levels(self.p, t0, u0, dt, self.nhist + 1, type(self.lin), self.opts.get('ramp_piece_tol', False),
                                  self.opts.get('ramp_budget', 19))
        for k in Counters.START_COUNTERS: setattr(self.c, k, getattr(self.c, k) + getattr(s.c, k))
        tgt = self.c.led.counts; bk = {}
        for (comp, key), n in s.c.led.counts.items():
            if comp == LG.BK_COMPONENT: bk[(comp, key)] = bk.get((comp, key), 0) + n      # bookkeeping: never priced; record only
            else: tgt[('start', key)] = tgt.get(('start', key), 0) + n
        self.start_info = dict(start_values='herm_ramp', levels_t=[t for t, _ in lev], helper_counters=s.c.as_dict(),
                               helper_bk=sorted([c, k, n] for (c, k), n in bk.items()),
                               ramp_steps=int(s.c.nrampsteps), ramp_halvings=int(s.c.nstarthalve), ramp_passes=int(s.c.nnewton))
        self._fcache = {}
        return lev


# ------------------------------------------------------------------ ARK (ESDIRK + ERK pair, common b and c)
class ARKIMEX(Integrator):
    """additive Runge-Kutta, explicit on N = f - L_n u, (E)SDIRK on L_n u; L_n = L(u_n) frozen over the step.
    stage i: U_i = u_n + h sum_{j<i} (aE_ij N_j + aI_ij L U_j) + h aI_ii L U_i  -> heat_solve(I - h aI_ii L_n, rhs);
    N_i = f(U_i, t_n + c_i h) - L_n U_i;  u_{n+1} = u_n + h sum_i b_i (N_i + L_n U_i).  Per step: s f, s L-applies, s - 1 solves."""
    family = 'imex'; nhist = 0
    def __init__(self, problem, table, **opts):
        Integrator.__init__(self, problem, **opts)
        self.name = table['key']; self.order = table['order']; self.order_est = table.get('order_emb', table['order'] - 1)
        f = lambda x: float(x)
        self.AE = [[f(x) for x in r] for r in table['AE']]; self.AI = [[f(x) for x in r] for r in table['AI']]
        self.b = [f(x) for x in table['b']]; self.cn = [f(x) for x in table['c']]; self.s = len(self.b)
        self.bhat = [f(x) for x in table['bhat']] if table.get('bhat') is not None else None
        assert all(self.AI[0][j] == 0.0 for j in range(self.s)), 'first stage must be explicit (ESDIRK / ARS form)'
    def _stages(self, t, h):
        un = self.hist[-1][1]; n = un.size; Ln = self._L(un); I = self._eye()
        LU = [self._Lv(Ln, un)]; NN = [self._f(un, t) - LU[0]]; _vec('axpy', n)
        for i in range(1, self.s):
            terms = [(self.AE[i][j], NN[j]) for j in range(i) if self.AE[i][j] != 0.0] + [(self.AI[i][j], LU[j]) for j in range(i) if self.AI[i][j] != 0.0]
            rhs = un.copy()
            for a, v in terms: rhs += (h * a) * v
            _vec('vop', n); _vec('axpy', n, len(terms)); _shift_ops(Ln)
            Ui = self.lin.heat_solve(I - (h * self.AI[i][i]) * Ln, rhs)
            LUi = self._Lv(Ln, Ui); LU.append(LUi); NN.append(self._f(Ui, t + self.cn[i] * h) - LUi); _vec('axpy', n)
        return un, NN, LU
    def _combine(self, un, NN, LU, h, b):
        u = un.copy(); k = 0
        for bi, Ni, Li in zip(b, NN, LU):
            if bi != 0.0: u += (h * bi) * Ni; u += (h * bi) * Li; k += 2
        _vec('vop', un.size); _vec('axpy', un.size, k)
        return u
    def step(self, t, h):
        un, NN, LU = self._stages(t, h)
        return self._combine(un, NN, LU, h, self.b)
    def step_est(self, t, h):
        un, NN, LU = self._stages(t, h)
        u1 = self._combine(un, NN, LU, h, self.b); u2 = self._combine(un, NN, LU, h, self.bhat)
        _vec('axpy', un.size); _vec('norm', un.size)
        return u1, float(np.linalg.norm(u1 - u2))


def make_ark(key):
    T = dict(K.ARK_TABLES[key], key=key)
    return lambda p, **kw: ARKIMEX(p, T, **kw)


# ------------------------------------------------------------------ multistep helpers
class _FCache:
    def _fof(self, t, u):
        """f(u, t) of a stored level (computed once per level, counted when computed)"""
        if not hasattr(self, '_fcache'): self._fcache = {}
        key = round(float(t), 13)
        if key not in self._fcache: self._fcache[key] = self._f(u, t)
        return self._fcache[key]
    def _trim_cache(self, keep_times):
        ks = {round(float(t), 13) for t in keep_times}
        self._fcache = {k: v for k, v in getattr(self, '_fcache', {}).items() if k in ks}


class SBDF(_MultistepStart, _FCache, Integrator):
    """SBDFr: (a_r I - h L_n) u_{n+1} = -sum_{j<r} a_j u_{n+1-r+j} + h sum_{j<r} b_j N_{n+1-r+j},  N_m = f(u_m, t_m) - L_n u_m.
    Per step: 1 new f, r L-applies, 1 real solve."""
    family = 'imex'
    def __init__(self, problem, r, **opts):
        Integrator.__init__(self, problem, **opts)
        a, b = K.sbdf_coeffs(r); self.r = r; self.order = r; self.nhist = r - 1; self.name = f'SBDF{r}'
        self.a = [float(x) for x in a]; self.b = [float(x) for x in b]
    def step(self, t, h):
        lev = self.hist[-self.r:]; un = lev[-1][1]; n = un.size; Ln = self._L(un); I = self._eye(); ar = self.a[self.r]
        rhs = np.zeros(n)
        for j, (tj, uj) in enumerate(lev):
            Nj = self._fof(tj, uj) - self._Lv(Ln, uj); _vec('axpy', n)
            rhs += (-self.a[j] / ar) * uj; rhs += (h * self.b[j] / ar) * Nj
        _vec('vop', n); _vec('axpy', n, 2 * self.r); _shift_ops(Ln)
        u = self.lin.heat_solve(I - (h / ar) * Ln, rhs)
        self._trim_cache([x[0] for x in lev[1:]] + [t + h])
        return u


class AdamsPade(_MultistepStart, _FCache, Integrator):
    """p-step Adams-Pade (Auzinger & Lapinska 2012, (3.2)): u_{n+1} = R(Z) u_n + h sum_k gt_k(Z) nabla^k G_n, Z = h L_n.
    Written on the levels and in partial fractions of Q (all P / Q, N_j / Q proper: deg <= nu - 1):
        u_{n+1} = sum_poles (I - Z / r_i)^{-1} [rho_i u_n + h sum_j c_ij G_{n-j}],   G_m = f(u_m, t_m) - L_n u_m,
    rho_i = -P(r_i) / (r_i Q'(r_i)), c_ij = -N_j(r_i) / (r_i Q'(r_i)); a conjugate pair = one complex solve (2 Re), a real
    pole one real solve.  Pade(3, 4): 2 complex solves per step; Pade(4, 5): 1 real + 2 complex.  Per step: 1 new f, p L-applies.
    Fully explicit in G (Adams-Bashforth type, Remark 2.1 of the paper): no nonlinear solve."""
    family = 'imex'
    def __init__(self, problem, p=5, pade='i', **opts):
        Integrator.__init__(self, problem, **opts)
        self.pstep = p; self.order = p; self.nhist = p - 1; self.pade_case = pade; self.name = f'AdamsPade{p}'
        P, Q, N, (mu, nu) = K.adams_pade_lagrange(p, pade); self.mu, self.nu = mu, nu
        self.poles, self.rho, self.cij = pf_coefficients(P, Q, N)
    def step(self, t, h):
        lev = self.hist[-self.pstep:]; un = lev[-1][1]; n = un.size; Ln = self._L(un); I = self._eye()
        G = []
        for tj, uj in reversed(lev):                       # G_n, G_{n-1}, ..., G_{n-p+1}
            G.append(self._fof(tj, uj) - self._Lv(Ln, uj)); _vec('axpy', n)
        out = np.zeros(n)
        for (r, cpx), rho, cj in zip(self.poles, self.rho, self.cij):
            if cpx:
                w = rho * un.astype(complex)
                for c, g in zip(cj, G): w = w + (h * c) * g
                _vec('vop', n); _vec('axpy', n, len(G)); _shift_ops(Ln)
                y = self.lin.heat_solve(I - (h / r) * Ln, w, nfactors=2)
                out += 2.0 * np.real(y); _vec('caxpy', n)
            else:
                rr = float(np.real(r)); w = float(np.real(rho)) * un
                for c, g in zip(cj, G): w = w + (h * float(np.real(c))) * g
                _vec('vop', n); _vec('axpy', n, len(G)); _shift_ops(Ln)
                y = self.lin.heat_solve(I - (h / rr) * Ln, w)
                out += y; _vec('axpy', n)
        self._trim_cache([x[0] for x in lev[1:]] + [t + h])
        return out


_SCALE = 2 ** 200


def _crnd(z):
    """a complex rational (a, b) rounded to 2^-200 (keeps the exact Newton polish below small)"""
    return (Fr(round(z[0] * _SCALE), _SCALE), Fr(round(z[1] * _SCALE), _SCALE))


def _cmul(x, y): return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0])


def _cdiv(x, y):
    d = y[0] * y[0] + y[1] * y[1]; return ((x[0] * y[0] + x[1] * y[1]) / d, (x[1] * y[0] - x[0] * y[1]) / d)


def _cpeval(c, z):
    """c(z) for rational coefficients c and a complex rational z = (a, b), exact (Horner)"""
    acc = (Fr(0), Fr(0))
    for x in reversed(c): acc = _cmul(acc, z); acc = (acc[0] + x, acc[1])
    return acc


def pf_coefficients(P, Q, N):
    """poles of Q (one per conjugate pair, flagged complex) and the partial-fraction weights of P / Q and N_j / Q in the
    basis 1 / (1 - z / r):  X / Q = sum_i (-X(r_i) / (r_i Q'(r_i))) / (1 - z / r_i)  (simple roots; deg X < deg Q).
    The roots of numpy (companion eigenvalues, ~1e-13 relative on Pade(4, 5)) are polished by 5 Newton steps in exact rational
    complex arithmetic and the weights are evaluated exactly, then rounded to float once: with the raw numpy roots the
    partial-fraction R(z) of Pade(4, 5) was off by 3.6e-13 per step (a 7.7e-11 error floor on the scalar test)."""
    q = np.array([float(x) for x in Q])
    roots = np.roots(q[::-1])
    dQ = [Fr(k) * Q[k] for k in range(1, len(Q))]
    poles, rho, cij, used = [], [], [], set()
    for i, r in enumerate(roots):
        if i in used: continue
        cpx = abs(r.imag) > 1e-12 * max(1.0, abs(r))
        if cpx:
            j = min((m for m in range(len(roots)) if m != i and m not in used), key=lambda m: abs(roots[m] - np.conj(r)))
            assert abs(roots[j] - np.conj(r)) < 1e-8 * abs(r), 'conjugate partner not found'
            used.add(j)
        used.add(i)
        z = (Fr(float(r.real)), Fr(float(r.imag)) if cpx else Fr(0))
        for _ in range(5):
            dz = _cdiv(_cpeval(Q, z), _cpeval(dQ, z)); z = _crnd((z[0] - dz[0], z[1] - dz[1]))
        res = _cpeval(Q, z); assert abs(float(res[0])) + abs(float(res[1])) < 1e-40, 'Newton polish of a Pade pole failed'
        d = _cmul(z, _cpeval(dQ, z))
        w = lambda X: (lambda v: complex(-float(v[0]), -float(v[1])))(_cdiv(_cpeval(X, z), d))
        poles.append((complex(float(z[0]), float(z[1])), cpx))
        rho.append(w(P)); cij.append([w(Nj) for Nj in N])
    return poles, rho, cij


# ------------------------------------------------------------------ registry entries (in THIS process; registry.py untouched)
NEW_SCHEMES = {
    'ARK4': make_ark('ARK4'),
    'ARK5': make_ark('ARK5'),
    'SBDF4': lambda p, **kw: SBDF(p, 4, **kw),
    'SBDF5': lambda p, **kw: SBDF(p, 5, **kw),
    'AdamsPade5': lambda p, **kw: AdamsPade(p, 5, 'i', **kw),            # Thm 4.1 (i): Pade(3, 4), the paper's own choice (Sec. 5)
    'AdamsPade5-ii': lambda p, **kw: AdamsPade(p, 5, 'ii', **kw),        # Thm 4.1 (ii): Pade(4, 5) (switch; not the default)
}
ORDERS = {'ARK4': 4, 'ARK5': 5, 'SBDF4': 4, 'SBDF5': 5, 'AdamsPade5': 5, 'AdamsPade5-ii': 5}


def register():
    from HighOrderIntegration.integrators.registry import REGISTRY
    for k, v in NEW_SCHEMES.items(): REGISTRY[k] = v
    return REGISTRY
