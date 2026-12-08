"""integrators/sanaa/rhem2.py — the two-step order-4 member (rHEM2 / SANAA, E3 with e = -1/32): shared-denominator
action, production start (ramp, one-step member), functional corrections with L refresh and the estimator-coupled stop
rule, substep fallback, ML hooks (est='ml', pred='ml'). Ported from bench1d/schemes.py (18 Oct)."""
import numpy as np, math, sys, os
from contextlib import contextmanager
from fractions import Fraction as Fr
from ..base import Integrator, StartTooCoarse, hermite_quintic
from ..linear.solvers import newton, KrylovRational
from ..competitors.imex import _Split
from ...paths import model_path
from .coefficients import two_step, one_step, E_LOCKED, E_DEG3_RATIONAL, deg3_family, estimator
from ...benchmark import ledger as LG

# ---- cost lane (Ledger API v1.1, 21 Oct): counting only, never touches the numerics ----
# Vector-op convention: each binary vector +/- = 1 axpy (a scalar factor of an operand folded in), a scalar * vector not
# folded into an add = 1 scale, np.linalg.norm = 1 norm, any other length-n elementwise op / copy / reduction = 1 vop.
# The scheme's vector algebra (Picard / Horner / G assembly / predictor / estimate / guard / history) is charged to the
# component 'newton' when the current component is 'main' or 'gmres' (the GMRES matvec jmv is the scheme's operator, not
# GMRES bookkeeping); inside 'start', 'einv', 'feat', ... it stays in that component.
_NEWTON_FROM = ('main', 'gmres')

def _V(kind, n, k=1):
    """charge k vector ops kind[n=n] (kind in dot, axpy, caxpy, norm, scale, vop) to the scheme-algebra component"""
    L = LG.active()
    if L is None or not k: return
    key = f'{kind}[n={int(n)}]'
    if L._comp[-1] in _NEWTON_FROM:
        with L.component('newton'): L.charge(key, int(k))
    else: L.charge(key, int(k))

def _opscale(A, n, comp='einv'):
    """charge s * A for an operator A (a BandedOperator: one length-n scale per stored diagonal; a dense matrix: n of them),
    to component comp (default 'einv': the h L argument of inv_op is E^-1 set-up work)"""
    L = LG.active()
    if L is None: return
    nd = len(A.diags) if hasattr(A, 'diags') else (A.shape[0] if getattr(A, 'ndim', 0) == 2 else 1)
    if comp is None: _V('scale', n, nd)
    else:
        with L.component(comp): _V('scale', n, nd)

@contextmanager
def _comp_guard():
    """restore the ledger's component stack on exit (the predictor / estimate regions of _step_core open a component with
    _push and close it with _pop on the normal path; an exception in between must not leave it open)"""
    L = LG.active(); depth = len(L._comp) if L is not None else 0
    try: yield
    finally:
        if L is not None and len(L._comp) > depth: del L._comp[depth:]

def _push(name):
    """open component name on the active ledger (no generator: safe to leave open on an exception, _comp_guard truncates);
    returns the depth to _pop to"""
    L = LG.active()
    if L is None: return None
    d = len(L._comp); L._comp.append(name); return d

def _pop(depth):
    L = LG.active()
    if L is not None and depth is not None: del L._comp[depth:]

def admissibility_flags(p, v):
    """record-only admissibility summary of a state (30 Oct): nonfinite count, min and max, min of the conductivity field when the
    equation exposes one (diffusivity), and the equation's own admissible() verdict (False when non-finite). 3-D equations extend
    this with their actual conditions (density, pressure / internal energy, temperature, conductivity)."""
    v = np.asarray(v); fin = np.isfinite(v); nnf = int((~fin).sum())
    out = dict(nonfinite=nnf, min=float(np.min(v[fin])) if fin.any() else float('nan'), max=float(np.max(v[fin])) if fin.any() else float('nan'))
    try: k = p.diffusivity(np.where(fin, v, 1.0)); out['kappa_min'] = float(np.min(k)) if nnf == 0 else float('nan')
    except Exception: out['kappa_min'] = float('nan')
    try: out['admissible'] = bool(nnf == 0 and p.admissible(v))
    except Exception: out['admissible'] = False
    return out

def _admissible(p, v):
    """p.admissible(v) charged atomic 'admissible' (the call itself is unchanged)"""
    with LG.atomic('admissible'): return p.admissible(v)

def _polymat(coeffs, X):
    """sum_i c_i X^i for a dense X (Horner)."""
    n = X.shape[0]; R = coeffs[-1] * np.eye(n)
    for c in reversed(coeffs[:-1]): R = R @ X + c * np.eye(n)
    return R

class _PredFallback(Exception):
    """raised inside the corrections when an action-free predictor must be replaced by the rational one."""

class RHEM2(Integrator, _Split):
    """rHEM2 in the W-FORM with ONE shared-denominator action per vector:
        u - h W1 N(u) - h^2 Wd Ndot(u) = (P/E) u_n + h W0 N_n + h Wm N_{n-1},   W_* = EW_*(x)/E(x), x = h L.
    Every weight has the same denominator E(x), so each vector that needs rational weights is formed as
        E(X)^{-1} [ sum_* EW_*(X) v_* ]  =  one Horner pass of cheap L-applications + ONE partial-fraction action (d solves).
    Per step: 1 action for the predictor, 1 per residual, 1 per Krylov vector, 1 for the error estimate.
    (The first implementation applied the five weights separately: 3-5 actions where one suffices; that version is
    kept as schemes_v1_separate_actions.py for the record.)
    Newton: GMRES on I - E^{-1}[h EW1 (J-L) + h^2 EWd ((J-L)J + H[.]f)], exact tangents, no preconditioner.
    Stop rule (production, 'E1'): the standard contraction-rate convergence test of CVODE (Hindmarsh et al. 2005) with
    the tolerance replaced by theta * e_est: corrections stop when  rate * ||du_k|| <= theta * e_est,  rate = ||du_k||/||du_{k-1}||
    (for the first correction: the rate carried over from the previous step, crate = max(0.3 crate, rate_1)), and
    e_est = the scheme's embedded local error estimate h ||E^{-1} EW_omega alpha|| of the PREVIOUS accepted step (sharp
    form, one action per step, evaluated with the f and Jf of the new level that the next step reuses anyway).
    The first step after the start is solved to tol (and seeds the rate).
    E1=None: solve to tol every step (ablation 'full Newton'); corrections=k: exactly k corrections (ablations PC1/PC2)."""
    family = 'ours'; order = 4; nhist = 1
    def __init__(self, problem, E='deg3', L_scale=1.0, hermite=True, **kw):
        super().__init__(problem, **kw)
        from ..linear.solvers import KrylovRational as _KR
        if type(self.lin) is _KR:   # production: bounded Newton-GMRES effort in the corrections (at most restart x maxiter Krylov vectors per
            # solve; a failure is a rejected step -> substep fallback), instead of full GMRES with 4 restarts of dimension n
            self.lin.restart = int(self.opts.get('gmres_restart', 40)); self.lin.maxiter = int(self.opts.get('gmres_maxiter', 2))
        _r = np.roots([1, -4, 3, -2 / 3, 1 / 24]).real; GAMMA_R4 = float(_r[np.argmin(abs(_r - 0.5728))])   # (1 - g x)^4: the sum-stable restricted-denominator member (c20/c21)
        for _ in range(3): GAMMA_R4 -= (GAMMA_R4**4 - 4*GAMMA_R4**3 + 3*GAMMA_R4**2 - 2/3*GAMMA_R4 + 1/24) / (4*GAMMA_R4**3 - 12*GAMMA_R4**2 + 6*GAMMA_R4 - 2/3)
        self.Ecoef = {'deg3': E_DEG3_RATIONAL, 'deg5': E_LOCKED, 'R4': [1, -4 * GAMMA_R4, 6 * GAMMA_R4 ** 2, -4 * GAMMA_R4 ** 3, GAMMA_R4 ** 4]}[E] if isinstance(E, str) else list(E)
        self.num = two_step(self.Ecoef); self.L_scale = L_scale; self.hermite = hermite
        self.name = f"rHEM2 ({'E3' if E == 'deg3' else 'E5' if E == 'deg5' else 'R4' if E == 'R4' else 'E?'})" + ('' if L_scale == 1 else f' L={L_scale}J') + ('' if hermite else ' Ndot off')
        self.degE = len(self.Ecoef) - 1
        self.EWom = estimator(self.Ecoef, self.num)           # EW_omega(x) coefficients ([7/48] for E3)
        self._fc = {}                                          # f, Jf+f_t cache at the history levels (a production code stores them)
        self.e_prev = None                                     # lagged embedded error estimate (norm)
        self.crate = 1.0                                       # Newton contraction rate carried across steps (CVODE's crate)
        self.crate_p = 1.0                                     # the same for the functional (Picard) corrections
        self.e_log = []                                        # (t, e_est) per accepted step, for the estimator validation
        self.e_check = []                                      # (t, exact, learned) when est='ml'
        if self.opts.get('est') == 'ml' or self.opts.get('pred') in ('ml', 'ml1') or (self.opts.get('pred') == 'auto' and self.opts.get('pred_model') and not isinstance(self, RHEM3)):
            import pickle as _pk
            from ...ml.models import Dense, Net, Conv1dP
            if self.opts.get('est') == 'ml':
                rng = np.random.default_rng(0); net = Net([Dense(9, 16, rng), Dense(16, 16, rng), Dense(16, 1, rng, act='none')])
                meta = net.load(model_path(self.opts.get('est_model', 'estimator'))); self._ml_est = (net, meta)
            if self.opts.get('pred') in ('ml', 'ml1') or (self.opts.get('pred') == 'auto' and self.opts.get('pred_model') and not isinstance(self, RHEM3)):
                tag = self.opts.get('pred_model', self.opts.get('pred_size', 'small')); rng = np.random.default_rng(0); v2 = self.opts.get('pred') in ('ml', 'auto')
                path = model_path(f"predictor{'2' if v2 else ''}_{tag}")
                meta = _pk.load(open(path, 'rb'))['meta']; size = meta.get('arch', tag); CH = meta.get('channels', list(range(10))); cin = len(CH) if v2 else 7
                if size == 'small': net = Net([Conv1dP(cin, 4, 3, rng), Conv1dP(4, 4, 3, rng), Conv1dP(4, 1, 3, rng, act='none')])
                elif size == 'medium': net = Net([Conv1dP(cin, 8, 5, rng), Conv1dP(8, 8, 5, rng), Conv1dP(8, 1, 3, rng, act='none')])
                elif size == 'dilated': net = Net([Conv1dP(cin, 4, 3, rng), Conv1dP(4, 4, 3, rng, dil=2), Conv1dP(4, 4, 3, rng, dil=4), Conv1dP(4, 4, 3, rng, dil=8), Conv1dP(4, 1, 3, rng, act='none')])
                elif size == 'tiny': net = Net([Conv1dP(cin, 3, 3, rng), Conv1dP(3, 1, 3, rng, act='none')])
                elif size == 'tiny2': net = Net([Conv1dP(cin, 2, 3, rng), Conv1dP(2, 1, 3, rng, act='none')])
                elif size == 'tiny5': net = Net([Conv1dP(cin, 2, 5, rng), Conv1dP(2, 1, 3, rng, act='none')])
                elif size == 'linear': net = Net([Conv1dP(cin, 1, 5, rng, act='none')])
                meta = net.load(path); meta['channels'] = CH; self._ml_pred = (net, meta)
    # ---- cached history data ----
    def _fval(self, u, t):
        k = float(t)
        if k not in self._fc: self._fc[k] = [self._f(u, t), None]
        return self._fc[k][0]
    def _Jf_ft(self, u, t):
        """J(u) f(u) + f_t(u): the L-independent part of Ndot."""
        k = float(t); fu = self._fval(u, t)
        if self._fc[k][1] is None: self._fc[k][1] = self._jvp(u, fu, t) + self._ft(u, t); _V('axpy', self.n)
        return self._fc[k][1]
    # ---- practical start: u_1 from the one-step member (Padé (2,2) Hermite-Obreschkoff form, same E), one full step or two half-steps ----
    def _one_step(self, u0, t0, h, prev=None, depth=0):
        if self.n >= 1024: import gc; gc.collect()          # 1-D harness only (dense operators): see step()
        """Robust one-step-member step: on a solver failure or an inadmissible result the substep is halved (step
        rejection, depth <= 4); the halves are counted like any other substep (nrampsteps, nstarthalve)."""
        srec = self.opts.get('record_substeps')      # sub-step records (30 Oct, record only): one lightweight dict per sub-step attempt, see _substep_record
        try:
            u = self._one_step_solve(u0, t0, h, prev=prev)
            _V('vop', self.n)                                   # isfinite (admissible: atomic, only when finite)
            if np.all(np.isfinite(u)) and _admissible(self.p, u):
                if srec is not None: srec.append(self._substep_record(u0, t0, h, depth, u, 'ok'))
                return u
            if srec is not None: srec.append(self._substep_record(u0, t0, h, depth, u, 'inadmissible result'))
            raise RuntimeError('start: inadmissible state')
        except (RuntimeError, ValueError, np.linalg.LinAlgError, FloatingPointError) as e:
            if srec is not None and str(e) != 'start: inadmissible state': srec.append(self._substep_record(u0, t0, h, depth, None, f'{type(e).__name__}: {str(e)[:80]}'))
            if depth >= 4: raise
            self.c.nstarthalve += 1
            uh = self._one_step(u0, t0, 0.5 * h, prev=prev, depth=depth + 1)
            return self._one_step(uh, t0 + 0.5 * h, 0.5 * h, prev=(t0, u0), depth=depth + 1)
    def _substep_record(self, u0, t0, h, depth, u1, outcome):
        """lightweight record of one sub-step attempt of the fallback ramp (30 Oct): actual h, parent macro-step (self._parent_attempt:
        (t, h, nsubfb) set by _step_body), halving depth, outcome, admissibility of the frozen state u0 (L is frozen at u0 in the
        one-step member) and of the result; the frozen state itself is kept only when opts['record_substeps_full'] is set (then every
        sub-step: the consumer selects first / failed / final). Nothing here enters the stepping."""
        adm = lambda v: admissibility_flags(self.p, v)
        r = dict(t0=float(t0), h=float(h), depth=int(depth), parent=tuple(getattr(self, '_parent_attempt', (float('nan'),) * 3)), outcome=str(outcome),
                 nrampsteps=int(self.c.nrampsteps), nstarthalve=int(self.c.nstarthalve))
        r.update({f'frozen_{k}': v for k, v in adm(u0).items()}); r.update({f'result_{k}': v for k, v in (adm(u1) if u1 is not None else adm(np.full(self.n, np.nan))).items()})
        if self.opts.get('record_substeps_full'): r['u0'] = np.array(u0, copy=True); r['u1'] = None if u1 is None else np.array(u1, copy=True)
        return r
    def _one_step_map(self, u0, t0, h):
        """the one-step member's step map from (t0, u0) over h, exactly as _one_step_solve builds it (the solve calls this; 27 Oct,
        moved out unchanged so that a recorder can rebuild a ramp pass's map on a private scheme). Returns a dict: the weights
        EW1_, EWd1 (and P1, EW0_, EWd0), t1, f0, Ndf0, setup(Lraw) -> the operator dict, G_(u) = u - Phi_{S[0]}(u) (uncomponented),
        the list S (S[0] = None: the caller sets S[0] = setup(L)) and Fbox (the last f(u) G_ formed)."""
        num1 = one_step(self.Ecoef); P1, EW1_, EW0_, EWd0, EWd1 = (num1[k] for k in ('P', 'EW1', 'EW0', 'EWd0', 'EWd1'))
        t1 = t0 + h; f0 = self._fval(u0, t0); Ndf0 = self._Jf_ft(u0, t0)
        def setup(Lraw):   # (f, u) form: r = P u0 + h EW0 N0 + h^2 EWd0 Ndot0 with N0 = f0 - X u0 / h, Ndot0 = (Jf + f_t)0 - X f0 / h: one Horner
            L = self.L_scale * Lraw; _opscale(Lraw, self.n, None); Xv = lambda v: h * self._Lv(L, v); _opscale(L, self.n); Einv = self.lin.inv_op(self.Ecoef, h * L)
            r = self._horner(Xv, self._comb([(P1, u0, 1.0), (EW0_, f0, h), ([0.0] + list(EW0_), u0, -1.0), (EWd0, Ndf0, h * h), ([0.0] + list(EWd0), f0, -h)]))
            return dict(L=L, Xv=Xv, Einv=Einv, r=r)
        S = [None]; Fbox = [None]
        def G_(u):
            L, Xv, Einv, r = S[0]['L'], S[0]['Xv'], S[0]['Einv'], S[0]['r']
            fu = self._f(u, t1); Fbox[0] = fu; Jfu = self._jvp(u, fu, t1) + self._ft(u, t1)
            _V('axpy', u.size, 3)                               # J f + f_t; r + Horner; u - E^-1(.)
            return u - Einv.apply(r + self._horner(Xv, self._comb([(EW1_, fu, h), ([0.0] + list(EW1_), u, -1.0), (EWd1, Jfu, h * h), ([0.0] + list(EWd1), fu, -h)])))
        return dict(P1=P1, EW1_=EW1_, EW0_=EW0_, EWd0=EWd0, EWd1=EWd1, t1=t1, f0=f0, Ndf0=Ndf0, setup=setup, G_=G_, S=S, Fbox=Fbox)
    def _one_step_solve(self, u0, t0, h, prev=None):
        """One step of the one-step member (Padé (2,2) Hermite-Obreschkoff form, same E) from (t0, u0): used by the
        practical start (ramp) and by the substep fallback. Solver 'production' (default): functional corrections with
        the observed-rate test, L refreshed at the iterate on non-contraction (quasi-Newton), then Newton-GMRES with the
        exact tangent action (matrix-free, counted per Krylov vector) — never a dense Jacobian. Stop on the update:
        rate * |du| <= start_tol * (1 + |u|). Solver 'newton': the old damped dense Newton (n tangents per iteration)."""
        m = self._one_step_map(u0, t0, h); EW1_, EWd1, t1, f0, Ndf0 = (m[k] for k in ('EW1_', 'EWd1', 't1', 'f0', 'Ndf0'))
        setup, G_, S, Fbox = m['setup'], m['G_'], m['S'], m['Fbox']
        S[0] = setup(self._L(u0))
        rr = self.opts.get('ramp_recorder')      # record only (27 Oct, campaign nn2_1d_g7rec; default None = no call, arithmetic unchanged)
        if rr is not None: rr.ramp_begin(u0, t0, h)
        def G(u):
            with LG.component('pass'): return G_(u)
        def Jg(u):
            L, Einv = S[0]['L'], S[0]['Einv']
            X = h * L; I = self._eye(); J = self._jac(u, t1); JmL = J - L
            return I - Einv.mat @ (h * (_polymat(EW1_, X) @ JmL) + h * h * (_polymat(EWd1, X) @ (JmL @ J)))
        def jmv(u, v):
            L, Xv, Einv = S[0]['L'], S[0]['Xv'], S[0]['Einv']
            Jv = self._jvp(u, v, t1); Ndv = self._jvp(u, Jv, t1) - self._Lv(L, Jv)
            if hasattr(self.p, 'hvp'):
                f0_ = Fbox[0] if Fbox[0] is not None else self._f(u, t1); self.c.nJ += 1; Ndv = Ndv + self.p.hvp(u, v, f0_, t1); _V('axpy', v.size)
            _V('axpy', v.size, 3)                               # Ndv; J v - L v; v - E^-1(.)
            return v - Einv.apply(self._horner(Xv, self._comb([(EW1_, Jv - self._Lv(L, v), h), (EWd1, Ndv, h * h)])))
        sg = self.opts.get('start_guess', 'auto')
        if sg == 'auto':   # Taylor-2 unless its second-order term is not small against the first (a stiff transient: the explicit series overshoots) -> rational guess
            sg = 'taylor2' if np.linalg.norm(0.5 * h * h * Ndf0) <= 0.2 * np.linalg.norm(h * f0) + 1e-12 * (1.0 + np.linalg.norm(u0)) else 'rational'
            _V('scale', u0.size, 2); _V('norm', u0.size, 3)
        if sg == 'rational':
            # the one-step member with the old-level N, Ndot in place of the new ones (one action): exact for constant N, and the
            # stiff part goes through E^-1 P (no explicit-Taylor overshoot on a stiff transient)
            d = S[0]; _V('axpy', u0.size)
            uP = d['Einv'].apply(d['r'] + self._horner(d['Xv'], self._comb([(EW1_, f0, h), ([0.0] + list(EW1_), u0, -1.0), (EWd1, Ndf0, h * h), ([0.0] + list(EWd1), f0, -h)])))
        elif sg == 'euler': uP = u0 + h * f0; _V('axpy', u0.size)
        else: uP = u0 + h * f0 + 0.5 * h * h * Ndf0; _V('axpy', u0.size, 2)                    # Taylor-2 guess: u_tt = Jf + f_t is already in hand
        if prev is not None and sg in ('hermite', 'quartic'):
            # extrapolation through the previous level too: quartic through (u_p, f_p) at t_p and (u_0, f_0, u_tt0) at t_0 (unequal spacing)
            tp, up = prev; fp = self._fval(up, tp); H = t0 - tp; se = 1.0 + h / H
            A = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [1, 1, 1, 1, 1], [0, 1, 2, 3, 4], [0, 0, 2, 6, 12]], dtype=float)   # p(0), p'(0), p(1), p'(1), p''(1) in s = (t - t_p)/H
            if sg == 'hermite': A = A[:4, :4]; rhs = [up, H * fp, u0, H * f0]; pw = se ** np.arange(4)
            else: rhs = [up, H * fp, u0, H * f0, H * H * Ndf0]; pw = se ** np.arange(5)
            w = np.linalg.solve(A.T, pw)                                   # weights of the extrapolation value on the data
            uP = sum(wi * ri for wi, ri in zip(w, rhs)); _V('axpy', u0.size, len(rhs))
        with LG.atomic('admissible'): uP = self._guess(uP, u0)
        if self.opts.get('start_solver', 'production') == 'newton':      # the old damped dense Newton (n tangents per iteration)
            return newton(G, Jg, uP, self.lin, tol=self.opts.get('newton_tol', 1e-9), counters=self.c, precond=None, jmv=jmv, chord_at=None)[0]
        tol = self.opts.get('start_tol', 1e-7); picard_rate = self.opts.get('picard_rate', 0.5); max_refresh = self.opts.get('start_max_refresh', 3)
        refresh_rate = self.opts.get('start_refresh_rate', 0.2); refresh_first = self.opts.get('start_refresh_first', True)
        if not hasattr(self, '_kry'):
            from ..linear.solvers import KrylovRational
            self._kry = self.lin if isinstance(self.lin, KrylovRational) else KrylovRational(self.c, rtol=1e-6, restart=40, maxiter=2)   # bounded effort: at most 80 Krylov vectors per Newton solve
        u = uP.copy(); nu = 1.0 + np.linalg.norm(u); _V('vop', u.size); _V('norm', u.size); g = G(u); nd_prev = 0.0; mode = 'picard'; refreshed = 0; want_refresh = False; stalls = 0
        for it in range(60):
            self.c.nnewton += 1
            if mode == 'picard':
                du = -g; nd = np.linalg.norm(du); rate = nd / nd_prev if it > 0 and nd_prev > 0 else 1.0     # no contraction evidence yet at it = 0
                _V('scale', u.size); _V('norm', u.size)
                if rr is not None: rr.ramp_pass(it, u, du, refreshed)      # record only: the pass as this solve saw it (copies; never counted)
                if it > 0 and rate > picard_rate and refreshed >= max_refresh:
                    if not self.opts.get('start_newton', False): raise RuntimeError('start: functional corrections do not contract')   # -> the substep is halved
                    mode = 'newton'; self.c.nswitch += 1
                elif refreshed < max_refresh and ((it > 0 and rate > refresh_rate) or (it == 0 and refresh_first)):
                    want_refresh = True                 # quasi-Newton: L is stale on this transient -> refresh it at the iterate before the next G
                else: self.c.npicard += 1
            if mode == 'newton':
                try: du = self._kry.newton_solve(G, None, u, g, None, jmv, None)
                except RuntimeError: raise RuntimeError('start: Newton-GMRES failed')      # the caller halves the substep
                nd = np.linalg.norm(du); rate = nd / nd_prev if it > 0 and nd_prev > 0 else 1.0; _V('norm', u.size)
                stalls = stalls + 1 if (nd_prev > 0 and nd > 0.9 * nd_prev) else 0
                if stalls >= 3: raise RuntimeError('start: Newton stalled')
            u = u + du; _V('axpy', u.size); _V('vop', u.size)
            if not np.all(np.isfinite(u)): raise RuntimeError('start corrections diverged')
            if min(1.0, rate) * nd <= tol * nu:
                if rr is not None: rr.ramp_end(u)
                return u
            if want_refresh: refreshed += 1; self.c.nLrefresh += 1; S[0] = setup(self._L(u)); want_refresh = False
            nd_prev = nd; g = G(u)
        raise RuntimeError('start corrections did not converge in 60 iterations')
    def _ramp_history(self, t0, u0, dt, nlevels):
        """The practical start shared by the two- and three-level members. Ramp of one-step-member substeps dt/2^K, dt/2^K,
        dt/2^(K-1), ..., dt/2 to t0 + dt; then start_skip + nlevels - 2 more macro steps of the one-step member (two
        half-steps each) so that the history levels sit at (s dt, ..., (s + nlevels - 1) dt) with s = start_skip (never at
        t0: on a start-up transient the t0 level is not on the branch the multistep formula interpolates).
        Adaptive ramp (start_ramp='adaptive', default): if the two smallest substeps each converge in <= 2 corrections
        without a halving, there is no start-up transient at this step and the rest of the ramp is one substep to t0 + dt
        and the macro steps are single full steps (5 + skip + nlevels - 2 solves instead of 9); otherwise the full ramp."""
        K = int(self.opts.get('ramp_K', 4)); skip = int(self.opts.get('start_skip', 1)); adaptive = self.opts.get('start_ramp', 'fixed') == 'adaptive'
        hs = [dt / 2 ** K, dt / 2 ** K] + [dt / 2 ** k for k in range(K - 1, 0, -1)]
        u, t, prev = u0, t0, None; c0, h0 = self.c.nnewton, self.c.nstarthalve; us = [u0]
        for hh in hs[:2]: un_ = self._one_step(u, t, hh, prev=prev); prev = (t, u); u = un_; t += hh; self.c.nrampsteps += 1; us.append(u)
        atol = self.opts.get('adapt_tol')
        if atol is not None:
            # adaptive runs: a Richardson check of the ramp's first substeps (one extra one-step solve of 2 h_sub): local error of
            # the order-4 one-step member ~ |u(2 substeps) - u(1 step)| / 15 against the error-per-unit-step budget
            # tol (1 + |u|) (2 h_sub / T); too coarse -> the whole start is redone at a smaller step (StartTooCoarse)
            u_big = self._one_step(u0, t0, hs[0] + hs[1], prev=None); self.c.nrampsteps += 1
            err = np.linalg.norm(us[2] - u_big) / 15.0; budget = atol * (1.0 + np.linalg.norm(u0)) * (hs[0] + hs[1]) / self.opts.get('adapt_T', 1.0); _V('axpy', u0.size); _V('norm', u0.size, 2)
            if err > budget: raise StartTooCoarse(err / budget)
        # no start-up transient at this step: both substeps converged in <= 2 corrections without a halving, and the solution
        # advanced linearly (the change over the second substep within 10% of the change over the first: a decaying transient
        # decelerates, a growing one accelerates)
        d1, d2 = np.linalg.norm(us[1] - us[0]), np.linalg.norm(us[2] - us[1]); ratio = d2 / d1 if d1 > 0 else 1.0; _V('axpy', u0.size, 2); _V('norm', u0.size, 2)
        smooth = adaptive and (self.c.nnewton - c0) <= 4 and self.c.nstarthalve == h0 and abs(ratio - 1.0) <= self.opts.get('smooth_tol', 0.1)
        if smooth: self.c.nsmoothstart += 1
        us_ramp = list(us)
        for hh in ([t0 + dt - t] if smooth else hs[2:]): un_ = self._one_step(u, t, hh, prev=prev); prev = (t, u); u = un_; t += hh; self.c.nrampsteps += 1; us_ramp.append(u)
        levels = [(t0, u0.copy()), (t0 + dt, u)]; _V('vop', u0.size)
        if self.opts.get('start_half', 'onestep') == 'scheme' and skip == 1 and not smooth and self.opts.get('E1', 0.1) is not None:
            # the levels after the ramp are formed by the multistep scheme ITSELF at the half step dt/2 (order p, ~2 corrections
            # per step) instead of pairs of one-step-member solves (order 4, 3-4 corrections each): the ramp's last two states
            # u(dt/2), u(dt) [and one one-step solve to 1.5 dt for the three-level member] are the equally spaced history at
            # spacing dt/2; the scheme then steps to (nlevels) dt and every other level is the history at spacing dt.
            u_half = us_ramp[-2] if len(us_ramp) >= 2 else None
            if u_half is not None:
                hh = 0.5 * dt; hist = [(t0 + hh, u_half), (t0 + dt, u)]
                # start_half_onestep more one-step-member half steps before the scheme takes over (default nlevels - 1: the scheme's first
                # stencil then never contains u(dt/2), which still sits in the start-up transient)
                n_one = int(self.opts.get('start_half_onestep', nlevels - 1)); prev_ = (t0 + hh, u_half)
                for k in range(n_one):
                    tk = hist[-1][0]; uk = self._one_step(hist[-1][1], tk, hh, prev=prev_); prev_ = hist[-1]; hist.append((tk + hh, uk)); self.c.nrampsteps += 1
                hist = hist[-nlevels:]
                self.hist = hist; self.e_prev = None; tt = hist[-1][0]; n_half = int(round((t0 + nlevels * dt - tt) / hh))
                for k in range(n_half):
                    un_ = self.step(tt, hh); tt += hh; self.hist.append((tt, un_)); self.hist = self.hist[-(2 * nlevels):]; self.c.nrampsteps += 1
                if self.e_prev is not None: self.e_prev *= 2.0 ** (self.order + 1)     # local error of the half step scaled to the full step
                levels = [(t0 + k * dt, dict((round(float(t_), 12), v) for t_, v in self.hist)[round(float(t0 + k * dt), 12)]) for k in range(1, nlevels + 1)]
                self._fc = {k: v for k, v in self._fc.items() if k in tuple(float(x[0]) for x in levels)}
                return levels
        halves = self.opts.get('start_halves', True) and not (smooth and self.opts.get('smooth_full_steps', False))
        for k in range(skip + nlevels - 2):
            tk = t0 + (k + 1) * dt; uk = levels[-1][1]
            if halves:
                uh = self._one_step(uk, tk, 0.5 * dt, prev=prev); prev = (tk, uk)
                uk2 = self._one_step(uh, tk + 0.5 * dt, 0.5 * dt, prev=prev); prev = (tk + 0.5 * dt, uh); self.c.nrampsteps += 2
            else:
                uk2 = self._one_step(uk, tk, dt, prev=prev); prev = (tk, uk); self.c.nrampsteps += 1
            levels.append((tk + dt, uk2))
        levels = levels[-nlevels:]
        self._fc = {k: v for k, v in self._fc.items() if k in tuple(float(x[0]) for x in levels)}
        return levels
    def practical_start(self, t0, u0, dt):
        how = self.opts.get('start', 'ramp')
        if how == 'hermite1': u1 = self._one_step(u0, t0, dt)
        elif how == 'hermite2': u1 = self._one_step(self._one_step(u0, t0, 0.5 * dt), t0 + 0.5 * dt, 0.5 * dt)
        elif how == 'ramp': return self._ramp_history(t0, u0, dt, 2)
        else: raise ValueError(how)
        self._fc = {k: v for k, v in self._fc.items() if k in (float(t0), float(t0 + dt))}
        return [(t0, u0.copy()), (t0 + dt, u1)]
    # ---- polynomial-in-X vector algebra ----
    @staticmethod
    def _comb(terms):
        """terms = [(coeffs, vector, scalar)] -> list c_i = sum scalar*coeffs[i]*vector, i = 0..max degree."""
        d = max(len(c) for c, _, _ in terms); out = [None] * d
        for c, v, a in terms:
            for i, ci in enumerate(c):
                w = (a * ci) * v; out[i] = w if out[i] is None else out[i] + w
        if LG.active() is not None:     # first entry of a slot: 1 scale; every further entry: 1 axpy (its scale folded); an empty slot: 1 vop (zeros)
            n_ = np.size(terms[0][1]); ne = sum(len(c) for c, _, _ in terms); nfill = sum(o is not None for o in out)
            _V('scale', n_, nfill); _V('axpy', n_, ne - nfill); _V('vop', n_, d - nfill)
        return [np.zeros_like(terms[0][1]) if o is None else o for o in out]
    def _horner(self, Xv, cs):
        """sum_i X^i c_i by Horner: deg L-applications."""
        out = cs[-1]
        for c in reversed(cs[:-1]): out = Xv(out) + c
        _V('axpy', np.size(cs[-1]), len(cs) - 1)              # h (L out) + c: one axpy per Horner level (the L-application is L_apply)
        return out
    def step(self, t, h):
        with _comp_guard(): return self._step_body(t, h)
    def _step_body(self, t, h):
        """the production step with a robustness fallback: if the corrections fail (solver exception or a non-finite state),
        the macro-step is redone as a ramp of substeps of the one-step member (h/16, h/16, h/8, h/4, h/2): the history
        stays uniform (only u(t+h) is produced), the cost is counted. A production code's step rejection, without
        changing the constant-step protocol. Counter: nsubfb (steps redone)."""
        if not self.opts.get('substep_fallback', True): return self._step_core(t, h)
        if self.n >= 1024: import gc; gc.collect()          # 1-D harness only: dense operators of the previous step are cyclic garbage (closures); collect before allocating new ones
        c0 = self.c.decision_work(self.n)                 # frozen 18 Oct work measure: decisions never read the accounting (v5 merge)
        rec = self.opts.get('record'); nrec0 = len(rec) if rec is not None else 0
        try:
            k0 = self.c.nnewton; u = self._step_core(t, h); self._auto_record(self.c.decision_work(self.n) - c0, self.c.nnewton - k0)
            with LG.bookkeeping('tests'):     # the accepted-state test (isfinite, 2 norms, admissible): bookkeeping (Sanaa ruling 22 Oct), counting only
                _V('vop', u.size); ok = bool(np.all(np.isfinite(u)))
                if ok: _V('norm', u.size, 2); ok = bool(np.linalg.norm(u) <= 1e6 * (1 + np.linalg.norm(self.hist[-1][1])) and _admissible(self.p, u))
            if ok: return u
            self.c.ninadm += 1; self._rej_reason = 'inadmissible accepted state'     # an inadmissible accepted state (e.g. u <= 0 with kappa = u^3) is a rejected step
        except (RuntimeError, ValueError, np.linalg.LinAlgError, FloatingPointError) as e: self._rej_reason = f'{type(e).__name__}: {str(e)[:80]}'     # record only (30 Oct)
        if rec is not None: del rec[nrec0:]            # training records: accepted steps only
        self.c.nsubfb += 1; u = self.hist[-1][1]; tt = t; self._parent_attempt = (float(t), float(h), int(self.c.nsubfb))     # parent id of the sub-step records
        rs = getattr(self, '_rs', None); k0 = self.c.nnewton; l0 = dict(self.c.led.counts) if rs is not None else None     # record only (rhem3 RunStats)
        try:
            with np.errstate(all='ignore'):
                for hh in (h / 16, h / 16, h / 8, h / 4, h / 2):
                    u = self._one_step(u, tt, hh); tt += hh; self.c.nrampsteps += 1
        finally:
            if rs is not None:
                from ...benchmark.run_metrics import counts_delta, _add
                rs.n_passes_subfb += self.c.nnewton - k0; _add(rs.led_fallback, counts_delta(self.c.led.counts, l0))
        self._fc = {k: v for k, v in self._fc.items() if k in tuple(float(x[0]) for x in self.hist)}
        self.e_prev = None                         # no estimate for the redone step: the next step starts as a first step (estimate at the predictor)
        return u
    # ---- adaptive stepping (18 Oct): the embedded estimate of the step is the local error estimate; the history is re-gridded
    #      to a new spacing by quintic Hermite interpolation through three stored levels (error O(h^6)), f and Jf + f_t at the
    #      new levels are evaluated (counted), and the lagged estimate is rescaled by (h_new/h_old)^(p+1).
    def step_est(self, t, h):
        e_before = self.e_prev; u = self.step(t, h)
        e = self.e_prev if (self.e_prev is not None and self.e_prev is not e_before) else None
        return u, e
    def regrid(self, h_new):
        if self.opts.get('varstep', False): return             # variable-step member: the history is used as it is (node-dependent weights)
        hist = self.hist; tn = hist[-1][0]; h_old = self.dt
        if len(hist) < 3: return
        ts = [x[0] for x in hist]; us = [x[1] for x in hist]; fs = [self._fval(u_, t_) for t_, u_ in hist]
        new = [(tn, hist[-1][1])]
        for k in range(1, self.nhist + 1):
            tau = tn - k * h_new
            if tau < ts[0] - 1e-12 * h_new: raise RuntimeError('regrid: new history outside the stored span')
            j = min(range(1, len(ts) - 1), key=lambda m: abs(ts[m] - tau))          # middle node of the three-level stencil
            from ..base import hermite_quintic
            new.append((tau, hermite_quintic(ts[j - 1:j + 2], us[j - 1:j + 2], fs[j - 1:j + 2], tau))); _V('axpy', hist[-1][1].size, 6)   # 6 weighted data (python sum)
        new.reverse(); self.hist = new; self.c.nregrid += 1
        if self.e_prev is not None: self.e_prev *= (h_new / h_old) ** self.opts.get('regrid_exp', self.order + 1)
        self._fc = {k: v for k, v in self._fc.items() if k in tuple(float(x[0]) for x in new)}
    # ---- pred='auto': online selection between the action-free (learned) predictor and the rational one by the measured
    #      counted cost per step. Epochs of `auto_epoch` steps: explore each candidate once, then exploit the cheaper one and
    #      re-trial the other every `auto_retrial` steps (the step cost includes the predictor's action or MACs, the
    #      corrections it needs and any fallback). Production codes select orders/methods the same way, by measured cost. ----
    def _auto_candidates(self):
        free = 'ml3' if isinstance(self, RHEM3) and hasattr(self, '_ml_pred') else ('quintic' if isinstance(self, RHEM3) else ('ml' if hasattr(self, '_ml_pred') else 'quartic'))
        return [free, 'rational']
    def _auto_choice(self):
        st = getattr(self, '_auto', None)
        if st is None:
            st = self._auto = dict(cand=self._auto_candidates(), cur=0, costs={}, k=0, phase='explore', since=0, best=None)
        return st['cand'][st['cur']]
    def _auto_record(self, dc, dk):
        if self.opts.get('pred') != 'auto' or getattr(self, '_auto', None) is None or self.e_prev is None: return
        st = self._auto; E = int(self.opts.get('auto_epoch', 8)); R = int(self.opts.get('auto_retrial', 64)); gate = float(self.opts.get('auto_gate', 1.6)); c = st['cand'][st['cur']]
        st['costs'].setdefault(c, []).append(dc); st.setdefault('corr', {}).setdefault(c, []).append(dk); st['k'] += 1
        free, rat = st['cand'][0], st['cand'][1]
        def mean(x, key='costs'): return float(np.mean(st[key][x][-E:]))
        if st['phase'] == 'explore':                 # first epoch with the free predictor; the rational one is tried only if the free one needs >= gate corrections per step
            if st['k'] >= E:
                st['k'] = 0
                if c == free and mean(free, 'corr') < gate: st['best'] = free; st['phase'] = 'exploit'; st['since'] = 0
                elif c == free: st['cur'] = 1
                else:
                    st['best'] = min((free, rat), key=mean); st['cur'] = st['cand'].index(st['best']); st['phase'] = 'exploit'; st['since'] = 0; self.c.nautosw += int(st['best'] == rat)
        elif st['phase'] == 'exploit':
            st['since'] += 1
            if st['since'] >= R:
                st['since'] = 0
                if st['best'] == rat or mean(free, 'corr') >= gate:          # re-trial of the other candidate for one epoch
                    other = rat if st['best'] == free else free; st['cur'] = st['cand'].index(other); st['phase'] = 'trial'; st['k'] = 0
        else:
            if st['k'] >= E:
                other = st['cand'][st['cur']]
                if mean(other) < mean(st['best']): st['best'] = other; self.c.nautosw += 1
                st['cur'] = st['cand'].index(st['best']); st['phase'] = 'exploit'; st['since'] = 0; st['k'] = 0
    def _step_core(self, t, h):
        (tn, un), (tm, um) = self.hist[-1], self.hist[-2]; tn1 = t + h
        fn, fm = self._fval(un, tn), self._fval(um, tm)
        P, EW1, EW0, EWm, EWd = (self.num[k] for k in ('P', 'EW1', 'EW0', 'EWm', 'EWd'))
        herm, hess = self.hermite, self.opts.get('hessian', True)
        self._fc = {k: v for k, v in self._fc.items() if k in (float(tn), float(tm))}
        fform = self.opts.get('fform', True) and herm and not self.opts.get('stale_Nm', False)
        class _D(dict):
            # N-vectors formed only when a path needs them (rational predictor, first-step estimate, Newton matrix, record)
            def __getitem__(me, k):
                if k in ('Nn', 'Nm', 'Ndn') and not dict.__contains__(me, k):
                    L = dict.__getitem__(me, 'L'); me['Nn'] = fn - self._Lv(L, un); me['Nm'] = fm - self._Lv(L, um); me['Ndn'] = self._Jf_ft(un, tn) - self._Lv(L, fn); _V('axpy', self.n, 3)
                return dict.__getitem__(me, k)
        def setup(L):
            """everything that depends on the frozen L: X-action, E^{-1} action, split data, the known right-hand side."""
            Xv = lambda v: h * self._Lv(L, v)
            _opscale(L, self.n); Einv = self.lin.inv_op(self.Ecoef, h * L)
            if fform:   # r = P(X) u_n + h EW0(X) N_n + h EWm(X) N_m with N_k = f_k - X u_k / h: one Horner (2 L-applications instead of 4)
                r = self._horner(Xv, self._comb([(P, un, 1.0), (EW0, fn, h), ([0.0] + list(EW0), un, -1.0), (EWm, fm, h), ([0.0] + list(EWm), um, -1.0)]))
                return _D(L=L, Xv=Xv, Einv=Einv, r=r)
            Nn, Nm = fn - self._Lv(L, un), fm - self._Lv(L, um); _V('axpy', self.n, 2)
            if self.opts.get('stale_Nm', False) and getattr(self, '_L_prev', None) is not None:
                Nm = fm - self._Lv(self._L_prev, um); _V('axpy', self.n)          # ablation: N_{n-1} left as computed with the PREVIOUS step's L (an implementation slip)
            Ndn = (self._Jf_ft(un, tn) - self._Lv(L, fn)) if herm else None
            if herm: _V('axpy', self.n)
            r = self._horner(Xv, self._comb([(P, un, 1.0), (EW0, Nn, h), (EWm, Nm, h)]))
            return _D(L=L, Xv=Xv, Einv=Einv, Nn=Nn, Nm=Nm, Ndn=Ndn, r=r)
        L_un = self.L_scale * self._L(un); S0 = [None]; _opscale(L_un, self.n, None)
        def setup0():
            if S0[0] is None: S0[0] = setup(L_un)
            return S0[0]
        S = [None]; ncorr0 = self.c.nnewton; act_pair = [None, None]
        Fbox = [None]
        def G(u):
            with LG.component('pass'): return G_(u)
        def G_(u):
            d = S[0]; L, Xv = d['L'], d['Xv']
            fu = self._f(u, tn1); Fbox[0] = fu
            if fform:   # h EW1(X) N(u) + h^2 EWd(X) Ndot(u) in the (f, u) form: one Horner of degree 3 (3 L-applications instead of 4)
                Jfu = self._jvp(u, fu, tn1) + self._ft(u, tn1); itol('corr'); _V('axpy', u.size, 3)   # J f + f_t; r + Horner; u - E^-1(.)
                return u - d['Einv'].apply(d['r'] + self._horner(Xv, self._comb([(EW1, fu, h), ([0.0] + list(EW1), u, -1.0), (EWd, Jfu, h * h), ([0.0] + list(EWd), fu, -h)])))
            Nu = fu - self._Lv(L, u); terms = [(EW1, Nu, h)]; _V('axpy', u.size, 3)
            if herm:
                Nd = self._jvp(u, fu, tn1) - self._Lv(L, fu) + self._ft(u, tn1); terms.append((EWd, Nd, h * h)); _V('axpy', u.size, 2)
            itol('corr'); return u - d['Einv'].apply(d['r'] + self._horner(Xv, self._comb(terms)))
        def Jg(u):        # dense Newton matrix (dense backend only; forming it is not charged beyond the n tangents of J)
            d = S[0]; L, X = d['L'], h * d['L']; I = self._eye()
            J = self._jac(u, tn1); JmL = J - L
            M = h * (_polymat(EW1, X) @ JmL)
            if herm: M = M + h * h * (_polymat(EWd, X) @ (JmL @ J))
            return I - d['Einv'].mat @ M
        def jmv(u, v):    # Krylov tangent: 2 (+1 Hessian) tangents, ~4 L-applications, ONE action
            d = S[0]; L, Xv = d['L'], d['Xv']
            Jv = self._jvp(u, v, tn1); terms = [(EW1, Jv - self._Lv(L, v), h)]; _V('axpy', v.size, 2)   # J v - L v; v - E^-1(.)
            if herm:
                Ndv = self._jvp(u, Jv, tn1) - self._Lv(L, Jv); _V('axpy', v.size)
                if hess and hasattr(self.p, 'hvp'):   # (dJ/du . v) f(u): exact Hessian-vector product, one tangent
                    f0 = Fbox[0] if Fbox[0] is not None else self._f(u, tn1)
                    self.c.nJ += 1; Ndv = Ndv + self.p.hvp(u, v, f0, tn1); _V('axpy', v.size)
                terms.append((EWd, Ndv, h * h))
            if hasattr(self.lin, 'tol'): self.lin.direct = True    # inside GMRES the action must be an exact linear operator: direct solves
            return v - d['Einv'].apply(self._horner(Xv, self._comb(terms)))
        # ---- predictor: explicit Hermite extrapolation of N through the rational weights (one action), or the
        #      action-free cubic Hermite extrapolation of u itself (pred='hermite_u': u_n, u_{n-1}, f_n, f_{n-1}) ----
        pmode = self.opts.get('pred', 'rational')
        if pmode == 'auto': pmode = self._auto_choice()
        if self.e_prev is None or self.opts.get('E1', 0.1) is None: pmode = 'rational'      # no stop rule yet (first step: damped Newton to tol): exact path only
        def itol(kind):
            """inner tolerance of a solver-aware backend (mg1d.MultigridBackend) per action kind, policy opts['inner_tol']:
            'fixed' (backend default) or 'est': tied to the lagged estimate — predictor cP*e/|u|, corrections cC*theta*e/|u|,
            estimate 0.1 (one digit); clipped to [1e-10, 1e-3]."""
            if not hasattr(self.lin, 'tol'): return
            self.lin.direct = self.e_prev is None                                        # Newton path (no stop rule): exact operator, direct solves
            if self.opts.get('inner_tol', 'fixed') != 'est':
                self.lin.tol = getattr(self.lin, 'tol_default', self.lin.tol); self.lin.atol = 0.0; return
            if self.e_prev is None: return
            # absolute residual bound in the state norm (||A^-1|| <= 1): the action's error is then <= the bound
            th = self.opts.get('E1', 0.1); scale = min(self.e_prev, getattr(self, '_last_delta', self.e_prev))   # lagged estimate, capped by the last correction size
            if kind == 'pred': a = self.opts.get('cP', 1.0) * scale                       # the predictor only starts the corrections
            elif kind == 'corr': a = self.opts.get('cC', 0.1) * th * scale                # well below the allowed iteration error
            else: a = 0.1 * scale                                                        # the estimate needs one digit
            self.lin.tol = 1e-13; self.lin.atol = float(a)      # absolute bound binds; the relative part is only a round-off floor
        # self-protection of the learned predictor: when half of the last 8 steps fell back to the rational predictor,
        # the next 8 steps use it directly (no wasted corrections); then the learned predictor is tried again
        if pmode in ('ml', 'ml1') and getattr(self, '_ml_off', 0) > 0: self._ml_off -= 1; pmode = 'rational'; self.c.nmloff += 1
        fb0 = self.c.npredfb
        def rational_pred():
            with LG.component('pred'): return rational_pred_()
        def rational_pred_():
            """the production predictor: explicit Hermite extrapolation of N through the rational weights, one action."""
            d = setup0(); S[0] = d
            if herm:
                NP = d['Nm'] + 2 * h * d['Ndn']; hNdP = 2 * d['Nm'] - 2 * d['Nn'] + 3 * h * d['Ndn']
                sP = self._comb([(EW1, NP, h), (EWd, hNdP, h)])
                vin = d['r'] + self._horner(d['Xv'], sP); itol('pred'); uPr = d['Einv'].apply(vin); act_pair[0], act_pair[1] = vin.copy(), uPr.copy()
                _V('axpy', self.n, 4); _V('vop', self.n, 2)        # NP, hNdP (2), r + Horner; two copies
            else:
                sP = self._comb([(EW1, 2 * d['Nn'] - d['Nm'], h)]); _V('axpy', self.n, 2)
                itol('pred'); uPr = d['Einv'].apply(d['r'] + self._horner(d['Xv'], sP))
            return uPr
        free_pred = pmode in ('ml', 'ml1', 'quartic', 'hermite_u')      # action-free predictors fall back to the rational one (below)
        _pd_ = _push('pred')
        if pmode == 'ml':
            # learned predictor v2 (ml/ML_PLAN.md): tiny periodic CNN on 10 channels predicts the residual of the
            # action-free O(h^5) predictor u_Q = u_H - 2D in units of the curvature defect s_E; no action, no new f
            from ...ml.features import pred_channels2
            Ndn_un = self._Jf_ft(un, tn) - self._Lv(L_un, fn); _V('axpy', self.n)   # one L-application instead of the full set-up at u_n
            ch, uQ, sE = self._feat(pred_channels2, un, um, fn, fm, self._Jf_ft(un, tn), Ndn_un, h, self._diffusivity(un), getattr(self.p, 'dx', 1.0))
            net, meta = self._ml_pred; self.c.nMAC += meta['macs_per_point'] * self.n
            out = self._nn(net, ch[meta['channels']][None, :, :])[0, 0]; uP = uQ + sE * out
            _V('vop', self.n, len(meta['channels']) + 7); _V('axpy', self.n, 5); _V('norm', self.n, 3)   # channel select; uP; diag: s_max, out_max, out_rms, dQ, dlin, dP
            self._ml_diag = dict(sE=sE, s_max=float(np.abs(un - um).max()), out_max=float(np.abs(out).max()), out_rms=float(np.sqrt(np.mean(out ** 2))),
                                 dQ=float(np.linalg.norm(uQ - un)), dlin=float(np.linalg.norm(un - um)), dP=float(np.linalg.norm(uP - un)))
        elif pmode == 'ml1':
            # v1 (kept for the record): CNN on 7 channels -> (u_{n+1} - u_n)/s; its error is a fixed fraction of the increment
            from ...ml.features import pred_channels
            ch, sc = self._feat(pred_channels, un, um, fn, fm, setup0()['Ndn'], h, self._diffusivity(un), getattr(self.p, 'dx', 1.0))
            net, meta = self._ml_pred; self.c.nMAC += meta['macs_per_point'] * self.n
            uP = un + sc * self._nn(net, ch[None, :, :])[0, 0]; _V('axpy', self.n)
        elif pmode == 'quartic':
            # action-free O(h^5) predictor: cubic Hermite of u corrected by its curvature defect (uses the cached u_tt = J f + f_t)
            from ...ml.features import quartic_u
            uP = quartic_u(un, um, fn, fm, self._Jf_ft(un, tn), h)
        elif pmode == 'hermite_u':
            uP = 5 * um - 4 * un + h * (2 * fm + 4 * fn); _V('axpy', self.n, 3); _V('scale', self.n, 2)      # cubic Hermite through (t_{n-1}, u_{n-1}, f_{n-1}), (t_n, u_n, f_n) evaluated at t_{n+1}
        else:
            uP = rational_pred()
        def guard(uP):
            if not _admissible(self.p, uP): return True
            _V('axpy', self.n, 2); _V('norm', self.n, 3)
            return np.linalg.norm(uP - un) > 3.0 * np.linalg.norm(un - um) + 0.5 * np.linalg.norm(un)
        if guard(uP) and free_pred and self.opts.get('pred_fallback', True):
            uP = rational_pred(); self.c.npredfb += 1; free_pred = False
        if guard(uP):
            _V('axpy', self.n)
            with LG.atomic('admissible'): uP = self._guess(2 * un - um, un)
            self.c.npredguard = getattr(self.c, 'npredguard', 0) + 1
        _pop(_pd_)
        uP0 = uP
        # ---- stop rule (shared by every correction mode) ----
        thE1 = self.opts.get('E1', 0.1); trace = []
        def stop_fn(u, du, it, nd_prev):
            nd = np.linalg.norm(du)
            if it == 0: rate = min(1.0, self.crate)
            else:
                rate = nd / nd_prev if nd_prev > 0 else 1.0
                if it == 1: self.crate = max(0.3 * self.crate, rate)
            return rate * nd <= thE1 * self.e_prev
        if self.e_prev is None and thE1 is not None and herm and self.opts.get('first_step', 'newton') == 'estimate' and np.all(np.isfinite(uP)):
            # first step (no lagged estimate yet): evaluate the embedded estimate AT THE PREDICTOR (one f, one tangent,
            # one action) and run the production corrections with it, instead of full Newton-GMRES to 1e-9 (16 Oct:
            # the Newton start was 40-90% of the whole run at coarse steps)
            d = S[0] if S[0] is not None else setup0(); S[0] = d; L = d['L']
            fP = self._f(uP, tn1); NP = fP - self._Lv(L, uP); NdP = self._jvp(uP, fP, tn1) + self._ft(uP, tn1) - self._Lv(L, fP)
            aP = h * d['Ndn'] + 0.25 * d['Nm'] + d['Nn'] - 1.25 * NP + 0.5 * h * NdP
            _V('axpy', self.n, 7); _V('scale', self.n); _V('norm', self.n)     # NP, NdP (2), aP (4); h E^-1(.), its norm
            if hasattr(self.lin, 'tol') and self.opts.get('inner_tol', 'fixed') == 'est': self.lin.direct = False; self.lin.tol = 1e-3; self.lin.atol = 0.0   # one-digit estimate: relative 1e-3 is plenty
            self.e_prev = float(np.linalg.norm(h * d['Einv'].apply(self._horner(d['Xv'], self._comb([(self.EWom, aP, 1.0)]))))); self.c.nfirstest += 1
            first_est = True
        else: first_est = False
        use_stop = thE1 is not None and herm and self.e_prev is not None
        solver = self.opts.get('solver', 'newton'); picard_rate = self.opts.get('picard_rate', 0.5)
        kw = dict(tol=self.opts.get('newton_tol', 1e-9), counters=self.c, precond=None, jmv=jmv, chord_at=self._chord(un), fixed_iters=self.opts.get('corrections'), stop_fn=stop_fn if use_stop else None, trace=trace)
        W1SUP = max(abs(v) for v in [self.num['EW1'][0]])     # sup_{Re x<=0} |W_1(x)| = |W_1(0)| = 29/48 for E3 and E5 (checked on the imaginary axis)
        form = self.opts.get('form', 'W'); acP = self.opts.get('fallback_precond', None)      # 'chordJ': (I - a h J)(I - conj(a) h J), full J
        def GE(u):        # E-form residual (the lanes' production form): E(X) u - [r + s(u)]; polynomial applications only
            d = S[0]; L, Xv = d['L'], d['Xv']
            fu = self._f(u, tn1); Fbox[0] = fu; Nu = fu - self._Lv(L, u); terms = [(EW1, Nu, h)]
            _V('axpy', u.size, 3); _V('scale', u.size, len(self.Ecoef))
            if herm:
                Nd = self._jvp(u, fu, tn1) - self._Lv(L, fu) + self._ft(u, tn1); terms.append((EWd, Nd, h * h)); _V('axpy', u.size, 2)
            return self._horner(Xv, [c * u for c in self.Ecoef]) - (d['r'] + self._horner(Xv, self._comb(terms)))
        def jmvE(u, v):
            d = S[0]; L, Xv = d['L'], d['Xv']
            Jv = self._jvp(u, v, tn1); terms = [(EW1, Jv - self._Lv(L, v), h)]
            _V('axpy', v.size, 2); _V('scale', v.size, len(self.Ecoef))
            if herm:
                Ndv = self._jvp(u, Jv, tn1) - self._Lv(L, Jv); _V('axpy', v.size)
                if hess and hasattr(self.p, 'hvp'):
                    f0 = Fbox[0] if Fbox[0] is not None else self._f(u, tn1)
                    self.c.nJ += 1; Ndv = Ndv + self.p.hvp(u, v, f0, tn1); _V('axpy', v.size)
                terms.append((EWd, Ndv, h * h))
            return self._horner(Xv, [c * v for c in self.Ecoef]) - self._horner(Xv, self._comb(terms))
        def fallback_precond(u):
            if acP == 'chordJ':
                a = 29 / 96 + 1j * math.sqrt(1 / 8 - (29 / 96) ** 2)        # (1 - a z)(1 - conj(a) z) = 1 - (29/48) z + z^2/8 : a = 0.30208 + 0.18370i
                return ('chordJ', a, h * self._jac(u, tn1))
            return None
        def corrections(uP, fb_on_switch=False):
            """Production corrections. 'picard'/'hybrid': functional iteration u <- u - G(u) (one action, no Krylov) while the
            local contraction estimate rho = sup|W1| * h * ||(J - L) du|| / ||du|| (one tangent) stays <= picard_rate;
            'hybrid' switches to Newton-GMRES for the rest of the step otherwise. Stop: rate * ||du|| <= theta * e_prev,
            rate = max(carried crate, rho) for the first correction, the observed ratio afterwards.
            form='E': the E-form residual with E^{-1} as the GMRES preconditioner (the lanes' production form), Newton only."""
            if form == 'E':
                d = S[0]; pc = ('poly', list(self.Ecoef), h * d['L'])
                kwE = dict(kw); kwE.update(precond=pc, jmv=jmvE)
                return newton(GE, Jg, uP, self.lin, **kwE)[0]
            if not use_stop or solver == 'newton':
                if acP is None: return newton(G, Jg, uP, self.lin, **kw)[0]
                kwP = dict(kw); kwP['precond'] = fallback_precond(uP); return newton(G, Jg, uP, self.lin, **kwP)[0]
            d = S[0]; L = d['L']; u = uP.copy(); nu = 1.0 + np.linalg.norm(u); _V('vop', u.size); _V('norm', u.size); g = G(u); nd_prev = 0.0
            mode = 'picard'; self.lin.begin_newton(Jg, None, jmv); pcN = None; refreshed = 0
            for it in range(60):
                self.c.nnewton += 1
                if mode == 'picard':
                    dup = -g; ndp = np.linalg.norm(dup); _V('scale', u.size); _V('norm', u.size)
                    if (it == 0 and self.opts.get('rho_first', True)) or (it > 0 and not self.opts.get('rho_first_only', True)):
                        rho = W1SUP * h * np.linalg.norm(self._jvp(u, dup, tn1) - self._Lv(L, dup)) / ndp if ndp > 0 else 0.0     # tangent-based local contraction bound
                        if ndp > 0: _V('axpy', u.size); _V('norm', u.size)
                    elif it == 0:
                        rho = 0.0                                              # tangent-free: no switch at it = 0 (decided by the observed rate at it = 1); the stop rule uses the carried rate
                    else:
                        rho = ndp / nd_prev if nd_prev > 0 else 0.0            # observed contraction of the functional iteration (no tangent)
                    if it == 0 and fb_on_switch and self.opts.get('diag') is not None:
                        self.opts['diag'].append(dict(t=tn, h=h, N=self.p.T / h, rho=rho, d1=ndp, e_prev=self.e_prev, s=float(np.linalg.norm(un - um)), ml=self._ml_diag))
                    if solver == 'hybrid' and rho > picard_rate:
                        if fb_on_switch and rho > max(picard_rate, 2.0 * self.crate_p): self._fb_reason = ('rate', it, rho); raise _PredFallback()     # action-free predictor too poor: redo the step from the rational predictor
                        if self.opts.get('L_at', 'pred') in ('iterate', 'adaptive') and refreshed < self.opts.get('max_refresh', 3) and it > 0:
                            refreshed += 1; self.c.nLrefresh += 1; S[0] = setup(self.L_scale * self._L(u)); L = S[0]['L']; g = G(u); dup = -g; ndp = np.linalg.norm(dup)   # quasi-Newton: refresh L at the iterate first
                            _opscale(L, self.n, None); _V('scale', u.size); _V('norm', u.size)
                        elif not self.opts.get('newton_switch', False): raise RuntimeError('corrections do not contract')     # production: rejected step -> substep fallback
                        else: mode = 'newton'; self.c.nswitch += 1; pcN = fallback_precond(u)
                if mode == 'picard':
                    du = dup; self.c.npicard += 1
                    rate = max(min(1.0, self.crate_p), rho) if it == 0 else (np.linalg.norm(du) / nd_prev if nd_prev > 0 else 1.0)
                else:
                    du = self.lin.newton_solve(G, Jg, u, g, pcN, jmv, None)
                    rate = min(1.0, self.crate) if it == 0 else (np.linalg.norm(du) / nd_prev if nd_prev > 0 else 1.0)
                if it > 0 and nd_prev > 0: _V('norm', u.size)
                u = u + du; nd = np.linalg.norm(du); self._last_delta = nd; _V('axpy', u.size); _V('norm', u.size); _V('vop', u.size)   # update, its norm, isfinite
                if it == 1:
                    if mode == 'picard': self.crate_p = max(0.3 * self.crate_p, rate)
                    else: self.crate = max(0.3 * self.crate, rate)
                if not np.all(np.isfinite(u)): raise RuntimeError('corrections diverged')
                if rate * nd <= thE1 * self.e_prev or nd <= kw['tol'] * nu: return u
                if self.opts.get('L_at', 'pred') == 'iterate' and mode == 'picard':
                    S[0] = setup(self.L_scale * self._L(u)); L = S[0]['L']; _opscale(L, self.n, None)          # L refreshed at the current iterate (free in the counted model but for n_L)
                nd_prev = nd; g = G(u)
            return u
        # ---- L at the predicted state (W-property: order independent of L; J - L drops to O(h^3)) ----
        def solve_from(uP, fb):
            _V('vop', self.n)
            if self.opts.get('L_at', 'pred') in ('pred', 'iterate') and np.all(np.isfinite(uP)):
                try:
                    S[0] = setup(self.L_scale * self._L(uP)); _opscale(S[0]['L'], self.n, None)                  # the u_n set-up is not needed on this path (16 Oct: it was formed and discarded, 6 L per step)
                    return corrections(uP, fb)
                except _PredFallback: raise
                except (RuntimeError, ValueError, np.linalg.LinAlgError) as e:
                    if fb: self._fb_reason = ('exc', str(e)[:40]); raise _PredFallback()
                    S[0] = setup0(); return corrections(uP, fb)
            if S[0] is None: S[0] = setup0()
            try: return corrections(uP, fb)
            except (RuntimeError, ValueError, np.linalg.LinAlgError) as e:
                if fb: self._fb_reason = ('exc', str(e)[:40]); raise _PredFallback()
                raise
        fb = free_pred and self.opts.get('pred_fallback', True)
        try:
            u = solve_from(uP, fb or first_est)
        except _PredFallback:
            if self.opts.get('diag') is not None: self.opts['diag'][-1]['fb'] = self._fb_reason
            if free_pred and fb:
                # the action-free predictor failed the first contraction test: pay one action for the rational predictor
                # (from the u_n operator) and run the production path; one f, one tangent and one action were wasted
                self.c.npredfb += 1; uP = rational_pred(); uP0 = uP          # rational_pred() resets S[0] to the u_n set-up
            if first_est and not np.all(np.isfinite(uP)): uP = rational_pred(); uP0 = uP
            if first_est:
                # first step: the functional corrections did not contract on an unresolved start. Production: the step is rejected and
                # redone as one-step-member substeps (the substep fallback of step(), bounded cost); the Newton start is the old option.
                if not self.opts.get('first_newton', False): raise RuntimeError('first step: corrections did not contract')
                self.e_prev = None; kw['stop_fn'] = None; self.c.nfirstnewton += 1
                if hasattr(self.lin, 'tol'): self.lin.direct = True
                S[0] = setup(self.L_scale * self._L(uP)); _opscale(S[0]['L'], self.n, None); u = newton(G, Jg, uP, self.lin, **kw)[0]
            else:
                u = solve_from(uP, False)
        if self.opts.get('pred') in ('ml', 'ml1'):
            hist = getattr(self, '_fb_hist', []); hist.append(1 if self.c.npredfb > fb0 else 0); self._fb_hist = hist[-8:]
            if sum(self._fb_hist) >= 4 and getattr(self, '_ml_off', 0) == 0: self._ml_off = 8; self._fb_hist = []
        if not use_stop and thE1 is not None and len(trace) >= 2 and trace[0] > 0: self.crate = trace[1] / trace[0]   # seed the rate
        self._L_prev = S[0]['L']
        # ---- embedded error estimate at the accepted state (sharp form, one action); its f and Jf are the next level's ----
        _V('vop', self.n)
        _ed_ = _push('est')
        if herm and np.all(np.isfinite(u)):
            d = S[0]; L = d['L']
            fu = self._fval(u, tn1); Jfu = self._Jf_ft(u, tn1)
            self._nest = getattr(self, '_nest', 0) + 1
            if fform:   # alpha in the (f, u) form: one L-application (instead of 2 + the three N-vectors)
                Jfn_ = self._Jf_ft(un, tn)
                alpha = (h * Jfn_ + 0.25 * fm + fn - 1.25 * fu + 0.5 * h * Jfu) - self._Lv(L, h * fn + 0.25 * um + un - 1.25 * u + 0.5 * h * fu)
                _V('axpy', self.n, 9)
            else:
                Nu = fu - self._Lv(L, u); Ndu = Jfu - self._Lv(L, fu)
                alpha = h * d['Ndn'] + 0.25 * d['Nm'] + d['Nn'] - 1.25 * Nu + 0.5 * h * Ndu; _V('axpy', self.n, 6)
            if self.opts.get('est', 'exact') == 'ml':
                # learned estimate: MLP on 9 cheap features (two FFTs + norms), no action; exact estimate every est_check steps for the log
                from ...ml.features import est_features
                feats, eb, es = self._feat(est_features, alpha, h, self._diffusivity(un), getattr(self.p, 'dx', 1.0), counters=self.c)   # counts its FFTs (nfft, nrfft)
                net, meta = self._ml_est
                self.c.nMAC += meta['macs']                        # the MLP forward pass (Sanaa ruling 19 Oct: no '+12 n' FFT estimate)
                self.c._mac_extra += 12 * alpha.size               # decision_work only (the 18 Oct measure the pred='auto' switch reads); never recorded
                self.e_prev = float(eb * 10 ** min(0.0, self._nn(net, ((feats - meta['mu']) / meta['sd'])[None, :])[0, 0])); self.e_log.append((tn1, self.e_prev))   # e_sharp <= e_bound always (|E^-1| <= 1 on the left half-plane): clip
                if (self._nest % int(self.opts.get('est_check', 8))) == 0:
                    itol('est'); e_vec = h * d['Einv'].apply(self._horner(d['Xv'], self._comb([(self.EWom, alpha, 1.0)])))
                    self.e_check.append((tn1, float(np.linalg.norm(e_vec)), self.e_prev)); _V('scale', self.n); _V('norm', self.n)
            elif self.e_prev is None or (self._nest % int(self.opts.get('est_every', 1))) == 0:
                itol('est'); e_vec = h * d['Einv'].apply(self._horner(d['Xv'], self._comb([(self.EWom, alpha, 1.0)])))
                self.e_prev = float(np.linalg.norm(e_vec)); self.e_log.append((tn1, self.e_prev)); _V('scale', self.n); _V('norm', self.n)
            rec = self.opts.get('record')
            if rec is not None:        # training data for the ML components (ml/ML_PLAN.md): one tuple per accepted step
                d0 = setup0()
                rec.append(dict(h=h, t=tn, un=un.copy(), um=um.copy(), fn=fn.copy(), fm=fm.copy(), Ndn0=d0['Ndn'].copy(),
                                uP=uP0.copy(), u1=u.copy(), alpha=alpha.copy(), e_sharp=self.e_prev, e_bound=float(self.EWom[0] * h * np.linalg.norm(alpha)),
                                kappa=self._diffusivity(un).copy(), upp=self._Jf_ft(un, tn).copy(), dx=getattr(self.p, 'dx', 1.0), ncorr=self.c.nnewton - ncorr0,
                                act_in=act_pair[0], act_out=act_pair[1]))
        _pop(_ed_)
        return u


# ----------------------------------------------------------------------------------------------------------
# HEM3: the THREE-step member (order 5 classical / 4 strict), Padé(2,3) denominator (unique for the (-2,-1,0,1,1') nodes),
# same machinery as RHEM2: one shared-denominator action per vector, functional corrections with the observed-rate switch,
# estimator-coupled stop rule, L at the predictor (refreshed at the iterate), first step from the embedded estimate.
# Stability (numerical scan of the split test equation, 17 Oct 04:35): stable for all x <= -0.1 and all tested s with
# Re(x + s) < 0; a small unstable pocket only at |x| <= 0.01 with |s| ~ 2.5 imaginary (non-stiff, oscillatory N).
