"""ml/nn2/stepmap.py — the one time step of rHEM3 as a map, outside the production loop.

Given the three history levels (u_n, u_{n-1}, u_{n-2}) at their ACTUAL times (t_n, t_{n-1}, t_{n-2}), their f values, the step h,
the step equation of the three-step member is

    E(X) u = P(X) u_n + h [EW_1(X) N(u) + EW_0(X) N_n + EW_{-1} N_{n-1} + EW_{-2} N_{n-2}] + h^2 EW_d(X) Ndot(u),   X = h L.

The production scheme (W-form, L_at='iterate') rebuilds L at the current iterate before every pass, so one Picard pass applies

    G_hat(u) = Phi_{L(u)}(u),      d(u) = G_hat(u) - u        (production's dup = -G(u), rhem3._step_core)

and the accepted step is its fixed point u* = G_hat(u*). u* is path independent when L(u) is a pure function of u (Lvar 'exact' /
'frozen'); for Lvar 'lagged' (T6 split) p.L(u) is STATEFUL, G_hat is not a function of u and StepMap refuses the equation.

PROVENANCE (L011, review 24 Oct): nothing of the step algebra is re-implemented by hand any more.
  - the weights: coefficients.HEM3, or varstep.coeffs(*varstep.ratios_key(w1, w2)) exactly where rhem3._step_core switches to
    them (option varstep and a non-unit ratio); `step_weights` below is that branch, line for line;
  - the operators: the PRODUCTION scheme's own counted primitives (_L -> _form, _Lv, _f, _jvp, _ft, _comb, _horner, lin.inv_op)
    on a PRIVATE rHEM3 instance (`private_scheme`): its own Counters / ledger, never the live run's;
  - the formula of r and G: the f-form (fform=True, production default) and the N-form of rhem3 setup() / G_(), same term order.
A run's ledger is never touched: every evaluation runs inside ledger.activate(<the private scheme's ledger>) (module-level _V /
LG.charge calls included). Cross-checks against production's RECORDED dup_k and pass_tight ustar: tests/test_nn2.py.
The ML-3 Ndot arm (option ndot) and L_at != 'iterate' are a different map: refused."""
import numpy as np
from ...integrators.sanaa.coefficients import HEM3
from ...integrators.sanaa import varstep as _VS
from ...benchmark import ledger as LG

UNIFORM_TOL = 1e-9          # rhem3._step_core: |w - 1| > 1e-9 switches to the variable-step weights
WEIGHT_KEYS = ('E', 'P', 'EW1', 'EW0', 'EWm1', 'EWm2', 'EWd')

class NotAFixedMap(ValueError):
    """the equation / scheme combination has no path-independent step map (lagged L, Ndot arm, L not at the iterate)"""

def check_map_ok(scheme):
    """raise NotAFixedMap unless G_hat is a pure function of u for this scheme (the generation refusals)"""
    p = scheme.p; o = getattr(scheme, 'opts', {})
    if getattr(p, 'Lvar', 'exact') == 'lagged': raise NotAFixedMap("Lvar='lagged' (T6 split): p.L(u) is stateful, u* is not path independent")
    if o.get('ndot') is not None: raise NotAFixedMap(f"ndot={o.get('ndot')!r}: the ML-3 Ndot arm is a different map")
    if o.get('L_at', 'iterate') != 'iterate': raise NotAFixedMap(f"L_at={o.get('L_at')!r}: the map is L(u) at the iterate only")

def step_weights(opts, tn, tm, tq, h):
    """(weights dict, uniform, (w1, w2)) — rhem3._step_core lines 450-459: HEM3, or the variable-step weights when option varstep
    is on and a ratio differs from 1 by more than 1e-9. tm / tq None: uniform history is ASSUMED (only allowed without varstep)."""
    W = {k: HEM3[k] for k in WEIGHT_KEYS}
    if tm is None or tq is None:
        if opts.get('varstep', False): raise ValueError('varstep scheme: the history times tm, tq are required')
        return W, None, (np.nan, np.nan)
    w1, w2 = (tn - tm) / h, (tm - tq) / h; uniform = True
    if opts.get('varstep', False) and (abs(w1 - 1.0) > UNIFORM_TOL or abs(w2 - 1.0) > UNIFORM_TOL):
        C = _VS.coeffs(*_VS.ratios_key(w1, w2)); W.update({k: C[k] for k in ('EW1', 'EW0', 'EWm1', 'EWm2', 'EWd')}); uniform = False
    elif abs(w1 - 1.0) > UNIFORM_TOL or abs(w2 - 1.0) > UNIFORM_TOL: uniform = False     # production keeps HEM3 here (varstep off)
    return W, uniform, (w1, w2)

def private_scheme(scheme):
    """a fresh rHEM3 on the same problem and back-end class with only the options that define the map (fform, varstep): its own
    Counters / ledger / linear back-end, so nothing computed through it reaches the live run's counts, timers or ledger"""
    from ...integrators.sanaa.rhem3 import RHEM3
    o = getattr(scheme, 'opts', {})
    return RHEM3(scheme.p, backend=type(scheme.lin), fform=o.get('fform', True), varstep=o.get('varstep', False))

class StepMap:
    """the Picard map of one rHEM3 step on a fixed history, L rebuilt at the evaluation point (W-form).
    scheme: an rHEM3 whose map options are used; its OWN primitives evaluate the map unless private=True (then a private copy:
    the in-loop recorder). fn / fm / fq / Jfn: the history values production used (default: evaluated here at tn, tm, tq).
    weights: the weight dict production used (default: step_weights)."""
    def __init__(self, scheme, un, um, uq, t, h, tm=None, tq=None, fn=None, fm=None, fq=None, Jfn=None, weights=None, private=False):
        check_map_ok(scheme)
        self.s = private_scheme(scheme) if private else scheme; self.p = self.s.p
        self.un, self.um, self.uq = (np.asarray(v, float) for v in (un, um, uq)); self.t, self.h = float(t), float(h)
        self.tm = None if tm is None else float(tm); self.tq = None if tq is None else float(tq); self.tn1 = self.t + self.h
        W, self.uniform, self.ratios = step_weights(self.s.opts, self.t, self.tm, self.tq, self.h)
        self.W = dict(W) if weights is None else {k: weights[k] for k in WEIGHT_KEYS}
        self.fform = self.s.opts.get('fform', True); self._cache = None; self.n_eval = 0
        with self._quiet():
            s = self.s; tm_ = self.t - self.h if self.tm is None else self.tm; tq_ = self.t - 2 * self.h if self.tq is None else self.tq
            self.fn = s._f(self.un, self.t) if fn is None else np.asarray(fn, float)
            self.fm = s._f(self.um, tm_) if fm is None else np.asarray(fm, float)
            self.fq = s._f(self.uq, tq_) if fq is None else np.asarray(fq, float)
            self.Jfn = (s._jvp(self.un, self.fn, self.t) + s._ft(self.un, self.t)) if Jfn is None else np.asarray(Jfn, float)
    def _quiet(self): return LG.activate(self.s.c.led)
    # ---- rhem3 setup(L) ----
    def _setup(self, L):
        if self._cache is not None and self._cache[0] is L: return self._cache[1]
        s, h, W = self.s, self.h, self.W; un, um, uq, fn, fm, fq = self.un, self.um, self.uq, self.fn, self.fm, self.fq
        P, EW0, EWm1, EWm2 = W['P'], W['EW0'], W['EWm1'], W['EWm2']
        Xv = lambda v: h * s._Lv(L, v); Einv = s.lin.inv_op(W['E'], h * L)
        if self.fform:
            r = s._horner(Xv, s._comb([(P, un, 1.0), (EW0, fn, h), ([0.0] + list(EW0), un, -1.0), (EWm1, fm, h), ([0.0] + list(EWm1), um, -1.0), (EWm2, fq, h), ([0.0] + list(EWm2), uq, -1.0)]))
        else:
            Nn, Nm, Nq = fn - s._Lv(L, un), fm - s._Lv(L, um), fq - s._Lv(L, uq)
            r = s._horner(Xv, s._comb([(P, un, 1.0), (EW0, Nn, h), (EWm1, Nm, h), (EWm2, Nq, h)]))
        d = dict(L=L, Xv=Xv, Einv=Einv, r=r); self._cache = (L, d); return d
    def L_of(self, u):
        with self._quiet(): return self.s._L(u)
    def _g(self, u, L):
        """production's G_(u) = u - Phi_L(u) (rhem3 G_, same expression)"""
        s, h, W = self.s, self.h, self.W; d = self._setup(L); Xv = d['Xv']; EW1, EWd = W['EW1'], W['EWd']
        fu = s._f(u, self.tn1); Jfu = s._jvp(u, fu, self.tn1) + s._ft(u, self.tn1)
        if self.fform:
            return u - d['Einv'].apply(d['r'] + s._horner(Xv, s._comb([(EW1, fu, h), ([0.0] + list(EW1), u, -1.0), (EWd, Jfu, h * h), ([0.0] + list(EWd), fu, -h)])))
        Nu = fu - s._Lv(L, u); Ndu = Jfu - s._Lv(L, fu)
        return u - d['Einv'].apply(d['r'] + s._horner(Xv, s._comb([(EW1, Nu, h), (EWd, Ndu, h * h)])))
    def d(self, u, L=None):
        """the Picard increment at u, production's dup = -G_(u) (L = L(u) unless given)"""
        u = np.asarray(u, float)
        with self._quiet():
            self.n_eval += 1; return -self._g(u, self.s._L(u) if L is None else L)
    def G(self, u, L=None): return np.asarray(u, float) + self.d(u, L)
    # ---- exact fixed point ----
    def solve_exact(self, u0, tol=1e-12, maxit=400, anderson=6):
        """u* = G_hat(u*) to ||d|| <= tol (1 + ||u0||): Picard with Anderson(m) acceleration. Returns (u*, passes, converged).
        Converged only means the residual is small: a caller that needs THE production root also applies basin_ok."""
        u = np.array(u0, float); nu = 1.0 + np.linalg.norm(u); R, F = [], []
        for k in range(maxit):
            dk = self.d(u); g = u + dk; nr = np.linalg.norm(dk)
            if not np.isfinite(nr): return u, k, False
            if nr <= tol * nu: return g, k + 1, True
            if anderson and R:
                dR = np.array([dk - rr for rr in R[-anderson:]]); dF = np.array([g - ff for ff in F[-anderson:]])
                gam, *_ = np.linalg.lstsq(dR.T, dk, rcond=None); u_new = g - dF.T @ gam
                if np.all(np.isfinite(u_new)) and self.p.admissible(u_new): R.append(dk); F.append(g); u = u_new; continue
            R.append(dk); F.append(g); u = g
        return u, maxit, False
    def c_star(self, u, ustar): return ustar - self.G(u)
    def local_rate(self, u, ustar):
        """the exact contraction of one pass at u: ||u* - G_hat(u)|| / ||u* - u||"""
        e = np.linalg.norm(ustar - u); return float(np.linalg.norm(ustar - self.G(u)) / e) if e > 0 else 0.0

BASIN_K = 1.0            # u* must lie within BASIN_K * e_sharp of production's accepted state (production stops at theta e_prev, theta 0.1)
BASIN_FLOOR = 1e-12      # ... or within this relative round-off floor (1 + ||u1||) when e_sharp is below round-off

def basin_ok(ustar, u1, e_sharp, k=BASIN_K):
    """the basin guard: the exact root is the one production converged to, |u* - u1| <= max(k e_sharp, floor (1 + |u1|)).
    (False, dist) when e_sharp is not finite: no evidence, no record."""
    dist = float(np.linalg.norm(np.asarray(ustar) - np.asarray(u1)))
    if e_sharp is None or not np.isfinite(e_sharp): return False, dist
    return dist <= max(k * float(e_sharp), BASIN_FLOOR * (1.0 + float(np.linalg.norm(u1)))), dist

def from_record(scheme, r, tm=None, tq=None):
    """StepMap for one base record of ml/training/datasets.py (fields un, um, uq, t, h, fn, fm, fq, upp = J f + f_t at u_n): the
    history VALUES production used are taken from the record, so the map does not need the history times unless the scheme
    is variable-step (then tm / tq are required)"""
    return StepMap(scheme, r['un'], r['um'], r['uq'], float(r['t']), float(r['h']), tm=tm, tq=tq,
                   fn=r.get('fn'), fm=r.get('fm'), fq=r.get('fq'), Jfn=r.get('upp'))
