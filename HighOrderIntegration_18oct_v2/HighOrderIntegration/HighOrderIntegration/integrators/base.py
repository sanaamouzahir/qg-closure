"""integrators/base.py — Counters (the cost model), hermite_quintic, StartTooCoarse, and the Integrator base class:
constant-step advance (exact / ramp / practical start), adaptive advance, counted primitives (_f, _jvp, _L, _Lv).
A scheme touches the equation ONLY through the counted primitives. Ported from bench1d/core.py."""
import numpy as np, math, time
from .linear.solvers import DenseExact, KrylovRational, newton
from ..equations.banded_operator import BandedOperator, as_dense
from ..equations import operators as op
from ..benchmark import ledger as _ledger
from ..benchmark.ledger import Ledger, net_key, feat_key

class Counters:
    FIELDS = ('nf', 'nJ', 'nL', 'nS', 'nphi', 'nlin', 'nnewton', 'njacref', 'nkry', 'nsteps', 'nfail', 'npicard', 'nswitch', 'npredguard', 'nSJ', 'nrampsteps', 'nMAC', 'npredfb', 'nmloff', 'nfirstest', 'nfirstnewton', 'nV', 'nVfail', 'nSdirect', 'nsubfb', 'nLrefresh', 'ninadm', 'nautosw', 'nexactstart', 'nstarthalve', 'nsmoothstart', 'cost_start', 'nrej', 'nregrid', 'nstartrej', 'nvarstep', 'nkryphi', 'nft', 'w_ft', 'nfft', 'nrfft', 'nNN', 'nfeat', 'nJrem', 'n_refresh_net_rerun')
    # R13 (Sanaa, 19 Oct night): count the REQUEST exactly, price it by MEASUREMENT. nphi = phi-action requests (exact);
    # nkryphi = Krylov vectors the phi-actions built (RECORD ONLY, never priced); nNN = network forward passes (exact),
    # nMAC = their multiply-accumulates (exact). Measured per run: t_f, t_phi, t_NN (perf_counter around every f, phi-action
    # and network forward) -> w_phi = mean t_phi / mean t_f, w_NN = mean t_NN / mean t_f (row fields, as_dict).
    # follow-up (R13, 20 Oct): the ML features' FFTs are their own exact counters (nfft complex, nrfft real, length n) with a
    # measured time t_fft -> w_fft = mean t_fft per transform / mean t_f; the rest of the run-time feature construction
    # (est_features / pred_channels*, FFTs excluded) is counted in nfeat and timed in t_feat -> w_feat. nMAC = network layers only.
    # nJrem (ML-3, 20 Oct): exact remainder-tangent evaluations (J - L) f of the ndot='analytic' arms (integrators/sanaa/
    # remainder.py), timed t_Jrem -> w_Jrem = mean t_Jrem / mean t_f. 0 in every other run (no change to their counts).
    TIMERS = ('t_f', 't_phi', 't_NN', 't_fft', 't_feat', 't_Jrem')
    def __init__(self):
        for k in self.FIELDS: setattr(self, k, 0)
        for k in self.TIMERS: setattr(self, k, 0.0)
        self.wall = 0.0
        self.w_ft = 1.0     # PRICE (not a count) of one f_t evaluation in f-units; set from Equation.ft_cost by Integrator.__init__
        # shadow tallies of the FROZEN 18 Oct work measure (decision_work; not FIELDS, never recorded or priced)
        self._nf18 = 0.0; self._jac_extra = 0; self._mac_extra = 0
        # cost lane (Ledger API v1, 21 Oct): exact per-(component, key) primitive counts; NOT in FIELDS (rows unchanged)
        self.led = Ledger(); self.led_start = None
    FLOPS_PER_F_POINT_1D = 30.0      # the conduction right-hand side: ~30 flops per point (decision_work only; prices live in cost.PRICES)
    def measured_weights(self):
        """w_phi = mean t_phi / mean t_f and w_NN = mean t_NN / mean t_f of THIS run (R13); 0.0 when the run made no phi-action /
        no network forward (the term is then 0 x anything), nan when it made one but timed no f (cannot be measured)"""
        mf = self.t_f / self.nf if self.nf else float('nan')
        w_phi = (self.t_phi / self.nphi) / mf if self.nphi else 0.0
        w_NN = (self.t_NN / self.nNN) / mf if self.nNN else 0.0
        nt = self.nfft + self.nrfft
        w_fft = (self.t_fft / nt) / mf if nt else 0.0
        w_feat = (self.t_feat / self.nfeat) / mf if self.nfeat else 0.0
        w_Jrem = (self.t_Jrem / self.nJrem) / mf if self.nJrem else 0.0
        return dict(w_phi=w_phi, w_NN=w_NN, w_fft=w_fft, w_feat=w_feat, w_Jrem=w_Jrem)
    def row(self, n):
        """the counters + measured weights as a row dict (what cost.reprice reads)"""
        d = self.as_dict(); d['n'] = n; return d
    def cost(self, price, n=None):
        """the cost of this run under a price dict (benchmark/cost.py::PRICES; strict: every key required). The ONE formula is
        cost.reprice; there are no default weights here (review: no second source of truth)."""
        from ..benchmark.cost import reprice
        return reprice(self.row(n), price)
    priced = cost
    # the 18 Oct C_5 work measure, FROZEN for scheme decisions (w_f, w_J, w_L, r_heat, flops per f-point); not a price
    DECISION_WEIGHTS_18OCT = (1.0, 1.0, 0.5, 5.0, 30.0)
    def decision_work(self, n=None):
        """the work measure a scheme DECISION may read (pred='auto' switch in rhem2.step), FROZEN at the 18 Oct C_5 formula
        and arithmetic: nf (with f_t accumulated at ft_cost, as the 18 Oct nf was) + nJ (a dense Jacobian = n tangents) +
        0.5 nL + 5 nS + 2 nMAC / (30 n) (estimator MACs incl. the 18 Oct '+12 n' FFT estimate). Rule (v5 merge, 19 Oct):
        decisions never depend on accounting, so no change of counting convention or price (PRICES, reprice, R13, the v5
        counters) can change what a scheme does. Never a reported cost."""
        _, _, wL, rh, fpp = self.DECISION_WEIGHTS_18OCT
        nMAC = self.nMAC + self._mac_extra
        c = self._nf18 + (self.nJ + self._jac_extra) + wL * self.nL + rh * self.nS
        if nMAC and n: c += 2.0 * nMAC / (n * fpp)
        return c
    START_COUNTERS = ('nf', 'nft', 'nJ', 'nL', 'nS', 'nphi', 'nNN', 'nMAC', 'nfft', 'nrfft', 'nfeat')      # the priced counters, snapshotted at the end of the start (start_counts)
    def as_dict(self):
        d = {k: getattr(self, k) for k in self.FIELDS}; d['wall'] = self.wall
        for k in self.TIMERS: d[k] = getattr(self, k)
        d.update(self.measured_weights()); return d
    def __repr__(self):
        return ' '.join(f"{k}={getattr(self, k)}" for k in self.FIELDS)

# ----------------------------------------------------------------------------------------------------------
def hermite_quintic(ts, us, fs, tau):
    """value at tau of the degree-5 polynomial matching (u, f) at the three times ts (any spacing)."""
    tm = ts[1]; sc = max(abs(ts[2] - ts[0]), 1e-300); s = [(t_ - tm) / sc for t_ in ts]; st = (tau - tm) / sc
    A = np.zeros((6, 6)); rhs = []
    for i, si in enumerate(s):
        A[2 * i] = [si ** k for k in range(6)]; A[2 * i + 1] = [k * si ** (k - 1) if k >= 1 else 0.0 for k in range(6)]
        rhs += [us[i], sc * fs[i]]
    w = np.linalg.solve(A.T, np.array([st ** k for k in range(6)]))     # weights of the value at tau on the 6 data
    return sum(wi * r for wi, r in zip(w, rhs))

def hermite_cubic_weights(t0, t1, tau):
    """weights (a0, b0, a1, b1) of the value at tau of the cubic Hermite polynomial p with p(t_i) = u_i, p'(t_i) = f_i (i = 0, 1;
    any spacing t0 != t1): p(tau) = a0 u0 + b0 f0 + a1 u1 + b1 f1 (the classical basis h00, h10, h01, h11 in s = (tau - t0)/H,
    H = t1 - t0; the f weights carry the factor H). Exact for every polynomial of degree <= 3 (tests/test_rhem3_global_rules.py)."""
    H = float(t1) - float(t0)
    if H == 0.0: raise ValueError('hermite_cubic: t0 == t1')
    s = (float(tau) - float(t0)) / H
    return (2 * s ** 3 - 3 * s ** 2 + 1, H * (s ** 3 - 2 * s ** 2 + s), -2 * s ** 3 + 3 * s ** 2, H * (s ** 3 - s ** 2))

def hermite_cubic(ts, us, fs, tau):
    """value at tau of the cubic Hermite polynomial through (t_i, u_i, f_i = u'(t_i)), i = 0, 1 (ts = (t0, t1)): the action-free
    extrapolant u_H of the rHEM3 rejected-step retry (rule 5, 23 Oct) with (t0, t1) = (t_{n-1}, t_n), tau = t_{n+1}. On a uniform
    step it equals 5 u_{n-1} - 4 u_n + h (2 f_{n-1} + 4 f_n) (ml.features.hermite_u)."""
    a0, b0, a1, b1 = hermite_cubic_weights(ts[0], ts[1], tau)
    return a0 * us[0] + b0 * fs[0] + a1 * us[1] + b1 * fs[1]

# Step-size controller of advance_adaptive (ML-2 lane VS, 19 Oct). The defaults ARE the frozen controller (bit-identical when
# opts['ctrl'] is absent or {}); a scheme option ctrl={...} overrides any subset (SANAA5-VS-tuned). gain = kI, the multiplier of
# the elementary exponent 1/(p_est+1); kP = the PI term (e_last_accepted / e)^(kP/(p_est+1)), 0 = off; fac_min/fac_max clip the
# accepted-step ratio; rej_max caps the rejected-step ratio; dead = the dead band [lo, hi] of ratios replaced by 1.
ADAPT_CTRL_DEFAULTS = dict(safety=0.9, gain=1.0, kP=0.0, fac_min=0.2, fac_max=3.0, rej_max=0.5, dead=(0.85, 1.4))

def adapt_ctrl(opts, safety, fac_max, fac_min, dead):
    """the controller parameters of one adaptive run: the call's arguments, overridden by opts['ctrl'] (validated)"""
    c = dict(ADAPT_CTRL_DEFAULTS, safety=safety, fac_max=fac_max, fac_min=fac_min, dead=dead)
    ctrl = opts.get('ctrl') or {}
    bad = sorted(set(ctrl) - set(ADAPT_CTRL_DEFAULTS))
    if bad: raise ValueError(f'ctrl: unknown controller keys {bad} (known: {sorted(ADAPT_CTRL_DEFAULTS)})')
    try:
        for k, v in ctrl.items(): c[k] = tuple(float(x) for x in v) if k == 'dead' else float(v)
    except (TypeError, ValueError) as ex: raise ValueError(f'ctrl: non-numeric controller value in {ctrl} ({ex})')
    if not (0.0 < c['fac_min'] <= c['rej_max'] < 1.0 < c['fac_max']) or not (0.0 < c['safety'] <= 1.0) or c['gain'] <= 0.0             or len(c['dead']) != 2 or not (c['dead'][0] <= 1.0 <= c['dead'][1]):
        raise ValueError(f'ctrl: inadmissible controller {c}')
    return c

class StartTooCoarse(Exception):
    """raised by the ramp start of an adaptive run when its first substeps fail the error-per-unit-step budget; carries the ratio"""
    def __init__(self, ratio): super().__init__(f'start too coarse: {ratio:.1f}x'); self.ratio = ratio


class Integrator:
    """Base class. Subclasses implement step(t, dt) using self.hist (list of (t, u) for multistep) and the counted
    primitives. family in {'explicit','implicit','imex','exponential','rosenbrock','ours'}; order = classical order;
    nhist = number of previous levels needed (0 for one-step)."""
    name = 'base'; family = 'base'; order = 0; nhist = 0
    def __init__(self, problem, backend=DenseExact, **opts):
        self.p = problem; self.c = Counters(); self.lin = backend(self.c); self.opts = opts
        self.c.w_ft = float(getattr(problem, 'ft_cost', 1.0))   # declared price of one f_t (a complex-step f: 1; a prescribed source: 0.1)
        self.n = problem.n
    # ---- counted primitives (the only way to touch the problem) ----
    def _f(self, u, t):
        self.c.nf += 1; self.c._nf18 += 1
        with self.c.led.atomic('f'):
            t0 = time.perf_counter(); out = self.p.f(u, t); self.c.t_f += time.perf_counter() - t0
        return out
    def _nn(self, net, x):
        """one forward pass of a learned component inside the scheme: counted (nNN += 1) and timed (t_NN; R13: n_MAC exact,
        w_NN = mean t_NN / mean t_f measured per run). Diagnostic re-evaluations outside the scheme are not counted."""
        with self.c.led.atomic(net_key(net)):
            t0 = time.perf_counter(); out = net.forward(x); self.c.t_NN += time.perf_counter() - t0
        self.c.nNN += 1; return out
    def _feat(self, fn, *a, **k):
        """run-time feature construction of a learned component: counted (nfeat += 1) and timed (t_feat, the FFTs inside are
        timed separately in t_fft and subtracted)"""
        led = self.c.led
        with led.component('feat'):          # composite: inner f / L / jv / fft charged as themselves, plus the residual key
            t0 = time.perf_counter(); f0 = self.c.t_fft; out = fn(*a, **k)
            self.c.t_feat += (time.perf_counter() - t0) - (self.c.t_fft - f0)
            led.charge(feat_key(fn))
        self.c.nfeat += 1; return out
    def _jvp(self, u, v, t):
        self.c.nJ += 1
        with self.c.led.atomic('jv'): return self.p.jvp(u, v, t)
    def _jac(self, u, t):
        """the Jacobian; n_J is charged the tangents ACTUALLY evaluated (merge rule, 19 Oct: measured, not declared): p =
        comb_period(n, bw) for a comb-probed stencil Jacobian, n for the dense one (Equation.jac: one jvp per column). An
        equation with an analytic jac (equations/scalar.py, n = 1) evaluates no tangent but one analytic Jacobian: it is
        charged 1 (what it evaluates; Sanaa ruling 19 Oct)."""
        led = self.c.led
        with led.component('jacbuild'): return self._jac_body(u, t, led)
    def _jac_body(self, u, t, led):
        bw = getattr(self.p, 'jac_bw', None); calls = [0]
        if bw is not None:
            def jv(v):
                calls[0] += 1
                with led.atomic('jv'): return self.p.jvp(u, v, t)
            J = op.banded_jacobian(jv, self.n, bw)
            led.charge(f'jac_assemble[bw={int(bw)}]')       # the assembly residual of banded_jacobian (comb scatter), once per build
            self.c.nJ += calls[0]; self.c._jac_extra += self.n - calls[0]; return self._form(J)
        p = self.p; own = 'jvp' in vars(p); orig = p.jvp
        def counted(*a, **k):
            calls[0] += 1
            with led.atomic('jv'): return orig(*a, **k)
        p.jvp = counted
        try: J = p.jac(u, t)
        finally:
            if own: p.jvp = orig
            else: del p.jvp
        led.charge(f'jac_assemble[dense,n={int(self.n)}]' if calls[0] else 'jac_analytic')   # Equation.jac column stack / analytic jac (n = 1)
        k = calls[0] if calls[0] else 1; self.c.nJ += k; self.c._jac_extra += self.n - k; return self._form(J)
    # the nonlinear stiff part on its own (ARK3-NI): an evaluation is charged one f (the conduction stencil is the bulk of f
    # on the conduction families), its tangent one J — the same price as the full right-hand side, i.e. conservative for ARK3-NI
    def _fs(self, u, t):
        self.c.nf += 1; self.c._nf18 += 1
        with self.c.led.atomic('f_stiff'): return self.p.f_stiff(u, t)
    def _jvps(self, u, v, t):
        self.c.nJ += 1
        with self.c.led.atomic('jv_stiff'): return self.p.jvp_stiff(u, v, t)
    def _chord(self, un): return un if self.opts.get('chord', False) else None   # default: full Newton (tangent at the iterate); chord=True freezes at u_n with refresh
    def _guess(self, extrap, un):
        """initial guess for an implicit solve: the extrapolation if admissible, else u_n."""
        return extrap if self.p.admissible(extrap) else un.copy()
    def _ft(self, u, t):
        if getattr(self.p, 'autonomous', True): return np.zeros_like(u)
        self.c.nft += 1; self.c._nf18 += self.c.w_ft
        with self.c.led.atomic('f_t'): return self.p.ft(u, t)     # an integer count; priced at w_ft = Equation.ft_cost f (v5 merge: nf was charged 0.1 here, a fractional 'count')
    def _diffusivity(self, u):
        """coefficient field of the stiff operator (ML features and records only, never counted): Equation.diffusivity(u) when
        defined, else the 18 Oct convention kappa0 u^3"""
        with self.c.led.atomic('kappa'):     # cost lane: charged (atomic) — run-time feature builds call it
            if hasattr(self.p, 'diffusivity'): return self.p.diffusivity(u)
            return getattr(self.p, 'k0', 1.0) * u ** 3
    def _L(self, u):
        led = self.c.led
        with led.suppress(): A = self.p.L(u)                 # atomic 'L_form[...]': the key (bandwidth) is known only after the call
        led.charge(f'L_form[bw={int(A.bw)}]' if isinstance(A, BandedOperator) else f'L_form[dense,n={int(self.n)}]')
        return self._form(A)                                 # _form is a layout choice, free
    def _form(self, A):
        """the storage a back-end works in (record-identity fix, v5 merge 19 Oct): the operator form (BandedOperator) only on
        a back-end that declares operator_form (Banded); every other back-end (DenseExact, KrylovRational, multigrid) gets
        the dense matrix, exactly as before v5, so its matvecs L @ v, J @ v run the same dense arithmetic as the 18 Oct tree
        and the generator's records (Krylov at M < 2048) are bit-identical to the pre-v5 data. A layout choice, never a count."""
        return A if getattr(self.lin, 'operator_form', False) else as_dense(A)
    def _eye(self):
        """the identity as an operator (v5): I - g h L stays an operator for an operator L, and becomes dense arithmetic
        against a dense Jacobian (the dense Newton paths) — never an n x n allocation per step"""
        return BandedOperator.eye(self.n) if getattr(self.lin, 'operator_form', False) else np.eye(self.n)   # dense back-ends: as before v5
    def _Lv(self, L, v):
        self.c.nL += 1
        with self.c.led.atomic('L_apply'): return L @ v
    # ---- driver ----
    def start(self, t0, u0, dt):
        """Default 'exact start': the first nhist levels are taken from the reference solution at t0, t0+dt, ...,
        and the scheme starts at t0 + nhist*dt (standard practice for comparing multistep formulas)."""
        hist = [(t0, u0.copy())]
        for k in range(1, self.nhist + 1):
            hist.append((t0 + k * dt, self.p.ref_at(t0 + k * dt)))
        return hist
    def advance(self, *a, **k):
        """Constant-step integration from t0 to T (last step shortened to land on T). Returns u(T). Runs under the
        counters' ledger (cost lane: low-level code charges ledger.active()); the integration is _advance."""
        with _ledger.activate(self.c.led): return self._advance(*a, **k)
    def _advance(self, u0, dt, T, t0=0.0, start='exact', guard=1e6):
        Nst = int(round((T - t0) / dt))
        assert abs(Nst * dt - (T - t0)) < 1e-9 * (T - t0), "advance: (T - t0)/dt must be an integer (constant-step multistep formulas)"
        self.dt = dt
        tic = time.perf_counter()
        with self.c.led.component('start'):
            if start == 'ramp' and self.nhist == 0:
                # ramp protocol for one-step schemes: the first step [t0, t0 + dt] is taken as the substeps dt/16, dt/16, dt/8, dt/4, dt/2
                # (the same ramp the multistep schemes use to build their history), then constant steps
                self.hist = [(t0, u0.copy())]; t = t0; hs = [dt / 16, dt / 16, dt / 8, dt / 4, dt / 2]
                for hh in hs:
                    u_new = self.step(t, hh); t += hh; self.hist = [(t, u_new)]
                self.c.nrampsteps += len(hs)
            elif start == 'exact': self.hist = self.start(t0, u0, dt)
            else: self.hist = self.practical_start(t0, u0, dt)
        t = self.hist[-1][0]; nsteps = Nst - int(round((t - t0) / dt))
        # the start-up's own counters (ramp / history), measured here; every currency of the start is reprice() of them
        # (protocols.run_one writes them as nf_start ... nMAC_start and cost_start* = reprice; merge rule, 19 Oct)
        self.c.start_counts = {k: getattr(self.c, k) for k in Counters.START_COUNTERS}
        self.c.led_start = self.c.led.snapshot()          # cost lane: the ledger at the end of the start
        from ..benchmark.cost import PRICES
        self.c.cost_start = self.c.cost(PRICES['cost'], n=self.n)      # C_5 of the start (a FIELDS entry: also in meta.json)
        for k in range(nsteps):
            h = min(dt, T - t)
            u_new = self.step(t, h)
            if not np.all(np.isfinite(u_new)) or np.linalg.norm(u_new) > guard * (1 + np.linalg.norm(self.hist[-1][1])):
                self.c.nfail += 1; self.c.wall += time.perf_counter() - tic
                return None
            t = t + h; self.hist.append((t, u_new)); self.hist = self.hist[-(self.nhist + 1):]
            self.c.nsteps += 1
        self.c.wall += time.perf_counter() - tic
        return self.hist[-1][1]
    # ---------------- adaptive step size (18 Oct) ----------------
    def step_est(self, t, h):
        """one step with a local error estimate: (u_new, e_est) in the 2-norm of the state; schemes with an embedded
        estimate override this (RHEM: the embedded estimate of the step; ARK3: an embedded second-order combination)."""
        raise NotImplementedError(f"{self.name}: no error estimate for adaptive stepping")
    def regrid(self, h_new):
        """multistep schemes: re-grid the history to the new spacing (interpolation); one-step schemes: nothing."""
        pass
    def advance_adaptive(self, *a, **k):
        """advance_adaptive under the counters' ledger (cost lane); the integration is _advance_adaptive (docstring there)"""
        with _ledger.activate(self.c.led): return self._advance_adaptive(*a, **k)
    def _advance_adaptive(self, u0, T, tol, t0=0.0, h0=None, hmax=None, hmin=None, safety=0.9, fac_max=3.0, fac_min=0.2, guard=1e6, keep=10, dead=(0.85, 1.4)):
        """Constant-tolerance integration: local error estimate e of each step against tol * (1 + ||u||) (2-norms);
        accept if e <= that, step factor safety * (bound / e)^(1/(p_est + 1)) clipped to [fac_min, fac_max], hmax = T/4.
        Multistep schemes build their history with their ramp at h0 and re-grid it (interpolation) whenever h changes.
        Returns u(T); counters: nsteps (accepted), nrej (rejected), nregrid."""
        hmax = (T - t0) / 4 if hmax is None else hmax
        p1 = getattr(self, 'order_est', self.order) + 1
        C = adapt_ctrl(self.opts, safety, fac_max, fac_min, dead); safety, fac_max, fac_min, dead = C['safety'], C['fac_max'], C['fac_min'], C['dead']
        xI = C['gain'] / p1; xP = C['kP'] / p1; rej_max = C['rej_max']; e_acc = None      # defaults: xI = 1/p1, xP = 0, rej_max = 0.5 (frozen)
        h = min(hmax, (T - t0) / 16 * min(1.0, (tol / 1e-3) ** (1.0 / p1)) if h0 is None else h0)   # first step from the tolerance (then the controller)
        hmin = 1e-12 * (T - t0) if hmin is None else hmin
        tic = time.perf_counter(); self.dt = h
        self.opts['adapt_tol'] = tol; self.opts['adapt_T'] = T - t0; nrestart = 0
        if self.nhist > 0:
            with self.c.led.component('start'): h = self._start_adaptive(t0, u0, h, hmin)
        else: self.hist = [(t0, u0.copy())]
        t = self.hist[-1][0]; fresh = True
        while t < T - 1e-12 * (T - t0):
            h = min(h, T - t); last = (T - t - h) < 1e-12 * (T - t0)
            if self.nhist > 0 and abs(h - self.dt) > 1e-12 * self.dt: self.regrid(h); self.dt = h
            u_new, e = self.step_est(t, h)
            ok = u_new is not None and np.all(np.isfinite(u_new)) and np.linalg.norm(u_new) <= guard * (1 + np.linalg.norm(self.hist[-1][1]))
            bound = tol * (1.0 + np.linalg.norm(self.hist[-1][1]))
            if ok and (e is None or e <= bound):
                t = t + h; self.hist.append((t, u_new)); self.hist = self.hist[-max(self.nhist + 1, keep):]; self.c.nsteps += 1
                fac = 1.0 if (e is None or e == 0) else min(fac_max, max(fac_min, safety * (bound / e) ** xI * ((e_acc / e) ** xP if (xP and e_acc) else 1.0)))
                if e: e_acc = e
                if dead[0] <= fac <= dead[1]: fac = 1.0              # dead band: a multistep re-grid is not free
                if self.nhist > 0 and fac > 1.0 and not self.opts.get('varstep', False):   # growth limited by the stored span (re-gridded history must lie inside it)
                    span = t - self.hist[0][0]; fac = min(fac, span / (self.nhist * h))
                    if fac < dead[1]: fac = 1.0
                if not last: h = min(hmax, h * fac)
            else:
                self.c.nrej += 1
                fac = fac_min if (not ok or e is None or e == 0) else min(rej_max, max(fac_min, safety * (bound / e) ** xI))
                h = h * fac
                if h < hmin: self.c.nfail += 1; self.c.wall += time.perf_counter() - tic; return None
                if fresh and self.nhist > 0 and nrestart < 8:
                    # the FIRST step after a start is rejected: the history itself (built at the too-large h) carries the error,
                    # so the start is rejected too and redone at a reduced h (a start rejection; its cost is counted). The start
                    # error on a transient grows slower than h^(p+1), so the reduction uses exponent 1/3: a too-small restart
                    # costs a few small steps, a too-large one costs another whole start.
                    h = h / fac * (fac_min if (not ok or e is None or e == 0) else min(0.5, max(0.05, (bound / e) ** (1.0 / 3))))
                    nrestart += 1; self.c.nstartrej += 1; self.e_prev = None; self._fc = {}; e_acc = None
                    with self.c.led.component('start'): h = self._start_adaptive(t0, u0, h, hmin)
                    t = self.hist[-1][0]
                continue
            fresh = False
        self.c.wall += time.perf_counter() - tic
        return self.hist[-1][1]
    def _start_adaptive(self, t0, u0, h, hmin):
        """the ramp start of an adaptive run: redone at a smaller step while its Richardson check (StartTooCoarse) fails"""
        for k in range(12):
            try:
                self.e_prev = None; self._fc = {}; self.hist = self.practical_start(t0, u0, h); self.dt = h; return h
            except StartTooCoarse as ex:
                self.c.nstartrej += 1; h = h * min(0.5, max(0.02, ex.ratio ** (-self.opts.get('start_rej_exp', 0.5))))
                if h < hmin: raise
        raise RuntimeError('adaptive start: no admissible first step')
    def practical_start(self, t0, u0, dt):
        """Multistep competitors (BDF, SBDF, exponential Adams, Enright): under the ramp protocol they keep the EXACT history
        (reference values) — a start they get for free and SANAA does not; the comparison is conservative for SANAA."""
        self.c.nexactstart = getattr(self.c, 'nexactstart', 0) + 1
        return self.start(t0, u0, dt)
    def step(self, t, dt):
        raise NotImplementedError
