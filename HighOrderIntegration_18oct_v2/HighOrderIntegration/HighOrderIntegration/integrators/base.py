"""integrators/base.py — Counters (the cost model), hermite_quintic, StartTooCoarse, and the Integrator base class:
constant-step advance (exact / ramp / practical start), adaptive advance, counted primitives (_f, _jvp, _L, _Lv).
A scheme touches the equation ONLY through the counted primitives. Ported from bench1d/core.py."""
import numpy as np, math, time
from .linear.solvers import DenseExact, KrylovRational, newton

class Counters:
    FIELDS = ('nf', 'nJ', 'nL', 'nS', 'nphi', 'nlin', 'nnewton', 'njacref', 'nkry', 'nsteps', 'nfail', 'npicard', 'nswitch', 'npredguard', 'nSJ', 'nrampsteps', 'nMAC', 'npredfb', 'nmloff', 'nfirstest', 'nfirstnewton', 'nV', 'nVfail', 'nSdirect', 'nsubfb', 'nLrefresh', 'ninadm', 'nautosw', 'nexactstart', 'nstarthalve', 'nsmoothstart', 'cost_start', 'nrej', 'nregrid', 'nstartrej', 'nvarstep')
    def __init__(self):
        for k in self.FIELDS: setattr(self, k, 0)
        self.wall = 0.0
    FLOPS_PER_F_POINT_1D = 30.0      # the conduction right-hand side: ~30 flops per point (harshest currency for ML)
    FLOPS_PER_F_POINT_3D = 3000.0    # declared 3-D compressible right-hand side (WENO5 + viscous), per point
    def cost(self, r_heat=5.0, wL=0.5, n=None, flops_per_f_point=None):
        """counted cost in f-equivalents; ML inference (nMAC multiply-accumulates) is converted at 2 flops per MAC
        and divided by the cost of one f evaluation (n points * flops_per_f_point). n = problem size (needed only if nMAC>0)."""
        c = self.nf + self.nJ + wL * self.nL + r_heat * self.nS
        if self.nMAC and n:
            c += 2.0 * self.nMAC / (n * (flops_per_f_point or self.FLOPS_PER_F_POINT_1D))
        return c
    def as_dict(self):
        d = {k: getattr(self, k) for k in self.FIELDS}; d['wall'] = self.wall; return d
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
        self.n = problem.n
    # ---- counted primitives (the only way to touch the problem) ----
    def _f(self, u, t):
        self.c.nf += 1; return self.p.f(u, t)
    def _jvp(self, u, v, t):
        self.c.nJ += 1; return self.p.jvp(u, v, t)
    def _jac(self, u, t):
        self.c.nJ += self.n; return self.p.jac(u, t)       # a dense Jacobian costs n tangents
    # the nonlinear stiff part on its own (ARK3-NI): an evaluation is charged one f (the conduction stencil is the bulk of f
    # on the conduction families), its tangent one J — the same price as the full right-hand side, i.e. conservative for ARK3-NI
    def _fs(self, u, t):
        self.c.nf += 1; return self.p.f_stiff(u, t)
    def _jvps(self, u, v, t):
        self.c.nJ += 1; return self.p.jvp_stiff(u, v, t)
    def _chord(self, un): return un if self.opts.get('chord', False) else None   # default: full Newton (tangent at the iterate); chord=True freezes at u_n with refresh
    def _guess(self, extrap, un):
        """initial guess for an implicit solve: the extrapolation if admissible, else u_n."""
        return extrap if self.p.admissible(extrap) else un.copy()
    def _ft(self, u, t):
        if getattr(self.p, 'autonomous', True): return np.zeros_like(u)
        self.c.nf += getattr(self.p, 'ft_cost', 1.0); return self.p.ft(u, t)      # ft_cost: a prescribed source's time derivative has no spatial operator (Heater1D: 0.1 f)
    def _diffusivity(self, u):
        """coefficient field of the stiff operator (ML features and records only, never counted): Equation.diffusivity(u) when
        defined, else the 18 Oct convention kappa0 u^3"""
        if hasattr(self.p, 'diffusivity'): return self.p.diffusivity(u)
        return getattr(self.p, 'k0', 1.0) * u ** 3
    def _L(self, u):
        return self.p.L(u)                                   # forming L is free (it is a stencil); applying it is counted
    def _Lv(self, L, v):
        self.c.nL += 1; return L @ v
    # ---- driver ----
    def start(self, t0, u0, dt):
        """Default 'exact start': the first nhist levels are taken from the reference solution at t0, t0+dt, ...,
        and the scheme starts at t0 + nhist*dt (standard practice for comparing multistep formulas)."""
        hist = [(t0, u0.copy())]
        for k in range(1, self.nhist + 1):
            hist.append((t0 + k * dt, self.p.ref_at(t0 + k * dt)))
        return hist
    def advance(self, u0, dt, T, t0=0.0, start='exact', guard=1e6):
        """Constant-step integration from t0 to T (last step shortened to land on T). Returns u(T)."""
        Nst = int(round((T - t0) / dt))
        assert abs(Nst * dt - (T - t0)) < 1e-9 * (T - t0), "advance: (T - t0)/dt must be an integer (constant-step multistep formulas)"
        self.dt = dt
        tic = time.perf_counter()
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
        self.c.cost_start = self.c.cost(n=self.n)      # counted cost of the start-up (ramp / history), for the marginal cost per step
        self.c.cost_start1d = self.c.cost(r_heat=1.0, n=self.n)     # the same in C_1 (solve = 1 f); not a row field (FIELDS), read by benchmark/group.py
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
    def advance_adaptive(self, u0, T, tol, t0=0.0, h0=None, hmax=None, hmin=None, safety=0.9, fac_max=3.0, fac_min=0.2, guard=1e6, keep=10, dead=(0.85, 1.4)):
        """Constant-tolerance integration: local error estimate e of each step against tol * (1 + ||u||) (2-norms);
        accept if e <= that, step factor safety * (bound / e)^(1/(p_est + 1)) clipped to [fac_min, fac_max], hmax = T/4.
        Multistep schemes build their history with their ramp at h0 and re-grid it (interpolation) whenever h changes.
        Returns u(T); counters: nsteps (accepted), nrej (rejected), nregrid."""
        hmax = (T - t0) / 4 if hmax is None else hmax
        p1 = getattr(self, 'order_est', self.order) + 1
        h = min(hmax, (T - t0) / 16 * min(1.0, (tol / 1e-3) ** (1.0 / p1)) if h0 is None else h0)   # first step from the tolerance (then the controller)
        hmin = 1e-12 * (T - t0) if hmin is None else hmin
        tic = time.perf_counter(); self.dt = h
        self.opts['adapt_tol'] = tol; self.opts['adapt_T'] = T - t0; nrestart = 0
        if self.nhist > 0: h = self._start_adaptive(t0, u0, h, hmin)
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
                fac = 1.0 if (e is None or e == 0) else min(fac_max, max(fac_min, safety * (bound / e) ** (1.0 / p1)))
                if dead[0] <= fac <= dead[1]: fac = 1.0              # dead band: a multistep re-grid is not free
                if self.nhist > 0 and fac > 1.0 and not self.opts.get('varstep', False):   # growth limited by the stored span (re-gridded history must lie inside it)
                    span = t - self.hist[0][0]; fac = min(fac, span / (self.nhist * h))
                    if fac < dead[1]: fac = 1.0
                if not last: h = min(hmax, h * fac)
            else:
                self.c.nrej += 1
                fac = fac_min if (not ok or e is None or e == 0) else min(0.5, max(fac_min, safety * (bound / e) ** (1.0 / p1)))
                h = h * fac
                if h < hmin: self.c.nfail += 1; self.c.wall += time.perf_counter() - tic; return None
                if fresh and self.nhist > 0 and nrestart < 8:
                    # the FIRST step after a start is rejected: the history itself (built at the too-large h) carries the error,
                    # so the start is rejected too and redone at a reduced h (a start rejection; its cost is counted). The start
                    # error on a transient grows slower than h^(p+1), so the reduction uses exponent 1/3: a too-small restart
                    # costs a few small steps, a too-large one costs another whole start.
                    h = h / fac * (fac_min if (not ok or e is None or e == 0) else min(0.5, max(0.05, (bound / e) ** (1.0 / 3))))
                    nrestart += 1; self.c.nstartrej += 1; self.e_prev = None; self._fc = {}
                    h = self._start_adaptive(t0, u0, h, hmin); t = self.hist[-1][0]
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
