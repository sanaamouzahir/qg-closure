"""s8_lref.py -- HERM Part I spec 'a third linear part that contains the acoustics (L_ref)' (Sanaa 28 Dec 2026, 22:45),
sections 2.1 - 2.3.  ADDITIVE: a new module beside s8_linear.py; no existing file is edited.  Behind the switch LREF, OFF
by default (spec rule 0.3): with the switch off nothing is installed and every Stage 3 / 4 path is the locked one.

2.1 THE REFERENCE STATE u_ref (uniform, constant in time, velocity 0, density = volume mean of rho at t = 0):
  variant 'a' (mean state):   p_ref = volume mean of p at t = 0;
  variant 'b' (fastest wave): p_ref such that c_ref = sqrt(gamma p_ref / rho_ref) = max over the grid of |u| + c at t = 0.
  T_ref = p_ref / (rho_ref R) (ideal gas of the case).  In variant b the transport coefficients are those of variant a:
  mu is the case's constant mu (the same in both); the conductivity of L_ref_b is K(T_a), not K(T_b) (below).
L_ref = the Jacobian of the case's FULL semi-discrete f at u_ref = the code's own forward-mode tangent prob.jvp(u_ref, .)
  (cx.ops._jC = jax.jvp of cx.ops.RC.f, the residual the scheme advances; never re-implemented).
  Variant b: L_ref_b v = jvp(f)(u_b) v + (kappa - 1) jvp(f_G)(u_b) v,  kappa = K(T_a, rho_ref) / K(T_b, rho_ref), f_G = the
  heat-only residual (cx.ops._jG, the code's tangent of the term set 'G').  Exact: at a uniform state the heat tangent is
  -div(K(T_ref) grad dT) (the K'(T) dT grad T_ref term vanishes, grad T_ref = 0), i.e. LINEAR in the value K(T_ref); so the
  rescaled tangent is the heat tangent with K(T_a) and the dT map of state b.  Variant a: kappa = 1, the plain jvp.
FLUX AT REST.  The convective flux of the Section 8 contexts is the code's SMOOTH Rusanov flux (lk_ctx.install_soft_flux,
  constant dissipation d = 0.1 x mean sound speed at u(0), linear upwind-5 reconstruction): differentiable everywhere,
  rest included.  It is the production flux of Stage 3 / 4 and is used as it is; d is a numerical constant of the context,
  the same in both variants.  (PAState builds every residual with stable_tangent=False: the plain jvp.)
2.2 BUILD / APPLY / SOLVE.
  Stencil: L_ref applied to the unit impulse of each state field a at cell 0 (n_f jvp calls, n_f = 5 = the state's fields;
  d = 3: rho, m_x, m_y, m_z, E = the d + 2 fields; d = 2: the slab state also carries m_z (w = 0, z-uniform), so the
  symbol is the full 5 x 5 one on the slab grid (64 x 64 x 5 cells), the exact operator on the state space; at k_z = 0 the
  m_z row decouples and the in-plane 4 x 4 block is the d + 2 = 4 symbol).  Symbol S(k)[b, a] = DFT of the response of
  field b; the periodic uniform grid and the uniform u_ref make L_ref block-circulant (checked, test_s8_lref (i)).
  Apply: IFFT(S(k) FFT(v)) (real data -> real part).  Shifted solves in the scheme's form (I - g dt L) w = v (rhem2/rhem3:
  Lmake(u).solve(g, v, dt); I - g dt S = -g (dt S - gamma I) with gamma = 1/g, the spec's form): per wavenumber the
  n_f x n_f dense system (I - g dt S(k)) w(k) = v(k),
  solved by the inverse (I - g dt S(k))^-1 formed ONCE per (g, dt) (jnp.linalg.inv, batched) and reused; no GMRES, no
  multigrid.  The set-up cache is L.dS keyed (complex(g), float(dt)) -- the key ledger3d.setup_is_fresh reads, so a new
  (shift, dt) is charged one set-up by the locked ledger; its walls are kept apart in L.setup_log (spec 2.2: reported
  separately).  precompute(dt) forms every shift of the scheme at dt at once (HERM(3,1) / Pade(2,3) pieces: rhem3.G1, G2;
  the two-step start members: rhem2.G1, G2).
  L_ref is formed ONCE per run (the first Lmake; the scheme's Lmake(u) at every iterate returns the same object, u is
  ignored), never re-formed.
ARM R2 (variant 'r2', spec 2.4): u_ref of variant a; L = jvp(f_G)(u_ref) + jvp(f_V)(u_ref) (the code's heat-only and
  viscous-only residuals, s8_linear.LinOps): the conduction and viscous terms only, constant in time, applied / solved by
  the same FFT path (no acoustics in L).
2.3 SPLIT.  The schemes form N = f(u) - L u and N_dot = J(u) f(u) - L f(u) through L.apply (rhem2.resid, rhem3 passes);
  with L = L_ref these are N = f - L_ref u and N_dot = (f' - L_ref) f by the existing product -- no scheme code changes
  (the locked g10p forms f'(u) f(u) by its own finite-difference J.f, switch jf = 'fd'; kept as locked, rule 0.5).  The
  iteration stays the locked plain fixed-point iteration (no Newton / Krylov / Anderson / relaxation / preconditioner in
  the passes): guarded in install() / check_scheme() (pass_accel must be 'off', the lock's own value).
SWITCH.  LREF in (None, 'a', 'b'); env S8_LREF ('' | 'off' | 'a' | 'b') read by from_env().  install(variant) replaces
  s8_linear.make_prob in THIS process so that every Stage 3 / 4 builder (herm_scheme_st3, spectra, price, comparators)
  gets ProbLref; install(None) installs nothing.
Pure python at import (jax inside functions)."""
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = ("a", "b", "r2")                      # r2 = arm R2 (spec 2.4): conduction + viscous Jacobian at u_ref (variant a)
LREF = None                                      # the switch: None = OFF (default) | 'a' | 'b' | 'r2'
STATE = {"installed": None}


def from_env():
    v = os.environ.get("S8_LREF", "").strip().lower()
    if v in ("", "off", "0", "none"):
        return None
    if v not in VARIANTS:
        raise SystemExit("s8_lref: S8_LREF must be '', 'off', 'a', 'b' or 'r2' (got %r)" % v)
    return v


# ------------------------------------------------------------------------------------------------ reference state
def primitives(np, u, g):
    u = np.asarray(u, dtype=np.float64)
    rho = u[0]
    vel = u[1:4] / rho
    ke = 0.5 * rho * np.sum(vel * vel, axis=0)
    p = (g - 1.0) * (u[4] - ke)
    return rho, vel, p


def mach_stats(np, u, g):
    """local Mach |u| / c of the state u: max, mean (cell mean = volume mean on the uniform grid), and max(|u| + c)"""
    rho, vel, p = primitives(np, u, g)
    c = np.sqrt(g * p / rho)
    sp = np.sqrt(np.sum(vel * vel, axis=0))
    M = sp / c
    return dict(mach_max=float(M.max()), mach_mean=float(M.mean()), umax=float(sp.max()), c_min=float(c.min()),
                c_max=float(c.max()), c_mean=float(c.mean()), smax=float((sp + c).max()))


def ref_state(np, u0, g, R, variant):
    """u_ref (conserved, the state's shape) and its record for variant 'a' | 'b' (spec 2.1)"""
    assert variant in VARIANTS, variant
    rho, vel, p = primitives(np, u0, g)
    rho_r = float(rho.mean())
    p_a = float(p.mean())
    st = mach_stats(np, u0, g)
    if variant in ("a", "r2"):
        p_r = p_a
    else:
        p_r = rho_r * st["smax"] ** 2 / g                 # c_ref = max(|u| + c)
    ur = np.zeros_like(np.asarray(u0, dtype=np.float64))
    ur[0] = rho_r
    ur[4] = p_r / (g - 1.0)
    rec = dict(variant=variant, rho_ref=rho_r, p_ref=p_r, p_mean=p_a, T_ref=p_r / (rho_r * R), T_a=p_a / (rho_r * R),
               c_ref=math.sqrt(g * p_r / rho_r), c_a=math.sqrt(g * p_a / rho_r), gamma=g, R=R, t0_stats=st)
    return ur, rec


def k_law(cx):
    """the case's conductivity law K(T, rho_f) (pa_ctx._kfun of the Section 8 law; the function the code's heat flux uses)"""
    import pa_ctx as X
    import pa_ctx_s8 as X8
    return X._kfun(X8.LAW_CIDS["R"], float(cx.lambda0))


# ------------------------------------------------------------------------------------------------ the operator
class LRef:
    """L_ref of one run: symbol S (k..., n_f, n_f), apply by FFT, shifted solves by per-wavenumber dense inverses.
    Interface of rhs/jaxfluids_heat.L3D: apply, solve, solve_x0, solve_tx, _setup, dS."""

    def __init__(self, prob, u_ref, kappa=1.0, rec=None, mode="full"):
        jax, jnp = prob.jax, prob.jnp
        self.mode = mode                                 # 'full' (R3: jvp of f) | 'GV' (R2: jvp of f_G + f_V only)
        self.p, self.jax, self.jnp = prob, jax, jnp
        self.uP = jnp.asarray(u_ref)
        self.kappa = float(kappa)
        self.rec = dict(rec or {})
        self.shape = tuple(self.uP.shape)
        self.nf = self.shape[0]
        self.ax = tuple(range(1, len(self.shape)))
        self.dS = {}                                     # (complex(g), float(dt)) -> inverse symbol (ledger key)
        self.setup_log = []
        self.n_apply = 0
        self.n_solve = 0
        t1 = time.perf_counter()
        self.S = self._symbol()
        jax.block_until_ready(self.S)
        self.form = dict(wall_s=time.perf_counter() - t1, n_jvp=self.nf * (2 if (self.kappa != 1.0 or mode == "GV") else 1),
                         symbol_bytes=int(self.S.size) * 16, kappa=self.kappa)
        ax = self.ax
        nf = self.nf

        def _mul(M, v):
            V = jnp.moveaxis(jnp.fft.fftn(v, axes=ax), 0, -1)[..., None]
            Y = jnp.moveaxis((M @ V)[..., 0], -1, 0)
            return jnp.fft.ifftn(Y, axes=ax)
        self._mul = jax.jit(_mul)
        self._inv = jax.jit(lambda S, a: jnp.linalg.inv(jnp.eye(nf, dtype=S.dtype) - a * S))

    # the code's own tangent at u_ref (variant b: heat part rescaled to K(T_a))
    def jvp_ref(self, v):
        jnp = self.jnp
        if jnp.iscomplexobj(v):
            return self.jvp_ref(jnp.real(v)) + 1j * self.jvp_ref(jnp.imag(v))
        if self.mode == "GV":
            if getattr(self, "_lin", None) is None:
                import s8_linear as SL
                self._lin = SL.LinOps(self.p)
            return self.p._jG(self.uP, v) + self._lin.V(self.uP, v)
        y = self.p._jC(self.uP, v)
        if self.kappa != 1.0:
            y = y + (self.kappa - 1.0) * self.p._jG(self.uP, v)
        return y

    def _symbol(self):
        jnp = self.jnp
        sp = self.shape[1:]
        cols = []
        for a in range(self.nf):
            e = jnp.zeros(self.shape).at[(a,) + (0,) * len(sp)].set(1.0)
            r = self.jvp_ref(e)
            cols.append(jnp.fft.fftn(r, axes=self.ax))
        S = jnp.stack(cols, axis=1)                      # S[b, a, k...]
        return jnp.moveaxis(S, (0, 1), (-2, -1))         # (k..., b, a)

    def apply(self, v):
        self.n_apply += 1
        y = self._mul(self.S, v)
        return y if self.jnp.iscomplexobj(v) else self.jnp.real(y)

    def _setup(self, g, dt):
        key = (complex(g), float(dt))
        if key not in self.dS:
            t1 = time.perf_counter()
            M = self._inv(self.S, complex(g) * float(dt))
            self.jax.block_until_ready(M)
            self.dS[key] = M
            self.setup_log.append(dict(g=str(complex(g)), dt=float(dt), wall_s=time.perf_counter() - t1))
        return self.dS[key]

    def precompute(self, dt, shifts=None):
        """every shift of the scheme at dt (spec 2.2: once per distinct step size); returns the walls of this call"""
        if shifts is None:
            shifts = scheme_shifts()
        n0 = len(self.setup_log)
        for g in shifts:
            self._setup(g, dt)
        return self.setup_log[n0:]

    def _solve(self, g, v, dt, how):
        jnp, jax = self.jnp, self.jax
        t1 = time.perf_counter()
        M = self._setup(g, dt)
        cplx = isinstance(g, complex) and g.imag != 0.0
        y = self._mul(M, v)
        if not (isinstance(g, complex) or jnp.iscomplexobj(v)):
            y = jnp.real(y)                              # real shift, real data: the exact solution is real
        jax.block_until_ready(y)
        self.n_solve += 1
        self.p.solves.append({"g": "c" if cplx else "r", "vcycles": 0, "rel_true": None, "nB": 0, "fixed": False,
                              "wall_s": time.perf_counter() - t1, "direct": "lref_fft_dense", "how": how})
        return y, 0

    def solve(self, g, v, dt, cycles=None):
        return self._solve(g, v, dt, "plain")

    def solve_x0(self, g, v, dt, x0=None):               # direct solve: a guess has no use (recorded as not used)
        return self._solve(g, v, dt, "x0")

    def solve_tx(self, g, v, dt, tol, x0=None, warm=False):   # direct solve: exact to round-off for every tol
        return self._solve(g, v, dt, "tx")

    def setup_cost(self):
        return dict(n_setups=len(self.setup_log), wall_s=sum(x["wall_s"] for x in self.setup_log),
                    distinct_dt=sorted({x["dt"] for x in self.setup_log}), form=self.form)


def scheme_shifts():
    from integrators.scheme import rhem3 as R3
    from integrators.scheme import rhem2 as R2
    return (R3.G1, R3.G2, R2.G1, R2.G2)


# ------------------------------------------------------------------------------------------------ the problem
def make_prob(cx, variant, u0=None):
    """Prob3D (the locked adapter, unchanged: f, jvp, hvp, norm, admissibility) whose Lmake returns L_ref of `variant`,
    formed once at the first call from u0 (default cx.S.u, the state at t = 0 of a run)"""
    import numpy as np
    import jaxfluids_heat as JH
    assert variant in VARIANTS, variant

    class ProbLref(JH.Prob3D):
        linear_part = "Lref_" + variant

        def lref(self):
            if getattr(self, "_Lref", None) is None:
                self._Lref = build_lref(self, cx, variant, u0)
            return self._Lref

        def Lmake(self, u):
            return self.lref()
    return ProbLref(cx, cx.norm_weights)


def build_lref(prob, cx, variant, u0=None):
    import numpy as np
    g, R = float(cx.gas[0]), float(cx.gas[1])
    u0 = cx.S.u if u0 is None else u0
    ur, rec = ref_state(np, u0, g, R, variant)
    K = k_law(cx)
    rec["K_a"] = float(K(rec["T_a"], rec["rho_ref"]))
    rec["K_ref_own"] = float(K(rec["T_ref"], rec["rho_ref"]))
    kappa = 1.0 if variant == "a" else rec["K_a"] / rec["K_ref_own"]
    rec.update(kappa=kappa, mu=float(cx.mu), lambda0=float(cx.lambda0), flux=dict(cx.info.get("flux") or {}),
               t_state=float(getattr(cx.S, "t", 0.0)))
    L = LRef(prob, prob.jnp.asarray(ur), kappa=kappa, rec=rec, mode=("GV" if variant == "r2" else "full"))
    fr = prob.f(L.uP, 0.0)
    L.rec["f_at_ref_maxabs"] = float(prob.jnp.max(prob.jnp.abs(fr)))
    return L


# ------------------------------------------------------------------------------------------------ the switch
def install(variant=None):
    """switch ON for this process: s8_linear.make_prob(cx, part) -> make_prob(cx, variant) (part ignored, recorded);
    variant None: nothing installed (OFF)"""
    if variant is None:
        STATE["installed"] = None
        return None
    assert variant in VARIANTS, variant
    import s8_linear as SL
    if not hasattr(SL, "_lref_orig_make_prob"):
        SL._lref_orig_make_prob = SL.make_prob

    def make_prob_lref(cx, part="lambda0"):
        p = make_prob(cx, variant)
        p.s8_part_label = part
        return p
    SL.make_prob = make_prob_lref
    STATE["installed"] = variant
    return dict(hook="s8_linear.make_prob -> s8_lref.make_prob", variant=variant)


def check_scheme(sch):
    """rule 0.4 guard: the passes stay the locked plain fixed-point iteration (no Anderson / relaxation inside)"""
    o = getattr(sch, "o", {}) or {}
    why = []
    if o.get("pass_accel", "off") != "off":
        why.append("pass_accel %r" % o.get("pass_accel"))
    return dict(ok=not why, why=why, newton=o.get("newton"), newton_switch=o.get("newton_switch"),
                pass_accel=o.get("pass_accel"), L_at=o.get("L_at"))


# ------------------------------------------------------------------------------------------------ physics check
def analytic_symbol(np, k, rho0, p0, g, R, mu, K):
    """the CONTINUOUS linearised compressible Navier-Stokes symbol at rest (conserved perturbations rho, m, E; Stokes
    stress, no bulk viscosity; Fourier heat flux -K grad T), d/dt v_hat = A(k) v_hat, for one wave vector k (3,)"""
    k = np.asarray(k, dtype=float)
    k2 = float(k @ k)
    A = np.zeros((5, 5), dtype=complex)
    H = g * p0 / ((g - 1.0) * rho0)                       # enthalpy per unit mass at rest (E + p) / rho
    for j in range(3):
        A[0, 1 + j] = -1j * k[j]
        A[1 + j, 4] = -1j * k[j] * (g - 1.0)
        A[4, 1 + j] = -1j * k[j] * H
        for i in range(3):
            A[1 + i, 1 + j] = -(mu / rho0) * ((k2 if i == j else 0.0) + k[i] * k[j] / 3.0)
    A[4, 4] += -K * k2 * (g - 1.0) / (rho0 * R)           # dT = (dp - (p0/rho0) drho) / (rho0 R), dp = (g - 1) dE
    A[4, 0] += K * k2 * p0 / (rho0 * rho0 * R)
    return A


def match_eigs(a, b):
    """min over permutations of the max |a_i - b_p(i)| (n <= 5); returns (err, b permuted)"""
    import itertools
    best, bp = None, None
    for p in itertools.permutations(range(len(b))):
        e = max(abs(a[i] - b[p[i]]) for i in range(len(a)))
        if best is None or e < best:
            best, bp = e, [b[p[i]] for i in range(len(a))]
    return best, bp
