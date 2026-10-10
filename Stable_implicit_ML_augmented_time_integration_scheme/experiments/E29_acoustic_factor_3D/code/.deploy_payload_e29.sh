set -e; cd ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments; mkdir -p E29_acoustic_factor_3D/code E29_acoustic_factor_3D/logs; mkdir -p /orcd/pool/005/sanaamz/E29/results; [ -e E29_acoustic_factor_3D/results ] || ln -s /orcd/pool/005/sanaamz/E29/results E29_acoustic_factor_3D/results
mkdir -p E29_acoustic_factor_3D/code; cat > E29_acoustic_factor_3D/code/e29_ops.py.deploytmp <<'__EOF_E29__'
"""E29: the acoustic factor operators in 3D (JAX, float64 / complex128).  Owner: lane A1.  Periodic unit box,
conserved state u = (rho, m_x, m_y, m_z, E), shape (5, N, N, N), uniform dx.  No clipping anywhere.

Objects (spec E29 section 1):
  L_lin v = L_conv v + L_visc v, frozen at u_n:
     L_conv v = sum_d [ -D6_d(A_d v) + (1/(60 dx)) delta6_d(|A_d| v) ]
        A_d = the Euler flux Jacobian at u_n (cellwise), A_d v by a pointwise jvp of the physical flux;
        |A_d| v = p_d(A_d) v, p_d the quadratic interpolating |lambda| at the three distinct eigenvalues u_d - c, u_d,
        u_d + c of A_d (exact: A_d is diagonalisable with minimal polynomial of degree 3), i.e. the Roe-matrix
        dissipation of the same matrix.  Constant-coefficient symbol -(i s6 A + d6 |A|)/dx = the linear-weight
        upwind-5 flux-split derivative = the linear part of J's convective block (E28 T0/T7, fix (a)).
     L_visc v = the exact linearisation (jvp) of the viscous flux divergence in the production discretisation
        (CENTRAL4 face derivative / CENTRAL4 centre derivative + CENTRAL4 reconstruction, constant mu), heat excluded
        (heat lives in L).  Supplied by the caller as a function visc(u) (see e29_jxf.py); None = no viscosity.
  B_P = dt L_ac, the heat-consistent acoustic operator AT REST (E18 3.2 = spec "E14 3.2"), 6th-order central D:
     L_ac(drho, m, dE) = (-div m, -grad(alpha drho + beta dE), -div(eta m)),
     w = s/(1+s), s = dt |diag L_EE| (frozen-kappa production heat stencil diagonal, supplied by the caller),
     alpha = w p/rho, beta = (1-w)(gamma-1), eta = (1-w) h + w p/((gamma-1) rho), h = gamma p/((gamma-1) rho).
  Shifted solve (B_P - a I) x = q by elimination to ONE complex scalar Helmholtz equation in pi = alpha drho + beta dE:
     S pi := pi - g^2 sum_d [alpha D_d D_d pi + beta D_d(eta D_d pi)] = rhs,  g = dt/a,
     rhs = -(alpha q_rho + beta q_E)/a + (dt/a^2) (alpha div q_m + beta div(eta q_m)),
     back: m = -(q_m + dt grad pi)/a, drho = -(q_rho + dt div m)/a, dE = -(q_E + dt div(eta m))/a.
     S solved by COCG (complex-symmetric recurrence) to tau_ac, conditioned by the FFT inverse of S at the mean
     coefficients (E28 T4's best conditioner), with a GMRES fallback on breakdown (counted, flagged).
  mu(B_P)^-1 r = (1/(a2 Im a)) Im[(B_P - a)^-1 r]  (ONE complex solve; option B: 8/Im a), or the two-solve form.
  A_lin v = E(x) v - EW_{n+1}(x) B v - EW_d(x) B (x v + B v),  B = dt L_lin, x = dt L (L supplied by the caller).
  The preconditioner: k GMRES iterations on A_lin from zero, right-preconditioned by P^-1 = mu(B_P)^-1 M_heat^-1
     (heat factors FIRST), flexible (Z stored).  E, P, W_k, mu coefficients come from a WeightSet (E28 e28_weights;
     env E28_WEIGHTS selects another set) - parameters, never hard-coded.
"""
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

C6 = (45.0 / 60.0, -9.0 / 60.0, 1.0 / 60.0)
# true-residual check at every convergence claim (standing rule, ON by default; counters are asserted by the step)
TRUE_RES = {"on": True, "claims_S": 0, "false_S": 0, "claims_inner": 0, "false_inner": 0, "claims_outer": 0,
            "false_outer": 0, "log": []}
C7 = (1.0, -6.0, 15.0, -20.0, 15.0, -6.0, 1.0)          # delta6 at offsets -3..3


# ---------------------------------------------------------------------------------------------- stencils
def D6(v, ax, dx):
    """6th-order central first derivative along array axis ax (periodic)."""
    out = 0.0
    for k, c in enumerate(C6, start=1):
        out = out + c * (jnp.roll(v, -k, ax) - jnp.roll(v, k, ax))
    return out / dx


def delta6(v, ax):
    """Undivided 6th central difference sum_k C7[k] v_{i+k}, k = -3..3 (symbol -64 sin^6(theta/2))."""
    out = 0.0
    for k, c in zip(range(-3, 4), C7):
        out = out + c * jnp.roll(v, -k, ax)
    return out


def s6_symbol(N, dx):
    th = 2 * np.pi * np.fft.fftfreq(N)
    return sum(2 * c * np.sin(k * th) for k, c in enumerate(C6, start=1)) / dx


# ---------------------------------------------------------------------------------------------- gas / Euler
class Gas:
    def __init__(self, gamma, R):
        self.gamma, self.R = float(gamma), float(R)
        self.cv = self.R / (self.gamma - 1.0)

    def prim(self, u):
        rho = u[0]
        vel = u[1:4] / rho
        p = (self.gamma - 1.0) * (u[4] - 0.5 * jnp.sum(u[1:4] * vel, axis=0))
        return rho, vel, p

    def flux(self, u, d):
        """Physical Euler flux along direction d (pointwise)."""
        rho, vel, p = self.prim(u)
        F = jnp.stack([u[1 + d], u[1] * vel[d], u[2] * vel[d], u[3] * vel[d], (u[4] + p) * vel[d]])
        return F.at[1 + d].add(p)


class ConvLin:
    """L_conv frozen at u_n (see module doc).  apply(v) jittable; v real or complex (complex: real/imag separately)."""

    def __init__(self, gas, un, dx):
        self.gas, self.un, self.dx = gas, un, float(dx)
        rho, vel, p = gas.prim(un)
        c = jnp.sqrt(gas.gamma * p / rho)
        self.c = c
        # Lagrange coefficients of p_d(lambda) = |lambda| at l1 = u-c, l2 = u, l3 = u+c, in the monomial basis of A:
        #   p(A) = c0 I + c1 A + c2 A^2.
        self.pc = []
        for d in range(3):
            l1, l2, l3 = vel[d] - c, vel[d], vel[d] + c
            f1, f2, f3 = jnp.abs(l1), jnp.abs(l2), jnp.abs(l3)
            # divided differences
            d12 = (f2 - f1) / (l2 - l1)
            d23 = (f3 - f2) / (l3 - l2)
            d123 = (d23 - d12) / (l3 - l1)
            # Newton form p = f1 + d12 (x - l1) + d123 (x - l1)(x - l2) -> monomial
            c2 = d123
            c1 = d12 - d123 * (l1 + l2)
            c0 = f1 - d12 * l1 + d123 * l1 * l2
            self.pc.append((c0, c1, c2))

    def Av(self, v, d):
        return jax.jvp(lambda w: self.gas.flux(w, d), (self.un,), (v,))[1]

    def absAv(self, v, d):
        c0, c1, c2 = self.pc[d]
        a1 = self.Av(v, d)
        a2 = self.Av(a1, d)
        return c0 * v + c1 * a1 + c2 * a2

    def apply_real(self, v):
        out = 0.0
        for d in range(3):
            ax = d + 1
            out = out - D6(self.Av(v, d), ax, self.dx) + delta6(self.absAv(v, d), ax) / (60.0 * self.dx)
        return out

    def apply(self, v):
        if jnp.iscomplexobj(v):
            return self.apply_real(jnp.real(v)) + 1j * self.apply_real(jnp.imag(v))
        return self.apply_real(v)


# ---------------------------------------------------------------------------------------------- B_P and its shifted solve
class AcRest:
    """Heat-consistent at-rest acoustic operator B_P = dt L_ac (central-6) and its one-scalar shifted solves.

    diagLEE: cellwise |diag L_EE| (energy-row heat Jacobian diagonal) in 1/time units, or None (w = 0, adiabatic)."""

    def __init__(self, gas, un, dx, dt, diagLEE=None, w_override=None):
        self.gas, self.dx, self.dt = gas, float(dx), float(dt)
        rho, vel, p = gas.prim(un)
        g = gas.gamma
        if w_override is not None:
            w = jnp.asarray(w_override) * jnp.ones_like(rho)
        elif diagLEE is None:
            w = jnp.zeros_like(rho)
        else:
            s = self.dt * jnp.abs(diagLEE)
            w = s / (1.0 + s)
        self.w = w
        cT2, e, h = p / rho, p / ((g - 1) * rho), g * p / ((g - 1) * rho)
        self.al = w * cT2
        self.be = (1 - w) * (g - 1)
        self.et = (1 - w) * h + w * e
        N = un.shape[1]
        s6 = s6_symbol(N, dx)
        self.K2 = jnp.asarray(s6[:, None, None] ** 2 + s6[None, :, None] ** 2 + s6[None, None, :] ** 2)
        self.cmean = float(jnp.mean(self.al + self.be * self.et))      # mean c_e^2 (FFT conditioner coefficient)

    # B_P v = -dt (div m, grad pi, div(eta m))
    def apply(self, v):
        dx, dt = self.dx, self.dt
        pi = self.al * v[0] + self.be * v[4]
        divm = sum(D6(v[1 + d], d, dx) for d in range(3))
        divem = sum(D6(self.et * v[1 + d], d, dx) for d in range(3))
        return -dt * jnp.stack([divm, D6(pi, 0, dx), D6(pi, 1, dx), D6(pi, 2, dx), divem])

    def S(self, q, a):
        g2 = (self.dt / a) ** 2
        acc = 0.0
        for d in range(3):
            dq = D6(q, d, self.dx)
            acc = acc + self.al * D6(dq, d, self.dx) + self.be * D6(self.et * dq, d, self.dx)
        return q - g2 * acc

    def rhs(self, p, a):
        dx, dt = self.dx, self.dt
        div_m = sum(D6(p[1 + d], d, dx) for d in range(3))
        div_em = sum(D6(self.et * p[1 + d], d, dx) for d in range(3))
        return -(self.al * p[0] + self.be * p[4]) / a + (dt / a ** 2) * (self.al * div_m + self.be * div_em)

    def back(self, p, pi, a):
        dx, dt = self.dx, self.dt
        m = [-(p[1 + d] + dt * D6(pi, d, dx)) / a for d in range(3)]
        drho = -(p[0] + dt * sum(D6(m[d], d, dx) for d in range(3))) / a
        dE = -(p[4] + dt * sum(D6(self.et * m[d], d, dx) for d in range(3))) / a
        return jnp.stack([drho, m[0], m[1], m[2], dE])

    def fft_cond(self, a):
        sym = 1.0 + (self.dt / a) ** 2 * self.cmean * self.K2
        return lambda v: jnp.fft.ifftn(jnp.fft.fftn(v) / sym)


# ---- jit-ONCE functional kernels (2026-10-10, cluster: per-instance jax.jit closures recompiled EVERY step, ~25-30 s
#      of compile per step on the GPU).  Coefficients are arguments; dx is static.  Same algebra as AcRest's methods.
from functools import partial as _partial


@_partial(jax.jit, static_argnames=("dx",))
def _c6_S(q, al, be, et, g2, dx):
    acc = 0.0
    for d in range(3):
        dq = D6(q, d, dx)
        acc = acc + al * D6(dq, d, dx) + be * D6(et * dq, d, dx)
    return q - g2 * acc


@_partial(jax.jit, static_argnames=("dx",))
def _c6_rhs(p, al, be, et, a, dt, dx):
    div_m = sum(D6(p[1 + d], d, dx) for d in range(3))
    div_em = sum(D6(et * p[1 + d], d, dx) for d in range(3))
    return -(al * p[0] + be * p[4]) / a + (dt / a ** 2) * (al * div_m + be * div_em)


@_partial(jax.jit, static_argnames=("dx",))
def _c6_back(p, pi, et, a, dt, dx):
    m = [-(p[1 + d] + dt * D6(pi, d, dx)) / a for d in range(3)]
    drho = -(p[0] + dt * sum(D6(m[d], d, dx) for d in range(3))) / a
    dE = -(p[4] + dt * sum(D6(et * m[d], d, dx) for d in range(3))) / a
    return jnp.stack([drho, m[0], m[1], m[2], dE])


@jax.jit
def _fft_apply(v, sym):
    return jnp.fft.ifftn(jnp.fft.fftn(v) / sym)


def make_shift_solver(ac, a, tol, maxit=500, cond="fft"):
    """Returns solve(p) -> (x, its, rel_res, breakdown) for (B_P - a I) x = p, p real or complex (5,N,N,N)."""
    a = complex(a)
    if type(ac) is AcRest:                       # jit-once kernels (no per-instance compile)
        al, be, et, dt, dx = ac.al, ac.be, ac.et, ac.dt, ac.dx
        g2 = (dt / a) ** 2
        Sop = lambda q: _c6_S(q, al, be, et, g2, dx)  # noqa: E731
        sym = 1.0 + g2 * ac.cmean * ac.K2
        C = (lambda v: _fft_apply(v, sym)) if cond == "fft" else (lambda v: v)
        rhs = lambda p: _c6_rhs(p, al, be, et, a, dt, dx)  # noqa: E731
        back = lambda p, pi: _c6_back(p, pi, et, a, dt, dx)  # noqa: E731
    else:
        Sop = jax.jit(lambda q: ac.S(q, a))
        C = jax.jit(ac.fft_cond(a)) if cond == "fft" else (lambda v: v)
        rhs = jax.jit(lambda p: ac.rhs(p, a))
        back = jax.jit(lambda p, pi: ac.back(p, pi, a))

    def bil(x, y):
        return jnp.sum(x * y)

    def solve(p):
        p = jnp.asarray(p, dtype=complex)
        b = rhs(p)
        bn = float(jnp.linalg.norm(b))
        x = jnp.zeros_like(b)
        if bn == 0.0:
            return back(p, x), 0, 0.0, False
        r = b
        z = C(r)
        q = z
        rz = bil(r, z)
        its = 0
        rel = 1.0
        brk = False
        while its < maxit:
            Aq = Sop(q)
            its += 1
            qAq = bil(q, Aq)
            if (not np.isfinite(complex(qAq))) or abs(complex(qAq)) < 1e-300:
                brk = True
                break
            al = rz / qAq
            x = x + al * q
            r = r - al * Aq
            rel = float(jnp.linalg.norm(r)) / bn
            if rel <= tol:
                break
            z = C(r)
            rz2 = bil(r, z)
            q = z + (rz2 / rz) * q
            rz = rz2
        if brk or rel > tol:
            # fallback: restarted GMRES on the same conditioned operator, flagged
            x, its2, rel = gmres_c(Sop, b, tol, C, restart=30, maxit=maxit, x0=x)
            its += its2
            brk = True
        # standing rule (coordinator 2026-10-09): true residual at every convergence claim; > 1.5 x the claim ->
        # continue from the true residual (restarted GMRES), logged.  One extra S matvec per claim (counted in its).
        if TRUE_RES["on"]:
            tr = float(jnp.linalg.norm(b - Sop(x))) / bn
            its += 1
            TRUE_RES["claims_S"] += 1
            if tr > 1.5 * max(rel, tol):
                TRUE_RES["false_S"] += 1
                TRUE_RES["log"].append({"where": "COCG", "claimed": float(rel), "true": tr})
                x, its2, rel = gmres_c(Sop, b, tol, C, restart=30, maxit=maxit, x0=x)
                its += its2
        return back(p, x), its, rel, brk
    return solve


def gmres_c(Aop, b, tol, cond=None, restart=30, maxit=500, x0=None):
    """Right-conditioned restarted complex GMRES with unitary Givens (E28 T6 _gmres logic), jnp arrays."""
    Cf = cond if cond is not None else (lambda v: v)
    bn = float(jnp.linalg.norm(b))
    x = jnp.zeros_like(b) if x0 is None else x0
    r = b - Aop(x) if x0 is not None else b
    its = 0
    while True:
        beta = float(jnp.linalg.norm(r))
        if beta / bn <= tol or its >= maxit:
            return x, its, beta / bn
        V = [r / beta]
        Z = []
        H = np.zeros((restart + 1, restart), complex)
        g = np.zeros(restart + 1, complex)
        g[0] = beta
        cs = np.zeros(restart, complex)
        sn = np.zeros(restart, complex)
        k = 0
        for j in range(restart):
            z = Cf(V[j])
            Z.append(z)
            wv = Aop(z)
            its += 1
            for _ in range(2):
                for i in range(j + 1):
                    hh = complex(jnp.vdot(V[i], wv))
                    H[i, j] += hh
                    wv = wv - hh * V[i]
            H[j + 1, j] = float(jnp.linalg.norm(wv))
            V.append(wv / H[j + 1, j] if abs(H[j + 1, j]) > 0 else wv)
            for i in range(j):
                t = np.conj(cs[i]) * H[i, j] + np.conj(sn[i]) * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = t
            rr = np.sqrt(abs(H[j, j]) ** 2 + abs(H[j + 1, j]) ** 2)
            cs[j], sn[j] = H[j, j] / rr, H[j + 1, j] / rr
            H[j, j], H[j + 1, j] = rr, 0.0
            g[j + 1] = -sn[j] * g[j]
            g[j] = np.conj(cs[j]) * g[j]
            k = j + 1
            if abs(g[j + 1]) / bn <= tol or its >= maxit:
                break
        y = np.linalg.solve(np.triu(H[:k, :k]), g[:k])
        x = x + sum(y[i] * Z[i] for i in range(k))
        r = b - Aop(x)


class MuInv:
    """mu(B_P)^-1 by partial fractions over ws.mu_roots; mode 'one' (default, ruled) or 'two'."""

    def __init__(self, ac, ws, tol, mode="one", maxit=500, cond="fft"):
        self.ac, self.ws, self.mode = ac, ws, mode
        self.r1, self.r2 = ws.mu_roots
        self.s1 = make_shift_solver(ac, self.r1, tol, maxit, cond)
        self.s2 = make_shift_solver(ac, self.r2, tol, maxit, cond) if mode == "two" else None
        self.cnt = {"apply": 0, "shift": 0, "S": 0, "breakdown": 0}
        self.its = []

    def __call__(self, q):
        self.cnt["apply"] += 1
        x1, i1, _, b1 = self.s1(q)
        self.cnt["shift"] += 1
        self.cnt["S"] += i1
        self.cnt["breakdown"] += int(b1)
        if self.mode == "one":
            self.its.append((i1,))
            return jnp.imag(x1) / (self.ws.a2 * np.imag(self.r1))
        x2, i2, _, b2 = self.s2(q)
        self.cnt["shift"] += 1
        self.cnt["S"] += i2
        self.cnt["breakdown"] += int(b2)
        self.its.append((i1, i2))
        return jnp.real((x1 - x2) / (self.ws.a2 * (self.r1 - self.r2)))


# ---------------------------------------------------------------------------------------------- A_lin and the inner GMRES
def polymat(cs, X, v):
    """sum_k cs[k] X^k v by Horner (X callable)."""
    acc = cs[-1] * v
    for c in cs[-2::-1]:
        acc = X(acc) + c * v
    return acc


class ALin:
    """A_lin v = E(x) v - EW_{n+1}(x) B v - EW_d(x) B (x v + B v); x = dt L (Lfun callable), B = dt L_lin."""

    def __init__(self, ws, dt, Lfun, Llin):
        self.ws, self.dt, self.Lfun, self.Llin = ws, float(dt), Lfun, Llin
        self.cnt = {"Alin": 0, "L": 0, "Llin": 0}

    def X(self, v):
        self.cnt["L"] += 1
        return self.dt * self.Lfun(v)

    def B(self, v):
        self.cnt["Llin"] += 1
        return self.dt * self.Llin(v)

    def __call__(self, v):
        """ONE Horner pass over the combined vector coefficients (as production A8): deg(E) applications of x plus one
        for x v, instead of three separate polynomials (13 -> 6 x-applications for option B; same algebra)."""
        self.cnt["Alin"] += 1
        ws = self.ws
        Bv = self.B(v)
        t = self.B(self.X(v) + Bv)
        n = max(len(ws.E), len(ws.Wnp1), len(ws.Wd))
        c = lambda a, k: a[k] if k < len(a) else 0.0  # noqa: E731
        vecs = [c(ws.E, k) * v - c(ws.Wnp1, k) * Bv - c(ws.Wd, k) * t for k in range(n)]
        acc = vecs[-1]
        for vk in vecs[-2::-1]:
            acc = vk + self.X(acc)
        return acc


class InnerGMRES:
    """M^-1 r ~ A_lin^-1 r by k GMRES iterations from zero, right-preconditioned (flexible) by Pinv, in the solve's
    scaled variables (w = production norm weights, so the inner least squares uses the same norm as the outer)."""

    def __init__(self, alin, Pinv, k, w=None):
        self.alin, self.Pinv, self.k, self.w = alin, Pinv, int(k), w
        self.cnt = {"apply": 0, "Pinv": 0}
        self.rel = []          # inner least-squares residual estimate |b - A_lin x| / |b| per application

    def __call__(self, v):
        self.cnt["apply"] += 1
        w = self.w if self.w is not None else 1.0
        b = v * w
        bn = float(jnp.linalg.norm(b))
        if bn == 0.0:
            return jnp.zeros_like(v)
        V = [b / bn]
        Z = []
        H = np.zeros((self.k + 1, self.k))
        kk = 0
        for j in range(self.k):
            zj = self.Pinv(V[j] / w) * w
            self.cnt["Pinv"] += 1
            Z.append(zj)
            q = self.alin(zj / w) * w
            for _ in range(2):
                for i in range(j + 1):
                    hh = float(jnp.vdot(V[i], q))
                    H[i, j] += hh
                    q = q - hh * V[i]
            H[j + 1, j] = float(jnp.linalg.norm(q))
            kk = j + 1
            if H[j + 1, j] <= 1e-14 * bn:
                break
            V.append(q / H[j + 1, j])
        e1 = np.zeros(kk + 1)
        e1[0] = bn
        y, *_ = np.linalg.lstsq(H[:kk + 1, :kk], e1, rcond=None)
        x = sum(float(y[i]) * Z[i] for i in range(kk))
        self.rel.append(float(np.linalg.norm(e1 - H[:kk + 1, :kk] @ y)) / bn)
        if kk < self.k and TRUE_RES["on"]:          # early exit = a convergence claim: check it (one A_lin product)
            est = float(np.linalg.norm(e1 - H[:kk + 1, :kk] @ y))
            tr = float(jnp.linalg.norm(b - self.alin(x / w) * w))
            TRUE_RES["claims_inner"] += 1
            if tr > 1.5 * max(est, 1e-14 * bn):
                TRUE_RES["false_inner"] += 1
                TRUE_RES["log"].append({"where": "inner_gmres", "claimed": est / bn, "true": tr / bn})
        return x / w


# ---------------------------------------------------------------------------------------------- B_P with candidate (a)
def d6_symbol(N, dx):
    """symbol of -Q = -delta6/(60 dx): +64 sin^6(theta/2)/(60 dx) >= 0."""
    th = 2 * np.pi * np.fft.fftfreq(N)
    return 64.0 * np.sin(th / 2) ** 6 / (60.0 * dx)


class AcRestA(AcRest):
    """B_P = dt L_ac with E28 T7 candidate (a) at rest: L_ac v = -sum_d D6_d(Ahat_d v) + sum_d Q_d(|Ahat_d| v),
    Q_d = delta6_d/(60 dx), |Ahat_d| = Ahat_d^2 / c_e (exact at rest: eigenvalues 0, +-c_e), c_e^2 = alpha + beta eta.
    At rest |Ahat_d| v = (pi/c_e, c_e m_d e_d, eta pi/c_e), so the shifted solve still reduces to ONE scalar equation in
    pi (derived in E29 LOG 2026-10-09), now with nested directional inverses K_d = r I - dt Q_d(c_e .):
       S pi = R pi - dt^2 sum_d [alpha D_d K_d^-1 D_d pi + beta D_d(eta K_d^-1 D_d pi)],
       R pi = r pi - dt sum_d [alpha Q_d(pi/c_e) + beta Q_d(eta pi/c_e)],
       rhs = -(alpha q_rho + beta q_E) + dt sum_d [alpha D_d K_d^-1 q_d + beta D_d(eta K_d^-1 q_d)],
       back: m_d = -K_d^-1(q_d + dt D_d pi), rho = (-q_rho - dt div m + dt sum_d Q_d(pi/c_e))/r,
             E = (-q_E - dt div(eta m) + dt sum_d Q_d(eta pi/c_e))/r.
    K_d^-1 by FFT-preconditioned Richardson along axis d (constant-coefficient inverse at mean c_e), to tol_K
    (|K| >= |r|: well conditioned).  S is scaled by 1/r so the FFT conditioner is O(1) like the central case."""

    def __init__(self, gas, un, dx, dt, diagLEE=None, w_override=None, tol_K=1e-12, maxit_K=60, diss_speed="ce"):
        """diss_speed 'ce' = candidate (a) exactly (|Ahat| of the heat-consistent matrix itself); 'c' = arm (a'): the same
        matrix |Ahat| rescaled by c/c_e so that the acoustic grid-scale dissipation speed equals the ADIABATIC c used
        by J / A_lin (eigenvectors unchanged; at w = 0 identical to (a))."""
        super().__init__(gas, un, dx, dt, diagLEE, w_override)
        self.ce = jnp.sqrt(self.al + self.be * self.et)
        rho, vel, p = gas.prim(un)
        s = jnp.sqrt(gas.gamma * p / rho) / self.ce if diss_speed == "c" else jnp.ones_like(self.ce)
        self.g1 = s / self.ce          # multiplies pi in the rho / E dissipation rows
        self.g2 = s * self.ce          # momentum dissipation speed
        self.cebar = float(jnp.mean(self.g2))
        self.ce2bar = float(jnp.mean(self.ce * self.ce))
        N = un.shape[1]
        self.d6 = d6_symbol(N, dx)
        self.s6 = s6_symbol(N, dx)
        self.tol_K, self.maxit_K = tol_K, maxit_K
        self.nK = 0

    def Q(self, v, d):
        return delta6(v, d) / (60.0 * self.dx)

    def apply(self, v):
        dx, dt = self.dx, self.dt
        pi = self.al * v[0] + self.be * v[4]
        divm = sum(D6(v[1 + d], d, dx) for d in range(3))
        divem = sum(D6(self.et * v[1 + d], d, dx) for d in range(3))
        qr = sum(self.Q(self.g1 * pi, d) for d in range(3))
        qe = sum(self.Q(self.g1 * self.et * pi, d) for d in range(3))
        out = [-divm + qr]
        for d in range(3):
            out.append(-D6(pi, d, dx) + self.Q(self.g2 * v[1 + d], d))
        out.append(-divem + qe)
        return dt * jnp.stack(out)

    def Kinv(self, v, d, a):
        """K_d^-1 v, K_d = a I - dt Q_d(c_e .), FFT-preconditioned Richardson to tol_K (jittable while_loop)."""
        shp = [1, 1, 1]
        shp[d] = -1
        sym = jnp.asarray((a + self.dt * self.cebar * self.d6).reshape(shp))
        Pc = lambda r: jnp.fft.ifft(jnp.fft.fft(r, axis=d) / sym, axis=d)  # noqa: E731
        Kop = lambda x: a * x - self.dt * self.Q(self.g2 * x, d)  # noqa: E731
        vn = jnp.linalg.norm(v)
        tol = self.tol_K * vn

        def cond(st):
            x, r, it = st
            return jnp.logical_and(jnp.linalg.norm(r) > tol, it < self.maxit_K)

        def body(st):
            x, r, it = st
            x = x + Pc(r)
            return x, v - Kop(x), it + 1
        x0 = Pc(v)
        x, r, it = jax.lax.while_loop(cond, body, (x0, v - Kop(x0), 0))
        return x

    def R(self, pi, a):
        return a * pi - self.dt * sum(self.al * self.Q(self.g1 * pi, d) + self.be * self.Q(self.g1 * self.et * pi, d)
                                      for d in range(3))

    def S(self, q, a):
        dx, dt = self.dx, self.dt
        acc = 0.0
        for d in range(3):
            y = self.Kinv(D6(q, d, dx), d, a)
            acc = acc + self.al * D6(y, d, dx) + self.be * D6(self.et * y, d, dx)
        return (self.R(q, a) - dt * dt * acc) / a

    def rhs(self, p, a):
        dx, dt = self.dx, self.dt
        acc = 0.0
        for d in range(3):
            y = self.Kinv(p[1 + d], d, a)
            acc = acc + self.al * D6(y, d, dx) + self.be * D6(self.et * y, d, dx)
        return (-(self.al * p[0] + self.be * p[4]) + dt * acc) / a

    def back(self, p, pi, a):
        dx, dt = self.dx, self.dt
        m = [-self.Kinv(p[1 + d] + dt * D6(pi, d, dx), d, a) for d in range(3)]
        qr = sum(self.Q(self.g1 * pi, d) for d in range(3))
        qe = sum(self.Q(self.g1 * self.et * pi, d) for d in range(3))
        drho = (-p[0] - dt * sum(D6(m[d], d, dx) for d in range(3)) + dt * qr) / a
        dE = (-p[4] - dt * sum(D6(self.et * m[d], d, dx) for d in range(3)) + dt * qe) / a
        return jnp.stack([drho, m[0], m[1], m[2], dE])

    def fft_cond(self, a):
        N = self.d6.size
        dt, c, c2 = self.dt, self.cebar, self.ce2bar
        d6 = [self.d6.reshape([-1 if i == d else 1 for i in range(3)]) for d in range(3)]
        s6 = [self.s6.reshape([-1 if i == d else 1 for i in range(3)]) for d in range(3)]
        sym = a + dt * c * (d6[0] + d6[1] + d6[2])
        for d in range(3):
            sym = sym + dt * dt * c2 * s6[d] ** 2 / (a + dt * c * d6[d])
        sym = jnp.asarray(sym / a * np.ones((N, N, N)))
        return lambda v: jnp.fft.ifftn(jnp.fft.fftn(v) / sym)


class ConvFace:
    """L_conv, FACE-based frozen form (E29 P6 gap decomposition, link J5): the exact jvp at u_n of the replica residual
    'primitive linear upwind-5 reconstruction + Roe flux with |A| frozen at the base state's face Roe averages'.
    Linear in v by construction (|A| does not move); differs from the real J only by HLLC-vs-Roe and the dropped
    d|A|/du (P6: 3e-3 / 2.5e-3 on TGV 16^3, against 7 % for the cell-centred ConvLin)."""

    _cache = {}

    def __init__(self, gas, un, dx):
        from p6_gap_decomp import Replica
        self.un = un
        key = (gas.gamma, gas.R, float(dx))
        if key not in ConvFace._cache:
            def jv(ub, v, _g=gas, _dx=float(dx)):
                rep = Replica(_g, _dx, "roe_frozen", "prim", ubase=ub)
                return jax.jvp(rep.f, (ub,), (v,))[1]
            ConvFace._cache[key] = jax.jit(jv)
        self._j = ConvFace._cache[key]

    def apply_real(self, v):
        return self._j(self.un, v)


# ---------------------------------------------------------------------------------------------- Doppler-aware B_P (arm)
class AcF2A:
    """EXPLORATORY ARM (not the spec structure): heat-consistent acoustic operator BOOSTED to the local velocity (E28 T6
    'F2', 3D) with candidate-(a) dissipation:  Ahat_d(u) = T(u)^-1 (Ahat0_d + u_d I) T(u),
    T(u): (rho, m - u rho, E - u.m + |u|^2/2 rho);  |Ahat_d(u)| = T^-1 p_d(Ahat0_d + u_d) T, p_d the quadratic
    interpolating |lambda| at u_d - c_e, u_d, u_d + c_e.  L v = sum_d [-D6_d(Ahat_d v) + Q_d(|Ahat_d| v)], B = dt L.
    Reduces to AcRestA at u = 0 and to ConvLin (exact Euler) at w = 0.  No elimination is derived for variable u
    (E28 T7): the shifted solve is flexible complex GMRES on (B - a) right-preconditioned by the at-rest (a) elimination
    solve (AcRestA, COCG to tol_c)."""

    def __init__(self, gas, un, dx, dt, diagLEE=None, w_override=None):
        self.rest = AcRestA(gas, un, dx, dt, diagLEE, w_override)
        r = self.rest
        self.dx, self.dt = r.dx, r.dt
        rho, vel, p = gas.prim(un)
        self.vel = vel
        self.al, self.be, self.et, self.ce = r.al, r.be, r.et, r.ce
        self.w = r.w
        self.cmean = r.cmean

    def T(self, v):
        u = self.vel
        mp = v[1:4] - u * v[0]
        Ep = v[4] - jnp.sum(u * v[1:4], axis=0) + 0.5 * jnp.sum(u * u, axis=0) * v[0]
        return jnp.concatenate([v[0:1], mp, Ep[None]])

    def Ti(self, v):
        u = self.vel
        m = v[1:4] + u * v[0]
        E = v[4] + jnp.sum(u * v[1:4], axis=0) + 0.5 * jnp.sum(u * u, axis=0) * v[0]
        return jnp.concatenate([v[0:1], m, E[None]])

    def A0u(self, vp, d):
        """(Ahat0_d + u_d I) applied in rest-frame variables."""
        pi = self.al * vp[0] + self.be * vp[4]
        out = jnp.stack([vp[1 + d], pi * (d == 0), pi * (d == 1), pi * (d == 2), self.et * vp[1 + d]])
        return out + self.vel[d] * vp

    def absA0u(self, vp, d):
        ud, c = self.vel[d], self.ce
        l1, l2, l3 = ud - c, ud, ud + c
        f1, f2, f3 = jnp.abs(l1), jnp.abs(l2), jnp.abs(l3)
        d12 = (f2 - f1) / (l2 - l1)
        d23 = (f3 - f2) / (l3 - l2)
        d123 = (d23 - d12) / (l3 - l1)
        c2 = d123
        c1 = d12 - d123 * (l1 + l2)
        c0 = f1 - d12 * l1 + d123 * l1 * l2
        a1 = self.A0u(vp, d)
        return c0 * vp + c1 * a1 + c2 * self.A0u(a1, d)

    def apply_real(self, v):
        vp = self.T(v)
        out = 0.0
        for d in range(3):
            out = out - D6(self.Ti(self.A0u(vp, d)), d + 1, self.dx) + delta6(self.Ti(self.absA0u(vp, d)), d + 1) / (60.0 * self.dx)
        return self.dt * out

    def apply(self, v):
        if jnp.iscomplexobj(v):
            return self.apply_real(jnp.real(v)) + 1j * self.apply_real(jnp.imag(v))
        return self.apply_real(v)


class MuInvF2:
    """mu(B_F2)^-1 by ONE complex shifted solve (B real): flexible GMRES on (B - a) right-preconditioned by the at-rest
    candidate-(a) elimination solve to tol_c."""

    def __init__(self, ac, ws, tol, tol_c=1e-2, restart=30, maxit=300):
        self.ac, self.ws, self.tol = ac, ws, tol
        self.a = ws.mu_roots[0]
        a = complex(self.a)
        Bj = jax.jit(ac.apply)
        self.Aop = lambda x: Bj(x) - a * x  # noqa: E731
        self.prec_solve = make_shift_solver(ac.rest, a, tol_c, maxit=100)
        self.restart, self.maxit = restart, maxit
        self.cnt = {"apply": 0, "shift": 0, "S": 0, "breakdown": 0, "Bmv": 0}
        self.its = []

    def __call__(self, q):
        self.cnt["apply"] += 1
        qc = jnp.asarray(q, dtype=complex)

        def C(v):
            x, its, _, brk = self.prec_solve(v)
            self.cnt["S"] += its
            self.cnt["breakdown"] += int(brk)
            return x
        x, its, rel = gmres_c(self.Aop, qc, self.tol, C, restart=self.restart, maxit=self.maxit)
        self.cnt["Bmv"] += its
        self.cnt["shift"] += 1
        if TRUE_RES["on"]:
            tr = float(jnp.linalg.norm(qc - self.Aop(x)) / jnp.linalg.norm(qc))
            TRUE_RES["claims_S"] += 1
            if tr > 1.5 * max(rel, self.tol):
                TRUE_RES["false_S"] += 1
                TRUE_RES["log"].append({"where": "F2_gmres", "claimed": float(rel), "true": tr})
        self.its.append((its,))
        return jnp.imag(x) / (self.ws.a2 * np.imag(self.a))
__EOF_E29__
mv -f E29_acoustic_factor_3D/code/e29_ops.py.deploytmp E29_acoustic_factor_3D/code/e29_ops.py
chmod +x E29_acoustic_factor_3D/code/*.sh E29_acoustic_factor_3D/code/*.slurm 2>/dev/null || true
sha256sum E29_acoustic_factor_3D/code/e29_ops.py
