"""E5b: the M7 = ADI-heat x Beam-Warming-flow preconditioner (E5b spec 2; decisions B1-B6).  Imports jax -> Slurm only.

Pieces (all on the periodic box, every line system cyclic):
  directional heat operators   L_d (energy row, rho c_v T-scaled unknown w, B6):  L_d,EE w = K_d(w / D),
                               K_d y = H_d'(T_n)[y],  H_d(T) = D_d(kappa_f,d(T) G4_d T) (the CENTRAL4 heat term
                               restricted to the faces normal to d; sum_d H_d = H exactly -> P1)
                               H4: exact Newton directional operator, 5-point (pentadiagonal) along each d-line;
                               H2: frozen-kappa 2nd-order operator (kappa_f(T_n) from the code's face interpolation),
                               3-point (tridiagonal) -- deviation E5b-2
  flow blocks A_d              Jacobian at u^P of the first-order residual contribution -(Fhat_{i+1/2} - Fhat_{i-1/2})/dx
                               (convection + pressure, B2): Rusanov with frozen spectral radius (B3) or first-order HLLC
                               with Einfeldt signal speeds (AD Jacobian, B3); block-tridiagonal (5x5), cyclic
  line solver                  cyclic block-tridiagonal: block Thomas on the non-cyclic part + Woodbury for the two
                               corner blocks (rank 2q); a banded scalar system of half-bandwidth p is regrouped into
                               blocks of size q = p (N divisible by p).  Factorised once per build, reused.
  M7^-1 v                      B1 primary: H^-1 (F^-1 v), F = prod_d (I - 3/8 dt A_d), H = prod_i prod_d (I - gamma_i dt L_d)
                               (for the M2 quadratics: prod_d (I + c1 dt L_d + c2 dt^2 L_d^2), cross terms dropped, B4);
                               variant 'hf': F^-1 (H^-1 v) (B1).
"""
import sys
import time

import numpy as np

import e6b_paths as BP

pass  # E6: e6_core is a sibling copy (no E5 path)
import e6_core as C  # noqa: E402  (E6 copy of e5_core)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

E = C.E
NCOL = 8                      # probe colours along a line (>= band width 5, divides 64 and 128)


# ---------------------------------------------------------------------------------------------- directional heat
def make_directional(sc):
    """Directional pieces of the ScalarAny heat term.  Returns Hd(T, d) (pure)."""
    dx, kap, clamp = sc.dx, sc.kappa, sc.clamp

    def face_T(T, a):
        return (-jnp.roll(T, 1, a) + 9.0 * T + 9.0 * jnp.roll(T, -1, a) - jnp.roll(T, -2, a)) / 16.0

    def grad4(T, a):
        return (jnp.roll(T, 1, a) - 27.0 * T + 27.0 * jnp.roll(T, -1, a) - jnp.roll(T, -2, a)) / (24.0 * dx[a])

    def Hd(T, a):
        tf = face_T(T, a)
        tf = jnp.where(tf <= 0.0, clamp, tf)
        fl = kap(tf) * grad4(T, a)
        return (fl - jnp.roll(fl, 1, a)) / dx[a]

    def kappa_face_d(T, a):
        tf = face_T(T, a)
        tf = jnp.where(tf <= 0.0, clamp, tf)
        return kap(tf)
    return Hd, kappa_face_d


def to_lines(x, a):
    """(N, N, N) field -> (N*N, N) lines along axis a (spatial axes 0, 1, 2)."""
    y = jnp.moveaxis(x, a, -1)
    return y.reshape(-1, y.shape[-1])


def from_lines(L, a, N):
    y = L.reshape(N, N, N)
    return jnp.moveaxis(y, -1, a)


def _cache(sc):
    """Per-ScalarAny cache of compiled directional kernels: building a preconditioner every step must not recompile."""
    c = sc.__dict__.get("_e5b_cache")
    if c is None:
        c = {}
        Hd, kfd = make_directional(sc)
        c["Hd"], c["kfd"] = Hd, kfd
        c["jK4"] = jax.jit(lambda T, y, a: jax.jvp(lambda t: Hd(t, a), (T,), (y,))[1], static_argnums=(2,))
        dxs = tuple(sc.dx)

        def K2(kf_a, y, a):
            fl = kf_a * (jnp.roll(y, -1, a) - y) / dxs[a]
            return (fl - jnp.roll(fl, 1, a)) / dxs[a]
        c["jK2"] = jax.jit(K2, static_argnums=(2,))
        c["jkf"] = jax.jit(kfd, static_argnums=(1,))
        c["jT"] = jax.jit(lambda u, v: jax.jvp(sc.temperature_pure, (u,), (v,))[1])

        def extract(applyK, D, a, p, N):
            idx = jnp.arange(N)
            shape = [1, 1, 1]
            shape[a] = N
            pos = idx.reshape(shape)
            outs = []
            for k in range(NCOL):
                wk = jnp.broadcast_to(jnp.where(pos % NCOL == k, 1.0, 0.0), (N, N, N))
                outs.append(to_lines(applyK(wk / D), a))
            outs = jnp.stack(outs, 0)
            rows = jnp.arange(N)
            band = []
            for o in range(-p, p + 1):
                col = (rows + o) % N
                band.append(outs[col % NCOL, :, rows].T)
            return jnp.stack(band, -1)

        def ext4(T, D, a):
            return extract(lambda y: jax.jvp(lambda t: Hd(t, a), (T,), (y,))[1], D, a, 2, T.shape[0])

        def ext2(kf_a, D, a):
            return extract(lambda y: K2(kf_a, y, a), D, a, 1, D.shape[0])
        c["ext4"] = jax.jit(ext4, static_argnums=(2,))
        c["ext2"] = jax.jit(ext2, static_argnums=(2,))
        sc._e5b_cache = c
    return c


class HeatLines:
    """Banded line operators M_d = K_d D^-1 (acting on the w unknown along d-lines) for one family (H4 / H2) at u_n.
    Compiled kernels are cached on the ScalarAny instance (one compile per worker process)."""

    def __init__(self, sc, un, stencil):
        self.sc, self.stencil = sc, stencil
        c = _cache(sc)
        self.c = c
        self.Hd = c["Hd"]
        self.N = un.shape[1]
        self.Tn = sc.temperature(un)
        self.D = un[0] * sc.cv
        self.p = 2 if stencil == "H4" else 1
        t0 = time.perf_counter()
        if stencil == "H4":
            self.bands = [c["ext4"](self.Tn, self.D, a) for a in range(3)]
        else:
            self.kf = [c["jkf"](self.Tn, a) for a in range(3)]
            self.bands = [c["ext2"](self.kf[a], self.D, a) for a in range(3)]
        jax.block_until_ready(self.bands)
        self.build_s = time.perf_counter() - t0

    def Kd(self, y, a):
        if self.stencil == "H4":
            return self.c["jK4"](self.Tn, y, a)
        return self.c["jK2"](self.kf[a], y, a)

    def K_apply_dir(self, y, a):
        return self.Kd(y, a)

    def coupling(self, b5, a, ops):
        """c0_d(b) = (L_d [b_rho, b_m, 0])_E: directional operator applied to T'(u_n)(b_rho, b_m, 0)."""
        bm = b5.at[4].set(0.0)
        dT = self.c["jT"](ops.un, bm)
        ops.n["temp_jvp"] += 1
        ops.n["energy_row_ops"] += 1
        return self.Kd(dT, a)


# ---------------------------------------------------------------------------------------------- banded algebra
def band_matvec(band, x):
    """band (B, n, 2p+1) cyclic, x (B, n) -> (B, n)."""
    p = (band.shape[-1] - 1) // 2
    out = jnp.zeros_like(x)
    for j, o in enumerate(range(-p, p + 1)):
        out = out + band[..., j] * jnp.roll(x, -o, axis=-1)
    return out


def band_matmul(A, B):
    """Product of two cyclic banded matrices (B, n, 2pa+1) x (B, n, 2pb+1) -> (B, n, 2(pa+pb)+1)."""
    pa, pb = (A.shape[-1] - 1) // 2, (B.shape[-1] - 1) // 2
    pc = pa + pb
    out = jnp.zeros(A.shape[:-1] + (2 * pc + 1,), dtype=A.dtype)
    for ja, oa in enumerate(range(-pa, pa + 1)):
        # row i, col i+oa of A times row i+oa, col i+oa+ob of B
        Bs = jnp.roll(B, -oa, axis=-2)
        for jb, ob in enumerate(range(-pb, pb + 1)):
            out = out.at[..., oa + ob + pc].add(A[..., ja] * Bs[..., jb])
    return out


def poly_band(M, coefs, dt):
    """sum_k c_k (dt M)^k as a band (c_0 I + c_1 dt M + c_2 dt^2 M^2)."""
    p = (M.shape[-1] - 1) // 2
    deg = len(coefs) - 1
    P = deg * p
    out = jnp.zeros(M.shape[:-1] + (2 * P + 1,), dtype=M.dtype)
    out = out.at[..., P].add(coefs[0])
    Mk = None
    for k in range(1, deg + 1):
        Mk = M if Mk is None else band_matmul(Mk, M)
        pk = (Mk.shape[-1] - 1) // 2
        out = out.at[..., P - pk:P + pk + 1].add(coefs[k] * dt ** k * Mk)
    return out


def band_to_blocks(band):
    """Cyclic banded (B, n, 2p+1) -> block-tridiagonal (Lo, Di, Up) with block size q = p, n/p block rows."""
    Bn, n, w = band.shape
    p = (w - 1) // 2
    assert n % p == 0, (n, p)
    m = n // p
    rows = jnp.arange(n)
    cols_rel = jnp.arange(-p, p + 1)
    # dense block row k: rows kp..kp+p-1, columns (k-1)p .. (k+2)p-1 (3p columns, relative to (k-1)p)
    full = jnp.zeros((Bn, m, p, 3 * p), dtype=band.dtype)
    r = rows % p                                         # row within block
    k = rows // p
    for j, o in enumerate(range(-p, p + 1)):
        c = r + o + p                                    # column within the 3p window
        full = full.at[:, k, r, c].set(band[:, rows, j])
    return full[..., :p], full[..., p:2 * p], full[..., 2 * p:]


# ---------------------------------------------------------------------------------------------- cyclic block-tridiagonal
def bt_factor(Lo, Di, Up):
    """Lo, Di, Up (B, m, q, q).  Row k: Lo_k x_{k-1} + Di_k x_k + Up_k x_{k+1} (cyclic).  Returns a factor tuple."""
    Bn, m, q, _ = Di.shape

    def fwd(carry, xs):
        invDp_prev, Up_prev = carry
        Lo_k, Di_k, Up_k = xs
        W = Lo_k @ invDp_prev
        Dp = Di_k - W @ Up_prev
        invDp = jnp.linalg.inv(Dp)
        return (invDp, Up_k), (W, invDp)
    inv0 = jnp.linalg.inv(Di[:, 0])
    xs = (jnp.moveaxis(Lo[:, 1:], 1, 0), jnp.moveaxis(Di[:, 1:], 1, 0), jnp.moveaxis(Up[:, 1:], 1, 0))
    _, (W, invDp) = lax.scan(fwd, (inv0, Up[:, 0]), xs)
    W = jnp.concatenate([jnp.zeros_like(W[:1]), W], 0)                    # (m, B, q, q), W_0 unused
    invDp = jnp.concatenate([inv0[None], invDp], 0)
    UpT = jnp.moveaxis(Up, 1, 0)
    fac_T = (W, invDp, UpT)
    # Woodbury: U = [E_0 Lo_0, E_{m-1} Up_{m-1}], V = [E_{m-1}, E_0]
    Ucols = jnp.zeros((m, Bn, q, 2 * q), dtype=Di.dtype)
    Ucols = Ucols.at[0, :, :, :q].set(Lo[:, 0])
    Ucols = Ucols.at[m - 1, :, :, q:].set(Up[:, m - 1])
    Z = _bt_solve_T(fac_T, Ucols)                                         # (m, B, q, 2q)
    S = jnp.eye(2 * q, dtype=Di.dtype)[None] + jnp.concatenate([Z[m - 1], Z[0]], axis=1)   # (B, 2q, 2q)
    invS = jnp.linalg.inv(S)
    return (fac_T, Z, invS)


def _bt_solve_T(fac_T, b):
    """Non-cyclic block Thomas solve.  b (m, B, q, r) -> (m, B, q, r)."""
    W, invDp, UpT = fac_T

    def fwd(y_prev, xs):
        W_k, b_k = xs
        y = b_k - W_k @ y_prev
        return y, y
    y0 = b[0]
    _, ys = lax.scan(fwd, y0, (W[1:], b[1:]))
    y = jnp.concatenate([y0[None], ys], 0)

    def bwd(x_next, xs):
        invD_k, Up_k, y_k = xs
        x = invD_k @ (y_k - Up_k @ x_next)
        return x, x
    xl = invDp[-1] @ y[-1]
    _, xs_ = lax.scan(bwd, xl, (invDp[:-1], UpT[:-1], y[:-1]), reverse=True)
    return jnp.concatenate([xs_, xl[None]], 0)


def bt_solve(fac, b):
    """fac from bt_factor; b (B, m, q) -> x (B, m, q)."""
    fac_T, Z, invS = fac
    bb = jnp.moveaxis(b, 1, 0)[..., None]                                 # (m, B, q, 1)
    y = _bt_solve_T(fac_T, bb)
    m = y.shape[0]
    w = jnp.concatenate([y[m - 1], y[0]], axis=1)                          # (B, 2q, 1)
    corr = jnp.einsum("mbqr,brs->mbqs", Z, invS @ w)
    x = (y - corr)[..., 0]
    return jnp.moveaxis(x, 0, 1)


bt_factor_j = jax.jit(bt_factor)
bt_solve_j = jax.jit(bt_solve)


def lines_solve_scalar(fac, rhs_lines, p):
    """rhs (B, n) -> x (B, n) for a banded system regrouped with block size p."""
    Bn, n = rhs_lines.shape
    x = bt_solve_j(fac, rhs_lines.reshape(Bn, n // p, p))
    return x.reshape(Bn, n)


# ---------------------------------------------------------------------------------------------- Euler flux, A_d
_FLOW_CACHE = {}


class Flow:
    """First-order flux Jacobian blocks A_d at u^P (B2, B3).  flux in {'rus', 'hllc'}."""

    def __init__(self, S, uP, flux):
        eos = S.case["material_properties"]["equation_of_state"]
        self.g = float(eos["specific_heat_ratio"])
        g = self.g
        self.dx = [float(S.case["domain"][ax]["range"][1] - S.case["domain"][ax]["range"][0]) /
                   int(S.case["domain"][ax]["cells"]) for ax in ("x", "y", "z")]
        self.flux = flux
        self.N = uP.shape[1]

        def prim(u):
            rho = u[0]
            vel = u[1:4] / rho
            p = (g - 1.0) * (u[4] - 0.5 * rho * jnp.sum(vel ** 2, axis=0))
            return rho, vel, p

        def F(u, d):                                       # physical flux, u (5, ...)
            rho, vel, p = prim(u)
            vd = vel[d]
            mom = u[1:4] * vd
            mom = mom.at[d].add(p)
            return jnp.concatenate([u[1 + d][None], mom, ((u[4] + p) * vd)[None]], 0)

        def csound(u):
            rho, vel, p = prim(u)
            return jnp.sqrt(g * p / rho), vel

        def hllc(uL, uR, d):                               # first-order HLLC, Einfeldt (Roe-average) signal speeds
            rL, vL, pL = prim(uL)
            rR, vR, pR = prim(uR)
            cL, cR = jnp.sqrt(g * pL / rL), jnp.sqrt(g * pR / rR)
            HL, HR = (uL[4] + pL) / rL, (uR[4] + pR) / rR
            sL, sR = jnp.sqrt(rL), jnp.sqrt(rR)
            vt = (sL * vL + sR * vR) / (sL + sR)
            Ht = (sL * HL + sR * HR) / (sL + sR)
            ct = jnp.sqrt((g - 1.0) * (Ht - 0.5 * jnp.sum(vt ** 2, axis=0)))
            SL = jnp.minimum(vL[d] - cL, vt[d] - ct)
            SR = jnp.maximum(vR[d] + cR, vt[d] + ct)
            Ss = (pR - pL + rL * vL[d] * (SL - vL[d]) - rR * vR[d] * (SR - vR[d])) / \
                (rL * (SL - vL[d]) - rR * (SR - vR[d]))
            FL, FR = F(uL, d), F(uR, d)

            def ustar(u, r, v, p, Sk):
                fac = r * (Sk - v[d]) / (Sk - Ss)
                mom = fac * v
                mom = mom.at[d].set(fac * Ss)
                Est = fac * (u[4] / r + (Ss - v[d]) * (Ss + p / (r * (Sk - v[d]))))
                return jnp.concatenate([fac[None], mom, Est[None]], 0)
            FsL = FL + SL * (ustar(uL, rL, vL, pL, SL) - uL)
            FsR = FR + SR * (ustar(uR, rR, vR, pR, SR) - uR)
            out = jnp.where(SL >= 0, FL, jnp.where(Ss >= 0, FsL, jnp.where(SR > 0, FsR, FR)))
            return out, (SL, Ss, SR)

        self.prim, self.F, self.hllc, self.csound = prim, F, hllc, csound
        t0 = time.perf_counter()
        key = (self.g, tuple(self.dx), self.N, flux)
        fn = _FLOW_CACHE.get(key)
        if fn is None:                                               # one compile per worker process (I16)
            fn = jax.jit(lambda uu: tuple(self._blocks(uu, d) for d in range(3)))
            _FLOW_CACHE[key] = fn
        self.blocks = list(fn(uP))                                   # (Lo, Di, Up) each (N*N, N, 5, 5) of R_d'
        jax.block_until_ready(self.blocks)
        self.build_s = time.perf_counter() - t0
        self.uP = uP

    def lam_faces(self, u, d):
        c, vel = self.csound(u)
        s = jnp.abs(vel[d]) + c
        return jnp.maximum(s, jnp.roll(s, -1, d))                        # face i+1/2 between cells i, i+1

    def residual_d(self, u, d, lam=None):
        """R_d(u) = -(Fhat_{i+1/2} - Fhat_{i-1/2}) / dx; Rusanov with frozen lam if given."""
        a = d + 1
        uR = jnp.roll(u, -1, a)
        if self.flux == "rus":
            lf = self.lam_faces(u, d) if lam is None else lam
            Fh = 0.5 * (self.F(u, d) + self.F(uR, d)) - 0.5 * lf[None] * (uR - u)
        else:
            Fh, _ = self.hllc(u, uR, d)
        return -(Fh - jnp.roll(Fh, 1, a)) / self.dx[d]

    def _blocks(self, uP, d):
        a = d + 1
        N = self.N
        jac_cell = jax.vmap(jax.jacfwd(lambda uu: self.F(uu, d)), in_axes=1, out_axes=0)
        if self.flux == "rus":
            lam = self.lam_faces(uP, d)                                  # (N, N, N) face i+1/2
            flat = uP.reshape(5, -1)
            Acell = jac_cell(flat).reshape(N, N, N, 5, 5)
            I5 = jnp.eye(5)
            dx = self.dx[d]
            lam_m = jnp.roll(lam, 1, d)                                  # face i-1/2
            Am = jnp.roll(Acell, 1, d)                                   # A_{i-1}
            Ap = jnp.roll(Acell, -1, d)                                  # A_{i+1}
            Lo = (0.5 * Am + 0.5 * lam_m[..., None, None] * I5) / dx
            Di = -(0.5 * (lam + lam_m))[..., None, None] * I5 / dx
            Up = (-0.5 * Ap + 0.5 * lam[..., None, None] * I5) / dx
        else:
            uR = jnp.roll(uP, -1, a)
            fL = jax.vmap(jax.jacfwd(lambda x, y: self.hllc(x[:, None], y[:, None], d)[0][:, 0], argnums=0), (1, 1), 0)
            fR = jax.vmap(jax.jacfwd(lambda x, y: self.hllc(x[:, None], y[:, None], d)[0][:, 0], argnums=1), (1, 1), 0)
            JL = fL(uP.reshape(5, -1), uR.reshape(5, -1)).reshape(N, N, N, 5, 5)   # dFhat_{i+1/2}/du_i
            JR = fR(uP.reshape(5, -1), uR.reshape(5, -1)).reshape(N, N, N, 5, 5)   # dFhat_{i+1/2}/du_{i+1}
            dx = self.dx[d]
            Lo = jnp.roll(JL, 1, d) / dx                                 # dR_i/du_{i-1} = dFhat_{i-1/2}/duL / dx
            Di = (-JL + jnp.roll(JR, 1, d)) / dx
            Up = -JR / dx
        mv = lambda X: jnp.moveaxis(X, d, 2).reshape(N * N, N, 5, 5)
        return (mv(Lo), mv(Di), mv(Up))

    def apply_Ad(self, v, d):
        """A_d v from the blocks (for P4)."""
        N = self.N
        Lo, Di, Up = self.blocks[d]
        vl = jnp.moveaxis(v, d + 1, -1).reshape(5, N * N, N).transpose(1, 2, 0)      # (B, N, 5)
        out = (jnp.einsum("bnij,bnj->bni", Lo, jnp.roll(vl, 1, 1)) + jnp.einsum("bnij,bnj->bni", Di, vl) +
               jnp.einsum("bnij,bnj->bni", Up, jnp.roll(vl, -1, 1)))
        return jnp.moveaxis(out.transpose(2, 0, 1).reshape(5, N, N, N), -1, d + 1)


# ---------------------------------------------------------------------------------------------- M7
HEAT_FACTORS = {"a": [(1.0, -0.357)] * 5, "b": [(1.0, -C.G1), C.Q23, C.Q45], "c": [(1.0, -0.357)],
                "g5": [(1.0, -0.278053841136)] * 5}                      # g5: E5d's (I - gamma dt L)^5 (D14)


class M7:
    """cfg: kind in {'full', 'heat', 'flow'}; heat in {'a','b','c'}; stencil 'H4'/'H2'; flux 'rus'/'hllc'; order
    'fh' (B1 primary: flow inverse first, then heat) or 'hf'."""

    def __init__(self, ops, S, un, uP, dt, kind, heat="a", stencil="H4", flux="rus", order="fh", flow_c=0.375):
        self.ops, self.dt, self.kind, self.order = ops, float(dt), kind, order
        self.N = un.shape[1]
        self.times = {}
        t0 = time.perf_counter()
        self.heat_facs = []
        if kind in ("full", "heat"):
            self.hl = HeatLines(ops.sc, un, stencil)
            self.times["build_heat_lines_s"] = self.hl.build_s
            t1 = time.perf_counter()
            self.factors = HEAT_FACTORS[heat]
            for coefs in self.factors:
                per_d = []
                for a in range(3):
                    bandP = poly_band(self.hl.bands[a], coefs, self.dt)
                    pw = (bandP.shape[-1] - 1) // 2
                    Lo, Di, Up = band_to_blocks(bandP)
                    per_d.append((bt_factor_j(Lo, Di, Up), pw, coefs))
                self.heat_facs.append(per_d)
            jax.block_until_ready([f[0] for pd in self.heat_facs for f in pd])
            self.times["factor_heat_s"] = time.perf_counter() - t1
        self.flow_facs = []
        if kind in ("full", "flow"):
            self.fl = Flow(S, uP, flux)
            self.times["build_flow_blocks_s"] = self.fl.build_s
            t1 = time.perf_counter()
            c = float(flow_c) * self.dt                          # E5b: 3/8; E5d: q0 = 29/48
            I5 = jnp.eye(5)
            for d in range(3):
                Lo, Di, Up = self.fl.blocks[d]
                self.flow_facs.append(bt_factor_j(-c * Lo, I5 - c * Di, -c * Up))
            jax.block_until_ready(self.flow_facs)
            self.times["factor_flow_s"] = time.perf_counter() - t1
        self.times["build_total_s"] = time.perf_counter() - t0

    # -- heat part (energy row, B6)
    def heat_inv(self, b5):
        ops, N, dt = self.ops, self.N, self.dt
        z = b5
        D = self.hl.D
        for per_d in self.heat_facs:                                  # H^-1 = apply factor 1 (x, y, z) first, ...
            for a in range(3):
                fac, pw, coefs = per_d[a]
                deg = len(coefs) - 1
                rhs = z[4]
                c0 = self.hl.coupling(z, a, ops)
                # q(dt L_d) c0, q = c1 + c2 dt L_d ; L_d acts on w: L_d w = K_d(w / D)
                qv = coefs[1] * c0
                if deg == 2:
                    qv = qv + coefs[2] * dt * self.hl.K_apply_dir(c0 / D, a)
                    ops.n["energy_row_ops"] += 1
                rhs = rhs - dt * qv
                x = lines_solve_scalar(fac, to_lines(rhs, a), pw)
                z = z.at[4].set(from_lines(x, a, N))
        return z

    def flow_inv(self, b5):
        N = self.N
        z = b5
        for d in range(3):                                            # F^-1 = F_x^-1 first, then y, z
            vl = jnp.moveaxis(z, d + 1, -1).reshape(5, N * N, N).transpose(1, 2, 0)      # (B, N, 5)
            x = bt_solve_j(self.flow_facs[d], vl)
            z = jnp.moveaxis(x.transpose(2, 0, 1).reshape(5, N, N, N), -1, d + 1)
        return z

    def apply(self, v):
        if self.kind == "heat":
            return self.heat_inv(v)
        if self.kind == "flow":
            return self.flow_inv(v)
        if self.order == "fh":
            return self.heat_inv(self.flow_inv(v))
        return self.flow_inv(self.heat_inv(v))
