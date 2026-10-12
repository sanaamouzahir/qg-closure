"""E31 lane P, item 3 (spec 6.3): Krylov solvers for pe_pfloor's complex factor solves, written ONCE and run either
with numpy (laptop check, p_realforms_check.py) or with jax.numpy + lax loops under jit (GPU cost cells, p_cost_gpu.py).

The factor solve of the heat block (production: e6_core.Kernels.cg, COCG with the complex Jacobi diagonal dS):
    S y = b,   S = c0 D + c1 dt K       (energy row; D = rho c_v > 0, K = frozen-kappa conduction operator, symmetric
                                          negative semi-definite; c0 = 1, c1 = -1/p for the pole p of E)
For a complex pole, c1 = a + i b and S = A + i B with REAL symmetric
    A = D + a dt K   (SPD: a = -Re(1/p) < 0 for Re p > 0),     B = b dt K.
Real equivalent forms on (Re y, Im y) = (x, z), right side b = r + i s:
  'gmres' (nonsymmetric K1 arrangement):   [[A, -B], [B, A]] [x; z] = [r; s]
           right preconditioner = the real 2x2-block equivalent of the complex Jacobi diagonal d = c0 D + c1 dt diag(K)
           (d = dr + i di):  P^-1 [p; q] = [(dr p + di q), (dr q - di p)] / (dr^2 + di^2)   (identical to r/dS in C)
  'minres' (symmetric indefinite arrangement):  [[A, B], [B, -A]] [x; -z] = [r; s]
           (row 1: A x - B z = r; row 2: B x + A z = s); MINRES needs an SPD preconditioner: blockdiag(|d|, |d|).
Each real matvec costs TWO real K applications (A x - B z = D x + dt K(a x - b z), B x + A z = D z + dt K(b x + a z)),
the same as one complex K application (K of a complex vector = K Re + i K Im).
Stopping, all forms: ||b - S y|| <= tau ||b|| in the complex 2-norm (= the real 2-norm of the stacked pair):
  cocg   : recursive residual (production rule, e6_core.Kernels.cg verbatim);
  minres : recursive TRUE residual r_k = r_{k-1} - phi_k A w_k (A w_k by the same three-term recurrence as w_k, no extra
           matvec) -- not MINRES' preconditioned-norm estimate, so the criterion is the production one;
  gmres  : GMRES(m), right preconditioning (the Arnoldi residual |g_{j+1}| IS the unpreconditioned residual), true
           residual recomputed at every restart (one extra matvec per cycle, counted).
Iteration counts: cocg / minres = matvecs; gmres = Arnoldi steps + restart residual matvecs.
"""
import numpy as _np


class NumpyBackend:
    """Numpy stand-ins for jnp / lax (laptop)."""
    xp = _np

    @staticmethod
    def while_loop(cond, body, st):
        while bool(cond(st)):
            st = body(st)
        return st

    @staticmethod
    def fori_loop(lo, hi, body, st):
        for i in range(lo, hi):
            st = body(i, st)
        return st

    @staticmethod
    def set(a, idx, val):
        a = a.copy()
        a[idx] = val
        return a

    @staticmethod
    def tri_solve(Hm, g):
        import scipy.linalg as sla
        return sla.solve_triangular(Hm, g, lower=False)


def jax_backend():
    import jax.numpy as jnp
    from jax import lax
    import jax.scipy.linalg as jsl

    class JaxBackend:
        xp = jnp
        while_loop = staticmethod(lax.while_loop)
        fori_loop = staticmethod(lax.fori_loop)

        @staticmethod
        def set(a, idx, val):
            return a.at[idx].set(val)

        @staticmethod
        def tri_solve(Hm, g):
            return jsl.solve_triangular(Hm, g, lower=False)
    return JaxBackend


# ------------------------------------------------------------------------------------------------ complex COCG
def cocg(be, S, dS, b, tol, maxit):
    """e6_core.Kernels.cg verbatim (x0 = 0, Jacobi on): bilinear products, recursive-residual stop."""
    xp = be.xp
    dot = lambda u, v: xp.sum(u * v)
    bn = xp.sqrt(xp.real(xp.vdot(b, b)))
    y0 = xp.zeros_like(b)
    r = b
    z = r / dS
    p = z
    rz = dot(r, z)
    rn = bn

    def cond(st):
        y, r, z, p, rz, rn, k = st
        return (k < maxit) & (rn > tol * bn) & xp.isfinite(rn)

    def body(st):
        y, r, z, p, rz, rn, k = st
        q = S(p)
        alpha = rz / dot(p, q)
        y = y + alpha * p
        r = r - alpha * q
        z = r / dS
        rz2 = dot(r, z)
        p = z + (rz2 / rz) * p
        rn = xp.sqrt(xp.real(xp.vdot(r, r)))
        return (y, r, z, p, rz2, rn, k + 1)
    y, r, z, p, rz, rn, k = be.while_loop(cond, body, (y0, r, z, p, rz, rn, 0 * maxit))
    return y, k, rn / bn


# ------------------------------------------------------------------------------------------------ MINRES (real, SPD P)
def minres(be, A, P, b, tol, maxit):
    """Preconditioned MINRES (Paige-Saunders, scipy's recurrences, shift 0, x0 = 0) on a real symmetric A with the SPD
    diagonal preconditioner P (applied as r / P); stop on the recursive TRUE residual (see module doc)."""
    xp = be.xp
    dot = lambda u, v: xp.sum(u * v)
    bn = xp.sqrt(dot(b, b))
    zero = xp.zeros_like(b)
    y = b / P
    beta1 = xp.sqrt(dot(b, y))
    st0 = dict(x=zero, r=b, r1=b, r2=b, y=y, w=zero, w2=zero, Aw=zero, Aw2=zero, beta=beta1, oldb=0.0 * beta1,
               dbar=0.0 * beta1, epsln=0.0 * beta1, phibar=beta1, cs=-1.0 + 0.0 * beta1, sn=0.0 * beta1, rn=bn,
               k=0 * maxit)

    def cond(s):
        return (s["k"] < maxit) & (s["rn"] > tol * bn) & xp.isfinite(s["rn"])

    def body(s):
        beta, oldb = s["beta"], s["oldb"]
        v = s["y"] / beta
        Av = A(v)
        yv = Av - xp.where(s["k"] >= 1, beta / xp.where(oldb == 0, 1.0, oldb), 0.0) * s["r1"]
        alfa = dot(v, yv)
        yv = yv - (alfa / beta) * s["r2"]
        r1 = s["r2"]
        r2 = yv
        y = r2 / P
        oldb = beta
        beta = xp.sqrt(dot(r2, y))
        oldeps = s["epsln"]
        delta = s["cs"] * s["dbar"] + s["sn"] * alfa
        gbar = s["sn"] * s["dbar"] - s["cs"] * alfa
        epsln = s["sn"] * beta
        dbar = -s["cs"] * beta
        gamma = xp.maximum(xp.sqrt(gbar * gbar + beta * beta), 1e-300)
        cs = gbar / gamma
        sn = beta / gamma
        phi = cs * s["phibar"]
        phibar = sn * s["phibar"]
        w1, w2 = s["w2"], s["w"]
        Aw1, Aw2 = s["Aw2"], s["Aw"]
        w = (v - oldeps * w1 - delta * w2) / gamma
        Aw = (Av - oldeps * Aw1 - delta * Aw2) / gamma
        x = s["x"] + phi * w
        r = s["r"] - phi * Aw
        rn = xp.sqrt(dot(r, r))
        return dict(x=x, r=r, r1=r1, r2=r2, y=y, w=w, w2=w2, Aw=Aw, Aw2=Aw2, beta=beta, oldb=oldb, dbar=dbar,
                    epsln=epsln, phibar=phibar, cs=cs, sn=sn, rn=rn, k=s["k"] + 1)
    s = be.while_loop(cond, body, st0)
    return s["x"], s["k"], s["rn"] / bn


# ------------------------------------------------------------------------------------------------ GMRES(m) (real)
def gmres(be, A, Minv, b, tol, maxit, m):
    """Right-preconditioned restarted GMRES(m), x0 = 0, CGS2 Arnoldi, Givens; inner stop on |g_{j+1}| <= tol ||b||,
    outer stop on the true residual.  Returns (x, matvecs, true ||r|| / ||b||)."""
    xp = be.xp
    shp = b.shape
    n = b.size
    bn = xp.sqrt(xp.sum(b * b))
    idx = xp.arange(m + 1)

    def cycle(x, r, rn, k):
        V = xp.zeros((m + 1, n), dtype=b.dtype)
        V = be.set(V, 0, (r / rn).reshape(-1))
        H = xp.zeros((m + 1, m), dtype=b.dtype)
        g = be.set(xp.zeros(m + 1, dtype=b.dtype), 0, rn)
        cs = xp.zeros(m, dtype=b.dtype)
        sn = xp.zeros(m, dtype=b.dtype)

        def icond(st):
            V, H, g, cs, sn, j, res = st
            return (j < m) & (res > tol * bn) & (k + j < maxit)

        def ibody(st):
            V, H, g, cs, sn, j, res = st
            w = A(Minv(V[j].reshape(shp))).reshape(-1)
            mask = (idx <= j).astype(b.dtype)
            h = (V @ w) * mask
            w = w - h @ V
            h2 = (V @ w) * mask
            w = w - h2 @ V
            h = h + h2
            hn = xp.sqrt(xp.sum(w * w))
            V = be.set(V, j + 1, w / xp.where(hn == 0, 1.0, hn))
            col = be.set(h, j + 1, hn)

            def rot(i, col):
                ci, si = cs[i], sn[i]
                a, bb = col[i], col[i + 1]
                act = i < j
                col = be.set(col, i, xp.where(act, ci * a + si * bb, a))
                col = be.set(col, i + 1, xp.where(act, -si * a + ci * bb, bb))
                return col
            col = be.fori_loop(0, m, rot, col)
            a, bb = col[j], col[j + 1]
            t = xp.sqrt(a * a + bb * bb)
            c_, s_ = a / t, bb / t
            col = be.set(col, j, t)
            col = be.set(col, j + 1, 0.0)
            cs = be.set(cs, j, c_)
            sn = be.set(sn, j, s_)
            gj = g[j]
            g = be.set(g, j + 1, -s_ * gj)
            g = be.set(g, j, c_ * gj)
            H = be.set(H, (slice(None), j), col)
            return (V, H, g, cs, sn, j + 1, xp.abs(g[j + 1]))
        V, H, g, cs, sn, j, res = be.while_loop(icond, ibody, (V, H, g, cs, sn, 0 * k, rn))
        im = idx[:m]
        act = im < j
        Hm = H[:m, :m] * (act[:, None] & act[None, :]) + xp.diag(xp.where(act, 0.0, 1.0))
        gm = xp.where(act, g[:m], 0.0)
        yv = be.tri_solve(Hm, gm)
        x = x + Minv((yv @ V[:m]).reshape(shp))
        r = b - A(x)
        return x, r, xp.sqrt(xp.sum(r * r)), k + j + 1

    def ocond(st):
        x, r, rn, k = st
        return (k < maxit) & (rn > tol * bn) & xp.isfinite(rn)

    def obody(st):
        return cycle(*st)
    x, r, rn, k = be.while_loop(ocond, obody, (xp.zeros_like(b), b, bn, 0 * maxit))
    return x, k, rn / bn


# ------------------------------------------------------------------------------------------------ the factor solve
def make_factor_solvers(be, Kfun, D, dKdiag, dt, c1, tau, maxit, m=50):
    """Returns dict form -> solve(rhs_complex) -> (y_complex, its, relres) for S = D + c1 dt K (complex c1).
    Kfun acts on REAL arrays only for the real forms; for 'cocg' it is applied to Re and Im (as e6_core's picard K on a
    complex vector: linear, so K(y) = K(Re y) + i K(Im y))."""
    xp = be.xp
    a, bq = float(c1.real), float(c1.imag)
    d = D + c1 * dt * dKdiag
    dr, di = xp.real(d), xp.imag(d)
    dm2 = dr * dr + di * di
    absd = xp.sqrt(dm2)

    def Sc(y):
        return D * y + c1 * dt * (Kfun(xp.real(y)) + 1j * Kfun(xp.imag(y)))

    def A_k1(X):                       # [[A, -B], [B, A]]
        x, z = X[0], X[1]
        return xp.stack([D * x + dt * Kfun(a * x - bq * z), D * z + dt * Kfun(bq * x + a * z)])

    def P_k1(X):                       # complex Jacobi in real 2x2 blocks
        p, q = X[0], X[1]
        return xp.stack([(dr * p + di * q) / dm2, (dr * q - di * p) / dm2])

    def A_sym(X):                      # [[A, B], [B, -A]] on (x, -z)
        x, zm = X[0], X[1]
        return xp.stack([D * x + dt * Kfun(a * x + bq * zm), -D * zm + dt * Kfun(bq * x - a * zm)])
    Psym = xp.stack([absd, absd])

    def s_cocg(rhs):
        return cocg(be, Sc, d, rhs, tau, maxit)

    def s_minres(rhs):
        X, k, rr = minres(be, A_sym, Psym, xp.stack([xp.real(rhs), xp.imag(rhs)]), tau, maxit)
        return X[0] - 1j * X[1], k, rr

    def s_gmres(rhs):
        X, k, rr = gmres(be, A_k1, P_k1, xp.stack([xp.real(rhs), xp.imag(rhs)]), tau, maxit, m)
        return X[0] + 1j * X[1], k, rr
    return {"cocg": s_cocg, "minres": s_minres, "gmres": s_gmres, "S": Sc}
