"""p2d.numerics -- the spec 2.1 measures and the record-only kernels, backend-generic (xp = numpy or jax.numpy).

Nothing here touches a scheme's ledger: these are record-only reductions on arrays the scheme already holds (the
production FieldOps rule: never the scheme's counted norm).  The P9 correction formulas (Aitken, AA) are the only
pieces that act on an iteration; their vector work is charged by the caller (variants.charge) under the price
table's own keys.

  S-measure:   <x, y>_S = sum_f w_f^2 sum_i x_f(i) y_f(i);  |x|_S = sqrt(<x, x>_S);  |x|_2 unweighted (spec 2.1)
  shells:      E(s) = sum_(m in shell s) sum_f w_f^2 |u_hat_f(m)|^2, u_hat = fftn per field / N^3, s = round(|m|),
               m in {-N/2, ..., N/2 - 1}^3, s > N/2 lumped into N/2, s = 0 .. N/2 (spec 2.1, P6)
  svd:         P7: singular values of the w_f-weighted, |.|_S-normalised update history (m = min(8, k + 1) columns)
  aitken:      P9 (Kuttler and Wall 2008)
  anderson:    P9 AA(m), beta (Walker and Ni 2011), QR of the w_f-weighted dF, oldest column dropped while
               cond(R) > cond_max"""
import math

import numpy as np


def xp_of(a):
    m = type(a).__module__
    if m.startswith("jax") or m.startswith("jaxlib"):
        import jax.numpy as jnp
        return jnp
    return np


def wb(w, x, xp=None):
    """the norm weights broadcast against a state x (fields on axis 0): None -> 1; (nf,) -> (nf, 1, .., 1)"""
    xp = xp or xp_of(x)
    if w is None:
        return 1.0
    a = xp.asarray(w)
    if a.ndim == 1 and getattr(x, "ndim", 1) >= 2 and a.shape[0] == x.shape[0]:
        return a.reshape((a.shape[0],) + (1,) * (x.ndim - 1))
    return a


def inner_S(x, y, w, xp=None):
    xp = xp or xp_of(x)
    b = wb(w, x, xp)
    return float(xp.sum((b * xp.real(x)) * (b * xp.real(y))))


def norm_S(x, w, xp=None):
    return math.sqrt(max(inner_S(x, x, w, xp), 0.0))


def norm_2(x, xp=None):
    xp = xp or xp_of(x)
    r = xp.real(x)
    return float(xp.sqrt(xp.sum(r * r)))


def cos_S(x, y, w, xp=None):
    nx, ny = norm_S(x, w, xp), norm_S(y, w, xp)
    if not (nx > 0 and ny > 0):
        return None
    return inner_S(x, y, w, xp) / (nx * ny)


def h_gain(c, d, w, xp=None):
    """h_k = <c_k, d_k>_S / |d_k|_S^2 (spec 2.1); None when |d_k| = 0"""
    nd2 = inner_S(d, d, w, xp)
    if not nd2 > 0:
        return None
    return inner_S(c, d, w, xp) / nd2


def check_norm_identity(pnorm, x, w, tol, xp=None):
    """|x|_S of this module == the solver's own p.norm(x) to tol (relative): the weights read are the solver's"""
    a, b = norm_S(x, w, xp), float(pnorm(x))
    ok = abs(a - b) <= tol * max(abs(b), 1e-300)
    return ok, a, b


# ------------------------------------------------------------------------------------------------ shells (P6)
def shell_index(N, xp=np):
    """integer shell s = round(|m|) of every mode of an N^3 fftn grid, lumped at N/2 (s = 0 .. N/2)"""
    m = np.fft.fftfreq(N) * N                               # {0, 1, .., N/2-1, -N/2, .., -1}
    mx, my, mz = np.meshgrid(m, m, m, indexing="ij")
    s = np.rint(np.sqrt(mx * mx + my * my + mz * mz)).astype(np.int64)
    s = np.minimum(s, N // 2)
    return xp.asarray(s) if xp is not np else s


def shell_spectrum(x, w, sidx=None, xp=None):
    """E(s), s = 0 .. N/2, of a state x (nf, N, N, N) (a single field (N, N, N) is one field) -> numpy float64 array"""
    xp = xp or xp_of(x)
    a = x if x.ndim == 4 else x[None]
    N = int(a.shape[-1])
    if not (a.shape[-1] == a.shape[-2] == a.shape[-3]):
        raise ValueError("shell_spectrum: a cubic N^3 grid is required, got %s" % (a.shape,))
    if sidx is None:
        sidx = shell_index(N, xp)
    hat = xp.fft.fftn(a, axes=(-3, -2, -1)) / float(N) ** 3
    b = wb(w, a, xp)
    b2 = (b * b) if not isinstance(b, float) else b * b
    p = xp.sum(b2 * (xp.real(hat) ** 2 + xp.imag(hat) ** 2), axis=0)      # sum over fields
    L = N // 2 + 1
    if xp is np:
        E = np.bincount(np.asarray(sidx).ravel(), weights=np.asarray(p, dtype=np.float64).ravel(), minlength=L)
    else:
        E = xp.zeros((L,), dtype=p.dtype).at[sidx.ravel()].add(p.ravel())
    return np.asarray(E, dtype=np.float64)[:L]


# ------------------------------------------------------------------------------------------------ svd (P7)
def history_svd(ds, w, m_max=8, xp=None):
    """P7: H = [d~_(k-m+1), .., d~_k], d~ = d / |d|_S, m = min(m_max, len(ds)); every field multiplied by w_f before
    the SVD -> (m, singular values descending, numpy)"""
    if not ds:
        return 0, np.zeros((0,))
    xp = xp or xp_of(ds[-1])
    use = ds[-m_max:]
    cols = []
    for d in use:
        n = norm_S(d, w, xp)
        b = wb(w, d, xp)
        cols.append(((b * xp.real(d)) / (n if n > 0 else 1.0)).ravel())
    A = xp.stack(cols, axis=1)
    _q, r = xp.linalg.qr(A)                                  # thin QR on the device; the small R on the host
    sv = np.linalg.svd(np.asarray(r, dtype=np.float64), compute_uv=False)
    return len(use), np.sort(sv)[::-1]


# ------------------------------------------------------------------------------------------------ P9 formulas
def aitken_omega(d_prev, d, omega_prev, w, first, clip=(-10.0, 10.0), xp=None):
    """omega_k = -omega_(k-1) <d_(k-1), d_k - d_(k-1)>_S / |d_k - d_(k-1)|_S^2; 1 at the first gated iteration (or
    when d_(k-1) is missing or the difference vanishes); clipped to `clip`"""
    if first or d_prev is None:
        return 1.0
    xp = xp or xp_of(d)
    dd = d - d_prev
    den = inner_S(dd, dd, w, xp)
    if not (den > 0 and math.isfinite(den)):
        return 1.0
    om = -float(omega_prev) * inner_S(d_prev, dd, w, xp) / den
    if not math.isfinite(om):
        return 1.0
    return float(min(max(om, clip[0]), clip[1]))


def anderson(X, F, beta, w, cond_max=1e8, xp=None):
    """AA(m) (Walker and Ni 2011), the last m + 1 iterates X = [u^(k-m), .., u^(k)] and updates F = [d_(k-m), .., d_k]
    (oldest first; F[i] = G(u^(i)) - u^(i), known: no extra f).  dF, dX = column differences; gamma = argmin
    |d_k - dF gamma|_S by QR of the w_f-weighted dF; the oldest column dropped while cond(R) > cond_max.
    u^(k+1) = u^(k) + beta d_k - (dX + beta dF) gamma.  Returns (D_k = u^(k+1) - u^(k), columns used, cond(R) or None,
    work dict {'dot': n_dots, 'axpy': n_axpys} of the vector operations done, for the ledger)."""
    if len(X) != len(F) or not F:
        raise ValueError("anderson: X and F must have the same, non-zero length")
    xp = xp or xp_of(F[-1])
    d = F[-1]
    dF = [F[i + 1] - F[i] for i in range(len(F) - 1)]
    dX = [X[i + 1] - X[i] for i in range(len(X) - 1)]
    work = {"dot": 0, "axpy": 2 * len(dF)}
    cond = None
    gamma = None
    b = wb(w, d, xp)
    while dF:
        A = xp.stack([(b * xp.real(c)).ravel() for c in dF], axis=1)
        q, r = xp.linalg.qr(A)
        m = len(dF)
        work["dot"] += m * (m + 1) // 2                       # Gram-Schmidt / Householder equivalent of the QR
        rh = np.asarray(r, dtype=np.float64)
        sv = np.linalg.svd(rh, compute_uv=False)
        cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")
        if cond <= cond_max:
            rhs = q.T @ (b * xp.real(d)).ravel()
            work["dot"] += m
            gamma = np.linalg.solve(rh, np.asarray(rhs, dtype=np.float64))
            break
        dF, dX = dF[1:], dX[1:]
    if not dF:
        return beta * d, 0, cond, dict(work, axpy=work["axpy"] + 1)
    D = beta * d
    for j, g in enumerate(gamma):
        D = D - float(g) * (dX[j] + beta * dF[j])
        work["axpy"] += 2
    return D, len(dF), cond, work
