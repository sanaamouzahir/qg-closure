"""ts_spec.py -- the matrix-free eigen-estimates of the 3-D spectral diagnostic (Part I theory checks spec of 28 Dec 2026,
Part B, B2).  Pure python + numpy for the small host matrices; the vectors are whatever array type the operator takes
(jax.numpy on the job, numpy in the unit tests).  No jax import here.

Operators are REAL linear maps A(v) -> A v on real vectors.  Complex vectors (Ritz vectors of a complex pair) are carried
as (re, im) pairs of real vectors, so a real operator is applied to each part (A y = A re + i A im): nothing complex
ever enters the production f or L.

  power_ritz2(A, v0, dot, maxit, tol)   power iteration v_(k+1) = A v_k / |A v_k|.  The estimate at each iteration is
        the Rayleigh-Ritz extraction on the last two iterates span{v_(k-1), v_k} (a 2 x 2 projected matrix, no extra
        operator application): it returns the dominant eigenvalue whether it is real or one of a complex-conjugate
        pair (plain power iteration oscillates on a pair).  Residual = |A y - theta y| / (|theta| |y|) of that Ritz
        pair, computed from vectors already formed.  Converged when the relative residual <= tol (after min_it
        iterations); otherwise the last estimate is returned with converged False and its residual -- never a guess.
  arnoldi(A, v0, m, dot)   m-step Arnoldi, modified Gram-Schmidt applied twice (DGKS-style full reorthogonalisation);
        Ritz values = eig(H_m); residual of Ritz pair i = h_(m+1,m) |e_m^T s_i| (|s_i| = 1), relative = / |theta_i|.
        An invariant subspace (h_(j+1,j) <= 1e-13 |column|) ends it early (recorded, residuals then 0).
  ritz_vector(V, s)        (re, im) of V s.
  rayleigh(Aop, re, im, dot)   v* A v / v* v for v = re + i im and a REAL operator A, in the inner product dot.

Every operator application is counted by the caller's Counted wrapper (counts reported next to every estimate)."""
import math

import numpy as np


class Counted:
    """a real linear operator with an application counter"""

    def __init__(self, fn, name):
        self.fn, self.name, self.n = fn, name, 0

    def __call__(self, v):
        self.n += 1
        return self.fn(v)


def _nrm(dot, x):
    return math.sqrt(max(float(dot(x, x)), 0.0))


def _dominant_2x2(H):
    """eigenpair of a real 2 x 2 matrix with the largest modulus; eigenvector normalised to unit length (complex)"""
    w, S = np.linalg.eig(np.asarray(H, dtype=float))
    i = int(np.argmax(np.abs(w)))
    s = S[:, i].astype(complex)
    s = s / np.linalg.norm(s)
    return complex(w[i]), s


def power_ritz2(A, v0, dot, maxit, tol, min_it=10, keep_every=10):
    """power iteration with the 2-vector Rayleigh-Ritz estimate (module docstring).  Returns a dict:
    rho, theta_re, theta_im, iters (iterations), matvecs, relres, converged, s_last (= |A v_(k-1)| of the plain power
    method), history [(k, rho_k, relres_k), every keep_every-th], y_re / y_im (the dominant Ritz vector, |y| = 1)"""
    n0 = _nrm(dot, v0)
    if not n0 > 0.0:
        raise ValueError("power_ritz2: zero start vector")
    w0 = v0 * (1.0 / n0)
    z = A(w0)
    mv = 1
    s1 = _nrm(dot, z)
    if s1 == 0.0:
        return dict(rho=0.0, theta_re=0.0, theta_im=0.0, iters=0, matvecs=mv, relres=0.0, converged=True, s_last=0.0,
                    history=[], y_re=w0, y_im=0.0 * w0, note="A v0 = 0")
    w1 = z * (1.0 / s1)
    hist = []
    out = None
    for k in range(1, int(maxit) + 1):
        z = A(w1)
        mv += 1
        s2 = _nrm(dot, z)
        c = float(dot(w0, w1))
        r = w1 - c * w0
        n2 = _nrm(dot, r)
        Aq1 = s1 * w1                                         # A w0 = s1 w1
        if n2 <= 1e-13:                                       # w1 parallel to w0: 1-D Rayleigh quotient
            th = complex(float(dot(w0, Aq1)))
            Yre, Yim = w0, 0.0 * w0
            Rre, Rim = Aq1 - th.real * w0, 0.0 * w0
        else:
            q2 = r * (1.0 / n2)
            Aq2 = (z - c * Aq1) * (1.0 / n2)                  # A q2 = (A w1 - c A w0) / n2
            H = [[float(dot(w0, Aq1)), float(dot(w0, Aq2))], [float(dot(q2, Aq1)), float(dot(q2, Aq2))]]
            th, s = _dominant_2x2(H)
            a, b = s.real, s.imag
            Yre = a[0] * w0 + a[1] * q2
            Yim = b[0] * w0 + b[1] * q2
            AYre = a[0] * Aq1 + a[1] * Aq2
            AYim = b[0] * Aq1 + b[1] * Aq2
            Rre = AYre - (th.real * Yre - th.imag * Yim)
            Rim = AYim - (th.imag * Yre + th.real * Yim)
        res = math.sqrt(_nrm(dot, Rre) ** 2 + _nrm(dot, Rim) ** 2)
        rho = abs(th)
        rel = res / rho if rho > 0.0 else float("inf")
        if k % keep_every == 0 or k == 1:
            hist.append((k, rho, rel))
        out = dict(rho=rho, theta_re=th.real, theta_im=th.imag, iters=k, matvecs=mv, relres=rel, converged=False,
                   s_last=s2, y_re=Yre, y_im=Yim)
        if k >= min_it and rel <= tol:
            out["converged"] = True
            break
        if s2 == 0.0:
            out["note"] = "A v_k = 0 at iteration %d" % k
            break
        w0, w1, s1 = w1, z * (1.0 / s2), s2
    out["history"] = hist
    out["tol"] = float(tol)
    out["maxit"] = int(maxit)
    return out


def arnoldi(A, v0, m, dot, breakdown_tol=1e-13):
    """m-step Arnoldi (module docstring).  Returns dict: m (requested), m_eff, breakdown, H ((m_eff+1) x m_eff numpy),
    ritz (complex numpy), S (unit eigenvectors of H_m_eff, columns), res, relres (numpy), V (list of m_eff basis vectors),
    matvecs"""
    n0 = _nrm(dot, v0)
    if not n0 > 0.0:
        raise ValueError("arnoldi: zero start vector")
    V = [v0 * (1.0 / n0)]
    H = np.zeros((int(m) + 1, int(m)))
    m_eff, brk, mv = int(m), False, 0
    for j in range(int(m)):
        w = A(V[j])
        mv += 1
        for _ in range(2):                                    # MGS, twice
            for i in range(j + 1):
                h = float(dot(V[i], w))
                H[i, j] += h
                w = w - h * V[i]
        hn = _nrm(dot, w)
        H[j + 1, j] = hn
        if hn <= breakdown_tol * max(np.linalg.norm(H[: j + 1, j]), 1e-300):
            m_eff, brk = j + 1, True
            break
        if j + 1 < int(m):
            V.append(w * (1.0 / hn))
    Hm = H[:m_eff, :m_eff]
    theta, S = np.linalg.eig(Hm)
    S = S.astype(complex)
    for i in range(S.shape[1]):
        S[:, i] = S[:, i] / np.linalg.norm(S[:, i])
    beta = 0.0 if brk else float(H[m_eff, m_eff - 1])
    res = np.abs(beta * S[m_eff - 1, :])
    relres = np.where(np.abs(theta) > 0, res / np.maximum(np.abs(theta), 1e-300), np.inf)
    return dict(m=int(m), m_eff=m_eff, breakdown=brk, H=H[: m_eff + 1, :m_eff], ritz=theta, S=S, res=res,
                relres=relres, V=V[:m_eff], matvecs=mv)


def ritz_vector(V, s):
    """(re, im) of sum_i s_i V_i"""
    re = float(s[0].real) * V[0]
    im = float(s[0].imag) * V[0]
    for i in range(1, len(V)):
        re = re + float(s[i].real) * V[i]
        im = im + float(s[i].imag) * V[i]
    return re, im


def rayleigh(Aop, re, im, dot):
    """v* A v / v* v, v = re + i im, A real (two applications when im is not identically zero)"""
    Are = Aop(re)
    nim = _nrm(dot, im)
    if nim == 0.0:
        num = complex(float(dot(re, Are)))
        den = float(dot(re, re))
    else:
        Aim = Aop(im)
        num = complex(float(dot(re, Are)) + float(dot(im, Aim)), float(dot(re, Aim)) - float(dot(im, Are)))
        den = float(dot(re, re)) + float(dot(im, im))
    return num / den


def pick_oscillatory(ritz, k=5):
    """indices of the k Ritz values with the largest imaginary part, one per conjugate pair (Im > 0; a real Ritz value
    only if fewer than k pairs exist), sorted by Im descending"""
    idx = [i for i in range(len(ritz)) if ritz[i].imag > 0.0]
    idx.sort(key=lambda i: -ritz[i].imag)
    if len(idx) < k:
        rest = [i for i in range(len(ritz)) if ritz[i].imag == 0.0]
        rest.sort(key=lambda i: -abs(ritz[i]))
        idx += rest[: k - len(idx)]
    return idx[:k]


def summarize_arnoldi(ar):
    """the extremes of the Ritz values with their residuals: largest Im (Im > 0 member), largest Re, largest modulus"""
    th, rr = ar["ritz"], ar["relres"]
    i_im = int(np.argmax(th.imag))
    i_re = int(np.argmax(th.real))
    i_ab = int(np.argmax(np.abs(th)))
    return dict(m=ar["m"], m_eff=ar["m_eff"], breakdown=ar["breakdown"], matvecs=ar["matvecs"],
                max_im=dict(re=float(th[i_im].real), im=float(th[i_im].imag), relres=float(rr[i_im]),
                            res=float(ar["res"][i_im])),
                max_re=dict(re=float(th[i_re].real), im=float(th[i_re].imag), relres=float(rr[i_re]),
                            res=float(ar["res"][i_re])),
                max_abs=dict(re=float(th[i_ab].real), im=float(th[i_ab].imag), abs=float(abs(th[i_ab])),
                             relres=float(rr[i_ab]), res=float(ar["res"][i_ab])),
                ritz=[[float(t.real), float(t.imag), float(r)] for t, r in zip(th, rr)])
