"""E5e outer solvers (F6): restarted flexible GCR(m) and GCRO-DR(m, k) (Parks, de Sturler, Mackey, Johnson, Maiti,
SIAM J. Sci. Comput. 28 (2006) 1651-1674, Algorithm 1 with right preconditioning folded into the operator).
Imports jax -> Slurm only.  Vectors are jax arrays; small matrices are numpy (host).  True residual ||b - A x|| / ||b||
is recomputed at every cycle end and decides convergence (E5 convention; never the recursive estimate alone).
"""
import time

import numpy as np
import jax
import jax.numpy as jnp

_dot = jax.jit(lambda a, b: jnp.vdot(a, b))
_axpy = jax.jit(lambda a, x, y: a * x + y)
_norm = jax.jit(lambda x: jnp.sqrt(jnp.vdot(x, x)))


def _f(x):
    return float(np.asarray(x))


def _comb(vecs, coef):
    out = jnp.zeros_like(vecs[0])
    for v, c in zip(vecs, coef):
        out = out + float(c) * v
    return out


def gcr(apply, precond, b, restart=10, tol=1e-8, maxiter=3000, wall_limit_s=1800.0, x0=None):
    """Flexible GCR(m): u_j = M^-1 r_j, c_j = A u_j orthonormalised (MGS) against the cycle's c_i, x += (c_j, r) u_j."""
    t0 = time.perf_counter()
    bn = _f(_norm(b))
    x = jnp.zeros_like(b) if x0 is None else x0
    r = b if x0 is None else b - apply(x)
    its, apps, pre, cycles = 0, (0 if x0 is None else 1), 0, 0
    status, hist, trues = None, [], []
    while True:
        cycles += 1
        U, Cv = [], []
        for _ in range(int(restart)):
            if its >= maxiter:
                status = "not_converged"
                break
            if time.perf_counter() - t0 > wall_limit_s:
                status = "wall_limit"
                break
            u = precond(r)
            pre += 1
            c = apply(u)
            apps += 1
            for ui, ci in zip(U, Cv):
                beta = _f(_dot(ci, c))
                c = _axpy(-beta, ci, c)
                u = _axpy(-beta, ui, u)
            nc = _f(_norm(c))
            if not np.isfinite(nc) or nc == 0.0:
                status = "nonfinite" if not np.isfinite(nc) else "not_converged"
                break
            c = c / nc
            u = u / nc
            alpha = _f(_dot(c, r))
            x = _axpy(alpha, u, x)
            r = _axpy(-alpha, c, r)
            U.append(u)
            Cv.append(c)
            its += 1
            est = _f(_norm(r)) / bn
            hist.append(est)
            if est <= tol:
                break
        if status in ("nonfinite", "wall_limit"):
            break
        rt = b - apply(x)
        apps += 1
        tr = _f(_norm(rt)) / bn
        trues.append([its, tr])
        r = rt
        if tr <= tol:
            status = "ok"
            break
        if status == "not_converged" or its >= maxiter:
            status = "not_converged"
            break
    return x, {"status": status, "its": its, "cycles": cycles, "n_operator_applications": apps,
               "n_precond_applications": pre, "history": hist, "true_residuals": trues,
               "true_final_residual": trues[-1][1] if trues else None, "total_wall_s": time.perf_counter() - t0,
               "stored_vectors": 2 * int(restart)}


class Recycle:
    """GCRO-DR recycle space carried between systems: U (k vectors).  C = A U is recomputed for each new system."""

    def __init__(self, k):
        self.k = int(k)
        self.U = None


def _harmonic(G, W_plus_gram, k):
    """k harmonic Ritz vectors: generalized eigenproblem G^H G z = theta G^H Wp^H W z with the smallest |theta|.
    Here W_plus_gram = Wp^H W (the cross-Gram); returns P (cols x k), real part (real problems)."""
    import scipy.linalg as sla
    A_ = G.conj().T @ G
    B_ = G.conj().T @ W_plus_gram
    w, Z = sla.eig(A_, B_)
    w = np.where(np.isfinite(w), w, np.inf)
    idx = np.argsort(np.abs(w))[:k]
    P = Z[:, idx]
    # real problems: take a real basis of the span (pairs -> real and imaginary parts)
    Pr = []
    for j in range(P.shape[1]):
        v = P[:, j]
        if np.abs(v.imag).max() > 1e-12 * np.abs(v).max():
            Pr.append(v.real)
            Pr.append(v.imag)
        else:
            Pr.append(v.real)
    Pr = np.array(Pr[:k]).T
    q, _ = np.linalg.qr(Pr)
    return q


def gcrodr(apply, b, m=10, k=2, tol=1e-8, maxiter=3000, wall_limit_s=1800.0, recycle=None, x0=None):
    """GCRO-DR(m, k) on A x = b (apply = the right-preconditioned operator A M^-1; the caller maps x back).
    recycle: Recycle object (updated in place for the next system)."""
    t0 = time.perf_counter()
    bn = _f(_norm(b))
    x = jnp.zeros_like(b) if x0 is None else x0
    r = b if x0 is None else b - apply(x)
    apps = 0 if x0 is None else 1
    its, cycles = 0, 0
    hist, trues = [], []
    status = None
    C = Ut = None
    if recycle is not None and recycle.U is not None:
        Cc = [apply(u) for u in recycle.U]
        apps += len(Cc)
        # thin QR of C~ (MGS), U <- U R^-1
        Rm = np.zeros((len(Cc), len(Cc)))
        Q = []
        for j, c in enumerate(Cc):
            for i, q in enumerate(Q):
                Rm[i, j] = _f(_dot(q, c))
                c = _axpy(-Rm[i, j], q, c)
            Rm[j, j] = _f(_norm(c))
            Q.append(c / Rm[j, j])
        Rinv = np.linalg.inv(Rm)
        C = Q
        Ut = [_comb(recycle.U, Rinv[:, j]) for j in range(len(Q))]
        coef = [_f(_dot(c, r)) for c in C]
        x = x + _comb(Ut, coef)
        r = r - _comb(C, coef)
    kk = 0 if C is None else len(C)
    while True:
        cycles += 1
        rn = _f(_norm(r))
        if rn / bn <= tol:
            rt = b - apply(x)
            apps += 1
            tr = _f(_norm(rt)) / bn
            trues.append([its, tr])
            if tr <= tol:
                status = "ok"
                break
            r = rt
            rn = _f(_norm(r))
        if its >= maxiter:
            status = "not_converged"
            break
        if time.perf_counter() - t0 > wall_limit_s:
            status = "wall_limit"
            break
        ma = m - kk                                            # Arnoldi steps in the complement of range(C)
        V = [r / rn]
        H = np.zeros((ma + 1, ma))
        B = np.zeros((kk, ma))
        j_done = 0
        for j in range(ma):
            w = apply(V[j])
            apps += 1
            for i in range(kk):
                B[i, j] = _f(_dot(C[i], w))
                w = _axpy(-B[i, j], C[i], w)
            for i in range(j + 1):
                H[i, j] = _f(_dot(V[i], w))
                w = _axpy(-H[i, j], V[i], w)
            H[j + 1, j] = _f(_norm(w))
            its += 1
            j_done = j + 1
            if H[j + 1, j] == 0.0 or not np.isfinite(H[j + 1, j]):
                break
            V.append(w / H[j + 1, j])
        ma = j_done
        H = H[:ma + 1, :ma]
        B = B[:, :ma]
        if kk > 0:
            dn = np.array([1.0 / _f(_norm(u)) for u in Ut])
            Uts = [u * d for u, d in zip(Ut, dn)]
            G = np.zeros((kk + ma + 1, kk + ma))
            G[:kk, :kk] = np.diag(dn)
            G[:kk, kk:] = B
            G[kk:, kk:] = H
            W = Uts + V[:ma]
            Wp = C + V[:ma + 1]
        else:
            G = H
            W = V[:ma]
            Wp = V[:ma + 1]
        rhs = np.array([_f(_dot(w, r)) for w in Wp])
        y, *_ = np.linalg.lstsq(G, rhs, rcond=None)
        x = x + _comb(W, y)
        r = r - _comb(Wp, G @ y)
        est = _f(_norm(r)) / bn
        hist.append(est)
        # new recycle space: harmonic Ritz vectors of the cycle (k of them)
        knew = min(k, G.shape[1])
        if knew > 0:
            gram = np.array([[_f(_dot(wp, w_)) for w_ in W] for wp in Wp])
            P = _harmonic(G, gram, knew)
            Unew = [_comb(W, P[:, j]) for j in range(P.shape[1])]
            Cnew = [_comb(Wp, (G @ P)[:, j]) for j in range(P.shape[1])]
            Rm = np.zeros((len(Cnew), len(Cnew)))
            Q = []
            for j, c in enumerate(Cnew):
                for i, q in enumerate(Q):
                    Rm[i, j] = _f(_dot(q, c))
                    c = _axpy(-Rm[i, j], q, c)
                Rm[j, j] = _f(_norm(c))
                Q.append(c / Rm[j, j])
            Rinv = np.linalg.inv(Rm)
            C = Q
            Ut = [_comb(Unew, Rinv[:, j]) for j in range(len(Q))]
            kk = len(C)
    if recycle is not None and Ut is not None:
        recycle.U = Ut
    return x, {"status": status, "its": its, "cycles": cycles, "n_operator_applications": apps,
               "history": hist, "true_residuals": trues, "true_final_residual": trues[-1][1] if trues else None,
               "total_wall_s": time.perf_counter() - t0, "recycled": kk,
               "stored_vectors": (m - kk + 1) + 2 * kk + (kk if recycle is not None else 0)}
