"""E27 A4: exact phi-weights applied by a Krylov approximation of matrix functions of X = dt L (backend-agnostic: the
vectors may be numpy or jax arrays; only +, *, scalar products and the operator are used; small dense work on the host).

    phi_comb(Lop, dt, v0, ws)  =  e^X v0 + sum_{k=1}^{p} phi_k(X) w_k,      ws = [w_1, ..., w_p]  (None = 0)
computed as the top block of exp(At) [v0; e_p] with the augmented matrix (Al-Mohy & Higham 2011, Thm 2.1)
    At = [[X, W], [0, J]],  W = [w_p, ..., w_1],  J = the p x p upper shift,
by Arnoldi on At (scaled inner product <a, b> = sum (w a)(w b) + a_p . b_p) with time stepping (Expokit / Sidje 1998):
exp(At) b = prod exp(tau_i At) b, each substep with a Krylov space of dimension m <= M_MAX (default 60), the substep
tau chosen so that the a-posteriori error estimate (Saad 1992)  err = beta h_{m+1,m} tau |e_m^T phi_1(tau H_m) e_1|
is <= TOL * tau * |result| (TOL = 1e-10 relative).  Happy breakdown handled (exact in the space).
Weights of the implicit-slope step (cubic Hermite basis, a1_exact_weights.py):
    W_X(X) = sum_k c_{X,k} k! phi_{k+1}(X),  c = HB[X] (monomial coefficients of the Hermite basis in s)
so  sum_X a_X W_X(X) v_X = sum_{j=1}^{4} phi_j(X) [sum_X a_X c_{X,j-1} (j-1)! v_X].
Exact-weight forms of the three production functions (same signatures as e8_formulas F8 / Lhs8 / A8; the
E-multiplied structure is kept, E applied by Horner):
    F8x  = E(X) [ e^X u_n + dt Wn N_n + dt Wm N_{n-1} ]
    Lhs8x= E(X) [ u - dt W1 N(u) - dt^2 Wd Ndot(u) ]
    A8x  = E(X) [ v - dt W1 h1 - dt^2 Wd h2 ],  h1 = J v - L v,  h2 = J J v - L J v
Counters in STATS: calls, L applications, substeps, max m, max estimate.
"""
import math

import numpy as np
import scipy.linalg as sla

TOL = 1e-10
M_MAX = 60
M_MIN = 10
def _hermite_basis():
    """Monomial coefficients (s^0..s^3) of the cubic Hermite basis on s = -1 (N_{n-1}), 0 (N_n), 1 (N_{n+1}) and the
    slope at s = 1 (dt Ndot_{n+1}); identical construction to e27_step1d / a1_exact_weights (test_krylov.py checks)."""
    A = np.array([[1, -1, 1, -1], [1, 0, 0, 0], [1, 1, 1, 1], [0, 1, 2, 3]], dtype=float)
    out = {}
    for name, rhs in (("Wnm1", (1, 0, 0, 0)), ("Wn", (0, 1, 0, 0)), ("Wnp1", (0, 0, 1, 0)), ("Wd", (0, 0, 0, 1))):
        out[name] = tuple(float(x) for x in np.linalg.solve(A, np.array(rhs, dtype=float)))
    return out


HB = _hermite_basis()
STATS = {"calls": 0, "L": 0, "substeps": 0, "m_max": 0, "est_max_rel": 0.0, "breakdowns": 0}
ECO = None   # set by install(): E coefficients (constant first)


def _phi1(T):
    n = T.shape[0]
    Z = np.zeros((n + 1, n + 1))
    Z[:n, :n] = T
    Z[n - 1, n] = 1.0          # [[T, e_m], [0, 0]] -> top-right block = phi_1(T) e_m; we need e_m^T phi_1(T) e_1
    return Z


def _comb_ws(terms):
    """terms = [(a_X, name, v_X)] -> ws = [w_1..w_4], w_j = sum a_X c_{X,j-1} (j-1)! v_X (None where all zero)."""
    ws = [None] * 4
    for a, name, v in terms:
        c = HB[name]
        for j in range(1, 5):
            co = a * c[j - 1] * math.factorial(j - 1)
            if co != 0.0 and v is not None:
                ws[j - 1] = co * v if ws[j - 1] is None else ws[j - 1] + co * v
    return ws


def phi_comb(Lop, dt, v0, ws, scale=None, tol=TOL, m_max=M_MAX, like=None):
    """e^{dt L} v0 + sum_k phi_k(dt L) w_k.  v0 may be None (= 0).  scale = per-entry weights of the inner product."""
    STATS["calls"] += 1
    ws = list(ws)
    p = len(ws)
    ref = like if like is not None else next(x for x in [v0] + ws if x is not None)
    zero = 0.0 * ref
    ws = [zero if x is None else x for x in ws]
    sc = 1.0 if scale is None else scale

    def ip(a, b):
        return float(((a[0] * sc) * (b[0] * sc)).sum()) + float(np.dot(a[1], b[1]))

    def op(x):
        xs, xp = x
        STATS["L"] += 1
        y = dt * Lop(xs)
        for k in range(p):                       # W = [w_p, ..., w_1]: column k (0-based) is w_{p-k}
            if xp[k] != 0.0:
                y = y + xp[k] * ws[p - 1 - k]
        yp = np.zeros(p)
        yp[:-1] = xp[1:]                         # J = upper shift
        return (y, yp)

    def lin(cs, V):
        acc_s = None
        acc_p = np.zeros(p)
        for c, v in zip(cs, V):
            if c != 0.0:
                acc_s = c * v[0] if acc_s is None else acc_s + c * v[0]
                acc_p = acc_p + c * v[1]
        return ((zero if acc_s is None else acc_s), acc_p)

    ep = np.zeros(p); ep[-1] = 1.0
    b = ((zero if v0 is None else v0), ep)
    t, T = 0.0, 1.0
    tau = 1.0
    nsub = 0
    while t < T * (1 - 1e-14):
        beta = math.sqrt(ip(b, b))
        if beta == 0.0:
            break
        V = [(b[0] * (1.0 / beta), b[1] / beta)]
        H = np.zeros((m_max + 1, m_max))
        mm = m_max
        hb = False
        for j in range(m_max):
            w = op(V[j])
            for i in range(j + 1):                # modified Gram-Schmidt (twice for robustness)
                hij = ip(V[i], w)
                H[i, j] += hij
                w = (w[0] - hij * V[i][0], w[1] - hij * V[i][1])
            for i in range(j + 1):
                hij = ip(V[i], w)
                H[i, j] += hij
                w = (w[0] - hij * V[i][0], w[1] - hij * V[i][1])
            hn = math.sqrt(max(ip(w, w), 0.0))
            H[j + 1, j] = hn
            if hn <= 1e-14 * beta * max(1.0, abs(H[: j + 2, : j + 1]).max()):
                mm = j + 1
                hb = True
                STATS["breakdowns"] += 1
                break
            V.append((w[0] * (1.0 / hn), w[1] / hn))
            if j + 1 >= M_MIN and j + 1 < m_max:
                # early exit if the full remaining interval is already accurate with this space
                Hm = H[: j + 1, : j + 1]
                rem = T - t
                y = sla.expm(rem * Hm)[:, 0]
                Z = sla.expm(np.block([[rem * Hm, np.eye(j + 1)[:, [0]]], [np.zeros((1, j + 2))]]))
                ph1 = Z[j, j + 1]                 # e_m^T phi_1(rem H) e_1
                est = beta * hn * rem * abs(ph1)
                if est <= tol * max(beta * np.linalg.norm(y), 1e-300) * 0.5:
                    mm = j + 1
                    break
        Hm = H[:mm, :mm]
        rem = T - t
        if hb:
            tau = rem
        else:
            hn = H[mm, mm - 1]
            tau = min(rem, tau * 2.0 if nsub else rem)
            for _ in range(60):
                y = sla.expm(tau * Hm)[:, 0]
                Z = sla.expm(np.block([[tau * Hm, np.eye(mm)[:, [0]]], [np.zeros((1, mm + 1))]]))
                est = beta * hn * tau * abs(Z[mm - 1, mm])
                if est <= tol * tau * max(beta * np.linalg.norm(y), 1e-300):
                    break
                tau *= 0.5
            else:
                raise RuntimeError("Krylov phi: step size underflow")
            STATS["est_max_rel"] = max(STATS["est_max_rel"], est / max(beta * np.linalg.norm(y), 1e-300))
        y = beta * sla.expm(tau * Hm)[:, 0]
        b = lin(list(y), V[:mm])
        t += tau
        nsub += 1
        STATS["m_max"] = max(STATS["m_max"], mm)
    STATS["substeps"] += nsub
    return b[0]


def horner(Lop, dt, cs, v):
    acc = cs[-1] * v
    for c in cs[-2::-1]:
        acc = c * v + dt * Lop(acc)
    return acc


def make_exact_forms(ECO_, scale_fn=None, unmultiplied=False):
    """Exact-weight F8 / Lhs8 / A8 with the e8_formulas signatures.  scale_fn() -> current inner-product weights.
    unmultiplied=True: the equation divided by E (no Horner with E; the caller's preconditioner applies E first)."""
    def sc():
        return scale_fn() if scale_fn is not None else None

    def E(L, dt, v):
        return v if unmultiplied else horner(L, dt, ECO_, v)

    def F8x(L, dt, un, Nn, Nn1):
        ws = _comb_ws([(dt, "Wn", Nn), (dt, "Wnm1", Nn1)])
        return E(L, dt, phi_comb(L, dt, un, ws, scale=sc()))

    def Lhs8x(L, dt, u, Nu, Ndu):
        ws = _comb_ws([(-dt, "Wnp1", Nu), (-dt ** 2, "Wd", Ndu)])
        return E(L, dt, u + phi_comb(L, dt, None, ws, scale=sc(), like=u))

    def A8x(L, dt, v, Jv, JJv):
        h1 = Jv - L(v)
        h2 = JJv - L(Jv)
        ws = _comb_ws([(-dt, "Wnp1", h1), (-dt ** 2, "Wd", h2)])
        return E(L, dt, v + phi_comb(L, dt, None, ws, scale=sc(), like=v))

    return F8x, Lhs8x, A8x


# ------------------------------------------------------------------------------------------------ general functions
def _pvm(cs, Hm):
    n = Hm.shape[0]
    acc = cs[-1] * np.eye(n)
    for c in cs[-2::-1]:
        acc = acc @ Hm + c * np.eye(n)
    return acc


def fun_apply(Lop, dt, v, fHs, scale=None, tol=TOL, m_max=120, like=None):
    """[g(X) v for g in fHs], X = dt L, by ONE Arnoldi space (scaled inner product); fHs = callables Hm -> g(Hm) (dense).
    Adaptive m: estimate = |c_m - c_{m-4}| / |c_m| in the coefficient space (the Krylov approximations of every g are
    compared), stop when <= tol (or happy breakdown).  For bounded rational g on a moderate spectrum."""
    STATS["calls"] += 1
    sc = 1.0 if scale is None else scale
    ref = like if like is not None else v

    def ip(a, b):
        return float(((a * sc) * (b * sc)).sum())
    beta = math.sqrt(ip(v, v))
    if beta == 0.0:
        return [0.0 * ref for _ in fHs]
    V = [v * (1.0 / beta)]
    H = np.zeros((m_max + 1, m_max))
    prev = None
    cs = None
    mm = None
    for j in range(m_max):
        STATS["L"] += 1
        w = dt * Lop(V[j])
        for _ in range(2):
            for i in range(j + 1):
                hij = ip(V[i], w)
                H[i, j] += hij
                w = w - hij * V[i]
        hn = math.sqrt(max(ip(w, w), 0.0))
        H[j + 1, j] = hn
        brk = hn <= 1e-14 * beta * max(1.0, abs(H[: j + 2, : j + 1]).max())
        m = j + 1
        if brk or m % 4 == 0 or m == m_max:
            Hm = H[:m, :m]
            cs = [beta * g(Hm)[:, 0] for g in fHs]
            if brk:
                mm = m
                STATS["breakdowns"] += 1
                break
            if prev is not None:
                est = max(np.linalg.norm(c - np.pad(q, (0, m - len(q)))) / max(np.linalg.norm(c), 1e-300)
                          for c, q in zip(cs, prev))
                STATS["est_max_rel"] = max(STATS["est_max_rel"], est) if est <= tol else STATS["est_max_rel"]
                if est <= tol:
                    mm = m
                    break
            prev = cs
        V.append(w * (1.0 / hn))
    if mm is None:
        raise RuntimeError("fun_apply: not converged at m = %d" % m_max)
    STATS["m_max"] = max(STATS["m_max"], mm)
    out = []
    for c in cs:
        acc = None
        for ci, vi in zip(c, V[:mm]):
            acc = ci * vi if acc is None else acc + ci * vi
        out.append(acc)
    return out


def rational_fns(W8):
    """Dense-matrix versions of the running rational weights divided by E: R = P/E, W_X = (E W_X)/E."""
    def mk(num):
        return lambda Hm: np.linalg.solve(_pvm(list(W8.ECO), Hm), _pvm(list(num), Hm))
    return {"PE": mk(W8.PCO), "Wnp1": mk(W8.WNP1), "Wn": mk(W8.WN), "Wnm1": mk(W8.WNM1), "Wd": mk(W8.WD)}


def make_rational_u_forms(W8, scale_fn=None):
    """Running weights in the UNMULTIPLIED form through Krylov (the 3D isolating arm for the form change):
        F8u = R u_n + dt Wn N_n + dt Wm N_{n-1},  Lhs8u = u - dt W1 N - dt^2 Wd Ndot,  A8u = v - dt W1 h1 - dt^2 Wd h2."""
    fn = rational_fns(W8)

    def sc():
        return scale_fn() if scale_fn is not None else None

    def F8u(L, dt, un, Nn, Nn1):
        a, = fun_apply(L, dt, un, [fn["PE"]], scale=sc())
        b, = fun_apply(L, dt, Nn, [fn["Wn"]], scale=sc(), like=un)
        c, = fun_apply(L, dt, Nn1, [fn["Wnm1"]], scale=sc(), like=un)
        return a + dt * b + dt * c

    def Lhs8u(L, dt, u, Nu, Ndu):
        a, = fun_apply(L, dt, Nu, [fn["Wnp1"]], scale=sc(), like=u)
        b, = fun_apply(L, dt, Ndu, [fn["Wd"]], scale=sc(), like=u)
        return u - dt * a - dt ** 2 * b

    def A8u(L, dt, v, Jv, JJv):
        h1 = Jv - L(v)
        h2 = JJv - L(Jv)
        a, = fun_apply(L, dt, h1, [fn["Wnp1"]], scale=sc(), like=v)
        b, = fun_apply(L, dt, h2, [fn["Wd"]], scale=sc(), like=v)
        return v - dt * a - dt ** 2 * b

    return F8u, Lhs8u, A8u
