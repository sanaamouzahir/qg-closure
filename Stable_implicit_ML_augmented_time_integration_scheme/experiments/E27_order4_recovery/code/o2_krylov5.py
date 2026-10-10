"""E27 lane O2: exact phi-weights of the QUARTIC N data (N_{n-1}, N_n, Ndot_n, N_{n+1}, Ndot_{n+1}) applied by Krylov
(e27_krylov.phi_comb, unmultiplied form, as A4's 'kex').  The equation of the step:
    u - dt W1(X) N(u) - dt^2 Wd(X) Ndot(u) = e^X u_n + dt Wn(X) N_n + dt Wm(X) N_{n-1} + dt^2 Wdn(X) Ndot_n
with W = sum_{k=0..4} c_k k! phi_{k+1}(X) for the quartic basis (same construction as o2_h5.py, which carries the
laptop machine check).  Ndot_n = J(u_n) f_n - L f_n by a CENTRAL FD product (2 f per step, declared: accuracy test; in
production it would be the previous step's stored slope product).  ndot_n(st) is called once per step (cached on st)."""
import math

import numpy as np

import e27_krylov as K


def _quartic_basis():
    A = np.array([[1, -1, 1, -1, 1], [1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [1, 1, 1, 1, 1], [0, 1, 2, 3, 4]], dtype=float)
    out = {}
    for name, i in (("Wnm1", 0), ("Wn", 1), ("Wdn", 2), ("Wnp1", 3), ("Wd", 4)):
        rhs = np.zeros(5)
        rhs[i] = 1.0
        out[name] = tuple(float(x) for x in np.linalg.solve(A, rhs))
    return out


QB = _quartic_basis()
THETA = {"t": 1.0}     # blend THETA * quartic + (1 - THETA) * production cubic (cubic Hermite, no Ndot_n); 0.7 = stable


def _cubic_padded():
    A = np.array([[1, -1, 1, -1], [1, 0, 0, 0], [1, 1, 1, 1], [0, 1, 2, 3]], dtype=float)
    out = {"Wdn": (0.0,) * 5}
    for name, rhs in (("Wnm1", (1, 0, 0, 0)), ("Wn", (0, 1, 0, 0)), ("Wnp1", (0, 0, 1, 0)), ("Wd", (0, 0, 0, 1))):
        out[name] = tuple(float(x) for x in np.linalg.solve(A, np.array(rhs, dtype=float))) + (0.0,)
    return out


CB5 = _cubic_padded()


def comb5(terms):
    ws = [None] * 5
    th = THETA["t"]
    for a, name, v in terms:
        c = [th * q + (1.0 - th) * r for q, r in zip(QB[name], CB5[name])]
        for j in range(1, 6):
            co = a * c[j - 1] * math.factorial(j - 1)
            if co != 0.0 and v is not None:
                ws[j - 1] = co * v if ws[j - 1] is None else ws[j - 1] + co * v
    return ws


def ndot_n(st):
    """Ndot at u_n: J(u_n) f_n - L f_n, central FD product with the production epsilon rule (2 f, counted)."""
    if getattr(st, "_o2_ndn", None) is None:
        import e8_scheme as SC
        fn, un = st.fn, st.un
        nv = SC.f_(SC._n2(fn))
        e = K_EPS() * (1.0 + st.unl2) / nv
        jf = (st.fcat(un + e * fn, "res_slope") - st.fcat(un - e * fn, "res_slope")) / (2.0 * e)
        st._o2_ndn = jf - st.L(fn)
    return st._o2_ndn


def K_EPS():
    import e8_step
    return float(e8_step.EPS_C)


def make_forms_h5(cur_st, scale_fn):
    """F8 / Lhs8 / A8 with the e8_formulas signatures, quartic exact weights, unmultiplied form."""
    sc = lambda: scale_fn() if scale_fn is not None else None

    def F8x(L, dt, un, Nn, Nn1):
        st = cur_st()
        ws = comb5([(dt, "Wn", Nn), (dt, "Wnm1", Nn1), (dt ** 2, "Wdn", ndot_n(st))])
        return K.phi_comb(L, dt, un, ws, scale=sc())

    def Lhs8x(L, dt, u, Nu, Ndu):
        ws = comb5([(-dt, "Wnp1", Nu), (-dt ** 2, "Wd", Ndu)])
        return u + K.phi_comb(L, dt, None, ws, scale=sc(), like=u)

    def A8x(L, dt, v, Jv, JJv):
        h1 = Jv - L(v)
        h2 = JJv - L(Jv)
        ws = comb5([(-dt, "Wnp1", h1), (-dt ** 2, "Wd", h2)])
        return v + K.phi_comb(L, dt, None, ws, scale=sc(), like=v)
    return F8x, Lhs8x, A8x
