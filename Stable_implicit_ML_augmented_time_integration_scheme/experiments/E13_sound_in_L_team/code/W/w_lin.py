"""E13 PART_W: vectorised all-bin linear analysis of a weight set in a uniform moving gas (L = L_ac at rest), and the
weight-family algebra used by the PART_W searches.

Same mathematics as PART_C's c1_linear.py (copied logic, independent implementation, batched over (Mach, bin, y)):
  companion (6x6) of the step on the exact 3x3 Fourier symbols of the 1D discretisation, N = 64, bins k = 1..32,
    lhs = E(X) - n1(X) ZN - nd(X) ZN ZJ,   xi^2 lhs = [P(X) + nn(X) ZN - q(X) dt K] xi + nm(X) ZN
    X = dt Lh, ZN = dt (J - Lh), ZJ = dt J, K = symbol of d/d eps [L_{U+eps d} U] (the L(u_n)U term, PART_C C5);
    with q == 0 the K term vanishes identically.
  chord symbol  A M^-1, A = lhs, M = E(X) (exact preconditioner on Fourier symbols); "inner operator indefinite" when
    min Re eig(A M^-1) <= 0 in some bin.
Symbols are computed once (J from the FD of the 1D f with the linear-weight (upwind-5) or WENO5-Z reconstruction at
amplitude 1e-4, Lh from lac1d.Acoustic, K by rebuilding L at the perturbed state) and cached in
results/W/symbols_N64.npz.

Weight sets: dict with 'n1','nn','nm','nd' (constant term first), optional 'gamma' (default production) and optional
'P5' (x^5 coefficient added to P; default 0).  E = (1 - gamma x)^5, P = degree-4 Taylor polynomial of E e^x (+ P5 x^5).
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E13 = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (os.path.join(E13, "code", "base"), os.path.join(E13, "code", "baseE")):
    if p not in sys.path:
        sys.path.insert(0, p)
RES = os.path.join(E13, "results", "W")
os.makedirs(RES, exist_ok=True)

import ewlib as L  # noqa: E402  (read-only: conditions, Ecoef, Pcoef, weights, rho, pole_and_sign, residual_orders)

G0 = float(L.B.GAMMA_W)
N, NPER = 64, 16
MACHS_ALL = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def s6_of(n_per):
    th = 2 * np.pi / n_per
    return (np.sin(3 * th) - 9 * np.sin(2 * th) + 45 * np.sin(th)) / 30.0


S6 = s6_of(NPER)       # 0.3927: acoustic CFL = y / S6


# ------------------------------------------------------------------------------------------------ weight algebra
def EP(ws):
    g = float(ws.get("gamma", G0))
    E = np.array([math.comb(5, k) * (-g) ** k for k in range(6)])
    P = np.zeros(6)
    P[:5] = L.Pcoef(g)
    P[5] = float(ws.get("P5", 0.0))
    return E, P


def q_coeffs(ws):
    """q(x) = (E - P)/x + n1 + nn + nm (PART_C C5).  Returns coefficients 0..max."""
    E, P = EP(ws)
    d = max(len(ws[k]) for k in ("n1", "nn", "nm"))
    n = max(d, 5)
    q = np.zeros(n)
    q[:5] += (E - P)[1:6]
    for k in ("n1", "nn", "nm"):
        q[:len(ws[k])] += np.asarray(ws[k], float)
    return q


def order_residual(ws):
    """max |A c - b| of the joint 4th-order conditions (ewlib.conditions) for this set."""
    g = float(ws.get("gamma", G0))
    deg = max(len(ws[k]) for k in ("n1", "nn", "nm", "nd")) - 1
    c = pack(ws, deg)
    A, b = L.conditions(g, deg)
    return float(np.max(np.abs(A @ c - b)))


def pack(ws, deg):
    Lp = deg + 1
    c = np.zeros(4 * Lp)
    for i, k in enumerate(("n1", "nn", "nm", "nd")):
        v = np.asarray(ws[k], float)
        assert len(v) <= Lp
        c[i * Lp:i * Lp + len(v)] = v
    return c


def unpack(c, deg, gamma=None, P5=0.0, name="custom"):
    Lp = deg + 1
    ws = {k: [float(x) for x in c[i * Lp:(i + 1) * Lp]] for i, k in enumerate(("n1", "nn", "nm", "nd"))}
    ws["gamma"] = float(G0 if gamma is None else gamma)
    ws["P5"] = float(P5)
    ws["name"] = name
    return ws


def assert_set(ws, need_q0=True, tol=1e-12):
    """Machine check (binding in PART_W): joint order conditions hold, and q == 0 if required."""
    r = order_residual(ws)
    assert r < tol, ("order conditions violated", ws.get("name"), r)
    if need_q0:
        q = q_coeffs(ws)
        assert np.max(np.abs(q)) < 1e-12, ("q != 0", ws.get("name"), q.tolist())
    return r


PROD_MAXDEG = (5, 4, 4, 5)    # production e8_formulas: F8 sums k < 5 (P, nn, nm <= x^4), Lhs8/A8 k < 6 (n1, nd <= x^5)


def assert_prod_compatible(ws):
    """Machine check: a set marched with the production step formulas must not carry terms F8/Lhs8 drop silently."""
    for k, dmax in zip(("n1", "nn", "nm", "nd"), PROD_MAXDEG):
        v = np.asarray(ws[k], float)
        assert np.all(np.abs(v[dmax + 1:]) < 1e-15), ("production formulas would truncate", k, len(v))
    assert abs(float(ws.get("P5", 0.0))) < 1e-300, "production F8 truncates P at x^4 (P5 != 0)"


class FamilyQ0:
    """Affine space of numerator vectors c (deg) satisfying the joint 4th-order conditions AND q == 0.
    Rows added to ewlib.conditions: for k = 4..deg, n1_k + nn_k + nm_k = (P - E)_{k+1}  (P5 enters the k = 4 row).
    Free dimension = 4(deg+1) - 10 - (deg - 3)."""
    def __init__(self, deg, q0=True, scale=None, degs=None):
        self.deg, self.q0, self.scale = deg, q0, scale   # scale s: null-space basis orthonormal in c_k / s^k
        self.degs = degs or (deg, deg, deg, deg)          # per-numerator degree (n1, nn, nm, nd); higher coeffs = 0

    def basis(self, g, P5=0.0):
        A, b = L.conditions(g, self.deg)
        Lp = self.deg + 1
        if self.q0:
            E = L.Ecoef(g)
            for k in range(4, self.deg + 1):
                r = np.zeros(4 * Lp)
                for i in range(3):
                    r[i * Lp + k] = 1.0
                Pk1 = P5 if k + 1 == 5 else 0.0
                A = np.vstack([A, r]); b = np.append(b, Pk1 - (E[k + 1] if k + 1 < len(E) else 0.0))
        for i, di in enumerate(self.degs):
            for k in range(di + 1, Lp):
                r = np.zeros(4 * Lp); r[i * Lp + k] = 1.0
                A = np.vstack([A, r]); b = np.append(b, 0.0)
        c0 = L.optionB(self.deg)
        cp = c0 + np.linalg.lstsq(A, b - A @ c0, rcond=None)[0]
        assert np.max(np.abs(A @ cp - b)) < 1e-12, "family empty (inconsistent constraints)"
        D = np.ones(4 * Lp) if self.scale is None else np.tile(float(self.scale) ** np.arange(Lp), 4)
        _, sv, Vt = np.linalg.svd(A * D[None, :])
        assert np.min(sv) > 1e-12, "dependent conditions"
        Nb = D[:, None] * Vt[len(sv):].T
        assert np.max(np.abs(A @ Nb)) < 1e-12
        return cp, Nb, A, b


# ------------------------------------------------------------------------------------------------ symbols
def build_symbols(machs=MACHS_ALL, fn=None):
    import euler1d as EU
    import lac1d as LA
    fn = fn or os.path.join(RES, "symbols_N64_v2.npz")   # v2: Nyquist bin fixed (v1 moved to superseded/)
    if os.path.exists(fn):
        d = np.load(fn)
        if list(d["machs"]) == list(machs):
            return {k: d[k] for k in d.files}
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    nm, nk = len(machs), N // 2
    Jl = np.zeros((nm, nk, 3, 3), complex); Jw = np.zeros_like(Jl); Lh = np.zeros_like(Jl); K = np.zeros_like(Jl)
    amp, eps = 1e-4, 1e-6
    for im, Ma in enumerate(machs):
        U0 = EU.cons(np.ones(N), Ma * np.ones(N), 0.6 * np.ones(N))
        r0, u0, p0 = EU.prim(U0)
        op0 = LA.Acoustic(LA.Background(r0, u0, p0, dx))
        L0U = op0.L(U0)
        fl0, fw0 = EU.f_euler(U0, dx, EU.linear5_left), EU.f_euler(U0, dx, EU.weno5z_left)
        for ik, kb in enumerate(range(1, nk + 1)):
            # Nyquist bin (kb = N/2): cos(2 pi kb x) is identically 0 on cell centres, so use sin there (the alternating
            # mode).  PART_C's symbols use cos for every bin, so their k = N/2 symbol is 0 (mode not analysed).
            cosk = np.sin(2 * np.pi * kb * x) if 2 * kb == N else np.cos(2 * np.pi * kb * x)
            den = np.fft.fft(cosk)[kb]
            assert abs(den) > 1.0
            for j in range(3):
                e = np.zeros((3, N)); e[j] = cosk
                Jl[im, ik, :, j] = np.fft.fft((EU.f_euler(U0 + amp * e, dx, EU.linear5_left) - fl0) / amp, axis=1)[:, kb] / den
                Jw[im, ik, :, j] = np.fft.fft((EU.f_euler(U0 + amp * e, dx, EU.weno5z_left) - fw0) / amp, axis=1)[:, kb] / den
                Lh[im, ik, :, j] = np.fft.fft(op0.L(e), axis=1)[:, kb] / den
                r, u, p = EU.prim(U0 + eps * e)
                op = LA.Acoustic(LA.Background(r, u, p, dx))
                K[im, ik, :, j] = np.fft.fft((op.L(U0) - L0U) / eps, axis=1)[:, kb] / den
    out = {"machs": np.array(machs), "Jl": Jl, "Jw": Jw, "Lh": Lh, "K": K}
    np.savez(fn, **out)
    return out


def pm_batch(cs, X):
    I = np.eye(3)
    acc = np.broadcast_to(cs[-1] * I, X.shape).astype(complex)
    for c in cs[-2::-1]:
        acc = acc @ X + c * I
    return acc


def allbin(ws, sym, ys, mach_idx=None, recon="Jl", withK=True, want_mu=True):
    """rho[m, y] = max over bins of the companion spectral radius; kb[m, y] its bin (1-based);
    mu[m, y] = min over bins of Re eig(A M^-1)."""
    E, P = EP(ws)
    mi = list(range(len(sym["machs"]))) if mach_idx is None else list(mach_idx)
    J = sym[recon][mi]                    # (m, k, 3, 3)
    Lh = sym["Lh"][mi]
    K = sym["K"][mi]
    ys = np.asarray(ys, float)
    dts = ys / S6 / N                     # dt = y / s6 * dx, dx = 1/N
    dt = dts[None, None, :, None, None]
    X = dt * Lh[:, :, None]
    ZN = dt * (J - Lh)[:, :, None]
    ZJ = dt * J[:, :, None]
    Em = pm_batch(list(E), X)
    lhs = Em - pm_batch(ws["n1"], X) @ ZN - pm_batch(ws["nd"], X) @ ZN @ ZJ
    r1 = pm_batch(list(P), X) + pm_batch(ws["nn"], X) @ ZN
    q = q_coeffs(ws)
    if withK and np.max(np.abs(q)) > 1e-14:
        r1 = r1 - pm_batch(list(q), X) @ (dt * K[:, :, None])
    r2 = pm_batch(ws["nm"], X) @ ZN
    A1 = np.linalg.solve(lhs, r1)
    A2 = np.linalg.solve(lhs, r2)
    sh = A1.shape[:-2]
    C = np.zeros(sh + (6, 6), complex)
    C[..., :3, :3] = A1
    C[..., :3, 3:] = A2
    C[..., 3:, :3] = np.eye(3)
    ev = np.abs(np.linalg.eigvals(C)).max(-1)        # (m, k, y)
    rho = ev.max(1)
    kb = ev.argmax(1) + 1
    out = {"rho": rho, "kb": kb}
    if want_mu:
        AM = lhs @ np.linalg.inv(Em)
        mu = np.linalg.eigvals(AM).real.min(-1)      # (m, k, y)
        out["mu"] = mu.min(1)
        out["kmu"] = mu.argmin(1) + 1
    return out


def limits(ws, sym, ys, mach_idx=None, recon="Jl", withK=True, tol=1e-9):
    """First y (on the grid) with rho > 1 + tol (any bin) and with mu <= 0 (any bin), per Mach."""
    o = allbin(ws, sym, ys, mach_idx, recon, withK)
    res = []
    for i in range(o["rho"].shape[0]):
        br = np.nonzero(o["rho"][i] > 1 + tol)[0]
        bm = np.nonzero(o["mu"][i] <= 0)[0]
        res.append({"y_rho": float(ys[br[0]]) if br.size else None, "y_mu": float(ys[bm[0]]) if bm.size else None,
                    "kb_rho": int(o["kb"][i, br[0]]) if br.size else None})
    return res, o


YS_STD = np.round(np.concatenate([np.arange(0.1, 4.0, 0.1), np.arange(4.0, 12.01, 0.25), np.arange(12.5, 25.01, 0.5)]), 4)


def load_set(path_or_name):
    """'B', 'relaxed', or a JSON path with n1, nn, nm, nd (+gamma, P5) at top level or under 'coeffs'/'best_coeffs'."""
    if path_or_name == "B":
        W = L.B.W
        return {"n1": list(W.WNP1), "nn": list(W.WN), "nm": list(W.WNM1), "nd": list(W.WD), "gamma": G0, "P5": 0.0, "name": "B"}
    if path_or_name == "relaxed":
        d = json.load(open(os.path.join(E13, "code", "base", "partE_res", "partE_b4_4_0.json")))["coeffs"]
        return dict({k: list(d[k]) for k in ("n1", "nn", "nm", "nd")}, gamma=G0, P5=0.0, name="relaxed")
    d = json.load(open(path_or_name))
    for key in ("coeffs", "best_coeffs"):
        if key in d and isinstance(d[key], dict):
            src = d[key]
            break
    else:
        src = d
    ws = {k: list(map(float, src[k])) for k in ("n1", "nn", "nm", "nd")}
    ws["gamma"] = float(d.get("gamma", src.get("gamma", G0)))
    ws["P5"] = float(d.get("P5", src.get("P5", 0.0)))
    ws["name"] = d.get("name", os.path.basename(path_or_name).replace(".json", ""))
    return ws


def dump(name, obj):
    import time
    p = os.path.join(RES, name)
    tmp = p + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    for a in range(20):
        try:
            os.replace(tmp, p)
            return p
        except PermissionError:
            time.sleep(0.5 * (a + 1))
    raise PermissionError(p)
