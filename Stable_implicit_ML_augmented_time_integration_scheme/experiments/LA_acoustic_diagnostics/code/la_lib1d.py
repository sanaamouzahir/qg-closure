"""L-A5 1D library: dense truth for M^-1 A with M = heat-only (E(X), the exact T-form block), the product
E(X) mu0(B_P) (B_P heat-consistent at rest, E28 F1 'hc' = E29 AcRest 'c6'), and the per-mode exact inverse at the mean
state F^-1 Ahat(Ubar, k) F.  Everything float64 / complex128, no clipping.

Imports READ-ONLY: E28 e28_precond (states, start_pair, Step28 [Jdense/Ldense/first_residual/norm], lac_coeffs,
lac_matrix, GCRO), e28_weights (WeightSet), E13 euler1dh (via e28_precond.EH).  Nothing outside this study is written.

Operators at a step (u_n, dt):
  J  = dense Jacobian of the linear-weight f (Euler + heat) at u_n, 4th-order central FD columns (h = 1e-3 relative)
  L  = exact heat Jacobian at u_n (dense, from HeatJac);  X = dt L;  K = dt (J - L)  (= dt x Euler Jacobian)
  A  = E(X) - EW_{n+1}(X) K - EW_d(X) K (X + K)          (= e28 Step28.Adense algebra)
  M_H = E(X)                                             (T-form heat block with exact inner solves = E(X)^-1 exactly)
  M_P = E(X) mu0(B_P), mu0(z) = 1 - W_{n+1}(0) z - W_d(0) z^2,  M_P^-1 = mu0^-1 E^-1  (heat first, as F1 / E29 'AC')
  M_F = F^-1 Ahat(k) F,  Ahat(k) = q_E(xh) - q_W1(xh) Kh - q_Wd(xh) Kh (xh + Kh) at the uniform mean state Ubar
        (rho, u, p spatial means).  Two symbol variants:
          'code' : Kh, xh = exact Fourier symbols of the code's own J, L linearised at the uniform Ubar (FD columns)
          'roe'  : the spec appendix's analytic symbol (s6 / d6 with the Roe |A|, rank-one heat row)
"""
import json
import math
import os
import sys

import numpy as np
import scipy.linalg as sla

HERE = os.path.dirname(os.path.abspath(__file__))
LA_DIR = os.path.dirname(HERE)
EXP = os.path.dirname(LA_DIR)
E28C = os.path.join(EXP, "E28_acoustic_factor_F123", "code")
sys.path.insert(0, E28C)
import e28_precond as P  # noqa: E402  (read-only)
import e28_weights as EW  # noqa: E402  (read-only)

EH = P.EH
LAc = P.LA
GAM, RG, CV = EH.GAM, EH.RGAS, EH.CV
SETS = os.path.join(EXP, "E27_order4_recovery", "results", "O1", "sets")
RES = os.path.join(LA_DIR, "results")


def weights(name):
    return EW.WeightSet.from_json(os.path.join(SETS, name + ".json"))


# ================================================================================================== states
def _state(name, U, dx, kap0, desc, moving):
    import problems as PB  # noqa  (E13, on sys.path via e28_precond)
    h_ac, h_heat, h_rk3, lm = PB.steps(U, dx, kap0)
    return {"name": name, "desc": desc, "N": U.shape[1], "dx": dx, "U0": U, "kap0": kap0, "smax": PB.smax(U),
            "h_ac": h_ac, "h_heat": h_heat, "h_rk3": h_rk3, "lambda_heat_max": lm, "moving": moving,
            "tau_in": 3e-3 if moving else 3e-2}


def s6(th):
    return (45 * np.sin(th) - 9 * np.sin(2 * th) + np.sin(3 * th)) / 30.0


def d6(th):
    return 2.0 / 15.0 * (1 - np.cos(th)) ** 3


def sigma2(th, dx):
    """discrete -d^2/dx^2 symbol of the code's heat stencil (Lk = kf * G / dx^2)."""
    G = -(np.sin(th / 2) / 6.0) * (27 * np.sin(th / 2) - np.sin(1.5 * th))
    return -G / dx ** 2


def theta_crit(cfl, B=2.0):
    """theta* with cfl * s6(theta*) = B on the rising branch (None if cfl * max s6 < B)."""
    th = np.linspace(1e-6, np.pi, 200001)
    v = cfl * s6(th)
    i = np.argmax(v >= B)
    return None if v[i] < B else float(th[i])


def ratio_xB(kap_bar, rho_bar, csp, dx, th):
    """|x_k| / |B_k| at a mode theta (dt-free): kappa sigma2 / (rho c_v) over (c+|u|) s6 / dx."""
    return float(kap_bar * sigma2(th, dx) / (rho_bar * CV) / (csp * s6(th) / dx))


def kap0_for_ratio(rho, u, p, dx, target, cfl=2.0):
    """kap0 (kappa = kap0 T^3) giving |x_k|/|B_k| = target at the critical mode (|B_k| = 2) at the given CFL, using
    the mean state (rho, u, p constants)."""
    T = p / (RG * rho)
    csp = abs(u) + math.sqrt(GAM * p / rho)
    th = theta_crit(cfl)
    r1 = ratio_xB(T ** 3, rho, csp, dx, th)
    return target / r1


def build(name, N=128):
    """States: E28's wave_rest_h30 / wave_m03_h30; new ones:
      wave_rest_r5            heated wave at rest, kap0 such that |x_k|/|B_k| = 5 at CFL 2 (the 128^3 stiffness ratio)
      unif_m03_h30 / unif_m03_r5   uniform gas rho=1, u=0.3, p=0.6 (no wave), kap0 of wave_m03_h30 / ratio 5 (control)
      tvar<K>_r5              isobaric temperature ripple with kappa varying K x across the domain (T ratio K^(1/3)),
                              + the E28 wave, kap0 of wave_rest_r5 (one change: the ripple amplitude)
      uvar<A>_r5              velocity ripple u = A c sin(2 pi x), A in {0.10, 0.35} + the wave, kap0 of wave_rest_r5
      tvar27uvar035_r5        both ripples (declared combination, after the single changes)
      the same names with suffix _h30 use the kap0 of wave_rest_h30 instead"""
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    if name in ("wave_rest_h30", "wave_m03_h30", "wave_rest_h0", "wave_m03_h0"):
        return P.build_state(name, N)
    k = 2 * np.pi * (N // 32)
    ph = np.cos(k * x)
    a = 1e-2
    k5 = kap0_for_ratio(1.0, 0.0, 0.6, dx, 5.0)
    if name == "wave_rest_r5":
        U = EH.cons(1.0 + a * ph, a * ph, 0.6 + a * ph)
        return _state(name, U, dx, k5, "heated wave at rest, |x_k|/|B_k| = 5 at CFL 2 (128^3 stiffness ratio)", False)
    if name == "wave_m03_r5":
        U = EH.cons(1.0 + a * ph, 0.3 + a * ph, 0.6 + a * ph)
        return _state(name, U, dx, kap0_for_ratio(1.0, 0.3, 0.6, dx, 5.0),
                      "heated Mach-0.3 wave, |x_k|/|B_k| = 5 at CFL 2 (128^3 stiffness ratio)", True)
    if name.startswith("unif_m03"):
        kap = P.build_state("wave_m03_h30", N)["kap0"] if name.endswith("h30") else kap0_for_ratio(1.0, 0.3, 0.6, dx, 5.0)
        U = EH.cons(np.ones(N), 0.3 * np.ones(N), 0.6 * np.ones(N))
        return _state(name, U, dx, kap, "uniform gas rho=1 u=0.3 p=0.6, no wave (exactness control)", True)
    if name.startswith("tvar") or name.startswith("uvar"):
        Kr, A = 1.0, 0.0
        if name.startswith("tvar"):
            Kr = float(name[4:].split("_")[0].split("uvar")[0])
        if "uvar" in name:
            s_ = name.split("uvar")[1].split("_")[0]
            A = float("0." + s_[1:]) if s_.startswith("0") else float(s_)
        Tr = Kr ** (1.0 / 3.0)
        aT = (Tr - 1) / (Tr + 1)                       # T = T0 (1 + aT sin), Tmax/Tmin = Tr
        T0 = 0.6 / (RG * 1.0)
        T = T0 * (1 + aT * np.sin(2 * np.pi * x))
        rho = 0.6 / (RG * T)
        c = np.sqrt(GAM * 0.6 / rho)
        u = A * c * np.sin(2 * np.pi * x)
        U = EH.cons(rho * (1 + a * ph), u + a * ph, 0.6 + a * ph)
        kb = k5 if name.endswith("_r5") else P.build_state("wave_rest_h30", N)["kap0"]
        return _state(name, U, dx, kb, "T ripple (kappa x%g), u ripple %g c, + wave; kap0 of %s" %
                      (Kr, A, "wave_rest_r5" if name.endswith("_r5") else "wave_rest_h30"), A > 0)
    raise ValueError(name)


def mean_state(U):
    rho, u, p = EH.prim(U)
    return float(rho.mean()), float(u.mean()), float(p.mean())


def state_info(st, cfls=(1, 2, 4, 8)):
    rb, ub, pb = mean_state(st["U0"])
    Tb = pb / (RG * rb)
    cb = math.sqrt(GAM * pb / rb)
    kb = st["kap0"] * Tb ** 3
    out = {"name": st["name"], "desc": st["desc"], "kap0": st["kap0"], "mean": [rb, ub, pb], "T_bar": Tb,
           "kappa_bar": kb, "c_bar": cb, "smax": st["smax"], "h_rk3": st["h_rk3"], "lambda_heat_max": st["lambda_heat_max"]}
    rho, u, p = EH.prim(st["U0"])
    T = p / (RG * rho)
    out["kappa_ratio"] = float((T.max() / T.min()) ** 3)
    out["u_over_c_max"] = float(np.max(np.abs(u) / np.sqrt(GAM * p / rho)))
    out["per_cfl"] = {}
    for cfl in cfls:
        th = theta_crit(cfl)
        dt = cfl * st["dx"] / st["smax"]
        d = {"dt": dt, "x_max_heat": dt * st["lambda_heat_max"]}
        if th is not None:
            d.update({"theta_crit": th, "k_crit": th * st["N"] / (2 * np.pi),
                      "ratio_xB": ratio_xB(kb, rb, cb + abs(ub), st["dx"], th),
                      "x_crit": dt * kb * sigma2(th, st["dx"]) / (rb * CV)})
        out["per_cfl"][str(cfl)] = d
    return out


# ================================================================================================== dense operators
def jdense_hi(un, dx, kap0, rel=1e-3):
    """Dense J of f_lin at un by 4th-order central FD columns, h = rel * (1 + |un|_inf) (scale-aware)."""
    n = un.size
    h = rel * (1.0 + np.max(np.abs(un)))
    Jm = np.zeros((n, n))
    f = lambda v: P.f_lin(v, dx, kap0)  # noqa
    for j in range(n):
        d = np.zeros(n)
        d[j] = h
        dd = d.reshape(un.shape)
        Jm[:, j] = ((-f(un + 2 * dd) + 8 * f(un + dd) - 8 * f(un - dd) + f(un - 2 * dd)) / (12 * h)).ravel()
    return Jm


def ldense(un, dx, kap0):
    n = un.size
    if kap0 == 0:
        return np.zeros((n, n))
    hj = EH.HeatJac(un, dx, kap0)
    return P.dense_op(hj.apply, n, un.shape)


def qmat(cs, X):
    return EW.polymat_asc(cs, X, np.eye(X.shape[0], dtype=X.dtype))


def chord(ws, X, K):
    I = np.eye(X.shape[0], dtype=np.result_type(X, K))
    E, W1, Wd = (EW.polymat_asc(c, X, I) for c in (ws.E, ws.Wnp1, ws.Wd))
    return E - W1 @ K - Wd @ K @ (X + K)


def mu0(ws, B):
    I = np.eye(B.shape[0], dtype=B.dtype)
    return I - ws.a1 * B + ws.a2 * (B @ B)


def bp_dense(un, dt, dx, kap0):
    hj = EH.HeatJac(un, dx, kap0) if kap0 > 0 else EH.HeatJac(un, dx, 1e-3)
    co = P.lac_coeffs(un, dt, dx, kap0, hj.kf, "hc")
    return (dt * P.lac_matrix(un, dx, co)).toarray(), float(np.mean(co["w"]))


# ================================================================================================== per-mode symbols
def circ_symbol(Mx, N, nf=3):
    """Block symbol (N, nf, nf) of a block-circulant dense matrix from its columns at index 0 of each field."""
    S = np.zeros((N, nf, nf), complex)
    for b in range(nf):
        col = Mx[:, b * N]
        for a in range(nf):
            S[:, a, b] = np.fft.fft(col[a * N:(a + 1) * N])
    return S


def circ_dense(S):
    """Dense real matrix of v -> ifft(S fft v) (block)."""
    N, nf, _ = S.shape
    n = N * nf
    M = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        V = np.fft.fft(e.reshape(nf, N), axis=1)
        Z = np.einsum("kab,bk->ak", S, V)
        M[:, j] = np.real(np.fft.ifft(Z, axis=1)).ravel()
    return M


def sym_poly(cs, Xh):
    """q(Xh) per mode, Xh (N, n, n)."""
    I = np.broadcast_to(np.eye(Xh.shape[1]), Xh.shape).astype(complex)
    acc = cs[-1] * I
    for c in cs[-2::-1]:
        acc = Xh @ acc + c * I
    return acc


def sym_chord(ws, Xh, Kh):
    E, W1, Wd = (sym_poly(c, Xh) for c in (ws.E, ws.Wnp1, ws.Wd))
    return E - W1 @ Kh - Wd @ Kh @ (Xh + Kh)


def code_symbols(Ubar_prims, N, dx, kap0, dt):
    """Exact Fourier symbols (N, 3, 3) of K = dt J_Euler and X = dt L of the code at the uniform state Ubar."""
    rb, ub, pb = Ubar_prims
    Ub = EH.cons(np.full(N, rb), np.full(N, ub), np.full(N, pb))
    J = jdense_hi(Ub, dx, kap0)
    L = ldense(Ub, dx, kap0)
    return circ_symbol(dt * (J - L), N), circ_symbol(dt * L, N), Ub, J, L


def euler_jac(rho, u, p):
    E = p / (GAM - 1) + 0.5 * rho * u * u
    H = (E + p) / rho
    g = GAM
    return np.array([[0.0, 1.0, 0.0],
                     [0.5 * (g - 3) * u * u, (3 - g) * u, g - 1],
                     [u * (0.5 * (g - 1) * u * u - H), H - (g - 1) * u * u, g * u]])


def roe_symbols(Ubar_prims, N, dx, kap0, dt):
    """Spec-appendix analytic symbols: Kh = -dt [i s6/dx A + d6/dx |A|]; Xh = e_E l^T, l = lam (u^2/2 - c_v T, -u, 1)."""
    rb, ub, pb = Ubar_prims
    A = euler_jac(rb, ub, pb)
    lam_, V = np.linalg.eig(A)
    absA = np.real(V @ np.diag(np.abs(lam_)) @ np.linalg.inv(V))
    th = 2 * np.pi * np.fft.fftfreq(N)
    Kh = -dt * (1j * s6(th)[:, None, None] / dx * A[None] + d6(th)[:, None, None] / dx * absA[None])
    Tb = pb / (RG * rb)
    kb = kap0 * Tb ** 3
    lam = -dt * kb * sigma2(th, dx) / (rb * CV)
    l = np.array([0.5 * ub * ub - CV * Tb, -ub, 1.0])
    Xh = np.zeros((N, 3, 3), complex)
    Xh[:, 2, :] = lam[:, None] * l[None, :]
    return Kh, Xh, lam


# ================================================================================================== spectra / bands
NBAND = 8


def band_of_k(kabs, kmax):
    """eight bands of |k| in 0..kmax: band j = (kmax j/8, kmax (j+1)/8], k = 0 in band 0."""
    b = np.ceil(np.asarray(kabs) * NBAND / kmax).astype(int) - 1
    return np.clip(b, 0, NBAND - 1)


def band_edges(kmax):
    return [(int(math.floor(kmax * j / NBAND)) + (1 if j else 0), int(math.floor(kmax * (j + 1) / NBAND))) for j in range(NBAND)]


def band_energy(vec, N, w=None, nf=3):
    """Fourier-band energy fractions of a (complex) eigenvector (nf*N), per-field FFT, optional scaling w (nf,1)."""
    V = vec.reshape(nf, N)
    if w is not None:
        V = V * w
    Vh = np.fft.fft(V, axis=1)
    e = np.sum(np.abs(Vh) ** 2, axis=0)
    kabs = np.abs(np.fft.fftfreq(N) * N)
    bands = band_of_k(kabs, N // 2)
    out = np.array([e[bands == j].sum() for j in range(NBAND)])
    return out / out.sum()


def spec_stats(lam):
    lam = np.asarray(lam)
    return {"minRe": float(lam.real.min()), "maxRe": float(lam.real.max()), "maxabs": float(np.abs(lam).max()),
            "minabs": float(np.abs(lam).min()), "nReNeg": int(np.sum(lam.real < 0)), "n": int(lam.size),
            "maxImag": float(np.abs(lam.imag).max())}


def gcro_count(Ad, Minv, b, w, tol, cap=100, tc="monitor", restart=10):
    """Production GCRO(10) port on dense operators in the step's scaled variables.  Ad, Minv dense (physical)."""
    W = w.ravel() if w.size > 3 else np.repeat(w.ravel(), Ad.shape[0] // w.size)
    As = lambda z: (W * (Ad @ (z.ravel() / W))).reshape(z.shape)  # noqa
    Ms = lambda v: (W * (Minv @ (v.ravel() / W))).reshape(v.shape)  # noqa
    sol = P.GCRO(As, Ms, restart, tol, cap, 400, true_check=tc)
    bs = b * w
    d, r, rec = sol.solve(bs, P.Kept())
    true_rel = float(np.linalg.norm(bs - As(d)) / np.linalg.norm(bs))
    return {"its": rec["its"], "status": rec["status"], "true_rel": true_rel, "false_claims": rec.get("false_claims", 0),
            "true_restarts": rec.get("true_restarts", 0), "final_rel": rec["final_rel"]}


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, complex):
        return [o.real, o.imag]
    return o


# ================================================================================================== spec v2 bands
# Bands by acoustic stiffness |B_k| = dt (c+|u|)_max |k|, |k| the Euclidean discrete wavenumber (exact, theta/dx per
# direction; spec v2 section 2).  Predicted critical bands: [2,3) and [3,4) (indices 3, 4).
B_EDGES = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, np.inf])
B_LABELS = ["[0,0.5)", "[0.5,1)", "[1,2)", "[2,3)", "[3,4)", "[4,6)", "[6,8)", "[8,inf)"]
PRED_B = (3, 4)


def band_of_B(B):
    return np.clip(np.searchsorted(B_EDGES, np.asarray(B), side="right") - 1, 0, 7)


def band_energy_B(vec, bands_k, w=None, nf=3):
    """Energy fractions per |B| band of an eigenvector (nf*N), per-field FFT; bands_k = band index of each FFT mode."""
    N = bands_k.size
    V = vec.reshape(nf, N)
    if w is not None:
        V = V * w
    e = np.sum(np.abs(np.fft.fft(V, axis=1)) ** 2, axis=0)
    out = np.array([e[bands_k == j].sum() for j in range(8)])
    return out / out.sum()
