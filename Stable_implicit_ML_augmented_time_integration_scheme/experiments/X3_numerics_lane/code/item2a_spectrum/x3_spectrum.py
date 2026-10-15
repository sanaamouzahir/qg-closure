"""X3 item 2(a): spectrum of dt L on the heater states (spec X3 v1 section 4.1).  numpy / scipy twin (JAX blocked on the
laptop); the GPU twin of the operator is x3_spectrum_gpu.py (matrix-free jax.jvp of the production heat residual).

L = exact Jacobian of the heat term at u_n (kappa' included).  Only the energy row is nonzero, so
spec(L) = spec(L_EE) U {0},  L_EE w = K(w / D),  D = rho c_v,
K y = H'(T)[y] = sum_a d-_a( kf_a G4_a y  +  kp_a (F_a y) (G4_a T) ) / dx_a        (independent rewrite of the jvp of
H(T) = Lk(kappa_faces(T), T), E8/code/e6_core.py:144-174), with
  F_a y  = (-y_{i-1} + 9 y_i + 9 y_{i+1} - y_{i+2}) / 16       (face temperature, face i+1/2)
  G4_a y = ( y_{i-1} - 27 y_i + 27 y_{i+1} - y_{i+2}) / (24 dx) (face gradient)
  kf = kappa(Tf), kp = kappa'(Tf), Tf = F T, with the production clamp: Tf <= 0 -> Tf := clamp (then kp := 0).
  d-_a g = g_i - g_{i-1} (flux difference).
The kp term is first order (advection-like with velocity ~ -kp G4 T) plus a reaction part; it makes L_EE non-normal and
its spectrum complex.  Computed: ARPACK Ritz values (which = LM, LR, LI), the local frozen-coefficient symbol bound, and
for each M on the H1 ladder the image dt*lambda: max |arg(-dt lambda)|, max |P/E(dt lambda)| for pe_pfloor (and the
refit pe_x3r when present), and whether any dt lambda falls where |P/E| > 1.
Validation: (V1) jvp vs complex step of H on the state; (V2) ARPACK on a constant-coefficient operator of the same
stencil family whose spectrum is known in closed form (Fourier symbol), LM / LR / LI extremes to 1e-10 rel.
Usage: python x3_spectrum.py [--state H1_128] [--restrict 1|2]   -> results/spectrum_<state>_r<restrict>.json
RAM: 128^3 float64 vector 16.8 MB; ncv 60 Arnoldi basis ~1.0 GB (+ ~0.3 GB fields) -> run --restrict 2 (64^3,
~0.2 GB) when free RAM < 2.5 GB; the 128^3 run only with > 2.5 GB free.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs

HERE = os.path.dirname(os.path.abspath(__file__))
X3 = os.path.dirname(os.path.dirname(HERE))
EXP = os.path.dirname(X3)
OUT = os.path.join(HERE, "results")
STATES = {
    "H1_128": os.path.join(EXP, "E35_robustness_cost_arms", "data", "exp", "cost_step_count_run_stats", "states",
                           "H1_128"),
    "HOTCOND_64": os.path.join(EXP, "E35_robustness_cost_arms", "data", "exp", "trackD_states", "HOTCOND_64"),
}
SETS = {"pe_pfloor": os.path.join(EXP, "E27_order4_recovery", "results", "O1", "sets", "pe_pfloor.json"),
        "pe_x3r": os.path.join(X3, "code", "item23_refit", "sets", "pe_x3r.json")}
# H1_128 h_RK3 from the runner entry E31/results/R/entries/ONE__H1_128__x10__ts100.json (row.unit.h_rk3)
H1_ENTRY = os.path.join(EXP, "E31_lock_scheme", "results", "R", "entries", "ONE__H1_128__x10__ts100.json")
M_LADDER = (10, 50, 450, 1000, 2600)
LADDERS = {"H1_128": M_LADDER, "HOTCOND_64": (50, 100, 200, 500, 1000, 2000, 3000)}   # HOT_64 ladder: E31 CASES31
H_RK3 = {"H1_128": lambda: float(json.load(open(H1_ENTRY))["row"]["unit"]["h_rk3"]),
         "HOTCOND_64": lambda: float(json.load(open(os.path.join(STATES["HOTCOND_64"], "output", "state.json")))["h_RK3"])}
WEDGE_DEG = 80.0
DENSE_ZERO = 1e-12         # |lambda| below DENSE_ZERO * |lambda|max: treated as 0 (no angle)
PFLOOR_ALPHA_DEG = 88.83   # A(alpha) of pe_pfloor (lead section 1): |P/E| <= 1 on |arg(-z)| <= 88.83 deg
CLAMP = float(np.finfo(np.float64).eps)    # production clamp = jaxfluids precision eps (float64) / EPS fallback
CS_H = 1e-30                               # complex-step size (relative to |T| ~ O(1))
V1_TOL = 1e-12                             # jvp vs complex step, rel (complex step has no subtraction error)
V2_TOL = 1e-9                              # ARPACK vs closed-form extremes, rel to |lambda|_max
ARPACK_TOL = 1e-10
# (k, ncv) per ARPACK mode.  LR needs the larger subspace: with (8, 40) on the 24^3 known operator ARPACK reports
# 'converged' Ritz values that miss the true rightmost eigenvalue (0) by 11 (|lambda|max ~ 2000): V2 is run with
# exactly these parameters so the production call is validated as used.
ARPACK_PAR = {"LM": (16, 40), "LR": (24, 60), "LI": (16, 40)}
ARPACK_MAXIT = {"LM": 5000, "LR": 1500, "LI": 5000}   # restart caps; on no-convergence the CONVERGED subset is kept
                                                     # and labelled (LR converges slowly: eigenvalues cluster near 0)


# ---------------------------------------------------------------------------------------------------- stencils
def F(y, a):
    return (-np.roll(y, 1, a) + 9.0 * y + 9.0 * np.roll(y, -1, a) - np.roll(y, -2, a)) / 16.0


def G4(y, a, dx):
    return (np.roll(y, 1, a) - 27.0 * y + 27.0 * np.roll(y, -1, a) - np.roll(y, -2, a)) / (24.0 * dx)


def dminus(g, a, dx):
    return (g - np.roll(g, 1, a)) / dx


class Heat:
    """Heat term twin on a periodic box: H(T), its exact jvp K, and L_EE w = K(w / D)."""

    def __init__(self, U, gamma, R, kappa0, dx):
        self.g, self.R, self.k0, self.dx = gamma, R, kappa0, list(dx)
        self.cv = R / (gamma - 1.0)
        rho = U[0]
        ke = 0.5 * (U[1] ** 2 + U[2] ** 2 + U[3] ** 2) / rho
        self.T = (gamma - 1.0) * (U[4] - ke) / (rho * R)
        self.D = rho * self.cv
        self.kf, self.c = [], []
        nclamp = 0
        for a in range(3):
            tf = F(self.T, a)
            m = tf <= 0.0
            nclamp += int(np.sum(m))
            tfc = np.where(m, CLAMP, tf)
            self.kf.append(self.kappa(tfc))
            kp = np.where(m, 0.0, self.dkappa(tfc))
            self.c.append(kp * G4(self.T, a, dx[a]))            # kp * grad T at the face
        self.nclamp = nclamp

    def kappa(self, T):
        return self.k0 * T ** 3

    def dkappa(self, T):
        return 3.0 * self.k0 * T ** 2

    def H(self, T):
        acc = 0.0 * T
        for a in range(3):
            tf = F(T, a)
            tf = np.where(np.real(tf) <= 0.0, CLAMP, tf)
            acc = acc + dminus(self.kappa(tf) * G4(T, a, self.dx[a]), a, self.dx[a])
        return acc

    def K(self, y):
        acc = np.zeros_like(y)
        for a in range(3):
            acc += dminus(self.kf[a] * G4(y, a, self.dx[a]) + self.c[a] * F(y, a), a, self.dx[a])
        return acc

    def LEE(self, w):
        return self.K(w / self.D)

    def local_symbol(self, thetas):
        """Frozen-coefficient symbol per cell, both face values kept (so the reaction part d-(c) F(0) survives):
        lambda_i(theta) = sum_a [ (kf+ G4(th) - kf- G4(th) e^{-i th}) + (c+ F(th) - c- F(th) e^{-i th}) ] / dx_a / D_i,
        theta along one axis at a time (the other axes at theta = 0 contribute their reaction (c+ - c-) / dx).
        Returns (max angle |arg(-lambda)| in deg over cells and thetas, the cell/theta where it occurs, max Re lambda,
        max |lambda|)."""
        best = (-1.0, None)
        maxre, maxabs = -np.inf, 0.0
        react = [(self.c[a] - np.roll(self.c[a], 1, a)) / self.dx[a] for a in range(3)]    # F(0) = 1, G4(0) = 0
        R0 = sum(react)
        for a in range(3):
            dx = self.dx[a]
            for th in thetas:
                g4 = (np.exp(-1j * th) - 27.0 + 27.0 * np.exp(1j * th) - np.exp(2j * th)) / (24.0 * dx)
                fs = (-np.exp(-1j * th) + 9.0 + 9.0 * np.exp(1j * th) - np.exp(2j * th)) / 16.0
                em = np.exp(-1j * th)
                lam = ((self.kf[a] * g4 - np.roll(self.kf[a], 1, a) * g4 * em
                        + self.c[a] * fs - np.roll(self.c[a], 1, a) * fs * em) / dx + (R0 - react[a])) / self.D
                ang = np.degrees(np.abs(np.angle(-lam)))
                i = int(np.argmax(ang))
                if ang.flat[i] > best[0]:
                    best = (float(ang.flat[i]), {"axis": a, "theta": float(th), "cell": np.unravel_index(i, ang.shape),
                                                 "lambda": [float(lam.flat[i].real), float(lam.flat[i].imag)]})
                maxre = max(maxre, float(np.max(lam.real)))
                maxabs = max(maxabs, float(np.max(np.abs(lam))))
        best[1]["cell"] = [int(v) for v in best[1]["cell"]]
        return best[0], best[1], maxre, maxabs


# ---------------------------------------------------------------------------------------------------- validation
def v1_jvp(Hm, rng):
    y = rng.standard_normal(Hm.T.shape) * np.abs(Hm.T).mean()
    Kc = np.imag(Hm.H(Hm.T + 1j * CS_H * y)) / CS_H
    Kn = Hm.K(y)
    rel = float(np.linalg.norm(Kc - Kn) / np.linalg.norm(Kc))
    # independent second check: central FD (truncation + round-off ~1e-7)
    h = 1e-6
    Kf = (Hm.H(Hm.T + h * y) - Hm.H(Hm.T - h * y)) / (2 * h)
    relfd = float(np.linalg.norm(Kf - Kn) / np.linalg.norm(Kn))
    return rel, relfd


def v2_known(N=24):
    """Constant coefficients kf = k0, c = c0, D = d0 on N^3: lambda(th) = sum_a (1 - e^{-i th_a}) [k0 G4(th_a) +
    c0 F(th_a)] / dx / d0, th_a = 2 pi j / N.  Compare ARPACK LM / LR / LI with the closed form."""
    dx = 1.0 / N
    k0, c0, d0 = 0.37, 41.0, 1.3
    U = np.zeros((5, N, N, N))
    Hc = Heat.__new__(Heat)
    Hc.dx = [dx] * 3
    Hc.kf = [np.full((N, N, N), k0)] * 3
    Hc.c = [np.full((N, N, N), c0)] * 3
    Hc.D = np.full((N, N, N), d0)
    th = 2 * np.pi * np.arange(N) / N
    g4 = (np.exp(-1j * th) - 27.0 + 27.0 * np.exp(1j * th) - np.exp(2j * th)) / (24.0 * dx)
    fs = (-np.exp(-1j * th) + 9.0 + 9.0 * np.exp(1j * th) - np.exp(2j * th)) / 16.0
    s1 = (1 - np.exp(-1j * th)) * (k0 * g4 + c0 * fs) / dx / d0
    lam = (s1[:, None, None] + s1[None, :, None] + s1[None, None, :]).ravel()
    n = N ** 3
    A = LinearOperator((n, n), matvec=lambda v: Hc.LEE(v.reshape(N, N, N)).ravel(), dtype=np.float64)
    out = {}
    scale = float(np.max(np.abs(lam)))
    for which, key in (("LM", lambda z: -np.abs(z)), ("LR", lambda z: -z.real), ("LI", lambda z: -np.abs(z.imag))):
        k, ncv = ARPACK_PAR[which]
        ex = np.sort_complex(lam[np.argsort(key(lam))[:k]])
        w = eigs(A, k=k, which=which, ncv=ncv, tol=ARPACK_TOL, maxiter=20000, return_eigenvectors=False)
        top_ex = key(ex).min()
        top_w = key(w).min()
        out[which] = {"exact_extreme": float(-top_ex), "arpack_extreme": float(-top_w),
                      "rel": float(abs(top_ex - top_w) / scale)}
    del U
    return out


# ---------------------------------------------------------------------------------------------------- R and wedge
def load_set(p):
    S = json.load(open(p))
    return np.array(S["E"]), np.array(S["P"])


def Rval(EP, z):
    E, P = EP
    return np.polyval(P[::-1], z) / np.polyval(E[::-1], z)


def image_report(lams, dt, sets):
    z = dt * np.asarray(lams)
    ang = np.degrees(np.abs(np.angle(-z)))
    ang = np.where(np.abs(z) > DENSE_ZERO * np.max(np.abs(z)), ang, 0.0)   # no angle for ~0 eigenvalues
    rep = {"dt": dt, "max_abs_dtlam": float(np.max(np.abs(z))), "max_angle_deg": float(np.max(ang)),
           "n_outside_wedge": int(np.sum(ang > WEDGE_DEG)), "max_re_dtlam": float(np.max(z.real))}
    lh = z.real <= 0.0                     # A-stability question: the left half plane only.  Eigenvalues with
    rep["n_re_pos"] = int(np.sum(~lh))     # Re z > 0 are growth of the linearised PDE itself: |R| ~ e^Re z there,
    if np.any(lh):                         # like the exact flow (reported apart, not an instability of P/E)
        angl = np.where(np.abs(z[lh]) > DENSE_ZERO * np.max(np.abs(z)), np.degrees(np.abs(np.angle(-z[lh]))), 0.0)
        rep["lhp_max_angle_deg"] = float(np.max(angl))
        rep["lhp_n_outside_wedge"] = int(np.sum(angl > WEDGE_DEG))
    for nm, EP in sets.items():
        r = np.abs(Rval(EP, z))
        i = int(np.argmax(r))
        rep["max_R_" + nm] = float(r[i])
        rep["argmax_R_" + nm] = [float(z[i].real), float(z[i].imag)]
        rep["n_R_gt_1_" + nm] = int(np.sum(r > 1.0 + 1e-12))
        if np.any(lh):
            rl = r[lh]
            j = int(np.argmax(rl))
            rep["lhp_max_R_" + nm] = float(rl[j])
            rep["lhp_argmax_R_" + nm] = [float(z[lh][j].real), float(z[lh][j].imag)]
            rep["lhp_n_R_gt_1_" + nm] = int(np.sum(rl > 1.0 + 1e-12))
        if np.any(~lh):                    # growth modes: |R(z)| against the exact e^Re z
            zr = z[~lh]
            rep["rhp_max_R_over_exp_" + nm] = float(np.max(r[~lh] / np.exp(zr.real)))
    return rep


def wedge_certificate(ritz):
    """Coverage certificate for the wedge question (dt > 0 does not change angles): an eigenvalue can leave the wedge
    |arg(-lambda)| <= alpha only if -Re lambda < Imax / tan(alpha), Imax = max |Im| over the spectrum (the LI set).
    The LR set holds the k rightmost eigenvalues; if its leftmost member already has -Re >= Imax / tan(alpha), every
    eigenvalue that could leave the wedge is IN the LR set, and the wedge verdict from the Ritz values is complete."""
    if not all(w in ritz and ritz[w]["values"] for w in ("LR", "LI")):
        return None
    imax = max(abs(v[1]) for v in ritz["LI"]["values"])
    lr_left = min(v[0] for v in ritz["LR"]["values"])
    out = {}
    for alpha in (WEDGE_DEG, PFLOOR_ALPHA_DEG):
        cut = imax / np.tan(np.radians(alpha))
        out["%.2f" % alpha] = {"Imax": imax, "re_cut": -cut, "lr_leftmost_re": lr_left, "complete": bool(lr_left <= -cut),
                               "LR_all_converged": ritz["LR"].get("all_converged", True)}
    return out


def dense_spectrum(Hm, sets, h, ladder):
    """FULL spectrum of L_EE on a coarse restriction (assembled column by column: L_EE e_j; numpy eig).  Answers the
    wedge question completely at that resolution, including the interior near-axis eigenvalues that Krylov LR cannot
    reach in reasonable time (the rightmost eigenvalues of a stiff diffusion operator cluster at 0 relative to
    |lambda|max).  Restriction convergence: run at two N and compare."""
    n = Hm.T.size
    sh = Hm.T.shape
    A = np.zeros((n, n))
    e = np.zeros(n)
    for j in range(n):
        e[j] = 1.0
        A[:, j] = Hm.LEE(e.reshape(sh)).ravel()
        e[j] = 0.0
    lam = np.linalg.eigvals(A)
    del A
    ang = np.degrees(np.abs(np.angle(-lam)))
    nz = np.abs(lam) > DENSE_ZERO * np.max(np.abs(lam))           # angles of ~0 eigenvalues are meaningless
    out = {"n": int(n), "max_abs": float(np.max(np.abs(lam))), "max_re": float(np.max(lam.real)),
           "n_re_pos": int(np.sum(lam.real > DENSE_ZERO * np.max(np.abs(lam)))),
           "max_angle_deg_nonzero": float(np.max(ang[nz])), "n_outside_80": int(np.sum(ang[nz] > WEDGE_DEG)),
           "n_outside_pfloor_alpha": int(np.sum(ang[nz] > PFLOOR_ALPHA_DEG)),
           "max_im_over_absre": float(np.max(np.abs(lam.imag[nz]) / np.maximum(np.abs(lam.real[nz]), 1e-300))),
           "per_M": {str(M): image_report(lam, M * h, sets) for M in ladder}}
    order = np.argsort(-ang * nz)
    out["top_angle_eigs"] = [[float(lam[i].real), float(lam[i].imag)] for i in order[:10]]
    lhp = (lam.real <= 0) & nz
    outw = lhp & (ang > WEDGE_DEG)
    out["lhp_max_angle_deg"] = float(np.max(ang[lhp])) if np.any(lhp) else None
    out["lhp_outside_80"] = {"n": int(np.sum(outw)),
                             "max_abs_lambda": float(np.max(np.abs(lam[outw]))) if np.any(outw) else 0.0,
                             "max_abs_lambda_over_max": float(np.max(np.abs(lam[outw])) / np.max(np.abs(lam)))
                             if np.any(outw) else 0.0}
    out["eigs"] = [[float(v.real), float(v.imag)] for v in lam]          # N <= 16: at most 4096 values
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="H1_128")
    ap.add_argument("--tag", default="", help="suffix of the output file names")
    ap.add_argument("--modes", default="LM,LI,LR", help="ARPACK modes (LR is hours on the laptop: eigenvalues cluster at 0)")
    ap.add_argument("--dense", type=int, default=0, help="full dense spectrum at this restricted N (<= 16)")
    ap.add_argument("--from-partial", default=None, help="reuse the Ritz values of a saved .partial.json (no ARPACK)")
    ap.add_argument("--restrict", type=int, default=1, help="conservative 2^3-block average factor (2: 128^3 -> 64^3)")
    ap.add_argument("--skip-v2", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rep = {"state": a.state}
    t0 = time.time()
    if not a.skip_v2:
        rep["V2_known_spectrum"] = v2_known()
        print("V2 known spectrum (const-coef stencil operator, 24^3):", json.dumps(rep["V2_known_spectrum"]), flush=True)
        assert all(v["rel"] < V2_TOL for v in rep["V2_known_spectrum"].values()), rep["V2_known_spectrum"]
    d = STATES[a.state]
    U = np.load(os.path.join(d, "output", "state.npy"))
    r = a.restrict
    if r > 1:                                          # conservative restriction (block average of rho, m, E)
        n0 = U.shape[1]
        assert n0 % r == 0
        U = U.reshape(5, n0 // r, r, n0 // r, r, n0 // r, r).mean(axis=(2, 4, 6))
    rep["restrict"] = r
    case = json.load(open(os.path.join(d, "setup", "case.json")))
    mp = case["material_properties"]
    g = float(mp["equation_of_state"]["specific_heat_ratio"])
    Rg = float(mp["equation_of_state"]["specific_gas_constant"])
    ksrc = mp["transport"]["thermal_conductivity"]["value"]
    assert ksrc.replace(" ", "").startswith("lambdaT:") and ksrc.replace(" ", "").endswith("*T**3"), ksrc
    k0 = float(ksrc.split(":")[1].split("*")[0])
    dx = [r * (float(case["domain"][ax]["range"][1]) - float(case["domain"][ax]["range"][0]))
          / int(case["domain"][ax]["cells"]) for ax in "xyz"]
    assert all(v.get("type") == "PERIODIC" for v in case["boundary_conditions"].values())
    Hm = Heat(U, g, Rg, k0, dx)
    del U
    rep.update({"gamma": g, "R": Rg, "kappa0": k0, "dx": dx, "T_min": float(Hm.T.min()), "T_max": float(Hm.T.max()),
                "n_clamped_faces": Hm.nclamp})
    print("state %s: T in [%.4e, %.4e], kappa0 %g, dx %s, clamped faces %d" % (a.state, Hm.T.min(), Hm.T.max(), k0, dx,
                                                                              Hm.nclamp))
    rng = np.random.default_rng(0)
    if a.dense:
        assert Hm.T.shape[0] == a.dense and a.dense <= 16, ("--dense needs --restrict to N <= 16", Hm.T.shape)
        sets = {k: load_set(p) for k, p in SETS.items() if os.path.exists(p)}
        h = H_RK3[a.state]()
        rep["dense"] = dense_spectrum(Hm, sets, h, LADDERS[a.state])
        rep["dense"]["clamped_faces"] = Hm.nclamp
        rep["h_rk3"] = h
        d = rep["dense"]
        print("dense N=%d: |lam|max %.4e, max Re %.3e (n Re>0: %d); Re<=0: max angle %s deg, outside 80: %s" % (
            a.dense, d["max_abs"], d["max_re"], d["n_re_pos"], d["lhp_max_angle_deg"], d["lhp_outside_80"]), flush=True)
        for M, im in d["per_M"].items():
            print("   M %s: |dt lam|max %.3e  Re<=0: max angle %.4f, n>80 %d, %s; Re>0: n %d, %s" % (
                M, im["max_abs_dtlam"], im.get("lhp_max_angle_deg", float("nan")), im.get("lhp_n_outside_wedge", -1),
                "  ".join("max|R_%s| %.10f (n>1: %d)" % (k, im.get("lhp_max_R_" + k, float("nan")),
                                                         im.get("lhp_n_R_gt_1_" + k, -1)) for k in sets),
                im["n_re_pos"], "  ".join("max|R_%s|/e^Re %.8f" % (k, im.get("rhp_max_R_over_exp_" + k, float("nan")))
                                          for k in sets)), flush=True)
        with open(os.path.join(OUT, "dense_%s_N%d.json" % (a.state, a.dense)), "w") as fh:
            json.dump(rep, fh, indent=1)
        return rep
    rel, relfd = v1_jvp(Hm, rng)
    rep["V1_jvp_vs_complex_step"], rep["V1_jvp_vs_central_fd"] = rel, relfd
    print("V1 jvp: vs complex step %.2e, vs central FD %.2e" % (rel, relfd))
    assert rel < V1_TOL, rel
    n = Hm.T.size
    sh = Hm.T.shape
    A = LinearOperator((n, n), matvec=lambda v: Hm.LEE(v.reshape(sh)).ravel(), dtype=np.float64)
    ritz = {}
    if a.from_partial:
        ritz = json.load(open(a.from_partial))["ritz"]
        rep["ritz_from"] = a.from_partial
    for which in [m for m in ("LM", "LI", "LR") if m in a.modes.split(",")]:
        if which in ritz:
            continue
        t1 = time.time()
        k, ncv = ARPACK_PAR[which]
        conv = True
        try:
            w, V = eigs(A, k=k, which=which, ncv=ncv, tol=ARPACK_TOL, maxiter=ARPACK_MAXIT[which])
        except ArpackNoConvergence as ex:               # keep only the converged Ritz pairs, say so
            w, V, conv = ex.eigenvalues, ex.eigenvectors, False
        loc = []
        for j in range(V.shape[1]):
            i = int(np.argmax(np.abs(V[:, j])))
            c = np.unravel_index(i, sh)
            gT = np.sqrt(sum(G4(Hm.T, ax, dx[ax])[c] ** 2 for ax in range(3)))
            loc.append({"cell": [int(v) for v in c], "T": float(Hm.T[c]), "gradT": float(gT)})
        del V
        ritz[which] = {"values": [[float(z.real), float(z.imag)] for z in w], "eigvec_peak": loc,
                       "seconds": time.time() - t1, "all_converged": conv, "n_converged": int(len(w))}
        print("ARPACK %s (%.0f s, converged %s, n %d): %s" % (which, time.time() - t1, conv, len(w),
                                                              ["%.4e%+.4ei" % (z.real, z.imag) for z in w[:6]]),
              flush=True)
        with open(os.path.join(OUT, "spectrum_%s_r%d%s.partial.json" % (a.state, r, a.tag)), "w") as fh:
            json.dump(dict(rep, ritz=ritz), fh, indent=1)
    rep["ritz"] = ritz
    wc = wedge_certificate(ritz)
    if wc is not None:
        rep["wedge_certificate"] = wc
        print("wedge certificate: %s" % json.dumps(wc), flush=True)
    allv = np.array([complex(*v) for r in ritz.values() for v in r["values"]])
    gT = np.sqrt(sum(G4(Hm.T, ax, dx[ax]) ** 2 for ax in range(3)))
    rep["gradT_median"], rep["gradT_max"] = float(np.median(gT)), float(np.max(gT))
    N = sh[0]
    thetas = np.linspace(2 * np.pi / N, np.pi, 64)
    ang, where, maxre, maxabs = Hm.local_symbol(thetas)
    rep["symbol_bound"] = {"max_angle_deg": ang, "where": where, "max_re_lambda": maxre, "max_abs_lambda": maxabs}
    print("symbol bound: max angle %.3f deg at %s; max Re %.4e; max |lambda| %.4e" % (ang, where, maxre, maxabs))
    sets = {k: load_set(p) for k, p in SETS.items() if os.path.exists(p)}
    if a.state in LADDERS:
        h = H_RK3[a.state]()
        rep["h_rk3"] = h
        rep["per_M"] = {}
        for M in LADDERS[a.state]:
            im = image_report(allv, M * h, sets)
            im["symbol_max_abs_dtlam"] = maxabs * M * h
            rep["per_M"][str(M)] = im
            print("M %5d: |dt lam|max %.3e  max angle %.3f deg (n > 80: %d)  max Re %.3e  %s" % (
                M, im["max_abs_dtlam"], im["max_angle_deg"], im["n_outside_wedge"], im["max_re_dtlam"],
                "  ".join("max|R_%s| %.6f (n>1: %d)" % (k, im["max_R_" + k], im["n_R_gt_1_" + k]) for k in sets)),
                flush=True)
    rep["wall_s"] = time.time() - t0
    with open(os.path.join(OUT, "spectrum_%s_r%d%s.json" % (a.state, r, a.tag)), "w") as fh:
        json.dump(rep, fh, indent=1)
    return rep


if __name__ == "__main__":
    main()
