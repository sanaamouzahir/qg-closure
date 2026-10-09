"""PART_C C1, linear part: limits of a weight set in a uniform moving gas with L = L_ac at rest (or any L given by an
operator factory), from the exact 3x3 Fourier symbols of the 1D discretisation (N = 64, all bins k = 1..32).
For each Mach Ma and acoustic y = c sigma6(16 cells) dt/dx (the y of the 16-cell wave):
  rho_scalar   : scalar_roots at the Doppler point of the 16-cell wave, z_L = i y, z_N = -i Ma y (against flow)
  rho_wave     : spectral radius of the 6x6 companion at the 16-cell bin (linear5 symbols = linear-weight flux)
  rho_all      : max over all bins of the companion spectral radius (linear5 symbols)
  rho_allK     : max over bins of the companion INCLUDING the L(u_n) U term (-q(X) dt K; U5 resolution) = the true
                 linear amplification of the step; rho_waveK the same at the 16-cell bin
  rho_all_wz   : rho_allK with the FD symbols of the WENO5-Z flux at amplitude 1e-4 (nonlinear weights)
  mu_min       : min over bins of Re eig( A(k) M(k)^-1 ), A = the chord symbol E(X) - n1(X) ZN - nd(X) ZN ZJ,
                 M = E(X) = (I - gamma X)^5 (the preconditioner is exact on the Fourier symbols); <= 0 -> indefinite
  fov_min      : min over bins of the numerical-range lower bound of A M^-1 (min eig of its Hermitian part)
Limits (first y on the grid where the quantity crosses): rho > 1 + 1e-9, mu_min <= 0.
Usage: python c1_linear.py <weights: B|relaxed|path.json> [tag] [operator: euler_sne|acmean_sne (default L_ac at rest)]"""
import json
import sys

import numpy as np

import c_common as C

N, NPER = 64, 16
MACHS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
YS = np.round(np.concatenate([np.arange(0.1, 4.0, 0.1), np.arange(4.0, 12.01, 0.25), np.arange(12.5, 25.01, 0.5)]), 4)


def all_symbols(Mach, recon, op_factory=None, amp=1e-4):
    dx = 1.0 / N
    Ubg = C.EU.cons(np.ones(N), Mach * np.ones(N), 0.6 * np.ones(N))
    rho, u, p = C.EU.prim(Ubg)
    bg = C.LA.Background(rho, u, p, dx)
    op = C.LA.Acoustic(bg) if op_factory is None else op_factory(bg)
    return [C.symbols(Ubg, dx, k, op, amp=amp, recon=recon) + (C.Ksym(Ubg, dx, k, op_factory),) for k in range(1, N // 2 + 1)]


def chord_symbol(J, Lh, dt):
    Wm = C.W
    X, ZN, ZJ = dt * Lh, dt * (J - Lh), dt * J
    A = C.pm(Wm.ECO, X) - C.pm(Wm.WNP1, X) @ ZN - C.pm(Wm.WD, X) @ ZN @ ZJ
    M = C.pm(Wm.ECO, X)
    return A @ np.linalg.inv(M)


def analyse(Mach, syms, syms_wz, ys=YS, direction=-1):
    dx = 1.0 / N
    s6 = C.s6_of(NPER)
    rows = []
    for y in ys:
        dt = y / s6 * dx
        rw = []
        mu, fov = [], []
        rk = []
        for (J, Lh, K) in syms:
            Cm = C.companion(J, Lh, dt)
            rw.append(np.max(np.abs(np.linalg.eigvals(Cm))))
            rk.append(np.max(np.abs(np.linalg.eigvals(C.companion_K(J, Lh, K, dt)))))
            AM = chord_symbol(J, Lh, dt)
            mu.append(np.min(np.linalg.eigvals(AM).real))
            fov.append(np.min(np.linalg.eigvalsh(0.5 * (AM + AM.conj().T))))
        rwz = [np.max(np.abs(np.linalg.eigvals(C.companion_K(J, Lh, K, dt)))) for (J, Lh, K) in syms_wz]
        kw = N // NPER - 1
        rows.append({"y": float(y), "CFL_ac": float(y / s6), "CFL_conv": float(Mach * y / s6),
                     "rho_scalar_against": float(C.scalar_rho(1j * y, -1j * Mach * y)),
                     "rho_scalar_with": float(C.scalar_rho(1j * y, 1j * Mach * y)),
                     "rho_wave": float(rw[kw]), "rho_all": float(max(rw)), "k_rho_all": int(np.argmax(rw) + 1),
                     "rho_allK": float(max(rk)), "k_rho_allK": int(np.argmax(rk) + 1), "rho_waveK": float(rk[kw]),
                     "rho_all_wz": float(max(rwz)), "k_rho_all_wz": int(np.argmax(rwz) + 1),
                     "mu_min": float(min(mu)), "k_mu_min": int(np.argmin(mu) + 1), "fov_min": float(min(fov))})
    return rows


def first(rows, key, test):
    for r in rows:
        if test(r[key]):
            return r["y"]
    return None


def main(ws, tag, op_factory=None):
    C.set_weights(ws if ws in ("B", "relaxed") else json.load(open(ws)))
    out = {"doc": __doc__, "weights": C.CURRENT["name"], "q_coeffs": C.q_poly().tolist(), "per_Mach": {}}
    for Ma in MACHS:
        syms = all_symbols(Ma, C.EU.linear5_left, op_factory)
        syms_wz = all_symbols(Ma, C.EU.weno5z_left, op_factory)
        rows = analyse(Ma, syms, syms_wz)
        lim = {"y_first_rho_scalar_against>1": first(rows, "rho_scalar_against", lambda v: v > 1 + 1e-9),
               "y_first_rho_wave>1": first(rows, "rho_wave", lambda v: v > 1 + 1e-9),
               "y_first_rho_all>1": first(rows, "rho_all", lambda v: v > 1 + 1e-9),
               "y_first_rho_allK>1": first(rows, "rho_allK", lambda v: v > 1 + 1e-9),
               "y_first_rho_waveK>1": first(rows, "rho_waveK", lambda v: v > 1 + 1e-9),
               "y_first_rho_all_wz>1": first(rows, "rho_all_wz", lambda v: v > 1 + 1e-9),
               "y_first_mu_min<=0": first(rows, "mu_min", lambda v: v <= 0),
               "y_first_fov_min<=0": first(rows, "fov_min", lambda v: v <= 0)}
        lim_cfl = {k.replace("y_", "CFLac_"): (v / C.s6_of(NPER) if v is not None else None) for k, v in lim.items()}
        out["per_Mach"][str(Ma)] = {"limits_y": lim, "limits_acoustic_CFL": lim_cfl, "rows": rows}
        print(Ma, lim, flush=True)
        C.dump("c1_linear_%s.json" % tag, out)
    C.set_weights("B")
    return out


if __name__ == "__main__":
    ws = sys.argv[1]
    opf = None
    if len(sys.argv) > 3:
        import c_ops_step as OS
        opf = OS.factory(sys.argv[3])
    main(ws, sys.argv[2] if len(sys.argv) > 2 else ws, opf)
