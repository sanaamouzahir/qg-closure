"""L-A5 per-mode probe of the product on UNIFORM states (exact: constant coefficients).  For each mode k: eigenpairs of
Mhat_P^-1 Ahat; the outlier modes (min Re, max |lam|) with their k, |B_k|, x_k, and the eigenvector's character:
thermal fraction |l^T v| / (|lam_k| |v|)-normalised (l = temperature functional) and acoustic/entropy projection onto
the eigenvectors of the Euler flux Jacobian (u-c, u, u+c).  Also one-change controls on the symbol:
  'P_dop'  : B_P replaced by the boosted at-rest operator, i.e. B -> B_P + Doppler (u * s6 term) [isolates flow]
  'P_x0'   : heat removed from Ahat and from M (x -> 0)  [isolates heat]
Usage: python a5_modeprobe.py -> results/A5/modeprobe.json (+ printed)"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import la_lib1d as L  # noqa: E402

OUT = os.path.join(L.RES, "A5")


def probe(nm, wn, cfl):
    ws = L.weights(wn)
    st = L.build(nm)
    N, dx, k0 = st["N"], st["dx"], st["kap0"]
    dt = L.P.dt_of_cfl(st, cfl)
    ub = L.mean_state(st["U0"])
    Kh, Xh, Ub, J, Lm = L.code_symbols(ub, N, dx, k0, dt)
    Bp, _ = L.bp_dense(Ub, dt, dx, k0)
    Bh = L.circ_symbol(Bp, N)
    I3 = np.eye(3)[None]
    Ah = L.sym_chord(ws, Xh, Kh)
    Eh = L.sym_poly(ws.E, Xh)
    mu = lambda B: I3 - ws.a1 * B + ws.a2 * (B @ B)  # noqa
    R = np.linalg.solve(Eh @ mu(Bh), Ah)
    # controls
    Ah0 = L.sym_chord(ws, 0 * Xh, Kh)
    R_x0 = np.linalg.solve(mu(Bh), Ah0)                       # heat removed everywhere
    th = 2 * np.pi * np.fft.fftfreq(N)
    kk = np.fft.fftfreq(N) * N
    Bd = Bh + (-1j * dt * ub[1] * L.s6(th) / dx)[:, None, None] * I3     # + advection u d/dx (central-6), one change
    R_dop = np.linalg.solve(Eh @ mu(Bd), Ah)
    A = L.euler_jac(*ub)
    lamA, VA = np.linalg.eig(A)
    order = np.argsort(lamA.real)
    VA = VA[:, order]
    Tb = ub[2] / (L.RG * ub[0])
    l = np.array([0.5 * ub[1] ** 2 - L.CV * Tb, -ub[1], 1.0])
    out = {"state": nm, "weights": wn, "cfl": cfl, "modes": {}}
    for lab, RR in (("P", R), ("P_x0", R_x0), ("P_dop", R_dop)):
        lam, V = np.linalg.eig(RR)
        flat = lam.ravel()
        iminre = int(np.argmin(flat.real))
        imax = int(np.argmax(np.abs(flat)))
        rec = {}
        for tag, ii in (("minRe", iminre), ("maxabs", imax)):
            k_i, j = divmod(ii, 3)
            v = V[k_i][:, j]
            ca = np.abs(np.linalg.solve(VA, v))
            ca = ca / ca.sum()
            rec[tag] = {"lam": [float(flat[ii].real), float(flat[ii].imag)], "k": float(kk[k_i]),
                        "B_k": float(dt * (np.sqrt(L.GAM * ub[2] / ub[0]) + abs(ub[1])) * abs(L.s6(th[k_i])) / dx),
                        "x_k": float(-dt * k0 * Tb ** 3 * L.sigma2(th[k_i], dx) / (ub[0] * L.CV)),
                        "band": int(L.band_of_k(abs(kk[k_i]), N // 2)),
                        "proj_u-c,u,u+c": [round(float(c), 3) for c in ca]}
        rec["stats"] = L.spec_stats(flat)
        out["modes"][lab] = rec
    print(nm, wn, cfl, json.dumps({k: {t: (v[t] if t == "stats" else {kk_: v[t][kk_] for kk_ in ("lam", "k", "B_k", "x_k", "band", "proj_u-c,u,u+c")}) for t in v} for k, v in out["modes"].items()}), flush=True)
    return out


def main():
    res = []
    for nm in ("unif_m03_h30", "unif_m03_r5"):
        for cfl in (2, 4, 8):
            res.append(probe(nm, "pe_pfloor", cfl))
    json.dump(L.jsonable(res), open(os.path.join(OUT, "modeprobe.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
