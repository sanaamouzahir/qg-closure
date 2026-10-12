"""L-A5 sweep: one JSON per (state, weights, CFL) cell in results/A5/cells/.
Per cell (dense truth, N = 128, 3N = 384):
  dense eigenvalues of M^-1 A for M in {H = E(X), P = E(X) mu0(B_P), F = per-mode inverse (code symbol),
  Froe = per-mode inverse (spec-appendix Roe symbol; one change), P2 = B_P Galilean-boosted (E28 T6 F2; one change from P),
  FH = heat block first then the per-mode
  factor Ahat^-1 Ehat (diagnostic variant, one change from F; added after the first degradation cells)}; stats min Re, max/min |lam|, count Re < 0;
  every eigenvector's Fourier-band energy (production-norm scaled variables) -> dominant band; the 10 smallest-Re and
  10 largest-|lam| eigenpairs listed with their band distributions;
  symbol side (exact for the constant-coefficient mean-state operator): per mode k the eigenvalues of
  Mhat^-1 Ahat for H and P, tabulated by eight |k| bands with |x_k|/|B_k|, x_k, |B_k|, W_{n+1}(x_k), W_d(x_k);
  GCRO(10) counts on the step's first residual G0 (production predictor), tau_in of the state, cap 100, true residual
  'monitor' (claims + true residual logged) and 'restart' (true residual enforced) for H, P, F, Froe.
Usage: python a5_sweep.py <weights> <state> [<state> ...]   (CFL 1, 2, 4, 8; resumable: existing cells skipped)"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import la_lib1d as L  # noqa: E402

P = L.P
OUT = os.path.join(L.RES, "A5", "cells")   # spec v2 bands (|B_k| bands); v1-band cells kept in cells_v1band/
os.makedirs(OUT, exist_ok=True)
CFLS = (1, 2, 4, 8)


def eig_bands(R, bands_k, w):
    lam, V = np.linalg.eig(R)
    fr = np.array([L.band_energy_B(V[:, j], bands_k, w) for j in range(V.shape[1])])
    dom = np.argmax(fr, axis=1)
    return lam, fr, dom


def extreme_list(lam, fr, dom, n=10):
    iRe = np.argsort(lam.real)[:n]
    iAb = np.argsort(-np.abs(lam))[:n]
    mk = lambda ii: [{"lam": [float(lam[i].real), float(lam[i].imag)], "band": int(dom[i]),  # noqa
                      "frac": [round(float(x), 4) for x in fr[i]]} for i in ii]
    return {"smallest_Re": mk(iRe), "largest_abs": mk(iAb)}


def band_stats_dense(lam, dom):
    out = []
    for b in range(8):
        m = dom == b
        if not np.any(m):
            out.append(None)
            continue
        out.append(L.spec_stats(lam[m]))
    return out


def symbol_side(ws, ub, N, dx, k0, dt, B_hat, smax):
    Kh, Xh, _, _, _ = L.code_symbols(ub, N, dx, k0, dt)
    Ah = L.sym_chord(ws, Xh, Kh)
    Eh = L.sym_poly(ws.E, Xh)
    I3 = np.eye(3)[None]
    MuB = I3 - ws.a1 * B_hat + ws.a2 * (B_hat @ B_hat)
    MH, MP = Eh, Eh @ MuB
    lamH = np.linalg.eigvals(np.linalg.solve(MH, Ah))
    lamP = np.linalg.eigvals(np.linalg.solve(MP, Ah))
    lamX = np.linalg.eigvals(np.linalg.solve(Ah, Ah))           # per-mode exact inverse: code check (all = 1)
    rb, uu, pb = ub
    Tb = pb / (L.RG * rb)
    kb = k0 * Tb ** 3
    cs = np.sqrt(L.GAM * pb / rb) + abs(uu)
    kk = np.fft.fftfreq(N) * N
    th = 2 * np.pi * kk / N
    xk = -dt * kb * L.sigma2(th, dx) / (rb * L.CV)
    Bs6 = dt * cs * np.abs(L.s6(th)) / dx                     # mean-state central-6 acoustic symbol (reported)
    Bk = dt * smax * np.abs(th) / dx                           # spec v2 band variable (exact wavenumber, (c+|u|)_max)
    bands = L.band_of_B(Bk)
    rows = []
    for b in range(8):
        m = bands == b
        if not np.any(m):
            rows.append({"band": b, "label": L.B_LABELS[b], "empty": True})
            continue
        lh, lp, lx = lamH[m].ravel(), lamP[m].ravel(), lamX[m].ravel()
        xb, Bb = xk[m], Bk[m]
        sel = Bb > 0
        rows.append({"band": b, "label": L.B_LABELS[b], "k_range": [int(np.abs(kk[m]).min()), int(np.abs(kk[m]).max())],
                     "n_modes": int(m.sum()), "H": L.spec_stats(lh), "P": L.spec_stats(lp),
                     "X_dev_from_1": float(np.max(np.abs(lx - 1))),
                     "x_range": [float(xb.min()), float(xb.max())], "B_range": [float(Bb.min()), float(Bb.max())],
                     "Bs6_range": [float(Bs6[m].min()), float(Bs6[m].max())],
                     "ratio_xB_range": [float((np.abs(xb[sel]) / Bb[sel]).min()), float((np.abs(xb[sel]) / Bb[sel]).max())] if np.any(sel) else None,
                     "Wnp1_at_x": [float(np.real(ws.W("Wnp1", xb.max()))), float(np.real(ws.W("Wnp1", xb.min())))],
                     "Wd_at_x": [float(np.real(ws.W("Wd", xb.max()))), float(np.real(ws.W("Wd", xb.min())))]})
    negH = np.any(lamH.real < 0, axis=1)
    onset = {"H_first_neg_B": float(Bk[negH].min()) if np.any(negH) else None,
             "H_first_neg_Bs6": float(Bs6[negH].min()) if np.any(negH) else None,
             "two_sqrt2": float(2 * np.sqrt(2)), "X_dev_max": float(np.max(np.abs(lamX - 1)))}
    pred = {"bands": list(L.PRED_B), "onset": onset}
    per_mode = {"k": kk.tolist(), "x": xk.tolist(), "B": Bk.tolist(), "Bs6": Bs6.tolist(), "band": bands.tolist(),
                "lamH": [[[float(z.real), float(z.imag)] for z in r] for r in lamH],
                "lamP": [[[float(z.real), float(z.imag)] for z in r] for r in lamP]}
    return rows, pred, per_mode, Ah, Eh, bands


def cell(ws, wn, nm, cfl):
    fn = os.path.join(OUT, "%s__%s__cfl%g.json" % (nm, wn, cfl))
    if os.path.exists(fn):
        return
    t0 = time.time()
    st = L.build(nm)
    N, dx, k0 = st["N"], st["dx"], st["kap0"]
    dt = P.dt_of_cfl(st, cfl)
    un1, un, nf = P.start_pair(st, dt)
    fnn, fn1 = P.f_lin(un, dx, k0), P.f_lin(un1, dx, k0)
    s = P.Step28(un, un1, fnn, fn1, dt, dx, k0, ws)
    w = s.w
    J = L.jdense_hi(un, dx, k0)
    Lm = L.ldense(un, dx, k0)
    X, K = dt * Lm, dt * (J - Lm)
    A = L.chord(ws, X, K)
    Ex = L.qmat(ws.E, X)
    Bp, wmean = L.bp_dense(un, dt, dx, k0)
    Mu = L.mu0(ws, Bp)
    ub = L.mean_state(un)
    Ub = L.EH.cons(np.full(N, ub[0]), np.full(N, ub[1]), np.full(N, ub[2]))
    Bpb, _ = L.bp_dense(Ub, dt, dx, k0)
    B_hat = L.circ_symbol(Bpb, N)
    smax = L.P.PB.smax(un)
    sym_rows, pred, per_mode, Ah, Eh, bands_k = symbol_side(ws, ub, N, dx, k0, dt, B_hat, smax)
    Kr, Xr, _ = L.roe_symbols(ub, N, dx, k0, dt)
    Ar = L.sym_chord(ws, Xr, Kr)
    Minv = {"H": np.linalg.inv(Ex), "P": np.linalg.solve(Mu, np.linalg.inv(Ex)),
            "F": L.circ_dense(np.linalg.inv(Ah)), "Froe": L.circ_dense(np.linalg.inv(Ar))}
    # FH (diagnostic variant, one change from F): exact variable-coefficient heat block first, then the per-mode
    # factor Ahat^-1 Ehat at the mean state:  M_FH^-1 = F^-1 [Ahat^-1 Ehat] F E(X)^-1  (= M_F^-1 on a uniform state)
    Minv["FH"] = L.circ_dense(np.linalg.solve(Ah, Eh)) @ Minv["H"]
    # P2 (diagnostic variant, one change from P): B_P -> E28 T6 'F2' (heat-consistent at-rest operator Galilean-boosted
    # to the local velocity, T(u)^-1 (Ahat0 + u I) T(u); central-6, no dissipation); = P at u = 0
    T6 = L.P._t6()
    B2 = T6.B_sparse(T6.build_lac(un, dt, dx, "F2", ws, kap0=k0)).toarray()
    Minv["P2"] = np.linalg.solve(L.mu0(ws, B2), Minv["H"])
    G0, uP, F = s.first_residual()
    bw = np.random.default_rng(7).standard_normal(un.shape) / w     # white right side (all bands, scaled variables)
    res = {"state": nm, "weights": wn, "cfl": cfl, "dt": dt, "info": L.state_info(st, (cfl,)), "w_mean_BP": wmean,
           "mean_state_un": ub, "pred_bands": pred, "symbol_bands": sym_rows, "M": {}, "gcro": {},
           "G0_norm": float(np.linalg.norm(G0 * w))}
    eigsave = {}
    for key, Mi in Minv.items():
        R = Mi @ A
        lam, fr, dom = eig_bands(R, bands_k, w)
        res["M"][key] = {"stats": L.spec_stats(lam), "band_stats": band_stats_dense(lam, dom),
                         "extremes": extreme_list(lam, fr, dom)}
        eigsave[key] = {"re": lam.real.tolist(), "im": lam.imag.tolist(), "dom": dom.tolist()}
        g = {}
        for tc in ("monitor", "restart"):
            if not nm.startswith("unif"):          # uniform steady state: G0 is round-off on k = 0 only -> white b only
                g[tc] = L.gcro_count(A, Mi, G0, w, st["tau_in"], cap=100, tc=tc)
            g["white_" + tc] = L.gcro_count(A, Mi, bw, w, st["tau_in"], cap=100, tc=tc)
        res["gcro"][key] = g
    lamA = np.linalg.eigvals(A)
    res["A_stats"] = L.spec_stats(lamA)
    res["eig"] = eigsave
    res["per_mode"] = per_mode
    res["wall_s"] = time.time() - t0
    json.dump(L.jsonable(res), open(fn, "w"))
    gc = res["gcro"]
    print("%s %s CFL %g  Honset %s | " % (nm, wn, cfl, pred["onset"]["H_first_neg_B"]) + " ".join(
        "%s: Re<0 %d minRe %.3g max|l| %.3g its G0 %s white %d" % (k, res["M"][k]["stats"]["nReNeg"], res["M"][k]["stats"]["minRe"],
                                                     res["M"][k]["stats"]["maxabs"], gc[k].get("monitor", {}).get("its", "-"),
                                                     gc[k]["white_monitor"]["its"]) for k in Minv) + "  (%.0fs)" % res["wall_s"],
          flush=True)


def main():
    wn = sys.argv[1]
    ws = L.weights(wn)
    for nm in sys.argv[2:]:
        for cfl in CFLS:
            try:
                cell(ws, wn, nm, cfl)
            except Exception as e:  # noqa
                import traceback
                traceback.print_exc()
                print("FAILED", nm, wn, cfl, repr(e), flush=True)


if __name__ == "__main__":
    main()
