"""postprocess.py -- grid-convergence DATA from the saved grid_study.py outputs (numpy + matplotlib, no simulation).
Records numbers only: nothing here passes, fails or judges (Sanaa, 11 Nov). Tolerances live as notes in the plan file.

Inputs: <root>/<CASE>_N<N>_dtx1/ {scalars.json, spectra.npz, field_<when>_N<N>.npy, field_<when>_restricted{64,128}.npy}
and, when present, <CASE>_N<N>_dtx0p5/ (same N at dt/2: time-error size).  The nested schedule gives identical sample
times on every grid (asserted to 1e-12).
Writes into OUT/<CASE>/:
  fields_diff.csv          every full-field time x common grid (64^3, 128^3) x pair of grids: rel l2 per variable and in all
  scalars_<N>.csv          every recorded scalar vs t (+ KH: momentum-thickness growth rate d theta/dt, central difference)
  richardson.csv           every scalar vs t for EVERY consecutive grid triple (c, m, f): d1 = Q_c - Q_m, d2 = Q_m - Q_f,
                           p = log2(d1/d2) (blank when d1/d2 <= 0), Q_inf = Q_f + d2/(2^p - 1), est. rel. error of m and f
  pairwise.csv             every scalar vs t: |Q_N - Q_finest| / |Q_finest| for every N
  spectral_ratio_<name>.npz  E_N / E_finest per (t, k) for every N (and k, k_phys = 2 pi k / L)
  spectral_cutoff.csv      k_c = first shell k >= 1 with |E_N/E_finest - 1| > tol, tol in TOLS, every N, every t (number,
                           not a verdict); also in physical wavenumber
  time_error.csv           same-N |u_dt - u_dt/2| x 8/7 (ARK3 order 3) at the full-field times, when the dt/2 run exists
  png/                     the plots of all of the above
    python -B postprocess.py --root ROOT --case TGV --out OUT
"""
import argparse
import csv
import glob
import json
import math
import os

import numpy as np

TOLS = (0.01, 0.02, 0.05, 0.10)
WHEN = ("spinup_end_t0", "mid_window", "window_end_T")
VARS = ("rho", "rho_u", "rho_v", "rho_w", "E")
SPECS = ("E_u", "E_sqrtrho_u", "enstrophy_spectrum", "E_uu", "E_vv", "E_ww", "E_dilatational", "E_T", "E_rho")


def run_dir(root, case, N, dtx="1"):
    return os.path.join(root, "%s_N%d_dtx%s" % (case, N, dtx))


def restrict(a, m):
    N = a.shape[-1]
    r = N // m
    return a.reshape(5, m, r, m, r, m, r).mean(axis=(2, 4, 6))


def field_at(root, case, N, when, m, dtx="1"):
    d = run_dir(root, case, N, dtx)
    if N == m:
        return np.load(os.path.join(d, "field_%s_N%d.npy" % (when, N)))
    p = os.path.join(d, "field_%s_restricted%d.npy" % (when, m))
    return np.load(p) if os.path.exists(p) else restrict(np.load(os.path.join(d, "field_%s_N%d.npy" % (when, N))), m)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def richardson(qc, qm, qf):
    d1, d2 = qc - qm, qm - qf
    out = dict(d1=d1, d2=d2, ratio=(d1 / d2 if d2 != 0.0 else float("nan")), p="", Q_inf="", err_mid="", err_fine="")
    if d2 != 0.0 and d1 / d2 > 0.0 and d1 / d2 != 1.0:
        p = math.log2(d1 / d2)
        qi = qf + d2 / (2.0 ** p - 1.0)
        out.update(p=p, Q_inf=qi, err_mid=abs(qm - qi) / max(abs(qi), 1e-300), err_fine=abs(qf - qi) / max(abs(qi), 1e-300))
    return out


def wcsv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = os.path.join(a.out, a.case)
    os.makedirs(os.path.join(out, "png"), exist_ok=True)
    grids = sorted(int(os.path.basename(p).split("_N")[1].split("_")[0])
                   for p in glob.glob(os.path.join(a.root, "%s_N*_dtx1" % a.case))
                   if os.path.exists(os.path.join(p, "scalars.json")))
    S = {N: json.load(open(os.path.join(run_dir(a.root, a.case, N), "scalars.json"))) for N in grids}
    P = {N: np.load(os.path.join(run_dir(a.root, a.case, N), "spectra.npz")) for N in grids}
    nt = min(len(S[N]) for N in grids)                       # an incomplete grid: the common prefix of sample times
    t = np.array([r["t"] for r in S[grids[0]][:nt]])
    for N in grids:
        assert np.max(np.abs(np.array([r["t"] for r in S[N][:nt]]) - t)) < 1e-12, ("sample times differ", N)
    keys = [k for k, v in S[grids[0]][0].items() if isinstance(v, (int, float)) and k not in ("step", "t", "dt")]
    fine = grids[-1]
    # per-grid scalar tables (+ KH growth rate)
    for N in grids:
        rows = [dict(r) for r in S[N][:nt]]
        if "theta_momentum" in rows[0]:
            th = np.array([r["theta_momentum"] for r in rows])
            g = np.gradient(th, t)
            for r, gv in zip(rows, g):
                r["theta_momentum_growth_rate"] = float(gv)
        wcsv(os.path.join(out, "scalars_%d.csv" % N), rows)
        S[N] = rows
    if "theta_momentum_growth_rate" in S[fine][0]:
        keys.append("theta_momentum_growth_rate")
    # field differences on common grids, every pair
    frows = []
    for when in WHEN:
        for m in (64, 128):
            gs = [N for N in grids if N >= m and os.path.exists(os.path.join(run_dir(a.root, a.case, N),
                                                                             "field_%s_N%d.npy" % (when, N)))]
            F = {N: field_at(a.root, a.case, N, when, m) for N in gs}
            for i, A in enumerate(gs):
                for B in gs[i + 1:]:
                    frows.append(dict(when=when, common_grid=m, grid=A, against=B, rel_l2_all=rel(F[A], F[B]),
                                      **{v: rel(F[A][j], F[B][j]) for j, v in enumerate(VARS)}))
    wcsv(os.path.join(out, "fields_diff.csv"), frows)
    # Richardson for every consecutive triple, pairwise against the finest
    rrows, prows = [], []
    for c, m, f in zip(grids, grids[1:], grids[2:]):
        for k in keys:
            for i in range(nt):
                rrows.append(dict(quantity=k, grids="%d-%d-%d" % (c, m, f), t=t[i],
                                  Q_c=S[c][i][k], Q_m=S[m][i][k], Q_f=S[f][i][k], **richardson(S[c][i][k], S[m][i][k],
                                                                                               S[f][i][k])))
    for k in keys:
        for i in range(nt):
            prows.append(dict(quantity=k, t=t[i], **{"rel_diff_%d_vs_%d" % (N, fine): abs(S[N][i][k] - S[fine][i][k]) /
                                                     max(abs(S[fine][i][k]), 1e-300) for N in grids[:-1]}))
    wcsv(os.path.join(out, "richardson.csv"), rrows)
    wcsv(os.path.join(out, "pairwise.csv"), prows)
    # spectral ratios and cutoffs
    crows = []
    for nm in SPECS:
        if nm not in P[fine].files:
            continue
        Ef = P[fine][nm][:nt]
        rat = {}
        for N in grids[:-1]:
            kmax = N // 2
            r = P[N][nm][:nt, :kmax + 1] / np.maximum(Ef[:, :kmax + 1], 1e-300)
            rat["ratio_%d_over_%d" % (N, fine)] = r
            for i in range(nt):
                for tol in TOLS:
                    bad = np.abs(r[i, 1:] - 1.0) > tol
                    kc = int(np.argmax(bad)) + 1 if bad.any() else kmax
                    crows.append(dict(spectrum=nm, grid=N, against=fine, t=t[i], tol=tol, k_c=kc,
                                      k_c_phys=2 * math.pi * kc, k_c_over_kmax=kc / float(kmax)))
        np.savez(os.path.join(out, "spectral_ratio_%s.npz" % nm), t=t, k=np.arange(Ef.shape[1]),
                 k_phys=2 * math.pi * np.arange(Ef.shape[1]), **rat)
    wcsv(os.path.join(out, "spectral_cutoff.csv"), crows)
    # time-error size at fixed N
    trows = []
    for N in grids:
        if os.path.isdir(run_dir(a.root, a.case, N, "0p5")):
            for w in WHEN:
                try:
                    trows.append(dict(grid=N, when=w, est_time_error_rel_l2=8.0 / 7.0 * rel(
                        field_at(a.root, a.case, N, w, N), field_at(a.root, a.case, N, w, N, "0p5"))))
                except FileNotFoundError:
                    pass
    wcsv(os.path.join(out, "time_error.csv"), trows)
    plots(out, a.case, grids, S, P, t, nt, keys, rrows, crows)
    print("written", out)
    return 0


def plots(out, case, grids, S, P, t, nt, keys, rrows, crows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    png = os.path.join(out, "png")
    for k in keys:                                           # every scalar vs t, all grids
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
        for N in grids:
            ax.plot(t, [S[N][i][k] for i in range(nt)], label=r"$N=%d$" % N)
        ax.set_xlabel(r"$t$"); ax.set_ylabel(k.replace("_", " ")); ax.legend()
        fig.savefig(os.path.join(png, "scalar_%s.png" % k), dpi=110); plt.close(fig)
    by = {}
    for r in rrows:
        by.setdefault((r["quantity"], r["grids"]), []).append(r)
    for (k, gname), rs in by.items():                        # observed order and estimated errors vs t
        fig, ax = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        ax[0].plot([r["t"] for r in rs], [r["p"] if r["p"] != "" else np.nan for r in rs], "o-", ms=2)
        ax[0].set_xlabel(r"$t$"); ax[0].set_ylabel(r"observed order $p$")
        for lab in ("err_mid", "err_fine"):
            ax[1].semilogy([r["t"] for r in rs], [r[lab] if r[lab] != "" else np.nan for r in rs], label=lab.replace("_", " "))
        ax[1].set_xlabel(r"$t$"); ax[1].set_ylabel("estimated relative error"); ax[1].legend()
        fig.suptitle("%s, grids %s" % (k.replace("_", " "), gname))
        fig.savefig(os.path.join(png, "richardson_%s_%s.png" % (k, gname)), dpi=110); plt.close(fig)
    fine = grids[-1]
    for nm in SPECS:                                          # spectra at the full-field times + ratios
        if nm not in P[fine].files:
            continue
        idx = [0, nt // 2, nt - 1]
        fig, ax = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
        for a_, i in zip(ax, idx):
            for N in grids:
                E = P[N][nm][i]
                kk = np.arange(1, N // 2 + 1)
                a_.loglog(2 * math.pi * kk, E[1:N // 2 + 1], label=r"$N=%d$" % N)
            a_.set_xlabel(r"$k_{\mathrm{phys}}=2\pi k/L$"); a_.set_title(r"$t=%.3f$" % t[i]); a_.legend()
        fig.savefig(os.path.join(png, "spectrum_%s.png" % nm), dpi=110); plt.close(fig)
    for tol in (0.01, 0.05):
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
        for N in grids[:-1]:
            rs = [r for r in crows if r["spectrum"] == "E_u" and r["grid"] == N and r["tol"] == tol]
            ax.plot([r["t"] for r in rs], [r["k_c"] for r in rs], label=r"$N=%d$ vs $%d$" % (N, fine))
        ax.set_xlabel(r"$t$"); ax.set_ylabel(r"$k_c$ (shell index)"); ax.legend()
        fig.savefig(os.path.join(png, "cutoff_E_u_tol%g.png" % tol), dpi=110); plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
