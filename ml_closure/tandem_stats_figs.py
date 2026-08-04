"""tandem_stats_figs.py -- a-posteriori statistics comparison for the
tandem trio (Sanaa 2026-08-03): C_D, C_L (Brinkman penalization integral +
momentum-deficit cross-check -- two independent estimates, L003), energy &
enstrophy spectra (filtered truth vs augmented vs bare), mean profiles per
x/D slice, Strouhal from C_L.

C_p is DEFERRED: the omega-psi formulation needs a pressure-Poisson solve;
say so rather than fake it.

Populations: spectra are valid-masked (recorded that way in stats.npz);
profiles/forces use the full coarse fields (population stated on figures).
Truth curves come from the raw arm's accumulator; the none arm's truth is
the consistency check (same fine trajectory => must match to fp).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ARMS = ('none', 'raw', 'ylp75')
CODE_VERSION = 'figs-f902f13-convlock'
COLS = {'none': '0.4', 'raw': 'tab:blue', 'ylp75': 'tab:red',
        'pres': 'tab:green', 'truth': 'k'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--none-dir', required=True)
    ap.add_argument('--raw-dir', required=True)
    ap.add_argument('--ylp75-dir', required=True)
    ap.add_argument('--pres-dir', default=None,
                    help='optional Pi+P_res arm stats dir -- 4th curve')
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--stations', default='1.5,3,5,8')
    ap.add_argument('--wake-station-D', type=float, default=8.0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    jid = os.environ.get('SLURM_JOB_ID', 'local')
    stamp = f'{CODE_VERSION} job {jid} ' + time.strftime('%Y-%m-%d %H:%M')
    dirs = {'none': args.none_dir, 'raw': args.raw_dir,
            'ylp75': args.ylp75_dir}
    if args.pres_dir and (Path(args.pres_dir) / 'stats.npz').exists():
        dirs['pres'] = args.pres_dir
    Z = {a: np.load(Path(d) / 'stats.npz') for a, d in dirs.items()}
    arm_names = tuple(dirs.keys())
    S = json.loads((Path(args.raw_dir) / 'summary.json').read_text())
    Nc = int(S['coarse_n'])
    x_c, y_c, dx, dy, D = [float(v) for v in Z['raw']['geom']]
    ys = (np.arange(Nc) + 0.5) * dy
    # flow direction + free-stream speed MEASURED from the truth mean field
    # (solver inlet convention need not be +x; blockage included) -- the
    # signed U_inf is the reference for both C_D projection and the
    # momentum-deficit ratio.
    mu_u_t = Z['raw']['truth_s_u']
    edir = 1.0 if float(np.mean(mu_u_t)) >= 0 else -1.0
    band3 = np.abs(ys - y_c) <= 3.0 * D
    ix_up = int(round((x_c - edir * 5.0 * D) / dx - 0.5)) % Nc
    U_inf = float(np.mean(mu_u_t[band3, ix_up]))          # signed
    print(f'[stats-figs] flow direction {"+x" if edir > 0 else "-x"}, '
          f'measured U_inf = {U_inf:.4f} (signed) at x/D = {-5.0 * edir:g}')

    # geometry from the run dir config (dx, centers) via the stored chi
    chi = Z['raw']['chi']
    ys_idx, xs_idx = np.where(chi > 0.5)
    # U(t0..) for normalization
    ut = Path(args.run_dir) / 'U_of_t.npz'
    if ut.exists():
        uz = np.load(ut)
        keys = list(uz.files)
        tk = next((k for k in keys if k.lower() in ('t', 'times', 'time')),
                  keys[0])
        uk = next((k for k in keys if k.lower() in ('u', 'u_of_t', 'vel')),
                  keys[1 if keys[0] == tk else 0])
        t_tab, u_tab = uz[tk].reshape(-1), uz[uk].reshape(-1)
    else:
        t_tab, u_tab = None, None

    def U_of(tv):
        if t_tab is None:
            # C3 (audit 2026-08-04): no hardcoded 2.0 -- fall back to the
            # MEASURED |U_inf| (blockage-included), so both C_D estimates
            # share a normalization basis when the table is absent
            print(f'[stats-figs] WARNING: no U_of_t.npz -- C_D normalized '
                  f'by measured |U_inf|={abs(U_inf):.4f}, not table U',
                  flush=True)
            return np.full_like(np.asarray(tv, dtype=float), abs(U_inf))
        return np.interp(tv, t_tab, u_tab)

    # consistency check: truth accumulators must agree across arms (same
    # fine trajectory) -- L003
    tZr = Z['raw']['truth_s_Z']
    tZn = Z['none']['truth_s_Z']
    cons = float(np.linalg.norm(tZr - tZn) / max(np.linalg.norm(tZr), 1e-30))
    print(f'[stats-figs] truth-consistency (raw vs none Z(k)): '
          f'rel {cons:.2e}')

    # ---- spectra: E(k), Z(k) -- truth vs arms (valid-masked) --------------
    # M5: the accumulator clamps all corner modes (|k| up to sqrt(2)*Nyq)
    # into the last shell -- drop it from plots/ratios
    tZr = tZr[:-1]
    k = np.arange(len(tZr))
    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    for row, (skey, name) in enumerate(
            [('s_E', 'energy E(k)'), ('s_Z', 'enstrophy Z(k)')]):
        ax, axr = axs[row]
        tru = Z['raw'][f'truth_{skey}'][:len(k)]
        ax.loglog(k[1:], tru[1:], 'k-', lw=1.6, label='filtered truth')
        for a in arm_names:
            arm = Z[a][f'arm_{skey}'][:len(k)]
            ax.loglog(k[1:], arm[1:], color=COLS[a], lw=1.1, label=a)
            axr.semilogx(k[1:], arm[1:] / np.maximum(tru[1:], 1e-30),
                         color=COLS[a], lw=1.1, label=a)
        # band-averaged overlay (Sanaa 2026-08-04): mean level per metric
        # band, drawn as thick translucent steps ON TOP of the shells --
        # kills valley-shell noise without hiding the shell detail
        _bands = [(1, 25), (25, 50), (50, 100), (100, 240),
                  (240, len(k))]
        for a in arm_names:
            arm = Z[a][f'arm_{skey}'][:len(k)]
            for lo, hi in _bands:
                ax.hlines(arm[lo:hi].mean(), lo, hi - 1, color=COLS[a],
                          lw=3.0, alpha=0.35)
                tm = tru[lo:hi].mean()
                axr.hlines(arm[lo:hi].mean() / max(tm, 1e-30), lo, hi - 1,
                           color=COLS[a], lw=3.0, alpha=0.35)
        for lo, hi in _bands:
            ax.hlines(tru[lo:hi].mean(), lo, hi - 1, color='k', lw=3.0,
                      alpha=0.35)
        ax.set_title(f'{name}, time-avg, VALID-masked '
                     f'(thick steps = band means)', fontsize=10)
        ax.set_xlabel('k shell'); ax.legend(fontsize=8); ax.grid(alpha=0.3)
        axr.axhline(1.0, color='k', lw=0.8)
        axr.set_ylim(0, 2); axr.set_xlabel('k shell')
        axr.set_title(f'{name} ratio to truth (steps = band-mean ratio)',
                      fontsize=10)
        axr.legend(fontsize=8); axr.grid(alpha=0.3)
    fig.suptitle(f'a-posteriori spectra  {Path(args.run_dir).name}  '
                 f'({S["periods"]} periods)  [{stamp}]', fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'spectra_energy_enstrophy.png', dpi=140)
    plt.close(fig)

    # ---- forces: C_D(t), C_L(t), Strouhal ---------------------------------
    have_forces = np.isfinite(float(Z['raw']['eta_pen']))
    lines = [f'tandem a-posteriori stats  {Path(args.run_dir).name}  [{stamp}]',
             f'truth-consistency rel(Z_raw, Z_none) = {cons:.2e}']
    if have_forces:
        fig, axs = plt.subplots(1, 3, figsize=(17, 4.5))
        st_rows = []
        for src in ('truth',) + arm_names:
            zsrc = Z['raw'] if src == 'truth' else Z[src]
            if src == 'truth':
                # FINE-grid Brinkman reference (Sanaa v2): the coarse-chi
                # integral on the filtered field is invalid (not penalized-
                # equilibrated; measured 103 vs fine 1.75). C1 (audit
                # 2026-08-04, L010): NO silent fallback to the known-wrong
                # truth_forces -- hard-fail instead.
                if not ('truth_fine_forces' in zsrc.files
                        and zsrc['truth_fine_forces'].size):
                    sys.exit('[stats-figs] truth_fine_forces missing/empty '
                             '-- refusing the 50-100x inflated coarse-chi '
                             'truth_forces fallback (L010). Rerun the arm '
                             'with fine-force recording.')
                F = zsrc['truth_fine_forces']
            else:
                F = zsrc['arm_forces']
            tv, fx, fy = F[:, 0], F[:, 1], F[:, 2]
            # drag projected along the MEASURED flow direction (K&S force
            # is a vector; edir from the truth mean field). FPC-const: U(t)
            # constant => C_D(t) fluctuation is pure flow unsteadiness.
            qn = 0.5 * U_of(tv) ** 2 * D
            cd, cl = edir * fx / qn, fy / qn
            # STARTUP EXCLUSION (Sanaa 2026-08-03): the coarse IC is
            # filtered truth, NOT the penalized equilibrium -- the Brinkman
            # integral is huge until the penalty relaxes it. Stats exclude
            # t - t0 < 0.1; the full series stays plotted (spike visible).
            sel = (tv - tv[0]) >= 0.1
            axs[0].plot(tv, cd, color=COLS[src], lw=0.9, label=src)
            axs[1].plot(tv, cl, color=COLS[src], lw=0.9, label=src)
            cds, cls = cd[sel], cl[sel]
            # Strouhal from C_L spectrum (settled window)
            dtx = float(np.median(np.diff(tv)))
            P = np.abs(np.fft.rfft(cls - cls.mean())) ** 2  # population: C_L scalar series
            fr = np.fft.rfftfreq(len(cls), d=dtx)
            f_pk = float(fr[1:][np.argmax(P[1:])])
            St = f_pk * D / float(np.mean(U_of(tv)))
            axs[2].loglog(fr[1:], P[1:], color=COLS[src], lw=0.9,
                          label=f'{src} St={St:.3f}')
            st_rows.append((src, float(np.mean(cds)),
                            float(np.std(cls)), St,
                            float(np.mean(cd) - np.mean(cds))))
        axs[0].set_title('C_D(t)  [Brinkman integral / (0.5 U(t)^2 D)]',
                         fontsize=9)
        axs[1].set_title('C_L(t)', fontsize=10)
        axs[2].set_title('C_L spectrum -> Strouhal', fontsize=10)
        for ax in axs:
            ax.grid(alpha=0.3); ax.legend(fontsize=8)
            ax.set_xlabel('t' if ax is not axs[2] else 'f')
        fig.suptitle(f'[{stamp}]', fontsize=8, y=0.99)
        fig.tight_layout()
        fig.savefig(out / 'forces_cd_cl.png', dpi=140)
        plt.close(fig)
        lines.append('NOTE: truth force = FINE-grid Brinkman (valid); arm '
                     'St values at a 3-cycle window have ~0.1 frequency '
                     'resolution + post-decorrelation drift -- do not read '
                     'arm St from this table')
        lines.append(f"{'src':<7}{'mean_CD':>9}{'std_CL':>9}{'St':>7}"
                     f"{'spikebias':>10}")
        for src, mcd, scl, st, bias in st_rows:
            lines.append(f'{src:<7}{mcd:>9.3f}{scl:>9.3f}{st:>7.3f}'
                         f'{bias:>10.3f}')
        lines.append('(stats exclude t-t0<0.1 startup; spikebias = '
                     'full-mean minus settled-mean C_D)')
    else:
        lines.append('Brinkman forces unavailable (penalty param not '
                     'found); momentum-deficit C_D only')

    # ---- mean profiles per x/D slice (downstream = flow direction) --------
    stations = [float(s) for s in args.stations.split(',')]
    fig, axs = plt.subplots(3, len(stations),
                            figsize=(4.2 * len(stations), 11),
                            sharey='row')
    for j, sD in enumerate(stations):
        ix = int(round((x_c + edir * sD * D) / dx - 0.5)) % Nc
        for row, (fld, name) in enumerate(
                [('s_u', 'mean u'), ('s_u2', 'rms u'), ('s_om', 'mean omega')]):
            ax = axs[row, j]
            for src in ('truth',) + arm_names:
                zsrc = Z['raw'] if src == 'truth' else Z[src]
                m = zsrc[f'{src}_{fld}'] if src == 'truth' \
                    else zsrc[f'arm_{fld}']
                prof = m[:, ix]
                if fld == 's_u2':
                    mu = (Z['raw']['truth_s_u'] if src == 'truth'
                          else zsrc['arm_s_u'])[:, ix]
                    prof = np.sqrt(np.maximum(prof - mu ** 2, 0.0))
                ax.plot(prof, (ys - y_c) / D, color=COLS[src], lw=1.0,
                        label=src if (row == 0 and j == 0) else None)
            if row == 0 and j == 0:
                ax.legend(fontsize=8)
            ax.set_title(f'{name}  x/D={sD:g}', fontsize=9)
            ax.grid(alpha=0.3)
            ax.set_ylim(-4, 4)
    axs[0, 0].set_ylabel('(y - y_c)/D')
    fig.suptitle(f'mean profiles per slice  {Path(args.run_dir).name}  '
                 f'[full coarse field population]  [{stamp}]', fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'profiles_slices.png', dpi=140)
    plt.close(fig)

    # ---- momentum-deficit C_D cross-check (control volume, mean wake) -----
    ixw = int(round((x_c + edir * args.wake_station_D * D) / dx - 0.5)) % Nc
    lines.append(f'flow dir {"+x" if edir > 0 else "-x"}; measured U_inf '
                 f'(signed, upstream truth) = {U_inf:.4f}')
    lines.append(f'momentum-deficit C_D at downstream x/D='
                 f'{args.wake_station_D:g} (|y-y_c|<=3D, ratio to signed '
                 f'U_inf):')
    for src in ('truth',) + arm_names:
        zsrc = Z['raw'] if src == 'truth' else Z[src]
        ub = (zsrc[f'{src}_s_u'] if src == 'truth'
              else zsrc['arm_s_u'])[band3, ixw] / U_inf
        cd_md = float(2.0 / D * np.sum(ub * (1.0 - ub)) * dy)
        lines.append(f'  {src:<7}{cd_md:>8.3f}')
    lines.append('C_p: deferred -- needs a pressure-Poisson solve in the '
                 'omega-psi formulation')
    body = '\n'.join(lines)
    (out / 'summary.md').write_text(body + '\n')
    print(body)
    print(f'[stats-figs] -> {out}')


if __name__ == '__main__':
    main()
