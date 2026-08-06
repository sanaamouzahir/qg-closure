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

    # ---- low-k open-loop energy budget (Sanaa 2026-08-04) ----------------
    # Certificate for the closure arms' low-k over-energization: cumulative
    # energy injection int -<psi,Pi> dt (recorded per step, valid-px mean)
    # vs the arm's time-avg low-k (k<=30) KE excess over the none arm.
    # Open-loop backscatter: recorded Pi injects at the delivery scale
    # regardless of state -- no feedback to shut it off; it compounds over
    # periods. Known open-loop limitation, NOT a closure-concept defect
    # (the state-dependent NN is the fix). Named here, not left to a
    # referee. Units: energy per valid px (L002: s_E shells are
    # |fft2(field*vm)|^2 sums -> KE/valid-px = sum/(2 N^2 n_valid)).
    _bud = {}
    for a in arm_names:
        if a == 'none':      # nothing injected -- its scal is diagnostic only
            continue
        pt = Path(dirs[a]) / 'pi_timeseries.npz'
        if pt.exists() and 'n_valid' in Z[a].files:
            zz = np.load(pt)
            sc_ = np.asarray(zz['scal'], dtype=np.float64)
            _bud[a] = (sc_[:, 0], np.cumsum(sc_[:, 3]) * float(S['dt']))
    if _bud:
        n_val = int(Z['raw']['n_valid'])
        Nc2 = float(Nc) ** 2
        fig, axb = plt.subplots(figsize=(9, 5))
        klo = 30
        eno = Z['none']['arm_s_E'][:klo + 1].sum()
        for a in _bud:
            tvb, cum = _bud[a]
            axb.plot(tvb, cum, color=COLS[a], lw=1.3,
                     label=f'{a}: cumulative -<psi,Pi> injection')
            exc = (Z[a]['arm_s_E'][:klo + 1].sum() - eno) / (2 * Nc2 * n_val)
            axb.axhline(exc, color=COLS[a], ls='--', lw=1.0,
                        label=f'{a}: low-k (k<={klo}) KE excess vs none '
                              f'(time-avg)')
        axb.set_xlabel('t')
        axb.set_ylabel('energy per valid px')
        axb.set_title('open-loop energy budget: injected vs low-k excess  '
                      '[population: valid mask]', fontsize=10)
        axb.grid(alpha=0.3); axb.legend(fontsize=8)
        fig.suptitle(f'[{stamp}]', fontsize=8, y=0.99)
        fig.tight_layout()
        fig.savefig(out / 'energy_budget_lowk.png', dpi=140)
        plt.close(fig)
        # NOTE: `lines` is initialized later (forces section) -- stash the
        # note and append it after init (job 19647997 UnboundLocalError)
        _bud_note = ('open-loop budget: see energy_budget_lowk.png '
                     '(cumulative injection vs low-k excess; open-loop '
                     'backscatter compounds -- known experiment limitation, '
                     'state-dependent NN is the fix)')
    else:
        _bud_note = None

    # ---- forces: C_D(t), C_L(t), Strouhal ---------------------------------
    have_forces = np.isfinite(float(Z['raw']['eta_pen']))
    lines = [f'tandem a-posteriori stats  {Path(args.run_dir).name}  [{stamp}]',
             f'truth-consistency rel(Z_raw, Z_none) = {cons:.2e}']
    if _bud_note:
        lines.append(_bud_note)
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
            # Strouhal, PROPER estimator (Sanaa 2026-08-04: the raw-bin
            # argmax at a 3-cycle window has ~0.07 St grid resolution --
            # 0.142/0.071 were grid points 2 and 1, an estimator artifact,
            # not dynamics). Hann + 32x zero-padded periodogram + parabolic
            # peak interpolation, cross-checked by mean up-crossing period.
            dtx = float(np.median(np.diff(tv)))
            x = (cls - cls.mean()) * np.hanning(len(cls))
            nfft = int(2 ** np.ceil(np.log2(32 * len(cls))))
            P = np.abs(np.fft.rfft(x, n=nfft)) ** 2  # population: C_L series
            fr = np.fft.rfftfreq(nfft, d=dtx)
            ip = 1 + int(np.argmax(P[1:]))
            if 1 <= ip < len(P) - 1:      # parabolic refinement
                a_, b_, c_ = np.log(np.maximum(P[ip - 1:ip + 2], 1e-300))
                dd = a_ - 2 * b_ + c_
                f_pk = float(fr[ip] + (0.5 * (a_ - c_) / dd if dd != 0
                                       else 0.0) * (fr[1] - fr[0]))
            else:
                f_pk = float(fr[ip])
            Um = float(np.mean(U_of(tv)))
            St = f_pk * D / Um
            # cross-check: mean period between up-crossings of zero-mean C_L
            zc = np.flatnonzero((cls[:-1] - cls.mean() < 0)
                                & (cls[1:] - cls.mean() >= 0))
            St_zc = (D / Um / (dtx * float(np.mean(np.diff(zc))))
                     if zc.size >= 3 else float('nan'))
            n_cyc = f_pk * dtx * len(cls)
            flag = '' if (np.isfinite(St_zc)
                          and abs(St - St_zc) / max(St_zc, 1e-9) < 0.10
                          and n_cyc >= 5) else ' (UNRELIABLE window)'
            axs[2].loglog(fr[1:], P[1:], color=COLS[src], lw=0.9,
                          label=f'{src} St={St:.3f} zc={St_zc:.3f} '
                                f'{n_cyc:.1f}cyc{flag}')
            st_rows.append((src, float(np.mean(cds)),
                            float(np.std(cls)), St, St_zc,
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
        lines.append('NOTE: truth force = FINE-grid Brinkman (valid); St = '
                     'padded+interpolated periodogram, zc = up-crossing '
                     'cross-check (flagged UNRELIABLE if >10% apart or <5 '
                     'cycles); arm C_L phase drifts after decorrelation')
        lines.append(f"{'src':<7}{'mean_CD':>9}{'std_CL':>9}{'St':>7}"
                     f"{'St_zc':>7}{'spikebias':>10}")
        for src, mcd, scl, st, stzc, bias in st_rows:
            lines.append(f'{src:<7}{mcd:>9.3f}{scl:>9.3f}{st:>7.3f}'
                         f'{stzc:>7.3f}{bias:>10.3f}')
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

    # ---- wake momentum indicator (NOT a C_D -- see THE C_D RULING in
    # analysis/paper_plots/pp_posteriori.py, resolved 2026-08-05).
    # The adopted drag is the Brinkman integral above. This block used to
    # print a single station and call it "momentum-deficit C_D", which
    # invited the reader to treat a 71%-discrepant number as a rival
    # estimate. It is not one: the omega-psi formulation has no pressure
    # field, so the control-volume balance cannot be closed here, and the
    # sweep below shows directly that it is not closed -- a station-
    # independent answer is the signature of a valid CV, and this varies
    # by ~2.5x with no plateau. Printed as a sweep so the scatter, which
    # IS the finding, cannot be mistaken for a measurement.
    # The Reynolds normal-stress term (Antonia & Rajagopalan 1990) is
    # included: s_u2/s_v2 were stored all along and the old expression
    # ignored them. Material (0.517 -> 0.604 at x/D = 8), not sufficient.
    lines.append(f'flow dir {"+x" if edir > 0 else "-x"}; measured U_inf '
                 f'(signed, upstream truth) = {U_inf:.4f}')
    lines.append('wake momentum indicator (NOT C_D; adopted drag is the '
                 'Brinkman integral) -- station sweep, |y-y_c|<=3D:')
    _stations = (2., 3., 4., 5., 6., float(args.wake_station_D), 10., 12.)
    lines.append('  src     ' + ''.join(f'x/D={s:<5.0f}' for s in _stations))
    for src in ('truth',) + arm_names:
        zsrc = Z['raw'] if src == 'truth' else Z[src]
        pre = src if src == 'truth' else 'arm'
        mu_u = zsrc[f'{pre}_s_u']
        uu = zsrc[f'{pre}_s_u2'] - mu_u ** 2
        vv = zsrc[f'{pre}_s_v2'] - zsrc[f'{pre}_s_v'] ** 2
        cells = []
        for s in _stations:
            ii = int(round((x_c + edir * s * D) / dx - 0.5)) % Nc
            ub = mu_u[band3, ii] / U_inf
            val = float(np.sum(ub * (1.0 - ub)) * dy)
            val += float(np.sum((vv[band3, ii] - uu[band3, ii])
                                / U_inf ** 2) * dy)
            cells.append(2.0 / D * val)
        arr = np.array(cells)
        lines.append(f'  {src:<7}' + ''.join(f'{c:>9.3f}' for c in cells)
                     + f'   spread={np.nanmax(arr) - np.nanmin(arr):.3f}')
    lines.append('C_p: deferred -- needs a pressure-Poisson solve in the '
                 'omega-psi formulation')
    body = '\n'.join(lines)
    (out / 'summary.md').write_text(body + '\n')
    print(body)
    print(f'[stats-figs] -> {out}')


if __name__ == '__main__':
    main()
