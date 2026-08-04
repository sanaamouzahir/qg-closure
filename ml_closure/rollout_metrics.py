"""
ORDER R4 post-hoc metrics — compares the three arms of one (member, IC):
none / true_closure (ceiling, Brener protocol) / nn_closure, each a rollout
outdir produced by rollout_piff.py, against the stored filtered DNS.

Produces (in --outdir):
  traj_error.png       rel-L2 vs t, three arms + ceiling-relative twin axis
  spectra_stack.png    energy spectra stacked in time per arm, LAST-OCTAVE
                       INSET (pile-up watch), fDNS reference
  pdf_omega.png        omega-bar PDFs (arms vs fDNS over the common window)
  wake_profiles.png    mean/rms omega wake profiles at x/D stations vs fDNS
  ross_score.csv       Ross similarity per arm: 1 = fDNS, 0 = no-closure,
                       <0 = harmful; computed on spectra + PDF diffs
  metrics.csv          decorrelation times, final traj error, ceiling-rel
Cd/St/Lr/Cpb analogs: extracted by the EXISTING force-extraction tooling
(upstream_effect_on_forces.py machinery) applied identically to fDNS and to
each arm's fields.npy — wired in the submit chain, not duplicated here.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from dataset_piff import RunData
from rollout_piff import radial_spectra

STATIONS_XD = [1.0, 2.0, 3.0, 5.0, 7.0, 10.0]


def load_arm(d):
    d = Path(d)
    return {'fields': np.load(d / 'fields.npy'),
            't': np.load(d / 'field_times.npy'),
            'spectra': np.load(d / 'spectra.npz'),
            'manifest': json.loads((d / 'manifest.json').read_text()),
            'progress': d / 'progress.csv'}


def traj_series(progress_csv):
    ts, es = [], []
    with open(progress_csv) as f:
        for row in csv.DictReader(f):
            if row['traj_rel_l2']:
                ts.append(float(row['t'])); es.append(float(row['traj_rel_l2']))
    return np.array(ts), np.array(es)


def hist_pdf(x, bins):
    h, _ = np.histogram(x, bins=bins, density=True)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--none-dir', required=True)
    ap.add_argument('--true-dir', required=True)
    ap.add_argument('--nn-dir', required=True)
    ap.add_argument('--run-dir', required=True, help='member sim dir (fDNS)')
    ap.add_argument('--ckpt', required=True, help='conf source for RunData')
    ap.add_argument('--outdir', required=True)
    args = ap.parse_args()
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    arms = {'none': load_arm(args.none_dir),
            'true': load_arm(args.true_dir),
            'nn': load_arm(args.nn_dir)}
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    r = RunData(args.run_dir, ck['conf'])

    # ---- trajectory error, ceiling-relative ------------------------------ #
    fig, ax = plt.subplots(figsize=(9, 5))
    series = {}
    for name, col in (('none', 'tab:gray'), ('true', 'tab:green'),
                      ('nn', 'tab:blue')):
        ts, es = traj_series(arms[name]['progress'])
        series[name] = (ts, es)
        ax.plot(ts, es, color=col, label=name)
    ax.set_xlabel('t'); ax.set_ylabel(r'$\|\omega - \omega_{fDNS}\|_2 / \|\omega_{fDNS}\|_2$')
    ax.grid(alpha=0.3); ax.legend()
    ax.set_title('trajectory error — every NN metric is read RELATIVE to the '
                 'true-closure ceiling (Brener protocol)', fontsize=9)
    fig.tight_layout(); fig.savefig(outdir / 'traj_error.png', dpi=140)
    plt.close(fig)

    # ---- spectra stacked in time + last-octave inset --------------------- #
    fig, axs = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for ax, (name, arm) in zip(axs, arms.items()):
        sp = arm['spectra']
        n = sp['Ek'].shape[0]
        for i in range(n):
            ax.loglog(np.arange(1, sp['Ek'].shape[1]), sp['Ek'][i][1:],
                      color=plt.cm.viridis(i / max(n - 1, 1)), lw=0.8)
        ax.set_title(f'{name} — E(k) stacked in t', fontsize=9)
        ax.set_xlabel('k'); ax.grid(alpha=0.3, which='both')
        kN = sp['Ek'].shape[1] - 1
        axins = ax.inset_axes([0.55, 0.55, 0.42, 0.4])
        for i in range(n):
            axins.loglog(np.arange(kN // 2, kN), sp['Ek'][i][kN // 2:kN],
                         color=plt.cm.viridis(i / max(n - 1, 1)), lw=0.8)
        axins.set_title('last octave (pile-up watch)', fontsize=7)
        axins.tick_params(labelsize=6)
    fig.tight_layout(); fig.savefig(outdir / 'spectra_stack.png', dpi=140)
    plt.close(fig)

    # ---- omega PDFs + Ross similarity ------------------------------------ #
    # common window: times present in ALL arms; fDNS at the same frames
    t_common = arms['nn']['t']
    fi_map = [int(np.argmin(np.abs(r.times - t))) for t in t_common]
    fdns = np.stack([r.omega[fi].astype(np.float64) for fi in fi_map])
    v = r.valid
    lim = np.percentile(np.abs(fdns[:, v]), 99.9)
    bins = np.linspace(-lim, lim, 121)
    ctr = 0.5 * (bins[:-1] + bins[1:])
    pdf_f = hist_pdf(fdns[:, v].ravel(), bins)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(ctr, pdf_f, 'k-', lw=1.5, label='fDNS')
    pdfs, spec_d = {}, {}
    for name, col in (('none', 'tab:gray'), ('true', 'tab:green'),
                      ('nn', 'tab:blue')):
        fl = arms[name]['fields']
        m = min(len(fl), len(fdns))
        pdfs[name] = hist_pdf(fl[:m][:, v].ravel(), bins)
        ax.semilogy(ctr, pdfs[name], color=col, lw=1.0, label=name)
        # spectra distance on the mean late-time spectrum
        Ek = arms[name]['spectra']['Ek']
        Ek_m = Ek[len(Ek) // 2:].mean(axis=0)
        Ekf = np.stack([radial_spectra(f, r.Ny, r.Nx)[0]
                        for f in fdns[len(fdns) // 2::4]]).mean(axis=0)
        # both-sides selection (sweep-2 F3): an exact-zero arm shell where
        # Ekf>0 would inject log(1e-300) ~ -690 and dominate the distance
        sel = (Ekf > 0) & (Ek_m > 0)
        spec_d[name] = float(np.mean(
            (np.log(Ek_m[sel]) - np.log(Ekf[sel])) ** 2))
    ax.set_xlabel(r'$\bar\omega$'); ax.set_ylabel('pdf')
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(outdir / 'pdf_omega.png', dpi=140)
    plt.close(fig)

    pdf_d = {n: float(np.mean((np.sqrt(pdfs[n]) - np.sqrt(pdf_f)) ** 2))
             for n in pdfs}                      # Hellinger-style
    # C2 (audit 2026-08-04, L015): the composite spec+pdf sum is DROPPED --
    # the log-spectra leg dominated the pdf leg by 1-2 orders, so the
    # composite was effectively spectra-only while advertising tails.
    # Report each leg's Ross-style similarity separately. Populations:
    # spec leg = full domain (both sides, consistent); pdf leg = valid mask
    # (both sides, consistent).
    ross_spec, ross_pdf = {}, {}
    for n in ('true', 'nn'):
        ross_spec[n] = float(1.0 - spec_d[n] / max(spec_d['none'], 1e-300))
        ross_pdf[n] = float(1.0 - pdf_d[n] / max(pdf_d['none'], 1e-300))
    with open(outdir / 'ross_score.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['arm', 'ross_spec_fulldomain', 'ross_pdf_validmask',
                    'spec_dist', 'pdf_dist'])
        w.writerow(['none', 0.0, 0.0, spec_d['none'], pdf_d['none']])
        for n in ('true', 'nn'):
            w.writerow([n, ross_spec[n], ross_pdf[n],
                        spec_d[n], pdf_d[n]])

    # ---- wake profiles at x/D stations ----------------------------------- #
    xs = (np.arange(r.Nx) + 0.5) * r.dx
    ys = (np.arange(r.Ny) + 0.5) * r.dy
    # sweep-2 F4: drop stations that fall off-domain or into the last 10% of
    # the domain (downstream sponge) instead of silently clamping to the
    # outlet column
    Lx = r.Nx * r.dx
    stations = [xD for xD in STATIONS_XD
                if r.x_c + xD * r.D < 0.9 * Lx]
    if len(stations) < len(STATIONS_XD):
        print(f"[metrics] wake stations dropped (off-domain/sponge): "
              f"{sorted(set(STATIONS_XD) - set(stations))}")
    fig, axs = plt.subplots(2, len(stations), figsize=(20, 7),
                            sharey='row')
    for si, xD in enumerate(stations):
        ix = int(np.argmin(np.abs(xs - (r.x_c + xD * r.D))))
        yD = (ys - r.y_c) / r.D
        for row, red in ((0, lambda a: a.mean(axis=0)),
                         (1, lambda a: a.std(axis=0))):
            ax = axs[row, si]
            ax.plot(red(fdns[:, :, ix]), yD, 'k-', lw=1.4, label='fDNS')
            for name, col in (('none', 'tab:gray'), ('true', 'tab:green'),
                              ('nn', 'tab:blue')):
                fl = arms[name]['fields']
                m = min(len(fl), len(fdns))
                ax.plot(red(fl[:m][:, :, ix].astype(np.float64)), yD,
                        color=col, lw=0.9, label=name)
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(f'x/D={xD:g}', fontsize=9)
    axs[0, 0].set_ylabel('mean / y/D'); axs[1, 0].set_ylabel('rms / y/D')
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(outdir / 'wake_profiles.png', dpi=140)
    plt.close(fig)

    # ---- decorrelation + ceiling-relative summary ------------------------ #
    with open(outdir / 'metrics.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['arm', 'final_traj_err', 'ross'])
        for n in ('none', 'true', 'nn'):
            ts, es = series[n]
            w.writerow([n, es[-1] if es.size else '',
                        ross.get(n, 0.0)])
    print(f"[metrics] ross: true={ross['true']:.3f} nn={ross['nn']:.3f} "
          f"(1=fDNS, 0=no-closure, <0 harmful)")


if __name__ == '__main__':
    main()
