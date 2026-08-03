"""
diag_transfer_budgets.py -- transfer budgets of the TRUE Pi' targets
(Sanaa order 2026-07-30, pre-registration for the enstrophy-in-loss decision).

8 scalars + 8 spectra, truth-only (no model in the loop):
    <omega_bar, Pi'>   -> Sigma_Z = +<omega,Pi>   (resolved-ENSTROPHY tendency;
                                                   < 0 = forward transfer/sink)
    <psi_bar,   Pi'>   -> Sigma_E = -<psi,Pi>     (resolved-ENERGY tendency;
                                                   > 0 = backscatter)
each over (a) the full valid domain and (b) the three v3r regions
    region 0 = body       [-1.5, 1.5) D   (Sanaa's "region 1")
    region 1 = formation  [ 1.5, 6.0) D   (Sanaa's "region 2")
    region 2 = rest        elsewhere      (Sanaa's "region 3")
pooled over all frames in [t_train_lo, t_val_hi) of every data.runs member.

The question under test: is backscatter (Sigma_E > 0) confined to body +
formation and the forward/enstrophy sink to formation + rest -- i.e. can a
future energy/enstrophy loss penalty be evaluated per region instead of on
the (potentially cancellation-masked) full domain?

Conventions -- all inherited from training via RunData, never re-derived:
  * Pi' = dealias-corrected targets (data.dealias_correct_pi from the conf;
    the [dlz-corr] magnitude prints at load).
  * +Pi is the solver source sign (proof-check sweep 2 verdict), so
    d(Z_res)/dt|_sgs = <omega,Pi> and d(E_res)/dt|_sgs = -<psi,Pi>.
  * psi = spectral inverse Laplacian of omega_bar, k=0 mode -> 0 -- the same
    construction as the v3 psi input plane (omega = lap(psi) convention).
  * Per-frame nondimensionalization with (U(t_n), D) exactly as
    normalize_fields: omega* = omega D/U, Pi* = Pi D^2/U^2, psi* = psi/(U D)
    -- required for pooling across the non-stationary ensemble.
  * Masks: the TRAINING valid mask (sponge strips + filtered-sponge support +
    body interior + upstream reflection strip excluded). Regions intersect
    it; "full" = valid = the exact union of the three regions.

Scalars are reported two ways per region: INTENSITY (mean over the region's
valid pixels -- the fair cross-region comparison; region areas differ by
>10x) and INTEGRAL (sum * dx * dy -- the budget share; intensities weighted
by area). Each is further split into positive / negative pointwise parts:
a small net can hide large cancellation, and "virtually no backscatter in
region 3" is a claim about the POSITIVE part there, not about the net.

Spectra: masked-FFT co-spectra per region,
    T_Z(k) =  sum_shell Re[ conj(FFT(m*omega*)) FFT(m*Pi*) ] * norm
    T_E(k) = -sum_shell Re[ conj(FFT(m*psi*))   FFT(m*Pi*) ] * norm
normalized so that sum_k T(k) == the region's intensity scalar exactly
(m^2 = m for an indicator; consistency asserted per frame). The indicator
mask convolves in k (leakage redistributes ACROSS shells but conserves the
sum) -- shapes are indicative, integrals exact. Shells = integer mode
number of the isotropic square domain.

CPU-only (FFTs, f64) -- diagnostics never GPU: all.q, thread-capped.
Run FROM ml_closure/ (flat sibling imports):
    python diag_transfer_budgets.py --conf conf_piff_fpc_cnn_v3r.yaml
    python diag_transfer_budgets.py --conf conf_piff_cape_cnn_v3r.yaml
Outputs: pngs/transfer_budgets_<conf-stem>/ (2 figures + summary .txt),
csvs_and_npz/transfer_budgets_<conf-stem>.npz (per-frame series + spectra),
yamls/transfer_budgets_<conf-stem>/summary.yaml.
"""

import argparse
import copy
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml

from dataset_piff import RunData, load_conf, _f

REGION_NAMES = ['body', 'formation', 'rest']    # v3r 0/1/2 == Sanaa's 1/2/3
DOMAIN_NAMES = ['full'] + REGION_NAMES


def build_shells(Ny, Nx, dy, dx):
    """Integer-mode-number shell index map for the isotropic square domain."""
    ky = 2.0 * np.pi * np.fft.fftfreq(Ny, d=dy)
    kx = 2.0 * np.pi * np.fft.fftfreq(Nx, d=dx)
    kmag = np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
    dk = 2.0 * np.pi / (Nx * dx)
    shell = np.rint(kmag / dk).astype(np.int64)
    return shell, int(shell.max()) + 1, dk


def frame_budgets(om_s, psi_s, pi_s, masks, npix, shell, nsh, ntot):
    """One frame's scalars + spectra for every domain in `masks`.
    Returns dicts keyed by domain name. Scalars are INTENSITIES (per valid
    pixel of the domain); spectra sum to the intensity exactly."""
    scal, spec = {}, {}
    for name, m in masks.items():
        n = npix[name]
        pz = om_s[m] * pi_s[m]                    # pointwise enstrophy transfer
        pe = -(psi_s[m] * pi_s[m])                # pointwise energy transfer
        scal[name] = dict(
            Z_net=pz.mean(), Z_pos=pz[pz > 0].sum() / n, Z_neg=pz[pz < 0].sum() / n,
            E_net=pe.mean(), E_pos=pe[pe > 0].sum() / n, E_neg=pe[pe < 0].sum() / n,
        )
        mf = m.astype(np.float64)
        oh = np.fft.fft2(om_s * mf)
        ph = np.fft.fft2(psi_s * mf)
        gh = np.fft.fft2(pi_s * mf)
        norm = 1.0 / (ntot * ntot) * (ntot / n)   # sum_k == per-pixel intensity
        TZ = np.bincount(shell.ravel(),
                         weights=((oh.conj() * gh).real * norm).ravel(),
                         minlength=nsh)
        TE = -np.bincount(shell.ravel(),
                          weights=((ph.conj() * gh).real * norm).ravel(),
                          minlength=nsh)
        if not np.isclose(TZ.sum(), scal[name]['Z_net'], rtol=1e-8, atol=1e-14):
            raise AssertionError(f"{name}: Parseval broken sum(T_Z)="
                                 f"{TZ.sum():.6e} vs {scal[name]['Z_net']:.6e}")
        spec[name] = dict(TZ=TZ, TE=TE)
    return scal, spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--conf', required=True)
    ap.add_argument('--stride', type=int, default=1,
                    help='frame stride within the pooling window (default all)')
    ap.add_argument('--ckpt', default=None,
                    help='PREDICTED-closure mode (Sanaa 2026-08-01): replace '
                         "the true Pi' with the model's physical-units "
                         'prediction per frame. Same budgets, same regions, '
                         'same nondim -- measures whether the MODEL transfers '
                         'match the truth budgets. Default None = truth mode, '
                         'bit-identical legacy.')
    ap.add_argument('--pred-kcut', type=float, default=None,
                    help='radial sharp lowpass on the PREDICTION, mode-number '
                         'shells |k| <= kcut (e.g. 180, 200), applied before '
                         'the budgets. Requires --ckpt.')
    ap.add_argument('--t-lo', type=float, default=None,
                    help='pooling-window override (default conf t_train_lo). '
                         'Window-mismatch test, Sanaa 2026-08-01.')
    ap.add_argument('--t-hi', type=float, default=None,
                    help='pooling-window override (default conf t_val_hi).')
    args = ap.parse_args()
    if args.pred_kcut is not None and args.ckpt is None:
        raise SystemExit('--pred-kcut requires --ckpt')

    conf = load_conf(args.conf)
    conf = copy.deepcopy(conf)
    conf.setdefault('model', {})['use_region_input'] = True   # force rd.region
    dc = conf['data']
    if not dc.get('dealias_correct_pi', False):
        raise ValueError("conf has dealias_correct_pi off -- the ruling says "
                         "budgets run on corrected Pi'; use a v3r conf")
    t_lo, t_hi = _f(dc['t_train_lo']), _f(dc['t_val_hi'])
    if args.t_lo is not None:
        t_lo = args.t_lo
    if args.t_hi is not None:
        t_hi = args.t_hi
    tag = f"transfer_budgets_{Path(args.conf).stem.replace('conf_piff_', '')}"
    if args.t_lo is not None or args.t_hi is not None:
        tag += f"_w{t_lo:g}-{t_hi:g}"
    model = None
    if args.ckpt:
        import torch
        from model_cnn import PiffCNN
        ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
        model = PiffCNN(ck['conf'])
        model.load_state_dict(ck['model'])
        model.eval()
        tag += f"_pred_{Path(args.ckpt).resolve().parent.name}"
        if args.pred_kcut is not None:
            tag += f'_k{int(args.pred_kcut)}'
    png_dir = Path('pngs') / tag
    png_dir.mkdir(parents=True, exist_ok=True)
    yml_dir = Path('yamls') / tag
    yml_dir.mkdir(parents=True, exist_ok=True)
    npz_out = Path('csvs_and_npz') / f'{tag}.npz'
    npz_out.parent.mkdir(parents=True, exist_ok=True)

    store = {}                       # flat npz payload
    members = []
    pooled_scal = {d: [] for d in DOMAIN_NAMES}      # per-frame dicts, all members
    pooled_spec = {d: [] for d in DOMAIN_NAMES}
    pooled_win = []                  # 'train'/'val' per pooled frame (Sanaa
    #                                  2026-08-01: report split by population)
    t_tr_hi = _f(dc['t_train_hi'])

    for run_dir in dc['runs']:
        rd = RunData(run_dir, conf)
        members.append(rd.name)
        shell, nsh, dk = build_shells(rd.Ny, rd.Nx, rd.dy, rd.dx)
        ntot = rd.Ny * rd.Nx

        ky = 2.0 * np.pi * np.fft.fftfreq(rd.Ny, d=rd.dy)
        kx = 2.0 * np.pi * np.fft.fftfreq(rd.Nx, d=rd.dx)
        k2 = ky[:, None] ** 2 + kx[None, :] ** 2
        invlap = np.zeros_like(k2)
        invlap[k2 > 0] = -1.0 / k2[k2 > 0]

        masks = {'full': rd.valid}
        for i, rn in enumerate(REGION_NAMES):
            masks[rn] = (rd.region == i) & rd.valid
        npix = {name: int(m.sum()) for name, m in masks.items()}
        for name, n in npix.items():
            if n == 0:
                raise ValueError(f"{rd.name}: domain '{name}' has no valid pixel")
        assert npix['full'] == sum(npix[r] for r in REGION_NAMES), \
            "regions do not partition the valid mask"

        frames = [t for t in range(rd.T) if t_lo <= rd.times[t] < t_hi]
        frames = frames[::max(1, args.stride)]
        kcut_mask = None
        if args.pred_kcut is not None:
            kym = np.fft.fftfreq(rd.Ny) * rd.Ny
            kxm = np.fft.fftfreq(rd.Nx) * rd.Nx
            kmm = np.sqrt(kym[:, None] ** 2 + kxm[None, :] ** 2)
            kcut_mask = (kmm <= args.pred_kcut).astype(np.float64)
        print(f"[{rd.name}] {len(frames)} frames in [{t_lo},{t_hi}), "
              f"npix full/body/formation/rest = "
              + '/'.join(str(npix[d]) for d in DOMAIN_NAMES))

        mem_scal = {d: [] for d in DOMAIN_NAMES}
        mem_spec = {d: [] for d in DOMAIN_NAMES}
        for t in frames:
            U = float(rd.U_snap[t])
            om_s = rd.omega[t].astype(np.float64) * (rd.D / U)
            if model is None:
                # TRUTH === THE TRAINING TARGET, BY REUSE (Sanaa ruling
                # 2026-08-01, lessons-diagnostic-integrity): consume the
                # pipeline's own y (full_frame), never rebuild it beside
                # the pipeline. Certified reuse==rebuild on train+eval
                # frames by diag_target_reuse_assert (cert 19572816/17).
                pi_s = rd.full_frame(t)[1].numpy().astype(np.float64)
            else:
                # UNITS (2026-08-01 Sanaa-caught bug): predict_physical
                # returns Pi_hat* ALREADY NONDIM (sigma_loc was built from
                # nondim crop targets). Applying D^2/U^2 again suppressed
                # the prediction by c_t = D^2/U(t)^2 (~0.4 at U=2) and
                # manufactured the entire "transfer deficit" + the fake
                # coherence drop (c_t varies per frame in pooled spectra).
                # The model output is used AS-IS.
                import torch
                x, _, _, zeta, zeta_dot, _, lap_pl, psi_pl, reg_pl, sigc_pl = \
                    rd.full_frame(t)
                with torch.no_grad():
                    pi_s = model.predict_physical(
                        x[None], zeta[None],
                        zeta_dot[None] if model.use_zeta_dot else None,
                        lap_pl[None] if getattr(model, 'use_lap_input', False) else None,
                        psi_pl[None] if getattr(model, 'use_psi_input', False) else None,
                        reg_pl[None] if reg_pl is not None else None,
                        sigc_pl[None] if sigc_pl is not None else None
                    )[0].numpy().astype(np.float64)
                if kcut_mask is not None:
                    pi_s = np.fft.ifft2(
                        np.fft.fft2(pi_s) * kcut_mask).real
            # psi* = psi/(U D); invlap acts on omega* -> psi* * D^2
            psi_s = np.fft.ifft2(np.fft.fft2(om_s) * invlap).real / (rd.D * rd.D)  # population: masked upstream, checker context miss (L001 waiver)
            scal, spec = frame_budgets(om_s, psi_s, pi_s, masks, npix,
                                       shell, nsh, ntot)
            for d in DOMAIN_NAMES:
                mem_scal[d].append(scal[d])
                mem_spec[d].append(spec[d])
                pooled_scal[d].append(scal[d])
                pooled_spec[d].append(spec[d])
            pooled_win.append('train' if rd.times[t] < t_tr_hi else 'val')

        # per-member storage: per-frame scalar series + frame-mean spectra
        store[f'{rd.name}_times'] = rd.times[frames]
        store[f'{rd.name}_U'] = rd.U_snap[frames]
        store[f'{rd.name}_Re'] = rd.Re_snap[frames]
        store[f'{rd.name}_k'] = np.arange(nsh) * dk
        for d in DOMAIN_NAMES:
            for key in ('Z_net', 'Z_pos', 'Z_neg', 'E_net', 'E_pos', 'E_neg'):
                store[f'{rd.name}_{d}_{key}'] = np.array(
                    [s[key] for s in mem_scal[d]])
            store[f'{rd.name}_{d}_TZ'] = np.mean(
                [s['TZ'] for s in mem_spec[d]], axis=0)
            store[f'{rd.name}_{d}_TE'] = np.mean(
                [s['TE'] for s in mem_spec[d]], axis=0)
            store[f'{rd.name}_{d}_npix'] = npix[d]

    # ---- pooled summary ---------------------------------------------------- #
    summary = {'conf': str(args.conf), 'members': members,
               'region_bounds_D': conf['model'].get('region_x_bounds_D',
                                                    [-1.5, 1.5, 6.0]),
               'window': [t_lo, t_hi], 'domains': {}}
    lines = [f"TRANSFER BUDGETS of true Pi' -- {tag}",
             f"members: {', '.join(members)}   window t in [{t_lo},{t_hi})",
             "intensities = per-valid-pixel means of the nondim pointwise",
             "transfers; Sigma_E = -<psi*,Pi*> (>0 backscatter),",
             "Sigma_Z = +<omega*,Pi*> (<0 forward/sink). pos/neg = one-sided",
             "parts (cancellation exposure).",
             "",
             f"{'domain':>10} | {'E_net':>11} {'E_pos':>11} {'E_neg':>11} | "
             f"{'Z_net':>11} {'Z_pos':>11} {'Z_neg':>11}"]
    win_arr = np.array(pooled_win)
    for pop, sel in (('all', np.ones(len(win_arr), bool)),
                     ('train', win_arr == 'train'), ('val', win_arr == 'val')):
        blk = 'domains' if pop == 'all' else f'domains_{pop}'
        summary[blk] = {}
        lines.append(f"-- population: {pop.upper()} frames "
                     f"({int(sel.sum())} of {len(win_arr)}) --")
        for d in DOMAIN_NAMES:
            row = {}
            for key in ('E_net', 'E_pos', 'E_neg', 'Z_net', 'Z_pos', 'Z_neg'):
                v = np.array([s[key] for s in pooled_scal[d]])[sel]
                row[key] = [float(v.mean()), float(v.std())]
            summary[blk][d] = row
            lines.append(f"{d:>10} | "
                         + ' '.join(f"{row[k][0]:>11.3e}" for k in
                                    ('E_net', 'E_pos', 'E_neg')) + ' | '
                         + ' '.join(f"{row[k][0]:>11.3e}" for k in
                                    ('Z_net', 'Z_pos', 'Z_neg')))
    txt = '\n'.join(lines) + '\n'
    print('\n' + txt)
    (png_dir / f'{tag}.txt').write_text(txt)
    with open(yml_dir / 'summary.yaml', 'w') as f:
        yaml.safe_dump(summary, f, sort_keys=False)
    np.savez_compressed(npz_out, **store)

    # ---- figures ----------------------------------------------------------- #
    # 1. scalar bars: net + one-sided parts per domain, both budgets
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    xs = np.arange(len(DOMAIN_NAMES))
    for ax, pre, title in ((axes[0], 'E', r'energy  $\Sigma_E=-\langle\psi^*,'
                            r'\Pi^*\rangle$  (>0 backscatter)'),
                           (axes[1], 'Z', r'enstrophy  $\Sigma_Z=\langle\omega^*,'
                            r'\Pi^*\rangle$  (<0 sink)')):
        pos = [summary['domains'][d][f'{pre}_pos'][0] for d in DOMAIN_NAMES]
        neg = [summary['domains'][d][f'{pre}_neg'][0] for d in DOMAIN_NAMES]
        net = [summary['domains'][d][f'{pre}_net'][0] for d in DOMAIN_NAMES]
        err = [summary['domains'][d][f'{pre}_net'][1] for d in DOMAIN_NAMES]
        ax.bar(xs, pos, 0.6, color='#b2182b', alpha=0.55, label='pos part')
        ax.bar(xs, neg, 0.6, color='#2166ac', alpha=0.55, label='neg part')
        ax.errorbar(xs, net, yerr=err, fmt='k_', ms=18, capsize=4,
                    label='net (± std over frames)')
        ax.axhline(0.0, color='k', lw=0.6)
        ax.set_xticks(xs, DOMAIN_NAMES)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel('per-valid-pixel intensity (nondim)')
        ax.legend(fontsize=7)
    fig.suptitle(f'{tag}: pooled over {len(members)} members', fontsize=10)
    fig.tight_layout()
    fig.savefig(png_dir / f'{tag}_scalars.png', dpi=160)
    plt.close(fig)

    # 2. co-spectra: pooled frame-mean T_E(k), T_Z(k) per domain
    nsh_min = min(len(s['TZ']) for d in DOMAIN_NAMES for s in pooled_spec[d])
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    colors = {'full': 'k', 'body': '#b2182b', 'formation': '#ef8a62',
              'rest': '#2166ac'}
    for d in DOMAIN_NAMES:
        TE = np.mean([s['TE'][:nsh_min] for s in pooled_spec[d]], axis=0)
        TZ = np.mean([s['TZ'][:nsh_min] for s in pooled_spec[d]], axis=0)
        ks = np.arange(nsh_min)
        axes[0].plot(ks, TE, color=colors[d], lw=1.2, label=d)
        axes[1].plot(ks, TZ, color=colors[d], lw=1.2, label=d)
    axes[0].set_ylabel(r'$T_E(k)$  (>0 backscatter)')
    axes[1].set_ylabel(r'$T_Z(k)$  (<0 sink)')
    axes[1].set_xlabel('shell mode number')
    for ax in axes:
        ax.axhline(0.0, color='k', lw=0.6)
        ax.set_xscale('symlog', linthresh=1)
        ax.legend(fontsize=8)
    axes[0].set_title(f'{tag}: masked-FFT co-spectra (sum over k == intensity; '
                      'indicator leakage redistributes across shells)',
                      fontsize=9)
    fig.tight_layout()
    fig.savefig(png_dir / f'{tag}_spectra.png', dpi=160)
    plt.close(fig)

    print(f"wrote {png_dir}/, {npz_out}, {yml_dir}/summary.yaml")


if __name__ == '__main__':
    main()
