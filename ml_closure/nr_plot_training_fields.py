"""
v4-NR input/target inspection figures -- THROUGH THE PRODUCTION DATASET PATH.

Sanaa gates the three v4-NR trainings on seeing the inputs and targets EXACTLY
as the network receives them. So nothing here re-reads the npz and re-derives a
channel (that would defeat the entire check -- L004/L011). Instead this script:

  * builds the SAME RunData / PiffCropDataset objects the trainer builds, from
    the SAME conf file, via dataset_piff.build_runs / PiffCropDataset;
  * pulls training samples through the dataset's own __getitem__ (so the crop
    sampler, the periodic wrap, the border erosion and the U(t) normalization
    are the production ones);
  * assembles the displayed channels with PiffCNN.features_in -- the literal
    line the CNN's forward() calls -- so panel i IS input channel i;
  * standardizes the target with train_cnn.sigma_profile + model.sigma_loc,
    the production loss weighting, so the "what the MSE sees" panel is the
    real loss-space target.

The ONE place two code paths are compared is the box-cut figure, which needs a
pre-cut target by construction: there the SAME loader is instantiated twice
from the SAME conf differing ONLY in data.target_lowk_boxcut (5.0 vs 0.0), so
both sides still come from production.

Conventions (rollout_diags/PLOT_CONVENTIONS.md): seismic for signed fields,
symmetric robust limits stated per panel, aspect-preserving (equal aspect,
origin lower), population named on every figure.

Usage:
    python nr_plot_training_fields.py --config conf_piff_nr_fpc_v4.yaml \
        --outdir plots_v4nr/FPC --case FPC
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from dataset_piff import load_conf, build_runs, PiffCropDataset, describe, RunData
from model_cnn import PiffCNN
from train_cnn import sigma_profile
import metrics as M

# channel index -> (short label, physical meaning). Order is fixed by
# PiffCNN.features_in: the 4 canonical planes, then the optional blocks.
CHAN_INFO = [
    ('omega*', r'$\bar\omega\,D/U(t)$ — filtered vorticity, nondim'),
    ('u*',     r'$\bar u/U(t)$ — streamwise velocity, nondim'),
    ('v*',     r'$\bar v/U(t)$ — cross-stream velocity, nondim'),
    ('sdf*',   r'clip(sdf,$\pm$c)/c — signed distance, >0 outside body'),
    ('psi*',   r'$\bar\psi/(U D)$ — streamfunction (NONLOCAL input)'),
    ('reg==1', 'region indicator: formation zone'),
    ('reg==2', 'region indicator: rest (far field)'),
]


def robust_lim(a, q=0.995):
    """Symmetric colour limit at a robust quantile of |field| (a single spike
    must not flatten the whole panel). Returns (vmin, vmax, used_quantile)."""
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return -1.0, 1.0, q
    v = float(np.quantile(np.abs(a), q))
    if not np.isfinite(v) or v <= 0:
        v = float(np.abs(a).max()) or 1.0
    return -v, v, q


def show(ax, field, title, signed=True, extent=None, cmap=None, q=0.995,
         vlim=None):
    """`vlim=(vmin, vmax)` pins the colour scale instead of deriving it from
    the field -- required for vorticity, where free scaling is banned
    (CONVENTIONS section 3a)."""
    f = np.asarray(field, dtype=np.float64)
    if vlim is not None:
        vmin, vmax = float(min(vlim)), float(max(vlim))
        cm = cmap or 'seismic'
    elif signed:
        vmin, vmax, _ = robust_lim(f, q)
        cm = cmap or 'seismic'
    else:
        vmin, vmax = float(np.nanmin(f)), float(np.nanmax(f))
        cm = cmap or 'viridis'
        if vmax <= vmin:
            vmax = vmin + 1.0
    im = ax.imshow(f, origin='lower', cmap=cm, vmin=vmin, vmax=vmax,
                   aspect='equal', extent=extent, interpolation='nearest')
    ax.set_title(title, fontsize=8)
    ax.tick_params(labelsize=6)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=6)
    return im


def stats_of(a):
    a = np.asarray(a, dtype=np.float64).ravel()
    fin = np.isfinite(a)
    n_bad = int((~fin).sum())
    a = a[fin]
    if a.size == 0:
        return dict(min=np.nan, max=np.nan, mean=np.nan, std=np.nan,
                    n_nonfinite=n_bad, n=0)
    return dict(min=float(a.min()), max=float(a.max()), mean=float(a.mean()),
                std=float(a.std()), n_nonfinite=n_bad, n=int(a.size))


def build_model(conf, runs):
    """The production model, with the production frozen constants installed."""
    model = PiffCNN(conf).double()
    if model.use_zeta_dot:
        from dataset_piff import conditioning_stats
        cs = conditioning_stats(runs, 'train', conf)
        model.set_zdot_sd(cs['zdot_sd'])
    rms, cnt, edges = sigma_profile(runs, 'train', conf,
                                    int(model.sig_rms.shape[-1]))
    model.set_sigma_profile(rms)
    return model, rms, cnt


def channels_for(model, sample):
    """Exactly the tensor the CNN's forward() receives, via features_in."""
    x = sample['x'][None].double()
    psi = sample['psi'][None].double() if 'psi' in sample else None
    lap = sample['lap'][None].double() if 'lap' in sample else None
    reg = sample['reg'][None] if 'reg' in sample else None
    with torch.no_grad():
        f = model.features_in(x, lap, psi, reg)
    return f[0].numpy()


def sigma_for(model, sample):
    x = sample['x'][None].double()
    reg = sample['reg'][None] if 'reg' in sample else None
    sigc = sample['sigc'][None].double() if 'sigc' in sample else None
    with torch.no_grad():
        return model.sigma_loc(x, reg, sigc)[0].numpy()


def card(model, sample, title, outpath, extent=None, population='',
         member=None, cut=0.0):
    """One 4x3 card: the 7 network input channels + target + loss mask +
    sigma_loc + the standardized target the MSE actually sees + a stats box.

    FIXED 2026-08-07 (convention sweep):
      3a  channel 0 is omega* and was drawn on a free 99.5-percentile scale.
          CONVENTIONS section 3a bans free vorticity scaling: the percentile
          is set by the Brinkman sheet at the body, not by flow. It now uses
          metrics.omega_star_vlim and states its saturating fraction, so
          every omega* panel this script produced before today is superseded.
          The panel is deliberately NOT blanked outside the loss mask -- its
          whole purpose is to show the literal tensor the network receives,
          body pixels included -- and the panel says so.
      L014 the TARGET panel's caption asserted a |kx|,|ky|<5 box cut
          unconditionally, including on runs whose conf sets
          data.target_lowk_boxcut = 0 (no cut applied). The caption now
          reports what actually ran.
    """
    ch = channels_for(model, sample)
    y = sample['y'].numpy().astype(np.float64)
    m = sample['mask'].numpy()
    sig = sigma_for(model, sample)
    ystd = np.where(sig > 0, y / np.maximum(sig, 1e-300), np.nan)

    fig, axs = plt.subplots(4, 3, figsize=(13.5, 16.5))
    axs = axs.ravel()
    for i in range(ch.shape[0]):
        lbl, mean = CHAN_INFO[i] if i < len(CHAN_INFO) else (f'ch{i}', '')
        signed = lbl not in ('reg==1', 'reg==2')
        vlim, extra = None, ''
        if lbl == 'omega*' and member is not None:
            # 'long' horizon: a training frame is developed flow, not a
            # 3 T_shed panel, so the wider of the two ruled scales applies.
            vlim = M.omega_star_vlim('long', member)
            sat = M.saturating_fraction(ch[i], vlim, mask=m.astype(bool))
            extra = ('\n' + M.omega_star_vlim_note('long', member)
                     + f'\nsaturating {100 * sat:.2f}% of the loss-mask '
                       f'population; panel NOT blanked (it is the literal '
                       f'network input)')
        show(axs[i], ch[i], f"ch{i}: {lbl}\n{mean}{extra}", signed=signed,
             extent=extent, cmap=None if signed else 'Greys', vlim=vlim)
    k = ch.shape[0]
    _cut_txt = (rf'(after full-frame $|k_x|,|k_y|<{cut:g}$ box cut)'
                if cut > 0 else '(NO low-k box cut: target_lowk_boxcut = 0)')
    show(axs[k], y, r'TARGET  $\Pi^*=\Pi_{FF}D^2/U^2$' + '\n' + _cut_txt,
         extent=extent)
    show(axs[k + 1], m.astype(float), 'LOSS MASK (1 = in loss)\n'
         f'{100.0 * m.mean():.1f}% of pixels', signed=False,
         extent=extent, cmap='Greys')
    show(axs[k + 2], sig, r'$\sigma_{loc}$ (frozen, region-resolved)',
         signed=False, extent=extent)
    show(axs[k + 3], np.where(m, ystd, np.nan),
         r'STANDARDIZED TARGET $\Pi^*/\sigma_{loc}$' + '\n(masked — what the '
         'MSE sees)', extent=extent)

    ax = axs[k + 4]
    ax.axis('off')
    lines = [f"{'channel':9s} {'min':>10s} {'max':>10s} {'mean':>10s} {'std':>10s}"]
    for i in range(ch.shape[0]):
        s = stats_of(ch[i])
        lines.append(f"{CHAN_INFO[i][0]:9s} {s['min']:10.3e} {s['max']:10.3e} "
                     f"{s['mean']:10.3e} {s['std']:10.3e}")
    sy = stats_of(y)
    lines.append(f"{'target':9s} {sy['min']:10.3e} {sy['max']:10.3e} "
                 f"{sy['mean']:10.3e} {sy['std']:10.3e}")
    ss = stats_of(ystd[m])
    lines.append(f"{'y/sigma':9s} {ss['min']:10.3e} {ss['max']:10.3e} "
                 f"{ss['mean']:10.3e} {ss['std']:10.3e}")
    nb = sum(stats_of(ch[i])['n_nonfinite'] for i in range(ch.shape[0]))
    lines.append('')
    lines.append(f"non-finite in inputs: {nb}   in target: {sy['n_nonfinite']}")
    ax.text(0.0, 1.0, '\n'.join(lines), family='monospace', fontsize=7.5,
            va='top', ha='left', transform=ax.transAxes)

    for a in axs[k + 5:]:
        a.axis('off')
    fig.suptitle(title + '\n' + population, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(outpath, dpi=120)
    plt.close(fig)
    return ch, y, m


def boxcut_figure(conf, run_dir, frame_pick, outpath, cut):
    """Target BEFORE vs AFTER the low-k box cut, both sides produced by the
    PRODUCTION loader (same conf, only data.target_lowk_boxcut differs)."""
    c_on = copy.deepcopy(conf)
    c_on['data']['runs'] = [run_dir]
    c_on['data']['target_lowk_boxcut'] = float(cut)
    c_off = copy.deepcopy(c_on)
    c_off['data']['target_lowk_boxcut'] = 0.0
    r_on = RunData(run_dir, c_on)
    r_off = RunData(run_dir, c_off)

    fi = int(np.clip(frame_pick, 0, r_on.T - 1))
    U = float(r_on.U_snap[fi]); D = float(r_on.D)
    nd = D * D / (U * U)
    a_off = r_off.pi[fi].astype(np.float64) * nd
    a_on = r_on.pi[fi].astype(np.float64) * nd
    removed = a_off - a_on
    valid = r_on.valid

    ext = [0.0, r_on.Nx * r_on.dx, 0.0, r_on.Ny * r_on.dy]
    fig, axs = plt.subplots(2, 3, figsize=(16, 10))
    show(axs[0, 0], a_off, r'RAW target $\Pi^*$ (no cut)', extent=ext)
    show(axs[0, 1], a_on, rf'AFTER box cut $|k_x|,|k_y|<{cut:g}$', extent=ext)
    show(axs[0, 2], removed, 'REMOVED (raw - cut)', extent=ext)

    # 2D log-amplitude spectra. POPULATION = FULL FRAME, deliberately: the cut
    # is DEFINED full-frame, so this is the population on which it is exactly
    # zero. Showing the valid-masked spectrum here instead would be actively
    # misleading -- valid-zeroing before the FFT convolves the spectrum and
    # re-injects content into the very box the cut emptied (L013), so the box
    # would NOT look zeroed and the panel would appear to contradict its own
    # caption. The masked-population number is reported in the text panel
    # instead, where it can carry its explanation.
    def spec(a):
        A = np.fft.rfft2(a, norm='forward')
        return np.log10(np.abs(np.fft.fftshift(A, axes=0)) + 1e-20)

    def inbox_max(a, masked):
        A = np.fft.rfft2(a * valid if masked else a, norm='forward')
        kxi = np.fft.rfftfreq(r_on.Nx) * r_on.Nx
        kyi = np.fft.fftfreq(r_on.Ny) * r_on.Ny
        bx = (np.abs(kxi)[None, :] < cut) & (np.abs(kyi)[:, None] < cut)
        return float(np.abs(A[bx]).max())

    kx = np.fft.rfftfreq(r_on.Nx) * r_on.Nx
    ky = np.fft.fftshift(np.fft.fftfreq(r_on.Ny) * r_on.Ny)
    ex2 = [kx.min(), kx.max(), ky.min(), ky.max()]
    for ax, a, ttl in ((axs[1, 0], a_off, 'log10|FFT| RAW (full frame)'),
                       (axs[1, 1], a_on, 'log10|FFT| AFTER cut (full frame)')):
        im = ax.imshow(spec(a), origin='lower', cmap='viridis', aspect='auto',
                       extent=ex2, interpolation='nearest')
        ax.add_patch(Rectangle((0, -cut), cut, 2 * cut, fill=False,
                               ec='red', lw=1.4))
        ax.set_xlim(0, 40); ax.set_ylim(-40, 40)
        ax.set_xlabel('k_x index'); ax.set_ylabel('k_y index')
        ax.set_title(ttl + '  (red = zeroed box)', fontsize=9)
        plt.colorbar(im, ax=ax, fraction=0.046)
    mx_raw = inbox_max(a_off, False)
    mx_cut = inbox_max(a_on, False)
    mx_cut_masked = inbox_max(a_on, True)

    ax = axs[1, 2]; ax.axis('off')
    rms_off = float(np.sqrt((a_off[valid] ** 2).mean()))
    rms_on = float(np.sqrt((a_on[valid] ** 2).mean()))
    rms_rm = float(np.sqrt((removed[valid] ** 2).mean()))
    txt = [
        f"member : {r_on.name}",
        f"frame  : {fi}   t = {r_on.times[fi]:.3f}",
        f"U(t)   : {U:.5f}    D = {D:.5f}",
        "",
        "rms over VALID pixels (population = training valid mask):",
        f"  raw target      {rms_off:.5e}",
        f"  after box cut   {rms_on:.5e}",
        f"  removed content {rms_rm:.5e}",
        f"  removed / raw   {100.0 * rms_rm / max(rms_off, 1e-300):.2f}%",
        f"  rms drop        {100.0 * (1 - rms_on / max(rms_off, 1e-300)):.2f}%",
        "",
        "Cut = SQUARE box |kx|<5 AND |ky|<5 (Sanaa convention),",
        "applied FULL-FRAME at load, BEFORE cropping.",
        "",
        "max |coeff| inside the box (norm='forward'):",
        f"  raw, full frame        {mx_raw:.3e}",
        f"  after cut, full frame  {mx_cut:.3e}   <- machine zero",
        f"  after cut, VALID-mask  {mx_cut_masked:.3e}",
        "The last line is NOT a failed cut: valid-zeroing before",
        "the FFT convolves the spectrum and re-injects content",
        "into the box (L013 windowing). The cut is exact on the",
        "population it is defined on (the full frame); the loss",
        "population (masked) is not band-limited.",
        "",
        "Spectra panels: FULL-FRAME population, norm='forward';",
        "k axes are MODE INDEX (the cut is index-defined), not",
        "physical k.",
    ]
    ax.text(0.0, 1.0, '\n'.join(txt), family='monospace', fontsize=9,
            va='top', transform=ax.transAxes)
    fig.suptitle(f"Target low-k box cut, before vs after — {r_on.name} "
                 f"(both sides via the production loader)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(outpath, dpi=120)
    plt.close(fig)
    return dict(member=r_on.name, frame=fi, t=float(r_on.times[fi]),
                rms_raw=rms_off, rms_cut=rms_on, rms_removed=rms_rm,
                pct_rms_drop=100.0 * (1 - rms_on / max(rms_off, 1e-300)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--case', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-stat-crops', type=int, default=256)
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    conf = load_conf(args.config)
    cut = float(conf['data'].get('target_lowk_boxcut', 0) or 0)

    print('[plots] building runs through the production loader ...', flush=True)
    runs = build_runs(conf)
    info = describe(runs, conf, args.seed)
    print('[plots] dataset summary:\n' + json.dumps(info, indent=2), flush=True)

    model, rms, cnt = build_model(conf, runs)
    train_ds = PiffCropDataset(runs, 'train', conf, args.seed)
    val_ds = PiffCropDataset(runs, 'val', conf, args.seed)

    figs = []
    # ---- 1. per-member crop cards (one training crop each, spanning time) -- #
    for ri, r in enumerate(runs):
        idx = [i for i in range(len(train_ds)) if int(train_ds.table[i, 0]) == ri]
        if not idx:
            print(f"[plots] WARNING {r.name}: no train crop in the sampled "
                  f"table — skipping crop card", flush=True)
            continue
        i0 = idx[len(idx) // 2]
        s = train_ds[i0]
        ri_, fi, cy, cx = (int(v) for v in train_ds.table[i0])
        p = out / f'crop_card_{r.name}.png'
        card(model, s,
             f"[{args.case}] TRAIN CROP as the network sees it — {r.name}\n"
             f"frame {fi}  t={r.times[fi]:.2f}  zeta={float(s['zeta']):+.4f}  "
             f"crop {conf['data']['crop']}$^2$ centred (iy={cy}, ix={cx})  "
             f"U(t)={r.U_snap[fi]:.4f}",
             p, population='population: crop pixels; loss mask = valid '
             '(sponge/body/inlet excluded) eroded by the receptive-field '
             'half-width on crop borders',
             member=r.name, cut=cut)
        figs.append(p.name)
        print(f"[plots] wrote {p.name}", flush=True)

    # ---- 2. per-member FULL-FRAME cards ------------------------------------ #
    for ri, r in enumerate(runs):
        vf = [f for a, f in val_ds.frames if a == ri]
        fi = int(vf[len(vf) // 2]) if vf else int(r.T // 2)
        x, y, m, zeta, zdot, g, lap, psi, reg, sigc = r.full_frame(fi)
        s = {'x': x, 'y': y, 'mask': m, 'zeta': zeta, 'zeta_dot': zdot}
        for k, v in (('lap', lap), ('psi', psi), ('reg', reg), ('sigc', sigc)):
            if v is not None:
                s[k] = v
        ext = [0.0, r.Nx * r.dx, 0.0, r.Ny * r.dy]
        p = out / f'fullframe_{r.name}.png'
        card(model, s,
             f"[{args.case}] FULL FRAME (val window) — {r.name}\n"
             f"frame {fi}  t={r.times[fi]:.2f}  zeta={float(zeta):+.4f}  "
             f"U(t)={r.U_snap[fi]:.4f}  domain {r.Ny}x{r.Nx}, L={r.Lx:.4f}  "
             f"x_c={r.x_c:.3f} y_c={r.y_c:.3f} D={r.D:.4f}",
             p, extent=ext,
             population='population: whole domain shown; LOSS MASK panel is '
             'the training valid mask (obstacle interior + sponge + '
             'inlet-relaxation zone excluded). No border erosion on full '
             'frames (the wrap IS the true periodic neighbour).',
             member=r.name, cut=cut)
        figs.append(p.name)
        print(f"[plots] wrote {p.name}", flush=True)

    # ---- 3. target across members and times -------------------------------- #
    ncol = 4
    fig, axs = plt.subplots(len(runs), ncol,
                            figsize=(4.1 * ncol, 3.7 * len(runs)),
                            squeeze=False)
    for ri, r in enumerate(runs):
        tr_f = sorted({f for a, f in train_ds.frames if a == ri})
        va_f = sorted({f for a, f in val_ds.frames if a == ri})
        picks = []
        if tr_f:
            picks += [(tr_f[0], 'train'), (tr_f[len(tr_f) // 2], 'train'),
                      (tr_f[-1], 'train')]
        if va_f:
            picks += [(va_f[len(va_f) // 2], 'VAL')]
        for c in range(ncol):
            ax = axs[ri][c]
            if c >= len(picks):
                ax.axis('off'); continue
            fi, tag = picks[c]
            U = float(r.U_snap[fi])
            a = r.pi[fi].astype(np.float64) * (r.D * r.D / (U * U))
            show(ax, np.where(r.valid, a, np.nan),
                 f"{r.name}  {tag}\nframe {fi}  t={r.times[fi]:.2f}",
                 extent=[0.0, r.Nx * r.dx, 0.0, r.Ny * r.dy])
    # FIXED 2026-08-07 (convention sweep, L014): this title said "post
    # box-cut" whatever the conf did; it now states what actually ran.
    _cut_lbl = (f"post box-cut $|k_x|,|k_y|<{cut:g}$" if cut > 0
                else "NO low-k box cut (target_lowk_boxcut = 0)")
    fig.suptitle(f"[{args.case}] TARGET $\\Pi^*$ across members and times "
                 f"({_cut_lbl}, masked to the training valid population)",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    p = out / 'target_time_montage.png'
    fig.savefig(p, dpi=115); plt.close(fig)
    figs.append(p.name)
    print(f"[plots] wrote {p.name}", flush=True)

    # ---- 4. box-cut before/after ------------------------------------------- #
    bc = None
    if cut > 0:
        r0 = runs[0]
        vf = [f for a, f in val_ds.frames if a == 0]
        p = out / 'boxcut_before_after.png'
        bc = boxcut_figure(conf, conf['data']['runs'][0],
                           int(vf[len(vf) // 2]) if vf else r0.T // 2, p, cut)
        figs.append(p.name)
        print(f"[plots] wrote {p.name}", flush=True)

    # ---- 5. channel statistics over many crops ----------------------------- #
    print(f"[plots] channel stats over {args.n_stat_crops} train crops ...",
          flush=True)
    n = min(args.n_stat_crops, len(train_ds))
    acc = None
    tgt, ystd_all, maskfrac = [], [], []
    for i in range(n):
        s = train_ds[i]
        ch = channels_for(model, s)
        if acc is None:
            acc = [[] for _ in range(ch.shape[0])]
        for c in range(ch.shape[0]):
            acc[c].append(ch[c].ravel())
        yy = s['y'].numpy().astype(np.float64)
        mm = s['mask'].numpy()
        sg = sigma_for(model, s)
        tgt.append(yy.ravel())
        ystd_all.append((yy / np.maximum(sg, 1e-300))[mm].ravel())
        maskfrac.append(float(mm.mean()))
    rows = []
    for c in range(len(acc)):
        rows.append((CHAN_INFO[c][0], stats_of(np.concatenate(acc[c]))))
    rows.append(('target', stats_of(np.concatenate(tgt))))
    rows.append(('y/sigma', stats_of(np.concatenate(ystd_all))))

    txt = [f"v4-NR channel statistics — case {args.case}",
           f"config: {args.config}",
           f"population: {n} TRAIN crops of {conf['data']['crop']}^2 drawn by "
           f"the production sampler (seed {args.seed}, epoch 0);",
           f"  channel stats over ALL crop pixels; y/sigma over MASKED pixels "
           f"only; mean loss-mask coverage {100 * np.mean(maskfrac):.2f}%",
           f"target_lowk_boxcut = {cut:g}   variant = "
           f"{conf['data'].get('variant')}   scale = {conf['data']['scale']}",
           "",
           f"{'channel':10s} {'min':>12s} {'max':>12s} {'mean':>12s} "
           f"{'std':>12s} {'nonfinite':>10s}"]
    for nm, s in rows:
        txt.append(f"{nm:10s} {s['min']:12.4e} {s['max']:12.4e} "
                   f"{s['mean']:12.4e} {s['std']:12.4e} {s['n_nonfinite']:10d}")
    txt += ["", "sigma_loc profile rms (frozen, per region x bin):"]
    rr = np.atleast_2d(rms)
    for nm, row in zip(('body', 'formation', 'rest'), rr):
        txt.append(f"  {nm:10s} " + ' '.join(f"{v:.3e}" for v in row))
    txt += ["", "per-member frames (train/val) and time spans:"]
    for k, v in info['per_run_frames'].items():
        txt.append(f"  {k:22s} train {v['train']:4d}  val {v['val']:4d}   "
                   f"t span [{v['t_span'][0]:.2f}, {v['t_span'][1]:.2f}]")
    if bc:
        txt += ["", f"box cut removed {bc['pct_rms_drop']:.2f}% of the target "
                    f"rms on {bc['member']} frame {bc['frame']} "
                    f"(valid pixels)"]
    (out / 'channel_stats.txt').write_text('\n'.join(txt))
    print('\n'.join(txt), flush=True)

    fig, ax = plt.subplots(figsize=(13, 1.0 + 0.42 * len(rows) + 3.5))
    ax.axis('off')
    ax.text(0.0, 1.0, '\n'.join(txt), family='monospace', fontsize=8.5,
            va='top', transform=ax.transAxes)
    p = out / 'channel_stats.png'
    fig.savefig(p, dpi=130, bbox_inches='tight'); plt.close(fig)
    figs.append(p.name)

    (out / 'FIGURE_INDEX.txt').write_text(
        f"case {args.case}\nconfig {args.config}\n\n" + '\n'.join(figs) + '\n')
    print(f"[plots] DONE — {len(figs)} figures in {out}", flush=True)


if __name__ == '__main__':
    main()
