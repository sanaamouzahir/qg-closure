"""
v4-NR A-PRIORI DIAGNOSTIC SUITE -- the four Sanaa named: SPECTRA, CORRELATION,
TRANSFERS, RMS. Run on a trained checkpoint's best.pt, on HELD-OUT VAL frames.

Contract (the lessons this suite is written against):
  L001  every number states its pixel population. Default and only default
        here = the TRAINING VALID MASK of the member the frame came from.
        Spectral quantities are valid-zeroed before the FFT (L013) and say so.
  L004  the truth target is taken from the TRAINING PIPELINE's own code path
        (RunData.full_frame -> the same y the loss saw). Nothing is rebuilt
        from the npz.
  L009  every metric definition is imported from metrics.py (METRIC_VERSION 4)
        -- corr_rel for correlation, shell_index_fft2 for shells,
        k_phys_shell for the physical k axis. No private re-implementations.
  L019  transfers divide by PHYSICAL k, k_phys = 2*pi*k_idx/L, never the index.
  L005  a band whose TRUTH sign-robustness < 0.7 is marked ill-conditioned and
        is not interpreted.
  L016  every reported scalar is np.isfinite-checked before it is formatted.

Time handling per rollout_diags/PLOT_CONVENTIONS.md: integrals are trapezoid on
the ACTUAL frame times, never mean-of-rows; every artifact states its window.

Usage:
  python nr_apriori_diag.py --ckpt runs_piff/nr_fpc_v4/best.pt \
      --outdir diagnostics/FPC --case FPC
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

# numpy >= 2.0 removed np.trapz in favour of np.trapezoid; the ORCD env is
# numpy 2.x while some local envs are 1.x. Bind once, version-agnostic.
_TRAPZ = getattr(np, 'trapezoid', None) or np.trapz

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from dataset_piff import load_conf, build_runs, split_frames
from model_cnn import PiffCNN
import metrics as M

REGION_NAMES = ('body', 'formation', 'rest')
# Radial band edges in SHELL INDEX (stated on every table/figure). The
# DEALIAS-anchored BAND_SPECS in metrics.py need a live solver derivative
# object to locate the cut; that object does not exist in the a-priori
# setting, so bands are given explicitly here rather than faked with a
# hardcoded 2/3 rule (metrics.k_dealias_of documents why that matters).
BAND_EDGES = ((0.0, 10.0), (10.0, 25.0), (25.0, 50.0),
              (50.0, 85.0), (85.0, 128.0))


def fin(x):
    """L016: no scalar is formatted before it is proven finite."""
    return float(x) if np.isfinite(x) else float('nan')


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    conf = ck['conf']
    model = PiffCNN(conf).to(device)
    model.load_state_dict(ck['model'])
    model.eval()
    return model, conf, ck


@torch.no_grad()
def predict_frame(model, r, fi, device):
    """Prediction + truth for one full frame, both in nondim Pi* units.
    Truth comes from RunData.full_frame -- the training pipeline's own y."""
    x, y, m, zeta, zdot, g, lap, psi, reg, sigc = r.full_frame(fi)
    xb = x[None].to(device)
    kw = dict(
        zeta=zeta[None].to(device),
        zeta_dot=zdot[None].to(device) if model.use_zeta_dot else None,
        lap=lap[None].to(device) if (lap is not None and model.use_lap_input) else None,
        psi=psi[None].to(device) if psi is not None else None,
        reg=reg[None].to(device) if reg is not None else None,
        sigc=sigc[None].to(device) if sigc is not None else None,
    )
    yhat = model.predict_physical(xb, kw['zeta'], kw['zeta_dot'], kw['lap'],
                                  kw['psi'], kw['reg'], kw['sigc'])[0]
    return (yhat.double(), y.double().to(device), m.to(device),
            x[0].double().to(device), (psi.double().to(device)
                                       if psi is not None else None),
            (reg.to(device) if reg is not None else None))


def shell_spectrum(f2d, valid, sh, nsh):
    """Valid-zeroed shell spectrum (L013 windowing, stated by the caller)."""
    fz = torch.where(valid, f2d, torch.zeros_like(f2d))
    F = torch.fft.fft2(fz)
    p = (F.real ** 2 + F.imag ** 2).flatten()
    return torch.bincount(sh, weights=p.double(), minlength=nsh)[:nsh]


def cross_shell(a2d, b2d, valid, sh, nsh):
    """Ring-summed Re<a_hat* b_hat> -- the transfer accumulator."""
    az = torch.where(valid, a2d, torch.zeros_like(a2d))
    bz = torch.where(valid, b2d, torch.zeros_like(b2d))
    A = torch.fft.fft2(az)
    B = torch.fft.fft2(bz)
    c = (A.conj() * B).real.flatten().double()
    return torch.bincount(sh, weights=c, minlength=nsh)[:nsh]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--case', required=True)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--max-frames-per-member', type=int, default=40)
    args = ap.parse_args()

    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    dev = args.device
    model, conf, ck = load_model(args.ckpt, dev)
    runs = build_runs(conf)
    val = split_frames(runs, 'val', conf)
    L_dom = float(runs[0].Lx)
    n = int(runs[0].Ny)
    sh, nsh, cnt = M.shell_index_fft2(n, dev)
    k_phys = M.k_phys_shell(nsh, L_dom)
    k_idx = np.arange(nsh)
    # k_phys[0] = 0: the transfer division is masked there, never 1/0 (L019)
    kp2 = np.where(k_phys > 0, k_phys ** 2, np.nan)

    print(f"[diag] case={args.case} ckpt={args.ckpt} epoch={ck.get('epoch')}")
    print(f"[diag] metric_version={M.METRIC_VERSION}  n={n} L={L_dom:.6f}")
    print(f"[diag] val frames: {len(val)} over {len(runs)} member(s)", flush=True)

    per_member = {}
    rows = []
    acc = {}                      # member -> accumulators
    for ri, r in enumerate(runs):
        fr = [f for a, f in val if a == ri][:args.max_frames_per_member]
        if not fr:
            continue
        valid_t = torch.from_numpy(r.valid).to(dev)
        n_valid = int(r.valid.sum())
        s_true = torch.zeros(nsh, dtype=torch.float64, device=dev)
        s_pred = torch.zeros_like(s_true)
        s_om = torch.zeros_like(s_true)
        tz_true = torch.zeros_like(s_true)
        tz_pred = torch.zeros_like(s_true)
        tz_true_f, tz_pred_f, times = [], [], []
        recs = []
        for fi in fr:
            yhat, y, m, om, psi, reg = predict_frame(model, r, fi, dev)
            # ---- CORRELATION + RMS, population = training valid mask ------ #
            c, rel = M.corr_rel(yhat, y, valid_t)
            rt = float(y[valid_t].pow(2).mean().sqrt())
            rp = float(yhat[valid_t].pow(2).mean().sqrt())
            rec = {'member': r.name, 'frame': int(fi),
                   't': float(r.times[fi]), 'corr': c, 'rel': rel,
                   'rms_true': rt, 'rms_pred': rp,
                   'rms_ratio': rp / max(rt, 1e-300), 'n_px': n_valid}
            if reg is not None:
                for k, nm in enumerate(REGION_NAMES):
                    vm = valid_t & (reg == k)
                    npx = int(vm.sum())
                    if npx < 16:
                        rec[f'corr_{nm}'] = np.nan
                        rec[f'rms_ratio_{nm}'] = np.nan
                        continue
                    ck_, _ = M.corr_rel(yhat, y, vm)
                    rtk = float(y[vm].pow(2).mean().sqrt())
                    rpk = float(yhat[vm].pow(2).mean().sqrt())
                    rec[f'corr_{nm}'] = ck_
                    rec[f'rms_ratio_{nm}'] = rpk / max(rtk, 1e-300)
                    rec[f'n_px_{nm}'] = npx
            recs.append(rec); rows.append(rec)
            # ---- SPECTRA (valid-zeroed before FFT, L013) ------------------ #
            s_true += shell_spectrum(y, valid_t, sh, nsh)
            s_pred += shell_spectrum(yhat, valid_t, sh, nsh)
            s_om += shell_spectrum(om, valid_t, sh, nsh)
            # ---- TRANSFERS T_Z(k) = Re<omega_hat* Pi_hat> ----------------- #
            a = cross_shell(om, y, valid_t, sh, nsh)
            b = cross_shell(om, yhat, valid_t, sh, nsh)
            tz_true += a; tz_pred += b
            tz_true_f.append(a.cpu().numpy()); tz_pred_f.append(b.cpu().numpy())
            times.append(float(r.times[fi]))
        nf = len(fr)
        acc[r.name] = dict(
            s_true=(s_true / nf).cpu().numpy(), s_pred=(s_pred / nf).cpu().numpy(),
            s_om=(s_om / nf).cpu().numpy(),
            tz_true=np.array(tz_true_f), tz_pred=np.array(tz_pred_f),
            times=np.array(times), n_valid=n_valid, recs=recs)
        per_member[r.name] = dict(
            n_frames=nf, n_valid_px=n_valid,
            t_window=[float(min(times)), float(max(times))],
            corr_mean=fin(np.nanmean([q['corr'] for q in recs])),
            corr_median=fin(np.nanmedian([q['corr'] for q in recs])),
            rms_ratio_mean=fin(np.nanmean([q['rms_ratio'] for q in recs])),
            rel_median=fin(np.nanmedian([q['rel'] for q in recs])))
        print(f"[diag] {r.name}: {nf} val frames  corr(med) "
              f"{per_member[r.name]['corr_median']:.4f}  rms ratio "
              f"{per_member[r.name]['rms_ratio_mean']:.4f}", flush=True)

    # ================= TRANSFER BAND TABLE (sign / amp / robustness) ======= #
    band_tab = []
    for nm, A in acc.items():
        tt, tp, tvec = A['tz_true'], A['tz_pred'], A['times']
        order = np.argsort(tvec)
        tvec = tvec[order]; tt = tt[order]; tp = tp[order]
        for (lo, hi) in BAND_EDGES:
            sel = (k_idx >= lo) & (k_idx < hi)
            bt = tt[:, sel].sum(axis=1)
            bp = tp[:, sel].sum(axis=1)
            # trapezoid on the ACTUAL times (never mean-of-rows)
            it = _TRAPZ(bt, tvec) if len(tvec) > 1 else float(bt[0])
            ip = _TRAPZ(bp, tvec) if len(tvec) > 1 else float(bp[0])
            rob_t = float(np.mean(np.sign(bt) == np.sign(it))) if len(bt) else np.nan
            rob_p = float(np.mean(np.sign(bp) == np.sign(ip))) if len(bp) else np.nan
            band_tab.append(dict(
                member=nm, band=f"{lo:g}-{hi:g}",
                truth_int=fin(it), pred_int=fin(ip),
                sign='OK' if np.sign(it) == np.sign(ip) else 'FLIP',
                amp_ratio=fin(abs(ip) / max(abs(it), 1e-300)),
                robust_truth=fin(rob_t), robust_pred=fin(rob_p),
                ill_conditioned=bool(rob_t < 0.7)))

    # ============================ FIGURES ================================== #
    pop = ('population: the TRAINING VALID MASK of each member '
           '(obstacle interior + sponge + inlet/upstream cut excluded); '
           'spectra and transfers valid-zeroed before the FFT (L013)')

    # 1. correlation + rms ratio time series
    fig, axs = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for nm, A in acc.items():
        t = [q['t'] for q in A['recs']]
        axs[0].plot(t, [q['corr'] for q in A['recs']], marker='.', label=nm)
        axs[1].plot(t, [q['rms_ratio'] for q in A['recs']], marker='.', label=nm)
    axs[0].set_ylabel(r'$\rho(\Pi_{pred}, \Pi_{true})$'); axs[0].grid(alpha=0.3)
    axs[0].axhline(1.0, color='k', ls=':', lw=0.8)
    axs[1].axhline(1.0, color='k', ls='--', lw=1.0)
    axs[1].set_ylabel(r'rms$(\Pi_{pred})$ / rms$(\Pi_{true})$')
    axs[1].set_xlabel('t'); axs[1].grid(alpha=0.3); axs[1].legend(fontsize=8)
    axs[0].set_title(f"[{args.case}] a-priori correlation and amplitude on "
                     f"HELD-OUT val frames\n{pop}", fontsize=10)
    fig.tight_layout(); fig.savefig(out / 'correlation_rms_timeseries.png', dpi=130)
    plt.close(fig)

    # 2. spectra
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.5))
    for nm, A in acc.items():
        axs[0].loglog(k_phys[1:], A['s_true'][1:], lw=1.6, ls='--',
                      label=f'{nm} truth')
        axs[0].loglog(k_phys[1:], A['s_pred'][1:], lw=1.2, label=f'{nm} pred')
        with np.errstate(divide='ignore', invalid='ignore'):
            axs[1].semilogx(k_phys[1:], A['s_pred'][1:] / A['s_true'][1:],
                            lw=1.3, label=nm)
    axs[0].set_xlabel(r'$k_{phys}=2\pi k_{idx}/L$'); axs[0].set_ylabel(r'shell power of $\Pi^*$')
    axs[0].set_title('shell spectrum: prediction vs truth'); axs[0].grid(alpha=0.3, which='both')
    axs[0].legend(fontsize=7)
    axs[1].axhline(1.0, color='k', ls='--'); axs[1].set_ylim(0, 2.0)
    axs[1].set_xlabel(r'$k_{phys}$'); axs[1].set_ylabel('pred / truth power')
    axs[1].set_title('spectral amplitude ratio'); axs[1].grid(alpha=0.3, which='both')
    axs[1].legend(fontsize=7)
    fig.suptitle(f"[{args.case}] SPECTRA — {pop}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out / 'spectra.png', dpi=130); plt.close(fig)

    # 3. transfers T_Z and T_E
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.5))
    for nm, A in acc.items():
        tzt = A['tz_true'].mean(axis=0); tzp = A['tz_pred'].mean(axis=0)
        axs[0].plot(k_idx[1:], tzt[1:], 'k--', lw=1.4,
                    label=f'{nm} truth' if nm == list(acc)[0] else None)
        axs[0].plot(k_idx[1:], tzp[1:], lw=1.1, label=f'{nm} pred')
        axs[1].plot(k_idx[1:], tzt[1:] / kp2[1:], 'k--', lw=1.4,
                    label=f'{nm} truth' if nm == list(acc)[0] else None)
        axs[1].plot(k_idx[1:], tzp[1:] / kp2[1:], lw=1.1, label=f'{nm} pred')
    for ax, ttl in ((axs[0], r'$T_Z(k)=\mathrm{Re}\langle\hat\omega^*\hat\Pi\rangle$'),
                    (axs[1], r'$T_E(k)=T_Z/k_{phys}^2$  (physical $k$, L019)')):
        ax.axhline(0, color='k', lw=0.8); ax.set_xlabel(r'shell index $k_{idx}$')
        ax.set_title(ttl); ax.grid(alpha=0.3); ax.set_xscale('log')
        ax.legend(fontsize=7)
    fig.suptitle(f"[{args.case}] TRANSFERS — positive = closure injects into "
                 f"that ring. {pop}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out / 'transfers.png', dpi=130); plt.close(fig)

    # ============================ TABLES =================================== #
    lines = [f"v4-NR A-PRIORI DIAGNOSTICS — case {args.case}",
             f"checkpoint : {args.ckpt}  (epoch {ck.get('epoch')}, "
             f"val {ck.get('val', {}).get('val_loss')})",
             f"metric_version : {M.METRIC_VERSION} (metrics.py, single source)",
             f"POPULATION : {pop}",
             "TIME       : trapezoid on actual frame times; window stated per member",
             "", "== PER-MEMBER SUMMARY (held-out val frames) =="]
    lines.append(f"{'member':22s} {'nfr':>4s} {'t_window':>18s} "
                 f"{'corr_med':>9s} {'corr_mean':>10s} {'rms_ratio':>10s} "
                 f"{'rel_med':>9s}")
    for nm, s in per_member.items():
        lines.append(f"{nm:22s} {s['n_frames']:4d} "
                     f"[{s['t_window'][0]:7.2f},{s['t_window'][1]:7.2f}] "
                     f"{s['corr_median']:9.4f} {s['corr_mean']:10.4f} "
                     f"{s['rms_ratio_mean']:10.4f} {s['rel_median']:9.4f}")
    lines += ["", "== PER-REGION (median over val frames) =="]
    lines.append(f"{'member':22s} " + ' '.join(
        f"{'corr_' + nm:>14s} {'rmsr_' + nm:>13s}" for nm in REGION_NAMES))
    for nm, A in acc.items():
        cells = []
        for rg in REGION_NAMES:
            cs = [q.get(f'corr_{rg}', np.nan) for q in A['recs']]
            rs = [q.get(f'rms_ratio_{rg}', np.nan) for q in A['recs']]
            cells.append(f"{fin(np.nanmedian(cs)):14.4f} "
                         f"{fin(np.nanmedian(rs)):13.4f}")
        lines.append(f"{nm:22s} " + ' '.join(cells))
    lines += ["", "== TRANSFER BAND TABLE (radial shell-index bands) ==",
              "   sign OK/FLIP = does the time-integrated band transfer carry",
              "   the truth's sign; amp = |pred|/|truth| of that integral;",
              "   robust = fraction of frames whose instantaneous band sum",
              "   holds the integrated sign (0.5 noise, >=0.9 structure).",
              "   Bands with truth robustness < 0.7 are ILL-CONDITIONED (L005)",
              "   and are not interpreted.", ""]
    lines.append(f"{'member':20s} {'band':>10s} {'truth_int':>12s} "
                 f"{'pred_int':>12s} {'sign':>5s} {'amp':>8s} "
                 f"{'rob_tru':>8s} {'rob_prd':>8s}  flag")
    for b in band_tab:
        lines.append(f"{b['member']:20s} {b['band']:>10s} "
                     f"{b['truth_int']:12.4e} {b['pred_int']:12.4e} "
                     f"{b['sign']:>5s} {b['amp_ratio']:8.3f} "
                     f"{b['robust_truth']:8.3f} {b['robust_pred']:8.3f}"
                     + ('  ILL-COND' if b['ill_conditioned'] else ''))
    (out / 'diagnostics_table.txt').write_text('\n'.join(lines))
    print('\n'.join(lines), flush=True)

    import csv
    with open(out / 'per_frame_metrics.csv', 'w', newline='') as f:
        keys = sorted({k for r_ in rows for k in r_})
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r_ in rows:
            w.writerow(r_)
    with open(out / 'band_table.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(band_tab[0].keys()))
        w.writeheader()
        for b in band_tab:
            w.writerow(b)
    (out / 'summary.json').write_text(json.dumps(
        {'case': args.case, 'ckpt': str(args.ckpt), 'epoch': ck.get('epoch'),
         'metric_version': M.METRIC_VERSION, 'per_member': per_member},
        indent=2))

    readme = f"""# v4-NR a-priori diagnostics — {args.case}

## What this is
The four a-priori checks on the trained closure: CORRELATION, RMS ratio,
SPECTRA, TRANSFERS. A-priori means the model is scored against stored truth
on held-out frames; no rollout, no feedback.

Checkpoint: `{args.ckpt}` (epoch {ck.get('epoch')}).
Metric definitions: `ml_closure/metrics.py`, METRIC_VERSION {M.METRIC_VERSION},
imported — no definitions are restated here (L009).

## What is compared against what (the pairing)
- TRUTH  = the target the LOSS ITSELF TRAINED ON, taken from the training
  pipeline's own code path (`RunData.full_frame` -> the same `y`), i.e. the
  stored **jonly** Pi, after the full-frame |kx|,|ky|<5 box cut, nondimensional
  Pi* = Pi_FF D^2/U(t)^2. It is NOT rebuilt from the npz (L004).
- PREDICTION = `model.predict_physical(...)`, which is Pi* in the SAME
  nondimensional units (sigma_loc is fitted on nondim targets, so inverting it
  returns nondim — L002).
Both sides are therefore the same quantity in the same units. In particular
this is NOT the full-RHS source (J + Brinkman + sponge); pairing a full-RHS
field against a jonly target is a convention artifact that produces
meaningless rho and norm ratios, and is deliberately avoided here.

## Population (L001)
Every number uses the TRAINING VALID MASK of the member the frame came from:
obstacle interior, sponge, and the inlet/upstream cut are excluded. The same
mask is the population for truth, prediction, numerators and denominators
alike. Region breakdowns intersect that mask with the streamwise region
partition (body / formation / rest).

## Conventions
- Spectral: fields are zeroed outside the valid mask BEFORE the FFT
  ("valid-zeroed windowing", L013). Windowing convolves the spectrum, so band
  content is that OF THE WINDOWED FIELD; this is stated, not assumed.
- Shells: `metrics.shell_index_fft2` (rounded integer radial index).
- Physical wavenumber: k_phys = 2*pi*k_idx/L with L = {L_dom:.6f} (L019).
  T_E = T_Z / k_phys^2 divides by PHYSICAL k, never the index.
- Transfers: T_Z(k) = Re<omega_hat* Pi_hat> ring-summed. Positive = the
  closure injects into that ring, negative = removes.
- Time: band integrals are trapezoid on the ACTUAL frame times, never
  mean-of-rows; each member's val window is stated in the table.
- Sign robustness: fraction of val frames whose instantaneous band sum carries
  the sign of the time-integrated band value (0.5 = noise, >=0.9 = structure).
  Bands whose TRUTH robustness < 0.7 are marked ILL-COND and not interpreted
  (L005).

## Files
- `correlation_rms_timeseries.png` — rho and rms ratio per val frame, per member
- `spectra.png` — shell spectrum of Pi_pred vs Pi_true, and their ratio
- `transfers.png` — T_Z(k) and T_E(k), prediction vs truth
- `diagnostics_table.txt` — per-member summary, per-region medians, band table
- `per_frame_metrics.csv`, `band_table.csv`, `summary.json`

## Reading it
rms ratio is the amplitude check: <1 = the closure under-fires, >1 = it
over-fires. rho is shape agreement and is insensitive to amplitude — the two
must be read TOGETHER, which is why they share a figure.
"""
    (out / 'README.md').write_text(readme)
    print(f"[diag] DONE -> {out}", flush=True)


if __name__ == '__main__':
    main()
