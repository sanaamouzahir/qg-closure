"""nr_pi_spectrum.py -- the A-PRIORI diagnostic the validation suite was
missing: the RING SPECTRUM of the model's Pi against the stored target's,
measured on TRUTH states only (no rollout involved).

WHY (rollout agent, 2026-08-06). The v4-NR models score ~0.98 correlation and
~1.00 rms ratio against the stored jonly target, on truth states, at every
time -- and yet injecting their Pi drives an amplitude runaway with a ~100x
enstrophy shelf at the grid scale. Correlation and rms are dominated by the
energetic large scales; they are almost blind to the high-k tail. A source
term injected EVERY step accumulates wherever the resolved dynamics cannot
remove it, so the tail is exactly what an a-posteriori rollout is sensitive
to. This script measures it.

Both legs go through the production paths (L004/L011): the model through
closure_forcing.ClosureForcing (same input build as training and as the
rollout), the target through dataset_piff.RunData (same loader that trained
it, so target_lowk_boxcut and every other transform match).

Population (L001): the TRAINING valid mask -- the population on which the
model is defined and was scored; fields are valid-zeroed before the FFT
(L013), the same windowing convention as every other spectrum in this
campaign. Ring binning on the rounded integer radial index; rfft2
norm='forward', kx>0 doubled except Nyquist (PLOT_CONVENTIONS.md).

The case-1 conditioning (source dealias + radial |k|<5 kill) is applied to a
THIRD channel so the plot shows what is actually injected, not only what the
model emits.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nr_common import CoarseRollout, make_state_direct, sha256_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--member', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--product', default='DNS_LES_s8_specg_jac32_dl15.npz')
    ap.add_argument('--t-lo', type=float, default=45.0)
    ap.add_argument('--n-frames', type=int, default=24)
    ap.add_argument('--k-cut', type=float, default=5.0)
    ap.add_argument('--out', default='PI_SPECTRUM')
    args = ap.parse_args()
    member = Path(args.member)
    out = member / args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_default_dtype(torch.float64)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    C = CoarseRollout(member, args.product, device=dev, with_U=True)
    solver_c, dt, N = C.solver, C.dt, C.N
    from qg.solver.opt.basis import to_physical, to_spectral
    from closure_forcing import ClosureForcing
    F = ClosureForcing('nn_closure', str(member), ckpt_path=args.ckpt,
                       device=dev, chain='none', to_physical=to_physical,
                       to_spectral=to_spectral, gp=False)
    rd = F.r
    times = C.times
    i0 = int(np.argmin(np.abs(times - args.t_lo)))
    idxs = list(range(i0, min(i0 + args.n_frames, len(times))))

    iy = np.fft.fftfreq(N) * N
    ix = np.fft.rfftfreq(N) * N
    km = np.sqrt(iy[:, None] ** 2 + ix[None, :] ** 2)
    kmag_t = torch.from_numpy(km).to(dev)
    kint = torch.from_numpy(np.rint(km).astype(np.int64)).to(dev)
    nk = int(kint.max()) + 1
    w2 = np.ones((N, N // 2 + 1)); w2[:, 1:] = 2.0; w2[:, -1] = 1.0
    w2_t = torch.from_numpy(w2).to(dev)
    kflat = kint.reshape(-1)
    ones = torch.ones((1, N, N // 2 + 1), dtype=torch.complex128, device=dev)
    kept = solver_c.derivative.dealias(ones.clone())[0].abs() > 0.5
    k_dealias_idx = float(km[kept.cpu().numpy()].max())

    def shellsum(x2d):
        return torch.bincount(kflat, (x2d * w2_t).reshape(-1),
                              minlength=nk)[:nk].cpu().numpy()

    vmask = torch.from_numpy(rd.valid.astype(np.float64)).to(dev)
    vt = torch.from_numpy(rd.valid).to(dev)
    acc = {k: np.zeros(nk) for k in ('model', 'truth', 'inj', 'cross')}
    rows = []
    for j, idx in enumerate(idxs):
        t = float(times[idx])
        qh = to_spectral(torch.from_numpy(np.ascontiguousarray(
            np.asarray(C.om_bar[idx], np.float64)))[None].to(dev))
        st = make_state_direct(qh, dt, solver_c.derivative, t)
        st.update_uv()
        fh = F(st)                                  # spectral, valid-masked
        pi_m = to_physical(fh)[0]
        z = solver_c.derivative.dealias(fh.clone()) * (kmag_t >= args.k_cut)
        pi_i = to_physical(z)[0]
        pi_t = torch.from_numpy(np.asarray(rd.pi[idx], np.float64)).to(dev)
        pi_t = torch.where(vt, pi_t, torch.zeros_like(pi_t))
        hm = torch.fft.rfft2(pi_m * vmask, norm='forward')
        ht = torch.fft.rfft2(pi_t * vmask, norm='forward')
        hi = torch.fft.rfft2(pi_i * vmask, norm='forward')
        acc['model'] += shellsum(hm.abs() ** 2)
        acc['truth'] += shellsum(ht.abs() ** 2)
        acc['inj'] += shellsum(hi.abs() ** 2)
        acc['cross'] += shellsum(torch.real(torch.conj(ht) * hm))
        a_, b_ = pi_m[vt].double(), pi_t[vt].double()
        rows.append(dict(
            t=t, frame=idx,
            corr=float((a_ * b_).sum()
                       / torch.clamp(a_.norm() * b_.norm(), min=1e-300)),
            rms_model=float(a_.pow(2).mean().sqrt()),
            rms_truth=float(b_.pow(2).mean().sqrt())))
    for k in acc:
        acc[k] /= len(idxs)

    def band(a, lo, hi):
        return float(a[lo:min(hi, nk)].sum())
    kd = int(k_dealias_idx)
    bands = [(1, 10, 'k1_10'), (10, 30, 'k10_30'), (30, 60, 'k30_60'),
             (60, 90, 'k60_90'), (90, kd, 'k90_kd'), (kd, nk, 'above_kd')]
    tab = {}
    for lo, hi, nm in bands:
        zt = band(acc['truth'], lo, hi)
        tab[nm] = dict(
            truth=zt, model=band(acc['model'], lo, hi),
            injected=band(acc['inj'], lo, hi),
            model_over_truth=band(acc['model'], lo, hi) / max(zt, 1e-300),
            injected_over_truth=band(acc['inj'], lo, hi) / max(zt, 1e-300),
            coherence=(band(acc['cross'], lo, hi)
                       / max(np.sqrt(band(acc['truth'], lo, hi)
                                     * band(acc['model'], lo, hi)), 1e-300)))
    res = dict(member=str(member), ckpt=args.ckpt,
               ckpt_sha256=sha256_file(args.ckpt),
               frames=[int(i) for i in idxs],
               t_range=[float(times[idxs[0]]), float(times[idxs[-1]])],
               n_frames=len(idxs), k_dealias_idx=k_dealias_idx,
               k_cut=args.k_cut,
               population=('TRAINING valid mask '
                           f'({int(rd.valid.sum())} px), valid-zeroed '
                           'before the FFT (L013)'),
               spectra_convention=('rfft2 norm=forward, kx>0 doubled except '
                                   'Nyquist, ring bin on rounded |k| index'),
               per_frame=rows, bands=tab,
               overall=dict(
                   corr_median=float(np.median([r['corr'] for r in rows])),
                   rms_ratio_median=float(np.median(
                       [r['rms_model'] / max(r['rms_truth'], 1e-300)
                        for r in rows]))),
               code=dict(nr_pi_spectrum=sha256_file(HERE
                                                    / 'nr_pi_spectrum.py'),
                         closure_forcing=sha256_file(HERE
                                                     / 'closure_forcing.py')))
    (out / 'pi_spectrum.json').write_text(json.dumps(res, indent=1))
    np.savez(out / 'pi_spectrum.npz', k=np.arange(nk), **acc,
             k_dealias_idx=k_dealias_idx)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    k = np.arange(nk)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    axs[0].loglog(k[1:], acc['truth'][1:], 'k--', lw=1.8,
                  label=r'stored target $\Pi_{\rm truth}$')
    axs[0].loglog(k[1:], acc['model'][1:], color='#1f5fbf', lw=1.5,
                  label=r'model $\Pi$ (raw output)')
    axs[0].loglog(k[1:], acc['inj'][1:], color='#cc6677', lw=1.2, ls=':',
                  label='model $\\Pi$ after case-1 conditioning (injected)')
    axs[0].set_ylabel(r'ring power of $\Pi$')
    axs[0].set_title('a-priori spectrum of the closure term, on TRUTH states')
    with np.errstate(divide='ignore', invalid='ignore'):
        rat = acc['model'] / acc['truth']
        rati = acc['inj'] / acc['truth']
    axs[1].loglog(k[1:], rat[1:], color='#1f5fbf', lw=1.5, label='raw / truth')
    axs[1].loglog(k[1:], rati[1:], color='#cc6677', lw=1.2, ls=':',
                  label='injected / truth')
    axs[1].axhline(1.0, color='k', ls='--', lw=0.9)
    axs[1].set_ylabel('ring power ratio model / truth')
    axs[1].set_title('where the a-priori score is blind')
    for ax in axs:
        ax.axvline(k_dealias_idx, color='r', lw=0.8, ls=':')
        ax.axvline(args.k_cut, color='g', lw=0.8, ls=':')
        ax.set_xlabel(r'ring index $k_{\rm idx}$  ($k=2\pi k_{\rm idx}/L$)')
        ax.grid(alpha=0.3, which='both')
        ax.legend(fontsize=8)
    fig.suptitle(f'{member.name}: {len(idxs)} truth frames '
                 f't={times[idxs[0]]:.2f}-{times[idxs[-1]]:.2f}; population '
                 f'= training valid mask, valid-zeroed before FFT; '
                 f'median corr {res["overall"]["corr_median"]:.4f}, median '
                 f'rms ratio {res["overall"]["rms_ratio_median"]:.4f}',
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'fig_pi_spectrum.png', dpi=160, bbox_inches='tight')
    print(json.dumps({k_: {kk: round(vv, 4) for kk, vv in v.items()
                           if kk.endswith('truth') or kk == 'coherence'}
                      for k_, v in tab.items()}, indent=1))
    print(f'[pi-spec] {res["overall"]} -> {out}')


if __name__ == '__main__':
    main()
