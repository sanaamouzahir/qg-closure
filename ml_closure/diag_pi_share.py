"""diag_pi_share.py -- what fraction of the resolved tendency does Pi
carry? (Sanaa 2026-08-03: "if Pi is ~5% of the tendency, a 0.04 corr gain
is exactly proportionate.")

Units (L002): both fields are STORED PHYSICAL build outputs consumed
through the training loader's own code path (L004) -- rd.pi (physical
subgrid forcing) and the zeta_dot input channel (physical resolved
tendency d omega_bar/dt). No fitted constant is applied or inverted.

Population (L001): training valid mask; band-limited variants use
valid-masked fields (same convention as every spectrum in this repo).

Outputs per frame + pooled: rms(Pi)/rms(zeta_dot) full-band and k<=100.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dataset_piff import RunData, split_frames, build_runs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--ckpt', required=True, help='conf source')
    ap.add_argument('--n-frames', type=int, default=24)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    ck['conf'].setdefault('data', {})['dealias_correct_pi'] = True
    ck['conf'].setdefault('model', {})['use_region_input'] = True
    rd = RunData(args.run_dir, ck['conf'])
    vm = rd.valid
    n = len(rd.times)
    frames = np.unique(np.linspace(0, n - 1, args.n_frames).astype(int))

    ky = np.fft.fftfreq(rd.Ny) * rd.Ny
    kx = np.fft.fftfreq(rd.Nx) * rd.Nx
    lp = (np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2) <= 100.0)

    def band_rms(f2d):
        fm = np.where(vm, f2d, 0.0)          # population: valid mask
        full = float(np.sqrt(np.mean(fm[vm] ** 2)))
        fl = np.fft.ifft2(np.fft.fft2(fm) * lp).real
        low = float(np.sqrt(np.mean(fl[vm] ** 2)))
        return full, low

    rows = []
    n_fr = len(rd.times)
    for fi in frames:
        pi = np.asarray(rd.pi[int(fi)], dtype=np.float64)
        # tendency = centered FD of stored physical omega (crop idx 4 is a
        # SCALAR conditioning snap, not the tendency field)
        i0h = max(int(fi) - 1, 0)
        i1h = min(int(fi) + 1, n_fr - 1)
        zd = ((rd.omega[i1h].astype(np.float64)
               - rd.omega[i0h].astype(np.float64))
              / max(float(rd.times[i1h] - rd.times[i0h]), 1e-30))
        p_f, p_l = band_rms(pi)
        d_f, d_l = band_rms(zd)
        rows.append([float(rd.times[int(fi)]), p_f, d_f, p_f / d_f,
                     p_l, d_l, p_l / d_l])
        print(f'[pi-share] t={rows[-1][0]:.2f} full={rows[-1][3]:.4f} '
              f'k100={rows[-1][6]:.4f}', flush=True)

    arr = np.array(rows)
    hdr = 't,pi_rms,zdot_rms,share_full,pi_rms_k100,zdot_rms_k100,share_k100'
    np.savetxt(out / 'pi_share.csv', arr, delimiter=',', header=hdr)
    med_f, med_l = np.median(arr[:, 3]), np.median(arr[:, 6])
    body = (f'{Path(args.run_dir).name} Pi share of resolved tendency '
            f'(valid px, {len(frames)} frames)\n'
            f'  full band: median {med_f:.4f} '
            f'(range {arr[:, 3].min():.4f}-{arr[:, 3].max():.4f})\n'
            f'  k<=100:    median {med_l:.4f} '
            f'(range {arr[:, 6].min():.4f}-{arr[:, 6].max():.4f})\n')
    (out / 'summary.md').write_text(body)
    print(body)


if __name__ == '__main__':
    main()
