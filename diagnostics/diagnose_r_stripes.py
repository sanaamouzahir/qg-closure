"""diagnose_r_stripes.py -- provenance of the high-frequency vertical
stripes in the r_SVGP snapshot panels (Sanaa order 2026-08-18g: diagnose
before any display decision; no silent cosmetic filtering, L003/L016).

Runs on a map__<member>.npz written by the EXTENDED stage0_sigma_err.py
(probe sha 5a1c6893...: per-frame snap_r / snap_sigma_gp / snap_pred_std /
snap_ystd / snap_sigma_loc dumps).  Population (L001): the probe's own
valid mask; far-row band = rows >= 25 px away from the body bbox, i.e.
the "spanning all y" stripe population away from the wake.

WHAT IT TESTS, per snapshot frame:
 1. stripe wavenumber: FFT of the far-row column-mean of r over the
    scored downstream band, reported in INDEX units against the two
    candidate spectral edges (target box cut |kx|,|ky|<5 -> ringing
    wl > N/5 px; dealias edges k=2/3 Nyquist and the fDNS ring ~120
    -> wl 3.0 / 2.1 px on N=256).
 2. sigma_loc amplification: high-pass rms of the far-row column mean in
    standardized (r) vs RAW units (r * sigma_loc, the trainer's own
    sigma_loc read dumped by the probe, L004), plus the far-field mean
    sigma_loc (the amplification factor's scale).
 3. attribution: the same high-pass statistic and the phase correlation
    of the high-passed column means for pred_std (CNN), ystd = y /
    sigma_loc (target) and 1/sigma_loc (the table itself).

FINDINGS 2026-08-18 (island IND FPC-const, tau=3 -- the frame Sanaa
named; numbers in the session report):
  stripe k256 ~ 45-50 (wl 5-6 px) matches NEITHER spectral edge (box cut
  wl > 51 px, dealias 3.0 / 2.1 px), and is NOT the sigma_loc table
  painted into r (phase corr(HP r, HP 1/sigma_loc) ~ 0.0).  The carrier
  is the CNN PREDICTION: corr(HP r, HP pred_std) = -0.99, target ystd
  smooth (HP rms 0.0006 vs 0.005 for r and pred).  In RAW units the
  ripple does not vanish: 0.0017 (raw pred/resid) vs 0.005 standardized
  -- standardization by the quiescent far-field sigma_loc ~ 0.18
  amplifies a genuine low-amplitude CNN ripple ~3x, it does not create
  it.  The reference y itself is clean (raw HP rms 0.00007).

Usage: python diagnose_r_stripes.py <map__member.npz> [frame_idx ...]
"""
import sys

import numpy as np


def analyze(path, frames):
    z = np.load(path)
    valid = np.asarray(z['valid'], bool)
    N = valid.shape[0]
    sdf = np.asarray(z['sdf'], float)
    ys, _ = np.where(sdf < 0)
    y0, y1 = ys.min(), ys.max()
    rows_far = np.r_[10:max(11, y0 - 25), min(N - 11, y1 + 25):N - 10]
    V = np.where(valid, 1.0, np.nan)
    print(f'{path}: N={N}, far rows n={rows_far.size} '
          f'(>=25 px from body rows [{y0},{y1}]) -- population = probe '
          f'valid mask, far-row band')
    print('landmarks: box cut k_idx<5 -> ringing wl >%.0f px; dealias '
          '2/3 Nyq k=%d -> wl 3.0 px; fDNS ring k~120 -> wl 2.1 px'
          % (N / 5, N // 3 * 2 // 2))

    def colmean(f):
        return np.nanmean((f * V)[rows_far], axis=0)

    def hp(cm):
        k = np.ones(9) / 9
        return cm - np.convolve(np.nan_to_num(cm), k, mode='same')

    for kf in frames:
        r = np.asarray(z['snap_r'][kf], float)
        sl = np.asarray(z['snap_sigma_loc'][kf], float)
        yst = np.asarray(z['snap_ystd'][kf], float)
        pst = np.asarray(z['snap_pred_std'][kf], float)
        scored = np.where(np.isfinite(colmean(r)))[0]
        cut = slice(scored.min() + 8, scored.max() - 3)
        cms = {'r_std': colmean(r), 'pred_std': colmean(pst),
               'ystd': colmean(yst), 'inv_sloc': colmean(1.0 / sl),
               'r_raw': colmean(r * sl), 'y_raw': colmean(yst * sl),
               'pred_raw': colmean(pst * sl)}
        hps = {k: hp(v)[cut] for k, v in cms.items()}
        ok = np.all([np.isfinite(v) for v in hps.values()], axis=0)
        hps = {k: v[ok] for k, v in hps.items()}
        seg = cms['r_std'][cut]
        seg = seg[np.isfinite(seg)] - np.nanmean(seg)
        P = np.abs(np.fft.rfft(seg * np.hanning(seg.size), n=1024)) ** 2
        fr = np.fft.rfftfreq(1024)
        band = (fr * N > 15) & (fr * N < 70)
        ib = np.argmax(np.where(band, P, 0))
        t = float(np.asarray(z['snap_times_actual'])[kf])

        def rms(a):
            return float(np.sqrt((a ** 2).mean()))

        def cc(a, b):
            return float(np.corrcoef(hps[a], hps[b])[0, 1])

        print(f'-- frame {kf} (t={t:.2f}) --')
        print(f'   stripe k{N} = {fr[ib]*N:5.1f} (wl {1/fr[ib]:4.1f} px)')
        print('   HP col-mean rms: ' + '  '.join(
            f'{k}={rms(v):.5f}' for k, v in hps.items()))
        print(f'   phase corr vs r_std: pred_std {cc("r_std","pred_std"):+.3f}'
              f'  ystd {cc("r_std","ystd"):+.3f}'
              f'  1/sigma_loc {cc("r_std","inv_sloc"):+.3f}')
        print(f'   far-field <sigma_loc> = '
              f'{float(np.nanmean((sl*V)[rows_far][:, cut])):.3f}')


if __name__ == '__main__':
    analyze(sys.argv[1],
            [int(a) for a in sys.argv[2:]] or [0, 1])
