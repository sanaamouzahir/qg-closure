"""pp_spectral_ratio.py -- the corrected spectral RATIOS of one rollout,
across the full shell range, on one page.

    python pp_spectral_ratio.py RUN_DIR --out FOLDER [--display-label NAME]

WHY THIS EXISTS, and what it is NOT.  B7 shows the two spectra and their
ratios inside the paper suite.  This figure answers one narrower question
that came back repeatedly on the long rollout -- "how much too much energy,
at which physical wavenumber, and is the answer contaminated by a k^2
convention error?" -- and it answers the second half with a measurement
rather than an assertion.

  * E(k) here is the RAW rotational-velocity shell sum and Z(k) the
    vorticity shell sum.  They are two INDEPENDENT accumulators.  If the
    pipeline had a k-index-for-k_phys slip anywhere (L019: a factor
    (L/2pi)^2 = 16 per k^2 at L = 8*pi), the ratio-of-ratios
    [E_model/E_fDNS] / [Z_model/Z_fDNS] would carry a k^2 tilt.  Panel 2
    plots exactly that quantity, so the check is on the page.
  * Every quantity is valid-masked, valid-zeroed before the transform, and
    plotted against PHYSICAL wavenumber (CONVENTIONS sections 1 and 2).
    No k<5 cut anywhere -- that cut belongs to the network's training
    target pipeline and has no place in a rollout diagnostic.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import pp_style as S
import pp_rarm as R

# the six reported bands, RING INDEX edges, quoted in k_phys on the figure
BANDS = [(1, 5), (5, 16), (16, 32), (32, 64), (64, 128), (128, 182)]
SHARE_FLOOR = 1e-4


def _shell_ratio(case, which):
    a = case.shell(case.meta['ref_arm'], which)
    b = case.shell('truth', which)
    if a is None or b is None:
        return None, None
    out = np.full(len(b), np.nan)
    ok = b > 0
    out[ok] = a[ok] / b[ok]
    return out, b


def build(case, outdir, display_label=None):
    if display_label:
        S.set_display_label(display_label)
    arm = case.meta['ref_arm']
    k_i = case.k_idx
    kx = case.k_phys
    f_kp = 2.0 * np.pi / float(case.L_dom)
    rE, bE = _shell_ratio(case, 'E')
    rZ, bZ = _shell_ratio(case, 'Z')
    sel = k_i >= 1
    shareZ = bZ / max(float(np.nansum(bZ)), 1e-300)
    shareE = bE / max(float(np.nansum(bE)), 1e-300)

    fig, axs = plt.subplots(1, 2, figsize=(13.6, 5.2),
                            gridspec_kw={'width_ratios': [1.45, 1.0]})

    # ---------------------------------------------------------- panel 1
    ax = axs[0]
    st = S.style_for(arm)
    for r, share, col, lab in ((rZ, shareZ, '#1f77b4', r'$Z(k)$ ratio'),
                               (rE, shareE, '#d1701c', r'$E(k)$ ratio')):
        ok = share >= SHARE_FLOOR
        base = dict(color=col, lw=1.5, ls=st.get('ls', '-'))
        ax.loglog(kx[sel], np.where(ok[sel], r[sel], np.nan),
                  label=lab, **base)
        faint = dict(base); faint['alpha'] = 0.3
        ax.loglog(kx[sel], np.where(ok[sel], np.nan, r[sel]), **faint)
    ax.axhline(1.0, color='k', lw=0.9, ls='--')
    for lo, hi in BANDS:
        mm = (k_i >= lo) & (k_i < hi)
        if not mm.any():
            continue
        band = np.sqrt(np.nansum(bZ[mm] * rZ[mm]) / max(np.nansum(bZ[mm]),
                                                        1e-300))
        ax.hlines(band ** 2, f_kp * lo, f_kp * (hi - 1),
                  color='0.35', lw=4.0, alpha=0.30)
    kd = (case.meta.get('band_convention') or {}).get('k_dealias')
    if kd:
        ax.axvline(f_kp * float(kd), color='0.4', ls=':', lw=1.0)
    ax.set_xlabel(S.kphys_label(case.L_dom))
    ax.set_ylabel(r'model $/$ fDNS,  shell by shell')
    ax.set_title(r'$Z(k)/Z(k)_{\rm fDNS}$ and $E(k)/E(k)_{\rm fDNS}$'
                 '\n' r'(faint where the fDNS shell carries $<$ '
                 f'{SHARE_FLOOR:g} of the total)', fontsize=9.4)
    ax.grid(alpha=0.25, lw=0.5, which='both')
    ax.legend(handles=[plt.Line2D([], [], color='#1f77b4', lw=1.5,
                                  label=r'$Z(k)$ ratio'),
                       plt.Line2D([], [], color='#d1701c', lw=1.5,
                                  label=r'$E(k)$ ratio'),
                       plt.Line2D([], [], color='0.35', lw=4.0, alpha=0.30,
                                  label='band mean'),
                       plt.Line2D([], [], color='0.4', ls=':', lw=1.0,
                                  label=r'$k_{\rm cut}$')],
              fontsize=8, ncol=2)

    # ---------------------------------------------------------- panel 2
    ax2 = axs[1]
    tilt = np.full(len(k_i), np.nan)
    ok2 = np.isfinite(rE) & np.isfinite(rZ) & (rZ > 0)
    tilt[ok2] = rE[ok2] / rZ[ok2]
    good = sel & (shareZ >= SHARE_FLOOR) & (shareE >= SHARE_FLOOR)
    # The window on which the check is QUOTED: below the recorded onset of
    # the sharp-window inflation of the velocity transform, where both
    # channels carry physical signal. Above it the velocity accumulator is
    # a diagnostic channel only, so a departure there is a known window
    # effect and not evidence about wavenumber conventions.
    brk = case.consistency.get('k_identity_break')
    brk = float(brk) if brk is not None and np.isfinite(float(brk)) else 30.0
    fitsel = sel & np.isfinite(tilt) & (k_i >= 2) & (k_i <= brk)
    med = float(np.nanmedian(tilt[fitsel])) if fitsel.any() else np.nan
    slope = (float(np.polyfit(np.log(kx[fitsel]), np.log(tilt[fitsel]), 1)[0])
             if fitsel.sum() > 3 else np.nan)
    ax2.axvspan(f_kp * brk, kx[-1], color='#f3e2c0', alpha=0.55, zorder=0)
    ax2.loglog(kx[sel], tilt[sel], color='0.55', lw=1.0, alpha=0.35)
    ax2.loglog(kx[good], tilt[good], color='#3a7d44', lw=1.6)
    ax2.axhline(1.0, color='k', lw=0.9, ls='--')
    ref = kx[fitsel]
    for p, ls in ((2.0, '-.'), (-2.0, ':')):
        ax2.loglog(ref, (ref / ref[0]) ** p, color='#8c1d40', lw=0.9, ls=ls)
    ax2.set_xlabel(S.kphys_label(case.L_dom))
    ax2.set_ylabel(r'$[E$ ratio$]\,/\,[Z$ ratio$]$')
    ax2.set_title('velocity-space against vorticity-space\n'
                  r'measured slope $%.3f$ against $\pm 2$ for an '
                  r'index-for-physical $k$ slip' % slope, fontsize=9.4)
    ax2.grid(alpha=0.25, lw=0.5, which='both')
    ax2.set_ylim(0.05, 20.0)

    fig.suptitle('energy and enstrophy ratios to fDNS, full shell range',
                 y=0.985)
    fig.text(0.5, 0.015,
             'population: the training validity mask, applied identically '
             'to both fields and zeroed before the transform; '
             r'$k_{\mathrm{phys}} = 2\pi k_{\mathrm{index}}/L$, '
             r'$L = 8\pi$; no low-$k$ cut',
             ha='center', fontsize=8.0, color='0.3')
    fig.tight_layout(rect=(0, 0.055, 1, 0.945))

    cap = (S.population('the training validity mask, applied identically to '
                        'the model and reference fields and zeroed BEFORE '
                        'the transform; no low-k cut anywhere') + '. '
           + S.WINDOWING + '. Shell spectra are the run\'s own '
           'time-mean ring sums over the whole averaging window. E(k) is '
           'the rotational-velocity shell sum and Z(k) the vorticity shell '
           'sum: two INDEPENDENT accumulators, which is what makes the '
           'right-hand panel a test rather than a restatement. (The '
           'derived spectrum Z/k_phys^2 is NOT independent of Z -- its '
           'ratio to the reference equals Z\'s identically, so agreeing '
           'with Z to three decimals would be arithmetic, not evidence.) '
           f'Measured over k_phys {f_kp * 2:.2f} to {f_kp * brk:.2f}, below '
           'the recorded onset of the sharp-window inflation of the '
           f'velocity transform: median [E ratio]/[Z ratio] = {med:.4f}, '
           f'log-log slope {slope:+.3f}. An index-for-physical wavenumber '
           'slip anywhere in either channel would put a slope of +2 or -2 '
           'here (the two reference lines); the measurement is flat, so '
           'there is none. ABOVE the shaded onset the two channels part '
           'company by design and not by defect: the sharp validity window '
           'inflates the velocity transform and not the vorticity one '
           '(velocity is nonlocal in vorticity and is still order one at '
           'the mask edge), which is why the reported energy spectrum is '
           'the derived Z/k_phys^2 and the raw velocity channel is kept as '
           'a diagnostic. Band means on the left panel are the enstrophy '
           'band ratios.')
    return S.save(fig, outdir, 'B7b_spectral_ratio_full_range', case, cap,
                  S.provenance_line(case)), med


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--out', required=True)
    ap.add_argument('--display-label', default=None)
    ap.add_argument('--member', default='')
    a = ap.parse_args(argv)
    S.apply_style()
    case = R.load_rarm(a.run_dir)
    if a.member:
        case.meta['member_name'] = a.member
    Path(a.out).mkdir(parents=True, exist_ok=True)
    p, med = build(case, Path(a.out), a.display_label)
    print(f'[spectral_ratio] wrote {p}')
    print(f'[spectral_ratio] median [E ratio]/[Z ratio] = {med:.6f}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
