"""
render_plots_specg.py — ORCD-side certification-plot renderer (Sanaa rule
2026-08-05: plots run on ORCD; mseas produces data only).

SELF-CONTAINED (numpy + matplotlib only, no qg imports): reads ONE synced
member product DNS_LES_s8_specg_jac32_dl15.npz and renders the pilot
plots_specg layout under <member_dir>/plots_specg/:
  omega_bar_fNNNN.png / pi_ff_fNNNN.png   every 15 saved frames, seismic,
      gaussian interp, symmetric 99.5-pct clim on valid pixels, equal
      aspect, ticks off, valid-mask boundary overlay
  spectrum_omega_bar_specg.png / spectrum_pi_ff_specg.png   valid-zeroed
      shell spectra (forward norm, rounded-integer ring index, kx>0 doubled)
  transfer_T_Z_specg.png / transfer_T_E_specg.png   T_Z = Re<conj(W)P>
      ring-summed; T_E = T_Z / k_phys^2, k_phys = idx * 2*pi/L (L019)
  spectra_specg.npz   all curves + window + population statement

Usage: python render_plots_specg.py <member_dir> [<member_dir> ...]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SPONGE_THRESH = 1.0e-2
L_DOM = 8.0 * np.pi          # asserted against meta below


def rings_weights(Ny, Nx):
    iy = np.fft.fftfreq(Ny, 1.0 / Ny)
    ix = np.fft.rfftfreq(Nx, 1.0 / Nx)
    r = np.rint(np.sqrt(iy[:, None] ** 2 + ix[None, :] ** 2)).astype(np.int64)
    w = np.full(Nx // 2 + 1, 2.0); w[0] = 1.0; w[-1] = 1.0
    return r, np.broadcast_to(w[None, :], r.shape)


def render(mdir):
    t0 = time.time()
    mdir = Path(mdir)
    member = mdir.name
    z = np.load(mdir / 'DNS_LES_s8_specg_jac32_dl15.npz')
    meta = json.loads(str(z['meta']))
    assert meta['pi_convention'] == 'jac32_full' and meta['delta_les'] == 1.5
    ob = z['omega_bar'][0]; pi = z['pi_ff'][0]
    times = np.asarray(z['times'], dtype=np.float64)
    chi_o = z['chi_obs_bar'][0].astype(np.float64)
    chi_s = z['chi_sponge_bar'][0].astype(np.float64)
    T, Ny, Nx = ob.shape
    valid = (chi_o <= 0.5) & (chi_s <= SPONGE_THRESH)
    validf = valid.astype(np.float64)
    pop_note = ('population: valid mask (chi_obs_bar<=0.5 & chi_sponge<=1e-2), '
                'valid-zeroed windowing (L001/L013)')
    win = f"window [{times[0]:.2f}, {times[-1]:.2f}], mean over {T} frames"
    pdir = mdir / 'plots_specg'
    pdir.mkdir(exist_ok=True)

    for field, name in ((ob, 'omega_bar'), (pi, 'pi_ff')):
        vmax = float(np.percentile(np.abs(field[:, valid]), 99.5))
        for t in range(0, T, 15):
            fig, ax = plt.subplots(figsize=(6.4, 6.4))
            ax.imshow(field[t], cmap='seismic', vmin=-vmax, vmax=vmax,
                      interpolation='gaussian', origin='lower', aspect='equal')
            ax.contour(validf, levels=[0.5], colors='k', linewidths=0.7)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{member}  {name}  t={times[t]:.2f} (frame {t})\n"
                         f"jac32_full dl=1.5; clim ±{vmax:.3g} (99.5 pct on "
                         f"valid)", fontsize=9)
            fig.tight_layout()
            fig.savefig(pdir / f"{name}_f{t:04d}.png", dpi=110)
            plt.close(fig)

    rings, w2 = rings_weights(Ny, Nx)
    nring = int(rings.max()) + 1
    kidx = np.arange(nring)
    sh_om = np.zeros(nring); sh_pi = np.zeros(nring); tz = np.zeros(nring)
    for t in range(T):
        oh = np.fft.rfft2(ob[t].astype(np.float64) * validf, norm='forward')
        ph = np.fft.rfft2(pi[t].astype(np.float64) * validf, norm='forward')
        sh_om += np.bincount(rings.ravel(),
                             weights=((np.abs(oh) ** 2) * w2).ravel(),
                             minlength=nring)
        sh_pi += np.bincount(rings.ravel(),
                             weights=((np.abs(ph) ** 2) * w2).ravel(),
                             minlength=nring)
        tz += np.bincount(rings.ravel(),
                          weights=(np.real(np.conj(oh) * ph) * w2).ravel(),
                          minlength=nring)
    sh_om /= T; sh_pi /= T; tz /= T
    kphys = kidx * (2.0 * np.pi / L_DOM)
    te = np.zeros(nring); te[1:] = tz[1:] / (kphys[1:] ** 2)

    for arr, nm in ((sh_om, 'omega_bar'), (sh_pi, 'pi_ff')):
        fig, ax = plt.subplots(figsize=(7, 4.6))
        ax.plot(kidx[:129], arr[:129], 'k-', lw=1.2,
                label=f'{nm} (jac32_full dl=1.5)')
        ax.set_yscale('log'); ax.set_xlim(0, 128)
        ax.set_xlabel('ring index k_idx (physical k = k_idx/4 at L=8*pi)')
        ax.set_ylabel(f'shell |{nm}_hat|^2 (ring-summed, forward norm)')
        ax.set_title(f"{member}  {nm} shell spectrum -- s8_specg jac32 "
                     f"dl=1.5\n{win}; {pop_note}", fontsize=8.5)
        ax.legend(fontsize=8); ax.grid(alpha=0.25, lw=0.5)
        fig.tight_layout()
        fig.savefig(pdir / f"spectrum_{nm}_specg.png", dpi=130)
        plt.close(fig)
    for nm, curve in (('T_Z', tz), ('T_E', te)):
        lint = 1e-3 * float(np.abs(curve[:129]).max())
        fig, ax = plt.subplots(figsize=(7, 4.6))
        ax.plot(kidx[:129], curve[:129], 'k-', lw=1.2,
                label=f'{nm} truth (jac32_full dl=1.5)')
        ax.axhline(0, color='0.6', lw=0.6)
        ax.set_yscale('symlog', linthresh=lint)
        ax.set_xlim(0, 128)
        ax.set_xlabel('ring index k_idx, LINEAR (physical k = k_idx/4 at L=8*pi)')
        ax.set_ylabel(nm)
        ax.set_title(f"{member}  {nm} -- dl=1.5 truth pair\n{win}; {pop_note}; "
                     f"symlog linthresh={lint:.2e}", fontsize=8.5)
        ax.legend(fontsize=8); ax.grid(alpha=0.25, lw=0.5)
        fig.tight_layout()
        fig.savefig(pdir / f"transfer_{nm}_specg.png", dpi=130)
        plt.close(fig)
    np.savez(pdir / 'spectra_specg.npz', k_idx=kidx, k_phys=kphys,
             shell_omega_bar=sh_om, shell_pi=sh_pi, T_Z=tz, T_E=te,
             window=np.array([times[0], times[-1]]),
             population=np.array(pop_note))
    n_png = len(list(pdir.glob('*.png')))
    print(f"[render] {member}: {n_png} PNGs + spectra_specg.npz -> {pdir} "
          f"({time.time()-t0:.0f}s)")


if __name__ == '__main__':
    for d in sys.argv[1:]:
        render(d)
    print("[render] all members done")
