"""
render_plots_specg.py — ORCD-side certification-plot renderer (Sanaa rule
2026-08-05: plots run on ORCD; mseas produces data only).

SELF-CONTAINED (numpy + matplotlib only, no qg imports; metrics.py's
CONVENTION PRIMITIVES section is numpy-only and is imported for the ruled
colour scale): reads ONE synced member product
DNS_LES_s8_specg_jac32_dl15.npz and renders the pilot plots_specg layout
under <member_dir>/plots_specg/:
  omega_bar_fNNNN.png   every 15 saved frames, seismic, gaussian interp,
      FIXED omega* = omega*D/U(t) colour scale (CONVENTIONS section 3a),
      saturating fraction stated, masked pixels blank, equal aspect
  pi_ff_fNNNN.png       same cadence; Pi has no ruled scale, so a symmetric
      99.5-pct clim on the VALID population, stated on the panel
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

import metrics as M

SPONGE_THRESH = 1.0e-2
# FIXED 2026-08-07 (convention sweep, L014): the comment here read "asserted
# against meta below" and no such assert existed anywhere in the file -- the
# product meta carries no Lx at all. The assert is now real and is taken
# against the member's OWN solver config (the L019 enforcement clause), so a
# member on a different domain raises instead of being silently rescaled.
L_DOM = 8.0 * np.pi          # default; checked against the member config


def domain_length(mdir):
    """L from the member's own saved solver config (L019 enforcement)."""
    p = Path(mdir) / 'config.yaml'
    if not p.exists():
        raise FileNotFoundError(
            f'{p} missing -- L_dom cannot be verified against the run and a '
            f'literal 8*pi is not admissible (L019).')
    import yaml
    cfg = yaml.safe_load(p.read_text())
    Lx = float(cfg['qg']['grid']['Lx'])
    Ly = float(cfg['qg']['grid']['Ly'])
    if abs(Lx - Ly) > 1e-9 * max(Lx, 1.0):
        raise ValueError(f'{p}: anisotropic domain Lx={Lx} Ly={Ly}; the ring '
                         f'binning here assumes an isotropic square.')
    return Lx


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
    valid = M.rig_valid_mask(chi_o, chi_s, sponge_max=SPONGE_THRESH)
    validf = valid.astype(np.float64)
    pop_note = ('population: rig valid mask (chi_obs_bar<=0.5 & '
                f'chi_sponge<=1e-2), {int(valid.sum())} px, '
                'valid-zeroed windowing (L001/L013)')
    win = f"window [{times[0]:.2f}, {times[-1]:.2f}], mean over {T} frames"
    pdir = mdir / 'plots_specg'
    pdir.mkdir(exist_ok=True)

    # ---- L019: the domain length is the RUN'S, not a literal -------------- #
    L_dom = domain_length(mdir)
    if abs(L_dom - L_DOM) > 1e-9 * max(L_DOM, 1.0):
        raise ValueError(f'{member}: config.yaml Lx={L_dom!r} != the module '
                         f'constant L_DOM={L_DOM!r}; every k axis and band '
                         f'edge below is built from L (L019). Refusing to '
                         f'render with a domain length the run does not have.')

    # ---- CONVENTIONS section 3 / 3a: omega* and its fixed colour scale ---- #
    # D from THIS run's own coarse chi_obs (area-equivalent diameter, the
    # same formula nr_common.valid_mask_from_chi uses), cross-checked against
    # the recorded per-family value; never the nominal L/20.
    dxg = L_dom / Nx
    D = 2.0 * np.sqrt(float((chi_o > 0.5).sum()) * dxg * dxg / np.pi)
    # cross-check only: the run's own chi is the authority (CONVENTIONS s3),
    # so a disagreement is REPORTED, not silently substituted.
    try:
        D_rec = M.D_of_member(member)
        if abs(D - D_rec) > 1e-3 * D_rec:
            print(f"[render] WARNING {member}: D from this run's chi_obs = "
                  f"{D:.6f} but metrics.D_FROM_CHI records {D_rec:.6f} "
                  f"({100 * abs(D - D_rec) / D_rec:.2f}% apart); using the "
                  f"run's own value and flagging the discrepancy.")
    except KeyError as e:
        print(f'[render] {member}: no recorded D to cross-check ({e})')
    if 'U_snap' in z.files:
        U = np.asarray(z['U_snap'], dtype=np.float64)
        u_src = 'U_snap stored in the product'
    else:
        ut = np.load(mdir / 'U_of_t.npz')
        U = np.interp(times, np.asarray(ut['t'], dtype=np.float64),
                      np.asarray(ut['U'], dtype=np.float64))
        u_src = 'U_of_t.npz interpolated at the frame times'
    if U.shape != times.shape or not np.all(np.isfinite(U)) or np.any(U == 0):
        raise ValueError(f'{member}: unusable U(t) series from {u_src}')

    # FIXED 2026-08-07 (convention sweep): omega_bar was drawn with a free
    # 99.5-percentile clim on DIMENSIONAL vorticity. CONVENTIONS section 3a
    # bans free vorticity scaling -- the percentile is set by the Brinkman
    # penalization sheet at the body, not by flow, so the wake rendered
    # nearly white. Every omega panel this script has produced to date used
    # that scale; they are superseded, not merely restyled.
    vmin_o, vmax_o = M.omega_star_vlim('long', member)
    scale_note = M.omega_star_vlim_note('long', member)
    cmap = plt.get_cmap('seismic').copy()
    cmap.set_bad('0.85')                      # masked pixels blank, never 0

    def _blank(f):
        return np.where(valid, np.asarray(f, dtype=np.float64), np.nan)

    for t in range(0, T, 15):
        oms = np.asarray(ob[t], dtype=np.float64) * (D / float(U[t]))
        sat = M.saturating_fraction(oms, (vmin_o, vmax_o), mask=valid)
        fig, ax = plt.subplots(figsize=(6.4, 6.4))
        im = ax.imshow(_blank(oms), cmap=cmap, vmin=vmin_o, vmax=vmax_o,
                       interpolation='gaussian', origin='lower',
                       aspect='equal')
        ax.contour(validf, levels=[0.5], colors='k', linewidths=0.7)
        ax.set_xticks([]); ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        ax.set_title(f"{member}  omega*  t={times[t]:.2f} (frame {t})\n"
                     f"jac32_full dl=1.5; {scale_note}\n"
                     f"saturating {100 * sat:.2f}% of the valid population; "
                     f"D={D:.5f}, U(t)={U[t]:.5f} ({u_src})", fontsize=8)
        fig.tight_layout()
        fig.savefig(pdir / f"omega_bar_f{t:04d}.png", dpi=110)
        plt.close(fig)

    # Pi has no ruled scale (section 3a is vorticity); the robust symmetric
    # clim stays, taken on the stated population, masked pixels blank.
    vmax_p = float(np.percentile(np.abs(pi[:, valid]), 99.5))
    for t in range(0, T, 15):
        fig, ax = plt.subplots(figsize=(6.4, 6.4))
        im = ax.imshow(_blank(pi[t]), cmap=cmap, vmin=-vmax_p, vmax=vmax_p,
                       interpolation='gaussian', origin='lower',
                       aspect='equal')
        ax.contour(validf, levels=[0.5], colors='k', linewidths=0.7)
        ax.set_xticks([]); ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        ax.set_title(f"{member}  pi_ff  t={times[t]:.2f} (frame {t})\n"
                     f"jac32_full dl=1.5; clim +-{vmax_p:.3g} (99.5 pct of "
                     f"|pi_ff| on the valid population)\n{pop_note}",
                     fontsize=8)
        fig.tight_layout()
        fig.savefig(pdir / f"pi_ff_f{t:04d}.png", dpi=110)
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
    kphys = M.k_phys_shell(nring, L_dom)      # the run's own L (L019)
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
