"""
refilter_specg_fleet.py — FLEET builder: Variant-A (jac32_full) Pi at the
RULED delta_les = 1.5, one member per job (Sanaa ruling + pre-fleet
amendment, 2026-08-05). Produces DNS_LES_s8_specg_jac32_dl15.npz with the
FULL training-loader contract (dataset_piff.RunData): the pilot key set PLUS
  U_snap, Re_snap : per-save inlet table values — the legacy producer's own
      convention (make_dataset_manifest: U_tab[steps], steps = save-step
      indices; table from bc.inlet_table, HARD-FAIL if absent — no silent
      constant fallback, L010/L011)
  ubar, vbar      : filtered velocities via the VERBATIM legacy code path
      compute_uv_from_omega (L004 reuse): rotational puv velocities from
      omega_bar + U(t) in the u k0-mode (verified against the source —
      the "no free stream" wording in the relay contradicted the legacy
      convention it cited; the legacy code ADDS U_snap to u, and the
      training normalizer requires it. Flagged in the fleet report.)

Construction (identical to the certified dl-sweep dl=1.5 build):
  states REBUILT with G_1.5 per member (omega_bar f64 compute/f32 store;
  coarse leg consumes the f32-cast state); fine leg = production J,
  fine-solver radial dealias (inert, certified), G_1.5 + square spectral
  truncation (Nyquist zeroed); coarse leg = jac32 (certified at 256^2:
  synthetic gates job 1840643, dl=1.5 state gates in the pre-fleet certify
  job — NOT rerun per member, referenced in meta); jonly; exact-f64
  wavenumbers; V1 transfer assert per member (Nyquist 0.023).
NaN members truncated to t strictly below onset (NAN_TCUT baked in);
per-frame + pre-save isfinite gates (L016/L018); L017 provenance.
Plots per member -> plots_specg_jac32_dl15/ (fields every 15 frames with
valid-mask overlay, shell + transfer spectra).
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
torch.set_default_dtype(torch.float64)

from compute_pi_ff_gaussian_rebuild import load_cpf
from jacobian32 import Jacobian32
from make_dataset_manifest import compute_uv_from_omega
from refilter_specg import (SpecGaussFilter, f64_indices, ring_index,
                            rfft2_weights, SPONGE_THRESH, build_valid_mask,
                            NAN_TCUT)
from refilter_specg_dual import f64_override_derivative
from refilter_specg_dlsweep import transfer_check

DL = 1.5
OUT_NAME = 'DNS_LES_s8_specg_jac32_dl15.npz'


def main():
    ap = argparse.ArgumentParser(description="Variant-A dl=1.5 fleet build (one member)")
    ap.add_argument('member_dir')
    ap.add_argument('--commit', required=True)
    ap.add_argument('--name', default='DNS')
    ap.add_argument('--no-plots', action='store_true')
    ap.add_argument('--t-cut', type=float, default=None,
                    help='override the NAN_TCUT table (measured field-NaN '
                         'onset; keep t strictly below)')
    args = ap.parse_args()

    t0 = time.time()
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    mdir = Path(args.member_dir)
    member = mdir.name
    print(f"[fleet] {member}: script sha256 {script_sha}  commit {args.commit}  "
          f"job {os.environ.get('JOB_ID', 'local')}")

    cpf = load_cpf()
    from qg._output.filter import LESFilter
    from qg.solver.opt.basis import to_physical, to_spectral
    from qg._input.sources.bc import _per_side_sponge_mask

    zf = np.load(mdir / f'{args.name}_FR.npz')
    with open(mdir / f'{args.name}_FR_params.yaml') as f:
        params = yaml.safe_load(f)
    om_all = zf['omega_FR']
    times = np.asarray(zf['times'], dtype=np.float64)
    assert 'chi_obs' in zf.files, f"{member}: no chi_obs in FR (L010 hard-fail)"
    chi_obs_np = np.asarray(zf['chi_obs'])
    B, T_om, Ny, Nx = om_all.shape
    assert B == 1
    dt = float(params['time']['dt'])
    gp = params['grid']
    L = float(gp['Lx'])
    Nyc, Nxc = Ny // 8, Nx // 8

    # frame/time alignment: the writer appends the final state
    # (qg.py solution[:,-1]=state.out()).  When T/save_dt lands on an EXACT
    # integer the buffer is preallocated one slot longer than the in-loop
    # saves that actually fire, and the final state is written into BOTH
    # remaining slots -- so such a member carries TWO trailing copies.
    #   FPSub-sail_6000: 310/0.45 = 688.9 -> 689 frames, 688 times (1 tail)
    #   FPCape-const_short: 220.5/0.45 = 490 exact -> 491 frames, 489 times
    #     (2 tails; the run stopped at 220.4988 so the 490th save at 220.5
    #      never fired).
    # Measured before this branch was widened (SGE job 1847130): on BOTH
    # members frames[0:len(times)] reproduce the in-loop scalar enstrophy at
    # times[k] with rel_rms 0.0 / corr 1.0, while shift +-1 gives rel_rms
    # 0.061 (sub) / 0.070 (cape) -- the retained prefix is aligned, and no
    # frame is zero or non-finite.  The discarded tail is asserted to be
    # final-state material, never in-loop data.
    n_extra = T_om - len(times)
    if 0 < n_extra <= 2:
        tail = om_all[:, len(times):]
        assert np.all(np.isfinite(tail)), \
            f"{member}: trailing frame(s) not finite -- refusing to drop"
        for j in range(1, n_extra):
            assert np.array_equal(tail[:, j], tail[:, 0]), (
                f"{member}: trailing frame {j} is not a duplicate of the "
                f"first trailing frame -- that is in-loop data, not a "
                f"repeated final state; refusing to drop it")
        om_all = om_all[:, :len(times)]
        T_om = len(times)
    assert T_om == len(times), f"{member}: frames {T_om} != times {len(times)}"
    save_dt = float(params['time']['save_rate']) * dt
    t_expect = np.arange(1, len(times) + 1, dtype=np.float64) * save_dt
    assert np.allclose(times, t_expect, rtol=0, atol=1e-9), \
        f"{member}: stored times not the in-loop save grid"

    # NaN-onset truncation (Sanaa ruling; strict prefix; CLI override for a
    # MEASURED earlier field onset — the in-loop isfinite gate is the net)
    t_cut = args.t_cut if args.t_cut is not None else NAN_TCUT.get(member)
    if t_cut is not None:
        keep = times < float(t_cut)
        n_keep = int(keep.sum())
        assert keep[:n_keep].all() and not keep[n_keep:].any()
        om_all = om_all[:, :n_keep]
        times = times[:n_keep]
        print(f"[fleet] {member}: NaN t-cut {t_cut} keeps {n_keep} frames "
              f"(dropped {T_om - n_keep})")
    T = om_all.shape[1]

    # inlet table (legacy producer convention: per-save-step lookup)
    tab_path = Path(params.get('bc', {}).get('inlet_table')
                    or (mdir / 'U_of_t.npz'))
    if not tab_path.exists():
        tab_path = mdir / 'U_of_t.npz'
    assert tab_path.exists(), \
        f"{member}: inlet table missing ({tab_path}) — refusing a constant " \
        f"fallback (L010/L011)"
    zt = np.load(tab_path, allow_pickle=False)
    t_tab = np.asarray(zt['t'], dtype=np.float64)
    steps = np.rint(times / dt).astype(np.int64)
    assert np.abs(t_tab[steps] - times).max() < 1e-9, \
        f"{member}: inlet-table step lookup mismatch"
    U_snap = np.asarray(zt['U'], dtype=np.float64)[steps]
    Re_snap = np.asarray(zt['Re'], dtype=np.float64)[steps]

    # grids, f64 operators, filter, jac32
    grid_FR, deriv_FR = cpf._build_grid_and_derivative(gp, device='cpu')
    cp = dict(gp); cp['Nx'] = Nxc; cp['Ny'] = Nyc
    grid_LES, deriv_LES = cpf._build_grid_and_derivative(cp, device='cpu')
    deriv_FR = f64_override_derivative(deriv_FR, Ny, Nx, L)
    deriv_LES = f64_override_derivative(deriv_LES, Nyc, Nxc, L)
    filt = SpecGaussFilter(LESFilter, grid_FR, deriv_FR, 8, 1.5, DL,
                           to_physical, to_spectral)
    v1 = transfer_check(filt, grid_FR, DL)
    j32 = Jacobian32(Nyc, 'cpu', torch.float64, deriv_LES.inv_laplacian, L, L)
    assert abs(float(j32.ikx[0, 1].imag) - 2 * np.pi / L) < 1e-13

    onesc = torch.ones((1, Nyc, Nxc // 2 + 1), dtype=torch.complex128)
    kept_c = deriv_LES.dealias(onesc)[0].abs() > 0.5
    above = ~kept_c.numpy()
    iyc, ixc = f64_indices(Nyc, Nxc)
    k_rad_cut = float(np.sqrt(iyc[:, None] ** 2
                              + ixc[None, :] ** 2)[kept_c.numpy()].max())

    chi_t = torch.tensor(np.ascontiguousarray(chi_obs_np), dtype=torch.float64)
    chi_obs_bar = np.asarray(filt.from_physical(chi_t).numpy(),
                             dtype=np.float32).squeeze()[None]
    sponge_FR = _per_side_sponge_mask(
        grid_FR,
        x_left=float(params['bc'].get('x_left', 0.05)),
        x_right=1.0 - float(params['bc'].get('width', 0.025)),
        seam_width=float(params['bc'].get('seam_width', 0.025)))
    chi_sponge_bar = np.asarray(
        filt.from_physical(sponge_FR.to(torch.float64)).numpy(),
        dtype=np.float32).squeeze()[None]
    valid = build_valid_mask(chi_obs_bar[0].astype(np.float64),
                             chi_sponge_bar[0].astype(np.float64))
    validf = valid.astype(np.float64)

    rings = ring_index(Nyc, Nxc)
    w2 = np.asarray(rfft2_weights(Nyc, Nxc))
    nring = int(rings.max()) + 1

    ob = np.zeros((T, Nyc, Nxc), dtype=np.float32)
    pi = np.zeros_like(ob)
    frac = np.zeros(T)
    sh = np.zeros(nring); tz = np.zeros(nring)
    tl = time.time()
    with torch.no_grad():
        for t in range(T):
            om = torch.tensor(np.ascontiguousarray(om_all[0, t]),
                              dtype=torch.float64)
            ob_t = filt.from_physical(om)
            ob[t] = ob_t.numpy().astype(np.float32)
            src = cpf._sources_on_grid(om, deriv_FR, dt, 0.0, None, None, 0.0)
            src = deriv_FR.dealias(src)
            leg1 = filt.from_spectral(src, output='spectral')
            qh_bar = to_spectral(torch.from_numpy(ob[t].astype(np.float64)))[None]
            leg2 = j32(qh_bar)
            pis = leg1 - leg2
            p = to_physical(pis)[0].numpy()
            if not (np.isfinite(p).all() and np.isfinite(ob[t]).all()):
                raise RuntimeError(f"{member} frame {t} (t={times[t]:.3f}): "
                                   f"non-finite inside the kept window (L018)")
            pi[t] = p
            a = pis[0].numpy()
            pw = (np.abs(a) ** 2) * w2
            frac[t] = float(pw[above].sum()) / max(float(pw.sum()), 1e-300)
            ph = np.fft.rfft2(p.astype(np.float64) * validf, norm='forward')
            sh += np.bincount(rings.ravel(),
                              weights=((np.abs(ph) ** 2) * w2).ravel(),
                              minlength=nring)
            wh = np.fft.rfft2(ob[t].astype(np.float64) * validf, norm='forward')
            tz += np.bincount(rings.ravel(),
                              weights=(np.real(np.conj(wh) * ph) * w2).ravel(),
                              minlength=nring)
            if t % 100 == 0:
                print(f"[fleet] {member} frame {t}/{T} ({time.time()-tl:.0f}s)")
    sh /= T; tz /= T

    # amendment keys: velocities via the VERBATIM legacy code path (L004)
    ubar, vbar = compute_uv_from_omega(ob, L, L, U_snap)

    for nm, arr in (('omega_bar', ob), ('pi_ff', pi), ('times', times),
                    ('chi_obs_bar', chi_obs_bar),
                    ('chi_sponge_bar', chi_sponge_bar),
                    ('U_snap', U_snap), ('Re_snap', Re_snap),
                    ('ubar', ubar), ('vbar', vbar)):
        assert np.isfinite(arr).all(), f"V4 {member}: {nm} non-finite"

    meta = {
        'filter_convention': 'allgauss_dl1p5_spectral',
        'pi_convention': 'jac32_full', 'jacobian_dealias': 'none_jac32',
        'delta_les': DL, 'alpha': 1.5,
        'ruling': 'Sanaa 2026-08-05: Variant-A at delta_les=1.5 (width sweep '
                  'FPC-const dl_sweep_specg)',
        'jac32_gates': 'synthetic a-d certified at 256^2 (job 1840643); '
                       'dl=1.5 REAL-STATE gates a-d certified in the '
                       'pre-fleet certify job (see fleet report) — filter-'
                       'state-consistent per L011; not rerun per member',
        'V1_transfer': v1,
        'fine_leg': 'production J, fine-solver radial dealias (inert, '
                    'certified), G_1.5 + square spectral truncation '
                    '(Nyquist zeroed)',
        'coarse_leg': 'jac32 divergence-form 3/2-padded, consumes the '
                      'f32-cast omega_bar (product convention)',
        'added_keys': 'U_snap/Re_snap (inlet-table per-save-step lookup, '
                      'legacy make_dataset_manifest convention) and '
                      'ubar/vbar (VERBATIM compute_uv_from_omega: '
                      'rotational puv + U(t) in the u k0-mode — the legacy '
                      'convention, which INCLUDES the free stream in ubar) '
                      '— pre-fleet amendment 2026-08-05',
        'above_solver_cut_fraction': {'mean': float(frac.mean()),
                                      'min': float(frac.min()),
                                      'max': float(frac.max()),
                                      'cut': k_rad_cut},
        't_cut': t_cut, 'frames': int(T),
        'window': [float(times[0]), float(times[-1])],
        'frame_align': 'trailing final-state frame dropped (writer-verified)',
        'inlet_table': str(tab_path),
        'source': f'{args.name}_FR.npz',
        'job_id': os.environ.get('JOB_ID', 'local'),
        'date': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    out = mdir / OUT_NAME
    np.savez_compressed(
        out,
        omega_bar=ob[None], pi_ff=pi[None], times=times,
        ubar=ubar[None], vbar=vbar[None],
        U_snap=U_snap, Re_snap=Re_snap,
        chi_obs_bar=chi_obs_bar, chi_sponge_bar=chi_sponge_bar,
        _scale=np.array([8], dtype=np.int32),
        _alpha=np.array([1.5]), _delta_les=np.array([DL]),
        _restriction=np.array('spectral'), _cutoff=np.array('none'),
        _pi_convention=np.array('jac32_full'),
        _jacobian_dealias=np.array('none_jac32'),
        _script_sha256=np.array(script_sha), _commit=np.array(args.commit),
        meta=json.dumps(meta, default=float))
    print(f"[fleet] {member}: wrote {out} "
          f"(frames {T}, window [{times[0]:.2f},{times[-1]:.2f}], "
          f"pi range [{pi.min():.3e},{pi.max():.3e}], rms "
          f"{float(np.sqrt((pi.astype(np.float64)**2).mean())):.4f}, "
          f"above-cut {frac.mean():.4f}) in {time.time()-tl:.0f}s")

    if not args.no_plots:
        make_plots(mdir, member, out, times, validf, rings, w2, nring, sh, tz,
                   k_rad_cut)
    print(f"[fleet] {member} DONE in {(time.time()-t0)/60:.1f} min")


def make_plots(mdir, member, npz_path, times, validf, rings, w2, nring,
               sh, tz, k_rad_cut):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    zz = np.load(npz_path)
    ob = zz['omega_bar'][0]; pi = zz['pi_ff'][0]
    T = ob.shape[0]
    # pilot review layout (Sanaa addendum): <member>/plots_specg/, same file
    # names as the FPC-const pilot folder (for FPC-const the superseded
    # radial-pilot folder is preserved as plots_specg_radial_pilot/ by the
    # fleet launcher before this runs)
    pdir = mdir / 'plots_specg'
    pdir.mkdir(exist_ok=True)
    valid = validf > 0.5
    pop_note = ('population: valid mask (chi_obs_bar<=0.5 & chi_sponge<=1e-2), '
                'valid-zeroed windowing (L001/L013)')
    win = f"window [{times[0]:.2f}, {times[-1]:.2f}], mean over {T} frames"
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
    # omega_bar shell spectrum (addendum) — from the STORED product
    sh_om = np.zeros(nring)
    for t in range(T):
        oh = np.fft.rfft2(ob[t].astype(np.float64) * validf, norm='forward')
        sh_om += np.bincount(rings.ravel(),
                             weights=((np.abs(oh) ** 2) * w2).ravel(),
                             minlength=nring)
    sh_om /= T
    kidx = np.arange(nring)
    for arr, nm in ((sh_om, 'omega_bar'), (sh, 'pi_ff')):
        fig, ax = plt.subplots(figsize=(7, 4.6))
        ax.plot(kidx[:129], arr[:129], 'k-', lw=1.2,
                label=f'{nm} (jac32_full dl=1.5)')
        ax.axvline(k_rad_cut, color='0.4', lw=0.7, ls=':')
        ax.set_yscale('log'); ax.set_xlim(0, 128)
        ax.set_xlabel('ring index k_idx (physical k = k_idx/4 at L=8*pi)')
        ax.set_ylabel(f'shell |{nm}_hat|^2 (ring-summed, forward norm)')
        ax.set_title(f"{member}  {nm} shell spectrum -- s8_specg jac32 dl=1.5"
                     f"\n{win}; {pop_note}", fontsize=8.5)
        ax.legend(fontsize=8); ax.grid(alpha=0.25, lw=0.5)
        fig.tight_layout()
        fig.savefig(pdir / f"spectrum_{nm}_specg.png", dpi=130)
        plt.close(fig)
    te = np.concatenate(([0.0], tz[1:] / ((kidx[1:] * 0.25) ** 2)))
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
    np.savez(pdir / 'spectra_specg.npz', k_idx=kidx, k_phys=kidx * 0.25,
             shell_omega_bar=sh_om, shell_pi=sh, T_Z=tz, T_E=te,
             window=np.array([times[0], times[-1]]),
             population=np.array(pop_note))
    print(f"[fleet] {member}: plots -> {pdir}")


if __name__ == '__main__':
    main()
