"""
refilter_specg_dlsweep.py — Variant-A filter-width sweep (Sanaa order
2026-08-05): delta_les in {1.3, 1.5} on the pilot member, dl=1.0 = the
certified DNS_LES_s8_specg_jac32.npz. Sanaa rules on ringing from the
three-way figure, then the fleet runs Variant-A at the chosen width.

Per delta_les (G changes => states REBUILT, never reused across dl):
  omega_bar = G_dl[omega_fine]   (f64 compute, f32 stored; the coarse leg
      consumes the f32-cast state — the same convention as the certified
      dl=1.0 product, whose coarse leg consumed the stored f32 omega_bar)
  chi_obs_bar / chi_sponge_bar = G_dl[chi]  (same filter)
  Pi_A = G_dl[ dealias_fine(J_fine) ] - J32( omega_bar_f32 )   [jonly]
  jac32 leg: certified at 256^2 (job 1840643 gates a-d, filter-independent
  — NOT rerun here, referenced in meta). Square restriction, fine-leg
  solver-radial dealias (inert — certified), exact-f64 wavenumbers.

V1 transfer is RERUN per dl: measured ring 64/128/181 Gaussian transfer ==
binned exact formula (1e-9) AND checked against Sanaa's quoted Nyquist
values 0.058 (dl=1.3) / 0.023 (dl=1.5) at abs tol 0.005.

Outputs: DNS_LES_s8_specg_jac32_dl13.npz / _dl15.npz (pilot key layout,
_delta_les disambiguates, L017 provenance); FPC-const/dl_sweep_specg/ with
THE three-way decision figure (frame 150: three Pi fields shared clim,
shell overlay, T_Z overlay; per-curve labels dl + measured Nyquist
transfer), numbers json, curves npz.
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
from refilter_specg import (SpecGaussFilter, f64_indices, ring_index,
                            rfft2_weights, SPONGE_THRESH, build_valid_mask)
from refilter_specg_dual import f64_override_derivative

DLS = [1.3, 1.5]
SANAA_NYQ = {1.3: 0.058, 1.5: 0.023}


def transfer_check(filt, grid, dl):
    """V1 per dl: broadband measurement == binned formula; Nyquist value vs
    Sanaa's quoted number."""
    Ny, Nx = grid.Ny, grid.Nx
    rng = np.random.default_rng(12345)
    q = rng.standard_normal((1, Ny, Nx))
    qh = filt._to_spectral(torch.from_numpy(q))
    qh_g = filt._gaussian * qh
    ring_f = ring_index(Ny, Nx)
    a_f = qh.abs().numpy()[0]
    a_g = qh_g.abs().numpy()[0]
    iy, ix = f64_indices(Ny, Nx)
    r = np.sqrt(iy[:, None] ** 2 + ix[None, :] ** 2)
    dk = 2.0 * np.pi / float(grid.Lx)
    s12 = filt.sigma1 ** 2 + filt.sigma2 ** 2
    rows = {}
    for n in (64, 128, 181):
        sel = ring_f == n
        H_meas = float(a_g[sel].mean() / a_f[sel].mean())
        kk = r[sel] * dk
        H_bin = float(np.mean(np.exp(-(kk ** 2) * s12 / 6.0) * a_f[sel])
                      / a_f[sel].mean())
        H_scalar = float(np.exp(-((n * dk) ** 2) * s12 / 6.0))
        assert abs(H_meas - H_bin) < 1e-9, \
            f"V1 dl={dl} ring {n}: measured {H_meas} != binned {H_bin}"
        rows[n] = dict(H_meas=H_meas, H_scalar=H_scalar)
    nyq = rows[128]['H_scalar']
    assert abs(nyq - SANAA_NYQ[dl]) <= 0.005, \
        f"V1 dl={dl}: Nyquist transfer {nyq:.4f} vs Sanaa expected {SANAA_NYQ[dl]}"
    print(f"[V1 dl={dl}] ring64 {rows[64]['H_meas']:.4f}  ring128 "
          f"{rows[128]['H_meas']:.4f} (Sanaa {SANAA_NYQ[dl]})  ring181 "
          f"{rows[181]['H_meas']:.6f}  PASS")
    return rows


def main():
    ap = argparse.ArgumentParser(description="Variant-A delta_les sweep (one member)")
    ap.add_argument('member_dir')
    ap.add_argument('--commit', required=True)
    ap.add_argument('--name', default='DNS')
    args = ap.parse_args()

    t0 = time.time()
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(f"[dlsweep] script sha256 {script_sha}  commit {args.commit}  "
          f"job {os.environ.get('JOB_ID', 'local')}")

    cpf = load_cpf()
    from qg._output.filter import LESFilter
    from qg.solver.opt.basis import to_physical, to_spectral
    from qg._input.sources.bc import _per_side_sponge_mask

    mdir = Path(args.member_dir)
    member = mdir.name

    # dl=1.0 certified reference (times/frame count + figure data)
    z10 = np.load(mdir / 'DNS_LES_s8_specg_jac32.npz')
    times = np.asarray(z10['times'], dtype=np.float64)
    T = z10['pi_ff'].shape[1]

    zf = np.load(mdir / f'{args.name}_FR.npz')
    with open(mdir / f'{args.name}_FR_params.yaml') as f:
        params = yaml.safe_load(f)
    om_all = zf['omega_FR']
    if om_all.shape[1] == T + 1:
        om_all = om_all[:, :T]
    assert om_all.shape[1] == T
    chi_obs_np = np.asarray(zf['chi_obs'])
    dt = float(params['time']['dt'])
    gp = params['grid']
    Ny, Nx = om_all.shape[2], om_all.shape[3]
    L = float(gp['Lx'])
    Nyc, Nxc = Ny // 8, Nx // 8

    grid_FR, deriv_FR = cpf._build_grid_and_derivative(gp, device='cpu')
    cp = dict(gp); cp['Nx'] = Nxc; cp['Ny'] = Nyc
    grid_LES, deriv_LES = cpf._build_grid_and_derivative(cp, device='cpu')
    deriv_FR = f64_override_derivative(deriv_FR, Ny, Nx, L)
    deriv_LES = f64_override_derivative(deriv_LES, Nyc, Nxc, L)
    j32 = Jacobian32(Nyc, 'cpu', torch.float64, deriv_LES.inv_laplacian, L, L)
    assert abs(float(j32.ikx[0, 1].imag) - 2 * np.pi / L) < 1e-13

    # solver radial cut for the reported above-cut fraction (same for all dl)
    onesc = torch.ones((1, Nyc, Nxc // 2 + 1), dtype=torch.complex128)
    kept_c = deriv_LES.dealias(onesc)[0].abs() > 0.5
    above = ~kept_c.numpy()
    iyc, ixc = f64_indices(Nyc, Nxc)
    k_rad_cut = float(np.sqrt(iyc[:, None] ** 2 + ixc[None, :] ** 2)[kept_c.numpy()].max())

    sponge_FR = _per_side_sponge_mask(
        grid_FR,
        x_left=float(params['bc'].get('x_left', 0.05)),
        x_right=1.0 - float(params['bc'].get('width', 0.025)),
        seam_width=float(params['bc'].get('seam_width', 0.025)))

    rings = ring_index(Nyc, Nxc)
    w2 = np.asarray(rfft2_weights(Nyc, Nxc))
    nring = int(rings.max()) + 1

    def shellp(qh_np):
        return np.bincount(rings.ravel(),
                           weights=((np.abs(qh_np) ** 2) * w2).ravel(),
                           minlength=nring)

    results = {}
    chi_t = torch.tensor(np.ascontiguousarray(chi_obs_np), dtype=torch.float64)
    for dl in DLS:
        td = time.time()
        filt = SpecGaussFilter(LESFilter, grid_FR, deriv_FR, 8, 1.5, dl,
                               to_physical, to_spectral)
        v1 = transfer_check(filt, grid_FR, dl)
        chi_obs_bar = np.asarray(filt.from_physical(chi_t).numpy(),
                                 dtype=np.float32).squeeze()[None]
        chi_sponge_bar = np.asarray(
            filt.from_physical(sponge_FR.to(torch.float64)).numpy(),
            dtype=np.float32).squeeze()[None]
        valid = build_valid_mask(chi_obs_bar[0].astype(np.float64),
                                 chi_sponge_bar[0].astype(np.float64))
        validf = valid.astype(np.float64)

        ob = np.zeros((T, Nyc, Nxc), dtype=np.float32)
        pi = np.zeros_like(ob)
        frac = np.zeros(T)
        sh = np.zeros(nring); tz = np.zeros(nring)
        with torch.no_grad():
            for t in range(T):
                om = torch.tensor(np.ascontiguousarray(om_all[0, t]),
                                  dtype=torch.float64)
                ob_t = filt.from_physical(om)              # (1,256,256) f64
                ob[t] = ob_t.numpy().astype(np.float32)    # stored f32
                src = cpf._sources_on_grid(om, deriv_FR, dt, 0.0, None, None, 0.0)
                src = deriv_FR.dealias(src)
                leg1 = filt.from_spectral(src, output='spectral')
                # coarse leg from the f32-CAST state (dl=1.0 product convention)
                qh_bar = to_spectral(torch.from_numpy(
                    ob[t].astype(np.float64)))[None]
                leg2 = j32(qh_bar)
                pis = leg1 - leg2
                p = to_physical(pis)[0].numpy()
                if not np.isfinite(p).all():
                    raise RuntimeError(f"dl={dl} frame {t}: non-finite Pi (L018)")
                pi[t] = p
                a = pis[0].numpy()
                pw = (np.abs(a) ** 2) * w2
                frac[t] = float(pw[above].sum()) / max(float(pw.sum()), 1e-300)
                ph = np.fft.rfft2(p.astype(np.float64) * validf, norm='forward')
                sh += shellp(ph)
                wh = np.fft.rfft2(ob[t].astype(np.float64) * validf,
                                  norm='forward')
                tz += np.bincount(rings.ravel(),
                                  weights=(np.real(np.conj(wh) * ph) * w2).ravel(),
                                  minlength=nring)
                if t % 100 == 0:
                    print(f"[dlsweep dl={dl}] frame {t}/{T} ({time.time()-td:.0f}s)")
        sh /= T; tz /= T
        for nm, arr in (('omega_bar', ob), ('pi_ff', pi),
                        ('chi_obs_bar', chi_obs_bar),
                        ('chi_sponge_bar', chi_sponge_bar)):
            assert np.isfinite(arr).all(), f"V4 dl={dl}: {nm} non-finite"

        meta = {
            'filter_convention': 'allgauss_dl%s_spectral' % str(dl).replace('.', 'p'),
            'pi_convention': 'jac32_full', 'jacobian_dealias': 'none_jac32',
            'delta_les': dl, 'alpha': 1.5,
            'states': 'omega_bar/chi REBUILT with G_dl (dl-specific; the '
                      'dl=1.0 certified states are NOT reused); coarse leg '
                      'consumes the f32-cast omega_bar (dl=1.0 product '
                      'convention)',
            'jac32_gates': 'certified at 256^2, job 1840643 (filter-'
                           'independent; not rerun)',
            'V1_transfer': v1,
            'fine_leg': 'solver-radial fine dealias (inert, certified), '
                        'then G_dl + square spectral truncation (Nyquist '
                        'zeroed)',
            'above_solver_cut_fraction': {'mean': float(frac.mean()),
                                          'min': float(frac.min()),
                                          'max': float(frac.max()),
                                          'cut': k_rad_cut},
            'source': f'{args.name}_FR.npz',
            'frames': int(T), 'window': [float(times[0]), float(times[-1])],
            'job_id': os.environ.get('JOB_ID', 'local'),
            'date': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        }
        fname = f"DNS_LES_s8_specg_jac32_dl{str(dl).replace('.', '')}.npz"
        np.savez_compressed(
            mdir / fname,
            omega_bar=ob[None], pi_ff=pi[None], times=times,
            chi_obs_bar=chi_obs_bar, chi_sponge_bar=chi_sponge_bar,
            _scale=np.array([8], dtype=np.int32),
            _alpha=np.array([1.5]), _delta_les=np.array([dl]),
            _restriction=np.array('spectral'), _cutoff=np.array('none'),
            _pi_convention=np.array('jac32_full'),
            _jacobian_dealias=np.array('none_jac32'),
            _script_sha256=np.array(script_sha), _commit=np.array(args.commit),
            meta=json.dumps(meta, default=float))
        print(f"[dlsweep] wrote {mdir / fname} in {time.time()-td:.0f}s "
              f"(pi range [{pi.min():.3e}, {pi.max():.3e}], rms "
              f"{float(np.sqrt((pi.astype(np.float64)**2).mean())):.4f}, "
              f"above-cut frac mean {frac.mean():.4f})")
        results[dl] = dict(pi150=pi[min(150, T - 1)].copy(), sh=sh, tz=tz,
                           frac=frac, valid=validf, v1=v1,
                           rng=[float(pi.min()), float(pi.max())],
                           rms=float(np.sqrt((pi.astype(np.float64) ** 2).mean())))

    # ---- dl=1.0 reference curves/field ------------------------------------ #
    pi10 = z10['pi_ff'][0]
    v10 = build_valid_mask(z10['chi_obs_bar'][0].astype(np.float64),
                           z10['chi_sponge_bar'][0].astype(np.float64)
                           ).astype(np.float64)
    dc = np.load(mdir / 'dual_pilot_specg' / 'dual_curves.npz')
    m10 = json.loads(str(z10['meta']))
    results[1.0] = dict(
        pi150=pi10[min(150, T - 1)].astype(np.float64), sh=dc['shell_piA'],
        tz=dc['T_Z_A'], frac=None, valid=v10,
        v1={128: dict(H_scalar=0.182)},
        rng=[float(pi10.min()), float(pi10.max())],
        rms=float(np.sqrt((pi10.astype(np.float64) ** 2).mean())))
    frac10 = m10['annulus_fraction_above_solver_cut']

    # ---- THE three-way figure --------------------------------------------- #
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    odir = mdir / 'dl_sweep_specg'
    odir.mkdir(exist_ok=True)
    fr = min(150, T - 1)
    kidx = np.arange(nring)
    cols = {1.0: '#2ca02c', 1.3: '#1f77b4', 1.5: '#ff7f0e'}
    nyq_lab = {1.0: 0.182, 1.3: results[1.3]['v1'][128]['H_meas'],
               1.5: results[1.5]['v1'][128]['H_meas']}

    fig = plt.figure(figsize=(16.5, 10.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1])
    vmax = float(max(np.percentile(np.abs(results[d]['pi150']
                                          [results[d]['valid'] > 0.5]), 99.5)
                     for d in (1.0, 1.3, 1.5)))
    for i, d in enumerate((1.0, 1.3, 1.5)):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(results[d]['pi150'], cmap='seismic', vmin=-vmax, vmax=vmax,
                  interpolation='gaussian', origin='lower', aspect='equal')
        ax.contour(results[d]['valid'], levels=[0.5], colors='k',
                   linewidths=0.7)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"delta_les = {d}   (Nyquist transfer "
                     f"{nyq_lab[d]:.3f})\nPi_A frame {fr}, t={times[fr]:.2f}, "
                     f"SHARED clim ±{vmax:.3g}", fontsize=10)
    ax = fig.add_subplot(gs[1, 0:2])
    for d in (1.0, 1.3, 1.5):
        ax.plot(kidx[:129], results[d]['sh'][:129], '-', color=cols[d],
                lw=1.4, label=f"dl={d} (Nyq transfer {nyq_lab[d]:.3f})")
    ax.axvline(k_rad_cut, color='0.4', lw=0.7, ls=':')
    ax.set_yscale('log'); ax.set_xlim(0, 128)
    ax.set_xlabel('ring index k_idx (physical k = k_idx/4 at L=8*pi)')
    ax.set_ylabel('shell |Pi_hat|^2 (forward norm)')
    ax.set_title(f"Pi_A shell spectra — window [{times[0]:.2f}, "
                 f"{times[-1]:.2f}], valid-zeroed windowing, population = "
                 f"each dl's own valid mask (L001/L013)", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, lw=0.5)
    ax = fig.add_subplot(gs[1, 2])
    lint = 1e-3 * float(max(np.abs(results[d]['tz'][:129]).max()
                            for d in (1.0, 1.3, 1.5)))
    for d in (1.0, 1.3, 1.5):
        ax.plot(kidx[:129], results[d]['tz'][:129], '-', color=cols[d],
                lw=1.3, label=f"dl={d}")
    ax.axhline(0, color='0.6', lw=0.6)
    ax.axvline(k_rad_cut, color='0.4', lw=0.7, ls=':')
    ax.set_yscale('symlog', linthresh=lint)
    ax.set_xlim(0, 128)
    ax.set_xlabel('ring index k_idx')
    ax.set_ylabel('T_Z(k) ring-summed')
    ax.set_title(f"Transfer spectra (each dl's own omega_bar)\n"
                 f"linthresh={lint:.2e}", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, lw=0.5)
    fig.suptitle(f"{member} — Variant-A delta_les sweep (jac32_full; "
                 f"alpha=1.5; square restriction; jonly)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(odir / 'dl_sweep_decision_figure.png', dpi=140)
    plt.close(fig)

    numbers = {
        str(d): dict(
            nyquist_transfer=nyq_lab[d],
            pi_rms=results[d]['rms'], pi_range=results[d]['rng'],
            above_cut_fraction=(frac10 if d == 1.0 else
                                dict(mean=float(results[d]['frac'].mean()),
                                     min=float(results[d]['frac'].min()),
                                     max=float(results[d]['frac'].max()))))
        for d in (1.0, 1.3, 1.5)}
    with open(odir / 'dl_sweep_numbers.json', 'w') as f:
        json.dump(numbers, f, indent=2, default=float)
    np.savez(odir / 'dl_sweep_curves.npz', k_idx=kidx,
             **{f"shell_dl{str(d).replace('.', '')}": results[d]['sh']
                for d in (1.0, 1.3, 1.5)},
             **{f"tz_dl{str(d).replace('.', '')}": results[d]['tz']
                for d in (1.0, 1.3, 1.5)})
    print("[dlsweep] numbers:")
    print(json.dumps(numbers, indent=2, default=float))
    print(f"[dlsweep] figure -> {odir / 'dl_sweep_decision_figure.png'}")
    print(f"[dlsweep] {member} done in {(time.time()-t0)/60:.1f} min")


if __name__ == '__main__':
    main()
