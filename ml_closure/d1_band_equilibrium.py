"""d1_band_equilibrium.py -- D1 injection-damping audit (2026-08-04).

Scheme facts, read from the live-verified integrator (imex.py CN2 + AB2;
solver_patches == installed, 2026-08-04 cluster audit):
  per-step linear multiplier on a band mode (nu k^2 damping, CN2):
      g(k) = (1 - dt*nu*k^2/2) / (1 + dt*nu*k^2/2)
  AB2 weights the SOURCE only (3/2, -1/2; sums to 1 in steady state).
  Discrete driven equilibrium: a(1-g) = dt*P/(1+dt*nu*k^2/2)
      => a_eq = P(k)/(nu*k^2) EXACTLY (the CN factors cancel; the scheme
      equilibrium equals the continuum forced-damped balance).

Prediction: with the band (radial k > k_dealias) fed ONLY by the injected
Pi (nonlinear/penalty/sponge contributions are dealiased away there) and
damped by nu k^2,
  zb_pred = sum_band |P_hat(k)|^2/(nu k^2)^2 / sum_band |omega_bar_hat|^2
should match the measured raw-arm zb_ratio plateau (~1.6-2.3e4) if the
band level is the correct response of the discrete system to legitimate
forcing -- Sanaa D1: one calculation half-answers item (b).

Quasi-static validity: damping e-folds in ~0.3-0.5 t.u. << T_shed ~ 3, so
P is effectively constant over the memory of the band. (Corrected
2026-08-07: this said 0.02-0.03 t.u., which came from nu*k_index^2. The
conclusion "<< T_shed" survives; the number was 16x too fast.)

*** VOID-RESULT NOTICE (convention sweep, 2026-08-07). Every number this
script produced before 2026-08-07 is wrong: nu (physical) was multiplied
by the squared MODE INDEX, so nu*k^2 was 16x too large and zb_pred, which
divides by it squared, was 256x too small. That biases the verdict below
toward MISMATCH, and d4_band_ode.py carries the identical defect biased
toward BUG. The 2026-08-04 "band damped and legitimate" conclusion must
not be cited on the strength of D1/D4 until both are re-run. ***

Population: obstacle exterior (SDF >= 0), windowed per the L013 convention
(metrics.windowed_bandpass semantics: zero outside population, then FFT;
Parseval makes the spectral band sums below identical to the physical-space
zb metric on the same window). Caveat (stated): the stored pi_ff is the
build-variant target; the raw arm injects the untapered Jf_bar - J_c --
same band physics, small variant delta.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--member-dir', required=True)
    ap.add_argument('--scale', type=int, default=4)
    ap.add_argument('--t-min', type=float, default=45.0)
    ap.add_argument('--t-max', type=float, default=48.5)
    ap.add_argument('--max-frames', type=int, default=8)
    args = ap.parse_args()
    md = Path(args.member_dir)
    sc = args.scale

    import yaml
    cfg = yaml.safe_load(open(md / 'config.yaml'))
    nu = float(cfg['qg']['pde']['nu'])
    dt = float(cfg['qg']['time']['dt'])
    # L019 ENFORCEMENT CLAUSE: a script that computes a dissipation rate
    # reads L from the solver grid. nu is PHYSICAL, so the k it meets must
    # be physical too (see the k_phys block below).
    L_dom = float(cfg['qg']['grid']['Lx'])

    cands = sorted(md.glob(f'DNS_LES*s{sc}*gaussian*.npz'))
    assert cands, f'no gaussian coarse dataset in {md}'
    z = np.load(cands[0], allow_pickle=True)
    om = z['omega_bar']
    pi = z['pi_ff']
    if om.ndim == 4:
        om, pi = om[0], pi[0]
    tv = np.asarray(z['times']).reshape(-1) if 'times' in z.files else None
    n = om.shape[-1]

    sdfs = sorted(md.glob(f'SDF_s{sc}*.npy'))
    assert sdfs, f'no SDF_s{sc} in {md}'
    sdf = np.load(sdfs[-1]).squeeze()
    pop = (sdf >= 0).astype(np.float64)
    print(f'[D1] {cands[0].name}: {om.shape[0]} frames {n}^2, nu={nu} '
          f'dt={dt}; population SDF>=0 ({sdfs[-1].name}, '
          f'{int(pop.sum())}/{n*n} px)')

    # ------------------------------------------------------------------ #
    # L019 DEFECT FIXED 2026-08-07 (convention sweep). This block used to
    # be
    #     ky = np.fft.fftfreq(n) * n          <- INTEGER mode index
    #     ...
    #     nk2_band = nu * km[band] ** 2       <- physical nu, index k
    #
    # nu is physical and the solver's operator is L(k) = -nu|k_phys|^2, so
    # nu*k_index^2 is (L/2pi)^2 = 16x TOO LARGE at L = 8*pi -- and it
    # enters zb_pred SQUARED, so the predicted band equilibrium came out
    # 256x TOO SMALL. That biases the verdict below hard toward MISMATCH
    # (and d4_band_ode's toward BUG, by the same 256x in the same
    # direction). The printed e-fold was 16x too FAST for the same reason:
    # the docstring's "~0.02-0.03 t.u." is really ~0.3-0.5 t.u. -- still
    # << T_shed ~ 3, so the quasi-static argument survives, the number
    # does not.
    #
    # *** ANY D1/D4 NUMBER PRODUCED BEFORE THIS FIX IS VOID. ***
    #
    # BAND SELECTION stays in INDEX (the dealias mask is index-defined,
    # which section 1 explicitly permits); only the k that MEETS nu is
    # converted. The two are kept in separate variables so they cannot be
    # confused again.
    ky = np.fft.fftfreq(n) * n
    km_idx = np.sqrt(ky[:, None] ** 2 + ky[None, :] ** 2)
    km_phys = 2.0 * np.pi * km_idx / L_dom
    k_corner = n / 2 * np.sqrt(2.0)
    k_dealias = 2.0 / 3.0 * k_corner   # display; band selection below uses
    # the actual measured cut from the A/B convention record (240.416)
    k_cut = 240.41630560342617 if n == 512 else k_dealias
    band = km_idx > k_cut
    print(f'[D1] L = {L_dom:.6f}; band cut k_index > {k_cut:.2f} '
          f'(= k_phys > {2 * np.pi * k_cut / L_dom:.2f}); nu meets '
          f'k_phys, never the index (L019)')

    # scheme numbers for the report
    for kk in (241.0, 300.0, float(k_corner)):
        kp = 2.0 * np.pi * kk / L_dom
        nk2 = nu * kp ** 2
        g = (1 - dt * nk2 / 2) / (1 + dt * nk2 / 2)
        efold_steps = 1.0 / -np.log(g)
        print(f'[D1] k_index={kk:6.1f} (k_phys={kp:6.2f}): '
              f'nu*k_phys^2={nk2:7.2f}/t  g={g:.6f}  '
              f'e-fold {efold_steps:7.1f} steps = {efold_steps*dt:.4f} t.u.')

    if tv is not None:
        sel = np.flatnonzero((tv >= args.t_min) & (tv <= args.t_max))
    else:
        sel = np.arange(om.shape[0])
    if sel.size > args.max_frames:
        sel = sel[np.linspace(0, sel.size - 1,
                              args.max_frames).astype(int)]
    nk2_band = nu * km_phys[band] ** 2      # PHYSICAL k (L019)

    preds, meas_truth = [], []
    for fi in sel:
        Ph = np.fft.fft2(np.asarray(pi[fi], dtype=np.float64) * pop)
        Wh = np.fft.fft2(np.asarray(om[fi], dtype=np.float64) * pop)
        band_P2 = np.abs(Ph[band]) ** 2
        band_W2 = np.abs(Wh[band]) ** 2
        zb_pred = float((band_P2 / nk2_band ** 2).sum() / band_W2.sum())
        preds.append(zb_pred)
        meas_truth.append(float(band_W2.sum()))
        tstr = f't={tv[fi]:.2f}' if tv is not None else f'frame {fi}'
        print(f'[D1] {tstr}: zb_pred = |P/(nu k^2)|^2 / |omega_bar|^2 '
              f'(band k>{k_cut:.1f}) = {zb_pred:.3e}')

    preds = np.array(preds)
    print(f'[D1] PREDICTED band equilibrium zb: median {np.median(preds):.3e}'
          f'  range [{preds.min():.3e}, {preds.max():.3e}]')
    print('[D1] MEASURED raw-arm zb_ratio plateau (A/B + c1 runs): '
          '~1.6e4-2.3e4')
    r = np.median(preds) / 2.0e4
    verdict = ('MATCH: band level is the correct discrete driven-damped '
               'response to legitimate Pi forcing' if 0.2 < r < 5 else
               'MISMATCH: injection/stepping path needs the D2-D4 checks')
    print(f'[D1] ratio predicted/measured ~ {r:.2f} ({verdict})')
    out = dict(nu=nu, dt=dt, k_cut=k_cut,
               zb_pred_median=float(np.median(preds)),
               zb_pred_min=float(preds.min()),
               zb_pred_max=float(preds.max()),
               zb_measured_ref=[1.6e4, 2.3e4],
               population='SDF>=0, L013 windowing',
               frames=[int(i) for i in sel])
    (md / f'D1_band_equilibrium_s{sc}.json').write_text(
        json.dumps(out, indent=1))
    print(f'[D1] -> {md}/D1_band_equilibrium_s{sc}.json')


if __name__ == '__main__':
    main()
