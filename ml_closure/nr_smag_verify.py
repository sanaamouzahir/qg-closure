"""nr_smag_verify.py -- verification of the 2D Smagorinsky arm BEFORE it
is trusted (coordinator order 2026-08-06). FPC-const only.

The four required checks, on STORED TRUTH FRAMES (never on a drifted
arm state -- an a-priori property of the model must be measured where the
model is defined):

  1. DISSIPATIVE IN THE MEAN.  <omega, Pi_smag> < 0 over the valid
     population, per frame and pooled. An eddy viscosity that backscatters
     in the mean is wrong. Local backscatter is reported separately as a
     pixel fraction -- it is allowed, the MEAN is what must be negative.
     (In the vorticity equation d/dt <omega^2/2> |_smag = <omega, Pi>, so
     this number IS the SGS enstrophy dissipation rate.)
  2. nu_t >= 0 POINTWISE (min over the frame, and over the valid mask).
  3. Pi -> 0 AS C_s -> 0, exactly: Pi(C_s=0) is bit-zero and Pi scales as
     C_s^2 to machine precision (smagorinsky.certify gates ii and iii).
  4. DIMENSIONS. nu_t = (C_s*Delta)^2 |S| must be [length^2/time]:
     Delta is reported in domain length units alongside dx_coarse, |S| in
     1/time, nu_t in length^2/time, and the ratio to the molecular nu the
     member's own config carries.

Gate (iv) of smagorinsky.certify (constant-nu_t => Pi == nu_t*lap(omega))
is also reported: it is the complete test that every derivative, sign and
factor of 2 in the operator is right.

Population (L001): the rig valid mask (chi_obs_bar <= 0.5 &
chi_sponge_bar <= 1e-2), identical to the reference runs.
Usage: nr_smag_verify.py --member <dir> --cs C1 [C2 ...] --out <name>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nr_common import CoarseRollout, sha256_file
from smagorinsky import Smagorinsky, certify as smag_certify


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--member', required=True)
    p.add_argument('--product', default='DNS_LES_s8_specg_jac32_dl15.npz')
    p.add_argument('--cs', type=float, nargs='+', required=True,
                   help='coefficients to verify. NO DEFAULT.')
    p.add_argument('--n-frames', type=int, default=24)
    p.add_argument('--t-floor', type=float, default=44.55)
    p.add_argument('--out', default='NR_smag_verify')
    return p.parse_args()


def main():
    args = parse_args()
    member = Path(args.member)
    out = member / args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_default_dtype(torch.float64)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    C = CoarseRollout(member, args.product, device=dev, with_U=True)
    solver, N = C.solver, C.N
    from qg.solver.opt.basis import to_physical, to_spectral
    from omegaconf import OmegaConf

    d_les = float(np.squeeze(C.z['_delta_les']))
    scale = float(np.squeeze(C.z['_scale']))
    L_dom = float(solver.grid.Lx)
    dx_c = L_dom / N
    nu_mol = OmegaConf.select(C.cfg, 'qg.pde.nu', default=None)
    nu_mol = None if nu_mol is None else float(nu_mol)

    times = C.times
    idx = np.flatnonzero(times >= args.t_floor)[:args.n_frames]
    assert len(idx) >= 2, 'not enough developed-flow frames'
    valid = C.valid_t
    print(f'[verify] member={member.name} N={N} dx_coarse={dx_c:.6f} '
          f'delta_les={d_les:g} scale={scale:g} nu_molecular={nu_mol} '
          f'frames {len(idx)} t=[{times[idx[0]]:.2f},{times[idx[-1]]:.2f}] '
          f'valid_px={int(C.valid.sum())}', flush=True)

    report = dict(member=member.name, N=N, L=L_dom, dx_coarse=dx_c,
                  delta_les=d_les, scale=scale, nu_molecular=nu_mol,
                  n_frames=len(idx),
                  t_range=[float(times[idx[0]]), float(times[idx[-1]])],
                  valid_px=int(C.valid.sum()),
                  population=('rig valid mask chi_obs_bar<=0.5 & '
                              'chi_sponge_bar<=1e-2'),
                  source='stored truth frames (omega_bar), a-priori',
                  arms={})

    for cs in args.cs:
        sm = Smagorinsky(N, dev, solver.grid.ftype,
                         solver.derivative.inv_laplacian, L_dom, L_dom,
                         dx_c, d_les, cs)
        per = []
        cert = None
        for j in idx:
            qh = to_spectral(torch.from_numpy(
                np.ascontiguousarray(np.asarray(C.om_bar[j], np.float64))
            )[None].to(dev))
            S11, S12, Smg = sm.strain(qh)
            nu = sm.cd2 * Smg
            pi = to_physical(sm.pi_from(S11, S12, nu))[0]
            om = to_physical(qh)[0]
            ov, pv = om[valid], pi[valid]
            prod = ov * pv
            per.append(dict(
                t=float(times[j]),
                omPi_mean=float(prod.mean()),
                omPi_cos=float((ov * pv).sum()
                               / torch.clamp(ov.norm() * pv.norm(),
                                             min=1e-300)),
                backscatter_pixfrac=float((prod > 0).double().mean()),
                nu_t_min_valid=float(nu[0][valid].min()),
                nu_t_min_full=float(nu.min()),
                nu_t_rms_valid=float(nu[0][valid].pow(2).mean().sqrt()),
                Smag_rms_valid=float(Smg[0][valid].pow(2).mean().sqrt()),
                pi_rms_valid=float(pv.pow(2).mean().sqrt()),
                om_rms_valid=float(ov.pow(2).mean().sqrt())))
            if cert is None:
                cert = smag_certify(sm, qh)
        a = {k: float(np.mean([p[k] for p in per]))
             for k in per[0] if k != 't'}
        a['omPi_mean_frames_negative'] = int(
            sum(1 for p in per if p['omPi_mean'] < 0))
        a['omPi_mean_worst'] = float(max(p['omPi_mean'] for p in per))
        a['nu_t_min_over_all_frames'] = float(
            min(p['nu_t_min_full'] for p in per))
        a['nu_t_over_nu_molecular'] = (
            None if not nu_mol else a['nu_t_rms_valid'] / nu_mol)
        a['Delta_length'] = sm.Delta
        a['Delta_in_coarse_cells'] = sm.Delta / dx_c
        a['cd2_length2'] = sm.cd2
        a['certify'] = cert
        a['per_frame'] = per
        report['arms'][f'{cs:g}'] = a
        print(f"[verify] C_s={cs:g} Delta={sm.Delta:.6f} "
              f"({sm.Delta/dx_c:.2f} coarse cells)  "
              f"<om,Pi>={a['omPi_mean']:.4e} (neg in "
              f"{a['omPi_mean_frames_negative']}/{len(per)} frames, worst "
              f"{a['omPi_mean_worst']:.3e})  cos={a['omPi_cos']:.4f}  "
              f"nu_t_min={a['nu_t_min_over_all_frames']:.3e}  "
              f"nu_t_rms={a['nu_t_rms_valid']:.4e}"
              f"{'' if not nu_mol else ' = %.1fx nu_mol' % a['nu_t_over_nu_molecular']}"
              f"  |S|_rms={a['Smag_rms_valid']:.4e} /t  "
              f"backscatter_pix={a['backscatter_pixfrac']:.3f}", flush=True)
        print(f"[verify]   certify: Pi(C_s=0)absmax="
              f"{cert['ii_pi_at_cs0_absmax']:.1e}  C_s^2 rel="
              f"{cert['iii_cs_quadratic_rel']:.2e}  const-nu identity rel="
              f"{cert['iv_const_nu_identity_rel']:.2e}", flush=True)

    report['hashes'] = {p: sha256_file(HERE / p) for p in
                        ('smagorinsky.py', 'nr_smag_verify.py',
                         'nr_common.py')}
    (out / 'smag_verify.json').write_text(json.dumps(report, indent=1))
    verdict = all(
        report['arms'][k]['omPi_mean'] < 0
        and report['arms'][k]['omPi_mean_worst'] < 0
        and report['arms'][k]['nu_t_min_over_all_frames'] >= 0
        for k in report['arms'])
    print(f'[verify] VERDICT {"PASS" if verdict else "FAIL"} -> {out}',
          flush=True)
    if not verdict:
        sys.exit(4)


if __name__ == '__main__':
    main()
