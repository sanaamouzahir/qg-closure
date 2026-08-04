"""proto_sdf_masks.py -- Task A/B prototype on FPC (Sanaa 2026-08-03).

Task A construction, FPC (analytic SDF d = |x - c| - r):
  chi_fine   = current convention (sharp SDF raster + solve_mask 3x3 blur)
               -- UNCHANGED physics (Number 3 below verifies, not assumes)
  chi_coarse = G[chi_fine], byte-same production chain (Gaussian o Gaussian
               o avg-pool x4). No independent coarse rasterization, no
               spectral-cutoff smoothing anywhere.

Task B numbers:
  1. ||G[chi_fine] - chi_coarse|| / ||chi_coarse|| -- 0 by construction;
     asserted (guards the wiring).
  2. Ring commutator amplitude of the Brinkman part on ONE stored frame:
       P_mask = G[Br(chi_f, u_f)] - Br(chi_c, u_bar)
     under (a) chi_c = coarse solver's own raster+blur (CURRENT tandem
     behavior) vs (b) chi_c = G[chi_fine] (NEW convention). Report ring
     rms of both + reduction factor. The u-part remainder persists in (b).
  3. Effective geometry: chi_fine(new SDF form) vs stored chi_obs from the
     production run -- max/rms difference. ~0 => physics unchanged, no
     GPU pair needed; else flag for the short-run A/B.

Populations stated inline. CPU. One member arg (FPC-const default).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from compute_pi_ff_gaussian_rebuild import (load_cpf,
                                            make_all_gaussian_filter)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--member-dir', default='/gdata/projects/ml_scope/'
                    'Closure_modeling/QG-closure/qg-simple-package-stable/'
                    'src/qg/outputs/SGS_closure_ensemble/FPC-const')
    ap.add_argument('--scale', type=int, default=4)
    ap.add_argument('--frame', type=int, default=150)
    ap.add_argument('--r', type=float, default=0.628318530717959)
    args = ap.parse_args()

    cpf = load_cpf()
    from qg._output.filter import LESFilter
    from qg.solver.opt.basis import to_physical
    import yaml

    md = Path(args.member_dir)
    z = np.load(md / 'DNS_FR.npz')
    with open(md / 'DNS_FR_params.yaml') as f:
        params = yaml.safe_load(f)
    gp = params['grid']
    dt = float(params['time']['dt'])
    penalty = float(params['pde']['penalty'])
    Ny = Nx = int(gp['Nx'])
    Lx = float(gp['Lx'])
    sc = args.scale
    nc = Nx // sc

    chi_f_stored = np.asarray(z['chi_obs'], dtype=np.float64).squeeze()
    om_fr = z['omega_FR']
    om = np.asarray(om_fr[0, args.frame] if om_fr.ndim == 4
                    else om_fr[args.frame], dtype=np.float64)

    grid_FR, deriv_FR = cpf._build_grid_and_derivative(gp, device='cpu')
    cp = dict(gp); cp['Nx'] = nc; cp['Ny'] = nc
    grid_LES, deriv_LES = cpf._build_grid_and_derivative(cp, device='cpu')
    filt = make_all_gaussian_filter(LESFilter, grid_FR, deriv_FR, sc,
                                    1.5, 2.0)

    kern = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]],
                        dtype=torch.float64)[None, None] / 16

    def raster_blur(n):
        """current mask convention on an n^2 grid: sharp SDF raster
        (torch.linspace endpoints = solver convention) + 3x3 blur."""
        x = torch.linspace(0, Lx, n, dtype=torch.float64)
        d = torch.sqrt((x[None, :] - Lx / 2) ** 2
                       + (x[:, None] - Lx / 2) ** 2) - args.r
        m = torch.zeros(n, n, dtype=torch.float64)
        m[d < 0] = 1.0
        m[torch.abs(d) < 1e-3] = 0.5
        return torch.nn.functional.conv2d(m[None, None], kern,
                                          padding='same')[0, 0]

    # ---- Number 3: effective geometry (chi_fine re-derived vs stored) ----
    chi_f_new = raster_blur(Nx).numpy()
    d3 = np.abs(chi_f_new - chi_f_stored)
    print(f'[N3] chi_fine SDF-form vs stored: max|diff|={d3.max():.3e} '
          f'rms={np.sqrt((d3**2).mean()):.3e} '
          f'(population: full fine grid) '
          f'-> {"IDENTICAL convention, no GPU pair needed" if d3.max() < 1e-12 else "DIFFERS -- short-run A/B required"}')

    chi_f_t = torch.from_numpy(chi_f_stored)

    # ---- Task A: chi_coarse := G[chi_fine] -------------------------------
    chi_c_new = filt.from_physical(chi_f_t[None])[0]
    # ---- Number 1: wiring assert (0 by construction) ---------------------
    n1 = float((filt.from_physical(chi_f_t[None])[0] - chi_c_new).abs().max())
    assert n1 == 0.0, n1
    print(f'[N1] ||G[chi_f] - chi_coarse||/||chi_coarse|| = 0.0 exactly '
          f'(asserted; by construction)')

    # current coarse-solver behavior: independent raster+blur at nc^2
    chi_c_old = raster_blur(nc)

    print(f'[A] chi_coarse stats: new(G[chi_f]) sum={chi_c_new.sum():.4f} '
          f'max={chi_c_new.max():.4f}; old(raster@{nc}) '
          f'sum={chi_c_old.sum():.4f} max={chi_c_old.max():.4f}; '
          f'max|new-old|={float((chi_c_new - chi_c_old).abs().max()):.3e}')

    # ---- Number 2: Brinkman ring commutator, one stored frame ------------
    om_t = torch.tensor(om, dtype=grid_FR.ftype)

    def bodypart(omega_phys, deriv, chi, pen):
        """Brinkman-only source = full(sources, penalty) - jonly."""
        full = cpf._sources_on_grid(omega_phys, deriv, dt, pen,
                                    chi.to(grid_FR.ftype), None, 0.0)
        jo = cpf._sources_on_grid(omega_phys, deriv, dt, 0.0, None,
                                  None, 0.0)
        return full - jo

    br_f = bodypart(om_t, deriv_FR, chi_f_t, penalty)
    br_f_bar = filt.from_spectral(br_f, output='physical')[0].double()
    om_bar = filt.from_physical(om_t[None])[0]
    res = {}
    for tag, chi_c in (('old_raster', chi_c_old), ('new_filtered',
                                                   chi_c_new)):
        br_c = bodypart(om_bar.to(grid_FR.ftype), deriv_LES,
                        chi_c, penalty)
        # L007: coarse product dealiased with the coarse operator
        br_c = deriv_LES.dealias(br_c)
        p_mask = (br_f_bar - to_physical(br_c)[0].double()).numpy()
        # ring population: within 1 D of the boundary, from the SAME SDF
        xc = (np.arange(nc) + 0.5) * (Lx / nc)
        dcoarse = np.sqrt((xc[None, :] - Lx / 2) ** 2
                          + (xc[:, None] - Lx / 2) ** 2) - args.r
        ring = np.abs(dcoarse) <= 2 * args.r
        res[tag] = float(np.sqrt((p_mask[ring] ** 2).mean()))
        print(f'[N2] ring rms of Brinkman commutator ({tag}): '
              f'{res[tag]:.4e}  (population: |sdf|<=D ring, coarse grid)')
    print(f'[N2] reduction factor old->new = '
          f'{res["old_raster"] / max(res["new_filtered"], 1e-300):.2f}x')


if __name__ == '__main__':
    main()
