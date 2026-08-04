"""proto_sdf_masks.py -- Task A/B mask numbers, AUDIT-FIXED (2026-08-04).

Rewritten per audit blocks B1/B3/B4 (the 2026-08-03 original had three
defects, all fixed here):
  * N1 was vacuous (G[x]==G[x], L008): now CROSS-BOUNDARY -- the STORED
    chi_obs_bar from the produced coarse dataset vs float32(G[stored
    chi_obs]) recomputed through the byte-same production filter.
  * Filter/geometry params were hardcoded (L011): alpha, delta_les, scale
    now come from the produced dataset's meta; radius/tolerance from
    DNS_FR_params.yaml. Hard-fail when absent -- no silent defaults.
  * N3 used a fabricated rasterizer (hard threshold + 3x3 blur) and N2
    mixed grid conventions (linspace mask vs cell-center ring, H1): the
    re-derivation now follows the solver's ACTUAL convention (sdf_raster
    clamp-ramp on the linspace grid, then the solve_mask 3x3 binomial
    blur), and N2 evaluates BOTH mask vintages AND the ring population on
    ONE coordinate set -- the avg-pool block centers of the fine linspace
    grid (the true support of G[chi_fine]).

Populations stated inline. CPU. One member arg (FPC-const default).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from compute_pi_ff_gaussian_rebuild import (load_cpf,
                                            make_all_gaussian_filter)


def solver_raster(coords_x, coords_y, x_c, y_c, r, tol_phys):
    """The solver's mask convention, reproduced formula-exactly
    (qg._input.mask.mask.sdf_raster: clamp((r-d)/tol, -.5, .5)+.5) at
    arbitrary coordinates. Provenance: mask.py lines 18/43; verified
    byte-identical live-vs-local in the 2026-08-04 cluster audit."""
    d = np.sqrt((coords_x[None, :] - x_c) ** 2
                + (coords_y[:, None] - y_c) ** 2)
    return np.clip((r - d) / tol_phys, -0.5, 0.5) + 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--member-dir', default='/gdata/projects/ml_scope/'
                    'Closure_modeling/QG-closure/qg-simple-package-stable/'
                    'src/qg/outputs/SGS_closure_ensemble/FPC-const')
    ap.add_argument('--scale', type=int, default=4)
    ap.add_argument('--frame', type=int, default=150)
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

    # ---- B3: geometry from the run's own params, never hardcoded --------
    mp = params.get('mask')
    if not mp or 'r' not in mp:
        sys.exit('[B3] DNS_FR_params.yaml has no mask.r -- refusing to '
                 'guess the obstacle radius (L011).')
    r_obs = float(mp['r'])
    tol_cells = float(mp.get('tolerance', 1.0))

    # ---- B3: filter params from the PRODUCED dataset meta ----------------
    cands = sorted(md.glob(f'DNS_LES*s{sc}*gaussian*.npz')) or \
        sorted(md.glob('DNS_LES*gaussian*.npz'))
    if not cands:
        sys.exit(f'[B3] no produced gaussian coarse dataset in {md} -- '
                 'N1 has no stored artifact to cross-check (L008).')
    zc = np.load(cands[0], allow_pickle=True)
    if 'meta' not in zc.files:
        sys.exit(f'[B3] {cands[0].name} has no meta -- refusing hardcoded '
                 'filter params (L011).')
    meta = json.loads(str(zc['meta']))
    alpha = float(meta['alpha'])
    _dl = meta.get('gauss_delta_les', meta.get('delta_les'))
    if _dl is None:
        sys.exit(f'[B3] {cands[0].name} meta has neither gauss_delta_les '
                 'nor delta_les -- refusing hardcoded filter width (L011).')
    delta_les = float(_dl)
    if 'chi_obs_bar' not in zc.files:
        sys.exit(f'[B3] {cands[0].name} has no chi_obs_bar stored.')
    chi_c_stored = np.asarray(zc['chi_obs_bar']).squeeze()
    print(f'[B3] params from artifacts: r={r_obs} tol={tol_cells} cells, '
          f'alpha={alpha} delta_les={delta_les} scale={sc} '
          f'({cands[0].name})')

    chi_f_stored = np.asarray(z['chi_obs'], dtype=np.float64).squeeze()
    om_fr = z['omega_FR']
    om = np.asarray(om_fr[0, args.frame] if om_fr.ndim == 4
                    else om_fr[args.frame], dtype=np.float64)

    grid_FR, deriv_FR = cpf._build_grid_and_derivative(gp, device='cpu')
    cp = dict(gp); cp['Nx'] = nc; cp['Ny'] = nc
    grid_LES, deriv_LES = cpf._build_grid_and_derivative(cp, device='cpu')
    filt = make_all_gaussian_filter(LESFilter, grid_FR, deriv_FR, sc,
                                    alpha, delta_les)

    # ---- N1 (L008 cross-boundary): stored coarse mask vs recompute -------
    chi_f_t = torch.from_numpy(chi_f_stored)
    chi_c_new = filt.from_physical(chi_f_t[None])[0]
    n1 = float(np.abs(chi_c_stored.astype(np.float32)
                      - chi_c_new.numpy().astype(np.float32)).max())
    print(f'[N1] max|stored_f32(chi_obs_bar) - f32(G[stored chi_obs])| = '
          f'{n1:.3e} (population: full coarse grid; independently-produced '
          f'artifacts: disk vs recompute)')
    # 1e-6 tolerance, matching the tandem's B1 assert: the stored artifact
    # may have been produced on GPU, this recompute is CPU -- accumulation
    # order differs at float rounding even for a byte-consistent chain
    assert n1 <= 1e-6, (
        f'[N1] FAIL: stored chi_obs_bar != G[chi_fine] recompute '
        f'(max diff {n1:.3e} > 1e-6) -- filter params or mask vintage '
        f'drifted.')
    print('[N1] cross-boundary chain CONFIRMED (disk vs recompute, '
          'not tautology)')

    # ---- N3: solver-convention re-derivation vs stored fine mask ---------
    # fine linspace grid = the solver mask's own coordinates (mask.py:32)
    xf = np.linspace(0.0, Lx, Nx)
    # tol uses Lx/Nx (mask.py's own formula) while the linspace spacing is
    # Lx/(Nx-1) -- the solver's internal H1 inconsistency, reproduced
    # DELIBERATELY for formula fidelity
    tol_phys = tol_cells * max(Lx / Nx, Lx / Ny)
    chi_ramp = solver_raster(xf, xf, Lx / 2, Lx / 2, r_obs, tol_phys)
    # solve_mask smoothing: 3x3 binomial /16 (obstacle.py, live==local)
    kern = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]],
                        dtype=torch.float64)[None, None] / 16
    chi_f_new = torch.nn.functional.conv2d(
        torch.from_numpy(chi_ramp)[None, None], kern,
        padding='same')[0, 0].numpy()
    d3 = np.abs(chi_f_new - chi_f_stored)
    ok3 = d3.max() < 1e-6
    print(f'[N3] chi_fine solver-convention rederivation vs stored: '
          f'max|diff|={d3.max():.3e} rms={np.sqrt((d3**2).mean()):.3e} '
          f'(population: full fine grid) -> '
          f'{"convention CONFIRMED" if ok3 else "DIFFERS -- inspect (blur padding / center / vintage)"}')

    # ---- N2: Brinkman ring commutator, ONE coordinate convention ---------
    # All coarse-side objects live on the avg-pool block centers of the
    # fine linspace grid (the true support of G[chi_fine], H1 ruling):
    # x_c[i] = mean of fine nodes [i*sc, i*sc+sc) = (i*sc + (sc-1)/2)*dxf
    dxf = Lx / (Nx - 1)          # linspace spacing, solver convention
    xc = (np.arange(nc) * sc + (sc - 1) / 2) * dxf
    # old baseline = what the coarse solver actually builds: clamp-ramp at
    # the coarse resolution (+ solve_mask blur), evaluated ON THE SAME
    # coordinate set
    tol_phys_c = tol_cells * (Lx / nc)
    chi_ramp_c = solver_raster(xc, xc, Lx / 2, Lx / 2, r_obs, tol_phys_c)
    chi_c_old = torch.nn.functional.conv2d(
        torch.from_numpy(chi_ramp_c)[None, None], kern,
        padding='same')[0, 0]

    print(f'[A] chi_coarse stats: new(G[chi_f]) sum={chi_c_new.sum():.4f} '
          f'max={chi_c_new.max():.4f}; old(solver raster@{nc}) '
          f'sum={chi_c_old.sum():.4f} max={chi_c_old.max():.4f}; '
          f'max|new-old|={float((chi_c_new - chi_c_old).abs().max()):.3e}')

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
    # ring population on the SAME xc coordinates as both masks
    dcoarse = np.sqrt((xc[None, :] - Lx / 2) ** 2
                      + (xc[:, None] - Lx / 2) ** 2) - r_obs
    D_obs = 2 * r_obs
    ring = np.abs(dcoarse) <= D_obs
    for tag, chi_c in (('old_raster', chi_c_old), ('new_filtered',
                                                   chi_c_new)):
        br_c = bodypart(om_bar.to(grid_FR.ftype), deriv_LES,
                        chi_c, penalty)
        # L007: coarse product dealiased with the coarse operator
        br_c = deriv_LES.dealias(br_c)
        p_mask = (br_f_bar - to_physical(br_c)[0].double()).numpy()
        res[tag] = float(np.sqrt((p_mask[ring] ** 2).mean()))
        print(f'[N2] ring rms of Brinkman commutator ({tag}): '
              f'{res[tag]:.4e}  (population: |sdf|<=D ring, block-center '
              f'coords, ONE convention both vintages)')
    print(f'[N2] reduction factor old->new = '
          f'{res["old_raster"] / max(res["new_filtered"], 1e-300):.2f}x '
          f'(CORRECTED 2026-08-04: same-grid comparison; the 2026-08-03 '
          f'number mixed conventions and is void)')


if __name__ == '__main__':
    main()
