"""tandem_twin.py -- intrinsic predictability horizon (Sanaa order
2026-08-03): perturb the fine DNS IC by tiny relative noise, co-run the
two FINE solvers in lockstep, and correlate their FILTERED fields on the
training valid mask. This is the Ross-et-al-style intrinsic decorrelation
measurement: the tandem closure arms are judged as FRACTION of this
horizon, never in absolute time.

Same G, same metrics, same population (rd.valid -- L001) as
tandem_true_closure.py, so the twin curve overlays the trio directly.
Perturbation: omega2 = omega1 * (1 + eps * N(0,1)), eps default 1e-8 --
far above f64 roundoff, far below any physical scale; growth to the 0.96
decorrelation threshold measures the Lyapunov rate, not the seed.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--ckpt', required=True, help='conf source (valid mask)')
    ap.add_argument('--t0', type=float, default=45.0)
    ap.add_argument('--periods', type=float, default=3.0)
    ap.add_argument('--coarse-n', type=int, default=512)
    ap.add_argument('--metric-every', type=int, default=100)
    ap.add_argument('--eps', type=float, default=1.0e-8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ic-npz', default=None)
    ap.add_argument('--coarse-model', action='store_true',
                    help='THIRD decorrelation number (Sanaa 2026-08-04): '
                         'twin two COARSE solvers from the filtered IC '
                         '(+eps) -- the coarse model_s OWN chaos rate, '
                         'separating "coarse is more chaotic" from "coarse '
                         'is biased". No filtering in the loop; metrics on '
                         'the coarse states directly.')
    ap.add_argument('--outdir', required=True)
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    from omegaconf import OmegaConf
    cfg = OmegaConf.load(Path(args.run_dir) / 'config.yaml')
    try:
        tbl = cfg.qg.bc.get('inlet_table', None)
    except Exception:
        tbl = None
    if tbl is not None and not Path(str(tbl)).exists():
        local_tbl = Path(args.run_dir) / 'U_of_t.npz'
        if not local_tbl.exists():
            sys.exit(f'inlet_table {tbl} missing, no {local_tbl}')
        cfg.qg.bc.inlet_table = str(local_tbl)

    import qg.solver.qg as qgmod
    from qg.solver.qg import QG
    from qg.solver.integrator.imex import AB
    from qg.solver.opt.basis import to_physical, to_spectral
    from qg._output.filter import LESFilter
    from compute_pi_ff_gaussian_rebuild import make_all_gaussian_filter
    from dataset_piff import RunData

    cfg1 = OmegaConf.merge(cfg)
    cfg2 = OmegaConf.merge(cfg)
    Nf = int(cfg.qg.grid.Nx)
    scale = Nf // args.coarse_n
    if args.coarse_model:
        for c in (cfg1, cfg2):
            c.qg.grid.Nx = c.qg.grid.Ny = args.coarse_n
    solver_1 = QG(cfg1.qg)
    solver_2 = QG(cfg2.qg)
    dt = float(solver_1.dt)
    ab_1, ab_2 = AB(2), AB(2)      # isolated caches (module singleton trap)

    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    ck['conf'].setdefault('data', {})['dealias_correct_pi'] = True
    ck['conf'].setdefault('model', {})['use_region_input'] = True
    rd = RunData(args.run_dir, ck['conf'])
    dev = solver_1.grid.device
    valid_t = torch.from_numpy(rd.valid).to(dev)
    # review #2: the metric fields are coarse_n-shaped in BOTH modes --
    # a mismatched --coarse-n would mis-broadcast in metric_row
    assert (rd.Ny, rd.Nx) == (args.coarse_n, args.coarse_n), (
        f'dataset coarse {(rd.Ny, rd.Nx)} != --coarse-n {args.coarse_n}')

    if args.coarse_model:
        # the filter lives on the FINE grid (only used once, for the IC);
        # build a throwaway fine solver for its grid/derivative
        _qf = QG(OmegaConf.merge(cfg).qg)
        filt = make_all_gaussian_filter(LESFilter, _qf.grid,
                                        _qf.derivative, scale, 1.5, 2.0)
    else:
        filt = make_all_gaussian_filter(LESFilter, solver_1.grid,
                                        solver_1.derivative, scale, 1.5, 2.0)
    for _attr in ('_gaussian', '_cutoff_x', '_cutoff_y'):
        setattr(filt, _attr, getattr(filt, _attr).to(dev))

    import os
    ic_npz = args.ic_npz
    if ic_npz is None:
        cand = [Path(args.run_dir) / 'tandem_ic_t45.npz']
        icd = os.environ.get('QG_TANDEM_IC_DIR')
        if icd:
            cand.append(Path(icd) / f'{Path(args.run_dir).name}_ic.npz')
        for c in cand:
            if c.exists():
                ic_npz = str(c)
                break
    if ic_npz:
        z_ic = np.load(ic_npz)
        om0 = np.asarray(z_ic['omega'], dtype=np.float64)
        t_start = float(z_ic['t'])
    else:
        om_fr = np.load(Path(args.run_dir) / 'DNS_FR_omega.npy', mmap_mode='r')
        if om_fr.ndim == 4:
            om_fr = om_fr[0]
        t_fr = np.load(Path(args.run_dir) / 'DNS_FR_times.npy').reshape(-1)
        i0 = int(np.argmin(np.abs(t_fr - args.t0)))
        t_start = float(t_fr[i0])
        om0 = np.array(om_fr[i0], dtype=np.float64)

    if args.coarse_model:
        # coarse-model twin: perturb the FILTERED (coarse) IC -- the twins
        # evolve under the coarse model's own dynamics, no injection
        om0 = filt.from_physical(
            torch.from_numpy(om0)[None].to(dev),
            output='physical')[0].cpu().numpy()
    rng = np.random.default_rng(args.seed)
    om0_2 = om0 * (1.0 + args.eps * rng.standard_normal(om0.shape))
    pert0 = float(np.sqrt(np.mean((om0_2 - om0) ** 2)) /
                  np.sqrt(np.mean(om0 ** 2)))
    print(f'[twin] {"COARSE-MODEL " if args.coarse_model else ""}IC '
          f't={t_start:.4f} eps={args.eps:g} '
          f'(realized rel-L2 {pert0:.3e}) seed={args.seed}', flush=True)

    state_1 = solver_1.init()
    state_1.qh = to_spectral(torch.from_numpy(om0)[None].to(dev))
    state_1.update_uv()
    state_2 = solver_2.init()
    state_2.qh = to_spectral(torch.from_numpy(om0_2)[None].to(dev))
    state_2.update_uv()
    for st in (state_1, state_2):
        st.t = t_start
    # L5 (review): the 1e-8 seed survives only in complex128 -- a silent
    # downcast would make the twins bit-identical (t_dec=nan)
    assert state_1.qh.dtype == torch.complex128, state_1.qh.dtype

    U_mid = 2.0
    D = float(rd.D)
    T_shed = D / (0.21 * U_mid)
    n_steps = int(round(args.periods * T_shed / dt))
    print(f'[twin] {n_steps} steps ({args.periods} periods, '
          f'T_shed={T_shed:.3f}, dt={dt:g})', flush=True)

    # A1/A2 (audit 2026-08-04): the twin's PRIVATE metric copy is deleted --
    # it had missed the M2 valid-zeroing the arms got in ad6c1b6 (both k100
    # channels FFT'd sponge/Brinkman content; L009 single-source lesson).
    # Same module, same bands, same cadence as the arms; per-band sigma is
    # fit downstream in the verdict.
    import metrics as tmetrics
    # twin band suite uses the same radial dealias cut as the arms -- the
    # COARSE solver's own mask (L011: production artifact, not a 2/3-rule
    # re-derivation). Intrinsic mode: twins step the FINE grid, metrics see
    # FILTERED fields, so a coarse clone supplies the cut. Coarse-model
    # mode: the twins ARE coarse -- solver_1's own dealias is the cut.
    if args.coarse_model:
        k_dealias = tmetrics.k_dealias_of(solver_1.derivative,
                                          args.coarse_n, dev)
    else:
        cfg_c = OmegaConf.merge(cfg)
        cfg_c.qg.grid.Nx = cfg_c.qg.grid.Ny = args.coarse_n
        _solver_cd = QG(cfg_c.qg)
        k_dealias = tmetrics.k_dealias_of(_solver_cd.derivative,
                                          args.coarse_n, dev)
        del _solver_cd
    _band_masks = tmetrics.band_masks(args.coarse_n, dev, k_dealias)

    rows = []
    t_wall = time.time()
    for it in range(n_steps):
        if tmetrics.metric_due(it, args.metric_every):
            if args.coarse_model:
                # coarse states ARE the compared fields -- no filtering
                f1 = to_physical(state_1.qh)[0]
                f2 = to_physical(state_2.qh)[0]
            else:
                f1 = filt.from_physical(to_physical(state_1.qh),
                                        output='physical')[0]
                f2 = filt.from_physical(to_physical(state_2.qh),
                                        output='physical')[0]
            row = tmetrics.metric_row(f2, f1, valid_t, _band_masks)
            row.update(step=it, t=float(state_1.t))
            rows.append(row)
            if it % (args.metric_every * 10) == 0:
                print(f'[twin] step {it}/{n_steps} t={float(state_1.t):.3f} '
                      f"corr={row['corr']:.6f} rel={row['rel']:.3e} "
                      f"corr_k100={row['corr_k100']:.6f} "
                      f'({time.time()-t_wall:.0f}s)',
                      flush=True)
        qgmod.AB2 = ab_1
        solver_1.step(state_1)
        qgmod.AB2 = ab_2
        solver_2.step(state_2)
        if not torch.isfinite(state_1.qh).all() or \
           not torch.isfinite(state_2.qh).all():
            print(f'[twin] NON-FINITE at step {it} -- aborting', flush=True)
            break

    with open(outdir / 'progress.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    meta = dict(kind=('coarse_model_twin' if args.coarse_model
                      else 'intrinsic_twin'), run_dir=str(args.run_dir),
                t_start=t_start, dt=dt, n_steps=n_steps, scale=scale,
                eps=args.eps, seed=args.seed, pert0_rel=pert0,
                periods=args.periods, coarse_n=args.coarse_n, T_shed=T_shed,
                metric_version=tmetrics.METRIC_VERSION, k_dealias=k_dealias,
                final_corr=rows[-1]['corr'], final_rel=rows[-1]['rel'])
    (outdir / 'summary.json').write_text(json.dumps(meta, indent=1))
    print(f"[twin] done: final corr={rows[-1]['corr']:.4f} "
          f"rel={rows[-1]['rel']:.3e} -> {outdir}", flush=True)


if __name__ == '__main__':
    main()
