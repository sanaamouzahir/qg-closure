"""nr_twin_fine.py -- ORDER 4b: FILTERED(fine) decorrelation ladder on the
noreflection system (Sanaa 2026-08-05). Runs on MSEAS GPU (data-class
compute): five FINE 2048^2 solvers in lockstep from the member's exact
config (UNMODIFIED solver -- carries its own U-advection via the BC-pinned
state.uh), one unperturbed (A) + four perturbed twins:

  omega_B = omega_A(IC) + eps*rms*N(0,1), eps in {1e-8,1e-4,1e-2,1e-1}
  (Sanaa seeding convention: perturb omega ONLY, full-field white noise,
  rms over the FINE valid population; u,v,psi re-derived via
  state.update_uv(); IC-only -- both twins evolve freely afterward;
  fixed seeds 1000+i, same rung seeds as the coarse ladder.)

E(t) = rel-L2( G[omega_A], G[omega_B] ) over the COARSE valid population,
G = the CERTIFIED specg dl=1.5 filter (SpecGaussFilter, alpha=1.5,
delta_les=1.5, no cutoff, spectral truncation -- construction REUSED from
refilter_specg.py, L004; byte-same as the fleet's dl15 product filter).
Also recorded: unfiltered fine-pair rel/corr over the FINE valid
population (intrinsic fine-grid channel), and G[A] vs the STORED
omega_bar at frame times (restart-drift + registration diagnostic).

IC: DNS_FR.npz omega_FR frame nearest t0 (f32 as stored, upcast f64;
zip-seek single-frame read). Registration check at startup: G[fine IC]
vs stored omega_bar frame (f32 tolerance) -- content-registered, offset
recorded (known times-axis-shift finding 2026-08-04).
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nr_common import npz_frame, perturb_omega, sha256_file, \
    valid_mask_from_chi

EPS = [1e-8, 1e-4, 1e-2, 1e-1]


def main():
    member = Path(sys.argv[1])
    product = sys.argv[2] if len(sys.argv) > 2 else \
        'DNS_LES_s8_specg_jac32_dl15.npz'
    t0 = float(sys.argv[3]) if len(sys.argv) > 3 else 45.0
    horizon = float(sys.argv[4]) if len(sys.argv) > 4 else 15.0
    metric_every = int(sys.argv[5]) if len(sys.argv) > 5 else 200
    out = member / 'NR_twin_fine'
    out.mkdir(parents=True, exist_ok=True)
    torch.set_default_dtype(torch.float64)
    assert torch.cuda.is_available(), 'fine twins need the GPU node'
    dev = 'cuda'

    from omegaconf import OmegaConf
    cfg = OmegaConf.load(member / 'config.yaml')
    if not Path(str(cfg.qg.bc.get('inlet_table', ''))).exists():
        cfg.qg.bc.inlet_table = str(member / 'U_of_t.npz')
    cfg.qg.grid.device = dev
    import qg.solver.qg as qgmod
    from qg.solver.qg import QG
    from qg.solver.integrator.imex import AB
    from qg.solver.opt.basis import to_physical, to_spectral
    from qg._output.filter import LESFilter
    from qg._input.sources.bc import _per_side_sponge_mask
    from refilter_specg import SpecGaussFilter, build_valid_mask
    solver = QG(cfg.qg)
    _ = solver.init()
    Nf = int(cfg.qg.grid.Nx)
    dt = float(cfg.qg.time.dt)
    scale = Nf // 256

    # certified filter, constructed on a CPU twin grid (SpecGaussFilter's
    # cross-check needs cpu), gaussian moved to the GPU (L004 reuse)
    cfg_cpu = OmegaConf.merge(cfg)
    cfg_cpu.qg.grid.device = 'cpu'
    qf = QG(cfg_cpu.qg)
    filt = SpecGaussFilter(LESFilter, qf.grid, qf.derivative, scale,
                           1.5, 1.5, to_physical, to_spectral)
    filt._gaussian = filt._gaussian.to(dev)
    del qf

    # coarse valid population: PRODUCTION recipe on the stored chi fields
    z = np.load(member / product)
    chi_obs_bar = np.squeeze(np.asarray(z['chi_obs_bar'], np.float64))
    chi_sp_bar = np.squeeze(np.asarray(z['chi_sponge_bar'], np.float64))
    validc = build_valid_mask(chi_obs_bar, chi_sp_bar)
    v2, xcc, Dc = valid_mask_from_chi(chi_obs_bar, chi_sp_bar,
                                      float(cfg.qg.grid.Lx))
    assert np.array_equal(validc, v2), \
        'production build_valid_mask != nr_common recipe -- reconcile'
    om_bar = z['omega_bar'][0]
    times_les = np.asarray(z['times'], dtype=np.float64)
    assert float(np.squeeze(z['_delta_les'])) == 1.5 \
        and float(np.squeeze(z['_alpha'])) == 1.5

    # fine valid population (for rms + fine-channel metrics)
    zfr = np.load(member / 'DNS_FR.npz', mmap_mode=None)
    chi_f = np.asarray(zfr['chi_obs'], dtype=np.float64).squeeze()
    sponge_f = _per_side_sponge_mask(
        solver.grid,
        x_left=float(cfg.qg.bc.get('x_left', 0.05)),
        x_right=1.0 - float(cfg.qg.bc.get('width', 0.025)),
        seam_width=float(cfg.qg.bc.get('seam_width', 0.025)))[0] \
        .cpu().numpy().astype(np.float64)
    validf, xcf, Df = valid_mask_from_chi(chi_f, sponge_f,
                                          float(cfg.qg.grid.Lx))
    t_fr = np.asarray(zfr['times'], dtype=np.float64).reshape(-1)
    i0 = int(np.argmin(np.abs(t_fr - (t0 + 0.09))))
    om0, shape_fr, dtype_fr = npz_frame(member / 'DNS_FR.npz',
                                        'omega_FR.npy', i0)
    assert shape_fr[-2:] == (Nf, Nf), (shape_fr, Nf)
    t_start = float(t_fr[i0])
    print(f'[twin-f] fine IC frame {i0} t={t_start:.4f} (stored f32); '
          f'valid_f px {int(validf.sum())}/{Nf*Nf} '
          f'valid_c px {int(validc.sum())}/{256*256}', flush=True)

    # registration check: G[fine IC] vs stored omega_bar (content match)
    om0_t = torch.from_numpy(om0)[None].to(dev)
    g0 = filt.from_physical(om0_t, output='physical')[0].cpu().numpy()
    cands = range(max(0, int(np.argmin(np.abs(times_les - t_start))) - 2),
                  min(len(times_les),
                      int(np.argmin(np.abs(times_les - t_start))) + 3))
    dc = {j: float(np.abs(g0 - om_bar[j].astype(np.float64)).max())
          for j in cands}
    jreg = min(dc, key=dc.get)
    print(f'[twin-f] registration: G[fine {i0}] matches omega_bar[{jreg}] '
          f'(t_les={times_les[jreg]:.4f}) maxabs={dc[jreg]:.3e} '
          f'(f32 storage floor ~1e-6); offsets tried {dc}', flush=True)
    assert dc[jreg] < 1e-4, 'registration broken -- no matching LES frame'

    # five states, isolated AB caches
    states = [None] * 5
    abs_ = [AB(2) for _ in range(5)]
    meta_runs = []
    st = solver.init()
    st.qh = to_spectral(om0_t.clone())
    st.update_uv(); st.t = t_start
    assert st.qh.dtype == torch.complex128
    states[0] = st
    meta_runs.append(dict(eps=0.0, seed=None))
    for i, eps in enumerate(EPS):
        omp, rms, realized = perturb_omega(om0, eps, 1000 + i, validf)
        s = solver.init()
        s.qh = to_spectral(torch.from_numpy(omp)[None].to(dev))
        s.update_uv(); s.t = t_start
        states[i + 1] = s
        meta_runs.append(dict(eps=eps, seed=1000 + i, rms_valid_fine=rms,
                              realized_rel=realized))
        print(f'[twin-f] rung eps={eps:g} realized rel-L2(valid_f)='
              f'{realized:.3e}', flush=True)

    vf_t = torch.from_numpy(validf).to(dev)
    n_steps = int(round(horizon / dt))
    print(f'[twin-f] {n_steps} steps horizon {horizon} '
          f'metric every {metric_every} ({metric_every*dt:g} t)',
          flush=True)

    def pair_metrics(a, b, mask):
        av, bv = a[mask], b[mask]
        na, nb = np.linalg.norm(av), np.linalg.norm(bv)
        return (float((av * bv).sum() / max(na * nb, 1e-300)),
                float(np.linalg.norm(av - bv) / max(nb, 1e-300)))

    fcsv = open(out / 'progress.csv', 'w', newline='')
    w = csv.writer(fcsv)
    hdr = ['t']
    for i in range(len(EPS)):
        hdr += [f'corrG_e{i}', f'relG_e{i}', f'corrF_e{i}', f'relF_e{i}']
    hdr += ['corr_A_truth', 'rel_A_truth']
    w.writerow(hdr)
    snaps = {}
    snap_at = [t_start + s for s in (1.0, 5.0, 10.0, horizon)]
    t_wall = time.time()
    for it in range(n_steps + 1):
        t = t_start + it * dt
        if it % metric_every == 0 or it == n_steps:
            gs = [filt.from_spectral(s.qh, output='physical')[0]
                  .cpu().numpy() for s in states]
            fs = [to_physical(s.qh)[0] for s in states]
            row = [t]
            for i in range(len(EPS)):
                cg, rg = pair_metrics(gs[i + 1], gs[0], validc)
                cf_ = float((fs[i + 1][vf_t] * fs[0][vf_t]).sum() /
                            max(float(fs[i + 1][vf_t].norm()
                                * fs[0][vf_t].norm()), 1e-300))
                rf_ = float((fs[i + 1][vf_t] - fs[0][vf_t]).norm() /
                            max(float(fs[0][vf_t].norm()), 1e-300))
                row += [cg, rg, cf_, rf_]
            jt = int(np.argmin(np.abs(times_les - t)))
            if abs(float(times_les[jt]) - t) < dt * metric_every:
                ca, ra = pair_metrics(gs[0],
                                      om_bar[jt].astype(np.float64), validc)
            else:
                ca, ra = float('nan'), float('nan')
            row += [ca, ra]
            w.writerow(row); fcsv.flush()
            for s in states:
                if not torch.isfinite(s.qh).all():
                    print(f'[twin-f] NON-FINITE at t={t} -- abort (L018)',
                          flush=True)
                    fcsv.close(); sys.exit(3)
            if it % (metric_every * 20) == 0:
                print(f'[twin-f] t={t:.2f} relG='
                      + ' '.join(f'{row[2+4*i]:.2e}'
                                 for i in range(len(EPS)))
                      + f' ({time.time()-t_wall:.0f}s)', flush=True)
        if snap_at and abs(t - snap_at[0]) < dt / 2:
            snaps[f't{snap_at.pop(0):.2f}'] = np.stack(
                [filt.from_spectral(s.qh, output='physical')[0]
                 .cpu().numpy().astype(np.float32) for s in states])
        if it < n_steps:
            for s_i, s in enumerate(states):
                qgmod.AB2 = abs_[s_i]
                solver.step(s)
    fcsv.close()
    np.savez(out / 'snaps.npz', **snaps)
    meta = dict(
        member=str(member), product=product, fine_frame=i0,
        t_start=t_start, horizon=horizon, dt=dt,
        metric_every=metric_every, eps=EPS, runs=meta_runs,
        registration=dict(les_frame=jreg,
                          maxabs=dc[jreg], offsets={str(k): v for k, v
                                                    in dc.items()}),
        filter=dict(kind='SpecGaussFilter (refilter_specg, L004 reuse)',
                    scale=scale, alpha=1.5, delta_les=1.5,
                    sigma1=filt.sigma1, sigma2=filt.sigma2),
        convention=dict(
            perturbation=('IC-only: omega_fine + eps*rms(valid_fine)*'
                          'N(0,1) full-field, fixed seeds; u,v,psi via '
                          'update_uv'),
            population_G=('coarse valid mask (production build_valid_mask:'
                          ' chi<=0.5 & sponge<=1e-2, no upstream cut)'),
            population_F=('fine valid mask (same recipe at 2048^2, sponge'
                          ' rebuilt via production _per_side_sponge_mask)'),
            E_t='rel-L2(G[A], G[B_eps]) over coarse valid px',
            solver='UNMODIFIED fine solver (carries its own U-advection)'),
        hashes={p: sha256_file(HERE / p) for p in
                ('nr_common.py', 'nr_twin_fine.py', 'refilter_specg.py')})
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(f'[twin-f] done -> {out}', flush=True)


if __name__ == '__main__':
    main()
