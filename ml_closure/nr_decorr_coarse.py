"""nr_decorr_coarse.py -- ORDER 4a (coarse-flow decorrelation ladder) +
ORDER 6 (none-arm battery, superseding job 19735390's missing-U run) on
the noreflection 256^2 system. ORCD, GPU preferred (f64), CPU fallback.

Five coarse rollouts in ONE process, lockstep, isolated AB2 caches:
  run0 = unperturbed (the none arm), run_i = IC + eps_i*rms*white noise,
  eps in {1e-8, 1e-4, 1e-2, 1e-1} (Sanaa seeding convention 2026-08-05:
  perturb omega ONLY, full-field Gaussian, rms over the VALID population,
  u/v/psi re-derived via state.update_uv(); perturbation applied to the
  IC ONLY, all runs evolve freely afterward; fixed seeds 1000+i).
Solver: the certified nr_common construction (gmask Brinkman, jac32,
RESTORED -U(t)*ikx*qh mean advection, lrs sponge).

Outputs (member/NR_decorr_coarse/):
  decorr.csv   per metric step: t, and per rung corr/rel (E(t)) of
               run_i vs run0 over the VALID population (L001)
  battery.csv  per stored-truth time: run0-vs-truth corr/rel + Brinkman
               force proxies (Fx, Fy) both sides [order 6]
  stats.npz    valid-zeroed shell spectra Z(k) (run0 + truth, L013
               convention stated), snapshots at selected times (f32),
               all conventions + hashes in meta json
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
from nr_common import (CoarseRollout, ab_isolated, perturb_omega,
                       sha256_file)

EPS = [1e-8, 1e-4, 1e-2, 1e-1]


def main():
    member = Path(sys.argv[1])
    product = sys.argv[2] if len(sys.argv) > 2 else \
        'DNS_LES_s8_specg_jac32_dl15.npz'
    t0 = float(sys.argv[3]) if len(sys.argv) > 3 else 45.0
    horizon = float(sys.argv[4]) if len(sys.argv) > 4 else 15.0
    metric_every = int(sys.argv[5]) if len(sys.argv) > 5 else 100
    out = member / 'NR_decorr_coarse'
    out.mkdir(parents=True, exist_ok=True)

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    C = CoarseRollout(member, product, device=dev, with_U=True)
    solver, N, dt = C.solver, C.N, C.dt
    to_physical = C.to_physical
    j0 = C.frame_index(t0)
    om0 = C.om_bar[j0].astype(np.float64)
    t_start = float(C.times[j0])
    print(f'[decorr-c] dev={dev} IC frame {j0} t={t_start:.3f} '
          f'horizon={horizon} metric_every={metric_every} '
          f'(dt_metric={metric_every*dt:g})', flush=True)

    states, meta_runs = [], []
    st0 = C.make_state(om0, t_start)
    states.append(st0)
    meta_runs.append(dict(eps=0.0, seed=None, realized_rel=0.0))
    for i, eps in enumerate(EPS):
        omp, rms, realized = perturb_omega(om0, eps, 1000 + i, C.valid)
        states.append(C.make_state(omp, t_start))
        meta_runs.append(dict(eps=eps, seed=1000 + i, rms_valid=rms,
                              realized_rel=realized))
        print(f'[decorr-c] rung eps={eps:g} seed={1000+i} '
              f'realized rel-L2(valid)={realized:.3e}', flush=True)
    abs_ = ab_isolated(C.qgmod, len(states))

    # ring machinery (valid-zeroed, integer rings; PLOT_CONVENTIONS)
    kyi = np.fft.fftfreq(N) * N
    kxi = np.fft.rfftfreq(N) * N
    kint = np.rint(np.sqrt(kyi[:, None] ** 2
                           + kxi[None, :] ** 2)).astype(int)
    w2 = np.ones((N, N // 2 + 1)); w2[:, 1:] = 2.0; w2[:, -1] = 1.0
    nk = int(kint.max()) + 1
    rings = lambda a: np.bincount(kint.ravel(), (a * w2).ravel(),
                                  minlength=nk)[:nk]
    vmn = C.valid.astype(np.float64)
    penalty = float(C.cfg.qg.pde.penalty)
    dA = (float(solver.grid.Lx) / N) ** 2
    # interior-penetration masks (Sanaa addendum 2026-08-05): inside =
    # chi>0.5, wall-band = 0.05<chi<=0.5 -- EXACT pilot formulas; truth
    # reference values measured on the pilot: penetration 3.4% of U,
    # omega rms inside / wall-band = 0.42
    inside = C.chi_obs > 0.5
    wallband = (C.chi_obs > 0.05) & (C.chi_obs <= 0.5)

    def battery_terms(om2d, t):
        from qg.solver.opt.basis import puv
        qh = C.to_spectral(torch.from_numpy(om2d)[None].to(dev))
        ph, uh, vh = puv(qh, solver.derivative)   # rot vel, spectral invLap
        u = to_physical(uh)[0].cpu().numpy()
        v = to_physical(vh)[0].cpu().numpy()
        Uinf = C.U_of(t)
        Fx = penalty * (C.chi_obs * (u + Uinf)).sum() * dA
        Fy = penalty * (C.chi_obs * v).sum() * dA
        speed = np.sqrt((u + Uinf) ** 2 + v ** 2)
        pen_u = float(speed[inside].mean() / max(abs(Uinf), 1e-300))
        om_ratio = float(np.sqrt(np.mean(om2d[inside] ** 2))
                         / max(np.sqrt(np.mean(om2d[wallband] ** 2)),
                               1e-300))
        return Fx, Fy, pen_u, om_ratio

    n_steps = int(round(horizon / dt))
    save_ts = C.times[(C.times >= t_start - 1e-9)
                      & (C.times <= t_start + horizon + 1e-9)]
    Zk_arm = np.zeros(nk); Zk_tru = np.zeros(nk); n_spec = 0
    snap_at = [t_start + s for s in (0.0, 1.0, 2.0, 5.0, 10.0, horizon)]
    snaps = {}
    drows, brows = [], []
    next_i = 0
    t_wall = time.time()
    fdec = open(out / 'decorr.csv', 'w', newline='')
    wdec = csv.writer(fdec)
    wdec.writerow(['t'] + [f'{p}_e{i}' for i in range(len(EPS))
                           for p in ('corr', 'rel')])
    for it in range(n_steps + 1):
        t = t_start + it * dt
        if it % metric_every == 0 or it == n_steps:
            f0 = to_physical(states[0].qh)[0].cpu().numpy()
            row = [t]
            for i in range(len(EPS)):
                fi = to_physical(states[i + 1].qh)[0].cpu().numpy()
                cc, rr = C.metric_pair(fi, f0)
                row += [cc, rr]
            wdec.writerow(row); fdec.flush()
            drows.append(row)
            for st_ in states:
                assert torch.isfinite(st_.qh).all(), f'non-finite t={t}'
        if next_i < len(save_ts) and t >= float(save_ts[next_i]) - dt / 2:
            jt = int(np.argmin(np.abs(C.times - save_ts[next_i])))
            f0 = to_physical(states[0].qh)[0].cpu().numpy()
            ot = C.om_bar[jt].astype(np.float64)
            cc, rr = C.metric_pair(f0, ot)
            Zk_arm += rings(np.abs(np.fft.rfft2(f0 * vmn,
                                                norm='forward')) ** 2)
            Zk_tru += rings(np.abs(np.fft.rfft2(ot * vmn,
                                                norm='forward')) ** 2)
            n_spec += 1
            fa = battery_terms(f0, t)
            ft = battery_terms(ot, float(C.times[jt]))
            brows.append(dict(t=t, corr=cc, rel=rr,
                              Fx_arm=fa[0], Fy_arm=fa[1],
                              Fx_tru=ft[0], Fy_tru=ft[1],
                              pen_u_arm=fa[2], pen_u_tru=ft[2],
                              om_ratio_arm=fa[3], om_ratio_tru=ft[3]))
            if next_i % 10 == 0:
                print(f'[decorr-c] t={t:.2f} truth-corr={cc:.4f} '
                      f'rel={rr:.3e} E_e0={drows[-1][2]:.3e} '
                      f'({time.time()-t_wall:.0f}s)', flush=True)
            next_i += 1
        if snap_at and abs(t - snap_at[0]) < dt / 2:
            snaps[f't{snap_at.pop(0):.2f}'] = np.stack(
                [to_physical(s.qh)[0].cpu().numpy().astype(np.float32)
                 for s in states])
        if it < n_steps:
            for s_i, st_ in enumerate(states):
                C.qgmod.AB2 = abs_[s_i]
                solver.step(st_)
    fdec.close()
    with open(out / 'battery.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(brows[0].keys()))
        w.writeheader(); w.writerows(brows)
    np.savez(out / 'stats.npz',
             Zk_arm=Zk_arm / max(n_spec, 1), Zk_tru=Zk_tru / max(n_spec, 1),
             n_spec=n_spec, decorr=np.array(drows), eps=np.array(EPS),
             **snaps)
    meta = dict(
        member=str(member), product=product, ic_frame=j0, t_start=t_start,
        horizon=horizon, dt=dt, metric_every=metric_every, eps=EPS,
        runs=meta_runs, device=dev, n_steps=n_steps,
        convention=dict(
            perturbation=('IC-only: omega + eps*rms(valid)*N(0,1) full-field'
                          ', fixed seed per rung; u,v,psi re-derived via '
                          'update_uv (never hand-built)'),
            population=('valid mask (chi<=0.5 & sponge<=1e-2, NO upstream '
                        'cut -- production noreflection ruling, '
                        'refilter_specg.build_valid_mask)'),
            E_t='rel-L2(run_eps, run_0) over valid px',
            spectra='valid-zeroed rfft2 forward, integer rings (L013)',
            penetration=('addendum 2026-08-05: pen_u = mean sqrt((u_rot+U)'
                         '^2+v^2) inside chi>0.5, / U; om_ratio = rms om '
                         'inside / rms om in 0.05<chi<=0.5; truth pilot '
                         'reference 0.034 / 0.42'),
            solver=('gmask Brinkman + jac32 + RESTORED -U(t)*ikx*qh '
                    '(supersedes job 19735390 which lacked U-advection)')),
        hashes={p: sha256_file(HERE / p) for p in
                ('nr_common.py', 'jacobian32.py', 'nr_decorr_coarse.py')})
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(f'[decorr-c] done: final truth-corr={brows[-1]["corr"]:.4f} '
          f'rel={brows[-1]["rel"]:.3e} -> {out}', flush=True)


if __name__ == '__main__':
    main()
