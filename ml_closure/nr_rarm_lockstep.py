"""nr_rarm_lockstep.py -- ORDER 5: R-ARM LOOP CERTIFICATION on the new
noreflection 256^2 + jac32 + specg system (ORCD GPU).

Fine 2048^2 (member config, UNMODIFIED solver) and coarse 256^2 (the
certified nr_common construction: gmask Brinkman + jac32 + restored
-U(t)*ikx*qh) stepped in LOCKSTEP at the same dt. Each step the exact
per-step residual R_n is solved THROUGH the deployed AB2+CN2 semantics
(the rig's D5 machinery, ported):

  T_next     = G[qh_fine after the fine step]        (specg dl=1.5)
  src_needed = (T_next*(1 - dt*L/2) - qh_c*(1 + dt*L/2)) / dt
  step0:  p_n = src_needed - S_n                      (AB cache [1])
  else:   p_n = (2/3)*(src_needed + W_{n-1}/2) - S_n  (AB [3/2,-1/2])
  inject p_n RAW (never dealiased) on top of S_n; W_n = S_n + p_n.

This is the operational form of injecting exactly G[RHS_fine]-RHS_coarse
through the scheme: with it the coarse trajectory must land EXACTLY on
the filtered truth every step -- any deviation beyond float precision
localizes a mechanical bug in the rollout pipeline (old system certified
max rel ~4.3e-16..1e-13 class; gate: max < 1e-10).

IC: a single fine DNS_FR frame (extracted on mseas, f32 as stored);
coarse IC := G[fine IC] (f64); provenance cross-check vs the stored
omega_bar frame recorded (f32 tolerance). R statistics (rms over the
VALID population, L001) recorded per step.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nr_common import CoarseRollout, sha256_file

def main():
    member = Path(sys.argv[1])
    ic_npz = Path(sys.argv[2])
    product = sys.argv[3] if len(sys.argv) > 3 else \
        'DNS_LES_s8_specg_jac32_dl15.npz'
    n_steps = int(sys.argv[4]) if len(sys.argv) > 4 else 500
    out = member / 'NR_rarm'
    out.mkdir(parents=True, exist_ok=True)
    torch.set_default_dtype(torch.float64)
    assert torch.cuda.is_available(), 'R-arm lockstep needs the GPU'
    dev = 'cuda'

    from omegaconf import OmegaConf
    cfg = OmegaConf.load(member / 'config.yaml')
    if not Path(str(cfg.qg.bc.get('inlet_table', ''))).exists():
        cfg.qg.bc.inlet_table = str(member / 'U_of_t.npz')
    # COARSE FIRST: the package caches the compiled ic process-globally
    # (job 19736787 crash); the coarse construction is the only one that
    # calls solver.init(). Fine/cpu solvers below never call init().
    C = CoarseRollout(member, product, device=dev, with_U=True)
    solver_c, dt = C.solver, C.dt
    assert abs(dt - float(cfg.qg.time.dt)) < 1e-15, 'dt mismatch fine/coarse'

    cfg_f = OmegaConf.merge(cfg); cfg_f.qg.grid.device = dev
    import qg.solver.qg as qgmod
    from qg.solver.qg import QG
    from qg.solver.integrator.imex import AB
    from qg.solver.opt.basis import to_physical, to_spectral
    from qg._output.filter import LESFilter
    from refilter_specg import SpecGaussFilter
    from nr_common import make_state_direct
    solver_f = QG(cfg_f.qg)          # NO init() -- see above
    Nf = int(cfg.qg.grid.Nx)
    scale = Nf // 256

    # certified filter (L004 reuse), built on a cpu grid, moved to GPU
    cfg_cpu = OmegaConf.merge(cfg); cfg_cpu.qg.grid.device = 'cpu'
    qf = QG(cfg_cpu.qg)
    filt = SpecGaussFilter(LESFilter, qf.grid, qf.derivative, scale,
                           1.5, 1.5, to_physical, to_spectral)
    filt._gaussian = filt._gaussian.to(dev)
    del qf

    zic = np.load(ic_npz)
    om0f = np.asarray(zic['omega'], dtype=np.float64)
    t_start = float(zic['t'])
    assert om0f.shape == (Nf, Nf)
    st_f = make_state_direct(
        to_spectral(torch.from_numpy(om0f)[None].to(dev)),
        dt, solver_f.derivative, t_start)

    qc0 = filt.from_spectral(st_f.qh, output='spectral')
    st_c = C.make_state(to_physical(qc0)[0].cpu().numpy(), t_start)
    st_c.qh = qc0.clone()           # exact spectral IC (no extra roundtrip)
    st_c.update_uv()
    # provenance cross-check: G[fine IC] vs stored omega_bar frame
    jreg = C.frame_index(t_start)
    cands = range(max(0, jreg - 2), min(len(C.times), jreg + 3))
    g0 = to_physical(qc0)[0].cpu().numpy()
    dc = {j: float(np.abs(g0 - C.om_bar[j].astype(np.float64)).max())
          for j in cands}
    jbest = min(dc, key=dc.get)
    print(f'[rarm] IC t={t_start:.4f}; G[fine IC] vs omega_bar[{jbest}] '
          f'maxabs={dc[jbest]:.3e} (f32 floor; offsets {dc})', flush=True)

    ab_f, ab_c = AB(2), AB(2)
    pih = {'v': None}
    base = C._base_source

    def src_inject(st):
        s = base(st)
        return s if pih['v'] is None else s + pih['v']
    solver_c.operator.source = src_inject

    Lv = solver_c.implicit_linear_operator.value
    prev_W = None
    err, r_rms = [], []
    vmask = C.valid_t
    t_wall = time.time()
    for it in range(n_steps):
        qgmod.AB2 = ab_f
        solver_f.step(st_f)
        T_next = filt.from_spectral(st_f.qh, output='spectral')
        src_needed = (T_next * (1 - 0.5 * dt * Lv)
                      - st_c.qh * (1 + 0.5 * dt * Lv)) / dt
        pih['v'] = None
        S_n = base(st_c)
        if prev_W is None:
            p_n = src_needed - S_n
        else:
            p_n = (2.0 / 3.0) * (src_needed + 0.5 * prev_W) - S_n
        pih['v'] = p_n
        prev_W = S_n + p_n
        r_phys = to_physical(p_n)[0]
        r_rms.append(float(r_phys[vmask].pow(2).mean().sqrt()))
        qgmod.AB2 = ab_c
        solver_c.step(st_c)
        den = float(torch.abs(T_next).max())
        err.append(float(torch.abs(st_c.qh - T_next).max())
                   / max(den, 1e-300))
        if not (torch.isfinite(st_f.qh).all()
                and torch.isfinite(st_c.qh).all()):
            print(f'[rarm] NON-FINITE at step {it} -- abort', flush=True)
            break
        if it in (0, 1, 10, 99) or it % 100 == 99:
            print(f'[rarm] step {it}: rel={err[-1]:.3e} '
                  f'rms_R(valid)={r_rms[-1]:.3e} '
                  f'({time.time()-t_wall:.0f}s)', flush=True)
    e = np.array(err)
    np.savez(out / 'rarm_curve.npz', err_rel=e,
             r_rms_valid=np.array(r_rms), dt=dt, t_start=t_start,
             note=('R = exact per-step residual through deployed AB2+CN2; '
                   'err_rel = max|qh_c - G[qh_f]| / max|G[qh_f]| per step; '
                   'r_rms over valid population (L001)'))
    meta = dict(member=str(member), ic_npz=str(ic_npz), n_steps=len(e),
                t_start=t_start, dt=dt,
                err_median=float(np.median(e)), err_max=float(e.max()),
                one_step_rel=float(e[0]),
                step100_rel=float(e[99]) if len(e) > 99 else None,
                ic_regcheck={str(k): v for k, v in dc.items()},
                hashes={p: sha256_file(HERE / p) for p in
                        ('nr_common.py', 'jacobian32.py',
                         'refilter_specg.py', 'nr_rarm_lockstep.py')})
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(f'[rarm] median rel {np.median(e):.3e} max {e.max():.3e} '
          f'over {len(e)} steps', flush=True)
    assert e.max() < 1e-10, (
        f'R-ARM CERTIFICATION FAIL: max rel {e.max():.3e} >= 1e-10')
    print('[rarm] LOOP CERTIFIED: coarse tracks filtered truth to float '
          'precision through the deployed AB2+CN2 on the NEW system',
          flush=True)


if __name__ == '__main__':
    main()
