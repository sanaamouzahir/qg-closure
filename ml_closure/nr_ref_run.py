"""nr_ref_run.py -- COARSE REFERENCE ROLLOUT, 256^2, mseas/SGE.

Purpose (Sanaa order 2026-08-06): produce the reference coarse-grid
trajectories the closure arms are compared against.  Wave 1 = NO CLOSURE.
A closure result without its no-model baseline is uninterpretable.

WHAT IS REUSED (nothing about the rig is re-implemented here):
  * nr_common.CoarseRollout is THE construction of the coarse solver --
    source = dealias(BC + Brinkman_gmask) + J32(unmasked) - U(t) ikx qh,
    chi := the stored G[chi_fine], valid mask from the production
    refilter_specg.build_valid_mask.  Every physical parameter (dt, nu,
    penalty, sponge, inlet table, obstacle) comes from THAT MEMBER'S OWN
    config.yaml + product; nothing is copied between members and nothing
    is hardcoded here.
  * metrics.metric_row / band_masks -- the same metric code the closure
    arms are scored with, so the numbers are directly comparable.

WHAT IS NEW HERE, and only this:
  * a fixed-step-cadence FIELD RECORDER (--save-every, default 5000
    steps) writing omega, u, v, psi (+ Pi when an arm produces one) so the
    run can be re-plotted later without re-running;
  * the deterministic t_start / periods selection described below;
  * the L018 finiteness guard.

FIELD SET (matches the ORCD arm recorder, nr_nn_run.py snapshots): omega,
u, v, psi are the COARSE state fields; u, v, psi are ROTATIONAL (derived
from psi alone via puv) exactly as the arm recorder stores them -- the
total streamwise velocity is u + U_inf, and U_inf is stored per dump.
Pi is written only when an arm injects one (wave 1: none -> the key is
absent and `has_Pi` is False in meta).

t_start / duration selection (deterministic, recorded in meta.json):
  T_shed = D / (0.21 * U_nominal), with D from the member's OWN coarse
  chi_obs (nr_common geometry) and U_nominal = that member's
  qg.bc.inlet_velocity.  For the constant members this reproduces the
  campaign constants exactly (FPC 2.9724, cape 6.3027, sub 9.3327).
  t_lim  = the last stored frame time of the member's own product.
  Among stored frames t_i >= --t-floor with t_i + P*T_shed <= t_lim, take
  the one closest to 45.0 (the campaign's FPC-const anchor, t=45.09).
  If none is feasible the member's DNS record is simply too short: start
  at the first frame >= t_floor and REDUCE P to floor((t_lim - t)/T_shed),
  which is reported loudly and recorded as periods_reduced=True.  The run
  is never silently truncated.

L018 (finiteness guard): the cheapest already-computed scalar is the
spectral state itself.  Every step the (0,0) coefficient is checked (the
existing rig's per-step test); every SCALAR_EVERY steps the full spectral
enstrophy/energy pair is accumulated into scalars.csv and asserted
finite, and a full isfinite() sweep runs every FULL_CHECK steps -- so a
NaN is caught within at most FULL_CHECK (=100) steps.  On detection the
last clean state (<= SCALAR_EVERY steps old) and the first poisoned frame
are dumped to nan_dump.npz and the job exits 3.  status.json carries the
scalars-only verdict that gates any postprocessing.

Population (L001): metrics and the valid-masked scalars use the rig valid
mask (chi_obs_bar <= 0.5 & chi_sponge_bar <= 1e-2, no upstream cut) --
the same population as the closure arms.  The per-step guard scalars are
FULL-FRAME spectral sums and are named accordingly; they are a NaN
tripwire, never a physical diagnostic.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nr_common import CoarseRollout, sha256_file

SCALAR_EVERY = 25          # guard-scalar + last-clean cadence (steps)
FULL_CHECK = 100           # full isfinite sweep cadence (steps)
ANCHOR_T = 45.0            # campaign developed-flow anchor (FPC-const 45.09)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--member', required=True)
    p.add_argument('--product', default='DNS_LES_s8_specg_jac32_dl15.npz')
    p.add_argument('--arm', default='none', choices=['none'],
                   help="wave 1 is 'none' (no closure). A Smagorinsky arm "
                        "must come from a real implementation in the "
                        "codebase -- none exists as of 2026-08-06, so no "
                        "smag choice is offered here rather than inventing "
                        "a coefficient.")
    p.add_argument('--periods', type=float, required=True)
    p.add_argument('--t-floor', type=float, required=True,
                   help='developed-flow floor for this member (measured, '
                        'recorded in meta) -- t_start is never chosen below '
                        'it')
    p.add_argument('--save-every', type=int, default=5000,
                   help='field-dump cadence in SOLVER STEPS')
    p.add_argument('--out', required=True, help='output dir name under member')
    return p.parse_args()


def choose_start(times, t_floor, periods, T_shed):
    """Deterministic (t_start, periods, reduced) per the docstring rule."""
    t_lim = float(times[-1])
    cand = times[times >= t_floor - 1e-9]
    assert len(cand), f't_floor {t_floor} is past the end of the record'
    feas = cand[cand + periods * T_shed <= t_lim + 1e-9]
    if len(feas):
        t0 = float(feas[np.argmin(np.abs(feas - ANCHOR_T))])
        return t0, float(periods), False
    t0 = float(cand[0])
    p_max = np.floor((t_lim - t0) / T_shed)
    assert p_max >= 1, (
        f'record [{t0}, {t_lim}] holds less than one shedding period '
        f'({T_shed}) above the developed-flow floor -- refusing')
    return t0, float(p_max), True


def main():
    args = parse_args()
    member = Path(args.member)
    out = member / args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_default_dtype(torch.float64)
    assert torch.cuda.is_available(), 'reference rollout needs the GPU'
    dev = 'cuda'

    C = CoarseRollout(member, args.product, device=dev, with_U=True)
    solver, dt, N = C.solver, C.dt, C.N
    from qg.solver.opt.basis import to_physical, puv
    from qg.solver.integrator.imex import AB
    import metrics as M
    from omegaconf import OmegaConf

    U_nom = OmegaConf.select(C.cfg, 'qg.bc.inlet_velocity', default=None)
    assert U_nom is not None, (
        'qg.bc.inlet_velocity missing from this member config -- T_shed '
        'cannot be formed and will NOT be fabricated')
    U_nom = float(U_nom)
    T_shed = C.D / (0.21 * U_nom)

    times = C.times
    dtf = float(times[1] - times[0])
    assert np.allclose(np.diff(times), dtf, rtol=0, atol=1e-9), \
        'stored frame cadence is not uniform'
    stride = int(round(dtf / dt))
    assert abs(stride * dt - dtf) < 1e-12, \
        f'frame cadence {dtf} is not an integer number of steps'

    t_start, periods, reduced = choose_start(times, args.t_floor,
                                             args.periods, T_shed)
    i0 = int(np.argmin(np.abs(times - t_start)))
    assert abs(times[i0] - t_start) < 1e-9
    n_steps = int(round(periods * T_shed / dt))
    t_end = t_start + n_steps * dt
    n_truth = min(n_steps // stride, len(times) - 1 - i0)
    print(f'[ref] member={member.name} arm={args.arm} N={N} dt={dt:g} '
          f'D={C.D:.4f} U_nom={U_nom:g} T_shed={T_shed:.4f}', flush=True)
    print(f'[ref] t_start={t_start:.4f} (floor {args.t_floor:g}, anchor '
          f'{ANCHOR_T:g}, frame {i0}) periods={periods:g}'
          f'{" REDUCED from %g -- DNS record too short" % args.periods if reduced else ""}'
          f' steps={n_steps} t_end={t_end:.4f} record_end={times[-1]:.4f}',
          flush=True)
    print(f'[ref] truth-paired frames available: {n_truth} of '
          f'{n_steps // stride} run frames '
          f'({n_truth * dtf / T_shed:.2f} of {periods:g} periods)',
          flush=True)

    # ---- recorders ------------------------------------------------------ #
    n_dump = n_steps // args.save_every + 1
    F = {k: np.zeros((n_dump, N, N), np.float32)
         for k in ('omega', 'u', 'v', 'psi')}
    F_t = np.zeros(n_dump)
    F_U = np.zeros(n_dump)
    F_step = np.zeros(n_dump, np.int64)
    F_Zv = np.zeros(n_dump)
    F_Ev = np.zeros(n_dump)
    n_d = 0

    w2 = np.ones((N, N // 2 + 1)); w2[:, 1:] = 2.0; w2[:, -1] = 1.0
    w2_t = torch.from_numpy(w2).to(dev)
    ky = torch.fft.fftfreq(N, device=dev) * N
    kx = torch.fft.rfftfreq(N, device=dev) * N
    L_dom = float(solver.grid.Lx)
    k2 = ((ky[:, None] ** 2 + kx[None, :] ** 2) * (2 * np.pi / L_dom) ** 2)
    inv_k2 = torch.where(k2 > 0, 1.0 / k2.clamp_min(1e-300),
                         torch.zeros_like(k2))
    valid_t = C.valid_t
    bmasks = M.band_masks(N, dev, M.k_dealias_of(solver.derivative, N, dev))

    scsv = open(out / 'scalars.csv', 'w', newline='')
    sw = csv.writer(scsv)
    sw.writerow(['step', 't', 'Z_spec_fullframe', 'E_spec_fullframe',
                 'om_absmax_fullframe'])
    mcsv = open(out / 'progress.csv', 'w', newline='')
    mwriter = None

    def guard_scalars(qh):
        p2 = (qh[0].abs() ** 2) * w2_t
        return float(p2.sum()), float((p2 * inv_k2).sum())

    def dump_fields(i, it, t, qh):
        """Write dump slot i. The caller owns the counter (no nonlocal:
        preflight.py cannot model it and a false FAIL trains us to ignore
        the gate)."""
        ph_, uh_, vh_ = puv(qh, solver.derivative)
        om_ = to_physical(qh)[0]
        u_ = to_physical(uh_)[0]
        v_ = to_physical(vh_)[0]
        F['omega'][i] = om_.cpu().numpy().astype(np.float32)
        F['u'][i] = u_.cpu().numpy().astype(np.float32)
        F['v'][i] = v_.cpu().numpy().astype(np.float32)
        F['psi'][i] = to_physical(ph_)[0].cpu().numpy().astype(np.float32)
        F_t[i] = t
        F_step[i] = it
        F_U[i] = C.U_of(t)
        F_Zv[i] = float(om_[valid_t].pow(2).mean())
        F_Ev[i] = float((u_[valid_t].pow(2) + v_[valid_t].pow(2)).mean())

    def write_fields(n_d):
        # NOTE: np.savez APPENDS '.npz' to any path not already ending in
        # it, so the temp name must already end in .npz or os.replace gets
        # a path that was never written (caught in the smoke run).
        tmp = out / '_fields_partial.npz'
        np.savez(tmp, t=F_t[:n_d], step=F_step[:n_d], U_inf=F_U[:n_d],
                 Z_valid=F_Zv[:n_d], E_valid=F_Ev[:n_d],
                 valid=C.valid, chi_obs=C.chi_obs, chi_sponge=C.chi_sp,
                 save_every=args.save_every, dt=dt, N=N, L=L_dom,
                 has_Pi=False,
                 velocity_convention=('u, v, psi ROTATIONAL (puv from psi); '
                                      'total streamwise u = u + U_inf'),
                 **{k: v[:n_d] for k, v in F.items()})
        os.replace(tmp, out / 'fields.npz')

    # ---- integrate ------------------------------------------------------- #
    solver.operator.source = C._base_source          # arm 'none': base only
    ab = AB(2)
    import qg.solver.qg as qgmod
    om0 = np.asarray(C.om_bar[i0], dtype=np.float64)
    st = C.make_state(om0, t_start)
    st.update_uv()
    last_clean = (to_physical(st.qh)[0].cpu().numpy().astype(np.float32),
                  t_start, 0)
    dump_fields(n_d, 0, t_start, st.qh)
    n_d += 1
    Z0, E0 = guard_scalars(st.qh)
    sw.writerow([0, t_start, Z0, E0,
                 float(to_physical(st.qh)[0].abs().max())])
    assert np.isfinite(Z0) and np.isfinite(E0), 'IC is not finite'

    t_wall = time.time()
    poisoned = None
    for it in range(n_steps):
        st.t = t_start + it * dt
        qgmod.AB2 = ab
        solver.step(st)
        t_np1 = t_start + (it + 1) * dt

        # --- L018 guard ---------------------------------------------------
        bad = not bool(torch.isfinite(st.qh[0, 0, 0]).item())
        if (it + 1) % FULL_CHECK == 0 and not bad:
            bad = not bool(torch.isfinite(st.qh).all().item())
        if bad:
            poisoned = dict(step=it + 1, t=t_np1)
            print(f'[ref] L018 NON-FINITE at step {it+1} t={t_np1:.5f} -- '
                  f'dumping last clean (step {last_clean[2]}, t='
                  f'{last_clean[1]:.5f}) + first poisoned frame', flush=True)
            np.savez(out / 'nan_dump.npz',
                     last_clean_omega=last_clean[0], last_clean_t=last_clean[1],
                     last_clean_step=last_clean[2],
                     poisoned_omega=to_physical(st.qh)[0].cpu()
                     .numpy().astype(np.float32),
                     poisoned_t=t_np1, poisoned_step=it + 1)
            break
        if (it + 1) % SCALAR_EVERY == 0:
            Zs, Es = guard_scalars(st.qh)
            om_p = to_physical(st.qh)[0]
            am = float(om_p.abs().max())
            sw.writerow([it + 1, t_np1, Zs, Es, am])
            if not (np.isfinite(Zs) and np.isfinite(Es) and np.isfinite(am)):
                poisoned = dict(step=it + 1, t=t_np1)
                print(f'[ref] L018 NON-FINITE guard scalar at step {it+1} '
                      f't={t_np1:.5f}', flush=True)
                np.savez(out / 'nan_dump.npz',
                         last_clean_omega=last_clean[0],
                         last_clean_t=last_clean[1],
                         last_clean_step=last_clean[2],
                         poisoned_omega=om_p.cpu().numpy().astype(np.float32),
                         poisoned_t=t_np1, poisoned_step=it + 1)
                break
            last_clean = (om_p.cpu().numpy().astype(np.float32), t_np1, it + 1)
            if (it + 1) % (SCALAR_EVERY * 40) == 0:
                scsv.flush()

        # --- truth-paired metric frame ------------------------------------
        if (it + 1) % stride == 0:
            fi = (it + 1) // stride
            idx = i0 + fi
            if idx < len(times):
                assert abs(times[idx] - t_np1) < 1e-8, (
                    f'frame registration slipped: stored {times[idx]} vs '
                    f'run {t_np1}')
                om_tru = torch.from_numpy(
                    np.asarray(C.om_bar[idx], np.float64)).to(dev)
                om_arm = to_physical(st.qh)[0]
                row = M.metric_row(om_arm, om_tru, valid_t, bmasks)
                row.update(step=it + 1, t=t_np1, frame=idx,
                           U_inf=C.U_of(t_np1),
                           om_arm_rms=float(
                               om_arm[valid_t].pow(2).mean().sqrt()),
                           om_truth_rms=float(
                               om_tru[valid_t].pow(2).mean().sqrt()))
                if mwriter is None:
                    mwriter = csv.DictWriter(mcsv, fieldnames=list(row.keys()))
                    mwriter.writeheader()
                mwriter.writerow(row)
                mcsv.flush()
                if fi % 20 == 0 or fi == 1:
                    print(f'[ref] t={t_np1:.2f} frame {fi} corr='
                          f'{row["corr"]:.4f} rel={row["rel"]:.3f} '
                          f'({time.time() - t_wall:.0f}s)', flush=True)

        # --- field dump ----------------------------------------------------
        if (it + 1) % args.save_every == 0 and n_d < n_dump:
            dump_fields(n_d, it + 1, t_np1, st.qh)
            n_d += 1
            if n_d % 20 == 0:
                write_fields(n_d)

    scsv.close(); mcsv.close()
    write_fields(n_d)

    # ---- scalars-only NaN scan (the postprocessing gate, L018) ----------- #
    sc = np.genfromtxt(out / 'scalars.csv', delimiter=',', names=True)
    cols = ['Z_spec_fullframe', 'E_spec_fullframe', 'om_absmax_fullframe']
    finite = bool(all(np.isfinite(np.atleast_1d(sc[c])).all() for c in cols))
    fields_finite = bool(all(np.isfinite(v[:n_d]).all() for v in F.values()))
    status = dict(
        member=member.name, arm=args.arm, out=str(out),
        completed=bool(poisoned is None),
        poisoned=poisoned,
        scalars_finite=finite, fields_finite=fields_finite,
        gate=('PASS' if (poisoned is None and finite and fields_finite)
              else 'FAIL'),
        n_field_dumps=n_d, n_steps_done=(n_steps if poisoned is None
                                         else poisoned['step']),
        t_start=t_start, t_end=t_end, periods=periods,
        periods_reduced=reduced, periods_asked=args.periods)
    (out / 'status.json').write_text(json.dumps(status, indent=1))

    meta = dict(
        member=str(member), arm=args.arm, product=args.product,
        product_sha256=sha256_file(member / args.product),
        N=N, dt=dt, L=L_dom, D=C.D, xc=C.xc, U_nominal=U_nom,
        T_shed=T_shed, T_shed_formula='D / (0.21 * qg.bc.inlet_velocity)',
        t_floor=args.t_floor, anchor_t=ANCHOR_T,
        t_start=t_start, frame_index_start=i0, frame_dt=dtf, stride=stride,
        n_steps=n_steps, t_end=t_end, periods=periods,
        periods_asked=args.periods, periods_reduced=reduced,
        record_end=float(times[-1]), n_truth_frames=n_truth,
        truth_periods_covered=n_truth * dtf / T_shed,
        save_every_steps=args.save_every, n_field_dumps=n_d,
        fields=['omega', 'u', 'v', 'psi'], has_Pi=False,
        compute_dtype='float64', storage_dtype_fields='float32',
        device=torch.cuda.get_device_name(0), torch_version=torch.__version__,
        peak_gpu_mem_GB=torch.cuda.max_memory_allocated() / 1e9,
        wall_s=time.time() - t_wall,
        population=dict(
            metrics=('rig valid mask chi_obs_bar<=0.5 & '
                     f'chi_sponge_bar<=1e-2, no upstream cut '
                     f'({int(C.valid.sum())} px) -- identical to the '
                     'closure arms'),
            guard_scalars=('FULL-FRAME spectral sums (Z_spec/E_spec): a NaN '
                           'tripwire only, never a physical diagnostic'),
            field_scalars='Z_valid/E_valid on the rig valid mask'),
        solver=('nr_common.CoarseRollout: dealias(BC+Brinkman_gmask) + J32 '
                '(unmasked) - U(t)*ikx*qh; every parameter from this '
                "member's own config.yaml + product"),
        guard=dict(rule='L018', scalar_every=SCALAR_EVERY,
                   full_check_every=FULL_CHECK,
                   max_steps_to_detection=FULL_CHECK),
        code_sha=os.environ.get('NR_CODE_SHA', 'unset'),
        metric_version=M.METRIC_VERSION,
        hashes={p: sha256_file(HERE / p) for p in
                ('nr_ref_run.py', 'nr_common.py', 'jacobian32.py',
                 'metrics.py', 'refilter_specg.py')})
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(f'[ref] DONE gate={status["gate"]} steps={status["n_steps_done"]}'
          f'/{n_steps} dumps={n_d} wall={time.time() - t_wall:.0f}s -> {out}',
          flush=True)
    if poisoned is not None:
        sys.exit(3)


if __name__ == '__main__':
    main()
