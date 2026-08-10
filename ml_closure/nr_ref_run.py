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
    p.add_argument('--arm', default='none', choices=['none', 'smag'],
                   help="'none' = the no-model reference. 'smag' = the 2D "
                        "Smagorinsky eddy viscosity (smagorinsky.py) and "
                        "REQUIRES --cs.")
    p.add_argument('--cs', type=float, default=None,
                   help='Smagorinsky C_s. NO DEFAULT ON PURPOSE: a missing '
                        'C_s raises. The coefficient is a scientific choice '
                        'and is never supplied by this code.')
    p.add_argument('--no-smag-dealias', action='store_true',
                   help='diagnostic: skip the coarse dealias of Pi_smag')
    p.add_argument('--periods', type=float, required=True)
    p.add_argument('--t-start', type=float, default=None,
                   help='PIN the start to this stored frame time, bypassing '
                        'the anchor search in choose_start (which always '
                        'pulls toward ANCHOR_T=45). Must BE a stored frame '
                        'of the product; the run refuses otherwise. Periods '
                        'are still reduced to what the record supports.')
    p.add_argument('--t-floor', type=float, required=True,
                   help='developed-flow floor for this member (measured, '
                        'recorded in meta) -- t_start is never chosen below '
                        'it')
    p.add_argument('--save-every', type=int, default=5000,
                   help='field-dump cadence in SOLVER STEPS')
    p.add_argument('--force-every', type=int, default=0,
                   help='DENSE Brinkman body-integral cadence in SOLVER '
                        'STEPS (nr_force_acc.ForceAccumulator -> '
                        'forces.csv). 0 = OFF = bit-identical to a run '
                        'without it. The force is two scalars per sample, '
                        'so this decouples the force cadence from the '
                        '1.25-t.u. field cadence that aliased C_D.')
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

    # ---- Hou-Li state filter (env-gated; default OFF = bit-identical) ---- #
    houli = None
    if os.environ.get('NR_HOULI', '0') == '1':
        from houli import HouLi
        houli = HouLi(N, dev)
        print(houli.banner(), flush=True)

    # ---- closure arm ----------------------------------------------------- #
    # ONE injection path: the rig's existing source hook (the same wrapper
    # pattern nr_nn_run.py uses), never a second RHS route.
    smag = None
    smag_cert = None
    if args.arm == 'smag':
        from smagorinsky import Smagorinsky, certify as smag_certify
        if args.cs is None:
            raise SystemExit(
                '[ref] --arm smag REQUIRES --cs. There is no default C_s '
                'and none will be invented; the coefficient is a '
                'scientific choice.')
        d_les = float(np.squeeze(C.z['_delta_les']))
        scale = float(np.squeeze(C.z['_scale']))
        dx_c = float(solver.grid.Lx) / N
        # Delta = delta_les * scale * dx_fine == delta_les * dx_coarse:
        # the SAME sigma2 leg refilter_specg builds the LES Gaussian from.
        assert abs(d_les * scale * (float(solver.grid.Lx) / (N * scale))
                   - d_les * dx_c) < 1e-12
        smag = Smagorinsky(N, dev, solver.grid.ftype,
                           solver.derivative.inv_laplacian,
                           float(solver.grid.Lx), float(solver.grid.Ly),
                           dx_c, d_les, args.cs)
        print(f'[ref] Smagorinsky arm: C_s={args.cs:g} delta_les={d_les:g} '
              f'dx_coarse={dx_c:.6f} Delta={smag.Delta:.6f} '
              f'(C_s*Delta)^2={smag.cd2:.6e}; Pi dealias='
              f'{not args.no_smag_dealias}', flush=True)

    U_nom = OmegaConf.select(C.cfg, 'qg.bc.inlet_velocity', default=None)
    assert U_nom is not None, (
        'qg.bc.inlet_velocity missing from this member config -- T_shed '
        'cannot be formed and will NOT be fabricated')
    U_nom = float(U_nom)
    T_shed = C.D / (0.21 * U_nom)
    T_shed_source = 'D / (0.21 * qg.bc.inlet_velocity) [NOMINAL U]'
    T_shed_window = None

    times = C.times
    dtf = float(times[1] - times[0])
    assert np.allclose(np.diff(times), dtf, rtol=0, atol=1e-9), \
        'stored frame cadence is not uniform'
    stride = int(round(dtf / dt))
    assert abs(stride * dt - dtf) < 1e-12, \
        f'frame cadence {dtf} is not an integer number of steps'

    if args.t_start is not None:
        # PINNED start (modulated members: the window must contain the
        # inflow ramp, which the ANCHOR_T=45 search would never pick).
        i0 = int(np.argmin(np.abs(times - args.t_start)))
        assert abs(times[i0] - args.t_start) < 1e-6, (
            f'--t-start {args.t_start} is not a stored frame of this '
            f'product (nearest is {times[i0]}); the IC IS a stored frame '
            f'and will not be interpolated')
        t_start = float(times[i0])
        # \bar{T}_shed (Sanaa ruling 2026-08-07): ONE averaged shedding
        # period, shared with the ORCD lockstep rig through the SAME
        # nr_common helper on the SAME member files. Computed AFTER
        # t_start is known and BEFORE periods, since the horizon is
        # counted in this unit. Default OFF = bit-identical legacy.
        if os.environ.get('NR_TSHED_MEAN', '0') == '1':
            from nr_common import mean_shed_period
            T_shed_window = (t_start, float(times[-1]))
            T_shed = mean_shed_period(C.t_tab, C.U_tab, C.D, *T_shed_window)
            T_shed_source = ('MEAN of D/(0.21 U(t)) over [t_start, '
                             'product record end] -- \\bar{T}_shed, shared '
                             'with the ORCD lockstep rig (nr_common.'
                             'mean_shed_period, one definition, both hosts)')
            print(f'[ref] \\bar(T)_shed={T_shed:.6f} over '
                  f'[{T_shed_window[0]:.4f}, {T_shed_window[1]:.4f}]; '
                  f'nominal-U value would be '
                  f'{C.D / (0.21 * U_nom):.6f}', flush=True)
        p_max = float(np.floor((float(times[-1]) - t_start) / T_shed))
        assert p_max >= 1, (
            f'record [{t_start}, {times[-1]}] holds less than one '
            f'{T_shed:.4f} period -- refusing')
        periods = min(float(args.periods), p_max)
        reduced = bool(periods < float(args.periods))
    else:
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
    # fieldrec.FieldRecorder is THE field recorder (shared with
    # nr_nn_run.py); the schema it writes is byte-for-byte the one the
    # already-completed reference fleet wrote.
    # PHASE-LOCKED field dumps (Sanaa ruling 2026-08-07). CONVENTIONS 3b/8
    # draws every field panel at 3 T_shed after the start of the averaging
    # window, and "nearest stored dump" is +-save_every/2 = 0.63 t here --
    # 0.29 \bar{T}_shed, so two rigs sharing the unit would still draw
    # DIFFERENT times. These land a frame on the phase EXACTLY, using the
    # identical expression the ORCD lockstep rig uses (same t_start, same
    # dt, same T_shed => same step index => directly comparable panels).
    # Strictly additive: the periodic dumps are untouched and the
    # trajectory is not affected at all.
    t0_stats = t_start + T_shed              # 1-period transient, as ORCD
    SNAP_PHASES = (0, 0.25, 0.5, 0.75, 1, 2, 3)
    phase_steps = sorted({int(round((t0_stats + p * T_shed - t_start) / dt))
                          for p in SNAP_PHASES} - {0})
    phase_steps = [s for s in phase_steps if 0 < s <= n_steps]
    print(f'[ref] phase-locked dumps at steps {phase_steps} '
          f'(t = ' + ', '.join(f'{t_start + s * dt:.4f}' for s in phase_steps)
          + f'); t0_stats={t0_stats:.4f} = t_start + 1 T_shed', flush=True)

    from fieldrec import FieldRecorder
    n_dump = n_steps // args.save_every + 1 + len(phase_steps)
    frec = FieldRecorder(out, N, n_dump, args.save_every, dt, float(
        solver.grid.Lx), C.valid, C.chi_obs, C.chi_sp, args.arm,
        has_Pi=(smag is not None),
        C_s=(None if smag is None else smag.C_s))

    # ---- dense force accumulator (Sanaa 2026-08-10) ---------------------- #
    # OFF by default; when ON it only READS the state, so the trajectory is
    # unchanged (verified by re-running an arm dense and comparing the
    # field dumps on the steps the two records share).
    facc = None
    if args.force_every > 0:
        from nr_force_acc import ForceAccumulator
        from omegaconf import OmegaConf as _OC2
        # eta of THIS run: the EFFECTIVE penalty (nr_common may rescale it
        # by dt_divisor) times THIS run's dt. Recorded at source so no
        # consumer ever rebuilds it from the member config (L002/L011).
        _pen_eff = float(_OC2.select(C.cfg, 'qg.pde.penalty'))
        _eta = _pen_eff * dt
        _dx = float(solver.grid.Lx) / N
        facc = ForceAccumulator(out, C.chi_obs, _dx * _dx, _eta, _pen_eff,
                                dt, args.force_every).to(dev)
        print(f'[ref] force accumulator ON: every {args.force_every} steps '
              f'(dt_rec={args.force_every * dt:.6g} = '
              f'{T_shed / (args.force_every * dt):.1f} samples/T_shed), '
              f'eta={_eta:.6e} (penalty_eff={_pen_eff:g} x dt={dt:g}), '
              f'dA={_dx * _dx:.6e}', flush=True)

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

    def pi_of(qh):
        """The injected Smagorinsky source, spectral. Dealiased like a
        source (L007: the rig's no-mask ruling is JACOBIAN-only; Pi_smag
        is a nonlinear non-Jacobian product and keeps the coarse mask)."""
        z = smag(qh)
        if not args.no_smag_dealias:
            z = solver.derivative.dealias(z)
        return z

    def dump_fields(it, t, qh):
        frec.dump(it, t, qh, solver.derivative, to_physical, puv, valid_t,
                  C.U_of(t),
                  (to_physical(pi_of(qh))[0] if smag is not None else None))

    # ---- integrate ------------------------------------------------------- #
    solver.operator.source = C._base_source          # arm 'none': base only
    ab = AB(2)
    import qg.solver.qg as qgmod
    om0 = np.asarray(C.om_bar[i0], dtype=np.float64)
    st = C.make_state(om0, t_start)
    st.update_uv()

    if smag is not None:
        _base = C._base_source

        def src_smag(stt):
            return _base(stt) + pi_of(stt.qh)

        solver.operator.source = src_smag
        # STANDING GUARD (the 2026-08-06 lesson: a redeploy once dropped
        # the wrapper and every closure arm silently integrated the
        # baseline while still RECORDING a Pi). Prove on the live solver
        # object that the closure reaches the source.
        _s0 = _base(st)
        _s1 = solver.operator.source(st)
        _pi0 = pi_of(st.qh)
        _d = float((_s1 - _s0 - _pi0).abs().max())
        _m = float(_pi0.abs().max())
        # RELATIVE tolerance, not exact zero: _pi0 is a SECOND evaluation of
        # the same operator and cuFFT/reduction ordering is not bitwise
        # reproducible run-to-run (observed 2.8e-16 on a |Pi| ~ 1e2 field,
        # which is roundoff, not a wiring fault). A dropped wrapper gives
        # residual == |Pi|, i.e. rel == 1, so the tight relative gate still
        # catches the failure it exists for.
        _rel = _d / max(_m, 1e-300)
        assert _rel < 1e-10, (
            f'INJECTION NOT WIRED: source-base-Pi residual {_d:.3e} '
            f'(rel {_rel:.3e}, |Pi|max {_m:.3e}). Refusing to run.')
        assert (_m > 0.0) if smag.C_s > 0 else (_m == 0.0), (
            f'|Pi|max {_m:.3e} inconsistent with C_s={smag.C_s:g}')
        print(f'[ref] smag injection guard PASSED: |Pi|max={_m:.6e}, '
              f'source-base-Pi residual={_d:.1e} (rel {_rel:.1e})',
              flush=True)
        smag_cert = smag_certify(smag, st.qh)
        print('[ref] smag certify: ' + json.dumps(smag_cert), flush=True)

    last_clean = (to_physical(st.qh)[0].cpu().numpy().astype(np.float32),
                  t_start, 0)
    dump_fields(0, t_start, st.qh)
    if facc is not None:
        # step 0 IS the restart IC: the state the arm was restarted from,
        # before its Brinkman penalisation has acted on the body. It is
        # RECORDED (a record is not a plot) and flagged `is_restart_ic` in
        # the meta so the extractor can drop it explicitly rather than a
        # reader having to notice a 72-123x outlier. See nr_ref_run meta.
        facc.sample(0, t_start, st.qh, solver.derivative, to_physical, puv,
                    C.U_of(t_start))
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
        if houli is not None:
            houli.apply_(st)          # coarse state only, never the truth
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

        # --- dense force sample --------------------------------------------
        if facc is not None and facc.due(it + 1):
            facc.sample(it + 1, t_np1, st.qh, solver.derivative,
                        to_physical, puv, C.U_of(t_np1))

        # --- field dump ----------------------------------------------------
        if (it + 1) % args.save_every == 0 or (it + 1) in phase_steps:
            dump_fields(it + 1, t_np1, st.qh)
            if frec.n % 20 == 0:
                frec.write()

    scsv.close(); mcsv.close()
    if facc is not None:
        facc.close()
        print(f'[ref] force accumulator: {facc.n} samples -> {facc.path}',
              flush=True)
    n_d = frec.write()

    # ---- scalars-only NaN scan (the postprocessing gate, L018) ----------- #
    sc = np.genfromtxt(out / 'scalars.csv', delimiter=',', names=True)
    cols = ['Z_spec_fullframe', 'E_spec_fullframe', 'om_absmax_fullframe']
    finite = bool(all(np.isfinite(np.atleast_1d(sc[c])).all() for c in cols))
    fields_finite = bool(all(np.isfinite(v[:n_d]).all() for v in frec.F.values()))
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
        periods_reduced=reduced, periods_asked=args.periods,
        jacobian_dealiased=bool(C.dealias_jac),
        houli=(houli is not None),
        C_s=(None if smag is None else smag.C_s))
    (out / 'status.json').write_text(json.dumps(status, indent=1))

    meta = dict(
        member=str(member), arm=args.arm, product=args.product,
        product_sha256=sha256_file(member / args.product),
        N=N, dt=dt, L=L_dom, D=C.D, xc=C.xc, U_nominal=U_nom,
        T_shed=T_shed, T_shed_formula=T_shed_source,
        T_shed_source=T_shed_source, T_shed_mean_window=T_shed_window,
        T_shed_nominal_U=float(C.D / (0.21 * U_nom)),
        U_at_t_start=float(C.U_of(t_start)),
        t0_stats=t0_stats, snap_phases=list(SNAP_PHASES),
        phase_dump_steps=phase_steps,
        phase_dump_times=[t_start + s * dt for s in phase_steps],
        t_start_pinned=(args.t_start is not None),
        t_floor=args.t_floor, anchor_t=ANCHOR_T,
        t_start=t_start, frame_index_start=i0, frame_dt=dtf, stride=stride,
        n_steps=n_steps, t_end=t_end, periods=periods,
        periods_asked=args.periods, periods_reduced=reduced,
        record_end=float(times[-1]), n_truth_frames=n_truth,
        truth_periods_covered=n_truth * dtf / T_shed,
        save_every_steps=args.save_every, n_field_dumps=n_d,
        force_every_steps=args.force_every,
        force_record=(None if facc is None else dict(
            file='forces.csv', n_samples=facc.n,
            dt_record=args.force_every * dt,
            samples_per_T_shed=T_shed / (args.force_every * dt),
            eta=facc.eta, dA=facc.dA, meta=facc.meta,
            first_row_is_restart_ic=True,
            restart_ic_note=(
                'row step=0 is the state the arm was RESTARTED FROM, before '
                'its own Brinkman penalisation has acted on the body: its '
                'body integral runs 72-123x the record median and it is '
                'bit-identical between the no-model and Smagorinsky arms, '
                'which is only possible because neither closure has acted '
                'on it yet. It is RECORDED here and EXCLUDED by the '
                'extractor before the dI/dt finite difference is taken -- '
                'excluding it afterwards leaves the second sample poisoned '
                'through the centred difference.'))),
        fields=frec.keys, has_Pi=(smag is not None),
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
                f'({"DEALIASED" if C.dealias_jac else "unmasked"}) '
                "- U(t)*ikx*qh; every parameter from this member's own "
                'config.yaml + product'),
        jacobian_dealiased=bool(C.dealias_jac),
        houli=(None if houli is None else dict(
            enabled=True, alpha=houli.ALPHA, p=houli.P, k_max_index=houli.k_max,
            rho_at={f'{f:.2f}Nyq': houli.rho_at(f)
                    for f in (0.78, 0.85, 0.94, 1.0)},
            applied='coarse state, qh*=rho after every step, then update_uv',
            never='fine / truth fields are NOT filtered')),
        reference_role=(
            'PRIMARY reference (Sanaa ruling 2026-08-06): the Jacobian '
            'carries the coarse 2/3 dealias mask. Rationale -- with no Pi '
            'to cancel it, the UNMASKED j32 leaves the grid scale with no '
            'sink and coarse enstrophy piles up ~5 decades (measured: '
            'FPC-const Z_valid 0.92 -> 1.15e5), so an unmasked no-model '
            'run measures a NUMERICAL artifact rather than the absence of '
            'a closure, and every closure arm would be credited with '
            'curing something it never addressed. Band-limiting also '
            'matches the sgsonly arm, whose total-source Jacobian is the '
            'band-limited G[J_fine]: the two then differ in the CLOSURE '
            'only. The unmasked companion run (NR_ref_none/) is KEPT as '
            'the record of what the ruled convention does with no closure; '
            'the pair is itself a result.'
            if C.dealias_jac else
            'SECONDARY / companion record: the ruled Jacobian-unmasked '
            'convention with NO closure. Aliasing-unstable (enstrophy '
            'saturates ~5 decades high within <1 shedding period) and NOT '
            'the baseline for closure comparisons -- use the dealiased '
            'primary in NR_ref_none_jacdealias/.'),
        smagorinsky=(None if smag is None else dict(
            C_s=smag.C_s, delta_les=smag.delta_les,
            dx_coarse=smag.dx_coarse, Delta=smag.Delta,
            cd2=smag.cd2, pi_dealiased=(not args.no_smag_dealias),
            certify=smag_cert,
            model=('2D strain-rate Smagorinsky nu_t=(C_s*Delta)^2|S|, '
                   'Pi=curl(div(2 nu_t S)); Delta from the product\'s own '
                   '_delta_les*_scale*dx_fine (= 1.5 coarse cells). Leith '
                   'is the 2D-native alternative and is NOT implemented.'))),
        guard=dict(rule='L018', scalar_every=SCALAR_EVERY,
                   full_check_every=FULL_CHECK,
                   max_steps_to_detection=FULL_CHECK),
        code_sha=os.environ.get('NR_CODE_SHA', 'unset'),
        metric_version=M.METRIC_VERSION,
        hashes={p: sha256_file(HERE / p) for p in
                ('nr_ref_run.py', 'nr_common.py', 'jacobian32.py',
                 'metrics.py', 'refilter_specg.py', 'smagorinsky.py',
                 'houli.py', 'nr_force_acc.py')})
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(f'[ref] DONE gate={status["gate"]} steps={status["n_steps_done"]}'
          f'/{n_steps} dumps={n_d} wall={time.time() - t_wall:.0f}s -> {out}',
          flush=True)
    if poisoned is not None:
        sys.exit(3)


if __name__ == '__main__':
    main()
