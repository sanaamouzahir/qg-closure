"""nr_nn_run.py -- NN-ARM (and no-model baseline) a-posteriori rollout on the
CERTIFIED new-system rig (Sanaa overnight program 2026-08-05/06, rollout agent).

Sibling of nr_perfect_run.py. Same coarse construction (nr_common.CoarseRollout:
source = dealias(BC + Brinkman_gmask) + J32(unmasked) - U(t) ikx qh), same
recorder (S1-S28), same conventions -- only the CLOSURE SOURCE differs:

  arm = 'nn'   : Pi comes from the trained CNN through the PRODUCTION forcing
                 path (closure_forcing.ClosureForcing, mode nn_closure,
                 chain='none' -> raw prediction, valid-masked D2). The input
                 channel build is NOT re-implemented here (L004/L011).
  arm = 'none' : no closure at all -- the mandatory baseline. A closure result
                 without its baseline is uninterpretable.

INJECTION CONVENTION ('case 1', Sanaa order): the model's spectral Pi is
  (i)  dealiased LIKE A SOURCE   -> solver_c.derivative.dealias(pih.clone())
  (ii) radial |k| < K_CUT (mode-index, default 5) zeroed,
before being added to the source INSIDE the wrapped source() so it rides the
explicit AB2 group exactly like the nonlinear term.
  * dealias placement (L007): the rig's no-mask ruling covers JACOBIAN-LIKE
    quantities only (J32); BC/Brinkman keep the coarse dealias inside
    nr_common._base_source, and the NN output -- not a Jacobian -- is
    dealiased as instructed. This deliberately differs from
    tandem_true_closure's `assert not args.nn_dealias` under --jac32, which
    was written when case1 (dealias) and case2 (jac32) were ALTERNATIVE
    treatments of the SAME object; here they treat different objects.
    Verified at step 0: |coef| sum above k_dealias == 0 after the mask.
  * index-k is legitimate here (L019): the k<5 cut and the dealias mask are
    INDEX-DEFINED conventions, not comparisons against a physical constant.

TRUTH (L004, and the pairing warning): truth is the STORED product
  DNS_LES_s8_specg_jac32_dl15.npz -- omega_bar for the state and pi_ff for
  Pi_truth -- consumed through the TRAINING pipeline's own loader
  (dataset_piff.RunData, so target_lowk_boxcut and every other target
  transform are applied by the same code that trained the model). The
  injected full-RHS residual of the R-arm is a DIFFERENT OBJECT (it carries
  the Brinkman + sponge commutator, ~500x in norm) and is never paired with
  the model's Pi here.
  No fine solver runs: the stats cadence is locked to the stored-frame
  cadence, so every comparison frame is an EXACT stored truth frame (no
  interpolation, no registration slop).

STATE-STALENESS GUARD (the failure-protocol item): in the deployed solver
vintage `_state` has NO lazy sync -- ph/uh/vh are plain attributes refreshed
only by update_uv(), and the BC patch MUTATES state.uh in place
(uh[...,0,0] = inlet_velocity, bc.py) whenever the source patches run. The
model's u* channel is (u_rot + U)/U built as u/U + 1.0 from a ROTATIONAL
state, so the forcing is evaluated at the TOP of the step with an explicit
state.update_uv() first: uh is guaranteed rotational and consistent with qh
at the moment the inputs are built. Certified per run by --certify-frame
(channel-by-channel against the dataset's own arrays).

Population (L001/L013): metrics/spectra use the RIG valid mask (nr_common:
chi_obs_bar <= 0.5 & chi_sponge_bar <= 1e-2, no upstream cut) -- the same
population as NR_perfect_long, so the arms are directly comparable. The
INJECTION is zeroed outside the TRAINING valid mask (RunData.valid, which
additionally excludes the manifest sponge strips and x < x_c - 1.5 D):
the model is untrained there. Both masks are stored in stats.npz.
Spectra are valid-zeroed before the FFT (windowing convention stated; the
none-arm is the leakage control).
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
from nr_common import CoarseRollout, make_state_direct, sha256_file

PROBE_EVERY = 2                # arm-side probe cadence (steps)
HIST_SUB_EVERY = 50            # S8: every 50th stats frame
SUB_N = 20000
SUB_SEED = 7
REGION_XD = (-1.5, 1.5, 6.0)
K_CUT_DEFAULT = 5.0


def signed_log_edges():
    """S7 pre-registered bins: +-logspace(-6,1,60) + zero bin."""
    pos = np.logspace(-6, 1, 60)
    return np.concatenate([-pos[::-1], [0.0], pos])


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--member', required=True)
    p.add_argument('--arm', required=True, choices=['nn', 'none', 'true'],
                   help="'true' = inject the STORED target itself through the "
                        "same path and the same case-1 conditioning: the "
                        "control that separates 'the model is wrong off "
                        "manifold' from 'this closure object cannot steer "
                        "this rig'. Never omit it before blaming the model.")
    p.add_argument('--pi-sign', type=float, default=1.0,
                   help='diagnostic: multiply the injected Pi by this. -1 '
                        'is the sign-inversion control.')
    p.add_argument('--ckpt', default=None,
                   help='bare CNN checkpoint (v4-NR best.pt). Required for '
                        'arm=nn; also used by arm=none to build the SAME '
                        'RunData target path (L004 parity across arms).')
    p.add_argument('--product', default='DNS_LES_s8_specg_jac32_dl15.npz')
    p.add_argument('--t-start', type=float, required=True)
    p.add_argument('--periods', type=float, default=20.0)
    p.add_argument('--k-cut', type=float, default=K_CUT_DEFAULT)
    p.add_argument('--no-inject-dealias', action='store_true',
                   help='diagnostic only: skip the case-1 source dealias')
    p.add_argument('--out', required=True, help='output dir name under member')
    p.add_argument('--transient-periods', type=float, default=1.0)
    p.add_argument('--fine-probe', type=int, default=0,
                   help='forensics: every N steps append a row to '
                        'fine_probe.csv with the state and injection rms, '
                        'the state band content, and (arm=nn) the model '
                        'evaluated on the DEALIASED state -- the test of '
                        'whether grid-scale band content in the state (which '
                        'the filtered-truth training data never carries) is '
                        'what drives the output inflation. 2 extra CNN '
                        'forwards per sample: short diagnostic runs only.')
    p.add_argument('--dt-divisor', type=int, default=1,
                   help='integer refinement of the time step. Divides dt AND '
                        'multiplies penalty/sponge by the same factor, which '
                        'is what actually moves the explicit stability '
                        'margin -- dt alone does not (see nr_common).')
    p.add_argument('--jac-dealias', action='store_true',
                   help="diagnostic: apply the coarse dealias to the J32 "
                        "Jacobian too, i.e. drop the rig's Jacobian-only "
                        "no-mask ruling. Tests whether the unmasked padded "
                        "Jacobian is what destabilises a coarse run. "
                        "Routed through CoarseRollout(dealias_jac=...) so "
                        "there is ONE implementation, in nr_common, and the "
                        "banner in the log proves which convention ran.")
    p.add_argument('--pi-alpha', type=float, default=1.0,
                   help='under-relaxation factor on the injected Pi.')
    p.add_argument('--y-clamp', type=float, default=None,
                   help='diagnostic arm: clamp the model STANDARDIZED output '
                        '|y_std| <= this before sigma_loc. Frozen training '
                        'statistics only -- never looks at truth.')
    p.add_argument('--certify-frame', action='store_true',
                   help='input-parity gate only, no rollout')
    p.add_argument('--save-every', type=int, default=5000,
                   help='fixed-step FIELD DUMP cadence (solver steps), '
                        'written through the shared fieldrec.FieldRecorder '
                        'so this arm stores exactly what the reference '
                        'fleet stores (omega,u,v,psi[,Pi] + t/step/U_inf/'
                        'Z_valid/E_valid + masks). 0 disables.')
    return p.parse_args()


def main():
    args = parse_args()
    member = Path(args.member)
    out = member / args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_default_dtype(torch.float64)
    assert torch.cuda.is_available(), 'rollout needs the GPU'
    dev = 'cuda'
    if args.arm == 'nn':
        assert args.ckpt, 'arm=nn needs --ckpt'

    C = CoarseRollout(member, args.product, device=dev, with_U=True,
                      dt_divisor=args.dt_divisor,
                      dealias_jac=(True if args.jac_dealias else None))
    solver_c, dt, N = C.solver, C.dt, C.N

    # Hou-Li coarse-state filter (env-gated; default OFF = the existing
    # path bit-identical). ONE implementation, houli.py, shared with
    # nr_ref_run.py. Applied to the COARSE arm state only -- never to the
    # stored truth frames, which are the reference we measure against.
    houli = None
    if os.environ.get('NR_HOULI', '0') == '1':
        from houli import HouLi
        houli = HouLi(N, dev)
        print(houli.banner(), flush=True)
    import qg.solver.qg as qgmod
    from qg.solver.integrator.imex import AB
    from qg.solver.opt.basis import to_physical, to_spectral, puv
    import metrics as M
    from closure_forcing import ClosureForcing
    from dataset_piff import RunData

    # ---- truth frames (stored product) --------------------------------- #
    times = C.times
    i0 = int(np.argmin(np.abs(times - args.t_start)))
    assert abs(times[i0] - args.t_start) < 1e-9, (
        f't_start {args.t_start} is not a stored frame time '
        f'(nearest {times[i0]}) -- refusing: the whole registration '
        f'convention depends on it')
    dtf = float(times[1] - times[0])
    assert np.allclose(np.diff(times), dtf, rtol=0, atol=1e-9), \
        'stored frame cadence is not uniform'
    stride = int(round(dtf / dt))
    assert abs(stride * dt - dtf) < 1e-12, (
        f'frame cadence {dtf} is not an integer number of steps '
        f'({dtf / dt})')
    t_start = float(times[i0])

    Uv = C.U_of(t_start)
    D_ob = C.D
    T_shed = D_ob / (0.21 * Uv)
    n_frames_want = int(np.floor(args.periods * T_shed / dtf))
    n_frames = min(n_frames_want, len(times) - 1 - i0)
    assert n_frames >= 2, 'not enough stored truth frames after t_start'
    n_steps = n_frames * stride
    t0_stats = t_start + args.transient_periods * T_shed
    print(f'[nn-run] arm={args.arm} T_shed={T_shed:.4f} dt={dt:g} '
          f'frame_dt={dtf:g} stride={stride} frames={n_frames} '
          f'steps={n_steps} t={t_start:.3f}->{t_start + n_steps * dt:.3f} '
          f'({n_frames * dtf / T_shed:.2f} periods; asked '
          f'{args.periods}) t0_stats={t0_stats:.3f}', flush=True)
    if n_frames < n_frames_want:
        print(f'[nn-run] WARN truncated to the stored record: '
              f'{n_frames}/{n_frames_want} frames', flush=True)

    # ---- closure source ------------------------------------------------- #
    forcing = None
    conf = None
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
        conf = ck['conf']
    if args.arm in ('nn', 'true'):
        mode = 'nn_closure' if args.arm == 'nn' else 'true_closure'
        forcing = ClosureForcing(mode, str(member), ckpt_path=args.ckpt,
                                 device=dev, chain='none',
                                 to_physical=to_physical,
                                 to_spectral=to_spectral, gp=False,
                                 y_clamp=args.y_clamp)
        rd = forcing.r
    if args.arm == 'nn':
        # the model spec: 7 channels, NO lap plane
        assert not forcing.model.use_lap_input, (
            'v4-NR spec is 7 channels with NO lap -- this ckpt wants a lap '
            'plane; input parity would be violated')
        n_ch_expect = (4 + int(forcing.model.use_lap_input)
                       + int(getattr(forcing.model, 'use_psi_input', False))
                       + 2 * int(bool(conf['model'].get('use_region_input',
                                                        False))))
        assert n_ch_expect == int(conf['model']['in_channels']), (
            f'channel bookkeeping {n_ch_expect} != conf in_channels '
            f'{conf["model"]["in_channels"]}')
        print(f'[nn-run] ClosureForcing ready: in_channels='
              f'{conf["model"]["in_channels"]} lap={forcing.model.use_lap_input}'
              f' psi={forcing.model.use_psi_input} chain={forcing.chain} '
              f'dealias_correct_pi='
              f'{conf["data"].get("dealias_correct_pi")}', flush=True)
    if args.arm == 'none':
        rd = RunData(str(member), conf)
        print('[nn-run] arm=none: no closure injected (baseline); RunData '
              'built with the SAME conf so the truth target path is '
              'identical across arms', flush=True)
    assert rd.pi.shape[0] == len(times), 'target/time axis mismatch'

    inj_valid = rd.valid                          # training population
    inj_valid_t = torch.from_numpy(inj_valid).to('cuda')
    print(f'[nn-run] populations: metric/rig valid {int(C.valid.sum())} px, '
          f'injection/training valid {int(inj_valid.sum())} px, '
          f'training \\ rig = {int((inj_valid & ~C.valid).sum())} px '
          f'(expected 0)', flush=True)

    # ---- injection wiring ------------------------------------------------ #
    ab_c = AB(2)
    pih = {'v': None}
    base = C._base_source

    # RESTORED 2026-08-06: the conditioned closure in pih['v'] must enter
    # the TIME STEPPING, not just the diagnostics. Without this wrapper
    # arm=true / arm=nn integrate the arm=none trajectory bit-identically
    # (verified: 34/34 state columns, 220/220 rows, max rel diff 0.0).
    # pih['v'] is None on arm=none => baseline unchanged.
    def src_inject(st):
        out = base(st)
        v = pih['v']
        if v is not None:
            out = out + v
        return out

    solver_c.operator.source = src_inject
    print('[nn-run] injection wiring ACTIVE: source = base + pi_inj '
          '(pi_inj=None on arm=none)', flush=True)

    iy = np.fft.fftfreq(N) * N
    ix = np.fft.rfftfreq(N) * N
    km_idx = np.sqrt(iy[:, None] ** 2 + ix[None, :] ** 2)
    kmag_t = torch.from_numpy(km_idx).to(dev)
    keep_k = (kmag_t >= args.k_cut)

    # LOW-WAVENUMBER WITHHOLDING (env NR_SGS_KMIN_PHYS, default OFF ->
    # bit-identical). Below k_phys_min the coarse operator owns the source
    # outright; at and above it, source = N_coarse + Pi_NN as before.
    # Implemented by EXTENDING the existing keep_k mask -- one mechanism,
    # not a second. (Zeroing Pi below the cut and "replacing the sum's
    # content below the cut with N_coarse's" are identical: both legs are
    # linear and the mask is diagonal.)
    # L019: the threshold is PHYSICAL, converted with the solver's own L.
    L_grid = float(solver_c.grid.Lx)
    kmin_phys = float(os.environ.get('NR_SGS_KMIN_PHYS', '0') or 0.0)
    if kmin_phys > 0:
        k_phys_grid = kmag_t * (2.0 * np.pi / L_grid)
        low = (k_phys_grid < kmin_phys)
        keep_k = keep_k & (~low)
        ring = kmin_phys * L_grid / (2.0 * np.pi)
        frac = float(low.double().mean())
        print(f'[sgs-kmin] withholding Pi_NN below k_phys={kmin_phys:g} '
              f'(= ring index {ring:.2f} at L={L_grid:.6f}); '
              f'{frac * 100:.3f}% of rfft2 spectral cells withheld '
              f'({int(low.sum())}/{low.numel()}); the coarse operator owns '
              f'the source there', flush=True)
    ones = torch.ones((1, N, N // 2 + 1), dtype=torch.complex128, device=dev)
    kept = solver_c.derivative.dealias(ones.clone())[0].abs() > 0.5
    k_dealias_idx = float(km_idx[kept.cpu().numpy()].max())

    def condition_pi(ph_):
        """case-1 injection conditioning; returns (injected, raw)."""
        raw = ph_
        z = raw.clone()
        if not args.no_inject_dealias:
            z = solver_c.derivative.dealias(z)
        z = z * keep_k * args.pi_sign * args.pi_alpha
        return z, raw

    # ---- IC: the stored (new-filter) truth frame ------------------------- #
    om0 = np.asarray(C.om_bar[i0], dtype=np.float64)
    st_c = C.make_state(om0, t_start)
    st_c.update_uv()                       # staleness guard (see docstring)

    # STANDING GUARD (2026-08-06, after a redeploy silently dropped the
    # wrapper above and every closure arm integrated the baseline while
    # still RECORDING a Pi): prove at startup, on the live solver object,
    # that an injected Pi actually reaches the source. A no-op closure that
    # still writes plausible diagnostics is the worst failure mode there
    # is -- it cannot be caught by reading the outputs.
    if args.arm != 'none':
        _probe_v = torch.zeros_like(st_c.qh)
        _probe_v[0, 1, 1] = 1.234e-3 + 0j
        _s0 = solver_c.operator.source(st_c)
        pih['v'] = _probe_v
        _s1 = solver_c.operator.source(st_c)
        pih['v'] = None
        _delta = float((_s1 - _s0).abs().max())
        assert abs(_delta - 1.234e-3) < 1e-12, (
            f'INJECTION IS NOT WIRED: adding a known Pi changed the solver '
            f'source by {_delta:.3e}, expected 1.234e-03. arm={args.arm} '
            f'would integrate the arm=none trajectory while still recording '
            f'a Pi. Refusing to run.')
        print(f'[nn-run] injection guard PASSED: a probe Pi of 1.234e-03 '
              f'moves solver.operator.source by {_delta:.6e}', flush=True)

    def truth_state(idx):
        qh = to_spectral(torch.from_numpy(
            np.ascontiguousarray(np.asarray(C.om_bar[idx], np.float64)))[None]
            .to(dev))
        return qh

    # ---- certification frame: input parity vs the dataset's own arrays --- #
    if args.certify_frame:
        assert forcing is not None, '--certify-frame needs arm=nn'
        st_c.update_uv()
        x, lap, ps, rg, sc, zt, zd, U, om = forcing._build_inputs(st_c, t_start)
        ref_om = rd.omega[i0].astype(np.float64) * (rd.D / U)
        ref_u = rd.u[i0].astype(np.float64) / U
        ref_v = rd.v[i0].astype(np.float64) / U
        ref_ps = rd.psi[i0].astype(np.float64) / (U * rd.D)
        got = {'omega*': x[0, 0].double().cpu().numpy(),
               'u*': x[0, 1].double().cpu().numpy(),
               'v*': x[0, 2].double().cpu().numpy(),
               'psi*': ps[0].double().cpu().numpy()}
        ref = {'omega*': ref_om, 'u*': ref_u, 'v*': ref_v, 'psi*': ref_ps}
        cert = {}
        for k in got:
            d = np.abs(got[k] - ref[k])
            sc_ = max(float(np.abs(ref[k]).max()), 1e-300)
            cert[k] = {'max_abs_diff': float(d.max()),
                       'max_rel': float(d.max() / sc_),
                       'max_abs_diff_valid': float(d[C.valid].max()),
                       'ref_absmax': sc_}
        cert['sdf*'] = {'max_abs_diff': float(np.abs(
            x[0, 3].double().cpu().numpy() - rd.sdf_star).max())}
        cert['note'] = ('reference = the dataset arrays scaled exactly as '
                        'dataset_piff.crop does; u* includes the +1 free '
                        'stream (state velocity is rotational)')
        cert['verdict'] = 'PASS' if all(
            v.get('max_rel', v.get('max_abs_diff', 1)) < 1e-6
            for k, v in cert.items() if isinstance(v, dict)) else 'FAIL'
        (out / 'certify_frame.json').write_text(json.dumps(cert, indent=1))
        print('[certify-frame] ' + json.dumps(cert, indent=1), flush=True)
        return

    # ---- recorder machinery (ported from nr_perfect_run, S1-S28) --------- #
    w2 = np.ones((N, N // 2 + 1)); w2[:, 1:] = 2.0; w2[:, -1] = 1.0
    w2_t = torch.from_numpy(w2).to(dev)
    kint = torch.from_numpy(np.rint(km_idx).astype(np.int64)).to(dev)
    nk = int(kint.max()) + 1
    kflat = kint.reshape(-1)
    shell_count = np.bincount(kint.cpu().numpy().ravel(), minlength=nk)[:nk]
    L_dom = float(solver_c.grid.Lx)
    k_phys_shell = np.arange(nk) * 2.0 * np.pi / L_dom

    def shellsum(x2d):
        return torch.bincount(kflat, (x2d * w2_t).reshape(-1),
                              minlength=nk)[:nk].cpu().numpy()

    valid_t = C.valid_t
    vmask_t = torch.from_numpy(C.valid.astype(np.float64)).to(dev)
    tap = torch.from_numpy(M.taper_window(
        C.valid, M.taper_width_cells(C.D, L_dom / N))).to(dev)
    taper_w2 = float((tap ** 2).mean())
    bmasks = M.band_masks(N, dev, M.k_dealias_of(solver_c.derivative, N, dev))

    x1d = np.arange(N) * L_dom / N
    xd = (x1d - C.xc) / D_ob
    reg_of_col = np.where(np.abs(xd) <= REGION_XD[1], 0,
                          np.where((xd > REGION_XD[1]) & (xd <= REGION_XD[2]),
                                   1, 2))
    region_map = np.broadcast_to(reg_of_col[None, :], (N, N)).copy()

    yy = np.arange(N) * L_dom / N
    ob = C.chi_obs > 0.5
    yc = float(np.mgrid[0:N, 0:N][0][ob].mean()) * (L_dom / N)
    probe_spec = [(1, 0), (2, 0), (3, 0), (5, 0), (8, 0),
                  (1, 1), (1, -1), (3, 1), (3, -1), (5, 1.5), (5, -1.5),
                  (-1.4, 0), (8, 4)]
    probes, probes_dropped = [], []
    for (pxD, pyD) in probe_spec:
        px = C.xc + pxD * D_ob; py = yc + pyD * D_ob
        ixp = int(np.argmin(np.abs(x1d - px)))
        iyp = int(np.argmin(np.abs(yy - py)))
        if not C.valid[iyp, ixp]:
            probes_dropped.append(dict(xD=pxD, yD=pyD, iy=iyp, ix=ixp))
            continue
        probes.append(dict(xD=pxD, yD=pyD, iy=iyp, ix=ixp,
                           x=float(x1d[ixp]), y=float(yy[iyp])))
    piy = torch.tensor([p['iy'] for p in probes], device=dev)
    pix = torch.tensor([p['ix'] for p in probes], device=dev)
    n_probe_samp = n_steps // PROBE_EVERY + 2
    probe_t = np.zeros(n_probe_samp)
    probe_dat = {f'arm_{f}': np.zeros((n_probe_samp, len(probes)), np.float32)
                 for f in ('u', 'v', 'om')}
    probe_tt = np.zeros(n_frames + 1)
    probe_truth = {f'truth_{f}': np.zeros((n_frames + 1, len(probes)),
                                          np.float32)
                   for f in ('u', 'v', 'om')}
    np_i = 0

    Z = lambda: torch.zeros((N, N), dtype=torch.float64, device=dev)
    tags = ('arm', 'truth')
    A = {}
    for tg in tags:
        for key in ('s_om', 's_om2', 's_u', 's_u2', 's_v', 's_v2', 's_uv',
                    's_Pi', 's_Pi2', 's_Pi_pos', 's_Pi_neg', 's_PiZ',
                    's_PiE', 's_epsZ_pos', 's_epsZ_neg'):
            A[f'{tg}_{key}'] = Z()
        for key in ('s_Zk', 's_Ek', 's_TZ', 's_TE',
                    's_Zk_ap', 's_Ek_ap', 's_TZ_ap', 's_TE_ap'):
            A[f'{tg}_{key}'] = np.zeros(nk)
    n_stats = 0
    stat_times, U_series = [], []

    edges = signed_log_edges()
    nb = len(edges) - 1
    JH = np.zeros((4, nb, nb), np.float64)
    JH_overflow = np.zeros(4, np.float64)
    JH_total = np.zeros(4, np.float64)
    rng = np.random.default_rng(SUB_SEED)
    vidx = np.flatnonzero(C.valid.ravel())
    sub_idx = np.sort(rng.choice(vidx, size=min(SUB_N, len(vidx)),
                                 replace=False))
    sub_pairs = []
    region_flat = region_map.ravel()[sub_idx]

    fcsv = open(out / 'forces.csv', 'w', newline='')
    fw = csv.writer(fcsv)
    fw.writerow(['t', 'U_inf', 'UNPHYSICAL_I_u_coarse_chi_arm',
                 'UNPHYSICAL_I_v_coarse_chi_arm',
                 'UNPHYSICAL_I_u_coarse_chi_truth',
                 'UNPHYSICAL_I_v_coarse_chi_truth'])
    chi_c = torch.from_numpy(C.chi_obs).to(dev)
    dA_c = (L_dom / N) ** 2

    mcsv = open(out / 'progress.csv', 'w', newline='')
    mwriter = None

    snap_phases = [0, 0.25, 0.5, 0.75, 1, 2, 3]
    snap_frames = sorted({int(round(p * T_shed / dtf))
                          for p in snap_phases} | {n_frames})
    snap_frames = [s for s in snap_frames if 0 <= s <= n_frames]
    snaps = {}

    # fixed-cadence field recorder -- SAME schema/cadence as the reference
    # fleet (fieldrec.py is the one implementation, imported by both).
    frec = None
    if args.save_every > 0:
        from fieldrec import FieldRecorder
        frec = FieldRecorder(
            out, N, n_steps // args.save_every + 1, args.save_every, dt,
            L_dom, C.valid, C.chi_obs, C.chi_sp, args.arm,
            has_Pi=(forcing is not None))
        print(f'[nn-run] field recorder ON: every {args.save_every} steps, '
              f'{n_steps // args.save_every + 1} dumps, keys={frec.keys}',
              flush=True)

    tm = {k: [] for k in ('closure', 'coarse', 'diag')}
    last_clean = (to_physical(st_c.qh)[0].cpu().numpy().astype(np.float32),
                  om0.astype(np.float32))
    torch.cuda.reset_peak_memory_stats()

    def sync():
        torch.cuda.synchronize()

    def pi_of_state(st):
        """model Pi through the production path -> (injected, raw) spectral."""
        st.update_uv()                     # staleness guard (docstring)
        return condition_pi(forcing(st))

    fpcsv = fpw = None
    if args.fine_probe > 0:
        fpcsv = open(out / 'fine_probe.csv', 'w', newline='')
        fpw = csv.writer(fpcsv)
        fpw.writerow(['step', 't', 'om_rms', 'om_rms_above_kdealias',
                      'om_bandfrac', 'pi_raw_rms', 'pi_inj_rms',
                      'pi_raw_rms_on_dealiased_state',
                      'corr_pi_raw_vs_pi_on_dealiased'])
    band_hi = (kmag_t > k_dealias_idx)

    t_wall = time.time()
    utab_t, utab_U = C.t_tab, C.U_tab
    if frec is not None:
        st_c.update_uv()
        _pi0 = (to_physical(pi_of_state(st_c)[0])[0]
                if forcing is not None else None)
        frec.dump(0, t_start, st_c.qh, solver_c.derivative, to_physical,
                  puv, valid_t, C.U_of(t_start), _pi0)
    for it in range(n_steps):
        t_n = t_start + it * dt
        st_c.t = t_n
        sync(); t0_ = time.perf_counter()
        if forcing is not None:
            inj, raw = pi_of_state(st_c)
            assert bool(torch.isfinite(inj).all()), (
                f'Pi_NN non-finite BEFORE injection at step {it} -- model '
                f'output, not dynamics')
            pih['v'] = inj
            if it == 0:
                bb = float(torch.abs(inj[0])[kmag_t > k_dealias_idx].sum())
                lo = float(torch.abs(inj[0])[kmag_t < args.k_cut].sum())
                print(f'[convention] step0 |coef| above k_dealias='
                      f'{bb:.3e} (0 expected when dealiased), below '
                      f'k<{args.k_cut:g}={lo:.3e} (0 expected)', flush=True)
                if not args.no_inject_dealias:
                    assert bb == 0.0, 'case-1 dealias requested but band ' \
                                      'content survived'
                assert lo == 0.0, 'k-cut requested but low-k content survived'
                assert float(torch.abs(raw[0]).sum()) > 0, 'model output empty'
        sync(); tm['closure'].append(time.perf_counter() - t0_)

        if fpw is not None and it % args.fine_probe == 0:
            # registration: EVERYTHING in this row is at t_n (pre-step) --
            # the state, its band content, and the Pi built from it
            om_p = to_physical(st_c.qh)[0]
            e_tot = float(st_c.qh[0].abs().pow(2).sum())
            e_hi = float(st_c.qh[0][band_hi].abs().pow(2).sum())
            om_hi = to_physical(st_c.qh * band_hi[None])[0]
            row_fp = [it, t_n,
                      float(om_p[valid_t].pow(2).mean().sqrt()),
                      float(om_hi[valid_t].pow(2).mean().sqrt()),
                      e_hi / max(e_tot, 1e-300)]
            if forcing is not None:
                inj_p = to_physical(pih['v'])[0]
                raw_p = to_physical(raw)[0]
                row_fp += [float(raw_p[valid_t].pow(2).mean().sqrt()),
                           float(inj_p[valid_t].pow(2).mean().sqrt())]
                if args.arm == 'nn':
                    # the model on the DEALIASED state: same state minus the
                    # (k > k_dealias) content the filtered-truth training
                    # data never carries
                    st_d = make_state_direct(
                        solver_c.derivative.dealias(st_c.qh.clone()), dt,
                        solver_c.derivative, t_n)
                    _, raw_d = pi_of_state(st_d)
                    rd_p = to_physical(raw_d)[0]
                    a_ = raw_p[valid_t].double(); b_ = rd_p[valid_t].double()
                    row_fp += [float(b_.pow(2).mean().sqrt()),
                               float((a_ * b_).sum()
                                     / torch.clamp(a_.norm() * b_.norm(),
                                                   min=1e-300))]
                else:
                    row_fp += ['', '']
            else:
                row_fp += ['', '', '', '']
            fpw.writerow(row_fp)
            fpcsv.flush()


        t0_ = time.perf_counter()
        qgmod.AB2 = ab_c
        solver_c.step(st_c)
        if houli is not None:
            houli.apply_(st_c)     # coarse arm state only, never truth
        sync(); tm['coarse'].append(time.perf_counter() - t0_)
        t_np1 = t_start + (it + 1) * dt

        t0_ = time.perf_counter()
        f_ok = bool(torch.isfinite(st_c.qh[0, 0, 0]).item())
        if it % 100 == 0:
            f_ok = f_ok and bool(torch.isfinite(st_c.qh).all().item())
        if not f_ok:
            print(f'[nn-run] NON-FINITE at step {it} t={t_np1:.4f} -- '
                  f'dumping last-clean + poisoned (L018)', flush=True)
            np.savez(out / 'nan_dump.npz', last_clean_arm=last_clean[0],
                     last_clean_truth=last_clean[1],
                     poisoned_arm=to_physical(st_c.qh)[0].cpu().numpy(),
                     step=it, t=t_np1)
            fcsv.close(); mcsv.close()
            if frec is not None:
                frec.write()          # L018: keep every clean dump taken
            sys.exit(3)

        if it % PROBE_EVERY == 0:
            U_now = float(np.interp(t_np1, utab_t, utab_U))
            ph_, uh_, vh_ = puv(st_c.qh, solver_c.derivative)
            probe_dat['arm_u'][np_i] = (
                to_physical(uh_)[0][piy, pix] + U_now).cpu().numpy()
            probe_dat['arm_v'][np_i] = to_physical(vh_)[0][piy, pix].cpu().numpy()
            probe_dat['arm_om'][np_i] = to_physical(
                st_c.qh)[0][piy, pix].cpu().numpy()
            probe_t[np_i] = t_np1
            np_i += 1

        # ---- comparison frame: EXACTLY a stored truth frame -------------- #
        if (it + 1) % stride == 0:
            fi = (it + 1) // stride
            idx = i0 + fi
            assert abs(times[idx] - t_np1) < 1e-8, (
                f'frame registration slipped: stored {times[idx]} vs '
                f'run {t_np1}')
            U_now = float(np.interp(t_np1, utab_t, utab_U))
            om_tru_sp = truth_state(idx)
            om_arm = to_physical(st_c.qh)[0]
            om_tru = to_physical(om_tru_sp)[0]

            # model Pi registered AT this frame (t_{n+1}), on BOTH states:
            #  - arm state  -> on-trajectory a-priori (degrades with drift)
            #  - truth state-> pure a-priori control at the same instant
            pi_tru = torch.from_numpy(
                np.asarray(rd.pi[idx], np.float64)).to(dev)
            if forcing is not None:
                st_c.t = t_np1
                inj_f, raw_f = pi_of_state(st_c)
                pi_arm = to_physical(inj_f)[0]
                pi_arm_raw = to_physical(raw_f)[0]
                st_probe = make_state_direct(om_tru_sp.clone(), dt,
                                             solver_c.derivative, t_np1)
                inj_t, raw_t = pi_of_state(st_probe)
                pi_on_truth = to_physical(raw_t)[0]
                pi_on_truth_inj = to_physical(inj_t)[0]
                budget = dict(forcing.budget)
            else:
                pi_arm = torch.zeros_like(om_arm)
                pi_arm_raw = pi_arm
                pi_on_truth = pi_arm
                pi_on_truth_inj = pi_arm
                budget = {}

            row = M.metric_row(om_arm, om_tru, valid_t, bmasks)
            row.update(step=it + 1, t=t_np1, frame=idx, U_inf=U_now)

            def cr(a, b, m):
                av, bv = a[m].double(), b[m].double()
                na = av.norm(); nbv = bv.norm()
                return (float((av * bv).sum() / torch.clamp(na * nbv,
                                                            min=1e-300)),
                        float(av.pow(2).mean().sqrt()
                              / torch.clamp(bv.pow(2).mean().sqrt(),
                                            min=1e-300)))
            # L001: the PRIMARY a-priori population is the TRAINING valid
            # mask -- the population on which the model is defined and was
            # scored. On the rig mask ~40% of pixels are upstream, where the
            # model's Pi is identically zero by construction (D2) and the
            # target is ~0 too: shared zeros inflate the correlation. The
            # rig-mask companion is kept for comparability with the state
            # metrics, suffixed _rigmask.
            for nm, f_ in (('apriori_arm_raw', pi_arm_raw),
                           ('apriori_arm_inj', pi_arm),
                           ('apriori_truth_raw', pi_on_truth),
                           ('apriori_truth_inj', pi_on_truth_inj)):
                c_, r_ = cr(f_, pi_tru, inj_valid_t)
                row[f'{nm}_corr'] = c_
                row[f'{nm}_rmsratio'] = r_
                c2, r2 = cr(f_, pi_tru, valid_t)
                row[f'{nm}_corr_rigmask'] = c2
                row[f'{nm}_rmsratio_rigmask'] = r2
            row['pi_truth_rms'] = float(
                pi_tru[inj_valid_t].double().pow(2).mean().sqrt())
            row['pi_inj_rms'] = float(
                pi_arm[inj_valid_t].double().pow(2).mean().sqrt())
            row['om_arm_rms'] = float(
                om_arm[valid_t].double().pow(2).mean().sqrt())
            row['om_truth_rms'] = float(
                om_tru[valid_t].double().pow(2).mean().sqrt())
            for k_, v_ in budget.items():
                row[f'budget_{k_}'] = v_
            if mwriter is None:
                mwriter = csv.DictWriter(mcsv, fieldnames=list(row.keys()))
                mwriter.writeheader()
            mwriter.writerow(row)
            mcsv.flush()

            ph_t, uh_t, vh_t = puv(om_tru_sp, solver_c.derivative)
            probe_tt[fi] = t_np1
            probe_truth['truth_u'][fi] = (
                to_physical(uh_t)[0][piy, pix] + U_now).cpu().numpy()
            probe_truth['truth_v'][fi] = to_physical(
                vh_t)[0][piy, pix].cpu().numpy()
            probe_truth['truth_om'][fi] = om_tru[piy, pix].cpu().numpy()

            if fi in snap_frames:
                pa_, ua_, va_ = puv(st_c.qh, solver_c.derivative)
                snaps[f'frame{fi}'] = dict(
                    t=t_np1, frame=idx,
                    omega_arm=om_arm.cpu().numpy().astype(np.float32),
                    omega_truth=om_tru.cpu().numpy().astype(np.float32),
                    Pi_inj=pi_arm.cpu().numpy().astype(np.float32),
                    Pi_raw=pi_arm_raw.cpu().numpy().astype(np.float32),
                    Pi_truth=pi_tru.cpu().numpy().astype(np.float32),
                    u=to_physical(ua_)[0].cpu().numpy().astype(np.float32),
                    v=to_physical(va_)[0].cpu().numpy().astype(np.float32),
                    psi=to_physical(pa_)[0].cpu().numpy().astype(np.float32))

            if t_np1 >= t0_stats:
                psi_tru = to_physical(ph_t)[0]
                for tg, qh_s, pi_ in (('arm', st_c.qh, pi_arm),
                                      ('truth', om_tru_sp, pi_tru)):
                    ph_, uh_, vh_ = puv(qh_s, solver_c.derivative)
                    om_ = to_physical(qh_s)[0]
                    u_ = to_physical(uh_)[0]
                    v_ = to_physical(vh_)[0]
                    ps_ = to_physical(ph_)[0]
                    A[f'{tg}_s_om'] += om_
                    A[f'{tg}_s_om2'] += om_ ** 2
                    A[f'{tg}_s_u'] += u_
                    A[f'{tg}_s_u2'] += u_ ** 2
                    A[f'{tg}_s_v'] += v_
                    A[f'{tg}_s_v2'] += v_ ** 2
                    A[f'{tg}_s_uv'] += u_ * v_
                    A[f'{tg}_s_Pi'] += pi_
                    A[f'{tg}_s_Pi2'] += pi_ ** 2
                    A[f'{tg}_s_Pi_pos'] += pi_.clamp(min=0)
                    A[f'{tg}_s_Pi_neg'] += pi_.clamp(max=0)
                    # S3/S4: each tag's OWN state (the arms have drifted --
                    # unlike the R-arm, where arm state == truth state)
                    A[f'{tg}_s_PiZ'] += om_ * pi_
                    A[f'{tg}_s_PiE'] += -ps_ * pi_
                    A[f'{tg}_s_epsZ_pos'] += torch.clamp(-om_ * pi_, min=0)
                    A[f'{tg}_s_epsZ_neg'] += torch.clamp(-om_ * pi_, max=0)
                    omh_m = torch.fft.rfft2(om_ * vmask_t, norm='forward')
                    psh_m = torch.fft.rfft2(ps_ * vmask_t, norm='forward')
                    pih_m = torch.fft.rfft2(pi_ * vmask_t, norm='forward')
                    A[f'{tg}_s_Zk'] += shellsum(omh_m.abs() ** 2)
                    A[f'{tg}_s_Ek'] += shellsum(
                        torch.fft.rfft2(u_ * vmask_t,
                                        norm='forward').abs() ** 2
                        + torch.fft.rfft2(v_ * vmask_t,
                                          norm='forward').abs() ** 2)
                    A[f'{tg}_s_TZ'] += shellsum(
                        torch.real(torch.conj(omh_m) * pih_m))
                    A[f'{tg}_s_TE'] += shellsum(
                        -torch.real(torch.conj(psh_m) * pih_m))
                    omh_a = torch.fft.rfft2(om_ * tap, norm='forward')
                    psh_a = torch.fft.rfft2(ps_ * tap, norm='forward')
                    pih_a = torch.fft.rfft2(pi_ * tap, norm='forward')
                    A[f'{tg}_s_Zk_ap'] += shellsum(omh_a.abs() ** 2)
                    A[f'{tg}_s_Ek_ap'] += shellsum(
                        torch.fft.rfft2(u_ * tap, norm='forward').abs() ** 2
                        + torch.fft.rfft2(v_ * tap, norm='forward').abs() ** 2)
                    A[f'{tg}_s_TZ_ap'] += shellsum(
                        torch.real(torch.conj(omh_a) * pih_a))
                    A[f'{tg}_s_TE_ap'] += shellsum(
                        -torch.real(torch.conj(psh_a) * pih_a))
                pt = pi_tru.cpu().numpy().ravel()
                pa = pi_arm.cpu().numpy().ravel()
                vsel = C.valid.ravel()
                ovf = (np.abs(pt) > 10.0) | (np.abs(pa) > 10.0)
                h, _, _ = np.histogram2d(pt[vsel], pa[vsel],
                                         bins=[edges, edges])
                JH[0] += h
                JH_overflow[0] += float((ovf & vsel).sum())
                JH_total[0] += float(vsel.sum())
                for rgi in (0, 1, 2):
                    rsel = vsel & (region_map.ravel() == rgi)
                    h, _, _ = np.histogram2d(pt[rsel], pa[rsel],
                                             bins=[edges, edges])
                    JH[1 + rgi] += h
                    JH_overflow[1 + rgi] += float((ovf & rsel).sum())
                    JH_total[1 + rgi] += float(rsel.sum())
                if n_stats % HIST_SUB_EVERY == 0:
                    sub_pairs.append(np.stack(
                        [np.full(len(sub_idx), t_np1, np.float32),
                         pt[sub_idx].astype(np.float32),
                         pa[sub_idx].astype(np.float32)]))
                ua_ = to_physical(puv(st_c.qh, solver_c.derivative)[1])[0]
                va_ = to_physical(puv(st_c.qh, solver_c.derivative)[2])[0]
                ut_ = to_physical(uh_t)[0]
                vt_ = to_physical(vh_t)[0]
                fw.writerow([t_np1, U_now,
                             float((chi_c * (ua_ + U_now)).sum() * dA_c),
                             float((chi_c * va_).sum() * dA_c),
                             float((chi_c * (ut_ + U_now)).sum() * dA_c),
                             float((chi_c * vt_).sum() * dA_c)])
                fcsv.flush()
                stat_times.append(t_np1)
                U_series.append(U_now)
                n_stats += 1
            last_clean = (om_arm.cpu().numpy().astype(np.float32),
                          om_tru.cpu().numpy().astype(np.float32))
            if fi % 20 == 0 or fi == 1:
                print(f'[nn-run] t={t_np1:.2f} frame {fi}/{n_frames} '
                      f'corr={row["corr"]:.4f} rel={row["rel"]:.3f} '
                      f'apriori(arm)={row["apriori_arm_raw_corr"]:.3f} '
                      f'({time.time() - t_wall:.0f}s)', flush=True)
        if frec is not None and (it + 1) % args.save_every == 0:
            st_c.t = t_np1
            _pid = (to_physical(pi_of_state(st_c)[0])[0]
                    if forcing is not None else None)
            frec.dump(it + 1, t_np1, st_c.qh, solver_c.derivative,
                      to_physical, puv, valid_t,
                      float(np.interp(t_np1, utab_t, utab_U)), _pid)
            if frec.n % 20 == 0:
                frec.write()

        tm['diag'].append(time.perf_counter() - t0_)

    fcsv.close(); mcsv.close()
    n_fdump = frec.write() if frec is not None else 0
    if fpcsv is not None:
        fpcsv.close()

    stats_out = {}
    for k, v in A.items():
        stats_out[k] = v.cpu().numpy() if torch.is_tensor(v) else v
    for tg in tags:
        stats_out[f'{tg}_E_from_Z'] = M.energy_from_enstrophy(
            stats_out[f'{tg}_s_Zk'], k_phys_shell)
        r_, kb_ = M.spectral_identity_residual(
            stats_out[f'{tg}_s_Zk'], stats_out[f'{tg}_s_Ek'], k_phys_shell)
        stats_out[f'{tg}_identity_residual'] = r_
        stats_out[f'{tg}_identity_kbreak'] = kb_
    np.savez(out / 'stats.npz', n_stats=n_stats,
             stat_times=np.array(stat_times), U_series=np.array(U_series),
             valid=C.valid, valid_injection=inj_valid,
             region_map=region_map.astype(np.int8),
             taper=tap.cpu().numpy(), taper_w2=taper_w2,
             shell_count=shell_count, k_phys_shell=k_phys_shell,
             k_dealias_idx=k_dealias_idx, **stats_out)
    np.savez(out / 'joint_hist.npz', JH=JH, edges=edges,
             JH_overflow=JH_overflow, JH_total=JH_total,
             regions='0: |x-xc|<=1.5D; 1: 1.5D<x-xc<=6D; 2: rest',
             sub_idx=sub_idx, sub_seed=SUB_SEED,
             sub_region=region_flat.astype(np.int8),
             sub_pairs=np.array(sub_pairs) if sub_pairs else np.zeros(0))
    np.savez(out / 'probes.npz', t=probe_t[:np_i], t_truth=probe_tt,
             probe_table=json.dumps(probes),
             **{k: v[:np_i] for k, v in probe_dat.items()}, **probe_truth)
    sn = {}
    for nm, dd in snaps.items():
        for f, v in dd.items():
            sn[f'{nm}_{f}'] = v
    np.savez(out / 'snapshots.npz', **sn)

    def tstat(x):
        a = np.array(x) if len(x) else np.zeros(1)
        return dict(mean=float(a.mean()), median=float(np.median(a)),
                    p95=float(np.percentile(a, 95)), n=len(x))
    meta = dict(
        member=str(member), arm=args.arm, product=args.product,
        ckpt=args.ckpt,
        ckpt_sha256=(sha256_file(args.ckpt) if args.ckpt else None),
        product_sha256=sha256_file(member / args.product),
        t_start=t_start, frame_index_start=i0, frame_dt=dtf, stride=stride,
        n_frames=n_frames, t_end=t_start + n_steps * dt,
        periods_asked=args.periods, periods_done=n_frames * dtf / T_shed,
        t0_stats=t0_stats, transient_periods=args.transient_periods,
        T_shed=T_shed, n_steps=n_steps, dt=dt, N=N, compute_dtype='float64',
        device=torch.cuda.get_device_name(0), torch_version=torch.__version__,
        peak_gpu_mem_GB=torch.cuda.max_memory_allocated() / 1e9,
        timers_per_step_s={k: tstat(v) for k, v in tm.items()},
        injection=dict(
            convention='case 1',
            dealias=(not args.no_inject_dealias),
            k_cut_index=args.k_cut, pi_sign=args.pi_sign,
            y_clamp=args.y_clamp, pi_alpha=args.pi_alpha,
            dt_divisor=args.dt_divisor,
            note=('NN output dealiased like a source then radial |k| < '
                  'k_cut (MODE INDEX) zeroed, then added inside the '
                  'wrapped source -> rides the AB2 explicit group. The '
                  'rig no-mask rule is Jacobian-only (L007).'),
            k_dealias_idx=k_dealias_idx,
            k_min_phys=kmin_phys,
            k_min_phys_ring=(None if kmin_phys <= 0
                             else kmin_phys * L_grid / (2.0 * np.pi)),
            k_min_phys_note=('Pi_NN withheld below this PHYSICAL radial '
                             'wavenumber (env NR_SGS_KMIN_PHYS); the coarse '
                             'operator owns the source there. Folded into '
                             'the existing keep_k mask -- one mechanism.'),
            jacobian_dealiased=bool(C.dealias_jac)),
        houli=(None if houli is None else dict(
            enabled=True, alpha=houli.ALPHA, p=houli.P,
            k_max_index=houli.k_max,
            rho_at={f'{f:.2f}Nyq': houli.rho_at(f)
                    for f in (0.78, 0.85, 0.94, 1.0)},
            applied='coarse arm state, qh*=rho after every step, update_uv',
            never='stored truth frames are NOT filtered')),
        forcing_manifest=(forcing.manifest() if forcing else None),
        Pi_convention=dict(
            arm=('model Pi through closure_forcing.ClosureForcing '
                 '(nn_closure, chain=none, valid-masked D2), conditioned '
                 'per injection.* -- recorded at the frame (t_{n+1}); the '
                 'INJECTED field at each step is the same object evaluated '
                 'at t_n'),
            truth=('STORED jonly target pi_ff of ' + args.product +
                   ' read through dataset_piff.RunData (L004: same loader '
                   'that trained the model, so target_lowk_boxcut and every '
                   'other target transform match). NOT the R-arm injected '
                   'residual -- different object (Brinkman+sponge '
                   'commutator, ~500x in norm)')),
        population=dict(
            metrics=('rig valid mask: chi_obs_bar<=0.5 & '
                     'chi_sponge_bar<=1e-2, no upstream cut '
                     f'({int(C.valid.sum())} px) -- same as NR_perfect_long'),
            apriori=('a-priori Pi metrics use the TRAINING valid mask '
                     '(primary); _rigmask columns are the same metric on '
                     'the rig mask'),
            injection=('training valid mask (RunData.valid: + manifest '
                       'sponge strips + upstream x < x_c - 1.5 D) '
                       f'({int(inj_valid.sum())} px)'),
            windowing='valid-zeroed before FFT on all spectral accumulators'),
        truth_source=('stored frames; stats cadence == stored-frame cadence, '
                      'so every comparison is an exact frame (no interp)'),
        state_staleness_guard=('state.update_uv() immediately before every '
                               'model input build: the deployed _state has '
                               'no lazy sync and the BC patch mutates '
                               'state.uh in place (uh[...,0,0]=U_inf)'),
        velocity_convention=('moments s_u,s_v,... ROTATIONAL; probe u is '
                             'TOTAL u_rot+U_inf; forces use TOTAL u with '
                             'the COARSE chi (UNPHYSICAL_ prefix, L010: no '
                             'fine state exists in this run)'),
        probes=probes, probes_dropped=probes_dropped,
        snap_frames=snap_frames,
        geometry=dict(xc=C.xc, yc=yc, D=D_ob, L=L_dom),
        save_every_steps=args.save_every, n_field_dumps=n_fdump,
        fields=(None if frec is None else frec.keys),
        recorder_version='nr_nn_v2_fieldrec', metric_version=M.METRIC_VERSION,
        code_sha=__import__('os').environ.get('NR_CODE_SHA', 'unset'),
        taper=dict(kind='Hann ramp from valid boundary', taper_D=0.3,
                   width_cells=M.taper_width_cells(D_ob, L_dom / N),
                   taper_w2=taper_w2),
        wall_s=time.time() - t_wall,
        hashes={p: sha256_file(HERE / p) for p in
                ('nr_common.py', 'jacobian32.py', 'nr_nn_run.py',
                 'closure_forcing.py', 'dataset_piff.py', 'model_cnn.py',
                 'metrics.py', 'houli.py', 'fieldrec.py')})
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(f'[nn-run] DONE arm={args.arm}: {n_frames} frames, {n_stats} '
          f'stats frames, wall {time.time() - t_wall:.0f}s -> {out}',
          flush=True)


if __name__ == '__main__':
    main()
