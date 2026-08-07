"""nr512_arm.py -- COARSE ARMS ON A 512^2 GRID WITH 128-MODE CONTENT
(Sanaa spec 2026-08-07, coordinator GO after the step-1 probe).

WHAT THIS IS. The coarse solver runs on 512^2 but its RESOLVED CONTENT is
projected every step onto the SAME mode set the 256^2 arm carries,
P_127 = {|kx| <= 127 and |ky| <= 127}. The extra grid is spectral headroom
only. Because the content is band-limited to 127, the 512 state is exactly
representable on 256, so every model-vs-truth metric is computed on the 256
representation against the ORIGINAL 256 truth product -- byte-comparable to
the 256 reference arms (L009: one metric definition, one truth object).

WHY (probe 1843417, NR512_probe/nr512_probe.json -- read it before editing):
  * J32 is GRID-INVARIANT to 2.2e-15. jacobian32 already pads to 3N/2 = 384
    at N = 256, so |k| <= 127 products are ALREADY exactly alias-free there.
    The 512 grid changes NO turbulence term.
  * The whole effect is on the Brinkman penalization, which dominates the
    RHS by ~60x (|Brinkman| 277.1 vs |J32| 4.40 vs |U-adv| 5.77 vs
    |sponge| 3.19, full-frame rms at t = 45.09). It changes by 14.1% of the
    total RHS, decomposing (identity residual 2.4e-18) into
        7.1%  true aliasing of the chi*u product (3.6% of it inside the
              modes the coarse dealias keeps, i.e. the part that reaches
              the state), and
       13.4%  the coarse dealias mask no longer being applied to that term.
    So this is a PENALIZATION-DISCRETIZATION decomposition, not an
    aliasing-vs-chaos one.

THE ARMS, AND THE PAIRING RULE. Each 512 arm is compared with the 256 arm
carrying the SAME mask convention; only then is the residual difference the
Brinkman aliasing. (First version paired both 512 arms against
NR_ref_none_jacdealias, which was wrong: A leaves J32 unmasked and
jacdealias masks it, so that pair differs by the Jacobian mask -- a far
bigger effect than the thing being measured. Caught from arm B's divergence,
job 1843433; amendment section 7 of the pre-registration.)

  A   'none'          nothing masked (the 512 coarse dealias is radial 240.4
                      and INERT on the 127 box, measured at startup).
                      Sanaa's spec literally.        <-> 256 NR_ref_none
  B'  'mask256_all'   the 256 arm's OWN coarse dealias mask on BOTH
                      BC+Brinkman and J32, ported mode-for-mode.
                      L007-preserving.     <-> 256 NR_ref_none_jacdealias
  B   'mask256'       mask on BC+Brinkman ONLY, J32 unmasked. Matches NO 256
                      reference and DIVERGES (rel 36.5 by t+5.4): the corner
                      band 119.7 -> 179.6 gets a Jacobian source and no
                      penalization sink at the body. Kept as a finding about
                      the discretization, not used as a control.

DEALIAS PLACEMENT (L007, fact + how verified). The coarse dealias is applied
to the (BC + Brinkman) sum and never to J32 -- the ruled jac32 convention,
inherited verbatim by asserting at startup that this file's re-assembled
source equals nr_common.CoarseRollout._base_source BITWISE on the live IC
before any mask or projection is added (L008: the two sides are genuinely
independent code paths, one of them the production one). No filtered
fine-side quantity is touched, let alone re-dealiased.

D5 GUARD (mandatory, coordinator 2026-08-07). Without P_127 the arm is a
different LES: 1.48% of J32_512's energy per step lands above the box, and
the 256-trained checkpoint would not be valid for it. P_127 is applied to
the SOURCE (so the AB2 history is in-box too) and the state's out-of-box
energy is MEASURED every metric step and asserted zero AFTER the cut. The
pre-cut value is recorded as the informative diagnostic: with an in-box IC,
an in-box source and a diagonal linear operator it must be identically zero,
and anything else means the integrator is not diagonal and the experiment
is not what it says it is.

POPULATION (CONVENTIONS section 2). Model-vs-truth rows use m_train where
available and m_rig otherwise, both NAMED with pixel counts in meta.json;
the primary progress.csv row is on m_rig (58,433 px) because that is the
population the 256 reference arms were scored on and this run exists to be
compared with them. m_rig_512 (234,216 px) is recorded alongside.

NOTHING STORED IS EVER INJECTED (CONVENTIONS section 10): every term is
computed at time t from the live state. There is no closure in these arms.

Stages:
    --stage product   build the spectrally-padded 512 product (once)
    --stage arm       one rollout arm (--mask none|mask256)
    --stage twin      the 512 twin pair (sigma_coarse analogue)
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
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from nr_common import (CoarseRollout, ab_isolated, perturb_omega,  # noqa: E402
                       sha256_file)
from jacobian32 import _pad_rfft2, _trunc_rfft2                    # noqa: E402

PAD_PRODUCT = 'NR512_pad/DNS_LES_s8_specg_jac32_dl15_PAD512.npz'
PROBE = 'NR512_probe/s256.npz'
SCALAR_EVERY = 25
FULL_CHECK = 100
ANCHOR_T = 45.0
TWIN_EPS = (1e-8, 1e-4, 1e-2)     # 1e-1 excluded: saturated (PAPER_NUMBERS)


# ------------------------------------------------------------------ helpers #
def box_mask_512(device):
    """P_127 as a boolean on the (512, 257) rfft2 layout: exactly the image
    of jacobian32._pad_rfft2 from 256, asserted against it by the caller."""
    iy = torch.fft.fftfreq(512, 1.0 / 512, device=device).abs()
    ix = torch.fft.rfftfreq(512, 1.0 / 512, device=device).abs()
    return ((iy[:, None] <= 127.0) & (ix[None, :] <= 127.0))


def port_mask_to_512(m256_bool, device):
    """A 256 half-spectrum boolean mask, ported mode-for-mode onto the 512
    layout by the PRODUCTION embedding (_pad_rfft2), so arm B's mask is the
    256 solver's own mask and not a re-derivation of it (L011)."""
    t = torch.from_numpy(np.ascontiguousarray(m256_bool).astype(np.float64)
                         ).to(torch.complex128)[None].to(device)
    return (_pad_rfft2(t, 256, 512)[0].abs() > 0.5)


def to256(qh512):
    """Lossless spectral truncation of an in-box 512 half-spectrum to 256."""
    return _trunc_rfft2(qh512, 512, 256)


def build_product(member, src_product, out_path):
    """Spectral zero-pad of the whole DNS_LES product onto 512^2.

    FLOAT64 on disk, deliberately unlike the source product's f32: an f32
    round puts a 1e-8 relative perturbation on the 512 state and floors
    every grid-invariance gate at f32 eps (measured 8.0e-8 in probe v1).
    The SOURCE frames are f32 as stored -- that rounding is inherited, not
    added, so the 512 IC is the exact spectral image of the 256 IC the
    reference arms started from.
    """
    z = np.load(member / src_product)
    om = np.asarray(z['omega_bar'][0], dtype=np.float64)      # (T, 256, 256)
    T = om.shape[0]
    out = np.empty((T, 512, 512), dtype=np.float64)
    for i in range(T):
        h = torch.from_numpy(np.fft.rfft2(om[i], norm='forward'))[None]
        out[i] = torch.fft.irfft2(_pad_rfft2(h, 256, 512), s=(512, 512),
                                  norm='forward')[0].numpy()
    d = {}
    for k in z.files:
        v = z[k]
        if k == 'omega_bar':
            d[k] = out[None]
            continue
        if v.dtype.kind in ('U', 'S', 'O'):        # L022: carry metadata
            d[k] = v
            continue
        a = np.squeeze(np.asarray(v))
        if a.ndim == 2 and a.shape == (256, 256):
            h = torch.from_numpy(np.fft.rfft2(np.asarray(a, np.float64),
                                              norm='forward'))[None]
            d[k] = torch.fft.irfft2(_pad_rfft2(h, 256, 512), s=(512, 512),
                                    norm='forward')[0].numpy()
        else:
            d[k] = v
    d['_DERIVED512'] = np.array([
        'spectral zero-pad of %s onto 512^2; content unchanged '
        '(|kx|,|ky| <= 127). Fields not of shape (256,256) are carried '
        'through verbatim. PROBE/ARM artifact, NOT a DNS product.'
        % src_product])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **d)
    # round-trip gate on the frames that matter (L008: compare against the
    # STORED source, not against the thing just computed from it)
    zz = np.load(out_path)
    bad = 0.0
    for i in (0, T // 2, T - 1):
        back = torch.fft.irfft2(
            to256(torch.from_numpy(np.fft.rfft2(
                np.asarray(zz['omega_bar'][0][i], np.float64),
                norm='forward'))[None]), s=(256, 256), norm='forward'
        )[0].numpy()
        bad = max(bad, float(np.abs(back - om[i]).max()
                             / max(np.abs(om[i]).max(), 1e-300)))
    print(f'[product] {out_path} T={T} round-trip relmax {bad:.3e} '
          f'(f32-storage floor of the source product, ~1e-9)', flush=True)
    assert bad < 1e-7, f'padded product round-trip {bad:.3e} too large'


# --------------------------------------------------------------- arm build #
class Arm512:
    """The 512 arm: production CoarseRollout + the ported mask + P_127."""

    def __init__(self, member, device, mask_mode):
        self.C = CoarseRollout(member, PAD_PRODUCT, device=device,
                               with_U=True, N=512)
        C = self.C
        self.dev = device
        self.mask_mode = mask_mode
        pz = np.load(Path(member) / PROBE)
        self.k_dealias_256 = float(pz['k_dealias'])
        self.valid256 = np.asarray(pz['valid'], dtype=bool)
        # T_shed is pinned to the 256 geometry (D = 1.24840877940353), NOT
        # re-derived from the 512 chi. The chi>0.5 threshold on the finer
        # grid gives D = 1.241 and T_shed 2.9548 against the campaign's
        # 2.9724 -- a 0.6% shorter horizon, which would make "20 T_shed"
        # a different physical time in A/B than in C for no reason.
        self.D_256 = float(pz['D'])
        self.box = box_mask_512(device)
        self.m256 = (None if mask_mode == 'none'
                     else port_mask_to_512(pz['dealias_mask'], device))
        # mask256_all also masks J32. Discovered empirically (job 1843433):
        # masking BC+Brinkman while leaving J32 unmasked leaves the corner
        # band (radial 119.7 -> 179.6) with a Jacobian SOURCE and no
        # penalization SINK at the body, and the arm diverges (rel 36.5 by
        # t+5.4). It is also the wrong control: arm A leaves J32 unmasked,
        # so A's matched 256 counterpart is NR_ref_none, and the matched
        # counterpart of a fully-masked 512 arm is NR_ref_none_jacdealias.
        # Each 512 arm must be paired with the 256 arm that carries the
        # SAME mask convention; only then is the difference the aliasing.
        self.mask_j = (mask_mode == 'mask256_all')
        op = C.solver.operator
        ikx = C.solver.derivative.dx
        deriv = C.solver.derivative

        def assemble(st, mask):
            s = sum(f(op, st) for f in op.patch_list[:-1])
            s = deriv.dealias(s)                    # L007 on the 512 grid
            if mask is not None:
                s = s * mask                        # arm B: the 256 mask
            j = C.j32(st.qh)
            if mask is not None and self.mask_j:    # arm B': jac too
                j = j * mask
            out = s + j - C.U_of(st.t) * (ikx * st.qh)
            return out
        self._assemble = assemble

        def src(st):
            return assemble(st, self.m256) * self.box
        self.src = src

    def certify(self, st):
        """Startup gates, all recorded in meta."""
        C = self.C
        g = {}
        # (1) the re-assembled source IS the production source (L008)
        mine = self._assemble(st, None)
        prod = C._base_source(st)
        g['assemble_vs_base_source_absmax'] = float((mine - prod).abs().max())
        g['assemble_vs_base_source_rel'] = (
            g['assemble_vs_base_source_absmax']
            / max(float(prod.abs().max()), 1e-300))
        assert g['assemble_vs_base_source_rel'] < 1e-13, (
            'this file re-assembles the coarse source differently from '
            f'nr_common._base_source (rel {g["assemble_vs_base_source_rel"]:.2e})')
        # (2) P_127 == the production truncate-then-pad composition
        q = st.qh
        comp = _pad_rfft2(to256(q), 256, 512)
        g['box_vs_pad_trunc_absmax'] = float((q * self.box - comp).abs().max())
        assert g['box_vs_pad_trunc_absmax'] == 0.0, (
            'P_127 is not the image of _pad_rfft2 o _trunc_rfft2')
        # (3) the 512 grid's own coarse dealias is INERT on the box
        ones = torch.ones((1, 512, 257), dtype=torch.complex128,
                          device=self.dev)
        kept = (C.solver.derivative.dealias(ones.clone())[0].abs() > 0.5)
        g['dealias512_removes_modes_inside_box'] = int(
            (self.box & ~kept).sum().item())
        g['dealias512_note'] = (
            'the 512 solver coarse dealias is radial ~240.4; the 127 box '
            'corner is 179.6, so it removes nothing inside the box -- '
            'MEASURED here, which is exactly why arm A carries the L007 '
            'repeal and arm B exists')
        # (4) the arm-B mask really is the 256 mask
        if self.m256 is not None:
            g['maskB_modes_kept_in_box'] = int((self.m256 & self.box).sum())
            g['maskB_modes_in_box'] = int(self.box.sum())
        # (5) the state handed to certify is EXACTLY in-box. It is exact
        # because the caller projects first; the pre-projection value is
        # round-off (the IC reaches the state through irfft2 o rfft2, so
        # its out-of-box amplitude is ~1e-16 relative, never identically
        # zero -- the first version asserted == 0.0 here and killed jobs
        # 1843429/1843430).
        g['ic_out_of_box_absmax'] = float((q * ~self.box).abs().max())
        assert g['ic_out_of_box_absmax'] == 0.0, (
            'certify() was handed an unprojected state')
        return g


def out_of_box(qh, box):
    return float((qh * ~box).abs().max())


# ------------------------------------------------------------------- arm run #
def stage_arm(args):
    member = Path(args.member)
    out = member / args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_default_dtype(torch.float64)
    assert torch.cuda.is_available(), '512 arm needs the GPU'
    dev = 'cuda'
    A = Arm512(member, dev, args.mask)
    C = A.C
    solver, dt, N = C.solver, C.dt, C.N
    from qg.solver.opt.basis import to_physical, puv
    from qg.solver.integrator.imex import AB
    from fieldrec import FieldRecorder
    import metrics as M
    import qg.solver.qg as qgmod
    from omegaconf import OmegaConf

    U_nom = float(OmegaConf.select(C.cfg, 'qg.bc.inlet_velocity'))
    T_shed = A.D_256 / (0.21 * U_nom)          # 256 geometry, see Arm512
    times = C.times
    dtf = float(times[1] - times[0])
    stride = int(round(dtf / dt))
    i0 = int(np.argmin(np.abs(times - args.t_start)))
    t_start = float(times[i0])
    n_steps = int(round(args.periods * T_shed / dt))

    # TRUTH: the ORIGINAL 256 product, so the comparison is byte-identical
    # to the 256 reference arms' (L004/L009 -- never the padded copy)
    ztr = np.load(member / args.product)
    om_truth256 = ztr['omega_bar'][0]
    valid256_t = torch.from_numpy(A.valid256).to(dev)
    bmasks = M.band_masks(256, dev, A.k_dealias_256)
    valid512_t = C.valid_t
    bmasks512 = M.band_masks(512, dev,
                             M.k_dealias_of(solver.derivative, 512, dev))

    print(f'[512arm] arm={args.mask} N={N} dt={dt:g} T_shed={T_shed:.4f} '
          f't_start={t_start:.4f} (frame {i0}) periods={args.periods:g} '
          f'steps={n_steps}', flush=True)
    print(f'[512arm] populations: m_rig_256 {int(A.valid256.sum())} px '
          f'(progress.csv, matches the 256 reference arms) | m_rig_512 '
          f'{int(C.valid.sum())} px (companion columns)', flush=True)

    om0 = np.asarray(C.om_bar[i0], dtype=np.float64)
    st = C.make_state(om0, t_start)
    ic_oob = out_of_box(st.qh, A.box)
    ic_rel = ic_oob / max(float(st.qh.abs().max()), 1e-300)
    assert ic_rel < 1e-12, (
        f'IC carries real out-of-box content (rel {ic_rel:.3e}) -- the '
        'padded product is not band-limited to P_127')
    st.qh = st.qh * A.box                      # P_127 on the IC
    st.update_uv()
    gates = A.certify(st)
    gates['ic_out_of_box_rel_before_projection'] = ic_rel
    print('[512arm] startup gates: ' + json.dumps(gates), flush=True)
    solver.operator.source = A.src
    # the injection guard the reference rig carries: prove on the LIVE solver
    # object that P_127 and the mask actually reach the source
    _s = solver.operator.source(st)
    assert out_of_box(_s, A.box) == 0.0, 'P_127 not wired into the source'
    print(f'[512arm] D5 guard: source out-of-box absmax = '
          f'{out_of_box(_s, A.box):.1e} (must be exactly 0)', flush=True)

    frec = FieldRecorder(out, N, n_steps // args.save_every + 1,
                         args.save_every, dt, float(solver.grid.Lx),
                         C.valid, C.chi_obs, C.chi_sp, f'none512_{args.mask}',
                         has_Pi=False)
    w2 = np.ones((N, N // 2 + 1)); w2[:, 1:] = 2.0; w2[:, -1] = 1.0
    w2_t = torch.from_numpy(w2).to(dev)

    scsv = open(out / 'scalars.csv', 'w', newline='')
    sw = csv.writer(scsv)
    sw.writerow(['step', 't', 'Z_spec_fullframe', 'om_absmax_fullframe',
                 'out_of_box_absmax_precut'])
    mcsv = open(out / 'progress.csv', 'w', newline='')
    mwriter = None
    ab = AB(2)
    t_wall = time.time()
    poisoned = None
    oob_max = 0.0
    frec.dump(0, t_start, st.qh, solver.derivative, to_physical, puv,
              valid512_t, C.U_of(t_start), None)

    for it in range(n_steps):
        st.t = t_start + it * dt
        qgmod.AB2 = ab
        solver.step(st)
        t_np1 = t_start + (it + 1) * dt
        oob = out_of_box(st.qh, A.box)           # informative, pre-cut
        oob_max = max(oob_max, oob)
        st.qh = st.qh * A.box                    # P_127, every step
        st.update_uv()
        assert out_of_box(st.qh, A.box) == 0.0, 'P_127 did not take'

        bad = not bool(torch.isfinite(st.qh[0, 0, 0]).item())
        if (it + 1) % FULL_CHECK == 0 and not bad:
            bad = not bool(torch.isfinite(st.qh).all().item())
        if bad:
            poisoned = dict(step=it + 1, t=t_np1)
            print(f'[512arm] L018 NON-FINITE at step {it+1} t={t_np1:.5f}',
                  flush=True)
            break
        if (it + 1) % SCALAR_EVERY == 0:
            Zs = float(((st.qh[0].abs() ** 2) * w2_t).sum())
            am = float(to_physical(st.qh)[0].abs().max())
            sw.writerow([it + 1, t_np1, Zs, am, oob])
            if not (np.isfinite(Zs) and np.isfinite(am)):
                poisoned = dict(step=it + 1, t=t_np1)
                break
        if (it + 1) % stride == 0:
            idx = i0 + (it + 1) // stride
            if idx < len(times):
                assert abs(times[idx] - t_np1) < 1e-8, 'frame slipped'
                arm256 = to_physical(to256(st.qh))[0]
                tru256 = torch.from_numpy(
                    np.asarray(om_truth256[idx], np.float64)).to(dev)
                row = M.metric_row(arm256, tru256, valid256_t, bmasks)
                arm512 = to_physical(st.qh)[0]
                tru512 = torch.from_numpy(
                    np.asarray(C.om_bar[idx], np.float64)).to(dev)
                r5 = M.corr_rel(arm512, tru512, valid512_t)
                row.update(step=it + 1, t=t_np1, frame=idx,
                           U_inf=C.U_of(t_np1),
                           corr_native512=r5[0], rel_native512=r5[1],
                           out_of_box_absmax_precut=oob,
                           om_arm_rms=float(
                               arm256[valid256_t].pow(2).mean().sqrt()),
                           om_truth_rms=float(
                               tru256[valid256_t].pow(2).mean().sqrt()))
                if mwriter is None:
                    mwriter = csv.DictWriter(mcsv, fieldnames=list(row.keys()))
                    mwriter.writeheader()
                mwriter.writerow(row)
                mcsv.flush()
                fi = (it + 1) // stride
                if fi % 20 == 0 or fi == 1:
                    print(f'[512arm] t={t_np1:.2f} f{fi} corr={row["corr"]:.4f}'
                          f' rel={row["rel"]:.3f} oob={oob:.1e} '
                          f'({time.time()-t_wall:.0f}s)', flush=True)
        if (it + 1) % args.save_every == 0:
            frec.dump(it + 1, t_np1, st.qh, solver.derivative, to_physical,
                      puv, valid512_t, C.U_of(t_np1), None)
            if frec.n % 20 == 0:
                frec.write()
    scsv.close(); mcsv.close()
    n_d = frec.write()
    meta = dict(
        arm=f'none_512_{args.mask}', grid=512,
        content_truncation='P_127 = {|kx|<=127 and |ky|<=127}, applied to '
                           'the SOURCE every step (AB2 history in-box) and '
                           'to the state after every step',
        roundtrip_convention='NN/metric side = spectral truncate 512->256; '
                             'injection side = spectral zero-pad 256->512; '
                             'both via jacobian32._trunc_rfft2/_pad_rfft2, '
                             'lossless to 1.1e-9 (floored by the DNS '
                             "product's f32 disk storage, probe 1843417)",
        bc_brinkman_mask=args.mask,
        mask_semantics=('A: 512 coarse dealias only (radial 240.4, INERT on '
                        'the box -> the L007 repeal) | B: additionally the '
                        "256 arm's own coarse dealias mask, ported "
                        'mode-for-mode'),
        member=str(member), product_truth=args.product,
        product_state=PAD_PRODUCT,
        product_truth_sha256=sha256_file(member / args.product),
        probe_sha256=sha256_file(member / PROBE),
        N=N, dt=dt, L=float(solver.grid.Lx), D_512=C.D, D_256=A.D_256,
        T_shed=T_shed,
        T_shed_note='pinned to the 256 geometry so A/B/C span the same '
                    'physical time; the 512 chi>0.5 threshold would give '
                    'D 1.241 / T_shed 2.9548 vs the campaign 1.2484 / 2.9724',
        t_start=t_start, frame_index_start=i0, n_steps=n_steps,
        periods=args.periods, startup_gates=gates,
        out_of_box_absmax_over_run=oob_max,
        population=dict(
            progress_csv='m_rig (chi_obs_bar<=0.5 & chi_sponge_bar<=1e-2), '
                         f'{int(A.valid256.sum())} px on the 256 '
                         'representation -- the population the 256 '
                         'reference arms were scored on',
            companion=f'm_rig_512, {int(C.valid.sum())} px '
                      '(corr_native512 / rel_native512)'),
        compute_dtype='float64', metric_version=M.METRIC_VERSION,
        device=torch.cuda.get_device_name(0),
        wall_s=time.time() - t_wall, n_field_dumps=n_d,
        completed=bool(poisoned is None), poisoned=poisoned,
        code_sha=os.environ.get('NR_CODE_SHA', 'unset'),
        hashes={p: sha256_file(HERE / p) for p in
                ('nr512_arm.py', 'nr_common.py', 'jacobian32.py',
                 'metrics.py', 'refilter_specg.py')})
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(f'[512arm] DONE steps={n_steps} oob_max={oob_max:.3e} '
          f'wall={time.time()-t_wall:.0f}s -> {out}', flush=True)
    if poisoned is not None:
        sys.exit(3)


# ------------------------------------------------------------------ twin run #
def stage_twin(args):
    """512 analogue of sigma_coarse: control + eps rungs in lockstep,
    isolated AB2 caches. Perturbation follows the PAPER_NUMBERS convention
    (omega only, eps*rms*white noise on the valid population, u/v/psi
    re-derived by the solver's own update_uv) with ONE stated deviation:
    the noise is projected onto P_127 before the run, because an out-of-box
    IC is not a state this arm can carry. That makes the 512 noise band
    IDENTICAL to the 256 twin's noise band, so the rungs are comparable;
    the realized relative perturbation is recorded AFTER projection."""
    member = Path(args.member)
    out = member / args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_default_dtype(torch.float64)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    A = Arm512(member, dev, args.mask)
    C = A.C
    solver, dt = C.solver, C.dt
    from qg.solver.opt.basis import to_physical
    import qg.solver.qg as qgmod
    import metrics as M
    i0 = int(np.argmin(np.abs(C.times - args.t_start)))
    t_start = float(C.times[i0])
    om0 = np.asarray(C.om_bar[i0], dtype=np.float64)
    n_steps = int(round(args.horizon / dt))
    solver.operator.source = A.src
    valid256_t = torch.from_numpy(A.valid256).to(dev)

    states, realized = [], []
    for i, eps in enumerate([0.0] + list(TWIN_EPS)):
        if eps == 0.0:
            om = om0
        else:
            om, _, _ = perturb_omega(om0, eps, 1000 + i, C.valid)
        st = C.make_state(np.ascontiguousarray(om), t_start)
        st.qh = st.qh * A.box                      # P_127 on the IC
        st.update_uv()
        a = to_physical(st.qh)[0].cpu().numpy()
        b = to_physical(C.make_state(om0, t_start).qh * A.box)[0].cpu().numpy()
        rel = float(np.linalg.norm((a - b)[C.valid])
                    / max(np.linalg.norm(b[C.valid]), 1e-300))
        realized.append(rel)
        states.append(st)
    abs_ = ab_isolated(qgmod, len(states))
    print(f'[twin512] rungs {[0.0] + list(TWIN_EPS)} realized(after P_127) '
          f'{[f"{r:.3e}" for r in realized]}; steps={n_steps} '
          f'horizon={args.horizon:g} arm={args.mask}', flush=True)

    f = open(out / 'decorr.csv', 'w', newline='')
    wcsv = csv.writer(f)
    wcsv.writerow(['step', 't'] + [f'E_{e:g}' for e in TWIN_EPS]
                  + [f'corr_{e:g}' for e in TWIN_EPS])
    t_wall = time.time()
    for it in range(n_steps):
        for j, st in enumerate(states):
            st.t = t_start + it * dt
            qgmod.AB2 = abs_[j]
            solver.step(st)
            st.qh = st.qh * A.box
            st.update_uv()
        if (it + 1) % args.metric_every == 0:
            t_np1 = t_start + (it + 1) * dt
            ref = to_physical(to256(states[0].qh))[0]
            Es, Cs = [], []
            for j in range(1, len(states)):
                cur = to_physical(to256(states[j].qh))[0]
                c, r = M.corr_rel(cur, ref, valid256_t)
                Es.append(r); Cs.append(c)
            wcsv.writerow([it + 1, t_np1] + Es + Cs)
            f.flush()
            if (it + 1) % (args.metric_every * 200) == 0:
                print(f'[twin512] t-t0={t_np1-t_start:.2f} '
                      f'E={[f"{e:.3e}" for e in Es]} '
                      f'({time.time()-t_wall:.0f}s)', flush=True)
            if not np.isfinite(Es).all():
                print('[twin512] L018 non-finite E -- stopping', flush=True)
                break
    f.close()
    meta = dict(kind='twin512', arm=f'none_512_{args.mask}', grid=512,
                content_truncation='P_127 on source and state every step',
                eps=list(TWIN_EPS), realized_after_P127=realized[1:],
                t_start=t_start, horizon=args.horizon, dt=dt,
                metric_every=args.metric_every,
                population=('m_rig on the 256 representation, '
                            f'{int(A.valid256.sum())} px -- the SAME '
                            'population PAPER_NUMBERS sigma_coarse used'),
                perturbation=('omega only, eps*rms*white noise on the valid '
                              'population, u/v/psi re-derived by update_uv, '
                              'then projected onto P_127; seeds 1000+i'),
                compute_dtype='float64', metric_version=M.METRIC_VERSION,
                wall_s=time.time() - t_wall,
                code_sha=os.environ.get('NR_CODE_SHA', 'unset'),
                hashes={p: sha256_file(HERE / p) for p in
                        ('nr512_arm.py', 'nr_common.py', 'jacobian32.py')})
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(f'[twin512] DONE wall={time.time()-t_wall:.0f}s -> {out}',
          flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--member', required=True)
    p.add_argument('--product', default='DNS_LES_s8_specg_jac32_dl15.npz')
    p.add_argument('--stage', required=True,
                   choices=['product', 'arm', 'twin'])
    p.add_argument('--mask', default='none', choices=['none', 'mask256', 'mask256_all'])
    p.add_argument('--out', default='NR512_A')
    p.add_argument('--periods', type=float, default=20.0)
    p.add_argument('--t-start', type=float, default=45.09)
    p.add_argument('--save-every', type=int, default=5000)
    p.add_argument('--horizon', type=float, default=15.0)
    p.add_argument('--metric-every', type=int, default=100)
    args = p.parse_args()
    torch.set_default_dtype(torch.float64)
    if args.stage == 'product':
        build_product(Path(args.member), args.product,
                      Path(args.member) / PAD_PRODUCT)
    elif args.stage == 'arm':
        stage_arm(args)
    else:
        stage_twin(args)


if __name__ == '__main__':
    main()
