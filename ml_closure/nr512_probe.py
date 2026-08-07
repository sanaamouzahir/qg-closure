"""nr512_probe.py -- STEP-1 GATES for the "coarse arm on 512^2 with 128-mode
content" proposal (Sanaa spec 2026-08-07). Read-mostly, CPU, minutes.

WHAT IS BEING TESTED. The proposal is: run the coarse solver on a 512^2 grid
whose RESOLVED CONTENT is truncated to the same mode set as today's 256^2 arm
(|kx|,|ky| <= 127), so the extra grid is pure spectral headroom; the NN sees a
256^2 field (spectral truncate in, spectral zero-pad out).

The probe answers, on the REAL FPC-const state at the campaign anchor, the
only question that decides whether the 512 arm can differ from the 256 arm at
all:

    source_256 = dealias_85(BC + Brinkman) + J32_256(qh) - U ikx qh
    source_512 = P_127[ (BC + Brinkman)_512 + J32_512(pad qh) - U ikx qh ]

Both are DIAGONAL in k except (BC + Brinkman) and J32, so the difference is
exactly:
    (i)  J32_512 vs J32_256   -- expected ZERO to round-off: jacobian32 is
         already 3/2-padded (M = 3N/2 = 384 at N = 256), so products of
         |k| <= 127 content are ALREADY exactly alias-free on the 256 grid.
         GATE G3 measures it instead of assuming it.
    (ii) the BC + Brinkman term: on 256 it is an ALIASED pointwise product
         (chi * u, ramp * omega) that then gets the solver's 2/3 mask
         (|kx|,|ky| <= 85); on 512 it is EXACT and keeps its 85 < |k| <= 127
         band. GATE G4 measures this difference, split into the aliasing part
         (|k| <= 85) and the band-restoration part (85 < |k| <= 127).

DEALIAS PLACEMENT (L007, fact + how verified). The 256 side is produced by
nr_common.CoarseRollout._base_source, unmodified -- the coarse dealias is
applied to the (BC + Brinkman) sum and NOT to J32, which is the ruled jac32
convention; this probe does not re-dealias anything and never touches a
filtered fine-side quantity. The 512 side deliberately applies NO mask,
because with content truncated to 127 the 512 grid's own 2/3 cut (170) is
above every mode any product can reach that matters -- that IS the proposal.

POPULATION (CONVENTIONS section 2). The spectral norms below are norms of a
SOURCE TERM (an operator difference), not a model-vs-truth metric, so they are
full-frame by construction and are labelled as such. The physical-space
numbers are additionally reported on m_rig (refilter_specg.build_valid_mask,
the production function, px count printed) and on m_train when the dataset
manifest is available; a missing m_train is REPORTED, never silently skipped.

STAGES (separate processes on purpose: qg caches the compiled ic function
process-globally, so two grid sizes in one process crash -- nr_common
make_state_direct docstring, job 19736787):
    --stage s256   build the 256 arm, dump its state + source pieces, and
                   write the 1-frame spectrally-padded 512 product
    --stage s512   build the 512 arm from that padded product via the SAME
                   CoarseRollout, dump its source pieces
    --stage cmp    gates G1..G5 + the report

Nothing here is injected into any rollout (CONVENTIONS section 10): the probe
evaluates operators at one time from live state and writes a JSON.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ANCHOR_T = 45.09
PAD_PRODUCT = 'NR512_probe/pad512_1frame.npz'


# ------------------------------------------------------------------ helpers #
def half_weights(N):
    """rfft2 half-spectrum multiplicity: kx>0 columns counted twice, the
    kx=0 and kx=N/2 columns once (metrics.py convention)."""
    w = np.ones((N, N // 2 + 1))
    w[:, 1:] = 2.0
    w[:, -1] = 1.0
    return w


def snorm(h, w):
    """Weighted spectral L2 of a complex half-spectrum (numpy)."""
    return float(np.sqrt((np.abs(h) ** 2 * w).sum()))


def kmag_half(N):
    """|k| in MODE INDEX units on the rfft2 half-spectrum layout (index is
    the right unit here: every cut in this probe is index-defined -- the 2/3
    dealias mask, the 127 content cut, the Nyquist lines. L019 permits index
    k exactly for index-defined conventions; no physical constant is met.)"""
    iy = np.fft.fftfreq(N, 1.0 / N).astype(np.float64)
    ix = np.fft.rfftfreq(N, 1.0 / N).astype(np.float64)
    return np.abs(iy)[:, None], np.abs(ix)[None, :]


def pad_h(h256):
    """(N,N/2+1) complex numpy at 256 -> 512, via the PRODUCTION helper."""
    from jacobian32 import _pad_rfft2
    t = torch.from_numpy(np.ascontiguousarray(h256))[None]
    return _pad_rfft2(t, 256, 512)[0].numpy()


def trunc_h(h512):
    """(512,257) complex numpy -> (256,129), via the PRODUCTION helper."""
    from jacobian32 import _trunc_rfft2
    t = torch.from_numpy(np.ascontiguousarray(h512))[None]
    return _trunc_rfft2(t, 512, 256)[0].numpy()


def pad_field(x256):
    """Spectral zero-pad of a 256^2 real field onto 512^2 (norm='forward',
    so coefficients are grid-size-independent mode amplitudes -- the same
    convention refilter_specg's restriction relies on)."""
    h = np.fft.rfft2(x256, norm='forward')
    return np.fft.irfft2(pad_h(h), s=(512, 512), norm='forward')


# ------------------------------------------------------------------- stages #
def build_arm(member, product, N, device='cpu'):
    from nr_common import CoarseRollout
    return CoarseRollout(member, product, device=device, with_U=True, N=N)


def source_pieces(C, om2d, t):
    """The three pieces of the ruled coarse source, on C's own grid.
    Returns numpy half-spectra. Uses the arm's OWN patch list and its OWN
    j32 -- no re-implementation (L011)."""
    st = C.make_state(np.ascontiguousarray(om2d), t)
    st.update_uv()
    op = C.solver.operator
    bc_raw = op.patch_list[0](op, st).clone()        # sponge / BC relaxation
    br_raw = op.patch_list[1](op, st).clone()        # Brinkman (gmask chi)
    bcbr_raw = bc_raw + br_raw
    bcbr_dl = C.solver.derivative.dealias(bcbr_raw.clone())
    bc_dl = C.solver.derivative.dealias(bc_raw.clone())
    br_dl = C.solver.derivative.dealias(br_raw.clone())
    j = C.j32(st.qh)
    ikx = C.solver.derivative.dx
    uadv = -C.U_of(t) * (ikx * st.qh)
    total = C._base_source(st)
    out = {}
    for k, v in (('bcbr_raw', bcbr_raw), ('bcbr_dealiased', bcbr_dl),
                 ('bc_raw', bc_raw), ('bc_dealiased', bc_dl),
                 ('br_raw', br_raw), ('br_dealiased', br_dl),
                 ('j32', j), ('uadv', uadv), ('total', total),
                 ('qh', st.qh)):
        out[k] = v[0].detach().cpu().numpy().astype(np.complex128)
    return out


def stage_s256(args):
    member = Path(args.member)
    outd = member / args.out
    outd.mkdir(parents=True, exist_ok=True)
    C = build_arm(member, args.product, 256)
    i0 = C.frame_index(ANCHOR_T)
    t0 = float(C.times[i0])
    om0 = np.asarray(C.om_bar[i0], dtype=np.float64)
    print(f'[s256] anchor frame {i0} t={t0:.4f} (asked {ANCHOR_T})', flush=True)
    P = source_pieces(C, om0, t0)
    from metrics import k_dealias_of
    kdl = float(k_dealias_of(C.solver.derivative, 256, 'cpu'))
    # the BOOLEAN mask, not only its radial corner: the solver's cut is
    # PER-AXIS (|kx|,|ky| <= 85), so a radial threshold at its corner
    # (~120) would mislabel which modes the 256 arm actually keeps
    ones = torch.ones((1, 256, 129), dtype=torch.complex128)
    dmask = (C.solver.derivative.dealias(ones.clone())[0].abs() > 0.5
             ).cpu().numpy()
    np.savez(outd / 's256.npz', t0=t0, i0=i0, om0=om0,
             chi_obs=C.chi_obs, chi_sp=C.chi_sp, valid=C.valid,
             k_dealias=kdl, dealias_mask=dmask,
             U=C.U_of(t0), dt=C.dt, D=C.D, xc=C.xc,
             L=float(C.solver.grid.Lx), **P)
    iyv, ixv = kmag_half(256)
    kept_y = float(np.broadcast_to(iyv, dmask.shape)[dmask].max())
    kept_x = float(np.broadcast_to(ixv, dmask.shape)[dmask].max())
    print(f'[s256] solver dealias mask: per-axis max kept |ky|={kept_y:g} '
          f'|kx|={kept_x:g}, radial corner {kdl:g}, kept modes '
          f'{int(dmask.sum())}/{dmask.size}; valid px {int(C.valid.sum())}',
          flush=True)

    # --- the 1-frame spectrally-padded 512 product (derived artifact) ------ #
    pad_path = member / PAD_PRODUCT
    pad_path.parent.mkdir(parents=True, exist_ok=True)
    om512 = pad_field(om0)
    chi512 = pad_field(C.chi_obs)
    chs512 = pad_field(C.chi_sp)
    # FLOAT64 on disk, deliberately unlike the DNS product's f32 storage:
    # an f32 round of the padded field puts a 1e-8 relative perturbation on
    # the 512 initial state and floors every grid-invariance gate at f32
    # eps (measured 8.0e-8 in probe v1 -- the gate then certifies nothing
    # tighter than f32). The comparison must be f64 end to end (rule 3).
    np.savez(pad_path,
             omega_bar=om512[None, None].astype(np.float64),
             times=np.array([t0], dtype=np.float64),
             chi_obs_bar=chi512.astype(np.float64),
             chi_sponge_bar=chs512.astype(np.float64),
             _DERIVED=np.array(
                 ['spectral zero-pad of DNS_LES_s8_specg_jac32_dl15.npz '
                  'frame %d to 512^2; content unchanged (|kx|,|ky|<=127). '
                  'PROBE ARTIFACT -- not a DNS product.' % i0]))
    print(f'[s256] wrote padded 1-frame 512 product -> {pad_path}', flush=True)
    print('[s256] chi_obs range after pad: '
          f'[{chi512.min():.4f}, {chi512.max():.4f}] '
          f'(256: [{C.chi_obs.min():.4f}, {C.chi_obs.max():.4f}])', flush=True)


def stage_s512(args):
    member = Path(args.member)
    outd = member / args.out
    z = np.load(outd / 's256.npz')
    t0 = float(z['t0'])
    C = build_arm(member, PAD_PRODUCT, 512)
    om512 = np.asarray(C.om_bar[0], dtype=np.float64)
    P = source_pieces(C, om512, t0)
    from metrics import k_dealias_of
    kdl = float(k_dealias_of(C.solver.derivative, 512, 'cpu'))
    np.savez(outd / 's512.npz', t0=t0, om512=om512,
             chi_obs=C.chi_obs, chi_sp=C.chi_sp, valid=C.valid,
             k_dealias=kdl, U=C.U_of(t0), dt=C.dt, D=C.D, xc=C.xc,
             L=float(C.solver.grid.Lx), **P)
    print(f'[s512] solver dealias cut k_index={kdl:g}; valid px '
          f'{int(C.valid.sum())} / {512*512}', flush=True)


# --------------------------------------------------------------------- gates #
def stage_cmp(args):
    member = Path(args.member)
    outd = member / args.out
    a = np.load(outd / 's256.npz')
    b = np.load(outd / 's512.npz')
    R = {'member': member.name, 't_anchor': float(a['t0']),
         'frame': int(a['i0']), 'dt': float(a['dt']),
         'L': float(a['L']), 'D': float(a['D']),
         'k_dealias_256': float(a['k_dealias']),
         'k_dealias_512': float(b['k_dealias'])}
    w = half_weights(256)
    aky, akx = kmag_half(256)
    krad = np.sqrt(aky ** 2 + akx ** 2)
    kdl = float(a['k_dealias'])
    lo = np.asarray(a['dealias_mask'], dtype=bool)   # modes the 256 arm keeps
    hi = ~lo                                          # modes it discards
    del krad
    valid256 = a['valid']
    R['population'] = {
        'spectral': 'FULL-FRAME (operator norms of a source term, not a '
                    'model-vs-truth metric)',
        'physical': 'm_rig = refilter_specg.build_valid_mask '
                    '(chi_obs<=0.5 & chi_sponge<=1e-2), px '
                    f'{int(valid256.sum())} of {256*256}'}

    # -------- G1: 256 <-> 512 round trip is lossless ---------------------- #
    g1 = {}
    for name, x in (('omega_truth', a['om0']), ('chi_obs', a['chi_obs']),
                    ('chi_sponge', a['chi_sp'])):
        h = np.fft.rfft2(x, norm='forward')
        nyq = max(float(np.abs(h[128, :]).max()), float(np.abs(h[:, 128]).max()))
        x512 = np.fft.irfft2(pad_h(h), s=(512, 512), norm='forward')
        back = np.fft.irfft2(trunc_h(np.fft.rfft2(x512, norm='forward')),
                             s=(256, 256), norm='forward')
        scale = max(float(np.abs(x).max()), 1e-300)
        g1[name] = {
            'nyquist_line_absmax': nyq,
            'nyquist_rel': nyq / scale,
            'roundtrip_512_to_256_relmax': float(np.abs(back - x).max()) / scale,
            'subsample_512_at_even_vs_256_relmax':
                float(np.abs(x512[::2, ::2] - x).max()) / scale}
    R['G1_roundtrip'] = g1

    # -------- G2: masks rebuilt at 512, consistent with the 256 ones ------- #
    from refilter_specg import build_valid_mask
    v512 = build_valid_mask(b['chi_obs'], b['chi_sp'])
    assert np.array_equal(v512, b['valid']), \
        'G2: rebuilt 512 mask != the mask the 512 arm actually used'
    sub = v512[::2, ::2]
    R['G2_masks'] = {
        'm_rig_256_px': int(valid256.sum()),
        'm_rig_512_px': int(v512.sum()),
        'ratio_to_4x': float(v512.sum()) / (4.0 * float(valid256.sum())),
        'm_rig_512_subsampled_equals_m_rig_256':
            bool(np.array_equal(sub, valid256)),
        'n_disagree_on_subgrid': int((sub != valid256).sum()),
        'built_by': 'refilter_specg.build_valid_mask on the SPECTRALLY '
                    'PADDED chi_obs_bar / chi_sponge_bar (same threshold, '
                    'same function, same convention as the 256 masks)'}
    assert R['G2_masks']['m_rig_512_subsampled_equals_m_rig_256'], \
        ('G2: the 512 rig mask does not restrict to the 256 rig mask on the '
         'common collocation points -- the padding is not content-preserving')

    # -------- G3: the Jacobian is UNCHANGED by the grid ------------------- #
    j256 = a['j32']
    j512_t = trunc_h(b['j32'])
    n256 = snorm(j256, w)
    w512 = half_weights(512)
    ky5, kx5 = kmag_half(512)
    above127 = (ky5 > 127) | (kx5 > 127)
    n512_all = snorm(b['j32'], w512)
    R['G3_jacobian'] = {
        'norm_J32_256': n256,
        'rel_L2_512_vs_256': snorm(j512_t - j256, w) / max(n256, 1e-300),
        'rel_absmax_512_vs_256': float(np.abs(j512_t - j256).max())
                                 / max(float(np.abs(j256).max()), 1e-300),
        'energy_of_J32_512_above_k127_frac':
            snorm(b['j32'] * above127, w512) / max(n512_all, 1e-300),
        'note': 'jacobian32 already pads to 3N/2 = 384 at N = 256, so the '
                '256 Jacobian of |k|<=127 content is ALREADY exactly '
                'alias-free; this gate measures that instead of assuming it'}

    # -------- G4: the ONLY term the grid change touches ------------------- #
    tot = a['total']
    nt = snorm(tot, w)
    R['G4_bc_brinkman'] = {
        'norm_total_source_256': nt,
        'norm_J32_256': n256,
        'norm_Uadv_256': snorm(a['uadv'], w),
        'dealias_mask_modes_kept': int(lo.sum()),
        'dealias_mask_modes_total': int(lo.size),
        'split_note': 'aliasing part = modes INSIDE the solver dealias mask '
                      '(per-axis cut; radial corner %.1f), where both arms '
                      'carry content and the 256 one is contaminated by the '
                      'aliased product; band-restoration part = modes '
                      'OUTSIDE it up to the 127 content cut, where the 256 '
                      'arm is identically zero because the coarse 2/3 mask '
                      'removed it' % kdl,
        'terms': {}}
    for tag, k256, k512 in (('bc_sponge', 'bc_dealiased', 'bc_raw'),
                            ('brinkman', 'br_dealiased', 'br_raw'),
                            ('bc+brinkman', 'bcbr_dealiased', 'bcbr_raw')):
        s256 = a[k256]                       # what the 256 arm injects
        s512 = trunc_h(b[k512])              # what the 512 arm would inject
        d = s512 - s256
        nb = snorm(s256, w)
        R['G4_bc_brinkman']['terms'][tag] = {
            'norm_256_dealiased': nb,
            'norm_512_truncated_to_127': snorm(s512, w),
            'rel_change_of_this_term': snorm(d, w) / max(nb, 1e-300),
            'rel_change_of_TOTAL_source': snorm(d, w) / max(nt, 1e-300),
            'aliasing_part_inside_dealias_mask_over_total':
                snorm(d * lo, w) / max(nt, 1e-300),
            'band_restoration_part_outside_mask_over_total':
                snorm(d * hi, w) / max(nt, 1e-300),
            'norm_256_outside_dealias_mask_over_own':
                snorm(s256 * hi, w) / max(nb, 1e-300)}

    # physical-space size of the FULL difference, by population and region
    d_full = trunc_h(b['bcbr_raw']) - a['bcbr_dealiased']
    dphys = np.fft.irfft2(d_full, s=(256, 256), norm='forward')
    tphys = np.fft.irfft2(tot, s=(256, 256), norm='forward')
    chi_o, chi_s = a['chi_obs'], a['chi_sp']
    body = valid256 & (chi_o > 1e-3)
    spng = valid256 & (chi_o <= 1e-3) & (chi_s > 1e-6)
    core = valid256 & (chi_o <= 1e-3) & (chi_s <= 1e-6)
    pops = {'m_rig': valid256,
            'm_rig_body_halo(chi_obs>1e-3)': body,
            'm_rig_sponge_halo(chi_sp>1e-6)': spng,
            'm_rig_core(neither)': core}
    mtr = load_m_train(member)
    if mtr is None:
        R['m_train'] = 'UNAVAILABLE on this host -- reported, not skipped'
    else:
        pops['m_train'] = mtr
        R['m_train'] = {'px': int(mtr.sum()),
                        'subset_of_m_rig': bool((mtr & ~valid256).sum() == 0)}
    R['G4_physical'] = {}
    for pn, pm in pops.items():
        if int(pm.sum()) == 0:
            R['G4_physical'][pn] = 'EMPTY region'
            continue
        rd = float(np.sqrt((dphys[pm] ** 2).mean()))
        rt = float(np.sqrt((tphys[pm] ** 2).mean()))
        R['G4_physical'][pn] = {
            'px': int(pm.sum()),
            'rms_source_difference': rd,
            'rms_total_source': rt,
            'ratio': float(rd / max(rt, 1e-300)),
            'per_step_domega_rms': rd * float(a['dt'])}

    # -------- G5: alias-freedom on a product of KNOWN spectral support ---- #
    R['G5_known_support'] = known_support_alias_gate()

    (outd / 'nr512_probe.json').write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1), flush=True)
    return R


def load_m_train(member):
    """m_train = dataset_piff.RunData.valid, from the PRODUCTION loader with
    the deployed FPC conf. Returns None (never a substitute mask) if the
    assets are absent on this host -- the caller reports that."""
    try:
        from omegaconf import OmegaConf
        import dataset_piff as dp
        cfg = OmegaConf.load(HERE / 'conf_piff_nr_fpc_v4.yaml')
        rd = dp.RunData(str(member), cfg)
        return np.asarray(rd.valid, dtype=bool)
    except Exception as e:                              # reported, not hidden
        print(f'[cmp] m_train unavailable: {type(e).__name__}: {e}',
              flush=True)
        return None


def known_support_alias_gate(seed=0):
    """Product whose EXACT spectral support is known by construction.

    omega has content only in modes with |kx|,|ky| in [100, 120]. The
    pointwise square then has support exactly in |k| <= 240 (sum branch) and
    |k| <= 20 (difference branch) -- nothing in between per axis. On a 512
    grid (Nyquist 256) that is exactly representable: alias-free. On a 256
    grid (Nyquist 128) every sum-branch mode above 128 folds back, so the
    256 product MUST carry energy where the exact product has none.
    """
    rng = np.random.default_rng(seed)
    h = np.zeros((512, 257), dtype=np.complex128)
    iy = np.fft.fftfreq(512, 1.0 / 512).astype(np.float64)
    ix = np.fft.rfftfreq(512, 1.0 / 512).astype(np.float64)
    band = ((np.abs(iy)[:, None] >= 100) & (np.abs(iy)[:, None] <= 120)
            & (np.abs(ix)[None, :] >= 100) & (np.abs(ix)[None, :] <= 120))
    h[band] = (rng.standard_normal(int(band.sum()))
               + 1j * rng.standard_normal(int(band.sum())))
    f512 = np.fft.irfft2(h, s=(512, 512), norm='forward')
    h = np.fft.rfft2(f512, norm='forward')              # enforce Hermitian
    f512 = np.fft.irfft2(h, s=(512, 512), norm='forward')
    f256 = f512[::2, ::2]
    assert float(np.abs(f256 - np.fft.irfft2(trunc_h(h), s=(256, 256),
                                             norm='forward')).max()) < 1e-10
    p512 = np.fft.rfft2(f512 * f512, norm='forward')
    p256 = np.fft.rfft2(f256 * f256, norm='forward')
    w5, w2 = half_weights(512), half_weights(256)
    ay, ax = np.abs(iy)[:, None], np.abs(ix)[None, :]
    forbidden = ((ay > 20) & (ay < 200)) | ((ax > 20) & (ax < 200))
    fb = np.broadcast_to(forbidden, p512.shape)
    e_all = float((np.abs(p512) ** 2 * w5).sum())
    e_forb = float((np.abs(p512) ** 2 * w5 * fb).sum())
    exact_lo = trunc_h(p512)
    return {
        'exact_product_energy_outside_analytic_support_frac':
            float(np.sqrt(e_forb / max(e_all, 1e-300))),
        'alias_error_of_the_256_product_rel':
            float(np.sqrt((np.abs(p256 - exact_lo) ** 2 * w2).sum()
                          / max((np.abs(exact_lo) ** 2 * w2).sum(), 1e-300))),
        'note': 'first number ~ 0 certifies the 512 product is alias-free on '
                'content whose support is known analytically; second is the '
                'aliasing the 256 grid commits on the SAME product -- the '
                'error the 512 arm removes from BC+Brinkman-type terms'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--member', required=True)
    p.add_argument('--product', default='DNS_LES_s8_specg_jac32_dl15.npz')
    p.add_argument('--out', default='NR512_probe')
    p.add_argument('--stage', required=True, choices=['s256', 's512', 'cmp'])
    args = p.parse_args()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    {'s256': stage_s256, 's512': stage_s512, 'cmp': stage_cmp}[args.stage](args)


if __name__ == '__main__':
    main()
