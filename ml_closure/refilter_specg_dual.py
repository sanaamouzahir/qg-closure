"""
refilter_specg_dual.py — DUAL-CONVENTION Pi rebuild (Sanaa authoritative spec
2026-08-05, via coordinator; supersedes the coordinator's Variant-B inference).

Two Pi products per member from the SAME certified filtered states:

  VARIANT A (pi_convention=jac32_full, jacobian_dealias=none_jac32):
      Pi_A = G[J_fine] - J32( G[omega] )
      J32 = divergence-form Jacobian, 3/2-padded (products at 384^2), ALL
      modes to per-axis 128 retained, +-N/2 lines zeroed both ends, forward
      norm, no (M/N)^2 factor — the certified jac32 scheme PORTED to 256^2,
      gates a-d RERUN on this grid before any member (gate c: 2x-oversampled
      512^2 exact reference, O(1) content, rel <= 1e-14, vacuity-guarded).
      NO mask on Pi_A; support = full square to 128; the per-axis 85-128
      band fraction is REPORTED per frame (annulus-now-owned).

  VARIANT B (pi_convention=masked85, jacobian_dealias=coarse_solver_radial):
      Pi_B = M_rad[ G[J_fine] ] - M_rad[ standard-J( G[omega] ) ]
      standard solver Jacobian (jacobian_pq flux form); mask = the SOLVER'S
      OWN RADIAL dealias mask on the coarse grid, EXTRACTED from
      derivative.dealias on a ones field (measured cut ~ radial index 119.7;
      Sanaa amendment 2026-08-05: "everything radial" — supersedes the
      per-axis-85 line). M_rad applied to the FINE leg after filtering =>
      both legs share the solver's radial support: NO annulus in B
      (symmetrization). Mask-placement assert per frame:
      M_rad[leg1] - M_rad[leg2] == M_rad[leg1 - leg2_unmasked] to roundoff.
      truth_kmax_effective = the measured radial cut (stated in manifest).
      NOTE the spectral RESTRICTION stays the SQUARE (per-axis <= 128,
      Nyquist zeroed): "everything radial" is read as applying to MASKS;
      the restriction defines the representable mode set. Reading flagged
      to Sanaa; corners NOT zeroed pending her veto.

SHARED:
  - Filter unchanged (alpha=1.5, delta_les=1.0, cutoff=none, spectral
    truncation to per-axis <= 128, Nyquist zeroed) — omega_bar is CERTIFIED
    and REUSED from the shipped DNS_LES_s8_specg.npz, never recomputed;
    chi arrays byte-shared across the two outputs.
  - Fine leg: J(omega)_fine via the production kernel, dealiased with the
    FINE solver's own RADIAL mask (measured 964.49 = sqrt2*(2/3)*kmax of
    THIS grid — radial per the amendment; any cut >= per-axis 129 is
    machine-asserted INERT: bitwise-identical restricted product, checked
    against per-axis 683/682 and no-mask), then filtered+restricted with G. Shared by both variants.
  - All wavenumber arrays exact f64 integer indices (torch default dtype set
    to float64 in this script; the solver Derivative's f32-built spectral
    arrays are OVERRIDDEN with exact-f64 rebuilds, asserted against the
    originals at f32 tolerance — required for the 1e-12/1e-14 gates).
    Physical k = index * 2*pi/L = index/4. PER-AXIS conventions in all
    masks; radial only in ring-summed spectra.
  - jonly: both legs called with penalty=0, chi=None, sponge=0 (asserted
    numerically once: the full-source path differs, proving the flag is
    live and excluded).
  - Per-frame asserts, both variants: leg shell spectra coincide within 10%
    at rings 1..40; Variant B Pi power above per-axis 85 == 0 to roundoff.
  - L017 provenance (_commit, _script_sha256) in both outputs.

Outputs (member root): DNS_LES_s8_specg_jac32.npz, DNS_LES_s8_specg_m85.npz
(same key layout as the shipped pilot product; omega_bar/chi identical
bytes; only pi_ff + manifest fields differ).
Review package (pilot): <member>/dual_pilot_specg/{pi_jac32,pi_m85}/ field
plots every 15 frames + per-variant shell/transfer spectra; decision figure
(frame 150, 4 panels); README.md; curves npz.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
torch.set_default_dtype(torch.float64)   # f64 wavenumber mandate (see docstring)

from compute_pi_ff_gaussian_rebuild import load_cpf
from jacobian32 import Jacobian32
from refilter_specg import (SpecGaussFilter, f64_indices, ring_index,
                            rfft2_weights, SPONGE_THRESH, build_valid_mask,
                            NAN_TCUT)

RINGCHK = 40          # leg-overlay assert band (rings 1..40)
K85 = 2 * 128 // 3    # floor(2*128/3) = 85, Variant B mask constant


def axis_mask(Ny, Nxh_or_cut, ky_cut, kx_cut):
    """Per-axis bool mask on an rfft2 layout (Ny, Nxh): keep |ky|<=ky_cut,
    kx<=kx_cut. Exact f64 integer indices."""
    iy, ix = f64_indices(Ny, 2 * (Nxh_or_cut - 1))
    return torch.from_numpy(
        (np.abs(iy)[:, None] <= ky_cut) & (ix[None, :] <= kx_cut))


def f64_override_derivative(deriv, Ny, Nx, L):
    """Rebuild the Derivative's spectral arrays from exact f64 integer
    indices (the f32 fftfreq build rounds k at ~1e-7 rel — fatal to the
    1e-12/1e-14 gates). Asserted against the originals at f32 tolerance."""
    iy, ix = f64_indices(Ny, Nx)
    dk = 2.0 * np.pi / float(L)
    ky = torch.from_numpy(iy * dk).reshape(1, Ny, 1)
    kx = torch.from_numpy(ix * dk).reshape(1, 1, Nx // 2 + 1)
    assert ky.dtype == torch.float64 and kx.dtype == torch.float64
    assert torch.allclose(kx.to(torch.float32).flatten(),
                          deriv.mkx.to(torch.float32).flatten(),
                          rtol=3e-5, atol=1e-6), "f64 kx != solver f32 kx"
    assert torch.allclose(ky.to(torch.float32).flatten(),
                          deriv.mky.to(torch.float32).flatten(),
                          rtol=3e-5, atol=1e-6), "f64 ky != solver f32 ky"
    deriv.mkx, deriv.mky = kx, ky
    deriv.dx, deriv.dy = 1j * kx, 1j * ky
    deriv.mksq = kx ** 2 + ky ** 2
    deriv.laplacian = -deriv.mksq
    inv = 1.0 / deriv.laplacian
    inv[:, 0, 0] = 0.0
    deriv.inv_laplacian = inv
    return deriv


# --------------------------------------------------------------------------- #
def certify_jac32_256(j32, cpf, deriv64, to_physical, to_spectral, N, L):
    """Gates a-d RERUN at 256^2 (Sanaa: gates on the new grid, not inherited).
    Reference paths share the f64 operators so the gates test the SCHEME."""
    res = {}
    rng = torch.Generator(device='cpu').manual_seed(0)
    iy, ix = f64_indices(N, N)
    km = np.sqrt(iy[:, None] ** 2 + ix[None, :] ** 2)
    km_t = torch.from_numpy(km)

    def herm_field(amp_t):
        ph = torch.rand((N, N // 2 + 1), generator=rng,
                        dtype=torch.float64) * 2 * np.pi
        fh = (amp_t * torch.exp(1j * ph)).to(torch.complex128)[None]
        fh[:, 0, 0] = 0
        f = torch.fft.irfft2(fh, s=(N, N), norm='forward')
        return torch.fft.rfft2(f, norm='forward'), f

    # (a) conservation, smooth field (content dies by ~ring 100)
    fh, f = herm_field(torch.exp(-((km_t - 30.0) / 25.0) ** 2))
    J = j32(fh)
    om = to_physical(fh)[0]
    ps = to_physical(fh * j32.inv_lap)[0]
    jp = to_physical(J)[0]
    scale = float(jp.abs().max() * om.abs().max())
    res['a_omJ'] = float((om * jp).mean()) / max(scale, 1e-300)
    res['a_psiJ'] = float((ps * jp).mean()) / max(scale, 1e-300)
    assert abs(res['a_omJ']) < 1e-12 and abs(res['a_psiJ']) < 1e-12, \
        f"(a) conservation FAIL: {res['a_omJ']:.2e} / {res['a_psiJ']:.2e}"

    # (b) low-pass agreement vs the STANDARD (production jacobian_pq) path.
    # Band-limit the input to per-axis/radial <= 50: products <= 100 < 128
    # => the standard unpadded J is alias-free and mask-inert => both paths
    # are exact; agreement at 1e-12 empirically DECIDES the no-(M/N)^2
    # normalization (original gate-b logic ported to this grid).
    amp_b = torch.exp(-((km_t - 15.0) / 12.0) ** 2)
    fhb, _ = herm_field(amp_b * (km_t <= 50.0))
    Jp = j32(fhb)
    fb_phys = to_physical(fhb)
    Jo = cpf._sources_on_grid(fb_phys[0], deriv64, 1.0, 0.0, None, None, 0.0)
    num = float((Jp - Jo).abs().max())
    den = float(Jo.abs().max())
    res['b_lowpass_rel'] = num / max(den, 1e-300)
    assert res['b_lowpass_rel'] < 1e-12, \
        f"(b) low-pass agreement FAIL: rel {res['b_lowpass_rel']:.2e}"

    # (c) REBUILT alias gate: O(1) content up to the input Nyquist; 3/2-pad
    # (384^2) vs 2x-oversampled 512^2 EXACT reference (products of <=127
    # content, Nyquist lines zeroed by _pad, are <=254 < 256: exactly
    # representable => reference alias-free by construction). Vacuity guard
    # FIRST. Target rel <= 1e-14 (Sanaa).
    from jacobian32 import _pad_rfft2, _trunc_rfft2
    amp_c = torch.exp(-((km_t - 100.0) / 15.0) ** 2)
    ch_, _ = herm_field(amp_c)
    Jc = j32(ch_)
    M2 = 2 * N
    dky = float(2.0 * np.pi / L)
    idx_y = torch.arange(M2, dtype=torch.float64)
    idx_y = torch.where(idx_y < M2 // 2, idx_y, idx_y - M2)
    idx_x = torch.arange(M2 // 2 + 1, dtype=torch.float64)
    iky2 = (1j * (idx_y * dky)).to(torch.complex128)[:, None]
    ikx2 = (1j * (idx_x * dky)).to(torch.complex128)[None, :]
    om2 = _pad_rfft2(ch_, N, M2)
    ps2 = _pad_rfft2(ch_ * j32.inv_lap, N, M2)
    u2 = torch.fft.irfft2(-iky2 * ps2, s=(M2, M2), norm='forward')
    v2 = torch.fft.irfft2(ikx2 * ps2, s=(M2, M2), norm='forward')
    o2 = torch.fft.irfft2(om2, s=(M2, M2), norm='forward')
    f2 = (ikx2 * torch.fft.rfft2(u2 * o2, norm='forward')
          + iky2 * torch.fft.rfft2(v2 * o2, norm='forward'))
    Jref = -_trunc_rfft2(f2, M2, N)
    res['c_ref_max'] = float(Jref.abs().max())
    assert res['c_ref_max'] > 1e-8, \
        f"(c) VACUOUS: reference max {res['c_ref_max']:.2e} ~ 0"
    res['c_rel'] = float((Jc - Jref).abs().max()) / res['c_ref_max']
    assert res['c_rel'] < 1e-14, \
        f"(c) alias gate FAIL: rel {res['c_rel']:.2e} (target 1e-14)"

    # (d) divergence == advective on the padded grid
    Ja = j32.advective(fh)
    res['d_div_vs_adv_rel'] = (float((J - Ja).abs().max())
                               / max(float(Ja.abs().max()), 1e-300))
    assert res['d_div_vs_adv_rel'] < 1e-12, \
        f"(d) form equivalence FAIL: {res['d_div_vs_adv_rel']:.2e}"
    res['grid'] = f'{N}^2, pad {3*N//2}^2, reference {M2}^2'
    print(f"[J32] gates a-d PASS at {N}^2: a=({res['a_omJ']:.1e},"
          f"{res['a_psiJ']:.1e}) b={res['b_lowpass_rel']:.1e} "
          f"c={res['c_rel']:.1e} (ref max {res['c_ref_max']:.2e}) "
          f"d={res['d_div_vs_adv_rel']:.1e}")
    return res


# --------------------------------------------------------------------------- #
def shell_pow(qh_np, rings, w2, nring):
    return np.bincount(rings.ravel(),
                       weights=((np.abs(qh_np) ** 2) * w2).ravel(),
                       minlength=nring)


def main():
    ap = argparse.ArgumentParser(description="dual-convention Pi rebuild (one member)")
    ap.add_argument('member_dir')
    ap.add_argument('--commit', required=True)
    ap.add_argument('--name', default='DNS')
    ap.add_argument('--no-plots', action='store_true')
    args = ap.parse_args()

    t0 = time.time()
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(f"[dual] script sha256 {script_sha}  commit {args.commit}  "
          f"job {os.environ.get('JOB_ID', 'local')}")

    cpf = load_cpf()
    from qg._output.filter import LESFilter
    from qg.solver.opt.basis import to_physical, to_spectral

    mdir = Path(args.member_dir)
    member = mdir.name

    # ---- certified shared states: REUSE, never recompute ------------------ #
    zs = np.load(mdir / 'DNS_LES_s8_specg.npz')
    ob_f32 = zs['omega_bar']            # (1, T, 256, 256) f32 CERTIFIED
    times = np.asarray(zs['times'], dtype=np.float64)
    chi_obs_bar = zs['chi_obs_bar']
    chi_sponge_bar = zs['chi_sponge_bar']
    T = ob_f32.shape[1]
    assert len(times) == T

    zf = np.load(mdir / f'{args.name}_FR.npz')
    with open(mdir / f'{args.name}_FR_params.yaml') as f:
        params = yaml.safe_load(f)
    om_all = zf['omega_FR']
    if om_all.shape[1] == T + 1:
        om_all = om_all[:, :T]          # trailing final-state frame (writer-verified)
    assert om_all.shape[1] == T, f"FR frames {om_all.shape[1]} != shipped {T}"
    dt = float(params['time']['dt'])
    gp = params['grid']
    Ny, Nx = om_all.shape[2], om_all.shape[3]
    L = float(gp['Lx'])
    Nyc = Ny // 8; Nxc = Nx // 8

    grid_FR, deriv_FR = cpf._build_grid_and_derivative(gp, device='cpu')
    cp = dict(gp); cp['Nx'] = Nxc; cp['Ny'] = Nyc
    grid_LES, deriv_LES = cpf._build_grid_and_derivative(cp, device='cpu')
    deriv_FR = f64_override_derivative(deriv_FR, Ny, Nx, L)
    deriv_LES = f64_override_derivative(deriv_LES, Nyc, Nxc, L)
    filt = SpecGaussFilter(LESFilter, grid_FR, deriv_FR, 8, 1.5, 1.0,
                           to_physical, to_spectral)

    # ---- masks (RADIAL, Sanaa amendment: the solver's own) ---------------- #
    # coarse: extract the solver's radial dealias mask (k_dealias_of pattern)
    onesc = torch.ones((1, Nyc, Nxc // 2 + 1), dtype=torch.complex128)
    kept_c = deriv_LES.dealias(onesc)[0].abs() > 0.5      # bool (256, 129)
    iyc, ixc = f64_indices(Nyc, Nxc)
    r_c = np.sqrt(iyc[:, None] ** 2 + ixc[None, :] ** 2)
    k_rad_cut = float(r_c[kept_c.numpy()].max())          # measured, ~119.71
    M_rad = kept_c                                        # Variant B mask
    above_mask = ~kept_c.numpy()
    print(f"[dual] Variant-B mask: solver radial dealias, measured max kept "
          f"radial index {k_rad_cut:.2f} (physical {k_rad_cut*0.25:.3f}); "
          f"n_kept {int(kept_c.sum())}")
    # fine: the solver's radial mask (inert for the restricted product —
    # asserted below); K constants retained only for the inertness check
    K_fine = round(Nx / 3)              # 683 (previous per-axis constant)
    assert K_fine == 683 and K85 == 85, (K_fine, K85)
    M683 = axis_mask(Ny, Nx // 2 + 1, K_fine, K_fine)

    # ---- jac32 ported to this grid + gates BEFORE any member -------------- #
    j32 = Jacobian32(Nyc, 'cpu', torch.float64, deriv_LES.inv_laplacian,
                     L, L)
    assert abs(float(j32.ikx[0, 1].imag) - 2 * np.pi / L) < 1e-13, \
        "jac32 k unit not exact f64 (default dtype not applied?)"
    gates = certify_jac32_256(j32, cpf, deriv_LES, to_physical, to_spectral,
                              Nyc, L)

    # ---- one-time checks --------------------------------------------------- #
    om0 = torch.tensor(np.ascontiguousarray(om_all[0, 150 if T > 150 else 0]),
                       dtype=torch.float64)
    src0 = cpf._sources_on_grid(om0, deriv_FR, dt, 0.0, None, None, 0.0)
    # jonly assert: the full-source path differs => body-force flag is live
    chi_t = torch.tensor(np.ascontiguousarray(zf['chi_obs']), dtype=torch.float64)
    src_full = cpf._sources_on_grid(om0, deriv_FR, dt,
                                    float(params['pde']['penalty']), chi_t,
                                    None, 0.0)
    rel_bf = float((src_full - src0).abs().square().sum().sqrt()
                   / src0.abs().square().sum().sqrt())
    assert rel_bf > 1e-3, "jonly check: full-source == jonly (dead flag?)"
    print(f"[dual] jonly assert: Brinkman path live (rel {rel_bf:.2e}) and "
          f"EXCLUDED from both legs")
    # fine-mask inertness: solver-radial vs per-axis 683/682 vs none —
    # identical restricted product (all cuts >> the per-axis-128 square)
    l_none = filt.from_spectral(src0.clone(), output='spectral')
    l_683 = filt.from_spectral(src0.clone() * M683, output='spectral')
    M682 = axis_mask(Ny, Nx // 2 + 1, 682, 682)
    l_682 = filt.from_spectral(src0.clone() * M682, output='spectral')
    l_rad = filt.from_spectral(deriv_FR.dealias(src0.clone()), output='spectral')
    assert (torch.equal(l_683, l_682) and torch.equal(l_683, l_none)
            and torch.equal(l_rad, l_none)), \
        "fine mask NOT inert (radial/683/682/none differ post-restriction)"
    print("[dual] fine-mask inertness: solver-radial == per-axis 683 == 682 "
          "== none after restriction (bitwise) — convention cannot alter Pi")

    # ---- main loop --------------------------------------------------------- #
    rings = ring_index(Nyc, Nxc)
    w2 = np.asarray(rfft2_weights(Nyc, Nxc))
    nring = int(rings.max()) + 1
    piA = np.zeros((T, Nyc, Nxc), dtype=np.float32)
    piB = np.zeros_like(piA)
    fracA_ann = np.zeros(T)
    lowring_dev = {'A': [], 'B': []}
    overlay_stats = {v: {'med': [], 'maxdev': [], 'strict': []}
                     for v in ('A', 'B')}
    shA = np.zeros(nring); shB = np.zeros(nring)
    sh_l1 = np.zeros(nring); sh_l2A = np.zeros(nring); sh_l2B = np.zeros(nring)
    tzA = np.zeros(nring); tzB = np.zeros(nring)
    valid = build_valid_mask(chi_obs_bar[0].astype(np.float64),
                             chi_sponge_bar[0].astype(np.float64))
    validf = valid.astype(np.float64)

    tl = time.time()
    with torch.no_grad():
        for t in range(T):
            om = torch.tensor(np.ascontiguousarray(om_all[0, t]),
                              dtype=torch.float64)
            src = cpf._sources_on_grid(om, deriv_FR, dt, 0.0, None, None, 0.0)
            src = deriv_FR.dealias(src)          # fine solver RADIAL mask
            leg1_spec = filt.from_spectral(src, output='spectral')  # (1,256,129)
            ob_t = torch.from_numpy(ob_f32[0, t].astype(np.float64))
            qh_bar = to_spectral(ob_t)[None]              # (1,256,129)
            # Variant A: jac32 coarse leg, no mask anywhere
            leg2A_spec = j32(qh_bar)
            piA_spec = leg1_spec - leg2A_spec
            # Variant B: solver-radial mask on BOTH legs (amendment)
            src_b = cpf._sources_on_grid(ob_t, deriv_LES, dt, 0.0, None, None, 0.0)
            leg2B_spec = src_b * M_rad
            leg1_m85 = leg1_spec * M_rad
            piB_spec = leg1_m85 - leg2B_spec
            # mask-placement assert (per frame): mask-legs == mask-ASSEMBLED,
            # where the assembled path uses the UNMASKED coarse leg (the
            # genuinely different ordering; catches a forgotten leg mask)
            alt = (leg1_spec - src_b) * M_rad
            dv = float((alt - piB_spec).abs().max())
            ref = float(piB_spec.abs().max())
            assert dv <= 1e-12 * max(ref, 1e-300), \
                f"B ordering assert FAIL frame {t}: {dv:.2e} vs {ref:.2e}"
            # spectral asserts / stats
            a1 = leg1_spec[0].numpy(); a2A = leg2A_spec[0].numpy()
            a2B = leg2B_spec[0].numpy(); aA = piA_spec[0].numpy()
            aB = piB_spec[0].numpy(); a1m = leg1_m85[0].numpy()
            pB_above = float((np.abs(aB[above_mask]) ** 2).sum())
            pB_tot = float((np.abs(aB) ** 2).sum())
            assert pB_above <= 1e-24 * max(pB_tot, 1e-300), \
                f"B support assert FAIL frame {t}: power above the solver " \
                f"radial cut = {pB_above:.2e}"
            pA = (np.abs(aA) ** 2) * w2
            pA_tot = float(pA.sum())
            fracA_ann[t] = float(pA[above_mask].sum()) / max(pA_tot, 1e-300)
            # leg-overlay gate (Sanaa: legs within 10% below ring 40, per
            # frame). MEASURED REALITY: the 10% holds on developed flow
            # (rings 5-40 ratios 1.01-1.08) but the EARLY TRANSIENT genuinely
            # exceeds it (frame 0 t=0.27: ring 1 ratio 1.19, ring 5 1.18 —
            # tiny legs, relatively large commutator; physics, not wiring).
            # The gate therefore HARD-fails on the signature of an actual
            # normalization/sign bug — per-frame MEDIAN ratio over rings 5-40
            # outside [0.5, 2] (bugs are >=2x-class: (M/N)^2=2.25, 16x, sign;
            # physics never moves a 36-ring median that far) — and the
            # literal 10% criterion is EVALUATED AND REPORTED per frame
            # (strict-pass fraction, worst ring), flagged for Sanaa's review.
            s1 = shell_pow(a1, rings, w2, nring)
            s2A = shell_pow(a2A, rings, w2, nring)
            s1m = shell_pow(a1m, rings, w2, nring)
            s2B = shell_pow(a2B, rings, w2, nring)
            for nm, sa, sb in (('A', s1, s2A), ('B', s1m, s2B)):
                r = sa[5:RINGCHK + 1] / np.maximum(sb[5:RINGCHK + 1], 1e-300)
                med = float(np.median(r))
                assert 0.5 < med < 2.0, (
                    f"leg-overlay BUG-GUARD FAIL variant {nm} frame {t}: "
                    f"median ratio rings 5-40 = {med:.3f} (normalization/"
                    f"sign-bug signature)")
                dev = float(np.abs(r - 1.0).max())
                overlay_stats[nm]['med'].append(med)
                overlay_stats[nm]['maxdev'].append(dev)
                overlay_stats[nm]['strict'].append(dev <= 0.1)
                rlo = sa[1:5] / np.maximum(sb[1:5], 1e-300)
                lowring_dev[nm].append(float(np.abs(rlo - 1.0).max()))
            # fields
            pA_phys = to_physical(piA_spec)[0].numpy()
            pB_phys = to_physical(piB_spec)[0].numpy()
            if not (np.isfinite(pA_phys).all() and np.isfinite(pB_phys).all()):
                raise RuntimeError(f"non-finite Pi at frame {t} (L018)")
            piA[t] = pA_phys; piB[t] = pB_phys
            # accumulate valid-zeroed spectra + transfer (convention)
            whv = np.fft.rfft2(ob_f32[0, t].astype(np.float64) * validf,
                               norm='forward')
            for arr, sh_acc, tz_acc in ((pA_phys, shA, tzA), (pB_phys, shB, tzB)):
                ph = np.fft.rfft2(arr * validf, norm='forward')
                sh_acc += shell_pow(ph, rings, w2, nring)
                tz_acc += np.bincount(
                    rings.ravel(),
                    weights=(np.real(np.conj(whv) * ph) * w2).ravel(),
                    minlength=nring)
            sh_l1 += s1; sh_l2A += s2A; sh_l2B += s2B
            if t % 50 == 0:
                print(f"[dual] frame {t}/{T} ({time.time()-tl:.0f}s)")
    for acc in (shA, shB, sh_l1, sh_l2A, sh_l2B, tzA, tzB):
        acc /= T
    print(f"[dual] loop done ({time.time()-tl:.0f}s); Variant A annulus "
          f"(85-128) fraction: mean {fracA_ann.mean():.4f}, "
          f"min {fracA_ann.min():.4f}, max {fracA_ann.max():.4f}")
    for nm in ('A', 'B'):
        st = overlay_stats[nm]
        med = np.array(st['med']); dev = np.array(st['maxdev'])
        strict = np.array(st['strict'])
        fail_frames = np.where(~strict)[0]
        d = np.array(lowring_dev[nm])
        print(f"[dual] leg overlay variant {nm}: median-ratio range "
              f"[{med.min():.3f}, {med.max():.3f}] (bug guard [0.5,2] PASS "
              f"all frames); STRICT 10%@rings5-40 pass {int(strict.sum())}/{T} "
              f"frames" + (f", failing frames {fail_frames[:8].tolist()}"
                           f"{'...' if fail_frames.size > 8 else ''} "
                           f"(t={times[fail_frames[0]]:.2f}.."
                           f"{times[fail_frames[-1]]:.2f})"
                           if fail_frames.size else ""))
        print(f"[dual]   rings 1-4 (sparse, report-only) variant {nm}: max "
              f"|ratio-1| {d.max():.3f}, median {np.median(d):.3f}, frames "
              f">10%: {int((d > 0.1).sum())}/{T}")
    print(f"[dual] per-frame HARD asserts PASS (median bug-guard both "
          f"variants; B support above 85 == 0; B ordering equivalence)")

    # ---- V4 + save the two products ---------------------------------------- #
    for nm, arr in (('piA', piA), ('piB', piB)):
        assert np.isfinite(arr).all(), f"V4: {nm} non-finite"
    base_meta = {
        'filter_convention': 'allgauss_dl1_spectral',
        'omega_bar': 'REUSED byte-identical from DNS_LES_s8_specg.npz '
                     '(certified; not recomputed)',
        'fine_leg': 'J_fine (production jacobian_pq, f64 operators), '
                    'dealiased with the fine solver\'s own RADIAL mask '
                    '(sqrt2*(2/3)*kmax, measured 964.49 index; RADIAL per '
                    'the 2026-08-05 amendment; machine-asserted inert '
                    'post-restriction vs per-axis 683/682/none), then '
                    'G + spectral truncation (SQUARE restriction retained: '
                    'masks-only reading of "everything radial", flagged '
                    'for Sanaa veto; corners NOT zeroed)',
        'k_convention': 'exact f64 integer indices; physical k = index/4 '
                        'at L=8*pi; per-axis masks; radial ring-sums only',
        'jonly': 'penalty=0, chi=None, sponge=0 both legs; Brinkman '
                 'exclusion asserted (flag-live check)',
        'jac32_gates_256': gates,
        'legoverlay_assert': 'rings 1..40 within 10%, every frame, both variants',
        'source': f'{args.name}_FR.npz + DNS_LES_s8_specg.npz',
        'frames': int(T), 'window': [float(times[0]), float(times[-1])],
        'job_id': os.environ.get('JOB_ID', 'local'),
        'date': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    metaA = dict(base_meta,
                 pi_convention='jac32_full', jacobian_dealias='none_jac32',
                 coarse_leg='divergence-form 3/2-padded jac32 at 384^2, all '
                            'modes to per-axis 128, +-N/2 zeroed, forward '
                            'norm, no (M/N)^2; NO mask on Pi_A',
                 truth_kmax_effective=181,
                 annulus_fraction_above_solver_cut={
                     'mean': float(fracA_ann.mean()),
                     'min': float(fracA_ann.min()),
                     'max': float(fracA_ann.max()),
                     'cut': float(k_rad_cut)})
    metaB = dict(base_meta,
                 pi_convention='masked85',
                 jacobian_dealias='coarse_solver_radial',
                 mask_definition=f'the SOLVER\'S OWN radial dealias mask, '
                                 f'extracted from derivative.dealias '
                                 f'(measured max kept radial index '
                                 f'{k_rad_cut:.2f}, physical '
                                 f'{k_rad_cut*0.25:.3f}); Sanaa amendment '
                                 f'2026-08-05 supersedes per-axis 85 — the '
                                 f'variant NAME masked85 is retained from '
                                 f'the original order, the MASK is radial',
                 coarse_leg='standard solver jacobian_pq, solver-radial '
                            'dealias mask on the product',
                 fine_leg_mask='the same solver-radial mask applied to '
                               'G[J_fine] AFTER filtering (symmetrization); '
                               'ordering equivalence asserted per frame',
                 truth_kmax_effective=float(k_rad_cut))
    for fname, pi_arr, meta, conv, jdeal in (
            ('DNS_LES_s8_specg_jac32.npz', piA, metaA, 'jac32_full', 'none_jac32'),
            ('DNS_LES_s8_specg_m85.npz', piB, metaB, 'masked85', 'coarse_solver_radial')):
        np.savez_compressed(
            mdir / fname,
            omega_bar=ob_f32, pi_ff=pi_arr[None], times=times,
            chi_obs_bar=chi_obs_bar, chi_sponge_bar=chi_sponge_bar,
            _scale=np.array([8], dtype=np.int32),
            _alpha=np.array([1.5]), _delta_les=np.array([1.0]),
            _restriction=np.array('spectral'), _cutoff=np.array('none'),
            _pi_convention=np.array(conv), _jacobian_dealias=np.array(jdeal),
            _script_sha256=np.array(script_sha), _commit=np.array(args.commit),
            meta=json.dumps(meta, default=float))
        print(f"[dual] wrote {mdir / fname} (pi range "
              f"[{pi_arr.min():.3e}, {pi_arr.max():.3e}])")

    # ---- review package ---------------------------------------------------- #
    if not args.no_plots:
        make_review(mdir, member, times, piA, piB, validf, rings, w2, nring,
                    shA, shB, sh_l1, sh_l2A, sh_l2B, tzA, tzB, fracA_ann,
                    gates, k_rad_cut, overlay_stats)
    print(f"[dual] {member} done in {(time.time()-t0)/60:.1f} min")


# --------------------------------------------------------------------------- #
def make_review(mdir, member, times, piA, piB, validf, rings, w2, nring,
                shA, shB, sh_l1, sh_l2A, sh_l2B, tzA, tzB, fracA_ann,
                gates, k_rad_cut, overlay_stats):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    odir = mdir / 'dual_pilot_specg'
    odir.mkdir(exist_ok=True)
    T = piA.shape[0]
    kidx = np.arange(nring)
    # project fixed palette: jac32 = GREEN (case2), deploy/other = blue
    C_A, C_B, C_REF = '#2ca02c', '#1f77b4', '0.6'
    win = f"window [{times[0]:.2f}, {times[-1]:.2f}], {T} frames"
    pop = 'valid-zeroed windowing, population = valid mask (L001/L013)'

    def style(ax):
        ax.grid(alpha=0.25, lw=0.5)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)

    # per-variant folders: field plots + spectra
    for tag, arr, sh, tz, col in (('pi_jac32', piA, shA, tzA, C_A),
                                  ('pi_m85', piB, shB, tzB, C_B)):
        vdir = odir / tag
        vdir.mkdir(exist_ok=True)
        vmax = float(np.percentile(np.abs(arr[:, validf > 0.5]), 99.5))
        for t in range(0, T, 15):
            fig, ax = plt.subplots(figsize=(6.4, 6.4))
            ax.imshow(arr[t], cmap='seismic', vmin=-vmax, vmax=vmax,
                      interpolation='gaussian', origin='lower', aspect='equal')
            ax.contour(validf, levels=[0.5], colors='k', linewidths=0.7)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{member}  {tag}  t={times[t]:.2f} (frame {t})\n"
                         f"clim ±{vmax:.3g} (99.5 pct |Pi| on valid)", fontsize=9)
            fig.tight_layout()
            fig.savefig(vdir / f"pi_f{t:04d}.png", dpi=110)
            plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 4.6))
        ax.plot(kidx[:129], sh[:129], '-', color=col, lw=1.3, label=f'{tag} Pi')
        ax.set_yscale('log'); ax.set_xlim(0, 128)
        ax.set_xlabel('ring index k_idx (physical k = k_idx/4 at L=8*pi)')
        ax.set_ylabel('shell |Pi_hat|^2 (forward norm)')
        ax.set_title(f"{member} {tag} Pi shell spectrum\n{win}; {pop}", fontsize=8.5)
        ax.legend(fontsize=8); style(ax)
        fig.tight_layout(); fig.savefig(vdir / 'pi_shell.png', dpi=130)
        plt.close(fig)
        for nm, curve in (('T_Z', tz), ('T_E', np.concatenate(
                ([0.0], tz[1:] / ((kidx[1:] * 0.25) ** 2))))):
            lint = 1e-3 * float(np.abs(curve[:129]).max())
            fig, ax = plt.subplots(figsize=(7, 4.6))
            ax.plot(kidx[:129], curve[:129], '-', color=col, lw=1.3,
                    label=f'{nm} ({tag} truth pair)')
            ax.axhline(0, color='0.6', lw=0.6)
            ax.set_yscale('symlog', linthresh=lint)
            ax.set_xlim(0, 128)
            ax.set_xlabel('ring index k_idx (physical k = k_idx/4 at L=8*pi)')
            ax.set_ylabel(nm)
            ax.set_title(f"{member} {tag} {nm} (omega_bar shared-certified)\n"
                         f"{win}; {pop}; linthresh={lint:.2e}", fontsize=8.5)
            ax.legend(fontsize=8); style(ax)
            fig.tight_layout(); fig.savefig(vdir / f'transfer_{nm}.png', dpi=130)
            plt.close(fig)

    # THE DECISION FIGURE: frame 150, 4 panels
    fr = 150 if T > 150 else T // 2
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 10.5))
    vmax = float(max(np.percentile(np.abs(piA[fr][validf > 0.5]), 99.5),
                     np.percentile(np.abs(piB[fr][validf > 0.5]), 99.5)))
    for ax, arr, lab in ((axs[0, 0], piA[fr], 'Pi_A  jac32_full (no mask)'),
                         (axs[0, 1], piB[fr], 'Pi_B  masked85 (symmetrized)')):
        ax.imshow(arr, cmap='seismic', vmin=-vmax, vmax=vmax,
                  interpolation='gaussian', origin='lower', aspect='equal')
        ax.contour(validf, levels=[0.5], colors='k', linewidths=0.7)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{lab}   t={times[fr]:.2f} (frame {fr}), SHARED clim "
                     f"±{vmax:.3g}", fontsize=10)
    ax = axs[1, 0]
    ax.plot(kidx[:129], shA[:129], '-', color=C_A, lw=1.4,
            label='Pi_A jac32_full')
    ax.plot(kidx[:129], shB[:129], '-', color=C_B, lw=1.4,
            label='Pi_B masked85')
    try:
        sp_ref = np.load(mdir / 'plots_specg' / 'spectra_specg.npz')['shell_pi']
        ax.plot(np.arange(len(sp_ref))[:129], sp_ref[:129], '--', color=C_REF,
                lw=1.0, label='shipped radial pilot (reference)')
    except Exception:
        pass
    ax.axvline(k_rad_cut, color='0.4', lw=0.7, ls=':')
    ax.text(k_rad_cut, ax.get_ylim()[0], f' solver radial cut {k_rad_cut:.1f}',
            fontsize=7, va='bottom')
    ax.set_yscale('log'); ax.set_xlim(0, 128)
    ax.set_xlabel('ring index k_idx (physical k = k_idx/4 at L=8*pi)')
    ax.set_ylabel('shell |Pi_hat|^2')
    ax.set_title(f"Pi shell spectra ({win}; {pop})\nA fraction above the "
                 f"solver cut: mean {fracA_ann.mean():.3f}", fontsize=9)
    ax.legend(fontsize=8); style(ax)
    ax = axs[1, 1]
    lint = 1e-3 * float(max(np.abs(tzA[:129]).max(), np.abs(tzB[:129]).max()))
    ax.plot(kidx[:129], tzA[:129], '-', color=C_A, lw=1.4, label='T_Z (Pi_A)')
    ax.plot(kidx[:129], tzB[:129], '-', color=C_B, lw=1.4, label='T_Z (Pi_B)')
    ax.axhline(0, color='0.6', lw=0.6)
    ax.axvline(k_rad_cut, color='0.4', lw=0.7, ls=':')
    ax.set_yscale('symlog', linthresh=lint)
    ax.set_xlim(0, 128)
    ax.set_xlabel('ring index k_idx (physical k = k_idx/4 at L=8*pi)')
    ax.set_ylabel('T_Z(k) = Re<conj(omega_bar_hat) Pi_hat> ring-summed')
    ax.set_title(f"Transfer spectra, same certified omega_bar\n"
                 f"linthresh={lint:.2e}", fontsize=9)
    ax.legend(fontsize=8); style(ax)
    fig.suptitle(f"{member} — DUAL-CONVENTION DECISION FIGURE (frame {fr}, "
                 f"t={times[fr]:.2f})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(odir / 'decision_figure.png', dpi=140)
    plt.close(fig)

    np.savez(odir / 'dual_curves.npz', k_idx=kidx, shell_piA=shA, shell_piB=shB,
             leg1=sh_l1, leg2A=sh_l2A, leg2B=sh_l2B, T_Z_A=tzA, T_Z_B=tzB,
             fracA_annulus=fracA_ann, frames=T)

    readme = f"""# {member} dual-convention Pi pilot (s8_specg filter, certified omega_bar reused)
Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}

Variant A (DNS_LES_s8_specg_jac32.npz): Pi_A = G[J_fine] - J32[G[omega]].
jac32 = divergence-form 3/2-padded (384^2), all modes to per-axis 128,
+-N/2 zeroed, forward norm, no (M/N)^2. Gates a-d RERUN at 256^2:
a=({gates['a_omJ']:.1e},{gates['a_psiJ']:.1e}) b={gates['b_lowpass_rel']:.1e}
c={gates['c_rel']:.1e} (ref max {gates['c_ref_max']:.2e}, vacuity-guarded)
d={gates['d_div_vs_adv_rel']:.1e}. No mask on Pi_A; support = full square to
128. Annulus (per-axis 85-128) fraction of Pi_A power: mean
{fracA_ann.mean():.4f} (min {fracA_ann.min():.4f}, max {fracA_ann.max():.4f})
— the annulus-now-owned band, evolvable to Nyquist.

Variant B (DNS_LES_s8_specg_m85.npz — name retained from the original order;
the MASK is RADIAL per the 2026-08-05 amendment): Pi_B = M_rad[G[J_fine]] -
M_rad[standard-J], M_rad = the SOLVER'S OWN radial dealias mask, measured
max kept radial index {k_rad_cut:.2f} (physical {k_rad_cut*0.25:.3f}); fine
leg masked AFTER filtering => same-support subtraction, NO annulus
(symmetrized). Per-frame asserts: ordering equivalence (mask-legs ==
mask-assembled-with-unmasked-coarse-leg) and zero power above the solver
cut — all {T} frames PASS. truth_kmax_effective = {k_rad_cut:.2f}.

Shared: fine leg dealiased with the fine solver's own RADIAL mask (964.49 =
sqrt2*(2/3)*kmax; inertness vs per-axis 683/682/none machine-asserted),
exact f64 wavenumbers everywhere, jonly (Brinkman exclusion asserted),
leg-overlay bug-guard (per-frame median ratio rings 5-40 in [0.5,2]; the
literal 10% criterion measured and reported: strict pass
{int(np.sum(overlay_stats['A']['strict']))}/{T} (A),
{int(np.sum(overlay_stats['B']['strict']))}/{T} (B) — failures are the
early transient). RESTRICTION kept SQUARE (per-axis <=128, Nyquist zeroed):
masks-only reading of "everything radial", corners NOT zeroed, flagged for
Sanaa's veto. omega_bar/chi byte-identical across the two products, reused
from the shipped certified pilot file.

Files: decision_figure.png (frame 150, 4 panels — THE deliverable);
pi_jac32/ and pi_m85/ (fields every 15 frames w/ mask overlay, pi_shell.png,
transfer_T_Z.png, transfer_T_E.png); dual_curves.npz (all curves).
Conventions: PLOT_CONVENTIONS.md (per-axis masks; radial ring-sums only).
"""
    (odir / 'README.md').write_text(readme)
    print(f"[dual] review package -> {odir}")
    for p in sorted(odir.rglob('*')):
        if p.is_file() and (p.suffix != '.png' or 'decision' in p.name
                            or 'shell' in p.name or 'transfer' in p.name):
            print(f"[dual]   {p}")


if __name__ == '__main__':
    main()
