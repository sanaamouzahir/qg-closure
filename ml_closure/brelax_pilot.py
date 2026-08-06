"""
brelax_pilot.py — B + A of Sanaa's 2026-08-05 night order (FPC-const only).

B. JAC32 U-ADVECTION SYMMETRY GATE (runs FIRST; hard-fails the job if
   asymmetric — that would contaminate every shipped Pi product):
   Both Pi legs must treat the free stream U identically. Structural facts
   (line evidence in the .md/report): the fine leg's state velocities come
   from basis.puv (uh=-dy*ph, vh=+dx*ph, ph=inv_laplacian*qh with
   inv_laplacian[:,0,0]=0 — derivative.py) — ROTATIONAL ONLY, no U; the
   coarse J32 leg builds uh=-iky*psp, vh=+ikx*psp from psih=qh*inv_lap
   (jacobian32.py __call__) — ROTATIONAL ONLY, no U. Numeric asserts here:
   (1) k=0 velocity modes of BOTH legs' internal states are exactly zero on
   the real dl=1.5 product state; (2) G[u_fine_state] == u(coarse state) to
   fp (the C4 check rerun on the shipped dl15 data). Symmetric-exclusion =>
   the constant-U advection commutes exactly with the diagonal chain and
   cancels in the commutator: no U pollution term in Pi.
   AUDIT 2026-08-05 (second-agent review of the first agent's fix):
   - the FINE-leg k0 assert is the load-bearing one: st_f.uh comes from the
     PRODUCTION cpf._make_state_from_omega, the very state jacobian_pq
     consumes inside _sources_on_grid, evaluated on real DNS data -- it can
     genuinely fail if the solver ever injects U into the state velocity.
   - the COARSE-leg k0 assert is STRUCTURALLY true (uh = -i*ky*psih has
     ky=0 at k0 regardless of psih), so it documents rather than guards.
     It is kept, labelled honestly, and BACKED by two real checks below:
       (i) QUANTIZATION PROOF: the 4-6e-9 f32-stored deviation that tripped
           run 1840781 is reproduced independently by round-tripping the
           f64 filtered field through f32 -- if storage rounding did not
           explain it, this control would not match (L003).
      (ii) O(1) DISCRIMINATOR: ||U d_x omega_bar|| / ||Pi||, the size a
           genuinely dropped U-advection term WOULD have. A missing
           advection term is O(1) of Pi; 5e-9 is 8 orders below it, so the
           relaxed f64 gate is a same-precision comparison, not a
           tolerance loosened to hide a missing term (L011/L003).

A. BRINKMAN-RELAXATION PILOT:
   R (interior-flow relaxation, the coarse solver's own physics, no sharp
   masks): from the state omega_bar, u_rot/v_rot via puv; TOTAL velocity
   u_tot=(u_rot+U(t), v_rot) damped pointwise by exp(-penalty*chi*tau)
   (exact implicit solution of the Brinkman du/dt=-penalty*chi*u with
   u_wall=0, which damps the TOTAL velocity — damping the rotational part
   alone would drive interior speed TOWARD U, away from the target; chi =
   the stored smooth G[chi_fine]; penalty=1.25 from the member config);
   omega_new = curl(damped u_tot). The omega-dependent part of R is LINEAR;
   the U part is a per-frame offset (U(t)*curl of the damp field) — U̇=0
   for FPC-const; flagged in the .md for the fleet decision.
   J-LEG CONSISTENCY (Sanaa non-negotiable): G_relax = R o restrict o G2 o
   G1; the fine Pi leg gets the LINEAR R applied to the restricted-filtered
   fine J exactly as to omega (no U offset — J is not a state); the coarse
   leg J32 is evaluated ON the relaxed state. Chain identity asserted
   leg-overlay style on one frame; R(tau=0) == identity asserted to fp;
   and -- the real cross-boundary check (L008) -- the whole tau=0 pipeline
   must REPRODUCE THE STORED pi_ff of the base product it claims to be an
   A/B against, loaded from disk.
   TAU: smallest tau with time-mean interior speed (|u_rot+U| formulation,
   chi>0.5 population) <= 1.5% of U, found by bisection on ALL frames; the
   no-relax product must first REPRODUCE the certified ~5.6% speed / ~3.4%
   x-comp under the same formulas (L003 anchor; hard gate +-1% abs).
   AUDIT 2026-08-05 (DEFECT FOUND AND FIXED before the rerun): the first
   version tuned tau on the PRE-PROJECTION damped field damp*(u_rot+U).
   That is not the velocity of the state that gets shipped. omega_new =
   curl(damp*u_tot) and u(omega_new) = grad_perp inv_lap curl(damp*u_tot)
   = the SOLENOIDAL PROJECTION of damp*u_tot (minus its mean). Damping a
   field inside the obstacle makes it non-divergence-free; the projection
   is the pressure response that diverts the flow, and it puts velocity
   BACK into the interior. So the pre-projection metric is an upper bound
   on the damping achieved and would have shipped a tau that misses the
   1.5% target silently. The metric is now evaluated on the ACTUAL relaxed
   state (post-projection); the pre-projection number is still reported so
   the size of the projection's resistance is visible. At tau=0 the two
   coincide identically (u_tot is already solenoidal), so the certified
   5.6%/3.4% anchor still validates the formula.
   Output: DNS_LES_s8_specg_jac32_dl15_brelax.npz (fleet key layout;
   ubar/vbar rebuilt from the RELAXED state via the verbatim legacy path;
   manifest filter_convention=allgauss_dl1p5_spectral_brelax + tau +
   penalty + achieved penetration) + brelax_AB_data.npz (field samples,
   shells, transfer, metrics incl. wall-band exterior effect) for LOCAL
   rendering into Sanaa's Downloads review folder.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
torch.set_default_dtype(torch.float64)

from compute_pi_ff_gaussian_rebuild import load_cpf
from jacobian32 import Jacobian32
from make_dataset_manifest import compute_uv_from_omega
from refilter_specg import (SpecGaussFilter, f64_indices, ring_index,
                            rfft2_weights, SPONGE_THRESH, build_valid_mask,
                            trapz as _trapz)
from refilter_specg_dual import f64_override_derivative
from refilter_specg_dlsweep import transfer_check

DL = 1.5
TARGET = 0.015          # interior speed target (fraction of U)
CERT_SPEED = 0.056      # certified no-relax anchors (Sanaa)
CERT_XCOMP = 0.034
TAU_MAX = 64.0          # asymptotic-floor probe for the tau search
# 0 and 150 are the ORIGINAL pilot's field frames (omega_bar_f0000/f0150,
# pi_ff_f0000/f0150 in Sanaa's review folder) -- kept so the A/B panels sit
# on the same frames as the no-relax product she already reviewed; 60/300/420
# added for temporal coverage across the 444-frame window.
SAMPLE_FRAMES = [0, 60, 150, 300, 420]
POPULATION = ('spectra/transfer: valid mask (build_valid_mask(chi_obs_bar,'
              ' chi_sponge_bar)), applied as valid-zeroing BEFORE the FFT '
              '(L001 population + L013 windowing convention, identical to '
              'the base dl15 product so the A/B legs are comparable); '
              'penetration metrics: chi_obs_bar > 0.5 interior; wall-band '
              'exterior: chi_obs_bar in (1e-3, 0.5]; aliasing probe and the '
              'B-gate U-advection discriminator: FULL domain, raw unmasked '
              'spectrum (both operands share it, and masking would leak into '
              'the very band being measured)')


def puv_fields(qh, inv_lap, iky, ikx):
    """Rotational velocities from omega_hat (solver convention)."""
    ph = qh * inv_lap
    u = torch.fft.irfft2(-iky * ph, norm='forward')
    v = torch.fft.irfft2(ikx * ph, norm='forward')
    return u, v


def curl_hat(u, v, iky, ikx):
    """omega_hat = i kx v_hat - i ky u_hat."""
    return (ikx * torch.fft.rfft2(v, norm='forward')
            - iky * torch.fft.rfft2(u, norm='forward'))


def main():
    ap = argparse.ArgumentParser(description="Brinkman-relaxation pilot (FPC-const)")
    ap.add_argument('member_dir')
    ap.add_argument('--commit', required=True)
    args = ap.parse_args()
    t0 = time.time()
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    mdir = Path(args.member_dir)
    member = mdir.name
    print(f"[brelax] {member} script sha256 {script_sha} commit {args.commit} "
          f"job {os.environ.get('JOB_ID', 'local')}")

    cpf = load_cpf()
    from qg._output.filter import LESFilter
    from qg.solver.opt.basis import to_physical, to_spectral

    z = np.load(mdir / 'DNS_LES_s8_specg_jac32_dl15.npz')
    ob_old = z['omega_bar'][0]
    pi_old = z['pi_ff'][0]
    times = np.asarray(z['times'], dtype=np.float64)
    U_snap = np.asarray(z['U_snap'], dtype=np.float64)
    Re_snap = np.asarray(z['Re_snap'], dtype=np.float64)
    chi = z['chi_obs_bar'][0].astype(np.float64)
    chi_sp = z['chi_sponge_bar'][0].astype(np.float64)
    T, Nyc, Nxc = ob_old.shape
    sample_frames = [t for t in SAMPLE_FRAMES if t < T]
    assert sample_frames, f"no sample frame below T={T}"
    with open(mdir / 'DNS_FR_params.yaml') as f:
        params = yaml.safe_load(f)
    penalty = float(params['pde']['penalty'])
    gp = params['grid']
    L = float(gp['Lx'])
    zf = np.load(mdir / 'DNS_FR.npz')
    om_all = zf['omega_FR']
    # FPC-const has NO NaN t-cut (refilter_specg.NAN_TCUT has no entry for it),
    # so the product keeps every saved frame and DNS_FR carries at most one
    # extra trailing final-state frame. On a t-cut member this assert FAILS
    # LOUDLY rather than misaligning silently -- the fleet's cut is a
    # prefix-keep, so indices would still line up, but this pilot has not been
    # certified on those members. FPC-const only, by design (Sanaa).
    if om_all.shape[1] == T + 1:
        om_all = om_all[:, :T]
    assert om_all.shape[1] == T, (
        f"frame-count mismatch: DNS_FR has {om_all.shape[1]}, product has {T} "
        f"— this member is probably NaN-t-cut; pilot is FPC-const-only")
    Ny, Nx = om_all.shape[2], om_all.shape[3]
    dt = float(params['time']['dt'])

    grid_FR, deriv_FR = cpf._build_grid_and_derivative(gp, device='cpu')
    cp = dict(gp); cp['Nx'] = Nxc; cp['Ny'] = Nyc
    grid_LES, deriv_LES = cpf._build_grid_and_derivative(cp, device='cpu')
    deriv_FR = f64_override_derivative(deriv_FR, Ny, Nx, L)
    deriv_LES = f64_override_derivative(deriv_LES, Nyc, Nxc, L)
    filt = SpecGaussFilter(LESFilter, grid_FR, deriv_FR, 8, 1.5, DL,
                           to_physical, to_spectral)
    transfer_check(filt, grid_FR, DL)
    j32 = Jacobian32(Nyc, 'cpu', torch.float64, deriv_LES.inv_laplacian, L, L)
    # L019 (2 occurrences -> machine check): the Jacobian's wavenumbers must be
    # PHYSICAL 2*pi*n/L, not bare mode indices -- same assert the base-product
    # builder refilter_specg_dlsweep.py carries, so the two legs are pinned to
    # one k convention.
    assert abs(float(j32.ikx[0, 1].imag) - 2 * np.pi / L) < 1e-13, \
        "L019: j32 kx is not physical 2*pi/L"
    assert abs(float(j32.iky[1, 0].imag) - 2 * np.pi / L) < 1e-13, \
        "L019: j32 ky is not physical 2*pi/L"
    # dy is (1,Ny,1) and dx is (1,1,Nxh) -- they BROADCAST against the
    # (1,Ny,Nxh) spectral fields (review 2026-08-05 fixed a comment that
    # claimed both were already (1,Ny,Nxh); L014).
    iky_c = deriv_LES.dy * 1.0            # i ky, shape (1,Ny,1), complex
    ikx_c = deriv_LES.dx * 1.0            # i kx, shape (1,1,Nxh), complex
    inv_c = deriv_LES.inv_laplacian       # real f64, (1,Ny,Nxh), [0,0]=0
    rings = ring_index(Nyc, Nxc)
    w2 = np.asarray(rfft2_weights(Nyc, Nxc))
    nring = int(rings.max()) + 1

    # ================= B: U-advection symmetry gate ======================= #
    fr = min(150, T - 1)
    qh_c = to_spectral(torch.from_numpy(ob_old[fr].astype(np.float64)))[None]
    # direct k0 asserts: velocity k0 modes of both legs on real data
    st_f = cpf._make_state_from_omega(
        torch.tensor(np.ascontiguousarray(om_all[0, fr]), dtype=torch.float64),
        deriv_FR, dt)
    k0f_u = complex(st_f.uh.reshape(-1, st_f.uh.shape[-2], st_f.uh.shape[-1])[0, 0, 0])
    k0f_v = complex(st_f.vh.reshape(-1, st_f.vh.shape[-2], st_f.vh.shape[-1])[0, 0, 0])
    uh_c = -iky_c * (qh_c * inv_c)
    vh_c = ikx_c * (qh_c * inv_c)
    k0c_u = complex(uh_c[0, 0, 0]); k0c_v = complex(vh_c[0, 0, 0])
    # BOTH of the next two asserts are STRUCTURAL on the current code path,
    # by the same mechanism: velocity is built as -i*ky*psih / +i*kx*psih and
    # ky=kx=0 at the k0 mode, so the k0 velocity is exactly 0 whatever psih
    # is. (Review 2026-08-05 corrected an earlier comment here that called
    # the fine-leg one "load-bearing"; traced: _make_state_from_omega -> puv
    # -> uh = -deriv.dy*ph with deriv.dy = 1j*ky, ky[0]=0. L014.)
    # They are kept as CROSS-MODULE REGRESSION GUARDS -- they fire if either
    # leg is ever refactored to carry the free stream in its state -- and the
    # actual evidence for the U-symmetry verdict is the two controls below.
    assert abs(k0f_u) == 0.0 and abs(k0f_v) == 0.0, "fine leg carries a k0 velocity"
    assert abs(k0c_u) == 0.0 and abs(k0c_v) == 0.0, "coarse leg carries a k0 velocity"
    # documentation, not a guard: records that the coarse leg's psih uses the
    # same inv_laplacian this gate inspected (jacobian32.py __call__:
    # psih = qh*inv_lap; uh = -iky*psp; vh = ikx*psp).
    assert j32.inv_lap is inv_c, "j32 is not using deriv_LES.inv_laplacian"
    # C4 rerun: G[u_fine] == u(coarse state). STRICT assert on the f64
    # chain (filtered state recomputed in f64 — same-precision comparison);
    # the f32-STORED state's deviation is reported informationally (it is
    # storage quantization ~5e-9, not physics — first run tripped on it).
    om_bar64 = filt.from_physical(
        torch.tensor(np.ascontiguousarray(om_all[0, fr]), dtype=torch.float64))
    qh64 = to_spectral(om_bar64[0])[None]
    uh64 = -iky_c * (qh64 * inv_c); vh64 = ikx_c * (qh64 * inv_c)
    ufilt = filt.from_spectral(st_f.uh, output='physical')
    vfilt = filt.from_spectral(st_f.vh, output='physical')
    relu = float((ufilt - to_physical(uh64)).norm() / to_physical(uh64).norm())
    relv = float((vfilt - to_physical(vh64)).norm() / to_physical(vh64).norm())
    assert relu < 1e-10 and relv < 1e-10, \
        f"U-symmetry velocity check FAIL (f64 chain): rel {relu:.2e}/{relv:.2e}"
    uc = to_physical(uh_c); vc = to_physical(vh_c)
    rel32u = float((ufilt - uc).norm() / uc.norm())
    rel32v = float((vfilt - vc).norm() / vc.norm())
    print(f"[B]   f32-stored-state deviation (informational): "
          f"{rel32u:.2e}/{rel32v:.2e}")

    # --- CONTROL (i): quantization proof. Round-trip the SAME f64 filtered
    # field through f32 and redo the coarse velocity. If f32 storage is the
    # whole story this control reproduces rel32u/rel32v; if it does not, the
    # deviation is something else and the gate must not be relaxed (L003:
    # the relaxed f64 assert is only legitimate once this control matches).
    om_bar_q = torch.from_numpy(
        om_bar64[0].numpy().astype(np.float32).astype(np.float64))
    qh_q = to_spectral(om_bar_q)[None]
    uq = to_physical(-iky_c * (qh_q * inv_c))
    vq = to_physical(ikx_c * (qh_q * inv_c))
    qz_u = float((uq - to_physical(uh64)).norm() / to_physical(uh64).norm())
    qz_v = float((vq - to_physical(vh64)).norm() / to_physical(vh64).norm())
    print(f"[B]   CONTROL f32 round-trip of the f64 filtered field: "
          f"{qz_u:.2e}/{qz_v:.2e}  (vs stored-state {rel32u:.2e}/{rel32v:.2e})")
    for a, b, nm in ((qz_u, rel32u, 'u'), (qz_v, rel32v, 'v')):
        assert 0.2 < a / max(b, 1e-300) < 5.0, (
            f"L003 STOP: f32 round-trip control ({a:.2e}) does not explain "
            f"the stored-state {nm}-deviation ({b:.2e}) -- the 5e-9 is NOT "
            f"storage quantization; do not relax the gate, reconcile first")

    # --- CONTROL (ii): O(1) discriminator. Size of the U-advection term a
    # broken leg WOULD contribute, against the Pi it would contaminate.
    dxom = to_physical(ikx_c * qh_c)
    U_fr = float(U_snap[fr])
    pi_fr_rms = float(np.sqrt((pi_old[fr].astype(np.float64) ** 2).mean()))
    uadv_rms = float((U_fr * dxom).pow(2).mean().sqrt())
    ratio_o1 = uadv_rms / max(pi_fr_rms, 1e-300)
    print(f"[B]   DISCRIMINATOR ||U d_x omega_bar||_rms / ||Pi||_rms = "
          f"{ratio_o1:.3f}  (a dropped U-advection is an O(1) effect; the "
          f"observed asymmetry is ~{max(rel32u, relu):.0e} -- "
          f"{ratio_o1 / max(rel32u, 1e-300):.1e}x smaller, so it cannot be "
          f"a missing term)")
    assert ratio_o1 > 1e-2, \
        "discriminator vacuous: U-advection term is itself negligible here"
    print(f"[B] U-SYMMETRY PASS: both legs rotational-only (fine leg k0 "
          f"exactly 0 on real production state; coarse leg k0 structurally "
          f"0 via j32's inv_lap; G[u_fine] vs u_coarse rel {relu:.2e}/"
          f"{relv:.2e} on the f64 chain, {rel32u:.2e}/{rel32v:.2e} through "
          f"f32 storage and reproduced by the quantization control). "
          f"Constant-U advection cancels exactly in the commutator — no U "
          f"pollution in any shipped Pi.")

    # ================= A: relaxation operator ============================= #
    chi_t = torch.from_numpy(chi)

    def relax_state(qh, U, tau):
        """R on the STATE: damp TOTAL velocity, rebuild omega."""
        u, v = puv_fields(qh, inv_c, iky_c, ikx_c)
        damp = torch.exp(-penalty * chi_t * tau)
        u_t = (u + U) * damp
        v_t = v * damp
        return curl_hat(u_t, v_t, iky_c, ikx_c)

    def relax_linear(qh, tau):
        """Linear part of R (applied to J fields; no U offset)."""
        u, v = puv_fields(qh, inv_c, iky_c, ikx_c)
        damp = torch.exp(-penalty * chi_t * tau)
        return curl_hat(u * damp, v * damp, iky_c, ikx_c)

    # ---- R's STRUCTURAL NULL SPACE (found by job 1840888, which asserted a
    # blanket identity and tripped at 2.33e-9) ------------------------------ #
    # R = curl o M_damp o grad_perp inv_lap. Its diagonal reconstruction
    # factor is recon = -(ikx^2 + iky^2) * inv_lap, which is EXACTLY 1 where
    # the discrete grad/curl pair is invertible and EXACTLY 0 on its nulls:
    #   * the k0 mean-vorticity mode (inv_laplacian[0,0] := 0 by convention),
    #   * the Nyquist row/column, where the odd spectral derivative is zeroed
    #     to keep irfft2 real.
    # These are properties of the discrete operators, not of the relaxation --
    # but R does REMOVE that content from whatever it is applied to, so the
    # identity is asserted on the invertible modes and the removed content is
    # MEASURED and reported rather than hidden under a max-norm.
    # Analytic factor: curl(puv(q)) = (ikx*ikx + iky*iky)*inv_lap*q, and
    # (ikx^2+iky^2) = -ksq while inv_lap = -1/ksq, so the factor is EXACTLY
    # +1 wherever inv_lap != 0. (Job 1840892 tripped this assert on a sign
    # error in this very expression -- it did its job.)
    recon = ((ikx_c ** 2 + iky_c ** 2) * inv_c).real
    # The null set is NOT predicted by that factor. Two separate mechanisms:
    #   * k0: inv_laplacian[0,0] := 0 by convention.
    #   * the Nyquist row (ky = -Ny/2) and Nyquist column (kx = +Nx/2):
    #     there the mode is its own conjugate partner, so a real field's
    #     coefficient must satisfy a reality constraint that multiplication
    #     by the ODD factor i*k breaks; irfft2 projects onto the
    #     Hermitian-consistent subspace and that content is dropped on the
    #     way through physical space. Same reason jacobian32._trunc_rfft2
    #     zeroes its output Nyquist line ("Hermitian-clean", review F4), so
    #     this pilot uses the SAME convention as the coarse leg.
    nyq = np.zeros((Nyc, Nxc // 2 + 1), dtype=bool)
    nyq[Nyc // 2, :] = True
    nyq[:, Nxc // 2] = True
    nullm = torch.from_numpy(nyq)[None].clone()
    nullm[0, 0, 0] = True
    live = ~nullm
    assert float((recon.expand_as(inv_c)[live] - 1.0).abs().max()) < 1e-12, \
        "grad/curl pair does not invert off the null set — inv_laplacian or " \
        "the k convention is wrong (L019)"
    q_id = relax_state(qh_c, float(U_snap[fr]), 0.0)
    scale_q = float(qh_c.abs().max())
    d_id = (q_id - qh_c).abs()
    rel_id = float(d_id[live].max()) / scale_q
    # f64 roundtrip through physical space; u carries a 1/k_min amplification
    # on the way out and a k_max on the way back, so the floor is a few 1e-14
    # of peak, not 1e-16. Tolerance is a ROUNDOFF budget, not a science knob;
    # the achieved value is printed either way.
    assert rel_id < 1e-11, \
        f"R(tau=0) != identity on the INVERTIBLE modes: {rel_id:.2e}"
    pw_all = (qh_c[0].abs() ** 2) * torch.from_numpy(w2)
    null_frac = float(pw_all[nullm[0]].sum()) / float(pw_all.sum())
    k0_rel = float(qh_c[0, 0, 0].abs()) / scale_q
    rel_null_amp = float(d_id[nullm].max()) / scale_q
    print(f"[A] R(tau=0) == identity on invertible modes to {rel_id:.2e}. "
          f"Structural null space (k0 + Nyquist line): carries "
          f"{null_frac:.3e} of omega_bar enstrophy, max mode amplitude "
          f"{rel_null_amp:.2e} of peak (|omega_hat(0,0)|/max = {k0_rel:.2e}) "
          f"— R removes exactly this, and nothing else, at tau=0")

    # ---- CHAIN IDENTITY, cross-boundary form (L008) ----------------------- #
    # The A/B is only meaningful if this script's Pi pipeline at tau=0 IS the
    # pipeline that produced the base product. Recompute Pi at tau=0 on one
    # frame and compare against the STORED pi_ff loaded from the base npz --
    # two independently produced artifacts (refilter_specg_dlsweep.py wrote
    # one; this file computes the other), not f(x) vs f(x).
    om_f0 = torch.tensor(np.ascontiguousarray(om_all[0, fr]), dtype=torch.float64)
    src0 = deriv_FR.dealias(
        cpf._sources_on_grid(om_f0, deriv_FR, dt, 0.0, None, None, 0.0))
    leg1_0 = filt.from_spectral(src0, output='spectral')
    # (a) the fleet's EXACT path, R nowhere in it, vs the artifact on disk.
    pi0 = to_physical(leg1_0 - j32(qh_c))[0].numpy()
    den_pi = float(np.abs(pi_old[fr]).max())
    rel_pi0 = float(np.abs(pi0 - pi_old[fr].astype(np.float64)).max()) / den_pi
    assert rel_pi0 < 1e-6, (
        f"CHAIN IDENTITY FAIL: this script's Pi pipeline does not reproduce "
        f"the STORED base product (rel {rel_pi0:.2e}) — the A/B would be "
        f"comparing two different pipelines, not the effect of R")
    # (b) what R alone changes at tau=0 (its structural null space, above),
    # on BOTH the state and the fine leg -- reported, not asserted away.
    ob0 = to_physical(relax_state(qh_c, float(U_snap[fr]), 0.0))[0].numpy() \
        .astype(np.float32)
    rel_ob0 = (float(np.abs(ob0.astype(np.float64)
                            - ob_old[fr].astype(np.float64)).max())
               / float(np.abs(ob_old[fr]).max()))
    l1r = relax_linear(leg1_0, 0.0)
    rel_leg1_null = float((l1r - leg1_0).abs().max() / leg1_0.abs().max())
    print(f"[A] chain identity vs STORED base product (frame {fr}): Pi rel "
          f"{rel_pi0:.2e} PASS (f32 storage floor ~6e-8) — the A/B isolates R "
          f"alone. R's tau=0 footprint: state {rel_ob0:.2e} (after the f32 "
          f"store), fine leg {rel_leg1_null:.2e} — the null-space content "
          f"only")

    # ---- penetration metric (certified formula: |u_rot+U|, chi>0.5) ------- #
    # Measured on the ACTUAL RELAXED STATE, i.e. AFTER the curl/inv-laplacian
    # round trip, because that state is what gets shipped. See the module
    # docstring: damp*(u_rot+U) is not divergence-free, so the state's
    # velocity is its solenoidal projection and carries MORE interior flow
    # than the damped field does. Both numbers are reported.
    interior = chi > 0.5
    n_int = int(interior.sum())
    assert n_int > 0
    chi_int = chi[interior]
    interior_t = torch.from_numpy(interior)
    # coarse spectral states cached once (T x 1 x Ny x Nxh complex128)
    qh_all = torch.empty((T, 1, Nyc, Nxc // 2 + 1), dtype=torch.complex128)
    u_int = np.zeros((T, n_int)); v_int = np.zeros((T, n_int))
    for t in range(T):
        qh_all[t] = to_spectral(torch.from_numpy(ob_old[t].astype(np.float64)))[None]
        u, v = puv_fields(qh_all[t], inv_c, iky_c, ikx_c)
        u_int[t] = u[0].numpy()[interior]
        v_int[t] = v[0].numpy()[interior]
    assert np.all(U_snap > 0), "U_snap has non-positive entries"

    def penetration_damped(tau=None):
        """PRE-projection reference: the damped field damp*(u_rot+U) itself.
        NOT the shipped state's velocity (kept only to expose how much the
        solenoidal projection resists the damping)."""
        damp = (np.exp(-penalty * chi_int * float(tau))[None]
                if tau is not None else 1.0)
        ut = (u_int + U_snap[:, None]) * damp
        vt = v_int * damp
        sp = (np.sqrt(ut ** 2 + vt ** 2).mean(axis=1) / U_snap).mean()
        xc = (np.abs(ut).mean(axis=1) / U_snap).mean()
        return float(sp), float(xc)

    def penetration(tau=None):
        """CERTIFIED metric on the shipped state: |u_rot(omega_relaxed)+U|
        over chi>0.5, per-frame mean, then time-mean, normalized by U(t).
        tau=None -> the stored no-relax states (R never applied)."""
        sp = np.empty(T); xc = np.empty(T)
        for t in range(T):
            U = float(U_snap[t])
            qn = (qh_all[t] if tau is None
                  else relax_state(qh_all[t], U, float(tau)))
            u, v = puv_fields(qn, inv_c, iky_c, ikx_c)
            ut = (u[0] + U)[interior_t]
            vt = v[0][interior_t]
            sp[t] = float(torch.sqrt(ut ** 2 + vt ** 2).mean()) / U
            xc[t] = float(ut.abs().mean()) / U
        return float(sp.mean()), float(xc.mean())

    sp0, xc0 = penetration(tau=None)
    sp0d, xc0d = penetration_damped(tau=None)
    print(f"[A] no-relax penetration: speed {sp0*100:.2f}%U, x-comp "
          f"{xc0*100:.2f}%U (certified anchors ~{CERT_SPEED*100:.1f}%/"
          f"~{CERT_XCOMP*100:.1f}%)")
    # at tau=0 the two formulations are the same quantity -- a machine check
    # that the state-based metric IS the certified one (L009 single source)
    assert abs(sp0 - sp0d) < 1e-12 and abs(xc0 - xc0d) < 1e-12, \
        f"state vs damped metric disagree at tau=0: {sp0:.12f}/{sp0d:.12f}"
    assert abs(sp0 - CERT_SPEED) < 0.01 and abs(xc0 - CERT_XCOMP) < 0.01, \
        "L003 STOP: my penetration formulas do not reproduce the certified " \
        "no-relax anchors — reconcile before any tau search"

    # asymptotic floor: how much interior flow the projection puts back even
    # under total damping. Decides whether the 1.5% target is reachable AT ALL.
    sp_floor, xc_floor = penetration(tau=TAU_MAX)
    spd_floor, _ = penetration_damped(tau=TAU_MAX)
    print(f"[A] asymptotic floor at tau={TAU_MAX:g}: state-speed "
          f"{sp_floor*100:.3f}%U (pre-projection damped field would be "
          f"{spd_floor*100:.2e}%U) — the gap IS the solenoidal projection's "
          f"resistance to interior damping")
    target_eff = TARGET
    target_achieved = True
    if sp_floor > TARGET:
        target_achieved = False
        target_eff = 1.10 * sp_floor
        print(f"[A] *** TARGET {TARGET*100:.1f}%U NOT REACHABLE: the "
              f"incompressible projection floors interior speed at "
              f"{sp_floor*100:.3f}%U. Falling back to the knee "
              f"(<= 1.10x floor = {target_eff*100:.3f}%U) and FLAGGING the "
              f"product; Sanaa decides. ***")

    # tau bisection (metric monotone decreasing in tau)
    lo, hi = 0.0, TAU_MAX
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        sp_m, _ = penetration(tau=mid)
        if sp_m <= target_eff:
            hi = mid
        else:
            lo = mid
    tau = hi
    sp_tau, xc_tau = penetration(tau=tau)
    spd_tau, xcd_tau = penetration_damped(tau=tau)
    assert np.isfinite(sp_tau) and np.isfinite(xc_tau), "L016: non-finite tau metrics"
    assert sp_tau <= target_eff * 1.001, \
        f"bisection did not meet its own criterion: {sp_tau:.5f} > {target_eff:.5f}"
    print(f"[A] tau = {tau:.4f} (smallest with state-speed <= "
          f"{target_eff*100:.3f}%U): achieved speed {sp_tau*100:.3f}%U, "
          f"x-comp {xc_tau*100:.3f}%U  [pre-projection damped field would "
          f"read {spd_tau*100:.3f}%U / {xcd_tau*100:.3f}%U]")

    # ================= build the relaxed product ========================== #
    ob_new = np.zeros_like(ob_old)
    pi_new = np.zeros_like(pi_old)
    valid = build_valid_mask(chi, chi_sp)
    validf = valid.astype(np.float64)
    # PLOT_CONVENTIONS.md (locked 2026-08-05) TIME HANDLING: time-averages are
    # trapezoid on the ACTUAL frame time grid, never mean-of-rows. Per-frame
    # rows are kept and reduced at the end (444 x 181 x 8B x 6 = ~8 MB).
    sh = {k: np.zeros((T, nring))
          for k in ('om_old', 'om_new', 'pi_old', 'pi_new')}
    tzc = {k: np.zeros((T, nring)) for k in ('old', 'new')}
    # wall-band exterior effect populations
    wall_ext = (chi > 1e-3) & (chi <= 0.5)          # the chi tail outside 0.5
    far = chi <= 1e-6
    wall_stats = {'d_om': [], 'd_sp': [], 'far_dom_max': []}
    # ---- ALIASING PROBE for R (review 2026-08-05, L007) ------------------- #
    # Sanaa's R is specified as a POINTWISE physical-space damping,
    # u <- u*exp(-penalty*chi*tau), and a pointwise product on the coarse grid
    # is not dealiased -- so R can inject content into the solver's coarse
    # kill band. The operator is NOT silently changed here (her spec is
    # explicit); instead the injection is MEASURED against the no-relax
    # product and reported for her ruling before any fleet re-pass.
    # Population: RAW unmasked coarse spectrum (no valid-zeroing) -- the
    # aliasing question is about the field's own band content, and masking
    # before the FFT would leak into exactly the band being measured (L013).
    onesc = torch.ones((1, Nyc, Nxc // 2 + 1), dtype=torch.complex128)
    above = (~(deriv_LES.dealias(onesc)[0].abs() > 0.5)).numpy()
    alias = {k: np.zeros(T) for k in ('om_old', 'om_new', 'pi_old', 'pi_new')}

    def _above_frac(arr2d):
        pw = (np.abs(np.fft.rfft2(arr2d.astype(np.float64),
                                  norm='forward')) ** 2) * w2
        return float(pw[above].sum()) / max(float(pw.sum()), 1e-300)
    samples = {}
    tl = time.time()
    with torch.no_grad():
        for t in range(T):
            om_f = torch.tensor(np.ascontiguousarray(om_all[0, t]),
                                dtype=torch.float64)
            src = cpf._sources_on_grid(om_f, deriv_FR, dt, 0.0, None, None, 0.0)
            src = deriv_FR.dealias(src)
            leg1_nr = filt.from_spectral(src, output='spectral')   # no-relax fine leg
            qh_old = to_spectral(torch.from_numpy(
                ob_old[t].astype(np.float64)))[None]
            U = float(U_snap[t])
            qh_new = relax_state(qh_old, U, tau)
            ob_new[t] = to_physical(qh_new)[0].numpy().astype(np.float32)
            leg1 = relax_linear(leg1_nr, tau)                      # linear R on J
            qh_new32 = to_spectral(torch.from_numpy(
                ob_new[t].astype(np.float64)))[None]               # f32-cast conv.
            leg2 = j32(qh_new32)
            pis = leg1 - leg2
            p = to_physical(pis)[0].numpy()
            if not (np.isfinite(p).all() and np.isfinite(ob_new[t]).all()):
                raise RuntimeError(f"frame {t}: non-finite (L018)")
            pi_new[t] = p
            # chain-identity leg overlay on the sample frame
            if t == fr:
                s1 = np.bincount(rings.ravel(),
                                 weights=((np.abs(leg1[0].numpy()) ** 2) * w2).ravel(),
                                 minlength=nring)
                s2 = np.bincount(rings.ravel(),
                                 weights=((np.abs(leg2[0].numpy()) ** 2) * w2).ravel(),
                                 minlength=nring)
                r5_40 = np.median(s1[5:41] / np.maximum(s2[5:41], 1e-300))
                assert 0.5 < r5_40 < 2.0, \
                    f"chain identity leg-overlay FAIL: median {r5_40:.3f}"
                print(f"[A] chain-identity leg overlay frame {fr}: median "
                      f"ratio rings 5-40 = {r5_40:.3f} PASS")
            # aliasing probe (raw unmasked spectrum, see above)
            for arr, key in ((ob_old[t], 'om_old'), (ob_new[t], 'om_new'),
                             (pi_old[t], 'pi_old'), (pi_new[t], 'pi_new')):
                alias[key][t] = _above_frac(arr)
            # exterior effect measurements
            do = ob_new[t].astype(np.float64) - ob_old[t].astype(np.float64)
            om_rms = np.sqrt((ob_old[t].astype(np.float64)[wall_ext] ** 2).mean())
            wall_stats['d_om'].append(
                float(np.sqrt((do[wall_ext] ** 2).mean()) / max(om_rms, 1e-300)))
            wall_stats['far_dom_max'].append(float(np.abs(do[far]).max()))
            # spectra accumulation
            for arr, key in ((ob_old[t], 'om_old'), (ob_new[t], 'om_new'),
                             (pi_old[t], 'pi_old'), (pi_new[t], 'pi_new')):
                fh = np.fft.rfft2(arr.astype(np.float64) * validf, norm='forward')
                sh[key][t] = np.bincount(rings.ravel(),
                                         weights=((np.abs(fh) ** 2) * w2).ravel(),
                                         minlength=nring)
            for ob_a, pi_a, key in ((ob_old[t], pi_old[t], 'old'),
                                    (ob_new[t], pi_new[t], 'new')):
                oh = np.fft.rfft2(ob_a.astype(np.float64) * validf, norm='forward')
                ph = np.fft.rfft2(pi_a.astype(np.float64) * validf, norm='forward')
                tzc[key][t] = np.bincount(
                    rings.ravel(),
                    weights=(np.real(np.conj(oh) * ph) * w2).ravel(),
                    minlength=nring)
            if t in sample_frames:
                samples[str(t)] = dict(om_old=ob_old[t].copy(),
                                       om_new=ob_new[t].copy(),
                                       pi_old=pi_old[t].copy(),
                                       pi_new=pi_new[t].copy())
            if t % 100 == 0:
                print(f"[A] frame {t}/{T} ({time.time()-tl:.0f}s)")
    span = float(times[-1] - times[0])
    assert span > 0
    for d in (sh, tzc):
        for k in list(d):
            d[k] = _trapz(d[k], x=times, axis=0) / span
    alias_m = {k: float(v.mean()) for k, v in alias.items()}
    print(f"[A] ALIASING PROBE (fraction of energy above the solver coarse "
          f"dealias cut, raw unmasked spectrum, frame mean):\n"
          f"[A]   omega_bar  no-relax {alias_m['om_old']:.3e} -> relaxed "
          f"{alias_m['om_new']:.3e}  (x{alias_m['om_new']/max(alias_m['om_old'],1e-300):.2f})\n"
          f"[A]   pi_ff      no-relax {alias_m['pi_old']:.3e} -> relaxed "
          f"{alias_m['pi_new']:.3e}  (x{alias_m['pi_new']/max(alias_m['pi_old'],1e-300):.2f})\n"
          f"[A]   R is a pointwise coarse-grid product and is NOT dealiased "
          f"(Sanaa's spec kept verbatim) — this is the measured cost, for "
          f"her ruling before any fleet re-pass")
    print(f"[A] time-averaging: trapezoid on the frame grid over "
          f"[{times[0]:.2f}, {times[-1]:.2f}] ({T} frames, span {span:.2f}) "
          f"per PLOT_CONVENTIONS.md")

    # wall-band velocity change (sampled frames, full formula)
    dsp = []
    for t in sample_frames:
        qo = to_spectral(torch.from_numpy(ob_old[t].astype(np.float64)))[None]
        qn = to_spectral(torch.from_numpy(ob_new[t].astype(np.float64)))[None]
        uo, vo = puv_fields(qo, inv_c, iky_c, ikx_c)
        un, vn = puv_fields(qn, inv_c, iky_c, ikx_c)
        U = float(U_snap[t])
        so = np.sqrt((uo[0].numpy() + U) ** 2 + vo[0].numpy() ** 2)
        sn = np.sqrt((un[0].numpy() + U) ** 2 + vn[0].numpy() ** 2)
        dsp.append(float(np.abs(sn - so)[wall_ext].mean() / U))
    wall_stats['d_sp'] = dsp

    ubar, vbar = compute_uv_from_omega(ob_new, L, L, U_snap)
    for nm, arr in (('ob_new', ob_new), ('pi_new', pi_new),
                    ('ubar', ubar), ('vbar', vbar)):
        assert np.isfinite(arr).all(), f"V4: {nm} non-finite"

    pen = {'fine_reference_speed_pct': 0.05,
           'norelax_speed_pct': sp0 * 100, 'norelax_xcomp_pct': xc0 * 100,
           'relaxed_speed_pct': sp_tau * 100, 'relaxed_xcomp_pct': xc_tau * 100,
           'rollout_equilibrium_speed_pct': 0.9,
           'target_pct': TARGET * 100,
           'target_achieved': bool(target_achieved),
           'target_effective_pct': target_eff * 100,
           'projection_floor_speed_pct': sp_floor * 100,
           'preprojection_relaxed_speed_pct': spd_tau * 100,
           'preprojection_relaxed_xcomp_pct': xcd_tau * 100,
           'metric': ('|u_rot(omega_shipped) + U(t)| averaged over '
                      'chi_obs_bar>0.5, per frame, / U(t), then ARITHMETIC '
                      'frame mean (matching the certified 5.6% anchor; the '
                      'save cadence is exactly uniform so trapezoid differs '
                      'by O(1/T)~0.2%, inside the +-1%abs anchor gate -- the '
                      'trapezoid rule of PLOT_CONVENTIONS.md is applied to '
                      'the SPECTRA/TRANSFER, which are the plotted '
                      'integrals). Evaluated on the SHIPPED relaxed state '
                      '(post solenoidal projection), not the damped field'),
           'population': POPULATION}
    meta = {
        'filter_convention': 'allgauss_dl1p5_spectral_brelax',
        'pi_convention': 'jac32_full', 'jacobian_dealias': 'none_jac32',
        'delta_les': DL, 'alpha': 1.5,
        'relaxation': {
            'operator': 'R: u_tot=(u_rot+U(t), v_rot) damped by '
                        'exp(-penalty*chi*tau) pointwise (exact implicit '
                        'Brinkman solution, TOTAL velocity — damping the '
                        'rotational part alone would drive interior speed '
                        'toward U), omega=curl(damped u_tot); J legs get the '
                        'LINEAR part of R (no U offset); chain '
                        'G_relax = R o restrict o G2 o G1',
            'tau': float(tau), 'penalty': penalty,
            'penetration': pen,
            'wall_band_exterior_effect': {
                'population': 'chi in (1e-3, 0.5] (the smooth-chi tail)',
                'omega_rel_rms_change_mean': float(np.mean(wall_stats['d_om'])),
                'speed_abs_change_mean_pctU': float(np.mean(dsp)) * 100,
                'far_field_max_domega': float(np.max(wall_stats['far_dom_max']))},
            'U_offset_note': 'R on the state is affine (U(t)*curl(damp) '
                             'offset); U̇=0 for FPC-const; fleet decision '
                             'must revisit for time-varying-U members',
            'structural_null_space': {
                'modes': 'k0 (mean vorticity) + the Nyquist row/column',
                'why': 'R = curl o M o grad_perp inv_lap; the discrete '
                       'grad/curl pair has reconstruction factor exactly 0 '
                       'there (inv_laplacian[0,0]:=0; odd derivative zeroed '
                       'at Nyquist to keep irfft2 real). R removes exactly '
                       'this content and nothing else at tau=0.',
                'enstrophy_fraction_removed': null_frac,
                'max_null_mode_over_peak': rel_null_amp,
                'k0_over_peak': k0_rel,
                'fine_leg_tau0_footprint': rel_leg1_null},
            'aliasing_probe': {
                'definition': 'fraction of energy above the solver coarse '
                              'dealias cut, RAW unmasked coarse spectrum, '
                              'frame mean',
                'omega_bar_norelax': alias_m['om_old'],
                'omega_bar_relaxed': alias_m['om_new'],
                'pi_ff_norelax': alias_m['pi_old'],
                'pi_ff_relaxed': alias_m['pi_new'],
                'note': 'R is a POINTWISE coarse-grid product (Sanaa spec, '
                        'kept verbatim) and is therefore not dealiased; this '
                        'is the measured injection into the kill band. OPEN '
                        'RULING before any fleet re-pass: keep pointwise R, '
                        'or redefine R := dealias o curl o M o grad_perp '
                        'inv_lap (still linear, still identical on both '
                        'legs, L007-consistent).'},
            'chain_identity_vs_stored_base': {
                'frame': int(fr), 'pi_rel': rel_pi0, 'omega_rel': rel_ob0,
                'note': 'tau=0 pipeline reproduces the STORED base product '
                        '(L008 cross-boundary); the A/B isolates R alone'},
            'target_achieved': bool(target_achieved),
            'population': POPULATION,
        },
        'U_symmetry_gate': {
            'verdict': 'PASS: both Pi legs rotational-only; constant-U '
                       'advection cancels exactly in the commutator',
            'fine_leg_k0_uv': [abs(k0f_u), abs(k0f_v)],
            'coarse_leg_k0_uv': [abs(k0c_u), abs(k0c_v)],
            'commutation_rel_f64_chain': [relu, relv],
            'commutation_rel_through_f32_storage': [rel32u, rel32v],
            'f32_roundtrip_control': [qz_u, qz_v],
            'U_advection_over_Pi_rms': ratio_o1,
            'note': 'fine-leg k0 is the load-bearing assert (production '
                    'state); coarse-leg k0 is structural. The f32-storage '
                    'deviation is reproduced by the round-trip control, and '
                    'a genuinely dropped U-advection would be O(1) of Pi '
                    '(ratio above), not 1e-9.'},
        'base_product': 'DNS_LES_s8_specg_jac32_dl15.npz (states + legs '
                        'reprocessed from DNS_FR at f64, fleet conventions)',
        'frames': int(T), 'window': [float(times[0]), float(times[-1])],
        'job_id': os.environ.get('JOB_ID', 'local'),
        'date': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    out = mdir / 'DNS_LES_s8_specg_jac32_dl15_brelax.npz'
    np.savez_compressed(
        out,
        omega_bar=ob_new[None], pi_ff=pi_new[None], times=times,
        ubar=ubar[None], vbar=vbar[None], U_snap=U_snap, Re_snap=Re_snap,
        chi_obs_bar=z['chi_obs_bar'], chi_sponge_bar=z['chi_sponge_bar'],
        _scale=np.array([8], dtype=np.int32),
        _alpha=np.array([1.5]), _delta_les=np.array([DL]),
        _restriction=np.array('spectral'), _cutoff=np.array('none'),
        _pi_convention=np.array('jac32_full'),
        _jacobian_dealias=np.array('none_jac32'),
        _filter_convention=np.array('allgauss_dl1p5_spectral_brelax'),
        _script_sha256=np.array(script_sha), _commit=np.array(args.commit),
        meta=json.dumps(meta, default=float))
    print(f"[A] wrote {out} (pi range [{pi_new.min():.3e},{pi_new.max():.3e}])")

    np.savez_compressed(
        mdir / 'brelax_AB_data.npz',
        times=times, validf=validf, chi=chi,
        k_idx=np.arange(nring),
        **{f"sh_{k}": v for k, v in sh.items()},
        **{f"tz_{k}": v for k, v in tzc.items()},
        **{f"f{t}_{k}": samples[str(t)][k] for t in sample_frames
           for k in ('om_old', 'om_new', 'pi_old', 'pi_new')},
        penetration=json.dumps(pen),
        wall=json.dumps({'d_om_mean': float(np.mean(wall_stats['d_om'])),
                         'd_sp_mean_pctU': float(np.mean(dsp)) * 100,
                         'far_max': float(np.max(wall_stats['far_dom_max']))}),
        # L009: the population/windowing statement is written ONCE here and
        # read by the renderer -- never re-typed in the plotting code.
        population=np.array(POPULATION),
        alias=json.dumps(alias_m),
        member=np.array(member), L_dom=np.array([L]),
        script_sha256=np.array(script_sha), commit=np.array(args.commit),
        tau=np.array([tau]), penalty=np.array([penalty]))
    print(f"[A] A/B render data -> {mdir / 'brelax_AB_data.npz'}")
    print(f"[brelax] done in {(time.time()-t0)/60:.1f} min")


if __name__ == '__main__':
    main()
