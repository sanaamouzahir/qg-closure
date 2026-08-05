"""jacobian32.py -- 3/2-rule padded DIVERGENCE-FORM Jacobian (Sanaa spec
2026-08-04, case #2).

J = dx(u*om) + dy(v*om), products FIRST, on a padded 768^2 grid:
  1. pad om_hat, psi_hat from 512^2 rfft2 (512, 257) to 768^2 (768, 385):
     zero the Nyquist row/col (k=+-256) for Hermitian symmetry, embed.
  2. velocities SPECTRALLY on the padded grid: u_hat = -i ky psi_hat,
     v_hat = +i kx psi_hat (the solver's own convention: u=-dpsi/dy,
     v=+dpsi/dx via derivative.dx/dy = i k).
  3. multiply in PHYSICAL space at 768^2: F_x = u*om, F_y = v*om --
     the aliasing-critical step; products of |k|<=256 content are exact
     on the 3/2 grid.
  4. forward-FFT the fluxes, differentiate spectrally:
     J_hat = i kx F_x_hat + i ky F_y_hat (differentiate/truncate commute:
     both diagonal).
  5. truncate to the 512^2 mode set -- retains ALL modes below
     Nyquist; the ambiguous +-N/2 line is zeroed on BOTH ends (F4,
     Hermitian cleanliness); no 2/3 truncation anywhere.
Normalization: with the solver's norm='forward' FFT convention the padded
coefficients are the same Fourier coefficients, so NO (M/N)^2 factor is
expected -- assert (b) DECIDES empirically (per spec: don't reason, test).

Startup asserts (hard gates, recorded in the manifest):
 (a) conservation <om J> = <psi J> = 0 on a random solenoidal test field
     (u derived FROM psi, never independently -- doubles as the
     solenoidality check; divergence form conserves only because
     div u = 0);
 (b) low-pass agreement: field with content strictly below k=170
     (CONSERVATIVE -- the solver mask cuts at ~241; the 242-255
     annulus is exponentially dead in the test field) -> padded J ==
     the OLD masked-advective J, rtol 1e-12;
 (c) alias test: random near-Nyquist annulus field -> 3/2-padded J ==
     2x-padded exact reference (alias error is pad-size-dependent),
     rtol 1e-12, plus a vacuity guard on the reference magnitude
     (the original single-shell test was analytically zero);
 (d) equivalence: padded divergence-form == padded ADVECTIVE-form
     (u.grad om) to machine precision (differ only by om*div u = 0 --
     free extra certification).
"""
import numpy as np
import torch


def _pad_rfft2(fh, N, M):
    """(B, N, N//2+1) rfft2 -> (B, M, M//2+1), Nyquist row/col zeroed."""
    B = fh.shape[0]
    out = torch.zeros((B, M, M // 2 + 1), dtype=fh.dtype, device=fh.device)
    h = N // 2                        # 256
    g = fh.clone()
    g[:, h, :] = 0                    # ky = -256 Nyquist row
    g[:, :, h] = 0                    # kx = +256 Nyquist col
    out[:, :h, :h + 1] = g[:, :h, :h + 1]          # ky >= 0
    out[:, M - h:, :h + 1] = g[:, N - h:, :h + 1]  # ky < 0
    return out


def _trunc_rfft2(fh, M, N):
    """(B, M, M//2+1) -> (B, N, N//2+1), keep the full 512^2 mode set."""
    B = fh.shape[0]
    out = torch.zeros((B, N, N // 2 + 1), dtype=fh.dtype, device=fh.device)
    h = N // 2
    out[:, :h, :h + 1] = fh[:, :h, :h + 1]
    out[:, N - h:, :h + 1] = fh[:, M - h:, :h + 1]
    # review F4: keep the OUTPUT Nyquist line zero too (Hermitian-clean,
    # symmetric with the input-side zeroing)
    out[:, h, :] = 0
    out[:, :, h] = 0
    return out


class Jacobian32:
    """Callable replacement for the coarse jacobian patch: J32(qh, psih)
    -> spectral J on the 512^2 grid, divergence form, 3/2-padded."""

    def __init__(self, N, device, ftype, inv_laplacian, Lx, Ly):
        self.N = N
        self.M = 3 * N // 2
        self.dev = device
        self.ftype = ftype
        self.inv_lap = inv_laplacian          # (1, N, N//2+1), psi = inv*om
        M = self.M
        # PHYSICAL wavenumbers 2*pi*n/L (review F1: integer mode indices
        # are domain-blind -- off by (L/2pi)^2 = 16 on the 8*pi domain;
        # gate (b) is the load-bearing check on this)
        ky = (torch.fft.fftfreq(M, device=device).to(ftype) * M
              * (2.0 * np.pi / Ly))
        kx = (torch.fft.rfftfreq(M, device=device).to(ftype) * M
              * (2.0 * np.pi / Lx))
        self.iky = (1j * ky[:, None]).to(torch.complex128)
        self.ikx = (1j * kx[None, :]).to(torch.complex128)

    def __call__(self, qh):
        psih = qh * self.inv_lap
        omp = _pad_rfft2(qh, self.N, self.M)
        psp = _pad_rfft2(psih, self.N, self.M)
        uh = -self.iky * psp                  # u = -dpsi/dy
        vh = self.ikx * psp                   # v = +dpsi/dx
        om = torch.fft.irfft2(omp, s=(self.M, self.M), norm='forward')
        u = torch.fft.irfft2(uh, s=(self.M, self.M), norm='forward')
        v = torch.fft.irfft2(vh, s=(self.M, self.M), norm='forward')
        fx = torch.fft.rfft2(u * om, norm='forward')
        fy = torch.fft.rfft2(v * om, norm='forward')
        jh = self.ikx * fx + self.iky * fy
        # advective sign convention: the solver's source term is -J(psi,om)
        # = -(u.grad om); divergence form of u.grad om is +div(u om), so
        # the SOURCE contribution is -jh. Return the SOURCE-convention
        # value (matches jacobian_pq's sign -- certified by assert (b)).
        return -_trunc_rfft2(jh, self.M, self.N)

    def advective(self, qh):
        """Padded ADVECTIVE form (assert d): -(u dx om + v dy om)."""
        psih = qh * self.inv_lap
        omp = _pad_rfft2(qh, self.N, self.M)
        psp = _pad_rfft2(psih, self.N, self.M)
        u = torch.fft.irfft2(-self.iky * psp, s=(self.M, self.M),
                             norm='forward')
        v = torch.fft.irfft2(self.ikx * psp, s=(self.M, self.M),
                             norm='forward')
        omx = torch.fft.irfft2(self.ikx * omp, s=(self.M, self.M),
                               norm='forward')
        omy = torch.fft.irfft2(self.iky * omp, s=(self.M, self.M),
                               norm='forward')
        adv = torch.fft.rfft2(u * omx + v * omy, norm='forward')
        return -_trunc_rfft2(adv, self.M, self.N)


def certify(j32, old_jacobian, to_physical, to_spectral, N, dev, seed=0):
    """The four hard gates. old_jacobian: callable qh -> spectral J via the
    solver's masked-advective path (SOURCE convention). Returns the
    manifest dict; raises AssertionError on any failure."""
    rng = torch.Generator(device='cpu').manual_seed(seed)
    res = {}
    # random smooth field, content below k~100
    ky = torch.fft.fftfreq(N) * N
    kx = torch.fft.rfftfreq(N) * N
    km = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
    amp = torch.exp(-((km - 30) / 25) ** 2)
    ph = torch.rand((N, N // 2 + 1), generator=rng) * 2 * np.pi
    fh = (amp * torch.exp(1j * ph)).to(torch.complex128)[None].to(dev)
    fh[:, 0, 0] = 0
    f = torch.fft.irfft2(fh, s=(N, N), norm='forward')
    fh = torch.fft.rfft2(f, norm='forward')      # enforce Hermitian
    # (a) conservation on the test field (u FROM psi)
    J = j32(fh)
    om = to_physical(fh)[0].double()
    ps = to_physical(fh * j32.inv_lap)[0].double()
    jp = to_physical(J)[0].double()
    scale = float(jp.abs().max() * om.abs().max())
    res['a_omJ'] = float((om * jp).mean()) / max(scale, 1e-300)
    res['a_psiJ'] = float((ps * jp).mean()) / max(scale, 1e-300)
    assert abs(res['a_omJ']) < 1e-12 and abs(res['a_psiJ']) < 1e-12, (
        f"(a) conservation FAIL: <omJ>={res['a_omJ']:.2e} "
        f"<psiJ>={res['a_psiJ']:.2e}")
    # (b) low-pass agreement below 170
    lo = (km <= 170.0)[None].to(dev)
    fl = fh * lo
    Jp = j32(fl)
    Jo = old_jacobian(fl)
    num = float((Jp - Jo).abs().max())
    den = float(Jo.abs().max())
    res['b_lowpass_rel'] = num / max(den, 1e-300)
    assert res['b_lowpass_rel'] < 1e-12, (
        f"(b) low-pass agreement FAIL: rel {res['b_lowpass_rel']:.2e} "
        f"(normalization factor wrong?)")
    # (c) alias-freedom vs a 2N-oversampled reference. The original
    # two-axis-modes-at-|k|=240 test was VACUOUS: a field whose content
    # lives on ONE |k| shell has psi = -om/k^2, so J(psi, om) =
    # -(1/k^2) J(om, om) = 0 analytically -- both operands of the assert
    # were roundoff, and no tolerance fixes a 0/0 test (failures
    # 19660943, 19671571; the earlier "tolerance recalibration" treated
    # the symptom). New gate: random field with content up to the input
    # Nyquist; alias error is PAD-SIZE-DEPENDENT, so the 3/2-padded
    # result agreeing with a 2x-padded reference (products <= 510 <
    # M2-Nyquist 512: exactly representable, alias-free by construction)
    # to machine precision certifies alias freedom on O(1) content.
    amp_c = torch.exp(-((km - 200.0) / 30.0) ** 2)
    ph_c = torch.rand((N, N // 2 + 1), generator=rng) * 2 * np.pi
    ch_ = (amp_c * torch.exp(1j * ph_c)).to(torch.complex128)[None].to(dev)
    ch_[:, 0, 0] = 0
    cph = torch.fft.irfft2(ch_, s=(N, N), norm='forward')
    ch_ = torch.fft.rfft2(cph, norm='forward')   # enforce Hermitian
    Jc = j32(ch_)
    M2 = 2 * N
    # physical wavenumber unit recovered from j32's own grids (index-1
    # entries = 2*pi/L exactly; L019 physical-k)
    dkx = float(j32.ikx[0, 1].imag)
    dky = float(j32.iky[1, 0].imag)
    # wavenumbers from EXACT integer indices in f64 -- fftfreq returns
    # the DEFAULT dtype, and an f32 default rounds k at ~1e-7 relative,
    # which poisons a 1e-12 gate (each grid size rounds differently)
    idx_y = torch.arange(M2, device=dev, dtype=torch.float64)
    idx_y = torch.where(idx_y < M2 // 2, idx_y, idx_y - M2)
    idx_x = torch.arange(M2 // 2 + 1, device=dev, dtype=torch.float64)
    iky2 = (1j * (idx_y * dky)).to(torch.complex128)[:, None]
    ikx2 = (1j * (idx_x * dkx)).to(torch.complex128)[None, :]
    om2 = _pad_rfft2(ch_, N, M2)
    ps2 = _pad_rfft2(ch_ * j32.inv_lap, N, M2)
    u2 = torch.fft.irfft2(-iky2 * ps2, s=(M2, M2), norm='forward')
    v2 = torch.fft.irfft2(ikx2 * ps2, s=(M2, M2), norm='forward')
    o2 = torch.fft.irfft2(om2, s=(M2, M2), norm='forward')
    f2 = (ikx2 * torch.fft.rfft2(u2 * o2, norm='forward')
          + iky2 * torch.fft.rfft2(v2 * o2, norm='forward'))
    Jref = -_trunc_rfft2(f2, M2, N)
    res['c_ref_max'] = float(Jref.abs().max())
    res['c_rel'] = (float((Jc - Jref).abs().max())
                    / max(res['c_ref_max'], 1e-300))
    # vacuity guard FIRST (lesson: a gate whose reference is zero
    # certifies nothing) -- the annulus field's J is O(k*om^2), far
    # above this floor unless the test itself broke
    assert res['c_ref_max'] > 1e-8, (
        f"(c) VACUOUS: oversampled reference max {res['c_ref_max']:.2e} "
        f"~ 0; test field construction broken")
    assert res['c_rel'] < 1e-12, (
        f"(c) alias test FAIL: 3/2-pad vs 2x-pad rel "
        f"{res['c_rel']:.2e} (ref max {res['c_ref_max']:.2e})")
    # (d) divergence == advective on the padded grid
    Ja = j32.advective(fh)
    res['d_div_vs_adv_rel'] = (float((J - Ja).abs().max())
                               / max(float(Ja.abs().max()), 1e-300))
    assert res['d_div_vs_adv_rel'] < 1e-12, (
        f"(d) form equivalence FAIL: {res['d_div_vs_adv_rel']:.2e} "
        f"(solenoidality broken?)")
    res['scheme'] = ('3/2-padded divergence-form J, products at 768^2, '
                     'all modes below Nyquist retained (+-N/2 line '
                     'zeroed both ends, F4), NO 2/3 mask, norm=forward '
                     '(no (M/N)^2 factor -- assert b passed)')
    return res
