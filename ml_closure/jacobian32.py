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
 (c) alias test: two axis modes at k=240 -> padded J changes NOTHING
     below k=200 (the old routine fails via the 480 -> -32 fold);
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
    # (c) alias test: two axis modes at k=240
    gh = torch.zeros_like(fh)
    gh[:, 0, 240] = 1.0
    gh[:, 240, 0] = 1.0
    g = torch.fft.irfft2(gh, s=(N, N), norm='forward')
    gh = torch.fft.rfft2(g, norm='forward')
    Jc = j32(gh)
    below = (km <= 200.0)[None].to(dev)
    res['c_below200_max'] = float(Jc[below].abs().max())
    res['c_full_max'] = float(Jc.abs().max())
    # 1e-10 relative (night calibration: the k=240 pair's J has small
    # absolute magnitude; 1e-12*full_max fell BELOW roundoff and
    # false-failed at 1.12e-17 absolute, job 19660943)
    assert res['c_below200_max'] < 1e-10 * max(res['c_full_max'], 1e-300), (
        f"(c) alias test FAIL: content below k=200 = "
        f"{res['c_below200_max']:.2e} vs full {res['c_full_max']:.2e}")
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
