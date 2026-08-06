"""smagorinsky.py -- 2D Smagorinsky eddy-viscosity SGS closure for the
VORTICITY formulation, coarse 256^2 rig (Sanaa campaign 2026-08-06).

WHICH MODEL, AND WHY (the ambiguity is real -- stated, not silently
resolved).  Two closures are standard for 2D turbulence in vorticity
form:

  Smagorinsky (strain-rate based)   nu_t = (C_s * Delta)^2 * |S|
  Leith       (vorticity-gradient)  nu_t = (C_L * Delta)^3 * |grad omega|

THIS MODULE IMPLEMENTS SMAGORINSKY, for two reasons: (i) it is the arm the
campaign's own evaluation protocol names as mandatory
(docs/paper_evaluation_protocol.md: "Smagorinsky/DSM ... mandatory in all
three" reference papers, which are the papers our tables are built to
match), and (ii) it is the model the three benchmark studies we compare
against actually ran, so a Smagorinsky arm is the only one that lands in
the same column as their numbers.  **Leith is the 2D-native alternative**
-- it is built for the enstrophy cascade rather than the 3D energy
cascade, and it is arguably the better physical choice for exactly this
flow.  It is NOT implemented here.  If Sanaa wants it, it is a ~10-line
sibling of `nu_t()` below and the rest of this file is unchanged.

FORMULATION (2D, incompressible, deviatoric SGS stress):
    u = -d(psi)/dy,  v = +d(psi)/dx                (the rig's convention,
                                                    same as jacobian32)
    S11 = du/dx = -d2(psi)/dxdy      S22 = dv/dy = -S11   (div u = 0)
    S12 = S21 = 0.5 (du/dy + dv/dx) = 0.5 (d2psi/dx2 - d2psi/dy2)
    |S| = sqrt(2 S_ij S_ij) = 2 sqrt(S11^2 + S12^2)
    nu_t = (C_s * Delta)^2 * |S|                   >= 0 pointwise
    tau_ij = 2 nu_t S_ij
    f_i    = d(tau_ij)/dx_j                        (SGS momentum force)
    Pi     = df_y/dx - df_x/dy                     (its curl = the
                                                    vorticity-equation
                                                    source)

Exact identity used as a correctness gate: for CONSTANT nu_t this reduces
to Pi = nu_t * laplacian(omega).  `certify()` checks it to machine
precision -- it is the cheapest complete test that every derivative,
sign and factor of 2 above is right.

FILTER WIDTH -- never a new constant.  Delta is read from the member's own
stored product:  Delta = _delta_les * _scale * dx_fine = _delta_les *
dx_coarse.  With the deployed chain (_delta_les = 1.5, _scale = 8) this is
1.5 coarse cells, i.e. exactly the `sigma2` leg that refilter_specg builds
the LES Gaussian from (refilter_specg.py: `sigma2 = delta_les * scale *
dx`).  The other leg, sigma1 = alpha * dx_fine, is the sub-coarse-cell
fine-grid pre-filter (1/8 the size) and is NOT the LES scale.

COEFFICIENT.  C_s is a REQUIRED argument with NO default.  A missing or
None C_s raises.  There is no fallback value anywhere in this file: the
coefficient is a scientific choice and belongs to Sanaa, not to the code.
"""
import numpy as np
import torch


class Smagorinsky:
    """Callable: qh (spectral vorticity) -> Pi_smag (spectral, SOURCE
    convention, i.e. add it straight to the RHS)."""

    def __init__(self, N, device, ftype, inv_laplacian, Lx, Ly,
                 dx_coarse, delta_les, C_s):
        if C_s is None:
            raise ValueError(
                'Smagorinsky C_s is REQUIRED and has no default -- the '
                'coefficient is a scientific choice, not a code constant. '
                'Pass it explicitly.')
        C_s = float(C_s)
        if not np.isfinite(C_s) or C_s < 0:
            raise ValueError(f'C_s must be finite and >= 0, got {C_s}')
        self.C_s = C_s
        self.N = N
        self.dev = device
        self.delta_les = float(delta_les)
        self.dx_coarse = float(dx_coarse)
        # Delta in PHYSICAL LENGTH units (L019: never a mode index)
        self.Delta = self.delta_les * self.dx_coarse
        self.cd2 = (C_s * self.Delta) ** 2          # [length^2]
        self.inv_lap = inv_laplacian                # psi = inv_lap * om
        ky = (torch.fft.fftfreq(N, device=device).to(torch.float64) * N
              * (2.0 * np.pi / Ly))
        kx = (torch.fft.rfftfreq(N, device=device).to(torch.float64) * N
              * (2.0 * np.pi / Lx))
        self.iky = (1j * ky[:, None]).to(torch.complex128)
        self.ikx = (1j * kx[None, :]).to(torch.complex128)

    # ---- pieces, exposed so the verifier tests the SAME code ---------- #
    def nyq_zero(self, fh):
        """Zero the ambiguous +-N/2 line (jacobian32's F4 convention).

        WHY (found by gate (iv), which failed at 3.0e-07 without this):
        the Nyquist cosine mode has no representable FIRST derivative, so
        odd- and even-order spectral operators disagree there. |S| mixes
        both (S11 from d2/dxdy, S12 from d2/dx2 - d2/dy2), and the coarse
        state carries real Nyquist content -- the deployed Gaussian
        (sigma = 1.5 dx_coarse) only damps it to exp(-pi^2*2.25/6) = 2.5%,
        not to zero. Cleaning the line once on the input makes every
        operator in this file consistent and takes gate (iv) to machine
        precision. Same treatment jacobian32 already applies."""
        g = fh.clone()
        h = self.N // 2
        g[..., h, :] = 0
        g[..., :, h] = 0
        return g

    def strain(self, qh):
        """(S11, S12, |S|) in physical space, shape (B, N, N)."""
        psih = self.nyq_zero(qh) * self.inv_lap
        s = (self.N, self.N)
        S11 = torch.fft.irfft2(-self.ikx * self.iky * psih, s=s,
                               norm='forward')
        S12 = 0.5 * torch.fft.irfft2(
            (self.ikx * self.ikx - self.iky * self.iky) * psih, s=s,
            norm='forward')
        Smag = 2.0 * torch.sqrt(S11 ** 2 + S12 ** 2)
        return S11, S12, Smag

    def nu_t(self, qh):
        """Eddy viscosity, physical space. Units: [length^2 / time]
        ((C_s*Delta)^2 is length^2, |S| is 1/time). >= 0 by construction."""
        return self.cd2 * self.strain(qh)[2]

    def pi_from(self, S11, S12, nu_t):
        """Pi = curl(div(2 nu_t S)) from already-computed pieces."""
        t11 = 2.0 * nu_t * S11
        t12 = 2.0 * nu_t * S12
        t22 = -t11                                  # S22 = -S11
        h11 = torch.fft.rfft2(t11, norm='forward')
        h12 = torch.fft.rfft2(t12, norm='forward')
        h22 = torch.fft.rfft2(t22, norm='forward')
        fx = self.ikx * h11 + self.iky * h12
        fy = self.ikx * h12 + self.iky * h22
        return self.nyq_zero(self.ikx * fy - self.iky * fx)

    def __call__(self, qh):
        S11, S12, Smag = self.strain(qh)
        return self.pi_from(S11, S12, self.cd2 * Smag)


def certify(sm, qh, dealias=None):
    """Correctness gates on a REAL state qh (no synthetic field needed).

    (i)   nu_t >= 0 pointwise.
    (ii)  Pi(C_s=0) is EXACTLY zero (recovers the no-closure run).
    (iii) Pi scales exactly as C_s^2 (the model is quadratic in C_s).
    (iv)  constant-nu_t identity: with |S| replaced by a constant c,
          Pi == nu_t * laplacian(omega) to machine precision. This is the
          complete check on every derivative, sign and factor of 2.
    Returns a dict; raises AssertionError on failure."""
    res = {}
    S11, S12, Smag = sm.strain(qh)
    nu = sm.cd2 * Smag
    res['nu_t_min'] = float(nu.min())
    res['nu_t_max'] = float(nu.max())
    res['nu_t_rms'] = float(nu.pow(2).mean().sqrt())
    res['Smag_rms_per_time'] = float(Smag.pow(2).mean().sqrt())
    res['Delta_length'] = sm.Delta
    assert res['nu_t_min'] >= 0.0, f"(i) nu_t < 0: {res['nu_t_min']:.3e}"

    z0 = sm.pi_from(S11, S12, 0.0 * Smag)
    res['ii_pi_at_cs0_absmax'] = float(z0.abs().max())
    assert res['ii_pi_at_cs0_absmax'] == 0.0, (
        f"(ii) Pi(C_s=0) is not exactly zero: "
        f"{res['ii_pi_at_cs0_absmax']:.3e}")

    pi1 = sm.pi_from(S11, S12, nu)
    pi2 = sm.pi_from(S11, S12, 4.0 * nu)            # C_s -> 2 C_s
    num = float((pi2 - 4.0 * pi1).abs().max())
    den = max(float(pi1.abs().max()), 1e-300)
    res['iii_cs_quadratic_rel'] = num / (4.0 * den)
    assert res['iii_cs_quadratic_rel'] < 1e-12, (
        f"(iii) C_s^2 scaling FAIL: {res['iii_cs_quadratic_rel']:.3e}")

    c = float(nu.mean())
    nuc = torch.full_like(nu, c)
    pic = sm.pi_from(S11, S12, nuc)
    # (i kx)^2 + (i ky)^2 = -(kx^2 + ky^2) = the laplacian symbol. The
    # reference uses the operator's OWN Nyquist-cleaned input, so the gate
    # tests the operator, not the +-N/2 convention (see nyq_zero).
    ref = sm.nyq_zero(c * (sm.ikx ** 2 + sm.iky ** 2) * sm.nyq_zero(qh))
    num = float((pic - ref).abs().max())
    den = max(float(ref.abs().max()), 1e-300)
    res['iv_const_nu_identity_rel'] = num / den
    res['iv_ref_absmax'] = den
    assert den > 1e-30, '(iv) VACUOUS: reference is ~0'
    assert res['iv_const_nu_identity_rel'] < 1e-10, (
        f"(iv) constant-nu identity FAIL: "
        f"{res['iv_const_nu_identity_rel']:.3e}")
    res['model'] = ('2D Smagorinsky, strain-rate based: nu_t = '
                    '(C_s*Delta)^2 |S|, |S| = 2 sqrt(S11^2 + S12^2); '
                    'Pi = curl(div(2 nu_t S)). Leith (vorticity-gradient) '
                    'is the 2D-native alternative and is NOT implemented.')
    res['C_s'] = sm.C_s
    res['delta_les'] = sm.delta_les
    res['dx_coarse'] = sm.dx_coarse
    return res
