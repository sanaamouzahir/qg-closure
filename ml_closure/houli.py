"""houli.py -- Hou-Li exponential spectral filter for the COARSE state
(Sanaa/coordinator order 2026-08-06).

    rho(k) = exp(-36 * (|k| / k_max)^36),   k_max = coarse Nyquist INDEX,
             |k| = RADIAL MODE INDEX sqrt(ky^2 + kx^2)

Applied as `qh <- qh * rho` immediately AFTER each coarse step, followed by
a state refresh so uh/vh/ph stay consistent with qh.

WHY, and what it is NOT.  The 3/2-padded j32 is alias-free but has no
grid-scale SINK: with no closure injected, coarse enstrophy piles up at
the smallest resolved scales (measured on this rig: FPC-const Z_valid
0.92 -> 1.15e5). The 2/3 rule supplies a sink by AMPUTATING the 85-128
band outright. Hou-Li instead leaves 0.78*Nyquist essentially untouched
(rho = 0.995) and rolls off only in the last ~15% of the spectrum, so the
band the 2/3 rule deletes is damped rather than removed.

INDEX-k IS LEGITIMATE HERE (L019). k_max is the grid's own Nyquist and
|k| is compared only against it: this is a grid-relative convention, not
a spectral quantity meeting a physical constant. Nothing in this file is
ever quoted as a physical wavenumber.

NEVER APPLIED TO FINE / TRUTH FIELDS. The 2048^2 DNS resolves its own
dissipation range and needs no artificial sink; filtering the reference
would change what we measure against. This class is constructed with the
COARSE N only and every call site passes a coarse state.

Default OFF: call sites gate it on env NR_HOULI=1 so the unfiltered path
stays bit-identical to the runs already on disk.
"""
import numpy as np
import torch


class HouLi:
    """rho multiplier on the rfft2 half-spectrum (N, N//2+1)."""

    P = 36          # both the exponent and the prefactor, per the order
    ALPHA = 36.0

    def __init__(self, N, device, ctype=torch.complex128):
        self.N = int(N)
        self.k_max = float(N // 2)                 # coarse Nyquist INDEX
        ky = np.fft.fftfreq(N) * N
        kx = np.fft.rfftfreq(N) * N
        km = np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
        self.kmag_idx = km
        r = np.exp(-self.ALPHA * (km / self.k_max) ** self.P)
        self.rho_np = r
        self.rho = torch.from_numpy(r).to(device).to(
            torch.float64)[None]                    # (1, N, N//2+1)
        self.ctype = ctype

    def rho_at(self, frac):
        """rho at |k| = frac * k_max (exact formula, for the banner)."""
        return float(np.exp(-self.ALPHA * float(frac) ** self.P))

    def banner(self):
        rows = [(f, self.rho_at(f), int(round(f * self.k_max)))
                for f in (0.78, 0.85, 0.94, 1.0)]
        body = '  '.join(f'rho({f:.2f}Nyq|ring~{r})={v:.3e}'
                         for f, v, r in rows)
        return (f'[houli] rho(k)=exp(-{self.ALPHA:g}*(|k|/{self.k_max:g})'
                f'^{self.P}) radial MODE INDEX, k_max=coarse Nyquist index; '
                f'{body}; applied to the COARSE state after every step '
                f'(never to fine/truth)')

    def apply_(self, state):
        """In-place: qh *= rho, then refresh the derived velocities so the
        state is self-consistent (the deployed _state has no lazy sync)."""
        state.qh.mul_(self.rho)
        state.update_uv()
        return state
