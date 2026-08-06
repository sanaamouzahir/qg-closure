"""Machine check for THE E(k) RULING (metrics.py), Sanaa order 1,
2026-08-05. Retro rule: a lesson closes with an executable check, not
prose. Run: `python tests_metrics_spectral.py` from ml_closure/.

What each test kills:
  T1  the shell binning silently changing under refactor (L008: the
      reference is an independently written copy of the pre-refactor
      inline expression, not a call to the function under test)
  T2  the accumulator itself being wrong -- the exoneration evidence.
      On an UNMASKED divergence-free field the production accumulator
      must satisfy Z = k_phys^2 E for k in [20, Nyq]: measured
      max|r-1| = 6.8e-3 (one shell at k=24), typical few e-4
  T3  the actual defect: a sharp valid-window inflates the VELOCITY
      spectrum by >5x at Nyquist while leaving the VORTICITY spectrum
      trendless -- if this ever stops reproducing, the ruling's premise
      changed and the ruling must be re-derived
  T4  the fix: the apodized window restores the identity, and
      E_from_Z recovers the true spectrum far better than sharp s_E
  T5  resolution independence of the physical taper width (taper_D in
      diameters, not cells) -- required for the B10 cross-grid overlay
  T6  L016/L019 guards: NaN shells never set k_identity_break; index k
      in place of physical k fakes a break at L != 2*pi
"""
import sys

import numpy as np
import torch

import metrics as M

L_DOM = 8.0 * np.pi
D_OBS = 2.0 * np.pi / 5.0
FAILED = []


def check(name, cond, detail=''):
    print(f'{"PASS" if cond else "FAIL"}  {name}' + (f'  [{detail}]'
                                                     if detail else ''))
    if not cond:
        FAILED.append(name)


def make_field(N, seed=0):
    """Divergence-free (u, v, omega) triple with a turbulence-like
    spectrum, consistent by construction: u = -d_y psi, v = d_x psi,
    omega = lap psi, all from ONE psi with PHYSICAL wavenumbers."""
    rng = np.random.default_rng(seed)
    ky = np.fft.fftfreq(N) * N
    KY, KX = np.meshgrid(ky, ky, indexing='ij')
    KPY, KPX = 2 * np.pi * KY / L_DOM, 2 * np.pi * KX / L_DOM
    K2 = KPX ** 2 + KPY ** 2
    K2[0, 0] = 1.0
    a = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    psih = np.fft.fft2(np.fft.ifft2(a * (1.0 + K2) ** (-1.6)).real)
    psih[0, 0] = 0.0
    return (np.fft.ifft2(-1j * KPY * psih).real,
            np.fft.ifft2(+1j * KPX * psih).real,
            np.fft.ifft2(-K2 * psih).real)


def valid_mask(N):
    """The production FPC geometry: obstacle exterior, upstream cut at
    x_c - 1.5 D, outflow/lateral sponge strips."""
    xs = (np.arange(N) + 0.5) * (L_DOM / N)
    xc = yc = L_DOM / 2
    rr = np.sqrt((xs[None, :] - xc) ** 2 + (xs[:, None] - yc) ** 2)
    return ((rr >= D_OBS / 2) & (xs[None, :] >= xc - 1.5 * D_OBS)
            & (xs[None, :] / L_DOM < 0.975) & (xs[:, None] / L_DOM < 0.95))


def spectra(u, v, om, w, N):
    """The PRODUCTION accumulator expression, verbatim from
    tandem_true_closure.stats_step, on window w."""
    sh, nsh, _ = M.shell_index_fft2(N, 'cpu')
    ut, vt, ot = (torch.from_numpy(np.ascontiguousarray(x)) for x in
                  (u, v, om))
    wt = torch.from_numpy(np.ascontiguousarray(w)).double()

    def ss(P):
        return torch.bincount(sh, weights=P.flatten(),
                              minlength=nsh)[:nsh].numpy()

    sZ = ss(torch.abs(torch.fft.fft2(ot * wt)) ** 2)
    sE = ss(torch.abs(torch.fft.fft2(ut * wt)) ** 2
            + torch.abs(torch.fft.fft2(vt * wt)) ** 2)
    return sZ, sE, nsh


# ---------------------------------------------------------------- T1
for N in (256, 512):
    kyc = torch.fft.fftfreq(N) * N
    ref = torch.clamp(torch.round(torch.sqrt(kyc[:, None] ** 2
                                             + kyc[None, :] ** 2)).long(),
                      max=N // 2).flatten()
    got, nsh, cnt = M.shell_index_fft2(N, 'cpu')
    check(f'T1 shell binning unchanged at N={N}',
          bool(torch.equal(ref, got)) and nsh == N // 2 + 1
          and int(cnt.sum()) == N * N)

# ---------------------------------------------------------------- T2/T3/T4
N = 512
u, v, om = make_field(N)
vm = valid_mask(N)
kp = M.k_phys_shell(N // 2 + 1, L_DOM)

Z0, E0, _ = spectra(u, v, om, np.ones((N, N)), N)
r0, kb0 = M.spectral_identity_residual(Z0, E0, kp)
worst = np.nanmax(np.abs(r0[20:N // 2] - 1.0))
check('T2 accumulator exonerated: unmasked identity holds',
      worst < 1e-2 and kb0 == N // 2 + 1, f'max|r-1| k>=20 = {worst:.2e}')

Zs, Es, _ = spectra(u, v, om, vm.astype(float), N)
f = vm.mean()
infl_E = Es[N // 2 - 1] / (f * E0[N // 2 - 1])
infl_Z = Zs[N // 2 - 1] / (f * Z0[N // 2 - 1])
_, kbs = M.spectral_identity_residual(Zs, Es, kp)
check('T3 sharp window inflates E, not Z (the defect)',
      infl_E > 5.0 and 0.7 < infl_Z < 1.4 and kbs < 100,
      f'E x{infl_E:.1f}, Z x{infl_Z:.2f} at Nyq; break at k={kbs}')

tw = M.taper_width_cells(D_OBS, L_DOM / N)
Za, Ea, _ = spectra(u, v, om, M.taper_window(vm, tw), N)
_, kba = M.spectral_identity_residual(Za, Ea, kp)
check('T4a apodized window restores the identity to Nyquist',
      kba >= N // 2 and kbs < N // 4,
      f'terminal break k={kba} (apodized) vs {kbs} (sharp), Nyq={N//2}')

# E_from_Z vs sharp s_E, both against the true spectrum, high-k band
band = slice(100, N // 2)
err_fromZ = np.nanmedian(np.abs(
    M.energy_from_enstrophy(Zs, kp)[band] / (f * E0[band]) - 1.0))
err_sharp = np.nanmedian(np.abs(Es[band] / (f * E0[band]) - 1.0))
check('T4b E_from_Z beats the sharp velocity spectrum at high k',
      err_fromZ < 0.25 * err_sharp,
      f'median rel err {err_fromZ:.2f} vs {err_sharp:.2f} over k=100..255')

# ---------------------------------------------------------------- T5
res = {}
for Nr in (256, 512):
    ur, vr, omr = make_field(Nr, seed=1)
    vmr = valid_mask(Nr)
    twr = M.taper_width_cells(D_OBS, L_DOM / Nr)
    Zr, Er, nshr = spectra(ur, vr, omr, M.taper_window(vmr, twr), Nr)
    kpr = M.k_phys_shell(nshr, L_DOM)
    rr, _ = M.spectral_identity_residual(Zr, Er, kpr)
    # compare at a COMMON PHYSICAL wavenumber (L019), not a common index
    res[Nr] = float(np.interp(8.0, kpr, rr))
    print(f'      taper at N={Nr}: {twr:.2f} cells '
          f'= {twr * L_DOM / Nr / D_OBS:.2f} D, r(k_phys=8) = {res[Nr]:.3f}')
check('T5 physical taper width is resolution independent',
      abs(res[256] - res[512]) < 0.10,
      f'r(k_phys=8): {res[256]:.3f} @256 vs {res[512]:.3f} @512')

# ---------------------------------------------------------------- T6
En = E0.copy()
En[7] = np.nan
_, kbn = M.spectral_identity_residual(Z0, En, kp)
check('T6a L016: a NaN shell never sets k_identity_break',
      kbn == N // 2 + 1, f'break={kbn}')

k_idx_axis = np.arange(N // 2 + 1, dtype=float)
_, kb_idx = M.spectral_identity_residual(Z0, E0, k_idx_axis)
check('T6b L019: index-k in place of k_phys fakes a break',
      kb_idx < 20, f'fake break at k={kb_idx} (factor (L/2pi)^2 = 16)')

print()
if FAILED:
    print(f'{len(FAILED)} FAILED: ' + ', '.join(FAILED))
    sys.exit(1)
print('all spectral metric checks passed')
