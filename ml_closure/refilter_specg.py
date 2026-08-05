"""
refilter_specg.py — noreflection-ensemble refilter (Sanaa order 2026-08-05).

Builds DNS_LES_s8_specg.npz (filtered states omega_bar/chi_obs_bar + Jacobian-only
Pi_FF) for one member of SGS_closure_ensemble_noreflection, 2048^2 -> 256^2.
The existing DNS_LES.npz (Eq.5-composite vintage) is NEVER touched.

FILTER (code line normative: alpha=1.5, delta_les=1.0, cutoff=none,
restriction=spectral):
    G1 = exp(-k^2 sigma1^2 / 6),  sigma1 = 1.5 * dx_FR
    G2 = exp(-k^2 sigma2^2 / 6),  sigma2 = 1.0 * (8 * dx_FR) = Delta_LES
    NO sharp cutoff (production cutoff masks forced all-ones — asserted).
    Restriction: SPECTRAL TRUNCATION to the coarse 256-grid rfft2 mode set
    (ky -127..127, kx 0..127 kept directly from the fine rfft2; the coarse
    NYQUIST LINES ky=-128 and kx=128 are ZEROED for Hermitian cleanliness —
    the documented choice), then irfft2 onto 256^2. The solver basis uses
    norm='forward' (verified by reading qg/solver/opt/basis.py: rfftn/irfftn
    norm='forward'), so spectral coefficients are grid-size-independent mode
    amplitudes and truncation needs NO rescale — machine-checked by gate V2.

WAVENUMBERS (L019): all k arrays in this script are built from EXACT f64
integer mode indices, k_phys = index * 2*pi/L = index/4 at L = 8*pi, dtype
pinned float64. The solver grid's own kx/ky are f32-built
(torch.fft.fftfreq without dtype — the known prior-bug re-instance); the
filter therefore REBUILDS its Gaussian on f64 k and cross-checks it against
the production-path f32 composite at f32 tolerance (a real two-path check).

PI (Sanaa convention, Jacobian-only — no Brinkman/sponge in Pi):
    Pi = G[ dealias_fine( J_fine(state) ) ] - dealias_coarse( J_coarse( G[state] ) )

DEALIAS PLACEMENT (L007/L014 — facts + how verified):
  * fine leg: the production kernel chain (cpf._sources_on_grid ->
    jacobian_pq) applies NO internal dealias (verified by reading
    qg/compute_pi_ff.py docstring "no dealiasing" and
    qg/solver/opt/operator/jacobian.py). The fine J is dealiased HERE with
    the FINE solver's own mask (deriv_FR.dealias) BEFORE the filter; gate
    V3a asserts on frame 0 that the dealiased and raw fine J genuinely
    differ (raw CLONED before the solver's in-place dealias — L008) and
    reports the (expected ~0) effect of the fine dealias on the filtered
    output: the spectral truncation keeps |k| <= 32 physical while the fine
    dealias cut is ~241 physical, so the fine dealias is provably inert in
    the final product; it is applied anyway because the convention is
    checked, not assumed. Nothing filtered is EVER dealiased again.
  * coarse leg: the J of the filtered state is a pseudospectral product on
    the 256^2 grid and gets the coarse dealias at formation. The mask is
    EXTRACTED from the coarse solver's derivative.dealias on a ones field
    (k_dealias_of pattern, ml_closure/metrics.py) and gate V3b compares it
    to Sanaa's per-axis |kx|,|ky| <= 85 expectation. On mismatch the
    script STOPS (exit 12) before building any Pi (Sanaa instruction
    2026-08-05) unless --coarse-dealias explicitly selects a ruled
    convention. Dealias applies ONLY to the two Jacobian products at
    formation — never to the assembled Pi, never to filtered/truth fields.

NaN members (Sanaa ruling): frames truncated to t strictly below the onset —
FPC-ramp 86.0, FPCape-ou 90.3, FPCape-ramp 61.0, FPCape-tel 50.7. Every
output array passes an np.isfinite scan before save (L016/L018); a
non-finite value INSIDE the kept window is a hard failure.

NO POST-PROCESSING (Sanaa final instruction 2026-08-05): after the dealias
steps and the filter, NOTHING else touches the fields. omega_bar is
G[omega_fine], full stop; Pi_FF is the commutator exactly as formed. There
is NO ylp75 taper/notch, NO reconstruction, NO repair stage in this script
or its import chain (compute_pi_ff_gaussian_rebuild.load_cpf ->
qg.compute_pi_ff._sources_on_grid -> jacobian_pq only; the ynotch/repair
machinery lives in build_ynotch_variant.py / patch_gaussian_chi_shapes.py /
plot_repaired_fields.py and is NOT imported here).

PROVENANCE (L017): payload deployed as this .py by scp (no heredocs);
npz stores _commit (local git sha, passed by the submitter) and
_script_sha256 (self-hash of this file's bytes at run time).

Usage (from qg-sgs-closure/ml_closure on the cluster, qg-env active):
    python refilter_specg.py <member_dir> --commit <sha> \
        [--coarse-dealias stop|solver|axis85] [--ab-old] [--no-plots]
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

from compute_pi_ff_gaussian_rebuild import load_cpf  # production-module loader (L004)

# Sanaa NaN-onset ruling 2026-08-05 (t-cut is STRICT: keep t < cut)
NAN_TCUT = {
    'FPC-ramp': 86.0,
    'FPCape-ou': 90.3,
    'FPCape-ramp': 61.0,
    'FPCape-tel': 50.7,
}

SPONGE_THRESH = 1.0e-2   # dataset convention (conf_*.yaml sponge_thresh)
FILTER_CONVENTION = 'allgauss_dl1_spectral'

# numpy>=2.0 renamed trapz
trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))

EXIT_MASK_MISMATCH = 12


# --------------------------------------------------------------------------- #
# exact-f64 wavenumber helpers (L019: physical k = index * 2*pi/L, dtype pinned)
def f64_indices(Ny, Nx):
    """Integer mode indices of the rfft2 layout as exact float64 arrays."""
    iy = np.fft.fftfreq(Ny, 1.0 / Ny).astype(np.float64)   # 0..Ny/2-1, -Ny/2..-1
    ix = np.fft.rfftfreq(Nx, 1.0 / Nx).astype(np.float64)  # 0..Nx/2
    assert iy.dtype == np.float64 and ix.dtype == np.float64
    assert float(iy[1]) == 1.0 and float(ix[1]) == 1.0     # exact integers
    return iy, ix


def f64_kphys(Ny, Nx, L):
    """Physical wavenumber arrays (f64) for the rfft2 layout on an L-square."""
    iy, ix = f64_indices(Ny, Nx)
    dk = 2.0 * np.pi / float(L)
    return iy * dk, ix * dk


def ring_index(Ny, Nx):
    """Rounded integer radial ring index on the rfft2 half-plane (convention:
    ring binning on the rounded integer radial index, PLOT_CONVENTIONS.md)."""
    iy, ix = f64_indices(Ny, Nx)
    r = np.sqrt(iy[:, None] ** 2 + ix[None, :] ** 2)
    return np.rint(r).astype(np.int64)


def rfft2_weights(Ny, Nx):
    """Hermitian doubling weights for the half-plane: kx>0 columns doubled,
    kx=0 and the kx=Nx/2 Nyquist column not doubled (PLOT_CONVENTIONS.md)."""
    w = np.full(Nx // 2 + 1, 2.0)
    w[0] = 1.0
    w[-1] = 1.0
    return np.broadcast_to(w[None, :], (Ny, Nx // 2 + 1))


# --------------------------------------------------------------------------- #
def spectral_truncate(qh, scale):
    """Truncate a fine rfft2 spectrum (…, Ny, Nx//2+1) to the coarse
    (…, Ny/scale, Nx/scale//2+1) mode set. Coarse Nyquist lines (ky=-Nc/2 row,
    kx=Nc/2 column) are ZEROED — Hermitian-cleanliness choice, documented in
    the module docstring and meta, machine-checked by gate V2."""
    Ny, Nxh = qh.shape[-2], qh.shape[-1]
    Nx = 2 * (Nxh - 1)
    Nyc, Nxc = Ny // scale, Nx // scale
    h = Nyc // 2
    out_shape = qh.shape[:-2] + (Nyc, Nxc // 2 + 1)
    qc = torch.zeros(out_shape, dtype=qh.dtype, device=qh.device)
    qc[..., :h, :h] = qh[..., :h, :h]                # ky 0..h-1,   kx 0..h-1
    qc[..., h + 1:, :h] = qh[..., Ny - (h - 1):, :h]  # ky -(h-1)..-1
    # row h (ky = -h) and column h (kx = +h) remain zero: coarse Nyquist zeroed
    return qc


class SpecGaussFilter:
    """Composite Gaussian (G1*G2) + spectral-truncation restriction.

    Wraps the production LESFilter (constructed for the cross-check and to
    inherit its parameter validation) but re-implements the transfer on
    EXACT f64 wavenumbers and replaces avg-pool restriction with spectral
    truncation. Keeps the from_physical/from_spectral API so the Pi-builder
    code path is reused unchanged.
    """

    def __init__(self, LESFilter, grid, deriv, scale, width, delta_les,
                 to_physical, to_spectral):
        self.scale = int(scale)
        self.width = float(width)
        self.delta_les = float(delta_les)
        self.grid = grid
        self._to_physical = to_physical
        self._to_spectral = to_spectral

        assert abs(float(grid.Lx) - float(grid.Ly)) < 1e-12, "anisotropic domain"
        L = float(grid.Lx)
        dx = float(grid.dx)

        # --- production-path composite (f32 grid.ksq path), for the cross-check
        prod = LESFilter(grid, deriv, scale=scale, width=width)
        sigma2 = self.delta_les * scale * dx
        prod._gaussian = prod._gaussian * torch.exp(-grid.ksq * (sigma2 ** 2) / 6)
        prod._cutoff_x = torch.ones_like(prod._cutoff_x)
        prod._cutoff_y = torch.ones_like(prod._cutoff_y)
        # Sanaa build-time assert #2: cutoff masks all-ones
        assert bool(prod._cutoff_x.all()) and bool(prod._cutoff_y.all()), \
            "cutoff masks are not all-ones"
        self._prod = prod

        # --- exact f64 composite (the one actually used; L019 dtype pin)
        ky, kx = f64_kphys(grid.Ny, grid.Nx, L)
        ky_t = torch.from_numpy(ky).reshape(1, grid.Ny, 1)
        kx_t = torch.from_numpy(kx).reshape(1, 1, grid.Nx // 2 + 1)
        assert ky_t.dtype == torch.float64 and kx_t.dtype == torch.float64
        ksq = kx_t ** 2 + ky_t ** 2
        self.sigma1 = self.width * dx
        self.sigma2 = sigma2
        G1 = torch.exp(-ksq * (self.sigma1 ** 2) / 6.0)
        G2 = torch.exp(-ksq * (self.sigma2 ** 2) / 6.0)
        H = G1 * G2
        # Sanaa build-time assert #1: the composite the filter USES equals
        # H1*H2 elementwise — compared against the INDEPENDENTLY built
        # production-path composite (f32 grid path vs f64 index path: two
        # genuinely different constructions, L008), at f32-limited tolerance.
        assert torch.allclose(H.to(torch.float32),
                              prod._gaussian.to(torch.float32),
                              rtol=3e-5, atol=1e-7), \
            "f64 composite != production-path composite (H != H1*H2 check failed)"
        assert H.dtype == torch.float64
        self._gaussian = H
        self._G1 = G1
        self._G2 = G2

    def from_spectral(self, qh, output='physical'):
        qh_f = self._gaussian * qh
        qc = spectral_truncate(qh_f, self.scale)
        if output == 'physical':
            return self._to_physical(qc)
        elif output == 'spectral':
            return qc
        raise ValueError(f"output must be 'physical' or 'spectral', got {output!r}")

    def from_physical(self, q, output='physical'):
        return self.from_spectral(self._to_spectral(q), output=output)


# --------------------------------------------------------------------------- #
# verification gates
def transfer_expected(sigma1, sigma2, k):
    """Exact composite transfer at physical wavenumber k (formula, not the
    filter object — the independent side of every transfer assert)."""
    return float(np.exp(-(k ** 2) * (sigma1 ** 2 + sigma2 ** 2) / 6.0))


def gate_v1(filt, grid, report):
    """Filter-transfer measurement on a broadband random field.
    Verifies against Sanaa's expected 0.65 / 0.18 / 0.03 at rings 64 / 128 /
    181 (the 0.84/0.52/0.27 expectation is RETIRED per Sanaa 2026-08-05)."""
    Ny, Nx = grid.Ny, grid.Nx
    L = float(grid.Lx)
    rng = np.random.default_rng(12345)
    q = rng.standard_normal((1, Ny, Nx))
    qh = filt._to_spectral(torch.from_numpy(q))            # (1, Ny, Nxh) complex128
    qh_g = filt._gaussian * qh                              # Gaussian only (fine grid)
    qc = spectral_truncate(qh_g, filt.scale)                # full composite output

    ring_f = ring_index(Ny, Nx)
    ring_c = ring_index(Ny // filt.scale, Nx // filt.scale)
    a_f = qh.abs().numpy()[0]
    a_g = qh_g.abs().numpy()[0]
    a_c = qc.abs().numpy()[0]

    dk = 2.0 * np.pi / L
    iy, ix = f64_indices(Ny, Nx)
    r = np.sqrt(iy[:, None] ** 2 + ix[None, :] ** 2)
    rows = {}
    for n in (64, 128, 181):
        sel = ring_f == n
        m_in = float(a_f[sel].mean())
        m_out = float(a_g[sel].mean())
        H_meas = m_out / m_in
        # independent expectation: formula averaged over the SAME binned modes
        kk = r[sel] * dk
        H_bin = float(np.mean(np.exp(-(kk ** 2) *
                                     (filt.sigma1 ** 2 + filt.sigma2 ** 2) / 6.0)
                              * a_f[sel]) / a_f[sel].mean())
        H_scalar = transfer_expected(filt.sigma1, filt.sigma2, n * dk)
        # coarse-side ratio at matched physical k (post-restriction)
        selc = ring_c == n
        H_coarse = float(a_c[selc].mean() / m_in) if selc.any() else float('nan')
        rows[n] = dict(H_meas_gaussian=H_meas, H_expect_binned=H_bin,
                       H_expect_scalar=H_scalar, H_coarse_over_fine=H_coarse)
        assert abs(H_meas - H_bin) < 1e-9, \
            f"V1 ring {n}: measured Gaussian transfer {H_meas} != binned formula {H_bin}"
    # Sanaa's expected values (machine-checked canonical): 0.65 / 0.18 / 0.03.
    # These are quoted to 2 decimals, so the check uses the matching absolute
    # tolerance (half-unit of the last quoted decimal): exact values are
    # 0.6531 / 0.1817 / 0.0332 (code-line prediction ~0.65/0.18/0.033).
    for n, exp_v in ((64, 0.65), (128, 0.18), (181, 0.03)):
        got = rows[n]['H_expect_scalar']
        assert abs(got - exp_v) <= 0.005, \
            f"V1 ring {n}: scalar transfer {got:.4f} vs Sanaa expected {exp_v}"
    # restriction must preserve the ring-64 amplitude (inside the kept square)
    r64 = rows[64]
    assert abs(r64['H_coarse_over_fine'] - r64['H_meas_gaussian']) \
        / r64['H_meas_gaussian'] < 1e-9, \
        "V1: restriction altered ring-64 amplitudes"
    report['V1_transfer'] = rows
    print("[V1] ring   H_measured   H_binned_formula   H_scalar   coarse/fine")
    for n in (64, 128, 181):
        r_ = rows[n]
        print(f"[V1] {n:4d}   {r_['H_meas_gaussian']:.6f}   "
              f"{r_['H_expect_binned']:.6f}   {r_['H_expect_scalar']:.6f}   "
              f"{r_['H_coarse_over_fine']:.6g}")
    print("[V1] PASS (verified against expected 0.65/0.18/0.03; "
          "0.84/0.52/0.27 retired)")


def gate_v2(filt, grid, report):
    """Restriction exactness: low-k modes pass amplitude-exactly (up to the
    Gaussian factor), fine-only modes map to exactly zero, coarse-Nyquist
    lines are exactly zero (the documented zeroing choice)."""
    Ny, Nxh = grid.Ny, grid.Nx // 2 + 1
    L = float(grid.Lx)
    dk = 2.0 * np.pi / L
    ctype = torch.complex128
    Nyc = Ny // filt.scale

    def one_mode(row, col, amp=0.3 - 0.2j):
        qh = torch.zeros(1, Ny, Nxh, dtype=ctype)
        qh[0, row, col] = amp
        return qh, filt.from_spectral(qh, output='spectral')

    # (a) low-k mode (ky=3, kx=5): amplitude preserved up to the exact Gaussian
    amp = 0.3 - 0.2j
    qh, qc = one_mode(3, 5)
    k35 = dk * np.sqrt(3.0 ** 2 + 5.0 ** 2)
    Hexp = transfer_expected(filt.sigma1, filt.sigma2, k35)
    got = complex(qc[0, 3, 5])
    assert abs(got - amp * Hexp) <= 1e-13 * abs(amp), \
        f"V2a: mode (3,5) amplitude {got} != {amp * Hexp}"
    rest = qc.abs().clone()
    rest[0, 3, 5] = 0.0
    assert float(rest.max()) == 0.0, "V2a: content leaked off (3,5)"
    # physical-space amplitude: irfft2(norm='forward') of the kept mode
    qp = filt._to_physical(qc)
    x = (np.arange(grid.Nx // filt.scale) * (L / (grid.Nx // filt.scale)))
    y = (np.arange(Ny // filt.scale) * (L / (Ny // filt.scale)))
    phase = np.exp(1j * (3 * dk * y[:, None] + 5 * dk * x[None, :]))
    expect = 2.0 * np.real((amp * Hexp) * phase)
    assert np.allclose(qp.numpy()[0], expect, rtol=0, atol=1e-12 * abs(amp)), \
        "V2a: physical-space amplitude mismatch"

    # (b) negative-ky embedding (ky=-100, kx=7) lands on coarse row Nyc-100
    qh, qc = one_mode(Ny - 100, 7, amp=1.0 + 0.0j)
    kneg = dk * np.sqrt(100.0 ** 2 + 7.0 ** 2)
    got = complex(qc[0, Nyc - 100, 7])
    assert abs(got - transfer_expected(filt.sigma1, filt.sigma2, kneg)) < 1e-13, \
        "V2b: negative-ky mode misplaced"
    rest = qc.abs().clone()
    rest[0, Nyc - 100, 7] = 0.0
    assert float(rest.max()) == 0.0, "V2b: content leaked off the negative-ky mode"

    # (c) fine-only modes (per-axis index > 128) -> exactly zero, no fold-back
    for row, col in ((300, 517), (1500, 40), (40, 700)):
        _, qc = one_mode(row, col, amp=1.0 + 0.0j)
        assert float(qc.abs().max()) == 0.0, \
            f"V2c: fine-only mode ({row},{col}) leaked into the coarse grid"

    # (d) coarse-Nyquist lines are zeroed (documented choice)
    for row, col in ((128, 5), (Ny - 128, 5), (5, 128)):
        _, qc = one_mode(row, col, amp=1.0 + 0.0j)
        assert float(qc.abs().max()) == 0.0, \
            f"V2d: coarse-Nyquist mode ({row},{col}) not zeroed"

    report['V2'] = 'PASS (low-k exact, neg-ky exact, fine-only zero, Nyquist zeroed)'
    print("[V2] PASS — restriction exact; amplitude preserved (norm-forward, "
          "no rescale); no alias fold-back; Nyquist lines zeroed")


def gate_v3a_fine_dealias(cpf, filt, deriv_FR, om, dt, report):
    """Fine-leg dealias is real (not a dead path): raw J cloned BEFORE the
    solver's in-place dealias, then compared (L008)."""
    src_raw = cpf._sources_on_grid(om, deriv_FR, dt, 0.0, None, None, 0.0)
    src_keep = src_raw.clone()                 # BEFORE the in-place mutation
    src_deal = deriv_FR.dealias(src_raw)       # mutates src_raw in place
    num = float((src_keep - src_deal).abs().square().sum().sqrt())
    den = float(src_keep.abs().square().sum().sqrt())
    rel = num / den
    assert rel > 1e-12, \
        f"V3a: fine dealias changed nothing (rel {rel:.3e}) — dead code path"
    # effect of the fine dealias on the FILTERED output (expected ~0: the
    # truncation keeps k<=32 phys, the fine cut is ~241 phys — reported as
    # evidence, not asserted as inequality)
    f_deal = filt.from_spectral(src_deal, output='physical')
    f_raw = filt.from_spectral(src_keep, output='physical')
    rel_f = float((f_deal - f_raw).abs().max() / f_deal.abs().max())
    report['V3a'] = dict(fine_dealias_rel_change=rel,
                         filtered_output_rel_change=rel_f)
    print(f"[V3a] PASS — fine dealias changes J by rel {rel:.3e} on the fine "
          f"grid; effect on the filtered output {rel_f:.3e} (expected ~0: "
          f"truncation band << fine dealias cut)")
    return src_deal


def extract_coarse_mask(deriv_LES, Nyc, Nxc):
    """The k_dealias_of pattern (ml_closure/metrics.py): the solver's own
    dealias mask, extracted by pushing a ones field through
    derivative.dealias. Never a hardcoded 2/3 rule."""
    ones = torch.ones((1, Nyc, Nxc // 2 + 1), dtype=torch.complex128)
    kept = deriv_LES.dealias(ones)[0].abs() > 0.5
    return kept.numpy()


def gate_v3b_coarse_mask(deriv_LES, Nyc, Nxc, L, report):
    """Extract the coarse solver dealias mask and compare it to Sanaa's
    per-axis |kx|,|ky| <= 85 expectation. Returns (kept_mask, axis85, matches)."""
    kept = extract_coarse_mask(deriv_LES, Nyc, Nxc)
    iy, ix = f64_indices(Nyc, Nxc)
    axis85 = (np.abs(iy)[:, None] <= 85.0) & (ix[None, :] <= 85.0)
    r = np.sqrt(iy[:, None] ** 2 + ix[None, :] ** 2)
    dk = 2.0 * np.pi / float(L)     # physical k per ring index (L019)
    k_rad_kept = float(r[kept].max())
    k_rad_dropped_min = float(r[~kept].min())
    ax_max_kept = float(np.abs(iy)[kept.any(axis=1)].max())
    matches = bool((kept == axis85).all())
    n_diff = int((kept != axis85).sum())
    info = dict(
        matches_axis85=matches,
        n_kept_solver=int(kept.sum()),
        n_kept_axis85=int(axis85.sum()),
        n_diff=n_diff,
        solver_max_radial_index=k_rad_kept,
        solver_min_dropped_radial_index=k_rad_dropped_min,
        solver_max_axis_index=ax_max_kept,
        solver_k_dealias_physical=k_rad_kept * dk,
    )
    report['V3b_coarse_mask'] = info
    print(f"[V3b] solver coarse dealias: kept {info['n_kept_solver']} modes, "
          f"max radial index {k_rad_kept:.2f} (physical {info['solver_k_dealias_physical']:.3f}), "
          f"min dropped radial index {k_rad_dropped_min:.2f}, "
          f"max axis index {ax_max_kept:.0f}")
    print(f"[V3b] per-axis<=85 expectation: {info['n_kept_axis85']} modes; "
          f"masks {'MATCH' if matches else f'DIFFER on {n_diff} modes'}")
    return kept, axis85, matches


# --------------------------------------------------------------------------- #
def build_valid_mask(chi_obs_bar, chi_sponge_bar):
    """Training-convention valid mask on the coarse grid (population for all
    spectra/plots — L001): obstacle exterior (chi_obs_bar <= 0.5) AND outside
    the sponge (chi_sponge_bar <= 1e-2, dataset sponge_thresh convention).
    No upstream cut: noreflection members have no reflection issue (Sanaa
    2026-08-05 — reflection-era steps skipped)."""
    return (chi_obs_bar <= 0.5) & (chi_sponge_bar <= SPONGE_THRESH)


def shell_spectrum(field2d, valid, weights, rings, nring):
    """Ring-SUMMED |q_hat|^2 of the valid-zeroed field (forward norm, kx>0
    doubled, Nyquist column not doubled). Valid-zeroed windowing (L013):
    the mask multiplies the field BEFORE the FFT; band content is that of
    the WINDOWED field."""
    qh = np.fft.rfft2(field2d * valid, norm='forward')
    p = (np.abs(qh) ** 2) * weights
    return np.bincount(rings.ravel(), weights=p.ravel(), minlength=nring)


def transfer_tz(omega2d, pi2d, valid, weights, rings, nring):
    """T_Z(k) = Re<omega_hat^* Pi_hat> ring-summed, valid-zeroed windowing."""
    wh = np.fft.rfft2(omega2d * valid, norm='forward')
    ph = np.fft.rfft2(pi2d * valid, norm='forward')
    t = np.real(np.conj(wh) * ph) * weights
    return np.bincount(rings.ravel(), weights=t.ravel(), minlength=nring)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="s8_specg refilter for one noreflection member")
    ap.add_argument('member_dir')
    ap.add_argument('--commit', required=True,
                    help='local git sha of the deployed code (L017 provenance)')
    ap.add_argument('--scale', type=int, default=8)
    ap.add_argument('--alpha', type=float, default=1.5)
    ap.add_argument('--delta-les', type=float, default=1.0)
    ap.add_argument('--name', default='DNS')
    ap.add_argument('--coarse-dealias', choices=['stop', 'solver', 'axis85'],
                    default='stop',
                    help="Coarse-leg dealias convention. 'stop' (default) = "
                         "extract + characterize the solver mask, then EXIT "
                         "12 if it mismatches per-axis<=85 (Sanaa gate). "
                         "'solver'/'axis85' proceed with the ruled mask — "
                         "only after Sanaa's explicit ruling.")
    ap.add_argument('--t-cut', type=float, default=None,
                    help='override the NaN-onset truncation (default: NAN_TCUT table)')
    ap.add_argument('--no-plots', action='store_true')
    ap.add_argument('--ab-old', action='store_true',
                    help='also produce the old-Eq5-vs-new A/B Pi shell spectrum '
                         'from the member\'s existing DNS_LES.npz (pilot artifact)')
    args = ap.parse_args()

    t_start = time.time()
    report = {}
    script_bytes = Path(__file__).read_bytes()
    script_sha = hashlib.sha256(script_bytes).hexdigest()
    print(f"[specg] script sha256 {script_sha}  commit {args.commit}  "
          f"job {os.environ.get('JOB_ID', 'local')}")

    cpf = load_cpf()
    from qg._output.filter import LESFilter
    from qg.solver.opt.basis import to_physical, to_spectral
    from qg._input.sources.bc import _per_side_sponge_mask

    mdir = Path(args.member_dir)
    member = mdir.name
    z = np.load(mdir / f'{args.name}_FR.npz')
    with open(mdir / f'{args.name}_FR_params.yaml') as f:
        params = yaml.safe_load(f)

    omega_FR_np = z['omega_FR']
    times = np.asarray(z['times'], dtype=np.float64)
    assert 'chi_obs' in z.files, f"{member}: DNS_FR.npz has no chi_obs (L010: no silent fallback)"
    chi_obs_np = np.asarray(z['chi_obs'])
    B, T_om, Ny, Nx = omega_FR_np.shape
    assert B == 1, f"expected single-batch FR data, got B={B}"
    dt = float(params['time']['dt'])
    gp = params['grid']
    Lx, Ly_ = float(gp['Lx']), float(gp['Ly'])
    print(f"[specg] {member}: FR ({Ny}x{Nx}) x {T_om} frames, times {len(times)} "
          f"({times[0]:.3f}..{times[-1]:.3f}), scale {args.scale}, "
          f"alpha {args.alpha}, delta_les {args.delta_les}")

    # ---- frame/time alignment (the 445-vs-444 off-by-one) ----------------- #
    # VERIFIED against the writer (qg/solver/qg.py, read 2026-08-05): the run
    # loop fills solution[:, save_index] at t=(save_index+1)*save_dt — slots
    # 0..T_t-1 correspond EXACTLY to the stored times — then AFTER the loop
    # `solution[:, -1, ...] = state.out()` overwrites the one extra slot with
    # the FINAL state at t=T_end, which has NO times entry. The extra frame
    # is therefore TRAILING and is dropped. (L014: fact + where verified.)
    frame_align = 'aligned'
    if T_om == len(times) + 1:
        omega_FR_np = omega_FR_np[:, :len(times)]   # prefix view, drops final-state frame
        frame_align = 'dropped_trailing_final_state(qg.py solution[:,-1]=state.out())'
        T_om -= 1
    assert T_om == len(times), f"{member}: frames {T_om} != times {len(times)}"
    # consistency: the stored times must be the in-loop save grid
    # (save_index+1)*save_dt, the mapping the drop rule relies on
    save_dt = float(params['time']['save_rate']) * dt
    t_expect = (np.arange(1, len(times) + 1, dtype=np.float64)) * save_dt
    assert np.allclose(times, t_expect, rtol=0, atol=1e-9), \
        f"{member}: stored times do not match the in-loop save grid " \
        f"(first diffs {times[:3]} vs {t_expect[:3]}) — alignment rule invalid here"
    print(f"[specg] frame alignment: {frame_align}; times == (i+1)*{save_dt:.4g} verified")

    # ---- NaN-onset truncation (Sanaa ruling; V4) -------------------------- #
    t_cut = args.t_cut if args.t_cut is not None else NAN_TCUT.get(member)
    if t_cut is not None:
        keep = times < float(t_cut)
        n_keep = int(keep.sum())
        assert keep[:n_keep].all() and not keep[n_keep:].any(), \
            "t-cut keep-set is not a prefix (times not monotonic?)"
        n_drop = T_om - n_keep
        omega_FR_np = omega_FR_np[:, :n_keep]   # prefix VIEW, no copy
        times = times[:n_keep]
        T = n_keep
        print(f"[specg] NaN-onset truncation: t < {t_cut} keeps {T} frames "
              f"(dropped {n_drop})")
    else:
        T = T_om

    # ---- grids + filter --------------------------------------------------- #
    grid_FR, deriv_FR = cpf._build_grid_and_derivative(gp, device='cpu')
    cp = dict(gp)
    cp['Nx'] = Nx // args.scale
    cp['Ny'] = Ny // args.scale
    grid_LES, deriv_LES = cpf._build_grid_and_derivative(cp, device='cpu')
    Nyc, Nxc = cp['Ny'], cp['Nx']

    filt = SpecGaussFilter(LESFilter, grid_FR, deriv_FR, args.scale,
                           args.alpha, args.delta_les, to_physical, to_spectral)
    print(f"[specg] filter built: sigma1={filt.sigma1:.6g} sigma2={filt.sigma2:.6g} "
          f"cutoff=none restriction=spectral (Nyquist zeroed); "
          f"build asserts (H==H1*H2 two-path, cutoff all-ones) PASS")

    # ---- gates V1, V2 ----------------------------------------------------- #
    gate_v1(filt, grid_FR, report)
    gate_v2(filt, grid_FR, report)

    # ---- gate V3a: fine dealias real + inert-in-product evidence ---------- #
    om0 = torch.tensor(np.ascontiguousarray(omega_FR_np[0, 0]), dtype=grid_FR.ftype)
    gate_v3a_fine_dealias(cpf, filt, deriv_FR, om0, dt, report)

    # ---- gate V3b: coarse dealias mask extraction + Sanaa gate ------------ #
    kept_mask_np, axis85_np, matches = gate_v3b_coarse_mask(deriv_LES, Nyc, Nxc,
                                                            Lx, report)
    if args.coarse_dealias == 'stop':
        if not matches:
            out = mdir / 'MASK_MISMATCH_specg.json'
            with open(out, 'w') as f:
                json.dump(report, f, indent=2, default=float)
            print(f"[specg] STOP (Sanaa gate): extracted solver mask != per-axis<=85. "
                  f"Characterization written to {out}. No Pi built under either "
                  f"convention. Exit {EXIT_MASK_MISMATCH}.")
            sys.exit(EXIT_MASK_MISMATCH)
        coarse_mode = 'solver'   # masks agree; either name is the same mask
    else:
        coarse_mode = args.coarse_dealias
        print(f"[specg] coarse dealias convention (Sanaa ruling): {coarse_mode}")
    if coarse_mode == 'solver':
        coarse_dealias = lambda s: deriv_LES.dealias(s)
        coarse_mask_used = kept_mask_np
    else:
        ax_t = torch.from_numpy(axis85_np)
        coarse_dealias = lambda s: s * ax_t
        coarse_mask_used = axis85_np

    # ---- chi masks (same filter; V4) -------------------------------------- #
    chi_obs_FR = torch.tensor(np.ascontiguousarray(chi_obs_np), dtype=grid_FR.ftype)
    chi_obs_bar_t = filt.from_physical(chi_obs_FR)
    chi_obs_bar = np.asarray(chi_obs_bar_t.numpy(), dtype=np.float32).squeeze()[None]

    # sponge support rebuilt via the PRODUCTION mask builder (L011), params
    # from the member's own yaml; filtered with the SAME filter
    bc = params.get('bc') or {}
    sponge_kw = dict(x_left=float(bc.get('x_left', 0.05)),
                     x_right=1.0 - float(bc.get('width', 0.025)),
                     seam_width=float(bc.get('seam_width', 0.025)))
    chi_sponge_FR = _per_side_sponge_mask(grid_FR, **sponge_kw)
    chi_sponge_bar_t = filt.from_physical(chi_sponge_FR.to(grid_FR.ftype))
    chi_sponge_bar = np.asarray(chi_sponge_bar_t.numpy(), dtype=np.float32).squeeze()[None]

    # wiring check (L008, cross-boundary): the filtered chi must equal the
    # SAME filter applied by an independent numpy path (Gaussian on f64 k +
    # numpy rfft2 truncation) — two implementations, one spec
    qh_np = np.fft.rfft2(np.asarray(chi_obs_np, dtype=np.float64).squeeze(), norm='forward')
    iyf, ixf = f64_kphys(Ny, Nx, Lx)
    H_np = np.exp(-(ixf[None, :] ** 2 + iyf[:, None] ** 2)
                  * (filt.sigma1 ** 2 + filt.sigma2 ** 2) / 6.0)
    qf = qh_np * H_np
    h = Nyc // 2
    qc_np = np.zeros((Nyc, Nxc // 2 + 1), dtype=np.complex128)
    qc_np[:h, :h] = qf[:h, :h]
    qc_np[h + 1:, :h] = qf[Ny - (h - 1):, :h]
    chi_np = np.fft.irfft2(qc_np, s=(Nyc, Nxc), norm='forward')
    err = float(np.abs(chi_np - chi_obs_bar[0].astype(np.float64)).max())
    assert err < 1e-6, f"chi_obs_bar wiring check failed: torch-vs-numpy path max|d|={err:.3e}"
    report['chi_wiring_check_maxdiff'] = err
    print(f"[wiring] chi_obs_bar torch-path vs independent numpy-path max|d| = {err:.3e} PASS")

    # ---- main loop -------------------------------------------------------- #
    ob = np.zeros((T, Nyc, Nxc), dtype=np.float32)
    pi = np.zeros_like(ob)
    t0 = time.time()
    with torch.no_grad():
        for t in range(T):
            om = torch.tensor(np.ascontiguousarray(omega_FR_np[0, t]),
                              dtype=grid_FR.ftype)
            # fine leg: J -> FINE dealias (solver's own mask) -> filter
            src_raw = cpf._sources_on_grid(om, deriv_FR, dt, 0.0, None, None, 0.0)
            src_deal = deriv_FR.dealias(src_raw)          # in-place; raw not reused
            src_f = filt.from_spectral(src_deal, output='physical')
            # coarse leg: filter state -> J on 256^2 -> COARSE dealias at formation
            om_bar = filt.from_physical(om)
            src_bar = cpf._sources_on_grid(om_bar, deriv_LES, dt, 0.0, None, None, 0.0)
            src_bar = coarse_dealias(src_bar)
            ob[t] = om_bar.numpy()
            pi[t] = (src_f - to_physical(src_bar)).numpy()
            if not (np.isfinite(ob[t]).all() and np.isfinite(pi[t]).all()):
                raise RuntimeError(
                    f"{member}: non-finite output at kept frame {t} "
                    f"(t={times[t]:.3f}) — inside the supposedly clean window "
                    f"(L018 hard fail)")
            if t % 25 == 0:
                print(f"[specg] frame {t}/{T} ({time.time() - t0:.0f}s)")

    # ---- V4 NaN scan (all outputs) ---------------------------------------- #
    for nm, arr in (('omega_bar', ob), ('pi_ff', pi), ('times', times),
                    ('chi_obs_bar', chi_obs_bar), ('chi_sponge_bar', chi_sponge_bar)):
        assert np.isfinite(arr).all(), f"V4: non-finite values in {nm}"
    report['V4'] = f'PASS (all outputs finite; t_cut={t_cut}; frames={T})'
    print(f"[V4] PASS — all output arrays finite ({T} frames)")

    # ---- save ------------------------------------------------------------- #
    meta = {
        'filter_convention': FILTER_CONVENTION,
        'filter': ('G1*G2 all-Gaussian: exp(-k^2 (1.5*dx_FR)^2/6) * '
                   'exp(-k^2 (8*dx_FR)^2/6); cutoff=none; '
                   'restriction=spectral truncation to the coarse 256 rfft2 '
                   'mode set; coarse Nyquist lines (ky=-128 row, kx=128 col) '
                   'ZEROED for Hermitian cleanliness; irfft2 norm=forward '
                   '(amplitudes preserved, machine-checked V2)'),
        'pi_definition': ('G[dealias_fine(J_fine)] - dealias_coarse(J_coarse(G[state])) '
                          'JACOBIAN-ONLY (Sanaa 2026-08-05); dealias at product '
                          'formation only, never on assembled Pi or filtered fields'),
        'coarse_dealias_convention': coarse_mode,
        'coarse_dealias_ruling': ('Sanaa 2026-08-05: SOLVER radial mask '
                                  '(ring ~119.7, extracted from '
                                  'Derivative.dealias) — the per-axis<=85 '
                                  'expectation was superseded after the '
                                  'V3b mismatch characterization '
                                  '(22638 vs 14706 modes, 7936 differing; '
                                  'see MASK_MISMATCH_specg.json)'),
        'coarse_dealias_info': report['V3b_coarse_mask'],
        'fine_dealias': report['V3a'],
        'restriction': 'spectral',
        'cutoff': 'none',
        'truth_kmax': 181,
        'nyquist_line': 'zeroed',
        'alpha': args.alpha, 'delta_les': args.delta_les, 'scale': args.scale,
        'k_convention': 'physical k = ring index * 2*pi/L = index/4 at L=8*pi; '
                        'all k arrays exact f64 integer indices (L019)',
        'source': f'{args.name}_FR.npz',
        'frame_align': frame_align,
        't_cut': t_cut, 'frames': int(T),
        'window': [float(times[0]), float(times[-1])],
        'chi_note': 'chi_obs_bar = G[chi_fine] with the SAME filter; '
                    'chi_sponge_bar rebuilt via production _per_side_sponge_mask '
                    'from the member yaml (lrs geometry) then same filter — '
                    'EXTRA key beyond the ordered set, needed by RunData/valid mask',
        'valid_mask_def': 'chi_obs_bar<=0.5 AND chi_sponge_bar<=1e-2 (no upstream '
                          'cut: noreflection vintage)',
        'gates': {k: v for k, v in report.items()},
        'job_id': os.environ.get('JOB_ID', 'local'),
        'host': os.uname().nodename,
        'date': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    out_path = mdir / 'DNS_LES_s8_specg.npz'
    np.savez_compressed(
        out_path,
        omega_bar=ob[None], pi_ff=pi[None], times=times,
        chi_obs_bar=chi_obs_bar, chi_sponge_bar=chi_sponge_bar,
        _scale=np.array([args.scale], dtype=np.int32),
        _alpha=np.array([args.alpha], dtype=np.float64),
        _delta_les=np.array([args.delta_les], dtype=np.float64),
        _restriction=np.array('spectral'),
        _cutoff=np.array('none'),
        _script_sha256=np.array(script_sha),
        _commit=np.array(args.commit),
        meta=json.dumps(meta, default=float))
    print(f"[specg] wrote {out_path} (pi range [{pi.min():.3e}, {pi.max():.3e}]) "
          f"in {time.time() - t0:.0f}s")

    # ---- filter-isolated A/B leg (pilot artifact): Eq.5 production filter
    #      (G1 + sharp cutoff + avg-pool), SAME Jacobian-only + dealias legs.
    #      Isolates the FILTER change from the definition change (the legacy
    #      stored DNS_LES.npz Pi is the FULL-SOURCE J+Brinkman commutator,
    #      ~1/(penalty*dt) amplitudes near the obstacle — orders of magnitude
    #      above any Jacobian-only Pi; L003 reconciliation). --------------- #
    if args.ab_old:
        filt_eq5 = LESFilter(grid_FR, deriv_FR, scale=args.scale, width=args.alpha)
        pi2 = np.zeros_like(pi)
        t1 = time.time()
        with torch.no_grad():
            for t in range(T):
                om = torch.tensor(np.ascontiguousarray(omega_FR_np[0, t]),
                                  dtype=grid_FR.ftype)
                src_raw = cpf._sources_on_grid(om, deriv_FR, dt, 0.0, None, None, 0.0)
                src_deal = deriv_FR.dealias(src_raw)
                src_f2 = filt_eq5.from_spectral(src_deal, output='physical')
                om_bar2 = filt_eq5.from_physical(om)
                src_bar2 = cpf._sources_on_grid(om_bar2, deriv_LES, dt, 0.0,
                                                None, None, 0.0)
                src_bar2 = coarse_dealias(src_bar2)
                pi2[t] = (src_f2 - to_physical(src_bar2)).numpy()
        assert np.isfinite(pi2).all(), "eq5-jonly A/B leg non-finite"
        pdir = mdir / 'plots_specg'
        pdir.mkdir(exist_ok=True)
        np.savez_compressed(
            pdir / 'PI_EQ5FILTER_JONLY_debug.npz', pi_eq5_jonly=pi2,
            note=np.array('DEBUG A/B leg: production Eq.5 filter '
                          '(G1(1.5dx)+sharp cutoff+avg-pool), Jacobian-only, '
                          'fine+coarse dealias as the shipped specg product; '
                          'NOT a training target'))
        print(f"[specg] filter-isolated A/B leg (Eq.5 filter, Jacobian-only) "
              f"computed in {time.time() - t1:.0f}s")

    # ---- post-save artifacts consume the STORED file (verifies the shipped
    #      artifact, not the in-memory arrays) ------------------------------ #
    if not args.no_plots:
        make_plots_and_spectra(mdir, member, out_path, args.ab_old)

    print(f"[specg] {member} done in {(time.time() - t_start) / 60:.1f} min")


# --------------------------------------------------------------------------- #
def make_plots_and_spectra(mdir, member, npz_path, ab_old):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    zz = np.load(npz_path)
    ob = zz['omega_bar'][0]
    pi = zz['pi_ff'][0]
    times = zz['times']
    chi_o = zz['chi_obs_bar'][0]
    chi_s = zz['chi_sponge_bar'][0]
    T, Nyc, Nxc = ob.shape
    valid = build_valid_mask(chi_o.astype(np.float64), chi_s.astype(np.float64))
    validf = valid.astype(np.float64)
    pop_note = ('population: valid mask (chi_obs_bar<=0.5 & chi_sponge<=1e-2), '
                'valid-zeroed windowing (L001/L013)')

    pdir = mdir / 'plots_specg'
    pdir.mkdir(exist_ok=True)

    # ---- field plots every 15 saved frames, valid-mask boundary overlay --- #
    for field, name in ((ob, 'omega_bar'), (pi, 'pi_ff')):
        vmax = float(np.percentile(np.abs(field[:, valid]), 99.5))
        for t in range(0, T, 15):
            fig, ax = plt.subplots(figsize=(6.4, 6.4))
            ax.imshow(field[t], cmap='seismic', vmin=-vmax, vmax=vmax,
                      interpolation='gaussian', origin='lower', aspect='equal')
            ax.contour(validf, levels=[0.5], colors='k', linewidths=0.7)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{member}  {name}  t={times[t]:.2f}  (frame {t})\n"
                         f"specg filter; clim ±{vmax:.3g} (99.5 pct |field| on valid)",
                         fontsize=9)
            fig.tight_layout()
            fig.savefig(pdir / f"{name}_f{t:04d}.png", dpi=110)
            plt.close(fig)
    print(f"[plots] field plots (every 15 frames, valid-mask overlay) -> {pdir}")

    # ---- shell + transfer spectra (PLOT_CONVENTIONS.md) ------------------- #
    rings = ring_index(Nyc, Nxc)
    w = np.asarray(rfft2_weights(Nyc, Nxc))
    nring = int(rings.max()) + 1
    kidx = np.arange(nring, dtype=np.float64)
    kphys = kidx * 0.25   # L = 8*pi (L019: physical k = index/4)

    def time_avg(fn_frame):
        acc = np.zeros((T, nring))
        for t in range(T):
            acc[t] = fn_frame(t)
        return trapz(acc, times, axis=0) / (times[-1] - times[0]), acc

    sp_om, _ = time_avg(lambda t: shell_spectrum(ob[t].astype(np.float64),
                                                 validf, w, rings, nring))
    sp_pi, _ = time_avg(lambda t: shell_spectrum(pi[t].astype(np.float64),
                                                 validf, w, rings, nring))
    tz, _ = time_avg(lambda t: transfer_tz(ob[t].astype(np.float64),
                                           pi[t].astype(np.float64),
                                           validf, w, rings, nring))
    te = np.zeros_like(tz)
    te[1:] = tz[1:] / (kphys[1:] ** 2)

    win = f"window [{times[0]:.2f}, {times[-1]:.2f}], trapz/(t_hi-t_lo)"

    # omega_bar + Pi shell spectra (per member; wrong-filter detector)
    for arr, nm in ((sp_om, 'omega_bar'), (sp_pi, 'pi_ff')):
        fig, ax = plt.subplots(figsize=(7, 4.6))
        ax.plot(kidx[:129], arr[:129], 'k-', lw=1.2, label=f'{nm} (specg)')
        ax.set_yscale('log')
        ax.set_xlim(0, 128)
        ax.set_xlabel('ring index k_idx (physical k = k_idx/4 at L=8*pi)')
        ax.set_ylabel(f'shell |{nm}_hat|^2 (ring-summed, forward norm)')
        ax.set_title(f"{member}  {nm} shell spectrum -- s8_specg\n{win}; {pop_note}",
                     fontsize=8.5)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(pdir / f"spectrum_{nm}_specg.png", dpi=130)
        plt.close(fig)
    np.savez(pdir / 'spectra_specg.npz', k_idx=kidx, k_phys=kphys,
             shell_omega_bar=sp_om, shell_pi=sp_pi, T_Z=tz, T_E=te,
             window=np.array([times[0], times[-1]]),
             population=np.array(pop_note))

    # transfer spectra T_Z, T_E (linear x in ring index, symlog y)
    for arr, nm, lab in ((tz, 'T_Z', 'T_Z(k) = Re<conj(omega_bar_hat) Pi_hat> ring-summed'),
                         (te, 'T_E', 'T_E(k) = T_Z/k_phys^2 (k_phys = idx/4, L019)')):
        lint = 1e-3 * float(np.abs(arr[:129]).max())
        fig, ax = plt.subplots(figsize=(7, 4.6))
        ax.plot(kidx[:129], arr[:129], 'k-', lw=1.2, label=f'{nm} truth (specg)')
        ax.axhline(0, color='0.6', lw=0.6)
        ax.set_yscale('symlog', linthresh=lint)
        ax.set_xlim(0, 128)
        ax.set_xlabel('ring index k_idx, LINEAR (physical k = k_idx/4 at L=8*pi)')
        ax.set_ylabel(nm)
        ax.set_title(f"{member}  {lab} -- s8_specg truth pair\n{win}; {pop_note}; "
                     f"symlog linthresh={lint:.2e} (1e-3*max|truth|)", fontsize=8.5)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(pdir / f"transfer_{nm}_specg.png", dpi=130)
        plt.close(fig)
    print(f"[plots] shell + transfer spectra -> {pdir}")

    # ---- A/B: legacy stored vs new specg vs filter-isolated leg ----------- #
    if ab_old:
        old_path = mdir / 'DNS_LES.npz'
        zo = np.load(old_path)
        pi_old = zo['pi_ff'][0]
        # old vintage carries the same TRAILING final-state extra frame
        # (same writer, qg.py solution[:,-1]=state.out()) — drop the LAST
        To = pi_old.shape[0]
        if To == len(zo['times']) + 1:
            pi_old = pi_old[:To - 1]
            To -= 1
        n_common = min(To, T)
        # SAME population for all curves (L001/L015): the NEW valid mask
        span = times[n_common - 1] - times[0]

        def tavg_shell(arr):
            return trapz(
                np.stack([shell_spectrum(arr[t].astype(np.float64), validf, w,
                                         rings, nring) for t in range(n_common)]),
                times[:n_common], axis=0) / span

        sp_old = tavg_shell(pi_old)
        sp_new = tavg_shell(pi)
        dbg_path = pdir / 'PI_EQ5FILTER_JONLY_debug.npz'
        sp_eq5j = None
        if dbg_path.exists():
            sp_eq5j = tavg_shell(np.load(dbg_path)['pi_eq5_jonly'])

        fig, ax = plt.subplots(figsize=(7.6, 5.0))
        ax.plot(kidx[:129], sp_new[:129], 'k-', lw=1.3,
                label='NEW shipped: specg filter, JACOBIAN-ONLY Pi')
        if sp_eq5j is not None:
            ax.plot(kidx[:129], sp_eq5j[:129], '--', color='0.35', lw=1.1,
                    label='filter-isolated: Eq.5 filter, JACOBIAN-ONLY Pi (recomputed)')
        ax.plot(kidx[:129], sp_old[:129], '-', color='0.6', lw=1.1,
                label='legacy stored: Eq.5 filter, FULL-SOURCE Pi (J+Brinkman)')
        ax.set_yscale('log')
        ax.set_xlim(0, 128)
        ax.set_xlabel('ring index k_idx (physical k = k_idx/4 at L=8*pi)')
        ax.set_ylabel('shell |Pi_hat|^2 (ring-summed, forward norm)')
        ax.set_title(f"{member}  Pi_FF shell A/B -- legacy vs specg; the legacy "
                     f"curve differs in BOTH filter AND Pi definition\n"
                     f"common window [{times[0]:.2f}, {times[n_common-1]:.2f}]; "
                     f"SAME population (new valid mask) for all; {pop_note}",
                     fontsize=8)
        ax.legend(fontsize=7.5)
        fig.tight_layout()
        fig.savefig(pdir / 'AB_pi_shell_old_eq5_vs_new_specg.png', dpi=130)
        plt.close(fig)
        np.savez(pdir / 'AB_pi_shell.npz', k_idx=kidx, shell_pi_old=sp_old,
                 shell_pi_new=sp_new,
                 **({'shell_pi_eq5_jonly': sp_eq5j} if sp_eq5j is not None else {}),
                 n_common=n_common)
        print("[AB] ring   new(specg,Jonly)   eq5filter(Jonly)   legacy(full-source)")
        for n in (5, 20, 64, 100, 127):
            e5 = f"{sp_eq5j[n]:.3e}" if sp_eq5j is not None else "n/a"
            print(f"[AB] {n:4d}   {sp_new[n]:.3e}   {e5}   {sp_old[n]:.3e}")
        print(f"[plots] A/B Pi shell spectrum (3-way) -> "
              f"{pdir / 'AB_pi_shell_old_eq5_vs_new_specg.png'}")


if __name__ == '__main__':
    main()
