# DONE — X3 item 2(a): spectrum of Δt L on the heater cases (Opus Builder B, 2026-10-15)

Spec: `spec/X3_spec_v1.md` v1.2, §4.1. Code: `x3_spectrum.py` (numpy twin), `x3_spectrum_cpucheck.py` (laptop JAX check,
§8.1), and `x3_spectrum_gpu.py` + `x3_spectrum.slurm` (ORCD job, prepared). Numbers are in `results/*.json` and
`run_*_final.log`.

## Verdict

**The heater spectra stay inside the 80° wedge wherever it matters. No Δtλ in the left half plane reaches pe_pfloor's
|P/E| > 1 band. The A-stable refit (item 3, pe_x3r) is not needed for these states.**

The operator: L = the exact heat Jacobian at u_n (κ′ included). spec(L) = spec(L_EE) ∪ {0}, with
L_EE w = K(w/(ρc_v)). The numpy K equals the PRODUCTION operator, the jvp of the JAX-Fluids heat residual (set G), to
5.2e-16 to 6.0e-16. This was checked on the laptop JAX CPU on a 32³ restriction of the strong-heater state: 3
energy-only directions plus a five-field direction; ρ/m rows exactly 0. See `results/cpucheck_N32.json`.

| state | grid | \|λ\|max (LM) | largest-\|Im\| set (LI) | Δt\|λ\|max at the ladder ends |
|---|---|---|---|---|
| strong heater H1 (t = 1.1) | 128³ (full) | 3.922e5 | **all real** (LI returns the LM set, Im = 0) | ×10: 11.0, ×2600: 2857 |
| strong heater H1 | 64³ (conservative restriction) | 9.20e4 | all real | ×10: 2.58, ×2600: 671 |
| hot bump HOTCOND (t = 0) | 64³ (full) | 7.02e7 | all real | ×50: 113, ×3000: 6800 |

- Every Ritz value of L_EE (LM + LI, 16 each, converged, tol 1e-10) is real and negative.
  - max|R(Δtλ)| over them is ≤ 3.1e-4 on every rung, for both sets.
  - The one exception is H1 at 64³, ×10, where |Δtλ| ≈ 2: there it is 0.133.
  - All are < 1: the stiff-axis damping.
- **The full spectrum, interior included, from dense coarse restrictions (all n eigenvalues):**
  - H1 at 16³ (4096 values) and 8³ (512 values):
    - Complex eigenvalues exist only in a cluster at the origin: |λ| ≤ 0.0999 = 2.6e-5·|λ|max (16³) and
      2.5e-5 = 4.9e-8·|λ|max (8³).
    - In the left half plane, 22 eigenvalues (16³) and 8 (8³) lie outside 80°, max angle 89.92° / 89.01°. All are in
      that cluster: at ×2600 their |Δtλ| ≤ 7e-4, where pe_pfloor's |R| excess (∝ y⁶, 1.7e-11 at y = 0.1) is < 1e-17.
    - max|R(Δtλ)| over Re ≤ 0 is 0.9999999999 at every rung, for both sets; no value exceeds 1.
  - Hot bump at 16³ and 8³: the spectrum is entirely real and ≤ 0 (max Re 1.2e-10, 0 eigenvalues outside any wedge).
- **Growth modes (H1 coarse only).** 1122 of 4096 (16³) and 290 of 512 (8³) eigenvalues have small positive real parts:
  max Re λ = 0.70 = 1.8e-4·|λ|max.
  - These are not a P/E stability question. The linearised PDE itself grows there, and |R(Δtλ)|/e^{Re Δtλ} =
    1.0000000000 for both sets: the scheme reproduces the exact growth factor.
  - Caveat: the coarse H1 restrictions clamp 96 (16³) and 60 (8³) faces, where the 4-point face T of the steep
    1e-3 → 0.7 front goes ≤ 0. The full and 64³ states clamp none. The positive eigenvalues may be partly restriction
    artifacts.
  - The hot bump (no clamped faces) has none.
  - The fine-grid rightmost eigenvalues could not be computed on the laptop: ARPACK LR at 64³ did not converge in 2 h,
    because the rightmost eigenvalues of a stiff diffusion operator cluster at 0. The GPU job runs LR with a
    300-restart cap and reports the converged subset.
- **κ′ near steep fronts does not make the large eigenvalues complex.** The extreme eigenvalues at 64³ and 128³ are real
  to round-off. Complex eigenvalues appear only at |λ| ≤ 3e-5·|λ|max (cold region, κ ≈ 0.216·(1e-3)³).
- consistency check (L003):
  - (i) LM is cross-checked against the closed-form symbol of the stencil family. The single-axis frozen-coefficient
    symbol gives max|λ| 3.45e4 (64³) and 1.39e5 (128³). The 3-axis diagonal is 3× that: ≈ 1.03e5 / 4.2e5, consistent
    with LM 9.2e4 / 3.9e5.
  - (ii) The coarse dense spectra and the fine Ritz sets agree that the large-|λ| part is real.
  - (iii) **The frozen-coefficient symbol is NOT an angle bound** (STOP-and-reconcile resolved). It reports 180° / 178.5°
    from the local reaction coefficient (c⁺ − c⁻)/dx (c = κ′∂T at faces). That coefficient is positive where T is convex.
    In the conservative operator ∇·(κ∇y + κ′y∇T) it is cancelled by the advection part. The hot bump shows this: its
    symbol has local "Re > 0" up to 1.8e4, but its exact dense spectrum is entirely real ≤ 0. So the symbol figures are
    reported for scale only, never as a verdict.

## Validation of the method (spec §0 unit checks)

- **V1.** The numpy jvp K vs complex step of the numpy H on the real state: 1.75e-16 (FD: 4e-10).
- **V2, known spectrum.** ARPACK on a constant-coefficient operator of the same stencil family (κ G4 + c F flux
  differences, 24³), whose spectrum is the closed-form Fourier symbol. LM / LR / LI extremes agree to 9.4e-15 / 1.4e-16 /
  2.0e-15, relative to |λ|max.
  - Lesson recorded: LR with (k, ncv) = (8, 40) reported "converged" values that missed the true rightmost eigenvalue (0)
    by 11. The production parameters are (24, 60) for LR, and V2 runs exactly those.
- **CPU-JAX parity** (§8.1): numpy twin vs the production JAX-Fluids heat jvp, 5e-16 (above).
- **Dense mode.** Columns L_EE e_j and numpy eig. The ~0 eigenvalues (|λ| < 1e-12·|λ|max) carry no angle.

## Files (new)

`code/item2a_spectrum/`:
- `x3_spectrum.py`:
  - `Heat` (twin: H, K, L_EE, `local_symbol`);
  - checks: `v1_jvp`, `v2_known`;
  - `image_report` (left/right half-plane split, max|R| per set);
  - `wedge_certificate` (used when an LR set exists);
  - `dense_spectrum`;
  - CLI: `--restrict`, `--dense`, `--modes`, `--from-partial`, `--tag`.
- `x3_spectrum_cpucheck.py`: laptop JAX, production `e2_wrapper.build_residual(...,'G',...)` jvp vs twin.
- `x3_spectrum_gpu.py`: ORCD. Imports `e31_run` as a library (setup_process + make_ctx31). JAX-vs-twin self-check FIRST,
  rel ≤ 1e-12, else exit 5. Then LM / LI / LR (LR capped at 300 restarts, converged subset kept).
- `x3_spectrum.slurm`: the ORCD job, prepared and NOT launched. It writes a provenance stamp (git HEAD + sha256), runs the
  identity cell `SMOKE|TGVm_64|x10|n34` through the runner, then the `x3_idcheck.py` gate (all digits, exit 3/2 on
  differ/missing), then `x3_spectrum_gpu.py H1_128 Q1a_128 HOT_64`.
- `x3_idcheck.py`: tested on a copy of a recorded identity entry (OK / DIFFERS / MISSING).

## What is still open, and the ORCD job

- The weak heater Q1a_128 state is not on the laptop: the gap is covered only by the ORCD job.
- The fine-grid LR set (positive-Re growth modes at 128³) also needs the GPU job.
- Est. ~1.5 L40S GPU-h for the three cases. Laptop numpy at 128³ took LM 320 s + LI 426 s; the GPU jvp is faster, but
  ARPACK's host-side orthogonalisation dominates. LR is capped.
- Launch form (coordinator, from this folder): `sbatch -J x3_spec --nice=200 x3_spectrum.slurm`.
- L017: payloads are .py files, no heredoc python; the stamp is recorded.

RAM: every laptop run was gated on > 2.5 GB free (the 128³ run peaked < 1.3 GB). Laptop runs:
- H1 128³ LM/LI;
- 64³ LM/LI;
- dense 16³ / 8³;
- hot bump 64³ LM/LI and dense;
- CPU JAX 32³ check.
