# E9 Part A2: is the new scheme's wave room real? (diagnostic arm) and the deciding-run Arnoldi check

**This is a diagnostic arm, not a production rule change.** It uses the same code: E8's production step for the new scheme, the production norm, and slope = FD (c = 1e-7).

The diagnostic runs differ from production only in the solver caps:

| | passes per step | inner iterations per pass | FGMRES restart |
|---|---|---|---|
| diagnostic | 50 | 300 | 30 |
| production | 10 | 100 | 10 |

The S0 tolerances are unchanged. The ORCD job was 25106388 with successor 25119311, and all 21 entries are recorded. The full tables, including every per-step projection, are in `results/partA_diag/tables_diag.md`; the raw entries are in `results/partA_diag/entries/`.

## Verdict

1. **The new scheme's wave room is real.** Steps whose solve actually met the 1e-6 stop decay at the new scheme's scalar ρ, evaluated at the seeded mode's measured complex eigenvalue z = M·z₁. The agreement is 0.1–0.5% on most cells and 3.5% on one (table 1b).
2. **The 1.44-per-step growth on the 4-cell wave at y = 2 was solver pollution.** Under production caps not one of its 20 steps converged. The two steps that met the stop under diagnostic caps decay at 0.806, against ρ = 0.805. The growth sits in other x-modes injected by stalled solves, not in the seeded mode (section 3).
3. **The contradiction is resolved by the seeded mode's real part.** The scalar prediction of 0.847 used z = iy. The measured eigenvalue has a large real part, z₁ = −0.156 + 1.265i per h_RK3, from WENO dissipation.
4. **The 2√2 cap check holds only partly.** Majority onset is at M ≈ 1.42 for 16 and 8 cells, against 1.49–1.51 predicted. Isolated failures start earlier, at M = 0.85, and the 4-cell wave fails first by stalling.
5. **Deciding runs.** None of the Taylor–Green or blast deciding cells reaches y = 2√2. The Taylor–Green cell's inner-iteration cap is therefore not the acoustic indefiniteness.

## 1. Amplitude ratio over converged steps

**1a, the strict definition.** Converged means status ok and no cap hit on any pass, the same as e8_worker. Cells show ratio (converged steps / 20). RK3 is the reference's mean per-step ratio.

| cells per wavelength | y | M | production caps | diagnostic caps | final \|G\|/\|G0\| median, production → diagnostic | RK3 |
|---|---|---|---|---|---|---|
| 4 | 0.5 | 0.395 | 0.9327 (16) | 0.9332 (18) | 5.8e-7 → 4.6e-7 | 0.9302 |
| 4 | 1 | 0.790 | 0.8484 (4) | 0.8554 (12) | 2.6e-4 → 9.2e-7 | 0.8278 |
| 4 | 1.5 | 1.185 | 0.8460 (8) | 0.8336 (7) | 5.5e-6 → 7.8e-4 | 0.7878 |
| 4 | 2 | 1.581 | none (0) | none (0) | 0.61 → 0.60 | 0.6863 |
| 16 | 0.5 | 1.415 | 0.9999 (8) | 0.9999 (8) | 7.3e-7 → 6.9e-7 | 0.9996 |
| 16 | 1 | 2.830 | none (0) | none (0) | 9.5e-7 → 9.7e-7 | 0.9983 |
| 16 | 1.5 | 4.245 | none (0) | none (0) | 1.3e-6 → 1.5e-6 | 0.9981 |
| 16 | 2 | 5.660 | none; non-finite at step 7 | none (0), 20 steps finite | 1.2 → 1.5e-6 | 0.9967 |
| 8 | 1 | 1.418 | 0.9942 (7) | 0.9943 (11) | 1.3e-6 → 9.0e-7 | 0.9898 |
| 8 | 2 | 2.835 | none (0) | 0.9707 (1) | 3.6e-6 → 3.4e-6 | 0.9681 |
| 8 | 3 | 4.253 | none (0) | none (0) | 2.3e-5 → 5.1e-5 | 0.9604 |

**1b, steps whose solve met the S0 1e-6 relative stop**, even when one pass on the way hit the inner cap. The 16-cell cells at y = 1 and 1.5 reach median |G|/|G0| below 1e-6, but each has some pass that hits the inner cap. That is why the strict definition counts zero of their steps.

| cells per wavelength | y | production caps (steps) | diagnostic caps (steps) | scalar ρ at z = M·z₁ |
|---|---|---|---|---|
| 4 | 0.5 | 0.9323 (15) | 0.9329 (17) | 0.9404 |
| 4 | 1 | 0.8484 (4) | 0.8554 (12) | 0.8861 |
| 4 | 1.5 | 0.8575 (2) | 0.8425 (5) | 0.8412 |
| 4 | 2 | none (0) | **0.8059 (2)** | **0.8051** |
| 16 | 0.5 | 0.9999 (16) | 0.9999 (16) | 0.9999 |
| 16 | 1 | 0.9994 (11) | 0.9994 (11) | 0.9994 |
| 16 | 1.5 | 0.9950 (6) | 0.9950 (5) | 0.9950 |
| 16 | 2 | none (0) | 0.9787 (6) | 0.9787 |
| 8 | 1 | 0.9943 (9) | 0.9943 (11) | 0.9941 |
| 8 | 2 | 0.9712 (2) | 0.9707 (5) | 0.9702 |
| 8 | 3 | none (0) | 0.8847 (1) | 0.8862 |

The diagnostic caps raise the number of solved steps only modestly. Most failing steps end on the 10 × floor rule, meaning a stall, not at a cap. The extra passes do not fix them.

## 2. Scalar prediction from the seeded mode's actual eigenvalue

z₁ is the Ritz value of h_RK3·(J − L) closest to the seeded mode. It comes from an Arnoldi started from the seeded perturbation and has converged in k:

| cells per wavelength | z₁ at k = 8 (Re, Im) | Ritz residual | y₁ by formula |
|---|---|---|---|
| 4 | (−0.15578, 1.26539) | 3e-13 | 1.320 |
| 8 | (−0.00394, 0.70536) | 3e-6 | 0.706 |
| 16 | (−0.00006, 0.35337) | 4e-5 | 0.353 |

ρ at z = iy, the formula, against ρ at z = M·z₁, the actual eigenvalue, against the measured S0-met ratio from table 1b:

| cells per wavelength | y | ρ(iy) | ρ(M·z₁) | measured |
|---|---|---|---|---|
| 4 | 0.5 | 1.0000 | 0.9404 | 0.933 |
| 4 | 1 | 0.9994 | 0.8861 | 0.855 |
| 4 | 1.5 | 0.9940 | 0.8412 | 0.843 |
| 4 | 2 | 0.9743 | 0.8051 | 0.806 |
| 8 | 3 | 0.8942 | 0.8862 | 0.885 |
| 16 | 2 | 0.9789 | 0.9787 | 0.9787 |

**The measured decay matches ρ at the complex z.** At 4 cells per wavelength the real part −0.156 per h_RK3 is WENO dissipation. It is the difference between the user's predictions, which were based on iy, and the measurement. The match is 0.1–0.8% at y = 0.5, 1.5 and 2; at y = 1 the measured value is 3.5% below ρ, with per-step ratios spread 0.72–0.91.

## 3. Where the growth on the 4-cell wave at y = 2 lives

The projection splits the scaled perturbation's Fourier energy into the seeded wavevector (±16, 0, 0) and the rest. Full per-step tables are in `tables_diag.md`.

**With production caps:**
- **Steps 1–5:** the seeded amplitude decays 0.69–0.83 per step, against ρ = 0.805. The rest starts at the round-off level, 6e-9, and is the 2-cell x-mode (32, 0, 0).
- **Steps 1 and 3–6:** these steps stall or cap. Each injects non-seeded energy, multiplying it by 85 at step 1 and by 58 at step 6, when the final |G|/|G0| was 0.48.
- **From step 6:** the rest exceeds the seeded mode, by 1.4–12×. It is carried by 1D x-modes at 2–9 cells per wavelength, for example (32, 0, 0), (30, 0, 0), (12, 0, 0) and (−8, 0, 0), always with k_y = k_z = 0.
- **After that:** the seeded amplitude is then itself contaminated and wanders between 0.5 and 2.7 per step. That is the "1.44 per step".

**With diagnostic caps:** the same picture holds.

**What the growth is not:** it is not the 3D diagonal sound mode. No non-seeded mode with k_y or k_z ≠ 0 ever ranks first.

**A control case, the 4-cell wave at y = 1.5:** the stalls inject the 2-cell x-mode, which then decays once the solves recover. The seeded ratio settles at 0.82–0.85, against ρ = 0.841.

## 4. Cap check: M ≈ 2√2 / max|Im| ≈ 1.5?

The diagonal mode is z_d = the largest-|Im| Ritz value of the wave state from Part A's acoustic-extremes run. Its Ritz residuals are 24–28%. The inner operator is a(z) = 1 − (29/48)z + z²/8.

| cells per wavelength | z_d | M where Re a = 0, pure imaginary | M where Re a = 0, real part included | measured first M with > 50 inner its | measured M with > 50 inner its on at least half the steps |
|---|---|---|---|---|---|
| 16 | −0.640 + 1.899i | 1.49 | 2.14 | 0.85 (1 step of 20) | 1.42 |
| 8 | −0.635 + 1.868i | 1.51 | 2.18 | 1.42 | 1.42 |
| 4 | −0.665 + 1.821i | 1.55 | 2.32 | 1.19 | 2.77 |

- **Partly confirmed.** For 16 and 8 cells per wavelength the majority onset, M = 1.42, sits just below 2√2/|Im| ≈ 1.5. The cap follows Δt, not the seeded wavelength.
- **Partly refuted.**
  - Isolated over-50-iteration steps appear earlier, at M = 0.85 on the 16-cell wave.
  - Including the diagonal mode's real part puts Re a = 0 at M ≈ 2.1–2.3, well beyond the onset. So GMRES slows before indefiniteness.
  - The 4-cell wave fails first by outer stalls with few inner iterations, from M = 0.16, not by inner iterations.

## A2.5. Deciding-run states: are they beyond 2√2?

Two 40-vector Arnoldi runs on h_RK3·(J − L), one from a random start (seed 9001) and one from a checkerboard plus 1e-2 noise start. Both reproduce Part A's extremes.

| state | largest \|Im\| (Re, Im), relative residual | largest \|Re\| (Re), relative residual | acoustic CFL of h_RK3 per direction | acoustic CFL, diagonal sum | y_max = M·max\|Im\| | beyond 2√2 = 2.83? |
|---|---|---|---|---|---|---|
| Taylor–Green 128³ | (−0.0094, 0.0401), 0.13–0.14 | −0.0507, 1e-2 | 0.018, 0.016, 0.017 | 0.045 | M = 20: 0.80; M = 30: 1.20 | no |
| blast 64³ | (−0.074, 0.247), 0.05–0.09 | −0.362, 1e-6 | 0.111 each | 0.319 | M = 5: 1.24; M = 10: 2.47 | no (M = 10 at 87%) |
| blast 128³ | (−0.032, 0.124), 0.02 | −0.155, 5e-6 | 0.054 each | 0.154 | M = 5: 0.62; M = 10: 1.24 | no |

**Consistency check: largest |Im| against the diagonal acoustic CFL.** The wave states give |Im| ≈ 1.9 at a diagonal acoustic CFL of 2.70. Scaling by the diagonal CFL predicts:

| state | predicted largest \|Im\| | measured |
|---|---|---|
| Taylor–Green 128³ | 0.032 | 0.040 |
| blast 64³ | 0.22 | 0.247 |
| blast 128³ | 0.11 | 0.124 |

They cohere within 10–25%, with flow speed and the Ritz residuals accounting for the gap. So the random and checkerboard starts do find the diagonal sound mode, and its size is set by the acoustic CFL.

**What this means for the deciding runs.**
- For Taylor–Green, h_RK3 is not acoustic-limited: its acoustic CFL is only 0.018 per direction. At M = 20 the diagonal sound mode sits at y = 0.80, far inside 2√2. The 100-iteration inner solves on Taylor–Green 128³ at M = 20 therefore have another cause, not the acoustic indefiniteness.
- The blast at 64³, M = 10, is the closest cell, at y = 2.47.

## Deviations and notes

- I added the "met the S0 1e-6 stop" column (1b) alongside the strict converged definition (1a). The strict definition rejects steps that met the tolerance but hit the inner cap in one pass along the way.
- The 4-cell cells were re-marched under production caps in this job, from the same start history, to get the projection. Their ratios match Part A's entries, except at y = 1.5, where 2 steps converged instead of 8; that is the run-to-run sensitivity of stalled solves.
- Housekeeping:
  - nothing committed, nothing deleted;
  - one probe of orcdw, plus one fetch;
  - the fetched tarball is `results/fetch_partA_diag.tgz`.
