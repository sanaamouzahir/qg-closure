# Order of accuracy on a smooth real problem (overnight Track S)

ORCD job 25097017, one L40S GPU, 2026-10-07 05:05–05:38 EDT. All 20 planned entries are recorded, and the chain wrote ALL_DONE. The successor job 25133572 was cancelled automatically before it ran. Full tables: `results/trackS/e11s_tables.md`. Raw entries: `results/trackS/orcd_entries/`.

## Bottom line

1. **Taylor–Green is not smooth in time either.** On Taylor–Green 128³ with the conductivity κ = κ₀T³ divided by 100, RK3 alone reaches only about order 1.2 → 1.6 → 2.3 (expected 3).
   - The global errors are 50–110× above the reference error (re-estimated with the observed order; see the Correction section), so this is real.
   - The fine reference marches show the same low order among themselves (about 1.5 between h/4, h/8 and h/16).
   - So no method can show its order on this problem either. The premise that "f is smooth here" does not hold.
2. **The new scheme gives order about 2 → 1.4 on Taylor–Green, not 4.**
   - The FD slope and the exact (JVP) slope give the same errors to 3 digits. The slope is not what limits the order.
   - All errors are tiny (1.9e-10 to 5.3e-9) and every solve converged. Only one exact-slope step hit the pass cap of 50, and it stopped at 1.1e-8 against the target 1e-9.
3. **Stiffness is excluded.** max|Δt λ(L)| at M = 8 is 0.093 on Taylor–Green (0.09 was expected) and 0.10 on the weak heater.
4. **The linear-weight reconstruction did not restore the order. It made the weak heater worse: RK3 ≈ order 1.0–1.1, new scheme ≈ 0.9–1.3.**
   - The test is confounded. The positivity limiters were left on, as in the original order test.
   - A linear 5th-order reconstruction overshoots at steep fronts, which can switch those limiters on. With WENO-Z they were shown to stay off.
   - The reference is also not accurate enough here: its own error is about 1/3–1/5 of the RK3 error, not below 1/10.
   - So this run neither confirms nor rules out WENO-Z weight switching as the cause.
   - **Proposed next step (not run):** the same linear-weight test with the limiters also switched off. A clean switch exists (the E8b limiter-off arm). Also add a count of limiter activations per f evaluation.

## Taylor–Green 128³, κ₀/100 (h_RK3 = 1.02e-4)

**Heat stiffness.** max|λ(L)| = 113.6, so max|Δt λ(L)| = 0.0116, 0.0232, 0.0463, 0.0927 at M = 1, 2, 4, 8. This is non-stiff.

**Reference.** Compensated (Kahan-summation) SSP-RK3 marches at h/16, h/8, h/4 and h/2 from the stored state. "Richardson" is h/8 extrapolated against h/4 assuming order 3; "Kahan h/16" is the plain h/16 march.

The reference's own errors, in the scheme norm (RMS over the 5 fields of the RMS over cells, each field divided by its max |value|):

| | at t₀ + 64h | at the one-step targets t₀ + 9h … 16h |
|---|---|---|
| Richardson, measured as \|R(h/8,h/4) − R(h/4,h/2)\| | 7.8e-12 | 3.2e-13 to 3.5e-13 |
| Kahan h/16, measured as \|h/16 − h/8\|/7 | 2.3e-13 | 1.0e-14 to 1.2e-14 |
| Kahan h/16 minus Richardson | 1.0e-12 | 8.9e-14 to 9.5e-14 |

The /7 assumes order 3; the corrected estimates are in the next section.

**Global error at t₀ + 64h** (Δt = M·h_RK3; new scheme: stop at ‖G‖ ≤ 1e-9‖G₀‖, at most 50 passes)

| against Richardson | M=1 | M=2 | M=4 | M=8 | slopes |
|---|---|---|---|---|---|
| RK3 alone | 9.80e-11 | 2.19e-10 | 6.61e-10 | 3.21e-9 | 1.16 / 1.59 / 2.28 |
| new scheme, FD slope | 1.87e-10 | 7.80e-10 | 2.00e-9 | 5.27e-9 | 2.06 / 1.36 / 1.40 |
| new scheme, exact slope | 1.86e-10 | 7.79e-10 | 1.99e-9 | 5.26e-9 | 2.06 / 1.36 / 1.40 |

| against Kahan h/16 | M=1 | M=2 | M=4 | M=8 | slopes |
|---|---|---|---|---|---|
| RK3 alone | 9.78e-11 | 2.20e-10 | 6.62e-10 | 3.21e-9 | 1.17 / 1.59 / 2.28 |
| new scheme, FD slope | 1.87e-10 | 7.80e-10 | 2.00e-9 | 5.27e-9 | 2.06 / 1.36 / 1.40 |
| new scheme, exact slope | 1.87e-10 | 7.79e-10 | 1.99e-9 | 5.26e-9 | 2.06 / 1.36 / 1.40 |

Solves: mean passes per step were 3.2, 3.9 (exact slope 5.4), 5.1 and 6.9 at M = 1, 2, 4, 8. Nothing stalled and nothing went non-finite. The one capped step was in the exact-slope run at M = 2.

**One-step error**, one step from the reference state at t₀ + 8h (and t₀ + (8 − M)h), compared at t₀ + (8 + M)h. Expected slopes: 4 for RK3, 5 for a 4th-order scheme.

| against Richardson | M=1 | M=2 | M=4 | M=8 | slopes |
|---|---|---|---|---|---|
| RK3 alone | 6.45e-13 | 1.12e-11 | 6.40e-11 | 9.97e-10 | 4.12 / 2.51 / 3.96 |
| new scheme, FD slope | 2.29e-12 | 1.46e-11 | 8.86e-11 | 6.41e-10 | 2.67 / 2.60 / 2.85 |
| new scheme, exact slope | 2.31e-12 | 1.48e-11 | 8.87e-11 | 6.41e-10 | 2.68 / 2.59 / 2.85 |

Against Kahan h/16 the values agree to 2–3 digits (slopes: RK3 4.13 / 2.51 / 3.96; FD 2.66 / 2.60 / 2.85; exact 2.66 / 2.59 / 2.85).

Notes:
- At M = 1 the new scheme's error is about 2× RK3's, globally and per step. A 4th-order scheme on a smooth f would be far below RK3 at the same Δt.
- So the error at small Δt comes from a low-order part of f, not from the scheme's truncation.
- The likely source is WENO-Z weight switching near extrema and stagnation points, which also happens in smooth flows. This was not tested directly.

## Weak heater 128³, κ₀/100, linear-weight reconstruction (h_RK3 = 2.31e-5)

**How the reconstruction was switched.** JAX-Fluids' `stencils/reconstruction/upwind/upwind5.py` is an **empty file (0 bytes)**, so it holds nothing to register.
- I supplied the linear-weight reconstruction in our own code. It is a subclass of JAX-Fluids' own WENO5Base (its stencils, its three candidate polynomials, its optimal weights 1/10, 6/10, 3/10) that always uses those fixed weights. This is the classical 5th-order upwind scheme: on a laptop test it matches (2, −13, 47, 27, −3)/60 to 3e-16 and converges at order 5.0.
- It was inserted in memory into the registry JAX-Fluids' setup reader uses (`jaxfluids.stencils.DICT_SPATIAL_RECONSTRUCTION`). The lane setup's reconstruction stencil was set to it in memory. No solver file was edited.
- Read back in the job:
  - the parsed setup reports UPWIND5, and so does the live convective solver (originally WENO5-Z);
  - reconstruction is still on characteristic primitives;
  - f changed by 19% in relative L2 against the WENO-Z f on the same state;
  - the stock JVP, which is exact for fixed weights, matches a central FD to 3.5e-7.
- Positivity limiters: left ON, as in the original order test.

**Heat stiffness.** max|λ(L)| = 553.7, so max|Δt λ(L)| = 0.0128, 0.0256, 0.0512, 0.1023 at M = 1, 2, 4, 8.

**Reference's own error** at t₀ + 64h: Richardson 2.3e-8, Kahan h/16 1.7e-9, and the two differ by 1.4e-8. The fine marches converge at only about order 0.7 between them, so the reference is **not adequate**: its error is 1/3–1/5 of the smallest RK3 error.

**Global error at t₀ + 64h**

| | M=1 | M=2 | M=4 | M=8 | slopes |
|---|---|---|---|---|---|
| RK3 alone, against Richardson | 6.75e-8 | 1.37e-7 | 2.96e-7 | 6.51e-7 | 1.02 / 1.11 / 1.13 |
| new scheme, exact slope, against Richardson | 1.45e-7 | 3.69e-7 | 7.46e-7 | 1.36e-6 | 1.35 / 1.02 / 0.87 |
| RK3 alone, against Kahan h/16 | 7.24e-8 | 1.38e-7 | 3.00e-7 | 6.46e-7 | 0.93 / 1.12 / 1.11 |
| new scheme, exact slope, against Kahan h/16 | 1.46e-7 | 3.69e-7 | 7.41e-7 | 1.35e-6 | 1.34 / 1.01 / 0.87 |

Solves: mean passes 2.0–3.0. Nothing capped, stalled or non-finite.

**One-step error** from t₀ + 64h

| | M=1 | M=2 | M=4 | M=8 |
|---|---|---|---|---|
| RK3, against Richardson | 5.7e-9 | 7.3e-9 | 7.9e-8 | 3.8e-7 |
| new scheme, against Richardson | 6.2e-9 | 6.7e-9 | 3.3e-7 | 4.4e-7 |
| RK3, against Kahan h/16 | 1.5e-8 | 1.6e-8 | 8.0e-8 | 3.8e-7 |
| new scheme, against Kahan h/16 | 1.5e-8 | 1.6e-8 | 3.3e-7 | 4.4e-7 |

At M = 1 and 2 these errors are at or below the reference's own error (1.4e-8), so they carry no information. No slope is reportable.

**For comparison** (E8b, same problem with WENO-Z): RK3 ≈ 2 and new scheme ≈ 1.8, with the global errors about 500× smaller (1.4e-10 at M = 1). Switching to linear weights raised f's non-smoothness instead of removing it. That is consistent with linear-reconstruction overshoots near the heater front triggering the limiters, but this is not verified.


## Correction (coordinator review): reference errors re-estimated with the observed order

The /7 estimates above assume the fine marches converge at order 3. They do not. So each reference error is re-estimated with the order p the marches actually show.
- p is taken from |h/4 − h/8| / |h/8 − h/16| at each time.
- Error of the Kahan h/16 march: |h/16 − h/8| / (2^p − 1).
- Error of the Richardson value: |h/8 − h/4| / (2^p − 1) × |1 − (2^p − 1)/7|, since with p ≠ 3 the extrapolation no longer cancels the error.
- Check on these estimates: the predicted |Kahan h/16 − Richardson| matches the measured value to within 2× everywhere, so the estimates are consistent.

**Taylor–Green** (observed p = 1.07–1.10 up to t₀ + 8h, 1.3–1.6 after, 1.50 at t₀ + 64h):

| quantity | reference error | smallest scheme error it is used for | ratio |
|---|---|---|---|
| global, t₀ + 64h, Richardson | 1.8e-12 | 9.8e-11 (RK3, M=1) | 53× |
| global, t₀ + 64h, Kahan h/16 | 8.8e-13 | 9.8e-11 | 111× |
| one-step at t₀ + 9h (M = 1), Richardson | 9.8e-14 | 6.45e-13 (RK3) / 2.3e-12 (new scheme) | 6.6× / 23× |
| one-step at t₀ + 9h, Kahan h/16 | 5.0e-14 | 6.45e-13 / 2.3e-12 | 13× / 46× |
| one-step at t₀ + 10h … 16h | ≤ 9.2e-14 | ≥ 1.1e-11 | ≥ 120× |

- **The claim "more than 100× below every scheme error" was wrong.** It holds for the global errors only against Kahan h/16 (111×); against Richardson the margin is 53×.
- It fails for the M = 1 one-step errors. The RK3 one-step error at M = 1 is only 6.6× above the Richardson error, below the 10× rule, so that point is not reliable. This weakens the first one-step RK3 slope (4.12); the later ones stand.
- **The verdicts do not change:** RK3's global slopes (1.2 / 1.6 / 2.3) and the new scheme's (2.1 / 1.4 / 1.4) rest on errors 50–110× above the reference error.

**Weak heater, linear weights** (observed p = 0.69–0.83 from t₀ + 8h on):
- Reference error at t₀ + 64h: Richardson 2.9e-8, Kahan h/16 1.9e-8. The smallest RK3 global error is 6.7e-8: only 2.3× / 3.5× above the reference error.
- **No number on this case is reliable.**
- New observation: the fine marches agree to roundoff up to t₀ + 4h (p ≈ 9, a meaningless value from differences at the 1e-19 level) and lose order between t₀ + 4h and t₀ + 8h. Something switches on at that point in this discretisation. That is consistent with a limiter starting to act, but not verified. The follow-up counts limiter activations to settle it.

## Provenance and rules

- Code: `code/trackS/e11s_gpu.py` (imports the E8 production code and the E8b slope variants read-only), `e11s_chain.slurm`, `deploy_e11s.sh`, `e11s_tables.py`.
- The deploy was sha-checked, atomic and LF-only (`code/trackS/PROVENANCE.txt`). The E8 and E8b imports on ORCD were verified byte-identical before submission. Local git HEAD is 8e1cbba (files uncommitted).
- No commits. Nothing deleted. No positivity clipping. No other job or PAUSE_J10 touched.

**Provenance correction.** The E8 production code on ORCD was changed by another agent at 01:58 EDT on 2026-10-07, after this job was submitted and before it ran. So this run used those versions, not the shas in PROVENANCE.txt; the shas actually used are printed in the job log. The Track S2b follow-up was checked byte-identical against the job-log versions, so it compares like with like.
