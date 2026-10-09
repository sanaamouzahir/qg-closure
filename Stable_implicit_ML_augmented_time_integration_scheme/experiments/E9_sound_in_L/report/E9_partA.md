# E9 Part A: the present scheme's sound cap, measured

**Slope = FD (c = 1e-7)** in every run in this report. The production step from E8 was used unchanged.

Full tables, including every per-step log, are in:
- `results/partA/tables.md`: sound waves, Taylor–Green, acoustic extremes;
- `results/partA_O/tables_O.md`: the earlier scheme against the new one;
- `results/partA_floor/tables_floor.md`: production norm against floored-momentum norm.

The raw entries are in `results/partA*/entries/`. The three ORCD jobs were:
- Part A chain 25088263, with successor 25088314;
- the earlier-scheme arm 25091819;
- the floored-norm arm 25091872.

All three finished with every entry recorded.

## The schemes and the cells

**The new scheme.** This is the production configuration from E8:
- slope at u_{n+1}, no top rung, option-B weights;
- chord matrix frozen at u_n;
- exact-L predictor solved to τ_P = 1e-3;
- heat-only preconditioner, FGMRES(10), τ_in = 1e-3;
- S0 stop: |G| ≤ max(1e-6 |G0|, 10 × floor);
- caps of 10 passes per step and 100 inner iterations per pass.

**The earlier scheme.** This is E8's fair-control configuration:
- slope and top rung evaluated at the predictor u^P;
- constant top-rung weight 7/1440;
- exact-L predictor solved to τ_P = 1e-6;
- heat-only preconditioner and the S0 stop.

**The sound waves.**
- Uniform gas at rest, with the background taken as the means of the Taylor–Green 64³ state, κ₀ = 0, on a 64³ grid.
- A right-going plane wave along x of relative amplitude 1e-4, with n = 16, 8 or 4 cells per wavelength.
- The builder is E8's, with the wave mode set to grid/n. The 16-cell state is byte-identical to E8's wave state (same sha256), and its y₁ equals E8's.
- The RK3 step is h_RK3 = 0.9·Δx/c_max, so the acoustic CFL at h_RK3 is 0.8999.

**What y means.** y is the wave's frequency × Δt, with y = M·y₁. M is set from the Arnoldi y₁. The acoustic CFL of a cell is M × 0.8999.

**The amplitude ratio.** a_{n+1}/a_n is the ratio of successive magnitudes of the density's Fourier coefficient at the wave mode.

| cells per wavelength | y₁, Arnoldi (2 vectors on h_RK3(J − L)) | y₁, linear formula (2 sin3θ − 18 sin2θ + 90 sinθ)/60 · 0.8999 | relative difference |
|---|---|---|---|
| 16 | 0.35337 | 0.35337 | −2e-6 |
| 8 | 0.70541 | 0.70572 | −4e-4 |
| 4 | 1.26540 | 1.31988 | −4.1e-2 |

## A1. The cap on sound waves, new scheme, 20 steps

A cell fails when any step has a pass with more than 50 inner iterations, ends at a cap, or goes non-finite. This is the spec's definition.

The first column gives the cap in the spec's sense. The second gives the cap counting only the inner-iteration criterion.

| cells per wavelength | cap (last passing y → first failing y) | acoustic CFL at the cap | first y with more than 50 inner iterations | first non-finite y |
|---|---|---|---|---|
| 16 | 0.2 → 0.3 | 0.51 → 0.76 | 0.3 (one step); 15 of 20 steps at y = 0.5 | 2 (CFL 5.1) |
| 8 | 0.5 → 1 | 0.64 → 1.28 | 1 | 3.5 (CFL 4.5) |
| 4 | 0.1 → 0.2 | 0.07 → 0.14 | 1.5 (CFL 1.07) | 2.5 (CFL 1.78) |

- **Where the cap falls in step size.** In acoustic CFL the cap is about 0.8–1.3. That is a ratio Δt/h_RK3 of about 0.85–1.4, roughly the same for every wavelength.
- **Why the wavelength does not set it.** At h_RK3 the largest imaginary Ritz value is 1.82–1.90 for all three wave states (A3 below). That is the background gas's own fastest acoustic mode: a diagonal mode with about 3.5–4 cells per wavelength along each axis. It is present in all three states, so the cap follows Δt, not the seeded wave.
- **The 4-cell wave.** Its early failures at y = 0.2–1 are pass-cap and stall failures with only 2–15 inner iterations per pass. The chord iteration converges linearly at about 0.56 per pass and runs out of its 10 passes. Its inner-iteration cap is at acoustic CFL 1.07.
- **Damping when the march survives.** When steps cap but stay finite, the wave stays damped:

  | cells per wavelength | y | amplitude ratio | RK3 reference |
  |---|---|---|---|
  | 16 | 1.5 | 0.995 | 0.998 |
  | 8 | 3 | 0.887 | 0.960 |

  Past the non-finite threshold the amplitude grows by 2–20× per step.
- **Minimum pressure.** min p/p₀ − 1 stays at the wave's own −1.7e-4 until the march goes non-finite.

The full table per n (passes, inner iterations per pass and step, capped, amplitude ratio, min p) is in `results/partA/tables.md`.

## A2. Taylor–Green 64³, new scheme, 10 steps

| M | passes per step | most inner iterations in a pass | capped steps | largest final |G|/|G0| | error at step 10 |
|---|---|---|---|---|---|
| 2 | 3 | 5 | 0 | 2.3e-7 | 1.1e-9 |
| 3 | 3–5 | 8 | 0 | 7.2e-7 | 3.9e-9 |
| 4 | 4–6 | 10 | 0 | 8.2e-7 | 1.0e-8 |
| 6 | 5–10 | 36 | 0 | 3.0e-5 (step 10 stopped on the 10 × floor rule) | 6.1e-8 |

There is no cap up to M = 6. The inner iterations grow, and at M = 6 the last step stopped on the 10 × floor rule after 10 passes. The |G| histories are in the tables file.

## A3. Acoustic extremes: 40-vector Arnoldi on h_RK3·(J − L)

The start vector is the E8 gate's. The largest |λ| reproduces the E8 gate on all 7 shared states, to 5e-10 or better. The table uses FD products; the AD route is in the tables file.

| state | largest \|Re\| (Re, Im), relative residual | largest \|Im\| (Re, Im), relative residual |
|---|---|---|
| Taylor–Green 64³ | (+0.107, 0), 2.5e-2 (AD: −0.178) | (−0.018, 0.078), 0.14 |
| Taylor–Green 128³ | (−0.052, 0), 1.8e-2 | (−0.0085, 0.040), 0.14 |
| blast 64³ | (−0.362, 0), 1.3e-4 | (−0.074, 0.247), 5.4e-2 |
| blast 128³ | (−0.155, 0), 1.6e-4 | (−0.032, 0.124), 1.7e-2 |
| weak heater 64³ | (−0.0113, 0), 7.5e-3 | (−0.0025, 0.0088), 3.1e-2 |
| weak heater 128³ | (−0.0058, 0), 3.8e-3 | (−0.0013, 0.0046), 8.6e-2 |
| strong heater 128³ | (−0.00093, 0), 2.0e-2 | (−0.00017, 0.00076), 0.14 |
| conduction bump 64³ | (−3.03, 0), 4.9e-5 | (−0.94, 1.44), 0.13 |
| wave, 16 cells | (−3.12, 0), 4.8e-2 | (−0.64, 1.90), 0.24 |
| wave, 8 cells | (−3.12, 0), 5.1e-2 | (−0.64, 1.87), 0.27 |
| wave, 4 cells | (−3.14, 0), 4.2e-2 | (−0.66, 1.82), 0.28 |

**Where the extreme modes sit:**
- **Largest |Re|.** In every state this is a two-cell checkerboard mode, wavevector (N/2, N/2, N/2), mostly in the energy field.
  - In the blast, the strong heater and the conduction bump it sits at the hottest cell, within 0–2 cells, with 27–97% of its energy in a 9³ cube.
  - In the weak heater it sits 9–13 cells from the hottest cell.
  - In Taylor–Green and the waves it is spread out: half the energy takes 0.0002–16% of the cells.
- **Largest |Im|.** This is a diagonal acoustic mode with about 1.9–2.4 cells per wavelength along the diagonal, mostly in the energy field.
  - In the heaters and the blast it lies near the hot core, 0–13 cells from the hottest cell.
  - In Taylor–Green and the waves it is spread over the domain.

**Convergence.** The largest-|Im| Ritz pairs are poorly converged (relative residuals 2–28%), so read their values to about ±20%. The largest-|Re| pairs are converged to 1e-4–5e-2.

**Why the physical cases' |Im| is small.** For Taylor–Green, the blast and the heaters, h_RK3 is already the acoustic step. Their largest |Im| at h_RK3 (≤ 0.25) is therefore far below the waves' 1.9, which come from the synthetic 0.9-CFL step.

## The earlier scheme against the new one, seeded waves, production norm

Amplitude ratio: mean over steps 3–20 [min, max]. The tag [k cap] means k of those steps capped; their ratios are still included. Steps done is shown when fewer than 20.

**16 cells per wavelength:**

| y | earlier scheme, measured | new scheme, measured | earlier scheme, scalar ρ(iy) | new scheme, scalar ρ(iy) |
|---|---|---|---|---|
| 0.5 | 4.45 [0.982, 59.7] [6 cap], 19 steps then non-finite | 0.9999 [0.9999, 0.9999] [12 cap] | 1.0006 | 1.0000 |
| 1 | 2.16 [0.46, 10.2] [3 cap], 12 steps then non-finite | 0.9994 [18 cap] | 1.0393 | 0.9995 |
| 1.5 | 547 [1.31, 1093] [2 cap], 4 steps then non-finite | 0.9950 [18 cap] | 1.3322 | 0.9953 |
| 2 | 7.80 [1.94, 15.8] [3 cap], 5 steps then non-finite | 3.27 [1.10, 5.26] [4 cap], 7 steps then non-finite | 1.9200 | 0.9789 |
| 2.5 | 3.46 [2.08, 5.79] [1 cap], 5 steps then non-finite | 3.61 [3.06, 4.41] [4 cap], 6 steps then non-finite | 2.7033 | 0.9445 |

**8 cells per wavelength:**

| y | earlier scheme, measured | new scheme, measured |
|---|---|---|
| 0.5 | 0.9978 [1 cap] | 0.9973 |
| 1 | 1.0185 [0.877, 1.034] [7 cap] | 0.9943 [11 cap] |
| 1.5 | 2.32 [0.60, 7.74] [3 cap], 15 steps then non-finite | 0.9880 [15 cap] |
| 2 | 2.78 [1.72, 6.33] [2 cap], 9 steps then non-finite | 0.9707 [17 cap] |
| 2.5 | 20.9 [2.69, 39.1] [1 cap], 4 steps then non-finite | 0.9361 [18 cap] |

**4 cells per wavelength:**

| y | earlier scheme, measured | new scheme, measured | earlier scheme, predicted | new scheme, predicted |
|---|---|---|---|---|
| 0.5 | 0.9334 [0.910, 0.946] | 0.9343 [0.911, 0.947] [2 cap] | 0.955 | 0.956 |
| 1 | 0.866 [0.796, 0.928] [5 cap] | 0.872 [0.724, 1.138] [8 cap] | 0.918 | 0.914 |
| 1.5 | 0.799 [0.312, 1.279] [7 cap] | 0.839 [0.778, 1.070] [9 cap] | 1.054 | 0.879 |
| 2 | 1.397 [0.467, 1.829] [5 cap] | 1.444 [0.328, 5.66] [6 cap] | 1.470 | 0.847 |
| 2.5 | 2.12 [0.484, 5.11] [3 cap], 14 steps then non-finite | 2.26 [0.243, 7.39] [3 cap], 17 steps then non-finite | 2.100 | 0.812 |

**Reading these tables:**
- **Early growth of the earlier scheme matches its scalar model.** On the 16-cell wave at y = 0.5 its first steps grow by 1.0005 per step, against a scalar ρ of 1.0006. The march then goes non-finite at step 19.
- **The new scheme follows its scalar ρ(iy) on the 16-cell wave** up to y = 1.5 (0.9999 / 0.9994 / 0.9950 against 1.0000 / 0.9995 / 0.9953), even though every step capped. It goes non-finite from y = 2, where every step hits the inner cap.
- **On the 4-cell wave the two schemes are within 1% of each other** up to y = 1. Both are below both sets of predictions, by 0.02–0.05. At y = 2 both grow, at about 1.4 per step. That matches the earlier scheme's predicted 1.47 but not the new scheme's predicted 0.847. These cells cap on 5–9 of 20 steps.

## Floored-momentum norm arm

**The code change.** It applies to this arm only, in memory, and no E8 file was edited.
- `e9aF_gpu.FlooredNorm` is a subclass of `e8_scheme.Norm`. Its momentum scale is max(max|m_field|, ρ̄·c̄), with ρ̄ and c̄ from the wave's build entry (ρ̄c̄ = 1.0178). The other scales are unchanged.
- It is bound to `e8_step.Norm`, used at e8_step.py:162, which feeds the new scheme's stop test, FGMRES scaling and logged ratios.
- It is also bound to `e8_scheme.Norm`, used at e8_scheme.py:318 (the same for the earlier scheme) and at e8_worker.py:289 (the reference-norm column).
- Recorded scales on the 16-cell wave: momentum raw 1.0e-4 / 0 / 0, floored to 1.0178. Density 1.036 and energy 0.900 are unchanged.

| cells per wavelength | y | new scheme, production norm | new scheme, floored norm | earlier scheme, production norm | earlier scheme, floored norm |
|---|---|---|---|---|---|
| 16 | 0.5 | 0.9999, 12 capped | 0.9999, 11 capped | 4.45, non-finite at step 19 | 11.8 [0.98, 196], 8 capped, 20 steps finite |
| 16 | 1 | 0.9994, 20 capped | 0.9994, 20 capped | non-finite at step 12 | non-finite at step 9 |
| 16 | 1.5 | 0.9950, 20 capped | 0.9950, 20 capped | non-finite at step 4 | non-finite at step 4 |
| 16 | 2 | non-finite at step 7 | **0.9786, 20 steps, all capped** | non-finite at step 5 | non-finite at step 6 |
| 16 | 2.5 / 3 / 4 / 5 | non-finite at step 6 / 6 / 5 / 5 | non-finite at step 7 / 6 / 6 / 4 | non-finite at step 5 (y = 2.5) | non-finite at step 5 (y = 2.5) |
| 8 | 0.5 | 0.9973, 0 capped | 0.9973, 0 capped | 0.9978, 1 capped | 0.9978, 1 capped |
| 8 | 1–3 | 0.994 / 0.988 / 0.971 / 0.936 / 0.886, 12–20 capped | identical to 4 digits, 10–20 capped | non-finite from y = 1.5 | non-finite from y = 1.5 |
| 8 | 4 / 5 | non-finite | non-finite | – | – |
| 4 | 0.5 | 0.934, 2 capped | 0.934, 2 capped | 0.933, 0 capped | 0.933, 0 capped |
| 4 | 1 | 0.872, 9 capped | 0.850, 8 capped | 0.866, 5 capped | 0.866, 4 capped |
| 4 | 1.5 | 0.839, 9 capped | 0.788, 12 capped | 0.799, 7 capped | 0.820, 11 capped |
| 4 | 2 | 1.44, 7 capped | 1.59, 2 capped | 1.40, 6 capped | 1.48, 3 capped |
| 4 | ≥ 2.5 | non-finite | non-finite | non-finite | non-finite |

Inner iterations per pass and step for each cell are in `results/partA_floor/tables_floor.md`.

**What the floor changed:**
- It barely changes the inner iteration counts or the cap count. The cap therefore does not come from the norm's momentum scaling.
- It does change one cell: the new scheme on the 16-cell wave at y = 2 survives all 20 steps, damped at 0.9786 against a scalar ρ of 0.9789, instead of going non-finite at step 7.

## Caveat: the production norm

The production norm scales each momentum field by its own max. For a gas at rest that max is about the wave amplitude (1e-4), or zero, which is then replaced by 1. That makes the scaled chord operator badly conditioned; the 1D prototype found cond ~1e7, which can cap the solver. The norm was not changed in the production-norm arms. The floored-norm arm above measures what this caveat costs on these waves.

## Deviations

1. I added y = 0.05, 0.1, 0.2, 0.3 to the sound-wave grid for the new scheme. E8's 16-cell wave had already capped at y = 0.35 (M = 1), so the spec's grid, starting at 0.5, would not bracket the cap.
2. M comes from the Arnoldi y₁. The y from the linear formula is reported next to it; it differs by 4% at 4 cells per wavelength.
3. The wave state is written once, with its final metadata. E8 writes it twice only because its conduction branch needs that.
4. The acoustic-extremes Arnoldi was rerun rather than reused, because locating the modes needs the Ritz basis. It uses the same seed and operator as the E8 gate and reproduces the gate's extremes. AD was added for Taylor–Green, as in E8.
5. In the earlier-scheme and floored-norm tables, the amplitude ratio is the mean over steps 3–20, as the coordinator specified. In the sound-wave table it is over all steps.
6. Other agents edited `e8_paths.py` and `e8_worker.py` after Part A was deployed. Their PROVENANCE records the edits as additive only (entry lists and log fields), so the computation is unchanged. The earlier-scheme and floored-norm arms imported the current files; their shas are in PROVENANCE_O.txt and PROVENANCE_F.txt.

## Housekeeping

- No commits, nothing deleted, no other jobs touched.
- `results/partA/CHAIN_JOBS` on ORCD has one malformed line, left by a failed first submit attempt that queued nothing.
- `results/fetch_partA.tgz` on the laptop is the tarball of the fetched results.
