# PART_COORD: unreconciled items resolved by the coordinator (from files, plus two small computations)

Items from the digest's "Unreconciled" list (U1–U11). Items U3, U5, U7, U10 are assigned to parts E, C, B, D.

## U1. Answer change from freezing the WENO weights (resolved: the quoted range is wrong)

1. **Task name.** Recompute "answer change from freezing" from the stored per-variant answers.
2. **Plain English.** E9 said freezing changes the 1D answers by "2–15% of the scheme's own error". The digest could not reproduce that range from the table. The table mixes three residual forms. I recomputed each form separately.
3. **Goal.** The correct range, per residual form.
4. **Scheme.** The 1D sound-in-L step, relaxed weights, production stop rule (E9 part F).
5. **Test problem.** The four 1D cells where the full residual converged: sound wave at rest y = 0.35 and y = 1, counter-flow Mach-0.3 wave y = 1, entropy spot convective CFL 0.5 (20-step marches).
6. **Δt.** Acoustic CFL 0.89 / 2.55 / 2.55 / 1.67.
7. **Comparison.** The best-converged full-residual answer at the same final time; RK3 at acoustic CFL 0.4 for the scheme error.
8. **Measurement.** Ratio = |u_frozen − u_full| / |u_scheme − u_RK3|, both relative to the reference perturbation. Source: `E9_sound_in_L/results/partF/compare.json`, keys `answer_diff_vs_best_full_residual` and `err_vs_RK3_rel`.
9. **Table.**

   | cell | frozen at u_n | frozen at u^P | linearised about u^P |
   |---|---|---|---|
   | rest y = 0.35 | 5.7% | 1.5% | 1.5% |
   | rest y = 1 | 3.3% | 0.7% | 1.1% |
   | counter-flow y = 1 | 0.7% | 0.2% | 0.2% |
   | spot CFL 0.5 | 5.5% | 4.0% | 18.3% |

   (± norm floor changes nothing in the second digit.) Spot CFL 1 gives ratios 14–19 for every form, but its full residual did not converge there, so that row is not an answer change; E9 excluded it too.
10. **Verdict.** Resolved. Correct statement: frozen at u_n moves the 1D answer by 0.7–5.7% of the scheme error; all frozen forms together span 0.2–18%. "2–15%" matches no population. Caution: on the GPU (E11 section 12.4, Taylor–Green 128³ at 20×) the frozen-at-u_n root lies about one one-step error from the true root (8× the production error at step 2; 3× on the blast). The 1D cells understate the lag on real 3D states. PART_A tests remedies.

## U2. Wave-room match on the GPU (resolved: wording)

Source: `E9_sound_in_L/report/E9_partA2.md` tables 1b and 2. Measured S0-met decay against scalar ρ at the measured complex eigenvalue z = M·z₁ (diagnostic caps):

| cells/λ | y | measured | ρ(M·z₁) | mismatch |
|---|---|---|---|---|
| 4 | 0.5 | 0.9329 | 0.9404 | 0.80% |
| 4 | 1 | 0.8554 | 0.8861 | 3.5% |
| 4 | 1.5 | 0.8425 | 0.8412 | 0.15% |
| 4 | 2 | 0.8059 | 0.8051 | 0.10% |
| 16 | 0.5 / 1 / 1.5 / 2 | 0.9999 / 0.9994 / 0.9950 / 0.9787 | 0.9999 / 0.9994 / 0.9950 / 0.9787 | < 0.01% |
| 8 | 1 / 2 / 3 | 0.9943 / 0.9707 / 0.8847 | 0.9941 / 0.9702 / 0.8862 | 0.02% / 0.05% / 0.17% |

Verdict: 10 of 11 cells match to 0.0–0.8%; one cell (4 cells, y = 1, per-step ratios 0.72–0.91) is 3.5% off. The verdict sentence "0.1–0.5%" is wrong; "0.0–0.8%, one cell 3.5%" is right. No numerical contradiction.

## U4. "2–5× at low Mach" for velocity in L (resolved: wording)

From the digest A4 table (iterations → cost, velocity-in-L factor over the at-rest factor): uniform Mach 0.05: 3.9 / 5.3 / 13 / 33× at θ·CFL 1 / 5 / 20 / 50; heater with heat, Mach 0.3: 1.8 / 3.5 / 7.8 / 23×. The phrase "2–5×" holds only for θ·CFL ≤ 5. Correct statement: "2–5× for θ·CFL ≤ 5; 8–33× at θ·CFL 20–50, even at Mach 0.05". PART_C tests preconditioners that target exactly this.

## U9. Cap-count windows (resolved: two windows, both correct)

Source: `E9_sound_in_L/results/partA_O/tables_O.md`. Its ratio column counts capped steps over steps 3–20; its "steps done / capped" column counts over all 20 steps. New scheme, 16 cells, y = 1: 18 (steps 3–20) and 20 (all 20). The floored-norm table counts over all 20 (20). New scheme, 8 cells: steps 3–20 → 0 / 11 / 15 / 17 / 18 at y = 0.5 / 1 / 1.5 / 2 / 2.5; all 20 → 0 / 12 / 17 / 18 / 20. "11–18 capped" is the steps-3–20 count for y ≥ 1. No contradiction.

## U11. Option B max ρ inside |z_N| ≤ 2 (resolved: grid density)

1. **Task name.** True supremum of ρ for option B on the relaxed target box.
2. **Plain English.** Two reports gave 2.099 and 2.106. I located the maximum by local optimisation from the 20 best grid points.
3. **Goal.** The exact value.
4. **Scheme.** Scalar model, option B weights (production `scalar_roots`, relaxed weights not installed; asserted).
5. **Test problem.** z_L = x_h + iy, x_h ∈ [−100, 0], y ∈ [0, 100]; z_N = r e^{iφ}, r ≤ 2, φ ∈ [90°, 270°].
6. **Δt.** Folded into z.
7. **Comparison.** Coarse grid (41 × 400 × 40 × 73).
8. **Measurement.** Nelder–Mead on −ρ with box clipping, from 20 starts.
9. **Result.** Supremum ρ = 2.10567 at x_h = 0, y = 4.5396, r = 2 (the edge), φ = 270° (z_N = −2i: sound against the flow). The coarse grid gives 2.09863 at a neighbouring y = 4.64; every start converges to the same point. File `results/COORD/u11_optionB_maxrho.json`, code `code/COORD/u11_optionB_maxrho.py`.
10. **Verdict.** Resolved. 2.106 is the true value; 2.099 was a grid under-sampling (y grid spacing near 4.5 too coarse).

## U6. Cap explanation (resolved: the Arnoldi extreme was too small)

1. **Task name.** Exact linear spectrum of the chord operator on the 64³ seeded-wave state, and restarted-GMRES counts on it.
2. **Plain English.** The GPU scheme without sound in L caps on seeded sound waves near M ≈ 1.42. The old explanation (inner operator turns indefinite at y = 2√2) predicted 1.49 with the pure-imaginary eigenvalue, but 2.14 once the measured real part was included. So "GMRES slows before indefiniteness" was the open claim. I computed the exact spectrum instead of a 40-vector Arnoldi estimate.
3. **Goal.** Does the linear spectrum alone predict the onset?
4. **Scheme.** New scheme without sound in L, κ = 0: L = 0, M = I, chord operator a(Z) = I − (29/48)Z + Z²/8, Z = Δt·J. J = exact symbol of the production flux at rest in its linear-weight limit: per direction, characteristic upwind-5 reconstruction (left/right biased) and the upwind flux (HLLC = Roe upwinding for acoustic fields at rest; entropy and shear fields have zero speed and drop out). FGMRES(10), τ_in 1e-3, x0 = 0 (complex-safe copy of the production port), cap 300.
5. **Test problem.** Gas at rest, 64³ periodic, symmetric acoustic variables; all 64³ wavevectors.
6. **Δt.** M = 0.25–2.83 times h_RK3 = 0.9Δx/c.
7. **Comparison.** Measured GPU onset (E9 part A2 §4): first step > 50 inner its at M = 0.85 (16 cells), majority onset M = 1.42 (16 and 8 cells), 2.77 (4 cells).
8. **Measurement.** Extreme eigenvalues; min Re of the eigenvalues of a(Z); FGMRES iterations for a white-noise right-hand side and for seeded waves (16, 8, 4 cells/λ) plus 1e-3 white noise.
9. **Results.** Exact largest-|Im| eigenvalue per h_RK3: −0.516 − 2.451i (Arnoldi had −0.64 + 1.90i, residual 24–28%). Its own Re a = 0 at **M = 1.417**; the minimum over all modes crosses zero between M = 1.2 and 1.42.

   | M | min Re a | its, white noise | its, seeded 16 | seeded 8 | seeded 4 |
   |---|---|---|---|---|---|
   | 0.5 | 0.90 | 8 | 2 | 2 | 2 |
   | 0.85 | 0.66 | 16 | 2 | 2 | 2 |
   | 1.0 | 0.50 | 22 | 4 | 3 | 2 |
   | 1.2 | 0.24 | 31 | 5 | 5 | 3 |
   | 1.42 | −0.11 | 47 | 7 | 7 | 5 |
   | 1.6 | −0.45 | 64 | 10 | 9 | 6 |
   | 2.0 | −1.36 | 130 | 21 | 19 | 10 |
   | 2.5 | −2.83 | > 300 | 52 | 43 | 18 |
   | 2.83 | −4.00 | > 300 | 96 | 73 | 25 |

10. **Verdict.** Resolved for the majority onset. With the exact extreme eigenvalue (real part included), indefiniteness starts at M ≈ 1.4, and a broad-spectrum residual needs 47 → 64 inner iterations between M = 1.42 and 1.6. Both match the measured majority onset M = 1.42 for 16 and 8 cells. The 4-cell wave's later inner-iteration onset is consistent too (its residual is concentrated in modes that converge fast: 25 its at M = 2.83). The earlier "contradiction" came from the Arnoldi estimate of the extreme, which was 22% too small in |Im|. Not explained by the linear model: the isolated > 50-iteration step at M = 0.85 (model: 16 its); most likely the WENO5-Z nonlinearity of the FD chord product (digest A3/C1), not shown. Files: `code/COORD/u6_gmres_model.py`, `results/COORD/u6_gmres_model_v2.json`. Bearing on sound in L: without sound in L, the acoustic cap is the inner-operator indefiniteness at y_max·M ≈ 2.45·M ≈ 3.5 (Re included), i.e. M ≈ 1.4 h_RK3 on any state whose fastest mode is the grid-scale diagonal sound mode.

## U8. Run-to-run scatter on the GPU (narrowed, kept open)

From PART_B's recount (`code/B/u7_recount.py`, `results/B/u7_recount.json`): the 4-cell wave at y = 1.5 with production caps was run twice with the same configuration, Δt and start (first job vs the diagnostic job's production arm). Steps 1–2 agree (‖G‖/‖G0‖ 1.13e-5 vs 1.14e-5, same inner counts, amplitude to 5 digits). Step 3 diverges: one run hits the cap at 3.5e-5, the other stops on the 10·floor clause at 1.5e-3. After that the trajectories separate (amplitude at step 20: 2.45e-6 vs 4.72e-7). So the scatter is genuine. It is not U7 (U7 is two different "converged" definitions inside one run; resolved by PART_B). Most likely cause: GPU FGMRES non-determinism (E11 U-1) amplified by stalled steps, which the 10·floor clause then accepts at very different residuals. Not proven (no deterministic rerun); kept open.

## Run records (user's per-run fields)

| run | case | scheme and solver steps | Δt (y; acoustic CFL; M·h_RK3) | Δx | t₀ → T, steps | why | what it does | criterion | result |
|---|---|---|---|---|---|---|---|---|---|
| U6 spectrum + GMRES model (`code/COORD/u6_gmres_model.py`, 2026-10-07 15:4x) | gas at rest, 64³ periodic box, linear acoustics, c = 1 | new scheme without sound in L, κ = 0: L = 0, M = I, chord a(Z) = I − (29/48)Z + Z²/8, Z = Δt·J (exact linear-weight symbol of characteristic upwind-5 + upwind flux); one FGMRES(10) solve, τ_in 1e-3, cap 300, x0 = 0 | M = 0.25–2.83 (14 values); acoustic CFL = 0.9·M; y_max = 2.45·M | 1/64 | no march: one linear solve per M | U6: explain the GPU solver cap at M ≈ 1.42 | exact spectrum of the chord operator over all 64³ wavevectors; GMRES counts for white-noise and seeded right-hand sides | does the linear spectrum predict > 50 inner iterations at the measured onset? | yes: Re a = 0 at M = 1.417 for the extreme mode; 47 → 64 its at M = 1.42 → 1.6 (white noise) |
| U6 first run (discarded) | same | same, but real-only FGMRES port | same | same | same | same | same | — | invalid (complex parts dropped); incident logged |
| U11 sup ρ (`code/COORD/u11_optionB_maxrho.py`) | scalar model | option B weights, scalar_roots | folded into z: x_h ∈ [−100,0], y ∈ [0,100], |z_N| ≤ 2 | — | no march | U11: 2.099 vs 2.106 | grid scan + Nelder–Mead from 20 starts | converged supremum | 2.10567 at x_h = 0, y = 4.54, z_N = −2i |

## U5 in 3D (PART_D's unreconciled counter-flow gap): resolved by the same missing term (2026-10-08, resume #2)

1. **Task name.** Extended linear prediction for the counter-flow wave on PART_D's 3D paths.
2. **Plain English.** PART_D measured the sound wave against a Mach-0.3 flow (y = 2) on three 3D code paths and found
   the march 0.6–1.0% less damped than the linear prediction. PART_C had shown in 1D that the prediction misses one
   term: L is rebuilt at u_n and applied to the whole state, and in moving gas L(u_n)U ≠ 0. That adds −q(X)ΔtK to the
   step's right side, with q(x) = (E − P)/x + n_{n+1} + n_n + n_{n−1} = −6.99e-3 x⁴ for the relaxed weights.
3. **Goal.** Check whether the same term closes the 3D gaps. No march; the 16³ toy's symbol rebuilt in numpy (JAX is blocked).
4. **Scheme.** Linearisation of the sound-in-L step (relaxed weights, L = at-rest acoustic operator with the 6th-order
   central D), companion matrix 6×6 per Fourier bin, with and without K = d/dε[L(U + εδ)U] (only the energy row:
   −D(m_bg ∇_U h·δ)). Toy flux: Lax–Friedrichs split (α = 1.3(1 + Mach)), componentwise linear-weight upwind-5,
   conservative difference, γ = 1.4, ρ = 1, p = 1/1.4 (c = 1).
5. **Case.** x-wave, 16 cells per wavelength, N = 16 (Δx = 1/16), against a Mach-0.3 flow; control at rest.
6. **Δt.** y = 2, acoustic CFL 5.09, M = 22.1 h_RK3 (toy convention h_RK3 = 0.3Δx/(1 + Mach)); at rest M = 17.0.
   No march (t₀ → T not applicable).
7. **Comparison.** PART_D's prediction from the toy's own symbol (FD through WENO5-Z at amplitude 1e-4) and PART_D's
   measured mean ratio (10 steps, frozen at u_n + floored norm, ruled stop rule).
8. **Measurement.** |ξ| of the companion eigenvalue whose eigenvector matches the counter-flow sound wave (alignment ≥ 0.9999).
9. **Results** (`code/COORD/u5_toy16_companionK.py`, `results/COORD/u5_toy16_companionK.json`):

   | path | measured | prediction without K | prediction with K | gap without → with K |
   |---|---|---|---|---|
   | 16³ toy (LF-split), this run | 0.964413 | 0.958895 (PART_D, own symbol) / 0.958263 (here, linear weights) | **0.963837** | 0.57% → 0.06% |
   | 1D step (PART_C C5, 80 steps) | 0.97161 (per mode) | 0.96133 | 0.97161 | 1.1% → 7e-6 |
   | 64×2×2 toy (HLLC, γ = 5/3; same case as 1D) | 0.97189 | 0.96183 | 0.97161 (1D value) | 1.0% → 0.03% |
   | real JAX-Fluids 16³ (γ = 5/3, same case as 1D) | 0.9718 | 0.9615 | 0.97161 (1D value) | 1.1% → 0.02% |

   Independent check: the K-free value from the numpy symbol (0.958263) agrees with PART_D's JAX symbol (0.958895)
   to 0.07% (the remaining difference is WENO5-Z vs linear weights at amplitude 1e-4). At rest K = 0 and both
   companions give 0.988833 (|R(iy = 2)| = 0.98916; the difference is the LF dissipation, as expected).
10. **Verdict.** Resolved. The 3D counter-flow gaps are the same missing term as in 1D. With it the gap falls to the
    size of the symbol uncertainty (≤ 0.06%). The two γ = 5/3 paths are compared with the 1D extended value, not with
    their own extended symbol (JAX blocked); their agreement (0.02–0.03%) supports the same conclusion.
