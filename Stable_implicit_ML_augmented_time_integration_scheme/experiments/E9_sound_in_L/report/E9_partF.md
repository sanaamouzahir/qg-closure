# Removing the at-rest blocker with the WENO5-Z flux (laptop, CPU)

Date: 2026-10-06. Setup:
- 1D prototype with sound in L at rest, the relaxed weights, κ = 0 and 20 steps per cell. The slope is the production finite difference (c = 1e-7).
- The flux is the WENO5-Z + HLLC mirror. Its ε is 1e-40; the lane's JAX-Fluids uses 1e-30, which is equally non-smooth near flat states.
- Code: `code/partF/` (1D) and `code/partD_pilot/` (GPU pilot plus laptop toy). Numbers: `results/partF/*.json`, with the full per-cell table in `results/partF/tables.md`.

## Verdict and recommendation

- **None of the four chord-matrix and norm variants fixes the WENO5-Z marches, alone or combined.** Those are: the floored norm; frozen-weight products in A (the 1D analogue of the GPU lever 3a); a larger FD step (1e-5 or 1e-4); and A from the linear-weight flux.
  - The best of the ten combinations passes 3 of 12 cells. The production-like FD products pass none.
  - The blocker is not in A. **It is in the residual G:** the WENO5-Z flux is not smooth around small-amplitude or flat states, so the chord stalls at a residual floor of about 3–4% of G0 after the first pass. The production stop rule then accepts that unconverged iterate: its "10 × floor" test fires when the floor is G0 itself. Grid-scale error then grows from 1e-6 to about 0.6 of the density perturbation in 3–5 steps, and the march blows up.
- **What works is a residual-side change: freeze the WENO5-Z nonlinear weights for the step inside G.** This is the standard flux-implicit WENO treatment. f and the slope in G become smooth functions of u, and the chord contracts by about 1e-3 per pass.
  - It changes the converged answer. Where both residuals converge, the difference is 1.6e-5 to 2.2e-4 of the perturbation, which is 2–15% of the scheme's own error against RK3.
- **Best 1D combination: weights frozen at u_n inside G, plus the floored norm.** It passes 8 of the 9 cells that lie inside the scalar limits: rest y = 0.35, 1, 2, 3.5 (acoustic CFL up to 8.9); counter-flow y = 1, 2; spot at convective CFL 0.5 and 1. The cells past the limits fail, as they should.
- **The one in-limit failure is the counter-flow wave at y = 3.5 (Mach 0.3, acoustic CFL 8.9).** It is a real limit the scalar model misses. In a moving gas, the preconditioned chord operator becomes indefinite: 18 eigenvalues with negative real part already at y = 2, and 40 (minimum Re −1.98) at y = 3.5. The cause is that the at-rest L_ac does not commute with the moving-gas Jacobian. Raising the inner cap to 300 does not help.
  - So in a Mach-0.3 flow, sound-in-L-at-rest reaches acoustic CFL ≈ 5. At rest it reaches at least 8.9 (the scalar boundary is 15.6).
- **For the GPU: the linearised frozen-weight residual about the predictor, plus the floored norm.** That is f_G(u) = f(u^P) + J_fz(u^P)(u − u^P), with the slope J_fz(u^P)·f_G(u) and the chord product J_fz(u^P)·v.
  - It needs only the lever-3a frozen-weight JVP that already exists on the GPU; a primal flux with frozen weights would need new JAX-Fluids code.
  - It keeps 4th order, because u − u^P is the predictor error.
  - In 1D it passes 7 of the 9 in-limit cells. It misses rest y = 3.5 (cap 100) and the spot at convective CFL 1 (two capped steps), which the u_n-frozen form passes.
  - The pilot code is ready and toy-tested, and **not submitted**.
- **Lever 3a comparison.** The frozen-weight product makes A linear: its nonlinearity is 1e-7, against 15% for the FD product. Alone it passes 0 of 12 cells (1 of 12 with the floor). Lever 3a is necessary for the GPU form above but not sufficient on its own.

## 1. Pass matrix (all combinations × all cells)

Each cell shows **P** with inner iterations per pass / passes per step, or the failure: NaN@k means nonfinite at step k, "slow" means it hit the 240 s wall with every pass capped, "capped n" means it completed with n capped steps.

| variant | rest y 0.35 | 1 | 2 | 3.5 | 7 | 18 | flow y 1 | 2 | 3.5 | spot c 0.5 | 1 | 2 | passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FD c = 1e-7 (production) | capped 16 | slow | NaN@7 | NaN@4 | NaN@1 | NaN@1 | NaN@16 | NaN@8 | NaN@1 | NaN@18 | NaN@2 | NaN@5 | 0 |
| FD c = 1e-5 | capped 15 | slow | NaN@8 | NaN@6 | NaN@4 | NaN@2 | slow | NaN@7 | NaN@4 | slow | NaN@3 | NaN@4 | 0 |
| FD c = 1e-4 | capped 19 | slow | NaN@9 | NaN@4 | NaN@4 | NaN@1 | slow | NaN@3 | NaN@5 | slow | slow | NaN@4 | 0 |
| frozen-weight product (lever 3a) | capped 2 | NaN@15 | NaN@8 | NaN@8 | NaN@5 | NaN@3 | capped 1 | slow | NaN@5 | capped 1 | NaN@7 | NaN@6 | 0 |
| linear-flux A | **P** 4/4.8 | capped 3 | NaN@15 | NaN@11 | NaN@1 | NaN@1 | **P** 15/3.9 | NaN@20 | NaN@10 | capped 1 | NaN@19 | NaN@9 | 2 |
| FD 1e-7 + floor | capped 18 | slow | NaN@9 | NaN@5 | NaN@4 | NaN@1 | slow | NaN@5 | NaN@5 | slow | NaN@11 | NaN@4 | 0 |
| FD 1e-5 + floor | capped 12 | slow | NaN@9 | NaN@5 | NaN@5 | NaN@3 | slow | NaN@8 | NaN@4 | slow | NaN@10 | NaN@5 | 0 |
| FD 1e-4 + floor | capped 17 | slow | NaN@9 | NaN@4 | NaN@3 | NaN@2 | slow | NaN@1 | NaN@5 | slow | slow | NaN@5 | 0 |
| frozen product + floor | capped 1 | NaN@16 | NaN@8 | NaN@7 | NaN@5 | NaN@3 | **P** 17/5.0 | grew@11 | NaN@6 | capped 1 | NaN@8 | NaN@6 | 1 |
| linear-flux A + floor | **P** 4/4.5 | capped 2 | NaN@18 | NaN@11 | NaN@14 | NaN@1 | **P** 15/4.0 | NaN@20 | NaN@12 | capped 3 | **P** 28/2.3 | NaN@9 | 3 |
| *G, weights frozen at u_n* | **P** 4/2.0 | **P** 6/2.0 | **P** 16/3.0 | slow | NaN@6 | NaN@4 | **P** 14/2.0 | **P** 66/2.8 | slow | **P** 13/3.0 | **P** 39/4.0 | NaN@9 | 7 |
| ***G, weights at u_n, + floor*** | **P** 3/2.0 | **P** 6/2.0 | **P** 14/3.0 | **P** 52/3.0 | slow | NaN@3 | **P** 14/2.0 | **P** 66/3.0 | NaN@7 | **P** 13/3.0 | **P** 37/4.0 | NaN@10 | **8** |
| *G, weights frozen at u^P* | **P** 3/2.0 | **P** 5/2.0 | **P** 13/3.0 | slow | NaN@7 | NaN@4 | **P** 13/2.0 | **P** 65/3.0 | NaN@10 | **P** 14/3.0 | capped 3 | NaN@9 | 6 |
| *G, weights at u^P, + floor* | **P** 3/2.0 | **P** 5/2.0 | **P** 11/3.0 | slow | slow | NaN@4 | **P** 13/2.0 | **P** 64/3.0 | NaN@13 | **P** 14/3.0 | **P** 46/4.0 | NaN@9 | 7 |
| *G linearised about u^P (GPU form)* | **P** 3/2.0 | **P** 5/2.0 | **P** 12/2.0 | slow | NaN@8 | NaN@5 | **P** 13/2.0 | **P** 65/2.0 | grew@13 | **P** 14/2.0 | capped 1 | NaN@9 | 6 |
| ***G linearised about u^P + floor*** | **P** 3/2.0 | **P** 5/2.0 | **P** 11/2.0 | slow | NaN@8 | NaN@6 | **P** 13/2.0 | **P** 66/2.0 | NaN@15 | **P** 13/2.0 | capped 2 | NaN@10 | 6 |

Pass means 20 finite steps, no capped step, and (for waves) a mean amplitude ratio within 2% of the linear prediction of the same scheme on the Fourier symbols.
- Cells inside the scalar limits: rest y ≤ 3.5 (acoustic CFL ≤ 8.9 < 15.6), counter-flow y ≤ 3.5 (Doppler |z_N| ≤ 1.05), and the spot at convective CFL ≤ 1.
- Cells past them: rest y = 7 (CFL 17.8) and 18 (CFL 46), and the spot at convective CFL 2.

## 2. Why the chord-side variants cannot work (evidence)

1. **The FD product through WENO5-Z is nonlinear in its direction.** ‖J(v₁+v₂) − Jv₁ − Jv₂‖/‖J(v₁+v₂)‖ = 0.15 at a 1e-4 sound wave. The frozen-weight product gives 1.0e-7.
2. **With a linear A (frozen product), G is still nonlinear in the directions the chord corrects.** At y = 2, step 0: pass 1 reaches |G|/|G0| = 0.037, and pass 2 rises to 0.074.
   - Along the first chord direction G is nearly linear (|G(u + s·d)| = 0.749 / 0.499 / 0.038 at s = 0.25 / 0.5 / 1).
   - The floor comes from the remaining small-scale error, where the WENO5-Z weights react to the error itself.
3. **Freezing only the slope inside G does not remove the floor** (0.041 → 0.030 → 0.031), whether the weights are frozen at the iterate or at u_n. The floor is in f(u) itself.
4. **The production stop rule then accepts the floor.** The floor is registered at the first stall as the smallest |G| so far, which can be G0, and the step stops at |G| ≤ 10 × floor. Steps were accepted with |G|/|G0| up to 7.4. The grid-scale share of the density perturbation went 1e-6 → 0.014 → 0.59 → 0.76 within 4 steps, then NaN.

## 3. The winning combinations in detail

Each cell gives: ratio (linear prediction); inner iterations per pass; passes; capped steps; median chord defect per pass; f evaluations and A products per step.

| cell | weights frozen at u_n inside G, + floor | G linearised about u^P (GPU form), + floor | linear-flux A + floor (best chord-only) |
|---|---|---|---|
| rest y = 1 | 0.999451 (0.999449); 6.3; 2.0; 0; 5e-4; 7 f / 29 products | 0.999450 (0.999449); 5.2; 2.0; 0; 5e-4; 2 f / 30 products | 0.999450; 7.8; 7.1; 2 capped; 0.58; 16 f / 124 products |
| rest y = 2 | 0.988885 (0.988875); 14.5; 3.0; 0; 2e-3; 9 / 97 | 0.988876 (0.988875); 11.1; 2.0; 0; 9e-4; 2 / 55 | NaN at step 18 (defect 1.24) |
| rest y = 3.5 | 0.929646 (0.929642); 52; 3.0; 0; 3e-3; 9 / 346 | wall limit, cap 100 hit (defect 0.53) | NaN at step 11 |
| counter-flow y = 2 | 0.97131 (0.96079); 66; 3.0; 0; 2e-3; 9 / 439 | 0.97131; 66; 2.0; 0; 1e-3; 2 / 297 | NaN at step 20 |
| spot, convective CFL 0.5 | 13; 3.0; 0; ρ error 2.7e-4; \|p−p0\|/p0 1.0e-5 | 13; 2.0; 0; 2.7e-4; 1.0e-5 | 9 its, 3 capped steps |
| spot, convective CFL 1 | 37; 4.0; 0; ρ error 3.3e-3; 1.5e-4 | 59; 2.1; 2 capped; 3.2e-3 | 28; 2.3; 0; ρ error 2.7e-2 (8× worse); \|p−p0\| 6e-3 |

Two cost notes:
- The GPU form needs 2 full f evaluations per step (f(u^P), and f(u_{n+1}) for the history). Everything else is frozen-weight products.
- The frozen-at-u_n form counts its frozen-flux evaluations as f.

## 4. The answer does not depend on the chord matrix

Values are relative to the reference perturbation |u_RK3 − u_bg|. The RK3 reference uses the full WENO5-Z flux at acoustic CFL 0.4, at the same final time.

| cell | spread among chord variants sharing the production residual (where converged) | frozen-weight G vs full-WENO G | frozen at u_n vs at u^P | floor vs no floor | scheme error vs RK3 |
|---|---|---|---|---|---|
| rest y = 0.35 | ≤ 3.1e-7 | 1.6e-5 – 6.1e-5 | 6.9e-5 | ≤ 3e-8 | 1.1e-3 |
| rest y = 1 | 4.8e-5 (linear flux with vs without floor) | 4.8e-5 – 2.2e-4 | 2.2e-4 | ≤ 4e-7 | 6.7e-3 |
| counter-flow y = 1 | ≤ 5e-6 | 3.2e-5 – 1.5e-4 | 1.6e-4 | ≤ 7e-7 | 2.0e-2 |
| spot, convective CFL 0.5 | ≤ 4.3e-6 | 5e-6 – 2.5e-5 | 7.6e-6 | ≤ 8e-10 | 1.2e-4 |
| rest y = 2, counter-flow y = 2, spot CFL 1 | (full-WENO G does not converge) | — | 1.8e-4 / 1.9e-4 / 7.8e-4 | ≤ 3e-6 | 0.33 / 0.48 / 3.2e-3 |

The norm floor never changes the answer (≤ 3e-6). Freezing the weights inside G changes it by 2–15% of the scheme's own error. That is the accuracy price of the fix, and it is small.

## 5. Remaining limit: the moving-gas inner operator

Dense spectrum of the preconditioned chord operator A·M⁻¹ (exact M), with weights frozen at u_n inside G and the floor:

| cell | min Re λ | eigenvalues with Re < 0 | max \|λ\| | condition number (scaled) |
|---|---|---|---|---|
| rest y = 3.5 (CFL 8.9) | 1.000 | 0 | 21.9 | 1.8e4 |
| rest y = 7 (CFL 17.8) | −1.73 | 16 | 71.7 | 5.1e6 |
| counter-flow y = 2 (Mach 0.3, CFL 5.1) | −0.22 | 18 | 11.5 | 1.1e4 |
| counter-flow y = 3.5 (CFL 8.9) | −1.98 | 40 | 27.6 | 9.4e5 |

At rest the limit agrees with the scalar boundary. In a Mach-0.3 flow the operator is already indefinite at CFL 5.1; GMRES still converges there, but not at 8.9, not even with the inner cap raised to 300 (diagnostic only). Raising this limit needs either the velocity in L (Part E option 1) or a preconditioner for the moving-frame coupling. Neither is in scope here.

## 6. GPU pilot (prepared, not submitted)

`code/partD_pilot/`:
- **`e9_weights.py`.** The relaxed numerators (sha-checked copy of the Part E json). At import it checks the joint order conditions (residual 2.2e-16), W_d < 0, and the absence of poles on 200,000 points. It installs the numerators into the imported production weights module in memory only.
- **`e9_ac.py`.** JAX L_ac in 3D (6th-order central) and the elimination factor solve with jitted Jacobi-CG, plus the symmetric frozen-κ heat term.
- **`e9_step.py`.** `Step9`, a subclass of the production `Step8` (imported, not copied). It adds:
  - L_tot = exact heat JVP + L_ac;
  - M⁻¹ = five elimination solves;
  - an FGMRES predictor preconditioned by the elimination;
  - the relaxed weights;
  - `resid='Glin'`, which uses the lever-3a frozen JVP (E10 `patch_frozen`, imported read-only);
  - `mfloor`.

  The production `MHeat` and `pred_exactL_pc` are rebound in memory only around `Step8.run`, the E8b-toy precedent, and restored in a `finally` block.
- **`e9_pilot.py`.** The Slurm driver (jax only inside an entry). Cells: factor diagnostic on the weak heater and Taylor–Green; Taylor–Green 64³ at M = 2/4/8/16 (20 steps) with controls at M = 2/4; weak heater 128³ at 20× with control; blast 64³ at M = 1/2. Each step logs the chord defect, the checkerboard energy of p and ρ, the pressure spread, and the step-1 error against RK3.
- **`e9_pilot.slurm`** (L40S job, sha stamps, STOP file). **Not submitted.**

Laptop toy (CPU JAX in the `u1venv` venv): a 16³ Euler WENO5-Z toy (Lax–Friedrichs splitting, ε = 1e-30, plus the production heat term), with the frozen JVP via `stop_gradient` on the weights.

| check | result |
|---|---|
| L_ac in JAX vs an independent numpy version | 7e-17 |
| elimination vs dense direct solve, 8³ | 2.1e-14 with heat, 3.8e-14 without |
| scalar operator: smallest eigenvalue of its symmetric part, and symmetry error | 1.001; 1.1e-4 (from the production heat operator's own asymmetry) |
| weights install / restore | ok; order residual 2.2e-16 |
| sound wave at rest, y = 1: production / full residual / linearised residual / + floor | all stable; 43 / 9 / 6 / 7 inner iterations per pass |
| y = 2 | production NaN; full residual NaN at step 5; **linearised residual and + floor: pass, 15–16 iterations, 2 passes, ratio 0.98877 against \|R(2i)\| = 0.98916** |
| y = 3.5 (toy Lax–Friedrichs dissipation is about 1.3× larger than HLLC) | all fail (+ floor survives 5 steps, capped) |
| driver on the toy (same `run_cell` as the GPU) | M = 20 (acoustic CFL 6): control caps every pass, step-1 error 2.8e-3; pilot 2 passes, 14–25 iterations, 0 capped, error 4.0e-6. M = 60 (CFL 18): capped, and the checkerboard diagnostic flags growth (0.003 → 0.55) |

Untested before the GPU: the lever-3a patch on a real JAX-Fluids residual inside `Step9`. E10 validates that patch itself; the pilot only calls it. The patch also differentiates through the positivity limiters at fixed u^P, which is fine for a linear map.

## Deviations

1. **The winning change is on the residual side** (weights frozen for the step inside G). It goes beyond the four requested chord-side variants because none of those could work, for the reason in Section 2. It changes the answer by the amounts in Section 4.
2. The FD step for the slope inside G stays at the production 1e-7; only the products in A were varied.
3. Each 1D cell has a 240 s wall limit; "slow" cells were capped at every pass when stopped.
4. The inner-cap 300 runs are a diagnostic only; production stays at 100.
5. The toy uses Lax–Friedrichs flux splitting rather than HLLC with characteristic reconstruction. It is a plumbing and mechanism test.
6. I deleted one file I had made minutes earlier in this session, a single-cell smoke output (`results/partF/run_frozen.json`), before rerunning the full combination.
