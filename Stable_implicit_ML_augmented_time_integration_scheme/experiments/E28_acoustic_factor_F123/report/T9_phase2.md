# E28 T9 (phase 2): 1D support for the 3D acoustic lane A1, on pe_pfloor

Laptop only. Weights pe_pfloor (E28_WEIGHTS = E27 results/O1/sets/pe_pfloor.json; μ unchanged: 1 − (29/48)z + z²/8).
1D, N = 128, Δx = 1/128, γ = 5/3, R = 0.6, heat ratio 30 unless stated. CFL = (c+|u|)Δt/Δx. Marches follow the T2
protocol: RK3 start + 30 steps, T = 31Δt, error at T against RK3 at Δt_RK3/4. f-calls are the primary cost; walls
are "loaded" (shared laptop). μ⁻¹ is by the ONE-solve form in every row marked 1s. The two task-1 rows without it
used the two-solve form.

## RECOMMENDATION TO A1 (read this first)

1. **Complex heat poles need no code change.** Every heat-block path handles the complex factors (I − (Δt/p_j)L) of
   pe_pfloor exactly, checked against dense to round-off:
   - production 6c;
   - the temperature form TH;
   - the E-row CG, which is already COCG (non-conjugated rᵀz).

   Conjugate pairs applied to a real vector return a real vector to 2e-16. The leftover imaginary part with CG at
   1e-3 is the CG error: 1e-7 with TH, 1e-3 with 6c. Taking the real part is correct. Do not use a Hermitian (conjugated)
   CG on these factors: it fails (3000 iterations, error 1-12).
2. **Arm to carry: B9s + k = 3 + chord refresh every pass, with F2(a) solved by the portable route.** In full:
   - P+TH (T8) with one-solve μ⁻¹;
   - stall2g stop rule (the provisional base);
   - k = 3 inner GMRES iterations on A_lin instead of 2;
   - the chord's J products re-linearised at the current iterate at every pass (starting at the predictor), with
     the GCRO kept space emptied whenever the chord changes;
   - F2(a)'s shifted solve by GMRES with the exact mean-state block-FFT conditioner at 1e-6.

   This is a DECLARED BUNDLE of three changes on B9s. The single-change ablation rows are in section 4. On every
   cell tested it is the cheapest or close to it, and it holds every rung that any arm reached (table below).
3. **Portable F2(a) solve with variable velocity: verified (the open 3D item of T6/T7).**
   - Route: GMRES(30) on the full system (B_a − r₁I)x = q, conditioned by the EXACT inverse of the same operator at
     the mean state. That operator is block-circulant: one 5×5 solve per Fourier mode in 3D (3×3 in 1D) between
     one forward and one inverse FFT of the fields.
   - Exact: it matches dense to ≤ 1.2e-13 in all 50 cells.
   - Cost per shifted solve, at 1e-3 / 1e-6: 2-6 / 3-11 iterations on near-uniform states up to CFL 32. Each
     iteration is one B_a matvec plus one conditioner application (1D walls 0.05 f and 0.07 f).
   - Not flat when the velocity varies with sign changes (u = M c sin 2πx): Mach 0.3 needs 10-16 iterations and
     Mach 0.7 needs 24-51 at CFL 8-32.
   - Inside F3 the 1e-3 solve keeps the sparse-LU outer counts in every heated cell, and is better in several.
     Inside the k = 3 bundle use 1e-6: 1e-3 loses the heated-rest CFL-8 rung.
   - With the one-solve form it costs half.
4. **True-residual check: use it as a monitor, not as a restart.**
   - On the heated wave at rest (chord condition ~1e10-1e12), its restart from the true residual diverged at step
     22 of the CFL-4 march (100 inner iterations, G/G0 0.53).
   - The same arm with the check off completes (26.4 f/step, same error).
   - Where nothing goes wrong it costs 4-6 f/step.
5. **Accuracy warning for the weight choice (E27).**
   - On the heated Mach-0.3 wave, pe_pfloor is 2.5× / 2.2× LESS accurate than option B at CFL 4 / 8
     (2.2e-2 vs 9.0e-3; 0.47 vs 0.22).
   - It is more accurate at CFL 2 and on the wave at rest (6.2e-4 vs 2.7e-3 at CFL 2).
   - This is a property of the weights: the step's linear scheme from dense matrices, with no solver, reproduces
     it within 15-35 %, and both sets are identical without heat.
6. **Heated limits, named with numbers.**
   - Heated wave at rest, CFL 8: TWO pieces bind. The ONE-pass floor detection of the old stop rule fails the step
     at pass 2, even with EXACT chord solves; stall2g removes it. The frozen chord makes pass 1 grow or cap; chord
     refresh fixes it.
   - Density spots at CFL 4: the frozen linearisation POINT binds, not the omitted f''f term. A chord refreshed at
     every iterate converges like exact Newton.

| cell (heat 30) | B9s = P+TH+1s+tc+stall2g | **recommended arm** (k3 + chk + fft6 on B9s) | option-B P+TH (T8, for reference) |
|---|---|---|---|
| wave Mach 0.3, CFL 2 / 4 / 8 (M 67 / 133 / 267) | 21.9 / 26.9 / 61.7 f/step | **18.0 / 23.4 / 46.5** | 18.0 / 23.2 / 55.6 |
| wave at rest, CFL 2 / 4 / 8 | 19.2 / fails step 22 (true-check restart) / fails step 1 | **17.4 / 18.9 / 49.2** | 14.6 / 28.9 / fails step 1 |
| spot at rest, CFL 2 / 4 | 30.9 / fails step 1 | **20.6 / 37.8** | – / fails step 1 |
| moving spot, CFL 4 | 70.6 | **43.9** | fails step 27 |

- Errors are equal across arms in each cell to 3 digits: Mach 0.3 7.5e-4 / 2.2e-2 / 0.47; rest 6.2e-4 / 1.95e-2 /
  0.43; spots 7.5e-3 / 0.12 / 0.12. CFL 8 is stable, not accurate.
- The recommended arm's heat, shifted-solve and A_lin counts per step are within about ±15 % of B9s where both
  complete. The portable solve adds 3-5 B_a matvecs + conditioner applications per shifted solve (section 4).
- Not reached by any arm: CFL 16 on the heated waves (divergence guard at step 1). The bundle completes the Mach-0.3
  wave at CFL 16 at 659 f/step with error 1.17, which is useless.

**Rerun** (from `experiments/E28_acoustic_factor_F123/code`, Git Bash):

    export E28_WEIGHTS=<repo>/experiments/E27_order4_recovery/results/O1/sets/pe_pfloor.json
    python t9_heatverify.py                      # first task (writes both weight sets)
    python t9_linscheme.py; python t9_f2a_portable.py
    python t9_march.py <state> <arm> --cfls 2,4,8   # e.g. arm TH-k3+1s+tc+s2g+chk+fft6
    python t9_inner.py <state> <arm,...> --cfls 1,2,4,8,16
    python t9_chord_dense.py <state> <cfl> ...;  python t9_reconcile_exch.py wave_rest_h30 8
    # queues used: results/T9/logs/queue_{A,B,C,E,F,G}.sh

Arm syntax (code/t9_lib.py): `<T8 arm>[+mod]...`. TH = P+TH. Modifiers:
- `1s`: one-solve μ⁻¹;
- `tc`: true check;
- `s2g`: stall2g;
- `chpred` / `ch1` / `chk`: chord refresh at the predictor / once / every pass;
- `fftN`: portable F2(a) solve at 1e-N; `fft0`: the conditioner alone;
- `ubar` / `wbar`: mean boost velocity / mean blend weight in the base;
- `reset`, `band`, `tauX`, `cgX`;
- `exch`: exact dense chord solves, a diagnostic.

T9-only base arms: `TH-k1`, `TH-k3`, `TH-F2a` (the product alone).

---

## 1. First task: complex heat factors on every heat-block path (code/t9_heatverify.py, results/T9/T9_heatverify.md)

**What was run.**
- States: 5 heated states (waves at rest and Mach 0.3, both spots, heat-1000 wave at rest) × CFL 2/4/8, pe_pfloor
  and option B side by side.
- Reference: the dense exact heat Jacobian L (3N×3N) and dense factor solves.
- Vectors: fixed-seed noise in the step's scaled variables.

| check | worst, pe_pfloor | note |
|---|---|---|
| ∏(I − g_j X) = E(X) | 3.6e-16 | |
| one factor, temperature form with exact E-row solve, vs dense (I − gL)⁻¹ | 1.9e-14 | block-triangular algebra exact in complex arithmetic |
| whole block, same, vs dense sequence | 4.6e-14 | |
| E-row COCG at tol 1e-14 vs dense solve of diag(D_cv) − gLk | 3.9e-14 | 77-194 iterations; within 5 % of option B's real factor |
| Hermitian CG on the same (invalid control) | error 1-12 | 3000 iterations |
| conjugate pair on a real vector, exact solves: ‖Im‖/‖Re‖ | 2e-16 | real |
| same with TH, CG 1e-3 | 1e-7 .. 3e-6 | dropped by np.real |
| whole block as used (CG 1e-3), TH forward error | waves 1-2.6e-7, spots 4e-6 .. 1.5e-5 | option B: 2.3e-7 .. 1.9e-5 |
| whole block as used (CG 1e-3), 6c forward error | 9e-4 .. 7e-3 | option B: 9e-3 .. 2.3e-2 (pe_pfloor is MORE accurate; cond E(X) 3.5× smaller) |

- Lk is not exactly symmetric when κ varies: ‖Lk − Lkᵀ‖/‖Lk‖ = 1e-6 .. 4e-4. COCG still reaches 1e-14 on every
  state.
- TH uses 20-35 % more E-row CG matvecs than 6c, the same in both sets.
- Counting note: factor_6c applies L to the real and imaginary parts separately, so a complex factor counts 2 Lx.
  A complex GPU kernel counts 1.
- **CONTRADICTION (reconciled).** The 5-factor product first disagreed with a dense LU solve of E(X) by up to 1.0 at
  heat 1000. The reason is cond E(X) = 5e15 .. 3e22 there, so a dense LU of E(X) is not a usable forward reference.
  Both backward errors are 5e-17. The reference is now the dense factor sequence. The first run is in
  results/T9/quarantine/.

## 2. Task 1: P+TH port to pe_pfloor (results/T9/march_pe_pfloor/)

Each cell gives f/step and the error at T.

| cell | option B P+TH (T8) | pe TH (two-solve, check off = T8 settings) | pe TH+tc | pe TH+1s |
|---|---|---|---|---|
| Mach 0.3, CFL 2 (Δt 0.0119) | 18.0, 9.86e-4 | 17.9, 7.49e-4 | 21.9, same | 17.9, same |
| Mach 0.3, CFL 4 (Δt 0.0238) | 23.2, 8.97e-3 | 22.8, 2.23e-2 | 26.8 | 22.9 |
| Mach 0.3, CFL 8 (Δt 0.0476) | 55.6, 0.219 | 57.8, 0.472 | 63.5 | 57.2 |
| rest, CFL 2 (Δt 0.0154) | 14.6, 2.69e-3 | 15.0, 6.21e-4 | 19.5 | 14.8 |
| rest, CFL 4 (Δt 0.0308) | 28.9, 3.43e-2 | 27.8, 1.95e-2 | 33.2 | 26.4 |

- Stops: all complete, as with option B.
- One-solve: half the shifted solves (e.g. 356 vs 712), errors equal to 3 digits.
- Independent check (code/t9_linscheme.py, results/T9/T9_linscheme.md): the linear scheme from dense matrices gives
  - Mach 0.3, pe / B: 6.4e-4 / 7.6e-4, 1.6e-2 / 7.6e-3, 0.47 / 0.20;
  - rest, pe / B: 4.8e-4 / 2.2e-3, 1.3e-2 / 3.3e-2;
  - without heat: identical.

  The weight sets differ on the heat-coupled mode at the wave scale (Δtλ = −1.2 .. −4.8).

## 3. Task 2: prototypes for A1

**2c. Portable F2(a) (code/t9_f2a_portable.py, results/T9/T9_f2a_portable_pe_pfloor.md).** Iterations per shifted
solve at 1e-3:

| state | CFL 1 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| waves at rest / Mach 0.3 / 0.7, heat 30 | 2 | 2 | 2 | 2-3 | 2-3 |
| spot at rest / moving spot | 2 | 2 | 3-4 | 3-5 | 3-6 |
| variable u, Mach 0.3 (heat 0 / 30) | 4 | 6-7 | 10 | 16 | 15-16 |
| variable u, Mach 0.7 | 5 | 12-13 | 24-26 | 40-51 | 43-48 |
| no conditioner (for scale) | 11-13 | 32-42 | 63-82 | 119-162 | 210-320 |

- Exactness: ≤ 1.2e-13 against dense.
- One-solve μ⁻¹ = two-solve to 7e-17, backward error on μ(B) 1e-17.

**2c inside F3 (inner solves, true check on; code/t9_inner.py; results/T9/inner_pe_pfloor.json).** GCRO iterations
to the production τ:

| state | CFL | TH+1s (LU) | +fft3 | +fft6 | +fft0 (conditioner alone) |
|---|---|---|---|---|---|
| wave Mach 0.3 | 4 / 8 / 16 | 5 / 11 / cap | 5 / 10 / cap | 5 / 11 / cap | 9 / 27 / cap |
| wave at rest | 4 / 8 / 16 | 7 / cap / cap | 7 / cap / cap | 7 / cap / cap | **2 / 10 / 30** |
| spot at rest | 8 / 16 | 14 / cap | 19 / **54** | 13 / **42** | cap / cap |
| moving spot | 8 | 43 | **29** | 34 | cap |
| variable u Mach 0.3, heat 30 | 4 / 8 / 16 | 20 / cap / cap | 24 / **74 / 78** | 31 / cap / cap | 58 / cap / cap |
| variable u Mach 0.7, heat 30 | 4 / 8 | 81 / cap | 78 / cap | 78 / cap | 71 / cap |

- The mean-state base wins at rest because of the BOOST: with the base's boost velocity replaced by its mean (ubar)
  the wave at rest takes 9 / 36 iterations at CFL 8 / 16 instead of capping. The mean blend weight (wbar) does not
  help.
- The ±0.01 velocity ripple under stiff heat is T7/T8's boost defect. ubar hurts in variable flow (velsin Mach 0.3
  CFL 4: 56 vs 20), so it is not adopted.

**2b. k / τ trade-off** (marches, B9 = TH+1s+tc; f/step, errors equal to 3 digits):

| cell | k = 1 | k = 2 | k = 3 |
|---|---|---|---|
| Mach 0.3, CFL 2 / 4 / 8, τ 3e-3 (production) | 29.4 / 42.6 / fails | 21.9 / 26.9 / 61.7 | **18.0 / 22.0 / 48.4** |
| same, τ 1e-2 | 26.0 / 41.1 / fails step 30 | 18.0 / 24.7 / 61.5 | 18.0 / 22.0 / **46.1** |
| same, τ 1e-3 | 31.5 / 47.8 / fails | 22.0 / 30.1 / non-finite | 18.0 / 25.7 / non-finite |
| rest, CFL 2 / 4, τ 3e-2 (production) | 25.4 / 38.0 | 19.2 / fails step 22 | **17.4 / 22.4** |
| rest, τ 1e-1 | 31.7 / 41.0 | 22.4 / 33.0 | 16.0 / 24.0 |

- At Mach 0.3 CFL 8, k = 3 against k = 2 per step: Lx 876 vs 867, E-row CG matvecs 12205 vs 11388, shifted solves
  and A_lin products 53.6 vs 49.3. So k = 3 saves 21 % of the f-calls at equal heat and acoustic work.
- Tighter τ (1e-3) is never cheaper and is less robust.

## 4. Tasks 3 and 4: the heated limits

**Dense linearisation diagnostic** (code/t9_chord_dense.py, results/T9/chord_dense_pe_pfloor.json; exact solves from
the predictor; G/G0 per iteration):

| cell | chord at uₙ (production) | at predictor | refreshed once | refreshed every iterate | exact Newton |
|---|---|---|---|---|---|
| wave at rest, CFL 8 | 1.4e-2, 2.4e-3, 1.4e-4, 1.5e-5 | 3.2e-3, 6.1e-4, 4.7e-5 | 1.4e-2, 2.9e-4, 6.2e-6 | 3.2e-3, 4.8e-5, 8.0e-6 | 8.2e-2, 1.8e-4, 6.9e-6 |
| spot at rest, CFL 4 | 1.7, 1.1, 0.48 … 7.9e-3 (8 its) | 0.56, 0.48, 0.29 … 1.2e-4 | 1.7, 0.88, 0.12, 6.7e-3, 2.1e-4 | **0.56, 6.2e-2, 6.2e-5, 2.6e-6** | 0.68, 0.17, 3.1e-5 |
| moving spot, CFL 4 | 0.13, 8.7e-2 … 1.9e-3 | 4.5e-2 … 3.6e-5 | … 7.0e-7 | **4.5e-2, 3.0e-3, 3.0e-6** | 6.5e-2, 9.7e-3, 1.9e-6 |

- The dense chord matches the matrix-free production chord to 3.5e-7.
- Chord at uₙ, spot at rest, 6 iterations: 4.6e-2, in line with T3's 4e-2 under option B.

**Task 3, heated wave at rest, CFL 8 (M 267, Δt 0.0617), one change each.**

| arm | old stop rule | stall2g |
|---|---|---|
| B9 / B9s | fails step 1 (pass 1 at the inner cap, G 1.7) | fails step 1 (divergence guard) |
| exact dense chord solves (diagnostic) | fails step 1: G 3.6e-2, **3.3e-2** → floor clause | **completes 30 steps**, err 0.429 |
| chord refresh every pass (chk) | fails step 1 (floor) | **completes**, 113.5 f/step, err 0.428 |
| mean-state base (fft0) / ubar / wbar | fail (floor) | fail (guard) |
| kept reset / E25 band / heat CG 1e-7 | fail (floor) | reset fails (floor) |
| k = 3 / k = 1 | fail (floor) | k3 fails (pass cap) |
| k3 + chk (LU) | – | **completes, 39.3 f/step**, err 0.429 |
| check off (B9s minus tc) | – | fails step 1 (floor) |

- **CONTRADICTION (reconciled).** The exact-solve march (3.6e-2, 3.3e-2) and the dense diagnostic (1.4e-2, 2.4e-3)
  differ although both solve the chord exactly.
  - The two dense chords agree to 3e-6, but cond = 3.7e12 in scaled variables.
  - Both iterations converge: the march's sequence continues 4.4e-4, 7.7e-5, 9.5e-6
    (code/t9_reconcile_exch.py).
  - The old rule registers the floor after ONE pass without a 10 % decrease. It failed a converging iteration.
- The linear scheme predicts err 0.42 at this cell. The march gives 0.43.

**Task 4, density spots (CFL 4, M 133), one change each from B9s.**

| arm | spot at rest, CFL 2 / 4 | moving spot, CFL 4 |
|---|---|---|
| B9s | 30.9 / fails step 1 (floor, pass 6) | 70.6, err 0.116 (option B P+TH failed at step 27) |
| chord at predictor (chpred) | 26.4 / fails (pass cap) | 62.2 |
| chord refreshed once (ch1) | 25.7 / **74.4**, err 0.121 | 55.0 |
| chord refreshed every pass (chk) | 24.2 / **93.0**, err 0.121 | **52.7** |
| k3 + chk + fft6 (recommended bundle) | 20.6 / **37.8** | **43.9** (CFL 8: 200 f/step, err 0.45, with fft3) |

- Without stall2g, chk still fails the spot at rest at step 9. Both pieces are needed there too.
- chk costs nothing extra in f: f(u_k) is reused from G(u_k). On the uniform-flow wave it is neutral (Mach 0.3
  CFL 2 / 4 / 8: 22.0 / 28.8 / 59.6 vs 21.9 / 26.9 / 61.7).

**Declared bundle ablation (heated wave at rest, CFL 8):** k3 + chk (LU) 39.3 f/step; chk + fft3 (k2) 127.1;
k3 + chk + fft3 fails step 1 (guard); k3 + chk + fft6 49.2. So with k = 3 the portable solve needs 1e-6.

## 5. Consistency checks done
- The linear scheme reproduces the march errors (sections 2 and 4).
- stall2g is bit-identical where no stall occurs (Mach 0.3 CFL 2/4/8: 21.9 / 26.9 / 61.7 with and without it).
- Arms with tau3e-3 reproduce the production-τ rows (deterministic).
- Dense chord = matrix-free chord to 3.5e-7.
- One-solve vs two-solve: identical to 7e-17 per application. Marches on the cond-1e12 heated rest chord drift apart
  after step 1 at the residual-tolerance level (end errors 1.946e-2 vs 1.951e-2). This is sensitivity of that
  chord, not a defect.
- Two defects of mine, fixed and logged:
  - 'chk' v1 refreshed only from pass 2. Its runs are in quarantine/.
  - The heat-1000 dense reference (section 1).

## 6. Open items
- Heated CFL 16: no arm passes (divergence guard at step 1, pass 1 at the inner cap).
- Variable-velocity heated states (velsin Mach 0.7, CFL ≥ 8): every F3 form caps. The portable route is not the
  limiter; the heated product under variable velocity is (T7 open item 2).
- A cheaper conditioner for variable velocity was not built. Velocity-node interpolation of several mean-state FFT
  inverses was considered; in 3D it scales with the number of velocity nodes.
- Accuracy beyond CFL 4 (err 0.12-0.47) is the case limit for every arm. pe_pfloor's heated-wave accuracy at
  CFL 4-8 goes to E27.
- Wall times are loaded and 1D-overhead-bound: k = 3 and the portable solve add A_lin and FFT work that raw f does
  not show. The 3D unit costs decide (A1's GPU COST entry).
- The true-check restart should become monitor-only or be reset-safe. That is a rule for the main thread, not tested
  beyond the control row.

## Addendum (coordinator, 2026-10-10 15:35 EDT): three weight sets, T9's recommended arm, heated Mach-0.3 wave

Arm: T9's recommended arm (k = 3, one-solve μ⁻¹, stall2g, chord refreshed every pass, portable F2(a) at 1e-6). The
true-residual check is in MONITOR mode, the E28 default since 2026-10-10: no restart. Case: wave at Mach 0.3 with heat
30, N 128; RK3 start + 30 steps; error at T against RK3 at Δt_RK3/4. Δt = 0.0119 / 0.0238 / 0.0476, i.e. M =
66.7 / 133.3 / 266.7 × Δt_RK3, at acoustic CFL 2 / 4 / 8. Raw f per step, and the error.

| CFL | option B | pe_pfloor | pe_run |
|---|---|---|---|
| 2 | 18.0, 9.86e-4 | 18.0, 7.49e-4 | 18.0, 7.42e-4 |
| 4 | 23.3, 8.99e-3 | 23.4, 2.23e-2 | 23.2, 2.23e-2 |
| 8 | 45.4, 0.219 | 45.5, 0.472 | 45.8, 0.474 |

- Cost is identical across the three sets, within 1%.
- pe_pfloor and pe_run behave the same on this state.
- Both are more accurate than option B at CFL 2 (×0.76).
- Both are less accurate at CFL 4 (×2.5) and at CFL 8 (×2.2).

This agrees with T9's linear-scheme check, so it is a property of the weights, not of the solver. Raw files:
results/T9/march_{optionB,pe_pfloor,pe_run}/wave_m03_h30__TH-k3+1s+s2g+chk+fft6.json; logs results/T9/logs/threesets_*.log.
