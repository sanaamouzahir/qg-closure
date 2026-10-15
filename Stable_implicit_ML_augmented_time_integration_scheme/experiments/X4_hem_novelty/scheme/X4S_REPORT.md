# X4 scheme lane report (2026-10-15)

Lead: Opus. Helpers: two Sonnet agents (A: queue files and GPU-h; B: running the checks). Inputs: plan v2 with Parts
II and III, Sanaa's 15:30 response, bundle_v4 §10, and the numerics lane's files and X4N_REPORT. Nothing has been
launched. No ORCD calls were made. Every switch is OFF by default.

## 1. What was built (six runner switches)

| token | what it does (one change) | plan item |
|---|---|---|
| `+hems` | HEM-S start: one implicit step from u0 at the full Δt, then the two-step march with no ramp and no fallback | Prop 6; renamed from HEM₁ |
| `+embnd` | Embedded estimator, free bound form: e = W_b h‖α‖ | Prop 5, Part II F5 (bound form first) |
| `+embest` | Embedded estimator, rational form: e = h‖E(X)⁻¹EW_ω(X)α‖ | Prop 5, F5 |
| `+hpred` | Explicit Hermite predictor (replaces SBDF2; on the hot bump it replaces "start from u_n") | P10 |
| `+psbdf2` | Hot bump only: the SBDF2 predictor (the existing E16 arm i), as the A/B control for `+hpred` | P10 control |
| `+edeg3` | Degree-3 denominator: weight set pe_deg3 (1 real pole and 1 complex pair, 3 factor solves instead of 5) | response item 2 |
| `+p9pc` / `+p9pc20` | Factored chord preconditioner, with 10 or 20 inner GMRES iterations | P9 |

**Formulas.** Here x = ΔtL, z = Δt(J − L), and all polynomials are in ascending powers.

- **HEM-S:** E u₁ − h EW₁ N(u₁) − h² EW_d1 Ṅ(u₁) = P u₀ + h EW₀ N₀ + h² EW_d0 Ṅ₀.
  - It uses the production chord operator, with EW₁ and EW_d1 in place of EW_{n+1} and EW_d.
  - The Ṅ₀ term enters through the history slot (h f₀, h Jf₀). StepR then forms N_{n−1} = hṄ₀ exactly.
  - Ṅ₀ costs one exact tangent.
  - At x = 0 the step is u₁ = u₀ + h/2 (N₀+N₁) + h²/12 (Ṅ₀−Ṅ₁).
- **Estimator:** α = hṄ_n − p₃′(0) = hṄ_n + ¼N_{n−1} + N_n − (5/4)N_{n+1} + ½hṄ_{n+1}.
  - EW_ω = 0.115855 − 0.0155229x + 0.00193190x² (numerics file, full-precision E).
  - W_b = sup_{x≤0} EW_ω/E = EW_ω(0) = 0.1158548. The code asserts that the maximum is at x = 0.
- **P10:** N^P = N_{n−1} + 2hṄ_n and hṄ^P = 2N_{n−1} − 2N_n + 3hṄ_n.
  - u^P = E⁻¹[F + h EW_{n+1}N^P + h EW_d (hṄ^P)].
  - E⁻¹ is one application of a heat-block instance. There is no FGMRES.
- **P9:** at x = 0 the chord operator is 1 − (29/48)z + (1/8)z² = (1−az)(1−āz).
  - a = 29/96 + i√(1/8 − (29/96)²) = 0.302083 + 0.183700i.
  - The claimed value is 0.3021 ± 0.1836i. The deviation is 1.7e-5 and 1.0e-4: rounding only (check P9 roots, L003).
  - Applied to a real r: Q r = Im(a c)/Im a, with c = (I − az)⁻¹ r. That is one complex solve.
  - The preconditioner is M = Q ∘ M_heat. GCRO is flexible (it stores Z = Mv), so a variable inner solve is allowed.

**Ṅ_n is free: verified in the code.** StepR returns q = Jf(u_{n+1}) from the last counted true residual, at the returned u.
- The code is `E10/code/e10_reuse.py:531-537,574`.
- Under `+e36`, q is the exact tangent (`e31_run.py` E36Step.Geval).
- The march used to drop q. With `+embest`, `+embnd` or `+hpred` it now carries q as `hist["Jfn_emb"]`, a key that no other code reads.
- Re-forming Ṅ_n costs one application of L_n. This is the same L count as the 7/1440 form's extra L(u_{n−2}), which the new forms no longer compute. Sanaa's restatement of item 12 says the same.
- "Step acceptance" in this runner is the E1 clause. E1Rule reads `st.s2_eest()`, and no other clause reads an estimate. So the estimator swap covers both the stop rule and acceptance.
- The 7/1440 value is still logged on every pass as a diagnostic. It uses the diagnostic L, its time is subtracted from the wall, and no clause reads it.

## 2. Code changes (file:line, working copy)

`experiments/E31_lock_scheme/code/e31_run.py`. All changes are additive and gated:
- :632 `+psbdf2` sends the hot bump to E16 arm i.
- :666-672 step_setup wraps the step class: P9 class, then the estimator class.
- :826-829 post_step adds the records `rec["embest"]` and `rec["p9"]`.
- :987-992 the state dicts HEMS, EMB, HPRED, X4X.
- :1063, 1082 `hermite_step(..., wctx=None)`. The default path is unchanged.
- :1202-1227 `hems_start`.
- :2276 the ramp record gets the embest key.
- :2372-2374 the march dispatches the hems starter.
- :2437-2438 the march carries `Jfn_emb`.
- :2707 tokens; :2736 starter list; :2745-2769 parse, refusals, module import, edeg3 set selection, P9.
- :2842-2843 install_hpred, placed after the ramp predictor.
- :2900 stage tuple; :2929-2932 `row["x4s"]` provenance.

`experiments/X4_hem_novelty/scheme/code/`:
- `x4s_switch.py`
  - refuse :92; `hems_conditions` :112; `load_hems` :167; `hems_weights_cls` :193 (also swaps P).
  - `w_bound` :215; `load_ewom` :226; `alpha_vec` :243.
  - `emb_cls` :267: s2_hist :279, s2_eest :305, and the heat-block counters are snapshotted and restored around the estimator's own apply.
  - P10: `hpred_vectors` :359, `install_hpred` :365.
- `x4s_deg3.py` (`select`); `x4s_build_deg3.py` (builds pe_deg3 and hems_pe_deg3 from the numerics file and cross-checks them against hem_coefficients v3).
- `x4s_p9.py`: `roots_check`, `p9_cls`, and the laptop prototype.

Data:
- `scheme/sets/pe_deg3.json`, deployed byte-identical to `E27/results/O1/sets/pe_deg3.json`. `select()` checks this.
- `scheme/sets/hems_pe_deg3.json`.
- `scheme/sets/numerics_lf/*`: LF copies of the numerics lane's CRLF files, because the deploy script refuses CR bytes. The loader asserts that each copy holds the same JSON as the original.

**Coefficient sources** (each entry records the file and its sha256):
- HEM-S for pe_pfloor: the numerics file `rHEM1_locked_E_numerators_v1.json`.
  - It equals lane P's `hermite_pe_pfloor.json` to ≤ 3.3e-16.
  - So the existing `+hermite` starter already runs the HEM-S step. `+hems` differs in two ways: it has no ramp fallback, and it reads the numerics file.
- HEM-S for pe_run: `scheme/sets/hems_pe_run_v1.json` = one_step(E_full).
  - Built by `code/x4s_build_hems_perun.py` with Sanaa's exact_hem.strict_numerators (bundle_v4), on Fractions of the exact float64 pe_run E. The result is unique: full rank, consistent system.
  - Rounded once to float64.
  - Strict accuracy 2.3e-16; order 4 at x = 0, 5.6e-17; Padé(2,2) at x = 0 exactly.
  - Differs from lane P's file by 2.2e-16. Not provisional (Sanaa's condition 2, 17:10).
- HEM-S and the two-step set for E_deg3: numerics `rHEM2_Edeg3_numerators_v2.json`.
  - E is Sanaa's exact E_DEG3_RATIONAL = [1, −11/16, 5/24, −1/32] (τ = 1/32).
  - It agrees with hem_coefficients v3 on the same E to 9.3e-16.
  - Poles: 2.8857 and 1.8905 ± 2.7414i.
  - Not provisional. The v1 set (τ = 0.032761) was used only in the toy runs before 16:20.
  - `x4s_build_deg3.py` picks v2 automatically and asserts the rational E.

## 3. Checks (logs in `scheme/checks/`)

**Off-switch identity.**
- (i) Static check, `x4s_check_off.py`: **31/31 PASS**.
  - Ids without an X4 token import none of the X4 modules and reach setup_process before jax.
  - In those ids, EMB, HPRED, HEMS and X4X are off and no function object is replaced.
  - The ON ids load and check their coefficients.
  - 9 refusals behave as intended.
- (ii) Toy check on the full E31 stack, `x4s_toy.py` (CPU, 8³ E8b context, exact products), on both cases (TGVm_64 S-family, Q1a_128 H-family):
  - base equals base2 bitwise, and base equals off_mod bitwise. off_mod has x4s_switch imported and every flag off.
  - Every arm passes: status ok and the f-law held on every step. The arms are embnd, embest, hems, hems+embest, hpred, hpred+embnd, edeg3, edeg3+hems, p9pc, p9pc20.
- (iii) Runner CPU identity (e36_lap idS: TGVm_64 10×, compared bitwise with the previous runner's fingerprints): see §3a.

**HEM-S at x = 0 is Obreshkov/Padé(2,2)** (K1, through the production F8/Lhs8):
- Maximum relative difference: 4.4e-16 for pe_pfloor and 1.3e-15 for pe_run.
- Defining conditions:
  - pe_pfloor: cubic exactness for x ∈ {0 … −1e4} to 2.4e-16; t⁴ at x = 0 to 5.6e-17.
  - pe_run: 2.3e-16 and 0.
  - E_deg3: 3.6e-15 and 0.

**Order 4 of the start** (K2, numerators from the numerics file, march with pe_pfloor):
- Scalar problem u′ = −u − u³ + 1 + 0.5 sin 1.3t, started on the slow manifold:
  - local order of the start step 5.03, 5.04, 5.03, 5.02;
  - global order with the HEM-S start 3.96, 3.99, 4.00, 4.00;
  - global error equal to the oracle-start error (ratio 1.00).
- 1-D problem u_t = 2u_xx − u³ + s(x,t), h|λ|max = 21 → 3:
  - local order 4.83 to 4.96, global order 3.94 to 3.99;
  - HEM-S over oracle: 1.004, 1.002, 1.001, 1.000.
- Stiff scalar (λ = −100, −1e4): the HEM-S and oracle starts give the same global errors at every h. The reduced order there (2.3 → 3.7 at λ = −100; a 1e-15 round-off floor at −1e4) comes from the march, not the start.

**Estimator at x = 0** (K3):
- With W = 7/60, h W α equals the current step-1 form (7/1440)h D₄ identically, to 5.5e-14 on random data.
- It equals the steps≥2 form (the one that uses N_{n−2}) on quartic data to 1.2e-11.
- With the numerics EW_ω the x = 0 factor is 0.993041. This is the exact offset 24c₅ (numerics item 3): EW_ω includes the P/E defect on slow-manifold data.

**Estimator tracks the true local error on a stiff linear test** (K4, rational scheme pe_pfloor, exact history):
- Scalar test, fixed x, h halving. Embedded estimate over true error at the finest h:

  | x | 0 | −1 | −10 | −100 | −1000 | −2000 |
  |---|---|---|---|---|---|---|
  | embedded / true | 0.995 | 0.995 | 0.992 | 0.990 | 0.987 | 0.996 |
  | bound / true | — | 1.72 | 47 | 2.99e4 | 2.85e7 | 2.29e8 |
  | 7/1440 / true | — | 1.70 | 46 | 2.95e4 | 2.80e7 | 2.26e8 |

  - Every embedded ratio converges to 1.
  - F5's mechanism is confirmed: the old estimate is too large by |x|³/35 (2.86e7 predicted at x = −1000). The bound form overestimates by the same factor.
- 1-D forced heat equation (all modes at once): embedded/true = 0.978 → 0.998, with cos(angle) = −1.000000. The vectors are parallel; the sign is the error convention.

**P10** (K5):
- Exact on quadratics to 1.8e-15. u^P = u(t_{n+1}) for u = t^k, k ≤ 2, every x, to 2.2e-16.
- On the nonlinear mirror, first-pass ‖G(u^P)‖/‖G(u_n)‖ for hpred vs SBDF2:
  - 2.2e-4 vs 3.2e-3 at h|λ| = 36;
  - 6.5e-6 vs 1.7e-4 at h|λ| = 9;
  - 1.2e-5 vs 5.5e-4 at h|λ| = 5.
- On the toy full stack, G0 is 100 to 300 times lower than SBDF2.

**E_deg3** (`x4s_deg3_checks.py`, PASS):
- strict accuracy on cubics, all x: 2.4e-16; order 4 at x = 0: 1.1e-16 (through production F8/Lhs8);
- the runner's own taylor_checks pass; 1 real pole and 1 exact conjugate pair;
- |P/E| ≤ 1 on the negative axis (max 1.0) and the imaginary axis (1 + 2e-16); minimum pole real part 1.85;
- partial-fraction reconstruction with MHeatR2's algebra: 3.0e-13 on the negative axis, 3.3e-13 for the pair identity on the imaginary axis;
- sup|P/E − eˣ| = 9.87e-3 with v2 (it was 1.19e-2 with v1), against 1.47e-4 for the locked E.
- From the numerics lane: r₄ is within 13% only for x ≤ −1.1 (27.6% at 0). The minimax τ = 0.03126 gives 9.85e-3; τ = 1/32 is essentially that.
- On the toy, the heat-block CG per M⁻¹ drops from 12 to 8.

**P9 prototype** (`x4s_p9.py`, dense linear 1-D acoustics + heat, pe_pfloor chord, FGMRES τ 3e-3, cap 100):
- With no heat (x = 0) the factorisation is exact: P9 with an exact inner solve takes 1 outer vector at every CFL from 10 to 200. Heat-only preconditioning does not converge within the 100 cap (residual 0.6 to 0.7).
- The inner shifted solve (I − az) is itself acoustic-stiff: cond 20 to 230. With 10 unpreconditioned inner iterations, P9 converges only at CFL 10. With 20 it converges at CFL 50 to 200 (25 to 62 outer vectors), but costs 1,100 to 2,600 tangents.
- With heat, the x = 0 factorisation loses accuracy: at x_max ≈ 5 to 9, P9-exact needs 12 to 19 vectors; at x ≥ 20 it fails like heat-only.
- **Reading:** P9 removes the quadratic conditioning, but its benefit on GPU depends on a cheap inner solve and on |x| being small on Taylor–Green. The queue tests exactly this with m = 10 and m = 20.
- On the toy, P9 is bitwise identical to base. This is consistent: the inner GMRES converged in 1 iteration, so Q acts as a scalar multiple of r, and the GCRO solution is invariant to that scaling. The GPU cells are the real test.

## 3a. Runner CPU identity (helper B, B6)
`e36_lap.py idS` (CPU, u1venv; 546 s; peak 1.55 GB):
- 3 steps, f-laws all true.
- Fingerprints bitwise equal to E35 `TGVm_64_x10_a.json` and to E36 `idS_TGVm_64_x10.json`. No key differs.
- So the off path of the edited runner is bitwise the previous runner.
- The GPU identity cells (n36, n37, n38: 5.2186e-9 / 5.3447e-9 / 5.4845e-9) head each queue.
- Full outputs: `tasks/TASK_B_RESULT.md`.

## 4. Queues (prepared, NOT launched; launch copies in `E31/code/`)

| queue | ids | GPU-h (L40S) | content |
|---|---|---|---|
| `queue_R_x4_hot.txt` (FIRST) | 44 | 0.81 | identity n36; 3 self-checks; **A:** M = 1000/750/500/300/200 × {edeg3+hems (target), edeg3, hems, base, perun+hems}; **B:** perun; **C:** hpred, psbdf2 |
| `queue_R_x4_embest.txt` | 53 | 9.94 | identity n37; 2 self-checks; the X3 E1-factor sweep ids (32, merged, no duplicates, supersedes queue_R_x3_e1sweep for launch); H1_128 ladder with embnd (first), then embest |
| `queue_R_x4_tgv.txt` | 19 | 3.50 | identity n38; 2 self-checks; TGVL_64 extended window at 100/120/150/200: control, p9pc, p9pc20, hpred |

- Total: about 14.2 GPU-h. The basis is in each header and in `tasks/TASK_A2_RESULT.md`.
- One change per arm. The declared combinations are edeg3+hems and perun+hems.
- pe_run + ramp is NOT a known failure: pe_run completed on the hot bump (SMOKE x200 n3; the E27 failures were non-ramp gate cells). The pe_run + HEM-S arm tests whether HEM-S changes anything for pe_run, and pe_run + ramp is its control.
- The TGVL_64 x120 control is recorded as failed_step (the explosion).
- At M = 300 and 750 the reference covers only some units.

## 5. Gaps vs bundle_v4 §10 and open items

- §10 (a), (b) and (c) are covered by the three queues.
- §10 (d) multigrid/Chebyshev factor solves and (e′) the |x| ~ 1e3 iteration counts belong to the X3 item-1 tokens (`+mgpc`, `+chebpc`, `queue_R_x3_heatpc.txt`). They are not in these queues. They could be combined with `+edeg3` later, as one change at a time.
- (e) and (f) are analysis work.
- P7′ (variable step) is a later item, as instructed.
- Nothing is provisional for the hot-bump queue. E_deg3 uses numerics v2 (e = −1/32 exact; x4s_deg3.select() refuses any other set). HEM-S for pe_run is the exact one_step(E_full). The requests are in `NEEDS_FROM_NUMERICS.md`.
- `+embest` and `+embnd` are refused with `+edeg3`. The numerics lane gives EW_ω = 0.14886 (a constant) for E_deg3. It can be wired in if wanted.
- L016: reductions in the new scripts go over finite values (`finite_max`; the order helper skips non-positive values). `tools/lesson_rules/check_lessons.py` is not on this branch, so the rule was not run mechanically.

## 6. Before deploy (Sanaa's conditions, 17:10)

1. Every E_deg3 arm loads the exact e = −1/32 numerators from numerics v2.
   - Source `rHEM2_Edeg3_numerators_v2.json`, sha256 77f28d94…
   - Set `pe_deg3.json` 203ddffe…; HEM-S `hems_pe_deg3.json` fbf7857d…
   - `x4s_deg3.select()` asserts the v2 source and the rational E.
   - Each cell records the set sha, the source and the source sha in `row["x4s"]["edeg3"]`, and the HEM-S file sha in `row["x4s"]["hems"]`. The shas are also in the queue header.
2. The pe_run + HEM-S numerators are the exact one_step(E_full): `hems_pe_run_v1.json` a7de3ab3…
3. Re-run after these changes:
   - unit checks K1 (pe_run: Obreshkov 4.3e-16, conditions 2.3e-16), K3, K5;
   - deg3 checks PASS;
   - static off identity 31/31 PASS.
   - e31_run.py is unchanged since the bitwise CPU identity run (sha 035637f7), so that run still stands.
