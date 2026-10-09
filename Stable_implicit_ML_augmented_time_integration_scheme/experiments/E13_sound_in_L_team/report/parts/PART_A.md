# PART A: the frozen-weight residual's order, and its remedies (1D prototype, laptop)

Status: in progress. Sections are filled as runs finish.

## 0. Theory: where the lag comes from, and what each remedy can fix

Notation: f = full WENO5-Z right-hand side; f_w = the same flux with the WENO5-Z nonlinear weights w held fixed;
w(u) = the weights computed from state u; ẇ = dw/dt along the solution; Δq = the candidate-polynomial differences that
the weights multiply. The step's residual (code sign) is

G(u) = F − [E u − Δt W_{n+1}(x) N(u) − Δt² W_d(x) Ṅ(u)],  N = f − L u,  Ṅ = J f − L f.

A frozen form replaces f by f_w in N, and J f by J_w f (the frozen-weight directional derivative) in Ṅ. Two defects
follow, not one:

1. **Flux lag** (only when w is not the answer's weights): f(u_{n+1}) − f_w(u_{n+1}) = (w(u_{n+1}) − w)·Δq.
   For w = w(u_n) this is a = Δt ẇ·Δq + O(Δt²).
2. **Slope lag** (every frozen form, whatever w is): J f − J_w f = (∂w/∂u · f)·Δq = b = ẇ·Δq. It is O(1) in Δt.

They enter G multiplied by Δt W_{n+1} and Δt² W_d. At x → 0, W_{n+1} → 29/48 and W_d → −1/8. The root moves by

δu ≈ −Δt² ẇ·Δq · (29/48 − 1/8) = −(23/48) Δt² ẇ·Δq   (frozen at u_n)
δu ≈ −Δt² ẇ·Δq · (− 1/8)       = +(6/48) Δt² ẇ·Δq    (frozen at u^P, re-captured at the answer, or any form whose
                                                       flux lag is of higher order but whose slope is frozen)

per step. Both are local O(Δt²), so global O(Δt): **first order**. The slope lag alone is first order. So:
- freezing at u^P (R2), re-capturing at the converged iterate (R3), and extrapolating the weights in time (RX1) remove
  the flux lag only. Prediction: they stay first order, with a lag about 6/23 = 0.26 times that of frozen-at-u_n, and of
  opposite sign;
- only a step that uses the true weight derivative in the slope can be high order: the true-residual correction (R4/R5),
  or a slope with an estimated weight rate (RX1s, RX2s: J_w f + f_w'·ẇ_est with ẇ_est from the stored weights).

**Independent check of the mechanism (no solves).** `code/A/lagcheck.py`, exact translated spot states, one step,
widths 0.05 / 0.03 / 0.02, convective CFL 1/32 to 2. Population: all 3×128 unknowns, 2-norm.

| width | conv. CFL | \|a\|/(Δt\|b\|) (theory → 1) | cos(a, b) (→ 1) | predicted \|lag R3\|/\|lag R1\| (→ 0.26) | weight-rate fix: \|b_left\|/\|b\| |
|---|---|---|---|---|---|
| 0.05 | 1/32 | 0.991 | 0.997 | 0.264 | 0.24 |
| 0.05 | 1/8 | 0.882 | 0.971 | 0.303 | 0.79 |
| 0.05 | 1 | 1.154 | 0.650 | 0.201 | 1.90 |
| 0.03 | 1/32 | 1.037 | 0.987 | 0.248 | 0.51 |
| 0.03 | 1 | 2.393 | 0.620 | 0.091 | 2.49 |
| 0.02 | 1/32 | 1.010 | 0.980 | 0.256 | 0.32 |
| 0.02 | 1/8 | 0.892 | 0.934 | 0.295 | 0.93 |
| 0.02 | 1 | 1.648 | 0.355 | 0.130 | 1.38 |

Reading: the slope lag is real and of the same order as the flux lag (ratio → 1, aligned). The first-order weight-rate
estimate ẇ ≈ (w_n − w_{n−1})/Δt removes at most 76% of the slope lag at the smallest step and makes it worse (> 1) from
convective CFL 0.25 on: the WENO5-Z weights are not smooth in time on the scale of one practical step. Full list:
`results/A/lagcheck.json`.

## 1. The remedies as coded (code/A/remedies.py, class StepA)

Common to every remedy: the sound-in-L step as digest "Solver steps", relaxed weights, L_tot = L_ac at rest (κ = 0),
floored momentum norm, FD slope c = 1e-7, predictor = FGMRES on (I − (2/3)Δt L_tot), chord = FGMRES(10)
right-preconditioned by the five elimination factor solves. Chord matrix: frozen-weight FD products at u_n with the
solve's weights (R0 alone uses the production FD through full WENO5-Z). The history always gets the full f(u_{n+1}).

| name | what changes in G or after the solve | extra cost per step vs R1 |
|---|---|---|
| R0 full residual | f and its FD slope through full WENO5-Z (production) | – (reference) |
| R1 frozen at u_n | N = f_{w(u_n)}(u) − Lu, Ṅ = (f_{w(u_n)}(u + e f_w) − f_w(u))/e − L f_w | – |
| R2 frozen at u^P | w = w(u^P), captured at the first residual evaluation | 1 capture |
| R3-1 re-capture | R1 solve; w* = w(u*); recompute G with w*; one chord pass (chord matrix kept) | 1 capture + 2 f + 1 pass |
| R3-k | repeat capture + pass until \|G_{w(u)}(u)\| ≤ 0.1 e_est2 (S2 acceptance level), at most 6 | k × (capture + 2 f + pass) |
| R4-2 / R4-3 | R1 solve; then ≤ 2 / 3 chord passes on the TRUE residual; stop when \|G_true\| ≤ 1e-6\|G0\| (tight: 1e-8); a pass that raises \|G_true\| is reverted and the correction stops | 2 f per G_true + passes |
| R5 adaptive | R1 solve; lag l = \|G_true(u*) − G_R1(u*)\| (1 extra f: f(u*) is needed anyway); if l > 0.1 e_est2 apply R4-2 | 1 f + R4 when applied |
| RX1 | w = 2w_n − w_{n−1} (captures cached from the previous steps) | 0 |
| RX1s | RX1 + weight rate in the slope: Ṅ = (f_{w+eẇ}(u + e f_w) − f_w)/e − L f_w, ẇ = (w_n − w_{n−1})/Δt | 0 |
| RX2s | w = 3w_n − 3w_{n−1} + w_{n−2}, ẇ = (5w_n − 8w_{n−1} + 3w_{n−2})/(2Δt) (first step of a march: RX1s) | 0 |

e_est2 = ‖(7/1440)Δt⁵N⁽⁴⁾‖ from `e8_formulas.eest2_vec` (stored N_{n+1}, Ṅ_{n+1}, N_n, N_{n−1}, N_{n−2}; step 1 uses
the true slope at u_n). The fraction 0.1 is the one the S2 stop arm uses to accept ‖G‖ (‖G‖ ≤ 0.1 e_est2): a defect
below it is, by the scheme's own standard, below the step's error. Chosen once, never changed.

Cost counting: every flux evaluation counts (full or frozen; residual, slope FD, chord FD products, true-residual
evaluations, the history's f(u_{n+1})); weight captures count as one f each (they cost ~0.6 f). L applications are
not counted (cheap in 1D).

Code check: R1 reproduces the base class `stepF.make_step_g('un')` to 9.6e-11 of the step change (steep spot,
convective CFL 0.125, one tight step).

**Prior art (PART_L, docs/papers/E13_shortlist.md).** Freezing WENO weights inside an implicit step is Gottlieb,
Mullen & Ruuth (2006): u_{n+1} = u_n + Δt W(u_n)F(u_{n+1}) (= our R1) and a predictor variant (= our R2). Their
schemes have no derivative (slope) term. Nonlinear coefficients at extrapolated states at high order is the
semi-implicit framework of Boscarino, Filbet & Russo (2016) and Albi & Pareschi (2021) (our RX1/RX2s are of that
type). True-residual passes after an approximate solve (R4, R5) and re-capture (R3) are defect correction (Böhmer,
Hemker & Stetter 1984; Koren 1988). What is specific here: (i) our step carries the Hermite slope term Δt²W_dṄ, and
section 0 shows that freezing the weights in that slope is itself a first-order defect, whatever state the weights
are frozen at, so the predictor argument "lag = predictor error" does not carry over; (ii) the stop rule, the
chord/FGMRES solve and sound in L. No novelty is claimed for freezing or for defect correction.

## 2. Production-setting 20-step marches (measurements 4 and 5)

1. **Task name.** Twenty-step marches of every remedy at production settings on the at-rest-blocker cells plus steep
   cells.
2. **Plain English.** Does the remedy still remove the at-rest blocker at large Δt, and what does it cost?
3. **Goal (why).** A remedy is only useful if it keeps R1's pass pattern.
4. **Scheme and solver steps.** As section 1; production cfg (τ_P 1e-3, τ_cg 1e-3, τ_in 1e-3, caps 10 passes /
   100 inner iterations), the RULED stop rule (USER RULING 2026-10-07: floor over passes only; accept on the floor
   only if floor ≤ 1e-3‖G0‖, else the step fails and the march ends), floored norm. Same settings for every arm.
5. **Cases.** Unit periodic domain, γ = 5/3, ρ0 = 1, p0 = 0.6, c0 = 1.
   - sound wave at rest, 16 cells per wavelength, amplitude 1e-4, N = 64 (Δx = 1/64), y = 0.35, 1, 2, 3.5, 7, 18;
   - the same wave against a Mach-0.3 flow, y = 1, 2, 3.5;
   - entropy spot (amplitude 0.2, width 0.05) advected at Mach 0.3, N = 128 (Δx = 1/128), convective CFL 0.5, 1, 2;
   - NEW steep spot: width 0.02 (2.6 cells per e-folding width), N = 128, convective CFL 0.5, 1;
   - NEW under-resolved wave: 6 cells per wavelength, amplitude 1e-2, at rest, N = 60 (Δx = 1/60), y = 1, 2.
   History: exact states at t = −2Δt, −Δt, 0. March t₀ = 0 → T = 20Δt, 20 steps.
6. **Δt.** 16-cell waves: acoustic CFL = 2.55 y → 0.89 / 2.55 / 5.1 / 8.9 / 17.8 / 46. 6-cell wave: acoustic CFL =
   y / 0.827 → 1.21 / 2.42. Spots: acoustic CFL = convective CFL / 0.3 → 1.67 / 3.33 / 6.67. M·h_RK3 with
   h_RK3 = 0.9 Δx / c_max (the GPU convention): waves at rest M = acoustic CFL / 0.9 (y = 2 → M = 5.7); flow and spots
   c_max = 1.3, M = 1.3 · acoustic CFL / 0.9 (spot CFL 1 → M = 4.8).
7. **Comparison methods.** R1 (the current recommendation), same Δt. Linear prediction of the same scheme
   (companion matrix on the full-WENO5-Z Fourier symbol), same Δt.
8. **Criterion.** Pass = 20 finite steps, no capped step, no step failed by the ruled rule, and (waves) mean
   amplitude ratio over steps 6–20 within 2% of the prediction. Per step: f evaluations (all kinds), passes (solve +
   post-phase). Population: the 20 steps (or the steps up to the failing one) of each cell.
9. **Results.** Entries: P f/passes per step (pass) or F(step at which the ruled rule failed it; "cap" = finished
   with a capped step). Files `results/A/prod/<arm>.json`, final states `results/A/prod/states/`.

| cell | R1 | R2 | R3-1 | R3-k | R4-2 | R4-3 | R5 | RX1 | RX1s | RX2s |
|---|---|---|---|---|---|---|---|---|---|---|
| rest y=0.35 | P 24/2.0 | P 26/2.0 | P 39/3.0 | P 56/4.0 | P 50/4.0 | P 51/4.2 | P 50/4.0 | P 26/2.0 | P 43/3.4 | F(8) |
| rest y=1 | P 37/2.0 | P 35/2.0 | P 56/3.0 | P 115/6.0 | P 73/4.0 | P 96/4.9 | P 73/4.0 | F(20) | F(10) | F(2) |
| rest y=2 | P 108/3.0 | P 89/3.0 | F(10) | F(10) | F(19) | F(15) | F(19) | F(17) | F(18) | F(2) |
| rest y=3.5 | P 357/3.0 | F(1) | P 396/4.0 | P 807/7.4 | F(7) | F(8) | F(7) | F(10) | F(2) | F(2) |
| rest y=7 | F(8) | F(1) | F(2) | F(4) | F(2) | F(2) | F(2) | F(1) | F(1) | F(1) |
| rest y=18 | F(1) | F(1) | F(1) | F(1) | F(1) | F(1) | F(1) | F(1) | F(1) | F(1) |
| flow y=1 | P 71/2.0 | P 69/2.0 | P 107/3.0 | P 110/3.0 | P 143/4.0 | P 154/4.2 | P 143/4.0 | P 78/2.0 | P 203/4.2 | F(2) |
| flow y=2 | P 448/3.0 | P 437/3.0 | P 566/4.0 | P 580/4.0 | P 692/5.0 | P 720/5.2 | P 692/5.0 | P 465/3.0 | F(2) | F(5) |
| flow y=3.5 | F(1) | F(1) | F(1) | F(1) | F(1) | F(1) | F(1) | F(1) | F(1) | F(1) |
| spot CFL 0.5 | P 99/3.0 | P 107/3.0 | P 138/4.0 | P 179/5.1 | P 174/5.0 | P 200/5.9 | P 174/5.0 | F(cap) | F(4) | F(1) |
| spot CFL 1 | P 338/4.0 | P 424/4.0 | F(cap) | F(6) | F(cap) | P 562/6.1 | F(cap) | F(3) | F(2) | F(1) |
| spot CFL 2 | F(1) | F(1) | F(1) | F(1) | F(1) | F(1) | F(1) | F(1) | F(1) | F(1) |
| steep spot CFL 0.5 | P 152/4.0 | P 160/4.0 | P 189/4.8 | P 384/9.8 | P 226/5.8 | P 252/6.5 | P 226/5.8 | F(10) | F(2) | F(2) |
| steep spot CFL 1 | P 490/5.0 | F(15) | F(11) | F(4) | P 648/6.2 | P 648/6.2 | P 648/6.2 | F(2) | F(2) | F(2) |
| 6-cell wave y=1 | P 39/3.0 | P 41/3.0 | P 54/4.0 | P 100/7.5 | P 63/5.0 | P 74/5.8 | P 63/5.0 | P 46/3.1 | P 69/4.8 | F(2) |
| 6-cell wave y=2 | P 59/4.0 | P 64/4.0 | P 76/5.0 | P 124/8.1 | P 85/5.8 | P 97/6.6 | P 85/5.8 | F(16) | F(11) | F(8) |
| **passed** | **12/16** | 10/16 | 9/16 | 9/16 | 9/16 | 10/16 | 9/16 | 4/16 | 3/16 | 0/16 |

   R1 detail (ratio measured vs prediction): rest y = 0.35 / 1 / 2 / 3.5: 0.999940 (0.999940), 0.999451 (0.999449),
   0.988885 (0.988875), 0.929646 (0.929642); flow y = 1 / 2: 0.999109 (0.998827), 0.971311 (0.960789) (the known
   1.1% gap, U5); 6-cell wave y = 1 / 2: 0.979913 (0.984648), 0.962218 (0.963587). Spot ρ error vs exact translation
   after 20 steps: 2.7e-4 (CFL 0.5), 3.3e-3 (CFL 1), 3.7e-2 / 0.141 (steep, CFL 0.5 / 1; spatial error dominated).
   R1 stop clauses: every accepted step by the 1e-6 clause, except one 10·floor acceptance at rest y = 7 before its
   failure. These R1 numbers equal the pre-ruling E9 part F numbers to all printed digits in the in-limit cells.

   Stop-rule failure counts: every F(n) entry is one ruled-rule floor failure (the march ends there); the F(cap)
   entries finished with a capped step and no failure.

   Why the remedies lose cells. Grid-scale share = energy in modes k ≥ N/4 of the final perturbation
   (population: the last accepted state of each march):

   | cell | R1 | R2 | R3-1 | R4-2 | R4-3 | RX1 |
   |---|---|---|---|---|---|---|
   | rest y=2 | 3.2e-9 | 1.6e-9 | 0.57 | 3.1e-8 | 2.3e-7 | 7.7e-8 |
   | rest y=3.5 | 9.3e-10 | (failed step 1) | 5.6e-10 | 5.6e-9 | 2.8e-6 | 3.2e-7 |
   | steep spot CFL 1 | 2.3e-5 | 0.30 | 0.20 | 2.0e-5 | 2.0e-5 | 1.1e-4 |

   Every remedy that brings the true WENO5-Z weights back (re-capture at u*, true-residual passes, weights at u^P,
   extrapolated weights) injects grid-scale content near flat characteristic fields, where the true weights are
   round-off ratios; the next frozen solves then stall. R4's safeguard reverts most true-residual passes on the steep
   spot (20 of 20 steps at CFL 1, 7 of 20 at CFL 0.5): there it costs more and changes nothing.

   R5 adaptive switch: the lag exceeds 0.1·e_est2 on 99% of steps, so R5 = R4-2 in every cell. Lag / e_est2 (median
   over the steps): rest y = 0.35 / 1 / 2 / 3.5: 20 / 44 / 131 / 481; flow y = 1 / 2: 1.7 / 0.70; spot CFL 0.5 / 1:
   2.8 / 1.5; steep spot 0.5 / 1: 12 / 15; 6-cell wave 1 / 2: 7.9 / 8.0. At rest the "lag" is dominated by the true
   residual's own FD-slope noise near the flat backward characteristic field (FD through WENO5-Z is non-additive by
   0.15 on a 1e-4 wave, digest C1), not by a physical weight change; it cannot serve as a switch there.

   Cost relative to R1 (f per step, cells where both pass): R2 0.93–1.25×; R3-1 1.26–1.63×; R3-k 1.2–3.0×; R4-2 / R5
   1.33–2.1×; R4-3 1.42–2.6×; RX1 1.04–1.18×.
10. **Verdict.** No remedy keeps R1's pass pattern. R1 passes 12/16 (all 9 in-limit cells plus the steep spot and
    the 6-cell wave at both Δt); every remedy passes a subset of R1's cells (9–10 of 16), and none passes a cell R1
    fails. Extrapolated weights are worst (0–4/16): the WENO5-Z weights are not smooth in time on the step scale
    (section 0). At production Δt the frozen-at-u_n form stays the robust choice.

## 3. Distance from the true root at large Δt (measurement 3), production operator (ε = 1e-40)

1. **Task name.** One-step answer of each residual form against the root of the full WENO5-Z residual.
2. **Plain English.** At the large steps the scheme is built for, how far is each frozen form's answer from the
   answer the true residual defines, measured in the scheme's own one-step error?
3. **Goal (why).** If the lag is a small fraction of the error at large Δt, the first-order lag only matters at small
   Δt.
4. **Scheme.** As section 1, tight solves (τ_in 1e-7 declared, ‖G‖ ≤ 1e-8‖G0‖ or stall, 15 passes), floored norm.
   The true root is searched by R4N-15: R1 solve, then up to 15 true-residual passes with the chord matrix
   re-linearised at the iterate (frozen weights of the iterate) and a backtracking line search on ‖G_true‖.
   Accepted as "true root" only if ‖G_true‖/‖G0‖ ≤ 1e-3 (the full residual's FD-slope noise floor is ~1e-4 G0).
5. **Cases.** One step t₀ = 0 → Δt from exact history: sound wave at rest and in Mach-0.3 counter-flow, 16 cells
   per wavelength, amp 1e-4, N = 64, y = 2; entropy spot (width 0.05) and steep spot (width 0.02), N = 128,
   convective CFL 0.5 and 1; 6-cell wave at rest, amp 1e-2, N = 60, y = 1, 2.
6. **Δt.** 16-cell waves y = 2: acoustic CFL 5.1 (M·h_RK3: M = 5.7 at rest, 7.4 in flow). Spots CFL 0.5 / 1:
   acoustic CFL 1.67 / 3.33, M = 2.4 / 4.8. 6-cell wave y = 1 / 2: acoustic CFL 1.21 / 2.42, M = 1.3 / 2.7.
7. **Comparison.** The true root (when found); fine Richardson RK3 from u_n for e1 (self-error ≤ 6e-8 of the step).
8. **Measurement.** d_true/e1 = ‖u_arm − u_true‖ / (e1‖u_ref − u_n‖), population all 3N unknowns; tau_P 1e-3 answer.
9. **Results.** `results/A/pred/<cell>.json` (code `pred.py`, `dbest.py`).

   | cell | true root found? (‖G_true‖/‖G0‖) | e1 (R1) | d_true/e1: R1 | R3-1 | R2 | R4-2 | RX1s | RX2s |
   |---|---|---|---|---|---|---|---|---|
   | rest y = 2 | yes (1.5e-5) | 1.09e-2 | 5.3e-3 | 2.5e-3 | 4.8e-3 | 1.3e-5 | 9.7e-3 | 1.4e-2 |
   | flow y = 2 | yes (3.7e-8) | 3.31e-2 | 2.3e-3 | 8.3e-4 | 1.9e-3 | 3.7e-5 | 3.9e-3 | 6.0e-3 |
   | spot CFL 1 | yes (1.1e-6) | 6.25e-3 | 5.9e-3 | (pending) | (pending) | 4.4e-4 | (pending) | (pending) |
   | steep spot CFL 0.5 | no (best 1.1e-3) | 1.30e-2 | [0.20] | [0.06] | [0.09] | [0.03] | [0.29] | [0.33] |
   | steep spot CFL 1 | no (best 2.7e-3) | 1.13e-1 | [0.05] | [0.03] | [0.08] | [0.05] | [0.11] | [0.62] |
   | 6-cell wave y = 1 | no (best 1.6e-2) | 5.2e-3 | – | – | – | – | – | – |
   | 6-cell wave y = 2 | no (best 8.4e-3) | 7.0e-3 | [0.44] | – | – | [0.44] | – | – |

   Bracketed values: distance to the answer with the smallest ‖G_true‖ (not a root), in units of R1's one-step
   error (`dbest.py`). On the 6-cell wave at y = 1 the forms disagree by O(e1) (e1 ranges 2.9e-3 to 5.5e-3 across
   forms): the production full residual does not define an answer there to better than the scheme's error.
10. **Verdict.** Where the true root exists at large Δt (16-cell waves, wide spot), the frozen-at-u_n answer is
    2e-3 to 6e-3 one-step errors from it: the lag is irrelevant at production Δt there. On the steep spot and the
    6-cell wave the production full residual has no root reachable to 1e-3 G0 (its non-smoothness, section 7), so
    "distance from the true answer" is not defined at the 1e-2 level; section 7 redoes this on the floored operator.

## 4. Predictor dependence (measurement 2), production operator

Same runs as section 3. Three predictors: τ_P 1e-3, τ_P 1e-6, u^P = u_n. spread/e1 = largest pairwise answer
difference over the predictors / one-step error.

| cell | R1 | R2 (weights at u^P) | R3-1 | R4-2 | R4N-15 | RX1s | RX2s |
|---|---|---|---|---|---|---|---|
| rest y = 2 | 9.0e-8 | **6.4e-3** | 9.3e-8 | 1.1e-7 | 6.8e-8 | 8.9e-8 | 8.0e-8 |
| flow y = 2 | 2.0e-8 | **3.2e-3** | 2.1e-8 | 1.9e-8 | 1.8e-8 | 2.6e-8 | 1.7e-8 |
| spot CFL 1 | 7.8e-8 | (pending) | (pending) | 2.4e-7 | 9.6e-7 | (pending) | (pending) |
| steep spot CFL 0.5 | 3.0e-8 | **0.26** | 3.2e-8 | 3.8e-8 | 3.9e-8 | 5.1e-8 | 1.5e-7 |
| steep spot CFL 1 | 5.0e-9 | **0.094** | 6.3e-9 | 5.0e-9 | 1.1e-6 | 3.4e-7 | **0.050** |
| 6-cell wave y = 1 | 1.9e-7 | **1.9** | 1.7e-7 | 8.9e-8 | 1.0e-7 | 1.9e-7 | 1.5e-6 |
| 6-cell wave y = 2 | 3.9e-7 | **0.36** | 1.5e-7 | 3.9e-7 | 1.5e-7 | 6.2e-7 | 6.2e-8 |

Verdict: every form whose residual does not depend on the predictor is predictor-free (≤ 1e-6 of e1). Weights at
u^P (R2) leak 0.3% to 190% of the one-step error: its answer depends on the predictor because its residual does.
RX2s leaks 5% on the steep spot at CFL 1 (its solve stalls from one predictor). R2 is therefore excluded on this
criterion alone.

(Section 5, order on the production operator: the queued order runs for R4-2, R3-1, R2, RX2s and the wide spot
are still pending; the done run: frozen at u_n on the steep spot, see section 8.)

## 6. Direct test of the lag theory with solves (resume #2)

1. **Task name.** One-step lag of each residual form against the full residual's root, small Δt.
2. **Plain English.** Section 0 predicts, with numbers, how far each frozen form's answer sits from the true answer.
   Here we solve and measure it. To have a true answer to measure against, the WENO5-Z smoothness parameter is
   floored (section 7): then the full residual converges tightly, which it never does with ε = 1e-40 on these cells.
3. **Goal (why).** Confirm or refute the mechanism (flux lag + slope lag) and the per-pass gain of true-residual passes.
4. **Scheme.** As section 1, tight solves (τ_in 1e-7, ‖G‖ ≤ 1e-8‖G0‖ or stall, 15 passes; same for every arm),
   floored norm, predictor τ_P 1e-3, spatial operator f_ε (ε = 1e-6·mean(v²) + 1e-40, section 7) everywhere.
   Arms: full residual (R0, the reference root u0), frozen at u_n (R1), frozen flux with a TRUE-weight slope (R1t,
   candidate (c): Ṅ = (J f_w by FD through the full f) − L f_w), re-capture + 1 pass (R3-1), weights at u^P (R2),
   frozen solve + k true-residual chord passes (R4-k, k = 1, 2, 3; chord matrix frozen at u_n).
5. **Test problem.** Entropy spot, amplitude 0.2, Mach 0.3, N = 128 (Δx = 1/128): width 0.02 (steep) and 0.05.
   One step t₀ = 0 → Δt from the exact (translated) history at −2Δt, −Δt, 0.
6. **Δt.** Steep spot convective CFL 1/32, 1/16, 1/8, 1/4 (acoustic CFL 0.10, 0.21, 0.42, 0.83; M·h_RK3 with
   h_RK3 = 0.9Δx/1.3: M = 0.15, 0.30, 0.60, 1.20); wide spot CFL 1/8, 1/4 (M = 0.60, 1.20).
7. **Comparison.** The full residual's tight root u0, same Δt. Fine RK3 (Richardson, same floored operator) for e1.
8. **Measurement (criterion).** ratio = ‖u_arm − u0‖/‖u_R1 − u0‖; cos = cosine between (u_arm − u0) and
   (u_R1 − u0); population: all 3×128 unknowns, 2-norm; theory values below. e1 = one-step error of u0 relative to
   the step change. Note: the history is the exact translation, not the semi-discrete solution, so e1 contains a
   history-inconsistency part (the same for every arm; it cancels in the ratios but inflates e1 at the smallest Δt).
9. **Results.** `results/A/lagsolve_fl6.json`, code `code/A/lagsolve.py`.

   | spot, conv. CFL | R1 lag / e1 | R1t ratio (cos) | R3-1 ratio (cos) | R2 ratio (cos) | R4-1 ratio | R4-2 ratio | R4-3 ratio |
   |---|---|---|---|---|---|---|---|
   | steep 1/32 | 6.65 | 1.254 (+0.999) | 0.258 (−0.992) | 0.258 (−0.954) | 5.4e-3 | 1.4e-4 | <1e-4 |
   | steep 1/16 | 6.93 | 1.256 (+0.997) | 0.263 (−0.969) | 0.262 (−0.937) | 1.03e-2 | 5e-4 | <1e-4 |
   | steep 1/8 | 7.05 | 1.290 (+0.989) | 0.296 (−0.898) | 0.292 (−0.869) | 1.81e-2 | 1.9e-3 | 2e-4 |
   | steep 1/4 | 1.16 | 1.400 (+0.979) | 0.388 (−0.831) | 0.435 (−0.769) | 2.85e-2 | 5.3e-3 | 1.0e-3 |
   | wide 1/8 | 2.63 | 1.283 (+0.996) | 0.296 (−0.944) | 0.299 (−0.943) | 1.0e-3 | <1e-4 | <1e-4 |
   | wide 1/4 | 0.32 | 1.296 (+0.993) | 0.323 (−0.916) | 0.330 (−0.917) | 1.9e-3 | <1e-4 | <1e-4 |
   | **theory (Δt → 0)** | – | **29/23 = 1.261 (+1)** | **6/23 = 0.261 (−1)** | **0.261 (−1)** | ∝ Δt | ∝ Δt² | ∝ Δt³ |

   Cost per step (f-calls, all kinds | wall s, laptop): steep CFL 1/8: R0 142 | 1.5; R1 114 | 1.0; R1t 120 | 0.7;
   R3-1 139 | 1.0; R2 116 | 0.7; R4-1 137 | 1.0; R4-2 159 | 1.1; R4-3 181 | 0.7. Over all six cells the floored
   full residual costs 1.0–1.75× R1's f-calls (largest ratio at the smallest Δt, where both are cheap).
10. **Verdict.** The mechanism is confirmed to 0.5% at the smallest Δt: the slope lag alone (R1t) leaves 29/23 of
    R1's lag; removing only the flux lag (R3-1, R2) leaves 6/23 with the opposite sign. Neither can be high order.
    Each true-residual pass with the frozen chord matrix gains one power of Δt (the chord matrix misses only the
    weight-derivative terms, which enter G multiplied by Δt), so k passes give a local lag O(Δt^{2+k}): global order
    min(4, 1 + k). Two passes give third order, three give fourth. Candidate (c) (true-weight slope only) is rejected
    on theory and measurement: first order with a 26% larger constant. No production run was spent on it.

## 7. New remedy (a'): floor the WENO5-Z smoothness parameter (resume #2)

**Idea.** The at-rest blocker is not "true weights" as such. It is that, with ε = 1e-40, the WENO5-Z weights near a
flat characteristic field are ratios of round-off squares (β ~ 1e-32|v|²). They are not a function of u in any
smooth sense: a relative state perturbation of 1e-7 moves them by up to 0.996 (measured below). Any residual that
evaluates true weights there (full residual, re-capture, true-residual passes, weights at u^P, extrapolated
weights) injects that noise. Floor ε relative to the field: ε = ε_rel·mean(v₀²..v₄²) + 1e-40 (v = the five
characteristic-primitive stencil values, O(1) here), ε_rel = 1e-6. Below β ~ ε the weights go smoothly to the
linear weights (5th-order upwind); above it they are WENO5-Z's. The value is chosen once: FD-product and iterate
perturbations (relative 1e-7, β ~ 1e-14|v|²) stay far below ε; resolved steep features keep nonlinear weights
(steep spot β ~ 1e-3 to 1e-2). It is the magnitude of Jiang & Shu's ε = 1e-6 for O(1) fields.

**This changes the spatial operator (declared).** It is one change: f → f_ε, applied everywhere (residual, slope,
chord products, captured weights, history f, RK3 references, and the companion prediction's Fourier symbol).
Code: `code/A/flswitch.py` (in-memory switch like the weight sets; self-test: ε_rel = 0 reproduces f and the
weights bitwise, and frozen-weight flux with floored weights equals f_ε to 1e-11). Arms carry the suffix `_fl6`
(ε_rel = 1e-6; `_flk` = 10^-k).

**Prior art.** The size of ε is a classical WENO design choice: Jiang & Shu (1996) ε = 1e-6; Borges et al. (2008)
WENO-Z with ε = 1e-40; ε as a power of Δx for accuracy at critical points (Yamaleev & Carpenter 2009; Aràndiga,
Baeza, Belda & Mulet 2011; Don & Borges 2013, WENO-Z needs ε = Ω(Δx^m)); scale-invariant weights (Don, Li, Wang &
Wang 2022, JCP 448). In this project, U1 (experiments/U1_weno_stable_tangent_upstream) documented the same
flat-stencil defect for the JAX-Fluids WENO5-Z tangent (ε = 1e-30; additivity errors 0.2–26% at flat faces) and
the |β₀ − β₂| kink. How ours differs: those works choose ε for spatial accuracy or scale invariance of the primal
scheme; we choose it so that the implicit step's residual is a smooth function of u (Newton/chord-differentiable
and FD-additive), and we test what that buys an implicit Hermite-slope step: whether the full residual then
converges at large Δt, and whether the scheme recovers its design order. No novelty is claimed for the floor
itself.

**What the floor changes, no solves** (`code/A/diagfl.py`, `results/A/diagfl_eps1e-06.json`; population: all
3×N faces/unknowns of the cell state at t = 0):

| state | ‖f_ε − f‖/‖f‖ | FD non-additivity, ε=1e-40 → floored | max weight change under 1e-7 perturbation, ε=1e-40 → floored | faces at linear weights, ε=1e-40 → floored |
|---|---|---|---|---|
| 16-cell wave at rest, amp 1e-4 | 9.1e-5 | 0.19 → 2.6e-7 | 0.996 → 1.3e-7 | 0% → 100% |
| same wave in Mach-0.3 flow | 9.1e-5 | 0.16 → 8.2e-7 | 0.995 → 2.3e-6 | 4% → 100% |
| entropy spot, width 0.05 | 3.6e-6 | 0.30 → 3.4e-6 | 0.999 → 1.1e-4 | 32% → 94% |
| steep spot, width 0.02 | 3.6e-4 | 0.26 → 8.6e-6 | 0.992 → 2.2e-4 | 31% → 95% |
| 6-cell wave at rest, amp 1e-2 | 1.7e-5 | 0.18 → **0.15** | 0.023 → 1.9e-5 | 33% → 78% |

Reading: the floor removes the round-off weights everywhere. The 6-cell wave keeps a non-additive FD product
(0.15): its forward field has β ≫ ε, and WENO-Z's τ₅ = |β₀ − β₂| has a kink where β₀ = β₂ (seen also by U1). The
floor does not touch that kink (a second, separate change would be a smoothed |·|; not made).

### 7.1 Production-setting 20-step marches on the floored operator

1. **Task name.** Twenty-step marches, floored WENO5-Z operator, the same 16 cells as section 2.
2. **Plain English.** With smooth weights, does (i) the full residual now survive large Δt, and (ii) does "frozen solve,
   then true-residual passes" stop losing cells?
3. **Goal (why).** A remedy is useful only if it keeps frozen-at-u_n's 12/16 pass pattern.
4. **Scheme and solver steps.** As section 2 (production cfg τ_P/τ_in/τ_cg 1e-3, caps 10 passes / 100 inner, RULED
   stop rule, floored norm, relaxed weights), with f → f_ε (ε_rel = 1e-6) everywhere. Arms: R0_fl6 = full
   residual (chord = FD through f_ε at u_n); R1_fl6 = frozen at u_n; R4-2_fl6 / R4-3_fl6 = R1_fl6 solve, then ≤ 2 / 3
   chord passes (chord matrix frozen at u_n) on the TRUE f_ε residual, stopping at ‖G_true‖ ≤ 1e-6‖G0‖, a pass that
   raises ‖G_true‖ reverted and the correction stopped; R0_fs6 = full residual with the floor AND a smoothed τ₅ =
   √((β₀−β₂)² + ε²) − ε (a second operator change; run only on the 4 cells R0_fl6 lost).
5. **Cases, Δt, t₀ → T.** As section 2 items 5–6 (20 steps from exact history, t₀ = 0 → 20Δt).
6. **Comparison.** R1 on the production operator (section 2); the companion prediction computed on the f_ε symbol.
7. **Criterion.** As section 2 (20 finite steps, no capped step, no ruled-rule failure, wave ratio within 2%).
8. **Results.** Files `results/A/prod/<arm>.json`; table `code/A/passmat.py`.

| cell | R1 (ε=1e-40) | R0_fl6 | R1_fl6 | R4-2_fl6 | R0_fs6 |
|---|---|---|---|---|---|
| rest y=0.35 | P 24/2.0 | P 16/2.0 | P 18/2.0 | P 19/2.0 | – |
| rest y=1 | P 37/2.0 | P 23/2.0 | P 24/2.0 | P 26/2.0 | – |
| rest y=2 | P 108/3.0 | P 77/3.0 | P 78/3.0 | P 79/3.0 | – |
| rest y=3.5 | P 357/3.0 | P 233/3.0 | P 237/3.0 | P 238/3.0 | – |
| rest y=7 | F(8) | F(wall, 17 capped) | (queued) | F(wall, 7 capped) | – |
| rest y=18 | F(1) | F(1) | (queued) | F(1) | – |
| flow y=1 | P 71/2.0 | P 52/2.0 | (queued) | P 92/3.0 | – |
| flow y=2 | P 448/3.0 | P 408/3.0 | (queued) | P 419/3.0 | – |
| flow y=3.5 | F(1) | F(wall, 9 capped) | (queued) | F(wall, 8 capped) | – |
| spot CFL 0.5 | P 99/3.0 | P 77/3.0 | (queued) | P 141/5.0 | – |
| spot CFL 1 | P 338/4.0 | P 388/5.7 | (queued) | P 437/6.0 | – |
| spot CFL 2 | F(1) | F(1) | (queued) | F(wall, 7 capped) | – |
| steep spot CFL 0.5 | P 152/4.0 | F(1 capped) | (queued) | P 172/5.9 | P 208/6.9 |
| steep spot CFL 1 | P 490/5.0 | F(1) | (queued) | P 490/6.7 | F(1) |
| 6-cell wave y=1 | P 39/3.0 | F(1) | (queued) | P 61/5.0 | F(1) |
| 6-cell wave y=2 | P 59/4.0 | F(1) | (queued) | P 77/5.8 | F(1) |
| **passed** | **12/16** | **8/16** | 4/4 so far | **12/16** | 1/4 |

   Entries: P f-calls/passes per step; F(n) = failed by the ruled rule at step n; F(wall, k capped) = per-cell wall
   limit (300 s) reached with k capped steps. Wall seconds per 20-step march, R4-2_fl6: 3 / 6 / 29 / 167 (rest
   y = 0.35–3.5), 26 / 164 (flow), 38 / 123 (spot), 49 / 193 (steep spot), 13 / 22 (6-cell wave); R1: see
   `results/A/prod/R1.json` (`wall_s`).

   R4-2_fl6 post-phase (population: the 20 steps of each passing cell): 16-cell waves and wide spot: ‖G_true‖ ≤
   1e-6‖G0‖ already at the frozen root on every step (the floored weights are exactly linear there, so frozen = true);
   steep spot CFL 0.5: both true passes accepted on 20/20 steps (final ‖G_true‖/‖G0‖ ≤ 6e-3); steep spot CFL 1:
   reverted on 19/20 (the answer is R1's); 6-cell wave y = 1 / 2: accepted on 19/20 and 17/20.
   Accuracy: wave ratios equal the prediction to ≤ 3e-8 at rest; 6-cell wave y = 2: 0.95558 vs 0.96357 (−0.83%;
   R1: 0.96222); flow y = 2: 0.97133 vs 0.96082 (the known 1.1% gap, same as R1). Spot ρ error after 20 steps:
   2.7e-4, 3.3e-3 (wide, CFL 0.5 / 1), 3.7e-2, 0.135 (steep; R1 0.141) — R1's to two digits.

   Why the full residual still loses the steep and 6-cell cells (R0_fl6, R0_fs6): the chord stalls at 1.5–5% of
   G0 after 2–5 passes at step 1, as the production full residual did at rest. The residual is now smooth, but at
   these Δt the frozen chord matrix does not contract on it: the weight-derivative terms it lacks enter G times Δt and
   are O(1) where the weights are genuinely nonlinear (section 6: the per-pass contraction factor is ≈ 0.03 at steep
   CFL 1/4 and grows with Δt). Smoothing τ₅ rescues only the steep spot at CFL 0.5.
9. **Verdict.** The floor removes the at-rest blocker for every form that evaluates true weights: the full
   residual passes all 8 in-limit wave/spot cells at 0.62–1.15× R1's f-calls, and frozen-then-true-passes stops
   injecting grid-scale content at rest. R4-2_fl6 keeps R1's pass pattern exactly (12/16, same failures) at 0.67–1.56×
   R1's f-calls. On cells where the weights are genuinely nonlinear and Δt is large, its true passes are reverted
   and it returns R1's answer (lag 0.2–0.6% of the one-step error where the true root is reachable, section 3;
   on the steep spot at CFL 1 the frozen answer is within 5% of e1 of the best true-residual answer found).
