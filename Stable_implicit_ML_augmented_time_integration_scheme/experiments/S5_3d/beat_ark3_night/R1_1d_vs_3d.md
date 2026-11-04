# R1 (lever 6): why NN2 / HERMES won in 1-D and loses in 3-D

Read-only research for the night campaign, 4 Nov 2026 (spec `spec/BEAT_ARK3_NIGHT_20261104_spec.md` v1, lever 6). Nothing was run.

## Sources

- **1-D.**
  - `HighOrderIntegration_18oct_v2/HighOrderIntegration/results/`:
    - `rows/T0campaign/*` (legacy rules and old prices, but the raw counts are exact);
    - `legacy_18oct/CHEAPER_AND_NOVELTY.md` and `SUMMARY.md`;
    - the price tables in `mseas_fetch_20261029/cost_breakeven/.../price_tables_copy/csv/`.
  - The 1-D high-q equal-error tables, `%TEMP%/highq_thr_results/*` (job 1904083, g6).
  - `ml/nn2_1d_cost_breakeven/LOG.md`.
  - `experiments/PLAIN_PICARD_INVENTORY_20261103.md` §4.3–4.7 and §5.
  - Memory notes hoi-v3-cost-lane, hoi-adopted-conventions, hoi-high-q-throughout, handoff-20261026, nn2-policy-halving.
- **3-D.**
  - The reference costing in `halves_fullT_vs_ark3/run_hfa/`:
    - `csv/hfa_runs.csv` (my per-action and per-step figures come from this file);
    - `md/EINV_BREAKDOWN_20261103.md`;
    - `RESULTS_NOTE_hfa_20261103.md`.
  - `halves_fd_relstop/RESULTS_hfr_20261103.md`.
  - `halves_fd_relstop/floor_checks/05_orders.md` and `07_budget.md`.
  - The prices in `conduction_sweep/run_20261101/prices/.../prices3d_cond_KH_F1_N64_gpu_NVIDIA_L40S.csv`.
  - `COMPARE_3d_vs_1d_g6g7.md` and `DIAGNOSIS_NN2_3d.md`.

## 0. A caveat on what "won in 1-D" means (read first)

There are two separate 1-D wins. They were never measured on the same cells.

1. **NN2 beat plain Picard.** On Buckley–Leverett, two-front bistable, steep Burgers and F3/F4, the cost at equal error was 0.20–0.40× plain at q 0.75–0.95.
   - These cells have **no ARK3 or RK3 comparator rows** (inventory §5).
2. **Plain Picard beat ARK3.** The stored median ratios are 0.21–0.30 on the F1 heater, F6 and F5, at M 512–2048 (inventory §4.3).
   - No net was involved.
   - The same table's wall ratios are 0.44–2.0, which leaves the cost-versus-wall question unreconciled (inventory §6.2).

"NN2 + HERMES cheaper than ARK3" was therefore never shown in 1-D. In 3-D the target is the product of the two wins: plain Picard must first be in an ARK3-beating regime, and NN2 must then cut its passes. Both factors are missing in 3-D, for different reasons (sections 2–4).

## 1. Side-by-side numbers

| quantity | 1-D (where it won) | 3-D KH / TGV 64³ (reference costing) |
|---|---|---|
| what is implicit in L | the stiff part, nonlinear diffusion, re-formed at the iterate | the conduction Jacobian only. Acoustics and advection are in the explicit remainder |
| what limits ARK3 | its stability: the F1 heater breaks at dt ≥ 2.34e-3 and is stable at 1.17e-3; F3 steep breaks at Nt ≤ 16. Cost doubles per grid refinement once stability-limited (CHEAPER_AND_NOVELTY, R_refinement) | stability at 30.3·h_RK3 (KH, N ≤ 66) and 40·h_RK3 (TGV, N ≤ 50). At the equal-error point (≈1e-7) ARK3 is **accuracy**-limited and runs at 8–13·h_RK3 (N* 150–260) |
| our step against ARK3's step at equal error | heater: our Nt 32 (dt 9.4e-3, err 7.1e-8) against ARK3 Nt 256 (dt 1.17e-3, err 6.0e-8), so **8× larger** | macro step 20–100·h_RK3, but 100 % fallback. The step that integrates is a piece of 10–20·h_RK3 (KH 0.0038–0.0077, TGV 0.0051–0.0102), so **1.0–1.9×** ARK3's 8–13·h_RK3 |
| contraction q at the full step | 1-D heater: 2–3.5 Picard passes per step at dt = 4–16× ARK3's limit, so q is small. High-q NN2 cells: q_map 0.6–0.97, but always < 1 | median q at the rejecting pass 1.04–1.4 at 20–25·h_RK3, 1.9–2.5 at 40–100·h_RK3 (KH); TGV plain 4.6 at 100·h. Pieces 0.40–0.65 (median) |
| fallback rate | 0 on every high-q 1-D rung (fallback_steps = 0 for base and arm) | 100 % at every N ≤ 65. 84–100 % at N 80–100 (KH NN2 85 %, TGV NN2 38 % at 25·h) |
| observed order | about 5 (heater Nt 16→32→64: errors fall 22×, then 28× per halving) | none on the ladder (least-squares slope −0.7 to +0.4). Error flat at 2e-8–8e-7 = tolerance floor (floor_checks 05, 07). About 2 at small Δt with tight stops (spec) |
| error level of the equal-error point | 1e-8–1e-6 (heater, F3); ours is cheapest below ≈5e-7 and ARK3 is 1.5–3× cheaper above 1e-5 when it is not stability-limited | 2e-8–3e-7, set by the 1e-7 piece tolerance, not by truncation |
| passes (E⁻¹ actions) per step | heater 2.0–3.5 passes. High-q arm 4–11 passes against base 5–60 | plain at 20·h: 11.4 actions per step, of which 6.6 are useful piece passes. The other 4.8 are the predictor (1), the rejected attempt (2.8) and est_first (1). At 100·h: 77 per step |
| one E⁻¹ action, in f | banded gbtrs real + complex: 55 µs against f 55 µs (F7, M 1024), so **≈1 f**. Memory note (F1/F2): 0.1–0.7 f. The per-pass cost is dominated by forming L (2–9 f, up to 14 f for F7) | 1 real + 1 complex MG-GMRES solve, 16.3–18.0 iterations at 0.60–0.64 f each, so **≈10.3 f-eq**. E⁻¹ is 66–71 % of all f-eq |
| one full pass (action), in f-eq | ≈4.8 (base) and ≈7.5 (net arm), Buckley–Leverett M 256 (Cmeas ÷ passes) | 15.1–16.2. Split: E⁻¹ 10.3, J·f 2.3–2.7, f 1.2, other 1.2 |
| ARK3 step, in f-eq | 4 f + 8 L + 3 solves (legacy counts). 1.0 ARK3 step ≈ 0.85 of our passes, including overhead (heater, legacy currency) | 4 f + 3 real shifted solves × 8–9 iterations = **19.4–21.0 f-eq** |
| one E⁻¹ action ÷ one ARK3 stage solve | about 2: real + complex banded solve against one real | about 2: 17 iterations against 8.5 |
| net gain per pass (NN2 ÷ plain passes) | q 0.85: 47.6 → 9.6 passes (5.0×). q 0.77: 27 → 8.7 (3.1×). q 0.5: 8.9 → 6.0 (1.5×). Scaling (1−q)^−1.06 base against (1−q)^−0.33 arm | same-Δt NN2 ÷ plain f-eq, KH: 0.55–1.69 (median ≈1.0). TGV error 2–9× larger with NN2. Retrained net against current net: 0.86–0.995 |
| net price | 72 MAC per cell, ≈2.7 f-eq per pass (36 % of a pass) | 0.3–0.4 % of the f-eq. Not a cost issue |
| comparator | plain Picard (NN2 cells). ARK3, SSPRK3 and others (plain cells) | ARK3 at exact equal error (integer N*), start ramp excluded |

## 2. One identity explains the ratio

At equal error:

  R = (cost of our macro step ÷ cost of an ARK3 step) ÷ (dt_ours ÷ dt_ARK3*)

Check in 3-D, KH plain at 20·h_RK3 (N 100):
- our step: 11.4 actions × 15.06 f-eq = 172 f-eq (17049 ÷ 97 = 176 measured, including the ramp);
- ARK3 step: 19.36 f-eq at N* 195, i.e. 10.26·h_RK3;
- R = (176 ÷ 19.36) ÷ (20 ÷ 10.26) = 9.1 ÷ 1.95 = **4.66**. The reported value is 4.52, so the identity holds.

Check in 1-D, heater (legacy currency):
- R = 3.4 ÷ 8 = **0.42** (the stored median under the new ledger is 0.21–0.30).

The 1-D → 3-D gap is a factor of about 11 (0.42 → 4.6). It splits into two parts:
- **step advantage** 8 → 1.95: a factor of **4.1**;
- **macro-step price in ARK3 steps** 3.4 → 9.1: a factor of **2.7**.

Inside the price factor, the price per action relative to an ARK3 step is about the same in the two settings: 1-D ≈1.2 ARK3 steps per pass including overhead, 3-D 0.78 per action. So the price factor comes from the **number** of actions per step (heater about 2.8 + 2 against 11.4 at 20·h and 77 at 100·h), not from what each action costs.

## 3. The three differences, quantified

### D1. The step-size advantage over ARK3 vanished: factor ≈4 (the largest)

The cause is structural. In 1-D the stiffness that limits ARK3 sits inside our L. Picard then contracts at dt 8–64× ARK3's stable step, with q small and 2–3 passes, and order 5 is realised.

In 3-D the stiffness that limits both methods is acoustic. It sits in the explicit remainder of both ARK3 and our scheme. Our Picard wall comes first:
- q passes 1 at acoustic CFL ≈ 0.7–1.0 (≈20·h_RK3);
- ARK3's stability wall is at 30–40·h_RK3 (CFL ≈ 1.6–1.8).

The halves therefore settle at 10–20·h_RK3, which is **no larger than** ARK3's equal-error step of 8–13·h_RK3. The tolerance floor (≈1e-7) then puts the equal-error point exactly where ARK3 is cheap, so order 5 earns nothing.

Quantified break-even, using the fitted ARK3 error constant (e_rel ≈ C·Δt³ with C = 2.6 for KH and 1.15 for TGV, floor_checks 05) and 15.5 f-eq per action. The table gives the largest number of E⁻¹ actions per macro step that still ties ARK3, if our step were the accepted order-5 step at that dt:

| target error | KH dt 20·h | KH dt 40·h | TGV dt 25·h | TGV dt 50·h |
|---|---|---|---|---|
| 1e-7 (today's floor) | 2.8 | 5.6 | 2.9 | 5.8 |
| 1e-8 | 6.0 | 12 | 6.2 | 12 |
| 1e-9 | 13 | 26 | 13 | 27 |

The predictor plus the estimate already cost 2 actions. At 1e-7 the scheme cannot win at any pass count, which matches the 4.3–11.6× measured.

At 1e-9 a full order-5 step at 20–25·h needs ≤ 11 passes, and at 40–50·h ≤ 24. That is the 1-D mechanism (lever 1), and it needs two things:
- a real truncation-limited error at 1e-9 (the order-2 part, lever 5);
- steps that are kept, not fallbacks (lever 2).

### D2. Fallback turns every macro step into overhead plus pieces: factor ≈1.7 at 20·h, ≈5 at 100·h

The 1-D high-q rungs had 0 fallbacks: q < 1 everywhere, and the threshold of 0.98 allowed slow passes. In 3-D, at q > 1, the rate test rejects at pass 1–6, and the step then pays four things it does not keep:
- the predictor (1 action);
- the rejected passes (2.0–2.8, up to 6–11 with NN2 at N 65–100);
- est_first (1 action);
- the pieces, which also fall back at large Δt: dt/4 and dt/8 pieces at ≥ 40·h.

At 20·h: 11.4 actions per step, of which 6.6 are piece passes, so the overhead factor is 1.7. At 100·h: 77 per step, against ≈ 2 × 3.3 piece passes per 20·h of time if run directly at 20·h, a factor of about 5 per unit time. That is why the cost is flat or rises with Δt instead of falling.

The skip-attempt rule (arms 3 and 4) recovers about 0.55–0.7× of this (arm 3 ÷ arm 1 = 0.54–0.68). That matches the predicted share of the rejected attempt plus est_first.

### D3. NN2 has no slow-contraction regime to accelerate: factor ≈1 instead of 0.2–0.4

The 1-D net's gain comes from 0.6 < q < 0.97, where plain Picard needs (1−q)^−1.06 passes, i.e. 10–60. In 3-D the region where the passes are spent has two parts:
- the full attempt, at q > 1 (median 1.04–4.6). It is rejected at once by rule 6, and the net was trained on q < 0.9 in 1-D.
- the pieces, at q ≈ 0.4–0.65. There plain Picard already needs only 3–8 passes. The 1-D scaling predicts at most (1−q)^−0.73 ≈ 1.4–2.1× there.

The measured 3-D NN2 ÷ plain is 0.55–1.69 (KH), with a median of about 1.0. The ceiling is set by q, not by the net's quality or price. The net's price is only 0.3–0.4 %. The net's quality is a second-order issue: the training failure in DIAGNOSIS_NN2_3d and the retrained net only 0.86–0.995× the current one.

### Not a main difference: E⁻¹ price (the hypothesis in the brief)

- In f units, E⁻¹ is about 10–100× dearer in 3-D: ≈10.3 f-eq against 0.1–1 f.
- The comparator pays the same solver, though. One E⁻¹ action is 2 ARK3 stage solves in both 1-D (2 banded solves against 1) and 3-D (17 GMRES iterations against 8.5).
- One full pass costs 0.78 of an ARK3 step in 3-D and about 1.2 (legacy currency) in 1-D. So "the same pass count costs N× more relative to ARK3" is **false**: relative to ARK3 a 3-D pass is if anything cheaper.

E⁻¹ still matters as a lever, because cheaper solves on our side only (warm and complex-shift recycling, fewer iterations) cut our 67 % share. The bound is 1 ÷ (1 − 0.67·s) for a fraction s saved: s = 0.5 gives 1.5×, and free E⁻¹ gives ≤ 3×. That alone cannot close a gap of 4.3–11.6×. A spectral exact solve is fine only if ARK3 is given the same solver (fair-comparator rule), in which case the ratio barely moves.

J·f (17 % of f-eq, ≈2.3–2.7 f-eq per pass) is a cost that ARK3 does not have. The finite-difference J·f in arm 3 already halves it.

## 4. Verdict and what it implies for the plan

- **Main cause (≈4× of ≈11×), D1.** 3-D has no step advantage over ARK3. Its stiffness is acoustic and lies outside L for both methods, so Picard hits q = 1 before ARK3 hits its stability wall. The tolerance floor then fixes the comparison at 1e-7, where ARK3 is cheapest.
- **Second (×1.7 at 20·h, up to ×5 at 100·h), D2.** 100 % fallback: the predictor, the rejected attempt and est_first are paid on every step. The pieces settle at the contraction size regardless of Δt.
- **Third (NN2 ≈1× instead of 0.2–0.4×), D3.** No slow-but-contracting band (0.6 < q < 1) exists where the passes are spent.
- **The E⁻¹ price is not a differentiator** relative to ARK3 (2 stage-solve equivalents per action in both settings). It is at most a ≤ 1.5–3× lever on our side.
- **For PLAN.md.** The only route that reproduces the 1-D mechanism is low error with kept steps: a target of 1e-8 to 1e-9 with ≤ 6–13 actions per step at 20–25·h (table in D1). Its prerequisites are:
  - the order-2 cause (lever 5), so that the error is truncation-limited and falls with Δt;
  - full order-5 steps kept near 20·h_RK3 (lever 2, i.e. q < 1 at CFL ≈ 1 through a predictor or Anderson acceleration);
  - the skip-attempt and cheap-piece levers, to remove the D2 overhead in any remaining fallbacks.

  Larger Δt cannot help unless the full-step contraction is fixed: past 25·h every action buys only piece-sized progress.

## 5. Not recorded / open

- No 1-D ARK3 cost per step under the new ledger exists on the laptop: the 1-D price ratios quoted above are legacy counts. The 1904010 comparator csvs are on mseas only.
- 1-D NN2 was never compared with ARK3 on the same cells.
- 3-D cost at small Δt with tight stops (the 1e-9–1e-10 runs) is not yet fetched: job 27843588, arm D. Those runs decide whether the D1 budget table is reachable.
