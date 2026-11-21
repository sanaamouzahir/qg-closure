# HERMES 3-D training, rulings v2 and job instructions (20 Nov 2026)

These rulings and instructions are for the 3-D lane. They sit on top of `experiments/spec/HERMES_benign_training_spec_v1_20261118.md` and its rulings of 18 Nov. Config changes are in `bn_config_v2_patch.json`, in this folder.

Goal: HERMES cheaper than locked HERM at equal final-time error on the 3-D TEST cases. The reasoning is in `HERMES_training_equal_error_spec_20261120/TRAINING_SPEC_equal_error.md`.

## 1. Rulings (closes census open items and spec §16 items 2–8)

| # | Item | Ruling | Reason |
|---|---|---|---|
| R1 | class definition | alt17 reading (`reject_pass_is` = count, `wild_includes_reject_pass` = false) | It reproduces §17, the table the quotas were set from. It also keeps more slow late rejects (rate 0.96–0.99) in the trainable classes instead of wild. Example: TGV κ₀ 0.2, N 130 gives 119 late rejects, not 105. |
| R2 | gate lower limit G3 | 0.4 (Sanaa) | — |
| R2a | consequence of R2 | fast steps at the fine rungs (late rate 0.49–0.62) pass the gate. Two guards: the no-harm loss is trained on them (§3), and a saving head fires the net only when the predicted passes saved ≥ c_net / c_pass | census: 2–4 gate-open passes per step at TGV N 220; last round's failure #7 |
| R3 | G4 upper cap | 2.5 | spec proposal |
| R4 | G5 level | full steps only | spec proposal; channels 24, 25 are zero on full steps |
| R5 | split | v1 split kept. FIT: TGV κ₀ 0.05, 0.1, 0.252, 0.8; KH κ₀ 0.003, 0.0336. SELECT: TGV κ₀ 0.2. TEST: TGV κ₀ 0.317, 0.4; KH κ₀ 0.0101 (now built) | Sanaa: the sweep is being rerun; FIT data come from the sweep cases |
| R6 | ladders | census ladders, plus eval rungs TGV 260 and 520, KH 320 and 640 | the equal-error envelope of HERM sits at N ≥ 260 (KH ≥ 320) |
| R7 | quotas | v1: M 150, S 200, L 150 per FIT case per round | census: every cell has ≥ 177 usable steps |
| R8 | tight tolerance | 1.0e-12 | spec proposal |
| R9 | exit rule during generation | ON: the twin is the locked HERM of the current sweep rerun | the deployed solver is the lock; a twin without the lock puts late rejects in the training set that the deployed solver ends by the budget exit |

## 2. The twin
- The twin uses the same rules and the same predictor as the current sweep rerun.
- Write both into `provenance.json`.
- STOP if the predictor differs between FIT, SELECT and TEST cases.
- STOP if it differs from the predictor of the HERM runs used as the equal-error reference.

## 3. Losses added to v1 (on the unrolled locked loop, K = 8, stop norm S)

| Term | Formula | Data |
|---|---|---|
| L_pass | Σ_k softplus(log(‖D_k‖_S / τ)), τ = θ e_ref + ε_abs | M, S, L steps |
| L_noharm | Σ_k relu(‖D_k‖_S − ‖d_k‖_S) | every gated pass, including F and M steps of TGV N 200, 220, 260 and KH N 246, 271, 320 |
| L_reject | relu(ρ̂ − 1) | L steps |

- Why L_noharm: on the 18 Nov sweep, net passes at q_Φ 0.2–0.6 contracted 1.01–1.41 times slower than plain Picard. That is the main reason HERMES used more passes per step than HERM at N 260 (`HERMES_envelope_passes_20261118/FINDINGS.md`, item 3).
- Why L_pass: equal-error cost is passes × price. The net's own price is 0.5–1.3 % of the cost (same file, item 2).
- Weights: set on SELECT so that each term is about 1 at initialization. Report the values.

## 4. Checkpoint selection: equal-error cost
- SELECT case: TGV κ₀ 0.2, ladder N 123–220, plus 260 and 520.
- For each checkpoint, run HERMES on the ladder under the twin's rules.
- HERM reference: the locked HERM runs of the same sweep rerun (same predictor, same pricer).
- Score: geometric mean over ε ∈ {1e-9, 3e-9, 1e-8, 3e-8, 1e-7} of C_HERMES(ε)/C_HERM(ε).
  - Lower envelope of each method, with log-log interpolation.
  - Above the largest envelope error, take the cheapest run; below the smallest, leave the target empty.
- Constraint: HERMES passes per step ≤ 1.02 × HERM on every rung ≥ 260.
- Pricer: V2, with the per-case price table and the net at its per-case measured price, as in the HERM lock runs.

## 5. Targets the selected net must reach

| Where | Target | Source |
|---|---|---|
| TGV N 184 | passes per step ≤ 6.1–7.2 (break-even); HERM needs 8.7–9.7 | `FINDINGS.md` table B |
| KH N 160 | ≤ 10.3; HERM 21.9 | same |
| rungs ≥ 260 | ≤ 1.02 × HERM | no-harm |
| TEST (TGV κ₀ 0.317, 0.4, KH κ₀ 0.0101) | geometric mean ratio ≤ 0.90, worst ≤ 1.02, no step rejected that HERM accepts | `bn_config_v2_patch.json` |

## 6. Job (ORCD)

| Stage | Content | Stop and report before the next stage |
|---|---|---|
| A′ | census rerun on the locked twin, 10 cases | class table per case and rung under alt17; gate-open passes per step at the fine rungs |
| B | data generation (v1 stage B/C/D with the twin of §2) | quotas per case and class; C1–C14 checks |
| C | training, 3 rounds from scratch (v1 `rounds`) | losses per term; no-harm violations per class and rung |
| D | selection (§4) | score table per checkpoint; the chosen one |
| E | TEST | the §5 criteria; equal-error table and passes per step per rung |

- Packing: at most 9 processes per L40S (KH κ₀ 0.0101 peaked at 42.1 GB with 4.3 GB per process). Training processes: measure the peak in the smoke test and set the count from it.
- Each stage starts with a 1-rung smoke test that aborts the job if it fails.
- A NaN guard keeps the last clean state.
- Before submitting, report the code commit, the config sha and the GPU memory plan. Sanaa deploys, then the lane submits.

## 7. Outputs (to Downloads, new folder per stage)
- Census and data tables in the v1 formats, with the scalars joined.
- `selection_scores.csv`: checkpoint, target, C_HERMES, C_HERM, ratio, passes per step per rung.
- `test_equal_error.csv`: case, target, C_HERMES, C_HERM, ratio.
- `passes_per_rung.csv`: case, N, HERM passes per step, HERMES passes per step, net calls per step, rejects for each arm.
- Every number in a report comes from one of these files.
