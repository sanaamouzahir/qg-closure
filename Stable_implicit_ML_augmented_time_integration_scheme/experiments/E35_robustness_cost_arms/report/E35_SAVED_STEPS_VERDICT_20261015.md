# Saved failing steps on the laptop: what they show (15 Oct 2026, ~18:00)

Order (Sanaa, ~18:00): cancel the large laptop saves, check what is saved, judge whether conclusions can be drawn, delete what supports none.

## 1. What was cancelled

- All remaining laptop saves of 64^3 or larger grids: the three 64^3 Kelvin-Helmholtz saves (random and mixed initial data, 100x, 200x and the 10x WENO step), the two 64^3 Taylor-Green saves (low and mid Mach, 120x and 150x), the 64^3 blob, slab and hot-bump saves, the 64^3 B2 WENO save, and the two 128^3 heater saves. Reason: the saves that were measured needed far more memory than declared. The low-Mach Taylor-Green save peaked at 8.49 GB against 5.5 GB declared. The mixed Kelvin-Helmholtz save drew about 4.4 GB and was still growing. The random Kelvin-Helmholtz save went past 5.3 GB.
- The running save (mixed Kelvin-Helmholtz, 200x) was ended at 17:45 with `kill 11097`: its exact python PID, confirmed with ps first. The runner logged `rc=143` and went straight on to the next small item.
- The parked ORCD job for the random Kelvin-Helmholtz save was cancelled too. It had never been submitted.
- 199 replay and reference-substep items, plus 93 held (commented) lines, depended only on those saves. All of them were moved out of the queue. With the 11 saves and the parked ORCD entry, that is 304 lines in `code/queue_E35.cancelled`, one reason per line. Backups: `code/queue_E35.txt.bak_20261015_174503` and `code/queue_E35.moved.bak_20261015_174503`.
- Kept in the queue: the 15 remaining robustness replays of the saved B2 step (1.45 GB each, measured), the 12 weak-heater history replays, 144 marches, the checks and the tables. A dry run after the change picked a small item, and the runner started it at 17:46:16.
- Interpretation flag: the four 64^3 saves declared at 2 GB (blob, slab, hot bump, B2 WENO) were cancelled because the order said "any other 64^3-or-larger save". The one 64^3 save that finished (B2, same solver family as the blob and the B2 WENO) peaked at only 1.49 GB. Restoring those two would take one line each in `queue_E35.txt`.

## 2. Inventory: what is saved

| case | saved step folders | step data | save record | replays with results |
|---|---|---|---|---|
| B2, 64^3, 1x, linear reconstruction | fail (step 12), early control (step 2), late control (step 11), ramp step 0 | 272.7 MB | yes (results/save/B264_x1.json, peak 1.49 GB, 550 s) | fail: base, all-switches-off, damped Newton, small-delta continuous limiter with exact tangent. Controls: base only. Reference substep solutions: base and small-delta limiter (data/rk3, 41.9 MB) |
| Kelvin-Helmholtz mixed, 200x | ramp step 0 only (no out.json or rec.json: incomplete) | 62.9 MB | no | none |
| Kelvin-Helmholtz random, 100x | ramp step 0 only (incomplete) | 62.9 MB | no | none |
| Taylor-Green low Mach, 120x | ramp step 0 only (incomplete) | 62.9 MB | no | none |
| every other case | nothing | - | no | none |

Outside this inventory, and left untouched: data/e31 (118.8 MB, identity-check and march states), data/exp (272.8 MB) and data/ref (125.8 MB).

## 3. Verdict: the one case with a saved failing step (B2, 64^3, 1x)

Notation: G_k is the nonlinear residual after pass k, and d_k is the correction at pass k. The stop rule takes the floor as min |G_k| at the first stall, where a stall means |G_k| >= 0.9 |G_{k-1}|. A step is accepted when |G| <= 1e-6 |G0|, or when |G| <= 10 x floor with floor <= 1e-3 |G0|. If the floor is above 1e-3 |G0|, the step fails.

| run | slot | clause | accepted | passes | \|G_k\|/\|G0\| by pass | contraction \|d_k\|/\|d_{k-1}\| | f evaluations |
|---|---|---|---|---|---|---|---|
| base | fail (step 12) | floor > 1e-3 | no | 3 | 1, 0.302, 0.304, 0.302 | 1.00004 | 20 |
| base | early control (step 2) | update-norm stop | yes | 2 | 1, 6.5e-4, 1.5e-6 | 6.5e-4 | 18 |
| base | late control (step 11) | update-norm stop | yes | 2 | 1, 2.2e-3, 2.4e-5 | 2.2e-3 | 16 |
| all switches off | fail | floor > 1e-3 | no | 3 | identical to base, bit for bit | 1.00004 | 20 |
| damped Newton (step lengths 1, 1/2, 1/4) | fail | floor > 1e-3 | no | 6 | 1, 0.302, 0.152, 0.076, 0.057, 0.260, 0.288 | 0.30, 0.50, 0.50, 0.75, 2.01 | 56 |
| continuous limiter, delta 0.01, exact-tangent products (changes f) | fail | floor > 1e-3 | no | 9 | 1, 0.326, 0.023, 0.021, 0.013, 0.011, 0.0075, 0.0063, 0.0057, 0.0061 | 0.34, 0.09, then 0.62 to 0.89 | 20 (+36 tangents, each about 6.3 f in wall time) |

**Does the base replay reproduce the GPU record? Yes.**
- The failing step matches the GPU record: 3 passes, the floor clause, 2 inner iterations per pass. The largest relative difference in |G_k| is 8.1e-12.
- The laptop rerun of the cell matches the GPU at all 13 steps (two ramp steps, then steps 2 to 12) in passes, clause and inner iterations. Before the failure the |G_k| differ by at most 1.0e-5 relative.
- The base replays of the failing step and of both controls are bitwise equal to the saved rerun.

**Did any robustness arm rescue the failing step? No.**
- Damped Newton lowered the smallest residual from 0.30 |G0| to 0.057 |G0|, a factor 5.3. It then rose again, and the step still fails, at 2.8x the f cost (56 against 20).
- The continuous limiter at delta 0.01 with exact-tangent products lowered the floor from 0.30 |G0| to 0.0057 |G0|, a factor 53. That is still 5.7x above the 1e-3 |G0| acceptance limit, so the step still fails. This arm changes the scheme (G0 differs by 0.26 %), so it is a diagnostic, not a candidate drop-in.
- No arm has run on the controls yet. The damped-Newton control replays and the R1, R3, R5 and exact-tangent arms are still queued (15 items). Whether the arms keep the controls accepted is therefore **not known**.

**What the pass histories show.**
- Base: a hard stall, not slow contraction. After the first pass, |G| stays at 0.302 to 0.304 |G0| and the correction size stays at 2.807e-5, so the contraction ratio is 1.00004. The iterate keeps moving by the same amount without reducing the residual. That is a cycle. The norms alone cannot tell a two-state flip from a longer cycle.
- The two controls next to it (steps 2 and 11) start from about the same residual size (|G0| = 8.7e-5 and 9.5e-5, against 9.29e-5 at step 12). They contract by 1e-3 to 1e-4 per pass. So the predictor is just as good at the failing step, and only the corrector breaks down.
- Damped Newton shows the full step always lands at the same residual. From four different starting iterates (|G| from 2.8e-5 down to 5.3e-6), the unit step gives |G| = 2.808e-5 to within 0.6 %. Half steps then halve the residual twice, and below about 5e-6 (0.057 |G0|) no step length of 1, 1/2 or 1/4 decreases it. The full chord step is pulled to a fixed residual level whatever the starting point.
- Continuous limiter: smoothing the limiter turns the stall into slow contraction, about 0.6 to 0.9 per pass, down to a floor 53x lower. Both histories point to the hard limiter's non-smooth switching as the cause of the stall. This matches the recorded note for this step ("limiter cycle").

**Consistency checks (both hold):**
- The base history and the stop rule agree. The stall registers at pass 2, where 0.304 >= 0.9 x 0.302. The floor is 0.302 |G0| > 1e-3 |G0|, so the step fails, after the one deferred pass that the record lists. The all-switches-off replay is bitwise equal to base, so the switch machinery does not change the scheme.
- Independent diagnostic: the GPU record (passes, clause, inner, |G_k| to 8e-12), plus the bitwise equality to the saved rerun.

## 4. Concluded and not concluded

Concluded:
1. The laptop reproduces the GPU failure of the B2 64^3 1x step exactly (bitwise on the laptop, 8e-12 against the GPU), so the saved step is a faithful copy.
2. This step fails by a limiter-driven cycle: residual stuck at 0.30 |G0|, contraction ratio 1.00004. It is not slow convergence and not a lack of passes.
3. Neither damped Newton nor the small-delta continuous limiter with exact tangents rescues it. They lower the floor by 5.3x and 53x respectively, and both still sit above the acceptance limit.

Not concluded (insufficient data):
- Whether any arm harms the accepted controls. Only base has run on the controls.
- Arms R1, R3, R5 and the exact-tangent-only arm on this step (queued).
- The size of the f change of the continuous limiter against the error estimate. The reference substep solutions exist, but the comparison has not been computed.
- Every other case. None of them has a saved failing step: the Kelvin-Helmholtz, Taylor-Green, blob, slab, hot-bump, B2 WENO and heater steps were never saved, and their saves are now cancelled. Nothing can be said about robustness on those cases from laptop data.

## 5. Deletion list (Recycle Bin)

These are incomplete saves: only ramp step 0 was written, with no out.json or rec.json. They support none of the conclusions above, and since their saves are cancelled, no queued item needs them.

| path | bytes | reason |
|---|---|---|
| C:\Users\mouza\Downloads\qg-closure\Stable_implicit_ML_augmented_time_integration_scheme\experiments\E35_robustness_cost_arms\data\steps\KHm64_x200 | 62,916,351 | incomplete save (ramp 0 only); save cancelled; no conclusion; no queued item |
| C:\Users\mouza\Downloads\qg-closure\Stable_implicit_ML_augmented_time_integration_scheme\experiments\E35_robustness_cost_arms\data\steps\KHr64_x100 | 62,916,245 | incomplete save (ramp 0 only); save cancelled (ORCD job too); no conclusion; no queued item |
| C:\Users\mouza\Downloads\qg-closure\Stable_implicit_ML_augmented_time_integration_scheme\experiments\E35_robustness_cost_arms\data\steps\TGVL64_x120 | 62,916,246 | incomplete save (ramp 0 only); save cancelled; no conclusion; no queued item |

Total: 188,748,842 bytes (0.19 GB).

Kept: data/steps/B264_x1 (272.7 MB), data/rk3 (41.9 MB), results/save and results/replays. They support conclusions 1 to 3, and 15 queued replays need the B2 step folders.
