# X2 — night add-ons toward a more accurate, more stable, cheaper scheme

**Version 1 — 2026-10-14, night.** Written by the Opus night lead under the overnight orders of 14 Oct (pipeline step 3). Specs for at most three add-ons, ranked by information per GPU-hour. Each is ONE change against the new base: exact products (+e36), ramp default start, linear upwind-5 (+lin on cloud, blast, slab, weak heater until the WENO fix is approved), pe_pfloor, plus any wins WINS locks.

**Build rule.** No code is built for any of these until a pre-Stage-1 slot frees GPU capacity. Build order when it does: **1 → 2 → 3**. Add-on 2 is built only if Stage 1 shows the hot bump still falling back with the half-step arm (`+herm2`). Add-on 3 is built only after the WRES verdicts exist (`E31_lock_scheme/results/preS1_verdicts.json`, field `weno`). Each add-on gets its own queue, its own unit and identity checks logged before hand-over, and the three tables (FD-equivalent f and wall as the headline, raw beside).

**What is not here.**
- The E1 acceptance factor and the FFT heat preconditioner are not add-ons. If WINS locks one, it joins the base. The Stage-1 queues then regenerate with one command: `python stage1/preS1_judge.py && python stage1/s1_percase.py --from-verdicts`, from `E31_lock_scheme/code/`.
- The WENO fix itself is the WRES lane's work (`+fwr_p`, `+fwr_n`, `+fwr_fix`, `+sweno<k>`).

## Evidence these specs rest on (laptop copies, 14 Oct night)

Ceiling-setting failures on the exact base (ramp start, no starter or diagnostic arms), from `results/*/entries`:

| case, arm | failing rungs and clause |
|---|---|
| cloud, linear | 75×: `nonfinite_before_solve` at step 2. 100×: `nonfinite_before_solve` at step 2. Ceiling 62×. |
| blast, linear | 10×: `nonfinite_before_solve` at step 2. 20×: ramp step 3, `nonfinite_before_solve`. Also 1×, 2×, 5×: floor > 1e-3. |
| slab, linear | 32×: `nonfinite` (Newton, step 4). 50×: `nonfinite_before_solve` at step 2. |
| weak heater / strong heater / Taylor–Green / Kelvin–Helmholtz | `cap_hit` or `FAIL_floor_gt_1e-3` at their ceilings. No predictor failures. |

- **What `nonfinite_before_solve` means in code** (`E10/code/e10_reuse.py:463-464`): the pass-0 residual $G(u^P)$ at the SBDF2 predictor is non-finite. That is, the predictor state itself is unphysical (ρ ≤ 0 or p ≤ 0), and Newton never starts.
- **Hot bump, Hermite step 1** (`OURS|HOT_64|x*|base+e36+hermite`). It fails on all 8 rungs, so the ramp fallback fires on every rung:
  - 50×: `cap_hit`. ‖G‖/‖G0‖ falls 0.038 → 0.0011 over 10 passes at about 0.85 per pass. The step norm d stalls near 5e-6.
  - 100–500×: `FAIL_floor_gt_1e-3`.
  - 1000–2450×: `nonfinite`.
  - The predictor there is already u⁰ = uₙ (E16 arm ii). The march's chord is frozen at uₙ on H.
- **E36 1b, frozen-weight tangent** (`+fw`, `+fwh`). It rescued 0 of the 44 failing WENO5-Z rung cells across the four cases (cloud 0/18, blast 0/10, slab 0/8, weak heater 0/8). So the WENO5-Z failures are not caused by an inconsistent Newton tangent.

## Add-on 1 — positivity-guarded predictor fallback (stability; rank 1)

- **Change (one).** If the pass-0 residual at the SBDF2 predictor is non-finite, re-form the predictor as u⁰ = uₙ and recompute G0 once. That is the hot bump's predictor (E16 arm ii), already coded. The fallback adds 1 f + 1 tangent, charged only when it fires, and logs one line per firing. Nothing else changes.
  - Optional instrument: min ρ and min p of u^P on every step.
  - Token `+pgp`. Off by default; bit-identical when off.
- **Why.** On the linear base, `nonfinite_before_solve` sets the ceiling of the cloud (75×, 100×) and of the blast (10×, 20×), and it is the slab's 50× failure. All of them are at step 2 or in a ramp step, which is the first SBDF2 extrapolation from the start interval. This is the cheapest available lever on the stability axis. It costs nothing on the steps where it does not fire.
- **Cells (64³, short windows, under 1 GPU-hour in all).**
  - Cloud: 62, 75, 100.
  - Blast: 1, 10, 20.
  - Slab: 32, 50.
  - All `base+e36+lin+pgp`, against the recorded base cells.
  - Plus two no-fire identity cells, Taylor–Green P3 10× and KH largest Mach 100×. The step record must be bitwise equal to the base.
- **Reading.**
  - Stability: a failing rung now completes, or fails later by a different clause (stated).
  - Accuracy: the error at T vs the reference, and no worse than the base where both complete.
  - Cost: FD-equivalent f and wall, with the fallback's f counted.
  - Accept on the tri-objective. A rescued rung whose error is worse than the interpolated base curve by more than ×1.1 is not a win.
- **Risk.** u⁰ = uₙ may need more Newton passes, so expect cap / floor failures at the same rungs. That is still decisive: it shows the predictor was not the only obstacle.

## Add-on 2 — start-layer chord refresh on the Hermite step(s) (accuracy and cost of the start; rank 2, conditional)

- **Condition.** Built only if the Stage-1 hot-bump cells show `+herm2` also falling back to the ramp. The two half-steps are the spec's size remedy, and this add-on is the non-size remedy. On the hot bump, the 50× failure (the smallest rung) argues the clause is not only a size effect: the contraction there is about 0.85 per pass with the chord frozen at u₀, while κ = κ₀T³ moves across the start layer.
- **Change (one).** On the Hermite one-step (and each `+herm2` half-step) only, rebuild the chord at the current iterate every pass. This is the K-family "rebuilt every pass" path (`E12 e12_gpu.py` StepRB, kept space cleared per pass), applied to the start step(s) only. The march, the ramp and every regular step are unchanged.
  - Token `+hcr`. Requires `+hermite` or `+herm2`.
- **Why.** Stage 1's reading rule needs a candidate admissible on every case. On the hot bump today the Hermite form fails at every rung, and the fallback then pays the Hermite attempt and the ramp. If the start layer is a chord-staleness effect, this fix makes the one-step start admissible there. That would save the ramp's K+1 implicit steps (10–30 % of a short window's f on the cost block).
- **Cells.**
  - Hot bump 64³: 50, 100, 200, 500, 1000, 2000, 2450, 3000, as `+hermite+hcr` and `+herm2+hcr`.
  - Taylor–Green P3 2 / 5 / 10, as a no-harm check, where the Hermite step already converges in 2–3 passes.
  - About 1–2 GPU-hours.
- **Reading.**
  - The §5.4 rule against the oracle: p_start, excess ≤ one regular step's local error, no ceiling lost.
  - The start's f and wall against the ramp.
  - The fallback count, which should go to zero.

## Add-on 3 — WENO residual follow-up (accuracy on the four WENO cases; rank 3, conditional on WRES)

- **Condition.** Built after `preS1_verdicts.json` has WRES verdicts. Exactly one branch is built, whichever applies:
  - **(a)** An `+fwr_*` arm completes the failing rungs, but at accepted states the live-weight residual ‖G_live‖/‖G0‖ (already instrumented, `tables_wres.md`) is above the guard (1e-3). In that case the frozen-weight solution is not the live scheme's solution. Change: `+fwr_fix` with up to 3 live-weight correction passes instead of 1 (token `+fwr_fix3`), same queue rungs.
  - **(b)** `+sweno<k>` completes, but its accuracy ratio vs live WENO5-Z is above 1.10. Change: a δ_w scan one decade further (`+sweno8`), same rungs.
  - **(c)** No arm rescues, and the cloud / blast convergence verdicts are resolution-limited. Then no residual arm is built: per orders 1a, the fix for those cases is "resolution", and they stay linear on the base.
- **Why.** Live WENO5-Z is markedly more accurate where it runs:
  - slab: error 0.21–0.35 × the linear error at 1–5×;
  - weak heater: 0.024–0.12 × at 50–300×, and it completes 10× and 20×, where linear fails.
  - But it loses the slab's 10× and 20× and the heater's 400×, and it fails every cloud and blast rung.
  - The 1b result removes the tangent as the cause, so the remaining levers are the residual's weights and the grid.
- **Cells.** The WRES queue's failing rungs:
  - cloud 1, 2, 5, 10;
  - blast 1, 2, 5;
  - slab 10;
  - weak heater 400 ext.
  - Branch (a) or (b): 9 cells. The cloud and blast cells are the long ones (blast 1× runs past step 200), so 2–4 GPU-hours. That is the lowest information per GPU-hour of the three.
- **Reading.** The approval criterion of orders 1c, as coded in `E31_lock_scheme/code/stage1/preS1_judge.py` (`judge_weno`): every previously failing rung completes, and the error is ≤ 1.10 × live WENO5-Z at the common units. Plus the completed WENO5-Z rungs re-run under the arm, which the WRES queue did not do, so that no ceiling is lost.

## Changelog
- v1 (2026-10-14 night): first text — three add-ons, build order 1 → 2 → 3, none built.
