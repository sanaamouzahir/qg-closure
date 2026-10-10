# R1 (case breadth, E30) findings handed to other lanes

Lane R1 writes here what it cannot fix locally. Evidence lives in `experiments/E30_case_breadth/` (tables:
`report/E30_tables.md`, diagnostic arms: `results/VAR/entries`, log: `LOG.md`).

## 2026-10-10 14:35 EDT — for O2 (stop rule / non-smooth f): the blast fails from a positivity-limiter flip inside the step

**Case.** Blast 64³ (Δx = 1/64), state B2 at t₀ = 0.502068, h_RK3 = 4.3337e-3 (heat-limited; the acoustic step is
1.57 h_RK3). Window 400 h_RK3. Linear reconstruction weights. The provisional base runs with the blast family config:
pe_pfloor weights, T-form 6c, chord rebuilt every pass, E1 + guard 1e-2, floor band on.

**What happens.**
- 1×: steps 2–11 converge by E1 in 2 passes (‖G‖/‖G0‖ ≈ 2e-6). At step 12, pass 1 reaches 0.302‖G0‖, then pass 2
  stalls (2.808e-5 → 2.825e-5). The floor is 0.30‖G0‖, above the band's 2e-3, so the step fails.
- 2× fails at step 6, 5× at step 31, both the same way (floor clause).
- 10×, 20×, 50× and 100× fail at the first scheme step with a non-finite G0. See "local" below.

**Diagnostic arms at 1× (one change each; deterministic flag on; the base arm reproduces the cell bitwise).**
- Limiter counts of every f call: the interpolation limiter is active on 3000–3700 faces at EVERY state (of
  3·64³ = 786 432; linear weights across the shock give negative face values). The count stays constant within a step,
  except in two steps:
  - scheme step 8 (3288 → 3336 faces), which E1 accepted at 2.7e-5, ten times worse than its neighbours;
  - scheme step 12 (3648 → 3696, +48 faces, new limiting), which is the failing step.
  This is the same 48-face pattern as the weak-heater step-19 failure.
- Limiter decisions frozen at the union within the step (E27 o1_frozen, self-checks bitwise): still fails at step 12,
  with the same ‖G‖ history (0.3024, 0.3042). The union freeze still allows NEW limiting, and the flip here is new
  limiting.
- Floor registered at the second stall: still fails at step 12. Pass 3 gives 0.3024, a 2-cycle.
- Chord frozen at u_n instead of rebuilt: same failure, step 12.

**Reading.** f is non-smooth on this case at all times (thousands of limited faces). Whenever a Newton iterate crosses
a limiter switch, the residual cycles at ~0.3‖G0‖ and no stop-rule tolerance can accept the step. The iterate is far
from converged: the update norm is 2.8e-5 against an error estimate of 4.2e-6. What is needed is a limiter treatment
that makes G smooth inside a step (freeze BOTH directions after detection, or a smooth limiter), not a looser stop
rule. Candidate for O2's "limiter 2-cycle fix": this cell is a reproducible test, 30 s per run
(`VAR|B2_64|x1|*` in the E30 driver).

**Local item (R1 handles; recorded here for completeness).** For 10× and above, the exact-L SBDF2 predictor u^P gives a
state where f is non-finite (G0 non-finite). The same happens on the shocked cloud at 100×.
- Starting from u0 = u_n instead (E16 arm ii) removes the non-finite value. 10× then marches 22 steps and fails at step
  24 on floor 2.5e-3‖G0‖ (just above the band).
- **CORRECTION 2026-10-10 15:55 (coordinator): the blast reference is NOT converged; no error-based number for the blast
  means anything.** Every error here is measured against RK3 at h/4, so e(h)/e(h/2) = 2^p + 1. The measured ratio
  1.08e-4 / 5.07e-5 = 2.12 gives a corrected RK3 order p = log2(R − 1) = 0.17 and a reference error of about 4e-4. That
  is above every blast error quoted (≈ 1e-4). The earlier statement "order 1.09, reference error 4.5e-5" used
  p = log2(R) and was wrong. The blast verdict rests on robustness alone: failed steps and limiter cycles, which need no
  reference. Error comparisons (ours at 10× with the u_n start vs RK3, the split at 5×) are withdrawn until a converged
  reference exists (RK3 at h/16, or a Richardson estimate).

## 2026-10-10 16:20 EDT — for O2: slab with pressure 64³, whole planes of faces switch the positivity limiter inside a step
**Case.** P3 slab with pressure (a conduction front into a cold background at T = 1e-3), 64³ (Δx = 1/64), t₀ = 0.72043,
h_RK3 = 1.2296e-3 (heat-limited). Smooth-family config. The E30 reference is NOT converged on this case (corrected RK3
order −0.2), so only robustness is reported, no errors.

**What happens.** 1×, 2×, 10× and 20× complete the window. 5× fails at the first scheme step: pass 1 RAISES ‖G‖ to
2.28‖G0‖ after a 3-iteration inner solve. 50× and 100× are non-finite at the predictor (local item, being tested with the
u_n start).

**Diagnostic arms at 5× (one change each).**
- Limiter counts: the interpolation-limited face count jumps between 8192 and 24 576 (= 2·64² and 6·64², i.e. whole
  planes) from one f call to the next, already in the warm-up step.
- Heater-family config (items 1+3+5, τ_in 3e-2): same failure (2.28).
- Limiter frozen at the union: same failure (2.28).
- u_n start: pass 1 reaches 0.0027‖G0‖, then pass 2 rises to 0.052 (floor), so the step still fails.

**Reading.** This is the weak-heater / blast class (non-smooth f from positivity-limiter switching), here at plane
scale. The cold background sits at the limiter's positivity threshold. A smooth or fully frozen limiter treatment is
needed. 10× and 20× pass with 2–3 guard refusals, so the failure is not monotone in Δt, as on the weak heater (fails at
10×/20×, passes 50–300×).
