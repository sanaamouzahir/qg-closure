# Morning summary (night of 2026-10-06 → 07)

Full decision log: experiments/E11_overnight_autonomy/LOG.md.

## 1. Stability: the deciding runs give no clean verdict, because the solver did not converge

Almost no step met ‖G‖ ≤ 1e-6‖G0‖. Most steps were accepted by the "10 × floor" clause, at ‖G‖/‖G0‖ up to 9.5, or ended at the pass cap.

| Case | New scheme: finite steps | Earlier scheme: finite steps | What stalls |
|---|---|---|---|
| Taylor–Green 128³, Δt = 20 h_RK3 | 200/200 | 2 | inner Krylov solve (cap of 100) |
| Taylor–Green 128³, Δt = 30 h_RK3 | 42 | 45 | inner Krylov solve |
| Taylor–Green 64³, Δt = 10 h_RK3 | 112 | 30 | inner Krylov solve |
| Blast 64³, Δt = 5 h_RK3 | 29 | 28 | outer iteration; ends in negative ρ, T |
| Blast 128³, Δt = 10 h_RK3 | 50/50 | 20 | outer iteration (39 steps at the pass cap) |

What can still be read from these runs:
- **The earlier scheme on Taylor–Green 128³ at 20×.**
  - Its step 1 converged. It blew up at step 3, with grid-scale pressure energy growing ×118 per step.
  - This matches its window: M·max|Im z| ≈ 0.8, far beyond 0.17.
- **The new scheme on the same case.** Its grid-scale energy grows at RK3's rate (1.0172 vs 1.0168 per step). Error at step 200: 2.2e-4, against the RK3 march at h_RK3.
- **Taylor–Green 64³.** While the new scheme's solve converged, it tracked RK3. Growth started when the solve stopped converging.
- **Seeded sound waves.**
  - The new scheme's solver caps near Δt ≈ 1.4 h_RK3 (acoustic-limited state), whatever the wavelength.
  - The earlier scheme grows as its scalar model predicts.
  - The apparent growth of the new scheme on the 4-cell wave (1.44 per step) came from unconverged steps: 0 of 20 converged.

## 2. Two separate solver blockers (diagnostics queued)

1. **Taylor–Green: WENO-Z is non-smooth.** It makes the finite-difference Jacobian products non-linear, and possibly G itself.
   - On the laptop, freezing the WENO weights in G fixes it, and also fixes the entropy spot at convective CFL 1.
   - **Order caveat:** weights frozen at u_n lag by Δt·∂ω/∂t. As Δt → 0 that gives a global O(Δt) error, so the scheme is 4th order only at large Δt. Remedies are offered for your ruling.
   - **Queued on GPU:**
     - frozen weights in the iteration matrix only;
     - frozen weights in G;
     - Taylor–Green with the new preconditioner.
2. **Blast: the iteration matrix A frozen at u_n drifts.**
   - Per-pass contraction worsens from 0.39 to 0.85 for the new scheme, against a steady 0.36 for the earlier scheme.
   - **Queued:** A rebuilt at every pass, and A rebuilt once.

## 3. Cost: the biggest win of the night

**One exact-heat correction in each preconditioner factor.** The current preconditioner leaves out κ′ = dκ/dT.

| Case | Current (wall t_f per step) | With correction | RK3 (t_f per step) |
|---|---|---|---|
| Strong heater 128³, 90× | 275 (same first 10 steps) | 52.7 (−81%) | 270 |
| Weak heater 128³, 20× | 71.9 | 47.8 (−33%) | 60 |
| Weak heater 128³, 40× | 107.6 | 56.2 (−48%) | 120 |

- Every case passes the answer check (‖u_variant − u_baseline‖ ≤ 0.1 × the baseline's one-step error).
- Inner iterations drop from about 26 to about 2 per pass.

**Other levers:**
- **Preconditioner tolerance:** keep 1e-3.
- **Inner tolerance τ_in:** saves 14% (3e-2 on the heaters, 3e-3 on Taylor–Green).
- **Blast restart:** the answer is pinned (the predictor does not change it).
- **Lever 3:** crashed (float32 arm), fixed, requeued.
- **The rerun with the best combination:** ready, not submitted (waits for lever 3).

Note: earlier costs I quoted (252, 64.7) were counted-operation means over 50 steps. The table uses wall time on the same steps.

## 4. Rulings needed from you

1. **The stop rule.**
   - The problem: the "10 × floor" clause includes ‖G0‖ in the floor and accepts unconverged steps (e8_step.py:43–52).
   - Proposed fix: take the floor over the passes only; accept on it only if floor ≤ 1e-3‖G0‖; otherwise fail the step.
2. **The frozen-weight residual.** Accept the O(Δt) weight-lag term, or use one of the remedies:
   - freeze at the predictor (lag O(Δt³), weak predictor dependence);
   - re-capture at the converged answer and take one extra pass.
3. **Approve or not:** holding and releasing our own queued jobs (scontrol hold) was blocked by your permission settings, so the diagnostics are queued behind longer jobs.

## 5. State at handoff

- **ORCD access stopped.** One probe failed with empty output, and I did not retry. All jobs are detached and running.
- **If the socket is stale:** `ssh -O exit orcdw; ssh orcdw`. Then I resume each agent to fetch its results.
- **Laptop memory pressure** killed the agents' waiters overnight.
