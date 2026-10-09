# E11 Track D: how big a time step the new scheme can take on heat-dominated cases

**Status: complete.** 12 of 12 runs recorded, plus the bump build and the smoke.
- One job did all the work: 25096776, 04:17 elapsed, finished 2026-10-07 05:08 EDT.
- Its queued successor, 25113926, was cancelled by the chain itself once everything was recorded.
- No entry is missing.

## Short answer
**"Converged" here means** every step finite AND stopped by the 1e-6 clause: |G| ≤ 1e-6 |G⁰|, with no pass cap and no inner cap.

| case | largest M converged by the 1e-6 clause | what happens above it |
|---|---|---|
| weak heater 128³ | **60** (all 30 steps) | 100× and 200×: all steps finite, but every step stops on the 10·floor clause at \|G\|/\|G⁰\| = 0.02–0.5, and the error grows ~100×. 400×: non-finite at step 11. |
| hot conduction bump 64³ | **none of 200 / 500 / 1000 / 3000** (best known: 30×, from the earlier bump run) | 200×: finite, but steps 1–2 fail the clause (one 10·floor stop, one pass cap); steps 3–30 pass. 500× and up: non-finite in step 1. |
| strong heater 128³ | **none of 200 / 500 / 1000 / 2000** (best known: 30×, from E8) | All finite and positive. Most steps stop on the 10·floor clause, with the inner FGMRES hitting its 100-vector cap. |

**Cost.** "Wall" = measured step wall time / t_f. "Counted" = n_f + 0.055 n_L + 0.012 n_Lk. Each is compared with 3M t_f, the RK3 cost over the same simulated time.
- Only the weak heater at 60× is both converged and comparable: wall **272 t_f/step against 180**, so 1.51× RK3 per unit time (counted: 1.31×).
- Runs that cost less than RK3 (strong heater at 1000× and 2000×, bump at 200×, weak heater at 400×) did not converge by the 1e-6 clause. Their cost does not count as a win.

## Setup
- **Scheme.** The new scheme in the E8 production setup:
  - exact heat Jacobian as L, option-B weights, no top rung;
  - exact-L predictor to 1e-3;
  - chord matrix frozen at u_n with two finite-difference products;
  - heat-only preconditioner, FGMRES(10) to 1e-3, at most 100 vectors per pass and 10 passes;
  - tight stop: |G| ≤ max(1e-6 |G⁰|, 10 × floor);
  - finite-difference slope, c = 1e-7.
  The E8 code is imported read-only and the step itself is unchanged.
- **Reference.** RK3 at the case's RK3 step, accumulated from the same start. Its own error at step 1 (RK3 at h/2) is 4e-13 to 1e-10 in every run, far below every error reported here.
- **Error norm.** The scheme's norm: RMS over the 5 fields of the cell-RMS error, each field scaled by its max |u_n|.
- **Population.** Every cell of the periodic box; no mask.
- **No positivity clipping anywhere.**
- **Spectra.** z values measured at run time agree with the pre-submission values to 5–6 digits in every run.
- **Bump state.** Rebuilt here with the earlier bump builder; it is byte-identical to the earlier state (sha256 equal, h_cond = 3.2305e-8).

## Weak heater 128³ (h_RK3 = 2.31e-5; time cap 6000 h_RK3)

| M | steps (done / planned) | sim. time | z_L | largest abs z_N | steps stopped by 1e-6 / 10·floor / pass cap | inner cap hit | step-1 error | final error | min ρ, p, T | cost/step wall (counted) t_f | 3M | wall ÷ 3M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 60 | 30 / 30 | 4.16e-2 | −65.5 | 0.347 | 30 / 0 / 0 | no (max 42 vectors) | 4.8e-7 | 1.9e-6 | 0.060, 6.0e-4, 1.0e-3 | 272 (236) | 180 | 1.51 |
| 100 | 30 / 30 | 6.93e-2 | −109.1 | 0.578 | 0 / 30 / 0 | yes | 8.5e-5 | 1.4e-3 | 0.061, 6.0e-4, 1.0e-3 | 1153 (1022) | 300 | 3.84 |
| 200 | 30 / 30 | 1.39e-1 | −218.3 | 1.157 | 0 / 30 / 0 | yes | 2.2e-4 | 2.9e-3 | 0.049, 6.0e-4, 1.0e-3 | 825 (719) | 600 | 1.37 |
| 400 | 11 / 15 | (non-finite) | −436.5 | 2.313 | 0 / 10 / 0 | yes | 1.9e-3 | 9.0e-3 (step 10) | negative at step 11 | 918 (812) | 1200 | 0.76 |

- **First failures.**
  - 100×: step 1 stopped on 10·floor at |G|/|G⁰| = 0.022.
  - 200×: step 1, at 0.27.
  - 400×: step 1, at 0.50. Then at step 11 the residual after the second pass, G(u²), went non-finite: first in density, at cell (45, 53, 71), with 170k non-finite entries. The step's final state had min ρ = −0.042, p = −0.74, T = −267.
- **The jump from 60× to 100× is the solver, not truncation.** For a 4th-order scheme the one-step error should grow by about (100/60)⁵ ≈ 13. It grows 180×, and that is exactly where every step stops converging (inner cap hit, 10·floor stop).

## Hot conduction bump 64³ (h_cond = 3.23e-8; 30 steps at every M, no cap in the spec)

| M | steps | sim. time | z_L | largest abs z_N | 1e-6 / 10·floor / pass cap | step-1 error | final error | min ρ, p, T | cost/step wall (counted) t_f | 3M | wall ÷ 3M |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 200 | 30 / 30 | 1.94e-4 | −453 | 1.66e-3 | 28 / 1 / 1 | 5.4e-3 | 1.7e-4 | 6.4e-4, 2.3e-4, 0.393 | 92 (71) | 600 | 0.15 |
| 500 | 1 / 30 | – | −1133 | 4.15e-3 | non-finite step 1 | 0.55 | – | after pass 1: p −1.7e-3, T −4.4 | – | 1500 | – |
| 1000 | 1 / 30 | – | −2267 | 8.29e-3 | non-finite step 1 | 14.8 | – | after pass 1: p −0.040, T −99 | – | 3000 | – |
| 3000 | 1 / 30 | – | −6800 | 2.49e-2 | non-finite step 1 | 5.1e3 | – | after pass 1: ρ −0.011, p −8.7, T −2453 | – | 9000 | – |

- **200×.**
  - Step 1 stopped on 10·floor at |G|/|G⁰| = 0.53.
  - Step 2 hit the pass cap (10 passes, 6.4e-6).
  - Steps 3–30 converged by the 1e-6 clause, with passes falling from 9 to 4. The error decays from 5.4e-3 to 1.7e-4.
  - The inner solve is easy here: at most 6 vectors per pass.
- **500× and up.** In step 1 the first chord pass sends p and T negative at the bump centre, cell (32, 32, 32). The residual G(u¹) then goes non-finite, first in density, at cells (26–28, 30, 31). The predictor itself stayed finite.
- **Comparison with the earlier bump run** (same state): 20× and 30× converged on every step; 50× and 100× had 1–2 pass-capped start steps; the step-1 error at 100× was 4.6e-4.

## Strong heater 128³ (h_RK3 = 2.80e-6; time cap 6000 h_RK3, so all four runs end at the same time, 1.68e-2)

| M | steps | z_L | largest abs z_N | 1e-6 / 10·floor / pass cap | inner cap hit | step-1 error | final error (same end time) | min ρ, p, T | cost/step wall (counted) t_f | 3M | wall ÷ 3M (counted ÷ 3M) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 200 | 30 | −219.8 | 0.186 | 5 / 24 / 1 | yes, every step | 1.0e-4 | 1.5e-3 | 0.055, 6.0e-4, 1.0e-3 | 1564 (1347) | 600 | 2.61 (2.25) |
| 500 | 12 | −549.5 | 0.464 | 0 / 12 / 0 | yes | 3.0e-5 | 1.9e-4 | 0.055, 6.0e-4, 1.0e-3 | 1542 (1349) | 1500 | 1.03 (0.90) |
| 1000 | 6 | −1099 | 0.928 | 0 / 6 / 0 | yes | 2.4e-4 | 5.2e-4 | 0.055, 6.0e-4, 1.0e-3 | 1466 (1298) | 3000 | 0.49 (0.43) |
| 2000 | 3 | −2198 | 1.855 | 0 / 3 / 0 | yes | 7.5e-4 | 1.6e-3 | 0.055, 6.0e-4, 1.0e-3 | 1602 (1408) | 6000 | 0.27 (0.24) |

- **First failure in every run:** step 1, a 10·floor stop at |G|/|G⁰| = 3e-3 to 1.4e-2, with the inner FGMRES hitting its 100-vector cap.
- **At 200×** the error is flat at about 1.2e-4 for 8 steps. It jumps at step 9, then grows from 2.8e-4 to 1.5e-3 between steps 16 and 30 (step 15 used all 10 passes).
- **The error is not monotone in M** (200×: 1.5e-3; 500×: 1.9e-4; 1000×: 5.2e-4; 2000×: 1.6e-3, all at the same end time). This fits errors set by how far each unconverged solve stopped, not by truncation. **None of these errors can be read as the scheme's accuracy.**

## What this says
1. **The limit is the solver, not the scheme's stability.**
   - On the heaters, every run up to 200× (weak) and 2000× (strong) stays finite and positive over the capped time.
   - But from 100× (weak) and already at 200× (strong), the heat-only preconditioned chord solve stops converging. FGMRES hits its 100-vector cap and the passes stall at |G|/|G⁰| = 1e-3 to 0.5.
   - These are also the M where |z_N| reaches 0.2–0.6, so the heat-only preconditioner leaves N uncovered. The finite-difference products are only additive to 2.9e-3 on this state (E8 gate). Which of the two causes it is **not** separated by these runs.
2. **On the hot bump, positivity fails first.**
   - At 500× and above, the first chord pass from the predictor overshoots to negative p and T at the bump centre within step 1.
   - With z_L = −1133 and |z_N| ≈ 4e-3, this is the stiff heat direction alone.
   - The earlier bump result (stable to z_L = −227) extends to z_L = −453 with two non-converged start steps, but not to −1133.
3. **Cost.** The only converged cell is the weak heater at 60×, at 1.5× RK3 per unit simulated time (wall). No converged cell beats RK3 in this sweep.

## Deviations
1. **Reference's own error at step 1 only** (RK3 at h/2 over one dt). E8's driver carries a half-step march at every step, which would triple the reference cost; at 3000× that alone is more than 1 GPU-hour. With this change no run needed fewer steps for the 1 GPU-hour limit. The largest reference wall time was 1482 s (strong heater, 2000×).
2. **Strong-heater time cap** read as 1.5 × a 200-step 20× march in the strong heater's own step (6000 h_RK3). So 500× / 1000× / 2000× ran only 12 / 6 / 3 steps. The other reading (the weak heater's absolute time, 0.139) would allow 24–30 steps.
3. **Hot bump:** no cap; 30 steps at every M.
4. **"Converged" in the summary** uses the 1e-6 clause, as the coordinator asked. The chain's own flag, "all finite and converged", also excludes capped and stalled steps. It gives the same answers: weak 60, bump none, strong none.

## Files
- Code: `code/trackD/` (d_paths.py, d_worker.py, d_tables.py, e11d_chain.slurm, deploy_trackD.sh, PROVENANCE.txt).
- Results (copied from ORCD): `results/trackD/trackD_tables.md`, `results/trackD/trackD_tables_full.md` (every step), `results/trackD/entries/`.
- On ORCD: `~/…/E11_overnight_autonomy/results/trackD/` also holds the per-step files and the bump state.

---

# Follow-up D-6c: the same heater runs with the corrected heat preconditioner (submitted, results pending)

**Why.** On the heaters, the production heat preconditioner leaves out the κ′ term of the heat Jacobian. E10's lever-6 arm 6c (one exact-L Richardson correction per factor) cut inner iterations from 26 to 2 per pass on the strong heater at 90×.

**What runs.** The plain new scheme with production settings, S0 stop, and one change: the heat preconditioner is E10's selectable "l6c". It is built by E10's own code (`e10_prec.install("l6c")`, imported read-only) and placed into the production step exactly as E10's lever-6 runs do. Exact-L applications inside the preconditioner are added to the counted cost (0.055 t_f each).

**Chain.** Job 25166991 (`e11d6c_chain`). A 2-step smoke run comes first; results go to `results/trackD/d6c`.

| case | M | steps | simulated end time | z_L | largest abs z_N |
|---|---|---|---|---|---|
| weak heater 128³ | 60 (production-vs-6c control) | 10 | 1.39e-2 (600 h) | −65.5 | 0.347 |
| weak heater 128³ | 100 | 30 | 6.93e-2 (3000 h) | −109.1 | 0.578 |
| weak heater 128³ | 200 | 30 | 1.386e-1 (6000 h) | −218.3 | 1.157 |
| weak heater 128³ | 400 | 15 (6000 h cap) | 1.386e-1 (6000 h) | −436.5 | 2.313 |
| strong heater 128³ | 200 | 20 (no cap) | 1.12e-2 (4000 h) | −219.8 | 0.186 |
| strong heater 128³ | 500 | 20 (no cap) | 2.80e-2 (10000 h) | −549.5 | 0.464 |
| strong heater 128³ | 1000 | 20 (no cap) | 5.60e-2 (20000 h) | −1099 | 0.928 |

The largest reference is the strong heater at 1000×: 23,000 RK3 steps, about 50 min. That is under 1 GPU-hour, so no run needed fewer steps.
