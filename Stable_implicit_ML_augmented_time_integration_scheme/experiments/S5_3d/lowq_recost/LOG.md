# lowq_recost: low-q Taylor-Green re-timing job (Sanaa approved, 12 Nov 2026)

## Why
The in-job L40S price table of lean job 1 (ljc.prices) timed cold, converged shifted solves (14-17 GMRES iterations)
at one dt (0.0389) on the production flux. The runs it prices use the smooth flux, warm-started inexact solves
(HERMES: tolerances 1e-10 to 3e-8) and their own dt. This job re-times everything alone on one L40S.

## What runs (one job, one L40S, one process at a time)
1. Price table at the runs' start state (smooth flux + smooth positivity, warmed start): non-solve keys by the
   prices3d protocol; shifted solves at each scheme's own dt and shift, cold and warm-started, tolerances 1e-12 .. 3e-8;
   overhead a and per-iteration price b fitted apart (joint fit adds c = the warm guess's residual); fresh set-ups apart.
2. One timed rung per scheme, in-run timers on (the schemes' own SyncTimer hooks; RK3 / RK4 timed per fused step),
   every shifted solve recorded, observers timed apart, compile seconds inside the wall recorded:
   HERMES (g10s stop-fix rule) N 339; ARK3 cold N 2420; ARK3 warm-started N 2420; ARK4 N 1689; RK3 N 29123; RK4 N 26266.
   An untimed warm-up of the same runner at the same dt precedes each timed run.
3. Stored ledgers of every lean TGC_64 row; report: per-key in-run seconds per call vs old and new tables, fair unit
   prices, wall / priced, equal-error table at 1e-8, 3e-8, 1e-7 (both norms) under the old, new and fair prices.

## Code
New files only (code/rcs.py, rcs_env.sh, rcs_body.sh, test_rcs.py; rcs.slurm, rcs_pre.slurm). Nothing existing is
edited: ltj / sfc / foc / hfa / s5_run / rhem3 are wrapped in-process. rhem3.py untouched (sha256 929b91d5).

## Reference at T (finding, 12 Nov)
The lean reference grid /orcd/pool/005/sanaamz/S5_3d/lean_two_jobs/work/run_ltj1t/reference/TGC_64 (292 h4 files) is
no longer on the pool (folder emptied 12 Nov 01:54). The start state (reference_start) is there. The stage step restores
the state at T from lean job 1's RK3 h/4 run (N 116520, the reference's own computation, stored error 0.0 in both
norms) and checks its sha256 against the record's h4_029130 entry. The job's derived reference record has grid {0, T}:
errors are measured at T only (the per-grid-point error evaluations of the old runs are not repeated).

## Redesign (Sanaa, 12 Nov): a COMPONENT PRICE TABLE, not timed full runs
- The six full timed runs are dropped (the code stays; the job does not run it).
- table: 5 sample states (start; W/4, W/2, 3W/4 by an untimed RK3 integration at dt = 1.12 h_RK3 under the case's own
  smooth flux + positivity; T = the restored reference). On each state every component is timed (one warm call, 3
  interleaved rounds x 20 synchronised calls; RK steps 3 x 10): f, f_fd (the FD J.f's f at the perturbed state), the
  composite FD J.f, jv, hv, L build, L apply, admissibility, axpy / scale / norm / dot / vop, rfft3, the fused RK3 / RK4
  steps at their N* dt. Shifted solves per scheme dt and shift (HERMES N 339 real + complex, ARK3 N 2420, ARK4 N 1689),
  cold and warm-started, at the run tolerances (HERMES 1e-12, 1e-10 .. 3e-8; ARK 1e-12 .. 1e-9 for the fit spread): fit
  t = a + b k (+ c r0), a = per-solve overhead, b = one GMRES iteration (V-cycle + operator + orthogonalisation),
  c = the warm guess's residual (its own key warm_resid_<k>); fresh set-up per shift.
- Every price in f-equivalents (/ f on the same state, same session); table value = mean over states; spreads reported
  within a state (cv of the repeats) and across states.
- treport: the stored ledgers (HERMES stop-fix and standard, RK3, RK4, ARK3, ARK4) repriced as sum(count x f-eq);
  equal-error table at 1e-8, 3e-8, 1e-7 in both norms, old table | new side by side; HERMES ops-only (start excluded,
  bookkeeping dropped, residual at its own price; old: L_apply + axpy).
- xcheck (OFF by default, RCS_XCHECK=1): HERMES 30 steps at the N 339 dt from the mid-window state, plain wall vs the
  same state's table prediction.

## 13 Nov: no /orcd/pool reads (jobs 28913339 / 28914870 blocked at 0 CPU on pool reads)
- The stage (the only step allowed to read the pool, once) copies every pool input byte for byte, sha256 checked, to
  $R/local (the start state, the setup records' start / stock / setup files, the reference start dir, the old price
  table) and writes the job's records (the derived reference record in OUT, the case root cases_local) with those paths.
- Every other step runs with RCS_NO_POOL=1: an open / listdir / scandir of a /orcd/pool path (symlinks resolved) raises
  at once with the path. The preflight wires the REAL case on CPU under that rule (wirecheck).
- New run folder run_rcs2.

## V2 (13 Nov): quadratic solve model, ARK3 cross-check, f build check
- The solve time is superlinear in the GMRES iterations k (30 / 41 / 54.5 / 70 / 94 ms at k 7 / 9 / 11 / 13 / 16):
  the straight-line fit has a negative intercept. V2 fits t = a + b k + c2 k^2 (+ w r0) per state and family from the
  stored points; a ledger's solves are priced n (a + b kbar + c2 kbar^2) + n_r0 w (kbar per solve; the per-solve
  spread of k is not in the ledgers, so the k^2 part is a lower bound).
- rcs_x.slurm (20 min, not submitted until main says "submit xcheck"): fcheck (f under the old table's production build
  and the runs' smooth build, one process), xcheck2 ARK3 and HERM (30 steps from the mid state, straight-line and
  quadratic predictions), treport2. No /orcd/pool reads.
- Labels: HERM rows VALIDATED (cross-check 1.06), ARK rows PENDING until the ARK3 cross-check passes.
