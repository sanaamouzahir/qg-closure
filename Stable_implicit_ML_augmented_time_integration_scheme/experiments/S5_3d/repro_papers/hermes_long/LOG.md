# HERMES truth cases run to the papers' end times: LOG

Spec: `experiments/spec/REPRO_3D_HERMES_truth_long_spec.md` v1 (16 Nov 15:14), sha256 50d0207c78c30a6b...
Code: `experiments/S5_3d/repro_papers/hermes_long/` (new files only; branch repro-papers-20261115).

## Conflict found and Sanaa's rulings (16 Nov)
- **Conflict (reported to main before any code):** spec 1.1 names the truth `case.json` + `numerical_setup.json`
  (JAX-Fluids RK3 / WENO5-Z / HLLC), but the stored truth (truth_small 28861221, grid_study / truth_run, commit
  4a180575) used ARK3 (ARS(3,4,3)) with the heat part implicit via GMRES (S5_SOLVE_TOL 1e-12), LINEAR UPWIND-5
  (run_info: setup_original WENO5-Z, flag UPWIND5), the smooth Rusanov flux with d frozen (TGV 0.09821241365715326,
  KH 0.13150288086955494) and a fixed nested dt schedule (64^3 dt_win TGV 4.250e-3, KH 2.906e-3). Rule 2
  (round-off equality) is only possible with that operator; the JAX-Fluids numerics would also be heat-CFL bound
  (~2e-5 at 256^3: ~450k TGV / ~840k KH steps).
- **Ruling 1:** run OUR HERMES operator (the truth's), not the numerical_setup.json numerics.
- **Ruling 2:** end times TGV t* = 20 (t = 9.0946), KH t = 5 (parameters HL_TGV_TSTAR_END, HL_KH_T_END).
- **Ruling 3:** no round-off truth to match: rule 2 is INFORMATION only (overlap with the stored truth scalars).
  The schedule is free: constant dt per grid, dt = dt_out / ceil(dt_out / dt_win(N)) <= the truth window dt, so
  every output (0.01 grid; spectra, plane, snapshot times) is hit exactly from t = 0.
- **Ruling 4:** time reference = the same grid at dt/4 (HT4, HK4 at 128^3) instead of the spec's CFL 0.25 runs;
  space reference = the 256^3 run.
- **Ruling 5 (scope):** save the union of everything saved in the 15-16 Nov repro campaigns and the truth
  convergence campaign, plus spec 4; NO paper comparison in post (our own numbers only), keep grid / time
  convergence and the stored-truth overlap (information).

## Rule 1
`case.json` and `numerical_setup.json` are NOT edited at all: grid_study.build writes them from the P3 setup exactly
as for the truth (the end time is a driver parameter; JAX-Fluids' end_time / save_dt are not read by grid_study).
Each run's run_info.json records `truth_build_info.case_file_sha256` / `numerical_setup_sha256`; the smoke test
checks them against the truth runs' run_info.json (TGV_N64_dtx1).

## Plan
| run | case | N | dt rule | dt | dt / truth window dt | steps |
|---|---|---|---|---|---|---|
| HT1 | TGV | 256 | dt_out/5 | 9.0946e-4 | 0.856 | 10000 |
| HT2 | TGV | 128 | dt_out/3 | 1.5158e-3 | 0.713 | 6000 |
| HT3 | TGV | 64 | dt_out/2 | 2.2736e-3 | 0.535 | 4000 |
| HT4 | TGV | 128 | (dt_out/3)/4 | 3.7894e-4 | 0.178 | 24000 |
| HK1 | KH | 256 | dt_out/14 | 7.1429e-4 | 0.983 | 7000 |
| HK2 | KH | 128 | dt_out/7 | 1.4286e-3 | 0.983 | 3500 |
| HK3 | KH | 64 | dt_out/4 | 2.5000e-3 | 0.860 | 2000 |
| HK4 | KH | 128 | (dt_out/7)/4 | 3.5714e-4 | 0.246 | 14000 |
dt_out = 0.01 L/V0 = 4.5473e-3 (TGV), 0.01 (KH). (Exact values in each run's run_info.json "plan".)

## Saved (union; spec 4 + 15-16 Nov repro + truth convergence campaign)
- Our files: `HTGV_<run>_scalars.csv` (paper units + `_dim` raw + truth-convention `*_c2_dim`), `_spectra.csv`
  (+ E_T; velocity spectra / V0^2 and `_dim`), `_planes.npz` (HT1, HT2), `_snap64.npz` (rho, u, v, w, p, T; raw);
  `HKH_<run>_scalars.csv`, `_spectra.csv`, `_spectra_transverse.csv` (t = 2.37, 5), `_sf.csv` (HK1, HK2),
  `_fields.npz` (rho, T faces; rho, T, v, |omega| mid-planes), `_snap64.npz`; `_truth_compare.csv` (rule 2 info).
- The truth campaign's own recorders, imported unchanged (sha-checked): rec_steps Tier 1/2 EVERY step ->
  `steps.npz`; grid_study scalars -> `truth_scalars.json` and grid_study spectra + rec_fields Tier 3 ->
  `truth_spectra.npz` at the truth samples (every dt* = 0.1 TGV, dt = 0.05 KH: 201 / 101 samples);
  `tier3_static.npz`, `solves.json` (GMRES iterations per shifted solve), `manifest.json` (truth_manifest).
- Every run: case.json, numerical_setup.json, run_info.json (commits, shas, plan, env), DONE.json (or FAILED.json
  + `_scalars_partial.csv` on a guard stop: the spec-2 KH stability rule).

## Deviations
1. Numerics = the truth operator, not the numerical_setup.json text (ruling 1).
2. Time-step check = dt/4 at 128^3, not CFL 0.25 (ruling 4).
3. Rule 2 information only; compared quantities interpolated (constant dt vs the truth's nested schedule).
4. No Tier 4 full 3-D states (the truth saved full states and 64^3 / 128^3 restrictions): spec 1.5 allows only the
   64^3 block averages, which are saved at every snapshot time.
5. Truth-recorder sample cadence: every dt* = 0.1 (TGV) / dt = 0.05 (KH); the truth used ~150 samples per
   (shorter) run. Its every-step Tier 1/2 stream is kept every step.
6. The truth's post-run CSVs (params_*, predictions_*, k_resolved_*) are products of truth_predictions run on the
   saved steps.npz / truth_spectra.npz; not regenerated in the job (can be run on the delivered files).
7. Job A asks for 2 H200 (two 256^3 runs, one per GPU) instead of truth_big's 3.
8. Snapshots in raw units (TGV paper units: divide u, v, w by V0; noted in the file).

## Entries (newest last)

### 16 Nov 15:43 -- CPU smoke 29370468 FAILED (two bugs, no science impact): t* labels with round-off
(0.010000000000000002) -> outputs labelled k/100 (TGV t* and KH t); the test read a wrong key before the rule-1
comparison. Fixed in dbff5a61. (HOLD by Sanaa until wp16 / wp16_fit / wp16_res finished.)
- Ek(0) = 0.12994 (paper units) checked by main: it is the exact value of OUR TGV IC (rho = p/(0.6 T), T = 1 +
  cos cos cos / 2, <rho> = 1.0363, 1/T heaviest where |u|^2 peaks); with rho = 1 the same field gives 0.125.
### 16 Nov 17:01 -- CPU smoke 29380094 (code dbff5a61): ALL PASS (rule 1: case.json / numerical_setup.json sha256
== the truth's run_info; same d and reconstruction; every truth-recorder product; bit-for-bit resume; exact labels)
### 16 Nov 17:35 -- dry job 29381255 (1 H200, no preallocation): rc 0
- 64^3 full run path: HT3 to t* = 0.5 (100 steps, 36 s incl. compile), HK3 to t = 0.2 (80 steps): checkpoint +
  exit 98 as designed.  t = 0: HT3 mach_max 0.361, rho 0.718-2.144, T 0.502-1.498; HK3 rho 0.25-1.0, T 1-4.
- Probes (3 warm-up steps discarded, 10 timed, every product once), H200:
  HT2 128^3 0.357 s/step, peak 7.54 GB; HK2 128^3 0.406 s/step, 7.54 GB;
  HT1 256^3 2.159 s/step, peak 59.23 GB; HK1 256^3 2.487 s/step, 59.29 GB.
- Walls (alone): HT1 10000 x 2.16 = 6.0 h (+ samples ~0.3 h); HK1 7000 x 2.49 = 4.8 h (+0.3 h) -> job A 2 segments
  of 4:45 (USR1 checkpoint + requeue; 1xH200 fallback REPRO_LANES=0 REPRO_SLOTS=1 if the requeue sits pending).
- Job B packing: L40S 46 GB; the 1.8x rule at the 7.54 GB peak needs 13.6 GB per 128^3 process -> 3 slots at
  fraction 0.295 (13.6 GB) each, in the order HT4, HK4, HT2, then HK2, HT3, HK3 as slots free. L40S 128^3 rate not
  measured on L40S (dry on H200); estimated ~1.0-1.5 s/step with 3 sharing (truth: 1.6-2.1 s with 7 sharing):
  HT4 24000 steps ~7-10 h (the makespan, 2 segments of 6 h), HK4 ~4-6 h, HT2 ~2-2.5 h, HK2 ~1-1.5 h, 64^3 minutes.
### 16 Nov 17:40 -- submitted: job A **29385642** (mit_preemptable, 2 H200, -c 16, 256G, 4:45, lanes HT1;HK1, slots 1,
fraction 0.9), job B **29385643** (mit_normal_gpu, 1 L40S, -c 16, 128G, 6:00, slots 3, fraction 0.295). Code dbff5a61.
Fallback line for A after a pending requeue:
  cd $C && sbatch -D $R/hermes_long/run -o $R/logs/%x.%j.log -J hl_A1 -p mit_preemptable --gres=gpu:h200:1 -N 1 -c 8
  --mem=128G --time=04:45:00 --export=ALL,REPRO_CODE=$C,REPRO_JOB=A,REPRO_LANES=0,REPRO_SLOTS=1 hermes_long/hl_job.slurm
### 16 Nov 20:35 -- job A preempted (not a failure): TERM trap -> both runs checkpointed (HT1 k = 954, t* 9.54,
step 4770; HK1 k = 345, t = 3.45, step 4830), exit 99, requeued; main set the limit to 2:00 (maintenance 17 Nov
00:00-21:00). HK1 healthy past t = 2.4 (t = 3.06: rho_min 0.378, p_min 0.394). Incident in docs/INCIDENT_LOG.md.
### 16 Nov 22:50 -- rule-2 overlap gap of HK1 reconciled (main's check): NOT a setup difference
- HK1 is compared with the 256^3 KH truth (split_big KH_N256_dtx1: tag KH_N256_dtx1, commit 4a180575, status ok,
  3264/3264 steps, UPWIND5, d 0.13150288086955494, dt_spin 7.246e-4 / dt_win 7.266e-4; ours 7.143e-4).
- At the EXACT common times (t = 0.2 k: multiples of both the truth sample spacing 6 dt_spin = 1/230 and our 0.01
  grid) the differences are 1e-11 .. 4e-6: t = 0.4: E_kin 4.4e-9, enstrophy 3.4e-9, eps_visc 3.7e-6; t = 0.8,
  1.2, 1.6: <= 2.5e-7. At t = 0: 0.  Same definitions (both are grid_study.make_diag: eps_visc = <mu (2 S:S - (2/3)
  theta^2)>, 2nd-order central, mu = 1e-6, no heat term) evaluated on our state.
- The maxima (E_kin 0.17 %, enstrophy 0.46 %, eps_visc 18.7 %) all sit at t = 0.16-0.45, where eps_visc has a spike
  of width < 0.02 (ours: 5.31e-5 at 0.16, 8.06e-5 at 0.17, 5.81e-5 at 0.18): linearly interpolating our 0.01-grid
  output to the truth's off-grid sample times (0.1739) cannot follow it. The metric, not the run, is at fault.
- HT2: <= 6.7e-6 at every listed time. HT1, HK2 not finished (no compare yet).
- Action for post (new file, before delivery): report rule 2 at the exact common times as the primary number,
  the interpolated maximum as secondary with its time.
### 17 Nov 13:35 -- HT4 segfault (rc -11, ~12:46, step ~19200) in job B; job B FAILED rc 5 with HK2, HK3, HK4, HT3
DONE. Resubmitted HT4 alone: 29448305 (L40S, 3:00, PYTHONFAULTHANDLER=1), resumes at k = 1476. Job A (HT1 saved at
k = 1910 on the 12:42 USR1) pending 50 min: cancelled, fallback 29448308 (1 H200, 1:30). DONE 6/8. Incident logged.
### 17 Nov 16:40 -- watchdog off for every further HERMES-long submission (main / sweep lane: both segfaults began
2-3 s after a 600 s all-thread faulthandler dump). New file hl_job_nowd.slurm (unset IL_FAULT_LOG IL_FAULT_EVERY,
PYTHONFAULTHANDLER=1); tree f46a11a2 (hl_run / hl_campaign byte-identical to dbff5a61). HT1 fallback 29448308
(pending 3 h) cancelled and replaced by **29467856** (1 H200, mit_preemptable, 1:30, watchdog off); HT1 resumes at
k = 1910 (step 9550).
### 17 Nov 20:21 -- HT1 DONE (fallback 29467856, node4301, 19 min, watchdog off); all 8 DONE; in-job post rc 0
### 17 Nov ~21:30 -- delivered: Downloads\hermes_long_20261117\ (144 files + INDEX/SHA256SUMS, 1.12 GB)
- Fetched file by file against the ORCD hash list (job 29482445); every delivered data file, REPORT.md and
  PROVENANCE.txt match it; SHA256SUMS checks on the laptop. The first fetch attempt was killed (laptop memory) after
  KH/HK3/steps.npz failed 3 tries; the resumed fetch got it on retry (sha matches ORCD).
- The 8 truth_spectra.npz (5.0 GB) stay on ORCD, listed with sha256 in post/ORCD_ONLY.txt.
- Rule 2 at the exact common times (hl_rule2_exact, post/rule2_*.csv): KH (5 common times each) max rel E_kin
  4.4e-9 / 2.0e-8 / 7.0e-7, enstrophy 5.5e-9 / 3.0e-8 / 2.5e-6, eps_visc 3.7e-6 / 5.1e-6 / 5.7e-6 (HK1 / HK2 / HK3).
  TGV: only t = 0 is common (truth and our times are incommensurate) -> interpolated values are the information:
  E_kin <= 3.7e-5, enstrophy <= 8.9e-6, eps_visc <= 4.9e-5.
- Caveat for the reader: the TGV "max eps_num" (0.0500 at t* = 0.75 on every grid) is the acoustic start-up
  transient of our TG case (T perturbed by 50 %, initial pressure not in acoustic balance), not the t* ~ 9 dissipation
  peak; the enstrophy maximum is at t* = 9.58 (256^3).
