# TGV training cases: ARK3 / ARK4 / RK3 comparators (22 Dec 2026)

Status: **BUILT, TESTED, DEPLOYED. NOT SUBMITTED.** Sanaa approved the job on 22 Dec. It is submitted with the command at the end.

## What the job does

- **Cases.** All 15 training cases of `herm_hermes/configs/training/cases.yaml` (role train): the 10 `twod/tgv2d_*` and the 5 `threed/kappa0_tgv_*`. None had a comparator run before.
- **Same setup as HERM / HERMES.** Each case uses the same setup record (start state, h_RK3, window W), the same warmed smooth-flux start and the same reference as its training data. These come from the lab build roots on ORCD scratch:
  - `big1/tg2_A_train` (tree 46b248fe): the three k0p* 2-D cases.
  - `herm_step_probe/v2_A_1/build` (a52a2711), `v2_B_1/build` (5f12bcf4), `v2_D_2/build` (5ef72d52): the v2 cases.
  - The job copies each case's records into its own folder and checks them against the sha256 values in `plan.json`. The build roots are only read.
- **Window.** [t0_warm, t0_warm + W·h_RK3]. Here t0_warm = t0 + 48 h_RK3 (the smooth-flux warm-up), and W = round(0.81603005 / h_RK3).
- **Reference.** RK3 at h_RK3/4 from the warmed start. Its end state is `ref_work/reference/<label>/h4_<W>.npy`.
- **Error.** The relative L2 error against that reference at the window end, and the scheme-norm error beside it.
- **Reference floor.** The Richardson error estimate of the h/4 reference at T (extrapolated to T from the sub-window). All 15 self-convergence verdicts are PASS.
- **Launch path.** Every child runs through the case's own chain, the same launch its HERM runs had: `tg2_chain.py entry` for the big1 cases, `sp_v2_chain.py entry` with the v2 registry for the v2 cases. So the case set, the slab geometry and the conductivity law (ρ and constant laws wired for `--case`) are the ones HERM saw.

## Run order and S

S = h_ac / h_RK3 = λ_max(J) / λ_ac at the setup start (t0 = 1.2). These come from the setup record's `stiffness_start`: 40 power iterations, seed 7001. This is the same measurement as `lean_two_jobs/code/ljc.py` and `cs16/cs_case.py` (identical at 1995ba89 and at the deployed tree). Cases run stiffest first. The pool starts every task of a stiffer case before any task of a milder one.

| # | cases.yaml | lab label | build | S | W | h_RK3 | ref floor (rel L2) | ARK stop error | ARK3 / ARK4 N_start | est. process-h |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | tgv2d_k0p8 | TG2k0p8_64 | big1 | 183 | 11459 | 7.121e-05 | 1.37e-10 | 1e-09 | 7 / 4 | 3.20 |
| 2 | tgv2d_k0p317 | TG2k0p317_64 | big1 | 65.2 | 4078 | 2.001e-04 | 2.48e-10 | 1e-09 | 7 / 4 | 1.14 |
| 3 | tgv2d_k0p2 | TG2k0p2_64 | big1 | 40.4 | 2525 | 3.232e-04 | 1.23e-10 | 1e-09 | 7 / 4 | 0.71 |
| 4 | tgv2d_t3_D10_128 | TG2k1p7511em02_128 | v2_B_1 | 9.2 | 1209 | 6.749e-04 | 3.4e-11 | 1e-09 | 13 / 9 | 0.54 |
| 5 | kappa0_tgv_t3_D10 | TGVk2p5000em02_64 | v2_A_1 | 8.07 | 589 | 1.386e-03 | 2.22e-10 | 1e-09 | 8 / 5 | 0.66 |
| 6 | tgv2d_rho_D3_64 | TG2k1p0400em02r_64 | v2_A_1 | 3.13 | 204 | 4.008e-03 | 4.76e-09 | 1.43e-08 | 7 / 5 | 0.04 |
| 7 | kappa0_tgv_rho_D3 | TGVk7p1000em03r_64 | v2_A_1 | 3.01 | 226 | 3.612e-03 | 3.79e-09 | 1.14e-08 | 8 / 5 | 0.18 |
| 8 | tgv2d_rho_D3_256 | TG2k2p6000em03r_256 | v2_B_1 | 2.88 | 829 | 9.841e-04 | 2.23e-10 | 1e-09 | 29 / 19 | 0.70 |
| 9 | kappa0_tgv_const_D1 | TGVk1p9741em03c_64 | v2_A_1 | 1.92 | 148 | 5.518e-03 | 2.83e-08 | 8.48e-08 | 8 / 5 | 0.10 |
| 10 | tgv2d_rho_D1_64 | TG2k3p4667em03r_64 | v2_D_2 | 1.62 | 110 | 7.435e-03 | 5.91e-08 | 1.77e-07 | 7 / 5 | 0.02 |
| 11 | kappa0_tgv_t3_D0p1 | TGVk7p6043em05_64 | v2_A_1 | 1.61 | 128 | 6.372e-03 | 1.15e-07 | 3.44e-07 | 8 / 6 | 0.09 |
| 12 | tgv2d_const_D1_64 | TG2k3p0129em03c_64 | v2_D_2 | 1.60 | 109 | 7.495e-03 | 7.48e-08 | 2.24e-07 | 7 / 5 | 0.02 |
| 13 | kappa0_tgv_rho_D0p01 | TGVk2p4000em05r_64 | v2_A_1 | 1.59 | 127 | 6.443e-03 | 1.25e-07 | 3.76e-07 | 8 / 6 | 0.09 |
| 14 | tgv2d_t3_D0p1_64 | TG2k1p0651em04_64 | v2_A_1 | 1.17 | 84 | 9.751e-03 | 5.39e-07 | 1.62e-06 | 8 / 5 | 0.02 |
| 15 | tgv2d_rho_D0p01_64 | TG2k3p5000em05r_64 | v2_A_1 | 1.15 | 83 | 9.870e-03 | 5.86e-07 | 1.76e-06 | 8 / 5 | 0.02 |

All 15 cases are set up. None was dropped.

**Floor-limited cases (#6, #7, #9–#15).** Their reference floor is above 3e-10, so an error of 1e-9 cannot be measured there. The ARK walk stops at 3 × floor instead, and those rows are flagged `floor_limited` in the report.

## Ladders

**ARK3 and ARK4** (warm-started GMRES, cmp20's `VARIANT_NEW`; kind `arkladder` in `tc_cmp.py`):

1. **Start.**
   - dt = 10.2 h_ac (ARK3) or 15.7 h_ac (ARK4), with h_ac = 0.9 × 2.51 / λ_ac.
   - This is lk_job's ARK span, which puts the ARK coarse end in acoustic steps.
2. **Coarse walk to the stability edge.**
   - If the start is stable, go down by N/1.3 until a rung is not stable (at most 6 steps).
   - If the start is not stable, go up by ×1.3 until a rung is stable (at most 16 steps).
   - "Stable" uses foc's rule: the run completed with rel L2 ≤ 0.1.
   - The edge is bracketed to one ×1.3 step.
3. **Fine walk.**
   - Starts from the finest stable rung and continues until rel L2 ≤ max(1e-9, 3 × the reference floor).
   - Each next N comes from the measured local order of the last two rungs (factor clamped to ×1.3 to ×3).
   - At most 12 fine rungs, capped at cmp20's NCAP (6000 for ARK3, 4000 for ARK4).

**RK3** (cmp20_cmp's `explicit` kind, unchanged):

1. **Stability search** from N_first = W (dt = h_RK3 = 0.9 × the power-iteration edge).
   - Walk by /1.04 or ×1.04, then bisect until N_s / N_unstable ≤ 1.004 (at most 16 probes).
2. **Band:** N_s × 1.01 and × 1.03.
3. **Ladder:** N_s × 1.5 and × 2.25, while either norm is above 5e-10.

**Guards.**

- Only two stops are used:
  - ltj's finiteness guard (NaN / non-finite);
  - a ρ ≤ 0 or p ≤ 0 stop.
- These two are switched off, in memory only:
  - cmp20's 10× growth guard (the class that killed the paper-anchored TGV ARK runs; on the 2-D slab it also fires on the round-off z momentum);
  - `ark3.march`'s 1e6 × norm blow-up test (ARK4 uses the same march).
- `ark3.march` keeps its own non-finite and inadmissible (ρ/p) stops.
- No file on disk changes.

## Phases (`tc_job.py all`, resumable)

1. **stage** (CPU)
   - Copy each case's records into the job folder and check their sha against `plan.json`.
   - Check that the reference end state exists.
   - Write STAGED_SHA256.txt.
   - Check every case's wiring through its chain (`tc_cmp.py wirecheck`): guard replaced, label registered, v2 law wired.
2. **smoke** (GPU), one case per chain × dimension:
   - Cases: TG2k0p8_64, TG2k1p7511em02_128, TGVk2p5000em02_64.
   - 6-step dry run of RK3, ARK3 and ARK4. The guard must be live.
   - Memory peaks set the packing (cs9 rule).
3. **runs** (GPU pool): all 45 tasks, in S order, packed.
4. **tables** (GPU, alone): one V2 price table per case.
   - wp16's `wp_table` via `cmp20_table`, at every completed ARK rung, rcs V2 protocol, 5 sample states.
   - Each case has no alone-timed table yet, so every case gets one here.
5. **price** (CPU): `cmp20_price.py`, unchanged.
   - ARK: `wp_report.price_run` with the family fit at the run's own N and every solve at its own GMRES count (solve-inclusive lab rule).
   - RK3: `wp_report.price_other`.
   - 2-D state-length keys (5·N²·5) are added beside the 64³ ones, in memory.
6. **report** (CPU):
   - `errors_by_run.csv`: every run with case, S order, method, N, dt/h_RK3, dt/h_ac, completed, broke reason, stop reason, rel L2 and scheme-norm error, floor, floor-limited flag, cost, wall, peak, solves check.
   - `ark_walks.json`, `rk3_stability.json`, `runs_priced.csv`, `cost_at_targets.csv`, `pareto_fronts.csv`, `PRICE_CHECK.json`.
   - Full ledgers stay in every `N#####.json` plus `N#####_solves_k.csv`, so pricing can be redone.

## Code

- **Lab tree 3ab2ae40** (`3ab2ae40b347d773f8c2a2a9f0f81729902226bf`).
  - Branch `tgv-train-cmp-20261222`, pushed.
  - Made from the step-probe tip d9e75b82. This tip holds cmp20, lk_chain, tg2_chain, sp_v2_chain, wp16, foc and hfa. 4e9226de lacks big1_tgv2d and herm_step_probe.
  - Deployed as an overlay of `s5_trees/02060449`, an ancestor of d9e75b82 with no deletions.
  - Commits: 272f62bd (the folder), dd71a089 (exec bits), 3ab2ae40 (submit_tc.sh note).
  - The only new code is the folder `experiments/S5_3d/tgv_train_cmp_20261222/`: tc_plan.py, plan.json, tc_cmp.py, tc_job.py, tc_job.slurm, submit_tc.sh, test_tc.py, tc_code_files.txt.
  - No existing file is changed.
- **2-D route.** The paper-anchored 2-D comparator context (`pa_ark` / `pa_ctx`) cannot build the TG2 slab cases. lk_chain names cmp20 as its comparator path, so cmp20 through the tg2 / sp_v2 chains is the lab's 2-D route here. From paa it reuses the alone-timed price-table step and the stop rules.
- **Code stamp.** The first segment records the sha256 of every file in `tc_code_files.txt`, and later segments check them.
- **Deploy.**
  - `s5_trees/dd71a089` (the previous commit) is a PARTIAL deploy: the wrapper's default 90 s timeout cut the 67 MB upload. Its COMMIT.txt still names the base, so `submit_tc.sh` refuses it. Do not use it. Deleting it is left to Sanaa.
  - The deploy of 3ab2ae40 used the long-transfer form of the wrapper (`wsl -e env ORCD_TIMEOUT=1800 bash orcd_safe.sh`).
  - DEPLOY OK line: `DEPLOY OK /home/sanaamz/s5_trees/3ab2ae40`
  - DEPLOY CHECK line: `DEPLOY CHECK OK: s5_trees/3ab2ae40 is commit 3ab2ae40b347d773f8c2a2a9f0f81729902226bf`
  - Tree check on ORCD: COMMIT.txt = 3ab2ae40; the 2576-file manifest sha256 check passes; every tc_code_files.txt entry is present; submit_tc.sh is executable.

## Tests (laptop, one at a time, no simulation)

- `test_tc.py`: 15 tests OK. They run through the real modules:
  - cmp20_cmp (guard replaced);
  - ltj.Monitor (ρ/p stop; growth no stop; NaN still stops);
  - integrators.baseline.ark3 / ark4 march (1e6 blow-up off; non-finite and inadmissible kept);
  - wp_report (2-D price keys);
  - ARK walk on toy models (edge bracket, stop, cap, never stable);
  - plan == build(fetched records).
- `tc_cmp.py wirecheck` through the real chains (CPU, no jax): TG2k0p8_64 (tg2), TG2k1p0400em02r_64 (sp_v2 2-D, ρ law wired), TGVk1p9741em03c_64 (3-D, const law wired), TGVk2p5000em02_64 (3-D, T³). All OK. The lk_chain slab growth guard was replaced in the 2-D runs.
- Existing tests:
  - `cmp20/test_cmp20.py`: 12 passed.
  - `wp16/test_wp.py`: ALL OK.
  - `herm_step_probe/test_sp_v2.py --pure`: 16 passed.
- The job reruns `test_tc.py` under `env -i` before anything else.

## Runtime estimate and job settings

- **Model.** Per-step walls measured packed on the L40S:
  - 3-D: cmp20 run_2, TGVk0p8_64.
  - 2-D: the Lecoanet slab comparators, scaled to N × N × 5.
- **Steps.**
  - ARK: final rung from the 3-D TGV ARK accuracy rates.
  - RK3: about 9 probes, plus the band and the ladder.
- **Estimate.**
  - Process total: 7.5 h. Packed by 4: 1.9 h. Longest single task: 1.3 h (TG2k0p8 ARK3).
  - Price tables: about 5 h alone. This is a rough allowance of 20 min per case.
  - Wall: 7.4 h. With a 1.5 margin: **11.1 h**.
- **One segment.**
  - `--time=11:30:00`, with `--requeue` and USR1 600 s before the limit.
  - If the first segment runs out, the job requeues itself and resumes, skipping finished runs and phases.
- **Settings.**
  - Partition mit_normal_gpu, one L40S (`--gres=gpu:l40s:1`), 16 CPUs, 128G.
  - Job name "HERM campaign 2-D".
  - The 15-node exclude: node3006, node4207, node4203, node4106, node1319, node3509, node3402, node3511, node4200, node4204, node1600, node3205, node3505, node3512, node2433.
  - `--export=ALL`. OUT, S5_CODE_ROOT and TC_TREE are exported by the submit script. No commas in --export.
- **Output.** `/orcd/scratch/orcd/010/sanaamz/paper_anchored_herm/tgv_train_cmp_1`.
- **Submit script refusals.** `submit_tc.sh` refuses if OUT exists, if the tree stamp differs, or if 3 or more of our jobs are on mit_normal(_gpu).

## Submit command (NOT run)

```
MSYS_NO_PATHCONV=1 timeout 300 wsl -e bash /mnt/c/Users/mouza/.claude/orcd_safe.sh 'bash /home/sanaamz/s5_trees/3ab2ae40/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/tgv_train_cmp_20261222/submit_tc.sh 3ab2ae40b347d773f8c2a2a9f0f81729902226bf'
```

## Not recorded

- No per-step ledger for the comparators. The foc runners keep run totals plus every solve's GMRES count.
- Error at the window end only. There is no error history inside the window.
- No comparator end fields are saved. The reference end state is staged.
- RK4 is not run (not asked).
- HERM / HERMES rows are not rerun or repriced here. They stay in their build roots.
- The ARK stability edge is bracketed to one ×1.3 step, not bisected.
- The runtime estimate is a model. The smoke measures peaks, not walls. The price-table time per case is a guess.
- A completed run with a charged key that has no price gets cost None, and is listed in `report/PRICE_CHECK.json`.
