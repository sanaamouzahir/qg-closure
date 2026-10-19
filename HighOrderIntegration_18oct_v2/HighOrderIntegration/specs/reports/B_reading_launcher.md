# Reading report — launcher, 2026-10-18
Paths below are relative to the repo root `<root>\HighOrderIntegration\` (the package is `HighOrderIntegration\HighOrderIntegration\`).
Environment used: laptop, Windows, Python 3.12.10, numpy 2.5.1, scipy 1.18.0. `HOI_ROOT=C:/Users/mouza/AppData/Local/Temp/hoi_launcher`
(short path, see discrepancy D1), `HOI_MODELS=<repo>/models` (read only), `PYTHONDONTWRITEBYTECODE=1`. Nothing written in the repo except this file.

tests: `python tests/run_tests.py` -> `37 passed in 872.18s (0:14:32)`
  (first run with HOI_MODELS wrongly pointed at an empty dir gave `4 failed, 33 passed` in test_regression.py, my env error, not a code fault; rerun with HOI_MODELS=<repo>/models is the 37 passed above)

B.2 one-run lines (`python -m HighOrderIntegration.benchmark.run one B "F5:M=64,S=5" <scheme> 16`, run from repo root):
```
{"label": "F5_lowmach_S5_tau0.05_w0.4_g1.4_kappa0.05T0.7_upw5_diff2_arith_Lexact__N64_Nt16_t0.5", "err": 1.008061504766515e-06, "cost": 1237.7466666666667, "nsteps": 13, "stable": true}   <- SANAA5-ML-clean
{"label": "F5_lowmach_S5_tau0.05_w0.4_g1.4_kappa0.05T0.7_upw5_diff2_arith_Lexact__N64_Nt16_t0.5", "err": 2.8102058341283623e-05, "cost": 460.0, "nsteps": 15, "stable": true}   <- ARK3
```
B.3 per-step counts of SANAA5-ML on F1 M=128 Nt=64.
  Invocation (benchmark.run, no script needed): `python -m HighOrderIntegration.benchmark.run one B "F1:M=128" SANAA5-ML 64`
  (label F1_heater_S50_tau0.05_w0.4_kappa1T3_diff2_arith_Lexact__N128_Nt64_t0.3; CSV in $HOI_ROOT/results/rows/B/ holds all counters). Note this is F1 default params (S=50, n_exp=3), registry entry `SANAA5-ML` (18 Oct production nets), `integrators/registry.py:31`.
  Whole run (Nt=64): nsteps=61, nf=172.7, nJ=157, nL=598, nS=282, nMAC=1,501,472, nnewton=85, npicard=76, nLrefresh=9, nrampsteps=9, nsubfb=0, nfail=0, err=2.44e-8, cost=2820.7 (file: results/rows/B/F1_..._Nt64_t0.3__SANAA5-ML.csv in HOI_ROOT).
  Whole-run per step (divide by nsteps=61): nf 2.83, nJ 2.57, nL 9.80, nS 4.62, nMAC 24,614; solves/step 4.62. This INCLUDES the ramp start (9 ramp steps) and the one first-step estimate, so it does NOT compare to 3.44.
  Steady-state (marginal) per step = (Nt=128 run minus Nt=64 run)/64 steps (Nt=128: nf 312.4, nJ 284, nL 977, nS 477, nMAC 3,100,960, nnewton 148, nsteps 125, cost 5084.98):
  nf = 2.18, nJ = 1.98, nL = 5.92, nS = 3.05, nMAC = 24,992 (= 195/pt at M=128), corrections/step = 0.98, cost = 35.4 f-eq/step.
  solves/step = 3.05 vs 3.44 (REVIEW §6: 1.10 x 3 + 3/32). Identity check: 0.984 x 3 + 3/32 = 3.047, matches the measured 3.046875 exactly. 3.44 is the heater T/64 figure of results/legacy_18oct/ml/ML_RESULTS.md:269 at 1.10 corrections/step; my case (F1 default, corr 0.98/step) gives fewer corrections, so 3.05 and 3.44 agree on the formula, differ only in corrections/step. Not a code discrepancy, but 3.44 is not reproduced on THIS setting.
B.3 stability scan (b) (`python theory/stability_scan_hem3.py`): x=-1.0: max|z| = 1.00737 ; x=-2.0: max|z| = 1.00000 (also x=-1.8: 1.00001, x=-1.5: 1.00057, x=-5.0: 1.00000). (b) is "Re s > 0 admitted, Re(x+s)<0", so >1 near the origin is the corrected, expected pocket (up to x ~ -1.8).
B.4 Theorem D''' domain (theory/SUM_STABILITY_PROOF.md:135): for E = E_{-1/32} (the order-4 two-step cubic member rhem2), EVERY complex z_L with Re z_L <= 0 and every z_N with Re(z_L+z_N) <= 0: both roots |zeta| <= 1, equality only at z_L+z_N = 0. Order-5 member: no such theorem because the degree-5 E gives locus coefficients cubic in x, not affine (SUM_STABILITY_PROOF.md:129), so the positive-real argument fails; only Theorem D' (real z_L <= 0) holds, and for complex z_L it is sum-stable only in a wedge |arg(-z_L)| <= 78 deg (violated from 79 deg, line 172); plus sup|P/E| = 1.127 at y=4.58 for locked E_5 (line 209).
B.5 leak audit line: `leak audit: train / val / test are disjoint (train:2890, val:24, T0:9, T1:26, T2:6, T3:6, T4:5, T5:36, T6:6, T7:3)` (`python -m HighOrderIntegration.ml.validation.leak_audit`). train settings/runs: `datasets count train` -> `train settings 2890 runs 14450 records on disk 0`; `count val` -> `val settings 24 runs 240 records on disk 0`.
  Test groups (settings/runs, from splits.test_settings + size): T0 9/120, T1 26/260, T2 6/60, T3 6/72, T4 5/50, T5 36/360, T6 6/60, T7 3/23 (T7 = adaptive tolerances, no records can be generated). Legacy: legacy_train_small 24/120, legacy_train_small2 54/270, legacy_burgers_small 10/50, legacy_val_clean 6/60, legacy_burgers_val 3/30.
  Train per M: 578 settings at each of 64,128,256,512,1024.

## Discrepancies / questions (file:line)
D1. Windows MAX_PATH: run labels are ~110 chars; with a long HOI_ROOT `write_row` fails with FileNotFoundError (ml/../io/records.py:23-25 via benchmark/protocols.py:94-95). Laptop only; irrelevant on ORCD Linux. Use a short HOI_ROOT on Windows.
D2. `paths.py`: `MODELS` defaults to `PKG_ROOT/models`, NOT `HOI_ROOT/models`. Setting only HOI_ROOT does not isolate (or relocate) models. On ORCD `models/` stays in the repo (matches orcd_generate.sbatch:11 comment), fine, but the train job writes into the repo checkout unless HOI_MODELS is set.
D3. `ml/training/datasets.py:28,31`: the failure message `err` is computed but NEVER written to meta.json (no `fail` key). AGENT_SPEC C.4 says to report the `fail` message from meta.json: not possible as coded. Also `qc` (datasets.py:88) only lists run labels, not reasons.
D4. `datasets.py:25`: a run whose meta.json exists is skipped, INCLUDING failed runs (finished=false). So resubmitting an array index does NOT retry failed runs; failed runs must have their folder (or meta.json) deleted first. Missing runs do retry (resumable per Nt).
D5. `datasets.py:84-92` `qc` crashes on T7 (ladder `('tol', ...)`: `run_label(eq, Nt='tol')`, and `size()` counts len-1). `generate_setting` returns [] for T7 (datasets.py:22). So `qc T7` is invalid; T7 has no records by design.
D6. Legacy-split label overlap with train/val (computed with splits.labels): train INTERSECT legacy_train_small = 120 labels, train INTERSECT legacy_train_small2 = 270, train INTERSECT legacy_burgers_small = 30, val INTERSECT legacy_val_clean = 20, val INTERSECT legacy_burgers_val = 10. `leak_audit.audit_on_disk` (ml/validation/leak_audit.py:21-37) keys only on folder name across ALL dirs under DATA and does not skip `legacy_*`; so once legacy data and train/val coexist in one DATA tree, `--on-disk` reports LEAK and (per Sanaa's ruling 4) orcd_train would exit non-zero. Also the definition-level `audit()` default list excludes legacy, so it hides this. Needs a decision: legacy splits in a separate HOI_DATA root, or skip `legacy_*` in audit_on_disk. (Also ~420 duplicate runs recomputed.)
D7. `scripts/orcd_train.sbatch:12`: runs `leak_audit` without `--on-disk`, has no D.5 acceptance gate, and does not accept the comma-separated `--train` splits (ruling 4 says it will be fixed).
D8. All three `scripts/orcd_*.sbatch` call bare `python3` and activate NO venv. ORCD system python3 is 3.6.8 (memory note orcd-wiener-lane-20260821) -> the job would fail on import. Need `source <venv>/bin/activate` (or PATH) in each script. No `module load` either.
D9. `scripts/orcd_benchmark.sbatch:7`: `--array=0-99%50` is hard-coded but the number of (setting x scheme) pairs varies per group (T5: 36 x schemes). It must be overridden per submission. The script also sets `-e`, runs a python heredoc payload (lesson L017: heredoc payloads bypass lint; low risk here, tested logic duplicates scripts/run_group.sh).
D10. Test-group generation: `orcd_generate.sbatch` accepts any SPLIT (T1, T2, T3, T5, T6, ... and legacy_*), but its `--array=0-2889%200` default is wrong for all of them; indices > size-1 would raise IndexError at `splits.settings(split)[i]`. Always pass `--array=0-<n-1>` on the command line (sizes above).
D11. Verification of A.2 claims not in my scope; no mismatch found in 37 tests.

## Role notes (launcher)

### sbatch inventory (scripts/*.sbatch, repo root)
| script | partition | cpus | mem | time | array | output | env passed |
|---|---|---|---|---|---|---|---|
| orcd_generate.sbatch | `<CPU_PARTITION>` (unfilled, line 3) | 1 | 4G (comment says 8G for M=1024) | 02:00:00 | `0-2889%200` | logs/data_%A_%a.out | SPLIT (default train) read via env, i.e. inherited by sbatch's default --export=ALL; array index -> `generate_index SPLIT $SLURM_ARRAY_TASK_ID`; HOI_ROOT default $SCRATCH/HighOrderIntegration; OMP/OPENBLAS/MKL threads=1 |
| orcd_benchmark.sbatch | `<CPU_PARTITION>` (line 3) | 1 | 8G | 12:00:00 | `0-99%50` | logs/bench_%A_%a.out | GROUP and SCHEMES via env (inherited); index selects (setting, scheme) pair |
| orcd_train.sbatch | `<GPU_PARTITION>` (line 3) | 8 | 64G | 06:00:00 | none | logs/train_%j.out | NAME via env (default v2); `--gres=gpu:1` |
All three: `cd "$SLURM_SUBMIT_DIR"` (so sbatch must be run from the repo root), `mkdir -p logs`, no venv activation (D8), no `--export` flag (relies on default ALL; make explicit or the env vars SPLIT/NAME/GROUP/SCHEMES can be lost if the cluster sets `--export=NONE`). SCRATCH must exist on ORCD (not verified; ask datacoder to check `echo $SCRATCH`).
Note on memory: dense L at M=1024 is 8 MB, ordinary dense LU; 4G is likely ample (measure with sacct MaxRSS in the pilot); T3 (M=2048, 4096) needs more memory/time (4096^2 doubles = 134 MB per matrix, several copies plus M^3 solves; per-step cost scales ~M^3 from 650 ms at 1024 -> ~40 s at 4096), so T3 needs overridden `--time`/`--mem`.

### Mapping array index -> M (for targeted resubmission)
Every `_grid` call emits M innermost over TRAIN_M = (64,128,256,512,1024) (splits.py:131-137), blocks are multiples of 5, so for split `train`: M = TRAIN_M[index % 5]; M=1024 <=> index % 5 == 4. The array stride syntax `--array=4-2889:5` therefore selects exactly the 578 M=1024 settings (use for `--mem=8G --time=...` if the pilot demands it; and `--array=0-2889:5`, `1-...:5` ... for the others). `val`: indices 0-11 are M=128, 12-23 are M=512 (splits.py:164).

### Expected stage-C submission sequence (once fields below are filled and the reviewer/datacoder clear it)
1. On ORCD login (read-only checks, no heavy Python): `sinfo -s`, `echo $SCRATCH`, venv path check. No JAX init on login node (memory note).
2. Pilot (datacoder-defined indices; M=128 and M=1024 per family): `SPLIT=train sbatch --array=<idx list> scripts/orcd_generate.sbatch` ; record job ids; `sacct -j <id> --format=JobID,State,Elapsed,MaxRSS,ExitCode`.
3. Val: `SPLIT=val sbatch --array=0-23 scripts/orcd_generate.sbatch`
4. Train, throttled: `SPLIT=train sbatch --array=0-2889%200 scripts/orcd_generate.sbatch` (add `--mem=8G` only if pilot MaxRSS > 3G; otherwise two submissions: `--array=4-2889:5%60 --mem=8G` for M=1024 and four stride arrays for the rest).
5. Legacy splits (D.5 input), each with its own array sized from the table: `SPLIT=legacy_train_small sbatch --array=0-23 ...` ; `legacy_train_small2 0-53` ; `legacy_burgers_small 0-9` ; `legacy_val_clean 0-5` ; `legacy_burgers_val 0-2`. Hold in a separate HOI_DATA root unless D6 is decided otherwise.
6. Test groups for evaluation (Sanaa ruling 2): `SPLIT=T1 --array=0-25`, `T2 0-5`, `T3 0-5` (big memory/time), `T5 0-35`, and T0 `0-8`, T4 `0-4`, T6 `0-5` if wanted; NOT T7 (no records). Inexact-L T6 is EXCLUDED from evaluation by ruling 2: do not submit T6.
7. After each array completes: `python -m HighOrderIntegration.ml.training.datasets qc <split>` (from the repo root, with the venv active; run it as a CPU job or on the login node as a short numpy-only task, not on login if heavy: it only stats meta.json files, cheap). Read `done / failed / missing` per (family, M) and the printed first 20 failed labels.
8. Resubmit logic: MISSING runs: find the owning setting indices (needs a helper that maps missing labels -> settings index; qc does not print indices -- ask trainer/datacoder to add `qc --indices`, I do not write code) and `sbatch --array=<idx list>`; the run skips finished Nt's. FAILED runs: they are skipped on resubmit (D4); do NOT delete silently (spec C.4: a failed run is a finding); report the labels, and only after a decision remove the folder and resubmit. Also check `sacct -S <date> -s F,TO,OOM,CA` for tasks killed by the 2 h limit (partially complete settings appear as missing Nt's in qc).
9. Leak audit on disk after generation: `python -m HighOrderIntegration.ml.validation.leak_audit --on-disk` (D6 decides whether legacy trees are in DATA).
10. Benchmarks later: `GROUP=T1 SCHEMES="SANAA5-ML-v2 ARK3 ..." sbatch --array=0-<npairs-1>%50 scripts/orcd_benchmark.sbatch` with npairs = settings(group) x schemes (D9).
11. Train (stage D): `NAME=v2 sbatch scripts/orcd_train.sbatch` only after datacoder's gated version.

### Fields I need filled first (blockers)
1. CPU partition name for orcd_generate / orcd_benchmark and GPU partition for orcd_train. Prior knowledge in the repo memory (NOT verified for this project, must be confirmed from `sinfo`): `mit_normal` (CPU, used in other lanes' scripts, e.g. Stable_implicit.../stage_m0.sh) and `mit_normal_gpu` with `--gres=gpu:1` (smoke_gpu.sbatch). Preemptable partitions must not be used for long cells (INCIDENT_LOG 25511110).
2. Venv path on ORCD for the "existing ORCD JAX venv" (ruling 3). Known candidates from memory notes: `~/Stable_implicit_ML_augmented_time_integration_scheme/env` (python 3.12, jax 0.11.2 + cuda13) -- but it is JAX-GPU, may lack scipy; the generator needs numpy+scipy only, CPU. Need the activation line to put in the three sbatch files (D8). The repo checkout path on ORCD (git clone via GitHub, code only; no scp of code) and `$SCRATCH` value.
3. Whether jax/optax and scipy are present in that venv (datacoder).
4. Repo clone location on ORCD (the `cd $SLURM_SUBMIT_DIR` convention means I must submit from it).

### Open risks
- Rule: never ssh ORCD directly (fail2ban); access path is Sanaa's WSL ControlMaster `orcdw` after her Duo auth (memory note orcd-wiener-lane-20260821); on Permission-denied STOP.
- This stage is laptop-only; none of the above was submitted or tested on Slurm.
- Dense-LU M=1024 jobs: ~3 min each by C.2; 578 of them at 200 concurrent is minutes of queue time, fine. T3 (M=4096) is the real long/heavy case.
- Failure info is not stored (D3); failures will be visible only as `finished: false` with no cause unless Slurm logs show it. Ask trainer to store `err` in meta.json.
- 14,450-run directory tree on scratch: many small folders; check file-count quota.
