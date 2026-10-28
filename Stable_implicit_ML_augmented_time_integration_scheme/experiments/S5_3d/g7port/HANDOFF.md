# HANDOFF: g7port (3-D NN2 = 1-D v3), spec v4 — commit, deploy, then submit the CPU SMOKE ONLY

## Where things are
- **Worktree:** `C:\Users\mouza\AppData\Local\Temp\claude\C--Users-mouza-Downloads-qg-closure-Stable-implicit-ML-augmented-time-integration-scheme\dee26a7a-e962-40bd-bc46-30a09a61cb0e\scratchpad\wt`
  - branch `g7port-3d`, off `2e5c65ee`;
  - `core.longpaths=true` is set;
  - short junction to its SI folder: `C:\Users\mouza\AppData\Local\Temp\g7p`.
- **Nothing is committed and nothing is pushed.** The commit is path-limited, from the worktree root, with `-c core.longpaths=true`. No co-author line, no "Generated with" line.

## Files to commit (all under `Stable_implicit_ML_augmented_time_integration_scheme/`)
Modified:
- `integrators/scheme/rhem3.py`, data-lane additions only, all record-only:
  - the g7-net dispatch;
  - the full Jacobian: `_dLv`, `pass_map_full`, `newton_increment_full`, `fixed_point_full_nk`;
  - the data-recorder hooks in `_passes`, `_step_1d`, `_passes_g7` and `_onestep_1d_solve`;
  - `_onestep_ops` (factored out unchanged), `onestep_full_ops`, `onestep_full_nk`, `onestep_newton_increment`;
  - the RULES_1D comment.

New:
- `ml3d/g7/__init__.py`, `features.py`, `models.py`, `data.py`, `train.py`, `validate.py`, `families.py`
- `ml3d/g7/init_dil2t_sep_c23_o5_seed0.npz` (sha256 `4528f34f…48c`) and `ml3d/g7/init_dil2t_c23_o5_d3_seed0.npz` (sha256 `78077e3c…7a4`). **`*.npz` is gitignored, so add both with `git add -f`.**
- `ml3d/g7/tests/test_g7port.py`, `ml3d/g7/tests/ref1d_torch.py`
- `experiments/S5_3d/g7port/PLAN.md`, `PORT_TABLE.md`, `LOG.md`, `HANDOFF.md`
- `experiments/S5_3d/g7port/job/g7port_stages.sh`, `g7port_job1_data.slurm`, `g7port_job2_train.slurm`, `g7port_smoke_cpu.slurm`, `g7_stamp.py`

Not to commit: `ref_1d_mseas/` (main tree; the coordinator decides).

After any edit to a gated file, run `python -B experiments/S5_3d/g7port/job/g7_stamp.py`, then `--check`. Last result: OK, 36 gates in each of the 3 slurms.

## ORCD submission NOW: the CPU smoke only (two jobs, one ssh call)
Prerequisites:
- the commit is deployed to the ORCD code tree (bytes + DEPLOY_COMMIT.txt, as usual);
- the 5-job cap is respected: these are 2 slots;
- at most one ORCD call per 30 min;
- nothing runs on the login node (dry runs only).

```
mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/run_smoke/log
cd <code tree>/experiments/S5_3d/g7port/job
DRYRUN=1 MODE=records bash g7port_smoke_cpu.slurm | tail -3      # login node: dry run only (no jax)
sbatch --export=ALL,S5_CODE_ROOT=<code tree>,MODE=records g7port_smoke_cpu.slurm
sbatch --export=ALL,S5_CODE_ROOT=<code tree>,MODE=probe   g7port_smoke_cpu.slurm
```
- Both jobs run on mit_normal (CPU) with 16 cores, 64 GB, 6 h, and node3006 excluded.
- **Pass condition, MODE=records:** the log ends `== smoke records rc=0`, and:
  - `run_smoke/records/json/check_val.json` has `"ok": true`;
  - `fdcheck_val.json` has `"ok": true` and `"n"` ≥ 1 (the in-run checks, one per run that drew a three-step record, ≤ 4: full operator vs FD ≤ 1e-6 and ≥ 10× better than frozen-L);
  - `report_val.json` covers 4 rows.
- **Pass condition, MODE=probe:** the log ends `== smoke probe rc=0`, and `run_smoke/probe/json/report_val.json` covers 4 rows with `q_unc_median_per_third` filled. A run may be `truncated_at` < T_end; that is by design (70-min cap per case).
- **Fetch back** (small): `run_smoke/<mode>/json/` (reports, check, fdcheck, per-run meta and the candidates / steps .json.gz) and the two logs. These go to the main tree `experiments/S5_3d/g7port/run_smoke/`.

## Afterwards (NOT now)
1. The code agent reads the smoke and fixes n_dt per case (families.py; restamp; PLAN §1.3 justified by τ and the probe's q over time).
2. Then submit **Job 1 only**: `sbatch --export=ALL,S5_CODE_ROOT=<code tree> g7port_job1_data.slurm` (GPU, mit_preemptable, 24 h, self-requeue). Sanaa authorised this one GPU submission.
3. **Job 2** (`g7port_job2_train.slurm`) is prepared; do NOT submit it.

## Checks (details in LOG.md §13–15)
- Laptop tests: 18 passed after rulings (b)–(f) (LOG.md §18).
- Job scripts: dry runs of Job 1, Job 2 and both smoke modes pass.
- Triple check (i) tests, (ii) line-by-line review, (iii) independent table: LOG.md §15, PASS after fixes; open points in PLAN §4.

## deploy.sh fix (27 Oct, after commit df02a0fa) — NOT committed, NOT deployed
The 190/192 deploy refused the two init .npz files ("REFUSE CR bytes"). Fixed in the worktree (working copy only):
- `experiments/S5_3d/deploy.sh`:
  - The CR check now skips an explicit binary allowlist (`*.npz`, `*.npy`, `*.pkl`, `*.pt`). Every file, binary or not, is still in the sha256 manifest and checked on both sides.
  - Also fixed a pre-existing hole found by the new test: Git Bash's `grep` reads files in text mode and drops the CR of a CRLF pair, so CRLF text files were never refused. Only bare CRs were caught, which is why the binary .npz files tripped it. CR bytes are now counted byte-exactly with `tr -dc '\r' | wc -c`.
- `experiments/S5_3d/code/test_deploy.py`: new `test_cr_check_binary_allowlist`, on a throwaway git repo.
  - .npz / .npy / .pkl / .pt files with CR bytes are accepted, with their exact sha256 in the manifest, and pass the simulated remote sha checks (WSL).
  - A CRLF .py file and a `.npz.txt` file are refused with exit 2.
  - The existing remote-half tests still pass (text and binary manifests, --dest, bad --dest).
- Dry run of the real payload at df02a0fa with the fixed script: rc 0, 191 files; `init_dil2t_sep_c23_o5_seed0.npz` 4528f34f…48c and `init_dil2t_c23_o5_d3_seed0.npz` 78077e3c…7a4 (the gated shas).
- To commit (path-limited): those two files. The redeploy waits for Sanaa's decision.

## Rulings (b)–(f) (27 Oct, late) — in the working copy, NOT committed
The same files are touched again, plus the two deploy files above. Commit path-limited:
- `integrators/scheme/rhem3.py`
- `ml3d/g7/data.py`, `ml3d/g7/train.py`
- `ml3d/g7/tests/test_g7port.py`
- `experiments/S5_3d/g7port/job/g7port_job1_data.slurm`, `g7port_job2_train.slurm`, `g7port_smoke_cpu.slurm` (restamped)
- `experiments/S5_3d/g7port/PLAN.md`, `PORT_TABLE.md`, `LOG.md`, `HANDOFF.md`
- `experiments/S5_3d/deploy.sh`, `experiments/S5_3d/code/test_deploy.py`

Then the approved redeploy (a), then the smoke submission above.

## GPU smoke (27 Oct, night): replaces the two pending CPU smokes — NOT committed, NOT deployed, NOT submitted
The CPU smokes 27070650 (records) and 27070651 (probe) sat pending on mit_normal for hours. Sanaa: cancel them, rerun on GPU.
- New `experiments/S5_3d/g7port/job/g7port_smoke_gpu.slurm`: the same payload, MODE switch, sha gates, output paths and pass conditions as the CPU file (kept unchanged).
  - Header: `mit_normal_gpu`, `--gres=gpu:l40s:1`, `--exclude=node3006`, `-c 8`, `--mem=192G` (as Job 1), `--time=06:00:00`, `-J g7port_smoke_gpu`.
  - Why not mit_preemptable (Job 1's partition): both modes fit mit_normal_gpu's 6-h limit (records ≤ 6 h even on CPU; probe 4 × 70 min = 4 h 40 + setup), and the smoke is not built to resume — a preemption would restart it from zero.
  - Env as Job 1: `unset JAX_PLATFORMS`, XLA deterministic flag, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `MEM_FRACTION=0.95`; GPU gate (exit 3 if JAX does not see a gpu) + `nvidia-smi` line in the log. No Python heredoc.
- `g7_stamp.py`: SLURMS now includes `g7port_smoke_gpu.slurm` (36 gates, identical to the CPU file).
- Checks: `bash -n` ok (both smoke files); `g7_stamp.py --check` rc 0; dry runs MODE=records and MODE=probe rc 0 (4 cases each, 36 gates).

### Launcher steps (in this order)
1. Path-limited commit, from the worktree root `C:\Users\mouza\AppData\Local\Temp\claude\C--Users-mouza-Downloads-qg-closure-Stable-implicit-ML-augmented-time-integration-scheme\dee26a7a-e962-40bd-bc46-30a09a61cb0e\scratchpad\wt`, with `-c core.longpaths=true`, no co-author / "Generated with" line. Files (under `Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/`):
   - `job/g7port_smoke_gpu.slurm` (new; keep its exec bit)
   - `job/g7_stamp.py`
   - `HANDOFF.md`, `LOG.md`
2. ORCD call 1 — check the cap, then cancel by ID only:
   ```
   squeue -u $USER -h | wc -l          # must leave room: after the cancel, +2 jobs must stay <= 5
   scancel 27070650 27070651
   ```
3. Redeploy: `experiments/S5_3d/deploy.sh --wt <worktree root above>` (pass `--wt` explicitly: the junction bug). Expect `DEPLOY OK`.
4. ORCD call 2 — both GPU smokes in one call (login node: dry run only):
   ```
   mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/run_smoke/log
   cd <code tree>/experiments/S5_3d/g7port/job
   DRYRUN=1 MODE=records bash g7port_smoke_gpu.slurm | tail -2
   sbatch --export=ALL,S5_CODE_ROOT=<code tree>,MODE=records g7port_smoke_gpu.slurm
   sbatch --export=ALL,S5_CODE_ROOT=<code tree>,MODE=probe   g7port_smoke_gpu.slurm
   ```
   Logs: `run_smoke/log/g7port_smoke_gpu.<jobid>.log`. Pass conditions and fetch-back: as for the CPU smoke above.

## Gate-payload fix (27 Oct, late night): GPU smokes 27081039 / 27081040 failed at the p3_cases.py gate — NOT committed, NOT deployed, NOT submitted
**This section supersedes the GPU-smoke launcher steps above.** The CPU-smoke cancel (step 2 above) is already done.

- **Why they failed:** the 9 gated files outside `integrators ml3d experiments/S5_3d` were never in the deploy payload:
  - `p3_cases.py`;
  - the 4 base-case setup pairs of the families.
- **Second defect:** the dry run skipped the gates. Full story: LOG.md §20.
- **Fix:**
  - `experiments/S5_3d/deploy_extra.txt` lists those files, and deploy.sh ships them;
  - deploy.sh refuses any default deploy in which a `chk $D/…` gate names an unshipped file;
  - dry runs now run every sha gate;
  - new machine check `code/test_deploy.py::test_gates_shipped`.

### Launcher steps (in this order)
1. **Path-limited commit**, from the worktree root `C:\Users\mouza\AppData\Local\Temp\claude\C--Users-mouza-Downloads-qg-closure-Stable-implicit-ML-augmented-time-integration-scheme\dee26a7a-e962-40bd-bc46-30a09a61cb0e\scratchpad\wt`. No co-author / "Generated with" line.
   ```
   S=Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d
   F="$S/deploy.sh $S/deploy_extra.txt $S/code/test_deploy.py $S/g7port/job/g7port_smoke_gpu.slurm $S/g7port/job/g7port_smoke_cpu.slurm $S/g7port/job/g7port_job1_data.slurm $S/g7port/job/g7port_job2_train.slurm $S/g7port/HANDOFF.md $S/g7port/LOG.md"
   git -c core.longpaths=true add -- $F
   git -c core.longpaths=true commit -m "S5 deploy: ship gated files outside the default paths (deploy_extra.txt: p3_cases.py + 4 base-case setups), refuse unshipped gates; g7port dry runs execute the sha gates; test_gates_shipped" -- $F
   ```
   - `deploy_extra.txt` is new, so `add` it first.
   - `g7port_smoke_gpu.slurm` also carries its staged exec bit (100755), which belongs in the commit.
2. **Laptop check at the new HEAD** (before any deploy):
   - Run `python -B <SI>/experiments/S5_3d/code/test_deploy.py`. Expect ALL PASS, and part (C) must now run (not SKIP): `deploy.sh --dry-run at HEAD …: exit 0; all 36 g7 gated files shipped with the gated sha256`.
   - Run it from a short path that is NOT the `g7p` junction, e.g. `subst Q: <worktree root>`, then `python -B Q:/Stable_…/experiments/S5_3d/code/test_deploy.py`, then `subst Q: /d`. Through the junction, deploy.sh's default `--wt` resolves outside the repo (the known junction bug), and the remote-half part fails with "not a git repository".
3. **Redeploy:**
   ```
   experiments/S5_3d/deploy.sh --wt <worktree root above>
   ```
   - Pass `--wt` explicitly (the junction bug).
   - Expect `== payload: 202 files under: integrators ml3d experiments/S5_3d (+ 9 from experiments/S5_3d/deploy_extra.txt)` and `DEPLOY OK 203 files`.
   - A `REFUSE gated but not shipped` line means stop and report.
   - The 9 extras are written into the ORCD main tree under `experiments/P3_physics_variety/…` and `experiments/P1_hotspots_thermal_wave/…`. These are exactly the committed bytes the gates expect. If a copy was already there with other bytes, it is overwritten (the gates would have refused it anyway).
4. **ORCD, one call:** verify, dry run (now runs all 36 gates), then submit both GPU smokes. Nothing runs on the login node except the dry run.
   ```
   T=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
   cd $T && head -1 DEPLOY_COMMIT.txt \
   && echo "68e5b4f9b31e3c741cc3a2bde6638c2b8d4308a9287ac8c906004b2d542a87f6  experiments/P3_physics_variety/shared_code/p3_cases.py" | sha256sum -c - \
   && ls -d experiments/E6_scheme_ml_free/code experiments/E17_tgv_linear_weights/code \
   && [ "$(squeue -u $USER -h | wc -l)" -le 3 ] \
   && mkdir -p $T/experiments/S5_3d/g7port/run_smoke/log \
   && cd $T/experiments/S5_3d/g7port/job \
   && DRYRUN=1 MODE=records S5_CODE_ROOT=$T bash g7port_smoke_gpu.slurm > $T/experiments/S5_3d/g7port/run_smoke/log/dry_gpu_records.txt 2>&1 \
   && [ "$(grep -c '== sha ok' $T/experiments/S5_3d/g7port/run_smoke/log/dry_gpu_records.txt)" = 36 ] \
   && sbatch --export=ALL,S5_CODE_ROOT=$T,MODE=records g7port_smoke_gpu.slurm \
   && sbatch --export=ALL,S5_CODE_ROOT=$T,MODE=probe   g7port_smoke_gpu.slurm \
   ; tail -3 $T/experiments/S5_3d/g7port/run_smoke/log/dry_gpu_records.txt
   ```
   - Expect: `commit <new sha>`, `p3_cases.py: OK`, the two E6 / E17 code dirs listed, a dry-run tail ending `== smoke records rc=0`, and two `Submitted batch job` lines.
   - The E6 / E17 dirs are imported by `ctx16` from `$MAIN/experiments`. They are not gated and not shipped; the 22–26 Oct S5 jobs used the same path.
   - Any failure in the `&&` chain submits nothing. Report the printed tail.
   - Logs: `run_smoke/log/g7port_smoke_gpu.<jobid>.log`. Each must show 36 `== sha ok` lines and then the GPU line. Pass conditions and fetch-back: as for the CPU smoke above.

### Checks done (laptop, LOG.md §20)
- `bash -n`: 4 slurms + stages + deploy.sh OK.
- `g7_stamp.py --check` rc 0.
- `test_deploy.py`: ALL PASS ((C) skips until the commit).
- Deploy dry run of the would-be commit: rc 0, 202 files (+9), 36/36 gates in the manifest at the gated sha.
- Dry runs (worktree): smoke gpu ×2 modes, smoke cpu ×2 modes, Job 1, Job 2 all rc 0, with 36 `sha ok` each.
- Negative dry runs on the efb3c465 payload: rc 4 at `p3_cases.py is missing (not deployed)`, the ORCD failure reproduced.

## Records-smoke fix (28 Oct, night): GPU smoke 27083624 failed — NOT committed, NOT deployed, NOT submitted
**This section supersedes all earlier launcher steps.** Full story: LOG.md §21.

- **What broke:**
  1. SLABp crashed in the in-run FD check. Its fixed-size white-noise perturbation made p and T negative in the cold region, and NaN reached GMRES.
  2. The crash was uncaught, so TGV then refused to run (chain order).
  3. The FD check compared the whole G. G is non-smooth on the real RHS (HLLC switches), so it could not tell full from frozen.
- **Verdict on item 3:** the full-Jacobian wiring is CORRECT; the old check was too coarse. The accurate check on real points at 16³:
  - It is L-part only, a Richardson FD.
  - HOT: e_L 2.8e-7. SLABp: 8.9e-9. The frozen operator scores 1.0 on the same quantity.
  - With dL switched off, the check fails (1.0).
  - Per Sanaa's ruling, it replaces the old check in the smoke pass condition.
- **Changed files:**
  - `ml3d/g7/data.py`, which is gated: restamped;
  - `ml3d/g7/tests/test_g7port.py`;
  - the 4 slurms (restamped sha lines only);
  - `HANDOFF.md`, `LOG.md`.
- **Tests:** 20 passed. Stamp `--check` rc 0. Dry runs of smoke gpu records and probe: rc 0, 36 `sha ok` each.

### Launcher steps (in this order)
1. **Path-limited commit**, from the worktree root `C:\Users\mouza\AppData\Local\Temp\claude\C--Users-mouza-Downloads-qg-closure-Stable-implicit-ML-augmented-time-integration-scheme\dee26a7a-e962-40bd-bc46-30a09a61cb0e\scratchpad\wt`. No co-author / "Generated with" line.
   ```
   S=Stable_implicit_ML_augmented_time_integration_scheme
   J=$S/experiments/S5_3d/g7port
   F="$S/ml3d/g7/data.py $S/ml3d/g7/tests/test_g7port.py $J/job/g7port_smoke_gpu.slurm $J/job/g7port_smoke_cpu.slurm $J/job/g7port_job1_data.slurm $J/job/g7port_job2_train.slurm $J/HANDOFF.md $J/LOG.md"
   git -c core.longpaths=true add -- $F
   git -c core.longpaths=true commit -m "g7port data: fd_one gates the dL/du part by a Richardson central FD with an admissible step (no NaN in the cold slab); a numerical failure in a target solve / FD check / the target stage is recorded, never crashes the run, the chain keeps its draw state; check lists failed runs; tests h (smoke 27083624)" -- $F
   ```
   - `g7port_smoke_gpu.slurm` carries a staged mode change (100755). Keep it.
2. **Redeploy:** `experiments/S5_3d/deploy.sh --wt <worktree root above>`. Expect `DEPLOY OK`, with data.py at its newly gated sha.
3. **ORCD, one call.** Nothing heavy on the login node, and no deletion: old results are MOVED aside.
   ```
   squeue -u $USER -h -o "%i %j %T"           # is probe 27083625 still running? cap: +1 job must stay <= 5
   P=/orcd/pool/005/sanaamz/S5_3d/g7port
   H=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/run_smoke
   mv $P/smoke_records $P/smoke_records_27083624
   mv $H/records $H/records_27083624
   cd <code tree>/experiments/S5_3d/g7port/job
   DRYRUN=1 MODE=records bash g7port_smoke_gpu.slurm | tail -2      # expect: == smoke records rc=0
   sbatch --export=ALL,S5_CODE_ROOT=<code tree>,MODE=records g7port_smoke_gpu.slurm
   ```
   - **Why move them:** the old records root holds HOT / KH runs whose meta carries the old FD check, and a chain stopped at SLABp. A resume would skip HOT and KH and keep their failing checks.
   - **Probe:** do NOT rerun it if 27083625 ends `== smoke probe rc=0` with 4 rows in `run_smoke/probe/json/report_val.json`. The fix does not touch the probe's code path.
   - **If the probe did not end rc=0:** move `$P/smoke_probe` and `$H/probe` aside the same way, and also submit `MODE=probe`. That is at most 2 smokes in the queue.
4. **Pass condition, MODE=records.** The log ends `== smoke records rc=0`, and:
   - `check_val.json`: `"ok": true`, and `failed_runs` is absent.
   - `fdcheck_val.json`: `"ok": true` and `"n"` ≥ 1. For every completed record:
     - `e_L` ≤ `tol_L` (1e-2);
     - `L_size` ≥ 1e-10;
     - `e_L_frozen` = 1 (the frozen operator misses the dL/du part entirely).
   - Also report `n_skipped`, `n_shrink`, `noise_L`, `full_vs_fd_rich` and `frozen_vs_fd_rich`. These are not gated: the whole-G FD is non-smooth on the real RHS.
   - `report_val.json` covers 4 rows.
   - If `e_L` fails with the reason "noise-limited", hand back to the code agent. Do NOT loosen the tolerance.
5. **Fetch back** (small): `run_smoke/records/json/` and the log, into the main tree `experiments/S5_3d/g7port/run_smoke/`. Then the code agent picks n_dt (OVERNIGHT_ORDERS chain).
