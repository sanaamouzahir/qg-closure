# S2 ORCD discovery — launcher, 2026-10-18 (read-only)
Access: `wsl.exe -e bash -c 'ssh orcdw ...'`; `ssh -O check orcdw` -> "Master running (pid=506)" (existing socket, no fresh login). Two bundled calls only, plus one 4-min srun on the CPU quicktest partition. No sbatch, nothing edited on ORCD. Login node was `login008`, user `sanaamz`.

## 1. Partitions (from `sinfo -o "%P %a %l %D %G %c %m"`)
| partition | max walltime | gres | notes |
|---|---|---|---|
| mit_normal (default, `*`) | 12:00:00 | none | CPU, 50 nodes, 64+ cpus, 360 GB+ |
| mit_normal_gpu | 6:00:00 | gpu:l40s:4 (53 nodes), gpu:h200:8 (13), gpu:h100:4 (1), gpu:b200:8 (2) | GPU |
| mit_quicktest | 00:15:00 | none | CPU, 26 nodes; used for the import probe |
| mit_preemptable | 2-00:00:00 | many GPU types + 373 CPU nodes | preemptable; INCIDENT_LOG says not for long cells |
- Use for this project: CPU data/benchmark = `mit_normal` (12 h, enough: orcd_generate asks 2 h, benchmark 12 h = the cap exactly); GPU training = `mit_normal_gpu` (6 h cap = orcd_train.sbatch's `--time=06:00:00`, exactly at the limit).
- GPU gres syntax: `--gres=gpu:1` (untyped) as in the existing lanes; a type can be pinned as `--gres=gpu:l40s:1`. No `--gpus` need.
- `scontrol show config`: MaxArraySize = 25000, MaxJobCount = 100000.
- `sacctmgr show assoc user=sanaamz`: account `mit_general`, qos `normal`, MaxSubmitJobs = 500, MaxJobs blank (unlimited). QOS `normal` carries no limits. **MaxSubmit 500 per user is the binding limit**: each array task counts as a submitted job, so `--array=0-2889%200` (2,890 tasks) is likely REJECTED at submission ("job violates accounting/QOS policy" / MaxSubmitJobs). Plan: submit the train split in chunks of <= ~450 pending+running tasks (e.g. 7 arrays of ~420 indices, each after the previous drains), or a stride array per M. Whether the 500 counts array tasks at once is the standard Slurm behaviour; datacoder/Sanaa please confirm before the big submission (cannot be tested without submitting).

## 2. $SCRATCH
Not set (`SCRATCH=[]` on the login node). `~/scratch` exists (/home/sanaamz/scratch) and holds other lanes' run folders (e.g. diagrerun_20260925, e2e_20260925, rt_*). `df -h /home/sanaamz/scratch` -> `nfs001.lb:/home 403T size, 290T used, 114T avail, 72%` (it is the same NFS as home, not a separate scratch filesystem; no per-user quota was queried). All three sbatch files use `${HOI_ROOT:-$SCRATCH/HighOrderIntegration}`: with SCRATCH unset this becomes `/HighOrderIntegration` and would fail. Fix needed: export HOI_ROOT explicitly (suggest `/home/sanaamz/scratch/HighOrderIntegration`) in the submit command or default to `$HOME/scratch` in the script (datacoder/trainer own those files).

## 3. JAX venv
`/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/env` (activate: `source .../env/bin/activate`). Python 3.12.12. Checked by a 4-min `srun -p mit_quicktest` (node1600, CPU, `JAX_PLATFORMS=cpu`, never on the login node):
numpy 2.5.3, scipy 1.18.1, jax 0.11.2 (+ jax-cuda13-plugin/pjrt 0.11.2, jaxlib 0.11.2), optax 0.2.8, flax 0.12.9, matplotlib 3.11.2, git 2.43.5. **pytest is NOT installed** (README says optional; `tests/run_tests.py` should be tried without it). The GPU backend was not exercised here (no GPU job); an earlier smoke job (23581165, L40S) passed per memory notes.
The generator/benchmark (numpy+scipy only) can use the same venv; no `module load` is needed. Other venvs exist but are torch-based (qg-env-wiener, qg-env-piff), not for this project.

## 4. Repos on ORCD (ls of known dirs only)
Home: Stable_implicit_ML_augmented_time_integration_scheme, archive, logs, ondemand, orcd, qg-closure, qg-closure-wiener, qg-data, qg-env-piff, qg-env-wiener, qg-simple-package-stable, scratch, scripts, tmp.
No HighOrderIntegration clone: `ls -d ~/HighOrderIntegration* ~/*/HighOrderIntegration` -> none. The code must arrive via GitHub only (memory rule; no scp/tar of code); the pending Sanaa item "git tracking of this folder" gates it. The folder is not in a git repo on the laptop yet (supervisor brief). Suggested clone target: `~/HighOrderIntegration` (repo root), data at `~/scratch/HighOrderIntegration`.

## Items the sbatch files must get (for owners)
1. Partition lines: `mit_normal` (CPU), `mit_normal_gpu` (GPU, `--gres=gpu:1`).
2. Venv activation line in all three: `source ~/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/activate` (D8 of B report).
3. HOI_ROOT default must not rely on $SCRATCH.
4. Array sizes: respect MaxSubmit 500 (chunked train submission).
5. Memory: `--mem` is required on Slurm (already present).

## Addendum — pytest install (Sanaa approved, 2026-10-18)
`<venv>/bin/python -m pip install --upgrade-strategy only-if-needed pytest` via `orcdw`. Installed pytest 9.1.1 + new deps pluggy 1.7.0, iniconfig 2.3.1. pip freeze before/after (kept at ~/tmp/freeze_{before,after}_pytest.txt on ORCD) differs only by those three added lines: no existing package changed. `import pytest` prints 9.1.1.
