# ORCD (MIT Engaging) deployment — sgs closure pipeline

Migrated 2026-07-31 (Sanaa order: decouple the sgs track from mseas).

## Layout

```
$HOME/qg-closure                      repo, branch exp/sgs-closure
$HOME/qg-data/SGS_closure_ensemble/   10 members (FPC-*, FPCape-*): DNS_LES_s4.npz
                                      + DNS_LES_s4_gaussian_jonly_ylp75.npz
                                      + config.yaml + DATASET_MANIFEST.md + params
$HOME/qg-data/runs_piff_champions/    mseas v3 + gpres champion run dirs (md5-verified)
$HOME/qg-env-piff                     venv: torch/numpy/scipy/matplotlib/pyyaml/gpytorch
```

## Path portability

Confs are **byte-identical** to mseas (identical-inputs invariant). The
mseas-absolute `data.runs` paths are remapped at load time by
`dataset_piff.load_conf` when `QG_SGS_DATA_ROOT` is set and the path does not
exist locally. Every sbatch wrapper exports
`QG_SGS_DATA_ROOT=$HOME/qg-data/SGS_closure_ensemble`.

## Slurm mapping (SGE → ORCD)

| mseas | ORCD |
|---|---|
| `qsub -q ibgpu.q -l gpu=1` | `sbatch -p mit_normal_gpu --gres=gpu:1` (H200/H100/L40S) |
| `qsub -q all.q` (diagnostics; never-GPU ruling) | `sbatch -p mit_normal --gres=""` |
| `cnn_train_job.sh` | `scripts/orcd/cnn_train_orcd.sbatch` |
| `piff_tool_job.sh` | `scripts/orcd/tool_orcd.sbatch` |
| `sgs_ladder_autofire.sh` (crontab) | `scripts/orcd/orcd_ladder_autofire.sh` (idempotent one-shot; cron/scrontab or supervisor-driven over ssh) |
| pending_mail relay | `runs_piff/.ladder_state/notes/` + slurm `--mail-user` |

NaN policy rides in-process (train_cnn.py NAN_ABORT → exit 9).

## The ladder (2026-07-31 chain)

1. **v3r** blocks (600 ep) per geometry, base block `--init-ckpt-grow` from the
   mseas v3 champion, until <5%/block plateau (min 2 blocks).
2. On plateau: eval suite + `diag_transfer_budgets.py` (8 scalars + 8 co-spectra
   of true Π′, full + body/formation/rest).
3. **v3p (penalty)**: HELD until the budget-informed decision (energy and/or
   enstrophy transfer penalty; global vs per-region — pre-registered procedure)
   is written as train flags to `runs_piff/.ladder_state/penalty_flags_<g>`.
   Then blocks warm from the v3r champion to plateau + suite.
4. `ladder_check_v3e.py` v3p-vs-v3r gate → **gpres** on the v3p champion + eval.

## Bootstrap (already scripted)

```bash
bash scripts/orcd/orcd_env_setup.sh     # venv + champion placement + smoke
bash scripts/orcd/orcd_ladder_autofire.sh   # fires the next needed step, idempotent
```
