# PATH REGISTRY — look here, never search

Standing instruction (Sanaa, 2026-08-06): **do not hunt for directories.**
Every location goes in this file; read it, use it, and add to it the
moment a new one is established. If something you need is not here, ask
for it rather than running `find` across the cluster.

---

## mseas (SGE)

| what | path |
|---|---|
| **DNS fields (fine, 2048²), all ensemble members** | `/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-simple-package-stable/src/qg/outputs/SGS_closure_ensemble_noreflection/` |
| project root | `/gdata/projects/ml_scope/Closure_modeling/QG-closure/` |
| working repo | `.../QG-closure/qg-sgs-closure/` |
| solver package | `.../QG-closure/qg-simple-package-stable/src/qg/` |
| venvs | `.../QG-closure/qg-env/`, `.../QG-closure/qg-env-piff/` |
| rollout pull/staging | `.../QG-closure/nn_rollout_pull/` |
| reports | `.../qg-sgs-closure/reports/` |

SGE rules: never `-q ibamd.q`, never `-l h_vmem=...G`. GPU jobs use
exactly `-q ibgpu.q -l gpu=1`.

## ORCD (Slurm)

| what | path |
|---|---|
| member data / rollout outputs | `/home/sanaamz/qg-data/SGS_closure_ensemble_noreflection/<MEMBER>/` |
| campaign code | `/home/sanaamz/qg-closure/ml_closure/` |
| checkpoints | `.../ml_closure/runs_piff/<run>/best.pt` (`nr_fpc_v4`, `nr_cape_v4`, `nr_sub_v4`) |
| slurm logs | `.../ml_closure/slurm_logs/` |
| venv | `~/qg-env-piff` (system `python3` has **no numpy**) |
| stdlib probes | `/home/sanaamz/{bandscan,coldiff,injfrac,check_utab}.py` |
| preflight gate | `.../ml_closure/preflight.py` |

Partition `mit_normal_gpu`, wall cap **6:00:00**, 2-GPU QOS cap per user.

**ACCESS (hard rule):** ORCD only via the mseas control socket — direct
ssh triggers fail2ban.
```
ssh mseas 'ssh -S ~/.ssh/cm-orcd sanaamz@orcd-login.mit.edu "<cmd>"'
```

## Members

`FPC-{const,sine,ramp,ou,telS-A}`, `FPCape-const`, `FPSub-sail_3900`,
`FPSub_3900`, `FPSub-sail`.

Per-member files: `config.yaml`, `U_of_t.npz`, `DATASET_MANIFEST.md`,
`DNS_LES_s8_specg_jac32_dl15.npz`, `SDF_s8_specg_jac32_dl15.npy`.
FPC-const additionally has `fine_ic_t45p09.npz` and `fine_chi_obs.npz`
(the lockstep rig requires both; other members need them extracted from
the mseas DNS above).

## Local (Windows)

| what | path |
|---|---|
| repo / worktree | `C:\Users\mouza\Downloads\qg-closure\tmp\wt-sgs` |
| rollout deliverables | `C:\Users\mouza\Downloads\rollout_new_results\` |
| a-priori deliverables | `C:\Users\mouza\Downloads\training_new_results\` |
| paper figures | `C:\Users\mouza\Downloads\Plots_for_paper*\` |
| training field plots | `C:\Users\mouza\Downloads\training_fields\` |

## Timing constants

| case | T_shed | dt | steps/period |
|---|---|---|---|
| FPC-const | 2.9724 | 2.5e-4 | 11,890 |
| FPCape-const | 6.3027 | 1.25e-4 | 50,422 |
| FPSub-sail_3900 | 9.3327 | 1.25e-4 | 74,662 |

Domain `L = 25.132741` (8π) for all; coarse grid 256², fine 2048²,
scale 8. `k_phys = 2π·k_idx/L = k_idx/4`.
