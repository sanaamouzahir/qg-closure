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
| SGE job logs | `.../qg-sgs-closure/ml_closure/logs/` |
| coarse no-closure, ruled j32 UNMASKED (companion record) | `<DNS root>/<MEMBER>/NR_ref_none/` |
| **coarse no-closure, j32 2/3-DEALIASED — PRIMARY reference** | `<DNS root>/<MEMBER>/NR_ref_none_jacdealias/` |
| coarse no-closure + Hou-Li filter | `<DNS root>/<MEMBER>/NR_ref_none_houli/` |
| NN arm (nr_fpc_v4) + Hou-Li, FPC-const | `<DNS root>/FPC-const/NR_ref_nn_houli/` |
| NN + Hou-Li + Pi withheld below k_phys 4 | `<DNS root>/FPC-const/NR_ref_nn_houli_kc4/` |
| Smagorinsky C_s sweep (3 periods) | `<DNS root>/FPC-const/NR_ref_smag_cs{0.10,0.15,0.20}/` |
| Smagorinsky a-priori verification | `<DNS root>/FPC-const/NR_smag_verify/smag_verify.json` |
| 3-way convention comparison | `<DNS root>/FPC-const/NR_ref_compare_FPC-const.json` |
| jac-dealias 3-period pilot (superseded) | `<DNS root>/<M>/NR_ref_none_jacdealias_pilot3p/` |
| NN assets copied from ORCD | `<DNS root>/FPC-const/{SDF_s8_specg_jac32_dl15.npy,DATASET_MANIFEST.md}`, ckpt `.../ml_closure/runs_piff/nr_fpc_v4/best.pt` |

Grid-scale-sink conventions (env flags on `nr_ref_job.sh` /
`nr_nn_job.sh`): `NR_DEALIAS_JAC=1` = 2/3 mask on j32; `NR_HOULI=1` =
Hou-Li `rho(k)=exp(-36 (|k|/128)^36)` on the coarse state after every
step (`houli.py`; never applied to fine/truth). Both default OFF, so the
unset path is bit-identical to the ruled convention. **Caveat: rho is a
PER-STEP factor, so its damping rate is `-ln(rho)/dt` and is therefore
dt-dependent** — at dt 2.5e-4, 18.8/t at 0.78·Nyq and 414/t at ring 109
(~47x and ~870x the molecular viscous rate there); members at
dt 1.25e-4 get twice those rates for the same rho.

Coarse reference outputs per member (`NR_ref_none*/`): `fields.npz`
(omega,u,v,psi every 5000 steps, f32, + t/step/U_inf/Z_valid/E_valid and
the masks), `progress.csv` (metric_row vs the stored truth frame),
`scalars.csv` (L018 guard scalars), `status.json` (NaN gate),
`meta.json` (t_start/T_shed/periods/hashes). Payload
`ml_closure/nr_ref_run.py`, job `ml_closure/nr_ref_job.sh`, deployed
commit in `ml_closure/DEPLOY_SHA`.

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

Enumerated from the mseas DNS root 2026-08-06. **Runnable coarse (have
config.yaml + U_of_t.npz + DNS_LES_s8_specg_jac32_dl15.npz), 13:**
`FPC-{const,ou,ramp,sine,telS-A}`,
`FPCape-{const,ou,ramp,sine,sine_Phalf,tel}`,
`FPSub-sail_3900`, `FPSub_3900`.

**Not runnable:** `FPC-const_10000`, `FPC-const_10000_4096` (no
DNS_LES product -> no coarse chi/IC), `FPSub-sail` (no `U_of_t.npz`;
its config points at the legacy `SGS_closure_ensemble` path).

`SDF_s8_specg_jac32_dl15.npy` and `DATASET_MANIFEST.md` exist on ORCD
only -- **no member on mseas has them** (they are needed for the NN arm /
`dataset_piff.RunData`, not for the no-closure reference).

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

`T_shed = D / (0.21 * qg.bc.inlet_velocity)`, D from the member's own
coarse `chi_obs` — reproduces the three constants above exactly. Per
family: FPC D=1.2484 (dt 2.5e-4; **FPC-telS-A dt 1.25e-4**), FPCape
D=2.6471 (dt 1.25e-4), FPSub-sail_3900 D=3.9197 / FPSub_3900 D=3.8439
(T_shed 9.1521, dt 1.25e-4). Developed-flow floors measured from the
family's constant-U member (valid-masked enstrophy reaching 0.8x its
long-run median): FPC 44.55, FPCape 18.0, FPSub-sail_3900 7.65,
FPSub_3900 5.40. DNS record ends: FPC-const 119.88, FPC-ramp 85.50,
FPCape-ou 90.00, FPCape-ramp 60.75, FPCape-tel 50.40, rest 119.70.

Domain `L = 25.132741` (8π) for all; coarse grid 256², fine 2048²,
scale 8. `k_phys = 2π·k_idx/L = k_idx/4`.
