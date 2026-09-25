# E1 — cost of the exact time-derivative rungs of the JAX-Fluids residual by AD

**What it measures** (full order: `spec/E1_SPEC.md`). A fourth-order linearly implicit integrator on top of the
JAX-Fluids residual f needs N^(m) = d^m/dt^m f(u(t)), m = 1..4. The directions come from the ODE itself
(u1 = f(u), u^(p) = N^(p-1)), via Faa di Bruno. E1 times each contraction on one GPU, relative to one f evaluation:
d1..d4 (nested `jax.jvp`), N2..N4, the full `ladder`, and `jet1..jet4` (`jax.experimental.jet`). It also times
d1..d4 with random directions. Compilation is excluded (one warm-up call, then 10 timed calls).

- Case: the JAX-Fluids HIT example, 3D periodic, double precision. Two numerics: `weno` (TGV numerics:
  WENO5-Z/HLLC, RK3) and `aldm` (HIT numerics: ALDM, RK3).
- Term sets: A convective only, B viscous + heat only, C all three.
- Grids: 128^3, 256^3, 512^3 (the rehearsal runs at 32^3). The state is advanced by 10 RK3 steps first.
- Correctness checks 0-5 (spec section 5): wrapper vs EULER step, d1 vs FD, d2 symmetry, jet vs nested, finiteness,
  jet convention on sin.
- OOM counts as a result: every planned row is written, with its status.

## Folder guide (layout of 2026-09-25; old paths in the root `PATH_MAP.md`)

```
E1_ad_rung_cost/
  README.md                this file
  spec/E1_SPEC.md          the order (section 6 updated 2026-09-25 to this layout, old paths kept as "was ...")
  code/                    everything that runs; cwd of every job script
    e1_wrapper.py          residual wrapper (pure function of interior conservatives). P1/P2 lanes import it from here:
                           do not rename it or change its API
    e1_ad.py, e1_checks.py AD routes (nested jvp, jet + patched rules) and correctness checks
    run_E1.py              one configuration -> <run>/tables/results_<tag>.json + <run>/configs/<tag>/
    merge_E1.py            <run>/tables/results_*.json -> <run>/tables/{results.csv, results.json, checks.json, env.json}
    audit_jet.py           CPU 16^3 audit -> results/audit/tables/audit.json
    E1.slurm, E1_rehearsal.slurm, E1_h200.slurm, E1_h200_preempt.slurm, E1_audit.slurm
    configs.txt (18 production lines), configs_rehearsal.txt (6), configs_rerun.txt (4), configs_h200.txt (1)
    deploy.sh              laptop -> ORCD code/ (+ copies the three base setups into setup/), sha256 both sides
    PROVENANCE.txt         git sha of the measurement source (L017)
  setup/                   case_hit.json (HIT_decay example), num_weno.json (TGV numerics), num_aldm.json (HIT numerics)
  debug/jet_min_rule/      jet min/max Taylor-rule debug (was debug_jet/): find_prim.py, jet_fixes.py, test_fix.py,
                           debug.slurm, find_prim.json, test_fix.json, logs/
  results/<run>/           one directory per run
    tables/                results_<numerics>_<set>_<grid>.json (raw, one per task), results.csv, results.json,
                           checks.json, env.json
    configs/<tag>/         case_setup.json, numerical_setup.json, state.npy (the advanced state)
    logs/                  the Slurm logs of that run
```

## Runs

| run (`results/<run>/`) | job id(s) | script, configs | GPU | content |
|---|---|---|---|---|
| `rehearsal` | 23591305 (tasks 1-4), 23592185 (tasks 1-6) | E1_rehearsal.slurm, configs_rehearsal.txt | L40S | weno/aldm x A/B/C at 32^3. `tables/results.csv` is a pre-e96f9b1 merge: no `directions` column, otherwise identical to a fresh merge (checked 2026-09-25, job 23885530; all rows ok, nothing mislabelled) |
| `production_23614136` | 23614136 (tasks 1-18) | E1.slurm, configs.txt | L40S | weno/aldm x A/B/C x 128/256/512. 16/18 tasks died at the then-unprotected state/direction build (see the run_E1.py docstring). Ran the source e03f9a6 (PROVENANCE.txt). `tables/results.csv` regenerated 2026-09-25 (job 23885530); the pre-e96f9b1 merge output that labelled the failed rows `missing` is kept as `tables/results_STALE_pre_e96f9b1.csv` (see the run's `README.md` on ORCD). |
| `rerun_l40s` | 23668246 (tasks 1-4) | E1.slurm, configs_rerun.txt | L40S | weno/aldm x A/C at 128^3, protected build; source e96f9b1 |
| `h200_preempt` | 23671534 (task 1, preempted once: `logs/*.preempt1.log`) | E1_h200_preempt.slurm, configs_h200.txt | H200 | weno C 128 |
| `h200` | none (never produced) | E1_h200.slurm, configs_h200.txt | H200 | default run dir of E1_h200.slurm |
| `audit` | 23588184, 23588361, 23589003, 23589073, 23590727 | E1_audit.slurm | CPU | `tables/audit.json` (16^3 audit), `logs/` |

The jet-rule debug jobs 23591841 and 23592210 live in `debug/jet_min_rule/logs/`.

## How to run (ORCD)

Slurm opens the `-o` log file before the script starts and does not create its directory. Create it first:
```
cd ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E1_ad_rung_cost/code
mkdir -p ../results/rehearsal/logs && sbatch E1_rehearsal.slurm
```
`E1.slurm` writes to `results/production_new/` by default. A rerun is a new run: it never writes into
`production_23614136`. Name it with `E1_RUN`, and pass a matching `-o`:
```
mkdir -p ../results/<run>/logs
sbatch -a 1-N -o ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E1_ad_rung_cost/results/<run>/logs/%x.%A_%a.log \
       --export=ALL,E1_CONFIGS=<configs file>,E1_RUN=<run> E1.slurm
```

## How to merge

`merge_E1.py` uses json + numpy only, so it is safe on the login node (it never imports jax).
```
cd ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E1_ad_rung_cost/code
../../../env/bin/python merge_E1.py --dir ../results/<run>                 # writes <run>/tables/results.csv, ... (OVERWRITES)
../../../env/bin/python merge_E1.py --dir ../results/<run> --out <tmpdir>  # writes elsewhere, e.g. to verify by diff
```
`--dir` is the run directory. The script reads `<run>/tables/results_*.json`, or `<run>/results_*.json` for an old
flat directory.

## Provenance note (L017)

The restructure edited path lines only in `run_E1.py`, `merge_E1.py`, `audit_jet.py`, `e1_checks.py` (docstring), the
job scripts, `deploy.sh` and the debug scripts. The measurement logic did not change. The file hashes therefore
differ from those printed in the logs of the jobs above. The sha in `PROVENANCE.txt` still names the source those
jobs ran; the restructure commit is the sha for any future run.
