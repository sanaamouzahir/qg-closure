# HighOrderIntegration

The 1-D, self-consistent test bed of the SANAA scheme (rational Hermite exponential multistep, W-form; order-4 two-step
member `rHEM2`, order-5 three-step member `rHEM3`, learned estimate and predictor) against ARK3, ETDRK4, EXPRB43, ROS3P,
SDIRK3, BDF4 and others, on an ensemble of 1-D equations chosen for the properties of the 3-D low-Mach cases
(nonlinear conduction, Burgers–conduction, bistable Burgers, low-Mach heated gas, advection by a decaying field).
Every integrator is applied to the same `Equation` interface (`f(u,t)`, `L(u)`, `jvp`), the JAX-Fluids principle.

State of 18 Oct 2026: the whole 18 Oct study (bench1d) is ported and reproduced to the digit (`tests/test_regression.py`);
the six families, the operator / transport-law / L-variant parameters, the run-label convention, the split definitions
with a leak audit, the data → train → evaluate → benchmark → table pipeline, and the corrected stability certificate are
in place. The ensemble grids in `ml/training/splits.py` are PROPOSED; data generation on the cluster starts once they are
confirmed (specs/DECISIONS.md).

## Layout
See `specs/HIERARCHY.md`. Package `HighOrderIntegration/`, data in `data/`, rows in `results/rows/<group>/`, trained nets in
`models/<name>/`, theory in `theory/`, tests in `tests/`, decisions in `specs/`.

## Quick start
```
pip install -r requirements.txt            # numpy, scipy, matplotlib (pytest optional)
python tests/run_tests.py                  # 37 tests: order conditions, stability scan, equations, regression rows, leak audit
python -m HighOrderIntegration.benchmark.run one    T0 "F1:M=128" SANAA5-ML 16      # one run -> results/rows/T0/<label>__SANAA5-ML.csv
python -m HighOrderIntegration.benchmark.run ladder T0 "F1:M=128" ARK3 4 1024       # a ladder
python -m HighOrderIntegration.benchmark.compare T0                                 # cost-at-error table -> results/tables/T0.md
python -m HighOrderIntegration.ml.validation.leak_audit                             # train / val / test disjoint?
python -m HighOrderIntegration.ml.training.datasets generate val --workers 8        # records of a split -> data/val/...
python -m HighOrderIntegration.ml.training.train_estimator estimator3_v2 --train train --val val
python -m HighOrderIntegration.ml.training.train_predictor predictor3_v2 --size small --train train --val val
python -m HighOrderIntegration.ml.validation.evaluate T1 --estimator estimator3_v2 --predictor predictor3_v2
python theory/stability_scan_hem3.py
```
Equation specs on the command line: `F1:M=256,S=50,kappa0=1,n_exp=3,diff=diff4,Lvar=frozen` (constructor keywords of the
family class; `F3:case=sindecay,n_exp=0,kappa0=0.2`, `F5:S=5`). Environment: `HOI_ROOT` (data/results root), `HOI_DATA`,
`HOI_MODELS`, `HOI_RESULTS`, `HOI_START` (ramp), `HOI_FLOOR` (1e-9).

### Generating records on ORCD (`scripts/orcd_generate.sbatch`)
Run from the repo root on the login node. The script is its own submitter: it prints the chunk plan of the split and submits
only what `CHUNK` names, in chunks of <= 400 array tasks (ORCD MaxSubmitJobs = 500 per user). It uses 8G for M = 1024 and
4G otherwise, partition `mit_normal`, the existing ORCD JAX venv (`VENV`, default `~/Stable_implicit_ML_augmented_time_integration_scheme/env`)
and `HOI_ROOT` (default `/home/sanaamz/scratch/HighOrderIntegration`; `$SCRATCH` is unset on ORCD).
```
SPLIT=train bash scripts/orcd_generate.sbatch            # plan only (train = 10 chunks)
SPLIT=train CHUNK=0 bash scripts/orcd_generate.sbatch    # submit chunk 0; the next one when it has drained
SPLIT=val CHUNK=all bash scripts/orcd_generate.sbatch    # 24 settings
SPLIT=T1 CHUNK=all bash scripts/orcd_generate.sbatch     # test-group records -> data/test/<group>/: T1 (26), T2 (6), T3 (6, M 2048/4096, 12 h), T5 (36), T6 (6, inexact L: evaluation only)
python -m HighOrderIntegration.ml.training.datasets qc train     # finished / failed / missing; empty runs per (family, M, Nt); exit 3 = R3 STOP, 4 = failed/missing/pending runs
python -m HighOrderIntegration.ml.validation.leak_audit --on-disk   # fails on overlap AND on a missing or empty data root
```
Test records are evaluation-only: every loader takes `role=` (default `train`); a training-side role touching data/test raises `TestDataAccess`; only `evaluate.py` (`role='eval'`) reads them.
Failed runs (meta `finished=false`, `fail` = the message) are rerun on resubmission (`--retry-failed`; `RETRY_FAILED=0` turns
it off). Legacy splits (`legacy_*`) are written under their own root `HOI_DATA_LEGACY` (default `$HOI_ROOT/data_legacy`).
They reuse train/val run labels by design, so keeping them out of `data/` keeps the strict on-disk audit meaningful.

## The families (equations/)
| | equation | role |
|---|---|---|
| F1 `Heater1D` | u_t = (κ(u)u_x)_x + S g(x)(1−e^{−t/τ}) | forcing transient, growing stiffness |
| F2 `HotSpot1D` | same, u0 = 1 + A g(x) | strong initial gradients, free decay |
| F3 `BurgersConduction1D` | u_t + (u²/2)_x = (ν(u)u_x)_x; smooth / steep / sin-decay | convection in the remainder; Taylor–Green analogue (Cole–Hopf reference for n = 0) |
| F4 `BistableBurgers1D` | + r(u−1)(u−a)(2−u) | Kelvin–Helmholtz analogue: growth in the remainder, saturation, fronts |
| F5 `LowMachHeatedGas1D` | (T, p0) with the low-Mach constraint, diagnostic velocity | the low-Mach heater; held out of training (T5) |
| F6 `Advection1D` | θ_t + (a θ)_x = (κ(θ)θ_x)_x, a = A sin x e^{−νt} | passive scalar in a decaying field; linear order check |

Parameters in every label: transport law `kappa<κ0>T<n>` (κ = κ0 uⁿ), diffusion stencil `diff2 | diff4`, face conductivity
`arith | harm`, split operator `Lexact | Lfrozen | Llagged`, convection `upw5 | cen4`.

## Models shipped
`estimator3_clean`, `predictor3_small_h3_clean` (recommended; leak-free validation), `estimator3`, `predictor3_small_h3`
(the 18 Oct production nets), `estimator_all`, `predictor2_tiny2_all` (order-4 member). Each has a `manifest.json`.
The registry's `SANAA5-ML` still points at the 18 Oct nets so that the regression tests reproduce the rows;
`SANAA5-ML-clean` uses the recommended ones. Switching the production entry is a logged decision.

## Known limits (work packages for the agents)
- ML features take the diffusivity field; the dimension-agnostic version (diag L, pointwise net) is not written.
- L is a dense matrix (1-D harness); M ≥ 2048 needs the banded/operator form.
- The nets were trained on the 18 Oct families only (M = 128, n = 3); the new ensemble is not generated yet.
- `hvp` (Hessian-vector product, Newton-mode ablations only) is not provided by the new equation classes.
