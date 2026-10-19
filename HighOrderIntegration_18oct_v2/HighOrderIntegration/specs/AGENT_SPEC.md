# HighOrderIntegration — specification for the agent team

Version 1 (18 Oct 2026, Sanaa + Claude). Sections A–D are final for this round; E–G are the agreed outline and will be
detailed after the first data and training results. Every decision that changes a frozen file goes to `DECISIONS.md`.

---

## A. Why we are doing this

### A.1 The object
SANAA is a time-integration scheme for stiff, convection–diffusion-type PDE systems: a *rational Hermite exponential
multistep* formula in W-form. The stiff part of the right-hand side is represented by a linear operator $L$ (the Jacobian
of the diffusion terms, exact or approximate); the step is

$$E(hL)\,u_{n+1} = P(hL)\,u_n + h\sum_k EW_k(hL)\,N_k + h^2 EW_d(hL)\,\dot N_{n+1},\qquad N = f - Lu,$$

with a shared polynomial denominator $E$ (Padé-type, L-stable), so that one step costs one "action" of $E^{-1}$
(three shifted linear solves) per correction and nothing else that scales badly. Two members exist: order 4 (two-step,
`rhem2.py`, sum-stable on the whole left half-plane — Theorem D‴) and order 5 classical / 4 strict (three-step,
`rhem3.py`, the production member "SANAA-5"). Two tiny learned components replace the two most expensive actions of
the three-step member — the error estimate and the predictor — and nothing else: the formula, its order and its
stability are those of the numerical scheme. Full description: `theory/HEM3_NOTE.md`, `theory/RHEM2_DEPLOY_SPEC.md`,
and the code itself (`integrators/sanaa/`).

### A.2 The claim under test
On heat-dominated, low-Mach flows (nonlinear conduction, viscous convection, volumetric heating), SANAA-5-ML reaches a
given error at a lower counted cost than the standard choices — IMEX Runge–Kutta (ARK3), exponential integrators
(ETDRK4, EXPRB43), Rosenbrock (ROS3P), SDIRK3, BDF4 — and has no step-size limit from stability. In 1-D, on nine
settings, the 18 Oct study found: 1–5× over ARK3 at 128 cells, 3–21× on refined grids (ARK3's step is stability-bound and
halves with every grid doubling; SANAA's is accuracy-bound and flat), 3–40× over the others at tight tolerance; parity or
loss against ARK3 at loose tolerance on short transients and on the convection-dominated Burgers case. Per step in the
3-D cost currency SANAA-5-ML and ARK3 cost the same (25 vs 23 $f$-equivalents), so every ratio is a ratio of step counts.
Tables: `results/legacy_18oct/SUMMARY.md`.

### A.3 What the external review found (and we accepted)
`REVIEW_18OCT.md`. In short: the order statement must read "classical 5, strict 4"; the estimator normalisation in
the text was wrong by 120; the L-refresh policy was stated twice inconsistently; the order-5 stability certificate was
over-claimed (the corrected scan is `theory/stability_scan_hem3.py`); the validation set leaked into training (fixed:
`ml/training/splits.py` + `ml/validation/leak_audit.py`; results unchanged within 1 %); "on-policy" and "bracketed"
were over-claims; the novelty wording is too strong. None of it changed a number in the tables, but all of it changes
how we must work: membership defined in one place, audited; every claim tied to a test or a scan in the repo.

### A.4 Why a 1-D ensemble now
The group's decision: a fully self-consistent 1-D study first, then 3-D compressible Navier–Stokes in JAX-Fluids. The
1-D equations are chosen for the *properties* of the 3-D targets (Taylor–Green, weak/strong heater, Kelvin–Helmholtz,
no shocks): stiff nonlinear diffusion in $L$, non-stiff convection in the remainder, state-dependent transport
coefficients, forcing transients and free decay, growth-then-saturation, coupled fields with a global constraint,
resolution-driven stiffness, inexact $L$. The nets were trained on three families at one resolution; the ensemble
(six families, five resolutions, four transport laws, operator variants) is what turns "it works on the cases we built
it on" into a statement about the operator class, with every axis of generalisation tested separately (T0–T7).

### A.5 What success looks like for this round
- Data: every training and validation setting generated, QC clean, leak audit green.
- Training: JAX trainer reproduces the legacy nets on legacy data; new nets trained on the ensemble with a manifest.
- Evaluation: per-family / per-$N$ metrics on `val`, T1, T2, T3, T5, T6 — the first evidence of transfer across
  resolution, physics, equation and operator.
- A reading report per agent with the verification outputs (B.3) and any discrepancy found.

### A.6 Rules
- Integrators see the equation only through `f`, `L`, `jvp`. Never special-case a family inside a scheme.
- ML only inside `integrators/sanaa` and `ml/`. Competitors stay as they are.
- `benchmark/protocols.py`, the production entries of `integrators/registry.py` and the grids of `splits.py` are
  frozen: propose a change in `DECISIONS.md`, do not edit silently.
- Cost is counted ($f$-equivalents), never wall time; wall time is recorded beside it.
- No run of a test group is used for training, validation, early stopping or model selection. The audit must pass
  before any training job starts and its output is pasted in the training report.
- Every claim in a report points to a file in the repo (a row, a test, a scan). No number without a path.
- Absolute paths only through `paths.py` / `HOI_*` environment variables.

---

## B. Reading the material

Read in this order; each item says what to extract and what to run. Budget: half a day. Write the answers in
`specs/reports/B_reading_<agent>.md` (template at the end of this section).

### B.1 Orientation
1. `README.md`, `specs/HIERARCHY.md`, `specs/DECISIONS.md`, `specs/REVIEW_18OCT.md`.
2. Run `python tests/run_tests.py`. Expected: 37 passed. Paste the last line.

### B.2 The equations — `HighOrderIntegration/equations/`
- `base.py`: the contract (`f`, `L`, `jvp` by complex step, `ft`, `jac`, `u0`, `admissible`, `reference` = Radau rtol 1e-12, `label`).
- `operators.py`: stencils; the variants `diff2|diff4`, `upw5|cen4`, `arith|harm`, `Lexact|Lfrozen|Llagged`; `banded_jacobian`
  (complex-step colouring; the comb period must divide $M$ — this is why $M$ is a power of two).
- `conduction.py` (F1, F2), `burgers.py` (F3 with the Cole–Hopf reference for $n=0$, F4), `lowmach.py` (F5: read the
  docstring's derivation of the constraint; the state is $[T; p_0]$, the velocity is diagnostic), `advection.py` (F6).
- Extract: for each family, which term is in $L$ and which in the remainder; the admissibility condition; the role of
  `diffusivity(u)` (feeds the ML features and the records).
- Run: `python -m HighOrderIntegration.benchmark.run one B "F5:M=64,S=5" SANAA5-ML-clean 16` and the same with `ARK3`.
  Paste both JSON lines.

### B.3 The scheme — `HighOrderIntegration/integrators/`
- `base.py`: `Counters` (what is counted, `cost()`), `advance` (ramp start), `advance_adaptive`, the counted primitives.
- `sanaa/coefficients.py`: $E, P, EW_k$ of both members; `HEM3`, `ALPHA3`, `QUINTIC`, `PRED3_*`.
- `sanaa/rhem3.py` `_step_core` — read it twice. Identify: the predictor (`pmode`: rational / quintic / ml3), the guard
  and the fallback (`_PredFallback`), the corrections loop (functional iteration, the stop rule
  `rate·‖δ‖ ≤ θ e_prev` with θ = `E1` = 0.2, the L-refresh policy: $L_0 = J(u^P)$, $L \leftarrow J(u^{(k)})$ after every
  correction, at most 3 slow corrections then rejection), the embedded estimate at the accepted state (exact action
  or the MLP on `est_features`), the record written when `record` is a list.
- `sanaa/rhem2.py`: the production start (`_ramp_history`, `_one_step`, `_one_step_solve`), the substep fallback in
  `step` (a rejected macro step is redone by one-step-member halvings), the ML hooks of the order-4 member.
- `registry.py`: what `SANAA5-ML`, `SANAA5-ML-clean`, `rHEM3` (exact components: the data-generation scheme) mean.
- `competitors/`, `linear/solvers.py` (`KrylovRational.inv_op`: the partial-fraction action), `linear/multigrid.py`.
- Extract: the per-step operation count of `SANAA5-ML` from the counters of a run (`nf, nJ, nL, nS, nMAC`), and check
  it against the reconstruction in `REVIEW_18OCT.md` §6 (3.44 solves per step = 1.10 corrections × 3 + 3/32).
- Run: `python theory/stability_scan_hem3.py`. Paste the (b) line for x = −1.0 and x = −2.0.

### B.4 Theory — `theory/`
- `HEM3_NOTE.md` (order-5 member), `SUM_STABILITY_PROOF.md` §3–4b (Theorems D′, D‴: statement and domain),
  `RHEM2_DEPLOY_SPEC.md` §5–7, §14 (production configuration), `NOVELTY_POSITION.md` (read with §9 of the review in mind).
- Extract: the exact statement of Theorem D‴ (which $z_L$, which $z_N$); why the order-5 member has no such theorem.

### B.5 The ML — `HighOrderIntegration/ml/`
- `features.py`: `est_features` (9 features of $\alpha_3$; note it uses the order-4 filter for the spectral feature — a
  feature, not the estimate), `pred_channels3` / `quintic_u` (10 channels, the scale $s_Q$), `load_records`.
- `models.py`: numpy MLP / periodic conv, Adam, `train` (MSE, early stopping), MAC accounting, `save`/`load` format
  (`params` list + `meta` dict — the JAX trainer must write exactly this).
- `training/splits.py`: read every grid; `training/datasets.py` (records, `generate_index`, `qc`, `clean`);
  `training/train_estimator.py`, `train_predictor.py` (targets, losses, architectures); `validation/leak_audit.py`,
  `validation/evaluate.py`.
- Extract: the two targets and their scales; the record fields; why the predictor target is $O(1)$ in $h$.
- Run: `python -m HighOrderIntegration.ml.validation.leak_audit`; `python -m HighOrderIntegration.ml.training.datasets count train`.

### B.6 The benchmark — `HighOrderIntegration/benchmark/`, `io/`
- `protocols.py` (frozen rules), `cost.py` (`cost_at`, `steady_rows`), `run.py`, `compare.py`, `io/naming.py`,
  `io/records.py`.
- `results/legacy_18oct/SUMMARY.md`, `S_stiff.md`, `A_adaptive.md`, `ml/ML_RESULTS.md` §9–10: the numbers of A.2.

### B.7 Reading report template (`specs/reports/B_reading_<agent>.md`)
```
# Reading report — <agent>, <date>
tests: <last line of run_tests>
B.2 one-run lines: <two JSON lines>
B.3 per-step counts of SANAA5-ML on F1 M=128 Nt=64: nf, nJ, nL, nS, nMAC per step = ...; solves/step = ...
B.3 stability scan (b) x=-1.0: ..., x=-2.0: ...
B.4 Theorem D‴ domain: ...
B.5 leak audit line: ...; train settings/runs: ...
Discrepancies / questions (file:line): ...
```

---

## C. Generating the data on ORCD (CPU)

### C.1 What a run produces
One setting = one equation instance (family + parameters + $M$) and its step ladder. For every $N_t$ of the ladder the
exact-component scheme `rHEM3` (rational predictor, exact estimate — no nets) integrates with the ramp start and writes
one record per accepted step: `h, t, un, um, uq, fn, fm, fq, uP, u1, alpha, e_sharp, e_bound, kappa, upp, dx, ncorr`
(`io/records.py`) to `data/<split>/<family>/<run_label>/records.npz` + `meta.json` (params, counters, `finished`,
`nrecords`, wall). No reference solution is computed. A setting whose folder has `meta.json` is skipped (resumable).

### C.2 Before the first job
1. Confirm the grids. `splits.py` is PROPOSED. Print the sizes (`datasets count train`, `val`) and decide with Sanaa
   whether to keep $M \in \{64..1024\}$ × $n \in \{0, 0.7, 1, 3\}$ (2,890 settings, 14,450 runs) or trim. Record in `DECISIONS.md`.
2. Pilot: one setting per family at $M=128$ and one at $M=1024$ (`generate_index` on chosen indices). Measured on one
   core (18 Oct): 6 ms/step at $M=128$, 16 at 256, 76 at 512, 650 at 1024 (dense LU of the shifted systems — the
   $M^3$ term; the banded solver work package removes it). Whole-ensemble estimate: ≈ 25 CPU-hours (≈ 18 of them at
   $M=1024$), ≈ 650k records, ≈ 12–20 GB compressed. Report the pilot wall times.
3. Environment on ORCD: Python ≥ 3.10, `pip install -r requirements.txt` (numpy, scipy; matplotlib for figures),
   `export HOI_ROOT=$SCRATCH/HighOrderIntegration` (data and results on scratch; the repo and `models/` on home/project
   storage), `OMP_NUM_THREADS=1`. Fill the partition names in `scripts/orcd_*.sbatch` from `sinfo`.

### C.3 Jobs
- `SPLIT=val   sbatch --array=0-23   scripts/orcd_generate.sbatch` (24 settings, minutes)
- `SPLIT=train sbatch --array=0-2889%200 scripts/orcd_generate.sbatch` (one task per setting; `--mem=8G` for $M=1024$;
  2 h limit is ample: the longest setting is ≈ 3 min).
- Also generate the legacy splits (`legacy_train_small`, `legacy_train_small2`, `legacy_burgers_small`,
  `legacy_val_clean`, `legacy_burgers_val`) — they are the input of the JAX trainer's acceptance test (D.5).

### C.4 Quality control (before anything is trained)
- `python -m HighOrderIntegration.ml.training.datasets qc train` and `qc val`: finished / failed / missing per family
  and $M$; records per family. Missing → resubmit the array indices; failed → list them in the report with the
  `fail` message from `meta.json` (a failed run is a finding about the scheme, not noise: report it, do not drop it silently).
- Expected failure modes: non-contracting corrections at $N_t = 4, 6$ on the stiffest F3/F4 settings (rejected and
  redone by substeps: `nsubfb` in `counters`), inadmissible states ($u \le 0$) on steep fronts with `cen4`.
- Record sanity: `datasets.clean()` drops records whose $|u_{n+1}-u_n| > 10\,\max|u_n-u_{n-1}|$ or $|u| > 50$. Report how
  many it drops per family; more than 2 % in a family means a grid value is wrong — stop and report.
- Balance table: records per (family, $M$, $N_t$). The trainer subsamples to this table (D.3).
- `leak_audit` after generation, on the folders as well: no run label may exist under two splits
  (`find data -name meta.json | xargs -n1 basename`-style check — add it to `leak_audit.py` as `--on-disk`).

### C.5 Deliverable of stage C
`specs/reports/C_data_<date>.md`: grid decision, pilot timings, job ids, QC tables, dropped-record counts, failures,
storage used, the on-disk audit line.

---

## D. Training with JAX (GPU)

### D.1 Deliverables (code)
- `HighOrderIntegration/ml/models_jax.py`: the same two architectures as `models.py` — MLP 9→16→16→1 (tanh, linear
  output) and periodic 1-D conv 10→4→4→1 (kernel 3, tanh, tanh, linear; sizes `tiny2`, `tiny`, `small` as in
  `train_predictor.py`) — as `jnp` functions with parameter pytrees; Adam (optax or hand-written); periodic padding
  identical to `Conv1dP` (`_roll_stack`: output $o$ uses input shift $(r-o)$, $r=(k-1)/2$).
- `save` must produce the numpy format exactly: `pickle` of `{'params': [W1, b1, W2, b2, ...], 'meta': {...}}` with
  the same order and shapes as `models.py` (`Dense.W` is (in, out); `Conv1dP.W` is (cout, cin, k)); the numpy scheme
  loads it with no change. A round-trip test (`models_jax.save` → `models.Net.load` → identical forward pass on
  100 random inputs to 1e-6) is part of the deliverable.
- `ml/training/train_estimator_jax.py`, `train_predictor_jax.py`: same command line as the numpy scripts plus
  `--max-records K` (subsampling) and `--seed`; same manifest fields plus `framework: jax`, `subsample`, `balance`.
- `ml/training/datasets.py`: `iter_records(split, families, per_setting)` streaming loader (one folder at a time, never
  the whole split in memory), and `balanced_subsample(records, K)` with equal quota per (family, $M$, $N_t$) bucket,
  seeded.
- Features stay in numpy (`features.py` is the contract with the scheme); computed once per record on the CPU side of
  the loader, batched by $n$ (fields of different resolution do not mix in a batch).

### D.2 Targets and losses (unchanged from the numpy trainer)
- Estimator: $x$ = `est_features(alpha, h, kappa, dx, ewom=0.3)` standardised by (mu, sd) of the training set;
  $y = \log_{10}(e_{\text{sharp}}/e_{\text{bound}})$; loss MSE; at inference the output is clipped at 0 so $e \le e_{\text{bound}}$.
- Predictor: channels = `pred_channels3(...)`, target $(u_{n+1}-u_Q)/s_Q$ per cell; loss per-cell MSE.
- Optimiser: Adam lr $2\cdot10^{-3}$, ×0.3 after epoch 80, weight decay $10^{-6}$, batch 64 (MLP) / 32 fields (CNN),
  ≤ 400 epochs, early stopping on the `val` MSE (patience 40 / 50), best weights restored.

### D.3 Data policy
- Train on `train`, early-stop on `val`. Never a T-group.
- Subsample to $K \approx 10^5$ records with equal quota per (family, $M$, $N_t$) bucket (a bucket with fewer records
  contributes all it has). Rationale: < 500 parameters; coarse steps and high resolutions must not be swamped by the
  many fine-step records.
- Report the realised balance table with the model.

### D.4 Runs
1. Acceptance (D.5) on the legacy data: `--train legacy_train_small,legacy_train_small2,legacy_burgers_small --val legacy_val_clean,legacy_burgers_val`
   (extend the `--train/--val` arguments to accept comma-separated splits; the numpy scripts load one split each).
2. Ensemble: `NAME=v2 sbatch scripts/orcd_train.sbatch` → `models/estimator3_v2`, `models/predictor3_v2`.
3. Ablations (after 2, each a separate model name with a manifest): per-family training (does F3 data help F1?),
   no-$M$=1024 training (resolution transfer), $K = 3\cdot10^4$ vs $10^5$ vs all, `tiny2` vs `small` predictor.

### D.5 Acceptance tests (all must pass before a model is used in a benchmark)
1. Round-trip: weights saved by JAX load in `models.Net` and give the same forward pass (1e-6).
2. Legacy reproduction: on the legacy data the JAX trainer reaches estimator val rms log-error 0.079 ± 0.010 and
   predictor residual rms 0.045 ± 0.005 (the numpy clean-validation values, `models/*_clean/manifest.json`).
3. Regression: with the legacy-reproduced nets registered as `SANAA5-ML-jaxlegacy`, the T0 rows of
   `tests/test_regression.py` are within 5 % in error and cost of the `SANAA5-ML-clean` rows.
4. `leak_audit` (definition and on-disk) green; manifest complete (train/val splits, subsample, balance, metrics, seed, git hash).

### D.6 Evaluation of the ensemble nets
- `evaluate.py` on `val`, `T1`, `T2`, `T3`, `T5`, `T6` (records of those groups generated with `rHEM3` the same way as
  training data): per (family, $M$, $N_t$): estimator rms / max log-error; predictor median and max of
  $|u^{ML}-u_{n+1}| / |u^{rat}-u_{n+1}|$, and the plain quintic's ratio. The table that answers "does it transfer?".
- Then the benchmark ladders of T0–T3, T5, T6 with `SANAA5-ML-v2` vs the competitors (scripts/orcd_benchmark.sbatch)
  and `compare` tables — the cost-at-error view. (Section E details the groups and the competitor set.)

### D.7 Deliverable of stage D
`specs/reports/D_training_<date>.md`: acceptance outputs (1–4), balance tables, training curves (val MSE per epoch),
the evaluation table of D.6, model names and manifests, and the first `compare` tables.

---

## E–G. Outline (to be detailed after C and D)
- **E. The ensemble and the test groups.** Grids as in `splits.py` once confirmed; T0 regression, T1 interpolation,
  T2 physics extrapolation, T3 resolution, T4 operator, T5 equation (F5), T6 inexact L, T7 adaptive. Competitors on every
  group under the frozen protocol.
- **F. Competitors and cost.** The set `PRODUCTION` in `registry.py`; counted cost in both currencies; wall time beside it;
  the banded/operator form of $L$ before $M \ge 2048$.
- **G. Roles, schema, acceptance.** Reader/verifier, data generator, trainer, benchmarker, writer; one CSV per run; a
  result enters a report only with its path; the review's open work packages (order under L refresh, tight-solve vs
  production stop rule, dimension-agnostic features, literature review).
