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
2. Run `python tests/run_tests.py`. Expected: all pass (37 of v3 + the campaign tests of `tests/test_campaign.py`). Paste the last line.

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
  This rule counts records dropped INSIDE COMPLETED runs only (`clean()`, rejected steps), never empty runs.
- Empty runs (finished, 0 records; rulings R3 / R3b, 19 Oct) are judged per (family, $M$, $N_t$) by `qc`, which tables
  them, prints the full list and writes it to `<data root>/<split>.qc_empty.tsv` (exit 3 = STOP). Every empty run carries
  its reason in `meta.json` (`fail`; `qc` derives it from the counters for older metas). STOP on any empty run in F1/F2.
  At $N_t < 16$ (F3/F4/F6) a finer rung of the same setting must hold records. At $N_t \ge 16$ an empty run is allowed
  only in F3/F4 when every step was rejected in first-step mode (`nsubfb` = `nfirstest` = `nsteps`) and a finer rung
  holds records. The ramp and the rate test stay frozen (no deeper ramp, no looser rate test).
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

## E. The test campaign (after C and D): what gets run

Goal: the four figures of `specs/PLOT_CONVENTIONS_TEST.md` and their tables, on the test groups, for every scheme in
`registry.FIGURE_SET`, under the frozen protocol. Nothing here is trained on; the leak audit (`ml/validation/leak_audit.py
--on-disk`) must be green before the first ladder.

### E.1 Settings and resolutions
- Settings: T0 (the nine 18 Oct settings), T1 (interpolation), T2 (physics extrapolation), T4 (operator transfer),
  T5 (F5, equation transfer), T6 (inexact $L$), as defined in `ml/training/splits.py::test_settings()`. T3 is the
  resolution sweep below.
- Resolutions (decision 18 Oct 18:55): the conduction families F1, F2 at $M\in\{128,256,512,1024,2048,4096\}$ and F5
  at $M\in\{128,\dots,2048\}$; the Burgers families F3, F4 and F6 at $M\in\{128,\dots,1024\}$ with $\kappa_0$ FIXED
  (no rescaling with $\Delta x$). The sweep includes the small grids where SANAA loses: the crossing is the claim.
- Step ladders: `benchmark/run.py ladder <group> <spec> <scheme> 4 32768` — $N_t = 4\cdot2^k$ until the error floor
  $10^{-9}$ (after two stable rungs) or $N_t = 2^{15}$; the same ladder for every scheme. The ladder's bisection result
  ($\Delta t_{\max}$) is written to `results/limits/<group>/` and read by F-D.
- References: Radau at rtol $10^{-12}$ on the identical semi-discretisation (cached by the equation; at $M \ge 2048$
  compute them once per setting in a dedicated job and keep the cache on shared storage).
- Adaptive group T7 (`run.py adaptive`), extended to $M = 1024$: the schemes with an embedded estimate (SANAA5-ML,
  ARK3, ARK3-NI, ROS3P), tolerances $10^{-2}\dots10^{-9}$.

### E.2 Schemes
- `FIGURE_SET` = SANAA5-ML, ARK3, ARK3-NI, ETDRK4, EXPRB43, ROS3P, SDIRK3, BDF4, SSPRK3 — on every setting of E.1.
- ETDRK4 and EXPRB43 run on the full ladder since v5 (sparse $\varphi$-action; stencil Jacobian by comb probing on the local
  families, decision 19 Oct 14:46). EXPRB43 on F5 still forms the dense Jacobian ($n$ tangents, global coupling): there it
  stops at $M = 512$; say so in the caption.
- rHEM3 (exact components) and SANAA-ML (order 4) on T0 only, for the tables (not on the figures).
- ARK3-NI is the new comparator: ARS(3,4,3) with Newton on the full stiff term in every implicit stage (`competitors/
  imex.py::ARK3NI`). It has no $M$-dependent stability limit; it is solved by the same Newton–GMRES as SDIRK3 and BDF4
  (tolerance $10^{-9}$, preconditioner one conduction solve at the stage guess). Its cost is what that solve costs; do
  not give it a direct banded Newton that the other implicit schemes do not get.

### E.3 Groups and naming
- One results group per test group and resolution: `T0_M128`, `T3_M2048`, `T5_M256`, `T7_M1024`, … One CSV per run
  in `results/rows/<group>/` (frozen schema + the new columns `cost1d`, `sigma`, `spec`, `backend`).
- Back-end: `Banded` (default, `HOI_BACKEND=banded`). Rows are identical to the Krylov back-end's (tests); only the
  wall time and memory differ. Report the back-end in every table header.

### E.4 Stability campaign
- $\Delta t_{\max}$ per (scheme, setting, $M$) from the ladder's bisection (E.1), capped at $T/4$.
- $\sigma = \max_t 4\kappa_{\max}/\Delta x^2$ per (setting, $M$) — already in every row (`protocols.stiffness_number`).
- Linear stability regions from the coefficients: `benchmark/figures.py S <group>` (no runs; `stability_regions.py`).

### E.5 Orders of convergence
- Observed order per (scheme, setting, $M$) from the three finest stable ladder rungs; a table, never a plot.
  Report SANAA-5's order per $M$ (the reviewer's open item: order uniform in stiffness is unproven).

---

## F. Competitors, cost and the figures

### F.1 Cost
- Counted cost only, both currencies on every row and every table: `cost` ($C_5$: solve = 5 $f$, the 3-D price) and
  `cost1d` ($C_1$: solve = 1 $f$, the 1-D price). The ranking against ARK3 is insensitive to the price (it also does
  three solves per step); against ROS3P/BDF4/SDIRK3 it shrinks ≈ 1.5× under $C_1$. Say which currency a number is in.
- Wall time: `wall` is measured once per run, one core, banded back-end, and is reported BESIDE the counts, in the
  appendix figures and tables only. Never a dense-LU wall time; never a wall time alone.
- Start-up included (ramp protocol); the steady-state view (`cost.steady_rows`) is a table, not a figure.

### F.2 Figures (one command, nothing by hand)
- `python -m HighOrderIntegration.benchmark.figures all <group>` writes, to `results/figures/<group>/`: `F-S` (+
  `F-S_table.md`), `F-M_<setting>_<currency>`, `F-E_<setting>__N<M>_<currency>`, `F-D_<family>`, each with its PNG,
  PDF and companion CSV (every plotted number and the row file it came from). A figure without its CSV is not a
  deliverable. The conventions are enforced in the script (hues, line styles, math-only titles, legend = present
  schemes); do not restyle by hand. The approved samples are in `specs/sample_figures_mock.py` (mock data) and the
  conventions in `specs/PLOT_CONVENTIONS_TEST.md`.
- Main text: F-S; F-M for each T0 setting ($C_5$ and $C_1$); F-E for each T0 setting at $M = 128$ and at its largest
  $M$; F-D for F1, F2, F5. Everything else is the appendix set.

### F.3 Tables (`benchmark/compare.py <group>`, extended)
- Cost at target error per (setting, $M$, scheme), both currencies, `*` = stability-limited, cap stated.
- Steady-state cost, same layout. Observed orders (E.5). $\Delta t_{\max}$ and $\sigma$ per (setting, $M$).
- The F-S companion table: largest stable $|z_N|$ on the real and imaginary axes per $z_L$.

---

## G. Roles, schema, acceptance

### G.1 Roles
- Verifier: runs `python tests/run_tests.py` (expected: all pass; the campaign additions are `tests/test_campaign.py`),
  reproduces three T0 rows from the 18 Oct tables with the banded back-end, checks the leak audit on disk.
- Benchmarker: launches the ladders of E.1 as array jobs (`scripts/orcd_benchmark.sbatch`, one (setting, scheme) per
  task), then the limits, then `figures all` and `compare` per group.
- Writer: assembles `results/tables/<group>.md`, the figure set and `specs/reports/E_campaign.md` (template below).

### G.2 Acceptance criteria (a result enters a report only when all hold)
1. Every row file has `cost`, `cost1d`, `wall`, `sigma`, `spec`, `backend`, and `rejected_regime` set; no row is
   missing for a (setting, $M$, scheme) that the plan lists (missing EXPRB43 beyond $M = 512$ on F5 only is expected).
2. The ladder of every scheme reaches the floor $10^{-9}$ or $N_t = 2^{15}$; no "not reached" cell for a scheme that
   is stable somewhere on the ladder, except at the floor end.
3. Every figure has its companion CSV and every CSV row names its source row file.
4. The three T0 reproduction rows agree with the 18 Oct tables to the printed digits (error) and to 1 $f$-eq (cost).
5. The F-S consistency tests pass (`test_stability_function_matches_class`, the SANAA-5 characteristic polynomial).
6. No wall time appears without its counted cost beside it; no number without a path.

### G.3 Report template (`specs/reports/E_campaign.md`)
- Groups run, back-end, dates, the commit/zip version of the package.
- Per group: the four figures (paths), the tables (paths), the observed orders.
- Cost at equal error vs ARK3 and vs ARK3-NI at $10^{-3}, 10^{-6}, 10^{-8}$, both currencies, per setting and $M$ —
  with the crossing $M$ (where the ratio passes 1) stated where it exists.
- Where stability binds (F-D reading, per scheme and family), with $\sigma$ at the crossing.
- Anomalies: rejected-regime rows, failed runs (`nfail`), bisection disagreements with the ladder.
- Open items the campaign could not settle, with the reason.

### G.4 Still open (not blocking the campaign)
- (Closed 19 Oct, v5) Operator form of $L$ and the sparse $\varphi$-action: `equations/banded_operator.py`,
  `linear/banded.py`; no dense $n \times n$ array on the banded path; `tests/test_operator.py`.
- Order under the $L$-refresh policy (proof), tight-solve vs production stop rule for SANAA-5 on all nine settings,
  dimension-agnostic features, the literature review.
