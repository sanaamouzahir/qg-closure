# PLAN (spec v4): the 3-D NN2 port of the 1-D g7 training, two GPU jobs

Status: code ready on branch `g7port-3d`. **Nothing submitted.**
Order (spec v4 §1c):
1. Laptop tests and the triple check (this round).
2. CPU smoke on ORCD: two CPU jobs, `g7port_smoke_cpu.slurm` with MODE=records and with MODE=probe.
3. Read the smoke, then fix n_dt per case (section 1.3). This is a code-constant change plus a restamp.
4. Submit **Job 1** (`g7port_job1_data.slurm`). Sanaa authorised this one GPU submission.
5. **Job 2** (`g7port_job2_train.slurm`) is prepared and NOT submitted.

All numbers are for 64³ grids. Values marked ≈ are estimates; every run writes the measured values into its meta.json.

---

## 1. Data (Job 1)

### 1.1 Equations, gas and numerics (identical in every case)
- **Equations.** Compressible Navier–Stokes with nonlinear heat conduction κ(T) = κ₀T³, solved by JAX-Fluids for the residual f(u).
  - State u = (ρ, ρu, ρv, ρw, E).
  - Ideal gas: γ = 5/3, R = 0.6, c_v = 0.9.
  - μ = 10⁻⁶ (Kelvin–Helmholtz, Taylor–Green, slab) or 2.1×10⁻⁷ (hot bump).
- **Domain.** Periodic [0,1]³, 64³ cells, dx = 1/64.
  - No heater or source term.
  - The four test cases (KHr_64, TGVL_64, H1_64, Q1a_64) are held out of every split.
- **Discretization.** The validated P3/P1 JAX-Fluids setups (upwind-5, positivity limiters, exact heat Jacobian L(u)). Only the initial condition and κ₀ change per point.
- **Diffusivity.** χ = κ(T)/(ρc_v).

### 1.2 Design: points by dimensionless numbers (space-filling)
- **Per family:** a 6-point Latin hypercube for train (one point in every bin of every design variable) plus 2 interior val points, at fractions (0.35, 0.6, 0.45) and (0.6, 0.4, 0.6) of each range.
- **Design variables:**
  - **Kelvin–Helmholtz:** ΔU ∈ [0.6, 1.4], layer width a ∈ [0.02, 0.04], Péclet number Pe = ΔU·a/χ(T = 4) ∈ [0.01, 0.3] (log), i.e. κ₀ = 0.9·ΔU·a/(4⁴·Pe).
  - **Taylor–Green:** V₀ ∈ [0.2, 0.5], Pe = V₀·L/χ(T = 1.5) ∈ [0.05, 1] (log), L = 1/(2π), i.e. κ₀ = 0.9·V₀·L/(1.5⁴·Pe).
  - **Slab:** Ts ∈ [0.7, 1.4], half-width w ∈ [0.035, 0.07], conduction ratio R ∈ [2, 100] (log). κ₀ = 0.9·R·w·√Ts/Ts³ (R = conduction rate over acoustic rate across the slab).
  - **Hot bump:** amplitude A ∈ [2, 10], width σ ∈ [0.05, 0.11], R ∈ [0.3, 300] (log). κ₀ = 0.9·R·σ·√T/T⁴, with T = 1 + A.
  - **Coverage:** this spans conduction-dominated (R ≫ 1, Pe ≪ 1) through balanced (R ≈ 1, Pe ≈ 0.3–1).
- **Time scale τ.**
  - Kelvin–Helmholtz: 1/ΔU.
  - Taylor–Green: 1/(2πV₀).
  - Slab: w²/χ_max.
  - Hot bump: σ²/χ_max.
- **End time (the whole run from t = 0).**
  - Kelvin–Helmholtz: 2τ.
  - Taylor–Green: 9.9τ.
  - Slab: 0.72/√Ts.
  - Hot bump: 10τ.
- **Three dt rungs per point.**
  - Flows and slab: dt = CFL·dx/max(|v| + c), with CFL ∈ {0.7, 1.0, 1.4}.
  - Hot bump: dt = min(f·τ, CFL·dx/max(|v| + c)), with (f, CFL) ∈ {(0.25, 0.7), (0.6, 1.0), (1.5, 1.4)}.
  - dt is then set to T_end/N so that the run lands exactly on T_end.
- The table below uses the initial-condition maxima: c = √T, χ = κ₀T⁴/0.9 (slab: κ₀Ts³/0.9).

| split | point | numbers | χ_max | τ | T_end | per rung r0 / r1 / r2: dt, steps, n_dt (provisional), stored | steps |
|---|---|---|---|---|---|---|---|
| train | HOT_A2.667_s0.095_k0.004832 | R 5.33 | 0.97 | 0.0093 | 0.093 | 2.32e-03, 40, 1, 38 / 5.47e-03, 17, 1, 15 / 1.16e-02, 8, 1, 6 | 65 |
| train | HOT_A4_s0.055_k0.009448 | R 53.3 | 6.56 | 0.000461 | 0.00461 | 1.15e-04, 40, 1, 38 / 2.71e-04, 17, 1, 15 / 6.59e-04, 7, 1, 5 | 64 |
| train | HOT_A5.333_s0.085_k0.002019 | R 16.9 | 3.61 | 0.002 | 0.02 | 5.01e-04, 40, 1, 38 / 1.18e-03, 17, 1, 15 / 2.86e-03, 7, 1, 5 | 64 |
| train | HOT_A6.667_s0.075_k9.126e-05 | R 1.69 | 0.35 | 0.0161 | 0.161 | 3.92e-03, 41, 1, 39 / 5.73e-03, 28, 1, 26 / 8.03e-03, 20, 1, 18 | 89 |
| train | HOT_A8_s0.065_k0.004513 | R 169 | 32.9 | 0.000128 | 0.00128 | 3.21e-05, 40, 1, 38 / 7.55e-05, 17, 1, 15 / 1.83e-04, 7, 1, 5 | 64 |
| train | HOT_A9.333_s0.105_k1.421e-05 | R 0.533 | 0.18 | 0.0612 | 0.612 | 3.40e-03, 180, 6, 31 / 4.86e-03, 126, 4, 32 / 6.80e-03, 90, 3, 30 | 396 |
| train | KH_dU0.6667_a0.02167_k0.0003962 | Pe 0.128, Mach 0.667 | 0.113 | 1.5 | 3 | 4.69e-03, 640, 21, 32 / 6.70e-03, 448, 15, 31 / 9.37e-03, 320, 11, 30 | 1408 |
| train | KH_dU0.8_a0.02833_k0.001096 | Pe 0.0727, Mach 0.8 | 0.312 | 1.25 | 2.5 | 4.55e-03, 549, 18, 32 / 6.51e-03, 384, 13, 31 / 9.12e-03, 274, 9, 32 | 1207 |
| train | KH_dU0.9333_a0.035_k0.004907 | Pe 0.0234, Mach 0.933 | 1.4 | 1.07 | 2.14 | 4.44e-03, 483, 16, 31 / 6.34e-03, 338, 11, 32 / 8.85e-03, 242, 8, 31 | 1063 |
| train | KH_dU1.067_a0.03833_k0.003485 | Pe 0.0413, Mach 1.07 | 0.991 | 0.938 | 1.88 | 4.32e-03, 434, 14, 32 / 6.17e-03, 304, 10, 32 / 8.64e-03, 217, 7, 32 | 955 |
| train | KH_dU1.2_a0.025_k0.0004668 | Pe 0.226, Mach 1.2 | 0.133 | 0.833 | 1.67 | 4.21e-03, 396, 13, 32 / 6.02e-03, 277, 9, 32 / 8.42e-03, 198, 6, 34 | 871 |
| train | KH_dU1.333_a0.03167_k0.01118 | Pe 0.0133, Mach 1.33 | 3.18 | 0.75 | 1.5 | 4.10e-03, 366, 12, 32 / 5.86e-03, 256, 8, 33 / 8.20e-03, 183, 6, 31 | 805 |
| train | SLABp_Ts0.7583_w0.03792_k0.6956 | R 10.2 | 0.337 | 0.00427 | 0.827 | 1.25e-02, 66, 2, 33 / 1.80e-02, 46, 1, 44 / 2.51e-02, 33, 1, 31 | 145 |
| train | SLABp_Ts0.875_w0.05542_k2.619 | R 37.6 | 1.95 | 0.00158 | 0.77 | 1.17e-02, 66, 2, 33 / 1.67e-02, 46, 1, 44 / 2.33e-02, 33, 1, 31 | 145 |
| train | SLABp_Ts0.9917_w0.04375_k0.2138 | R 5.32 | 0.232 | 0.00826 | 0.723 | 1.10e-02, 66, 2, 33 / 1.57e-02, 46, 1, 44 / 2.19e-02, 33, 1, 31 | 145 |
| train | SLABp_Ts1.108_w0.06125_k0.1181 | R 2.77 | 0.179 | 0.021 | 0.684 | 1.04e-02, 66, 2, 33 / 1.49e-02, 46, 1, 44 / 2.07e-02, 33, 1, 31 | 145 |
| train | SLABp_Ts1.225_w0.04958_k1.939 | R 72.2 | 3.96 | 0.000621 | 0.651 | 9.86e-03, 66, 2, 33 / 1.41e-02, 46, 1, 44 / 1.97e-02, 33, 1, 31 | 145 |
| train | SLABp_Ts1.342_w0.06708_k0.5673 | R 19.6 | 1.52 | 0.00296 | 0.622 | 9.42e-03, 66, 2, 33 / 1.35e-02, 46, 1, 44 / 1.88e-02, 33, 1, 31 | 145 |
| train | TGV_V00.225_k0.01346 | Pe 0.473, Mach 0.225 | 0.0757 | 0.707 | 7 | 7.55e-03, 928, 31, 31 / 1.08e-02, 650, 22, 31 / 1.51e-02, 464, 15, 32 | 2042 |
| train | TGV_V00.275_k0.04466 | Pe 0.174, Mach 0.275 | 0.251 | 0.579 | 5.73 | 7.29e-03, 786, 26, 32 / 1.04e-02, 550, 18, 32 / 1.46e-02, 393, 13, 31 | 1729 |
| train | TGV_V00.325_k0.0118 | Pe 0.779, Mach 0.325 | 0.0664 | 0.49 | 4.85 | 7.06e-03, 687, 23, 31 / 1.01e-02, 481, 16, 31 / 1.41e-02, 343, 11, 32 | 1511 |
| train | TGV_V00.375_k0.1003 | Pe 0.106, Mach 0.375 | 0.564 | 0.424 | 4.2 | 6.83e-03, 615, 20, 32 / 9.77e-03, 430, 14, 32 / 1.37e-02, 307, 10, 32 | 1352 |
| train | TGV_V00.425_k0.0419 | Pe 0.287, Mach 0.425 | 0.236 | 0.374 | 3.71 | 6.63e-03, 559, 19, 31 / 9.48e-03, 391, 13, 31 / 1.32e-02, 280, 9, 32 | 1230 |
| train | TGV_V00.475_k0.2094 | Pe 0.0642, Mach 0.475 | 1.18 | 0.335 | 3.32 | 6.44e-03, 515, 17, 32 / 9.19e-03, 361, 12, 31 / 1.29e-02, 258, 8, 33 | 1134 |
| val | HOT_A4.8_s0.086_k0.001106 | R 6.72 | 1.39 | 0.00532 | 0.0532 | 1.33e-03, 40, 1, 38 / 3.13e-03, 17, 1, 15 / 7.60e-03, 7, 1, 5 | 64 |
| val | HOT_A6.8_s0.074_k0.0009512 | R 18.9 | 3.91 | 0.0014 | 0.014 | 3.50e-04, 40, 1, 38 / 8.23e-04, 17, 1, 15 / 2.00e-03, 7, 1, 5 | 64 |
| val | KH_dU0.88_a0.032_k0.002143 | Pe 0.0462, Mach 0.88 | 0.609 | 1.14 | 2.27 | 4.48e-03, 507, 17, 31 / 6.40e-03, 355, 12, 31 / 8.95e-03, 254, 8, 33 | 1116 |
| val | KH_dU1.08_a0.028_k0.001381 | Pe 0.077, Mach 1.08 | 0.393 | 0.926 | 1.85 | 4.31e-03, 430, 14, 32 / 6.15e-03, 301, 10, 31 / 8.61e-03, 215, 7, 32 | 946 |
| val | SLABp_Ts0.945_w0.056_k0.6752 | R 11.6 | 0.633 | 0.00495 | 0.741 | 1.12e-02, 66, 2, 33 / 1.61e-02, 46, 1, 44 / 2.24e-02, 33, 1, 31 | 145 |
| val | SLABp_Ts1.12_w0.049_k0.6947 | R 20.9 | 1.08 | 0.00221 | 0.68 | 1.03e-02, 66, 2, 33 / 1.48e-02, 46, 1, 44 / 2.06e-02, 33, 1, 31 | 145 |
| val | TGV_V00.305_k0.0286 | Pe 0.302, Mach 0.305 | 0.161 | 0.522 | 5.17 | 7.15e-03, 723, 24, 31 / 1.02e-02, 506, 17, 31 / 1.43e-02, 361, 12, 31 | 1590 |
| val | TGV_V00.38_k0.06488 | Pe 0.166, Mach 0.38 | 0.365 | 0.419 | 4.15 | 6.82e-03, 608, 20, 32 / 9.73e-03, 426, 14, 32 / 1.36e-02, 304, 10, 32 | 1338 |

Totals per round: 96 runs (train 72, val 24); 22,327 steps (Kelvin–Helmholtz 8,371; Taylor–Green 11,926; slab 1,160; hot bump 870).

### 1.3 Sampling over time and n_dt
- **Whole run, no spin-up.** Every run goes from the initial condition at t = 0 to T_end. The ramp start (the 1-D start) is always stored.
- **Stored steps.** Every n_dt-th macro step is stored. Provisional: n_dt = round((N − 3)/30), about 30 stored steps per run.
- **The draw.** 18 records per run, stratified by thirds of [0, T_end]: 6 per third, drawn by the 1-D rule (one numpy generator, seed 0, walked over the runs in sorted order; the in-loop round continues its state). A third with too few candidates passes its shortfall to the others.
- **n_dt is FINAL only after the smoke (step 3).** The probe gives q_Φ, q_D, rejects and divergent passes per time third, at the largest dt of each family.
  - The rule I will apply: stored moments at least ≈ τ/10 apart where q changes slowly, and denser where the probe shows q or the reject rate changing (the start transient of the flows, the conduction front of the heat cases).
  - The justification will cite each case's τ and the probe's q-over-time numbers.

### 1.4 How each record is made (spec v4 §1c)
- **Recording rule = g7 (rule A).** The adopted 3-D g7 scheme as it runs in production records its own iterates:
  - gate q_Φ > 0.2, Φ-first, stop on D_k;
  - rejects: rate > 1, the 4th slow pass, the 60-pass cap;
  - retry from u_Q / u_H, then the sub-step fallback;
  - **the first step of a run** (and the first step after a sub-step fallback) is the 1-D g7 first step (ruling b, 27 Oct): one attempt from u_P with the rate fallback on. Any reject sends it straight to sub-steps, with no u_Q / u_H retry. The 3-D-only first-step allowance of 26 Oct is removed.
  - The targets are computed afterwards, separately, so the recorded trajectory never depends on them.
  - `--data-rule tight` (v3's tight passes) is kept only as an off switch.
- **Candidates** (every pass k ≤ 6, on stored steps):
  - every attempt of a three-step formula step at the original dt: the accepted one AND every rejected or superseded one, up to its reject, pass 0 included;
  - every pass of every one-step solve of the ramp start and of a sub-step fallback, flagged as a sub-step, with its own dt (`h`) and `parent_dt` = the run's macro dt (ruling f).
  - The sub-step records are saved for reporting and grouping only. They are NOT trained on (ruling f).
- **Flags on every record:**
  - kind (three-step or one-step) and sub_kind (ramp or fallback);
  - attempt (main, rational fallback, retry), accepted, step_fallback, reject reason;
  - placeholder;
  - ρ, q_Φ (capped and uncapped), q_D, the q fed to the net, Lfresh, net_on;
  - the g7 pass-log fields (|D|, |c|, bound, stop, rate tested, slow count);
  - and, once u* is known, e_k = |u_k − u*| and q_exact = |u_k + d_k − u*|/|u_k − u*|.
- **u\*** is the root of the record's own step equation, by Newton–Krylov to 10⁻¹² (1 + |u|), started from the predictor ONLY.
  - The three-step equation at the macro dt, G(u) = u − Φ_{L(u)}(u), uses the exact full Jacobian.
  - The one-step equation at the sub-step's dt uses its full Jacobian by central differences (error ≈ 10⁻¹⁰).
  - No retry from another start (ruling c).
  - The distance to the scheme's accepted state is saved as a check.
  - No root ⇒ the record is kept with has_target = 0 and NO target key. It is counted per case × dt.
- **x_N** = (I − Φ′(u_k))⁻¹d_k, with the same full Jacobian, by GMRES (Krylov budget 400) to 10⁻¹². A pass whose L was not formed at u_k has no x_N (flagged).
- **Both targets in every record:**
  - Picard: u* − u_k − d_k;
  - Newton: x_N − d_k.
  - The trainer picks one with `--variant`.
- **Shifted solves.** MG-GMRES to 10⁻¹² (S5_SOLVE_TOL set and asserted in the data code).

### 1.5 What is saved, the counts, the disk
- **Per record** `r_<i>.npz` (float64): u, u_n, d_k, d_{k−1}, κ, u*, x_N, plus every scalar above. ≈ 65 MB.
- **The step equations are NOT stored** (ruling e).
  - The full-Newton finite-difference check runs inside each run, on its first drawn three-step record, while the step equation is still in the spool.
  - The result is in meta `fdcheck`; the `data fdcheck` CLI collects them per split.
- **Per run:**
  - `candidates.json.gz`: the scalars of EVERY candidate, drawn or not; this is the pass trace incl. rejected attempts and sub-steps;
  - `steps.json.gz`: the scheme's per-step records (attempt logs, error estimates, solver residuals and iterations, timing);
  - `meta.json`: case, numbers, plan, counts by kind, per-third candidates and draws, divergent, no-root, NK and Newton statistics, counters, walls, code hash.
- **Counts per round:** ≤ 1,296 train + 432 val records, minus those with no root. v3 had 39,625 / 1,840 (out of loop).
- **Disk:**
  - Job 1 ≤ 96 × 18 × 65 MB ≈ **112 GB**.
  - Job 2's in-loop data: the same again per variant, ≈ 225 GB.
  - Total ≈ 340 GB.
  - Temporary spool ≈ 10 GB per run, deleted after its draw.
- **Paths:**
  - records: `/orcd/pool/005/sanaamz/S5_3d/g7port/v4/records/n2_v3_3d_base/{train,val}/<point>/<rung>/`;
  - in-loop records: `.../n2_v3_3d_<variant>_loop1/...`;
  - models: `.../v4/models/`.

### 1.6 Inputs, scale, target (unchanged from v3; identical for both variants except the target)
- **23 channels:**
  - d_k/s_d (5), d_{k−1}/s_d (5), (u_k − u_n)/s_u (5);
  - χ/max χ (1);
  - a_i/max a_i (3), the ruled velocity channel;
  - 4 standardised constants: log₁₀h, log₁₀ of the conduction CFL, log₁₀ of the acoustic CFL, log₁₀ max(q, 10⁻³).
- **Scale and targets.** s = max(q, 10⁻³)·max|d_k| per field. Picard y = (u* − u_k − d_k)/s; Newton y = (x_N − d_k)/s.
- **Left out of training:**
  - placeholder records (replacing v3's q ≥ 0.999 value filter);
  - records with no root;
  - non-finite records;
  - the sub-step records (ruling f: reporting and grouping only).
  - **Training uses the original-dt records only, rejected and divergent attempts included.** `--with-substeps` exists as an ablation switch and is off.
- **q = v3's recorded rate, unchanged.**
  - Pass 0: min(1, carried rate).
  - k > 0 without a net: the residual ratio |d_k|/|D_{k−1}|, uncapped, so a divergent pass has q > 1 (in its input channel and its scale s).
  - k > 0 with a net in the loop: the Φ-secant capped at 1.
  - The q actually fed to the g7 net (`q_in`), the uncapped q_Φ and q_D are saved alongside.

## 2. Training (Job 2)
- **Four trainings:**
  - n2_v3_3d_picard and n2_v3_3d_newton (out of loop, from the base records);
  - then n2_v3_3d_picard_loop1 and n2_v3_3d_newton_loop1 (base + that variant's in-loop records).
- **Network:** v3's dil2t in the ruled separable 3-D form.
  - 23 → 2 → 2 → 5 channels, dilations 1, 4, 8, width-3 kernels along each axis, circular padding, tanh on layers 1 and 2.
  - 540 MAC per cell, 549 parameters; the torch seed-0 init is stored and sha-checked.
- **Loss and optimizer:**
  - loss: weighted MSE, w = min(1, max(q, 10⁻²))/mean over the training records. The cap at 1 is a ruled departure from v3's max(q, 10⁻²) (ruling d): a divergent record weighs no more than a q = 1 record.
  - optimizer: Adam (lr 2×10⁻³, weight decay 10⁻⁶ coupled);
  - schedule: StepLR ×0.3 every 40 epochs; batch 32; 120 epochs; patience 40; best validation state kept; seed 0.
  - All as the deployed v3 command lines.
- **In-loop round:**
  - in-loop data under g7 with that variant's own trained out-of-loop net on every pass (sha-checked);
  - then training from a FRESH init (as v3); the warm-start switch exists and is off.
- **Memory:** the records are streamed from disk, so only the float32 channels are held. Out-of-loop ≈ 51 GB; in-loop ≈ 102 GB on a 192-GB node.
- **Validation tables** per split × case × dt × pass k × q band × kind (three/one) × accepted, with a q ≥ 1 band for divergent passes. Per cell: n, EV, ε median and max, a median, q median.
  - The out-of-loop net is also evaluated on the in-loop records.

## 3. Jobs, gates, cost
- **Job 1** (`g7port_job1_data.slurm`, mit_preemptable, 1 L40S, 8 cores, 192 GB, 24 h with self-requeue, node3006 excluded, 36 sha gates):
  - data for train and val;
  - gate `data check`: chain order, data rule, finite arrays, target keys only with a root, every point with target records, ≤ 5 % of accepted-attempt records without a root, x_N at 10⁻¹² on ≥ 90 %, d recomputed = d_k to 10⁻¹⁰;
  - then `report` (per case × dt) and `fdcheck` (collects the in-run full-Newton FD checks: one real record per val run).
- **Job 2** (`g7port_job2_train.slurm`, same resources):
  - refuses to start without Job 1's passed gate, which it re-checks;
  - then: training for both variants → validation → in-loop data for both → in-loop training → in-loop validation, each gated.
- **GPU-hours (≈, to be replaced by the smoke's measured per-step and per-target times):**

| job | part | GPU-h |
|---|---|---|
| 1 | 22,327 g7 steps × ≈ 1–1.5 s | ≈ 6–9 |
| 1 | u* (≤ 1,728 contexts × ≈ 20–40 s) | ≈ 10–19 |
| 1 | x_N (1,728 records × ≈ 15 s) | ≈ 7 |
| 1 | **total** | **≈ 23–35** (two 24-h allocations) |
| 2 | 4 trainings + 4 validations | ≈ 4 |
| 2 | in-loop data, 2 variants × Job 1 | ≈ 46–70 |
| 2 | **total** | **≈ 50–75** (three to four allocations) |

- **CPU smoke** (`g7port_smoke_cpu.slurm`, mit_normal, 16 cores, 64 GB, 6 h; two submissions):
  - **MODE=records:** the real Job-1 data step on one val point per family (hot bump, Kelvin–Helmholtz, slab, Taylor–Green), rung r0, 4 formula steps, every step stored, 3 drawn per run; then the data gate, the report and the in-run full-Newton FD check (one real 64³ record per run, 4 in all).
  - **MODE=probe:** the same four points at rung r2, the whole run from t = 0 (each case capped at 70 min of wall), the pass scalars of every step; this gives q over time for the n_dt decision.

## 4. Rulings of 27 Oct (applied) and what is still open
- (a) Redeploy approved, via the launcher, after these changes.
- (b) The first-step allowance is removed: the 1-D g7 first step.
- (c) No root retry.
- (d) Loss weight capped at 1.
- (e) No stored step equations.
- (f) Sub-step records are saved with their dt and `parent_dt`, and not trained on.
- **Placeholder vs v3's filter (for information).**
  - The flag drops only pass 0 before the first measured rate.
  - v3's q ≥ 0.999 filter also dropped real passes with a measured rate ≥ 0.999. Under v4 those are kept, and their weight is now capped at 1.
- **Open:** n_dt per case, after the smoke (section 1.3).
