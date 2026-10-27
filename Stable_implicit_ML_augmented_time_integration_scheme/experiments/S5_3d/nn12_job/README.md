# 3-D learned starting iterate (NN1) and learned pass correction (NN2) — one ORCD job (26 Oct 2026)

Orders: scratchpad `ORDERS_3D_NN1_NN2_JOB_20261026.md`; plans `PLAN_3D_NN1_20261026.md`, `PLAN_3D_NN2_20261026.md`
(Sanaa agreed with every recommendation, with the rulings in the orders). Step sizes are absolute dt (case time units).

## The scheme (every arm, identical rules)

Three-step order-5 scheme (Padé (2,3), W-form), L = the exact conduction Jacobian of the energy row formed at the
current iterate. Rules = the 1-D adopted rule set g7 (`integrators/scheme/rhem3.py`, option `rules='g7'`, `RULES_G7`):

1. Start of a step: rational predictor u_R (one E⁻¹ action) with the guard; NN1 arms: u⁰ = u_R + s·g (guard failure →
   u_R; a first-attempt rate above max(0.98, 2 crate_p) → one restart from u_R, as the 1-D free predictors).
2. Pass k: d_k = Φ(u_k) − u_k (L formed at u_k). Picard secant q_Φ = min(1, |d_k − d_{k−1} + D_{k−1}| / |D_{k−1}|)
   (pass 0: the carried secant; after a pass without the net: |d_k| / |D_{k−1}|).
3. Net only when q_Φ > 0.2. Without the net on a pass, the rate |d_k| / |D_{k−1}| is tested before the update. With the
   net: plain-Picard stop test first (F(q_Φ)|d_k| ≤ 0.1 e_prev → accept u_k + d_k, no net call), then D_k = d_k + c_k and
   the rate |D_k| / |D_{k−1}| tested after the net.
4. Rate test: rate > 1 rejects the attempt at once; 0.98 < rate ≤ 1 is a slow pass (no refresh recompute); the 4th slow
   pass of an attempt rejects.
5. Stop: F(q_D)|D_k| ≤ 0.1 e_prev, F(q) = q/(1−q), q_D = min(0.98, |D_k| / |D_{k−1}|) (pass 0: min(1, crate_p)); or the
   floor |D_k| ≤ 1e-9 (1 + |u_P|) after the net. crate_p ← max(0.3 crate_p, q_D at pass 1).
6. 60 passes → reject. Rejected attempt → retry from u_Q if |u_Q − u_H|_w ≤ (h³/120)|u_n|_w, else from the cubic Hermite
   u_H, operators built at that start (norm: the field-weighted scheme norm). A rejected retry → sub-steps
   h/16, h/16, h/8, h/4, h/2 (each halved on failure, depth ≤ 4).
7. 3-D only: the first step of a run (and after a sub-step fallback) has the same slow-pass allowance as every step
   (no immediate first-step rejection).
8. e_prev = the exact embedded estimate of the previous accepted step (no learned estimate).
9. Shifted solves: GMRES + one multigrid V-cycle, warm-started (kept, Sanaa 26 Oct), relative residual **1e-12 in every
   stage of this job** (data, targets, all arms, ARK3): a banded / direct conduction solve is not available at 64³, so
   the scheme's own solver at a tight tolerance is used everywhere (same back-end in data, targets and scheme).

## Nets

| net | inputs | output | architecture | target |
|---|---|---|---|---|
| NN1 (learned start) | 37 channels (u_R − u_n, u_Q − u_R, two state differences, h f_n and two f differences, each / s; local conduction and acoustic numbers) + 4 constants | g, u⁰ = u_R + s·g | 37 → 8 → 8 → 8 → 5, axis-separable 3-tap convolutions, dilations 1, 2, 4, 1, FiLM; 4,176 MAC/cell | (u* − u_R)/s, u* = the step's fixed point with L at the iterate, \|G\| ≤ 1e-12 (1 + \|u\|) |
| NN2 (pass correction) | 19 channels (d_k, d_{k−1}, u_k − u_n per field, κ/(ρc_v), \|v_i\| + c per direction) + 5 constants | c_k / s, s = max(q,1e-3) max\|d_k\| | 19 → 4 → 4 → 4 → 5, separable, dilations 1, 2, 4, 8 (receptive field 31); 1,152 MAC/cell | exact c* = u* − Φ(u_k) (the Newton-type correction); ablation: the linearised Newton increment (I − Φ′)⁻¹Φ′ d_k |

Excluded inputs and why: plans section 2.2 / 2.3 (higher derivatives, absolute states, position, raw dt); the viscous
number of the plans is dropped (the case context does not expose μ; it is constant per case and acts through f).

Data (no new trajectories): the step history comes from the stored RK3 reference states at spacing dt = M h_RK3 (integer
M); u* is solved tight from u_R (Picard, then Newton–Krylov when Picard contracts slower than 0.7). NN2 records: chains
from the predictor error and an error library (scaled, low-pass, high-pass, random smooth), next point Φ(u) + ρ c*,
ρ ~ U(0, 1.25); the in-loop round adds every pass of scheme runs with the offline net in the loop (paired with each
step's tight u*).

Splits: train = Kelvin–Helmholtz variant, slab with pressure, hot bump; val = Taylor–Green variant; test (never trained
or validated on) = Kelvin–Helmholtz, Taylor–Green, strong heater, weak heater. No heater variant has stored references,
so no heater is in training (the heaters also test conduction transfer).

## Cost

C = Σ (counts × measured unit prices of the case's 64³ L40S table) ÷ price of one f. Feature builds (the input channels
and the κ / speed fields they need) are excluded and reported apart. Nets are priced by their measured GPU forward time
(appended to a copy of the table by the `prices` stage); C_arith = the same with the nets at the 1-D arithmetic price
(MAC + tanh per cell × N³ × the axpy price per point). Plain wall (median timed run) beside it.

## Pre-registered criteria (written before submission)

Per (case × dt) cell; aggregates only as footnotes. "Contracting cells" = base's median two-pass product < 1.

NN1, a-priori (val + test, cells with ≥ 2 passes per step in base):
- PASS: median ρ = |u⁰ − u*|_w / |u_R − u*|_w ≤ 0.3; first-pass ratio |d_0(u⁰)| / |d_0(u_R)| ≤ 0.5; amplitude ratio
  |u⁰ − u_R| / |u* − u_R| within 0.5–1.5.
- KILL: median ρ > 0.7 on the val family, or a first-pass ratio > 1 in any val cell, or the net's measured price > 0.3
  of one pass.

NN1, in the scheme (contracting test cells): PASS if every cell's error at T ≤ 1.05 × the base arm, no added rejections
or sub-step fallbacks, ≥ 1 pass per step saved where base needs ≥ 3, and C ≤ 0.9 × base at equal error. REJECT
regardless if any test cell loses > 5 % accuracy or gains a fallback.

NN2, a-priori (val + test records, per dt band, median and 90th percentile):
- P1: ε_amp median ≤ 0.5 and p90 ≤ 0.9 below the Picard wall; beyond the wall the predicted q_D = ε q̂ median ≤ 0.7.
- K1: top-shell error ratio above 1 at p90. K2: post-pass residual ratio |d(u_k + D_k)| / |d(Φ(u_k))| ≥ 1 at the median
  below the wall.

NN2, in the scheme (decisive), per test cell:
- K3: below the wall, kill if p90(q_D) ≥ base's p90 rate or the fraction q_D > 0.98 exceeds base's. Beyond the wall,
  pass needs p90(q_D) ≤ 0.9, fraction q_D > 0.98 ≤ 5 %, and ≥ 50 % of steps accepted without retry or sub-steps.
- P2: passes per step saved ≥ 30 % at acoustic CFL 0.7–0.98. P3: C at equal error ≤ 0.8 on each test case's band rungs
  (beyond the wall: against base's ladder at smaller dt, and RK3 / ARK3).
- K4: every cell's error at T ≤ 1.05 × base at the same dt; no NaN; sub-step fallbacks ≤ base.
- P4 (low-q control, CFL < 0.3): C ≤ 1.02 × base, net calls ≈ 0 (the gate keeps it off).
- Accept iff P1–P4 hold and no K fires on any of the four test cases. Exact-target vs Newton-increment-target: the one
  with lower in-loop p90 q_D and lower C at equal error.

## Running

    cd <code tree>/experiments/S5_3d/nn12_job && sbatch --export=ALL,S5_CODE_ROOT=<code tree> nnj.slurm

Outputs: `run_20261026/` beside this file on ORCD (json/, md/tables/RESULTS.md, png/, status/, log/); records and nets on
`/orcd/pool/005/sanaamz/S5_3d/nn12_job/run_20261026/` (nn1/, nn2/, models/).
