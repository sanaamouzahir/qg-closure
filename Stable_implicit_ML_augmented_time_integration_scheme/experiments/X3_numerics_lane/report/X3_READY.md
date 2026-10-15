# X3 numerics lane — READY (2026-10-15)

Lead: Opus. Builders: Opus Builder A (items 1, 4), Opus Builder B (items 2, 3, 5); Sonnet helpers mechanical only.
Spec: `spec/X3_spec_v1.md` v1.2. Review trail: `LOG.md` (every item APPROVED by the lead after re-running its checks).
Nothing was launched. No ORCD call was made. All queues below are prepared for the coordinator.

## Common to every queue

- **Identity cell at the head of each queue**, a FRESH id each time: `SMOKE|TGVm_64|x10|n31` (item 1), `n32` (item 4),
  `n33` (items 2b+3), `n34` (item 2a job). It must read 5.218646823913908e-09 / 5.344722958653048e-09 /
  5.484508254404822e-09 at units 10/20/30, else STOP.
- **Off = bit-identical**, shown three ways:
  - (i) The builders' static checks pass on every queue id. With no token, no X3 module is imported, jax is not
    imported, and `O.make_mheat_r2`, `O.install_set`, `F.E1Rule(.shat)` and `Y19.make_cond_nl` are unchanged (`is`).
  - (ii) The lead's runner-level CPU identity (`checks/x3_lead_cpu_identity.py`, laptop JAX) passes. It ran TGVm_64 at
    10×, ramp plus 2 steps, on the current runner with every X3 line present. Its fingerprints are BITWISE equal to
    E35's fingerprints of the pre-X3 runner.
  - (iii) `git diff` on existing files shows token lines only:
    - `e31_run.py:2600-2601`, `2649-2657`, `2690-2693`, `2777-2785`, `2849-2850`;
    - `WINS/wins_arms.py:21-22, 52`;
    - `DH/e31_dh.py:871-875, 903-904`;
    - one ADDED set file `E27/results/O1/sets/pe_x3r.json`.
- **Deploy (L017).** Deploy `experiments/X3_numerics_lane/code/` together with the runner, git-anchored, with sha
  stamps. The runner imports X3 modules from `../../X3_numerics_lane/code/<item>` only when the token is present.
- ORCD lane R (E31 runner, `e31_job.slurm`, `E31_QUEUE=<file>`), unless noted.

## Item 1 — heat-factor preconditioner (Type A; does not touch the scheme)

- **Built.** `+mgpc` = geometric multigrid V-cycle preconditioner inside the unchanged CG/COCG:
  - periodic grids N → 8;
  - symmetric 2nd-order surrogate on every level;
  - full weighting and trilinear transfers (P = 8Rᵀ);
  - damped Jacobi with ω = 0.8 and 2+2 sweeps; 20 sweeps on the coarsest grid;
  - no inner tolerance, so it is a fixed SPD linear map.
  `+chebpc` = a Chebyshev–Jacobi polynomial preconditioner with a Gershgorin bound. `+mgpcp` = the predictor
  preconditioner (wired, not queued). The split comparator gets the same option (`SPL|<case>|x<M>|mgpc`), so the
  comparison is fair.
- **Math.** Per factor (I − (Δt/p_j)L_κ) in the T-form: S y = c₀ D y + c₁ Δt L_κ y, c = [1, −1/p_j]. The same
  τ_CG = 1e-3, Richardson step, factor order and partial fractions as production.
- **Checks passed.**
  - Twin vs production `_poly_B`/`Lk` ≤ 1.5e-16.
  - V-cycle symmetric ≤ 1.1e-15 and SPD (λ_min 0.435).
  - Laptop JAX vs numpy ≤ 2.4e-16, with equal iteration counts.
  - In-process GPU self-check in every X3 cell (raises on failure).
  - Static and CPU off-identity.
- **Laptop result** (real H1_128 state, κ contrast 2.6e9), CG iterations from M = 10 to 2600 (op-equivalents in
  `code/item1_heatpc/out/u1_128.md`):

  | solve | Jacobi | MG |
  |---|---|---|
  | heat factors | 5 → 45–82 | 2 → 4–5 |
  | split (τ = 1e-10) | 11 → 128 | 5 → 12 |

  MG stays flat to M = 1e5. `+chebpc` cuts iterations but never applications. `+fftpc` still grows 4–14×.
- **Queues.**
  - `code/item1_heatpc/queue_R_x3_heatpc.txt`, 13 ids: n31, two self-check smokes, then H1 ×1000/×2600/×50, Q1a ×400
    and HOT ×1000, each with `+mgpc` and `+chebpc`. About 1.1 GPU-h.
  - `code/item1_heatpc/queue_DH_x3_split.txt`: 4 lines appended to DH `extra_queue.txt`. About 0.17 GPU-h.
- **What it decides.** Whether the heater cost loss is the preconditioner. Expected from the laptop numbers:
  - MG/Jacobi work is 0.34–0.61 at ×2600 and about 1 at M ≤ 450.
  - With the heat block at 45–60 % of step wall, that is at most about 25–40 % off the step wall at the ceiling rungs,
    and nothing at the low rungs.
  - The split gains more (about 10× fewer iterations), so the fair comparator also gets cheaper.

## Item 2(a) — spectrum of ΔtL on the heaters (locking evidence)

- **Built.** A numpy twin of the exact heat Jacobian (κ′ included). It equals the production JAX-Fluids jvp to 6e-16.
  It computes ARPACK LM/LI Ritz sets at 128³ and 64³ and the full dense spectra of 16³ and 8³ restrictions, then
  max |P/E(Δtλ)| per rung for pe_pfloor and pe_x3r.
- **Result** (H1 t = 1.1; hot bump t = 0):
  - The stiff spectrum is real and negative.
  - Complex eigenvalues exist only in a cluster with |λ| ≤ 3e-5·|λ|max. There pe_pfloor's |R| excess is < 1e-17.
  - max |P/E| over Re Δtλ ≤ 0 is ≤ 1 on every rung, re-computed by the lead.
  - Small positive-Re eigenvalues (≤ 1.8e-4·|λ|max) appear only on coarse H1 restrictions. They may be artifacts of
    clamped faces. Either way the scheme reproduces e^{Re Δtλ} exactly there.
- **Job.** `code/item2a_spectrum/x3_spectrum.slurm` (standalone, `sbatch -J x3_spec --nice=200`). It runs n34, the
  idcheck gate, the JAX-vs-twin self-check, then LM/LI/LR on H1_128, Q1a_128 and HOT_64. About 1.5 GPU-h.
- **What it decides.** Whether the weak heater and the fine-grid rightmost eigenvalues confirm the laptop verdict that
  pe_pfloor's non-A-stability is never exercised.

## Items 3 + 2(b) — ONE constrained refit of E (locking item, held for Sanaa)

- **Built.** `code/item23_refit/x3_remez.py`: Remez exchange plus a full KKT Newton solve, with the five Taylor
  conditions P = trunc₄(E·eˣ), poles in Re > 0, and optionally |P/E(iy)| ≤ 1. Numerators come from the existing
  polynomial-exact family. The new set is `pe_x3r`, used behind `+x3r`.
- **Numbers** (lead re-verified):

  | set | sup over (−∞,0] of \|P/E − eˣ\| | peak \|P/E(iy)\| | note |
  |---|---|---|---|
  | (A) pe_pfloor | 1.469e-4 | 1.127 | A(88.83°) |
  | (B) Remez, Taylor 5, no constraint | 3.394e-5 | 9.35 | pole pair at Re 0.08 |
  | (C) Remez, Taylor 5 + \|P/E(iy)\| ≤ 1 = pe_x3r | 2.480e-4 | 1.000 | A-stable; 1.69× WORSE than (A) |
  | (D0) 4 Taylor conditions, no constraint (diagnostic) | 2.105e-5 | 1.78 | left-half-plane poles: inadmissible |
  | (D1) 4 Taylor conditions + constraint (diagnostic) | no improvement over (C) found | 1.000 | |

  - Sanaa's 1.02e-5 is the unconstrained type-(4,5) optimum.
  - The fifth Taylor condition costs 1.61× without the A-stability constraint. With the constraint, dropping it gave
    no improvement in the search.
  - The scheme order is not changed: (D) is never a set.
- **Queue.** `code/item23_refit/queue_R_x3_refit.txt`: n33, the ONE ts100(+e36) base and +x3r cells at ×10 and ×90,
  TGVm_64 ×10 +x3r, and H1 ×1000/×2600/×50 +x3r. About 0.5 GPU-h. **NOT for launch until Sanaa rules.**
- **Judgment.** Do not lock it on accuracy grounds. Item 2a shows the A-stability gap is not exercised on these
  heater states. It is an A-stability insurance arm only.

## Item 4 — E1 tolerance sweep on the strong heater

- **Built.** Tokens `+e1f001` (F = 0.01) and `+e1f0001` (F = 0.001). They reuse X1's ŝ scaling: ŝ × 0.1/F.
  - `order_fit.py` gives pair orders and a least-squares slope per F. Cells with less than 90 % E1 acceptances are
    listed as not measuring F, with the clause histogram.
  - `x3_eest_calib.py` computes r(x) = true forced local error / e_est.
- **Calibration.** e_est overestimates the forced error on stiff modes: by 10× at x = −5, 48× at −10, 3e4 at −100 and
  2.3e8 at −2000. It is blind to the homogeneous error P/E − eˣ, which is up to 1.47e-4.
- **Queue.** `code/item4_e1sweep/queue_R_x3_e1sweep.txt`, ONE combined queue that supersedes `queue_R_wins_h1order.txt`
  for launch. It holds n32, F = 1 and 0.3 (the judge's cells, verbatim), then F = 0.01 and 0.001 on the same rungs
  (×10/20/50/90/450 base; ×1000/1500/2250/2600 ext). About 3.0 GPU-h new, plus 2.3 GPU-h if the h1order cells have
  not run.
- **What it decides.** Whether the heater ladder's observed order is set by the solve tolerance; it is about 1.0 at
  F = 0.1. Lead's expectation: probably not. The recorded heater steps already accept at ŝ/e_est = 4e-5 to 0.025, so
  F = 0.01 or 0.001 changes few steps. If the order stays about 1, look elsewhere (heater source, limiter,
  spatial error), not at the tolerance.

## Item 5 — ramp + Taylor start defect

- **Built.** `code/item5_start/x3_start.py`: a numpy twin of the locked step and the production ramp. Problems: a
  scalar Prothero–Robinson test and a 1D κ₀T³ heat + advection problem.
- **Result.** The direct test of δ₁ = (1/96)·h_r³·N̈₀·W_{n−1}(x_r)/W_{n−1}(0) PASSES:
  - fitted order p = 2.97 to 3.01;
  - fitted constant within 1 % (non-stiff), and 0.89 to 0.9998 → 1 on stiff modes;
  - 1D heat problem: p = 2.994, constant within 1.001 to 1.05.
  - At fixed K the ts1 start caps the order at 3. Under the production K rule it is a floor independent of Δt, damped
    once x_r ≳ 5.
  - GPU evidence: on H1_128 the recorded ramp and +oracle cells differ by ≤ 1.2 % (lead re-verified).
- **No queue: the heater is not start-limited.**

## Incident and lane rules (this session)

- Builder A's commit 9b056f55 swept 18 X4 deletions in; b879d4ff restored them. Logged in `docs/INCIDENT_LOG.md`.
  Machine check added: a lane commit guard, `.git/hooks/pre-commit`, with source in `code/git_guard/pre-commit`. It
  refuses deletions outside `GIT_LANE_PATHS` unless `ALLOW_FOREIGN_DELETE=1` is set. Tested on 5 cases.
- Memory rule (coordinator): every WSL or laptop check needs MemAvailable ≥ peak + 1.5 GB, and is named `x3_*`.

## Needs Sanaa

1. Item 3: the A-stable refit is 1.69× less accurate. Lock it, or keep it as an insurance arm only? The lead
   recommends the arm, not launched until item 2a's ORCD job reports on the weak heater.
2. Launch approval for the item-1 queues (lane R + DH split, about 1.3 GPU-h), the item-4 combined queue (about 3.0 GPU-h new) and the item-2a job (about
   1.5 GPU-h).
