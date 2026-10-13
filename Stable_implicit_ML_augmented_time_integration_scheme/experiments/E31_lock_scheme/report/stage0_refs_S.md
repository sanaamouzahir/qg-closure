# E31 Stage 0 — references and comparators, S family (lane DS)

Source: `results/DS/entries/*.json` (driver `code/DS/e31_ds.py`, chain `code/DS/ds_job.slurm`, ORCD L40S, mit_preemptable). Same f for every entry: E26's linear upwind-5 reconstruction (d = 0.1, 0.6, 0.3), HLLC, positivity limiters on, κ = κ0 T³, float64, no clipping, `--xla_gpu_deterministic_ops=true` set before jax import. Walls device-synced, compile and warm-up excluded, error evaluation excluded. Errors in the scheme norm (field scales of the reference state) at the stated time, measured against RK3 at Δt_RK3/4. Times are multiples of Δt_RK3 from t0. Reconstruction is in brackets after every case name ([upwind-5] = E26 LinState; [WENO5-Z] = the lane states' own setup via lane K's weno5z_switch(), Amendment 1); never mixed within a comparison: every [WENO5-Z] error is against the [WENO5-Z] reference.

## 0. Findings, deviations, ledger

- **Reuse (ORDERS J2):** none. E30 references cover 400 Δt_RK3 only and have no states at t_s ± M; E17's Taylor–Green 128³ reference covers 400 only and ran without the deterministic flag; E26's Taylor–Green 64³ ran without the flag. All references were rerun. KHm_64 [upwind-5] reproduces E30's RK3 and RK3H errors to 4 digits at 50–400 Δt_RK3.
- **Saved states (oracle starts, spec §3 v2.2):** `/orcd/pool/005/sanaamz/E31/DS/ref/<case>/h4_%06d.npy`. The index is the multiple of Δt_RK3 from t0, and the t0 state is included. The 64³ cases have every index up to the extended window. Taylor–Green 128³ has 0, 2, 5, every 10 to 1200, and 95, 98, 102, 105. Every ladder rung, t_s = 100 and t_s ± M are present, verified by each case's T0 entry (bitwise u0, missing list empty). A later bisection rung gets its state from a short Δt_RK3/4 resume from the nearest earlier saved state.
- **KH WENO5-Z arm (Amendment 1):** selected only through `code/K/k_comp.py` (weno5z_switch, recon_info_wz). The stored Kelvin–Helmholtz lane f IS the WENO5-Z f: f(u0) matches the stored f_C with relative difference 0.0 on both states, against 8.8e-2 for the linear f. Finding: with WENO5-Z (ε = 1e-30), RK3 does not converge at its order on these states beyond ~100 Δt_RK3. R ≈ 1.8–2.4, p ≤ 0.83 at 400; against Δt_RK3/8, KHr_64_wz keeps p₈ ≤ 0.5 from 100 on, and KHm_64_wz gives p₈ ≈ 1.2–1.5 (both far from 3). The linear twins give p = 2.90 (KHr) and 1.97 / 2.83 (KHm at 400 / 1200). **Sanaa's ruling (2026-10-13): the WENO5-Z Kelvin–Helmholtz arms are robustness-only for now.** Their Δt_RK3/8 references exist (REF8: KHr_64_wz to 400, KHm_64_wz to 1200; states h8_%06d.npy every 10 Δt_RK3), so an error bar e(h/4 vs h/8) is available: KHr_64_wz 1.32e-8 at 100, 4.49e-9 at 400; KHm_64_wz 1.18e-8 at 100, 3.69e-8 at 400, 5.52e-8 at 1200 (full tables in §1).
- **Slab:** p ≤ 0.5 persists with Δt_RK3/8 → robustness-only (spec §3). RK3 errors at 400 are not monotone in M: 1.47e-5 at M = 1, 1.05e-5 at 1.25. This is explained by the reference itself: e(h/4 vs h/8) = 3.2e-6 at 400, the same size, so these are differences of unconverged solutions. Every other case is monotone in M for RK3 (h/2, 1, 1.25, 2) and for the split ladder at the order-window end.
- **KHm_64 [upwind-5]:** reference-check p dips to 1.7–2.0 between 100 and 400 Δt_RK3 (2.72 at 50, 2.83 at 1200). The same happens in E30. The e_ref formula then gives a conservative (larger) bar.
- **Jobs:** e31_DS 25665264 (mit_preemptable, 5.5 h guard). The preemptable successor 25671789 starved for 5 h and was cancelled once empty. The last 8 entries ran in e31_DSn 25700560 (mit_normal_gpu, L40S, per the coordinator), with entry claims.
- **Interpretations (declared):** non-divisor rungs run floor(window/M) steps, with the error at floor(window/M)·M. The RK3 ladder runs on the extended window, with errors also read at the order-window end on the way. The split ladder refuses a rung whose M Δt_RK3 exceeds the split's acoustic step at t0 (E26 rule); its own largest step is the acoustic CFL 0.9 step recomputed every step (SPLF). One-step split cell = one Strang step of M Δt_RK3 from u(t_s), refused above the acoustic step at u(t_s).
- **Incident:** importing k_comp replaced `e26_gpu.checkpoints`, so seven WENO5-Z split cells recorded a KeyError. Fixed, the entries were quarantined (not deleted) and rerun; see docs/INCIDENT_LOG.md 2026-10-12 20:55.
- **Ledger of variants:** none. Every entry is the E26 RK3 / corrected split on the stated f; the only additions are references (h/4, h/2, h/8) and state saving.

## 1. Reference checks (spec §3)

R = e(Δt_RK3)/e(Δt_RK3/2), p = log2(R−1), e_ref = e(Δt_RK3/2)/(2^p−1); both errors against the Δt_RK3/4 run. Expected p ≈ 3 (RK3).

| case | Δt_RK3 | time (×Δt_RK3) | e(Δt_RK3) | e(Δt_RK3/2) | R | p | e_ref | ref states |
|---|---|---|---|---|---|---|---|---|
| Taylor–Green 128³ [upwind-5] | 1.020e-04 | 400 | 4.063e-12 | 4.536e-13 | 8.958 | 2.99 | 6.52e-14 | 126 files, ok |
| Taylor–Green 128³ [upwind-5] | 1.020e-04 | 1200 | 3.339e-12 | 3.852e-13 | 8.669 | 2.94 | 5.78e-14 | 126 files, ok |
| Taylor–Green 64³ [upwind-5] | 4.080e-04 | 200 | 1.753e-10 | 1.953e-11 | 8.975 | 3.00 | 2.80e-12 | 600 files, ok |
| Taylor–Green 64³ [upwind-5] | 4.080e-04 | 600 | 1.693e-10 | 1.918e-11 | 8.827 | 2.97 | 2.81e-12 | 600 files, ok |
| Taylor–Green P3 64³ [upwind-5] | 2.731e-04 | 400 | 2.788e-10 | 3.096e-11 | 9.003 | 3.00 | 4.42e-12 | 1200 files, ok |
| Taylor–Green P3 64³ [upwind-5] | 2.731e-04 | 1200 | 2.961e-10 | 3.289e-11 | 9.003 | 3.00 | 4.70e-12 | 1200 files, ok |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 3.835e-04 | 400 | 2.148e-09 | 2.539e-10 | 8.459 | 2.90 | 3.93e-11 | 400 files, ok |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 1.127e-04 | 400 | 4.317e-09 | 8.759e-10 | 4.928 | 1.97 | 2.99e-10 | 1200 files, ok |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 1.127e-04 | 1200 | 8.114e-09 | 9.989e-10 | 8.123 | 2.83 | 1.63e-10 | 1200 files, ok |
| slab with pressure 64³ [upwind-5] | 1.230e-03 | 400 | 1.469e-05 | 7.853e-06 | 1.870 | -0.20 | nan | 400 files, ok |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 3.835e-04 | 400 | 2.671e-08 | 1.128e-08 | 2.368 | 0.45 | 3.06e-08 | 400 files, ok |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 1.127e-04 | 400 | 3.852e-07 | 1.389e-07 | 2.773 | 0.83 | 1.80e-07 | 1200 files, ok |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 1.127e-04 | 1200 | 8.063e-07 | 2.205e-07 | 3.656 | 1.41 | 1.33e-07 | 1200 files, ok |
| slab with pressure 64³ [WENO5-Z] | 1.230e-03 | 400 | — | — | — | — | — | pending |

slab with pressure 64³ [upwind-5], RK3 at Δt_RK3/8 (status ok): distance of the Δt_RK3/4 reference from the Δt_RK3/8 run, and the check (Δt_RK3/2, Δt_RK3/4 against Δt_RK3/8):

| time | e(h/4 vs h/8) | e(h/2 vs h/8) | R₈ = e(h/2)/e(h/4) | p₈ = log2(R₈−1) |
|---|---|---|---|---|
| 10 | 5.540e-06 | 1.628e-05 | 2.939 | 0.96 |
| 50 | 1.874e-05 | 2.257e-05 | 1.204 | -2.29 |
| 100 | 1.602e-05 | 2.457e-05 | 1.534 | -0.91 |
| 200 | 1.847e-05 | 2.123e-05 | 1.149 | -2.74 |
| 300 | 6.251e-06 | 8.713e-06 | 1.394 | -1.34 |
| 400 | 3.242e-06 | 6.868e-06 | 2.119 | 0.16 |

Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z], RK3 at Δt_RK3/8 (status ok): distance of the Δt_RK3/4 reference from the Δt_RK3/8 run, and the check (Δt_RK3/2, Δt_RK3/4 against Δt_RK3/8):

| time | e(h/4 vs h/8) | e(h/2 vs h/8) | R₈ = e(h/2)/e(h/4) | p₈ = log2(R₈−1) |
|---|---|---|---|---|
| 10 | 5.295e-10 | 1.950e-09 | 3.682 | 1.42 |
| 50 | 1.720e-09 | 6.384e-09 | 3.711 | 1.44 |
| 100 | 1.318e-08 | 2.508e-08 | 1.903 | -0.15 |
| 200 | 6.675e-09 | 1.129e-08 | 1.692 | -0.53 |
| 300 | 5.563e-09 | 9.669e-09 | 1.738 | -0.44 |
| 400 | 4.485e-09 | 8.878e-09 | 1.979 | -0.03 |

Kelvin–Helmholtz largest Mach 64³ [WENO5-Z], RK3 at Δt_RK3/8 (status ok): distance of the Δt_RK3/4 reference from the Δt_RK3/8 run, and the check (Δt_RK3/2, Δt_RK3/4 against Δt_RK3/8):

| time | e(h/4 vs h/8) | e(h/2 vs h/8) | R₈ = e(h/2)/e(h/4) | p₈ = log2(R₈−1) |
|---|---|---|---|---|
| 10 | 2.706e-10 | 7.484e-10 | 2.766 | 0.82 |
| 50 | 1.703e-09 | 5.140e-09 | 3.018 | 1.01 |
| 100 | 1.183e-08 | 3.476e-08 | 2.939 | 0.96 |
| 200 | 3.678e-08 | 1.199e-07 | 3.259 | 1.18 |
| 300 | 3.825e-08 | 1.262e-07 | 3.299 | 1.20 |
| 400 | 3.690e-08 | 1.231e-07 | 3.335 | 1.22 |
| 500 | 3.383e-08 | 1.130e-07 | 3.341 | 1.23 |
| 600 | 3.225e-08 | 1.104e-07 | 3.424 | 1.28 |
| 700 | 3.157e-08 | 1.174e-07 | 3.719 | 1.44 |
| 800 | 2.859e-08 | 1.069e-07 | 3.739 | 1.45 |
| 900 | 2.367e-08 | 8.749e-08 | 3.696 | 1.43 |
| 1000 | 2.112e-08 | 7.966e-08 | 3.771 | 1.47 |
| 1100 | 5.456e-08 | 2.113e-07 | 3.873 | 1.52 |
| 1200 | 5.518e-08 | 2.013e-07 | 3.649 | 1.41 |

## 2. Table A — largest admissible Δt, comparators

RK3 ladder M ∈ {1, 1.25, 1.5, 2, 3} (+ bisection) over the extended window; instability = non-finite or error above 10× the reference norm. Split: the case ladder over the extended window (a rung is refused when M Δt_RK3 exceeds the split's acoustic step 0.9 Δx/(c+|u|)max at t0) plus its own largest stable step (SPLF).

| case | method | largest completed M (Δt) | smallest failed M | clause | acoustic CFL at ceiling | steps in window |
|---|---|---|---|---|---|---|
| Taylor–Green 128³ [upwind-5] | RK3 | 2 (2.040e-04) | 2.5 | nonfinite | 0.036 | 600 |
| Taylor–Green 128³ [upwind-5] | split | 40 (4.080e-03) | 80 | not_run:ladder_step_exceeds_split_max (split max at t0 = 50.56 Δt_RK3) | 0.712 | 30 |
| Taylor–Green 128³ [upwind-5] | split own max (to 400) | mean 50.00 Δt_RK3 (min 45.88, max 50.63) | — | acoustic CFL 0.9 per step (ok) | 0.9 | 8 |
| Taylor–Green 128³ [upwind-5] | split own max (to 1200) | mean 50.00 Δt_RK3 (min 32.10, max 51.14) | — | acoustic CFL 0.9 per step (ok) | 0.9 | 24 |
| Taylor–Green 64³ [upwind-5] | RK3 | 2 (8.160e-04) | 2.5 | nonfinite | 0.071 | 300 |
| Taylor–Green 64³ [upwind-5] | split | 20 (8.160e-03) | 40 | not_run:ladder_step_exceeds_split_max (split max at t0 = 25.50 Δt_RK3) | 0.706 | 30 |
| Taylor–Green 64³ [upwind-5] | split own max (to 200) | mean 25.00 Δt_RK3 (min 21.06, max 25.64) | — | acoustic CFL 0.9 per step (ok) | 0.9 | 8 |
| Taylor–Green 64³ [upwind-5] | split own max (to 600) | mean 25.00 Δt_RK3 (min 4.27, max 26.46) | — | acoustic CFL 0.9 per step (ok) | 0.9 | 24 |
| Taylor–Green P3 64³ [upwind-5] | RK3 | 2.5 (6.826e-04) | 3 | nonfinite | 0.062 | 480 |
| Taylor–Green P3 64³ [upwind-5] | split | 20 (5.461e-03) | 50 | not_run:ladder_step_exceeds_split_max (split max at t0 = 36.20 Δt_RK3) | 0.497 | 60 |
| Taylor–Green P3 64³ [upwind-5] | split own max (to 400) | mean 36.36 Δt_RK3 (min 29.29, max 38.04) | — | acoustic CFL 0.9 per step (ok) | 0.9 | 11 |
| Taylor–Green P3 64³ [upwind-5] | split own max (to 1200) | mean 36.36 Δt_RK3 (min 0.85, max 38.04) | — | acoustic CFL 0.9 per step (ok) | 0.9 | 33 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | RK3 | 2 (7.669e-04) | 2.5 | nonfinite | 0.099 | 200 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | split | 10 (3.835e-03) | 20 | not_run:ladder_step_exceeds_split_max (split max at t0 = 18.42 Δt_RK3) | 0.489 | 40 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | split own max (to 400) | mean 18.18 Δt_RK3 (min 15.37, max 18.42) | — | acoustic CFL 0.9 per step (ok) | 0.9 | 22 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | RK3 | 2 (2.253e-04) | 2.5 | nonfinite | 0.031 | 600 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | split | 50 (5.633e-03) | 100 | not_run:ladder_step_exceeds_split_max (split max at t0 = 57.74 Δt_RK3) | 0.779 | 24 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | split own max (to 400) | mean 57.14 Δt_RK3 (min 51.99, max 58.26) | — | acoustic CFL 0.9 per step (ok) | 0.9 | 7 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | split own max (to 1200) | mean 57.14 Δt_RK3 (min 27.90, max 59.22) | — | acoustic CFL 0.9 per step (ok) | 0.9 | 21 |
| slab with pressure 64³ [upwind-5] | RK3 | 3 (3.689e-03) | not reached (lower bound) | — | 0.127 | 133 |
| slab with pressure 64³ [upwind-5] | split | 20 (2.459e-02) | 50 | not_run:ladder_step_exceeds_split_max (split max at t0 = 21.32 Δt_RK3) | 0.844 | 20 |
| slab with pressure 64³ [upwind-5] | split own max (to 400) | mean 22.22 Δt_RK3 (min 9.80, max 24.32) | — | acoustic CFL 0.9 per step (ok) | 0.9 | 18 |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | RK3 | 2 (7.669e-04) | 2.5 | nonfinite | 0.099 | 200 |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | split | 10 (3.835e-03) | 20 | not_run:ladder_step_exceeds_split_max (split max at t0 = 18.42 Δt_RK3) | 0.489 | 40 |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | split own max (to 400) | mean 18.18 Δt_RK3 (min 15.38, max 18.42) | — | acoustic CFL 0.9 per step (ok) | 0.9 | 22 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | RK3 | 2 (2.253e-04) | 2.5 | nonfinite | 0.031 | 600 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | split | 50 (5.633e-03) | 100 | not_run:ladder_step_exceeds_split_max (split max at t0 = 57.74 Δt_RK3) | 0.779 | 24 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | split own max (to 400) | mean 57.14 Δt_RK3 (min 51.99, max 58.26) | — | acoustic CFL 0.9 per step (ok) | 0.9 | 7 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | split own max (to 1200) | mean 57.14 Δt_RK3 (min 27.90, max 59.22) | — | acoustic CFL 0.9 per step (ok) | 0.9 | 21 |

### 2a. Every comparator rung (status, steps, acoustic CFL (c+|u|)max Δt/Δx)

| case | method | M | Δt | status | steps done / planned | acoustic CFL at t0 | max over the march |
|---|---|---|---|---|---|---|---|
| Taylor–Green 128³ [upwind-5] | RK3 | 1 | 1.020e-04 | ok | 1200 / 1200 | 0.018 | 0.018 |
| Taylor–Green 128³ [upwind-5] | RK3 | 1.25 | 1.275e-04 | ok | 960 / 960 | 0.022 | 0.022 |
| Taylor–Green 128³ [upwind-5] | RK3 | 1.5 | 1.530e-04 | ok | 800 / 800 | 0.027 | 0.027 |
| Taylor–Green 128³ [upwind-5] | RK3 | 2 | 2.040e-04 | ok | 600 / 600 | 0.036 | 0.036 |
| Taylor–Green 128³ [upwind-5] | RK3 | 2.5 | 2.550e-04 | nonfinite | 40 / 480 | 0.045 | 0.049 |
| Taylor–Green 128³ [upwind-5] | RK3 | 3 | 3.060e-04 | nonfinite | 20 / 400 | 0.053 | 0.053 |
| Taylor–Green 128³ [upwind-5] | split | 2 | 2.040e-04 | ok | 600 / 600 | 0.036 | — |
| Taylor–Green 128³ [upwind-5] | split | 5 | 5.100e-04 | ok | 240 / 240 | 0.089 | — |
| Taylor–Green 128³ [upwind-5] | split | 10 | 1.020e-03 | ok | 120 / 120 | 0.178 | — |
| Taylor–Green 128³ [upwind-5] | split | 20 | 2.040e-03 | ok | 60 / 60 | 0.356 | — |
| Taylor–Green 128³ [upwind-5] | split | 40 | 4.080e-03 | ok | 30 / 30 | 0.712 | — |
| Taylor–Green 128³ [upwind-5] | split | 80 | 8.160e-03 | not_run:ladder_step_exceeds_split_max | 0 / — | 1.424 | — |
| Taylor–Green 128³ [upwind-5] | split | 120 | 1.224e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 2.136 | — |
| Taylor–Green 128³ [upwind-5] | split | 150 | 1.530e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 2.670 | — |
| Taylor–Green 128³ [upwind-5] | split | 200 | 2.040e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 3.560 | — |
| Taylor–Green 128³ [upwind-5] | split | 300 | 3.060e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 5.341 | — |
| Taylor–Green 64³ [upwind-5] | RK3 | 1 | 4.080e-04 | ok | 600 / 600 | 0.035 | 0.035 |
| Taylor–Green 64³ [upwind-5] | RK3 | 1.25 | 5.100e-04 | ok | 480 / 480 | 0.044 | 0.044 |
| Taylor–Green 64³ [upwind-5] | RK3 | 1.5 | 6.120e-04 | ok | 400 / 400 | 0.053 | 0.053 |
| Taylor–Green 64³ [upwind-5] | RK3 | 2 | 8.160e-04 | ok | 300 / 300 | 0.071 | 0.071 |
| Taylor–Green 64³ [upwind-5] | RK3 | 2.5 | 1.020e-03 | nonfinite | 32 / 240 | 0.088 | 0.090 |
| Taylor–Green 64³ [upwind-5] | RK3 | 3 | 1.224e-03 | nonfinite | 20 / 200 | 0.106 | 0.106 |
| Taylor–Green 64³ [upwind-5] | split | 2 | 8.160e-04 | ok | 300 / 300 | 0.071 | — |
| Taylor–Green 64³ [upwind-5] | split | 5 | 2.040e-03 | ok | 120 / 120 | 0.176 | — |
| Taylor–Green 64³ [upwind-5] | split | 10 | 4.080e-03 | ok | 60 / 60 | 0.353 | — |
| Taylor–Green 64³ [upwind-5] | split | 20 | 8.160e-03 | ok | 30 / 30 | 0.706 | — |
| Taylor–Green 64³ [upwind-5] | split | 40 | 1.632e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 1.412 | — |
| Taylor–Green 64³ [upwind-5] | split | 80 | 3.264e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 2.823 | — |
| Taylor–Green 64³ [upwind-5] | split | 120 | 4.896e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 4.235 | — |
| Taylor–Green P3 64³ [upwind-5] | RK3 | 1 | 2.731e-04 | ok | 1200 / 1200 | 0.025 | 0.025 |
| Taylor–Green P3 64³ [upwind-5] | RK3 | 1.25 | 3.413e-04 | ok | 960 / 960 | 0.031 | 0.031 |
| Taylor–Green P3 64³ [upwind-5] | RK3 | 1.5 | 4.096e-04 | ok | 800 / 800 | 0.037 | 0.037 |
| Taylor–Green P3 64³ [upwind-5] | RK3 | 2 | 5.461e-04 | ok | 600 / 600 | 0.050 | 0.050 |
| Taylor–Green P3 64³ [upwind-5] | RK3 | 2.5 | 6.826e-04 | ok | 480 / 480 | 0.062 | 0.062 |
| Taylor–Green P3 64³ [upwind-5] | RK3 | 3 | 8.192e-04 | nonfinite | 30 / 400 | 0.075 | 0.075 |
| Taylor–Green P3 64³ [upwind-5] | split | 1 | 2.731e-04 | ok | 1200 / 1200 | 0.025 | — |
| Taylor–Green P3 64³ [upwind-5] | split | 2 | 5.461e-04 | ok | 600 / 600 | 0.050 | — |
| Taylor–Green P3 64³ [upwind-5] | split | 5 | 1.365e-03 | ok | 240 / 240 | 0.124 | — |
| Taylor–Green P3 64³ [upwind-5] | split | 10 | 2.731e-03 | ok | 120 / 120 | 0.249 | — |
| Taylor–Green P3 64³ [upwind-5] | split | 20 | 5.461e-03 | ok | 60 / 60 | 0.497 | — |
| Taylor–Green P3 64³ [upwind-5] | split | 50 | 1.365e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 1.243 | — |
| Taylor–Green P3 64³ [upwind-5] | split | 100 | 2.731e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 2.486 | — |
| Taylor–Green P3 64³ [upwind-5] | split | 150 | 4.096e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 3.730 | — |
| Taylor–Green P3 64³ [upwind-5] | split | 200 | 5.461e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 4.973 | — |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | RK3 | 1 | 3.835e-04 | ok | 400 / 400 | 0.049 | 0.050 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | RK3 | 1.25 | 4.793e-04 | ok | 320 / 320 | 0.061 | 0.062 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | RK3 | 1.5 | 5.752e-04 | ok | 266 / 266 | 0.073 | 0.075 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | RK3 | 2 | 7.669e-04 | ok | 200 / 200 | 0.098 | 0.099 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | RK3 | 2.5 | 9.586e-04 | nonfinite | 40 / 160 | 0.122 | 0.136 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | RK3 | 3 | 1.150e-03 | nonfinite | 20 / 133 | 0.147 | 0.147 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | split | 1 | 3.835e-04 | ok | 400 / 400 | 0.049 | — |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | split | 2 | 7.669e-04 | ok | 200 / 200 | 0.098 | — |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | split | 5 | 1.917e-03 | ok | 80 / 80 | 0.244 | — |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | split | 10 | 3.835e-03 | ok | 40 / 40 | 0.489 | — |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | split | 20 | 7.669e-03 | not_run:ladder_step_exceeds_split_max | 0 / — | 0.977 | — |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | split | 50 | 1.917e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 2.443 | — |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | split | 75 | 2.876e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 3.665 | — |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | split | 100 | 3.835e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 4.887 | — |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | RK3 | 1 | 1.127e-04 | ok | 1200 / 1200 | 0.016 | 0.016 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | RK3 | 1.25 | 1.408e-04 | ok | 960 / 960 | 0.019 | 0.019 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | RK3 | 1.5 | 1.690e-04 | ok | 800 / 800 | 0.023 | 0.023 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | RK3 | 2 | 2.253e-04 | ok | 600 / 600 | 0.031 | 0.031 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | RK3 | 2.5 | 2.817e-04 | nonfinite | 48 / 480 | 0.039 | 0.044 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | RK3 | 3 | 3.380e-04 | nonfinite | 20 / 400 | 0.047 | 0.047 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | split | 1 | 1.127e-04 | ok | 1200 / 1200 | 0.016 | — |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | split | 2 | 2.253e-04 | ok | 600 / 600 | 0.031 | — |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | split | 5 | 5.633e-04 | ok | 240 / 240 | 0.078 | — |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | split | 10 | 1.127e-03 | ok | 120 / 120 | 0.156 | — |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | split | 20 | 2.253e-03 | ok | 60 / 60 | 0.312 | — |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | split | 50 | 5.633e-03 | ok | 24 / 24 | 0.779 | — |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | split | 100 | 1.127e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 1.559 | — |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | split | 150 | 1.690e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 2.338 | — |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | split | 200 | 2.253e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 3.118 | — |
| slab with pressure 64³ [upwind-5] | RK3 | 1 | 1.230e-03 | ok | 400 / 400 | 0.042 | 0.042 |
| slab with pressure 64³ [upwind-5] | RK3 | 1.25 | 1.537e-03 | ok | 320 / 320 | 0.053 | 0.053 |
| slab with pressure 64³ [upwind-5] | RK3 | 1.5 | 1.844e-03 | ok | 266 / 266 | 0.063 | 0.063 |
| slab with pressure 64³ [upwind-5] | RK3 | 2 | 2.459e-03 | ok | 200 / 200 | 0.084 | 0.084 |
| slab with pressure 64³ [upwind-5] | RK3 | 3 | 3.689e-03 | ok | 133 / 133 | 0.127 | 0.127 |
| slab with pressure 64³ [upwind-5] | split | 1 | 1.230e-03 | ok | 400 / 400 | 0.042 | — |
| slab with pressure 64³ [upwind-5] | split | 2 | 2.459e-03 | ok | 200 / 200 | 0.084 | — |
| slab with pressure 64³ [upwind-5] | split | 3 | 3.689e-03 | ok | 133 / 133 | 0.127 | — |
| slab with pressure 64³ [upwind-5] | split | 5 | 6.148e-03 | ok | 80 / 80 | 0.211 | — |
| slab with pressure 64³ [upwind-5] | split | 10 | 1.230e-02 | ok | 40 / 40 | 0.422 | — |
| slab with pressure 64³ [upwind-5] | split | 20 | 2.459e-02 | ok | 20 / 20 | 0.844 | — |
| slab with pressure 64³ [upwind-5] | split | 50 | 6.148e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 2.111 | — |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | RK3 | 1 | 3.835e-04 | ok | 400 / 400 | 0.049 | 0.050 |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | RK3 | 1.25 | 4.793e-04 | ok | 320 / 320 | 0.061 | 0.062 |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | RK3 | 1.5 | 5.752e-04 | ok | 266 / 266 | 0.073 | 0.075 |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | RK3 | 2 | 7.669e-04 | ok | 200 / 200 | 0.098 | 0.099 |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | RK3 | 2.5 | 9.586e-04 | nonfinite | 40 / 160 | 0.122 | 0.137 |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | RK3 | 3 | 1.150e-03 | nonfinite | 20 / 133 | 0.147 | 0.147 |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | split | 1 | 3.835e-04 | ok | 400 / 400 | 0.049 | — |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | split | 2 | 7.669e-04 | ok | 200 / 200 | 0.098 | — |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | split | 5 | 1.917e-03 | ok | 80 / 80 | 0.244 | — |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | split | 10 | 3.835e-03 | ok | 40 / 40 | 0.489 | — |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | split | 20 | 7.669e-03 | not_run:ladder_step_exceeds_split_max | 0 / — | 0.977 | — |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | split | 50 | 1.917e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 2.443 | — |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | split | 75 | 2.876e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 3.665 | — |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | split | 100 | 3.835e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 4.887 | — |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | RK3 | 1 | 1.127e-04 | ok | 1200 / 1200 | 0.016 | 0.016 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | RK3 | 1.25 | 1.408e-04 | ok | 960 / 960 | 0.019 | 0.019 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | RK3 | 1.5 | 1.690e-04 | ok | 800 / 800 | 0.023 | 0.023 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | RK3 | 2 | 2.253e-04 | ok | 600 / 600 | 0.031 | 0.031 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | RK3 | 2.5 | 2.817e-04 | nonfinite | 48 / 480 | 0.039 | 0.044 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | RK3 | 3 | 3.380e-04 | nonfinite | 20 / 400 | 0.047 | 0.047 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | split | 1 | 1.127e-04 | ok | 1200 / 1200 | 0.016 | — |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | split | 2 | 2.253e-04 | ok | 600 / 600 | 0.031 | — |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | split | 5 | 5.633e-04 | ok | 240 / 240 | 0.078 | — |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | split | 10 | 1.127e-03 | ok | 120 / 120 | 0.156 | — |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | split | 20 | 2.253e-03 | ok | 60 / 60 | 0.312 | — |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | split | 50 | 5.633e-03 | ok | 24 / 24 | 0.779 | — |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | split | 100 | 1.127e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 1.559 | — |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | split | 150 | 1.690e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 2.338 | — |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | split | 200 | 2.253e-02 | not_run:ladder_step_exceeds_split_max | 0 / — | 3.118 | — |

## 3. Table B — order at Δt_RK3, comparators

Pair order log[e(M₂)/e(M₁)]/log(M₂/M₁) at the common end time (J1 for non-factor-2 pairs); errors against RK3 at Δt_RK3/4; e_ref beside.

| case | time | method | pair | e(M₁) | e(M₂) | order | e_ref |
|---|---|---|---|---|---|---|---|
| Taylor–Green 128³ [upwind-5] | 400 | RK3 | 0.5→1 | 4.536e-13 | 4.063e-12 | 3.16 | 6.52e-14 |
| Taylor–Green 128³ [upwind-5] | 400 | RK3 | 1→2 | 4.063e-12 | 3.303e-11 | 3.02 | 6.52e-14 |
| Taylor–Green 128³ [upwind-5] | 400 | split | 2→5 | 1.477e-08 | 7.887e-08 | 1.83 | 6.52e-14 |
| Taylor–Green 128³ [upwind-5] | 400 | split | 5→10 | 7.887e-08 | 3.078e-07 | 1.96 | 6.52e-14 |
| Taylor–Green 128³ [upwind-5] | 400 | split | 10→20 | 3.078e-07 | 1.177e-06 | 1.94 | 6.52e-14 |
| Taylor–Green 128³ [upwind-5] | 1200 | RK3 | 0.5→1 | 3.852e-13 | 3.339e-12 | 3.12 | 5.78e-14 |
| Taylor–Green 128³ [upwind-5] | 1200 | RK3 | 1→2 | 3.339e-12 | 2.710e-11 | 3.02 | 5.78e-14 |
| Taylor–Green 128³ [upwind-5] | 1200 | split | 2→5 | 2.335e-08 | 7.273e-08 | 1.24 | 5.78e-14 |
| Taylor–Green 128³ [upwind-5] | 1200 | split | 5→10 | 7.273e-08 | 2.830e-07 | 1.96 | 5.78e-14 |
| Taylor–Green 128³ [upwind-5] | 1200 | split | 10→20 | 2.830e-07 | 1.096e-06 | 1.95 | 5.78e-14 |
| Taylor–Green 64³ [upwind-5] | 200 | RK3 | 0.5→1 | 1.953e-11 | 1.753e-10 | 3.17 | 2.80e-12 |
| Taylor–Green 64³ [upwind-5] | 200 | RK3 | 1→2 | 1.753e-10 | 1.428e-09 | 3.03 | 2.80e-12 |
| Taylor–Green 64³ [upwind-5] | 200 | split | 2→5 | 1.785e-07 | 1.114e-06 | 2.00 | 2.80e-12 |
| Taylor–Green 64³ [upwind-5] | 200 | split | 5→10 | 1.114e-06 | 4.368e-06 | 1.97 | 2.80e-12 |
| Taylor–Green 64³ [upwind-5] | 200 | split | 10→20 | 4.368e-06 | 1.662e-05 | 1.93 | 2.80e-12 |
| Taylor–Green 64³ [upwind-5] | 600 | RK3 | 0.5→1 | 1.918e-11 | 1.693e-10 | 3.14 | 2.81e-12 |
| Taylor–Green 64³ [upwind-5] | 600 | RK3 | 1→2 | 1.693e-10 | 1.374e-09 | 3.02 | 2.81e-12 |
| Taylor–Green 64³ [upwind-5] | 600 | split | 2→5 | 1.783e-07 | 1.122e-06 | 2.01 | 2.81e-12 |
| Taylor–Green 64³ [upwind-5] | 600 | split | 5→10 | 1.122e-06 | 4.513e-06 | 2.01 | 2.81e-12 |
| Taylor–Green 64³ [upwind-5] | 600 | split | 10→20 | 4.513e-06 | 1.806e-05 | 2.00 | 2.81e-12 |
| Taylor–Green P3 64³ [upwind-5] | 400 | RK3 | 0.5→1 | 3.096e-11 | 2.788e-10 | 3.17 | 4.42e-12 |
| Taylor–Green P3 64³ [upwind-5] | 400 | RK3 | 1→2 | 2.788e-10 | 2.263e-09 | 3.02 | 4.42e-12 |
| Taylor–Green P3 64³ [upwind-5] | 400 | split | 1→2 | 8.247e-08 | 3.694e-07 | 2.16 | 4.42e-12 |
| Taylor–Green P3 64³ [upwind-5] | 400 | split | 2→5 | 3.694e-07 | 2.333e-06 | 2.01 | 4.42e-12 |
| Taylor–Green P3 64³ [upwind-5] | 400 | split | 5→10 | 2.333e-06 | 9.450e-06 | 2.02 | 4.42e-12 |
| Taylor–Green P3 64³ [upwind-5] | 1200 | RK3 | 0.5→1 | 3.289e-11 | 2.961e-10 | 3.17 | 4.70e-12 |
| Taylor–Green P3 64³ [upwind-5] | 1200 | RK3 | 1→2 | 2.961e-10 | 2.403e-09 | 3.02 | 4.70e-12 |
| Taylor–Green P3 64³ [upwind-5] | 1200 | split | 1→2 | 9.287e-08 | 2.917e-07 | 1.65 | 4.70e-12 |
| Taylor–Green P3 64³ [upwind-5] | 1200 | split | 2→5 | 2.917e-07 | 1.892e-06 | 2.04 | 4.70e-12 |
| Taylor–Green P3 64³ [upwind-5] | 1200 | split | 5→10 | 1.892e-06 | 7.704e-06 | 2.03 | 4.70e-12 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 400 | RK3 | 0.5→1 | 2.539e-10 | 2.148e-09 | 3.08 | 3.93e-11 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 400 | RK3 | 1→2 | 2.148e-09 | 1.720e-08 | 3.00 | 3.93e-11 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 400 | split | 1→2 | 1.259e-07 | 5.688e-07 | 2.18 | 3.93e-11 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 400 | split | 2→5 | 5.688e-07 | 3.683e-06 | 2.04 | 3.93e-11 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 400 | split | 5→10 | 3.683e-06 | 1.552e-05 | 2.08 | 3.93e-11 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 400 | RK3 | 0.5→1 | 8.759e-10 | 4.317e-09 | 2.30 | 2.99e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 400 | RK3 | 1→2 | 4.317e-09 | 2.829e-08 | 2.71 | 2.99e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 400 | split | 1→2 | 8.943e-07 | 3.577e-06 | 2.00 | 2.99e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 400 | split | 2→5 | 3.577e-06 | 2.249e-05 | 2.01 | 2.99e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 400 | split | 5→10 | 2.249e-05 | 9.020e-05 | 2.00 | 2.99e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 1200 | RK3 | 0.5→1 | 9.989e-10 | 8.114e-09 | 3.02 | 1.63e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 1200 | RK3 | 1→2 | 8.114e-09 | 6.465e-08 | 2.99 | 1.63e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 1200 | split | 1→2 | 1.514e-06 | 6.081e-06 | 2.01 | 1.63e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 1200 | split | 2→5 | 6.081e-06 | 3.869e-05 | 2.02 | 1.63e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 1200 | split | 5→10 | 3.869e-05 | 1.579e-04 | 2.03 | 1.63e-10 |
| slab with pressure 64³ [upwind-5] | 400 | RK3 | 0.5→1 | 7.853e-06 | 1.469e-05 | 0.90 | nan |
| slab with pressure 64³ [upwind-5] | 400 | RK3 | 1→2 | 1.469e-05 | 5.071e-05 | 1.79 | nan |
| slab with pressure 64³ [upwind-5] | 400 | split | 1→2 | 1.470e-05 | 5.061e-05 | 1.78 | nan |
| slab with pressure 64³ [upwind-5] | 400 | split | 2→5 | 5.061e-05 | 9.908e-05 | 0.73 | nan |
| slab with pressure 64³ [upwind-5] | 400 | split | 5→10 | 9.908e-05 | 5.640e-04 | 2.51 | nan |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 400 | RK3 | 0.5→1 | 1.128e-08 | 2.671e-08 | 1.24 | 3.06e-08 |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 400 | RK3 | 1→2 | 2.671e-08 | 8.192e-08 | 1.62 | 3.06e-08 |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 400 | split | 1→2 | 2.156e-07 | 8.997e-07 | 2.06 | 3.06e-08 |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 400 | split | 2→5 | 8.997e-07 | 5.587e-06 | 1.99 | 3.06e-08 |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 400 | split | 5→10 | 5.587e-06 | 2.177e-05 | 1.96 | 3.06e-08 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 400 | RK3 | 0.5→1 | 1.389e-07 | 3.852e-07 | 1.47 | 1.80e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 400 | RK3 | 1→2 | 3.852e-07 | 1.031e-06 | 1.42 | 1.80e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 400 | split | 1→2 | 7.401e-07 | 2.650e-06 | 1.84 | 1.80e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 400 | split | 2→5 | 2.650e-06 | 1.549e-05 | 1.93 | 1.80e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 400 | split | 5→10 | 1.549e-05 | 6.217e-05 | 2.00 | 1.80e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 1200 | RK3 | 0.5→1 | 2.205e-07 | 8.063e-07 | 1.87 | 1.33e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 1200 | RK3 | 1→2 | 8.063e-07 | 2.854e-06 | 1.82 | 1.33e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 1200 | split | 1→2 | 1.444e-06 | 5.318e-06 | 1.88 | 1.33e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 1200 | split | 2→5 | 5.318e-06 | 2.984e-05 | 1.88 | 1.33e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 1200 | split | 5→10 | 2.984e-05 | 1.167e-04 | 1.97 | 1.33e-07 |
| slab with pressure 64³ [WENO5-Z] | 400 | RK3 | 0.5→1 (no common end time / not run) | — | — | — | — |
| slab with pressure 64³ [WENO5-Z] | 400 | RK3 | 1→2 (no common end time / not run) | — | — | — | — |
| slab with pressure 64³ [WENO5-Z] | 400 | split | 1→2 (no common end time / not run) | — | — | — | — |
| slab with pressure 64³ [WENO5-Z] | 400 | split | 2→5 (no common end time / not run) | — | — | — | — |
| slab with pressure 64³ [WENO5-Z] | 400 | split | 5→10 (no common end time / not run) | — | — | — | — |

## 4. Table C data — comparator cost and error (whole simulation, t0 to the window end)

f = RHS calls; f_heat = heat-flux calls (split); f-equiv = f + f_heat × t(f_heat)/t(f) (measured, same process) + κ evaluations × t(κ)/t(f) (E26 accounting); walls device-synced.

| case | window | method | M | steps | f | f_heat | t(f_heat)/t(f) | f-equiv | wall s | error | e_ref |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Taylor–Green 128³ [upwind-5] | 400 | RK3 | 0.5 | 800 | 2400 | 0 | — | 2400 | 127.41 | 4.536e-13 | 6.52e-14 |
| Taylor–Green 128³ [upwind-5] | 400 | RK3 | 1 | 400 | 1200 | 0 | — | 1200 | 63.76 | 4.063e-12 | 6.52e-14 |
| Taylor–Green 128³ [upwind-5] | 400 | RK3 | 1.25 | 320 | 960 | 0 | — | 960 | 51.01 | 8.001e-12 | 6.52e-14 |
| Taylor–Green 128³ [upwind-5] | 400 | RK3 | 2 | 200 | 600 | 0 | — | 600 | 31.93 | 3.303e-11 | 6.52e-14 |
| Taylor–Green 128³ [upwind-5] | 400 | split | 2 | 200 | 600 | 600 | 0.0157 | 683.6 | 42.43 | 1.477e-08 | 6.52e-14 |
| Taylor–Green 128³ [upwind-5] | 400 | split | 5 | 80 | 240 | 240 | 0.0156 | 286.2 | 17.58 | 7.887e-08 | 6.52e-14 |
| Taylor–Green 128³ [upwind-5] | 400 | split | 10 | 40 | 120 | 120 | 0.0156 | 150.6 | 9.23 | 3.078e-07 | 6.52e-14 |
| Taylor–Green 128³ [upwind-5] | 400 | split | 20 | 20 | 60 | 60 | 0.0156 | 80.3 | 4.89 | 1.177e-06 | 6.52e-14 |
| Taylor–Green 128³ [upwind-5] | 400 | split | 40 | 10 | 30 | 30 | 0.0156 | 44.6 | 2.72 | 4.462e-06 | 6.52e-14 |
| Taylor–Green 128³ [upwind-5] | 400 | split own max | 50.00 | 8 | 24 | 24 | 0.0157 | 37.0 | 2.11 | 6.786e-06 | 6.52e-14 |
| Taylor–Green 128³ [upwind-5] | 1200 | RK3 | 0.5 | 2400 | 7200 | 0 | — | 7200 | 382.23 | 3.852e-13 | 5.78e-14 |
| Taylor–Green 128³ [upwind-5] | 1200 | RK3 | 1 | 1200 | 3600 | 0 | — | 3600 | 191.28 | 3.339e-12 | 5.78e-14 |
| Taylor–Green 128³ [upwind-5] | 1200 | RK3 | 1.25 | 960 | 2880 | 0 | — | 2880 | 153.21 | 6.568e-12 | 5.78e-14 |
| Taylor–Green 128³ [upwind-5] | 1200 | RK3 | 1.5 | 800 | 2400 | 0 | — | 2400 | 127.44 | 1.139e-11 | 5.78e-14 |
| Taylor–Green 128³ [upwind-5] | 1200 | RK3 | 2 | 600 | 1800 | 0 | — | 1800 | 95.79 | 2.710e-11 | 5.78e-14 |
| Taylor–Green 128³ [upwind-5] | 1200 | split | 2 | 600 | 1800 | 1800 | 0.0157 | 2043.6 | 126.13 | 2.335e-08 | 5.78e-14 |
| Taylor–Green 128³ [upwind-5] | 1200 | split | 5 | 240 | 720 | 720 | 0.0156 | 855.6 | 52.24 | 7.273e-08 | 5.78e-14 |
| Taylor–Green 128³ [upwind-5] | 1200 | split | 10 | 120 | 360 | 360 | 0.0156 | 450.5 | 27.33 | 2.830e-07 | 5.78e-14 |
| Taylor–Green 128³ [upwind-5] | 1200 | split | 20 | 60 | 180 | 180 | 0.0156 | 240.1 | 14.34 | 1.096e-06 | 5.78e-14 |
| Taylor–Green 128³ [upwind-5] | 1200 | split | 40 | 30 | 90 | 90 | 0.0156 | 133.0 | 7.83 | 4.194e-06 | 5.78e-14 |
| Taylor–Green 128³ [upwind-5] | 1200 | split own max | 50.00 | 24 | 72 | 72 | 0.0156 | 110.7 | 6.30 | 6.188e-06 | 5.78e-14 |
| Taylor–Green 64³ [upwind-5] | 200 | RK3 | 0.5 | 400 | 1200 | 0 | — | 1200 | 7.56 | 1.953e-11 | 2.80e-12 |
| Taylor–Green 64³ [upwind-5] | 200 | RK3 | 1 | 200 | 600 | 0 | — | 600 | 3.80 | 1.753e-10 | 2.80e-12 |
| Taylor–Green 64³ [upwind-5] | 200 | RK3 | 1.25 | 160 | 480 | 0 | — | 480 | 3.04 | 3.452e-10 | 2.80e-12 |
| Taylor–Green 64³ [upwind-5] | 200 | RK3 | 2 | 100 | 300 | 0 | — | 300 | 1.92 | 1.428e-09 | 2.80e-12 |
| Taylor–Green 64³ [upwind-5] | 200 | split | 2 | 100 | 300 | 300 | 0.0285 | 368.9 | 4.21 | 1.785e-07 | 2.80e-12 |
| Taylor–Green 64³ [upwind-5] | 200 | split | 5 | 40 | 120 | 120 | 0.0286 | 152.1 | 1.83 | 1.114e-06 | 2.80e-12 |
| Taylor–Green 64³ [upwind-5] | 200 | split | 10 | 20 | 60 | 60 | 0.0287 | 79.9 | 0.99 | 4.368e-06 | 2.80e-12 |
| Taylor–Green 64³ [upwind-5] | 200 | split | 20 | 10 | 30 | 30 | 0.0283 | 43.3 | 0.62 | 1.662e-05 | 2.80e-12 |
| Taylor–Green 64³ [upwind-5] | 200 | split own max | 25.00 | 8 | 24 | 24 | 0.0301 | 35.8 | 0.37 | 2.524e-05 | 2.80e-12 |
| Taylor–Green 64³ [upwind-5] | 600 | RK3 | 0.5 | 1200 | 3600 | 0 | — | 3600 | 22.67 | 1.918e-11 | 2.81e-12 |
| Taylor–Green 64³ [upwind-5] | 600 | RK3 | 1 | 600 | 1800 | 0 | — | 1800 | 11.39 | 1.693e-10 | 2.81e-12 |
| Taylor–Green 64³ [upwind-5] | 600 | RK3 | 1.25 | 480 | 1440 | 0 | — | 1440 | 9.13 | 3.330e-10 | 2.81e-12 |
| Taylor–Green 64³ [upwind-5] | 600 | RK3 | 1.5 | 400 | 1200 | 0 | — | 1200 | 7.54 | 5.776e-10 | 2.81e-12 |
| Taylor–Green 64³ [upwind-5] | 600 | RK3 | 2 | 300 | 900 | 0 | — | 900 | 5.75 | 1.374e-09 | 2.81e-12 |
| Taylor–Green 64³ [upwind-5] | 600 | split | 2 | 300 | 900 | 900 | 0.0285 | 1106.7 | 12.48 | 1.783e-07 | 2.81e-12 |
| Taylor–Green 64³ [upwind-5] | 600 | split | 5 | 120 | 360 | 360 | 0.0286 | 455.5 | 5.17 | 1.122e-06 | 2.81e-12 |
| Taylor–Green 64³ [upwind-5] | 600 | split | 10 | 60 | 180 | 180 | 0.0287 | 239.3 | 2.70 | 4.513e-06 | 2.81e-12 |
| Taylor–Green 64³ [upwind-5] | 600 | split | 20 | 30 | 90 | 90 | 0.0283 | 129.8 | 1.52 | 1.806e-05 | 2.81e-12 |
| Taylor–Green 64³ [upwind-5] | 600 | split own max | 25.00 | 24 | 72 | 72 | 0.0289 | 107.4 | 1.09 | 2.847e-05 | 2.81e-12 |
| Taylor–Green P3 64³ [upwind-5] | 400 | RK3 | 0.5 | 800 | 2400 | 0 | — | 2400 | 15.11 | 3.096e-11 | 4.42e-12 |
| Taylor–Green P3 64³ [upwind-5] | 400 | RK3 | 1 | 400 | 1200 | 0 | — | 1200 | 7.60 | 2.788e-10 | 4.42e-12 |
| Taylor–Green P3 64³ [upwind-5] | 400 | RK3 | 1.25 | 320 | 960 | 0 | — | 960 | 6.09 | 5.488e-10 | 4.42e-12 |
| Taylor–Green P3 64³ [upwind-5] | 400 | RK3 | 2 | 200 | 600 | 0 | — | 600 | 3.83 | 2.263e-09 | 4.42e-12 |
| Taylor–Green P3 64³ [upwind-5] | 400 | RK3 | 2.5 | 160 | 480 | 0 | — | 480 | 3.08 | 1.867e-03 | 4.42e-12 |
| Taylor–Green P3 64³ [upwind-5] | 400 | split | 1 | 400 | 1200 | 1200 | 0.0283 | 1480.0 | 16.74 | 8.247e-08 | 4.42e-12 |
| Taylor–Green P3 64³ [upwind-5] | 400 | split | 2 | 200 | 600 | 600 | 0.0290 | 754.5 | 8.42 | 3.694e-07 | 4.42e-12 |
| Taylor–Green P3 64³ [upwind-5] | 400 | split | 5 | 80 | 240 | 240 | 0.0283 | 319.4 | 3.71 | 2.333e-06 | 4.42e-12 |
| Taylor–Green P3 64³ [upwind-5] | 400 | split | 10 | 40 | 120 | 120 | 0.0285 | 171.6 | 2.25 | 9.450e-06 | 4.42e-12 |
| Taylor–Green P3 64³ [upwind-5] | 400 | split | 20 | 20 | 60 | 60 | 0.0287 | 94.8 | 1.23 | 3.878e-05 | 4.42e-12 |
| Taylor–Green P3 64³ [upwind-5] | 400 | split own max | 36.36 | 11 | 33 | 33 | 0.0316 | 60.0 | 0.60 | 1.351e-04 | 4.42e-12 |
| Taylor–Green P3 64³ [upwind-5] | 1200 | RK3 | 0.5 | 2400 | 7200 | 0 | — | 7200 | 45.31 | 3.289e-11 | 4.70e-12 |
| Taylor–Green P3 64³ [upwind-5] | 1200 | RK3 | 1 | 1200 | 3600 | 0 | — | 3600 | 22.79 | 2.961e-10 | 4.70e-12 |
| Taylor–Green P3 64³ [upwind-5] | 1200 | RK3 | 1.25 | 960 | 2880 | 0 | — | 2880 | 18.25 | 5.828e-10 | 4.70e-12 |
| Taylor–Green P3 64³ [upwind-5] | 1200 | RK3 | 1.5 | 800 | 2400 | 0 | — | 2400 | 15.10 | 1.011e-09 | 4.70e-12 |
| Taylor–Green P3 64³ [upwind-5] | 1200 | RK3 | 2 | 600 | 1800 | 0 | — | 1800 | 11.48 | 2.403e-09 | 4.70e-12 |
| Taylor–Green P3 64³ [upwind-5] | 1200 | RK3 | 2.5 | 480 | 1440 | 0 | — | 1440 | 9.23 | 8.450e-04 | 4.70e-12 |
| Taylor–Green P3 64³ [upwind-5] | 1200 | split | 1 | 1200 | 3600 | 3600 | 0.0283 | 4404.9 | 50.05 | 9.287e-08 | 4.70e-12 |
| Taylor–Green P3 64³ [upwind-5] | 1200 | split | 2 | 600 | 1800 | 1800 | 0.0290 | 2245.1 | 25.10 | 2.917e-07 | 4.70e-12 |
| Taylor–Green P3 64³ [upwind-5] | 1200 | split | 5 | 240 | 720 | 720 | 0.0283 | 940.0 | 10.59 | 1.892e-06 | 4.70e-12 |
| Taylor–Green P3 64³ [upwind-5] | 1200 | split | 10 | 120 | 360 | 360 | 0.0285 | 501.9 | 6.05 | 7.704e-06 | 4.70e-12 |
| Taylor–Green P3 64³ [upwind-5] | 1200 | split | 20 | 60 | 180 | 180 | 0.0287 | 273.8 | 3.32 | 3.174e-05 | 4.70e-12 |
| Taylor–Green P3 64³ [upwind-5] | 1200 | split own max | 36.36 | 33 | 99 | 99 | 0.0282 | 170.3 | 1.83 | 1.161e-04 | 4.70e-12 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 400 | RK3 | 0.5 | 800 | 2400 | 0 | — | 2400 | 15.13 | 2.539e-10 | 3.93e-11 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 400 | RK3 | 1 | 400 | 1200 | 0 | — | 1200 | 7.58 | 2.148e-09 | 3.93e-11 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 400 | RK3 | 1.25 | 320 | 960 | 0 | — | 960 | 6.09 | 4.189e-09 | 3.93e-11 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 400 | RK3 | 2 | 200 | 600 | 0 | — | 600 | 3.83 | 1.720e-08 | 3.93e-11 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 400 | split | 1 | 400 | 1200 | 1200 | 0.0312 | 1470.7 | 16.85 | 1.259e-07 | 3.93e-11 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 400 | split | 2 | 200 | 600 | 600 | 0.0286 | 753.1 | 8.86 | 5.688e-07 | 3.93e-11 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 400 | split | 5 | 80 | 240 | 240 | 0.0294 | 314.0 | 3.58 | 3.683e-06 | 3.93e-11 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 400 | split | 10 | 40 | 120 | 120 | 0.0301 | 168.3 | 2.04 | 1.552e-05 | 3.93e-11 |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 400 | split own max | 18.18 | 22 | 66 | 66 | 0.0287 | 102.1 | 1.09 | 5.420e-05 | 3.93e-11 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 400 | RK3 | 0.5 | 800 | 2400 | 0 | — | 2400 | 15.10 | 8.759e-10 | 2.99e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 400 | RK3 | 1 | 400 | 1200 | 0 | — | 1200 | 7.59 | 4.317e-09 | 2.99e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 400 | RK3 | 1.25 | 320 | 960 | 0 | — | 960 | 6.09 | 7.859e-09 | 2.99e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 400 | RK3 | 2 | 200 | 600 | 0 | — | 600 | 3.83 | 2.829e-08 | 2.99e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 400 | split | 1 | 400 | 1200 | 1200 | 0.0306 | 1487.4 | 16.82 | 8.943e-07 | 2.99e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 400 | split | 2 | 200 | 600 | 600 | 0.0284 | 769.4 | 9.34 | 3.577e-06 | 2.99e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 400 | split | 5 | 80 | 240 | 240 | 0.0287 | 330.4 | 4.02 | 2.249e-05 | 2.99e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 400 | split | 10 | 40 | 120 | 120 | 0.0287 | 175.0 | 2.13 | 9.020e-05 | 2.99e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 400 | split | 20 | 20 | 60 | 60 | 0.0294 | 98.3 | 1.26 | 3.555e-04 | 2.99e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 400 | split | 50 | 8 | 24 | 24 | 0.0285 | 49.6 | 0.64 | 1.980e-03 | 2.99e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 400 | split own max | 57.14 | 7 | 21 | 21 | 0.0290 | 45.0 | 0.44 | 2.478e-03 | 2.99e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 1200 | RK3 | 0.5 | 2400 | 7200 | 0 | — | 7200 | 45.30 | 9.989e-10 | 1.63e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 1200 | RK3 | 1 | 1200 | 3600 | 0 | — | 3600 | 22.78 | 8.114e-09 | 1.63e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 1200 | RK3 | 1.25 | 960 | 2880 | 0 | — | 2880 | 18.26 | 1.585e-08 | 1.63e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 1200 | RK3 | 1.5 | 800 | 2400 | 0 | — | 2400 | 15.10 | 2.735e-08 | 1.63e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 1200 | RK3 | 2 | 600 | 1800 | 0 | — | 1800 | 11.48 | 6.465e-08 | 1.63e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 1200 | split | 1 | 1200 | 3600 | 3600 | 0.0306 | 4456.2 | 50.49 | 1.514e-06 | 1.63e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 1200 | split | 2 | 600 | 1800 | 1800 | 0.0284 | 2289.8 | 26.79 | 6.081e-06 | 1.63e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 1200 | split | 5 | 240 | 720 | 720 | 0.0287 | 979.7 | 11.70 | 3.869e-05 | 1.63e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 1200 | split | 10 | 120 | 360 | 360 | 0.0287 | 520.7 | 6.05 | 1.579e-04 | 1.63e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 1200 | split | 20 | 60 | 180 | 180 | 0.0294 | 289.2 | 3.38 | 6.426e-04 | 1.63e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 1200 | split | 50 | 24 | 72 | 72 | 0.0285 | 143.9 | 1.60 | 3.857e-03 | 1.63e-10 |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 1200 | split own max | 57.14 | 21 | 63 | 63 | 0.0288 | 130.3 | 1.28 | 5.017e-03 | 1.63e-10 |
| slab with pressure 64³ [upwind-5] | 400 | RK3 | 0.5 | 800 | 2400 | 0 | — | 2400 | 15.17 | 7.853e-06 | nan |
| slab with pressure 64³ [upwind-5] | 400 | RK3 | 1 | 400 | 1200 | 0 | — | 1200 | 7.64 | 1.469e-05 | nan |
| slab with pressure 64³ [upwind-5] | 400 | RK3 | 1.25 | 320 | 960 | 0 | — | 960 | 6.12 | 1.054e-05 | nan |
| slab with pressure 64³ [upwind-5] | 400 | RK3 | 2 | 200 | 600 | 0 | — | 600 | 3.86 | 5.071e-05 | nan |
| slab with pressure 64³ [upwind-5] | 400 | split | 1 | 400 | 1200 | 1200 | 0.0285 | 1472.7 | 17.10 | 1.470e-05 | nan |
| slab with pressure 64³ [upwind-5] | 400 | split | 2 | 200 | 600 | 600 | 0.0290 | 750.5 | 8.77 | 5.061e-05 | nan |
| slab with pressure 64³ [upwind-5] | 400 | split | 5 | 80 | 240 | 240 | 0.0303 | 317.1 | 3.75 | 9.908e-05 | nan |
| slab with pressure 64³ [upwind-5] | 400 | split | 10 | 40 | 120 | 120 | 0.0307 | 168.8 | 2.05 | 5.640e-04 | nan |
| slab with pressure 64³ [upwind-5] | 400 | split | 20 | 20 | 60 | 60 | 0.0306 | 90.2 | 1.16 | 4.531e-03 | nan |
| slab with pressure 64³ [upwind-5] | 400 | split own max | 22.22 | 18 | 54 | 54 | 0.0286 | 82.4 | 0.91 | 6.117e-03 | nan |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 400 | RK3 | 0.5 | 800 | 2400 | 0 | — | 2400 | 18.31 | 1.128e-08 | 3.06e-08 |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 400 | RK3 | 1 | 400 | 1200 | 0 | — | 1200 | 9.19 | 2.671e-08 | 3.06e-08 |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 400 | RK3 | 1.25 | 320 | 960 | 0 | — | 960 | 7.37 | 3.662e-08 | 3.06e-08 |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 400 | RK3 | 2 | 200 | 600 | 0 | — | 600 | 4.63 | 8.192e-08 | 3.06e-08 |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 400 | split | 1 | 400 | 1200 | 1200 | 0.0225 | 1453.0 | 18.67 | 2.156e-07 | 3.06e-08 |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 400 | split | 2 | 200 | 600 | 600 | 0.0226 | 747.7 | 9.51 | 8.997e-07 | 3.06e-08 |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 400 | split | 5 | 80 | 240 | 240 | 0.0224 | 313.5 | 3.97 | 5.587e-06 | 3.06e-08 |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 400 | split | 10 | 40 | 120 | 120 | 0.0227 | 168.7 | 2.22 | 2.177e-05 | 3.06e-08 |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 400 | split own max | 18.18 | 22 | 66 | 66 | 0.0227 | 102.4 | 1.23 | 6.808e-05 | 3.06e-08 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 400 | RK3 | 0.5 | 800 | 2400 | 0 | — | 2400 | 18.30 | 1.389e-07 | 1.80e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 400 | RK3 | 1 | 400 | 1200 | 0 | — | 1200 | 9.19 | 3.852e-07 | 1.80e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 400 | RK3 | 1.25 | 320 | 960 | 0 | — | 960 | 7.36 | 5.337e-07 | 1.80e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 400 | RK3 | 2 | 200 | 600 | 0 | — | 600 | 4.63 | 1.031e-06 | 1.80e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 400 | split | 1 | 400 | 1200 | 1200 | 0.0240 | 1475.1 | 18.93 | 7.401e-07 | 1.80e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 400 | split | 2 | 200 | 600 | 600 | 0.0229 | 761.0 | 10.05 | 2.650e-06 | 1.80e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 400 | split | 5 | 80 | 240 | 240 | 0.0239 | 326.6 | 4.32 | 1.549e-05 | 1.80e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 400 | split | 10 | 40 | 120 | 120 | 0.0233 | 174.2 | 2.31 | 6.217e-05 | 1.80e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 400 | split | 20 | 20 | 60 | 60 | 0.0238 | 97.9 | 1.36 | 2.533e-04 | 1.80e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 400 | split | 50 | 8 | 24 | 24 | 0.0252 | 49.7 | 0.71 | 1.593e-03 | 1.80e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 400 | split own max | 57.14 | 7 | 21 | 21 | 0.0246 | 45.1 | 0.48 | 1.976e-03 | 1.80e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 1200 | RK3 | 0.5 | 2400 | 7200 | 0 | — | 7200 | 54.89 | 2.205e-07 | 1.33e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 1200 | RK3 | 1 | 1200 | 3600 | 0 | — | 3600 | 27.55 | 8.063e-07 | 1.33e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 1200 | RK3 | 1.25 | 960 | 2880 | 0 | — | 2880 | 22.07 | 1.289e-06 | 1.33e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 1200 | RK3 | 1.5 | 800 | 2400 | 0 | — | 2400 | 18.30 | 1.785e-06 | 1.33e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 1200 | RK3 | 2 | 600 | 1800 | 0 | — | 1800 | 13.89 | 2.854e-06 | 1.33e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 1200 | split | 1 | 1200 | 3600 | 3600 | 0.0240 | 4407.6 | 56.21 | 1.444e-06 | 1.33e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 1200 | split | 2 | 600 | 1800 | 1800 | 0.0229 | 2264.4 | 29.15 | 5.318e-06 | 1.33e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 1200 | split | 5 | 240 | 720 | 720 | 0.0239 | 967.9 | 12.67 | 2.984e-05 | 1.33e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 1200 | split | 10 | 120 | 360 | 360 | 0.0233 | 517.5 | 6.60 | 1.167e-04 | 1.33e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 1200 | split | 20 | 60 | 180 | 180 | 0.0238 | 286.3 | 3.72 | 4.870e-04 | 1.33e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 1200 | split | 50 | 24 | 72 | 72 | 0.0252 | 144.4 | 1.76 | 3.134e-03 | 1.33e-07 |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 1200 | split own max | 57.14 | 21 | 63 | 63 | 0.0230 | 130.6 | 1.42 | 4.103e-03 | 1.33e-07 |

## 5. Table C3 data — one-step comparator cells from t_s = t0 + 100 Δt_RK3

From the saved Δt_RK3/4 state at t_s to t_s + M Δt_RK3, against the saved state there. RK3: M substeps of Δt_RK3. Split: one Strang step of M Δt_RK3 (refused above its acoustic step).

| case | M | RK3 error | RK3 f | split error | split f / f_heat | split clause |
|---|---|---|---|---|---|---|
| Taylor–Green 128³ [upwind-5] | 2 | 1.199e-13 | 6 | 8.438e-10 | 3 / 3 | ok (max 50.57 Δt_RK3) |
| Taylor–Green 128³ [upwind-5] | 5 | 2.453e-13 | 15 | 8.378e-09 | 3 / 3 | ok (max 50.57 Δt_RK3) |
| Taylor–Green 128³ [upwind-5] | 10 | 3.995e-13 | 30 | 4.293e-08 | 3 / 3 | ok (max 50.57 Δt_RK3) |
| Taylor–Green 128³ [upwind-5] | 20 | 6.440e-13 | 60 | 2.267e-07 | 3 / 3 | ok (max 50.57 Δt_RK3) |
| Taylor–Green 128³ [upwind-5] | 40 | 1.061e-12 | 120 | 1.311e-06 | 3 / 3 | ok (max 50.57 Δt_RK3) |
| Taylor–Green 128³ [upwind-5] | 80 | 1.695e-12 | 240 | — | — | not_run:one_strang_step_exceeds_split_max (max 50.57 Δt_RK3) |
| Taylor–Green 128³ [upwind-5] | 120 | 2.152e-12 | 360 | — | — | not_run:one_strang_step_exceeds_split_max (max 50.57 Δt_RK3) |
| Taylor–Green 128³ [upwind-5] | 150 | 2.403e-12 | 450 | — | — | not_run:one_strang_step_exceeds_split_max (max 50.57 Δt_RK3) |
| Taylor–Green 128³ [upwind-5] | 200 | 2.691e-12 | 600 | — | — | not_run:one_strang_step_exceeds_split_max (max 50.57 Δt_RK3) |
| Taylor–Green 128³ [upwind-5] | 300 | 3.066e-12 | 900 | — | — | not_run:one_strang_step_exceeds_split_max (max 50.57 Δt_RK3) |
| Taylor–Green 64³ [upwind-5] | 2 | 6.509e-12 | 6 | 1.822e-08 | 3 / 3 | ok (max 25.58 Δt_RK3) |
| Taylor–Green 64³ [upwind-5] | 5 | 1.441e-11 | 15 | 2.075e-07 | 3 / 3 | ok (max 25.58 Δt_RK3) |
| Taylor–Green 64³ [upwind-5] | 10 | 2.243e-11 | 30 | 1.232e-06 | 3 / 3 | ok (max 25.58 Δt_RK3) |
| Taylor–Green 64³ [upwind-5] | 20 | 3.495e-11 | 60 | 7.451e-06 | 3 / 3 | ok (max 25.58 Δt_RK3) |
| Taylor–Green 64³ [upwind-5] | 40 | 5.522e-11 | 120 | — | — | not_run:one_strang_step_exceeds_split_max (max 25.58 Δt_RK3) |
| Taylor–Green 64³ [upwind-5] | 80 | 8.483e-11 | 240 | — | — | not_run:one_strang_step_exceeds_split_max (max 25.58 Δt_RK3) |
| Taylor–Green 64³ [upwind-5] | 120 | 9.440e-11 | 360 | — | — | not_run:one_strang_step_exceeds_split_max (max 25.58 Δt_RK3) |
| Taylor–Green P3 64³ [upwind-5] | 1 | 9.250e-13 | 3 | 5.236e-10 | 3 / 3 | ok (max 36.65 Δt_RK3) |
| Taylor–Green P3 64³ [upwind-5] | 2 | 1.849e-12 | 6 | 4.186e-09 | 3 / 3 | ok (max 36.65 Δt_RK3) |
| Taylor–Green P3 64³ [upwind-5] | 5 | 4.611e-12 | 15 | 6.508e-08 | 3 / 3 | ok (max 36.65 Δt_RK3) |
| Taylor–Green P3 64³ [upwind-5] | 10 | 9.186e-12 | 30 | 5.165e-07 | 3 / 3 | ok (max 36.65 Δt_RK3) |
| Taylor–Green P3 64³ [upwind-5] | 20 | 1.821e-11 | 60 | 4.091e-06 | 3 / 3 | ok (max 36.65 Δt_RK3) |
| Taylor–Green P3 64³ [upwind-5] | 50 | 4.405e-11 | 150 | — | — | not_run:one_strang_step_exceeds_split_max (max 36.65 Δt_RK3) |
| Taylor–Green P3 64³ [upwind-5] | 100 | 8.245e-11 | 300 | — | — | not_run:one_strang_step_exceeds_split_max (max 36.65 Δt_RK3) |
| Taylor–Green P3 64³ [upwind-5] | 150 | 1.161e-10 | 450 | — | — | not_run:one_strang_step_exceeds_split_max (max 36.65 Δt_RK3) |
| Taylor–Green P3 64³ [upwind-5] | 200 | 1.468e-10 | 600 | — | — | not_run:one_strang_step_exceeds_split_max (max 36.65 Δt_RK3) |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 1 | 3.112e-11 | 3 | 7.849e-09 | 3 / 3 | ok (max 18.39 Δt_RK3) |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 2 | 6.890e-11 | 6 | 5.734e-08 | 3 / 3 | ok (max 18.39 Δt_RK3) |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 5 | 1.521e-10 | 15 | 7.323e-07 | 3 / 3 | ok (max 18.39 Δt_RK3) |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 10 | 2.752e-10 | 30 | 4.839e-06 | 3 / 3 | ok (max 18.39 Δt_RK3) |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 20 | 5.127e-10 | 60 | — | — | not_run:one_strang_step_exceeds_split_max (max 18.39 Δt_RK3) |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 50 | 9.142e-10 | 150 | — | — | not_run:one_strang_step_exceeds_split_max (max 18.39 Δt_RK3) |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 75 | 1.236e-09 | 225 | — | — | not_run:one_strang_step_exceeds_split_max (max 18.39 Δt_RK3) |
| Kelvin–Helmholtz lowest stiffness 64³ [upwind-5] | 100 | 1.345e-09 | 300 | — | — | not_run:one_strang_step_exceeds_split_max (max 18.39 Δt_RK3) |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 1 | 5.356e-11 | 3 | 2.357e-08 | 3 / 3 | ok (max 57.92 Δt_RK3) |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 2 | 9.497e-11 | 6 | 1.749e-07 | 3 / 3 | ok (max 57.92 Δt_RK3) |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 5 | 1.734e-10 | 15 | 2.219e-06 | 3 / 3 | ok (max 57.92 Δt_RK3) |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 10 | 2.354e-10 | 30 | 1.340e-05 | 3 / 3 | ok (max 57.92 Δt_RK3) |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 20 | 3.053e-10 | 60 | 7.193e-05 | 3 / 3 | ok (max 57.92 Δt_RK3) |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 50 | 5.340e-10 | 150 | 6.165e-04 | 3 / 3 | ok (max 57.92 Δt_RK3) |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 100 | 1.281e-09 | 300 | — | — | not_run:one_strang_step_exceeds_split_max (max 57.92 Δt_RK3) |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 150 | 2.590e-09 | 450 | — | — | not_run:one_strang_step_exceeds_split_max (max 57.92 Δt_RK3) |
| Kelvin–Helmholtz largest Mach 64³ [upwind-5] | 200 | 3.459e-09 | 600 | — | — | not_run:one_strang_step_exceeds_split_max (max 57.92 Δt_RK3) |
| slab with pressure 64³ [upwind-5] | 1 | 1.578e-08 | 3 | 1.563e-08 | 3 / 3 | ok (max 22.34 Δt_RK3) |
| slab with pressure 64³ [upwind-5] | 2 | 3.091e-08 | 6 | 2.520e-07 | 3 / 3 | ok (max 22.34 Δt_RK3) |
| slab with pressure 64³ [upwind-5] | 3 | 4.530e-08 | 9 | 1.267e-06 | 3 / 3 | ok (max 22.34 Δt_RK3) |
| slab with pressure 64³ [upwind-5] | 5 | 7.158e-08 | 15 | 9.609e-06 | 3 / 3 | ok (max 22.34 Δt_RK3) |
| slab with pressure 64³ [upwind-5] | 10 | 9.009e-07 | 30 | 1.485e-04 | 3 / 3 | ok (max 22.34 Δt_RK3) |
| slab with pressure 64³ [upwind-5] | 20 | 9.493e-07 | 60 | 2.236e-03 | 3 / 3 | ok (max 22.34 Δt_RK3) |
| slab with pressure 64³ [upwind-5] | 50 | 4.604e-05 | 150 | — | — | not_run:one_strang_step_exceeds_split_max (max 22.34 Δt_RK3) |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 1 | 2.553e-10 | 3 | 1.147e-08 | 3 / 3 | ok (max 18.39 Δt_RK3) |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 2 | 3.549e-10 | 6 | 8.119e-08 | 3 / 3 | ok (max 18.39 Δt_RK3) |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 5 | 9.062e-10 | 15 | 9.636e-07 | 3 / 3 | ok (max 18.39 Δt_RK3) |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 10 | 5.334e-09 | 30 | 5.875e-06 | 3 / 3 | ok (max 18.39 Δt_RK3) |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 20 | 6.099e-09 | 60 | — | — | not_run:one_strang_step_exceeds_split_max (max 18.39 Δt_RK3) |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 50 | 7.236e-09 | 150 | — | — | not_run:one_strang_step_exceeds_split_max (max 18.39 Δt_RK3) |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 75 | 7.885e-09 | 225 | — | — | not_run:one_strang_step_exceeds_split_max (max 18.39 Δt_RK3) |
| Kelvin–Helmholtz lowest stiffness 64³ [WENO5-Z] | 100 | 9.664e-09 | 300 | — | — | not_run:one_strang_step_exceeds_split_max (max 18.39 Δt_RK3) |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 1 | 8.616e-10 | 3 | 3.319e-08 | 3 / 3 | ok (max 57.92 Δt_RK3) |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 2 | 1.330e-09 | 6 | 2.414e-07 | 3 / 3 | ok (max 57.92 Δt_RK3) |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 5 | 7.161e-09 | 15 | 2.947e-06 | 3 / 3 | ok (max 57.92 Δt_RK3) |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 10 | 9.743e-09 | 30 | 1.704e-05 | 3 / 3 | ok (max 57.92 Δt_RK3) |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 20 | 1.607e-08 | 60 | 8.808e-05 | 3 / 3 | ok (max 57.92 Δt_RK3) |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 50 | 3.259e-08 | 150 | 7.046e-04 | 3 / 3 | ok (max 57.92 Δt_RK3) |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 100 | 5.532e-08 | 300 | — | — | not_run:one_strang_step_exceeds_split_max (max 57.92 Δt_RK3) |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 150 | 1.660e-07 | 450 | — | — | not_run:one_strang_step_exceeds_split_max (max 57.92 Δt_RK3) |
| Kelvin–Helmholtz largest Mach 64³ [WENO5-Z] | 200 | 2.447e-07 | 600 | — | — | not_run:one_strang_step_exceeds_split_max (max 57.92 Δt_RK3) |

## 6. Consistency checks

- KHm_64 at 400: reference-check p = 1.97 outside [2.5, 3.5]
- SLABprm_64 at 400: reference-check p = -0.20 outside [2.5, 3.5]
- KHr_64_wz at 400: reference-check p = 0.45 outside [2.5, 3.5]
- KHm_64_wz at 400: reference-check p = 0.83 outside [2.5, 3.5]
- KHm_64_wz at 1200: reference-check p = 1.41 outside [2.5, 3.5]
