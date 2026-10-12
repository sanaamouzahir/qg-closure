# E31 orders, v2 (coordinator, 2026-10-12)

Spec: `spec/E31_spec.md` (Sanaa, version 2, binding). The v1 spec and orders are in `quarantine/v1_superseded_20261012/` and must NOT be used. Current deliverable: **Stage 0 on every case with Tables A, B, C**, plus the laptop/preparation items the transition note keeps (Hermite numerators + checks, quartic numerators + ρ maps incl. θ = 0.8, WENO5-Z references and comparators, real-arithmetic cost of the complex factor solves). Nothing from Stages 1–4 runs in 3D yet. Withdrawn items (spec §0 "Later items") are not run.

## Declared interpretations (coordinator; reported as deviations)
- **J1 — pair orders.** Table B's pairs with a non-factor-2 ratio (2→5, 5→10) use $p=\ln(e_2/e_1)/\ln(M_2/M_1)$. Where a ladder has no M = 1 (heaters, Taylor–Green 128³ and 64³), the lowest available pairs of its ladder are reported instead, labelled.
- **J2 — reference reuse.** An existing reference may be reused only if it has the same f (reconstruction, limiters, κ, grid), covers the full (extended) window, ran with the deterministic flag, and saved the states required by §3 (every multiple of Δt_RK3 in the ladder, plus $t_s=t_0+100\,\Delta t_{\rm RK3}$ and $t_s-M\Delta t_{\rm RK3}$ for the one-step errors). Otherwise rerun. Comparator cells (RK3 at its ladder, split) are always rerun with the flag (their walls enter Table C).
- **J3 — one-step error history.** "Exact history from the reference" = $u(t_s-\Delta t)$, $u(t_s)$ and their $f$ from the saved reference states.

## Amendment 1 — reconstruction arms (Sanaa, 2026-10-12)
"For the clouds and blast runs, let's also have all of the tests in the spec run with linear weights as well … so all cases get ran with linear weights; Blast, cloud and Kelvin–Helmholtz additionally get all of the tests with WENO reconstruction."
- **Every case** runs every test with **linear upwind-5** weights (ours, RK3 ladder, split ladder, references with the h/2 check, one-step cells, tight solve) — for cloud and blast this is an added arm.
- **Shocked cloud, blast, and both Kelvin–Helmholtz states** additionally run **every test with WENO5-Z** (as coded, exponent 1, ε = 1e-30), with their own WENO5-Z references and comparators.
- Reconstruction is a column in every entry and every table; Tables A–C are produced per (case, reconstruction); never mix reconstructions within a comparison.
- WENO5-Z is selected only through lane K's helpers `code/K/k_comp.py` (`weno5z_switch()`, `recon_info_wz()`); the linear arm keeps the E26 `LinState`. Each entry asserts its live stencil. For Kelvin–Helmholtz, check which reconstruction the stored lane f corresponds to before using the f-identity assert, and state it.
- Lane split: K adds the linear arm for cloud and blast (refs, comparators, ours); DS adds WENO5-Z refs/comparators for both Kelvin–Helmholtz states; S adds WENO5-Z ours for both Kelvin–Helmholtz states; R makes the runner and tables module reconstruction-aware.

## Shared infrastructure (one of each — no lane builds its own copy)
- **Stage-0 runner** (lane R): `code/e31_run.py` — Table 1 exactly (spec §2), interim ramp start (§4.2), pe_pfloor, WENO5-Z switch for K, tight-solve mode ($\|G\|\le10^{-9}\|G^0\|$, cap 50), one-step-error mode (history from reference states), per-step logs ($n_p$, inner per pass, clauses, heat-CG its per $M^{-1}$, n_f by purpose, item5 applied, wall device-synced, compile excluded), f-law check per step, asserts: RK3 start forbidden, band off, deterministic flag set before jax import. Built on the existing E27/E30 code (c1_gate.py, o2_cg.py make_stall2(guard=True), e30_gpu.py, e8_step.py, e10_reuse.py, e25_guard.py). Lane R posts "RUNNER READY <sha>" in LOG.md after a smoke cell on every case.
- **Comparator/reference runner**: reuse the E26/E30 RK3 and corrected-split code; lanes D and C extend it with state saving and the RK3 ladder {1, 1.25, 1.5, 2, 3}; the split's f_heat calls and the measured wall ratio t(f_heat)/t(f).
- **Tables module** `code/e31_tables.py` (lane R after its ladders): Tables A, B, C per spec §4.4 from result entries only, using `E27/code/o1_cost_equal.py` conventions (interpolation only, no extrapolation, cells < 5 steps excluded, "outside the curve: comparator error e, cost f").

## Lanes (background Opus agents)
| lane | scope now | GPU |
|---|---|---|
| R — runner + H ladders | build/smoke the Stage-0 runner; then ours on strong heater, weak heater, hot bump ladders; identity check §4.3; then the tables module | mit_normal ×1 |
| S — smooth ladders | ours on Taylor–Green 128³/64³, P3, both Kelvin–Helmholtz, slab (production + tight solve at 2, 5, 10); one-step cells for S; identity check | mit_normal ×1 |
| K — shock family | WENO5-Z references (h/4, h, h/2; blast h/8), RK3 ladder, split ladder, state saving; then ours on cloud and blast (production + tight at 2, 5, 10; limiter-count log on the blast); one-step cells for K | preemptable ×1 |
| DH — references + comparators, H | strong heater (h/4 to 13500, h/2 and h/8 to the window ends), weak heater (to 4050, h and h/2 check), hot bump (check), state saving; RK3 ladders; split ladders + own max; one-step comparator cells | preemptable ×1 |
| DS — references + comparators, S | same for Taylor–Green 128³ (order + 1200 windows) and 64³ (200 + 600), P3 (to 1200), both Kelvin–Helmholtz (KHm to 1200), slab (h/8 attempt) | preemptable ×1 |
| P — preparation | Hermite step-1 numerators for both denominators + machine checks (spec §5.2); quartic numerators + blend + ρ maps for θ ∈ {0.5, 0.6, 0.7, 0.8} on both denominators (existing `code/f_quartic_design.py`, `f_stab_map.py`, `results/F/` from the stopped v1 lane: verify before reuse); real-arithmetic complex factor solves + cost cells (spec §6.3: strong 450×, weak 300×, TGV128 40×, 120×) | preemptable ×1 (shared, light) |

mit_preemptable = `-p mit_preemptable --gres=gpu:l40s:1`, REQUEUE: only restartable jobs with checkpoints (references longer than a few hours MUST checkpoint and resume). mit_normal_gpu: L40S pinned. Read squeue's nice column before submitting; never take another lane's GPU.

## Binding rules (every lane)
- ORCD only via `experiments/E27_order4_recovery/code/orcd_call.sh` (exit 97/98 → stop all ORCD work, never retry a login, never touch the markers, report). Never JAX on the login node; never scontrol hold/show job; code goes to ORCD by the existing deploy scripts.
- float64; no positivity clipping; deterministic flag on every run; never delete data (quarantine/); kill only job IDs/PIDs you started (no name-based kills).
- One change per cell. Failures are results; failed cells quote the last valid checkpoint.
- Consistency check before any verdict: totals = start + steps; f-law per step; errors monotone in M or explained; every ratio recomputed; reference check p = log2(R−1) with e_ref printed beside every error; a contradiction among numbers is a STOP — log it and report it.
- Every run described: case, scheme, M × Δt_RK3 and value, Δx, window, start, raw f AND wall.
- Incidents → `C:\Users\mouza\Downloads\qg-closure\docs\INCIDENT_LOG.md` and `LOG.md` (entries prefixed with the lane letter, dated EDT).
- Results under `results/<lane>/…` as one JSON entry per cell; reports under `report/`.
- Commit only your own files with explicit paths; NEVER add a co-author trailer or any "Generated with Claude" line.
- Wait for jobs with the Monitor tool or polling at ≥ 10-minute intervals; do not return while work is queued unless blocked. Return a terse report (≤ 20 lines, numbers with reference and window) when your scope is complete or blocked, or when something needs Sanaa.

## Amendment 2 — deferred-pass counter (Sanaa, E32 spec addendum, 2026-10-12)
Report the number of deferred passes (stall2g) per cell in every E31 cell from now on; it is a free counter. It is a column in every per-case ladder table and in Tables A–C notes.

## Amendment 3 — Sanaa's rulings 2026-10-12
Full text: `spec/E31_rulings.md` (supersedes the cited spec lines; the spec itself is unchanged).
- **Hermite start:** accepted; the oracle-percentage rules (§5.2, §5.4) are replaced by: excess over oracle scales as Δt⁵, is at most one regular step's local error, and the 3D Stage-1 tables decide against ts1/ts2/ramp (oracle comparison kept as a measurement only).
- **pe_pfloor quartic numerators (§8.2):** keep as derived, do not change P; record the 1.0e-3 shift of the x = 0 values (price of quartic exactness; cubic order intact).
- **Blend θ (§8.3):** Stage 4 runs θ = 0.6 and θ = 0.7 side by side on every case, with the ρ-map margin θ* − θ printed beside each (θ = 0.7 margin only 0.014–0.019).
- **Complex solves (§6.3, B2b):** closed — COCG in complex arithmetic is cheapest, so pe_run's 12–25 % wall advantage over pe_pfloor is intrinsic to the set; prep GPU timings only quantify it.
