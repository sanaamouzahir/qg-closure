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

## Spec update 2026-10-12: E31 v2.2 (coordinator audit, 19:35 EDT)
Pointer: `spec/E31_spec.md` **version 2.2 (18:55)** is the single current text (incorporates rulings 1–8; superseded copy `quarantine/v2_superseded_20261012/E31_spec_v2.md`). Index: `experiments/SPEC_INDEX.md`. Lanes re-read the whole file (version line + changelog). The v2 "Declared interpretations" J1–J3 and Amendments 1–3 above stay valid; Amendment 1 is now spec §1 text; TIGHT is replaced by `+conv` (§4.4).

Audit of the runner `code/e31_run.py` at d9b55189 (+ tables `code/e31_tables.py`; comparator drivers DS/K/DH checked only where v2.2 touches them). Status: **IMPL** = implemented (file:line); **REPORT** = reporting/bookkeeping only, no numerical change; **NUM** = numerics change not implemented in the default path.

| # | v2.2 requirement | status | where / note | owner |
|---|---|---|---|---|
| 1 | §1 reconstruction arms; settings follow the family whatever the reconstruction (KH + WENO5-Z keeps S settings) | IMPL | family fixed per case (e31_run.py:127–130, `fam="S"` for KHr/KHm); arm, class, τ_in, guard from the family (587–601), asserted (571–577); WENO5-Z only via k_comp (533–551). The KHr WENO5-Z 10× first-ramp-step stall is a reconstruction finding (lane S, recorded) | — |
| 2 | §1 acoustic CFL of every rung (all three schemes) | IMPL (recorded) / REPORT (tables) | ours: per step 1036, per cell 1062, at u0 925; comparators record cfl_ac (DS/DH/K drivers). The ladder table (`e31_tables.py:498`) has no acoustic-CFL column (Table A shows it at the ceiling only) | R (tables) |
| 3 | §3 oracle states per rung (ruling 5) | IMPL | oracle mode 885–909; DH/DS/K saved t0 + every rung (LOG) | — |
| 4 | §4.2a one reset routine at every change of size, one log line naming what it cleared | IMPL (new runs) | `size_change_reset` 823 (called at 893 between ramp steps of different size, 933 at the switch to Δt). Bookkeeping only: every step was already a fresh object (ruling-7 audit, 27/27 steps bitwise in fresh-process replay). Cells run before d9b55189 have no such log line, so §4.3(a)'s "log line in every cell" can be met only for new cells; for old cells the audit is the evidence | R |
| 5 | §4.2a GCRO kept space cleared at every change of size | IMPL | new step object per step (E10 l.409, `Kept` local; measured kept_at_start = 0) | — |
| 6 | §4.2a weight polynomials / Δt-scaled arrays / heat-factor caches rebuilt | IMPL | per step (audit, LOG [R] 19:00) | — |
| 7 | §4.2a item-5 extrapolation on actual spacings | IMPL (moot) | one stored slope across every size change (893/933 → init_mem with one q); two-slope extrapolation only from the 2nd Δt step, spacing Δt, so the formula is 2Ṅ_n − Ṅ_{n−1} | — |
| 8 | §4.2a "last three accepted e" floor rescaled by (Δt_new/Δt_old)^5 | IMPL (admitted alternative) | cleared at every change (ramp steps `[]` at 901, march restarts `[]` at 1020); §4.2a: "clearing them would also be admissible" | — |
| 9 | §4.2a e_est on actual node spacings | IMPL in effect; formula differs from the spec text | the runner's history never holds ramp nodes (after the ramp: u(t0), u(t0+Δt), 932), so every e_est window is uniform with the step's own size (formula tags 912–913, 1025–1026). The coded estimator is the confluent one (`E8.../e8_formulas.eest2_vec`: N_{n+1}, Ṅ_{n+1} at the iterate + N_n, N_{n−1}, N_{n−2}; step-1 form with Ṅ_n), not the five-accepted-node divided difference §4.2a writes. Lane R asserts uniform spacing instead of coding a non-uniform formula that is never reached. See inconsistency (b) | Sanaa (reading); R (assert) |
| 10 | §4.2a (ii): the ts1 node t0 − h_r is not an accepted node and must not enter e_est | **NUM, not implemented** | ramp step 0 uses the step-1 fallback with N_{n−1} from the ts1 history (878: un1 = u0 − h_r f0), the Taylor-defect node (ii) excludes. This inflates ramp-step-0 e_est by about (7/1440)·3h_r³·‖N̈‖ and loosens E1 there (the guard ‖G_k‖ ≤ c‖G⁰‖ still binds). It conflicts with (iii) "fallback stays as coded": see inconsistency (c). Affects ramp step 0 of every Stage-0 cell, hot bump included | R, after Sanaa reads (c) |
| 11 | §4.2a / Table 1: implicit-Euler predictor (I − hL)u^P = u_n + hN_n on ramp steps (hot bump: u0 = u_n) | **NUM, implemented behind a switch, default OFF** | `install_ramp_predictor` 846 (pred_exactL_pc with (u_{n−1}, N_{n−1}) := (u_n, N_n) and dt := 1.5h, which is exactly IE; same solver and cost); switch `RAMP_PREDICTOR` 819 = "sbdf2". Every completed Stage-0 cell ran SBDF2 on its ramp steps (u_{n−1} = u(t0) at the step's own spacing, or the ts1 node on ramp step 0) | R (flip on the coordinator's word) |
| 12 | §4.2a predictor history node at the first Δt step = u(t0), not u(t0+Δt/2) | IMPL | 932 (hist un1 = u0 after the ramp); the SBDF2 predictor reads hist un1 (E8 e8_step.py:256–259) | — |
| 13 | §4.3(a) reset audit reported per quantity of the §4.2a table | IMPL | LOG [R] 19:00 (ruling 7); verdict: no defect | — |
| 14 | §4.3(b) ramp-cell re-check from the logs, for EVERY Stage-0 cell (e_est jump > 10× over the first four Δt steps vs the next four; j=2 vs j=3 inner > 2× or ‖G1‖/‖G0‖ > 10× worse) | REPORT, partly done | lane S: in `report/stage0_S_steps.md` (one flag: TGVL_64 5×, e_est drops 11× from j=3 to j=4). Lanes R (H family) and K: still to do, offline from the step records | R, K, S |
| 15 | §4.4 converged-solve rule replaces the tight target in Table B (ruling 8) | IMPL | `make_dconv_rule` 489, `install_conv` 516, `+conv` ids; the tables read ours-conv (`e31_tables.py:129`); TIGHT ids stubbed `not_run:superseded_by_conv` | S, K rerun 2/5/10 `+conv` |
| 16 | §4.4 per-step columns in every cell table (clause, passes, deferred, e_est, ‖G⁰‖, first-pass inner) + per cell: deferred total and acoustic CFL | REPORT | all recorded per step (step_*.json: stop_fired, passes, deferred_passes, e_raw_final + e1_log, G0, inner_its_per_pass[0]; ramp steps via KEEP_RAMP 811). `e31_tables.py` has no per-step table and no acoustic-CFL column in the ladder table (lane S's own report has both) | R (tables) |
| 17 | §4.4 / §5.4 pair orders and p_start for non-doubling rungs (ruling 6) | IMPL | `e31_tables.py`: j1_pairs 382, start_columns 523 | — |
| 18 | Comparators and references (DS/DH/K) | no change | v2.2 touches only acoustic-CFL recording (present) and oracle states (present) | — |

**Rerun question.** The only clause on reruns is in §4.3: *"A cell is rerun only if the audit finds the corresponding reset missing; then every affected cell is rerun with the reset in place, and the incident is logged."* The audit found no missing reset (items 4–8 present; replay bitwise). Items 10 and 11 are not resets. The predictor is not in the §4.2a reset table: it is the Newton start of Table 1. The ts1-node use is the coded fallback that §4.2a (iii) keeps. So **under the spec's own clause no Stage-0 cell is rerun**. But every completed Stage-0 cell deviates from v2.2 Table 1 on its ramp steps:
- SBDF2 instead of the implicit-Euler predictor on every non-hot-bump cell (laptop copy: 75 of the 84 OURS entries of lanes R and S, plus every ORCD-side cell of lanes S and K and every +conv cell so far);
- the ts1-node e_est on ramp step 0 of every cell (all 84, hot bump included).

The accepted step changes only through the solve tolerance. Ramp passes and f can move by about one pass per ramp step (the spec's version line says nothing in v2.2 does that: inconsistency (a)). **Coordinator ruling pending Sanaa:** either (A) flip `RAMP_PREDICTOR` to "ie" now and list the Stage-0 cells as "ramp predictor SBDF2 (pre-v2.2)" in the deviation list, or (B) rerun Stage 0 with IE. Until Sanaa answers, lanes keep the default, so that Stage 0 uses one predictor and no table mixes the two.

**Spec inconsistencies (for Sanaa's reviewer; spec not edited).**
- (a) The version line says "none changes a run's f or wall". But the §4.2a implicit-Euler ramp predictor does: §4.2a itself says "at most a pass more on a ramp step".
- (b) §4.2a describes e_est as the plain fourth divided difference of five accepted N values, and says rule (i) is "bit-identical to every recorded cell". The coded estimator is the confluent (Hermite) one: it uses N_{n+1} and Ṅ_{n+1} at the current iterate plus three accepted values (step-1 form: with Ṅ_n). A literal implementation of §4.2a would change every constant-Δt step. The spacing-aware version that keeps (i) true is the confluent divided difference on the actual spacings. Also, the case §4.2a says "matters" (ramp nodes inside the five-node window) never occurs in this runner, whose history never holds ramp nodes.
- (c) §4.2a (ii) excludes the ts1 node, while (iii) keeps the coded fallback. On ramp step 0 that fallback is exactly what uses the ts1 node: only t0 and the iterate are accepted there, so no fourth difference exists without it.
- (d) E33 §1 says "Reconstruction per family as in E31 (linear on H and S, WENO5-Z on K)". This contradicts E31 v2.2 §1: linear on every case, with WENO5-Z as an added arm on the cloud, the blast and both KH states.
- (e) E33 T4a names "slab 50× and 100×", but the slab ladder (§1) stops at 50.

## ORCD access rule, 2026-10-13
- No per-lane ORCD pollers (cause of the 09:26 EDT refused login: DH's `hourly_dh.sh` polling every 10 min).
- ORCD status comes only from the 2-hourly coordinator heartbeat and from a lane's own job-submission/fetch calls.
- Never more than one ORCD call per lane per 30 minutes.

## Plan before Stage 1 (Sanaa ruling 25, 2026-10-14 evening; verbatim in spec/E31_rulings.md)
"Before stage 1: the convergence checks, weno fixes, and adding the approved cheap wins to the scheme (which becomes our new base scheme), with exact products and measuring the wall time and f calls /3 since jvp costs 3 f instead of 1 [for] fd. … Once the pre stage 1 runs complete and their results [are] approved > move to stage 1 with that locked scheme and continue evaluating results and add-ons."
1. Spatial convergence checks (CDX), nice 0 (ruling 24: priority over the WENO fixes).
2. WENO fix options on the WENO-needing cases (WRES), nice 100.
3. Cheap wins (WINS: +e1f03, +e1f1, +fftpc; rulings 19, 23) on every case, exact base, ramp start, nice 200.
4. New base = locked scheme + exact products + the wins that win on EVERY case + the approved WENO fix. Then Stage 1 on that base.
Accounting (coordinator's reading, Sanaa to correct): one tangent = one FD-equivalent f; tangent wall / 3: f_eq3 = f_true + n_tan, W_eq3 = W_true - (2/3) n_tan t_tan (t_tan = the cell's measured median tangent wall). Raw and FD-equivalent columns side by side. Parked: block orthogonalisation (ruling 22); dropped: item 5 (ruling 20); chord-kept arm superseded (ruling 21).

Correction (Sanaa ruling 26, 14 Oct late; verbatim in spec/E31_rulings.md): "Everybody gets exact products, but the wall and f count should count as if we had FD not exact JVP." Accounting = E36 §3 FD-equivalent (family FD f-law on the run's n_p, n_K; tangent wall replaced by FD-f wall), headline, raw beside. The "tangent = 1 f, wall / 3" reading above is WITHDRAWN. Reconstruction: linear upwind-5 on every case now (+lin on cloud, blast, slab, weak heater); their WENO5-Z versions get the same add-ons once the WENO fix is approved (held queue code/queue_R_wins_weno_held.txt).

## Overnight scheduling (Opus, 2026-10-14 night; overnight orders 20261014)
Constraint: mit_normal_gpu allows 2 GPUs per user (QOSMaxGRESPerUser). The old main e31_R chain is parked (code/queue_R.txt holds no ids; old ids in code/queue_R_parked_20261014_night.txt), so it exits after its in-flight entry and frees its slot.
- mit_normal_gpu (the 2 slots, nice 0): spatial convergence only. CDX chain (queue_R_cloud_dx.txt) and the DXALL chain (prep 25879400 -> chk -> dsref/dhref -> cells on queue_R_dxall.txt, DH/dh_job_dxa.slurm). Top priority (ruling 24); not preemptable, so dx references are never lost mid-run.
- mit_preemptable with requeue: WRES (queue_R_wres.txt, E31_NICE=100) and WINS (queue_R_wins.txt, E31_NICE=200), via e31_job.slurm:
  `SBATCH_REQUEUE=1 sbatch -J e31_WRES -p mit_preemptable --requeue --nice=100 --export=ALL,E31_LANE=R,E31_QUEUE=queue_R_wres.txt,E31_NICE=100 e31_job.slurm` (WINS likewise: -J e31_WINS, nice 200, queue_R_wins.txt).
- Requeue safety of e31_job.slurm, checked by reading it and e31_run.py:
  - Skip-if-done: --next skips any id with a recorded entry JSON, written atomically at the end of the entry, so a preempted entry is simply rerun from scratch. No partial record exists.
  - Claims: a claim file stores the job id. A requeued job keeps its SLURM_JOB_ID, so claimed_by_other() is False for its own claim and it re-claims. Another live chain still cannot take the entry.
  - Successor: it is submitted only if no PENDING job of the same name exists, so a requeue does not duplicate the chain. The successor keeps the partition (-p $SLURM_JOB_PARTITION).
  - Caveat 1: the successor's sbatch line does not pass --requeue. Hence SBATCH_REQUEUE=1 at submit time: --export=ALL carries it into the job, and the in-job sbatch honours it. No code change, and the file is not edited while chains run on it.
  - Caveat 2: attempts_bump(+1) happens before the run and is not undone on preemption. An entry preempted 3 times is recorded not_run:attempts_exhausted (MAX_ATTEMPTS = 3). For WINS, put the long ceilings (HOT_64 x2450, H1 ext) late, as the builder already does. If an id shows attempts_exhausted, Opus re-queues it under a fresh id, or onto mit_normal_gpu after CDX/DXALL finish.
  - The identity cell heads each queue (WRES SMOKE|TGVm_64|x10|n8, WINS n21). It is cheap, so a rerun after preemption costs nothing.
- Blockers, not scheduling: WINS tokens are not wired in the e31_run.py read at 21:5x (65 of 67 ids refused; LOG). Do not launch WINS until the WINS runner code is deployed. WRES has also been running on the laptop (RAM-limited), and claims do not span laptop and ORCD. Launch WRES on ORCD only for the rungs the laptop has not started, or accept duplicate work.
- After CDX and DXALL drain, give their slots to the Stage-1-per-case chains on the new base (S1T), on mit_normal_gpu with nice 0.
