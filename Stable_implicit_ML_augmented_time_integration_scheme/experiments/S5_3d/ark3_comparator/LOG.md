# LOG — 3-D ARK3 comparator (spec experiments/S5_3d/spec/ARK3_COMPARATOR_3D_spec.md v2, 1 Nov 2026)

Branch ark3-comparator-3d-20261101. Opus coder. Plain Unicode.

## 1. Base (why)
- Jobs whose outputs this job reads and must match: 27564772 (full-T, tree 42aed9cf) and 27483236 (high-q costing, tree
  e358c11c). Part C builds on the fallback study's switch substep_net (6e6a7660, branch fbstudy-3d-20261101).
- None of the three is an ancestor of another (42aed9cf branches off f676999e + 0d9076d3; e358c11c and 6e6a7660 off
  the cost3d line). So: branch at 42aed9cf, merge e358c11c (3551cd28; only conflict docs/INCIDENT_LOG.md, both sides
  kept), merge 6e6a7660 (30bea93f; clean).
- What this gives: rhem3.py at 42aed9cf = e358c11c (sha f933a301…); 6e6a7660 adds the substep_net switch (bit-identical
  off, its own test). c3d.py = 6e6a7660's (e358c11c + substep_net / detail, defaults unchanged). ft3d.py = 42aed9cf.
  ark3.py = integrators/baseline/ark3.py, unchanged on all three.
- Side effect: the older slurm files of the merged studies (c3d*.slurm, ft3d.slurm, fbs.slurm) carry gates of their own
  trees; in this tree c3d.py / rhem3.py changed, so their gates would STOP. They are not run from this tree. Not restamped.

## 2. What was added (reuse first)
- rhem3.py (part C, default = bit-identical):
  - option fallback_schedule 'ramp' (default; dt·(1/16, 1/16, 1/8, 1/4, 1/2)) | 'halves' (dt/2, dt/2). The existing
    nested halving of a failed piece is the recursion Sanaa asked for: a rejected half → two quarters, the other half
    untouched (e.g. dt/4, dt/4, dt/2), depth ≤ 4. NN2 in both halves = substep_net 'on' (6e6a7660).
  - option piece_reject: the named rejection rule of a fallback piece. 'substep_1d' (default, today): the one-step
    member's solver rules — rate > picard_rate (0.9) after 3 refreshes, 60 passes, a non-finite iterate, an
    inadmissible / non-finite end state, a solver exception. 'rate_gt1' = the same + a pass rate > 1 rejects at once
    (the full-step g7 attempt's rule 7a analogue). The job uses the default; the report counts each rule that fires.
  - Which map each piece solves: the one-step member (Padé (2,3) denominator, one_step_1d numerators, L at the iterate
    + refreshes), NOT the g7 three-step map; the full-step attempt keeps the g7 map and g7 rules (rate > 1 rejects at
    once, slow-pass rule, 60-pass cap). Unchanged.
  - piece_log (record only, None by default): per fallback piece — size, start, depth, passes, per-pass rates, net calls
    and their pass indices, refreshes, ok / rule / reason, its own ledger counts, device-synced wall, end state.
  - Hooks (clean, unchanged behaviour): _piece_initial_iterate (today's 'auto' guess, u0 if inadmissible) and
    _piece_net_history (the net's history before pass 0: none; the net acts from pass 1 when the gate secant > 0.2).
- c3d.py: make_scheme(fallback_schedule), completed_step(fallback_schedule, pieces) (per-piece wall = median over the
  timed replays, feature builds excluded as for the step), ark3_ladder(subs). Defaults = the earlier output.
- experiments/S5_3d/ark3_comparator/: a3c.py (driver, parts A/B/C), a3c_report.py, a3c_stages.sh, a3c_stamp.py,
  a3c.slurm (ONE job), test_a3c.py.

## 3. Ladders (pre-registered in a3c.py; M = dt / h_RK3, the tables show dt)
- Fixed = 1 h_RK3 (+ 1–2 small rungs) + every Picard rung of 27564772; extension in order while the previous rung is
  stable and its error at T does not exceed the largest Picard / Picard + NN2 error at T in both norms; M ≤ c_end.
- KH 1, 2.5, 5, 10, 15, 20, 25, 30, 40 | ext 60, 80, 100, 133, 200, 400 (window 400 h_RK3).
- TGV 1, 2.5, 5, 10, 20, 25, 30, 40, 50 | ext 75, 100, 133, 200, 400 (400).
- strong heater 1, 3, 10, 28.25, 56.5, 113, 170, 226, 300, 400 | ext 600, 800, 1131, 1696, 3393 (3393).
- weak heater 1, 3, 10, 16.75, 33.5, 67, 100, 134, 200 | ext 300, 505, 1010 (1010).
- hot bump 1, 2, 4, 16, 50, 100, 200, 400, 800, 1550 | ext 3100, 6200 (6200).
- RK3 probe 2.5, 3, 4, 6 on the strong / weak heater and hot bump (Q1a M 3 repeats a 27564772 row: a same-code check).
- Part B: ARK3 n_sub 1, 2, 4, 8, 16, 32, 64 per formula step dt (c3d's ARK3_SUB was 1–8: too short to bracket).

## 4. Decisions
- Prices: the read-only price tables of the jobs compared against (27564772 for part A, 27483236 for B/C), same GPU model
  (L40S asserted at job start). No new price stage: the same currency as the rows compared.
- Equal error: c3d.cost_at_ladder inside the measured error range of the stable runs; outside it "<method> not run at an
  error this large / small" (never extrapolated). Marginal runs used and flagged, unstable never.
- Marginal = finished stable but the local observed order vs the next smaller dt > 4 (ARK3 / RK3 are order 3).
- The ARK3 gate of c3d (--allow-ark3 + C3D_ARK3_RULED=1 in Slurm) is honoured by a3c too; Sanaa lifted it on 1 Nov; the
  stages export C3D_ARK3_RULED=1 and log the lift.
- Part C pairing: arm nn2_ramp (= the march) and plain_ramp are paired with 27483236's completed steps (fbs.pair_item:
  e_ref, reference error, kind, counts exact). Part B pairing: time, reference error exact, the march state's e_ref vs
  27483236's completed picard_nn2 e_ref to 1e-9 relative (the stored one came from a replay equal to the march to 1e-12).
- Piece errors: each piece end vs its own reference from u_n (c3d.reference over [t_n, piece end]); step end vs u_ref.

## 4b. Part C additions after the first draft (coordinator, Sanaa 1 Nov)
- Arm (4) "halves" exactly: a rejected step = Δt/2 + Δt/2, NN2 in both (substep_net 'on', the full step's gate
  q_Φ > 0.2, passes k ≥ 1, logged per pass); a rejected piece → two equal pieces, the others untouched, depth ≤ 4.
  NO ramp in the halves arms. The piece list is built by rhem3.py `_step_1d`: `for frac in
  FALLBACK_SCHEDULES[self.o["fallback_schedule"]]` (SUBSTEP_SIZES_HALVES = (1/2, 1/2)), the split of a rejected piece by
  `_onestep_1d` (unchanged recursion). Test (3b) forces rejections: [1/2, 1/2], [1/4, 1/4, 1/2], [1/2, 1/4, 1/8, 1/8].
- Rules / maps per piece (recorded in every piece record: rule_set, map, rule): pieces use the sub-step solver rules
  ('substep_1d') on the one-step member map; the full-step attempt uses the g7 rules on the three-step map. The report
  counts each piece rule and each full-step rejection rule per (cell, arm).
- Hooks: rhem3 `_piece_initial_iterate(u0, t0, h, uP0)` (today's 'auto'; S1 / S2 inside) and `_piece_net_history(u0, t0,
  h)` (returns the pass-0 history AND allow_pass0; default none / False = today). Test (3c): overrides change the result.
- D / S1 / S2 (DESIGN_halving_start_history_20261101.md section 4), on top of arm (4), one change each:
  D = measurement on arm (4)'s pieces (a3c.piece_diag, private scheme, not priced): ρ = ‖start − u*‖/‖start_auto − u*‖ for
  taylor2, rational, auto, u0, u_Q at the piece end, 3-node Hermite (pieces after t_n), parent-predictor cubic Hermite,
  root by rhem3.onestep_full_nk from the auto start; the auto branch; the true contraction e_(k+1)/e_k of the piece's
  pass iterates. S1 = piece 1 from u_Q(1/2) (rhem3 piece_start 'uq_half'), S2 = piece 2 from the non-uniform Hermite
  through t_(n−1), t_n, t_(n+1/2) ('hermite3'), both with the predictor's guard (admissible, ‖v − u0‖ ≤ 3‖u_n − u_(n−1)‖ +
  0.5‖u_n‖) → 'auto'. Pre-registered: accept iff cost falls in ≥ 4 of 8 cells with step-end error ratio ≤ 1.05 (sums
  over the cell's steps vs arm 4); kill at the first cell where the guard falls back on > 1/2 of the applicable pieces.
- Records (Sanaa's list): per pass q = ‖D_k‖/‖D_(k−1)‖, plain secant, gate value, ‖c_k‖/‖d_k‖, stop value; per piece
  size / depth / passes / rule / net passes / refreshes / f-eq / raw f / E⁻¹ actions / Krylov vectors / wall (feature
  builds excluded, own column) / error at piece end (both norms) + its reference's own error / step-end error; per step
  fallback, rule, pass and rate of the rejection, halvings, depth, piece list, q stats, caps, refreshes. One module
  a3c_metrics.py computes them. Not recordable: see csv/NOT_RECORDED.md (true contraction only on arm 4's pieces, etc.).
- Order inside the ONE job: C → A → B (B = per-step ARK3 + the RK3 probe) → report; parts independent; ended parts
  skipped on requeue; rung tries capped at 2, restarts at 3.

## 5. Tests (laptop CPU, u1venv jax 0.11.2, real modules; experiments/S5_3d/ark3_comparator/code/test_a3c.py)
Run 3 (full suite, 1-2 Nov): (1) plan; (2) switches off = e358c11c byte for byte (states, records, ledger, counters,
sub-step log; default, explicit defaults, piece log on); (3) halves pieces dt/2 + dt/2, halving children; (3b) forced
rejections: [1/2, 1/2], [1/4, 1/4, 1/2], [1/2, 1/4, 1/8, 1/8], net in every piece with the gate per pass; (3c) hooks
act when overridden, S1 / S2 candidates on their piece only; (4) NaN net -> 0 corrections, counted, states = net-off;
(8) h units (1.9636; KH 1.9650, TGV 1.9623 = CHECKS_3D 1.96); (5) FRESH-PROCESS stages, JAX_ENABLE_X64 unset: fullt
ark3 + rk3probe (TGV16), perstep + halves (toy, all 8 arms incl. D / S1 / S2), float64, paired exactly with the
stand-in, resume skips, ARK3 gate refuses; (5b) FRESH-PROCESS conduction cells (real cond3d stand-in KH x4 at 8^3) ark3 +
rk3: float64, sha-checked state / reference. All passed. (6) report failed on a rung attempt-counter file read as a row
(fixed: read_cells skips .attempts.json); a variable shadowing ratio() in the conduction table (fixed, found on the
real laptop copies of 27564772 / 27483236 / the sweep: report rc 0, 88 full-T rows, the sweep's own f-eq reproduced on
all 24 conduction rows, its wall convention read from its report.json).
Run 4 (after those report fixes): (1), (8), (5), (5b), (6), (7). (2)-(4), (3b), (3c) not rerun: rhem3 / c3d did not
change after run 3.

## 6. Review (fresh-context Opus, diff vs spec v2)
1 blocker + 7 majors + 6 minors (INCIDENT_LOG entry 2026-11-01). Fixed: per-piece pricing via c3d.step_total (+ L003
sum check of pieces ≤ step); pass-0 hook live; halves count on schedule 'halves' only; wall + raw-l2 equal-error columns
(B, C); picard_max over stable rungs + bracketed record; per-item pairing verdicts in the march record and rc; requeue
cap + rung try cap + order C → A → B; piece walls from separate replays; forced-failure sequence test; completeness
file; fallback-study cells read only when finished; full-step rejection rules tallied; the scheme's own piece_reject
recorded; test checks tightened (wall_n, x64 flag, ladder stop / bracketed). Not changed: a3c fullt keeps its own copy of
the ft3d.run wiring (ft3d has no ARK3 arm; adding one would change a job-locked file) — the number path is s5_run.cell /
run_ark3 / ft3d.rel_l2, reused; the report stage is not run in a fresh process (no jax: x64 is irrelevant there).

## 4c. Conduction-sweep cells and h_RK3 units (Sanaa 1 Nov, late)
- Base: merged cond3d-sweep-20261101 be4a87c1 (b0af3d41): only its conduction_sweep/ folder is added; cond3d.py is
  imported for its context rebuild (build_ctx0 / ctx_at / cxd_of), stored-state and reference loaders (sha-checked) and
  its RK3 march with the admissibility guard. Its setup files are written under THIS job's out (never into the sweep).
- Cells TGV κ₀×4, TGV κ₀×16, KH κ₀×16. ARK3 (part A): 1, 2, 4, …, 256 × h_cond3d while ≤ the largest Picard dt, plus
  every Picard dt, then ×1.5 beyond while stable and not past the largest Picard / NN2 error in both norms. RK3 (part
  B): 0.5, 0.6, 0.75, 0.9, 1.0 × h_cond3d (the sweep's own unit, where it found the RK3 limit ≈ 1–1.25). Errors in the
  sweep's own norms (scheme norm, raw l2 at the window end) against its stored reference.
- h_RK3 units: a3c_hunits.py is the ONE conversion. Measured: h_cond3d / h_fullT = 1.964 (KH), 1.962 (TGV) at κ₀×1, t
  = 0.3 (prep.json vs cond3d.P3_T03) → the sweep's power-iteration h is 1.96× LARGER than the full-T / c3d (E30/E31)
  h (the coordinator's note said "smaller": corrected here, from the stored numbers and CHECKS_3D.md). Every table gives
  dt / h_RK3 in the shared full-T definition (= dt / h_cond3d × 1.963) with the sweep's own beside it. For κ₀×4 / ×16
  no full-T h exists: the same measured factor is applied (stated). Test (8).
- Acoustic CFL recorded per row (the sweep's acfl per unit dt × dt; part B / C items: the cell's CFL at u_0). Part C
  cells are all high-q, CFL 0.88–1.96 > 0.65 (Sanaa's NN2 policy).

## 7. Estimate (one L40S, after the additions)
- C (8 cells × 8 arms, every formula step = 82 steps): per arm-step 1 counted + 1 cold + 3 timed + 3 piece-wall
  replays ≈ 20 s → ≈ 3.6 h; start diagnostic D (one Newton–Krylov per arm-4 piece, ~3 pieces/step) ≈ 2 h; piece
  references ≈ 0.3 h; 8 marches + contexts ≈ 0.4 h. C ≈ 6.3 h.
- A: full-T ARK3 ladders (5 cases, 1 cold + 3 timed per rung; the hot bump 1·h_RK3 rung = 6200 steps) ≈ 2–2.5 h;
  conduction cells ARK3 (TGV κ₀×16 at 1·h = 4780 steps) ≈ 1.5 h. A ≈ 4 h.
- B: per-step ARK3 ladders (n_sub to 64) + references ≈ 1.8 h; RK3 probe ≈ 0.3 h; conduction RK3 ladders ≈ 0.2 h.
  B ≈ 2.3 h.
- Total ≈ 12.5 h GPU (range 9–16 h) in ONE 24 h slot (self-requeue at 23 h 45; restart cap 3; rung retries 2).
- Memory: host 128 GB (as jobs 27483236 / 27564772); GPU ≤ 48 GB (64³ state 10 MB; D keeps ≤ 60 pass iterates per
  piece ≈ 0.6 GB).
