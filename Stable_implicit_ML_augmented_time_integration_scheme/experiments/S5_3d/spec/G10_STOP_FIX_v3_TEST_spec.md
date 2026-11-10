# G10_STOP_FIX v3 TEST: proposed plain-Picard stop rule vs the two existing rules, high q, 3-D

Version v1.2 (9 Nov 2026, ~21:40). Approved by Sanaa on 9 Nov, GPU submission included. Phase 1 trimmed by Sanaa on 9 Nov ("results QUICKLY").
Changelog:
- v1.2 (Sanaa's order, 9 Nov ~21:30): driver restructured per sample = (case, rung, c0): the reference levels are computed IN MEMORY (RK3 h_RK3/4 from the stored grid state; no reference cache on disk); the three schemes, the truth and the tight tree run from the same start; every comparison and P1-P4 are computed for the sample; one atomic summary JSON + log lines, then a done-marker; arrays freed. On a restart, samples with a marker are skipped and a half-done sample is redone from its start (no partial state). Job request cut to --time 3 h, --time-min 1 h, 8 CPUs, 48 GB. Job 28540274 (v1.1) cancelled before it started.
- v1.1 (Sanaa's ruling, 9 Nov ~21:00): in V9, L is RE-FORMED AT THE CURRENT ITERATE ON EVERY PASS, full steps and pieces (pass 0: at the predictor / the piece's initial iterate). This replaces the v1.0 rule "keep L while q < 0.9, refresh at q >= 0.9" and its "no decision after a refresh" clause. The iteration is one map Psi(u) = Phi(u; L(u)); every rate from pass 2 on is a rate of that map. L is formed ONCE per pass (no refresh-then-redo). The phase-2 variants of v1.0 (refresh after pass 0; q in [0.9, 1] refresh vs reject) are void and removed. Review fixes of v1.0 kept (q > 1 rejects before the relative stop). Job 28534605 (v1.0 tree fdfff5fc) cancelled and resubmitted on the v1.1 tree.
- v1.0: first version. Rules, test design, the two references, the tight-tree run, the pass criteria, phase 1 / phase 2 split.

Plain Picard only: no NN2 anywhere. The existing specs (G10_STOP_FIX_spec.md v2.3 and others) are not edited.

## 1. The three schemes (identical steps)
- **V4 = old g10**: rhem3 preset `g10`, as run in job 28251823 (smooth flux, run_ltj2).
- **V5 = g10s**: rhem3 preset `g10s` (G10_STOP_FIX_spec v2.3), as run in Part 2 (jobs 28376919 / 28386428).
- **V9 = proposed**: NEW rhem3 preset `g10p` = g10 + option `stop_v3 = on` + skip-after-fallback off + floors 3e-10 + no 1e-7 piece cap. g10 and g10s stay bit-identical (test below).

Wiring of all three: the lean job-2 / Part 2 path (ltj.wire, sfc.patch, nnj.case_of: smooth flux d of run_ltj2's reference record + smooth positivity σ = 0.5; hfa.wire_scheme with arm options {preset}, halves fallback, substep_net off, warm start as the preset says). S5_SOLVE_TOL = 1e-12, S5_PIECE_FLOOR = 1e-9 (as the lean jobs).

## 2. V9 rules (stop_v3)
ν = 1 + ‖u^P‖ (u^P = the initial iterate: the predictor of a full step, the piece's initial iterate). ‖·‖ = the scheme norm.
1. **Floor**: stop when ‖D_k‖/ν ≤ 3e-10. Plain, no F(q). Full steps and pieces.
2. **Never stop and never reject on the pass-0 → pass-1 ratio** ‖D₁‖/‖D₀‖. (Rate tests use passes k ≥ 2 only. A floor stop at pass 0 or 1 is allowed: it uses no ratio.)
3. **Rate** q_k = ‖D_k‖/‖D_(k−1)‖ of the one map Ψ(u) = Φ(u; L(u)) (rule 5).
   - Reject when q > 1 at pass k ≥ 2 (full steps AND pieces); this test comes before the relative stop. This REPLACES the full step's "4th pass rate > 0.98" and the pieces' "rate > 0.98 after 3 refreshes".
   - The 60-pass cap and the non-finite reject are kept.
4. **Skip-after-fallback OFF**: the full Δt is attempted on every step.
5. **L at the iterate, every pass** (v1.1): pass 0 runs under L at the predictor (full step) / at the piece's initial iterate (piece; the piece's L at its start state u0 is formed only to build the rational guess). After every pass that does not stop, L (with E⁻¹ weights, N = f − L·u, r) is re-formed ONCE at the new iterate, by the existing setup code. No "refresh then redo the pass" (removed in 1-D g6 rule 2). Tested: L formations per pass = 1.
6. **Relative stop, full steps**: F(q)‖D_k‖ ≤ 0.1·e_ref, F(q) = q/(1−q), q = min(0.98, the clean q of pass k), k ≥ 2.
   - e_ref = the estimate of the last ACCEPTED full step at the SAME Δt (the preset's estimate: est_mode bound), no (h/h_last)⁵ scaling. Kept across fallbacks.
   - No such estimate: the floor alone decides. No estimate is computed at the predictor.
7. **Pieces: NO relative stop** (floor and reject only).
8. **A rejected full step** goes straight to the halves fallback (no retry from u_Q / u_H); halving at most 4 levels.
   - Note: g10 / g10s keep their rule-5 retry (it runs only when the rejected attempt was not the first after the start or a fallback).
9. **Unchanged**: predictor (quintic, rational at the start), finite-difference J·f, inexact solves on passes k ≥ 1, warm start, the start ramp.

Option name: `stop_v3` (off | on).

## 3. Test design
### States and history
- Cases: high-q Kelvin–Helmholtz KHr_64 and Taylor–Green TGVL_64, smooth-flux setup of run_ltj2 / Part 2: same flux d, same h_RK3, same window start t0 (the warmed start).
- Start states: the stored grid states of run_ltj2's smooth-flux reference record (RK3 at h_RK3/4, saved every 100 h_RK3).
- History: exact reference levels u(c0), u(c0 + M), u(c0 + 2M), M = Δt/h_RK3 = 2000/N, by the reference's own step (RK3 h_RK3/4) continued from the stored grid state on the same f. The same continuation gives the reference at every step end c0 + (2 + k)M.
  - Record-only check: the continuation reproduces the stored grid state at c0 + 100 bit for bit.
- Provenance per sample: grid-state path + sha256, c0, t, the cache files + sha256, the reference record + sha256, tree commit, rhem3 / driver sha256.
- Consequence (declared): each sample starts with no estimate. V4 computes its first-step estimate; V5 starts floor-only and gets piece estimates once four equal levels exist; V9 starts floor-only until a full step is accepted.

### Runs per sample
- One sample = case × rung N × state c0 × scheme: 8 consecutive full-Δt steps from the exact history.
- The single-step result = step 1 of the stretch (Sanaa 9 Nov: not run separately).
- Recorded per pass: k; L re-formed before it (V9: every pass k ≥ 1); ‖D_k‖/ν; raw rate; clean rate (or none; V9: the rate of Ψ); the test that fired (floor / theta / reject reason / refresh / none). g10/g10s full steps refresh L every pass (no clean rate); their piece refresh flags are reconstructed from the |D| series by the code's own rule (record only).
- Recorded per piece and step: h, depth, passes, accepted or rejected, ν.
- Cost: f-equivalents of the production steps by the existing f-eq convention (hfa_report.price_ckeys: f, FD J·f, shifted solves with their Krylov iterations, L forms / refreshes, vector work; job 27564772's locked L40S tables). f counts include every FD J·f evaluation. Wall time is a side column only. The start (exact history) is excluded.

### The two references
- **(a) Per accepted leaf** (piece or full step): u_tight = the same leaf from its own production start state, same h, same map, L FROZEN at the L of the stopping pass, plain Picard until ‖D‖/ν ≤ 1e-12 or a stall (no new minimum by > 0.1 % in 4 passes; cap 80). Leftover = ‖u_accepted − u_tight‖, reported /ν. Shows whether the stop under-claims.
- **(b) Common reference**: the end state of the 8-step stretch (and every step end) against the smooth-flux reference, relative ℓ2 and scheme norm. Totals over the stretch are compared, not step by step.
  - The reference's own error (|h4 − h8|, run_ltj2 record) is ~2–3e-11 (KH) and ~3e-12 (TGV) over the whole window.

### Tight-tree run per scheme
- The SAME leaf tree the scheme produced (same leaves, same h, same order), every leaf solved tightly as in (a) (L at the production stop's L point), along its own tight trajectory from the same exact history.
- End error against the common reference = truncation. Production error − tight-tree error = the part caused by the stop rule.

### Stall level of the tight solve
- Per leaf: the minimum ‖D_k‖/ν reached. Reported per case and leaf size.
- If it stalls above 1e-12 the truth is marked limited; a leftover is "resolved" when the stall level is below a third of it. This also shows whether 3e-10 is a choice or the map's noise level.

## 4. Pass criteria (fixed in advance; PASS / FAIL with numbers per case and rung)
- **P1** (a CODE test, test_g10p.py): no leaf is accepted on the pass-0 → 1 ratio. Synthetic pass series + the toy march. The job also counts V9 leaves stopped at pass 1 other than by the plain floor (must be 0).
- **P2**: at every V9 floor stop the true leftover ≤ 3 × 3e-10·ν = 9e-10·ν; at every V9 full-step relative stop ≤ 3 × θ·e_ref (θ = 0.1). Distribution + the worst case with its location.
- **P3**: on the alternating rungs (KH N 100, TGV N 50), the V9 8-step end error ≤ 1.1 × V4's and ≤ 0.5 × V5's (relative ℓ2; scheme norm reported beside).
- **P4**: cost per sample for V4 / V5 / V9, never pooled. Not a gate.
- Also reported: V5 pieces accepted at pass 1 and their true leftover (the causal measurement the CPU test never made).

## 5. Phase 1 (submitted) and phase 2 (not submitted)
**Phase 1** (Sanaa 9 Nov):
- KH N 100 (alternating) and N 80 (good); TGV N 50 (alternating) and N 40 (good).
- States c0 = 1000 (middle) and 1500 (late), h_RK3 units from the window start.
- Schemes V4, V5, V9; 8 steps per sample.
- 2 cases × 2 rungs × 2 states × 3 schemes × 8 steps = 192 production full-Δt steps, plus the truth (a) and the tight tree.
- Order: each (case, rung, state) runs V4, V5, V9 before the next; KH and TGV lanes run in parallel on one GPU; a per-task summary is written as each finishes.
- Estimate from Part 2's measured wall per full-Δt step (cold, shared GPU; KH N 100 1.8 s, N 80 3.1 s; TGV N 50 2.3 s, N 40 3.7 s): production ≈ 0.15 GPU-h; truth and tight tree ≈ 2–4 × that; reference continuations, compile and smoke ≈ 0.3 h. Total ≈ 1–1.5 GPU-h (upper bound 3); wall ≈ 1 h with two lanes.

**Phase 2** (later, not submitted):
- More states (early c0 = 100 or 200, a second middle), and rungs KH N 50, 25, 40; TGV N 25, 80.
- (The v1.0 V9 variants are void under v1.1.)

## 6. Process and job
- Code: rhem3 (option-guarded), experiments/S5_3d/g10p_test/code/{g10p_core.py, g10p.py, g10p_body.sh, test_g10p.py}; job scripts g10p1.slurm (GPU), g10p_dry.slurm (CPU).
- Laptop tests: test_g10p.py (g10 / g10s bit-identical to be3d847f on the numpy toy with and without forced fallbacks and with the record-only stop hook; the V9 rules on synthetic pass series; the toy march; the driver core with truth and tight tree), test_g1s.py core (the existing identity tests).
- CPU dry run (mit_normal): plan; the real KH path up to the GPU check; the 16³ wiring case end to end on CPU; summary.
- GPU job: mit_preemptable, --requeue, l40s:1, --exclude=node3006,node4207, --time 3 h, --time-min 1 h, 8 CPUs, 48 GB. First task = GPU smoke (one tiny sample end to end: KH N 100, c0 1000, V9, one step + truth + tight tree); a failure aborts the job with its rc. The job exits with the WORST task rc.
- Outputs: $HOME/.../experiments/S5_3d/g10p_test/run_g10p1/{samples, summary, md/G10P_PHASE1.md, log}; no reference cache (in memory, v1.2). run_ltj2 is read only.
