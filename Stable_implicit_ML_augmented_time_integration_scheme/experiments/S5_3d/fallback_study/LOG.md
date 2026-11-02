# 3-D fallback study: LOG

Spec: experiments/S5_3d/spec/FALLBACK_STUDY_3D_spec.md, version 1 (1 Nov 2026). Branch fbstudy-3d-20261101, off e358c11c
(branch cost3d-like-1d). The code lives in code/. Plain Unicode; no LaTeX.

## 1. Section 1B first, no GPU: the e_prev cascade (1 Nov)

Source: the laptop copy of job 27483236 (experiments/S5_3d/cost_like_1d/run_highq/json/cost_breakeven_3d_like_1d:
picard_loop1 items, select records), priced with run_reuse/prices. Script: code/fb_1b_nogpu.py (reads only). No sub-step
npz was needed: every item already holds the 60-pass plain Picard series at the full Δt from the same start u_P
(series.picard.D), plus each arm's rejected attempt (completed.*.reason, counts) and the net arm's pass log.

What the history would change (rhem3.py at e358c11c). After a fallback e_prev = None (rhem3.py:899), so the next step is
a g7 first step (rhem3.py:1469-1482): one attempt from u_P with the rate fallback on (fb = True), a rate above
max(0.98, 2·crate_p) rejects at once (rhem3.py:1532-1534), no u_Q / u_H retry. With a history the same pass would meet
rule 6, "rate > 1 rejects the attempt at once" (rhem3.py:1535-1538), then one retry from u_Q or u_H (rhem3.py:1499-1517).
The step map is the same in both cases: the sub-steps complete the step, so u_(n−1) and u_(n−2) are uniform, and the
start is the rational predictor either way. Only three things differ: the stop threshold, the slow-pass allowance for
rates in (0.98, 1], and the retry.

Per cell, every step (all after a fallback except step 0, which follows the start ramp):

| cell | q_map (select) | steps | plain Picard reject reason | rate at the rejecting pass, plain | same, net arm | 60-pass series at full Δt: median rate per step | passes with rate ≤ 1 |
|---|---|---|---|---|---|---|---|
| KH 64³ Δt 1.180e-2 | 1.144 | 10 | rate_gt1 ×10 | 1.012 to 1.371 | 1.017 to 1.770 | 1.82 to 2.07 | 0 to 1 of 14 to 18 |
| KH 64³ Δt 1.534e-2 | 1.472 | 7 | rate_gt1 ×7 | 1.307 to 1.737 (step 4: no series) | 1.162 to 1.447 | 2.19 to 2.42 | 0 of 8 to 12 |
| TGV 64³ Δt 2.040e-2 | 1.756 | 5 | rate_gt1 ×3, rate above 2·crate_p ×2 | 1.597 to 2.561 | 1.057 to 1.775 | 2.43 to 2.53 | 0 of 10 to 11 |
| KH 64³ Δt 9.586e-3 (control) | 0.971 | 13 | rate_gt1 ×13 | 1.001 to 1.225 | 1.032 to 1.410 | 1.55 to 1.68 | 0 to 2 of 24 to 29 |

Finding, per cell:
- In all four cells every rejection is at a measured rate above 1. No rejection came from the first-step strictness:
  none had a rate in (0.98, 1], where a history would have allowed a slow pass instead.
- Applying the history rules (rule 6 + slow cap) to the same series rejects at exactly the same pass on every step with
  a series (33 of 34; KH 1.534e-2 step 4 has no series because its Newton root failed, but its reason is rate_gt1 too).
- The u_Q / u_H retry cannot rescue these steps. At the full Δt the Picard map itself diverges: the 60-pass series
  grows at a median rate of 1.55 to 2.53 per pass, and almost no pass contracts. A retry is the same map from a nearby
  start, so it diverges too. With a history it would only add the retry's passes to the bill.
- So B cannot help in any of the four cells. It cannot help at KH 1.180e-2, KH 1.534e-2 or TGV 2.040e-2, because
  q_map > 1 there, and it cannot help in the control (KH 9.586e-3) either. **B is not built** (spec 1B: build it only
  if the data leave it open).
- Consistency check (L003). The control's q_map is 0.971, below 1, yet every rejection there is at a rate above 1.
  These two numbers agree. q_map (c3d.q_map_of) is the median over the short 2 to 4 pass attempts of the median over
  their passes. On 8 of the 13 control steps the first pass contracts (rate 0.79 to 0.92) and the next one diverges
  (1.02 to 1.10), so the median of medians lands just below 1. The 60-pass series, the independent diagnostic, shows
  the asymptotic rate is 1.55 to 1.68. The sub-step fallback exists because of this full-Δt divergence, not because of
  e_prev.

Cost of the rejected first attempts, and what a "skip attempt 0 when the previous step fell back" rule would save.
These are estimates only; the rule is NOT built, because it is a g7 rule change and needs Sanaa. Shares are of the
cell's whole paid cost, counted on the after-fallback steps only. The attempt's passes are priced pass by pass from the
counted series. The saving adds the predictor and the first-step estimate: their ledger components plus 2 E⁻¹ actions
at the pass-0 solve price.

| cell | rejected attempts, plain Picard | rejected attempts, Picard + NN2 | skip-rule saving, plain | skip-rule saving, Picard + NN2 |
|---|---|---|---|---|
| KH Δt 1.180e-2 | 14.3 % | 22.2 % | 26.2 % | 33.0 % |
| KH Δt 1.534e-2 | 7.2 % | 6.1 % | 13.7 % | 11.5 % |
| TGV Δt 2.040e-2 | 6.8 % | 7.0 % | 12.8 % | 13.0 % |
| KH Δt 9.586e-3 | 20.9 % | 34.6 % | 34.3 % | 45.7 % |

Cross-check against the scope note (SCOPE_NN2_in_fallback_20261101.md, the "rejected-attempt share", which includes
step 0). Here, with step 0 added: 15.8 / 8.5 / 8.5 / 22.1 %. The note has 16 / 7 / 8 / 22 %. KH 1.534e-2 differs by
1.5 points because step 4 has no series and its attempt is priced with step 3's passes here.

Caveats on the skip rule:
- With e_prev still None, the rule would never try the full Δt again, so it needs a way back in.
- In cells where an attempt after a fallback does succeed, skipping would cost more. Example: TGV 1.020e-2, where
  Picard + NN2 accepts 11 of 13 steps at the full Δt.

## 2. Design of switch A (substep_net), file:line at this branch (integrators/scheme/rhem3.py unless stated)

- Option: `"substep_net": "off"` (rhem3.py:175). 'on' asserts rules g7 + a pass net (rhem3.py:466-467).
- Where the net acts: only inside the sub-step FALLBACK of `_step_1d`. A flag `_subnet_live` is set around the five
  sub-steps in try/finally (rhem3.py:901-909), so it covers the halved pieces too and never the start ramp
  (start_ramp1d calls the same solver with the flag off). It does not rely on `_sub_kind`, which is never reset after a
  fallback.
- In `_onestep_1d_solve` (rhem3.py:971-1021): on passes k > 0, `_subnet_pass` (rhem3.py:1029-1056) takes the g7 gate
  secant as `_passes_g7` does (rhem3.py:1650-1668). After a pass without the net it is |d_k| / |D_(k−1)|; after a net
  pass it is |d_k − d_(k−1) + D_(k−1)| / |D_(k−1)|. The net runs only when min(1, q_Φ) > pass_gate (0.2)
  (rhem3.py:1043). It is fed q_in = g7_q_in (the trained q, rhem3.py:1046), with un = the sub-step start and h = the
  sub-step Δt. d_prev is the previous plain update, as in g7.
  Why these inputs. The net is the one trained on three-step passes at the full Δt; nothing else exists to feed.
  Inside a sub-step solve, the start and step of the map being solved are u0 and h, and the channels
  (u − un, log10 h, the h·κ and h·speed constants) describe exactly that map. Feeding the macro-step's u_n and
  Δt instead would describe a step the solve is not taking. Both choices are out of distribution: the map, and h
  below the KH/TGV training range, as the scope note's section 2 says. This study measures what the net does there
  anyway (spec 1A); it is not a claim that the net is valid there.
- The tests act on the APPLIED update, as in g7: D_k = d_k + c_k, rate = |D_k| / |D_(k−1)|, and the same 0.98 /
  3-refresh failure test, the 0.2 refresh trigger and the stop min(1, rate)·|D_k| ≤ 1e-7 (1 + |u^P|) (rhem3.py:1001-1017).
  nd_prev carries |D_(k−1)|. The 60-pass cap, the halving (depth ≤ 4) and the five sizes are unchanged.
- NaN guard: a non-finite |D_k| sets c_k = 0 for that pass (plain Picard), counted in subnet['n_nonfinite']
  (rhem3.py:1049-1053). It is never a sub-step failure, so the fallback path is not changed.
- 'off' is bit-identical by construction. D = du and nD = nd on every pass without the net (rhem3.py:980), so the
  update, the stop test and nd_prev are the same operations as at e358c11c.
- Counts: kept OUT of Counters3, so 'off' records keep the e358c11c key set. Instead there is `self.subnet` plus
  rec['substep_net'], the latter only when the switch is 'on' (rhem3.py:924). A record-only `self.sub_log` (rhem3.py:470) is None
  by default (nothing grows in production). Set to a list, it holds one entry per one-step solve: kind, h, passes, net
  calls, non-finite count, rates, ok, using host values the loop has already synced.
- The ledger needs nothing new. `_nn2_corr` charges feat[pass_channels_g7] (a feature build, excluded) and nn[...]
  under the substep role, and the secant charges 2 axpy as g7 does.
- c3d.py (cost_like_1d/code): `make_scheme(..., substep_net='off')` (c3d.py:447) passes the option only when it is not
  'off'. `completed_step(..., substep_net='off', detail=False)` (c3d.py:955, 965-967, 992) uses the switch for both the
  counted and the timed replays. `detail=True` adds `step_detail` (c3d.py:926-951), which holds the attempts and
  rejection reasons, the counters and the sub-step log. The defaults leave the output unchanged.
- Driver (code/fbs.py). Per cell there is one march, the recorded march of job 27483236's arm picard_loop1 (switch off).
  It is checked step by step against 27483236's done record (kind + counted ledger). At every formula step three arms
  replay the step from the same state: plain Picard, Picard + NN2, and Picard + NN2 + switch A. Each replay is counted,
  1 warm-up + median of 3 timed, and measured against the same u_ref (c3d.reference). The two paired arms are compared
  with 27483236's items (error, reference error, kind, ledger: exact).
- The net sha is checked in full at job start (fbs.slurm chk, plus fbs.py run: STOP on mismatch).
- Newton and RK3 are NOT re-run. fbs_report.py prices them from 27483236's items with the cost study's own functions
  (c3d_report.price_item / analyse, breakeven_core.cost_at_error, c3d.cost_at_ladder).
- Arms in the study: plain Picard, Picard + NN2, + A. B was not built (section 1), so there is no "+ B" or "+ A + B" arm.
- Deviation (stated): the switch-A arm is a replay from the recorded states, not its own march. This keeps one change
  per arm and pairs every step with Newton and RK3 at the same state. The scope note proposed this (section 4.6).
- The cost study's own slurms (cost_like_1d/*.slurm) are NOT restamped. Their c3d.py and rhem3.py gates now refuse to
  run in this tree, which is intended: those jobs are finished.

## 3. Tests (laptop, u1venv jax 0.11.2, real modules, 4³ toy, M = 6 h_explicit: every step falls back, sub-step rates to 0.8)
code/test_fbs.py, the final run after the review fixes (artefacts in a %TEMP%/claude folder, deleted by the test):
```
(1) switch off = e358c11c byte for byte (rhem3 at e358c11c sha f933a3016a84): 4 steps (4 fell back), states, records, ledger, counters equal (default and explicit 'off')
(1b) c3d.completed_step: default output = explicit 'off' (detail only added on request; kind fallback)
(2) switch on: 232 net passes in the sub-steps of 4 fallback step(s), none in the start ramp; steps before the first fallback identical; the fallback state changes; finite
(3) NaN net: 232 sub-step corrections non-finite -> c = 0, counted; states equal switch off bit for bit (4 steps), no extra halving
(4) end to end: old-pipeline stand-in measured; fbs run paired step by step (4 steps, 4 fell back), every paired replay equal, wrong sha refused, resume skips; report rc 0, consistency checks ok, 3 figures + captions + csv
ALL PASS
```
A first run, before the review fixes, passed (1) to (3); (4) failed on its own row count (the per-step table
header also names the arm), fixed in the test. Every consistency check and every paired replay was ok in both runs.

## 4. Review (one fresh-context Opus reviewer, 1 Nov, on the diff vs the spec)
Verdict: switch A is faithful to spec 1A, and 'off' is bit-identical to e358c11c. Not ready to launch: 3 majors, 8 minors.
All were fixed:
1. (major) Equal error vs plain Picard kept only the steps where plain was at least as accurate, so the ratio was
   biased against A. Now: at the level max(arm, plain) both arms reach it, so the equal-error ratio is the paid ratio;
   the error ratio arm / plain is reported beside it.
2. (major) Newton at the arm's error is empty almost everywhere: Newton's root e_ref is about 1e-6, the fallback's about
   1e-7. Added the cost study's second level, Newton's lowest e_ref, counted on the steps where the arm reaches it.
3. (major) fbs.slurm was not stamped. It is now stamped (fbs_stamp.py, 42 gates) and checked with --check.
4. (minor, L026) The run now refuses study cells without --old, and without --expect-sha equal to the study net's full
   sha. The manifest line keeps the earlier jobs' rule: a missing weights_sha256 key is accepted, because weights.pkl's
   sha256 is gated directly on the line before it.
5. (minor) The report skips non-.json files (a preempted dump's .tmp.<pid>).
6. (minor) A stale .failed.json is renamed .failed.superseded when the item later succeeds, and the report ignores a
   failure whose item exists.
7. (minor, L016) Check (b) is limited to accepted / retry steps with a finite error. Added check (d): on a fallback step
   where the sub-step net never ran, arm A equals Picard + NN2.
8. (minor) A never-completed step's StepFail text is now in the reasons. Formula passes are summed over the attempts.
9. (minor) The file:line references in section 2 were re-checked against this branch.
10. (minor) Added the reason for the net's inputs (un = sub-step start, h = sub-step Δt), above.
11. (minor) sub_log is None by default and filled only for completed_step(detail=True) and the tests.
Also checked by the reviewer and found correct: the gate secant and q_in, the D_prev / prev_net reset when c = 0, the
off path, check (a) on the 27483236 data (35 of 35 fallback steps), the slurm rules, and the 1B reasoning.
