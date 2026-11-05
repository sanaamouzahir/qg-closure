# Faster-scheme campaign, 3-D: plan of the first job (5 Nov 2026)

Spec: experiments/S5_3d/spec/FASTER_SCHEME_CAMPAIGN_spec.md v1 (binding). Base: the LOCKED g10 rules
(G10_LOCK_AND_FULLRUN v1, rhem3 preset 'g10'), unchanged. Results to beat: job 27911326
(g10_fullrun/run_g10/md/G10_FULLRUN.md). Decisions and the review: LOG.md.

ONE Slurm job, at most 12 h (mit_preemptable, one L40S, requeue + resume, node3006 excluded). Diagnostics run first.
Then the candidate arms. Each arm is g10 plus ONE switch; one declared bundle comes last, after both of its single-switch
arms. Cases and ladders are those of job 27911326: KH 64³ (8 rungs), TGV 64³ (7 rungs), window 2000 h_RK3, the same
stored references, the same costing (LOCKED: counts × L40S unit prices in f-eq, start excluded from the headline and in
its own column, exact integer equal-error search, both norms, ARK3 cold as stored plus a warm column, per (case, Δt)).

## 0. What the stored rows of job 27911326 already say (laptop read of the fetched json, no compute)

Script: read-only scan of runs/g10_plain and runs/g10_net__w14ac168d, steps_detail (attempt ledgers, piece ledgers,
pass rates). "Actions" = E⁻¹ actions (one real + one complex shifted solve each); they carry most of the cost.

1. **No full step is rejected by the error estimate.** In g10 the estimate only sets the stop threshold of the passes;
   the step is rejected by the contraction test. Every recorded rejection is "corrections did not contract": the pass
   rate exceeds 1 at pass 2–3. KH plain at Δt/h_RK3 = 20, 25, 30.8: 97 / 77 / 62 rejections of 97 / 77 / 62 steps,
   median attempt rate 1.16 / 1.30 / 1.56. TGV plain at 25, 30.8, 40: median rate 1.07 / 1.16 / 1.31. The leaves sit at
   10–15 h_RK3 because Picard on the explicit acoustic part stops contracting near acoustic CFL ≈ 1, not because of
   accuracy.
2. **The retry rule of switch 5 predicts the full-step rate 5–10× too low.** It uses (Δt/h)·q₁, where q₁ = the
   piece's pass-1 rate. The pass rates of a piece grow over the passes (e.g. 0.08 → 0.58). Median prediction vs the
   attempt's measured rate: KH Δt/h 25: 0.13 vs 1.30; TGV 30.8: 0.10 vs 1.16. Using the piece's LARGEST measured rate
   instead gives 1.29 vs 1.30 (KH 25) and 1.09 vs 1.16 (TGV 30.8). So the rule retries almost every step, and each retry
   fails. Wasted share of all actions: KH plain 6 / 14 / 19 % (Δt/h 30.8 / 25 / 20), TGV plain 6 / 17 / 31 % (40 / 30.8 /
   25); the retrained net up to 41 % (KH 20) and 51 % (TGV 30.8).
3. **Failed halves pieces burn 12–77 % of the actions at Δt/h ≥ 40.** At large Δt the half piece (Δt/2) is itself past
   the contraction limit. It fails, sometimes only after 59 slow passes, and is then halved again. Plain Picard: KH 40 /
   50 / 80 / 100: 40 / 24 / 45 / 30 %; TGV 40 / 50 / 60.6 / 100: 0 / 74 / 32 / 77 %.
4. **Kept pieces cost twice as much per unit time when their rate is above ~0.7.** Actions per h_RK3 of kept pieces,
   binned by the piece's largest pass rate: KH 0.55–0.62 for rates 0.3–0.6, 1.25 for 0.8–1.0; TGV 0.38–0.41 for 0.3–0.7,
   1.0–1.1 for 0.8–1.0. KH leaves of 15.4 h_RK3 cost 1.30 actions per h_RK3, leaves of 10 cost 0.59.
5. A full Newton–Krylov step is not a candidate: the earlier 3-D pilot (job 26653878) converged to acoustic CFL 1.96
   but cost 2.5–6.6× RK3.

So lever 1 (pessimistic estimate) is very likely not where the cost goes. The rejections come from the contraction
test, and the cost goes to wasted retries and failed pieces (lever 3). The job measures this directly, with the true
local error, before any claim is made.

## 1. Diagnostics (first in the job)

### D1. True local error vs the estimate, on every attempted step (levers 1, 3 and 4)
Arm "g10 plain + audit": g10 plain Picard exactly, plus a record-only audit. For every macro step, every kept fallback
piece and the last rejected full attempt of each step, the audit integrates the EXACT flow from that object's own
start state: RK3 (the reference's own step, integrators/baseline/rk3.make_rk3) in equal sub-steps ≤ h_RK3/2. It
records the true local error of the object's end state, per field and in three norms: rel l2, the reference-scaled
scheme norm, and the run's own scheme norm (fixed u0 weights, the norm of the estimate and of the stop bound; every
ratio below uses the own norm):
- kept formula steps: the end state vs the exact flow from u_n (a one-step defect: it also carries the history's
  errors, so R2 uses only steps whose two previous steps did not fall back); the estimate used (the action-free bound);
- rejected full attempts: the LAST rejected attempt of the step only (its last iterate, why it was rejected, its pass
  rates, the acoustic CFL). Earlier rejected attempts of the same step keep their pass records but get no flow;
- pieces: the end state; e_piece, the stop target 0.1·e_piece and the remaining-error bound q/(1−q)·‖D‖ at the stop.

The audit is unpriced: it calls the case's f directly, never through the scheme's counted calls. Every audit body is
guarded: an exception inside the audit is recorded and never reaches the scheme. It must not change the run. Proof:
every audit row is compared with the job 27911326 g10 plain row of the same rung by the full identity rule (counts,
ledger, per-step counters and pieces, errors bit-equal, switches). The first two rungs (KH N 65, TGV N 50) are the
GATE: a mismatch stops the job. Audit check: on the first two objects of each run the exact flow is also computed
with h_RK3/4 sub-steps. The difference must be below 5 % of the measured local error, else the row is flagged.

Pre-registered readings (each per (case, Δt), nothing pooled):
- R1 rejection reasons of the full step (rate / slow / pass cap / non-finite / inadmissible / retry guard), from the
  attempt's structured reason. If ≥ 90 % are the rate test, the estimate is not what rejects the step.
- R2 kept formula steps with a clean history: true local error ÷ estimate per step. Pessimistic means the ratio is
  < 0.1 in most steps.
- R3 kept pieces: true local error vs the stop bound q/(1−q)·‖D‖. Over-converged means the bound is < 0.01 × the true
  error in most pieces (the lever-4 stop arm then tests the fix).
- R4 the contraction boundary: the largest pass rate of EVERY attempt (kept and rejected) vs the acoustic CFL at the
  step's start; least squares through 0 gives the CFL at which the rate reaches 1.

### D2. The order-≈2 cause at small Δt (lever 2): order audit and smoothness probe
Stage "probes", per case, from the stored reference (no march). Every state used must be a stored integer reference
state or on the h_RK3/4 lattice right after one; past the stored base (c ≤ 400 for KH, 600 for TGV) only the 100-grid
extension files exist. So c0 = 100, 200, 300 h_RK3 (c0 + 24 ≤ 400).
- **Order audit, one step from exact states.** At each c0 and Δt/h_RK3 = 1, 2, 4, 8 (16 is past the member's
  contraction limit: job 27843588's member-alone arm broke at 12.5), this stage takes ONE order-5 formula step from the
  exact history (u at c0, c0 + Δt, c0 + 2Δt) and ONE order-4 member step from u at c0 + 2Δt. Numerics = job 27859760's
  proven order-arm setting: exact J·f, exact solves at 1e-12, every stop floor 1e-12, θ 0.001. The local error is
  measured against the reference at c0 + 3Δt: the slope in Δt per field, over the whole domain and with the kink mask
  (below) removed. A formula probe that fell back is listed but excluded from the slopes. Smooth theory: slope 5
  (member) and 6 (formula).
- **Smoothness probe (no solver).** g(c) = f(u_ref(c)) on the h_RK3/4 lattice over c0 … c0 + 12 (third differences at
  spacing s = 1, 2, 4, 8, 16 in h_RK3/4 need 3s ≤ 48 quarter-steps). A smooth f along the trajectory gives slope 3. A
  kink (a jump in the time derivative of f in a cell) gives slope 1 in that cell. Recorded: the norm slope per field and,
  per entry (slope from s = 2 to 8), the share with slope < 2 and their share of ‖Δ³ g‖², over all entries, inside the
  kink mask and outside it.
- **Kink census.** The JAX-Fluids flux is HLLC with Einfeldt speeds. It switches branch where the contact speed S* ≈
  the face-normal velocity changes sign, and there f has a derivative jump. The census counts, per direction, the faces
  whose face-average normal velocity changes sign between consecutive h_RK3/4 reference states over c0 + 2 … c0 + 24.
  ONE kink mask per c0 (the same cells for every Δt) = cells within 2 cells of such a face. Recorded: the mask's volume
  share and its share of each local error.

Pre-registered verdict: **kinks cause the order-2 behaviour** if, in the order audit, (the whole-domain local-error
slope over Δt/h_RK3 2 → 8 is ≤ 3.5 while the slope with the mask removed is ≥ 4.5 (member) / ≥ 5 (formula), or the
mask holds ≥ 5× its volume share of the local error at Δt/h_RK3 8) AND the smoothness probe shows slope < 2 in more
than half of the large entries inside the mask (and more than outside). Then no switch of the scheme can lift the
order. The follow-up (NOT in this job, it needs new references) is a smooth-flux run. Otherwise the formula path is
suspect, and the next job audits it pass by pass. What is already excluded (job 27859760): the start, the stops, the L
split (L = 0 keeps p ≈ 2), frozen or refreshed L, the net, the predictor.

## 2. Candidate arms (each = g10 + ONE switch; plain Picard and NN2 net 14ac168d)

| arm | lever | the one change | rhem3 option | why (row of §0) |
|---|---|---|---|---|
| retry from the largest rate | 3 (retry rule) | q̂ = (Δt/h)·(the piece's LARGEST pass rate), all pieces; a failed piece counts as rate ≥ 1; threshold 0.5 and the 4th-step retry unchanged | skip_qhat 'max' | §0.2: removes the retries that fail |
| pieces sized from the rate | 3 (piece sizing) | after a fallback, the next fallback starts at 2^d equal pieces: the smallest d ≥ 1 with (predicted full-step rate)/2^d ≤ 0.6, d ≤ 3, re-estimated at every fallback (halving below unchanged, same smallest size Δt/32) | piece_size 'rate' | §0.3 and §0.4: no failed upper pieces; leaves in the cheap rate band |
| both (DECLARED bundle) | 3 | the two switches above together; attributed by the two single-switch arms | both | the expected winner |
| looser solves | 4 | inexact-solve factor 0.1 → 0.3 (tol_k = max(1e-12, min(1e-6, 0.3·‖D_(k−1)‖/(1+‖u^P‖)))) | inexact_eta 0.3 | GMRES iterations are ~60 % of the f-eq |
| looser piece stop | 4 | piece θ 0.1 → 0.3 (stop when q/(1−q)·‖D‖ ≤ 0.3·e_piece, the floor and the 1e-7 cap unchanged) | piece_theta 0.3 | over-converging pieces (tested by R3) |

Error-sized pieces (h from e_ref and order, the spec's other lever-3 item) are NOT run as an arm. g10 has no error
tolerance to size against, and §0.1 shows the binding limit is the contraction rate. D1's R2/R3 numbers decide whether
an error target is needed at all. The warm start stays on in every arm (switch 6).

Expected effect, all three objectives (doctrine §2):
- Cost: the two lever-3 switches remove the wasted actions of §0.2 and §0.3, 6–77 % per cell. The bundle should also
  move the kept leaves to rates ≤ 0.6 (§0.4).
- Accuracy: the pieces get smaller or stay the same, so the error should stay the same or fall. Every arm's error is
  priced at exact equal error anyway.
- Stability: the same contraction test protects every piece; nothing is accepted that g10 would reject.
- The lever-4 arms trade accuracy for cost. Only the equal-error ratio judges them.

## 3. Job order (every stage resumes on requeue; finished rows are skipped)
1. import (no jax): byte-identical copies of job 27911326's reference records, ARK3 runs (cold + warm) and match
   records, plus its g10 plain and g10 net 14ac168d rows (the controls).
2. GATE: the audit arm at KH N 65 and TGV N 50, bit-equal to the imported g10 plain rows; and g10 net 14ac168d rerun at
   the same two rungs, bit-equal to the imported net rows. A mismatch stops the job.
3. probes (D2), both cases.
4. the audit arm, every other rung (each one also an identity check against job 27911326).
5. arms, plain: retry, sizing, bundle (the bundle with the audit on); then net 14ac168d: retry, sizing, bundle;
   then plain: looser solves, looser piece stop.
6. ARK3 exact searches (cold rel l2, cold scheme, warm rel l2, warm scheme; most runs are cached from the import), then
   the report. The report is also written after stage 5's first block, so a preemption still leaves tables.

GPU-time estimate (from job 27911326's walls): one arm × 15 rungs ≈ 25 min; the audit adds ≈ 2× its wall (≈ 70 min for
the audit arm); probes ≈ 30 min; 8 arms ≈ 3.5 h; ARK3 ≈ 1–1.5 h (most cached). Total ≈ 6.5–7.5 h.

## 4. Report (RESULTS_*.md after the job, per spec)
Per (case, Δt), never pooled: every arm side by side; each arm ÷ the g10 arm with the same net (cost headline and total,
error ratio in both norms); each arm vs ARK3 cold and warm at exact equal error, both norms; the D1 tables (R1–R4) and
the waste split (actions in failed retries / failed pieces / kept pieces); the D2 tables (slopes, mask shares, census);
the records as in job 27911326 (leaf histograms, stop-error sums, start column, inexact counts, per-field errors).
Every claim cites a row.
