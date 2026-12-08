# DECISIONS.md — global (main clone) decision ledger

One line per decision: date | tier | what | gate result | commit. Bootstrapped
2026-07-08 (I17): the global supervisor previously had no ledger; the P1 postmortem
below is its founding entry.

---

## 2026-07-08 | P1 POSTMORTEM — monitoring failure on deriv7_cond_local (job 1827034)

Question (Sanaa's ORDER 2): a training job ran 6+ epochs with an order-inverted val
(Ndot 5.4/1.3/3.9 oscillation) and Sanaa detected it from a raw log before any agent did.

(a) WAS monitor_training.py chained? YES — twice. FINALIZE-style 1827035 (-hold_jid
    1827034) and live watchdog 1827036 (all.q, no hold), both submitted 13:52:xx with
    the trainer. Both killed 16:43 in the queue wipe. "Never-chained" is FALSE.
(b) What did they evaluate at ep1–5 and why no trigger?
    - 1827035: NOTHING during training — -hold_jid starts it only after the trainer
      leaves the queue. Post-run by construction.
    - 1827036 (monitor v1): polled log.csv live with triggers EXPLODE / LR-SANITY /
      OSCILLATE / IMBALANCE / STALL. At ep1–5 NONE of these can fire on the incident
      signature: val 3.48 < EXPLODE_ABS 10 and < 8x ep0 (ep0 was already elevated);
      OSCILLATE needs an 11-epoch window; IMBALANCE starts at ep10 + 20-epoch sustain;
      LR-SANITY needs 10 monotone epochs. v1 also emails NOTHING — verdicts print to
      its own log for the supervising session to read, and that session died.
      (1827036's stdout log was not recoverable post-wipe; the no-fire conclusion is
      by-construction from the v1 trigger code, diagnostics/monitor_training.py@aa0b3da.)
(c) FAILURE MODE: DETECTION-GAP (primary — no absolute per-order baseline check; every
    v1 trigger is statistical and structurally blind before ~ep10; ORDER-INVERSION did
    not exist) + SILENT-VERDICTS (secondary — no email path in v1; delivery depended on
    a live supervisor session). This drives I18(c) (ORDER-INVERSION vs the physics-init
    medians 0.19/0.26/0.33, card-based) as the primary fix and I18(b) (monitor emails
    directly: first val epoch, every 5, on trigger; outbox + qsub-notify fallback since
    compute-node sendmail is broken) as the secondary.

Context fact for the record: the CONTROL run (deriv7_filtered_floor0.1) shows the SAME
pooled val_Ndot mean oscillation (5.4 -> 15.4 -> 0.9 over ep0–4, median ~0.2) — the
pooled unfloored eval mean is dominated by near-zero-denominator val samples in ANY run
of this family. Encoded in baseline_cards/T1_deriv7.json (known_metric_caveat) pending
the F1 eval-metric fix; formal per-member D1 verdict from triage job 1827252.

## 2026-07-08 | YELLOW | I18 monitoring tooling committed (monitor v2 authored pre-
disconnect by the prior session, completed + committed this session): monitor_training.py
v2 (LIVE/FINALIZE, email cadence, ORDER-INVERSION, baseline card), monitor_training_job.sh,
baseline_cards/T1_deriv7.json, sge-checker G5 refusal rule (I18a), this ledger. Gate:
sge-checker audit of monitor_training_job.sh; live monitors wired to 1827216 + 1827225.
Charter v1.3 append text (I18/I19) drafted and emailed — file edit is RED, Sanaa pushes.

## 2026-07-15 | RED-APPROVED (Sanaa's [QG][GLOBAL] adoption order) | Charter v1.4/v1.5
execution-model landing: monitor_training.py v3 (I24 reflex ladder X1-X6: explode/
inversion/stall qdel, X4 auto-diagnose bundle, X5 whitelist-once resubmit, X6 heartbeat;
QG_PENDING_MAIL_DIR test override), digest_writer.py (I23b progress.csv/status.md/
summary.md to reports/<run>/, I22b explicit-path add, I22c pull-rebase-retry x3/10s),
diag_bundle_job.sh (X4), T1 unit submitter submit_train_deriv.sh (+X5 resubmit.cmd),
T1-T3 job-script retrofit (branch logs/, -m ea -M, digest events), sge-checker G5 v1.4
refusal rule, tmp/ scp landing zone. Gate: test_monitor_reflex.py (sandboxed NaN'd toy
run + X2/X3/X5 guards + I22b path isolation) to run on cluster all.q before the ladder
guards anything real. T4 retrofit + branch CLAUDE.md propagation follow on exp/ branches.

## 2026-11-22 | lane decision (autonomy order; Sanaa away) | J1 census fix of job 29901775
- Positivity block added to the J1 numerical setup = the TGVL lock-case block verbatim (the lock stack's spos requires the
  interpolation limiter). Same principle as the 21 Nov flux decision ("the block every lock case uses"). Recorded as a
  changed key in provenance.json. The limiters act only near non-positive faces / cells; spos is bit-identical to
  production where the high-order face is >= 0.5 x the first-order one.
- Window start: h_RK3(u(0)) = 0.0195 at Pr 0.72, so the stack's 48 h_RK3 smooth-flux warm-up spans ~0.93 time units
  (production-flux RK3 spin-up to t_s ~ 0.07, smooth-flux RK3 from there to the window start 0.9996). The window starts at
  t0 = 1.0 within 4.4e-4 as specified; most of the spin-up therefore runs under the smooth flux. Kept (it is the stack's
  convention for every case); reported in the README.
- Fresh run folder run_2 (no resume of run_1's spin-up / setup records: their keys do not cover the numerical setup).
- (same day, main's order "measure, do not assume") Positivity-limiter activation counts recorded in EVERY lock-stack
  process of the J1 job (spin-up, reference, samples, HERM, comparators, smoke, price tables): jx_poscount wraps the
  residual builder so each convective residual's f also sends JAX-Fluids' own PositivityCounter to the host
  (jax.debug.callback; f's values unchanged; laptop test: statement-for-statement equal to E2Residual.f). Per task tag in
  RUN/poscount, summed into positivity_counts.csv; any activation is listed in the README and must be copied here.
  Comparator search tasks (RK3 / RK4 explicit, ARK extensions) hold several runs: their counts are per task.
  Submission held until this is deployed (resubmit 1 of 2 not yet used).
- (same day, main's order) GPU gate BEFORE S0 and any build (jx_rhsgate.py, phase 'gate'): on u(0) of every Pr case
  the counter's re-stated f is compared with the residual's own E2Residual.f (no wrapper in that process): f, jvp,
  nested jvp (Hessian product) and vmap bit for bit, f and jvp walls <= 1.5x; result in checks/rhs_identity.json.
  Mode 'all' (callback in every evaluation) if every case passes; else the FALLBACK mode 'plain' (a custom_jvp whose
  tangent rule is jax.jvp of the original f: the counter sees only plain f calls, the jvp paths never carry the
  callback) if every case passes that; else the job stops before S0 / any build. The chosen mode reaches every task
  (JX_POSCOUNT_MODE) and the README / positivity_counts.csv report which one counted. A check the ORIGINAL f itself
  cannot do (hvp or vmap raising) is n/a, not a failure (Prob3D already falls back to FD for hvp in that case).

## 2026-11-22 | lane finding (autonomy order) | J1 census run_2 (job 30083974): positivity limiters DO fire; reference floor
- NASA FLUX LIMITER: in EVERY process exactly ~80 right-hand sides (setup: 280-360) have it active on ~all faces
  (~0.8 M per call of 3 x 64^3). The count is the same for every task whatever its N or step count, so it is not the
  time stepping: it matches the h_RK3 power iterations (40 each) on operators traced at dt = 1.0 (ctx16.make_ctx /
  ljc._ctx_at), where the dt-dependent limiter sees non-positive predicted cells. Consequence: h_RK3 (the stack's unit,
  and so W, the reference step and every dt / h_RK3) is measured on a LIMITED f. This is the lock stack's convention for
  every case with the NASA block (TGVL etc.), not a J1 change; flagged, not changed. (Inference from the counts; the
  counter does not split calls by dt.)
- During integration the limiters fired only in unstable probes: RK3 / RK4 stability-search tasks (interpolation 15-775
  faces in 1-10 f calls), the coarsest ARK rungs (N 9 / 14, inadmissible or broken) and HERM Pr 0.72 N 9 (all-fallback,
  27 faces in 2 calls). Every accepted run above the stability limits: zero activations.
- REFERENCE FLOOR: the h_RK3/8 reference has rel l2 error ~6e-7 at T (its own |h/8 - h/16| = 5.9e-7, Pr 0.72; the
  divergence rule's 1e-6 passed). Every method converges to ~6.8e-7 rel l2 / 4.6e-7 scheme norm, so the 1e-7 .. 1e-9
  targets are below the reference floor for this case. Kept as specified (reference at h/4 of the bisected h, accepted
  21 Nov); a finer reference is a ruling for Sanaa.
## 2026-10-26 | APPROVED (Sanaa, relayed by the coordinator) | HOI NN2 training resume (job 1903876 fix)
Step map of ml/nn2/sample.py on the Banded back-end (the data lane's own; was KrylovRational = dense LU): measured 14x at M=512,
93x at M=2048 on records_for_step; u* and (u, d, c*) agree to round-off (test: <= 1e-12 |u| on a tiny cell); solve_exact
residual check unchanged. meta.json stepmap_backend, summary json counts by back-end, resume line records it; the 4,813 settings
of job 1903876 (KrylovRational, no key) are kept, not regenerated. Stage 1 = deliberate family filter --families F3,F4,F5,F6
(train) and --val-families F3,F4,F5,F6 (F1/F2 already have plenty of samples; evaluate needs no per-family val table, so val is
high-q only too; F1/F2 val can be added with --val-families), recorded in the summary json + resume line, kept out of the
options= resume identity; order F4, F3, F6, F5 by Picard passes per step (highest first), then val. Training still loads every
written setting (incl. the F1/F2 ones already written).
