# CODE_CHRONOLOGY — exp/wiener-conditioning (LIVING DOC)

**Convention (Sanaa order 2026-08-19).** The newest code and the newest numbers are the
authoritative ones. This file is the branch's chronological register of every code file:
birth date, last touch, status, one-line role — newest first. **Every commit that adds,
substantially changes, or supersedes a code file updates this file in the same commit.**
Files are never physically moved to encode chronology (training/ flat layout is
load-bearing — root CLAUDE.md rule 2); this document IS the organization.

Status legend: **ACTIVE** = current tool/model · **CAMPAIGN** = dated run recipe, kept for
reproducibility, not the current method · **SUPERSEDED(→X)** = replaced by X · **PROBE** =
one-shot instrument / negative-result record.

---

## 1. Checkpoint / method lineage (what supersedes what)

```
deriv7_filtered_floor0.1        control, width-15 uncond      Nddot pooled 0.186
  └→ deriv7_cond_local_v2 ep63  cond_local w15 (07-08/09)     kf4 .057/.058/.065
       └→ rollout_ft_opt2_cond ep33   annulus-hinge FT (07-11)  stability, 5e-3 16x
       │     └→ psw3                  per-stride hinge (07-12)  5e-3 specialist, NOT promoted
       └→ deriv7_cond_local_w31 ep32  kernel-31 retrain (07-15) ← LATEST A-PRIORI SCOREBOARD
             └→ p1a/p1b anchored FT arms (07-15/16)             REJECTED (gates 2.36x/1.70x)
             └→ rollout_ft_w31_p2_trust_vn05 ep20 (07-18)       ACCEPTED FT ckpt (gate 0.98x)
                   └→ p3 certv2 arm (07-19/20)                  gate landed 07-20 (mail-only)
                   └→ jnn → jnnmatch arms (07-21 → 07-28)       CURRENT METHOD; hardened 08-21
                                                                (f2f4421): premise guard + rho
                                                                hinge + trust anchor + equal-care
                                                                selection; relaunch via
                                                                submit_jnn_match.sh --go, run
                                                                jnn_match_a12t
```

**Latest recorded a-priori numbers (in git):**
`diagnostics/Results/w31_eval_20260715/w31_vs_condv2_Nddot_table.txt` — w31 ep32, 41 roots.
kf4 Nddot .0206/.0195/.0319 @ 5e-3/1e-2/1.5e-2; FRC-256 .0222/.0236/.0502; Re25k .0510/.1634.
vs conditioned ceilings (note §5): kf4 beats 0.023 at 5e-3 AND 1e-2; kf4@1.5e-2 = 0.0319
(inside the 0.023–0.05 acceptance band, at the width-15 raw floor 0.031, above the 0.023
point ceiling); Re25k@1e-2 0.163 ≪ 0.243 ceiling (beaten); FRC-256 tiers not at ceiling.
vn05 (the accepted FT) preserves these within the 10% gate (median 0.98x). Post-07-20 gate
tables (p2/p3 final) exist as cluster mails only — not in git.

---

## 2. Code chronology (newest first; wiener-era files, then the inherited base layer)

| last touch | birth | file | status | role |
|---|---|---|---|---|
| 2026-08-21 | 08-21 | scripts/orcd/jnn_match_a12t.sbatch | **ACTIVE** | ORCD/Slurm port of the a12t recipe (mit_normal_gpu, gres=gpu:1; L017 provenance stamp: repo sha + payload/ckpt sha256 into the run dir) — the CURRENT submission path (Sanaa 2026-08-21: submit on ORCD, not mseas) |
| 2026-08-21 | 08-21 | scripts/sge/submit_jnn_match.sh | CAMPAIGN | I18 three-job submit wrapper for jnnmatch arm on mseas/SGE (trainer + LIVE + FINALIZE monitors, T2 card) — superseded same-day by the ORCD sbatch as the submission path; kept for an mseas fallback |
| 2026-08-21 | 07-09 | training/train_deriv_rollout.py | **ACTIVE** | rollout-in-the-loss FT trainer: unroll curriculum, free-analytic tail, vn penalty, trust anchor, jnn/jnnmatch modes (rho_rows fix 475da0e) + 08-21 hardening: jnnmatch premise guard (skip when rho_anal>1.02, own-probe estimate), den floor 0.1*\|\|u\|\|, optional Route-B rho hinge, equal-care best.pt score (blown-val penalty + fb term), probe-alignment log, inferred grad_kernel recorded |
| 2026-08-21 | 07-28 | scripts/sge/jnn_match_a12_job.sh | **ACTIVE** | recipe a12t (08-21): trust anchor 1.2/10%, rho-hinge 1.0, probe-iters 3; submit via submit_jnn_match.sh |
| 2026-08-21 | 07-27 | diagnostics/jnn_rho_by_root.py (+ _job.sh) | ACTIVE | per-(member,dT) spectral radius of J_NN via power iteration + 08-21: --dev-steps sweep, deep_roots fallback, payload columns |
| 2026-08-21 | 07-20 | diagnostics/nn_amplification.py | ACTIVE | matrix-free ρ(J_NN) through autodiff JVPs, unit-gated; jnnmatch feature (freeze-σ, u1) + 08-21: r3anal Jacobian power-iterated at every NN-rolled dev state (Route A(ii) premise verifier, alert when rho_anal>1.02) |
| 2026-08-21 | 07-14 | training/accept_ft_gate.py | ACTIVE | mechanical FT acceptance gate (per-cell ≤ 1.10× pre-FT) + 08-21: gates Ndot AND Nddot by default (worst order governs), Ny-aware keys |
| 2026-08-21 | 07-06 | diagnostics/monitor_training.py | ACTIVE | training monitor, X1–X6 reflex ladder + 08-21: ep0 train=inf needs 2 consecutive epochs, finalize stale-marker fix (epoch-matched), order-weight-aware inversion, STAB-REGRESSION trigger (fb_s*/n_blown_val) |
| 2026-07-21 | 07-21 | scripts/sge/wiener_amp_tests_job.sh · diagnostics/test_A.py | PROBE | amplification unit checks (jnn era) |
| 2026-07-20 | 07-20 | diagnostics/{analyze_blowup_modes, certificate_transient_growth, compare_arms_stepwise, history_companion_spectrum, unit_check_rollout_closure}.py · scripts/sge/blowup_instrument_job.sh | ACTIVE | blow-up instrumentation suite (per-shell enstrophy, ρ vs max‖Aⁿ‖, lockstep arms, history-FD companion spectrum) |
| 2026-07-20 | 07-07 | training/rollout_aposteriori.py | **ACTIVE** | THE a-posteriori driver: r3anal arm, --track-lte, dissipative proj, kcut/gamma/clip, closure-apply folded/postadd, nddot-depth probe |
| 2026-07-19 | 07-13 | training/wiener_certificate.py | ACTIVE | differentiable per-shell |G_eff| of the closed scheme (single-slot + annulus + developed-refresh, certv2) |
| 2026-07-19 | 07-19 | scripts/sge/submit_w31_p3_certv2.sh | CAMPAIGN | p3 certificate-v2 arm (superseded as method by jnnmatch, Sanaa 07-28) |
| 2026-07-16..18 | — | scripts/sge/{submit_w31_p2_trust, p2_final_eval_job, p2_snapshot_eval_job, postft_eval_job, postft_longroll_job}.sh | CAMPAIGN | p2 trust-anchor FT + its eval/gate chain (produced ACCEPTED vn05) |
| 2026-07-15 | 07-15 | diagnostics/digest_writer.py | ACTIVE | I23b digest (progress.csv/status.md) for cluster jobs |
| 2026-07-15 | 07-15 | diagnostics/plot_w31_{curves,vs_condv2}_20260715.py | CAMPAIGN | the w31 scoreboard figures/table generators |
| 2026-07-14 | 07-14 | training/vn_clip_taps.py | PROBE | offline symbol clip — negative result (no small-symbol clip exists); kept as certificate-falsification probe |
| 2026-07-14 | 07-14 | training/verify_cert_tapread.py | PROBE | tap-read certificate verification (the 07-14 top-row bug fix evidence) |
| 2026-07-14 | 07-14 | scripts/sge/{submit_w31_retrain, submit_anchor_sweep}.sh · diagnostics/bench_grad31_cost.py | CAMPAIGN | w31 retrain + (killed) anchor sweep + kernel-31 cost bench |
| 2026-07-14 | 07-02 | training/train_deriv.py | **ACTIVE** | base a-priori trainer (multigrid S=7; --init-ckpt exact widening, --order-weights, floored rel-L2) |
| 2026-07-13 | 07-13 | diagnostics/{dissproj_ladder_report, truncation_term_ratios}.py · scripts/sge/apost_dissproj_*_job.sh | CAMPAIGN | P0 dissipative-projection ladder (B1/B2 FAIL, B3 PASS) + R-ratio test |
| 2026-07-12 | 07-12 | scripts/sge/apost_psw3_job.sh (+ apost_opt2_rep_job.sh 07-11) | CAMPAIGN | psw3 per-stride-hinge ladder + replication grid (30 truth refs reused) |
| 2026-07-11 | 07-11 | scripts/sge/apost_opt2_job.sh | CAMPAIGN | opt2 verdict ladder (the 16.6x headline) |
| 2026-07-09 | 07-09 | scripts/sge/{train_deriv_rollout_job, apost_rollsmoke_job, apost_matrix*_job, apost_world23_job, eval_deriv_job, diag_job}.sh | CAMPAIGN | rollout-FT three-job unit + 07-09 apost matrix/world23/eval wave |
| 2026-07-09 | 07-02 | training/eval_deriv_by_root.py | **ACTIVE** | per-(member,dT,order) rel-L2 of any ckpt (--model auto; --grad-kernel must match ckpt) |
| 2026-07-08 | 07-07 | training/model_cond_local.py | **ACTIVE** | the conditioned-local deliverable: TapModulator, σ̂ context, (dT/dT_ref)^(S−k) amps |
| 2026-07-08 | 07-08 | diagnostics/diagnose_condlocal_triage.py (+ diagnose_condlocal_init, diagnose_cond_init_sanity, diagnose_head_sign) | PROBE | incident-1827034 triage + init gates |
| 2026-07-08 | 07-06 | training/cond_grad.py | SUPERSEDED(→model_cond_local) | F_spec spectral family — I3 FFT budget; ceiling instrument only, never a deliverable |
| 2026-07-07 | 07-07 | diagnostics/aposteriori_{accuracy,stability}.py · consolidate_apost_cases.py · spectral_error_profile.py · merge/plot indist tools · stencil_manifold_coverage.py · diagnose_sigma_drift.py | ACTIVE | a-posteriori analysis toolkit (accuracy/stability/eps(k)/manifold-coverage/four-way tables) |
| 2026-07-03..06 | — | Theoretical_guarantees/{check_wiener_floor, check_decorrelation_time, convergence_radius, fd_depth_check, temporal_fd_floor_deep, imex_stability_regions}.py | ACTIVE | Props 1–5 + Wiener-floor instruments (CHECK 1–3) |
| 2026-07-02..03 | — | training/ base layer (inherited from main): model_deriv_closure, deriv_dataset, concat_dataset, closure_operators, build_training_data_mmap, slice_deriv_from_deep, resplit_by_window, filter_quiescent_windows, rollout_perfect_closure, rollout_timed_pareto, closure_error_propagation, build_forcing_npy, … | ACTIVE (base) | the S=7 multigrid data/train/eval pipeline this branch builds on |

Theory docs: `docs/{THEORETICAL_GUARANTEES, LTE_RK4_AB4CN2_AB2CN2, error_analysis_shallow_nn}.tex`
(committed 2026-08-19, bdc6fd5 — error_analysis is the full-derivations rewrite; the
`Theoretical_guarantees/` copy is the frozen 07-13-audited artifact).
