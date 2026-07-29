# GOALS.md — open research goals (charter I32; each goal is a contract)

Maintained by Sanaa + supervisor. Statuses: OPEN / MET (evidence pack) /
EXHAUSTED (budget spent, closing report). The supervisor may PROPOSE edits,
never apply them (I32 hard limit).

---

## GOAL-001 — δR temporal closure: jointly stable and accurate (OPEN — RATIFIED by Sanaa 2026-07-28, incl. tier split and the ranked queue's YELLOW designs)

**One sentence:** the w31-lineage δR closure achieves, in every one of the 41
(member, ΔT) cells of the S=7 sweep pool, an augmented-scheme amplification
factor at the analytic-closure level together with single-digit a-priori
accuracy — making AB2CN2+NN stable at coarse ΔTs where bare AB2CN2 amplifies,
as the stability-region theory guarantees is achievable.

**Completion criterion (falsifiable, per-cell — never pooled):**
1. ρ(J_augmented) at TRUTH states ≤ 0.98 in 41/41 cells
   (`jnn_rho_by_root.py`, gates U0/U2/U3/U4 enforced, U1 informational,
   frozen-conditioning JVP, n_iter ≥ 40).
2. A-priori N̈ rel-L2 ≤ 10% in 41/41 cells (`eval_deriv_by_root.py` vs the
   saved analytic targets), Ṅ not regressed >1.5× vs w31 in any cell.
3. Same ρ bound at 15-step self-rolled states in 41/41 cells (measured only
   after 1 passes — the acceptance ordering: truth before rolled).
4. Confirmation: 64-step free rollout on val windows — zero blow-ups at
   ΔT ∈ {5.0e-3, 1.0e-2, 1.5e-2}.
Evidence pack = the four tables + the winning arm's config/ckpt + campaign log.

**Budget (ratified):** 500 GPU-h total (≈12 training arms at ~35 GPU-h + ~80
GPU-h diagnostics); calendar ceiling 3 weeks from ratification; max 2
concurrent training arms + diagnostics.

**Authority tiers (ratified):**
- GREEN (auto-launch): single-change arms warm-started from the accuracy
  champion with λ_vn ∈ [1, 30], anchor ∈ [0.4, 4.0] (proportional rule I31b),
  vn-developed-steps ∈ [0, 30], loss-mode changes within the existing trainer
  (hinge / jnnmatch / frozen-conditioning penalty variant); probe/estimator
  changes (multi-apply power iteration, probe keying); per-cell diagnostics
  and rho drivers; kill-and-relaunch; supersession kills.
- YELLOW (queued for Sanaa): architecture/model-class changes (incl. the W2
  `--nddot-depth` structural override, new input features, stencil-width
  changes); λ/anchor outside the GREEN ranges; >2 concurrent arms; any edit
  to the anchor's targets or rel_floor; training-data changes.
- RED (never autonomous): the locked model facts (CLAUDE.md), data pipeline
  / target regeneration, goal edits, production promotion.

**Status:** OPEN. Live: arm `jnn_match_a12` (Jacobian-action matching —
launches on cluster recovery, supersedes `t0_a12`), the w31 per-cell ρ
baseline (`rhoW31` array). Campaign log: `campaigns/GOAL-001.md`.
