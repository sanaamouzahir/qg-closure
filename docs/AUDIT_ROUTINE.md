# Audit as routine (Sanaa process change, 2026-08-04)

Two tiers. The light pass runs continuously; the heavy wave is reserved for
gates. Template validated by the 2026-08-04 tandem audit
(docs/AUDIT_2026-08-04_tandem.md).

## Tier 1 — light audit (continuous, cheap)

Trigger: every commit touching metrics, injection, target-build, mask, or
verdict code (ml_closure/, spatial_closure/, training/ metric paths).

Steps (one closure-reviewer agent on the DIFF, not the whole file):
1. lessons.yaml trigger scan over the diff (tools/lesson_rules/check_lessons.py
   where available; else manual trigger-keyword pass) — every hit answered in
   the commit message or fixed.
2. Metric-change sweep: if the diff touches a metric definition, grep every
   other implementation/caller of that metric — same commit fixes all copies
   (lesson: ad6c1b6 fixed the arm, missed the twin, same commit).
3. Assert audit on new asserts: cross-boundary? (stored vs recomputed, never
   f(x)==f(x)).
4. New comments stating justifications: the stated fact verified, and how.

## Tier 2 — heavy wave (gates only)

Gates: (a) before any reference-package generation (E4-class); (b) before a
campaign verdict / convention lock / model acceptance; (c) after any
convention change; (d) on Sanaa's "it feels fishy".

Protocol (the validated 3-pass shape):
1. **Fresh-context reviewers** — 2–3 agents over the code surface, no lens
   constraint, adversarial, concrete failure scenarios required.
2. **Lens auditors** — disjoint lenses so misses don't correlate: spectral/
   numerics; control-flow/indexing/state; statistics/metrics; loaders/units;
   second-pass fresh eyes on pass-1 files (assume pass 1 missed things);
   cluster-side (job scripts, live installed code BYTE-DIFFED against the
   local reference, deployed-scripts byte-identity — conclusions do not
   transfer without this).
3. **Supervisor verification** — every single-sourced claim verified against
   code AND stored run data before it reaches the ledger; claims that fail
   get REFUTED entries (kept in the ledger — refutations are results);
   contradictions between auditors resolved by data, not seniority.

Ledger format (mandatory sections): certified-clean list (what was checked
and passed, by whom); confirmed defects severity-ranked with fix owner/block;
refuted claims with the refuting evidence; not-certifiable-by-audit residuals
routed to designed experiments (R-arm-class certification). "Zero bugs" is
never claimed; residual risk is enumerated instead.

Discipline rules:
- A finding without file:line + concrete failure scenario is not a finding.
- Data beats plausibility: if a claim is testable against stored run output
  (e.g. none-arm band columns), test it before reporting.
- Every wave ends with lessons extraction: new bug CLASSES become lessons.yaml
  entries (schema: trigger/invariant/detection/enforcement) and LESSONS.md is
  regenerated. Second occurrence of any class must close with a machine check.
