# E27 Part B′ — remaining order loss with exact weights (FINAL spec, lane O2, 2026-10-09)

History: drafted after Part A as `E27_PartBprime_spec_DRAFT.md` (kept unchanged). Sanaa ruled on 2026-10-09 that Part B′
runs in parallel with the new-weight lane (O1), and that order is judged in 3D only (Taylor–Green 128³ cell, 10 and
20 × h_RK3, window 400 h_RK3, against E17's certified linear-weight RK3 h/4 reference). This file replaces the draft's
"laptop pass criterion" (1D order ≥ 3.8), which Part A showed even the exact weights cannot meet.

## Question
With the exact φ-weights (Krylov, A4 arm "kex") the 3D Taylor–Green 128³ cell reaches order 3.34 from 10× to 20× h_RK3
(1.58e-10 → 1.60e-9 at 400 h), not ≥ 3.8. What carries the rest? Every fix found that is not a weight change goes to
lane O1 through `report/PartBprime_findings.md`.

## Facts already on record (no new run needed to state them)
- The first scheme step carries most of the gain and most of the remaining error: after one step, kex 4.25e-10 (10×,
  t = 20 h) and 9.60e-10 (20×, t = 40 h). One-step ratio 2.26, i.e. a one-step "order" of about 1.2.
- The kex 10× error then DECAYS over the window (4.25e-10 → 1.58e-10); the 20× error grows to a plateau (1.60e-9).
- RK3 at h_RK3 on the same f has error 1.33e-11 at 10 h and 1.48e-12 at 20 h (E26 RK3 row): the early error of every
  method decays, which points at a fast transient in the start state (the Taylor–Green state at t0 was evolved with
  WENO5-Z weights; the run switches f to linear weights at t0).
- The E26 order diagnostic (running weights): ε × 10 and ε × 0.1 of the FD slope leave every error unchanged to 3–4
  digits; RK3 start at h/4 instead of h leaves every error unchanged; the tight solve (accept only at |G| ≤ 1e-10 |G0|)
  fails at step 1 at every M.

## Hypotheses and tests (ONE change per arm; all on Taylor–Green 128³ unless stated)
Arms use the running weights ("rat", E26 'gt' exactly) unless the hypothesis needs the weights; the exact-weight Krylov
path ("kex", ~5× wall) only where the question is the remaining loss at exact weights.

(a) **Stiff start component.** The start state carries a fast (heat-stiff) transient that the running P/E damps only
    ~10× per step.
    - a1 Direct measurement: time-derivative norms ‖dᵏu/dtᵏ‖, k = 1…4, along the reference trajectory at t/h_RK3 = 0,
      1, 2, 5, 10, 20, 40, 100, 200, 400 (forward differences of an RK3 h/4 trajectory, δ = h_RK3/4), split into
      wavenumber bands (|k|∞ ≤ N/16, ≤ N/4, > N/4). A transient shows as large high-band higher derivatives that decay.
    - a2 Developed start: the scheme starts from the reference state at t0 + 100 h (window 100 → 400 h, every
      M ∈ {5, 10, 20} divides 300 h); rat and kex. Same scheme, same start procedure (RK3 over the first interval).
    - a3 Start-up remedies (only if a2 moves the order): longer RK3 start, damped first step, etc.
(b) **History start values.** Answered from records: the RK3 start error is 1.3e-11 at 10 h (E26 RK3 row, start error
    rows), 30× below the first-step error, and the RK3 h/4 start changes nothing (E26 start4). A reference-history
    arm is run only if a2 shows the start matters.
(c) **Solve tolerance / FD slope / stop-rule floor.** c1: why the tight 1e-10 solve fails (read the E26 tight step
    records: residual vs update norms per pass). c2: a converged-solve arm — accept only when the Newton update has
    reached round-off (‖d_k‖ ≤ 1e-12 in the scheme norm, or a stalled update ≤ 1e-10), pass cap 15, everything else
    unchanged — at rat 2/5/10/20 and kex 10/20. The error per step attributable to the solve is then ≤ ~1e-15.
(d) **κ′ frozen at u_n in L.** Same step with L (the exact heat Jacobian incl. κ′) rebuilt at a different point; the
    history N_n, N_{n−1}, the right side, the residual and the chord use the new L; the preconditioner stays at u_n
    (it changes the convergence, not the answer). Points: u^P (SBDF2 predictor), ½(u_n + u^P), and the oracle
    u_ref(t_{n+1}). Run from the developed start (a2) with the converged solve (c2) and exact weights, so neither the
    start, the solve nor the weights can mask it.
(e) **Reference convergence.** RK3 at h_RK3/8 from t0 to 40 h and 400 h against the h/4 reference: the difference is
    7/8 of the h/4 error. Cross-check with RK3 at h_RK3 (error 4.06e-12 at 400 h ⇒ h/4 error ≈ 6.4e-14 by order 3).
(f) **Resolution.** Taylor–Green 64³ (Δx = 1/64, h_RK3 = 4.08e-4, own E26 RK3 h/4 reference, window 200 h): rat and
    kex at 5/10/20 from t0 and from the developed start t0 + 40 h (every M divides 160 h).

## Read-out (per arm)
Error at the common end time and along the window (every 10 h), order 5→10 and 10→20, error split by wavenumber band
at every error point, step clauses, passes, measured raw f calls and wall seconds, Krylov L applications. Consistency
checks before any verdict: the A4 rat/kex numbers must be reproduced by the base arms; orders must agree with the
error ratios; band fractions must sum to one.

## Decision rule
- If an arm lifts the kex order to ≥ 3.8 (or the rat order by the same factor), the change is written to
  `report/PartBprime_findings.md` with its cost and reported to main with a short table.
- If none does, the finding is the mechanism with its measured share of the error (the stiff-regime order of the
  Hermite step itself is then the remaining candidate, by the scalar Prothero–Robinson model: error ~ Δt⁴/x²).

## Cluster rules for this lane
Job names `o2_*`; ≤ 4 GPUs at once (lane O1 shares the account); results under
`results/O2/` (→ `/orcd/pool/005/sanaamz/E27/O2`); one fresh python process per entry; no scancel/scontrol in scripts.
