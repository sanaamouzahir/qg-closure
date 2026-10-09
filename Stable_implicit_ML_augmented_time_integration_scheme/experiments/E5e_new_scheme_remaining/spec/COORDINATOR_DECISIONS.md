# E5e coordinator decisions (2026-10-02) — override E5e_SPEC.md where they conflict; cite each in the report

F1. Nothing blocks the queue. Interim reports (E5b, E5d checks, etc.) are written as FILES on ORCD and never pause the chains. This supersedes E5d E2's "interim report before production".

F2. Global queue order (all runs on ORCD, laptop-independent per the coordinator's previous instruction):
  (1) E5d checks C1–C5, C7, C8, C6;
  (2) E5e §1 (S1 → S2 → S3);
  (3) E5d production at 20×;
  (4) E5e §2 (O1–O4);
  (5) E5e §3 (D1–D3);
  (6) E5b/E5c remaining work on the new scheme (per E5d E1), at 20×;
  (7) E5e §4 (X1);
  (8) all 10× work;
  (9) 5×/1×.
  A failed check blocks only its dependents.

F3. Reference error. Every step-error measurement against an RK3 reference also records the reference's own error estimate (RK3 at h vs h/2 over the same span). For S2 at Δt ≤ 5 × h_RK3, the reference is RK3 at h_RK3/8, Richardson-corrected (p = 3), as in E5d E3; otherwise the measured "order" is RK3's.

F4. S1/S3 on the chaotic cases (TGV, KH): pointwise error against RK3 decorrelates over long horizons regardless of the step, so also record decorrelation-insensitive diagnostics (‖u‖, kinetic and internal energy, enstrophy, max Mach) for both runs. Stability flags rely on non-finite states and on those diagnostics, not only on pointwise error. S3 records the first instability's field and location (cell index and value of max |δ| or the first non-finite cell).

F5. Default configuration until E5d has a best one for a case: M8a (ADI heat H4 × Beam–Warming flow, Rusanov, c = 29/48), FGMRES(10), η = 0.1, δ = Z y. Record which configuration each run used.

F6. GCR(10) and GCRO-DR are implemented in E5e code (GCRO-DR per Parks et al., SIAM J. Sci. Comput. 28, 2006), each validated on one 64³ system against FGMRES (same solution to the tolerance) before timing.

F7. Status file: experiments/E5e_new_scheme_remaining/results/STATUS.md (POOL-backed), updated at the end of every group, covering the whole E5–E5e program: job, stage, state, start/end, status counts. The report script regenerates the E5e report at the end of every job.

F8. Infrastructure and rules as in E5 D7. The program must be fully laptop-independent (keeper chain, automatic planning).
