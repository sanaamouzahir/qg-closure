# L-A1 / L-A5 — Acoustic diagnostics (laptop): LOG

- 2026-10-12: spec filed (spec/LA_spec.md). Launched by Sanaa. Laptop CPU only, no cluster jobs, no edits in E31/E32.
  Sequencing (binding): L-A5 now; L-A1 only after L1's weak-heater 128³ replays finish (L1 has laptop priority).
- 2026-10-12: cleanup policy (coordinator, Sanaa-confirmed; replaces "quarantine until confirmed"): after each part is
  complete and its verified results handed back, delete that part's bulk data (saved fields/states, checkpoints, frame
  PNGs, dense matrices, scratch arrays) inside this folder only; keep spec, LOG, report, tables, result JSONs, code.
  Deletions listed here. States L-A1 needs from L-A5 are kept until L-A1 is done.
- 2026-10-12 [A5] code: code/la_lib1d.py (dense 1D truth on top of E28 e28_precond, read-only), code/a5_checks.py,
  code/a5_sweep.py, code/run_a5.sh. Definitions: M_H = E(X) (T-form block with exact inner solves = exact E(X)^-1),
  M_P = E(X) mu0(B_P) (B_P = E28 F1 'hc' = E29 AcRest 'c6', heat first), M_F = per-mode inverse at the mean state
  (rho, u, p means). Two symbol variants for M_F: 'code' (exact Fourier symbol of the code's own J, L at the uniform
  mean state; main) and 'roe' (spec appendix analytic; one change). Dense J by 4th-order central FD (h = 1e-3 rel).
- 2026-10-12 [A5] consistency checks (results/A5/checks.json) — PASS:
  C1 weights: pe_run W_{n+1}(-1, -6, -10) = 0.436 / 0.155 / 0.098, W_d(-10) = -0.0078 (spec 0.44/0.16/0.10/-0.008);
     pe_pfloor 0.436 / 0.154 / 0.097, -0.0073. mu0 = 1 - (29/48) z + z^2/8 for both.
  C2 stiffness ratio |x_k|/|B_k| at the critical mode (|B_k| = 2, rising branch): wave_rest_h30 / wave_m03_h30 = 15.7 at
     CFL 2 (so E28's heat-ratio-30 states are ~3x STIFFER than the 128^3 target 5); new wave_rest_r5 = 5.00 at CFL 2
     (kap0 = 0.0364). Ratio scales ~1/CFL (critical mode moves down): r5 = 2.56 / 1.29 at CFL 4 / 8.
  C3 exactness on the uniform states (unif_m03_h30, unif_m03_r5; CFL 1-8; both sets): dense J circulant to 3e-16;
     code vs appendix symbol: dispersive 4e-11, dissipative 4.3e-5 (HLLC vs Roe |A|), heat 4e-16; rank-one identity
     4e-16; |M_F^-1 A - I|_max = 2e-13 .. 2e-7, always <= eps * cond(Ahat) (cond 1e4 .. 5e10 from E(X) ~ |x|^5): the
     1e-12 target holds where eps*cond < 1e-12 (r5 at CFL 1), elsewhere at round-off; GCRO at tau_in: ONE iteration in
     every cell. Note: at tol 1e-8 (below eps*cond) the E28 GCRO port overflows to inf instead of stalling (library
     behaviour at sub-round-off tolerance; not used for any count).
- 2026-10-12 [A5] sweep launched (runner PID 13177, 1 BLAS thread, results/A5/logs/sweep.log): pe_pfloor on
  wave_rest_h30, wave_m03_h30, wave_rest_r5, unif_m03_h30/_r5; degradation (one change each) tvar{2,5,27}, uvar{010,035}
  and the declared combination tvar27uvar035, on both the r5 and h30 kappa; pe_run check on the main states.
  GCRO counts on G0 (production predictor) AND a white right side (all bands); uniform states white only (G0 is
  round-off on k = 0).
- 2026-10-12 17:00 [A5] first sweep pass (8 states, then 1.5 degradation states) read; two findings changed the plan:
  (1) heat at REST does not break the product (P better than H at every CFL on wave_rest_h30/_r5); the product's
  outliers (|lam| 12-130, min Re -> 0.004) appear only with heat AND flow (wave_m03_h30, wave_m03_r5, unif_m03_*);
  without heat the moving wave is fine to CFL 4 and dips (20 Re<0, min Re -0.13) only at CFL 8 (Doppler).
  -> added wave_m03_r5, wave_rest_h0, wave_m03_h0 (separating Doppler from heat stiffness).
  (2) the mean-state per-mode inverse F collapses already at a 2x kappa variation (CFL 1: min Re 0.14, max |lam| 9.2,
  white GCRO 28 vs H 11): E(X) ~ x^5 varies 2^5 across the domain and a constant-coefficient inverse cannot follow it.
  -> added ONE diagnostic variant FH (one change from F): exact variable-coefficient heat block first, then the
  per-mode factor Ahat^-1 Ehat (M_FH^-1 = F^-1 [Ahat^-1 Ehat] F E(X)^-1; equals M_F^-1 on a uniform state).
  Stopped my own runner PIDs 13177 / 13380 (by PID); the first-pass cells were removed and are regenerated as a
  superset (same code + FH). New runner PID 13474.
- 2026-10-12 16:50 [A5] mode probe (code/a5_modeprobe.py, results/A5/modeprobe.json; uniform moving heated gas, exact
  symbols): the product's outliers sit in bands 4-5 (k = 37-48, at/after the s6 peak, |B_k| = 3-12 = the largest
  acoustic symbols), NOT in the formula's rising-branch band (2-4 / 1 / 0 at CFL 2 / 4 / 8). Removing heat (same flow)
  removes the outliers (max |lam| 2.9-15, but Doppler Re<0 at CFL 4-8); adding a plain advection term to B_P (all
  components) does not remove them (34.9 at CFL 4). Suspect: the at-rest heat-consistent B_P ignores the kinetic terms
  of the temperature functional (dT ~ dE - u dm + (u^2/2 - c_v T) drho), a Galilean error that needs heat AND flow.
  -> added ONE diagnostic variant P2 (one change from P): B_P -> E28 T6 'F2' (heat-consistent operator boosted to the
  local velocity). Restarted the sweep with P2 (cells regenerated as superset). Runner PID 13648 (python child 13652).
- 2026-10-12 16:48 near-miss logged in docs/INCIDENT_LOG.md (kill targets chosen by pattern; nothing foreign touched).
- 2026-10-12 17:05 spec v2 (Sanaa 17:00) filed as spec/LA_spec.md; v1 moved to quarantine/LA_spec_v1.md (coordinator).
- 2026-10-12 17:05 [A5] checkpoint (exactness control PASS) sent to the coordinator (SendMessage; run continues).
- 2026-10-12 17:06 [A5] first full sweep (v1 |k|-index bands, 100 cells) finished; results/A5/cells_v1band/ kept
  (spectra / GCRO identical, only the band grouping changes). Re-run with spec v2 bands: |B_k| = dt (c+|u|)_max |k|,
  |k| = the exact Euclidean discrete wavenumber theta/dx (interpretation: "Euclidean discrete wavenumber" = the grid
  wavenumber, not the central-6 modified one; the central-6 symbol |B_k|_s6 is reported alongside); bands
  [0,.5),[.5,1),[1,2),[2,3),[3,4),[4,6),[6,8),[8,inf); predicted 3, 4. Added the symbol code check M_X = Ahat
  (eig of Ahat^-1 Ahat = 1: 1e-14 at CFL 4 on unif_m03_h30) and the heat-only onset (smallest |B_k| with Re lam_H < 0).
  Runner PID 16126 -> results/A5/logs/sweep_v2.log.
- 2026-10-12 17:07 [A1-prep, allowed now by v2] state builds (code/a1_states.py, run_a1_states.sh, runner PID 16299,
  u1venv JAX CPU 2 threads): E29 e29_jxf imported read-only with its STATES / scratch paths REDIRECTED into
  results/A1/ (nothing written in E29). First the 16^3 kappa x8 rebuild, compared with E29's cached
  TGV_16_ks8_t1.2.npz (reproducibility check), then 32^3 kappa x4 (kappa0 = 0.2).
- 2026-10-12 17:40 [A5] COMPLETE. v2-band sweep 100 cells, no failures; tables results/A5/tables_A5.md, plots
  results/A5/plots/ (bandspec_*, degradation_*), summary results/A5/summary_A5.json; report section written.
  VERDICT (claim, 1D): NOT confirmed. Heat at rest never breaks the product (beats heat-only 2.5-7x even at
  |x_k|/|B_k| = 15.7); the product's failures need heat AND flow, sit at |B| in [4,6) (CFL 2) and [8,inf) (CFL 4-8),
  not [2,4) (within one band only at CFL <= 2); a Galilean-boosted B_P (E28 F2, one change) removes them. Heat-only
  onset of Re<0 at |B| = 2.95-3.1 (no heat) / 3.3-3.5 (heated) vs 2 sqrt 2 = 2.83.
  Per-mode inverse: exact on the uniform state (1 GCRO iteration); passes the velocity-ripple rule (0.35 c), FAILS the
  27x kappa rule (max |lam| ~1e5, white counts capped); FH (heat block first) does not rescue it.
  Premises flagged: (1) the discrete mean-coefficient |x_k|/|B_k| at CFL 2 is 8.1 (16^3 kx8) / 8.25 (32^3 kx4), and the
  128^3 value is the same by kappa/dx scaling, so the spec's "approx 5" is the continuous estimate; kappa0 NOT adjusted
  (copies match 128^3 within 2 %). (2) TGV at t0 = 1.20 has kappa varying only 1.10x (T 0.948-0.980), u/c max 0.35.
  L-A1 SWEEP DECISION: full v2 depth (60 vectors on 16^3, 100 on 32^3 + the 60->100 check); no reduction: the heat-only
  indefinite cluster (62-172 eigenvalues with Re<0 in 1D) is interior and dense. Arms H, P, per-mode X (optional), and
  the boosted product P2 (declared diagnostic arm from L-A5).
- 2026-10-12 17:40 [A1-prep] states built (results/A1/states/): 16^3 kappa x8 rebuild = E29 cache bitwise; 32^3 kappa x4:
  t0 1.200038, h_RK3 3.8534e-4, acoustic CFL of h 0.01631, |x|max (power) 68/137/205/273 at CFL 1-4, ratio at CFL 2 8.25.
  A1 Arnoldi WAITS: L1's 128^3 replays still running (L1 LOG 17:25 queue restarted after an OOM incident).
- Cleanup (A5): no bulk data was produced (no dense matrices or fields saved; cells are result JSONs, kept). Nothing deleted.
