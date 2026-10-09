# E15 log (coordinator events; times EDT, laptop clock)

- 2026-10-08 16:35: RESUME. The previous E15 coordinator was stopped by accident. Found: no E15 folder on the laptop; one
  batched ORCD probe (orcdw, login007): no E15 directory, no E15 job in squeue, no E15 job in sacct (last 3 days). So
  nothing had been written or submitted; nothing to deduplicate. Started from the plan as handed over.
- 16:40: read E12 (spec, report, log, code e12_gpu.py, tables, ORCD results copy: plans K = 2700 / 9000 / 200 / 120 /
  400, M_obs 90 / 450 / 1 / 1 / 5; strong heater has REF4/REF2 and new-scheme ladder but no RK3c/SPLc/SPLFc — the known
  2026-10-08 chain-cancel incident) and E14 (spec, tables; the E1 rule = e14_tables.replay "E1").
- 16:45: spec/SPEC.md written (Part A = plan; Part B = choices: E1 = E14's rule online with raw e_est, ruled rule as
  fail-safe; heaters force a true residual when the E1 test on update norms passes; M_run = largest grid value ≤ M_obs
  dividing K; split 1, 2, 5 h added on all three Run-C cases at both tolerances; REFCHK re-use check with sha manifest;
  Run D via E14's tight solve).
- 16:50: code written: e15_gpu.py (imports e12_gpu and e14_gpu read-only), e15_tables.py, e15_plots.py, e15_chain.slurm
  (no scancel; final job submitted once by the last chain), e15_smoke.slurm, e15_final.slurm (CPU), deploy_e15.sh,
  test_chain_rules.sh.
- 16:55: laptop tests: test_chain_rules.sh PASS; E1Rule vs E14 offline replay on 90 recorded steps: 90/90 identical stop
  pass and clause; tables/plots on a fake result set: no crash (fixed: utf-8 writes of τ on Windows).
- 16:56: one batched ORCD check: imported code sha256 equal to the laptop (E12 e12_gpu.py f7c4cfa1…, E14 e14_gpu.py
  fb7f7e43…, E9 partH, E10, E8); E12 references present (weak heater 81+81, strong 104+104, blast 128³ 82+82, blast 64³
  74+74, Taylor–Green 128³ 82+82, smoke2 6+6); pool 721 GB free; env matplotlib 3.11.2; queue empty.
- 17:00: deployed 10 files (deploy_e15.sh, sha256 equal both sides, LF). test_chain_rules.sh PASS on ORCD. Submitted
  smoke 25323495 and chains (afterok smoke + SMOKE_PASS marker): weak heater 25323496, strong heater 25323497, blast
  128³ 25323498, blast 64³ 25323499, Taylor–Green 128³ 25323500. One waiter, 25-min polls.
- 17:25: poll: SMOKE_PASS (smoke 25323495 COMPLETED 21:50 min; every smoke entry recorded; REFCHK matched on both 64³
  cases). Weak and strong heater chains running (probes started; weak heater at 100 h_RK3: every step E1 in 3 passes).
  Blast and Taylor–Green chains pending (per-user GPU limit). Smoke notes to check later: lockstep weak heater 64³ at
  10 h step 2 answer ratio 6.7 with the tight solve ending "unreachable" (tight not converged — see the spread rule).
- ~17:28: USER ORDER: tight-CG (1e-10) split runs on blast 128³ (1, 2, 5, 10 h + own max) and blast 64³ (1, 2, 3, 5 h +
  own max), in the equal-error readouts. SPEC Part C. Code: CASES B2_128 / B2_64 split lists; stale-plan rebuild.
  test_chain_rules.sh PASS.
  Redeployed 10 files (sha equal). Blast chains 25323498/25323499 still pending: they run the new split entries after Run A/D.
- ~17:38: USER ORDER: full adopted configuration on Taylor–Green 128³ (2, 5, 10 h + probe). SPEC Part D. Code: CASES
  TGVr_128 arm a + ladder + probe; plan rebuilt if its ladder is incomplete; tables: Taylor–Green scheme text, E12 points
  kept in the readouts. test_chain_rules.sh PASS; tables on the fake set: no crash.
- 17:42: redeployed (10 files, sha equal). One ORCD batch: backstop chain jobs behind the pending case chains (afterany;
  they serve as the chains' successors; lock + --remaining make them exit if nothing is left; nothing cancelled):
  blast 128³ 25325500 (after 25323498), blast 64³ 25325501 (after 25323499), Taylor–Green 128³ 25325502 (after
  25323500). Plans verified on ORCD: blast 128³ split 1/2/5/10 + own max at 1e-10; blast 64³ 1/2/3/5 + own max;
  Taylor–Green probe listed first.
- 18:18 poll: weak heater Run A done (10, 20, 50, 90, 100 and M_run = 300 = M_obs: all marches ok); Run D weak heater
  20 h and 90 h done: answer check FAILS (ratios 2.6–7.1 and 3.1–3.9; tight solve ends "unreachable" at ‖G‖/‖G0‖ ~
  2–10e-8 every step). Strong heater 10 h nearly done (1e-6 clause every step; E1 never fires: ŝ = ∞ because ρ_3 > 0.9).
  Diagnosis: E1's contraction ratio is corrupted by item-2 linear-residual passes (SPEC Part E).
- ~18:30: code: diagnostic arm c (item 2 off) for the heaters, NEW + LOCK entries listed before the split runs; tables
  and plots show it. test_chain_rules.sh PASS; tables on the fake set: no crash.
- 18:47 poll: arm c (item 2 off) Run D weak heater: 20 h 10/10 pass (ratios 9e-5 – 2.1e-3); 90 h 9/10 pass (step 10
  ratio 0.26; others 1e-3 – 0.023). Diagnosis of Part E confirmed. Weak heater arm c ladder running; strong heater chain
  on its new-scheme ladder. Another experiment (e16_*) now shares the per-user GPU limit.
- 19:40 poll + fetch (scratchpad fetch1): weak heater chain COMPLETE (all entries). Interim Run A, weak heater: final
  config (arm a) errors at the last common checkpoint = 1.09–2.05 × E12's at 20–100 h (answers degraded, consistent with
  Run D) at 0.41–0.48 × E12's f-count; arm c (item 2 off) errors = 0.985–1.00 × E12's at 0.50–0.72 × E12's f-count and
  0.42–0.56 × wall. Strong heater 10 h: errors = E12's (1e-6 clause every step), still on its ladder. Blast 128³ chain
  started (REFCHK matched).
