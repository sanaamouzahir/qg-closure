# E25 log (background agent events; times EDT, laptop clock)

- 2026-10-09 ~13:00: brief received (Sanaa rulings 2026-10-09: item 2 off with E1; E1 guard θ_k < 1 and ‖G_k‖ ≤ c‖G0‖,
  c = 1e-3 heaters / Taylor–Green, 1e-2 blasts provisional). Read E15 (e15_gpu.py E1Rule, march15, run_lock, plans,
  REFCHK), E16 (e16_gpu.py march16, run_ref16, pred16), E21, E24 (driver template), E10 StepR's rule calls.
- Found: the E1 stop lives in E15 code/e15_gpu.py class E1Rule (StepR resolves S8.S0Rule = e15_gpu.rule_factory);
  E16/E21/E24 all reuse it. E1's own test sets ŝ = ∞ for ρ ≥ 0.9, so the θ < 1 half of the guard cannot bind when E1's
  test passes; ‖G‖ ≤ c‖G0‖ is the binding half.
- Pre-run expectation from the stored records (laptop copies): E15 arm c heater max ‖G‖/‖G0‖ at an E1 acceptance
  = 5.4e-4 (weak heater 90 h, answer-check cell) → zero refusals expected at c = 1e-3. Blasts (E15 arm b): 128³ 2 h
  max 2.55e-3, 64³ 1 h 5.67e-3, 64³ 2 h 1.06e-2 → refusals expected only on blast 64³ at 2 h_RK3.
- ~13:20–13:40: written code/e25_guard.py, test_e25_guard.py, e25_gpu.py, e25_job.slurm, e25_end.slurm, e25_tables.py,
  deploy_e25.sh, test_chain_rules.sh, spec/SPEC.md.
- Laptop checks: test_e25_guard.py ALL PASS (refuses at θ = 1.05 and θ = 1 with E1's test forced true; refuses at
  ‖G‖/‖G0‖ = 5e-3 > 1e-3 and continues to E1 at the next pass; boundary ‖G‖ = c‖G0‖ accepted; refused with floor 4.9e-3
  > 1e-3‖G0‖ fails the step; blast c = 1e-2 accepts 5e-3 and refuses 1.06e-2; identical to E1Rule on 2000/2000 random
  guard-satisfied sequences; item 2 + E1 raises). test_chain_rules.sh TEST PASS. Entry lists / gating on a fake results
  folder ok; REFCHK on the laptop records "mismatch" (no reference files there, as expected). Tables on a fake set made
  of E15 arm c / arm b and E16 / E21 rows: no crash, 0 reconcile items.
- 13:39: deployed (deploy_e25.sh: DEPLOY OK, 10 files, sha256 equal both sides); ORCD test_chain_rules.sh TEST PASS on the login node (python compile + guard unit test, no jax). WENO tangent e2_weno_tangent.py on ORCD sha256 7b17c953…0799 (unchanged). Submitted smoke e25_S 25422245 and chains (afterok on the smoke) e25_H 25422247 (strong heater), e25_W 25422248 (weak heater + both blasts), e25_T 25422249 (hot bump). Queue congested (other studies' jobs pending on Priority).
- 13:55 poll: smoke 25422245 done 13:46, SMOKE_PASS: weak heater 300 h_RK3 step 2 G0 equal to E15 arm c's record (rel diff 0.0); hot bump 200 Δt_cond step 2 G0 equal to E21 arm i5's record (rel diff 0.0). Chains e25_H 25422247 and e25_W 25422248 started 13:46/13:48 (REFCHK both matched-recorded, ladders at 10 h_RK3 running); successors 25423166 (H) and 25423274 (W) queued afterany.
- 14:40 (E26 agent) Sanaa ruling 2026-10-09 afternoon: guard = ‖G_k‖ ≤ c‖G0‖ ALONE (θ_k < 1 dropped, inert because E1's
  test needs ρ < 0.9). Laptop code/e25_guard.py: docstring + GUARD["theta_clause"] = False default (True restores the
  combined form); test_e25_guard.py: θ tests now run with theta_clause=True, new checks "amended form is default" and
  "amended == combined on 2000 random real-E1 sequences" — ALL PASS. NOT redeployed to ORCD: the running/pending E25
  chains (25422247/48 running, 25423166/25423274/25422249 pending) keep the combined-form copy whose sha their logs
  record; the decisions are provably identical, so their results stand for the amended guard. E26 uses its own copy.
