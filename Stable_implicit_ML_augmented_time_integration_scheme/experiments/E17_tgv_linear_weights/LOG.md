# E17 log (coordinator events; times EDT, laptop clock)

- 2026-10-08 18:40: START. Read E15 (spec, log, e15_gpu.py), E12 (e12_gpu.py, Taylor–Green rows 186g–186m), E11 Track
  S2b (e11s2b_gpu.py, the UPWIND5 mechanism in e11s_gpu.py). One ORCD probe (orcdw, login007): socket OK; E15 heater
  chains running, E15 blast/Taylor–Green and E16 pending (per-user GPU limit 2). JAX-Fluids 819edcd: PositivityCounter
  has interpolation_limiter (limited faces) and flux_limiter (Σ(1 − θ), the NASA limiter); per-field counts not
  available. E12 Taylor–Green 128³: K = 400, 82 reference checkpoints incl. 400 (h4_000400.npy present). E15 Taylor–Green
  entries: none yet.
- ~18:45: user addition: ladder of rows 2 and 3 extended with 60h and 70h (same end-time rule).
- ~18:50: spec/SPEC.md written (Part A plan + additions; Part B choices). End-time rule: largest multiple of Δt ≤ 400h
  (30h → 390h, 60h → 360h, 70h → 350h); the hand-over "360h" for 30h conflicts with its own "12 steps" (= 390h); 390h used.
- ~18:55: user additions: limiter counts in every cell (both limiters, total and max per step), cross-reference
  difference linear vs WENO-Z h/4 reference at 400h (by field, by |k| shell, slice plot), incident-log correction.
  SPEC Part A items 4–5 and B2/B5.
- ~19:30: code written: e17_gpu.py (imports e15_gpu / e12_gpu read-only; UPWIND5 copied verbatim from E11; one counted
  f for every method; own RK3/split/reference loops with limiter counts), e17_tables.py (incl. the cross-reference),
  e17_plots.py, e17_chain.slurm / e17_smoke.slurm / e17_final.slurm (all --nice=300), deploy_e17.sh,
  test_chain_rules.sh. Laptop tests: test_chain_rules.sh PASS; tables + plots on an empty set and on a fake set built
  from E12's Taylor–Green entries: no crash.
- ~19:40: deployed 10 files (sha equal). ORCD: test_chain_rules.sh PASS; JAX-Fluids module sha256 recorded from the ORCD
  install (new standing rule). Submitted smoke 25333623 and chain e17_TGVL_128 25333624 (afterok smoke), --nice=300.
  Incident-log correction (Part H "version mismatch") appended to docs/INCIDENT_LOG.md. One waiter, 25-min polls.
