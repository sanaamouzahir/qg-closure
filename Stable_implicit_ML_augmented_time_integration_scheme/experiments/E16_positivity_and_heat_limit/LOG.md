# E16 log (coordinator events; times EDT, laptop clock)

- 2026-10-08 ~17:55: START. Read E15 SPEC.md (Parts A–D) and LOG.md; E15 code (e15_gpu.py); E12 step classes and
  instrumented RK3; E10 StepR.run (predictor call through the E12 shim, GCRO class resolved at run time); E11 Track D
  (d_paths, d_worker: hot-bump state in E11/results/trackD/states/HOTCOND_64, rows 132/133 and 157c); E9 Part A2.5
  (e9aD_gpu.run_X / arn_from, e9a_gpu.region: the random + checkerboard Arnoldi).
- 18:04: one ORCD probe (orcdw, login007): socket OK; E15 chains Q1a_128 / H1_128 running, B2/TGV pending
  (QOSMaxGRESPerUser = 2 GPUs); hot-bump state present (sha in state.json = 66e4703a…); imported shas equal to the
  laptop; pool 721 GB free; no E16 folder.
- 18:10: spec/SPEC.md written (blocks A, B verbatim; notes; Part D choices).
- 18:30: code written: e16_gpu.py (imports e15_gpu read-only; arms by predictor wrapper and GCRO wrapper; positivity
  records; RK3 reference with checkpoints and h/2 own error; Arnoldi via E9 code), e16_tables.py, e16_plots.py,
  e16_chain.slurm, e16_smoke.slurm, e16_final.slurm, deploy_e16.sh, test_chain_rules.sh. Laptop tests PASS
  (PROVENANCE.md).
- 18:17: deployed 11 files (deploy_e16.sh: sha256 equal both sides, LF). ORCD results -> /orcd/pool/005/sanaamz/E16/results.
- 18:18: one ORCD batch: test_chain_rules.sh TEST PASS on ORCD; old-run entry (row 157c) present in E11/results/trackD/d6c.
  Submitted (all --nice=200): smoke 25329517; chains (afterok smoke + SMOKE_PASS marker) hot bump 25329518, strong heater
  25329519. E15 holds the 2-GPU user quota, so E16 waits behind it by design. One waiter, 25-min polls.
