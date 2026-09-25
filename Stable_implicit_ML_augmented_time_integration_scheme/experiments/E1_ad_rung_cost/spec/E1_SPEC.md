# Experiment E1 — Cost of the exact time-derivative rungs of the JAX-Fluids residual by automatic differentiation

## 1. Why
Fourth-order linearly implicit integrator on top of the JAX-Fluids residual f. Needs N^(m) = d^m/dt^m f(u(t)), m=1..4.
Faa di Bruno with directions from the ODE itself: u1 = f(u), u^(p) = N^(p-1):
  N1 = f' u1
  N2 = f' u2 + f''[u1,u1]
  N3 = f' u3 + 3 f''[u1,u2] + f'''[u1,u1,u1]
  N4 = f' u4 + 4 f''[u1,u3] + 3 f''[u2,u2] + 6 f'''[u1,u1,u2] + f''''[u1,u1,u1,u1]
Question: wall time of each contraction and of the full ladder relative to one f evaluation, on 3D grids, on an L40S.

## 2. What is measured
Jitted functions on one L40S, result forced by block_until_ready, compilation excluded (one warm-up call, not counted), then 10 timed calls per quantity. Report mean, std, min of the 10, and compile time separately.
Per configuration (term set x grid x numerics):
| id | quantity | how |
| f | f(u) | one residual evaluation |
| d1 | f'(u) v | one jax.jvp |
| d2 | f''(u)[v,w] | jvp of d1 |
| d3 | f'''(u)[v,w,x] | 3-nested |
| d4 | f''''(u)[v,w,x,y] | 4-nested |
| N2 | d1 + d2 with real directions |
| N3 | d1 + 3 d2 + d3 |
| N4 | d1 + 4 d2 + 3 d2 + 6 d3 + d4 |
| ladder | N1..N4 full recursion, one jitted function from u |
| jet1..jet4 | same rungs by jax.experimental.jet, order 1..4 (pass/fail first, then timed) |
| mem_* | peak device memory after each: jax.local_devices()[0].memory_stats()["peak_bytes_in_use"] |
Every entry divided by t_f of the same configuration.

## 3. Residual wrapper
Env: ~/Stable_implicit_ML_augmented_time_integration_scheme/env on ORCD (JAX 0.11.2, CUDA 13), JAX-Fluids 819edcd editable. Everything touching a device runs through Slurm. Do not modify JAX-Fluids.
Double precision in JAX-Fluids (numerical_setup.precision.is_double_precision_compute=true) and JAX (jax_enable_x64). All checks in double.
Wrapper = pure function of interior conservatives (5,nx,ny,nz): pad -> primitives -> halo update (fill flags from halo manager) -> temperature (+ outer halo) if computed -> space_solver.compute_rhs -> interior rhs. t, dt fixed constants closed over. Managers built once outside the timed function.
Derivatives: d1..d4 nested jvp; ladder as one jitted function; jet route recursive (order k needs u^(k)=N^(k-1)). Verify jet convention on sin. If jet fails on a primitive, record it and continue with nested only.

## 4. Configurations
Case: 3D periodic box, single-phase ideal gas, PERIODIC all faces. DECIDED 2026-09-23: the JAX-Fluids HIT example case (turbulent IC) run with BOTH numerical setups: "weno" (TGV example numerics: GODUNOV WENO5-Z/HLLC, RK3, CFL 0.5) and "aldm" (HIT example numerics: ALDM, RK3, CFL 0.9). Advance IC by 10 of their own RK3 steps before measuring; save that state; reuse for every measurement in the configuration. Record full case_setup and numerical_setup JSONs; between term sets change only the physics flags.
Term sets (numerical_setup.active_physics): A convective only; B viscous+heat only; C all three.
Grids: 128^3, 256^3, 512^3 (rehearsal first at 32^3). One double buffer = 5 n^3 8 bytes: 0.08/0.67/5.4 GB; 512^3 may OOM at d3/d4. OOM is a result: catch, status=OOM, continue. Never average/interpolate across grids.
Directions: the real ones from the recursion. Additionally, for d1..d4 only, repeat once with independent random unit-norm directions (timing should not depend on direction values; no NaN).

## 5. Correctness checks (mandatory, double, all reported)
1. d1 vs central FD in same direction, eps = 1e-6 ||u||_inf/||v||_inf; rel l2 + max cell-wise discrepancy (WENO/limiters have where/max branches; isolated cells may disagree).
2. d2(u,v,w) == d2(u,w,v); rel diff.
3. jet order k vs nested, k=1..4; rel diffs.
4. Every output finite (jnp.isfinite) for every quantity/config; record which fail.
5. jet scalar convention test (sin).
0. (added) wrapper f vs the SimulationManager's own EULER step on the same state: u_new - u = dt f(u).

## 6. Recording
Layout (updated 2026-09-25 after the restructure; see PATH_MAP.md). Root ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E1_ad_rung_cost/:
- code/: run_E1.py, merge_E1.py, e1_wrapper.py, e1_ad.py, e1_checks.py, audit_jet.py, E1*.slurm, configs*.txt, deploy.sh, PROVENANCE.txt, RESTRUCTURE_STAMP.txt; cwd of every job (was: all flat in E1_ad_rung_cost/).
- setup/: case_hit.json, num_weno.json, num_aldm.json, the base case/numerical JSONs (was: E1_ad_rung_cost/*.json).
- spec/: E1_SPEC.md (was: E1_ad_rung_cost/E1_SPEC.md).
- results/<run>/tables/: results_<numerics>_<set>_<grid>.json (raw per task, incl. the 10 timings per entry), results.csv, results.json, checks.json, env.json (was: results/ for production_23614136, results_rehearsal/, results_rerun_l40s/, results_h200_preempt/; audit.json was E1_ad_rung_cost/audit.json).
- results/<run>/configs/<cfg>/: case_setup.json, numerical_setup.json, state.npy of that configuration (was: results*/<cfg>/).
- results/<run>/logs/: the Slurm logs of that run (was: logs/ and results*/logs/).
- debug/jet_min_rule/: jet min/max Taylor-rule debug scripts, JSONs, logs (was: debug_jet/).
Runs on ORCD: rehearsal, production_23614136, rerun_l40s, h200_preempt, audit (tables/audit.json only).
Was (original text, pre-restructure): "Dir: ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E1_ad_rung_cost/ with run_E1.py, E1.slurm, case/numerical JSONs, results.csv, results.json (plus raw 10 timings per entry), checks.json, env.json, Slurm log."
results.csv row per (numerics, term_set, grid, quantity): term_set, grid, precision, quantity, mean_ms, std_ms, min_ms, compile_s, peak_mem_GB, ratio_to_f, status ; status in {ok, OOM, jet_missing_rule:<primitive>, nonfinite}; ratio_to_f uses mean of f from the same numerics/term set/grid. Also record XLA per-executable memory_analysis (order-independent) as an extra column.
(Note 2026-09-25: the csv as written by merge_E1.py since e96f9b1 has columns numerics, term_set, grid, precision, quantity, mean_ms, std_ms, min_ms, compile_s, peak_mem_GB, xla_mem_GB, ratio_to_f, status, directions; a row a run never reached carries the run's own status, e.g. fatal:<Error> or OOM:<stage>, and "missing" only if the run completed.)
env.json: JAX/jaxlib versions, CUDA plugin version, GPU model, driver, node, Slurm job id, JAX-Fluids commit, Python version, date.

## 7. Deliverables
results.csv, checks.json; short report: (i) t/t_f table for d1..d4, N2..N4, ladder, jet1..jet4 per numerics/term set/grid; (ii) compile times; (iii) memory column + OOM entries; (iv) outcome of every check incl. jet convention and missing Taylor rules; (v) every deviation from these instructions and why. Also state 2 t_f and 6 t_f per configuration. No conclusions beyond the numbers.

## 8. Never
No JAX init on the ORCD login node. No compilation inside timed values. No float32 checks. No JAX-Fluids modification. No change of reconstruction/Riemann/limiter between term sets. No silently skipped configuration: every planned entry appears with a status.
