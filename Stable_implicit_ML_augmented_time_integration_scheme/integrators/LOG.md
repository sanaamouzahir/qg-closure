# Integrators LOG (append-only)

## Sonnet: ORCD vs laptop code comparison (2026-10-18)

Socket orcdw: Master running. One ORCD call made (sha256 + mtime over *.py/*.json/*.slurm/*.sh in code/ of E31, E27, E26, E16, E15, E12, E10, E8, E6, E17, plus E27 results/O1/sets/*.json). Nothing fetched, no second call.

Counts: 191 files on ORCD. 181 identical, 10 differ, 0 on ORCD but missing on laptop. Laptop has about 100 additional files not on ORCD (mostly newer E31/E27 code incl. e31_run_x4r2_v3.py, deploy payloads); expected, ORCD was not yet deployed with them.
All 5 O1 sets/*.json (pe_deg3, pe_pfloor, pe_r2, pe_run, r2_4443): identical.

Differing files (all laptop mtime newer than ORCD mtime, so ORCD is NOT newer anywhere; action: none, nothing staged in integrators/_orcd_fetch/):
- E26_linear_weights_fair/code/e26_splf_diag_cpu.slurm
- E27_order4_recovery/code/deploy_e27.sh
- E27_order4_recovery/code/deploy_o1.sh
- E31_lock_scheme/code/CDX/cdx_dx_diff.py
- E31_lock_scheme/code/DH/e31_dh.py
- E31_lock_scheme/code/DXA/dxa_dx_diff.py
- E31_lock_scheme/code/WINS/wins_arms.py
- E31_lock_scheme/code/WINS/wins_tables.py
- E31_lock_scheme/code/e31_run.py
- E31_lock_scheme/code/e31_tables.py

Conclusion: laptop copy is the latest for all compared code folders; Opus builds on the laptop tree.

## Opus (code): package build and checks (2026-10-18)

Read before building: integrators spec v1 (in full); SPEC_INDEX v5; E31_spec v2.4 (changelog); E31_rulings 1-41; X4 round-1 verdict (8397e89a); RHEM2 deploy spec rev 21:10 (sha256 ba3dda80, sections 1-8); memory rulings-20261016; pe_pfloor.json + gatecfg/config.json; lessons.yaml (L008, L011, L012, L014, L017, L026 relevant). Sonnet's comparison above: nothing on ORCD is newer, so the build uses the laptop tree.

**Reference used for bit-identity (supervisor note).**
- PRIMARY: `x4_rhem2_v2.py` 11526ba5 + `x4_re31_v2.py` 668a5960 + `e31_run_x4r2.py` 4387a0d5. That is the code that produced the round-1 and ceiling results.
- Also compared: `x4_rhem2_v3.py` f206955a + `x4_re31_v3.py` ecd0eb36 + `e31_run_x4r2_v3.py` 4c8f919d, the spec's named runner, which is laptop-only.
- v3 vs v2 confirmed first. X4's own test exists: `python -I experiments/X4_hem_novelty/scheme/code/test_x4r2_v3_attempts.py` gives 6/6 PASS (19 s).
- v3 and v2 differ in no number on the accepted trajectory. They differ only in the attempt records and in c-unit bookkeeping (the runner-side c rounding fix, not scheme numerics).
- The package carries v3's records. Every identity test compares the package against BOTH, imported read-only from the experiment folders with sha256 asserted (tests/_refs.py). The package is never compared with itself (L008).

**Free RAM at start: 2.85 GB (below the 4 GB gate).**
- I ran only the tiny tests: 1-D grids M = 16 / 32, numpy, under 45 s each, a few hundred MB.
- The gate is the improvement lane's queue rule. I flag it here rather than wait.
- Free RAM during the final runs: 3.1 GB.

Checks (all from the project root, laptop CPU, python 3.12.10, numpy 2.5.1, scipy 1.18.0, no jax):
| command | result |
|---|---|
| `python -I experiments/X4_hem_novelty/scheme/code/test_x4r2_v3_attempts.py` | 6/6 PASS (v3 == v2 numerics, X4's own test) |
| `python -B -I integrators/tests/test_scheme_identity_1d.py` | 4/4 PASS, 43 s. See (a) and (b) below |
| `python -B -I integrators/tests/test_addons.py` | 4/4 PASS. See (c) below |
| `python -B -I integrators/tests/test_baseline_1d.py` | 4/4 PASS. See (d) below |
| `python -B -I integrators/tests/test_rhs_verbatim.py` | 3/3 PASS. See (e) below |
| `python -B -I integrators/tests/test_new_run.py` | 3/3 PASS. See (f) below |
| `python -m pytest -q -p no:cacheprovider integrators/tests` | 18 passed |
| `python -B -I integrators/tests/gpu/identity_3d.py preflight` | ok: reference shas match, package imports jax-free |
| GPU harness compare logic, synthetic dirs in the scratchpad | equal states → IDENTICAL (exit 0); a one-ulp state change or a one-unit n_f change → DIFFERENT (exit 1); no states → NOT_EXERCISED (exit 2) |

**(a) Step identity: 20 march cases** (heater, hot spot and Burgers).
- Covered:
  - the starts: half2, ramp4, ramp4ts and onestep;
  - every ablation: nohess, nopred, embnd, gstop, newtonk, polewise, tcyc4 with multigrid solves;
  - multigrid V-cycle counts;
  - natural halvings, the Newton fallback, a correction cap of 2 or 3, a GMRES cap of 3, and a failed_step.
- Result: final states bit-equal to v2 AND to v3. Every accepted record is equal on every key except wall_s, i.e. n_f, n_J, n_H, n_L, n_S, n_krylov, n_corr (functional and Newton), n_switch, n_rho, Krylov per correction, V-cycles per solve, e_est, rho, modes, stop and crates. The fail markers are identical, and the package records equal v3 records on every key.

**(b) Driver identity: `scheme.march.march` vs `x4_re31_v2.run` and `x4_re31_v3.run`**, with the 1-D problem and X4's FakeR31.
- Cells (8 in total):
  - the H1-like half2 cell at x450 n20, both end-state-only and +allst;
  - the HOT-like ramp4 cell at x150 n2 with natural halvings, and the same with cap 3 (3 halvings);
  - hot spot ramp4 +nohess;
  - heater half2 +nopred+embnd+allst;
  - ramp4ts +allst.
- Result: every saved state bit-equal; per-step counters equal; failed-attempt records equal (v3); halvings and status equal; totals equal.
- Mutation check: a one-ulp change of the package's EW0[0] breaks the identity, so the test is not vacuous.
- Body check: `scheme/rhem2.py` below its coefficient loader is byte-identical to `x4_rhem2_v3.py`.

**(c) Add-on registry.**
- With every switch off (3 spellings of off), the scheme is bit-equal to `x4_rhem2_v2.RHEM2`.
- Each of the 7 ablation switches is bit-equal to the reference constructor flag.
- A run-folder add-on file is loaded by `load_run_addons`. With its switch OFF, the run is bit-equal; with it ON, the trajectory differs.
- An unknown switch name is refused.

**(d) Baselines.**
- `baseline.rk3` vs `E27 e27_step1d.rk3_lin`: 20 steps at h_RK3 of the 1-D case 'ewave', bit-equal.
- `baseline.enright2` vs `x4_rbench1d.enright2_independent`: heater and hot spot, bit-equal.
- `baseline.strang.split_interval`'s loop is text-equal to `e26_gpu.run_split`'s after the name map.
- SDIRK2 reproduces its stability function, and is L-stable.

**(e) Adapter source text.**
- `rhs/jaxfluids_heat.py` (Prob3D, L3D, _gmres_right, _summ_solves, _unit_costs, _cost_measured) equals `x4_re31_v3.py`'s (= v2's) with exactly the 3 declared edits.
- The conduction solve and stage equal `e19 make_cond_nl`'s.
- The SBDF2 statements equal `e8 pred_sbdf2_exact`'s.

**(f) new_run tool.**
- The snapshot of 31 files is clean under `--check`.
- A fresh process imports `integrators_boot` with the live package's parent FIRST on sys.path. It still gets the snapshot, and the snapshot's march sha equals x4_rhem2_v2's.
- A second snapshot into the same run is refused.
- One appended byte is detected by `--check` and by the boot.

Bit-identity on the 3-D stack needs the GPU. It is prepared as `tests/gpu/identity_3d.slurm` (HANDOFF.md) and is not run yet.

**Lesson flags** (lessons.yaml):
- L017: the existing production job script `E31_lock_scheme/code/e31_job_x4r2.slurm` embeds its identity gate as a heredoc python payload (`$PY - ... <<'PYEOF'`). That is the pattern L017 forbids. It is not edited here (experiment folders are frozen). The new identity_3d.slurm has no heredoc python.
- L012: the 3-D adapter binds the E-chain internals (`cx.ops._f`, `_jC`, `_jG`, `RC.f`, `e6_core.EnergyRow` / `Kernels` / `jacobi_diag`, `x3_heatpc.jax_kernels`) without a signature pin, exactly as the production adapter does. Its protection is the GPU identity job, which runs both on the same deployed files with sha256 asserted.
- No other relevant lesson is violated by the package.

Side effects:
- An early run without -B wrote `integrators/scheme/__pycache__/` and .pyc files into existing (git-ignored) `__pycache__` folders under experiments/. No tracked experiment file was changed.
- The tests create and remove their own temporary folders in the system temp dir (no project file is deleted).
- No file outside `integrators/` was written, apart from scratch outputs in the session scratchpad.

No INCIDENT entry: no problem was resolved. Nothing failed that needed a fix.
