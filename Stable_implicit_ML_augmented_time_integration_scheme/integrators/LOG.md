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

## Sonnet: commit + deploy + submit (2026-10-18)
Commit c4d9c36e (branch e1-land, pushed, 34 files: the 33 HANDOFF paths + spec/integrators_spec.md which was untracked). No conflicts on ORCD; the 4 pre-existing reference files matched their pinned sha. ORCD got ADDED-only files (34 package files + 3 v3 files); tests/gpu/logs created; DEPLOY_STAMP.txt written under ORCD integrators/. Job 26289354 submitted from integrators/tests/gpu.
sha256 laptop == ORCD for all 37 deployed files (checked):
  4c8f919dc7fda4b2e2239a66b30f5a97bc068fd25a1b24c316128c75549cc168 experiments/E31_lock_scheme/code/e31_run_x4r2_v3.py
  ecd0eb36170e193214e0a5e36c888f85b39ddd208b9b41b3c5b2201a20207400 experiments/X4_hem_novelty/scheme/code/x4_re31_v3.py
  f206955a4cf01cc6b640274637840f0e76a9537ed16f4cf38bcd369e216e0ceb experiments/X4_hem_novelty/scheme/code/x4_rhem2_v3.py
  b7fd1758846dc3d9e0ce13457f142d9b96255fb91fbf70c7b6efa4547fd6d39c integrators/CHANGELOG.md
  613533cd43402ab8e79dda0ff82d26448cb0804576b3887b2b72515557d0fefc integrators/HANDOFF.md
  1a456142a322f9b7494b3aa6615085002fe621d39a1af3de931c3caa948467cf integrators/LOG.md
  031019e7eb57bed564b9aac71f8aac33fafe1753c51d98c92cf92de2bbc994ed integrators/README.md
  59854984853104df5c353e2f681a15fc7924742f9a2e468c29af248dce45ce03 integrators/VERSION
  e8d7e0179deb26bb30cc496ae24ead97f3eecef1596d8097d114379cd94570ad integrators/__init__.py
  81f54a6364e2cc4a8051fb6991f3200ad5ffbf6efd1af4a541603ad8da310d9a integrators/baseline/__init__.py
  22e61db25ba10a7d73443470096cece889995b4e1db0a2fdc68eec4ceb107ece integrators/baseline/enright2.py
  b42ed893396191ab26745b79ec542f411e45f451dfbc3883f158c07bebbca758 integrators/baseline/rk3.py
  e5abbdb3a8143b4785214abc1025a32d1a2c66179b8a36a63a16786d4ede8ce5 integrators/baseline/sbdf2.py
  63b694908018f2952c355369ea45507a1512596bacc860fed2d7f90ca48c7450 integrators/baseline/strang.py
  39e1abccd7956409f9bd75818e8accd2079ac0bf17f6daf5dd26c8c82694ad08 integrators/rhs/__init__.py
  a30176d1ed70f71b4fdacd76987e94968ffdddfd64142a7c9d1f7119efa70a1f integrators/rhs/jaxfluids_heat.py
  dc151af9e356a0d27ea833a2a245201cacc7d2933b088e30413b98c09b27e4d9 integrators/rhs/jaxfluids_split.py
  08192c96869661c0389307b3006d38ac899dc1cb4870393db334cfa886b317be integrators/scheme/SCHEME.md
  76a60369d29485e9fe0f790a032800dbfa78ee4f9db99d4593e05d119bc49281 integrators/scheme/__init__.py
  843c5656bd35e15f4eaa3ba583fe7441c33d7acdf10c6c7fde0b94a16f3a3cd8 integrators/scheme/addons/__init__.py
  345b6f66db4337b7187a4b7a6a8983cffb0a3bf8ae04c87a2000c8f6f1de8644 integrators/scheme/march.py
  fea291b2259f7890d142370e5b30e771a23398e4533e95aea9fa463679342bf2 integrators/scheme/rhem2.py
  e24ecbfe889873908ff624f7c5750c3f5faec775c6ceb2bd0fc635ad5286963f integrators/spec/integrators_spec.md
  8a3c7edb0deeae0d4386d2c762871449e9ff9debb3966352dfedca1bb61899e5 integrators/tests/_refs.py
  589ca9874a75587fac8a729a88ecd4a8739674041a330930c5a629700c849009 integrators/tests/gpu/identity_3d.py
  302170ea30494310828e8f17c6da1f1050a34ad3c98f771fdd0b9f37b747d5c2 integrators/tests/gpu/identity_3d.slurm
  e83b8a0327890faf25580ca5b8fb114c42fe94c4bc070e88ac1ad9f45e635f4a integrators/tests/test_addons.py
  158bf8acedd8a2ef4df12ab7535542da7939425fb261c0555a493a4fe597bc99 integrators/tests/test_baseline_1d.py
  dd3b25aff78cbebe68e272117fdb51656e6d64536759a1aee34418c0325b91b7 integrators/tests/test_new_run.py
  0f41eee0279f93469fc1979b60ab5999b63187ed516751a2cc0f97a9ab77726b integrators/tests/test_rhs_verbatim.py
  0d47af52d0fd0ddad0669c08493286047045be79dfd1ceef906cf4f62dd4daa8 integrators/tests/test_scheme_identity_1d.py
  c1ddd650ed4542d17ba4f6aaa925631a838930f19b3d6019695c971935735985 integrators/tools/new_run.py
  851d13f1f598aa5976dd4993e775bcfa7fcea7f836debf6dff6567c51d8c8371 integrators/tools/promote_addon.md
  d4f08a00d220597b2e70cc7e412c6d54cb058c9f05e4d3e09bd8cd76ea31079f integrators/weights/SHA256.txt
  f3c31e54f63b352a27fa8d50b9fe627ab57b03908748064314aeac619c916345 integrators/weights/gatecfg_config.json
  79139cbf3d17aca4ea921e8a357cde9a0d40eeadff5529dcf01e35d900f75d44 integrators/weights/pe_pfloor.json
  f4a60f0b504bb128e9e54fa30b9e7322530b5f539b453ad45deab2a457106f9b integrators/weights/rhem2_E3.json

## Sonnet: GPU identity check cancelled by Sanaa (2026-10-18)
Per supervisor order on Sanaa's instruction: the GPU identity check (identity_3d.slurm) is cancelled and has NOT run as a verified check. Job 26289354 had been submitted; scancel was issued, but sacct already showed it as FAILED (it had left the queue before the cancel; cause not investigated, logs not fetched, per the order to stop). No results exist; no identity verdict from the GPU. Polling stopped. Commit c4d9c36e and the code deploy stand.
