# HANDOFF — Opus (code) → Sonnet (commit / deploy / submit), 2026-10-18

## 1. Ready to commit: package v1.0.0

Commit **only these paths**. Do not stage any other modified file in the tree, and do not stage `__pycache__/` (it is git-ignored).

```
integrators/__init__.py  integrators/VERSION  integrators/README.md  integrators/CHANGELOG.md
integrators/LOG.md  integrators/HANDOFF.md
integrators/scheme/__init__.py  integrators/scheme/rhem2.py  integrators/scheme/march.py  integrators/scheme/SCHEME.md
integrators/scheme/addons/__init__.py
integrators/baseline/__init__.py  integrators/baseline/rk3.py  integrators/baseline/strang.py
integrators/baseline/sbdf2.py  integrators/baseline/enright2.py
integrators/rhs/__init__.py  integrators/rhs/jaxfluids_heat.py  integrators/rhs/jaxfluids_split.py
integrators/weights/rhem2_E3.json  integrators/weights/pe_pfloor.json  integrators/weights/gatecfg_config.json
integrators/weights/SHA256.txt
integrators/tools/new_run.py  integrators/tools/promote_addon.md
integrators/tests/_refs.py  integrators/tests/test_scheme_identity_1d.py  integrators/tests/test_addons.py
integrators/tests/test_baseline_1d.py  integrators/tests/test_rhs_verbatim.py  integrators/tests/test_new_run.py
integrators/tests/gpu/identity_3d.py  integrators/tests/gpu/identity_3d.slurm
```

`integrators/spec/integrators_spec.md` is the supervisor's file. Commit it only if the supervisor has not already done so; never edit it.

Commit message suggestion: `integrators v1.0.0: baseline integrators, rHEM2(E3) W-form production scheme, RHS adapters, add-on registry, new_run tool; laptop identity tests`. No Claude co-author trailer.

Checks that passed on the laptop (details and commands in `LOG.md`, "Opus (code)"):
- step identity vs x4_rhem2_v2 and v3: 20 cases;
- driver identity vs x4_re31_v2.run and v3.run: 8 cells;
- the mutation check;
- the byte-identical body check;
- the add-on registry: off = reference, the 7 switches, run add-ons;
- baselines: RK3 vs E27 rk3_lin, Enright2 vs X4, the split loop vs E26;
- adapter source text vs x4_re31_v3, e19 and e8;
- the new_run snapshot, boot and tamper detection;
- the GPU harness's jax-free preflight.

Results: 18/18 PASS as scripts, and 18 passed under pytest.

## 2. Deploy to ORCD

- Copy the committed `integrators/` bytes to `~/Stable_implicit_ML_augmented_time_integration_scheme/integrators/` (LF bytes), and write the usual sha stamp.
- Then create the log folder: `mkdir -p ~/Stable_implicit_ML_augmented_time_integration_scheme/integrators/tests/gpu/logs`. The job's `-o` path needs it.
- The job reads these experiment files, which ORCD must hold with the sha256 shown. The job checks them and stops on a mismatch:

| file | sha256 | on ORCD? |
|---|---|---|
| `experiments/E31_lock_scheme/code/e31_run_x4r2.py` | 4387a0d5… | deployed (round 1) |
| `experiments/E31_lock_scheme/code/e31_run_x4r2_v3.py` | 4c8f919d… | **laptop only: deploy it** (bytes from commit 7de69d5e) |
| `experiments/X4_hem_novelty/scheme/code/x4_re31_v2.py`, `x4_rhem2_v2.py` | 668a5960…, 11526ba5… | deployed |
| `experiments/X4_hem_novelty/scheme/code/x4_re31_v3.py`, `x4_rhem2_v3.py` | ecd0eb36…, f206955a… | **laptop only: deploy them** (commit 7de69d5e) |
| `experiments/X3_numerics_lane/code/item1_heatpc/x3_heatpc.py` | 3151edd6… | deployed |

Deploying the three v3 files adds files; it changes no existing ORCD file. Nothing else under `experiments/` is needed beyond what round 1 already used: the E31 / E26 / E27 / E19 / E15 / E12 / E8 / E6 code and the E31 pool states.

## 3. Submit: GPU bit-identity job (one L40S, one job, cap 3 h)

```
cd ~/Stable_implicit_ML_augmented_time_integration_scheme/integrators/tests/gpu
sbatch identity_3d.slurm
```

- Settings: partition mit_normal_gpu, `--gres=gpu:l40s:1`, `-t 03:00:00`; estimate 1.5–2.5 GPU-h.
- The job logs provenance: the sha256 of every package file and of every reference file.
- It refuses to start (STOP) if any of these fail:
  - the sha of `identity_3d.py` (pinned in the script, 589ca987…) or of any reference file;
  - the jax-free preflight;
  - no GPU visible.

What it runs: one python process per run, so the reference and the package never share a process.
- **Scheme**, for each cell `HOT_64 x200 n3` (hot bump, ramp4), `TGVm_64 x1 n3` (Taylor–Green, half2), `B2_64 x1 n3` (blast, half2) and `H1_128 x1500 n2` (strong heater, half2), three runs:
  - `ref_v2` = e31_run_x4r2 + x4_re31_v2.run, the production code;
  - `ref_v3` = e31_run_x4r2_v3 + x4_re31_v3.run;
  - `pkg` = the same case context + integrators.
  - Then two compares per cell: pkg vs ref_v2 and pkg vs ref_v3.
  - Compared: every state after every two-step step, byte for byte. Per step: n_f, n_J, n_H, n_L, n_S, n_actions, n_krylov, corrections (functional and Newton), n_switch, n_rho, Krylov per correction, V-cycles per solve, e_est, rho, modes, stop, guard and crates. Also the halvings, the status, and the failed attempts (v3 vs pkg).
- **Baselines:**
  - rk3: E12 build_rk3 vs baseline.rk3, 4 steps at h, on HOT_64, TGVm_64 and B2_64;
  - sbdf2: E8 pred_sbdf2_exact vs baseline.sbdf2 + the adapter, on the same three cases;
  - split: E15 split_substep + E19 cond vs baseline.strang + the adapter, 3 sub-steps, on HOT_64 and TGVm_64.
- Family coverage: H, S and K, as the spec asks. K (blast) is outside the envelope by ruling 34. Here it is only the code-path identity, and no physics is read from it.

Outputs:
- states: `/orcd/pool/005/sanaamz/integrators_identity/<jobid>/`, about 0.6 GB, which stays on the pool; do not fetch it;
- verdict files: `integrators/tests/gpu/results/<jobid>/*.json` and `SUMMARY.txt`, small; fetch these;
- the log: `integrators/tests/gpu/logs/integrators_id3d.<jobid>.log`.

**The check to report** (copy into LOG.md):
- Every line of `SUMMARY.txt` must read `IDENTICAL`. That is 16 lines: 8 scheme, 3 rk3, 3 sbdf2, 2 split.
- The last log line says `compare lines not IDENTICAL: 0`.
- Any `DIFFERENT` or `NOT_EXERCISED` line is a STOP. Report the line and its JSON (`differences` list). Do not re-submit and do not merge; Opus investigates.
- A run line with `exit 3` (error inside a run) shows up as NOT_EXERCISED or DIFFERENT and is a STOP as well.

## 4. Not for Sonnet

- Nothing to merge: no add-on is merged in v1.0.0.
- The OPEN items in `scheme/SCHEME.md` (OPEN-0 … OPEN-6) are questions for Sanaa. They go to the supervisor, not to any agent.
