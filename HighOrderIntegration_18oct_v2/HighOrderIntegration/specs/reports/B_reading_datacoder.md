# Reading report — datacoder, 2026-10-18

Laptop only (Windows 11, Python 3.12.10, numpy 2.5.1, scipy 1.18.0). cwd for every command = `<root>\HighOrderIntegration`
(the folder holding `HighOrderIntegration/`, `tests/`, `scripts/`). Outputs isolated in
`<scratch>\hoi_datacoder` (`<scratch>` = `C:\Users\mouza\AppData\Local\Temp\claude\C--Users-mouza-Downloads-qg-closure-HighOrderIntegration-18oct-v2\ef504f8c-40f7-472b-93eb-f90be56f28a3\scratchpad`).
Helper scripts (mine, not in the repo): `<scratch>\dc_tools\{hoi.py, b3_counts.py, overlaps.py, size_model.py, lu_time.py, rec_check.py}`.

**Invocation note (Windows only).** With `HOI_ROOT=<scratch>\hoi_datacoder` the first B.2 run failed with
`FileNotFoundError` at `io/records.py:25`. Cause: row path > 260 chars and `LongPathsEnabled=0`. Fix: `hoi.py` sets
`HOI_ROOT=\\?\<scratch>\hoi_datacoder` and calls `runpy` on the module. Usage: `python <scratch>\dc_tools\hoi.py <module> <args>`.
ORCD (Linux) is not affected: the longest label is ~110 chars.

```
tests: 37 passed in 1199.87s (0:19:59)            [python tests/run_tests.py; pytest path; log <scratch>\hoi_datacoder\tests.log]
B.2 one-run lines:
 {"label": "F5_lowmach_S5_tau0.05_w0.4_g1.4_kappa0.05T0.7_upw5_diff2_arith_Lexact__N64_Nt16_t0.5", "err": 1.008061504766515e-06, "cost": 1237.7466666666667, "nsteps": 13, "stable": true}   [SANAA5-ML-clean]
 {"label": "F5_lowmach_S5_tau0.05_w0.4_g1.4_kappa0.05T0.7_upw5_diff2_arith_Lexact__N64_Nt16_t0.5", "err": 2.8102058341283623e-05, "cost": 460.0, "nsteps": 15, "stable": true}               [ARK3]
   cmd: python <scratch>\dc_tools\hoi.py HighOrderIntegration.benchmark.run one B "F5:M=64,S=5" <scheme> 16
B.3 per-step counts of SANAA5-ML on F1 M=128 Nt=64 (steady = (total - start)/61 steps after the ramp start):
   nf 2.344, nJ 2.131, nL 6.656, nS 3.443, nMAC 24614 (= 192.3 /pt), corrections 1.098; solves/step = 3.443
   = 1.098 x 3 + 3/32 (est_check) + 3/61 (first-step estimate) -> matches 3.44 (REVIEW_18OCT.md §6; ML_RESULTS.md:269 row 2.3/2.1/6.7/3.44/192/1.10).
   incl. start (total/64): nf 2.698, nJ 2.453, nL 9.344, nS 4.406. err 2.441e-08, cost 2820.7.
   cmd: PYTHONPATH=. python <scratch>\dc_tools\b3_counts.py SANAA5-ML 64
   data scheme rHEM3, same run: nf 3.336, nJ 3.033, nL 19.033, nS 12.049, corrections 2.000 (= ML_RESULTS.md:270 "SANAA-5 exact" row).
B.3 stability scan (b) x=-1.0: max|z| = 1.00737, x=-2.0: max|z| = 1.00000     [python theory/stability_scan_hem3.py, 4 min]
   (also (a) x=-0.1: 0.9921, x=-1.0: 0.6250; (b) x=-0.05: 1.05709, x=-1.8: 1.00001; (d) x=0, s=i: 1.00186)
B.4 Theorem D‴ domain: order-4 two-step member with the cubic E = E_{-1/32}; every COMPLEX z_L with Re z_L <= 0 (whole
   closed half-plane) and every z_N with Re(z_L + z_N) <= 0: both roots |ζ| <= 1, equality only at z_L + z_N = 0
   (theory/SUM_STABILITY_PROOF.md:135). Order-5 member: no theorem, because it is not sum-stable on that domain.
   Scan (b) has an unstable pocket when Re z_N > 0 is admitted, up to x ≈ -1.8 (max|z| 1.057). (a) has a pocket at |x| < 0.1.
   (d) gives |z| = 1.0019 at x = 0, s = i. Only numerical statements hold: (a) Re s <= 0, x <= -0.1; (c) x <= -2
   (stability_scan_hem3.py:1-6).
B.5 leak audit line: leak audit: train / val / test are disjoint (train:2890, val:24, T0:9, T1:26, T2:6, T3:6, T4:5, T5:36, T6:6, T7:3)
   train settings/runs: 2890 / 14450 (`datasets count train`); val 24 / 240.
   cmds: python <scratch>\dc_tools\hoi.py HighOrderIntegration.ml.validation.leak_audit   (exit 0)
         python <scratch>\dc_tools\hoi.py HighOrderIntegration.ml.training.datasets count train|val|T1|T2|T3|T5|legacy_*
```
Counts, cmd `datasets count <split>`: T1 26/260, T2 6/60, T3 6/72, T5 36/360, legacy_train_small 24/120, legacy_train_small2 54/270,
legacy_burgers_small 10/50, legacy_val_clean 6/60, legacy_burgers_val 3/30.

## B.2 — the equations (what is in L, admissibility, diffusivity)
| family | L (stiff, exact variant) | remainder N = f − L u | admissible | diffusivity(u) |
|---|---|---|---|---|
| F1 heater | Jacobian of (κ(u)u_x)_x incl. dκ/du (conduction.py:29-31) | source S g (1−e^{−t/τ}) + conduction nonlinearity | finite and u > 0 (conduction.py:26) | κ0 uⁿ (conduction.py:24) |
| F2 hot spot | same | conduction nonlinearity only (S = 0) | same | same |
| F3 Burgers–cond. | diffusion Jacobian | −(u²/2)_x (upw5/cen4) + nonlinearity | same | same |
| F4 bistable | diffusion Jacobian | −(u²/2)_x + r(u−1)(u−a)(2−u): growth is in N, not L | same | same |
| F5 low-Mach | T-block only: Jacobian w.r.t. T of T/(p0 c_p)(κT_x)_x; p0 row and column zero (lowmach.py:49-60) | Q terms, dp0/dt, −(uT)_x + T div, p0 equation | T > 0 and p0 > 0 (lowmach.py:27) | T κ(T)/(p0 c_p), p0 slot 1e-12 (lowmach.py:31) |
| F6 advection | diffusion Jacobian | −(a θ)_x, a = A sin x e^{−νt} | u > 0 | κ0 θⁿ |

`diffusivity` is used only for the ML features and the `kappa` record field (base.py `_diffusivity`). The scheme never counts it.
Admissibility is used by the predictor guard (rhem3.py:121) and by step rejection (rhem2.py:269).

## Discrepancies / questions (file:line)
1. **Record of a rejected step is kept.** `rhem3.py:227-231` appends the record inside `_step_core`. `step()` only checks
   admissibility and the norm guard afterwards (`rhem2.py:269-270`); then it redoes the step by substeps. So an
   inadmissible `u1` stays in the record list. Spec C.1 says "one record per accepted step", which is not guaranteed.
   `datasets.clean()` (datasets.py:64-71) does not test u > 0. The case is flagged by `counters.ninadm > 0` in meta.
2. **`ncorr` is always 0** (`rhem3.py:231`, hard-coded). Spec C.1 lists it as a record field. This is a placeholder
   under an authoritative key (lesson L010). Verified: `np.unique(ncorr) = [0]` in the pilot records.
3. **No `fail` message in meta.json.** `datasets.py:28` builds `err` and then drops it; the meta written at
   datasets.py:31-32 has no `fail` key. Spec C.4 asks for "the `fail` message from `meta.json`".
4. **Data scheme θ ≠ production θ.** `rHEM3` (`registry.py:28`) uses the default `E1` = 0.1 (`rhem3.py:52`).
   `SANAA5-ML` uses 0.2 (`registry.py:31`). The two schemes run 2.00 vs 1.10 corrections/step (counts above), so the
   records' `u1` and `e_sharp` are converged more tightly than production. This may be intended, but it is not stated in
   the spec or in DECISIONS.
5. **Record count.** Spec C.2 (AGENT_SPEC.md:158) gives ≈ 650k records. `splits.py` with records = Nt − 3 per run
   (observed in the pilot: Nt=4 → 1 record, Nt=96 → 93 records) gives **390,030** train records (`size_model.py`
   prints 404,480 for Nt − 2; subtract 14,450). That is 0.6× the spec figure. Compressed size: 8.1 kB/record at M=128
   (rec_check.py: 4,547,660 B for 560 records). Train ≈ 13.6 GB raw, ≈ 10 GB compressed, against the spec's 12–20 GB.
   CPU time from the spec's per-step times ≈ 19 CPU-h (16.7 of them at M=1024); the spec says ≈ 25 (18).
6. **`audit_on_disk`** (leak_audit.py:21-37):
   (a) It has no exemption for legacy copies. legacy_train_* share **450** run labels with train and legacy_*_val share
   **30** with val (`overlaps.py`). Demonstrated: generating val[1] and legacy_val_clean[0] gave 10 `LEAK on disk`
   lines and exit 1, with **byte-identical** records (`rec_check.py`). Log: `<scratch>\hoi_datacoder\audit_disk.log`.
   (b) It has no T↔T exemption, unlike `audit()` at line 15. This is harmless today: there are 0 run-label overlaps
   among T0–T6.
   (c) It returns `[]` and prints nothing when DATA does not exist (line 26), so a wrong HOI_ROOT passes the gate
   (lesson L026).
   (d) Line 31 calls `listdir` on every entry, so a stray file in `data/<split>/` crashes it.
   `--on-disk` exists (line 42); it did not need to be written.
7. **`datasets count` loads the whole split** (`datasets.py:101` → `len(load(split))`). On train after generation that
   is ≈ 13.6 GB of arrays plus dict overhead, which will run out of memory in a 4 GB task or on the login node. Use
   `qc` instead: it reads meta only.
8. **`evaluate.py` groups by (family, Nt)** (lines 214, 227), not by (family, M, Nt) as D.6 requires. `M` is not in
   `record_fields` (datasets.py:32); it is recoverable from the label or from the array size.
9. **`orcd_generate.sbatch`:**
   - `--mem=4G` is applied to every task. The comment on line 5 and AGENT_SPEC.md:165 say 8G at M=1024, but the measured
     need is < 1 GB. The comment is wrong in the conservative direction (lesson L014).
   - Lines 10-13 do not activate a venv (ruling 3: reuse the ORCD JAX venv).
   - The script must be submitted from the repo root: the package is not installed and there is no pyproject.
   - `logs/` must exist before `sbatch`; the `mkdir` inside the script runs after Slurm has opened `--output`.
   - If `$SCRATCH` is unset, `HOI_ROOT` becomes `/HighOrderIntegration`.
   - meta.json carries no code sha (lesson L017).
10. **`orcd_benchmark.sbatch:12-22`** embeds its Python as a heredoc payload (lesson L017). **`orcd_train.sbatch:12`** runs
    `leak_audit` without `--on-disk` and has no D.5 gate (ruling 4 pending). `train_*_jax.py` does not exist yet.
11. **Redundant refresh.** `rhem3.py:148-151`: with `L_at='iterate'`, the slow-correction "refresh" rebuilds L at the
    same `u` that line 175 (or 181) already used. It produces the same operator plus one extra counted `G` evaluation.
    It did not fire in the F1 run above (steady `nLrefresh` = 0). Low priority; for the verifier.
12. **Wording only.** "comb period must divide M — why M is a power of two" (spec B.2) does not match the code.
    `operators.py:87` takes the smallest divisor ≥ 2bw+1 (p = 4 for diff2) and falls back to p = n, so any M works,
    just with more tangents.
13. **Predictor target scale (question for trainer).** `features.py:89` says s_Q = O(h⁴) and calls it "the natural scale
    of the quintic's O(h⁶) error up to h²". So on resolved steps the target (u₁−u_Q)/s_Q is O(h²), not O(1).
    pred_channels2 (rHEM2, line 51) is the one documented as "O(1) uniformly in h".

## Role notes (datacoder, stage C)

**Test-group records job (ruling 2: T1, T2, T3, T5; inexact L excluded).**
- Inexact L lives only in T6 (every other group has `Lvar` = exact). So: do not submit `SPLIT=T6`. T7 produces no
  records (`generate_setting` returns `[]` for `'tol'` ladders), and T0/T4 are not in the ruling.
- Submit the same script with `SPLIT=T1 --array=0-25`, `T2 0-5`, `T5 0-35`. T3 needs its own resources (below).
  `T3` index order: 0, 2, 4 = M 2048 (F1, F2, F3); 1, 3, 5 = M 4096.
- Folders go to `data/T1|T2|T3|T5/...`. They share **no** run label with train, val or each other (`overlaps.py`), so
  the on-disk audit stays green for them.
- The on-disk audit fails on the **legacy** splits (discrepancy 6a). Generate the legacy splits under a separate
  `HOI_DATA` (e.g. `$SCRATCH/HighOrderIntegration/data_legacy`) and point the D.5 acceptance run at it. Otherwise the
  `--on-disk` gate of the fixed `orcd_train.sbatch` blocks training on 480 false leaks. Changing the audit instead
  needs a DECISIONS entry.
- The gate must also fail on an empty or missing DATA (discrepancy 6c).
- T5 (F5) records have n = M+1: p0 is appended, its kappa slot is 1e-12, and `est_features`/`pred_channels3` treat
  that slot as a periodic cell. This is for the benchmarker to handle; the records themselves are fine.

**Memory and wall time per setting.**
- Measured LU cost, single thread (`lu_time.py`). One setup = 1 real + 1 complex LU:

  | n | one setup | LU storage |
  |---|---|---|
  | 1024 | 0.18 s | 25 MB |
  | 2048 | 1.32 s | 101 MB |
  | 4096 | 218 s on the loaded laptop (memory cliff; not trusted) | 403 MB |

- rHEM3 needs 3 setups/step (12.05 solves = 4 actions). So M=1024 ≈ 0.55 s/step, which matches the spec's 650 ms.
- **M=1024 train:**
  - Worst setting (F1 ladder B, ≈ 200 steps incl. ramp) ≈ 2.1 min, so the 2 h limit is ample.
  - Peak memory < 1 GB: dense L 8 MB, a few live setups, `gc.collect()` per step at n ≥ 1024 (rhem2.py:265),
    records ≤ 8.4 MB per run. 4G is enough.
  - The real cost is throughput: 578 settings ≈ 16.7 CPU-h.
- **T3 is the risk.** Each setting is 694 macro steps (LADDER_ALL + 128 + 256).
  - M=2048: ≈ 4 s/step, ≈ 47 min per setting. Fits in 2 h.
  - M=4096 (n³ extrapolation): ≈ 32 s/step, ≈ 6 h per setting. The Nt=256 run alone takes ≈ 2.3 h, which is longer than
    the 2 h limit, so it can never finish. The per-Nt `meta.json` resume does not help.
  - M=4096 memory: ≈ 2–3 GB peak. Ask 16G.
  - Plan: pilot one M=4096 setting on ORCD first. Then run T3 indices 1, 3, 5 with `--mem=16G --time=<partition max>`
    and possibly `--cpus-per-task=8` with OMP threads 8 (the script forces 1). T3 alone (~28 CPU-h estimated) costs more
    than the whole train split.
- The pilot from spec C.2 is still to be run on ORCD; my laptop wall times are contended and not authoritative.

**Fill from `sinfo` / Slurm config before the first job.**
- `<CPU_PARTITION>` in `orcd_generate.sbatch:3` and `orcd_benchmark.sbatch:3`; `<GPU_PARTITION>` in `orcd_train.sbatch:3`.
  Memory notes say `mit_normal` / `mit_normal_gpu`, and the GPU partition caps at 6:00:00 (train asks exactly 06:00:00).
  Confirm with `sinfo -o "%P %a %l %D %c %m %G"`.
- CPU partition max walltime (decides T3 M=4096), and node cores/memory (16G feasible?).
- `MaxArraySize` ≥ 2890 and the per-user MaxSubmit/MaxJobs (`scontrol show config | grep -iE "MaxArraySize|MaxJobCount"`,
  `sacctmgr show assoc user=$USER`, `sacctmgr show qos`). These decide whether `0-2889%200` is accepted.
- Whether `$SCRATCH` is set (else `HOI_ROOT` = `/HighOrderIntegration`).
- The venv path to `source` (the existing JAX venv `~/Stable_implicit_ML_augmented_time_integration_scheme/env`):
  check numpy ≥ 1.24 and scipy ≥ 1.10 inside it (`requirements.txt`). Data generation never imports JAX.
- Run every `find`/count on a compute node, never the login node (lesson L023).

**Lessons that bear (lessons.yaml):** L010 (`ncorr` placeholder, fail message dropped), L014 (sbatch mem comment),
L017 (heredoc payload in `orcd_benchmark`, no code stamp in meta), L025 (resume keyed on `meta.json` existence: a
failed run is never retried, which is acceptable only because `finished=false` is recorded), L026 (on-disk audit passes
on a missing dir).
