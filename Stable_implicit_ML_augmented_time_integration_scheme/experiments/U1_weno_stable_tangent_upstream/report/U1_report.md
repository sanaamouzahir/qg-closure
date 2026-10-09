# U1 report: WENO5-Z stable tangent, upstream checks and issue draft

Date: 2026-10-02 (measurements), finalized 2026-10-04. Nothing was posted (K1). Nothing was committed.
Results: `results/`. Code: `code/`. Issue draft: `report/U1_issue_draft.md`.

## 1. Upstream status (section 1) and the 1.5 decision

| item | value |
|---|---|
| latest release | JAX-Fluids-v0.2.1 (2025-03-21, tag commit 0c75fdc) |
| default branch | main, HEAD 819edcd2f496e1719d1f7db751d06b9fd9a1f3cc (2026-08-28, "some clean up in notation") |
| our pinned commit | 819edcd, the same commit |
| WENO5Z class diff, pinned → current | empty (same commit). The file's history ends at 0c75fdc |
| other branches | none (only main) |
| pull requests | #25 (open): ml_setup argument; touches `initialization/material_fields_initializer.py` only. #1 (closed): notebook path. Neither touches reconstruction |
| custom_jvp / custom_vjp in src | only `diffuse_interface/diffuse_interface_thinc.py` and `diffuse_interface/helper_functions.py`; none in reconstruction |
| reformulated weighted sum or ε change | none. ε = 1e-30 in both precisions (`config/precision.py`) |
| discussions | disabled |

Issues and PRs: 31 items in total (`results/upstream_issues_all.tsv`). Bodies and comments were searched for the spec terms (`results/upstream_issues_raw.json`, `upstream_issue_comments_raw.json`). Related items:

| # | state | title | one line |
|---|---|---|---|
| 10 | closed | Differentiability in Two-Phase Flow Solver | maintainers: no manual gradient replacement in JAX-Fluids; AD of the discrete scheme |
| 15 | closed | Getting started with level set methods | WENO-HJ and AD gradients for shape optimization; no derivative defect |
| 20 | closed | Dynamic Viscosity Implement Model | NaN at step 1 from high-order diffusive reconstruction (primal, not a gradient issue); fixed upstream |
| 23 | closed | Using a neural network as forcing function | training through the solver with value_and_grad; maintainers added a notebook |
| 21, 24 | closed | interface fluxes; circular import | "gradient" here means spatial gradients only |

No item reports a JVP linearity problem, a WENO derivative problem or Newton/implicit use.

Contribution rules (1.4):
- There is no CONTRIBUTING file and no `.github/` folder, so no issue template and no PR template.
- License: GPL-3.0-only.
- There is no test suite: pytest collects 0 tests. The Makefile `test` and `lint` targets point to `qlbm tests` paths that do not exist.
- Code style: sphinx-style docstrings, `Array = jax.Array`, upper-case block comments.
- What an issue or PR must contain: unspecified. The draft follows the spec's structure.

**Decision 1.5:** no fix exists upstream. I continued on the current default branch, which is our pinned commit 819edcd. There was no stop and no report to main.

## 2. Reproduction (section 2)

**2.1 Standalone face.** Pure JAX + mpmath (`code/u1_repro_standalone.py`). Cells u = 0.4 + (2.0, −2.6, 0.4, −0.6, −0.5)e-14. β = (1.09e-26, 1.83e-27, 3.71e-28); max|dω| (exact) = 6.2e12.

| seed 0 | Jv | additivity | homogeneity (3v) | error vs 60 digits |
|---|---|---|---|---|
| stock | 0.498046875 | 5.1e-3 | 6.5e-4 | 8.4e-4 |
| stable | 0.49784112425497573 | 1.5e-16 | 1.5e-16 | 4.3e-4 |
| 60-digit reference | 0.4976282586028054633 | 5.7e-17 | – | – |

Over 10 seeds:
- stock: additivity 2.1e-3 to 2.6e-1, homogeneity 0 to 3.9e-2, error vs reference 3.5e-4 to 6.3e-2;
- stable: additivity ≤ 1.0e-14, homogeneity ≤ 1.0e-15, error vs reference 2.2e-5 to 2.2e-3.

The spec expected stock values of about 4e-4 and 6e-3. The measured order of magnitude matches, but which metric is larger depends on the seed.

**2.2 Through their WENO5Z class, unpatched.** Additivity is relative to ‖Jv+Jw‖. A face counts as affected when its defect is > 1e-6 × max|Jv+Jw|.

| case | population | stock additivity | stock homogeneity | faces affected | stable additivity |
|---|---|---|---|---|---|
| 1D line: flat region (1e-14 noise) next to a Gaussian bump, 256 cells, 10 seeds | 514 faces (j=0,1) | 2.7e-2 to 7.6e-2 | ≤ 8.5e-2 | 41-43 % | ≤ 2.0e-16 (0 %) |
| 3D heater H1_64 (sha 4af6f5c8…), primitives, 3 axes × j=0,1, 10 seeds | 7,987,200 faces | 1.38e-2 to 1.43e-2 | ≤ 1.43e-2 | 2.09-2.13 % | ≤ 3.0e-14 (0 %) |
| full RHS f (set C + heater, lane limiters), 3 seeds | 1,310,720 entries | 9.7e-3 to 9.9e-3 | ≤ 9.9e-3 | ≤ 10.3 % | 2.4e-14 to 2.8e-14 (0 %) |

The "affected" percentages use different populations from E2's figure of 20-23 % of cells (L001); they are not contradictory. The magnitudes agree with E2's FINDING (set C 6.2e-3, A 1.4e-2; E2 normalized by ‖Jv‖+‖Jw‖).

**2.3 Solver level.** One GMRES solve on the 64³ heater with A = I − (3/8) h J, full f′ and a random unit RHS (seed 9001). GMRES is E2's GMRES(30) (MGS + Givens), tol 1e-12, maxiter 300. L40S, job 24698726.

| h / h_RK3 | rule | Givens estimate, first stop | true residual there | status | jax.scipy gmres true residual |
|---|---|---|---|---|---|
| 1 | stock | 1.13e-13 (it 11) | 8.83e-5 | not converged, 300 its, final 8.6e-5 | 8.79e-5 |
| 1 | stable | 1.13e-13 (it 11) | 1.13e-13 | ok, 11 its | 2.95e-14 |
| 20 | stock | 7.67e-11 (it 30) | 1.76e-3 | not converged, 300 its, final 1.8e-3 | 1.77e-3 |
| 20 | stable | 7.67e-11 (it 30) | 7.67e-11 | ok, 37 its, final 6.9e-13 | 9.19e-13 |

This matches E2's original symptom (estimate 1e-13 against true 8.7e-5 to 1.8e-3); L003 consistency holds.

## 3. Checks C1-C11 (section 4)

| # | check | result | pass |
|---|---|---|---|
| C1 | primal bitwise vs stock | identical in all cases: 1D bump and smooth lines, eager and jit; 3D class, eager and jit; full f set C (jit); f equals E2's saved f_C_lane (rel 0.0); 4 reconstruction-variable settings; C11 examples. Jit and eager differ from each other equally for both codes (XLA); this is not a patch effect | PASS |
| C2 | linearity, 10 seeds, a ∈ {3, 1e-6, 1e-3, 1e2} | 1D max 2.2e-16; 3D max 3.1e-14; full f (3 seeds) ≤ 3.4e-14 | PASS |
| C3 | stable vs stock, smooth line | 2.5e-13 to 5.3e-13. Against 60 digits: stable 1.7e-15 / 3.5e-15, stock 3.3e-13 / 4.6e-13. The gap is the stock rule's rounding | FAIL at 1e-13 (cause: stock) |
| C4 | vs 60-digit arithmetic | reproducer face via the classes, 10 seeds: stock 3.5e-4 to 6.3e-2, stable 2.2e-5 to 2.2e-3. 3D, 50 worst faces by |stable − stock|: relative stock 0.25 to 12.6, stable 1.4e-5 to 0.22; abs error / max|Jv| stock 0.127, stable 1.2e-2 | report |
| C5 | central FD, smooth line | smooth unit direction, ε factor 1e-3 / 1e-4 / 1e-5 / 1e-6: 1.2e-9 / 1.18e-11 / 9.3e-12 / 9.8e-11 (ratio 101 per decade, then a round-off floor ∝ 1/ε). Random unit direction: 7.7e-4 / 7.3e-5 / 1.7e-5 at 1e-4..1e-6, dominated by faces where sign(β₀ − β₂) flips within ±εv (502 / 435 / 166 faces). Excluding those faces: 9.9e-7 at 1e-6 → 9.2e-9 at 1e-7 (ratio 108). The stock FD error is the same to 1e-10 (a primal property) | PASS (O(ε²)) |
| C6 | vjp and grad run; dot test, 10 seeds | runs; grad finite. Stable, relative to ‖w‖‖Jv‖: 1D 5.6e-17, 3D 2.2e-17. Relative to ⟨w,Jv⟩: 1D bump 2.8e-15, 1D smooth 1.007e-13, 3D 1.23e-13. Stock, relative to the dot: 0.26 (1D), 0.18 (3D) | PASS (norm-relative); dot-relative at the limit, 2 of 3 cases just above |
| C7 | jit, vmap, jvp∘jvp, hessian | stable: all run and are finite. vmap vs loop JVP 0.0; vmap primal bitwise; hessian symmetry 3.3e-15. Stock: vmap vs loop JVP 1.6e-2, hessian symmetry 0.30. Smooth-line hessian, stable vs stock: 5.6e-10 | runs; finite |
| C8 | float32 | C1: identical (1D, 3D, eager and jit). C2: stock NaN; stable 1D 8.1e-8 to 1.2e-7, stable 3D 4.0e-3 to 4.7e-3 (homogeneity up to 4.8e-2 at a = 1e-6). C6: stock grad NaN on the flat line; stable relative to norms 1D 2.3e-8, 3D 3.2e-6 (to the dot 0.127). C7: jvp∘jvp and hessian NaN on the flat line for both rules | report |
| C9 | cost, L40S node4104, job 24698727, 10 repeats, warm-up excluded | H1_64: JVP stock 14.60 / stable 12.22 ms (0.84); VJP 21.18 / 20.43 ms (0.96); f 6.22 / 6.26 ms (1.01). H1_128: JVP 125.4 / 108.6 ms (0.87); VJP 167.0 / 163.5 ms (0.98); f 43.30 / 43.19 ms (1.00) | report |
| C10 | their test suite | none exists; pytest collects 0 tests on both branches | N/A |
| C11 | examples to their end times, patched vs unpatched (job 24698728) | Sod, shock-density, Woodward, modified Sod, two-phase Sod (1D) and TGV 32³ to t = 10: all non-timing datasets bitwise identical. The only differences are wall_clock/* timing records (60-150 per case, K4) | PASS |

## 4. Scope: other reconstructions (section 5)

Stock code; their classes on a near-flat 1D line (0.4 + 0.4e-14 noise, 64 cells, nh = 5); 10 seeds. Smooth control: sine line.

| class | flat additivity (max) | flat faces affected | smooth additivity | verdict |
|---|---|---|---|---|
| WENO5-Z, WENO5-Z-ADAP | 8.2e-2, 8.5e-2 | 99 % | 6e-14 | affected |
| WENO3-Z, WENO3-Z-ADAP | 5.0e-2 | 98 % | 5.4e-14 | affected |
| WENO3-N | 6.1e-2 | 97 % | 3.2e-14 | affected |
| WENO3-FP | 2.9e-2 | 97 % | 8.6e-13 | affected |
| WENO3-NN-OPT1 / OPT2 | 9.9e-2 / 3.2e-2 | 63 % / 82 % | 2.9e-14 / 5.2e-15 | affected |
| WENO6-CU, WENO6-CU-ADAP | 6.9e-2, 6.7e-2 | 98 % | 8e-15 | affected |
| WENO6-CUM1 | 6.6e-1 | 100 % | 5.7e-16 | affected |
| WENO7-JS / WENO9-JS | 2.2e-12 / 6.3e-11 | 0 % | 7.8e-14 / 1.2e-13 | slightly above round-off |
| WENO1, WENO3-JS(+ADAP), WENO5-JS(+ADAP), WENO6-CUM2 | ≤ 1.6e-16 | 0 % | ≤ 9.5e-14 | not affected |
| TENO5, 5-A, 5-ADAP, 6, 6-A, 6-ADAP, 6-A-ADAP, 8, 8-A | ≤ 1.6e-16 | 0 % | ≤ 1.6e-16 | not affected |
| MUSCL: KOREN, MC, MINMOD, MINMOD-AD, SUPERBEE, VANALBADA, VANLEER (+ADAP) | ≤ 2.1e-16 | 0 % | ≤ 2.8e-16 | not affected |
| WENO-ALDM | – | – | – | not run: a standalone instance lacks `_slices` |
| HybridReconstruction | – | – | – | not run: needs EquationInformation and DomainInformation; not registered in any dict; its upwind part is WENO5Z |

**5.3 Characteristic variables.** Full convective RHS (set A, lane limiters), H1_64, 3 seeds:

| reconstruction_variable | stock additivity | stable additivity | primal bitwise |
|---|---|---|---|
| CHAR-PRIMITIVE (lane) | 2.23e-2 to 2.28e-2 | ≤ 6.4e-14 | yes |
| CHAR-CONSERVATIVE | 2.24e-2 to 2.29e-2 | ≤ 7.1e-14 | yes |
| PRIMITIVE | 4.40e-5 to 4.48e-5 | ≤ 3.9e-15 | yes |
| CONSERVATIVE | 6.32e-5 to 6.51e-5 | ≤ 4.0e-15 | yes |

The expected "no" holds qualitatively: the defect is present in all four settings and the rule fixes all four. Quantitatively it does not hold: the stock defect is 350-500× larger in characteristic variables on this state.

## 5. Optional (section 6): the remaining cancellation

Reproducer face, 10 seeds; exact intermediates computed with mpmath (`results/local_f64.json` S6).

- The three algebraic forms of dω_k give identical errors to 12 digits:
  - (A) adopted: (dα_k − ω_k dS)/S;
  - (B) quotient pairs;
  - (C) ratio form.
  So the dω big − big is not the limiting term.
- The stable tangent's error against the exact value of the same form, 1.1e-5 to 3.7e-3, comes from the second differences. u₀ − 2u₁ + u₂ is rounded at the |u| scale: the relative error of dβ₂ reaches 4.3e-3. That error propagates into dτ, dα and ω.
- Alternative tested, form D: form the second differences from first differences, (u₀ − u₁) − (u₁ − u₂). Each first difference is exact by Sterbenz. Form D reduces the float error against the exact form to 5.9e-18 to 1.7e-15. With D, the float dω alone contributes ≤ 2.0e-15.
- Against the derivative of the coded primal (float coefficients 1/3, 7/6, …), every form stays at 1.1e-5 to 2.1e-3. This equals the exact-arithmetic difference between the two algebraic forms, which is the intrinsic ill-conditioning caveat.
- Form D is a candidate refinement of the tangent only. I did not implement it in the branch (report only).

## 6. Draft issue text

See `report/U1_issue_draft.md`, which is ready to paste. It contains the title, summary, environment, a minimal reproducer with its printed output (`results/issue_repro_output.txt`), observed vs expected, root cause, proposed fix, evidence (the C1-C11 summary, C9 ratios and the section 5 list), the caveat and the offer.

## 7. Local branch

- Clone: `experiments/U1_weno_stable_tangent_upstream/code/jaxfluids_upstream`. It is gitignored. The push URL is set to `PUSH_DISABLED_U1_K1`.
- Branch: `u1-weno5z-stable-tangent` off main 819edcd. The change is uncommitted in the working tree (agents do not commit). Patch: `results/u1_weno5z_stable_tangent.patch` (sha256 of the LF version 0a123b10…).
- Diff: 1 file, `src/jaxfluids/stencils/reconstruction/shock_capturing/weno/weno5_z.py`, +97 / −5:
  - the existing primal body becomes a method `WENO5Z.weno5z` (same operations, same order; it returns the face value and ω);
  - `reconstruct_xi` calls a module-level `_weno5z_cell_face`, which is `jax.custom_jvp` with nondiff_argnums=(0,);
  - the debug path is unchanged in behaviour;
  - `_weno5z_cell_face_jvp` holds the linear tangent (dβ_k, dτ = sign(β₀−β₂)(dβ₀−dβ₂), dα_k, dω₀, dω₂, cell differences p₀−p₁, p₂−p₁, Σ ω_k dp_k).
- File shas: patched weno5_z.py b9fc479b…, stock 166adabd….

## 8. Deviations and notes

1. The current default branch is our pinned commit, so the "diff since pinned" is empty and all work is on 819edcd.
2. C10 is N/A because upstream has no test suite. C11 was widened to 6 examples as the regression substitute.
3. C11: the wall_clock/* timing datasets differ between runs. They are counted and reported separately, as K4 requires; the solution data are bitwise identical.
4. Section 5 used their own classes on 1D lines instead of standalone transcriptions. This is more faithful to "their weight formula". nh = 5. ADAP classes were built with no stretching. WENO-ALDM and Hybrid were not run (reasons in the table).
5. The 2.2-3D class test used H1_64 primitive variables (not the solver's characteristic-projected stencils). Residual-level measurements were added (2.2 row 3, 2.3, 5.3).
6. The full f is JAX-Fluids' own stage sequence via the E1/E2 thin wrappers, imported read-only, with the heater from JAX-Fluids' Forcing. `save_path` was redirected into U1; E2's tree was only read. The state sha was checked.
7. 2.3 uses E2's GMRES (copied as `code/e2_krylov_copy.py`, sha 72d822c3…) to obtain the Givens estimate, plus `jax.scipy` gmres. Settings: AM4 γ = 3/8; h = 1 and 20 × h_RK3.
8. Additivity is normalized by ‖Jv+Jw‖ (spec section 0); E2 normalized by ‖Jv‖+‖Jw‖.
9. C6 reports both normalizations. C4 "worst 50" means the largest |stable − stock| for one random v. C5 was extended with more ε values and a smooth direction.
10. Thresholds were not loosened. C3 and C6 (dot-relative) are reported as measured.
11. Environment, laptop: venv at `C:\Users\mouza\u1venv` (MAX_PATH); flax installed `--no-deps`; matplotlib pinned to 3.11.1 (Application Control); jaxfluids put on the path via a `.pth` file. The broken `code/.venv_u1` was left in place. All of this is in INCIDENT_LOG.
12. Environment, ORCD: a separate `venv_u1` (jax 0.11.2 + cuda13 plugin 0.11.2, the same as our pinned stack; upstream needs nothing newer, K5). Code and source trees were deployed by sha-checked tar.
13. `.gitignore`: 2 lines added to keep the clone and venv out of git.
14. All GPU jobs ran on mit_preemptable L40S (24698724-24698728); no E6 job was touched. One no-JAX h5 comparison (numpy/h5py) ran on the ORCD login node.
15. E2 reference code was copied, not edited, into `code/reference_e2/` with shas (`SHA256_SOURCES.txt`).
16. After the 2026-10-04 network drop, the coordinator's probe found no control socket, and `ssh orcdw true` timed out at 20 s (a fresh login attempt). ORCD access stopped there with no retry. All GPU results had already been fetched on 2026-10-02, so nothing is lost or pending.

## Lessons check (lessons.yaml)

- L001 (population): every fraction states its population.
- L003 (consistency): GMRES numbers match E2's symptom; the stock magnitudes match E2's FINDING.
- L016 (reporting integrity): thresholds were kept and failures reported.
- L018: the finite guards and NaN results are reported (float32).
- L023: no filesystem sweeps.
- No violations found.
