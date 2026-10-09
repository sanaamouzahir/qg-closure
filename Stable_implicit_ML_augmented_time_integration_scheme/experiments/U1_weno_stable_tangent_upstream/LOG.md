# U1 upstream contribution log

## 2026-10-08 — upstream steps (background agent)
- Preflight: gh logged in as sanaamouzahir; clone had only weno5_z.py modified (+97/-5) on 819edcd.
- Issue: draft corrected (beta >> eps wording, dω ~ 1/δ; explicit "not a float64 NaN, float32 NaN"; offer -> PR line;
  DRAFT line removed). No duplicates found. Posted: https://github.com/tumaer/JAXFLUIDS/issues/32
  (body copy: report/U1_issue_posted.md). No Claude/AI mention in the body (checked after the no-co-author order).
- Branch: origin/main == 819edcd (unchanged). Patch moved to fix/weno5z-stable-jvp (stash/checkout -B/pop). origin push URL untouched.
- Fork: https://github.com/sanaamouzahir/JAXFLUIDS ; remote `fork` added.
- Docstring fixed ("1/eps" -> "d omega_k ~ 1/delta (beta_k >> eps)").
- Tests: tests/stencils/test_weno5z_jvp.py written (14 tests). NOTE: upstream .gitignore line 12 ignores tests/ -> needs `git add -f`.
  - FD test first used a random direction and absolute h: failed for stock AND patch alike (kinks of |beta0-beta2|);
    changed to the C5 design (smooth line, smooth cos(6 pi x) direction, h = e*max|u|/max|v|, e = 1e-2, 1e-3) -> passes.
  - test_dot_product[step] FAILS with the patch: step line (1.0 | 0.125 + 1e-14 noise). Patch: dot defect 2.7e-5 to 4.2e-5
    (rel to ||w|| ||Jv||), additivity up to 5.4e-4 for some directions, jacfwd vs jacrev 2.9e-3 (face at the step, entry 1.82).
    Stock: 6e-3 / 7.9e-2 / 0.34. Cause: domega_k = (dalpha_k - omega_k * sum dalpha)/A with omega_k -> 1 (flat stencil next to
    the step: alpha_k ~ 1/delta^2 ~ 1e28, dalpha_k ~ 1/delta^3): the subtraction cancels ~1e42 terms.
  - Prototype (NOT applied to the clone): domega_0 = ((w1+w2) dalpha_0 - w0 (dalpha_1+dalpha_2))/A, same for 2.
    Step: dot 4.7e-17, additivity 2.6e-16, fwd-rev 7.8e-16; flat/smooth identical to patch (alt vs patch <= 2.7e-18);
    primal bitwise; full test suite 14/14 passes (code/u1_alt_pytest.py, code/u1_step_dot_proto.py).
- STOPPED per order before commit/push/PR. Nothing committed; nothing pushed; no PR. Example regression not run.
- No-co-author order received: nothing had been committed; issue body has no Claude lines -> no edits needed.

## 2026-10-08 (cont.) — Option 1 approved and executed
- Weight-tangent rewrite applied to the clone: domega_k = ((sum_{j!=k} omega_j) dalpha_k - omega_k sum_{j!=k} dalpha_j)/A
  (k = 0, 2); unused dalpha_z removed; docstring describes both rewrites.
- pytest -q tests: 14/14 pass. Final rule: step dot 4.7e-17, additivity 2.6e-16, jacfwd-jacrev 7.8e-16
  (flat 3.9e-17/2.1e-16/4.4e-16; smooth 6.5e-17/1.8e-16/2.2e-16). Reproducer J(v) = 0.49784112425497573 (unchanged),
  additivity 7.3e-17 (code/u1_final_step_check.py, code/u1_repro_final.py).
- Six-example regression (laptop CPU; stock tree = clone src copy with origin/main weno5_z.py, in C:\Users\mouza\u1reg for
  MAX_PATH): Sod, shock-density, Woodward, modified Sod, two-phase Sod, TGV 32^3 - all non-wall_clock datasets bitwise
  identical (0 differing; wall_clock only). results/c11_examples_final_20261008.json.
- Commit abd8925a4bc99814224b1e3d6d3fe34e2035001b on fix/weno5z-stable-jvp (weno5_z.py + tests/stencils/test_weno5z_jvp.py,
  added with -f). No Co-Authored-By trailer, no AI mention (user order). Pushed to fork (no force).
- PR: https://github.com/tumaer/JAXFLUIDS/pull/33 (body copy report/PR_BODY.md).
- Issue comment: https://github.com/tumaer/JAXFLUIDS/issues/32#issuecomment-6070829642 (copy report/ISSUE32_COMMENT.md).

## 2026-10-08 — production wrapper patched (NOT redeployed to ORCD)
- experiments/cost_step_count_run_stats/code/e2_weno_tangent.py: same weight-tangent rewrite (all three dom[k]).
  Backup: e2_weno_tangent.py.bak_20261008 (sha256 361e92e4c85a82faadbc3e37e59f13cdc62297e16315484d759aa84789abac07).
  New sha256: 7b17c953f23813653c3fd83d08b85ab80d85f75a64dcb1a95d39a133b01c0799.
- Verification (code/u1_wrapper_verify.py -> results/u1_wrapper_verify_20261008.json; code/u1_wrapper_fwdrev.py):
  primal bitwise vs stock (eager and jit; flat, smooth, step). Step line, new: additivity 2.4e-16, homogeneity 2.8e-16,
  dot 3.8e-17 (old: 3.1e-16 / 3.4e-16 / 1.4e-15). jacfwd-jacrev on step: new 6.7e-16 to 1.1e-15, old 6.5e-14 to 1.1e-13.
  New vs old JVP: flat 1.7e-16, smooth 1.1e-17. So the OLD wrapper was already much milder than the first upstream patch
  (2.9e-3 fwd-rev); its residual on flat-next-to-jump stencils is ~1e-13 absolute.
- ORCD copy NOT changed: E15/E16 keep the old tangent mid-run. Redeploy only after they finish (sha above).
- Earlier diagnostics that used the OLD stable tangent (from file inventory; flat-next-to-jump = blast/SLAB/weak-heater shock shell):
  - E3 AD gate, E3_step_size_resolution/code/e3_ad.py: all 16 cases (blast family K1,K0,Q1,C3b/C3bp,C3v,G125,S,P1; SLAB; TGV; KH; T1).
    Flat-next-to-jump: YES (blast family, SLAB); no (TGV, T1); unknown (KH).
  - E8 FD-vs-AD gate, E8_implicit_slope_first_march/code/e8_worker.py run_G_FD: Q1a 128 (YES), TGVr 128 (no).
  - E8b D gate, E8b_order_diagnosis/code/e8b_gpu.py run_D: Q1a 128 (YES), H1 128 (unknown), TGVr 128 (no), B2 64/128 (YES).
  - E8b exact-slope arms (EX, Jfu = _jC), groups A/A2/C on Q1a 128 (YES), B on TGVr 128 (no). E8b toy/step1 scripts: no WENO, not affected.
  - E8 e8_scheme.jex / run_W1/W2: stable tangent where called; no E8 entry found that runs it.
  - E7 ZSPEC Arnoldi spectra, E7_step2_blowup_diagnosis/code/e7_worker.py: TGVr, B2 (YES), Q1a (YES), H1 (unknown), 64^3 and 128^3.
  - E11 trackS S1 (EX slope) and Z6 arm: TGV 128 only (no).
  - Part H = E9 Part H (E9_sound_in_L/code/partH): production arm uses FD products, frozen arm stable_tangent=False;
    old tangent only in the timing t_jvp_production_stable. Blast B2 64 present (YES) but only a timing ratio touched.
  - E14 frozen-weight comparisons (E14_solve_limit/code/e14_gpu.py): NO stable tangent anywhere (frozen-weight JVP and FD). Not affected.
  - E10 lever 3a probe (E10_step_reuse/code/e10_lev.py, frozen_vs_stableJVP, fd64_vs_stableJVP): reference = old stable JVP;
    Q1a 128 (YES), TGV 64 (no), B2 64 (YES).
  - Not inventoried in detail: E4_followups, E5_scheme_cost, E5d, E6_scheme_ml_free, E6b_stabilised_step,
    krylov_builtin_vs_own, solve_tolerance_vs_step_error.
  - Assessment (inference, not measured on those states): the old wrapper's residual is ~1e-13 absolute vs the 1e-6 gates and
    O(1e-1) mismatches those diagnostics report, so their verdicts should not change.
