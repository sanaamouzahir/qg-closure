# X3 numerics lane — LOG

## 2026-10-15 (Opus lead)
- Lane created: spec/, code/, checks/, report/. SPEC_INDEX line added.
- Number verification (L003), `checks/verify_numbers.py` on pe_pfloor.json: peak |P/E(iy)| = 1.127244 at y = 4.5812 (CONFIRMED);
  |P/E(iy)| > 1 on (0, 5.2258) — the quoted lower edge 0.575 is a tolerance artifact (excess 6.4e-7 there, grows like y^6);
  A(alpha) = 88.83 deg; sup error 1.4694e-4 attained at x = -5.034 and -11.194; extrema +2.38e-5, -1.469e-4, +1.469e-4,
  -6.85e-5, +1.297e-4 (CONFIRMED: not equioscillating). 1.02e-5 plausible only for the UNCONSTRAINED (4,5) (CMV bracket
  9.3e-6 .. 8.65e-5); the constrained optimum is computed separately.
- JAX blocked on the laptop (Windows Application Control on jaxlib DLL): laptop checks are numpy twins; GPU self-check
  entries at queue heads.
- Spec v1 written; READY_FOR_BUILD created.
- Constrained optimum (lead, checks/verify_best45_poles.out): best found 1.134e-4 vs pe_pfloor 1.4694e-4 = 1.30x; its
  max|R(iy)| 1.1425. Spec bumped to v1.1 (§1.2 filled, nothing else changed). Sanaa's 15x is vs the unconstrained (4,5).
- Coordinator: continue as lead. Spec v1.2 (§8) issued with notes 1-4.

## [REVIEW] item 4 — APPROVED (2026-10-15, lead)
- Re-ran: test_tokens.py PASS (fac 0.01/0.001/0.3/1, s_hat x 0.1/F exact); check_off_static.py PASS (13 ids, positive
  controls import, no jax, function objects unchanged); x3_eest_calib.py (|r(0)| = 1, D4 forms exact, r(-2000) = -4.3e-9);
  order_fit.py reproduces the judge's pair orders 0.979/1.003/1.019/0.998. Queue = h1order verbatim + 18 new cells, 33 ids,
  identity n32 at head. Existing-file diff: token lines only (wins_arms.py:21-22,52; e31_run.py:2600).
- Cosmetic: the E1 pair-refusal message still names only +e1f03/+e1f1 (behaviour correct). Not blocking.
- Lead judgment: recorded heater steps accept at s_hat/e_est 4e-5..0.025, already below F = 0.01 on most steps, and
  e_est overestimates the forced error 10x-2e8x for x <= -5. Expect F = 0.01/0.001 to change few steps: if the order
  stays ~1, the heater's order-1 behaviour is NOT the solve tolerance (look at the heater source / limiter / start).
- Laptop JAX now imports (Smart App Control off). The JAX-dependent runner identity (CPU, E36 e36_lap.py idS harness vs
  E35 fingerprints) is run ONCE by the lead after all runner edits land; item 4 stays APPROVED subject to it.

## [REVIEW] item 23 — REVISE (2026-10-15, lead)
- Math accepted and verified independently (pe_x3r 2.47964e-4, A-stable, poles RHP; (B) 3.39361e-5, peak 9.345).
  Key finding: under the 5 Taylor conditions the unconstrained-in-C2 optimum is 3.39e-5 (4.33x better than pe_pfloor;
  my 1.134e-4 was a Nelder-Mead stall), but it is wildly non-A-stable (|R(iy)| 9.3, pole pair at Re 0.08). The A-stable
  optimum is 2.48e-4 = 1.69x WORSE than pe_pfloor. Sanaa's 1.02e-5 is the unconstrained (4,5); the 5th Taylor condition
  costs 1.61x without C2.
- REVISE: identity id n23 not fresh -> n33; ONE-cell comparator base; L017 deploy note; D1 wording.
- X3 identity-id registry: n31 item1, n32 item4, n33 item23, n34 item2a, n35 item5.

## [REVIEW] item 23 — APPROVED (2026-10-15 14:50, lead), after revision 1
- Queue fixed: identity n33; ONE cells now ts100+e36 base AND ts100+e36+x3r (+e36 legal on ONE: one_step -> step_setup
  applies E36, e31_run.py:644-652); L017 deploy note + launch form; D1 labelled "no improvement found".
- Re-verified sets (independent script): pe_x3r sup 2.47964e-4, peak 1.000000, Taylor 1.1e-16, W(0) exact; E27 copy cmp-identical.
- Note: the DONE "Queue" bullet list still shows the old ONE ids; the queue FILE is authoritative.
- Lead judgment: on accuracy the refit must NOT be locked (1.69x worse than pe_pfloor). It is worth running only if item 2a
  finds heater eigenvalues Δtλ in pe_pfloor's |R|>1 band. REVISE.md moved to REVISE_1_resolved.md (not deleted).

## [REVIEW] item 5 — APPROVED (2026-10-15, lead)
- Re-ran x3_start.py (fresh process): 1462 report values identical to the builder's except 3 NaN cells (unconverged,
  excluded by the NaN-safe fit; NaN != NaN). Direct test of the lead's prediction PASSES: delta_1 = C h_r^p with
  p = 2.970 (K=1) / 3.011 (K=3), C -> 0.993 / 0.998 x (1/96) N''_0; stiff: delta_1 / [W(x_r)/W(0)] fits p 2.97-2.99,
  ratio -> 0.997-0.9998. 1D heat: p 2.994, |delta_1|/pred 1.001-1.05.
- Verified the GPU evidence independently from E31 results/R/entries (err_end, ramp vs +oracle, +e36): differences
  -8e-6 .. +1.18 % on H1_128 x10..x2250. Heater is not start-limited; no GPU queue needed.
- Lead judgment: the ts1 start caps the order at 3 only where x_r = h_r|lambda| <~ 5 at fixed K; the production K rule
  makes it a Delta-t-independent floor that the heater damps. Separate note: the exact-history oracle itself shows stiff
  order reduction (P1 x = -1: 2.9; lam = -100 fixed: 2.75-3.7) — Prothero-Robinson behaviour of the step, not the start.
- Cosmetic: DONE_item5.md ends with two stray shell lines ("EOF", "cd ... grep"). Not blocking.

## [REVIEW] item 1 — APPROVED (2026-10-15, lead)
- Re-ran on the laptop: test_jax_local.py 32 (u1venv JAX CPU): MG apply vs numpy <= 8e-17, MG-/Cheb-PCG solutions
  <= 2.2e-16 with equal iteration counts, split proxy 1.4e-16 -> PASS; test_jaxpath_mock.py PASS; check_item1.py u2 32
  (S4 fine-level V-cycle asymmetry 4.3e-4 reproduced, the reason for deviation 1); check_off_static.py PASS (13 ids).
- Table out/u1_128.md read (real H1_128 state, kappa contrast 2.6e9): Jacobi its x6-x18 over M = 10..2600, MG 2->3..5
  (heat factors/predictor), split 5-6 -> 11-12 at tau 1e-10; saturation M = 1e4, 1e5 flat (u1_128_sat.log).
- Deviations accepted: (1) S2 symmetric surrogate on every level (production K4 is not symmetric for variable kappa:
  5.2e-3; an S4-smoothed V-cycle is not a fixed symmetric operator; counts identical); (2) Gershgorin Chebyshev bound
  (10 power its underestimate -> indefinite); (3) Jacobi kept on complex pairs for +chebpc; (4) spec §2.1 formula was
  the lead's slip — S y = c0 D y + c1 dt K y as the code; (5) in-process full-grid self-check in every X3 cell (the
  production K closure captures dx; a failure raises before the first step).
- Reviewed code: kernels cached per dx (one compile per grid, not per step); levels rebuilt per solve inside the jit
  (cost included in the wall); counters pc_apps added; Kernels.cg loop verbatim with M swapped.
- Literal §2.3 criterion (<= 2x) missed (2.5x) because of the 2-iteration floor at M = 10; from M = 450 to 2600 growth
  is 1.2-1.25x and M = 1e4/1e5 are flat. Accepted as Delta-t-independent.
- Lead judgment: MG saves work only on the high rungs (op ratio MG/Jacobi 0.34-0.61 at M = 2600, ~1 at M <= 450, one
  V-cycle = 4.6-5.1 S4 applications). With the heat block at 45-60 % of heater step wall, expect at most ~25-40 % off the
  step wall at the ceiling rungs, ~0 at low rungs. +chebpc is never cheaper (op count >= Jacobi). The split comparator
  gains more (Jacobi 125-128 its at tau 1e-10 -> MG 11-12), so the fair split gets cheaper too.

## [RULE] 2026-10-15 lane-wide memory rule (coordinator; binds lead, builders, helpers)
- X3 WSL checks (check_perstep.py 3.46 GB, another 3.2 GB) took laptop RAM low enough that E35's queue killed a 34-min
  KH save. From now: before starting ANY WSL or laptop check, require MemAvailable >= expected peak + 1.5 GB; otherwise
  wait or shrink the grid. Cap memory where possible. Every script / command line starts with "x3_" so the queue
  runners can see it.
- Lead's own CPU identity (peak 1.53 GB measured by E35) is therefore gated at >= 3.1 GB available and renamed
  checks/x3_lead_cpu_identity.py.

## [X3 READY 2026-10-15 ~17:45] X3 multigrid heat-PC queue + DH split lines, and the X4 hot-bump queue: ONE combined deploy (Opus code lane, X3)
Scope (Sanaa approvals): (a) X3 multigrid queue `queue_R_x3_heatpc.txt` and the DH split lines; (b) X4 hot-bump queue
`queue_R_x4_hot.txt` (after HOTBUMP_COEFS_OK 17:30, present).
NOT in this deploy:
- `queue_R_x4_embest.txt`: not approved.
- `queue_R_x4_tgv.txt` (P9): not approved.
- `queue_R_x3_e1sweep.txt`: superseded by the X4 strong-heater queue; launch only one.  Id overlap checked: all 32
  non-identity ids of e1sweep are in queue_R_x4_embest.txt; only its identity id n32 is unique.
Note: the X3 queue also holds the +chebpc arms of item 1 (its approved file, unchanged).  Drop them before launch if
only multigrid is approved.
Per-step logging (Sanaa: "record CG iterations and operator applications per step"): present on every X3 cell.  It is
also on the +pslog Jacobi arms (5 runner cells and 3 split cells, added to the queues).  Details, checks and
pending laptop checks: X3_numerics_lane/code/item1_heatpc/PERSTEP_LOGGING_OK.

**(6) Running-jobs decision: VERSIONED FILENAMES; deploy now, no wait.**
- Every runner chain starts a fresh python per entry.  A swapped e31_run.py / e31_dh.py would therefore reach the next
  entry of each live chain.  That covers Stage 1 25961011/12/15/16, WRESX 25961017 and the grid-check chain
  (e31_dh.py / e31_ds.py under the dxa / ds jobs).  Those chains would then stamp mixed runner shas.
- The X4 + X3 runner edits (e31_run.py 035637f7 vs ORCD dfcedb81) are off-identical by static checks.  Still, swapping
  the file mid-chain breaks L017 per-chain provenance.
- So the combined runner ships as NEW files that no live job reads: code/e31_run_x3.py and code/e31_job_x3.slurm (its
  successor script is itself), plus code/DH/e31_dh_x3.py and code/DH/dh_job_x3.slurm.
- This deploy touches NO existing file: e31_run.py, e31_dh.py, e31_ds.py, e31_job.slurm, dh_job*.slurm, WINS/,
  hermite/ and the E27 code all stay as they are.
- The other new paths are imported only when a token asks for them:
  - x3_heatpc.py: X3 tokens only.
  - x4s_*.py: X4 tokens only.
  - E27 results/O1/sets/pe_deg3.json: a new file.  Sets are read by name (pe_pfloor / pe_run); the glob in
    o1_gpu.set_names() is O1's own CLI only.
- Live cells therefore cannot change behaviour.
- e31_run_x3.py = e31_run.py@938d17b4 (035637f7: both lanes' edits) + a docstring paragraph + "pslog" in X3_ARMS.
  Nothing else (X3_numerics_lane/code/item1_heatpc/build_runner_x3.py rebuilds it and asserts this).
- DH x3 = e31_dh.py@9b056f55, plus three changes:
  - E31DH_X3=1 means only ids from code/DH/extra_queue_x3.txt run.  With the variable unset, the entry list is
    byte-identical to e31_dh.py (98 ids, checked).
  - The split per-step record.
  - |pslog.

**(1) Files to deploy (local sha256), ONE call, paths relative to E31_lock_scheme/**
X3 (multigrid + split):
- code/e31_run_x3.py                                   151f52a4621917a3079148b518e9149f6d180eb9fa30a5225bff98e254250983
- code/e31_job_x3.slurm                                a9b2c156c15d5ee707c8adec3b996868a8867f16f8576b8efd22e5389148e7f8
- code/queue_R_x3_heatpc.txt                           180695cb808e6748bc4d930691f043a7aeefe0898465fb67922d88fa1aedaf80
- code/DH/e31_dh_x3.py                                 25d0336e12493b2f93b1a5426fa6033fdc199020a9630eaf685113ef62c0b97a
- code/DH/dh_job_x3.slurm                              5bf5d805ca37f7ca08307259c1d1713e44fbc67612517424ee9989cbae99df06
- code/DH/extra_queue_x3.add                           3415b3dcb3bd6c496623caa011498993c01156a6ff442d0cbbe92a44aada17de
- code/DH/x3_append_ids.sh                             6a152f768cee191e5e44952d591d684265bedcbd2254aa624f9cabcc3202963b
- ../X3_numerics_lane/code/item1_heatpc/x3_heatpc.py   3151edd6f28a0f2089dc71e6e0de1c55f87f0435c17d8a2d6275a65d6dafd15f
X4 hot bump (shas as of HOTBUMP_COEFS_OK 17:30 / commit 25f0dfe2):
- ../X4_hem_novelty/scheme/code/x4s_switch.py          37a738108093e9378e04bebf8d8008ecdda4714203463ddee7bab6162a315ba9
- ../X4_hem_novelty/scheme/code/x4s_deg3.py            8511595978dd2402817ab326dfba22598fae438bfe896c090e1d380d457aec22
- ../X4_hem_novelty/scheme/code/x4s_p9.py              6bd76062eb3a5a15b8b7a8967cf3a8c43c073576acd7ede00ab7ea725cc2c6f3
- ../X4_hem_novelty/scheme/sets/pe_deg3.json           203ddffe8de43b793be6193167858afca3f03333ddc07a867e013f6809234904
- ../X4_hem_novelty/scheme/sets/hems_pe_deg3.json      fbf7857d13842fa668b910a1a4cf531727bc771150e6cc26b6f5e75af3570398
- ../X4_hem_novelty/scheme/sets/hems_pe_run_v1.json    a7de3ab3e5af6317f2521cc84ea00033148d36fd13032488246339a8259ca6ec
- ../X4_hem_novelty/scheme/sets/numerics_lf/rHEM1_locked_E_numerators_v1.json   f01762e1cf0918b614e2c038093cada9d5bf9df0afe11e0c19bc831a1085012a
- ../X4_hem_novelty/scheme/sets/numerics_lf/rHEM2_estimator_EWomega_v1.json     8bf0a18857aacaea666fb6029b8014ec47c13f16f5618740619569427b2c3448
- ../E27_order4_recovery/results/O1/sets/pe_deg3.json  203ddffe8de43b793be6193167858afca3f03333ddc07a867e013f6809234904
- code/queue_R_x4_hot.txt                              26686418543daa4c9ab39f00d0ae69f12d8bf0a3b4aaa3a3b9a798bcdd4de5b8
Not redeployed:
- code/hermite/hermite_pe_run.json (d0d4e52c): unchanged since 245441f5.  Verify it on ORCD; deploy only if missing or
  different.
- code/e31_run.py: stays.
All files are ASCII LF with a trailing LF (checked).

**(2) ORCD runner shas**
- BEFORE: sha256sum code/e31_run.py must equal dfcedb819ab38ef4d8fff9d9e7a01f09dce8960e88a1ea7e5fc6b8769d8dd991.  This
  is from the LOG ([LAUNCH] ~15:0x, verified at the Stage-1 deploy).  I made no ORCD call, so the launcher re-verifies
  it.
- AFTER: e31_run.py is unchanged (dfcedb81), and so are e31_dh.py and every live file.  The new runner is
  e31_run_x3.py 151f52a4.  code/e31_run_x3.py must not exist before the deploy; if it does, STOP and report.

**(3) Deploy payload** (from E31_lock_scheme/code/, ONE ORCD call, deploy_e31.sh convention: sha-checked heredoc
transfer, refuses CR/control bytes):
ORCD_LANE=R bash deploy_e31.sh code/e31_run_x3.py code/e31_job_x3.slurm code/queue_R_x3_heatpc.txt code/DH/e31_dh_x3.py code/DH/dh_job_x3.slurm code/DH/extra_queue_x3.add code/DH/x3_append_ids.sh ../X3_numerics_lane/code/item1_heatpc/x3_heatpc.py ../X4_hem_novelty/scheme/code/x4s_switch.py ../X4_hem_novelty/scheme/code/x4s_deg3.py ../X4_hem_novelty/scheme/code/x4s_p9.py ../X4_hem_novelty/scheme/sets/pe_deg3.json ../X4_hem_novelty/scheme/sets/hems_pe_deg3.json ../X4_hem_novelty/scheme/sets/hems_pe_run_v1.json ../X4_hem_novelty/scheme/sets/numerics_lf/rHEM1_locked_E_numerators_v1.json ../X4_hem_novelty/scheme/sets/numerics_lf/rHEM2_estimator_EWomega_v1.json ../E27_order4_recovery/results/O1/sets/pe_deg3.json code/queue_R_x4_hot.txt
ORCD paths mirror the repo under ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/.  The remote
sha256 must equal the local list above (DEPLOY OK line).

**(4) DH queue append (append-only, idempotent)**
- On ORCD, from E31_lock_scheme/:
  bash code/DH/x3_append_ids.sh code/DH/extra_queue_x3.add code/DH/extra_queue_x3.txt
- How it works:
  - Each id not already a whole line of the target is appended with >>.
  - Ids already present are skipped and listed.
  - The target is created if absent and never truncated or reordered.
  - It prints the sha256 before and after.
  - A rerun appends 0 (tested locally).
- Target is extra_queue_x3.txt, NOT extra_queue.txt.  An old-runner DH chain reading extra_queue.txt would run
  SPL|H1_128|x1000|mgpc as a plain Jacobi split and record it under the mgpc id.  The X3 file is read only by
  e31_dh_x3.py with E31DH_X3=1.
- 7 ids: SPL|H1_128|x1000|mgpc, x1000|chebpc, x1500|mgpc, x50|mgpc, x1000|pslog, x1500|pslog, x50|pslog.

**(5) sbatch lines** (on ORCD after the deploy; R-lane jobs from code/, DH from code/DH)
- sbatch -J e31_X3pc -p mit_normal_gpu --nice=200 --export=ALL,E31_LANE=R,E31_QUEUE=queue_R_x3_heatpc.txt,E31_NICE=200 e31_job_x3.slurm
- sbatch -J e31_X4hot -p mit_normal_gpu --nice=200 --export=ALL,E31_LANE=R,E31_QUEUE=queue_R_x4_hot.txt,E31_NICE=200 e31_job_x3.slurm
- sbatch -J e31dhx3 --nice=200 dh_job_x3.slurm   (mit_normal_gpu from the script; runs only the 7 X3 split ids)
- e31_X3e1: NOT submitted (superseded, see above).
- First checks:
  - Identity cells n31 (X3pc) and n36 (X4hot), on the versioned runner: they must read 5.218646823913908e-09 /
    5.344722958653048e-09 / 5.484508254404822e-09, else STOP that chain.
  - X3 SMOKE self-checks: status ok, x3.self_check.pass = true.
  - Each +pslog cell's errs must equal the recorded base+e36 / ext+e36 cell to all digits (logging inert on GPU).
  - Each step record carries x3_perstep with consistency flags true.
- Tables after fetch: python X3_numerics_lane/code/item1_heatpc/x3_perstep_table.py (per case, rung, arm: mean, max,
  full per-step series).

Checks run for this note:
- Parse of all 72 launch ids through the versioned runners: PASS.
- L008 callback count on real solves: 18/18.
- Runner bit-identity no-token vs +pslog, HOT_64: 5/5 steps.
- Pending (laptop RAM-gated; not launch-blocking): mgpc logging on/off, one-step runner callback count, split
  identity / counts, same-platform switch-off identity.
- Incident: my first WSL check (16:22-16:29, 3.46 GB, ungated) made E35's runner stop save_KHm64_x200.  The
  coordinator logged it (3387c0b8).  All later checks follow the RAM rule: MemAvailable >= peak + 1.5 GB, MemoryMax
  cap, x3_ name.

## [CHECK] 2026-10-15 17:40 runner-level CPU identity (lead) — PASS
- checks/x3_lead_cpu_identity.py (u1venv JAX CPU, stock JAX-Fluids 819edcd, gated at >= 3.1 GB available, peak 1.51 GB):
  TGVm_64 10x, ramp + 2 steps through E35's idrun on the CURRENT runner (sha 035637f7..., all X3 token lines present,
  no token) -> step fingerprints BITWISE EQUAL to E35's recorded fingerprints of the pre-X3 runner (sha ef917035...).
  CPU error at step j=2 (unit 20) 5.344723190e-9 vs the GPU identity value 5.344722959e-9 (CPU/GPU reduction order
  differs; the bitwise test is CPU-vs-CPU against E35's fingerprints). Output checks/cpu_id/verdict.json.
- Scope: covers the march path for every X3 edit (items 1, 4, 23 touch only run_entry token parsing / installs, which
  the builders' static checks cover with function-object `is` tests). The GPU identity cells n31/n32/n33 stay at the
  queue heads. Items 1 and 4 remain APPROVED with this check closed.

## [X3/X4 SUBMIT 2026-10-15 ~18:23] (coordinator, Sanaa-approved one-off run from the main session, lane R)
- Runner check on ORCD: live e31_run.py dfcedb81 untouched; versioned e31_run_x3.py 151f52a4.
- The Chebyshev-free R queue was built on ORCD as code/queue_R_x3_heatpc_nocheb.txt (only non-comment +chebpc lines dropped), and its sha matched local 68b569fd31454dc2... A first attempt at 17:52 STOPPED before any sbatch, because the filter also dropped a header comment (sha mismatch); fixed, nothing was submitted by it.
- DH extra_queue_x3.txt: before f927e29d, after 6c552a02; id set verified as exactly the 6 ids SPL|H1_128|{x50,x1000,x1500}|{mgpc,pslog}, with SPL|H1_128|x1000|chebpc removed.
- Jobs, in submission order: 26002022 e31_X3pc (multigrid without Chebyshev, 12 ids, identity n31); 26002023 e31_X4hot (hot bump, 44 ids, identity n36, E_deg3 v2 exact numerators and pe_run HEM-S one_step(E_full)); 26002024 e31_X3e1 (tolerance ladder, 33 ids, Sanaa-approved stand-alone); 26002025 e31dhx3 (split comparator, 6 ids).
- First checks on landing: the identity cells must read 5.218646823913908e-09 / 5.344722958653048e-09 / 5.484508254404822e-09, else STOP that chain; +pslog cells must equal their base cells to all digits; the x3_perstep consistency flags must be true.

## [REVIEW] item 2a — APPROVED (2026-10-15, lead)
- Spot-checked results: H1 128³ full grid, V1 jvp vs complex step 1.76e-16, 0 clamped faces; per rung x10..x2600
  |Δtλ|max 11.0..2857, all Ritz values real, max|R_pfloor| <= 1.9e-4, none > 1. CPU-JAX parity vs production
  JAX-Fluids heat jvp 5.2e-16..6.0e-16 (32³). Recomputed independently from the dense 16³ eigenvalues (4096):
  max|P/E(Δtλ)| over Re <= 0 = 1.0000000000 (x10) / 0.9999999999 (x2600) with pe_pfloor; max Re λ = 0.703.
- Accepted: the frozen-coefficient symbol is reported for scale only (not an angle bound: hot-bump counterexample).
- Reviewed x3_spectrum.slurm: payloads .py, provenance stamp + sha256, identity n34 through e31_run + x3_idcheck gate,
  same PY/partition conventions as e31_job.slurm.
- Lead judgment: the κ' term does not make the stiff part complex; complex eigenvalues sit in a cluster at
  |λ| <= 3e-5 |λ|max where pe_pfloor's |R| excess is < 1e-17. pe_pfloor's non-A-stability is NOT exercised by these
  heater states, so the A-stable refit (1.69x less accurate) is not justified. Caveats: single snapshots (H1 t = 1.1,
  HOT t = 0); weak heater and fine-grid rightmost (growth) eigenvalues only via the ORCD job (~1.5 GPU-h).
- 2026-10-15: ALL FIVE ITEMS APPROVED; report/X3_READY.md written; committing lane paths only.

- 2026-10-15 ~19:00: Sanaa ruling (denominator direction): degree-5 Remez refit (pe_x3r, 2.48e-4) SHELVED, not locked, no insurance arm; target = E_deg3 (e = -1/32, E = [1, -11/16, 5/24, -1/32], 3 solves, A-stable, sum-stable on closed LHP by Thm D-triple-prime), decided by hot-bump queue (job 26002023); fallbacks if it fails on transients: degree-4 two-real-pole (8.2e-3) or locked E, not the refit. "yes i agree with your recomendation".
Sanaa 2026-10-15 ~19:10 ("agreed"): X3 item 2a ORCD spectrum job (x3_spectrum.slurm, ~1.5 GPU-h; weak heater + fine-grid growth modes) is HELD, not launched. Run it only if the hot bump (job 26002023) rejects E_deg3 and the locked E is kept; drop it if E_deg3 is adopted.
