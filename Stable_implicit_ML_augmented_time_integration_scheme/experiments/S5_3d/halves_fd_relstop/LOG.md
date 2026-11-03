# halves_fd_relstop — LOG

Spec: experiments/S5_3d/spec/HALVES_FD_RELSTOP_spec.md v1, plus Sanaa's additions of 3 Nov (relayed by the coordinator):
the quintic predictor; inexact inner solves; no full-Δt attempt right after a fallback; warm-started shifted solves;
Krylov recycling (searched, not built: section 3); no ablation arms scheduled; arm 4 = the retrained arm-A net.
Branch halves-fd-relstop-20261103 off d65444c6 (the 27728303 code).

## 1. Design (3 Nov)
- Arms 1–2 (NN2 66884ca4 + halves, plain + halves) are REUSED: byte-identical copies of job 27728303's rows (`hfr.py
  reuse`, MANIFEST.json = source + sha256). Before reuse, ONE rung per case of each arm is rerun with this tree (KH N 65,
  TGV N 33; `hfr.py identity`). PASS = every counter, ledger and per-step count is EXACTLY equal, and the errors at T and
  on the grid agree to a relative 1e-10 (Sanaa 3 Nov; the actual relative difference of every error and bit-equality
  are recorded per check). A FAIL sets that arm's rows aside (reuse_failed/) and
  reruns the arm in full.
- Arm 3 = `nn2_halves_all` with the ruled net 66884ca4. Arm 4 = `nn2_halves_all` with the retrained arm-A net
  n2rt_A_newdata (14ac168d; both sha-checked by hfr.slurm and again by hfa.arms, STOP on mismatch). All switches are on:
  jf 'fd', piece_stop 'relative', pred 'quintic' + pred_after_fallback 'free', inexact 'on', skip_after_fallback 'on',
  warm_start 'on'. The six single-change ablation arms exist in hfa.ARMS but are not scheduled.
- ARK3 is never run. `hfr.py ark3stored` matches the new arms against the stored 27728303 ARK3 runs only. The exact pair
  is reported only when N* meets and N* − 1 is stored and misses; otherwise the verdict is "no stored ARK3 run brackets
  this error", with the nearest stored meet and miss.
- rhem3 options (each off by default, off = bit-identical):
  - jf 'fd': RHEM3.jvp = [f(u + εv) − f(u)]/ε, ε = √eps_mach·(1 + ‖u‖)/‖v‖ (scheme norm). f(u) comes from a 4-entry
    identity cache of the scheme's own f calls. Ledger keys: f_fd for the perturbed f, f_fd_base for a cache miss. Both
    are priced as f. Every J·f goes through RHEM3.jvp: passes, estimate, history, pieces, start ramp, the first-step
    estimate. hvp is not changed (Newton paths only, not used by g7).
  - piece_stop 'relative': applies to fallback pieces only. Stop when F(q)·‖D_k‖ ≤ 0.1·e_piece, with F = q/(1 − q),
    q = min(0.98, rate) and pass 0 rate = 1. The floor is ‖D_k‖ ≤ 1e-9·(1 + ‖u^P‖) (Sanaa 3 Nov: the full step's floor; S5_PIECE_FLOOR, recorded
    per row). e_piece = e_ref·(h/Δt_ref)^5,
    where e_ref = the rejected attempt's own estimate; else the run's last finite estimate (carried, with its own Δt);
    else the old 1e-7 rule (counted). The start ramp is unchanged.
  - pred 'quintic' + pred_after_fallback 'free': the quintic Hermite predictor with the existing guard (rational, then
    2u_n − u_(n−1), then u_n). It is also used on the step right after a fallback. The first step after the start stays
    rational. Pieces are unchanged.
  - inexact 'on': applies to passes k ≥ 1 of g7 attempts and of fallback pieces. Each shifted solve stops at
    tol = max(S5_SOLVE_TOL, min(1e-6, 0.1·‖D_(k−1)‖/(1 + ‖u^P‖))) (S5_SOLVE_TOL = 1e-12 in the job), through the new L3D.solve_tx (beside solve_x0; the verbatim
    L3D / _gmres_right are unchanged). Every such solve is logged per step: role, shift, tol, iterations, true residual.
  - skip_after_fallback 'on': after a step that fell back, the next steps go straight to halves. The full Δt is
    re-attempted on the 4th step after the attempted fallback (m = 4), or earlier when
    q̂ = max_pieces (Δt/h_p)·q_(p,1) < 0.5.
  - warm_start 'on': the existing option, reused (each shifted solve starts from the previous solve of the same shift,
    role family and Δt).
- hfa.py: the arms' own options; code_commit = the 40-hex commit of DEPLOY_COMMIT.txt (27728303 defect a); reference_key
  recorded on every run row (27728303 defect b: the TGV reference is now named, with its source = the E31 runner's
  built-in registry); FD / piece-stop / skip / predictor / inexact-solve records per step. hfa_report: FD f keys priced as
  f, n_f (ordinary) and n_f_fd apart.

## 2. Tests (laptop CPU, u1venv, overlay of the 23 ORCD main-tree files that differ; every stage a fresh process, x64 unset)
code/test_hfr.py:
- (1) plan: switch defaults, and the scheduled arms = arm 3 and arm 4 only. PASS on the final code.
- (2) FD J·f vs the exact jvp. numpy toy: 3.1e-8 relative. TGV16 3-D: 6.1e-7 at u0, 5.2e-8 after 40 RK3 steps. Also
  checked: f(u) reused, cache miss counted, |v| = 0, NaN safety, the inexact tolerance clamps, the relative-stop unit
  toy, and the q̂ unit toy (a piece whose end state fails). PASS on the final code.
- (3) switches off ⇒ byte-identical to d65444c6: 19 rows equal field by field, with the base run's own folders mapped
  onto the new run's; reference files bit-identical. PASS (run 5, the same scheme and driver code as the final commit).
- (7) stamps and (8) the scheduled arm list (a DRY run of the stages). PASS on the final code.
- (4) the two all-change arms, (5) reuse / identity / ark3stored, (6) report: NOT RUN on the final code, by Sanaa's
  decision of 3 Nov. Runs 6 and 7 were stopped twice by the laptop's memory reaper, then laptop tests were stopped.
  - In run 5, (4) failed only because no fallback occurred at N 8 (attempt rates ~0.17 < the forced 0.3). A one-change
    comparison then showed FD J·f benign: e_prev within 2e-5, error at T 1.79071e-7 vs 1.79078e-7.
  - The test now forces picard_rate 0.1; this version was not run.
  - Earlier versions of (4)–(6) were never completed either. Their paths are first exercised by the job itself, with
    the identity rerun of arms 1–2 as its first stage.

## 3. Krylov recycling: searched, not built
- E10 e10_reuse.GCRO (GCRO-DR, Parks et al. 2006) and its X1 block-orthogonalisation variant x1_gcro_block were checked,
  as was the rhem3_nk port (commit 395c2e8b, NK pilot). All three recycle a kept space for the OUTER chord-Newton system:
  real data, scaled real inner product, a fixed chord Jacobian at u_n, so the kept space stays valid across passes.
- Our E⁻¹ shifted solves differ in two ways:
  - Data: they include the complex pole (complex shift, complex data, which needs a Hermitian inner product).
  - Operator: the g7 rules re-form L at the iterate on every pass, so the operator changes every pass, and each
    recycled pair needs C = A_new U (k extra operator applications per solve).
- What reuse would take:
  - a complex-safe GCRO-DR solve_recycle beside solve_x0;
  - a kept space per (role family, shift, Δt);
  - the C refresh on every solve;
  - tests against _gmres_right, and a GPU A/B.

## 4. Review (fresh-context Opus + the coordinator's parallel reviewers) and fixes, 3 Nov
- Requeue after an identity FAIL: `reuse` skips the set-aside (case, arm); `unreuse` is idempotent, moves only manifest
  bytes and never overwrites. warm_start recorded from the arm's options. q̂: a failed top-level piece (also one whose end
  state fails after its stop) counts q ≥ 1; a piece without a pass-1 rate is not used. Report: arm 4 ÷ arm 3 pair,
  skipped-attempt column, fallback fraction of attempted steps, hv check, non-monotone flag, skipped steps not counted as a
  predictor branch. FD J·f norms charged under the kept key fdnorm[n] and priced at the measured norm[n] price (they are
  part of the operator; arms 1–2 have none). Reuse asserts exactly 116 stored ARK3 runs (KH 66, TGV 50), every completed
  one with a finite error. Identity reference copied atomically. ark3stored skips + flags a non-finite arm error.
- Sanaa's rulings: piece floor 1e-9 (1 + ‖u^P‖); identity: counts exact, errors within relative 1e-10; inexact floor =
  S5_SOLVE_TOL; job arms = arm 3 and arm 4 only (ARMS pinned in hfr.slurm, test (8)).
- Not changed (noted): the inexact tolerance 0.1‖D_(k−1)‖/(1+‖u^P‖) can leave a solve error near the θ target when q < 0.3;
  per run n_solves_inexact and the min / max tolerance are recorded, and the error at T is measured against the reference.
- Krylov recycling: not built (section 3).

## 5. Deploy + dry run, 3 Nov
- Deploy ddc539b3 into s5_trees/ddc539b3: DEPLOY OK, 334 files.
- The dry run STOPPED at the gate of hfa_mainchain.sha256. The stamp had hashed the laptop working copy, whose two
  manifest files carry CRLF (core.autocrlf true), while deploy.sh ships the committed LF bytes. Fixed: the LF bytes
  were restored in the working copy (unchanged content), both slurms were restamped, and every gate line was checked
  against `git show HEAD:<file>` (0 mismatches). Redeployed as the next commit.
