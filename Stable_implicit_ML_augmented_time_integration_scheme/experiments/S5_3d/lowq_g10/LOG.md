# lowq_g10 — decision log (coder + launcher, 5 Nov 2026)

Spec: experiments/S5_3d/spec/LOWQ_G10_RERUN_spec.md v1 (+ Sanaa's addition 5 Nov: the heat CFL as the limiting CFL,
a column next to Δt and the acoustic CFL). Worktree scratchpad/wt_lowq, branch lowq-g10-20261105, off a6355ac9 (the
tree of the g10 full run, job 27911326). Created with `git -c core.autocrlf=false worktree add` (LF working copies,
including the two .sha256 manifests that .gitattributes does not pin).

## D0. Inputs located on ORCD (read only, 5 Nov)
- Job 27564772 (ft3d, run_fullT3d) rows: windows (cend) HOT 6200, H1 3393, Q1a 1010 h_RK3; h_RK3 HOT 3.2304790146553213e-8,
  H1 1.1148977326439335e-5, Q1a 9.26772636030474e-5; step counts N = window / (dt/h): HOT 124 62 31 16 8 4, H1 30 20 15 11
  8, Q1a 10 8 → exactly the spec's Δt (lowq.py plan: all 13 within 4 significant figures).
- References: the E31 RK3 h_RK3/4 files /orcd/pool/005/sanaamz/E31/ref/{HOT_64,H1_64,Q1a_64} (DXA registry,
  dxa_state.py; results/refs.json does not remap them). Sparse but each holds c 0 and c = T (HOT h4_006200, H1 h4_003393,
  Q1a h4_001010). H1 / Q1a also hold h8 files (own error); HOT has none. No extension needed → no extension done.
- Nets: 66884ca4… (g7port/v4/models/n2_v3_3d_picard_loop1_noslab) and 97f70692… (n2p/models/n2rt_P_pieces): weights.pkl
  sha256 checked on ORCD = the full hashes job 27911326 gated.
- Prices: job 27564772's L40S tables for the three cases (run_fullT3d/prices/cost_breakeven_3d_like_1d/<case>/N64/).
- Main-tree chain manifest (a6355ac9's hfa_mainchain.sha256): `sha256sum -c` OK on ORCD today.
- In job 27564772 the net never fired on any of these 13 cells (counters n_NN = 0, gate off every pass; the only low-q
  net firing was weak heater Δt 1.87e-2, not in this list). Expect arms (b), (c) = (a); the job records it per row.

## D1. Design (reuse, no rewrite)
- hfa.py, g10.py, g10_report.py, bn*.py are NOT changed (byte-identical to a6355ac9; the g10 identity of job 27911326
  still covers them). New: lowq_g10/{lowq.slurm, code/lowq.py, lowq_report.py, lowq_stages.sh, lowq_stamp.py,
  test_lowq.py, LOG.md}.
- lowq.py widens hfa.WINDOWS_ALLOWED in-process (+6200, 3393, 1010) and wraps three hfa functions (record only):
  wire_case (scope + the E31 registry must resolve T to the recorded folder + h_RK3 = job 27564772's), watched (+ the
  heat CFL of every observed state), one_run (+ heat_cfl_max on the row). Arms / ARK3 = hfa.main unchanged behind it.
- Arms (all preset g10): (a) g10_plain, (b) g10_net 66884ca4, (c) g10_net 97f70692. Arm ids carry __T<window>.
- Reference: a base-only hfa reference record (c_base = T, grid = every stored c in (0, T]; files + sha256, rechecked by
  hfa.wire_case at every process). A missing folder or missing T file = REFUSED (STOP, exit 5), never a fallback.
- RK3 (new comparator): s5_run.run_rk3 through hfa.one_run / watched; (1) stability record = exact pair N_lim (finite
  at T, rel l2 ≤ 0.1) / N_lim − 1 (blow-up or rel l2 > 0.1), searched with hfa.search from dt = 2 h_RK3 (stable in job
  27564772); (2) for every g10 row and each norm hfa.search from N_lim, nmax = 4·window (dt = h_RK3/4, the reference's
  own step): "does not reach within the cap" is reported with the cap, never interpolated. Matches in rk3match*/ (NOT
  match*/: bn_report.match_rows globs match*/ and would have read them as ARK3; test (4)).
- ARK3 cold + warm, both norms: hfa.ark3 unchanged (its own window folders ark3/<case>__T<w>[__warm]); fresh runs (the
  stored part-A ARK3 runs are of another tree/format; not imported).
- Heat CFL (Sanaa 5 Nov): r = Δt·κ_max·(1/Δx² + 1/Δy² + 1/Δz²), κ = λ(T)/(ρ c_p) = the code's Fields.kappa (λ(T)/(ρ
  c_v), the case's own conductivity law) / γ; max over the field, every observed state, Δt = the formula step. The c_v
  form (the code's energy-equation diffusivity, = the old 'diffusion_number' / 4) is recorded beside it. Note: the old
  records' 'diffusion number' used Σ 4/Δx² and c_v, i.e. 4γ ≈ 6.67 times this r.
- Identity (spec: one cell of the old g7 job, stored row exists): job 27564772 plain_picard H1_64_M400 (strong heater,
  N 8, no fallback, warm start off) rerun as hfa arm plain_halves (g7, no net, warm off). Rule: counts / ledger /
  ledger_by_comp / counters equal (keys new since 31 Oct only at 0), passes / stops / e_est equal, errors bit-equal
  (scheme norm + rel l2 at T), options equal; options new since then at their rhem3 default, except fallback_schedule
  'halves' (listed; allowed only because neither run fell back). GATE: mismatch → STOPPED_IDENTITY.txt, exit 7.
- Report: per (case, Δt) the 3 arms; Δt, Δt/h_RK3, heat CFL max, acoustic CFL max; errors both norms; f-eq headline
  (start excluded) / start / total; net calls + identical-to-plain; fallbacks / steps; E⁻¹ actions per step; net ÷
  plain; vs RK3 and ARK3 cold / warm, both norms, exact pairs only; the g10 records; checks (g10_report.checks_of,
  spec Δt, completeness, identity, N* never worse than ours).

## D2. Stages and budget (ESTIMATE)
refs (no jax, seconds) → identity (~2 min) → 9 arm processes (old plain walls 5–35 s per run; ~25 min incl. JIT) →
RK3 6 processes (stability ~12 probes per case at ≤ 3100 steps, ~20–40 ms/step → ~30 min) → ARK3 cold 6 + report →
ARK3 warm 6 (hot bump ARK3 needs up to ~10³ steps per probe at small errors: ~2–3 h) → report final.
Total ≈ 3.5–5 GPU-h; limit 11:55 with requeue + resume (every row / match / record skipped on restart), cap 8 restarts.

## D3. Self-review (5 Nov)
- **Import order (no jax on the login node).** lowq.py imports only hfa at module level (a3c → c3d → s5_run → e31ctx,
  no jax: the same chain the g10 dry run walks). Every jax command imports `nnj` FIRST (identity, rk3; arms / ark3 go
  through hfa.arms / hfa.ark3, whose first statement is `import nnj`). heat_cfl imports jax.numpy lazily inside the
  run (after nnj). C.device() (imports jax) is only called after nnj. lowq_report imports lowq + g10_report + bn_report:
  no jax (test (7); the dry run asserts it again on ORCD with the venv python).
- **The venv python.** `PY=$MAIN/env/bin/python` everywhere, INCLUDING the dry run (the old `python3` fallback of
  g10.slurm is gone: its absence is a STOP); netchk's manifest check also runs on $PY (g10.slurm used python3 there).
- **CRLF / sha stamping.** Worktree checked out with core.autocrlf=false; every gated file is LF. lowq_stamp.py gates
  the reused files by their COMMITTED bytes (git show HEAD:…, REFUSED if the disk copy differs or carries a CR) and
  this study's files by their disk bytes (no CR allowed); after the commit, `lowq_stamp.py --check` compares every gate
  with HEAD. lowq.slurm itself is written with LF (Write tool + checked: 0 CR bytes). deploy.sh ships only committed
  bytes and refuses CR.
- Other checks: window / N combinations reproduce job 27564772's Δt exactly (same rung() path); RK3 matches outside
  match*/; the identity rerun writes into OUT/identity_out (its row never enters the report's runs); OUT refused inside
  a read-only input; the references must reach T or the job stops at stage 1.

## D4. Tests (laptop; ONE python process; numpy toys only) — test_lowq.py: ALL OK
(1) plan = spec Δt; (2) identity judge on the real stored row: self PASS; 1-ulp error, ledger count, non-zero new
counter, option change, new option off default, halves with a fallback → each FAIL; (3) ref on a toy folder (grid,
c_base, own error; T missing → refused); (4) RK3 matches not read as ARK3; (5) report on a toy OUT (flags missing rows /
identity, no crash); (6) patch; (7) no jax. Static: py_compile, bash -n (slurm, stages). Temp dirs removed by the test.

## D5. Commit, deploy, dry run, submit (5 Nov)
- Commit 0ad7ca28 (path-limited, branch lowq-g10-20261105, pushed without force); `lowq_stamp.py --check` against HEAD:
  63 gates ok; committed lowq.slurm has 0 CR bytes; reused gates identical to g10.slurm's.
- deploy.sh --dest s5_trees/0ad7ca28 (socket checked through orcd_safe.sh first): DEPLOY OK 364 files.
- Login-node dry run (DRYRUN=1, venv python): every sha gate ok, main-tree chain 21 ok, both net manifests ok, the
  three references hold c 0 and T, identity row present, plan = spec Δt, import walk PASS (0 unlisted / 0 changed),
  g10 preset loads without jax, lowq + lowq_report import without jax, every stage printed, rc 0.
- squeue: none of our jobs queued -> submitted job 27993364 (lowq_g10; mit_preemptable, L40S, --exclude=node3006,
  11:55:00, requeue + resume). Log: run_lowq/log/lowq_g10.27993364.log.
