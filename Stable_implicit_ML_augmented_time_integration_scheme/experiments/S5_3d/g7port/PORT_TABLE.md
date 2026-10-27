# PORT_TABLE — 3-D NN2 = the 1-D g7 (v3) training, element by element

Spec: `experiments/S5_3d/spec/NN2_3d_g7port_spec.md` v3 + Sanaa's rulings of 27 Oct (LOG.md §10; the full plan: PLAN.md). Branch `g7port-3d` off `2e5c65ee`. Variants: **picard** (target u* − Ĝ(u_k), the v3 target) and **newton**; models n2_v3_3d_<variant> and n2_v3_3d_<variant>_loop1.

**1-D reference = the training commits** (FETCH_NOTES.md): `a6643741` (base data + `n2_v3`), `dae72da6` (loop data with `n2_v3` in the loop), `e26e4d3e` (`n2_v3_loop1`). `train.py`, `data.py` and `models.py` are byte-identical across the three. `features.py` and the 1-D `rhem3.py` differ between them only in cost-ledger lines (`git diff`; filtered diff in LOG.md §2). The 1-D citations below are to `a6643741` files under `HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration/`:
- `F1` = `ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/features.py`
- `M1` = `.../models.py`
- `T1` = `.../train.py`
- `D1` = `.../data.py`
- `R1` = `integrators/sanaa/rhem3.py` at `dae72da6`
- `S1` = `ml/training/splits.py`

The deployed command lines come from FETCH_NOTES: `train N2 n2_v3 --arch dil2t --train train --val val --rate-weight --per-run 6 --kmax 6 --epochs 120 --M 512,1024,2048 --device cuda`, then the same with `--loop` for `n2_v3_loop1`. The manifests agree: cin 9, cout 1, 72 MAC, the 9 channels, the target, and the loss.

**3-D citations** (worktree):
- `F3` = `ml3d/g7/features.py`
- `M3` = `ml3d/g7/models.py`
- `T3` = `ml3d/g7/train.py`
- `D3` = `ml3d/g7/data.py`
- `V3` = `ml3d/g7/validate.py`
- `R3` = `integrators/scheme/rhem3.py`
- `J3` = `experiments/S5_3d/g7port/job/g7port_stages.sh`

**Verdicts:**
- **IDENTICAL**: the same code or rule.
- **DIM**: a declared dimensional change (1-D to 3-D: 3 axes, the 5 conserved fields).
- **RULED-v**: the velocity-channel ruling (spec §2).
- **RULED-x**: another standing ruling, named in the row.
- **RULED** (27 Oct): one of Sanaa's rulings of 27 Oct (data volume by families and time sampling, the separable kernel, the full-Jacobian Newton target, fresh in-loop start with a warm-start switch).
- **VARIANT**: the spec v3 §1b Newton variant. It touches the target only.
- **RULED-v4**: spec v4 §1c (27 Oct evening). It supersedes every row below where they conflict.
- **RULED-b … RULED-f**: Sanaa's rulings of 27 Oct, late: (b) the first-step allowance removed; (c) no root retry; (d) loss weight capped at 1; (e) no stored step equations; (f) sub-step records saved with `parent_dt` and not trained on.

## v4 (spec §1c) — these rows supersede the rows below where they conflict

What the 1-D v3 data lane does with a rejected attempt (a6643741):
- Every new attempt clears the pass buffer (R1:315 at a6643741 = `rhem3.py:315`). The first-step Newton fallback clears it too (`rhem3.py:432`).
- So a superseded or rejected attempt's passes are never recorded. Only the passes of the attempt that is finally accepted are appended, at the end of the step, at the original dt h (`rhem3.py:483-495`). They carry `h`, `t_step`, `ustar` = the accepted state, `npass`, `ustar_res`, `refreshed` and `rate`, but no accepted/rejected flag: everything recorded is accepted.
- A step redone by sub-steps has its passes deleted (`rhem3.py:84-89`: `del prec[np0:]` when `nsubfb` changed).
- The sub-steps themselves (h/16, h/16, h/8, h/4, h/2; `rhem2.py:261-283`) and the ramp start run the one-step member (`rhem2.py:86-170`), which never records passes. There are no sub-step records and no flag for them.
- A step that changes L by a slow-pass refresh inside ONE attempt keeps all its passes (the buffer is not cleared; flag `refreshed`, `rhem3.py:333-335, 392-394`).
- v3's trainer then drops rate ≥ 0.999 (`train.py:64, 78`): the pass-0 placeholder min(1, crate_p) = 1, AND any pass whose measured rate, capped at 1 (`rhem3.py:346`), reached 0.999.

| element | 1-D v3 (a6643741) | 3-D port, v4 (file) | verdict |
|---|---|---|---|
| recording rule | rules = 1-D BASE_OPTS + pass_tight 1e-12; the tight iterates (D1:76-88) | `--data-rule g7` (default): the 3-D g7 scheme's production iterates (`_passes_g7`, D3 `scheme`); `tight` kept as an off switch (D3 `DATA_RULES`) | RULED-v4 |
| which passes are records | the accepted attempt of accepted formula steps (R1:315, 483-495, 84-89) | every attempt of every stored formula step, accepted AND rejected up to its reject (pass 0 included), plus the one-step passes of the ramp and of sub-step fallbacks at their own dt (D3 `Recorder`; R3 `drec.begin/row/end`, `sub_begin/sub_row/sub_end`) | RULED-v4 |
| record flags | none (all accepted) | kind, sub_kind, attempt, accepted, step_fallback, reason, placeholder, ρ, q_Φ (capped/uncapped), q_D, q fed, Lfresh, net_on, g7 pass log; after u*: e_k, q_exact (D3 `_row_out`, `generate_run`) | RULED-v4 |
| u* | the accepted tight state (R1:493) | the root of the record's own step equation by full-Jacobian Newton–Krylov to 1e-12 from the predictor ONLY, with no retry from another start (RULED-c); three-step: R3 `fixed_point_full_nk` (exact Jacobian); one-step: R3 `onestep_full_nk` (central-difference Jacobian); no root ⇒ no target key, has_target 0, counted (D3 `ustar_of`); under `tight` the accepted state of an accepted attempt | RULED-v4 |
| targets | Picard only, in train.py from ustar (T1:68) | both in every record: u* and x_N (D3 `newton_target`); the trainer picks one by `--variant` (T3 `target_of`) | RULED-v4 (VARIANT unchanged) |
| value filter | rate ≥ 0.999 dropped (T1:64, 78) | the explicit placeholder flag (pass 0 before any measured rate); records with no root dropped; the sub-step records are NOT trained on (`--with-substeps` = ablation switch, off) (T3 `keep_record`) | RULED-v4 + RULED-f |
| time sampling | the whole run from t = 0, every step, per_run 6 drawn at load (D1:88, 140-142) | the whole run from t = 0 (no spin-up), every n_dt-th step stored (provisional n_dt = round((N−3)/30), final after the smoke), 18 drawn per run at generation, 6 per time third, by the 1-D rule per third (D3 `draw_thirds`; the unstratified `draw` = D1:140-142 is still tested equal) | RULED-v4 (per-run count: RULED 27 Oct) |
| parameters | the 1-D families and ladders (S1) | 6 Latin-hypercube train + 2 interior val points per family, by dimensionless numbers (KH Pe, TG Pe, slab R, hot bump R; families `design`) | RULED-v4 |
| record sets | per split (D1) | `n2_v3_3d_base/{train,val}` shared by both variants (Job 1); `n2_v3_3d_<variant>_loop1/{train,val}` (Job 2) (D3 `record_set`) | RULED-v4 |
| saved besides records | passes.npz, records.npz, trace.npz, meta (D1:94-104) | `candidates.json.gz` (every candidate's scalars), `steps.json.gz` (the scheme's step records), meta incl. the in-run full-Newton FD check (`fdcheck`); NO step equations (D3 `generate_run`, `fd_one`) | RULED-v4 + RULED-e |
| jobs | one generate / train command each | Job 1 = data only; Job 2 = train both → validate → in-loop data under g7 → in-loop train from a fresh init → validate (J3) | RULED-v4 |
| in-loop init | fresh (T1:153) | fresh (unchanged) | IDENTICAL |
| training load | all records in memory (T1:144-151) | streamed from disk in the same order (D3 `iter_passes`; T3 `train_n2`); identical arrays, less memory | IDENTICAL (implementation) |
| recorded q (`rate`) | pass 0 min(1, crate_p); k > 0 the residual ratio (uncapped) without a net, the secant capped at 1 with one (R1:340-346) | the same definition on the g7 rows (R3 `drec.row`); the q fed to the g7 net saved apart as `q_in`, the uncapped q_Φ as `q_unc`; one-step rows: their own residual ratio, uncapped | IDENTICAL (v4 keeps q > 1 passes: RULED-v4; their weight is capped, next row) |
| record weight | w = max(q, 1e-2) / training mean (T1:152) | w = min(1, max(q, 1e-2)) / training mean (T3 `record_weight`, `train_n2`) | **RULED-d: a ruled departure from v3** (divergent records weigh as q = 1) |
| sub-step dt | — (no sub-step records) | every record carries `h` (its own dt: the sub-step's for one-step records) and `parent_dt` (the run's macro dt) (D3 `Recorder`, `_row_out`) | RULED-f |
| first step of a run | 1-D g7 (HOI rhem3.py:951-956, 712, 934, 946): one attempt from u_P with the rate fallback on; a rate > max(0.98, 2 crate_p) or any reject -> 'first step: corrections did not contract' -> sub-steps; no retry | the same (R3 `_solve_g7(first_est=True)`; counter n_first_step_reject; test g). The 3-D-only first-step allowance of 26 Oct is removed | IDENTICAL (RULED-b) |
| one-step u* / x_N Jacobian | — | central differences of the one-step equation (error ≈ 1e-10; R3 `onestep_full_ops`); the Newton gate counts three-step records only, one-step apart | RULED-v4 (implementation declared) |
| per-field scales s_d, s_u | one field (F1:36) | per field with the 1e-300 floor (F3:78-79); identically-zero fields (slab v, w) give zero or round-off channels; s_d, s_u per field are saved per record and reported (minimum per run), so the smoke shows it | DIM (risk declared; no floor change without a ruling) |
| framework | torch Conv1d / Adam / StepLR | JAX re-implementation, proven equal at d = 1 (step equal, 6-epoch fit ≤ 1e-4 rel, test c) | DIM (framework, declared) |
| init bound | U(±1/√(3·cin)) (Conv1d default) | U(±1/√(9·cin)) (torch Conv2d default of the separable form) | RULED (separable form, 27 Oct); the 1-D reduction holds for trained weights, not for the init |

## Data

| element | 1-D (value, file:line) | 3-D port (value, file:line) | verdict |
|---|---|---|---|
| generating scheme | rHEM3 with BASE_OPTS picard_rate 0.9, stop_bound 'exact', on the 1-D defaults (legacy rules; no rules_v at a6643741) (D1:36, 87-88) | rules '1d' = RULES_1D, the existing 3-D emulation of exactly this lane (R3:202-204; D3 `scheme`) | RULED-x: the options are identical (lane emulation, Sanaa 22 Oct); the shifted solves are MG-GMRES to S5_SOLVE_TOL 1e-12, not exact banded solves (the linear-solver ruling: direct solves are infeasible at 64³). Consequence: u* is the fixed point of the map with 1e-12 solves, the same size as the tight test |
| norm of the rate, stop and tight tests | Euclidean np.linalg.norm (R1 throughout) | the field-weighted norm, weights fixed from u0 (jaxfluids_heat norm_weights; s5_run.Case) | RULED-x (the 3-D field-weighted norm, Sanaa 26 Oct) |
| iterates recorded | every pass of every accepted step (record_passes); a step redone by sub-steps leaves none (D1:76-106; R1 step) | the same: record_passes on rules '1d'; rhem3 deletes a fallback step's rows (R3 `_step_1d`); Spool takes them; only the STORED steps' rows become candidates (ruling 1(b)) | IDENTICAL + RULED (time sampling) |
| convergence | pass_tight 1e-12: passes continue to \|δ\| ≤ 1e-12(1+\|u\|), or 59 passes, or round-off within 1e3·tight (D1:76, 88; R1:352-356, 437-439) | pass_tight = TIGHT = 1e-12 (D3:44); the same tests (R3:1700-1703, 1877-1882) | IDENTICAL |
| u* | the step's final tight iterate (R1 record fill) | the same (`ustar=u`, R3 record_passes fill) | IDENTICAL |
| start, dt, window | start='ramp'; dt = T/Nt constant from t = 0 to T (D1:88-89) | start 'ramp1d' (= the 1-D ramp) at the window start t_dev; dt = W/Nt constant over the window [t_dev, t_dev + W] (D3 `generate_run`); flow families spun up from t = 0 to t_dev by RK3 (families `spin_up`); W, t_dev and the 3 absolute-dt rungs from the family time scale (families `run_plan`; PLAN.md 1.3) | RULED (Sanaa 27 Oct, 1(a)/1(b): the family window and rungs). The RK3 spin-up of the two flow families to their developed start is the implementation of "the stored steps span the developed window" (heat families start at t = 0 as 1-D): **flagged for Sanaa in PLAN.md §4** |
| failed run | any exception: finished False, no passes.npz, no draw (D1:89-94); a rerun regenerates it (deterministic: it fails again) | the same: exception or march status ≠ ok gives no draw (D3:315-321); a drawn failed run is not regenerated on resume | IDENTICAL (resume behaviour: I) |
| sub-step fallback | redo a failing step as one-step sub-steps h/16, h/16, h/8, h/4, h/2 (halved, depth ≤ 4); caught: RuntimeError, ValueError, LinAlgError, FPE (R2 1-D rhem2.py:259-279) | the same sizes and resets (R3 `_step_1d`); a RuntimeError is NOT caught, because on the GPU it is how XLA reports OOM (the no-contraction signal is StepFail instead, R3:818-821) | RULED-x (the 3-D '1d' lane port of 22 Oct, declared there) |
| net in the loop (in-loop data) | `--net n2_v3`: the net on EVERY pass; q = secant (≤1) on k > 0, the last measured secant on pass 0 (1e-3 before any); writes `<split>_loop` (D1:78; R1 dae72da6:383-397) | `--net <oof model>`: the same rule (R3:1782-1800); `<split>_loop` (D3 `generate`) | IDENTICAL |
| rate recorded | pass 0: min(1, crate_p); k > 0: the secant min(·,1) with a net, the residual ratio without (R1:369-377) | the same (R3:1765-1776) | IDENTICAL |
| per-run subsample | per_run 6 among the rows with k ≤ kmax 6, one default_rng(0) walked over runs in sorted (family, label) order, at LOAD time (D1:131-146, 119-129) | the SAME draw mechanism with per_run **24**, among the k ≤ 6 rows of the STORED steps only (every n_dt-th step), at the end of each run on a disk spool, the generator state chained run to run, `_loop` continuing (D3 `draw`, `chain_load`, `Spool.confirm(keep)`) | RULED (Sanaa 27 Oct, 1(b): more records per run, spaced in time; mechanism IDENTICAL: test (c) draw = 1-D load_passes at per_run 6 and 24) |
| splits | train = the training grids of every family; val = interior points of every family; leak-audited (S1:44-90) | 4 families (KH, TG, slab, hot bump), each a 2-level design of 4 train corners + 1 interior val point (families `FAMILIES`, `points`); TG added as a training family; no val point on a test case's physics; the 4 test cases held out | RULED (Sanaa 27 Oct, 1(a)) = the 1-D rule (val interior to every training family) |
| ladders | train families LADDER_A (4..64) and LADDER_B (6..96) grids; val LADDER_ALL (S1:27; D1:50-58) | 3 rungs per point: flows CFL 0.4 / 0.7 / 1.0; slab dt = 0.15 / 0.4 / 1.0 τ; hot bump 0.25 / 0.6 / 1.5 τ (absolute dt in PLAN.md 1.3) | RULED (Sanaa 27 Oct, 1(b): the window and dt from the physical time scale) |
| records | n2_v3: 39,625 train / 1,840 val; n2_v3_loop1: 81,078 / 3,786 (manifests) | ≤ 1,152 train / 288 val per round (60 runs × ≤ 24), loop training ≤ 2,304 / 576 (2.9 % / 15.7 % of v3); the cap is the training memory (≈ 85 GB float32 on a 192-GB node) | RULED (Sanaa 27 Oct, 1(b): per-run count from the memory budget) |
| resolutions | M = 512, 1024, 2048; M < 512 refused (T1:199-200) | 64³ only (families N_GRID, comment cites the scope ruling) | RULED-x (3-D scope: 64³, memory 3d-scope-six-linear-cases) |
| record storage | float64 passes.npz, all keys (D1:94) | float64 r_<i>.npz of the drawn rows: u, u_n, d_k, d_{k-1}, κ, u* [, x_N] + scalars (≈ 54.5 MB, Newton ≈ 65 MB), in `records/n2_v3_3d_<variant>_{base,loop1}/{train,val}/` (D3 `sdir`) | IDENTICAL in content used by training (storage format and the ruled folder naming only) |

## Target and scale

| element | 1-D | 3-D | verdict |
|---|---|---|---|
| target (picard) | y = (u* − u^(k) − dup)/s (T1:68) | `F3.target` = (u* − u − dup)/s per field (F3:95; T3 `target_of`) | IDENTICAL (per field: DIM) |
| target (Newton) | — | y = (x_N − d_k)/s, x_N = (I − dΦ/du(u_k))⁻¹ d_k with the FULL Jacobian of the pass map, L(u) differentiated (R3 `pass_map_full`, `newton_increment_full`; GMRES rtol 1e-12, budget 400) for the drawn records; the frozen-L increment only behind G7_NEWTON_JACOBIAN=frozen (off) | VARIANT (spec v3 §1b) + RULED (Sanaa 27 Oct, ruling 3: full Jacobian); tests: dl off = frozen tangent 1.6e-15, full = central FD of G 7.6e-10, one full step quadratic (slope 2.00) vs frozen linear (0.95) |
| scale | s = max(q, 1e-3)·max\|dup\| (F1:37) | the same, max per field (F3:78-81) | DIM |
| dropped records | q ≥ 0.999; k > kmax; non-finite or float32-overflow (T1:62-69) | the same (T3:70-103). Newton only: x_N not at 1e-12 is dropped and counted (the target builder) | IDENTICAL (+ VARIANT line) |

## q: which q feeds each use (Sanaa's question, 27 Oct)

**In v3 training, all three uses read the SAME number: the record's `rate`** (a6643741 T1:63 `q = float(r['rate'])`). That number is the scheme's ONLINE estimate, recorded at the pass. It is NEVER the exact q computed from u*. The 3-D port reads the same field, made by the same rule.

| use | v3 (commit:file:line) | 3-D port (file:line) | verdict |
|---|---|---|---|
| source of q in training | `q = float(r['rate'])` (a6643741 T1:63, = e26e4d3e) | `q = float(r['rate'])` (T3:79) | IDENTICAL |
| log10 q input channel | `rate=q` into pass_channels (T1:67), then `np.log10(q)` with q = max(rate, 1e-3) (a6643741 F1:37, 40) | `rate=q` (T3:85), then F3:80 and F3 `raw_consts` np.log10(q) | IDENTICAL |
| scale s = max(q, 1e-3)·max\|dup\| | the same q (F1:37) | the same (F3:80-81) | IDENTICAL |
| loss weight max(q, 1e-2) | `W = np.maximum(Q, 1e-2)` with Q = the same q (T1:70, 152) | min(1, max(q, 1e-2)) (T3 `record_weight`) | RULED-d (superseded: see the v4 section) |
| what `rate` is, base data (no net) | pass 0: min(1, crate_p), the carried rate; pass k > 0: \|d_k\|/\|d_{k−1}\| (the Picard residual ratio, uncapped; = the Φ-secant for a pure Picard update) (a6643741 R1:340, recorded at R1:350) | the same (R3:1771, recorded at R3:1780) | IDENTICAL |
| what `rate` is, loop data (v3 net in the loop) | pass 0: min(1, crate_p); k > 0: the Φ-secant \|d_k − d_{k−1} + δ_{k−1}\|/\|δ_{k−1}\|, capped at 1 (dae72da6 R1:369, 375, recorded at 381) | the same (R3:1771-1776, 1780) | IDENTICAL |
| q fed to the net while the loop data are made | k > 0: the same secant; pass 0: the last measured secant `_q_meas` (1e-3 before any), NOT the recorded min(1, crate_p) (dae72da6 R1:390) | the same (R3:1805: k > 0 rate, pass 0 `q_meas`, 1e-3 before any) | IDENTICAL (the v3 pass-0 mismatch between the q the trainer uses and the q the net was fed is kept on purpose: 1-D parity) |
| exact q from u* | not used anywhere in v3 training | not used (the old 3-D job's exact q₁ in the data is NOT carried over) | IDENTICAL |
| gate q_Φ > 0.2 | online secant, g7 scheme only (not in the data lane) | the existing 3-D g7 rule (R3 `_passes_g7`); not used by this job | outside the job |

## Inputs (23 channels = the 1-D 9, per field / per axis)

| channel | 1-D (F1:36-43) | 3-D (F3:72-92) | verdict |
|---|---|---|---|
| dup/sd | 1 | 5 (per field) | DIM |
| dup_prev/sd (0 on pass 0) | 1 | 5 | DIM |
| (u − u_n)/su | 1 | 5 | DIM |
| κ/(max κ + 1e-300) | the diffusivity at the iterate | κ(T)/(ρc_v), the diffusivity of L (Fields.kappa) | DIM (analogue) |
| velocity | \|vel\|/(vmax + 1e-300); vel is the PRESCRIBED face velocity (F6 only). It is zero for F1-F4, where the C constant sits at log10(1e-12) | a_i/(max a_i + 1e-300), a_i = \|v_i\| + c from the iterate, i = x, y, z (never zero) | RULED-v (its statistics are not comparable with 1-D) |
| const log10 h | ✓ | ✓ (np.log10) | IDENTICAL |
| const log10 σ | log10(4h max κ/dx² + 1e-300) | log10(Σ_d 4h max κ/dx_d² + 1e-300) | DIM (bit-equal at dy = dz = ∞, test (b)) |
| const log10 C | log10(vmax·h/dx + 1e-12) | log10(h·max_cells Σ_i a_i/dx_i + 1e-12) | RULED-v (bit-equal at dy = dz = ∞, test (b)) |
| const log10 q | log10 max(rate, 1e-3) (uncapped) | the same | IDENTICAL |
| how constants enter | 4 constant channels, standardised by the manifest (mu, sd); else ÷(3, 5, 3, 3) (F1:41, 43) | the same (F3:87, 90-91) | IDENTICAL |
| standardisation constants | mean / std + 1e-12 over the training records (k ≤ kmax, q < 0.999) (T1:74-85) | the same (T3:106-121) | IDENTICAL |
| float32 cast | float64 build, `_cast32` (T1:33-37, 68) | the same (T3:31-37, 92-94) | IDENTICAL |

## Network

| element | 1-D | 3-D | verdict |
|---|---|---|---|
| architecture | dil2t: [(2,1), (2,4), (cout,8)] (M1:18) | the same list (M3:27) | IDENTICAL |
| layer | Conv1d(k 3, dilation d, circular padding d) (M1:25) | the SEPARABLE 3-D form: per layer the sum of three width-3 kernels, one along each axis (dilation d, circular padding d along its own axis), one bias (M3 `forward`, form 'sep') | RULED (Sanaa 27 Oct, ruling 2) + DIM; 1-D reduction both directions with the deployed n2_v3 weights 3.1e-7 (test (a)) |
| activation | tanh except the last layer (M1:28-30) | the same (M3:69) | IDENTICAL |
| cin, cout | 9, 1 | 23, 5 | DIM |
| MAC per cell | Σ cin·cout·3 = 72 (M1:32) | Σ cin·cout·9 = 540; 549 parameters (M3 `macs_per_point`) | RULED + DIM |
| init | torch default: U(±1/√fan_in) weight and bias, drawn after torch.manual_seed(0) (T1:46-50, 153) | the SAME torch draw: torch.manual_seed(0), then per layer the nn.Conv2d(c, co, 3) defaults (weight (co, c, 3 axes, 3 taps), fan_in = 9 c, and bias), made once by torch into `ml3d/g7/init_dil2t_sep_c23_o5_seed0.npz` (sha256 checked at load) | IDENTICAL rule and stream (bit for bit to a fresh torch draw: test_a_torch_init_file) |
| precision | float32 net, float64 in/out, TF32 off (M1:36; T1:51) | float32, lax.Precision.HIGHEST (M3:67, 90-101) | IDENTICAL |

## Training

| element | 1-D | 3-D | verdict |
|---|---|---|---|
| loss | mean over cells of w(net − y)² per batch (T1:118-119) | the same (T3 `fit.loss_fn`) | IDENTICAL |
| record weight | w = max(q, 1e-2), normalised by the TRAINING mean; val by the same mean (T1:152) | min(1, max(q, 1e-2)), same normalisation (T3 `record_weight`) | RULED-d (a ruled departure from v3) |
| optimizer | torch Adam, lr 2e-3, weight_decay 1e-6 (coupled), betas (0.9, 0.999), eps 1e-8 (T1:93, 101) | torch Adam rewritten op for op (T3:137-162, 165) | IDENTICAL (test (c): one step equal to rel 8e-8) |
| schedule | StepLR(step_size = max(epochs//3, 1), gamma 0.3), stepped per epoch (T1:102, 120) | the same, chained (T3:196, 257-258) | IDENTICAL |
| batch | 32 (T1:93) | 32 (T3:165) | IDENTICAL |
| epochs | 120 (deployed CLI) | 120 (J3 stage 2/5) | IDENTICAL |
| patience | 40 epochs; improvement iff val < best − 1e-12 (T1:93, 121-124) | the same (T3:262-268) | IDENTICAL |
| batching | group by grid size; numpy default_rng(seed) permutation per group per epoch; short last batch (T1:87-91, 100, 115-118) | the same (T3:124-133, 246-256) | IDENTICAL |
| selection | best validation weighted mse, state restored (T1:103-112, 121, 127) | the same (T3:218-230, 262-264, 279-281) | IDENTICAL (test (c): the 6-epoch history and weights equal to 2e-7) |
| validation set | val (+ val_loop with --loop), weighted as train (T1:143-152) | the same (T3:349-371) | IDENTICAL |
| band table | EV by q band and by M (T1:129-140) | the same, by N (T3:298-316) | IDENTICAL |
| seed | 0 (deployed) | 0 | IDENTICAL |
| resume | none (one job) | per-epoch state, bit-equal to uninterrupted (T3 `fit` state_path; `test_c_resume_is_uninterrupted`) | RULED-x (spec §4.4: resumable after preemption; no numerical effect) |
| device | torch CUDA (A6000) | JAX GPU (L40S), deterministic XLA ops | IDENTICAL in arithmetic (float32, no TF32) |

## In-loop round and ordering

| element | 1-D | 3-D | verdict |
|---|---|---|---|
| order | data(train, val) → train n2_v3 → data(train, val, --net n2_v3) → train n2_v3_loop1 --loop (FETCH_NOTES chain jobs 1903651-1903670) | J3 stages 1 → 2 → 4 → 5; the loop data refuse without the complete, same-variant out-of-loop model; the loop training refuses unless every _loop run was made with exactly its weights (sha) (D3 `generate`, `generate_run`; T3 `require_after`) | IDENTICAL (+ enforced, test (d)) |
| loop training data | train + train_loop; val + val_loop (T1:143-144) | the same (T3:349-350) | IDENTICAL |
| loop net init | a FRESH init, seed 0 (T1:153; the out-of-loop net enters only through the loop records it made) | the same (T3 `train_n2`); a warm-start switch `--warm-start DIR` exists, OFF, and the off path is the unchanged code | IDENTICAL + RULED (Sanaa 27 Oct, ruling 4: fresh for this campaign, warm-start prepared, off) |
| validation | the band table on val + val_loop in the manifest | the same, plus V3: per (split, case, dt, pass k) a-priori tables, the out-of-loop net also on val_loop | IDENTICAL + reporting (rule 18) |
| stage gates | — | data check, model check (complete, beats the zero net), a-priori gate; a failed gate STOPS the job (J3) | RULED-x (spec §4.4) |

## Not ported, or outside the job

- The scheme's eval arms (g7 rules, gate q_Φ > 0.2) are outside this job. `R3 _nn2_corr` has the g7-net dispatch so that the trained nets can be evaluated later.
- Cost accounting: the existing charging of bookkeeping norms and dots in 3-D is unchanged. This is a known deviation, listed as an open item (spec §5).
