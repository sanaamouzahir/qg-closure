# g7port LOG: the 3-D NN2 = the 1-D v3 (g7) training

Spec: `experiments/S5_3d/spec/NN2_3d_g7port_spec.md`. v1 → v2 → v3 arrived during the work; v3 §1b binds.

Code: branch `g7port-3d` off `2e5c65ee`, a worktree in the scratchpad. Laptop junction `C:\Users\mouza\AppData\Local\Temp\g7p`, because Windows path length breaks python on the long worktree path.

## 1. What is being ported (the code is the truth)

- **The 1-D reference is the training commits, not HOI head** (FETCH_NOTES.md):
  - `a6643741`: base data and the `n2_v3` training;
  - `dae72da6`: the in-loop data, with `n2_v3` in the loop;
  - `e26e4d3e`: `n2_v3_loop1`.
- Extracted with `git show` to `<scratchpad>/ref1d/<commit>/`.
- `train.py`, `data.py` and `models.py` are byte-identical across the three commits. `features.py` differs only in the ledger `_V(...)` lines.
- The 1-D `rhem3.py` between a6643741 and dae72da6, after removing the `_V` / `LG` lines, differs only in cost-ledger structure: an extra G_ wrapper, comments, guard formatting. There is no numerical change.
- HOI head `train.py` equals a6643741. Head `data.py` adds only `rules_v=DATA_GEN_RULES_V` (= legacy, the a6643741 behaviour).
- Deployed command lines (FETCH_NOTES): `train N2 n2_v3 --arch dil2t --train train --val val --rate-weight --per-run 6 --kmax 6 --epochs 120 --M 512,1024,2048 --device cuda`; `n2_v3_loop1` = the same plus `--loop`.
- The manifests do not record lr, batch, optimizer, schedule or patience. They come from train.py at the commit: Adam lr 2e-3 with wd 1e-6 (coupled), StepLR(epochs//3, 0.3), batch 32, patience 40 (T1:93, 101-102). The code defaults equal the CLI. **No conflict between the deployed manifest and the code defaults was found.**
- Naming (Sanaa, 27 Oct): the 3-D nets are `n2_v3_<variant>` (= v3, out of loop) and `n2_v3_<variant>_loop1` (= v3 in loop). There are 2 variants:
  - `exact`, the Picard target u* − Ĝ(u_k);
  - `newton`, the target (I − Φ′)⁻¹Φ′d_k.
  - That makes 4 trainings, in 2 GPU jobs.

## 2. Declared 3-D form of the net (spec §2)

- **Choice: the literal `nn.Conv1d → nn.Conv3d` swap.**
  - The kernel is 3×3×3, with dilation d and circular padding d on every axis.
  - dil2t stays as it is: (2, d1), (2, d4), (5, d8), with tanh between the layers.
  - The receptive field is 27 cells per axis, the 1-D reach.
- **Reduction to 1-D.** On a field constant in y and z, the 3-D net IS a 1-D dil2t net whose kernel is the 3-D kernel summed over its y, z taps. This holds both ways:
  - test (a): the deployed `n2_v3` weights embedded on the y = z = centre line reproduce the torch 1-D output to 2.6e-7 relative (float32);
  - a random 3-D net, collapsed, matches torch to 2.8e-7.
- **Rejected alternative: the axis-separable sum of three 1-D kernels.** It also reduces to a 1-D net and costs 3× fewer MAC: 540 against 1620 per cell at cin 23, cout 5. It is not the literal swap. Open question Q3.
- **Channels: 23 = the 1-D 9, per field / per axis**, in this order:
  - dup/sd (5), dup_prev/sd (5), (u − u_n)/su (5), κ/max (1);
  - a_i/max a_i (3, RULED);
  - 4 constants: log10 h; log10 Σ_d 4h max κ/dx_d²; log10(h max Σ_i a_i/dx_i); log10 q.
  - Standardisation and the constant channels are as in 1-D, with no FiLM.
- cout 5 (one per conserved field). MAC 1620 per cell; 1629 parameters.
- **Init: torch's own draw.** torch.manual_seed(0), then nn.Conv3d defaults, exactly as the 1-D trainer draws. It was made once on the laptop (torch 2.13) into `ml3d/g7/init_dil2t_c23_o5_d3_seed0.npz` (sha256 78077e3c…, checked at load and sha-gated in the job). The numpy-drawn rule remains only as the fallback for other shapes (tests). This fixes review X1.
- **Precision.** float32 with lax.Precision.HIGHEST, i.e. no TF32, as 1-D T1:51.

## 3. Design decisions with rulings (see PORT_TABLE for file:line)

- **Data lane.** The existing 3-D rules '1d' (RULES_1D) emulate the 1-D data lane exactly: legacy rules, picard_rate 0.9, the exact stop bound, L at the iterate, the slow-pass refresh, no Newton, the sub-step fallback, the ramp start.
  - It is run with record_passes, pass_tight 1e-12 and S5_SOLVE_TOL 1e-12. The linear solver is MG-GMRES, not banded direct: the linear-solver ruling.
  - The only scheme edit: the g7-net dispatch in `_passes` (data lane) and in `_nn2_corr` (g7 arm, for later evaluation). The existing nets and paths are untouched.
- **Per-run draw.** 1-D draws 6 of the k ≤ 6 rows per run at LOAD time, with one default_rng(0) walked over the sorted runs. At 64³ one run's every pass is ~10 GB.
  - So the SAME draw is made at the end of each run, on a float64 disk spool, with the generator state chained run to run (`_chain.json`).
  - `_loop` continues from the base split's final state, exactly like 1-D `load_passes('train,train_loop')`.
  - Proven equal to the 1-D load_passes, executed on the same k columns (test (c)).
  - The chain refuses any run out of the 1-D order.
- **Newton target (v3 §1b).**
  - x_N = (I − Φ′(u_k))⁻¹ d_k comes from `rhem3.newton_increment`: L at u_k, the W-form tangent, GMRES with rtol 1e-12 and a 400-vector Krylov budget, inert elsewhere on the '1d' lane.
  - It is computed AFTER the draw, for the drawn rows only, from the stored float64 step history, so it gives the same result as an in-run solve.
  - The data gate STOPS the job if more than 10 % of the drawn records lack a converged x_N. There is no looser tolerance.
  - The recomputed d is checked against the stored dup: 0.0 on the toy.
- **Case split.** train HOT_64, KHm_64, SLABprm_64; val TGVm_64; the four test cases held out. This is Sanaa's 25 Oct Step 5 split.
- **Ladders.** Nt ∈ LADDER_A ∪ LADDER_B = (4, 6, 8, 12, 16, 24, 32, 48, 64, 96) per case over the case window. The 1-D training families carry both ladders; there is one 3-D physics point per family.
- **In-loop round = the 1-D code.**
  - The loop data are made with the trained out-of-loop net of the same variant on every pass.
  - The loop net is trained from a FRESH init (seed 0) on train + train_loop and validated on val + val_loop (T1:143-153).
  - "In-loop starts from the trained out-of-loop net" is met by the loop data. A warm start would deviate from v3 (Q1).
- **Gates (spec §4.4).**
  - data check: every run drawn in order, the records finite, the Newton convergence share;
  - model check: complete, loadable, the right variant and round, best_val < the zero-net value of the same functional;
  - a-priori gate: the table complete and finite, and the net beats the zero net.
  - A failed gate STOPS the job.

## 4. Checks run (laptop CPU; jax 0.11.2 venv u1venv; torch 2.13 for the 1-D side)

The 1-D side runs the HOI functions themselves. Before use, their source text is asserted to occur verbatim in the a6643741 files (the ledger line excepted). Test file: `ml3d/g7/tests/test_g7port.py` (+ `ref1d_torch.py`).

| test | what | result |
|---|---|---|
| (a) `test_a_reduction_deployed_n2v3` | deployed n2_v3 weights: the 3-D net (y, z constant) vs the torch 1-D net; the d = 1 instance vs torch | max rel 2.6e-7 / 3.1e-7 (float32), PASS |
| (a) `test_a_reduction_collapse` | a random 3-D net, collapsed over its y, z taps, vs torch 1-D | 2.8e-7, PASS |
| (a) `test_a_init_distribution` | the torch init bounds; MAC 1620 | PASS |
| (a) `test_a_torch_init_file` | the production init file = a fresh torch.manual_seed(0) + nn.Conv3d draw | bit for bit, PASS |
| (b) `test_b_builder_equals_1d` | the 3-D builder on a 1-D-embedded gas state (dy = dz = ∞), all 5 fields: every channel, s, the target, the _consts_n2 row, the float32 casts | **bit for bit**, PASS |
| (b) `test_b_newton_identity` | (I−Φ′)⁻¹Φ′d = (I−Φ′)⁻¹d − d; the builder's target_of; an unconverged x_N is dropped | 1e-12, PASS |
| (b) `test_b_newton_increment_toy` | rhem3.newton_increment on a 4³ toy vs a dense A⁻¹(I − A)d | GMRES rel 9e-13; target rel 3e-11, PASS |
| (c) `test_c_one_step_and_fit_equal_1d` | one step vs torch: loss, gradient, Adam update; a 6-epoch fit (StepLR drops at 2 and 4, a short last batch, patience 3): history and final weights | loss 2.1e-7, grad 5.0e-7, update 7.9e-8, history 1.8e-7, weights 8.2e-8, PASS |
| (c) `test_c_resume_is_uninterrupted` | preempted after epoch 2 and resumed = uninterrupted | bit for bit, PASS |
| (c) `test_c_draw_equals_1d_load_passes` | the data-lane draw vs the 1-D load_passes on 12 fake runs (train; train,train_loop; one failed run) | identical, PASS |
| (d) `test_d_order_and_toy_wiring` | refusals: loop data with no net; the loop chain before the base; a run out of order; --net on a base split; loop training with no --after, an untrained --after, or before the loop data; an exact net in a Newton loop. Then a 4³ toy chain: data → train → validate → loop data (net in the loop) → loop train. The Newton variant's records equal the exact variant's (+ x_N, d recompute 0.0) | PASS (toy = wiring only, no number reported) |
| job scripts | `bash -n` all three; no python heredocs (grep: 0); `g7_stamp.py --check` (22 sha gates, no CR bytes); DRYRUN=1 of both slurm files: 15 RUN lines, the stage order, the deployed CLI arguments | PASS |

**Full suite, final code:** `11 passed in 192 s` (`<scratchpad>/test_all2.log`).

**Not testable on the laptop.** `data.make_case` on the real E31 contexts cannot be built here: the experiments tree is sparse and `e26_gpu` needs `e19_gpu`. It follows nnj's proven path (`s5_run.Case` + `Fields.from_context`, refs=False as the stability probe). A 30-min CPU smoke job is prepared and NOT submitted (`job/g7port_smoke_cpu.slurm` → `ml3d/g7/smoke.py`): it builds each case context, the data-lane scheme and the 23-channel builder on u0. The toy run of smoke.py passes.

## 5. Lessons (lessons.yaml) checked

- **L002 (units).** s comes from the one builder and is stored nowhere; the trainer and the scheme both call `features.pass_channels`.
- **L004 (target by reuse).** validate.py rebuilds nothing: it calls the trainer's `load_passes` and `build_n2` per record.
- **L008 (independent asserts).**
  - The Newton d recompute is checked against the stored dup.
  - The 1-D functions are proven against the commit files, not against themselves.
  - The draw test runs the 1-D code.
- **L014 (comments are claims).** Every "1-D line N" citation was checked against the extracted commit files.
- **L017 (provenance).** sha gates on 22 files; no heredoc payloads; every stage is a module CLI.
- **Flag, not a violation: the norm-rewards-damping lesson.** The gates compare against the zero net, and validate reports ε together with its amplitude a.

## 6. Triple check (spec §4.5)

**(i) The builder's tests: PASS.** 11 of 11 (section 4).

**(ii) Fresh-context line-by-line review.** A general-purpose subagent that did not write the code compared every 1-D training, data and in-loop function with its 3-D twin.
- First verdict: FAIL on one X.
  - **X1: the init was drawn by numpy, not torch.** FIXED: the torch-drawn init file, plus test_a_torch_init_file.
- Every other non-identical line was classed D, V, N or I.
- It confirmed, independently:
  - the draw equals 1-D load_passes;
  - Adam and StepLR equal torch;
  - every hyperparameter equals the deployed CLI;
  - the 1-D in-loop net is a FRESH init (T1:153);
  - the pass-0 q mismatch is inherited from 1-D.
- Its "suspicious" list and the action on each:
  - the d-recompute check was not gated → FIXED (D_RECOMPUTE_TOL 1e-10 in the data gate);
  - the Newton target uses Φ′ with L frozen → open Q4;
  - up to 10 % of Newton records can drop → recorded; the gate STOPs above 10 %;
  - the training set is ~200× smaller → open Q2;
  - the ladders → open Q2;
  - iterative solves → the ruling;
  - the 3-D velocity is never zero → noted.
- **After the fix: no X remains → PASS.**

**(iii) A second fresh-context reviewer rebuilt PORT_TABLE from the code alone** (instructed not to open PORT_TABLE / LOG / HANDOFF / COMPARE). Its rows were compared with mine.
- Agreement on every IDENTICAL / DIM / RULED / VARIANT row: data recording, tight tolerance, draw, start, targets, scale, every channel, constants and standardisation, net, activations, precision, loss, weight, validation functional, optimizer, schedule, batch, epochs, patience, selection, in-loop data, net in the loop, loop training data, fresh init, ordering.
- Disagreements (STOP → resolved before handoff):
  1. scheme options: mine said IDENTICAL, theirs DIFFERENT (MG-GMRES vs exact banded). **Resolved:** my row is now RULED-x (the linear-solver ruling), with the consequence stated.
  2. the norm (field-weighted): missing in mine. **Resolved:** row added, RULED-x (Sanaa 26 Oct).
  3. init: they said DIFFERENT. **Resolved by the code fix:** IDENTICAL, bit for bit.
  4. cases / families: mine RULED-x, theirs DIFFERENT. **Resolved:** RULED for the case list (25 Oct); the 1-D "interior point of every family" val rule is marked **OPEN Q2**.
  5. ladders: mine DIM, theirs DIFFERENT. **Resolved: theirs is right** (it is not dimensional) → **OPEN Q2**.
  6. records count: missing in mine. **Resolved:** row added → **OPEN Q2**.
  7. gates / validation added: theirs DIFFERENT (added), mine RULED-x (spec §4.4). Same fact; the spec mandates them.
  8. velocity: they noted the 1-D vel is zero for F1-F4. Added to my row.
  9. failed-run resume: an infrastructure note, added.
- After these edits the two tables agree on every fact. The rows that remain OPEN need Sanaa's ruling, not code. **PASS, with the OPEN rows listed for Sanaa.**

## 7. q (Sanaa's question, 27 Oct)

All three training uses read the record's `rate`, the scheme's ONLINE estimate (a6643741 T1:63, 67, 152; F1:37, 40). The exact q from u* is never used.
- `rate` at pass 0 = min(1, crate_p).
- `rate` at k > 0:
  - base data: the residual ratio |d_k|/|d_{k−1}|, uncapped (R1:340);
  - loop data: the Φ-secant, capped at 1 (dae72da6 R1:375).
- The port is identical (T3:79, 85, 368; R3:1771-1780).
- The old 3-D job's exact q₁ is not carried over. Details: PORT_TABLE "q" section.

## 8. Job chain and cost estimate (not submitted)

There are two jobs: `job/g7port_exact.slurm` and `job/g7port_newton.slurm`. Each is ONE sbatch: mit_preemptable, L40S, 24 h, requeue, exclude node3006, 23 sha gates. Each runs six gated stages (`g7port_stages.sh`), and every stage resumes by itself.

| stage | content | estimate (GPU-h, one variant) |
|---|---|---|
| 1 data_oof | 40 runs (3 train cases × 10 rungs + TGVm × 10); Σ Nt = 310 steps per case → 1,240 steps; ~20 tight passes per step at ~0.3 s (KHr eval: 157 passes in 50 s), hot bump ~1 s per pass, plus sub-step fallbacks on the coarse rungs and the spool I/O | 4-6 |
| 2 train_oof | ~180 train / 60 val records × 120 epochs at 1,620 MAC per cell | 0.2-0.5 |
| 3 val_oof | a-priori on val + train | < 0.2 |
| 4 data_loop | as stage 1, with the net on every pass | 4-7 |
| 5 train_loop | ~2× the records | 0.3-0.8 |
| 6 val_loop | | < 0.3 |
| **exact total** | | **9-15** |
| Newton extra | x_N for the ~480 drawn records over both rounds: GMRES ≤ 400 tangent applications, typically 20-60 × ~0.5 s | +2-6 (worst case more; a run is the resume unit) |
| **newton total** | | **12-20** |

- Disk: the per-run spool is ≤ ~17 GB float64 at the largest rung, deleted after the draw. The kept records are ~55 MB each.
- RAM: ≤ ~30 GB in training (192 GB requested).
- ORCD 5-job cap: 2 jobs, plus the optional CPU smoke.

## 9. Open questions for Sanaa

- **Q1. In-loop start.** v3's in-loop round trains `n2_v3_loop1` from a FRESH init. The out-of-loop net enters only through the loop data it made in the loop. The port does the same. Spec §1/§1b's "starts from the trained out-of-loop net" is satisfied in that sense. A warm start would NOT be v3. Both reviewers flagged this.
- **Q2. Data volume and split** (the OPEN rows). Verbatim per_run 6 on 3 train cases × 10 rungs gives ≤ 180 train / 60 val records, against 39,625 / 1,840 for n2_v3. TGVm (val) is not a family of any train case; the 1-D val rule is "interior points of every training family". Each 3-D case carries both ladders. Options:
  - more physics points per family (new E31 variant contexts);
  - accept as is.
  - The per_run rule itself stays v3.
- **Q3. 3-D kernel form.** The full 3×3×3 cube (the literal Conv1d → Conv3d) costs 1,620 MAC per cell. The axis-separable form also reduces exactly to 1-D and costs 540. The port uses the cube.
- **Q4. The Newton target's Φ′.** `newton_increment` differentiates the pass map with L frozen at u_k: the pass's own map, as the Neumann series of the 1-D docstring. The exact target's u* is the fixed point of Φ_{L(u)}(u). Should Φ′ include dL/du?
- **Q5. Cost accounting.** The existing 3-D charging of bookkeeping norms and dots is unchanged (spec §5). It is a known deviation, and this job is not affected.
- **Q6. Verify before the GPU jobs.** The real-context entry points are untested on the laptop. Submit the 30-min CPU smoke (`g7port_smoke_cpu.slurm`) first; the partition name `mit_normal` should be checked.

---

## 10. Round 2: Sanaa's rulings of 27 Oct (this section supersedes the open questions Q1–Q4 and Q6 of section 9)

The full job plan, with every case, parameter, dt, record count, disk and GPU-hour figure, is `PLAN.md`. Sanaa approves it before ANY ORCD submission, the CPU smoke included.

### Rulings and their implementation
1. **Data volume: both.**
   - (a) **Families** (`ml3d/g7/families.py`): Kelvin–Helmholtz (ΔU, a, κ₀), Taylor–Green (V₀, κ₀, a new training family), slab (Ts, w, κ₀) and hot bump (A, σ, κ₀).
     - Train = the 4 corners of a 2-level design; val = 1 interior point, off every test case's physics.
     - Each point's case JSON is the validated P3/P1 setup with only the initial condition and κ₀ changed. At the base parameters the P3 strings reproduce the stored JSON exactly (test).
     - Built at 64³ by the S5 ctx16 builder. Flow families are spun up by RK3 to t_dev; the spun-up state is cached and shared by the in-loop round.
   - (b) **Time sampling.** Records are kept only every n_dt-th step: n_dt = round((W/12)/dt), about 12 stored steps per run. At a stored step every pass k ≤ 6 is a candidate; 24 are drawn per run (v3: 6).
     - The draw mechanism is v3's (test: equal to v3's loader at 6 and at 24).
     - Window: KH 0.5 τ from 0.3 τ (τ = L/ΔU); TG 1 τ from 0.66 τ (τ = 1/(2πV₀)); slab 12 τ_d (τ_d = w²/χ_max); hot bump 10 τ_d (τ_d = σ²/χ_max).
     - Three absolute-dt rungs per point: flows CFL 0.4 / 0.7 / 1.0; slab 0.15 / 0.4 / 1.0 τ_d; hot bump 0.25 / 0.6 / 1.5 τ_d.
     - Totals per round: ≤ 1,152 train / 288 val records (v3: 39,625 / 1,840); the loop round doubles them.
     - The memory budget sets 24: loop training holds ≈ 85 GB in float32; `_groups(consume=True)` keeps one copy.
2. **Kernel: the axis-separable form** (sum of three width-3 kernels, 540 MAC, 549 parameters) is the production form.
   - Init: torch.manual_seed(0) with the nn.Conv2d(c, co, 3) defaults per layer, drawn by torch into `init_dil2t_sep_c23_o5_seed0.npz` (sha 4528f34f…).
   - The 1-D reduction with the deployed n2_v3 weights: 3.1e-7 (float32). The full cube remains selectable, not used.
3. **Newton target: the FULL Jacobian at u_k** (`rhem3.pass_map_full` / `newton_increment_full`).
   - The pass map Φ_{L(u)}(u) is evaluated as hist_ops' G, and differentiated in forward ("dual") arithmetic:
     - each L application L a becomes L a' + dL[v] a, with dL[v] w = the JVP of the exact heat Jacobian (Prob3D `_jG`, toy `_jH`) in u;
     - each pole solve w = (I − g h L)⁻¹ y becomes w' = (I − g h L)⁻¹(y' + g h dL[v] w);
     - f' = J v and (J f)' = H[v, f] + J J v, with f_t = 0 asserted (autonomous).
   - Frozen-L remains behind G7_NEWTON_JACOBIAN=frozen (off).
   - Tests:
     - with dL off it equals the frozen tangent (1.6e-15);
     - it equals the central difference of G with L re-formed at every point (7.6e-10);
     - one full Newton step has error slope 2.00 towards u*, the frozen step 0.95;
     - on a real JAX-Fluids Taylor–Green point at 8³ the full target converges to 1e-12 (the d recompute is exact).
   - Cost: on the 4³ toy one full application costs 0.93× a frozen one. On 64³ it is ≈ 1.3–1.6× (estimate: more dL applications, the same number of solves).
   - The data gate also enforces the d-recompute check (≤ 1e-10).
4. **In-loop start: fresh, as v3.** The `--warm-start DIR` switch is OFF by default and leaves the code path unchanged when off.
5. **CPU smoke** (`g7port_smoke_cpu.slurm`; partition mit_normal, confirmed: 135 CPU slurm files of this tree use it).
   - The real data step with the new sampling, on the four val points at 64³, rung 1, Newton variant, under the smoke caps.
   - Handed to the launcher; it is submitted only after PLAN.md is approved.
6. **Naming.**
   - Records: `records/n2_v3_3d_<variant>_base/{train,val}` and `records/n2_v3_3d_<variant>_loop1/{train,val}`.
   - Models: `n2_v3_3d_<variant>[_loop1]`.
   - Variants: `picard` (= the spec's "exact", target u* − Ĝ(u_k)) and `newton`.
7. **Job mechanics.** The jobs self-requeue 15 min before the 24-h limit (`--signal=B:USR1@900` + a trap); payloads run in the background so the signal is handled at once. 36 sha gates.

### Checks, round 2 (laptop CPU)
- `ml3d/g7/tests/test_g7port.py`: **16 passed** (`<scratchpad>/test_all4.log`).
  - New: separable reduction with the deployed weights and collapse; separable torch init; full-Jacobian operator vs the frozen tangent and FD; quadratic convergence; cost probe; families reproduce P3 with interior val points; the real family point end to end at 8³ (Newton, full Jacobian).
  - Updated: the toy wiring (time sampling with n_dt = 2, rung labels, record folders, warm-start switch); the draw test at 6 and 24.
- Job scripts: `bash -n` OK for all four; no heredocs; `g7_stamp.py --check` OK (36 gates); DRYRUN=1 of both jobs gives 47 RUN lines each, the six stages in order, per_run 24.
- Triple check, round 2: section 11.

## 11. Triple check, round 2 (on everything that changed)

**(i) The builder's tests: 16 / 16 PASS** (section 10; rerun after the fixes below, result in section 12).

**(ii) Fresh-context line-by-line review.** The reviewer did not write the code. It numerically re-verified:
- the separable init equals the torch draw bit for bit;
- the separable forward matches numpy to 1.7e-7;
- the 1-D reduction to 8e-8, exact with K_y = K_z = 0;
- the d=1 path matches torch Conv1d to 9e-8;
- 540 MAC and 549 parameters;
- pass_map_full is the exact directional derivative: every Horner stage, the r(L) terms, both poles, the complex pair, the signs;
- the time-sampled spool keeps the accepted-steps-only semantics, and the draw is v3's;
- every hyperparameter equals v3's, and q has one source in all three uses.

Its findings and the fixes:
- **X1 (medium, Newton only).** The 1-D retry with L(u_n) (rhem3 `_solve_from`, inherited from v3) produces a pass-0 row whose d_k is not the pass map at u_k (Lfresh = 0). Its Newton target does not exist, and its d recompute would trip the gate and STOP the job.
  - **FIXED:** `data.newton_target` drops such a row and counts it (newton_L_not_at_iterate). The draw is unchanged, so the Picard and Newton records stay identical; Picard keeps the row (v3 semantics). The 10 % gate counts it with the unconverged ones.
- **X2 (docs).** data.py:7 said stop_bound 'picard' (a rename slip) → 'exact'. features.py cited spec v2 → v3 + rulings. FIXED. The pre-existing RULES_1D comment "1e-10" is unchanged; the job sets 1e-12 and PORT_TABLE says so.
- **X3 (gate).**
  - Every design point must now contribute at least one drawn record, or the data gate STOPS.
  - A non-finite spin-up raises: the generate step exits non-zero and the stage STOPS.
  - FIXED.
- **Suggestion.** Record the Hessian mode: it is now in each run's meta info (hess_mode, hess_err). The suggested finite-difference check of A on a real record is added to the smoke wish-list in PLAN.md §4.
- **After the fixes: no X remains → PASS.**

**(iii) An independent PORT_TABLE rebuild by a second fresh reviewer** (it did not see PORT_TABLE / LOG / HANDOFF / PLAN). Compared with mine:
- Agreement on every row: data lane, tolerance, recorded passes, draw, candidate steps (RULED 1(b)), per_run 24, naming, families and points, time scales, rungs, both targets, the scale, all 23 channels and the constants, the q source in all three uses, the net (form, widths, dilations, activations, init, MAC 540, params 549, precision), loss, optimizer, schedule, batch, epochs, patience, selection, seed, in-loop procedure, the fresh start with the warm switch off, gates, resume.
- Disagreements (STOP → resolved):
  1. Grid 64³: theirs DIFFERENT, because the g7 code cited no ruling. Mine: RULED (3-D scope). **Resolved:** the code now cites the scope ruling (families.N_GRID comment).
  2. Flow-family RK3 spin-up: theirs DIFFERENT (not stated as ruled). **Resolved:** I agree it is my implementation of the ruling's "developed window", not a ruling. Marked in PORT_TABLE and listed for Sanaa in PLAN.md §4, with the alternative (the scheme itself from t = 0) and its cost.
  3. Sub-step fallback does not catch RuntimeError: theirs DIFFERENT (declared). **Resolved:** row added, RULED-x (the 22 Oct '1d' lane port; GPU OOM).
  4. Failed-run resume (a failed run is not re-run): theirs DIFFERENT. **Resolved:** an infrastructure note in the failed-run row. Runs are deterministic, so there is no data effect.
  5. Their flags, all already in my table or fixed: the weighted norm (my row RULED-x); the docstring slip (fixed); the spec wording on the in-loop start (ruling 4 supersedes it; PLAN §2); data volume (the RULED records row).
- **PASS:** after the edits the two tables agree on every fact. The one item that needs Sanaa (the spin-up) is in PLAN.md §4.

## 12. Final state (round 2)
- Tests after the review fixes: **16 passed** (`<scratchpad>/test_all5.log`, 600 s).
- `g7_stamp.py --check`: OK (36 gates). Dry runs: 47 RUN lines per job.
- Nothing submitted. PLAN.md awaits Sanaa's approval; the smoke goes first.

## 13. Round 3 (27 Oct): rulings, then a hold
- Built and kept for v4: the switch `--data-rule {g7, tight}`; the whole run from t = 0 (spin-up removed); the stratified draw (`draw_thirds`); the Latin-hypercube designs by dimensionless numbers (`families.design`); S5_SOLVE_TOL forced to 1e-12 and asserted in data.py; `fixed_point_full_nk`; the `data fdcheck` CLI.
- **Hold (coordinator, 27 Oct):** item 1 (keep divergent / rejected attempts, drop the q ≥ 0.999 filter) was put on hold, and I was asked what the 1-D code does. Answer, from a6643741:
  - Every attempt clears the pass buffer (`rhem3.py:315`; the first-step Newton fallback too, `:432`). So a superseded or rejected attempt's passes are NEVER recorded.
  - Only the finally accepted attempt's passes are appended, at the end of the step, at the original h (`:483-495`). No accepted / rejected flag exists, because everything recorded is accepted.
  - A step redone by sub-steps has its passes deleted (`rhem3.py:84-89`).
  - The sub-steps (h/16 … h/2, `rhem2.py:261-283`) and the ramp run the one-step member (`rhem2.py:86-170`), which never records. There are no sub-step records and no flag.
  - At the time of the hold, the 3-D port under rule A recorded the rejected attempts (flagged accepted 0 with the reason) and turned a fallback step's formula rows into rejected rows. It did not record sub-steps. A `KEEP_REJECTED` switch (False = the 1-D set) was added.
- The hold was lifted by spec v4 §1c (approved: keep them, with the design below).

## 14. Spec v4 (§1c) implementation
- **Recording = g7 by default.** `data.DEFAULT_RULE = 'g7'`; `tight` is an off switch.
- **Kept, with flags:**
  - every pass of every attempt (accepted and rejected, up to the reject, pass 0 included) at the original dt;
  - every one-step pass of the ramp and of sub-step fallbacks at their own dt.
  - The hooks are record-only: rhem3 `drec.begin(attempt, u0)` / `row(..., ent)` / `end`, `sub_begin` / `sub_row` / `sub_end`. `_onestep_1d_solve` was factored into `_onestep_ops` with the same operations in the same order.
  - Checked: tests c and e reproduce the earlier results, and the toy chain is unchanged.
- **u\*** by full-Jacobian Newton–Krylov to 1e-12 from the predictor (then from the accepted state).
  - Three-step: the exact Jacobian (`fixed_point_full_nk`).
  - One-step: a central-difference Jacobian (`onestep_full_nk`, declared; error ≈ 1e-10).
  - No root ⇒ no target key (L010), has_target 0, counted.
- **Both targets in every record.** u* and x_N (one-step x_N by `onestep_newton_increment`). The trainer picks one with `--variant`.
- **The q ≥ 0.999 filter is replaced** by the placeholder flag (`train.keep_record`). Sub-steps are kept unless `--no-substeps` (open point for Sanaa).
- **Saved:**
  - the drawn records' step equations (`ctx/`, slim: f and Jf re-made by `full_ctx`, tested to reproduce d_k to 1e-12);
  - `candidates.json.gz` (every candidate's scalars);
  - `steps.json.gz` (the scheme's step records).
- **Training streams records** (`iter_passes`): the same order and arrays, peak memory ≈ the float32 channels only. Without streaming, the in-loop round would need ≈ 244 GB.
- **Jobs.** Two GPU jobs (`g7port_job1_data.slurm`, `g7port_job2_train.slurm`, one `g7port_stages.sh` with JOB=1|2). The old picard/newton slurms were removed (never committed).
  - Fixed: the old stage script passed `--per-run 24`, which the loader would refuse against the 18 drawn.
- **validate.py.** A q ≥ 1 band for divergent passes (the old `next()` would have raised); cells are split by kind and accepted.
- **Smoke (two CPU jobs).** `MODE=records` runs the real Job-1 step plus the gate, report and fdcheck on real 64³ records. `MODE=probe` runs the whole run at r2 with scalars only, giving q over time for the n_dt decision.
- **Laptop findings at 8³** (Taylor–Green val point):
  - both formula steps fell back to sub-steps, which exercised the rejected and fallback paths;
  - NK u* converged in 1–2 Newton iterations from the predictor;
  - the root is 2.3e-5 from the sub-step result (expected: the sub-steps do not solve the formula equation).

## 15. Triple check, v4
**(ii) Line-by-line review** (fresh agent). It confirmed that the `_onestep_ops` refactor changes no numerics, that every recorder hook is record-only, and that the job command lines equal the deployed ones (per_run 18 RULED). Findings and actions:
- **F1 (high): pass-0 rate.** The g7 rows recorded the q fed to the net. **FIXED:** `rate` = v3's definition (min(1, crate_p) on pass 0; residual ratio without a net; secant capped at 1 with one). The fed q is saved as `q_in` (F11 fixed too).
- **F2: q > 1 on divergent passes, so weight > 1.** This is v3's formula on newly kept states. Open point for Sanaa (weight cap or not). One-step rows are now also uncapped (consistent).
- **F3: per-field scales of identically-zero fields** (slab v, w). Per-field s_d and s_u are now saved per record and reported as a per-run minimum; the smoke shows whether this is noise. No floor change without a ruling.
- **F4: test gap.** The thirds draw is now tested equal, third by third, to `data.draw` (which is proven equal to the 1-D loader), with the same generator state after.
- **F5: rows of an attempt cut by ValueError / FloatingPointError were lost.** FIXED: `begin()` keeps them as rejected ('attempt cut (exception)').
- **F6:** Newton targets exist only where u* exists. Stated (PLAN).
- **F7:** the one-step x_N rests on a central-difference Jacobian. The Newton STOP gate now counts three-step records only; the one-step ones are counted apart.
- **F8, F9:** sub-steps in training by default; the u* fallback start. Both open points for Sanaa (PLAN §4).
- **F10:** consistent after F1 (the placeholder flag and the pass-0 rate both use the carried rate).
- **F12** (record-only κ charged to the counters), **F13** (the tight switch only), **L012** (`_dLv` private calls, round 2): noted, no change.
- **F14:** framework declared (PORT_TABLE row).
- **L014 / L016:** comments fixed (features.py citations, Recorder docstring, rhem3 `_step_1d` comment); NaN-safe max / min in data.py.

**(iii) PORT_TABLE rebuilt from the code alone** (second fresh agent). It agrees on every element except the items below; disagreements resolved:
1. Pass-0 q, and the in-loop k > 0 cap: the same as (ii) F1. FIXED.
2. per_run 18: RULED on 27 Oct (LOG §10). The reviewer could not see the LOG; no change.
3. Init bound 1/√(9c) vs 1/√(3c): now declared (PORT_TABLE row).
4. Sub-step and rejected records in training: open point 1.
5. The 3-D-only g7 first-step slow-pass allowance (commit 2e5c65ee): outside this spec; PLAN open point 5.
6. Citation slips: fixed.
- **PASS** after these edits; the open points are Sanaa's.

## 16. Final state (v4, step 1 of the order of work)
- Tests after all fixes: **17 passed** (996 s, laptop CPU), including:
  - the new thirds-draw = 1-D draw test;
  - the saved ctx reproducing d_k to 1e-12;
  - the one-step NK root = the production one-step solve to 1e-6;
  - the real Taylor–Green point at 8³ with rejected and fallback records and the NK u*.
- `g7_stamp.py --check`: OK (36 gates × 3 slurms). `bash -n` passes on all four scripts.
- Dry runs passed for Job 1, Job 2 and both smoke modes (before the last restamp; the scripts are unchanged since then except for the sha lines).
- Nothing submitted. Next step: the CPU smoke (HANDOFF.md).

## 17. deploy.sh CR check (27 Oct, after df02a0fa)
- Symptom: deploy refused the two init .npz files ("REFUSE CR bytes").
- Root cause 1: the CR check was applied to every file, binary included. Fix: an explicit binary allowlist (.npz, .npy, .pkl, .pt) is exempt from the CR check only; the sha256 manifest still covers every file.
- Root cause 2 (pre-existing, found by the new test): Git Bash's grep drops the CR of a CRLF pair, so CRLF text files passed. Fix: a byte-exact CR count with tr.
- Test: `code/test_deploy.py::test_cr_check_binary_allowlist`, plus the existing remote-half tests. ALL PASS. Dry run of the df02a0fa payload: rc 0, 191 files, init shas as gated.
- Standing rule: binary-vs-text decisions in deploy tooling go by an explicit extension list, and CR detection must be byte-exact, never via grep under Git Bash.

## 18. Sanaa's rulings of 27 Oct, late (a)–(f): implementation
- (a) Redeploy approved, via the launcher, after these changes. Nothing deployed by me.
- (b) The 3-D-only first-step allowance is removed.
  - `_solve_g7(first_est=True)` is now the 1-D g7 first step (HOI rhem3.py:951-956, 712, 934, 946): one attempt from u_P with the rate fallback on; a rate above max(0.98, 2 crate_p), or any reject, gives "first step: corrections did not contract" and then the sub-step fallback. There is no u_R / u_Q / u_H retry.
  - New counter n_first_step_reject. The RULES_G7 header comment is updated.
  - Test g: a first step makes one attempt with the fallback on, then goes to sub-steps with n_retry 0; a later step still does main → retry → sub-steps.
  - Note: the nn12_job docstrings (`nnj.py:17`, `nnj_table.py:108`) still mention the allowance. They describe the earlier campaign, which ran WITH it, and are not edited here (another study).
- (c) u* comes from the predictor only (`ustar_of`); no root ⇒ no target, counted. The distance to the accepted state is still saved as a check.
- (d) w = min(1, max(q, 1e-2)), normalised by the training mean (`train.record_weight`). It is declared in PORT_TABLE as a ruled departure from v3.
- (e) No step equations are stored. The full-Newton FD check now runs inside each run, on its first drawn three-step record (`data.fd_one`, meta `fdcheck`); the `data fdcheck` CLI collects them. Disk: Job 1 ≈ 112 GB, Job 2 ≈ 225 GB.
- (f) Every record has `h` (its own dt) and `parent_dt` (the run's macro dt). Sub-step records are NOT trained on (`keep_record`; `--with-substeps` is an ablation switch, off). The inputs are unchanged.
- Checks after (b)–(f): **18 tests pass** (the new test g, plus test d extended: no ctx on disk, the in-run fdcheck ok, parent_dt on every record, sub-steps not trained on, u* from the predictor only, the weight cap). `g7_stamp.py --check` OK. Dry runs: Job 1, Job 2 and both smoke modes pass.

## 19. GPU smoke variant (27 Oct, night)
- Why: CPU smokes 27070650 / 27070651 pending for hours on mit_normal; Sanaa ordered cancel + resubmit on GPU.
- Change: new `job/g7port_smoke_gpu.slurm` (payload/MODE/gates/paths identical to the CPU file, which is unchanged); header mit_normal_gpu, l40s:1, exclude node3006, 8 cores, 192 GB, 6 h; env as Job 1 (JAX_PLATFORMS unset, deterministic XLA flag, no preallocation, GPU gate exit 3). mit_normal_gpu over mit_preemptable: fits 6 h, and the smoke does not resume after preemption.
- `g7_stamp.py`: the GPU file added to SLURMS.
- Checks: bash -n ok; stamp --check rc 0; dry runs of both modes rc 0. Not committed / deployed / submitted (launcher; HANDOFF.md).

## 20. INCIDENT: GPU smokes 27081039 / 27081040 stopped at the sha gate of p3_cases.py (27 Oct, night)
- **Symptom.** Both GPU smokes exited within 2 s, at the scripts' own sha gate:
  `sha256sum: …/experiments/P3_physics_variety/shared_code/p3_cases.py: No such file or directory`, then
  `== STOP …/p3_cases.py is , not 68e5b4f9…87f6` (exit 4). Every gate before it passed (27 of 36 in the laptop replica below). The login-node dry run had printed `rc=0`.
- **Root cause 1: gated, imported, never shipped.**
  - `deploy.sh` ships only the tracked files under `integrators ml3d experiments/S5_3d`.
  - The g7 rulings of 27 Oct (families, ruling 1(a)) added 9 gated files OUTSIDE those paths:
    - `p3_cases.py`, which `ml3d/g7/families.py::_p3` imports from `<code tree>/experiments/P3_physics_variety/shared_code` (the P3 IC string builders);
    - the 4 base-case setup pairs (case JSON + `numerical_setup.json`) that `families._base_files` reads from `<code tree>/experiments/{P3_physics_variety,P1_hotspots_thermal_wave}/cases/…/setup`.
  - All 9 are tracked in git; none was ever in the payload. `g7_stamp.py` lists them from the right root (SI-relative, as `$D/…`), so the stamp was correct. The payload was not.
  - The 4 setup pairs would have stopped the job at the next gate. They are also read by the code, so removing the gates was not an option.
- **Root cause 2: the dry run skipped the gates.** `chk()` returned 0 at once under `DRYRUN=1`, so the dry run never exercised the gate path (L011). The same skip was in all four g7port slurms.
- **Fix.**
  - `experiments/S5_3d/deploy_extra.txt` (new) lists the 9 files. `deploy.sh` reads it at the deployed commit, whenever the list itself is in the payload, and ships them with sha checks on both sides. An entry that is not a tracked file at that commit is refused (exit 2).
  - `deploy.sh` gate coverage: every `chk $D/<path> <sha>` of every shipped .slurm / .sh must name a shipped file. With the default paths, an unshipped gated file is refused (exit 2). With `--paths` (a partial deploy over an existing tree), it is listed as a NOTE. At efb3c465, the old payload is now refused with exactly these 9 files.
  - In the 4 slurms (smoke cpu/gpu, Job 1, Job 2), `chk()` runs in the dry run too. A missing file now says `is missing (not deployed)` instead of `is ,`.
  - Machine check `code/test_deploy.py::test_gates_shipped`:
    - (A) this tree: all 523 `$D` gates in the shipped job scripts name files in the default payload, and every g7 GATED file is shipped;
    - (B) the real deploy.sh on a throwaway repo: refuse, ship via the list, refuse a bad entry, NOTE under `--paths`;
    - (C) after the commit: a deploy dry run at HEAD exits 0, with all 36 g7 gated files at the gated sha.
- **Checks (laptop).**
  - `bash -n` passes on the 4 slurms, `g7port_stages.sh` and `deploy.sh`. `g7_stamp.py --check` rc 0 (gate lines unchanged).
  - `test_deploy.py`: ALL PASS. (C) skipped until the commit; the remote-half tests ran through a temporary subst drive, because of the junction.
  - Deploy dry run of the would-be commit (a dangling commit built with a throwaway index; no ref or index touched): rc 0, 202 files (+9 from the list), 36/36 smoke gates in the manifest with the gated sha.
  - Dry runs on the worktree: smoke gpu (records, probe), smoke cpu (records, probe), Job 1, Job 2 all rc 0, with 36 `sha ok` each.
  - Negative dry runs on a tree holding exactly the efb3c465 default payload: all 4 scripts rc 4, 27 `sha ok`, then `STOP …/p3_cases.py is missing (not deployed)`. This reproduces the ORCD failure on the laptop.
- **Not gated, not shipped, by design:** `ctx16.make_ctx` imports the E6 / E17 code (e6_core, e6_scheme, e17_gpu and their chain) from `$INTEGRATORS_EXPERIMENTS = $MAIN/experiments`, the ORCD main tree. The S5 jobs of 22–26 Oct (s5_run / s5_cost via ctx16) used the same path on ORCD. The launcher checks that it exists (HANDOFF).
- **Not changed:** `nn12_job/nnj.slurm` has the same dry-run gate skip (another study; flagged, not edited).
- **Standing rule.**
  1. Every file a job gates must be shipped by deploy.sh, either under the default paths or listed in `deploy_extra.txt`. deploy.sh refuses otherwise, and `test_gates_shipped` checks the same on the laptop.
  2. Dry runs execute the real sha gates. A dry run that skips a check proves nothing about it (L011).

## 21. INCIDENT: GPU records smoke 27083624 failed (SLABp crash, chain cascade, FD check could not decide) (28 Oct, night)
- **Symptoms (log `run_smoke/log/g7port_smoke_gpu.27083624.log`, commit 3caa8e59).**
  1. SLABp_Ts0.945_w0.056_k0.6752/r0: the march finished. Then the in-run FD check `fd_one` died in `G(u + eps v)`, inside `_gmres_right` (`lstsq`): `ZLASCL parameter number 4 had an illegal value`, then `LinAlgError: SVD did not converge`.
  2. TGV_V00.305_k0.0286/r0 refused: `chain val: the next run in the 1-D load order is SLABp…/r0, not TGV…/r0`.
  3. The HOT record's FD check: `ok false`. Full vs FD 1.375e-3 / 1.198e-4 / 1.166e-5 and frozen vs FD 1.372e-3 / 1.212e-4 / 1.463e-5, at eps 1e-3 / 1e-4 / 1e-5.
- **Root cause 1: the FD direction left the admissible set.**
  - `fd_one` perturbed a real state by eps·v, with v white noise and eps = 1e-3 (1+|u|)/|v|.
  - In SLABp's cold region (T0 = 1e-3, p ≈ 6e-4) that makes p and T negative. The RHS goes non-finite (the sound speed of a negative pressure), and NaN enters the GMRES Hessenberg.
  - Evidence: real SLABp point at 16³ on the laptop, the k = 1 iterate of the first formula step.
    - At u: p_min 6.0e-4, T_min 1.0e-3.
    - At eps_rel 1e-3: u + eps v gives p_min −1.9e-3, T_min −3.1e-3, f not finite; u − eps v gives p_min −2.2e-3, also not finite.
    - At eps_rel 1e-4 and 1e-5: admissible, f finite.
  - HOT is fine at every eps (T_min 0.99).
  - The crash was uncaught: no meta and no chain entry were written, which caused symptom 2.
- **Root cause 2: an uncaught exception in the draw/target stage killed the process before the run was recorded.** The next case's process then found the chain one run short and refused (by design). The target solves (u* by NK, x_N by GMRES) had the same exposure: any NaN inside `_gmres_right` raised through `generate_run`. Divergent and rejected attempts are records too (KEEP_REJECTED), so Job 1 would have hit this.
- **Root cause 3: the check compared the whole G, and G is not smooth on the real RHS.**
  - The old `fd_one` already used CENTRAL differences, not one-sided ones. On the real JAX-Fluids RHS, the f-part of G is only piecewise smooth: HLLC with Einfeldt signal speeds has min/max/sign switches. So its central FD has no O(eps²) regime: at 64³ it converges at O(eps); at 16³ it stalls at a floor of 3–5e-5.
  - That error swamps the full-vs-frozen difference, which lives only in the L-part. The toy test passed because the toy's f is smooth (central advection).
  - Evidence: real HOT point at 16³, central FD of the L-part G(u, L(u ± eps v)) and of the f-part G(u ± eps v, L(u)) taken separately.

    | eps_rel | f-part: Az vs FD | L-part: dA vs FD |
    |---|---|---|
    | 1e-2 | 1.5e-1 | 2.1e-1 |
    | 3e-3 | 1.3e-2 | 2.0e-2 |
    | 1e-3 | 1.4e-3 | 2.2e-3 |
    | 3e-4 | 1.2e-4 | 2.0e-4 |
    | 1e-4 | 3.0e-5 | 4.1e-5 |
    | 1e-5 | 4.5e-5 (stalls) | 3.8e-5 |

    - dA = A_full − A_frozen; the L-part errors are relative to |dA|.
    - |dA| / |A| = 5.1e-4, and the L-part FD = 5.13e-4 at every eps, so the L-part matches dA.
  - SLABp at 16³ is the extreme case. The whole-G FD error is 0.32 / 0.059 / 0.028 at eps_rel 1e-4 / 5e-5 / 1e-5, and full and frozen agree to every printed digit. The L-part is 3.2e-3 of the whole.
- **Verdict on the dL/du wiring: it is CORRECT and active.** Full ≫ frozen on the accurate check; the old check was simply too coarse (Sanaa's ruling, case 2).
  - The accurate check: L-part, Richardson of central eps and eps/2, real points at 16³.

    | point | e_L (full) | frozen on the same quantity | solver-noise floor |
    |---|---|---|---|
    | HOT | 2.8e-7 | 1.0 | 5e-7 |
    | SLABp (1 shrink) | 8.9e-9 | 1.0 | 1e-7 |

  - With `_dLv` switched off, both points FAIL: e_L = 1.0.
  - Plain central FD of the L-part: O(eps²), with a ratio of 4.0 per halving.
- **Fixes (`ml3d/g7/data.py`; tests in `ml3d/g7/tests/test_g7port.py`).**
  1. `fd_one`:
     - **FD step:** eps = 1e-3 (1+|u|)/|v|, divided by 10 (at most 5 times) until u ± eps v is finite and admissible, with rho and p ≥ 0.5× their values at u in every cell (`_fd_step`). If no step is admissible, the check is skipped and the reason recorded.
     - **The gate is on the L-part:** dA vs the Richardson FD (4 D(eps/2) − D(eps))/3 of G(u, L(u ± eps v)). ok = finite, e_L ≤ 1e-2 (FD_L_TOL), and L_size ≥ 1e-10 (FD_L_MIN: no vacuous pass).
     - **Not gated, reported:** a solver-noise estimate `noise_L` (a failure above it is labelled "noise-limited"); the whole-G and f-part comparisons, central and Richardson; and the eps/10 L-part trend.
  2. **Target solves:** a numerical failure (`LinAlgError`, `FloatingPointError`) in one record's u* or x_N solve now affects that record only. It gets no target key (L010), is counted in `stats.target_error`, and gets the scalar `target_error` / `newton_error`. A numerical failure in the FD check skips that check, and the next three-step record is tried.
  3. **Rest of the draw/target stage:** a numerical failure there marks the run failed:
     - meta `finished False` with `fail "targets: …"`;
     - its `r_*.npz` files are removed and `n_selected` is 0;
     - the stats are zeroed, plus `failed_in_targets`;
     - the RNG goes back to its pre-run state, so a failed run draws nothing (the 1-D load_passes rule);
     - the chain advances, and the later runs of the load order run.
  4. **Not swallowed:** non-numerical errors (refusals, ValueError/TypeError/RuntimeError, bugs, device OOM) propagate and nothing is recorded, so a rerun after the fix redoes that run. This follows the reviewer.
  5. **Reporting:** `check()` lists `failed_runs` with their reasons. `fdcheck()` ignores failed runs and reports `n` (completed), `n_skipped` and `tol_L`.
- **Tests (laptop, u1venv jax 0.11.2 CPU): 20 passed in 301 s** (`<scratchpad>/test_all_27083624.log`). That is 18 old + 2 new:
  - `test_h_fd_one_discriminates_and_is_positive`, on the 4³ toy:
    - the full operator passes (e_L 6e-9), with an O(eps²) central ratio;
    - with `_dLv` off, the check FAILS (e_L 1.0);
    - a 1e-6-pressure cell needs 3 shrinks and stays finite;
    - when nothing is admissible, the check is skipped with no exception.
  - `test_h_failed_run_keeps_the_chain`, on a 3-run toy chain:
    - a bug propagates and nothing is recorded;
    - a LinAlgError in one u* / one x_N / the FD check affects only that record or check;
    - a FloatingPointError after the first record was written: the run fails, its files are removed, and the draw state is unchanged;
    - the next run starts from the pre-failure state;
    - check lists the failed run, fdcheck skips it, load_passes excludes it, and a resume is a no-op.
  - Real points at 16³ (HOT, SLABp): the numbers above (`<scratchpad>/probe_fd.py`, `probe_fd2.py`).
- **Review:** one fresh Opus reviewer. It verified the L-only math, the Richardson formula, the shrink admissibility (p is concave), the setup/G ordering against the global `ops.un`, the RNG/file bookkeeping, and the cache semantics. Its findings, all fixed:
  - **(high)** the catch-all swallowed refusals and bugs. Narrowed to LinAlgError and FloatingPointError, and the context-build guard was removed.
  - **(medium)** solver noise could fail the check silently. Added `noise_L` and the reason label.
  - **(low-med)** the tests were weaker than claimed. Added file removal after a written record, the u* LinAlgError path and the fd_one LinAlgError path; the tautology is no longer cited.
  - **(low)** a failed run's fdcheck counted. Now skipped.
- **Probe 27083625:** it printed the same ZLASCL line 5 times and lost NO case.
  - HOT, KH and SLABp finished; TGV was still running when the log was fetched.
  - Probe mode draws nothing and makes no FD check. Those LAPACK messages come from attempts inside the march, where `rhem3` already catches LinAlgError as a rejected attempt or a sub-step fallback (the 1-D rule, by design).
  - The code changed today is all in the draw/target stage (`not probe`), so it does not change the probe's path. If 27083625 ends `rc=0` with 4 rows, it does not need a rerun.
- **Checks:** `g7_stamp.py` restamped (data.py), `--check` rc 0. `bash -n` passes on the 4 slurms. Dry runs of smoke gpu records and probe: rc 0, 36 `sha ok` each.
- **Standing rules.**
  1. An FD check must perturb only within the admissible set, with a margin. Pick eps from the state, never from a fixed relative size alone.
  2. Gate an FD check only on a part of the map that is smooth on the REAL RHS. Prove it can fail: the dL-off test must fail.
  3. In a chained, deterministic data job, a numerical failure is recorded and never crashes the process. A bug is never swallowed.

## 22. n_dt chosen from the GPU smokes; Newton-gate denominator fixed (28 Oct, night)
Smokes: records 27087574 and probe 27083625 both PASSED (deployed 058355d7). Results: main tree `experiments/S5_3d/g7port/smoke_results/`.
- **n_dt (FINAL; PLAN §1.3).** `families.S_STORE` per family: KH 30, TGV 45, slab 60 (every step), hot bump 30. n_dt = max(1, round((N − 3)/S)).
  - KH: stored every ≈ τ/15; the probe's q moves on ≈ 0.17τ and q > 1 appears in every third (p90 1.02 / 1.05 / 1.14).
  - TGV: stored every ≈ 0.22τ; q rises from ≈ 0.65 to > 1 between 2 and 4.5τ (eddy formation), then 1.1–1.3.
  - Slab: every step; the front / shock launch is in the first third (q median 1.23 at ≈ 0.12 T_end; every fallback in the first half).
  - Hot bump: every step of the flux-limited points; every 3rd–6th of the acoustic-limited one.
- **Step-count check (new, `families.rung_steps`).** The probe's hot-bump third 1 held NO formula step: at r2, Nt = 7, and the ramp's 3 dt is 0.43 T_end. Every rung must now hold ≥ 2 stored formula steps in each time third; otherwise Nt is raised. Only the hot bump's top rung changes: Nt 7–8 → 13 for 6 of 8 points (dt ≈ 0.77τ instead of ≈ 1.4τ). Totals: 22,362 steps, 3,418 stored formula steps.
- **Item 2: `newton_L_not_at_iterate: 3` in check_val.** The 3 records are NOT on the retry path. All three are ONE-STEP ramp records (HOT k 0, KH k 4, SLABp k 0), with Lfresh 0.
  - In the one-step solve, L is formed at the sub-step's start u0 and pass 0 is at the guess uP, so every pass 0 has L away from its iterate. Later passes skip the refresh when the rate ≤ 0.2 (or after 3 refreshes).
  - Over both smokes, Lfresh 0 occurs only on one-step candidates (every pass 0, and 2–64 % of the later passes). Not one of the ≈ 2,570 three-step candidates (main, retry, first step) has it: `_passes_g7` forms L at the iterate before every pass.
  - These records keep their Picard target (u*), have no x_N, and are not trained on (ruling f). That is the intended handling (PLAN §1.4).
  - They could not trip the Newton gate, because they are excluded from the unconverged count. **But the gate had a related defect:** its denominator was every record with a target, sub-steps included, and sub-steps are 65–74 % of the r2 candidates. The share of unconverged three-step records was diluted ≈ 2–3×. A HEAD-code check on a synthetic set with 2 of 11 three-step records unconverged (18 %) PASSED (2 of 21).
  - **Fix (`data.check`):** the gate's share is over three-step target records only (`with_target_three`). The counts are split (`newton_L_not_at_iterate_one` / `_three`). A g7 three-step record without L at its iterate is now a problem (it would lose its Newton target).
- **Item 3: TGV e_L 1.69e-3 vs noise 8.7e-4.** Not a correctness concern. The check is noise-limited there: the central-difference L-part error GROWS as eps shrinks (6.0e-4, 1.3e-3, 5.5e-3 at eps_rel 1e-3, 5e-4, 1e-4, ∝ 1/eps), the signature of the 1e-12 shifted-solve tolerance, not truncation. The dL/du part is only 4.3e-7 of the derivative (TGV: nearly uniform T). So 1.7e-3 is an upper bound. The frozen operator scores 1.0 (≈ 600× worse), and the tolerance 1e-2 is 6× above.
  - Risk: a val record with a ≈ 10× smaller L-part would be noise-limited above 1e-2 and fail Job 1's last step (fdcheck), although its data are fine. The smoke made NO FD check on a KH record (its 3 draws were all ramp records).
- **Two facts for Sanaa (not changed; PLAN §1.3, §4):**
  1. Sub-step candidates take draw slots (65–74 % of the r2 candidates) but are not trained on.
  2. At r2 the 1-D first-step rule is absorbing: after one fallback every step is a "first step" and rejects again. Accepted formula steps at r2: KH 3/251, TGV 1/324, hot bump 0/4, slab 17/30.
- **Tests:** new `test_i_ndt_thirds_and_step_count` and `test_i_newton_gate_counts_three_step_only`.
- **Review (one fresh Opus reviewer).** It confirmed that a g7 three-step row has L at its iterate on every path: first step, main attempt, rational fallback, retry from uQ/uH, and passes after an in-loop net correction (`setup(u)` before every G, an identity check). So the new problem cannot stop the job spuriously. It found no serious bug. Low-severity findings and what was done:
  - Smoke `stored_per_third` was misleading: it was counted against the truncated Nt. It is now `None` under G7_SMOKE.
  - The gate test reached no one-step `newton_ok` branch: one-step records with L at their iterate were added. `data_rule` tight now passes a three-step L-not-at-iterate record (counted, not a problem).
  - Noted, not changed:
    - On the raised hot-bump rung, `rung_value` still names the nominal (f 1.5, CFL 1.4); `Nt_design` and `dt_design` record the change.
    - Two stored steps per third do not guarantee 6 candidates; the draw's shortfall rule covers this.
    - If `--with-substeps` is ever used, one-step records have no Newton gate.
    - The smoke's dt on that rung would now be the raised one. The smoke is done.

## 23. Training draw from original-dt candidates only; sub-steps a separate capped draw (28 Oct, night; supervisor decision)
- **Symptom (probe 27083625, r2).** The 18-per-run draw took its records from ALL candidates. Sub-step (ramp / fallback one-step) candidates were 65–74 % of them, so only ≈ 5–6 of the 18 records per r2 run were trainable. Ruling f (sub-steps saved, not trained on) wants the opposite: more trainable records.
- **Root cause.** Spec v4 made the sub-step passes candidates. The draw then treated them like the original-dt ones, while the trainer drops them (`keep_record`).
- **Fix (`data.draw_run`, `data.train_thirds`, `generate_run`, `check`, `report`).**
  - **Training draw:** `draw_thirds` over the three-step (original-dt) candidates only, accepted and rejected attempts alike, using the chained generator. A run with no sub-step candidate gets exactly the earlier picks and generator state.
  - **Sub-step draw:** `SUB_PER_RUN` = 6 (2 per third), with its own generator seeded by (SEED, crc32(run key)), so the chain never sees it. Files are `s_<j>.npz`, with `h` and `parent_dt` and the same targets; meta keys `selected_rows_sub`, `n_selected_sub`, `stats_sub`. The trainer reads `r_<j>.npz` only.
  - **Shortfall:** a third with fewer than 6 original-dt candidates gives what it has. Meta records `stats.train_candidates_per_third` and `stats.shortfall_per_third`. The other thirds' original-dt candidates fill the shortfall (the draw_thirds rule), never sub-steps.
  - **Check:** a non-three-step record among the training files, or a non-one-step record among the sub-step files, is a problem. The sub-step files are also checked for finite arrays and L010.
  - **Failure path:** a numerical failure in the target stage removes both `r_` and `s_` files.
  - **Report:** adds `sub_drawn`, `sub_candidates`, `train_candidates_per_third`, `shortfall_per_third`.
- **Disk:** Job 1 ≈ 150 GB (112 GB training + 37 GB sub-step records); Job 2 ≈ 300 GB.
- **Cost:** Job 1 ≈ 13–32 GPU-h (the sub-step targets add ≈ 1–3 h); Job 2 ≈ 30–68 GPU-h.
- **Tests:**
  - New `test_j_training_draw_is_original_dt_only`:
    - unchanged picks and generator state without sub-steps;
    - with 70 % sub-step candidates, the training draw equals draw_thirds over the three-step rows, and the generator state is equal;
    - 6/6/6 per third for training and 2/2/2 for sub-steps, and the sub-step draw does not depend on the chain;
    - a short third: what exists is taken, the shortfall [4, 0, 0] is recorded, and nothing is padded with sub-steps.
  - `test_i` was rewritten for the r_/s_ split: the mixed-kind refusals, the three-step-only Newton gate, and the tight rule.
  - `test_d`: the training records are three-step only; the sub-step records come from the s_ files.
  - `test_h`: a failed run leaves no r_ or s_ files; a failed u* hits only the passes that share its step equation.
- **Flag 2 kept (supervisor):** the r2 first-step absorption is the verbatim 1-D g7 behaviour (ruling b). It is recorded in PLAN §1.3 as a known property.
- **Standing rule:** a draw meant for training takes only records that the trainer keeps. Any other record class gets its own capped draw and its own files, and the data check refuses mixed files.
- **Review (one fresh Opus reviewer).** It found no serious bug. It checked the index mapping, the generator separation, the r_/s_ loop, the failure cleanup, the resume path and every consumer. Findings and what was done:
  - **(medium) No draw-version stamp:** a root drawn under the old rule would be resumed or loaded silently. FIXED: `DRAW_RULE = 'three_only_28oct'` is in every meta. A mismatch is refused by the resume path of `generate_run`, by `iter_passes` and by `check` (test i).
  - **(low) `train.py --with-substeps` became a silent no-op.** FIXED: it now refuses.
  - **(low) A record with no `kind` passed the training-file check.** FIXED: the check is strict.
  - **(low) The sub-step targets add cost (≈ 24/18 of the target stage per run).** Accepted and estimated. They have no smoke `sub_per_run` cap; the smokes are done.
  - **Noted, not changed:**
    - `shortfall_per_third` is the shortfall before redistribution.
    - The training `substep` counters are now always 0.
    - No test injects a failure during the s_ stage; the cleanup loop covers both prefixes (checked by reading).
- **Final checks:** the full suite passes, 23 tests (laptop CPU, 307 s). `g7_stamp.py` restamped, `--check` rc 0. Dry runs of Job 1 and Job 2: rc 0, 36 `sha ok` each.

## 24. INCIDENT: defect 1, a NaN pass 1 made up a contraction rate (28 Oct; Job 2 fixes spec v1, ruling 2)
- **Symptom (audit K0_AUDIT_3D.md defect 1; reproduced on the laptop toy with the 48ad6384 tree).** A pass k >= 1 with a NaN d_k (or a NaN net correction) passed the rate test (`not (nan > 0.98)` is True), then p = max(0.3 p, nan) = 0.3 p (builtin max drops the NaN) and the placeholder flag cleared; m = min(1, nan) = 1; only then was the attempt rejected as 'diverged'. The next attempt's pass-0 stop used F(0.3 p) (about 114x looser from the 1.0 seed), its pass-0 records carried placeholder 0, and its pass-0 q_in = 1 was made up.
- **Root cause.** Builtin min / max and `not (x > y)` are NaN-unsafe guards on the scheme path (rhem3.py 48ad6384 lines 1498, 1561, 1592, 1634) (L016).
- **Action (code, 28 Oct).** rhem3 `_passes_g7` / `_g7_rate`: a non-finite |d_k|, gate secant, tested rate or |D_k| rejects the attempt at once ('rate_nonfinite', counter n_reject_nonfinite_rate), before any test compares it; p (crate_p) and m (_q_meas) are updated only from finite values. The record row of the pass is still written first (record only). Same rule as the 1-D g7 NaN guard (HOI rhem3 `_fin`, nan_guard_20261028; the 1-D side is NOT edited here). Bit-identical to 48ad6384 when every quantity is finite: test_job2_fixes (1a) no net, (1b) net in the loop. NaN cases: (1c) d_1, (1e) d_0 and NaN net corrections at k = 0 and k = 1, (1d) the rate test.
- **Job 1 data (written by 48ad6384, never rewritten).** The Job 2 loader rebuilds the pass-0 placeholder flag per run from candidates.json.gz + steps.json.gz (`data.rebuild_placeholders`), logs per run how many flags changed, and flags a pass-0 q_in made from a NaN-set m (`q_in_from_nan`, not trained). The rebuild checks itself: replaying the events under Job 1's rule must reproduce every determinate stored flag, and every surely-NaN-set m must show q_in == 1.0; any contradiction STOPs. Tested on records written by the 48ad6384 code with an injected NaN against the driver's independent attempt log (3a), identity on fixed-code records (3b), corner cases (4). The data gate of Job 2 (`data check`) runs the rebuild on every Job 1 run before training.
- **Standing rule.** Every guard on a carried quantity uses math.isfinite explicitly before any comparison; builtin min / max on a rate only after that test (L016, second occurrence class -> the machine checks above are the tests 1a-1e).

## 25. Job 2 fixes (spec NN2_3d_g7port_job2_fixes_spec.md v1) and Sanaa's 28 Oct clarification of ruling 3
- **Clarification (Sanaa via the coordinator, 28 Oct).** What matters is that in-loop training and online deployment are identical in everything the net sees. One function computes q_in; the scheme feeds that exact value to the net and writes it into the record; the trainer reads that field. The runtime formula stays as it was (online g7 unchanged); records and trainer follow it. At every pass, k = 0 included, capped and uncapped secants alike. Base records (no net) store the value the same function would have fed.
- **Implementation.** `rhem3.g7_q_in(k, qphi_u)`: k = 0: q_in = max(min(1, m), 1e-3); k >= 1 after a net pass: q_in = s_k = |d_k + c_{k-1}| / |D_{k-1}| (uncapped); k >= 1 after a pass with no net: q_in = qphi_k = |d_k| / |d_{k-1}| (uncapped). All secants. The trainer reads `q_in` only (`train.record_q`; a training record without it is refused), for out-of-loop and in-loop records, in the channels, the output scale, the record weight and the band tables. `rate` (the v3 label) is still written as before and read by nobody in training.
- **Job 1's q_in verified.** 48ad6384 writes `q_in = qphi_u if k > 0 else max(qphi, 1e-3)` with qphi = min(1, qphi_u): the same expression as the runtime line, same variables, same pass. Test 2c: on a 48ad6384 trace with the net in the loop, every fed q == its record's q_in bit for bit; on a no-net trace every q_in == g7_q_in of its logged gate secant. Exception: pass-0 q_in after a NaN pass (m = 1 made up), flagged by the loader (section 24).
- **Test 2b (fixed code, net in the loop):** q fed == record q_in == trainer q bit for bit; the trainer's q channel (train.n2_record) == the runtime q channel bit for bit, at k = 0 and k > 0.
- **Also fixed:** the constants normaliser over exactly the trained population (`train.n2_record`, shared by `_consts_n2` and `build_n2`, identity list checked); band tables with q[1.0,inf) (`train.BANDS_ALL`, validate uses it); drawn vs trained records per run (trainer log + manifest `per_run_*`; `data report` drawn_vs_trainable); keep_record refuses a missing placeholder (L026); new-record labels: q_unc / rho absent at pass 0 (None, never NaN), q_carried = m.
- **Not done here (outside the worktree):** the 1-D nn23 lane's defect-1 fix (spec ruling 2). The HOI working tree already carries an uncommitted 1-D NaN guard (nan_guard_20261028) by another lane.
- **Stamp.** `g7_stamp.py --only g7port_job2_train.slurm`: Job 2 restamped; g7port_job1_data.slurm and the smokes left byte-identical (the gates of the code ORCD Job 1 runs).

## 26. Spec v2 rulings (supervisor, 28 Oct, later): implementation
- **3' confirmed:** one function `rhem3.g7_q_in`; the scheme feeds it to the net and writes it as the record's `q_in`; the trainer reads `q_in` only. Pass-0 training q = max(min(1, m), 1e-3).
- **3'' (1-D parity, audit defect 3):** after a net pass the net gets min(1, s_k), s_k = |d_k + c_{k-1}| / |D_{k-1}| (as 1-D HOI rhem3.py:733, 779); runtime and record use the same capped value. After a pass with no net: qphi_k = |d_k| / |d_{k-1}| uncapped. This changes online in-loop behaviour whenever s_k > 1 (ruled). The base records (no net) are unaffected: their q_in is already g7_q_in (test 2c).
- **Placeholder at k = 0 = m never measured in the run** (the net would get the 1e-3 default). New records: placeholder = (k = 0 and m is None), with `placeholder_rule = 'm_unmeasured'`. Job 1's records (old "p still the 1.0 seed" rule): `data.rebuild_placeholders` replays m from the traces: m is measured by a FINITE gate secant at any pass k >= 1 (including a pass the rate test rejects), so flags change BOTH ways (1 -> 0 where a rate-rejected pass 1 measured m, 0 -> 1 where only a NaN pass "measured" it); undecidable attempts -> 1 (counted). Self-checks (STOP on any failure): the Job 1 stored flags are reproduced by replaying Job 1's own p rule; fixed-code flags equal the m replay and q_carried is present iff m was measured; q_in == 1e-3 exactly while m was never set; q_in == 1.0 exactly when m comes from a NaN pass (Job 1; those rows are q_in_from_nan, not trained).
- **Tests:** every float32 net-input channel (the tensor `models.Net.infer` feeds the net) and the output scale s are bit-equal between run time and the trainer's builder call on the record; the float64 builder outputs differ by <= 9e-16 (jax at run time vs numpy in training), below float32 resolution. Traces at gate 0 and gate 0.2 (gate-on, gate-off, net on after a gate-off pass).
- **Low items:** the tight off-switch refuses to train with a clear message (`train.n2_record`: SystemExit, its q_in is NaN); `data report` per run: reject_diverged, reject_rate_nonfinite and reject_diverged_job1_equiv = their sum (Job 1's code counted a non-finite pass as 'diverged').
- **Out of scope (supervisor):** the NaN-unsafe guards of the one-step sub-step loop (`_onestep_1d_solve`: `rate > picard_rate`) and of the tight path (`_passes`: `max(0.3 crate_p, rate)`) are left as they are: sub-steps are never trained on, and the tight rule is an off-switch.

## 27. Sanaa's pass-0 ruling (28 Oct, latest; SUPERSEDES the pass-0 parts of sections 25 and 26)
- **Ruling.** At pass 0 the net is fed q_in = min(1, p), p = crate_p, the carried pass-1 rate (the 1-D pass0_q='train'). For k >= 1 unchanged from section 26: after a net pass min(1, s_k), after a pass with no net qphi_k uncapped. Gate (m) and stop rule unchanged. One function, `rhem3.g7_q_in(k, crate_p, qphi_u, prev_net)`, for runtime, record `q_in`, trainer and loader.
- **Placeholder at k = 0 = p still its 1.0 seed** (no real pass-1 rate measured in the run): the original definition again (`placeholder = not _crate_measured`, label placeholder_rule = 'p_seed'). The m-replay and its `q_in_from_nan` flag (section 26) are removed.
- **Job 1's records.** Their stored pass-0 `rate` = min(1, p) = g7_q_in(0, p) (test 2c); their stored pass-0 q_in is the old m-based value and is NOT used. The loader (`data.rebuild_placeholders`) replays p in time order from the stored pass-1 rates with the scheme's own float operations, under Job 1's rule (NaN events included: p = 0.3 p) and under the fixed rule (real events only), and sets, per pass-0 record: placeholder (p still the seed), q_in = min(1, p_fixed) (stored value kept as q_in_stored), q_in_unknown = 1 where p_fixed is undecidable (an unseen attempt after which p is not re-anchored; not trained). Without a net p <= 1, so a real pass-1 rate q1 >= 0.3 sets p = q1 exactly and re-anchors both replays.
- **Self-checks (STOP):** Job 1's p replay == the steps trace's crate_p_start of every attempt and min(1, p) == the stored rate of every pass-0 row (bit for bit); Job 1's flag rule reproduces every determinate stored flag; while the two p replays agree, the rebuilt q_in == the stored rate; fixed-code rows: stored flag, q_in and rate == the replay; trace consistency as before.
- **NaN from a learned estimate (N3):** not applicable: rules 'g7' assert est = 'exact' (rhem3 RHEM3.__init__), so no n_n3_nan counter.
- **Tests:** every float32 net-input channel and the output scale bit-equal (run time vs the trainer's builder on the record), WITH standardised constants as a trained manifest carries them, at gate 0 and gate 0.2 (pass 0, gate-on, gate-off, net after a gate-off pass).

## 28. In-loop training WARM-STARTS from the out-of-loop net (Sanaa 28 Oct, for cost; replaces "fresh init")
- **Rule.** `train_loop_V` initialises from V's `train_oof` best checkpoint (the `--after` model, the same net that made the loop records). There is no fresh-init in-loop run. The ruling-4 `--warm-start` switch stays out-of-loop only; with `--loop` it is refused.
- **Checks (`train.warm_parent`, refuse = SystemExit before any data is read):** the parent manifest is complete, of this variant, out of loop, and names `weights_sha256`, which must equal the sha256 of its weights.pkl on disk; that sha must also be the loop-data net's (`require_after`). `models.save_net` now writes `weights_sha256` into every manifest. The in-loop manifest records `warm_start = {parent, parent_name, weights_sha256, parent_best_val, parent_best_epoch, consts: 'parent', init, consts_inloop_population}`; `check_model(loop=1)` fails unless that sha equals `data.loop_after_weights_sha256`.
- **Recipe: unchanged** (Adam 2e-3, wd 1e-6, StepLR x0.3 every epochs // 3 = 40, batch 32, 120 epochs, patience 40). The code had no warm-stage recipe. Flag for Sanaa: the 1-D nn23 warm stages (S4 / S6 / S8, `nn23_train.warm_plan`) use lr in {lr*, lr*/3, lr*/10} with epochs E*/2 (patience kept) -- a sweep, not one fixed reduced lr.
- **Normaliser: the parent's (mu, sd) are reused** for the four constant channels (the in-loop manifest's consts = the parent's). Why: the warm weights were trained on channels standardised by them; recomputing would change the input the warm net sees at epoch 0 (it would no longer start AS the parent), and the deployed loop1 net's runtime constants follow its manifest anyway. This is also the 1-D nn23 warm convention ("warm consts = the parent's standardisation constants"). The in-loop population's own (mu, sd) is still computed by `_consts_n2` on exactly the records `build_n2` keeps (the identity-list check stays) and recorded as `warm_start.consts_inloop_population`.
- **Tests (test_g7port test (d), the toy chain):** the warm-start initial weights == the oof checkpoint bit for bit (captured before the first Adam step); the manifest carries the parent sha (== the oof manifest's == the loop records' net); refusals: no parent, a missing manifest, weights bytes that no longer match their manifest sha, the wrong variant, --warm-start together with --loop.
- **Supervisor fixes (28 Oct, after the warm-start review):**
  1. `check_model` requires `weights_sha256` in EVERY manifest and verifies it against weights.pkl: an out-of-loop model without it fails at `train_oof`, before any loop-data GPU hours.
  2. An existing complete loop1 model is reused only if its `warm_start.weights_sha256` equals the current `--after` parent; otherwise REFUSED (move it aside to redo).
  3. Manifest `data`: `consts_source` ('own' out of loop, 'parent' in loop); `consts_population` is written only for own constants; in loop `consts_population_parent` (the parent's count) and `consts_population_inloop` (the in-loop records the ids check covers, whose (mu, sd) stay in `warm_start.consts_inloop_population`).
  - **Records only, no gate (Sanaa rules on the lr and on any "worse than parent" gate separately):** `warm_start.parent_val_epoch0` = the parent's loss on the in-loop validation set (val + val_loop, the in-loop channels and weights) before training, by `train.val_loss`, now THE single validation functional (fit's early-stopping loss calls it too); logged next to the loop1 best val. `warm_start.consts_drift` = |mu_inloop - mu_parent| / sd_parent per constant, logged too.
  - Tests (test (d)): the records present and the drift formula; check_model fails a manifest without the sha and warm_parent refuses it; a stale loop1 model from another parent refused, the same-parent model reused; the fresh init differs from the checkpoint (the bit-equality test is not vacuous). test (c) one-step / fit vs 1-D and resume bit for bit still pass after the val_loss refactor.
  - **Resume tied to the parent (28 Oct):** fit's resume config now carries the warm parent's `weights_sha256` (in-loop runs only; the out-of-loop config is unchanged), so a partial loop1 state written under another parent refuses to resume (RuntimeError 'another configuration'; move the state aside to restart). Test `test_c_resume_refuses_another_parent`.

## 29. In-loop stage: warm-stage recipe and the fallback gate (28 Oct night; spec text to be updated by the supervisor)
- **Warm-stage recipe (supervisor default unless Sanaa overrides; the 1-D nn23 warm-stage convention as ONE run, not its sweep):** lr = lr*/3 = 2e-3/3 = 6.667e-4; epochs = E*/2 = 60; StepLR x0.3 every epochs // 3 = 20 (the same relative points); patience 40, batch 32, wd 1e-6 unchanged. `train_n2(loop=True, init='warm')` applies it; the recipe dict is printed on the run's log start line (`N2 <name>: recipe {...}`) and written to the manifest (`recipe`, `optimizer.lr`, `schedule.step_size`, `epochs`, `init_kind`).
- **Gate (Sanaa's ruling), `train.train_loop_stage` = CLI `train N2loop` (g7port_stages.sh train_loop_V):**
  1. `<V>_loop1_warm` = the warm stage (warm_parent, sha-checked; parent constants).
  2. Compare its best val with `warm_start.parent_val_epoch0` (both `train.val_loss` on the same in-loop val set, channels and weights).
  3. best val >= parent val -> event `warm_worse_than_parent` (log line + manifest `selection.event`) and, in the SAME stage (no stop, no exit), `<V>_loop1_fresh` = a fresh-init in-loop model: seed 0, lr 2e-3, 120 epochs, StepLR every 40, patience 40, its OWN constants recomputed on the in-loop population (`consts_source` 'own'); no warm parent.
  4. The selected model (warm if it passed, else fresh) is written as `n2_v3_3d_<V>_loop1`, the name val_loop reads, with manifest `selection = {event, selected, selected_model, reason, warm_best_val, parent_val_epoch0, warm/fresh model names and shas, fresh_best_val, selected_weights_sha256, gate}`. Both sub-models are kept. If the warm model passes there is no fresh run.
- **Resumable:** each sub-run resumes only its own fit state, whose resume config carries the init kind ('warm' | 'fresh') and the loop-data net sha; a complete sub-run is skipped; an existing complete `<V>_loop1` must carry the selection the gate gives now (else refused); an existing fresh model trained on another loop net is refused. A preempted fresh fallback resumes the fresh run (the warm run is complete and the gate decision is deterministic).
- `check_model(loop=1)`: warm models must name their parent = the loop-data net; fresh models must name the loop-data net and have no warm parent; a model without init_kind fails.
- **Tests (test (d), 4^3 toy):** the warm recipe reaches the optimizer (Adam step scalars: lr*/3, then x0.3, then the fresh run's 2e-3); the manifest's recipe; a forced "worse than parent" case (parent val patched to 0) runs the fresh model in the same stage call, selects it, writes it as the stage model (weights equal) and val_loop (validate.run) reads it; the pass case (parent val patched to 1e30) runs no fresh training; resume after a preemption in the warm branch and in the fresh branch == the uninterrupted stage, bit for bit (weights sha and history). The toy nets are too short to beat the zero net, so the test checks the model check's structural part only (wiring, no number).
- **Review fixes (fresh reviewer, 28 Oct night: FAIL on test vacuity only):** the structural model check in the test accepts ONLY the "not below the zero net" reason (a missing dir now fails it); the stage's written model dir (what val_loop reads) is compared with the selected sub-model (manifest sha, init_kind and weights) for both the fresh and the pass case. Code: a stale stage model without a selection is refused BEFORE any training; the fresh fallback seed is pinned to 0 (ruled); `train N2 --loop` is refused at the CLI (the in-loop round runs only as the gated `N2loop` stage). Open for Sanaa: a warm run whose every val is non-finite makes fit raise (the stage stops) instead of counting as worse-than-parent.

## 30. Selection after the fresh fallback (Sanaa 28 Oct, on top of 2af56860)
- **Rule (`train.select_after_fallback(pv, bv, fbv)`, used by `train_loop_stage`):** when the warm model failed the gate and the fresh fallback ran, the fresh best val fbv is compared with the parent's epoch-0 val pv (the same in-loop val set, the same functional `train.val_loss`; the fresh model's channels use its own constants, as ruled). fbv < pv -> fresh, event 'warm_worse_than_parent' (as before). fbv >= pv -> the LOWER best val of warm and fresh (warm on an exact tie), event 'both_worse_than_parent', logged and in the manifest selection with all three values (parent, warm, fresh). No extra training in any case. A non-finite value raises (the stage stops; open for Sanaa, as section 29).
- **Deterministic resume:** the selection is recomputed on every call from the two complete sub-models' manifests (warm best val + its parent_val_epoch0, fresh best val); an existing stage model must carry the same selected weights sha.
- **Tests (test (d)):** the pure rule (fresh passes; both worse with warm < fresh -> warm; with fresh < warm -> fresh; a tie -> warm; NaN raises); the stage with forced values on copies of the two complete sub-models (no training): both-worse warm < fresh selects warm, both-worse fresh < warm selects fresh, warm-worse / fresh-passes selects fresh with event 'warm_worse_than_parent'; each re-run gives the same selection; the real toy run with the parent val forced to 0 is now a both-worse case and selects the lower real best val; the pass case is unchanged (no fresh run).


## 31. NN1 / NN3 under the g7 port: code + tests (spec NN1_NN3_3d_g7port_spec.md v1; 28-29 Oct; nothing deployed)
- Design, data plan, job split, deviations and open rulings: `NN1_NN3_DESIGN.md` (this folder). Summary of the deviations (each with its reason there): NN1 recipe in StepLR/epoch form with the NN2 torch-Adam fit; NN1 12 per run (disk), per-run generator; NN3 every accepted step recorded, 42 per run drawn at load; NN3 torch-drawn init; NN1/NN3 fed raw crate_p, no placeholder exclusion; joint lr = parent lr / 3.
- **Scheme ruling needed (supersedes the "N3 not applicable" line of section 27 for the NN3 lanes only):** the in-loop NN3 lanes run est 'ml' under rules 'g7' through a SUBCLASS (`ml3d/g7/nn13_scheme.RHEM3NN`: built with est 'exact', switched after __init__); rhem3.py is unchanged; every file Job 2 sha-gates is byte-identical to HEAD (`g7_stamp.py --check --only g7port_job2_train.slurm` rc 0; the only tracked file changed is this LOG.md, which no job gates).
- NaN guard (L016): a non-finite NN3 output gives y_hat = 0 (e = e_bound, the 1-D ruled fallback), counted; a non-finite NN1 output is counted, the existing admissible() guard falls back to u_R.
- Review fixes (two fresh reviewers): selected stage models only as joint parents / joint-lane nets; check_model verifies the parent ON DISK (--after) and the lane nets; the data gate checks NN3 rows finite and positive; nets without a normaliser refused; validate fails on a missing zero_net_val or a non-finite record and lists every val cell no better than the zero net; the out-of-loop-net-on-loop-data validation is report only; the data digest no longer copies arrays; a joint parent without a recipe lr is refused.
- Declared, not changed: NN1 channels are built in jax at run time and in numpy in training: inputs bit-equal, float32 channels and constants bit-equal on the 4^3 toy (test b), float64 within 1e-12; at 64^3 a 1-ulp float32 flip is possible (as NN2, section 26). The a-priori gate is pooled; per-cell failures are listed (ruling open).
- Tests: `ml3d/g7/tests/test_nn13.py` (8 tests, 4^3 toy). Stamps: `job/nn13_stamp.py` (own slurms only). `init_n3_mlp9_seed0.npz` is gitignored (*.npz): commit with `git add -f`.
- Delta-review fixes (29 Oct): meta `counters` and `nonfinite` agree (nonfinite_counts runs before the counters copy; tested in every lane); check_model requires selection.selected_weights_sha256 == the model's own sha (loop and joint); every model / val .ok.json carries the weights sha256, Job 4's `need` checks it against the model on disk and refuses an .ok older than a .failed of the same stage (nothing deleted); the validate md line fails closed on a missing zero_net_val; test (f) refuses real resumes under another init kind and another parent.
- **Sanaa's rulings on the 10 open items of NN1_NN3_DESIGN.md section 5 (and the handback list) are PENDING.**

## 32. INCIDENT: Job 1's full-Newton FD gate failed on one noise-limited record; FD gate rule v2 (29 Oct; laptop code, nothing deployed or submitted)
- **Symptom.** Job 1 (Slurm 27092384, code 48ad6384) generated and checked every record, then stopped at its last gate: `data fdcheck --split val` exit 2 -> `status/data_oof.failed.json`. 23 of the 24 val FD records passed; TGV_V00.305_k0.0286 r0 failed with e_L = 7.7e-2 > tol_L = 1e-2. Job 2 cannot start without `data_oof.ok.json`.
- **Diagnosis** (`job1_results/FDCHECK_DIAGNOSIS.md` sections 1-2, read-only): the record is noise-limited, not a dL/du defect (high confidence, not yet proven). Its dL/du part is L_size = 4.8e-9 of the whole operator, its modelled noise floor noise_L = 8.7e-2 is above tol_L, and its absolute error e_L * L_size = 3.7e-10 sits with the passing TGV records (2.7e-10 to 3.5e-10). Across records e_L scales as 1/L_size (log-log slope -1.03): a fixed absolute floor set by SOLVE_TOL, not a relative formula error. Where the dL/du part is resolvable (L_size 6e-3 to 0.51) it matches its FD to e_L <= 4.8e-7. The worst absolute error over all 24 records is 1.8e-8.
- **Root cause (of the gate failure).** Rule v1 had no "inconclusive" outcome: noise_L only chose the reason text, so any record whose noise floor is above tol_L (any L_size below about 4e-8 at white noise) could only fail, whatever the code does.
- **Decisive confirmation (separate, in flight).** One GPU job sweeps SOLVE_TOL 1e-11 / 1e-12 / 1e-13 on that record (`diag_fdcheck/`, another agent; diagnosis section 4). Pre-registered rule: AUTONOMY_ORDERS_20261029.md item 3. The re-gate below is submitted ONLY on a NOISE verdict.
- **Action: FD gate rule v2 (`ml3d/g7/data.py`, FD_RULE = 'v2_inconclusive_eabs'; Sanaa's options A + B, diagnosis section 5).**
  - Per record (`fd_verdict`, from the stored numbers only; fd_one calls the same function): non-finite or missing e_L / e_L_frozen / full_vs_fd_rich / frozen_vs_fd_rich / L_size / noise_L -> FAIL (L016, never inconclusive). Option B: e_L * L_size > 1e-7 -> FAIL on every finite record, conclusive or not. Option A: 3 * noise_L >= tol_L or L_size < 1e-7 -> INCONCLUSIVE (counted, listed, excluded from pass/fail). Otherwise e_L <= tol_L -> PASS, else FAIL. New record fields: `inconclusive`, `reason` (now on every record), `eL_x_Lsize`, `status` (pass / fail / inconclusive / skipped), `fd_rule`. All rule-v1 fields kept. FD_L_MIN (rule v1's L_size >= 1e-10) is kept as a constant for the record, superseded by FD_L_RESOLVE.
  - Per split (`fd_split`): ok = at least one completed check AND no FAIL AND every family with a finished run has >= 1 conclusive PASS (no vacuous pass). Output adds n_passed / n_failed / n_inconclusive, the listed records, by_family, families_without_conclusive_pass, problems.
  - Re-evaluation: `data fdcheck --reeval --split S (--root DIR | --from-json F.json) --out F.json`. Reads the FD numbers Job 1 stored (run metas `meta['fdcheck']`, or a stored fdcheck json), recomputes nothing, writes nothing under the records root; each record keeps its stored verdict as ok_stored / reason_stored / fd_rule_stored ('v1'). An existing --out is kept under a name from ITS rule, `<name>.rule_<fd_rule>.json` (rule-v1 files: `.rule_v1.json`; then `.1`, `.2`, ...), never deleted or overwritten; the new file is written completely (`<out>.new`) before the old one moves aside; with --from-json P --out P, `source` names the kept input. --from-json is for inspection only: it sees only the families present in the records, the gate uses --root (every family with a finished run). Without --reeval, rule-v1 records are refused, and a rule-v2 record whose stored verdict differs from the recomputed one is refused (consistency).
- **Re-evaluation on Job 1's real numbers** (`final/json/fdcheck_val.json`, sha256 5d18113c..., copied into the test): 24 completed, 23 conclusive PASS, 0 FAIL, 1 INCONCLUSIVE = TGV_V00.305_k0.0286 r0 (both causes: 3 * noise_L = 0.26 >= 0.01 and L_size 4.8e-9 < 1e-7), 0 skipped; by family HOT 6/0/0, KH 6/0/0, SLABp 6/0/0, TGV 5 pass / 1 inconclusive; max e_L * L_size = 1.8e-8 (SLABp Ts1.12 r1) <= 1e-7. Split verdict: PASS. Every other record keeps its rule-v1 pass.
- **Re-gate job (prepared, NOT submitted):** `job/g7port_job1_regate.slurm`, one CPU job (mit_normal, --exclude=node3006, 4 cores, 32 GB, 4 h), sha-stamped (g7_stamp.py), dry-run mode, no heredocs. Read only on the records: `data check` train / val (the stage gate AND Job 2's loader placeholder rebuild, data.rebuild_placeholders, on every g7 run; its per-run lines are echoed into the job log) -> `data fdcheck --reeval --split val` (Job 1's json/fdcheck_val.json kept as fdcheck_val.rule_v1.json) -> `data report` train / val -> no file under the records root newer than the job's start mark -> only then `status/data_oof.ok.json` (Job 2's start condition, g7port_stages.sh line 67). data_oof.failed.json is kept. Check / report outputs go to json/regate/ and log/regate/ (Job 1's own files are not overwritten). It refuses to run if data_oof.ok.json already exists or data_oof.failed.json does not. Dry run on the laptop: 36 sha ok, rc 0.
- **Pins.** data.py changed, so: `g7_stamp.py --only g7port_job2_train.slurm --only g7port_job1_regate.slurm` (Job 2: only the data.py line changes) and `nn13_stamp.py` (both NN1 / NN3 slurms gate data.py: only that line changes). `--check` rc 0 on both. **`g7port_job1_data.slurm` keeps its 48ad6384 pins on purpose**: it is the historical record of the code Job 1 ran (stale against HEAD by design; it must not be resubmitted with this tree). The smoke slurms are left as they were. g7port_stages.sh is unchanged (its Job 1 `fdcheck` call works under rule v2 for new records). `code_hash()` (data.py is one of its files) is only written into new metas, never compared, so Job 1's records are unaffected; new records will carry the new hash.
- **Tests:** `ml3d/g7/tests/test_fdgate.py` (11 tests, pure numpy, < 1 s): pass; inconclusive by noise (and 3 x noise_L == tol itself inconclusive); inconclusive by L_size (and the threshold itself conclusive); option B failure (conclusive, and inconclusive-but-B-failing); NaN / inf / None / missing in every gated key -> FAIL, never inconclusive, and the split fails; skipped and the tol_L contract; a family with only inconclusive records, a family with a finished run and no record, nothing completed -> split FAIL; old-rule records refused without --reeval and an inconsistent stored verdict refused; re-eval on Job 1's real numbers in memory (pure, idempotent), through the CLI from the json (old file byte-identical under the new name, a second run keeps the first v2 file as .rule_v2_inconclusive_eabs.json, then .1; --from-json with --root refused) and through a run-meta root (records' bytes and mtimes unchanged; an extra family with no record -> exit 2). The re-eval numbers are checked against independent values from the diagnosis (r0 e_L * L_size 3.7e-10, max 1.8e-8). Existing g7 tests that touch the FD check: test_g7port.py test_h_fd_one_discriminates_and_is_positive (reason now starts with the v1 text plus the numbers), test_d_order_and_toy_wiring, test_h_failed_run_keeps_the_chain.
- **Standing rule.** A gate whose noise model can exceed its tolerance must have an inconclusive outcome, with a per-family conclusive-pass floor so it cannot pass vacuously; a NaN is never inconclusive.
- **Review (fresh Opus reviewer): FAIL on one blocking item, fixed.** The new FD helper `_fin` had silently replaced the loader's module-level `_fin` (data.py:533, used by `_ev` / `_timeline` inside `rebuild_placeholders`, sha-gated): a malformed pass-1 rate would have become a 'fake' event instead of raising. Renamed `_fd_fin`, used by fd_verdict only; the loader's `_fin` is back to its 48ad6384 behaviour. Notes fixed: the factor-3 comment (e_L / noise_L reaches 1.42 among TGV records, 34 on HOT where e_L is not noise-limited; FDCHECK_DIAGNOSIS.md lines 59 / 273 state "two passing records 1.42 / 1.11", which holds for TGV only -- that file is the supervisor's, not changed here), kept-file naming by rule and write-before-move, `source` on --from-json P --out P, --from-json with --root refused, a TypeError-safe problems line, the tautological identity test dropped (L008), the noise boundary tested, tests use tmp_path. Left as noted: the read-only proof compares a home-filesystem mark with /orcd/pool mtimes (seconds of clock skew against hours-old records: harmless) and walks the records tree once (inside the job, not a login node).

## 33. FD-check confirmation driver (diag_fdcheck/, 29 Oct; new files only, no existing file changed)
- **What.** `diag_fdcheck/fdcheck_tgv_r0.py` + `fdcheck_tgv_r0.slurm` + `stamp_fdcheck.py` + `test_fdcheck_tgv_r0.py`. Design: `job1_results/FDCHECK_DIAGNOSIS.md` section 4; rule: AUTONOMY_ORDERS_20261029.md item 3. Reruns Job 1's failed FD check (TGV_V00.305_k0.0286 r0, r_0) at SOLVE_TOL 1e-11 / 1e-12 / 1e-13 x eps_rel {1e-2, 3e-3, 1e-3, 3e-4, 1e-4} x {white seeds 1-4, smooth energy row}; history rebuilt by marching (asserts un <= 1e-12, d vs dup <= 1e-10, Lfresh 1); Job 1's own data.fd_one rerun; a copy of fd_one that must equal it at (1e-12, 1e-3, white1); measured dA-side and FD-side floors against 1e-13; per-cell solve log; verdict on (white1, 1e-3) by the pre-registered rule, forced to INCONCLUSIVE if the verdict cell's solves miss their tolerance and to UNTRUSTED if the copy check or a bookkeeping check fails or a gated file changes during the run (raw rule outcome kept).
- **Provenance (L017).** GATE = the 48ad6384 bytes of 59 files: Job 1's 35 sha-gated files (its slurm at 48ad6384, without g7port_stages.sh) + 24 modules Job 1 imported ungated (E6/E1/E3/E4/E12/E15/E17/X3/cost_step_count/krylov_builtin code, integrators __init__ files), found by the laptop run of the real path. Written by `stamp_fdcheck.py` from `git show 48ad6384:`; any difference -> exit 4 (also in the dry run), and an imported module with other bytes -> exit 4 before the sweep. The slurm sha-pins the driver.
- **Tests** (laptop CPU, in a `git archive 48ad6384` tree with this folder copied in, since the driver refuses HEAD's data.py / rhem3.py): rule on synthetic inputs (every branch and boundary); toy 4^3 end to end from a record written by data.generate (un and d bit-identical, fd_one rerun == stored, copy == fd_one); the REAL TGV_V00.305_k0.0286 point at 8^3 through JAX-Fluids and MG-GMRES (solve residual tracks SOLVE_TOL: worst 1.4e-12 / 3.0e-13 / 2.0e-14); gate refusal on one changed sha; stamps current.
- **Resolved errors (this session).**
  - A setup command of mine contained an unneeded `rm -rf` of a scratch folder that did not exist yet: denied. Not worked around: the command was reissued without any deletion. Standing rule: no deletion in any command, even of scratch.
  - `stamp_fdcheck.py --check` reported STALE right after stamping: the gate block was written with embedded newlines but compared line by line. Fixed: one list element per line.
  - pytest could not open the test under the scratchpad (Windows path > 260 chars). Tests run in a short-path copy (`%TEMP%\fdc48\SI`).
  - The 48ad6384 extraction lacked the experiments-tree modules (kb_common ...): the laptop runs point INTEGRATORS_EXPERIMENTS at the main tree (equal bytes to 48ad6384 for all 24 modules, checked) and the extraction carries copies so the gate sees them.
  - In one pytest process the toy test left jaxfluids_heat.SOLVE_TOL at 1e-11 and the next make_case assertion fired. Fixed: main() restores 1e-12 in a finally.
  - Fresh Opus reviewer: (B1) slurm pin stale after a late edit -> restamped last + stamp test; (B2) verdict could read NOISE with failed premises -> override to INCONCLUSIVE / UNTRUSTED, raw kept, verdict-cell solve log; (4) verdict cells first (phase A), per-cell NUMERIC_ERRORS guard, 3.5-h wall budget for the rest, requeue: a done json is not redone, a partial one is kept renamed, a third attempt refused; (5) Lfresh asserted, un bit-identity and Job 1's d_recompute_rel reported; (6) every refusal writes a STOP status json; (7) venv / third-party files excluded from the import stamp. Not changed: REAL ERROR label for any e_L(1e-13) >= 0.05 (as pre-registered; both mean STOP).
- **Flag for the supervisor (rule, not code).** If e_L at 1e-13 reaches the FD truncation floor (Job 1: Richardson change 0.2 %), the drop 1e-12 -> 1e-13 can be < 3x while e_L << 0.02; the rule then says INCONCLUSIVE (seen on the toy and at 8^3, where e_L is truncation-limited at 4e-7 / 1.6e-8). Read the floors and other cells alongside.
- **Takeover (29 Oct, second agent).** ORCD state at takeover (read-only): queue empty; since 28 Oct 22:00 only Job 1 27092384 (FAILED, 08:40:38); diag_fdcheck not on ORCD; plot job 27170751 not in the queue (nothing to cancel). Laptop smoke rerun in the 48ad6384 extraction (u1venv jax CPU): 4 passed, 1 skipped (the stamp test needs a git checkout; `stamp_fdcheck.py --check` run in the worktree instead: rc 0; driver sha 6d26434f... == slurm pin). Second fresh Opus reviewer: no blocking items.
- **Resolved errors (takeover).**
  - The first ORCD state query failed twice (mux "Broken pipe", then a hang after the banner); the third, with `ssh -o ConnectTimeout=20` under `timeout 90`, answered. Standing rule: every ORCD call has a client-side timeout.
  - The smoke rerun under the system Python failed (no jax): rerun with u1venv. Standing rule: laptop jax tests name the u1venv interpreter explicitly.
  - Deploy order: the orders said deploy cbebdd00 + diag, then run the confirmation. But cbebdd00 changes data.py / rhem3.py / models.py / train.py / validate.py, and the driver refuses any non-48ad6384 bytes (exit 4). Resolution: deploy ONLY diag_fdcheck/ (partial `--paths`) onto the main tree, which still holds Job 1's 48ad6384 code. The dry run proves the 59 gates. The full deploy of the commit for the re-gate / Job 2 happens after the confirmation job ends.
  - **ORCD dry run STOP (rc 4) on an ungated module.** `experiments/E17_tgv_linear_weights/code/e17_gpu.py` on ORCD is 66257361..., not the 48ad6384 git bytes c6b4d359... All 59 gated paths were hashed on ORCD in one call, and this was the only mismatch. Root cause: the gate assumed that the git 48ad6384 bytes of the 24 ungated modules are what Job 1 imported. For this file they are not. The ORCD copy is the E17 lane's uncommitted 9 Oct fix (stage order, poly_tests record), ORCD mtime 2026-10-09 10:30:51 -0400. That is before Job 1's start (2026-10-28T13:52:30), so Job 1 imported 66257361. Action: `stamp_fdcheck.py` gains ORCD_RAN, which pins the ORCD sha for such a file (admitted only when its mtime precedes Job 1's start), and both tables were restamped (driver sha d6cad5a8...). The laptop tree carries the fetched ORCD copy: 4 passed, 1 skipped; `--check` rc 0. Standing rule: a provenance gate for modules a job imported ungated pins the bytes on the cluster that predate the job, never the git bytes by assumption; hash every gated path on the cluster before the first dry run.
  - **INCIDENT: a deletion by the launcher (29 Oct, confirmation job 27193577).** While fetching the result, the Sonnet launcher ran `rm -f` on `fdchk_tgv_r0.raw`, a local scratch file it had written itself (a duplicate fetch of `out/fdchk_tgv_r0.json`). Nothing else was deleted, and nothing on ORCD or in the repo was touched. The fetched `fdcheck_confirm/fdchk_tgv_r0.json` (175404 bytes), the job log and monitor.txt are intact. Root cause: the agent treated its own temp file as exempt from the no-deletion rule. Standing rule: no deletion of any file, including an agent's own temp or duplicate files, unless the file is first listed and the deletion approved. Leave duplicates in place, or write to a new name.

## 34. Confirmation job 27193577 verified; e17_gpu.py ORCD-vs-git diff; deploy ruling (29 Oct, Opus lead)
- **Verdict NOISE, verified from the fetched json (`job1_results/fdcheck_confirm/fdchk_tgv_r0.json`, status done, node1805, deployed e811f3cb, driver d6cad5a8..., 59 gated files at 48ad6384 bytes).**
  - (a) Rebuild: 56 steps to t 0.46676; un_rel_max 0.0, un_bit_identical true (tol 1e-12); d vs dup 0.0 (tol 1e-10), Job 1's d_recompute_rel 0.0; Lfresh 1.0; the driver asserts these before the sweep and the run reached status done. data.fd_one rerun at 1e-12: e_L 0.0766047 = stored (rel diff 0.0); copy check rel diff 0.0; identities_ok true; no caveats.
  - (b) Sweep complete: 75 / 75 cells = 3 tols x 5 eps_rel x 5 directions (white 1-4, energy), all unique, 0 skipped, 0 eps shrinks, 0 truncated cells; 15 dA rows. Wall 387 s (rebuild 132 s, 75 cells 114 s at 1.2-1.7 s each, fd_one 9 s, dA 6 s). Why not 2 h: the estimate was a wall budget (3.5 h) sized on laptop CPU timings; on the L40S each MG-GMRES solve converges in <= 11 iterations and one cell is 24 solves, so the sweep is ~2 min. Nothing was cut short.
  - (c) Tolerances applied: worst achieved solve residual per tol = 4.9e-12 / 5.0e-13 / 5.0e-14 (ratio 0.49-0.50 of the requested 1e-11 / 1e-12 / 1e-13), 0 unreached, 0 at maxit, 600 solves per tol; verdict-cell solves 4.0e-12 / 4.9e-13 / 4.2e-14.
  - (d) Rule (orders item 3): white seed 1, eps_rel 1e-3: e_L 0.9095 / 0.0766 / 0.00417; e_L(1e-13) <= 0.02 and drops 11.9x, 18.4x >= 3x -> NOISE. verdict_raw = verdict. Consistency: across cells e_L tracks the modelled noise floor noise_L (e.g. 1e-13, eps 1e-4: 0.093 vs 0.0875; 1e-12, eps 1e-3: 0.0766 vs 0.087), and e_abs = e_L * L_size falls ~10x per decade of SOLVE_TOL (6.3e-9 / 3.7e-10 / 2.0e-11). The white eps 1e-4 cells labelled "REAL ERROR" in `others` are the 1/eps noise growth (noise_L 0.0875 at 1e-13), not a formula error.
  - Flag (not a stop): the smooth energy direction sits at e_L ~8e-4 at 1e-12 and 1e-13, flat in eps 1e-2..1e-4 and in tol (absolute 6.4e-12 on L_size 7.85e-9). Neither noise (it would fall with tol) nor FD truncation (it would scale with eps^2). 12x below tol_L 0.01; worth one look by Sanaa (possibly a frozen-term / analytic-L_size bookkeeping difference: L_size vs L_size_analytic differ by 1.7e-4 relative on white1).
  - Note: at 1e-13 the dA / RL floors read 0.0 because 1e-13 is the reference itself (self-reference, not a measured floor).
- **e17_gpu.py ORCD vs git** (ORCD 66257361..., mtime 9 Oct 10:30, fetched read-only 29 Oct, = ORCD_RAN pin; git 48ad6384 = HEAD = c6b4d359...). The ORCD copy is the E17 lane's uncommitted 9 Oct fix. Differences, all in the E17 study driver: (1) `entries()` stage order PROBE before REF4/REF2; (2) `recon_tests` records output_shape / n_nonzero and marks impulse_response_axis0 as record-only; (3) new `poly_tests()` (layout-independent polynomial check of the upwind-5 reconstruction) and two poly gates in run_setup's checks, the old impulse gate kept as a `_record` check; (4) `run_ref` returns not_run when the plan is missing. NOT changed: `UPW`, `make_upwind5`, `register_upwind5`, `make_linstate` -- the only parts the 3-D lane imports (ctx16.make_ctx calls register_upwind5 and sets reconstruction_stencil = UPW). So the upwind-5 numerics are byte-for-byte the same function in both copies; Job 2 would get the same reconstruction either way.
- **Ruling (supervisor, 29 Oct):** do not overwrite e17_gpu.py on ORCD. deploy.sh does not ship it anyway (not under integrators / ml3d / experiments/S5_3d and not in deploy_extra.txt); no slurm in g7port/job or plots_nn_inputs gates it. To be committed to git by Sanaa / the E17 lane if wanted.

## 35. Regate 27196700 verified; Job 2 + plot job submitted; plot job FAILED on a 0/0 self-check (29 Oct, Opus supervisor)
- **Regate CPU job 27196700** (mit_normal, node2704, started 04:04 after 2 h pending, COMPLETED 00:12:24, exit 0, deployed 10ace2fa, 36 sha ok). Supervisor checks, from the fetched files (`job1_results/regate/fetch_27196700/`): (1) status/data_oof.ok.json written 04:16:29 (fd_rule v2_inconclusive_eabs); (2) fdcheck val re-eval: 24 completed, 23 pass, 0 fail, 1 inconclusive (TGV_V00.305_k0.0286 r0: e_L 0.0766, 3 x noise_L 0.261 >= tol 0.01, L_size 4.8e-9 < 1e-7); largest e_L x L_size 1.79e-8 (SLABp_Ts1.12 r1) <= 1e-7; every family has >= 5 conclusive passes; (3) data check train ok (72/72 runs, 0 failed, 0 problems) and val ok (24/24, 0 problems); (4) 96 placeholder-rebuild lines (72 train + 24 val), 0 ValueError, 0 flags changed (so none 1 -> 0), 0 ambiguous, 0 q_in differs, flag and rate self-checks = every candidate in every run; q_in undecidable 110 train / 10 val, unseen pass-1 events 443 / 102 (= the check json totals); (5) "JOB 1 RE-GATE PASSED", no "records root was written". Rebuild lines: `job1_results/regate/rebuild_lines.txt`.
- **Submit (one call, 04:37:54, Sonnet submitter, script `scratchpad/remote_submit_job2.sh`).** Duplicate guard clean (no g7port_job2 in squeue or in sacct since 28 Oct; 0 lane jobs); Job 2 dry run DRY_RC 0, 36 "== sha ok", 0 "== STOP", "JOB 2: ALL STAGES PASSED (dry)". Submitted Job 2 = 27206406 (mit_preemptable, started 04:39:37 node4401) and plots = 27206407 (RUNGS=r1).
- **INCIDENT: plot job 27206407 FAILED (rc 1, 2:52, node3106).** Symptom: `nn3d_plots.py:366 plot_nn2` AssertionError {'sd_vs_stored': nan, 'su_vs_stored': nan, 'channel0_4_times_sd': 9.8e-18, 'picard_raw': 5.1e-17}, with RuntimeWarning "invalid value encountered in divide" at lines 360-361. Root cause (from the code): the self-check is relative per variable, `max|sd - stored| / sd` with `sd = max|dup|` over each variable's field; a variable whose increment is identically 0 gives 0/0 = NaN and NaN < 1e-12 is False. The two absolute checks are at round-off, so the data agree; this is a check bug, not a data bug. It fired on the first record after the 12 KH cases, so most likely the first SLABp (slab, plane-symmetric, transverse momenta exactly 0). Output: 36 NN2 PNGs (6 HOT + 6 KH cases x E/rho/rhov), no CAPTIONS.md, no NN1/NN3. Fetched to `job1_results/regate/plots_png_27206407/` (tar kept) and copied to `Downloads/3D_NN_inputs_targets/NN2/`. Action: NOT fixed and NOT resubmitted tonight (orders: Opus code + tests + fresh reviewer; the supervisor's brief has no plot resubmit). Proposed fix: guard the denominator as the picard check does (`/ np.maximum(sd, 1e-300)` with an absolute test where sd == 0, or test `|sd - stored| <= 1e-12 * max(sd, tiny)`). Standing rule: every relative self-check guards a zero denominator (a NaN must never decide an assert).

## 36. In-loop draw interface (spec NN2_3d_inloop_highq_draw_spec.md v2 + v3; 29 Oct, Opus coder, DRAW lane only; NOTHING deployed)
For the Job 2N (Newton) and Job 2P (Picard) agents to build on. They call this code; they never edit data.py / train.py /
g7port_stages.sh. Laptop code in the worktree (branch g7port-3d), uncommitted until review.
- **Flag (the whole interface).** In-loop data: `python -B -m ml3d.g7.data generate --split train_loop|val_loop --case C
  --root R --variant V --data-rule g7 --net <oof model> --loop-draw qquota`. The gate of those splits takes the SAME flag:
  `python -B -m ml3d.g7.data check --split <x>_loop --root R --variant V --data-rule g7 --loop-draw qquota --report F`.
  Without the flag, check only checks the loop runs' train_draw if asked, and generate draws `thirds`, today's draw,
  bit-identical. Test 1 shows this on 300 chained runs against a verbatim copy of the b4cdb5e3 draw; test 4 on a
  recorded toy run that is redrawn. Base splits (train / val) are never redrawn: `--loop-draw qquota` on a base split is REFUSED
  (SystemExit) in generate and check. Python: generate / generate_run / check(..., train_draw='qquota').
- **Band quantity (spec v3, Sanaa).** `q_band = max(qphi_unc, q_D)`, from the candidate's stored scalars, all written
  during the run and so known at draw time. q_exact is never used: it needs u*, which comes after the draw.
  - qphi_unc is the record's q_unc: the uncapped Phi gate secant of pass k (rhem3 _passes_g7 qphi_u).
    - After a pass with no net: |d_k| / |d_{k-1}|.
    - After a net pass: |d_k - d_{k-1} + D_{k-1}| / |D_{k-1}|.
    - It is absent at pass 0.
  - q_D = |D_k| / |D_{k-1}|, with the net correction of pass k.
    - rhem3 writes ent q_D only AFTER the rate test passes (or on a Phi-first accept). A rate-test reject (rate > 1, the
      4th slow pass, a non-finite rate) raises first, so q_D is absent exactly on the passes that matter.
    - The tested value is stored as ent rate_tested: |D_k| / |D_{k-1}| on a net pass, |d_k| / |D_{k-1}| (= q_D, D = d) on a
      plain pass. Test 3b pins this against rhem3's source.
    - So q_D := the stored q_D, else rate_tested (review C, finding 1). Without this fallback, no pass the net made
      diverge would ever reach the q >= 1 band.
    - At pass 0 it is the carried min(1, p), read as "the other one alone". Alternative reading for Sanaa: both missing at
      pass 0. For a placeholder (p still its 1.0 seed) it counts as absent.
  - Only finite values are used.
    - A present but non-finite secant, or a non-finite stored |d_k| ('d') or |D_k| ('D'), means 'divergent': q = inf, so
      the q >= 1 band.
    - One absent: the other is used.
    - Both absent: 'missing'. The record goes to the lowest band and is counted.
  - Out of loop (no net), q_D = qphi_unc at k >= 1.
  - Note: after a net pass the scheme's qphi is the secant above, not the literal |d_k| / |d_{k-1}|. That literal ratio is
    not a row field (it could be rebuilt from consecutive rows' ent d within one attempt). If Sanaa means it literally,
    say so.
  - Code: data.q_band(c) -> (q, 'finite' | 'divergent' | 'missing'); data.cand_band(c) = its band.
- **Bands and quota.** Edges QQ_EDGES = (0.4, 1): band 0 = q < 0.4 or missing, band 1 = 0.4 <= q < 1, band 2 = q >= 1.
  - Unchanged from today: PER_RUN 18, kmax 6, 6 per time third, three-step candidates only (rejected and divergent
    attempts kept), the placeholder rule, and the chained generator.
  - Per-third targets [band 0, 1, 2], in time order: QQ_PER_THIRD = (1,2,3), (1,2,3), (0,2,4).
    - Per run that is 2 / 6 / 10 = 11.1 % / 33.3 % / 55.6 % (Sanaa's ruling, 29 Oct). Her two upper limits hold: at most
      15 % q < 0.4 and at most 35 % 0.4-1. The spare record goes to q >= 1.
    - The spread is as even as possible: every band differs by at most 1 between thirds. Band 2 is 3/3/4 and band 1 is
      2/2/2. Band 0 is 1/1/0, so its two records sit in the first two thirds.
    - These are targets when every band has enough candidates. Under shortfalls the routing below can push a band past
      its share; by design, the cap holds only when every band has enough candidates.
  - Inside a third: take min(target, pool) for bands 2, 1, 0. Then each band's shortfall, in the order 2, 1, 0, goes
    through QQ_ROUTE = {2: (1, 0), 1: (2, 0), 0: (1, 2)}.
    - q >= 1 short goes to 0.4-1 first (Sanaa). Then to q < 0.4, which is the supervisor's reading, flagged.
  - Every take uses the 1-D rule: rng.choice without replacement, or the whole pool when it is not larger than asked.
  - A third with <= 6 candidates gives all of them.
  - The run's shortfall is drawn from the remaining candidates of all thirds by the same pick. Its target is the run's band
    totals minus what was drawn per band, clipped at 0; any excess over the need is removed from band 0, then 1, then 2.
  - For the base splits the sub-step draw (s_<j>.npz, never trained) is unchanged. The '_loop' splits drop it; see the
    next item.
- **Slim in-loop records (Sanaa, 29 Oct).** ON with the same flag (`--loop-draw qquota`), so it applies to '_loop' splits
  only and the 2N/2P command lines do not change. Meta field `slim` = {substeps: false, dropped_arrays, variant}; data.SLIM_DROP.
  - (1) No sub-step records: sub_per_run = 0, so there are no s_<j>.npz and no one-step target solves. The sub-step
    candidates are still in candidates.json.gz and steps.json.gz, and are counted in meta (stats.sub_candidates,
    candidates_by_kind).
  - (2) Each record keeps only the target array its variant needs:
    - Picard drops the xN array but keeps all Newton scalars (newton_ok, d_recompute_rel, ...), which data.check's Newton
      gates read. The x_N solve still runs; skipping it as well would save GPU time but needs a check() change.
    - Newton KEEPS ustar. Proof from the code: train.keep_record skips any record without the ustar key (train.py:109),
      and data.check flags 'has_target but no ustar'. Dropping it needs a train.py change, which is outside this lane.
      The scalars q_exact and e_k are computed from u* at write time either way.
    - Plots: experiments/S5_3d/plots_nn_inputs/code/nn3d_plots.py plot_nn2 reads r['ustar'] AND r['xN']
      (lines 420, 447-448). It would fail on a slim Picard loop record, but experiments/S5_3d/plots_nn_inputs/code/make_all.py
      nn2_ineligible (lines 72-74) already skips any record without ustar or xN, and NN2_ROOT is the base set.
  - check() on a qquota split requires: slim present and matching the variant, n_selected_sub = 0, and no dropped
    array in any record.
  - Test 7 runs the whole toy chain with a REAL net in the loop, for both variants: out-of-loop train -> loop data
    (qquota) -> check -> train --loop -> validate. The base split still has xN and s_ files. It also shows the
    Picard x_N solve was really done (newton_ok 1 on some records), and that check reports a dropped array put back, or
    a sub-step count, as a problem. report gives trainable_newton = None for a slim Picard run (no xN to count).
- **Meta and report fields.**
  - Each run's meta gets `train_draw` ('qquota'; absent means 'thirds').
  - Stats: `q_band_names`, `q_band_def` (the rule in words), `q_band_candidates_per_third` and `q_band_drawn_per_third`
    ([third][band]), and `q_band_kinds_candidates` / `q_band_kinds_drawn` (finite / divergent / missing).
  - `data report --split <x>_loop --variant V --out F.json` adds per run:
    - the same counts, recounted from candidates.json.gz (a mismatch with the meta raises);
    - `drawn_vs_trainable.trainable_per_q_in_band` (train.keep_record, binned by the trainer's q_in, edges 0.4 / 1).
  - It also writes `F_q_band.json`: per (split, family, rung) candidates / drawn / trainable per band, plus per third.
  - The trainer and validate are unchanged. They still bin and weight by q_in, and their band tables still show q_in
    bands. So the draw's q_band and the trainer's q_in band can differ for a record when q_D > q_unc.
- **Chain safety for two concurrent jobs (2N and 2P).** Already independent per variant:
  - record_set(<x>_loop) = `n2_v3_3d_<V>_loop1`, so each chain is
    `<POOL>/records/n2_v3_3d_<V>_loop1/<split>/_chain.json`, one per variant and split.
  - Each loop chain starts from the base split's FINAL state (`n2_v3_3d_base/<split>/_chain.json`). That file is read only
    and has not been written since Job 1.
  - So the two variants draw from the same starting state but write disjoint files.
  - Guards:
    - a loop chain begun under one draw refuses another (`ch['train_draw']`, written when the draw is not 'thirds');
    - a run already drawn under another draw is refused (move it aside).
  - The one shared WRITE in the data path: families.build_context rewrote `<POOL>/records/_setup/<case>/*.json` with a
    plain open('w') on every make_case. It now writes a tmp file (host + pid) and does os.replace, with the same bytes.
    A concurrent ctx16 read can no longer see a truncated file.
  - The two jobs must still use variant-named status / json / log names. That is their lanes' job; see 'marks' below.
- **validate --regate (offered to lanes 2 and 3).** `python -B -m ml3d.g7.validate --regate --model M --splits S --also A
  --out J` exits 0 only if J is a passed validation of exactly M:
  - the same model path, splits and also;
  - ok true;
  - best_val equal to the manifest best_val;
  - the manifest weights_sha256, when the report carries one. New reports carry `weights_sha256`; Job 2's do not.
  - Purpose: a finished val stage (Job 2's val_oof_picard, for instance) is re-gated, not redone. validate.py had no skip.
- **Status marks (a convention for the job lanes; this lane writes none).**
  - Job 2's stage names are variant-suffixed: train_oof_V, val_oof_V, data_loop_V, train_loop_V, val_loop_V, with
    status/<stage>.ok.json and .failed.json.
  - Data gate reports should be named per variant AND job, e.g. json/check_<split>_<V>_job2_<V>.json. The base re-gate
    of both jobs would otherwise both write json/check_train_<V>.json; that is distinct by V, but name the job too.
  - Read only for both jobs: status/data_oof.ok.json, the base records, and the other variant's models.
  - Job 2P must never call `train N2` for picard. It should require status/train_oof_picard.ok.json + `train check`.
- **Handed over (drafts, NOT this lane's deliverable; stale pins).**
  - experiments/S5_3d/g7port/job/g7port_stages_v.sh: one variant V's stages, regate-or-run val, picard never trained,
    variant-named outputs.
  - g7port_job2n_newton.slurm and g7port_job2p_picard.slurm: 37 gates; they source stages_v.sh.
  - The dry-run test and the g7_stamp EXTRA diff (per-slurm extra gated files), under the coder's
    scratchpad/handover_2n/. g7_stamp.py itself is back at HEAD.
- **Expected in-loop band mix.** Estimated from Job 1's out-of-loop candidates (q_unc > 1 counts per third). About 290 of
  1296 train_loop records would have q >= 1 (22 %, limited by availability: HOT and SLABp runs have few q >= 1 passes),
  against about 100 / 1296 (8 %) in the base draw, so about 15 % for train + train_loop (dilution accepted by Sanaa).
  In the loop, q_band also catches passes the net made diverge (rate_tested = |D_k| / |D_{k-1}| > 1). Those passes are by
  construction absent from Job 1's out-of-loop numbers, so this estimate is a lower bound. The real counts come from the
  report.
- **Files and sha256 (final, FROZEN; 29 Oct 17:16, 2 / 6 / 10 + slim loop records).**
  - Changed: ml3d/g7/data.py `ff12b0afe39bd4fbf9c572e54d75d5fbe73013ba7ab5d7ce53f69cb4ac89373e`; ml3d/g7/families.py
    `0f1cba785cd36dbca5340a12bc4aab6304f99fc479150d33fcbb87996688faab`; ml3d/g7/validate.py
    `57ad0d2d4d2b89a6bb1a3919f60d8dc76984f63f464d8cdc6ebb479ddb91ccbd`.
  - Unchanged (= Job 2's pins): train.py 56243601..., features.py 2d3c8ad0..., models.py 202cf44e..., g7port_stages.sh
    f7ba35cd....
  - New test: ml3d/g7/tests/test_qband_draw.py (7 tests, all passed on the frozen code, 682 s).
  - The load path of data.py (iter_passes, runs, read_row, rebuild_placeholders, apply_rebuild) is unchanged (reviewer
    B, AST compare), so the out-of-loop fit digest, and with it the Newton resume, is unaffected.
- **Reviews.** Four fresh reviewers:
  - A: diff vs spec (v2).
  - B: independent re-derivation. 40,000 random lists, 0 disagreements; the default draw on 20,000 inputs is
    byte-identical to HEAD.
  - C: v3 q_band. It was BLOCKING on the stored q_D; after the fix, its re-review gave PASS WITH NITS.
  - Remaining limit: the net-on reject path is covered by the rhem3 source contract (test 3b) plus synthetic cases. No
    toy run with a real net exists.

## 37. Switch runbook for Job 2P only; watch script; INCIDENT: a laptop test reached ORCD (29 Oct, Opus integrator)
- Plan (Sanaa, 29 Oct): Job 2 runs on until val_oof_newton.ok.json; then it is cancelled before its old-draw
  data_loop_picard; then Job 2P only (2N not tonight). Runbook `SWITCH_2P.md` (SWITCH_2N_2P.md kept, superseded).
  Laptop watch `job/watch_job2_cancel.sh`: one ssh call per 3 min (20 per hour), the conditional scancel inside the
  poll call that first sees the mark. Old-draw leftovers are moved to `$POOL/quarantine/job2_oldraw_<time>/`, never deleted.
- 2P restamped on the frozen slimming data.py ff12b0af...: 37 gates current; test_job2P_picard_loop.py 25 passed (u1venv).
- Watch script tested locally with a fake HOME and fake squeue/scancel/sacct (WATCH_LOCAL=1): 8 / 8 checks pass.
- **INCIDENT.** Symptom: a second local test, meant to exercise the wsl/ssh quoting with a fake `wsl.exe` and `ssh` put
  first on PATH, printed real ORCD state (train_oof_picard ok, Job 2 RUNNING). Root cause: Git Bash ran the real
  C:\Windows\System32\wsl.exe, not the fake script named wsl.exe, so two real ssh orcdw calls went out (17:23, 3 s
  apart). They were read only: val_oof_newton.ok.json did not exist, so the conditional scancel did not fire.
  Action: stopped; not repeated. Standing rule: a laptop test of an ORCD-calling script never relies on PATH shadowing
  of wsl.exe; use the script's own local hook (WATCH_LOCAL=1) or a hook that replaces the whole call function.

## 38. Both in-loop jobs together (Sanaa, 29 Oct, later): 2N restamped, runbook SWITCH_2N_2P_final.md (Opus integrator)
- 2N restamped on the frozen data.py ff12b0af...: 37 gates, `--check` rc 0. The 36 shared gates equal 2P's.
- **INCIDENT (test fixture).** Symptom: test_job2N_newton_loop.py gave 8 passed + 3 errors (1b, 5, 5b) in the
  `old_tree` fixture: data.py ff12b0af... != Job 2's pin 865f10d3.... Root cause: the fixture exported git HEAD as
  "Job 2's code"; true until the slimming commit changed data.py after 30be0cb1. Its own 36-pin assert caught it.
  Action: the fixture exports `J2_REF = '10ace2fa'` (Job 2's deployed commit, section 35; data.py 865f10d3 there) and
  still asserts all 36 pins. Then: 11 passed (u1venv). Standing rule: a test that stands for a DEPLOYED job's code
  exports that job's commit, never HEAD.
- From the code: 2N re-gates Job 2's finished train_oof_newton (ok mark + `train check`; a rerun of `train N2` on a
  complete model is a no-op, train.py 533-541) and val_oof_newton (ok mark + `validate --regate`, same splits/also). 2N's guard
  allows 2P and 2P's guard allows 2N. 2N's `haveok` does not check the mark's writer: the runbook's step 2c checks that
  no newton_loop1 records/models/marks exist (Job 2 never reaches data_loop_newton: VARIANTS="picard newton").

## 39. NN1 that predicts u0 itself: one packed job (Sanaa 30 Oct; branch nn1u-3d-20261030 off 3f9ffb32; Opus coder)
- Order: out- and in-loop NN1 in 3-D, 4 arms (absolute u0 = m + sigma g / increment u0 = u_n + s g) x (inputs R / free),
  3 seeds each, 3-D NN1 recipe, no sweep; selection by val loss; cost to converge reported (verdict). Plan
  spec/NN1_3d_u0_direct_PLAN.md sections 9-10 (section 10 = the 30 Oct rulings and their reasons).
- Data finding (STOP reported, then approved): no existing record holds NN1's inputs (Job 1 r_*.npz hold u, un, dup,
  dup_prev, kappa, ustar, xN; the history spool is deleted; the 26 Oct NN1 records hold float32 correction channels only).
  Sanaa approved the base-lane NN1 data stage and the in-loop data runs.
- Cells: q > 1 (rate > 1 rejections in >= 10 % of steps, Job 1) OR design CFL > 1 -> 49 cells (38 train / 11 val), records
  incl. the steps after a sub-step fallback (after_fallback = 1) ~585. Why NN1 never ran after a fallback: rhem3.py:898-900
  resets e_prev, :1193-1194 forces the rational start on a first step, :1471-1482 a first step has no retry; the history
  stays Delta-t-uniform (:831). First-step override (RHEM3U) ON in the in-loop lanes (ruled).
- rhem3.py and every file the running 2P job gates are unchanged; models3d.py gains a float64 option (float32 path
  byte-identical to 3f9ffb32, tested). Own stamp nn1u_stamp.py writes only nn1u_job.slurm.
- Tests (laptop u1venv, 4^3 toy, real modules): run 2 = 9 passed, 1 failed (test 9: a 2-epoch toy A-arm net did not beat
  the mean-field zero net -> toy recipe raised). Fresh Opus reviewer: D1 BLOCKING (lazy u_R solved with L at the failed
  iterate) FIXED (_uR_now re-forms L at u_n; test 5b now a real forced rate fallback, lazy == eager bit for bit); D2 the
  free arms still build the u_R right-hand side in rhem3 -> measured apart (pre_nn1_wall) and declared in the start-cost
  table; D3 verdict now per band with base and lane accepted error, retries, 'n/a' on non-finite; D4 selection matches the
  ruled reject kinds exactly + attempt_rates > 1 (recount: still 49 cells, 0 changed); D5 q n/a counted per row; D6-D8
  fixed; gate = best val < own init val (plan 9.5; zero net reported). The post-fix test run was killed by the laptop's
  memory reaper after test 1: NOT rerun (rerun required before deploy).

## 40. The slab removed from the 3-D lane (Sanaa 30 Oct, final; ruling (i), minimal) (branch noslab-3d-20261030; Opus coder)
- Decision: family SLABp (case SLABprm) out of the 3-D lane; kept: H1, Q1a, HOT, TGV, KHr (training families HOT, KH, TGV).
  Why: zero-net job 27392497 (diag_zeronet/out/zeronet_val.txt) -- SLABp in-loop records carry ~95 % of the Picard
  in-loop val functional (val_loop SLABp zero 2.31 vs 0.004-0.03 for the others) and ~56 % of the training loss.
- Ruling (i): the out-of-loop nets (trained WITH the slab records) and Job 2P's in-loop records (made with the
  slab-trained out-of-loop Picard net, sha 58901b3c...) are KEPT; the slab is excluded only from (A) the in-loop N_2
  training + validation and (B) the NN1 u0-direct cell selection.
- Considered and DECLINED (item C, Sanaa 30 Oct): retraining the out-of-loop nets without the slab for full consistency
  (out-of-loop retrain ~hours; it would then strictly require regenerating the in-loop data with the new net in the loop,
  ~19 h for Picard). Consequence, stated: the in-loop round's warm parent and its loop-data net saw slab records.
- Code: ml3d/g7/famfilter.py (one definition, L009; default exclude SLABp, 'none' = every family; family from run meta,
  refused when missing (L010), cross-checked with the case prefix; unknown names refused). train.py: every pass
  (constants, train, val) filtered first; manifest data.family_filter (exclusion + per split/family read counts); fit cfg
  family_exclude when non-empty ('none' = cfg as before); a complete model of another filter is refused; check
  --exclude-families. validate.py: same switch, report family_filter, --regate requires the same filter, + the per
  (split, family, q band) rows after the full table. nn1u_data.select: --exclude-families (default SLABp), excluded cells
  listed with family_excluded, never selected; SELECT_RULE v2 (a v1 file is refused).
- Memory fixes folded in (result-neutral, stated): no-copy _digest (0bd786f1 cherry-picked, digest bit-identical, test
  ml3d/tests/test_g7_digest_nocopy.py) and the target-rms log line as a running float64 sum (a log number only; summation
  order differs at the 1e-16 level, printed %.3f). NOT done: Gv consume / band_table from Gv.
- Job 2PS (g7port_job2PS_picard_noslab.slurm + g7port_stages_2PS.sh + g7port_stamp_2PS.py): re-gates Job 2P's data (no
  generation; data_loop_picard ok mark of job2P, draw qquota required), OOF Picard net pinned 58901b3c..., trains
  N2loop n2_v3_3d_picard_loop1_noslab (warm, gate vs parent epoch-0 val on the SAME filtered val set, fresh fallback,
  selection), validates the new net on val,val_loop (+ train,train_loop) and the OOF net on val,val_loop, all filtered;
  marks train_loop_picard_noslab / val_loop_picard_noslab (job2PS, exclude_families), lock picard_noslab_writer.lock,
  run stamp json/stamp_job2PS_noslab_<id>.json; --mem=400G, --exclude=node3006; guard refuses while Job 2P is queued.
- Trained-population counts (the trainer's own kept records, zeronet_val.txt, same code path): train+train_loop 2525 ->
  1899 (HOT 624, KH 635, TGV 640; SLABp 626 out = 313 base + 313 loop); val+val_loop 840 -> 638 (HOT 209, KH 216, TGV 213;
  SLABp 202 out = 104 + 98). Held float32 channels ~52 GiB train + ~17 GiB val (was 69 + 23).
- NN1 job (nn1u_job.slurm / nn1u_stages.sh): EXCLUDE_FAMILIES (default SLABp) to select; marks carry exclude_families;
  status_nn1u_noslab/ json_nn1u_noslab/; footprint guard (pool nn1u sets / n1u models without our select mark -> STOP).
- In this tree the Job 2 / 2P / 2N / NN13 slurm gates are STALE on purpose (train.py, validate.py changed): those jobs run
  from their own trees only.

## 41. NN1 u0-direct job without the slab (part B finished; branch nn1u-noslab-3d-20261030 off f676999e; Opus coder)
- Base: part A's handover a6bd373b (select --exclude-families, SELECT_RULE v2, EXCLUDE_FAMILIES in the stages, tagged
  status_nn1u_noslab/ json_nn1u_noslab/, footprint guard) + A's a9ac0b0a / 4b84c213 / f676999e. The NN1 job therefore
  pins part A's train.py / validate.py / famfilter.py: it runs from its own new tree only.
- Added: ml3d/g7/famfilter.py is now sha-gated in nn1u_job.slurm (nn1u_stamp.py GATED; reviewer finding 1: the select
  stage imports it, a missing / edited copy passed every gate); 44 gates. nn1u_data: load_selection refuses a file without
  a family_filter stamp; selected_cells (every stage's cell source) REFUSES a selected cell of an excluded family; check
  flags any run of an excluded family present in the set and reports runs_per_family + family_filter; generate writes
  family_filter into every run meta.json. The filter stamp is also in every model manifest (data.family_filter),
  winner.json, and the feas / apriori / online tables.
- Recount from the measured Job 1 data (meta + steps of all 96 runs fetched read-only, nn1u_data.select itself, mode
  q_or_cfl): without the filter 49 cells (train 38 = HOT 5, KH 13, SLABp 7, TGV 13; val 11 = KH 4, SLABp 3, TGV 4);
  with the filter 39 cells (train 31 = HOT 5, KH 13, TGV 13; val 8 = KH 4, TGV 4). Records at 12 per run: ~585 -> ~465
  (train ~453 -> ~369, val 132 -> 96). Job 1 wall of the selected cells (march + targets): 11.9 h, the slab's 0.96 h of it
  (8 %): data lanes ~-8 %, training (records) ~-20 %; disk (~0.1 GB per record) base + loop + val ~129 GB -> ~102 GB.
- Pool checked read-only before submit: no records/nn1u_3d_*, no models/n1u_* (27392201, the unfiltered job, was
  cancelled while PENDING). 27386074 is the costing job (c3d_reuse), not an NN1 job.
- Submit (after part A's 2PS job is in the queue):
  cd ~/s5_trees/<commit8>/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/job && sbatch --dependency=afterany:27386074 --export=ALL,S5_CODE_ROOT=$HOME/s5_trees/<commit8>/Stable_implicit_ML_augmented_time_integration_scheme nn1u_job.slurm
- Tests (laptop u1venv jax CPU, short-path export of this tree): test_famfilter_nn1u.py + job/test_nn1u_noslab_dry.py
  5 passed (11 s; incl. nn1u_stamp.py --check rc 0 and the DRYRUN of nn1u_job.slurm with the filter); the full
  test_nn1u.py (the section-39 deploy gate) 9 passed, 1 skipped ((8), needs NN1U_HEAD_MODELS3D), 740 s.
- Review: fresh Opus reviewer, blocking findings 1-4 / 7 fixed as above; delta re-review: no blocking findings.
