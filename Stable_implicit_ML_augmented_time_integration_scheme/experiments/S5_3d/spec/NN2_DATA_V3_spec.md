# NN2 data v3: training data for the pass net from the new plain-Picard scheme (g10p), 3-D, high q

Version v0.2 (9 Nov 2026, ~22:15). Built and tested; the GPU job is NOT submitted. Gate: the g10p phase-1 test (job
28540274, spec G10_STOP_FIX_v3_TEST v1.1) has passed AND Sanaa says go. Then the pilot, then the full (or reduced) run.
Changelog:
- v0.2 (Sanaa's rulings, 9 Nov evening): steps = the UNION of the three old runs' maps; up to 10 useful passes per step,
  no per-solve cap; P parallel worker processes on the one L40S with a shared queue (longest first, one reference sweep
  per group, P from the smoke's measured peak memory); preemption / restart tested on CPU (single lane and multi-worker
  queue); fresh-review fixes (Newton labels polished by the scheme's own map; pass-cap solves continued first; no
  stored-state exit; USR1 trap before the smoke; lazy last iterate; c from the step index).
- v0.1: first draft (single-rule map, two lanes).

Code: experiments/S5_3d/nn2_data_v3/code/{n2d3_names.py (every number), n2d3_core.py (no jax: plan, collector, targets,
records, queue, lane loop), n2d3.py (driver), n2d3_body.sh, test_n2d3.py, n2d3_restart_test.py}; plan file
experiments/S5_3d/nn2_data_v3/plan/plan_map_steps.csv; jobs experiments/S5_3d/nn2_data_v3/{n2d3.slurm (GPU),
n2d3_dry.slurm (CPU: restart test + dry run)}. Shared file: integrators/scheme/rhem3.py, 24 inserted lines, 0 removed
(a record-only pass hook; tested bit-identical). Log: experiments/S5_3d/nn2_data_v3/LOG.md.

## 1. What is recorded (Sanaa, 9 Nov, binding)
- Scheme: rhem3 preset g10p (L re-formed at the current iterate every pass: one map Ψ(u) = Φ(u; L(u)); plain floor
  ‖D‖/ν ≤ 3e-10; reject at q > 1 from pass 2; no skip after a fallback; halves to depth 4).
- **The NN2 trains only on useful passes**: pass k ≥ 2 with clean rate q_k = ‖D_k‖/‖D_(k−1)‖ in [0.4, 1]. Nothing else
  is recorded. Within one solve (full-Δt attempt or fallback piece) recording **stops at its first q > 1** (k ≥ 2);
  useful passes before it are kept, from solves that later converge OR diverge.
- Declared extra exclusion (open choice 3): ‖d_k‖/ν ≤ 3 × 3e-10 is not counted (the trainer's floor drop removes it).
- **Up to 10 useful passes per time step, full attempt first; no per-solve cap.** The full-Δt attempt runs to its end;
  its useful passes are taken (if more than 10: 10 evenly spread, open choice 4); then the fallback pieces in tree
  order until 10; then the step is abandoned (the next sample starts from its own reference state).
- Each sample starts like a production step right after a fallback (review MAJOR 1, declared): no estimate exists
  (e_prev None), so g10p's rational predictor is used (g10p has pred_after_fallback = rational) and the full attempt has
  no relative stop (floor or q > 1 only). At high q the old runs accepted no full step, so production steps there are in
  the same state; the late passes this allows are passes of the same map Ψ.

## 2. Where to sample: every rung, the UNION of the three maps
- Map: csv/useful_iter_map_rows.csv + useful_iter_map_per_step.csv of the three old high-q runs: old rule / smooth flux,
  new rule / smooth flux (Part 2), old rule / production flux. Same rungs and step positions in all three. Frozen into
  plan/plan_map_steps.csv (all 681 steps; per rule: useful passes full / pieces; union = max over the rules; the rules
  that had any; piece sizes and depths; first useful pass) by `n2d3.py makeplan`.
- **Sampled: every (case, Δt, step) where ANY rule had ≥ 1 useful pass: 670 of 681 steps** (KH 389 of 389; TGV 281 of
  292: skipped TGV N 80 steps 66–76, the late third, which no rule has).
- Step i of rung N starts at c = (3 + i)·M h_RK3 from the window start, M = 2000/N (3-step ramp; fits the map's step
  times to 2e-10). History: the reference at c − 2M, c − M, c.
- Order: steps whose full attempt had useful passes in any rule first, then piece-only steps (inside the queue: the
  longest expected groups first, section 4).
- **The map comes from the old schemes**: under g10p some steps will shift (section 6). The pilot measures, step by
  step, predicted vs measured useful passes (full / pieces).
- Splits (labels, the v2.1 trainer's rule): held-out rungs KH 80, 50, 33, 20 and TGV 65, 40, 25 (test_rung = thirds
  0–1, test_both = third 2 = headline); training rungs: train = thirds 0–1, select = third 2.

### Full plan per rung (expected records = the best rule's useful passes per step, capped at 10, full first)

| case | N | Δt/h_RK3 | steps | full-first steps | train / select / test_rung / test_both steps | expected records (full, pieces) |
|---|---|---|---|---|---|---|
| KH | 100 | 20 | 97 | 29 | 64 / 33 / – / – | 637 (58, 579) |
| KH | 80 | 25 | 77 | 11 | – / – / 51 / 26 | 742 (11, 731) |
| KH | 65 | 30.77 | 62 | 2 | 41 / 21 / – / – | 620 (2, 618) |
| KH | 50 | 40 | 47 | 0 | – / – / 31 / 16 | 440 (0, 440) |
| KH | 40 | 50 | 37 | 3 | 24 / 13 / – / – | 369 (3, 366) |
| KH | 33 | 60.61 | 30 | 0 | – / – / 19 / 11 | 300 (0, 300) |
| KH | 25 | 80 | 22 | 0 | 14 / 8 / – / – | 220 (0, 220) |
| KH | 20 | 100 | 17 | 0 | – / – / 11 / 6 | 170 (0, 170) |
| TGV | 80 | 25 | 66 | 61 | 51 / 15 / – / – | 223 (167, 56) |
| TGV | 65 | 30.77 | 62 | 26 | – / – / 41 / 21 | 534 (43, 491) |
| TGV | 50 | 40 | 47 | 0 | 31 / 16 / – / – | 470 (0, 470) |
| TGV | 40 | 50 | 37 | 0 | – / – / 24 / 13 | 370 (0, 370) |
| TGV | 33 | 60.61 | 30 | 0 | 19 / 11 / – / – | 300 (0, 300) |
| TGV | 25 | 80 | 22 | 0 | – / – / 14 / 8 | 220 (0, 220) |
| TGV | 20 | 100 | 17 | 0 | 11 / 6 / – / – | 170 (0, 170) |
| **total** | | | **670** | 132 | | **≈ 5,800 (full 284, pieces ≈ 5,500)** |

- Range: ≈ 4,400 records with the Part-2 rule's yields alone, ≈ 5,800 with the best rule per step. By split (best
  rule): train ≈ 1,960, select ≈ 1,050, test_rung ≈ 1,800, test_both ≈ 980.
- Full-attempt records: 212–284 in the map; under g10p every step attempts the full Δt (old runs: about 1 in 4 at the
  fine rungs), so expect more (up to ≈ 230 extra on KH 100, KH 80, TGV 65, TGV 80).
- Step lists: `n2d3.py plan --which full` (every step index per rung).

### Reduced fallback plan
Every rung kept; every full-first step kept; every 2nd piece-only step (even spread): 404 steps, ≈ 2,500–3,300 records
(full 212–284), ≈ 7 single-worker GPU-h, ≈ 85–115 GB. `n2d3.py plan --which reduced`.

## 3. Pilot (first)
8 steps, all in the full plan (same sample ids: reusable by the full run if the code is unchanged), with the Newton
diagnostic on every continued solve:

| step | c (h_RK3) | split | map useful full / pieces (union) | why |
|---|---|---|---|---|
| KH N 100 step 33 | 720 | train | 1 / 3 | fine rung, full attempt useful (the smoke sample) |
| KH N 100 step 71 | 1480 | select | 0 / 17 | piece-only |
| KH N 40 step 24 | 1350 | select | 1 / 112 | middle rung, full + many pieces |
| KH N 20 step 7 | 1000 | test_rung | 0 / 41 | coarsest rung (largest Newton cost) |
| TGV N 80 step 37 | 1000 | train | 3 / 2 | full attempt useful |
| TGV N 65 step 31 | 1046.15 | test_rung | 1 / 8 | fractional M |
| TGV N 50 step 22 | 1000 | train | 0 / 16 | piece-only |
| TGV N 20 step 7 | 1000 | train | 0 / 61 | coarsest rung |

Expected ≈ 55–65 records, ≈ 2 GB. Wall ≈ 30 min (smoke + compile ≈ 8 min; 6 groups on ≈ 6 workers, the longest ≈ 4
min single-worker × the shared slowdown). It measures per step: useful passes full / pieces vs the map; passes run; walls
(construction, production, continuation, Newton, polish, records, write); the peak GPU memory of one sample (sets P);
MB per record; continuation stall levels; the continued vs exact-J.f Newton gap; dropped solves.

## 4. Generation: independent samples, P workers on one L40S
- **Per sample** (n2d3_core.run_step): the reference history (below); a fresh g10p scheme from the exact three levels;
  the full-Δt attempt and the fallback tree under the record-only pass hook (the Collector; StopStep at 10 useful
  passes inside the tree); targets for the solves with records; d_tight, features; compressed records written by a
  background writer thread (zlib releases the GIL: the GPU does not wait on I/O); DONE.json written LAST.
- **Reference history, in memory, nothing saved**: run_ltj2's smooth-flux reference record (READ ONLY): the stored state
  every 100 h_RK3, continued by the reference's own step (RK3 at h_RK3/4). Fractional c (N 65, 33): the last ≤ 1 h_RK3 by
  ceil(4r) equal sub-steps ≤ h/4. Record-only bit-exact check at each stored state passed.
- **Queue**: samples grouped by (case, the stored 100 h_RK3 mark at or below their history start), in time order,
  chunks of ≤ 8 → 100 groups (full plan). ONE forward reference sweep per group (all its levels, kept on the device
  for the group: ≤ 24 × 10.5 MB). Group files in queue/todo/<case>/<rank>__<gid>.json, rank = longest expected first
  (expected cost: the rung's Newton wall × (1 + a full-attempt Newton) + records). A worker claims a group by
  os.rename into queue/claimed (exactly one worker wins a file), runs its unfinished samples, moves it to
  queue/finished. One process = one case (the wiring allows one case per process): the P workers are split between
  KH and TGV by the pending expected cost.
- **Restart**: at every job (re)start the queue is rebuilt from the plan minus the samples with DONE.json; every claim
  of an earlier segment is stale and dropped; an interrupted sample's partial folder is rebuilt from scratch.
- **P**: per worker = max(1.3 × the smoke's measured peak (jax peak_bytes_in_use), 5.5 GB) + 0.6 GB (CUDA context).
  The 5.5 GB floor = Newton's Krylov basis (400 vectors × 10.5 MB, 64³ × 5 fields float64) = 4.2 GB + ≈ 1.3 GB working
  set (production, pass-map dual arithmetic, the group's reference levels). Budget = 82 % of the GPU (46 GB, or the
  measured bytes_limit) = 37.7 GB → **P = 6** (36.6 GB ≈ 80 %) unless the smoke measures more. OOM preflight: if one
  sample's measured peak does not fit the budget the job stops (rc 8) before any worker.
- **CPU / host**: 16 CPUs = 2 per worker (worker + writer thread) for P ≤ 8; host memory 128 GB ≈ 5 GB per worker (full
  attempt host copies ≤ 2 GB, Python, levels).
- **Scaling assumption** (measured by the pilot): 64³ kernels are launch-bound; each extra worker slows every worker by
  25 %: throughput P/(1 + 0.25(P − 1)) = 2.7 × at P = 6. All walls in the outputs are SHARED-GPU walls (DONE.json
  wall_note, provenance workers_sharing_gpu).

## 5. Targets (labels): one per solve
- u* = the fixed point of the SAME map Ψ for that solve's equation, shared by all its records.
- **Converged, cut (stopped by the budget) and pass-capped solves**: continue the scheme's own Picard (L at the iterate
  every pass, FD J·f as the scheme, tight solves) to ‖d‖/ν ≤ 1e-12, at most 120 passes; a stall (no new minimum by
  > 0.1 % in 4 passes) is accepted when its best ≤ 1e-11; growth (> 10 × the best, or 4 growing passes) = diverged.
- **Diverged solves** (q > 1, non-finite) and failed continuations: Newton–Krylov on u = Ψ(u), L at u, exact J·f, tol
  1e-11, from the predictor / the piece's initial iterate only (v1's target solver, LOG D7; ml3d/g7/data.ustar_of).
  Then **polished**: the scheme's own FD-J·f map continued from the Newton root; if that converges its root is the
  label (one map for every label it can), the gap recorded; otherwise the exact-J·f root is kept and the record says so
  (target_map).
- **No root: the solve's records are dropped and counted.** Never mislabelled.
- Columns: y_fd_tight = (u* − u_k − d_tight)/max|d_k| (the trainer's column; d_tight = Ψ(u_k) − u_k, tight solves),
  y_fd = (u* − u_k − d_k)/max|d_k|.
- Toy facts (laptop): the FD map's own Picard floor ≈ 4e-11 there, the exact-J.f root leaves 1.1e-10·ν in the FD map;
  in 3-D v1 saw FD NK stall at 3e-12 to 1.4e-11. The pilot measures the stall levels and the gap.

### Cost per target (measured sources)
- Continuation: ≈ log(300)/log(1/q) passes (q 0.5: 8; 0.9: 54; capped 120) × 0.1–0.15 s → ≈ 1–15 s (model 6 s).
- Newton (exact J·f, tol 1e-11), v1's measured wall per target solve (job 28338129 logs, ≈ 36 solves per run): KH N 100
  5.5 s, 80 4.7, 65 13, 50 23, 40 43, 33 73, 25 77, 20 200; TGV N 80 6.4, 65 6.1, 50 8.9, 40 15, 33 23, 25 62, 20 70.
  Mostly full-Δt solves: an upper side for pieces. The polish adds ≈ one continuation.
- Per record: one tight pass (d_tight) + kappa + features + compression (overlapped) ≈ 1.5 s.

## 6. GPU time, wall and disk
- Model per sample: 2 scheme constructions 10 s + passes × 0.1 s (Part 2: 0.05–0.1 s per pass, shared L40S) + 6 s per
  continued solve + the rung's Newton wall per Newton solve + 1.5 s per record; + one reference sweep per group.
- **Full plan**: single-worker time ≈ 12.5–15.5 h (≈ 40 % in the Newton solves of the coarse rungs); with P = 6 at the
  assumed scaling: **wall ≈ 5–6 h**, i.e. 2 segments of the 4 h request (requeue; DONE markers resume). Reduced:
  ≈ 7–9 h single-worker, wall ≈ 3–3.5 h. Pilot: wall ≈ 30 min.
- **Disk**: ≈ 34 MB per record (x19 + 2 target columns float32 compressed ≈ 27 MB + a share of the solve file: u_n or
  u0 and u*, float64). Full ≈ 150–200 GB; the trainer's memmaps later ≈ 24 MB per record ≈ 105–140 GB more; together
  ≈ 255–340 GB of the ≈ 420 GB free (reduced ≈ 85–115 + 60–80 GB). Pilot ≈ 2 GB. A worker stops (rc 7) under 30 GB free.
- How g10p shifts the map: (a) every step attempts the full Δt (more full records); (b) L at the iterate on every piece
  pass (the old pieces froze L after ≤ 3 refreshes): rates differ; (c) no estimate at a sample start (as after a
  fallback). If the pilot shows the map misses many useful steps: `--which all` (+11 steps).

## 7. Record format (the v2.1 trainer's loader; no converter needed)
- n2v2-record-4 scalars (format, usable, k, k_band, v2kind 'att' / 'piece', split, case, N, third, window, solve_sha,
  q_clean = q of Ψ, q_in_clean, q_in, nd, nu, L_index = k) and arrays (x19, raw4, raw4_clean, s, sd, y_fd_tight, y_fd,
  + su); v3 extras: kind, depth, h, Δt, M, c, step, map prediction, CFL, passes since the last refresh = 0, solve id /
  status, target route / map / residual / polish gap, d_tight vs d_k, distance to u*, q_exact.
- u_k, d_k, d_(k−1), u − u_n exactly recoverable (x19 × sd / su + the solve file's u_n; tested).
- Layout: steps/<sample>/r_<j>.npz + solve_<id>.npz + DONE.json; `n2d3.py assemble` builds <root>/out/<split>/<case>/
  N%04d/r_<j>.npz + meta.json by hard links (idempotent). Tested against branch nn2-retrain-v2-20261109 (9a4fb3c8):
  same split / window / third, its iter_records reads the tree in order, usable_reason accepts every record.

## 8. Tests
- test_n2d3.py (laptop, numpy toy): 61/61 with the trainer code (58/58 without). rhem3 with the hook off bit-identical
  to 36b1cc93 (g10, g10s, g10p, forced rejections, real fallbacks) and with a never-stopping hook attached; hook events
  agree with the scheme's own logs; Collector rules (q band edges, k ≥ 2, the q > 1 stop, earlier passes kept, budget
  10, full first, even pick, StopStep); continuation and routing; a toy step end to end (every target a fixed point of
  its own map); 3-D features bit-identical to features.pass_channels; the plan (union, c = (3 + i)M). test_g10p.py 51/51.
- n2d3_restart_test.py (CPU, the production lane loop / run_step / queue on the numpy toy; GPU-only parts stubbed: the
  reference history and the 3-D features): (A) hard kill mid-write, (B) resume: finished steps untouched, interrupted
  one redone, records equal an uninterrupted run bit for bit, no tmp file; (C) SIGTERM + resume (POSIX); (D1) 3 workers
  on one queue: every sample run exactly once, queue drained; (D2) a worker killed inside its group, the others finish,
  the restart rebuild reclaims exactly its unfinished samples. Laptop 12/12 (phase C skipped on Windows; one of ten
  laptop runs had a surviving worker's sample error, not reproduced; suspected Windows file locking) — the ORCD CPU job
  is the authority (LOG.md).
- CPU dry run (n2d3_dry.slurm): restart test + plan + the real KH path up to the GPU check + the 16³ wiring case through
  run_step + assemble + summary.

## 9. Open choices for Sanaa
1. Full (670 steps, ≈ 4,400–5,800 records, wall ≈ 5–6 h, ≈ 150–200 GB) or reduced (404 steps) after the pilot.
2. Labels: Newton roots are polished by the scheme's map when possible (default); otherwise exact-J·f labels, flagged.
   Alternative: drop the exact-J·f-only labels.
3. The floor exclusion (‖d_k‖/ν ≤ 9e-10 not counted): keep (default) or count.
4. A full attempt with more than 10 useful passes: 10 evenly spread (default) or the first 10.
5. Held-out rungs take about half the records (train ≈ 1,960 + select ≈ 1,050). Keep the v2.1 held-out rungs or hold
   out fewer.
6. The v2.1 trainer / run-time rule treats a pass whose L was re-formed at its iterate as cross-L: a v2.1 net would never
   act inside g10p. The records carry q_clean = the rate of Ψ with an explicit status, so they load and train; the
   run-time rule and the trainer's preset list need a g10p entry before such a net runs in g10p.
7. Newton for diverged solves from the predictor only (ruling of 27 Oct, default) or from the last useful iterate.
8. P: 6 by the floor; the smoke's measured peak may allow more (P_MAX 8) — the job decides automatically.
