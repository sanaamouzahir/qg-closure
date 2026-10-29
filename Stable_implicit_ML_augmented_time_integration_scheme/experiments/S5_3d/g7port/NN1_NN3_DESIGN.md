# NN1 / NN3 under the g7 port: design note (phase 1)

Spec: `experiments/S5_3d/spec/NN1_NN3_3d_g7port_spec.md` v1 (binding). NN2 rulings carried over: `NN2_3d_g7port_job2_fixes_spec.md` v1-v4c and LOG.md sections 24-30.
Base: worktree g7p, branch g7port-3d, HEAD 68cf7a11. Code + tests only; nothing deployed or submitted.
Job 1 (ORCD 27092384) runs commit 48ad6384; line numbers marked [48ad] are that commit, the others are HEAD.

## 1. Do Job 1's records suffice? No, for either net.

What Job 1 keeps per run (`<root>/n2_v3_3d_base/<split>/<point>/<rung>/`):
- `r_<j>.npz` / `s_<j>.npz`: the drawn PASS records only: u (= u_k), dup, dup_prev, kappa (data.py:424 [48ad]), un (:765 [48ad]), ustar (:767 [48ad]), xN, scalars. ARRAYS = u, un, dup, dup_prev, kappa, ustar, xN (:105 [48ad]).
- `candidates.json.gz` (:815 [48ad]): per-pass scalars.
- `steps.json.gz` (:816 [48ad]): the scheme's step records, `_strip`ped of every array with more than 16 entries (data.py:871-876).
- The spool with the full step history (u, um, uq, f, fm, fq, Jf, t, u_next, u_pred: the ctx files, :438-440 [48ad]) is DELETED after the draw (:817 [48ad]).

NN1 needs, per step: u_R, u_Q, u_n, u_{n-1}, u_{n-2}, f_n, f_{n-1}, f_{n-2}, kappa(u_n), speed(u_n), crate_p, u* (nn12.py:83-121; rhem3.py:1422-1435).
- Stored: u_n only, and only as the `un` of a drawn PASS record. u* is stored per drawn pass, but it is the root started from the attempt's start, not a per-step record.
- Not stored: u_{n-1}, u_{n-2}, every f, u_R, u_Q, Jf. They lived in the spool only. **Insufficient.**

NN3 needs, per accepted formula step: the 9 features of the ALPHA3 combination alpha (features3d.py:188-206), e_sharp (exact), e_bound.
- Stored: e_est (= e_sharp under est 'exact') and e_bound, in steps.json.gz (rhem3.py:1350 [48ad]); h and t.
- Not stored: alpha, and so 7 of the 9 features (e_spec, x_max, x_mean, flatness, 3 band shares). Under est 'exact' the step record's `e_features` is None (rhem3.py:1325 [48ad]), and the scheme of Job 1 has no `record` sink (data.py:527 [48ad]: `RHEM3(prob, fields, pass_net=net, rules='g7')`), so alpha never left the step. **Insufficient.**

What Job 1 can still give: its steps.json.gz is an independent check. The new base run below uses the same scheme, rules, case, dt and code path (the 28 Oct NaN fix is bit-identical when every rate is finite, LOG section 24), so its step times, e_est and e_bound must equal Job 1's. `nn13_data crosscheck` reports that equality per run (a consistency diagnostic, not a gate).

## 2. Data plan

One base run per (point, rung), no nets, rules 'g7' = Job 1's scheme exactly, gives BOTH record kinds:
- **NN3 records**: a `record` sink (the scheme's own `self.record` list, rhem3.py:1397-1404) reduces every accepted formula step at once to the 9 features (features3d.est_features, the function the scheme calls at rhem3.py:1356-1360, same arrays, same xp), e_sharp, e_bound, h, t, first flag. Scalars only. Rolled back with the scheme's own `del self.record[n0:]` when a step is redone by sub-steps (rhem3.py:878-879).
- **NN1 records**: every STORED macro step whose history has e_prev (the steps where pred 'nn1' runs; a first step is rational, rhem3.py:1196-1197) is a candidate, including steps then redone by sub-steps (flag formula_ok 0). The history is spooled (float64, record only) during the march. After the march, 12 per run are drawn, stratified by time thirds (data.draw_thirds, 4 per third, shortfall redistributed). For a drawn step: u_R, u_Q = `rhem3.rational_predictor(S, h)` (rhem3.py:1763-1777, the formulas of the in-step rational_pred, test_nnj16), kappa(u_n), speed(u_n), and u* = full-Jacobian Newton-Krylov root to 1e-12 started from u_R (data.ustar_of, the Job 1 target solver, no other start). No root = no target key (L010), counted. The spool is deleted after the targets.
- Stratification: NN1 by the stored steps (families.S_STORE n_dt, as NN2) and thirds; NN3 by thirds at load time (section 4).
- The g7 rules and the NaN guard are the HEAD scheme's (68cf7a11). No nets in the base runs. Nothing is invented: every value is a scheme output or the NK root.

Record layout (`<root>/<set>/<split>/<point>/<rung>/`):
- `n1_<j>.npz`: float64 uR, uQ, uq, um, un, fq, fm, fn, kappa, speed, ustar (when found), w; `_scalars` (h, dx, crate_p, crate_measured, t_step, third, formula_ok, npass, q_geo, has_target, nk info, lane, point, rung).
- `n3_steps.json.gz`: one row per accepted formula step: feats (9, float64), e_sharp, e_bound, h, t, third, first, and in the in-loop lanes e_sharp_net and the alignment check.
- `meta.json`, `steps.json.gz` (stripped, as Job 1), `n1_cand.json.gz` (every NN1 candidate's scalars).
Sets: `nn13_3d_base` (no nets), `nn13_3d_n3loop1` (N3 out of loop in the loop), `nn13_3d_n1loop1` (NN1 out of loop in the loop), `nn13_3d_joint` (final NN2 + NN1_in + NN3_in).

In-loop lanes (spec 2.3, the 1-D nn23 chronology):
- n3loop: est 'ml' with NN3_out, est_check 1 (the exact estimate on every step, record only) -> e_sharp := the exact estimate, the net's value kept as e_sharp_net (the 1-D ExactRecList rule, nn23_lane.py:351-368).
- n1loop: pred 'nn1' with NN1_out.
- joint: pass net = the final NN2 (Job 2, `n2_v3_3d_<V>_loop1`), pred 'nn1' with NN1_in, est 'ml' with NN3_in, est_check 1. Writes NN1 and NN3 records.

## 3. Job split (proposal for Sanaa) with GPU-h and disk

Basis: Job 1's logged runs: march 113-814 s and targets 167-558 s per run (24 target records with u* + x_N + FD check), 96 runs, about 25-32 GPU-h in all (JOB1_SUMMARY.md, monitor_job1.txt).

| job | stages (each gated, resumable, self-requeue) | GPU-h |
|---|---|---|
| 3 (out of loop) | data_base (96 runs, train then val) -> check -> report + Job 1 crosscheck; train_oof_nn1; train_oof_nn3; val_oof_nn1; val_oof_nn3 | march 8-20 (same trajectory as Job 1) + NN1 targets 1-4 (12 u* per run) + NN1 training 1-3 (UNVERIFIED) + NN3 < 0.1 + validation < 0.5: **10-28** |
| 4 (in loop + joint) | data_n3loop -> train_loop_nn3 (warm, gate, fresh fallback) -> val; data_n1loop -> train_loop_nn1 -> val; data_joint -> train_joint_nn1, train_joint_nn3 -> val | three lanes 9-24 each (n3loop +1 exact estimate per step; n1loop and joint + NN1 targets) + trainings 2-6 (+ a fresh fallback 2-6 if triggered): **30-80** |

- Two GPU jobs, one at a time: Job 3 after Job 2 finishes; Job 4 after Job 3 passes AND Job 2's `val_loop_<V>` stage is ok (the joint lane needs the final NN2). `nn13_stages.sh` refuses otherwise.
- Cost option (not built): runs with no accepted formula step in Job 1 (KH and TGV at r2: three_accepted 0) can give no NN1 or NN3 record in any lane (every step is a first step, so no net is ever used). Skipping them saves about a third of each lane's march.
- Disk: an NN1 record = 9 float64 fields x 5 x 64^3 + kappa + speed = 98.6 MB. Base <= 96 x 12 x 98.6 MB = 114 GB (upper bound; the r2 runs of KH and TGV give about 0). Each NN1 lane the same: n1loop 114 GB, joint 114 GB. Total <= 340 GB on the pool. Spool peak <= 64 stored steps x 8 arrays x 10.5 MB = 5.4 GB per run, deleted after. NN3: < 50 MB in all.
- RAM (NN1 training, float32 channels + targets, 44 MB per record): out of loop <= 51 GB; in loop and joint <= 101 GB each; --mem 192G.

## 4. Deviations from NN2's conventions (with the reason)

1. **NN1 recipe** (no 1-D NN1 exists): Adam with torch semantics (the NN2 port's `train._adam_step`, coupled wd 1e-6), lr 2e-3, batch 4, 60 epochs, StepLR x0.3 every 20, patience 40, best state kept. The 26 Oct NN1 used optax adamw + a cosine schedule over 10,000 steps. Changed so that ONE fit machinery (per-epoch resume, the warm rule "lr/3, E/2, StepLR at the same relative points") serves NN1 and NN3 as it serves NN2. Loss unchanged: mean log rho^2 (nn12_train._per_record_fn 'nn1'). Init unchanged: nn12_train.init_net (last layer x 0.01: the start is u_R, rho = 1).
2. **NN1 draw**: 12 per run (4 per third), not 18: disk (a record is 1.6x an NN2 record). Generator per run = default_rng([0, crc32(run key)]) (as the NN2 sub-step draw), not the 1-D load-order chain: NN1 has no 1-D loader to mirror, and an independent generator makes a failed or resumed run unable to shift any other run's draw.
3. **NN3 draw**: every accepted formula step is recorded (scalars are cheap); the trainer draws 42 per run at load, 14 per third, by default_rng(0) per run (1-D v3: 40 per run, default_rng(seed) per run, train.py:178 / data.py:165). 42 = the multiple of 3 nearest 40.
4. **NN3 init**: torch's own draw (torch.manual_seed(0), then the 1-D `models.MLP(9)`), written once into `ml3d/g7/init_n3_mlp9_seed0.npz` and sha-gated, as NN2's init (LOG section 2). Recipe = 1-D v3 train_n3 exactly: Adam 2e-3, wd 1e-6, StepLR every E//3, 400 epochs, patience 40, batch 64, mse, (mu, sd) of the trained population (sd + 1e-12).
5. **Learned estimate under rules 'g7'**: rhem3.py:439-440 asserts est 'exact' under g7. The in-loop NN3 lanes need est 'ml' (spec 2.3, the 1-D NE arm). Allowed by a SUBCLASS in a new file (`ml3d/g7/nn13_scheme.RHEM3NN`); rhem3.py is not edited (Job 2 sha-gates it). The est 'ml' path itself is the existing one (rhem3.py:1354-1369).
6. **NaN guard of the NN3 output (L016)**: a non-finite net output gives y_hat = 0, so e = e_bound (the 1-D ruled fallback, HOI nn23 F1 ruling 3), counted (`n_n3_nonfinite`). An explicit isfinite test, which also covers -inf (10^-inf = 0 would stop no pass). The NN1 output needs no new guard: a non-finite start fails `admissible` (isfinite inside, jaxfluids_heat.py:83-87), which falls back to u_R (rhem3.py:1237-1241); it is counted (`n_nn1_nonfinite`).
7. **No placeholder exclusion for NN1 / NN3**: NN1 is fed crate_p raw, 1.0 seed included; the record stores exactly the fed value and flags crate_measured (counted). Excluding would make training differ from deployment (ruling 3'). NN3 has no carried input.
8. **In-loop populations**: loop = base + loop lane (as NN2 loop1). Joint = base + joint lane (1-D S8 = base U lane + S7), warm from the _in net with lr = the parent's lr / 3 and E*/2 (the 1-D S8 rule: the cuts compound).
9. **Model gate** (check_model): NN1 best val (mean log rho^2) < 0 = the zero net; NN3 best val < the zero net's mse (y_hat = 0, i.e. e = e_bound). A-priori gate: NN1 val median rho < 1; NN3 val rms(y_hat - y) < rms(y).
10. **u\* of an NN1 record** starts from u_R (the NN1 baseline), not the attempt's start. On the base runs they are the same except after a guard fallback or a retry.
11. **NN3 3-D to 1-D reduction**: on a one-field state that varies along z only, dx = (inf, inf, dz), w = None, 8 of the 9 features equal the 1-D est_features; the flatness feature differs by log10(sqrt 5) by construction (n counts all 5 fields). Existing 25 Oct code; declared, not changed.

## 5. Open for Sanaa (the defaults are built)
1. Which Job 2 NN2 goes into the joint lane: default `picard` (n2_v3_3d_picard_loop1), stage variable N2_FINAL.
2. NN1 per run 12 (disk) or 18 (as NN2).
3. NN3: 42 drawn per run, or every recorded step.
4. NN2 records in the joint lane (a joint NN2 warm stage): not built (needs Job 2's pass recorder with three nets; proposal only).
5. The cost option (skip runs without any accepted formula step).
6. NN1 recipe (section 4.1): lr, epochs and batch are a choice, no 1-D reference.
7. A warm run whose every val is non-finite stops the stage (as NN2, LOG section 29).
