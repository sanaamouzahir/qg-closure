# NN2 in-loop round with loss E: plan (11 Nov 2026)

Prepared, NOT submitted. Branch `nn2-inloopE-20261111` off the loss-E builder commit `4ff4bdab`.
Replaces `INLOOP_PLAN_20261111.md` for the loss-E round (that file is kept unchanged as the loss-A record).

## What changes relative to the old in-loop plan

- **Loss and selection: loss E** (Sanaa 11 Nov, ruling 1). Job input `N2V2_LOSS=E` with the same pinned solver weights
  as the loss-E out-of-loop run. Record loss = w_q · ‖e − c‖²_S / ‖d_k‖²_S. The warm stage, the fresh fallback and the
  warm-vs-parent gate all use this one functional on select + select_loop.
- **‖d_k‖_S on in-loop records comes from the record's own d** (x19 channels 0–4 × max|d_f|). The stored scalar `nd` is
  what the stop read. Under stop-reads D that is ‖D_k‖ = ‖d_k + c_k‖. It is never used for the loss.
- **Parent = the accuracy champion** (doctrine). It is chosen by the scorer in the solver's measure: the loss-E net or
  the loss-A net `n2v2_out`, whichever wins. New job input `N2V2_PARENT_LOSS=<A|E>`: the body refuses (rc 2) if it is
  not the parent manifest's own loss.
- **The in-loop records must be made with that same parent in the loop.** `combine` refuses in-loop folders made by
  another net. So in-loop records made with the loss-A net cannot train a round whose parent is the loss-E net.
- Nothing else changes: the data rule, the splits, stop reads D, lr / 3, epochs / 2, the fresh fallback, the inputs.

## What loss E does NOT change: the q input channel

- In-loop records build the net inputs (raw4_clean, q_in_clean) from q_stop = q_D. That is the rate the stop reads.
- In the loop the net is fed q_in_net = rhem3.g7_q_in: min(1, q_gate) after a net pass, the uncapped q_gate otherwise.
- So on in-loop records where the net acted, the q the net is trained on is not the q it is fed at run time.
- Loss E only reweights the loss. It does not touch the inputs, so this mismatch is the same under A and E.
- `n2v2_inloop_check.py records` measures it before training: per case × split × net_on, the count and the max
  |log10 ratio|.
- Fixing it is a separate change, routed as a patch request (generator). It is not bundled with loss E.

## Order (NO dependency chains: submit each job only after the previous one has passed)

Common:
```
T=/home/sanaamz/s5_trees/<this commit>/Stable_implicit_ML_augmented_time_integration_scheme
SW=/orcd/pool/005/sanaamz/S5_3d/nn2_combined_diag_20261111/run_ab/a
SWPIN=KHr_64=d1ca7732...,TGVL_64=bad6b361...   (full values: the builder's READY; re-hash on ORCD)
```

**0. Loss-E out-of-loop training** (the builder's READY: `run_lossE_20261111`, plan outofloop, `N2V2_LOSS=E`).
Wait for it to end.

**1. Pick the champion.** Score both nets with `hq_score_task.py` in the solver's measure. Use the full
per-(case × rung × split × kind × q band) table, not a pooled number.
- NET = the champion's model dir. NSHA = its full weights sha. PLOSS = its `loss_E.mode` (`A` if the key is absent).
- Acceptance (doctrine): the champion must not lose accuracy in any case or rung against the other net. If neither
  dominates, ask Sanaa before going on.

**1a. CPU smoke of the in-loop chain with loss E** (any time; toy data):
```
O=/orcd/pool/005/sanaamz/S5_3d/nn2_retrain_v2/dry_inloopE_<commit>; mkdir -p $O && cd $T/experiments/S5_3d/nn2_retrain_v2 && \
  sbatch -o $O/%x.%j.log --export=ALL,S5_CODE_ROOT=$T,DRY_OUT=$O,DRY_LOSS=E n2v2_inloop_dry.slurm
```
Pass: `== ALL OK`. This is the same smoke as before, plus:
- toy solver weights (sch.p.w, checked against least squares);
- the toy parent trained with loss E;
- the in-loop records check (own-d);
- N2V2_PARENT_LOSS accepted when it matches, refused (rc 2) when it does not;
- n2v2_in has `loss_E.mode` E, with its in-loop records on the own-d path.

**2. GPU: in-loop records with the champion in the loop.** Same as the old step 2, with N2D3_NET=$NET and
N2D3_NET_SHA256=$NSHA. Use a fresh folder: never reuse records made with another net.
```
O=/orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/run_reduced_inloop_<champion label>; mkdir -p $O/log && cd $T/experiments/S5_3d/nn2_data_v3 && \
  sbatch -o $O/log/%x.%j.log --export=ALL,N2D3_WHICH=reduced,N2D3_NET=$NET,N2D3_NET_SHA256=$NSHA,N2D3_OUT=$O,S5_CODE_ROOT=$T n2d3_inloop.slurm
```

**2b. Read-only check of the in-loop records** (a CPU job, never the login node; no jax):
```
$PY -B $T/experiments/S5_3d/nn2_retrain_v2/code/n2v2_inloop_check.py records --records $O/trainer_root --weights $SW --pins $SWPIN --out $O/inloop_check.json
```
- Pass: rc 0. ‖d_k‖_S from the own d must equal rhem3's nd_d and the d_k array's norm to 1e-5.
- Record for Sanaa, per case × split × net_on (never pooled): how far the stored nd (‖D‖) is from ‖d‖, and the q fed
  vs q input mismatch.

**3. GPU: in-loop training with loss E.**
```
O=/orcd/pool/005/sanaamz/S5_3d/nn2_retrain_v2/run_lossE_inloop; mkdir -p $O/log $O/pool && cd $T/experiments/S5_3d/nn2_retrain_v2 && \
  sbatch -o $O/log/%x.%j.log --export=ALL,S5_CODE_ROOT=$T,N2V2_PARENT_NET=$NET,N2V2_PARENT_SHA256=$NSHA,N2V2_PARENT_LOSS=$PLOSS,\
N2V2_RECORDS_OUT=/orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/run_reduced/trainer_root,N2V2_RECORDS_LOOP=<step 2 O>/trainer_root,\
N2V2_OUT=$O,N2V2_POOL=$O/pool,N2V2_COMPARE_NETS=none,N2V2_LOSS=E,N2V2_SOLVER_WEIGHTS=$SW,N2V2_SOLVER_WEIGHTS_SHA256=$SWPIN n2v2_inloop.slurm
```
- Do NOT set N2V2_RECORDS or N2V2_FIT_PATH.
- Startup lines to check:
  - `== training loss: N2V2_LOSS=E  solver weights ...`;
  - `== plan inloop: parent trained with loss <PLOSS> (declared); this round trains with loss E`;
  - the train log's `loss E ...; nd check {... n_checked <out-of-loop fit records>, n_in_loop_unchecked <in-loop fit records>}`.
- Pass: rc 0 and `md/N2V2_REPORT.md`. In the n2v2_in manifest, `loss_E.mode` must be E.
- The warm-vs-parent gate value `parent_val_epoch0` is the parent's loss E on select + select_loop. That holds even for
  a loss-A parent, so the gate is always read in the solver's measure.

**4. Evaluation.**
- evalnets (inside job 3) gives the old tables.
- The verdict comes from `hq_score_task.py` on v2_in vs the parent, in the solver's measure.
- Read the full table per case × rung × split (incl. _loop) × kind × q band. Never pooled.
- Then the per-(member, dt, order) style table for Sanaa, with no aggregate before it.

## Patch requests (files this branch must not edit)

See `scratchpad\inloopE\READY.txt`:
- P1: n2v2_train.py, check in-loop own-d against nd_d.
- P2: n2v2_data.py, the floor filter reads ‖D‖ on in-loop records.
- P3: generator, the q fed vs q input mismatch.
- P4: generator, the q 0.2–0.4 band.

## Wall times

As in `INLOOP_PLAN_20261111.md`. Loss E adds one (n,5) float64 K array per memmap and one reweight per batch, which is
negligible. The in-loop record count is unknown until step 2 ends.
