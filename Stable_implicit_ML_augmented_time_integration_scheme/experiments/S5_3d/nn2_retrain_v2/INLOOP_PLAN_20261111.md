# NN2 in-loop round: plan (11 Nov 2026)

Prepared, NOT submitted. Code: branch `nn2-inloop-round-20261111`, commit `1a020498` (select on q_Phi, ruling 11 Nov).
Tree: `s5_trees/1a020498`. It is an overlay of `s5_trees/47460e5e` plus the 10 files changed 47460e5e..1a020498 (all sha256 OK); the other 520 files re-checked OK; the full manifest has 530 files, all sha256 OK. `s5_trees/47460e5e` is superseded: do not submit from it.

## What the round changes relative to out of loop (one change, declared)

- **Data:** the training data gain the in-loop records. These come from the same generator (nn2_data_v3, g10p), with the same reduced plan (KHr_64 218 steps, TGVL_64 186 steps), the same split rule and the same useful-pass and label rules. The only difference is that the out-of-loop net runs in the loop (full steps and pieces).
- **Labels:** the records are labelled phase `in`, split `<base>_loop`.
- **Fit and select sets:** fit = train + train_loop; select = select + select_loop. The source is the spec, NN2_RETRAIN_V2 C5 / A7 ("records made with the out-of-loop net in the attempt and in every piece; fit = train + train_loop, select = select + select_loop; warm start from the out-of-loop net (its constants), lr / 3, epochs / 2; ... fresh-init fallback"). So the out-of-loop records ARE included.
- **Initialisation:** warm from the parent, with the parent's constants and sigma. The fresh-init fallback follows the spec.
- **Stop rule with the net on:** the stop reads D = d + c. This is **Sanaa's ruling of 11 Nov, SETTLED**. It is the job input `N2D3_V3_NET_STOP_READS`, default `D`.
- **Useful-pass selection with the net on: the GATE rate q_Phi. Sanaa's ruling of 11 Nov, SETTLED.** The window 0.4 <= q <= 1, pass >= 2, is evaluated on q_Phi = q_gate (the uncapped gate secant: |d_k| / |D_(k-1)| after a plain pass, |d_k + c_(k-1)| / |D_(k-1)| after a net pass), not on the D-rate. With the net off q_Phi equals the out-of-loop plain rate |d_k| / |d_(k-1)|, so both data sets share one population definition. Unchanged: the recording stop at the solve's first q > 1 (the scheme's own stop rate, D), the floor exclusion 9e-10, up to 10 per step evenly spread, split by whole step, the Newton label rule. The trainer filters, weights and q-bands in-loop records on q_gate (`n2v2_data.q_select`), out-of-loop records on q_clean. Every in-loop record carries `select_rate='q_phi'`, `q_clean = q_phi = q_gate`, `q_stop = q_D`, `q_d`, `q_in_net`; folder meta `useful.select_rate`; train manifest / COMBINE.json `select_rate`.
- Nothing else changes.

## Order (NO dependency chains: submit each job only after the previous one has passed)

Common:
```
T=/home/sanaamz/s5_trees/1a020498/Stable_implicit_ML_augmented_time_integration_scheme
NET=/orcd/pool/005/sanaamz/S5_3d/nn2_retrain_v2/run_v22_out/pool/models/n2v2_out
```

**0. Wait for out-of-loop job 28662367 (run_v22_out) to end.**
Then check, read only:
```
python3 -c "import json;m=json.load(open('$NET/manifest.json'));print(m['complete'],m['weights_sha256'],m['inputs']['data_manifest_sha256'])"
```
- `complete` must be True.
- The data sha must be `14ea3141...`.
- Take the full weights sha: `NSHA=<that 64-hex value>`.
- The jobs re-hash `weights.pkl` themselves and refuse a mismatch.

**1a. CPU dry run of the generator** (the existing dry run, now also covering the sha pin and the in/_loop layout). It can run any time.
```
O=/orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/dry_1a020498; mkdir -p $O/log && cd $T/experiments/S5_3d/nn2_data_v3 && sbatch -p mit_preemptable --exclude=node3006,node4207,node4203 -o $O/log/%x.%j.log --export=ALL,N2D3_WHICH=pilot,N2D3_NET=none,N2D3_OUT=$O,S5_CODE_ROOT=$T n2d3_dry.slurm
```
Pass: `== DRY worst rc 0`, including "pinned sha mismatch refused" and "net run assembled under in/<split>_loop".

**1b. CPU smoke of the whole in-loop chain on toy data** (toy parent, toy in-loop records, combine, train_in, evalnets, report). It can run any time.
```
O=/orcd/pool/005/sanaamz/S5_3d/nn2_retrain_v2/dry_inloop_1a020498; mkdir -p $O && cd $T/experiments/S5_3d/nn2_retrain_v2 && sbatch -o $O/%x.%j.log --export=ALL,S5_CODE_ROOT=$T,DRY_OUT=$O n2v2_inloop_dry.slurm
```
Pass: `== ALL OK`.

**2. GPU: in-loop records.** Run after 0, 1a and 1b have passed. Fresh output folder.
```
O=/orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/run_reduced_inloop; mkdir -p $O/log && cd $T/experiments/S5_3d/nn2_data_v3 && sbatch -o $O/log/%x.%j.log --export=ALL,N2D3_WHICH=reduced,N2D3_NET=$NET,N2D3_NET_SHA256=$NSHA,N2D3_OUT=$O,S5_CODE_ROOT=$T n2d3_inloop.slurm
```
- Wrapper settings: mit_normal_gpu, 3 h, `--requeue`, USR1 600 s before the limit, `--exclude=node3006,node4207,node4203`.
- P = min(memory P, 4).
- Pass: `== worst rc 0`; 404 DONE steps; `assemble rc 0` with every folder under `trainer_root/in/*_loop`; `md/N2D3_SUMMARY.md` reviewed (records per case, rung and split; never pooled).

**3. GPU: training.** Run after 2 has passed. Fresh output folder.
```
O=/orcd/pool/005/sanaamz/S5_3d/nn2_retrain_v2/run_v22_inloop; mkdir -p $O/log $O/pool && cd $T/experiments/S5_3d/nn2_retrain_v2 && sbatch -o $O/log/%x.%j.log --export=ALL,S5_CODE_ROOT=$T,N2V2_PARENT_NET=$NET,N2V2_PARENT_SHA256=$NSHA,N2V2_RECORDS_OUT=/orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/run_reduced/trainer_root,N2V2_RECORDS_LOOP=/orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/run_reduced_inloop/trainer_root,N2V2_OUT=$O,N2V2_POOL=$O/pool,N2V2_COMPARE_NETS=none n2v2_inloop.slurm
```
- Wrapper settings: mit_normal_gpu, 3 h segments, requeue, USR1 900 s, same exclusions.
- Plan inloop runs train_in, then evalnets, then report. It uses the speed-fixed fit (overlap, `N2V2_DETERMINISTIC` 0).
- `N2V2_RECORDS` must not be set in the submitting shell.
- The job refuses (rc 2) if any of these fail:
  - the parent is complete, and its weights sha equals both its manifest and `NSHA`;
  - the out-of-loop records' data sha equals the parent's training data;
  - every in-loop folder was made with this parent.
- Pass: rc 0 and `md/N2V2_REPORT.md`.

**4. Evaluation** (inside job 3: the evalnets task). It compares `v2_out` (the parent) with `v2_in`, on the same records. Tables are per net × column × split × case × rung × third × kind (and q band), for test_both, test_rung, test_both_loop and test_rung_loop. Nothing is pooled. Files: `json/.../n2v2_eval/ev_tables.{json,csv}`. The headline is test_both and test_both_loop.

## Expected wall times (from the out-of-loop measurements)

| Job | Expected wall |
|---|---|
| 1a, 1b (CPU) | about 20–60 min each |
| 2 (records) | about 1.75–2.5 h, likely one 3 h segment |
| 3, warm stage | about 2–4 h |
| 3, fresh fallback (only if triggered) | about 4–8 h more |
| 3, evalnets + report | minutes |

**Job 2 (records):** the reduced set took 2 h 25 min at P = 6. P = 4 runs at 1/0.73 of that GMRES-iteration rate (LOG D7), so expect about 1 h 46 min of work, plus the smoke. With the net in the loop the pass counts change, and the target solves still dominate. So expect about 1.75–2.5 h, likely one 3 h segment (a requeue resumes from the DONE markers).

**Job 3 (training):** the out-of-loop fit runs at 122 s per epoch on 1202 fit + 291 select records. The epoch time scales with the record count. With up to about as many in-loop records, expect about 122–245 s per epoch.
- Warm stage: 120 / 2 = 60 epochs, about 2–4 h. Patience 40 may stop it earlier.
- Fresh fallback (only if warm best ≥ the parent's epoch-0 select loss): 120 epochs, about 4–8 h more.
- So expect 1–2 segments (3–4 if the fallback runs). Requeues resume from `fit_state.pkl`. Resumed fits are not bitwise identical with determinism OFF (LOG D8).

## Open / to note

- SETTLED (Sanaa 11 Nov): in-loop records are selected, filtered, weighted and q-banded on q_Phi = q_gate (above). Superseded: the earlier declaration that in-loop q_clean is the D-rate.
- REPORTED, not changed (input channel): on in-loop records the trainer's q INPUT is `raw4_clean` (= `raw4`), which the generator builds at the stop's rate q_D (n2d3_core.record_arrays -> features_3d raw_consts at r['q']); the scalars `rate`, `q_in`, `q_in_clean` are also from q_D. At run time the net is fed q_in = g7_q_in(q_gate) (= q_Phi after a plain pass, min(1, q_Phi) after a net pass), recorded as `q_in_net` (net-on passes only). Out of loop the two coincide. A ruling is needed on whether the in-loop input channel should be rebuilt at g7_q_in(q_gate).
- The records count of the in-loop set is unknown until job 2 ends. The wall estimate for job 3 scales with it.
