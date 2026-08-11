# UQ replacement runbook — anchored ensemble / SWAG / input-space gate

**Status 2026-08-11.** All code is committed on `exp/sgs-closure` and
smoke-tested locally on synthetic members (see the build report in the
session log). NOTHING has been submitted: all ssh access to mseas and the
ORCD relay is dead (security incident, keys revoked). Every command below
is ready to paste the moment access is restored.

Background: the residual-GP epistemic head is an empirical null because it
conditions on frozen, member-invariant CNN features
(`docs/UQ_PLAN_OOD_2026-08-10.md`, R2/R4/R8; Mahalanobis AUROC 0.39–0.43).
The three replacements below route the signal through independent inits
(M1), weight-space curvature (M2), and the input distribution itself (M3).

## 0. Access pattern (when restored)

ORCD is reached ONLY via the ControlMaster socket that lives on mseas
(fail2ban bans direct IPs — never ssh ORCD directly):

```
ssh mseas 'ssh -S ~/.ssh/cm-orcd sanaamz@orcd-login.mit.edu "<command>"'
```

First action on restoration: redeploy the code (`cd ~/qg-closure && git
pull` on ORCD via the relay; if github auth on the hosts is still broken,
use the LF-tar deploy path from the 2026-07-27 outage notes) and verify
the stamped sha256 lines in the first job log against local
`git rev-parse HEAD` (L017).

L023 binds: no unbounded filesystem operations on either login node.

## 1. METHOD 1 — anchored (randomized-prior) ensemble  [PRIMARY]

K=4 CNNs per geometry, each `train_cnn.py --anchor --anchor-seed k`
(fresh init per k, anchored regularizer, per-layer prior variance = init
variance, wd=0, member-specific train shuffle, shared val table). Anchor
`theta0` is saved inside every checkpoint. 6h cap handled by `--resume`
(optimizer/scheduler/anchor state in `last.pt`) — chain 3 segments per
member with `afterany`.

Configs:
- FPC: `conf_piff_nr_fpc_v4_ens.yaml` — **FPC-telS-A REMOVED from
  training** (it is the OOD validation member; the v4 CNN's exposure to it
  voided two earlier OOD claims).
- cape: `conf_piff_nr_cape_v4.yaml` unchanged (FPCape-const_short was
  never in it).
- sub: `conf_piff_nr_sub_v4.yaml` unchanged (single member).

Submission, FPC first (12 trainings total; each line chains 3 segments):

```
ssh mseas 'ssh -S ~/.ssh/cm-orcd sanaamz@orcd-login.mit.edu "cd ~/qg-closure && \
  for K in 0 1 2 3; do \
    j1=\$(sbatch --parsable -J ens_fpc_k\$K scripts/orcd/anchored_ens_orcd.sbatch conf_piff_nr_fpc_v4_ens.yaml nr_fpc_v4_ens_k\$K \$K); \
    j2=\$(sbatch --parsable -J ens_fpc_k\${K}b --dependency=afterany:\$j1 scripts/orcd/anchored_ens_orcd.sbatch conf_piff_nr_fpc_v4_ens.yaml nr_fpc_v4_ens_k\$K \$K); \
    sbatch -J ens_fpc_k\${K}c --dependency=afterany:\$j2 scripts/orcd/anchored_ens_orcd.sbatch conf_piff_nr_fpc_v4_ens.yaml nr_fpc_v4_ens_k\$K \$K; \
  done"'
```

Then cape (`conf_piff_nr_cape_v4.yaml`, run names `nr_cape_v4_ens_k{0..3}`,
job tag `ens_cape_k*`) and sub (`conf_piff_nr_sub_v4.yaml`,
`nr_sub_v4_ens_k{0..3}`) with the same loop. Respect the 2-GPU QOS cap:
launch one geometry at a time; the `afterany` chains keep the queue
self-feeding.

A segment that finishes early just reruns to `[train] done` and exits;
check completion by that line, not by job exit.

Manifest + a-priori spread eval (CPU is fine, but GPU partition works):

```
cd ~/qg-closure/ml_closure
python ensemble_eval.py make-manifest --out runs_piff/nr_fpc_v4_ens/ens_manifest.json \
    runs_piff/nr_fpc_v4_ens_k0/best.pt runs_piff/nr_fpc_v4_ens_k1/best.pt \
    runs_piff/nr_fpc_v4_ens_k2/best.pt runs_piff/nr_fpc_v4_ens_k3/best.pt
D=$HOME/qg-data/SGS_closure_ensemble_noreflection
python ensemble_eval.py apriori --manifest runs_piff/nr_fpc_v4_ens/ens_manifest.json \
    --runs $D/FPC-const $D/FPC-sine $D/FPC-ramp $D/FPC-ou $D/FPC-telS-A \
    --out uq_ens/fpc --device cuda
```

The pre-registered readout: median member-spread on FPC-telS-A vs the
between-ID-member scatter (the quantity the GP's v_GP failed to beat —
UQ_PLAN R2), plus Spearman(std, |err|) per member. Same for cape with
`$D/FPCape-const_short` (geometry OOD) and sub (see §4 for the Re caveat).

Evaluate-only passenger in the rollout rig (rides any arm; NOTHING is
injected — same contract as the GP probe, files `ens_probe.csv/npz`):

```
NR_GP_PROBE=1 NR_GP_CKPT=.../ens_manifest.json NR_GP_RUNDIR=$D/FPC-const \
NR_GP_EVERY=10 python nr_perfect_run.py <usual args>
```

Spread calibration (L006 analog): the raw K-member spread is reported
UNCALIBRATED (lambda=1) until a `calibration.npz` (key `lambda_global`)
is placed beside the manifest; fit lambda on held-out ID frames as
`lambda^2 = mean(z^2)` before any coverage claim.

## 2. METHOD 2 — SWAG  [budget fallback]

One run per geometry, `--swag` (collection over the last 25% of epochs,
rank 20, `swag.pt` updated every collected epoch):

```
ssh mseas 'ssh -S ~/.ssh/cm-orcd sanaamz@orcd-login.mit.edu "cd ~/qg-closure && \
  j1=\$(sbatch --parsable -J swag_fpc scripts/orcd/swag_orcd.sbatch conf_piff_nr_fpc_v4_ens.yaml nr_fpc_v4_swag); \
  j2=\$(sbatch --parsable -J swag_fpcb --dependency=afterany:\$j1 scripts/orcd/swag_orcd.sbatch conf_piff_nr_fpc_v4_ens.yaml nr_fpc_v4_swag); \
  sbatch -J swag_fpcc --dependency=afterany:\$j2 scripts/orcd/swag_orcd.sbatch conf_piff_nr_fpc_v4_ens.yaml nr_fpc_v4_swag"'
```

NOTE `--swag-start` counts absolute epochs (default `0.75*epochs` = 1800
of 2400), so collection begins in the last chained segment — the chain
must run to completion or `swag.pt` will hold few snapshots
(`n_collected` is printed on resume; check it).

Eval (T=20 draws, spread = epistemic):

```
python swag_eval.py --swag-ckpt runs_piff/nr_fpc_v4_swag/swag.pt \
    --runs $D/FPC-const $D/FPC-telS-A --out uq_swag/fpc --n-samples 20 --device cuda
```

## 3. METHOD 3 — input-space density gate

Fit per geometry (CPU partition; fit population = train windows,
conformal calibration on the held-out val windows, alpha 0.05):

```
ssh mseas 'ssh -S ~/.ssh/cm-orcd sanaamz@orcd-login.mit.edu "cd ~/qg-closure && \
  sbatch -J oodgate_fpc scripts/orcd/ood_gate_orcd.sbatch fit \
      --config conf_piff_nr_fpc_v4_ens.yaml --out gates/fpc_gate.npz --window-frames 4 && \
  sbatch -J oodgate_cape scripts/orcd/ood_gate_orcd.sbatch fit \
      --config conf_piff_nr_cape_v4.yaml --out gates/cape_gate.npz --window-frames 4 && \
  sbatch -J oodgate_sub scripts/orcd/ood_gate_orcd.sbatch fit \
      --config conf_piff_nr_sub_v4.yaml --out gates/sub_gate.npz --window-frames 4"'
```

Score the OOD members (each emits per-window scores + flags):

```
sbatch -J oodscore_fpc scripts/orcd/ood_gate_orcd.sbatch score \
    --gate gates/fpc_gate.npz --run-dir $D/FPC-telS-A --out gates/scores_fpc_telSA
sbatch -J oodscore_cape scripts/orcd/ood_gate_orcd.sbatch score \
    --gate gates/cape_gate.npz --run-dir $D/FPCape-const_short --out gates/scores_cape_cs
sbatch -J oodscore_sub scripts/orcd/ood_gate_orcd.sbatch score \
    --gate gates/sub_gate.npz --run-dir $D/FPSub-sail_6000 --out gates/scores_sub_6000
```

Rollout scoring uses `--npz <fields.npz> --geometry-from <member dir>`
with explicit key names (see `ood_gate.py` docstring). Populations are
stated in every artifact; features are input-only by default (`--with-pi`
exists for a-priori studies and fit/score must agree — enforced).

## 4. Standing caveats (carry into every report)

1. **FPSub-sail_6000 Re metadata is WRONG** (UQ_PLAN R5/R9: `Re_snap` and
   the inlet-table Re say 3900; the physics is Re 6000; the staged fix is
   commit 184ddd9, execute-on-access). Until the rebuild lands, sail_6000
   is NOT a usable Re-OOD member for M1/M2 (zeta reaches the models as 0).
   The M3 gate sees it only through non-zeta features — its zeta axis is
   dropped as zero-variance on the single-member sub pool anyway (printed
   at fit).
2. **telS-A**: the anchored FPC ensemble excludes it (this is the point of
   `conf_piff_nr_fpc_v4_ens.yaml`), but the deployed v4 CNN and every
   older FPC artifact DID train on it — state this whenever comparing.
3. The ensemble/SWAG spreads are epistemic only; aleatoric reporting stays
   with the calibrated sigma story. No coverage claims from raw spread
   (lambda=1) — calibrate first (§1).
4. Anchored members must NEVER be warm-started from each other or from the
   v4 champion — the anchor is the member's own fresh init (enforced:
   `--anchor` refuses `--init-ckpt*`).

## 5. Inventory (what was built)

| piece | file |
|---|---|
| anchored regularizer + prior-variance rule | `ml_closure/anchored.py` |
| trainer flags (--anchor/--swag/--resume) | `ml_closure/train_cnn.py` |
| SWAG collector/sampler | `ml_closure/swag.py` |
| SWAG eval | `ml_closure/swag_eval.py` |
| ensemble wrapper + manifest + a-priori eval | `ml_closure/ensemble_eval.py` |
| passenger: manifest support | `ml_closure/closure_forcing.py`, `ml_closure/nr_perfect_run.py` |
| gate summaries / GMM / fit+score CLI | `ml_closure/ood_summaries.py`, `ml_closure/ood_gmm.py`, `ml_closure/ood_gate.py` |
| FPC ensemble conf (telS-A held out) | `ml_closure/conf_piff_nr_fpc_v4_ens.yaml` |
| sbatch | `scripts/orcd/anchored_ens_orcd.sbatch`, `swag_orcd.sbatch`, `ood_gate_orcd.sbatch` |
