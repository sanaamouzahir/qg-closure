#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006          # CUDA init fails on this node (21 + 22 Oct: three jobs)
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -J ml3d_lane
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/ml3d/jobs/logs/training_data_20261022/%x.%j.log
# The 3-D ML lane in ONE bundled, resumable GPU job (ORCD 5-job cap: one job, no array, no chain, no retry loop).
# Written by the Opus code agent 2026-10-22; NOT submitted by it.  No time request: the partition default applies.
# Log directories (Slurm does not create them; in the MAIN tree), then, e.g. from the code tree:
#     mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/ml3d/jobs/logs/{training_data,nets,step_profile,apriori,inloop}_20261022
#     cd <code tree> && STAGES=data sbatch --export=ALL,S5_CODE_ROOT=<code tree> ml3d/jobs/ml3d_lane.slurm
#     STAGES="data train price apriori" sbatch ml3d/jobs/ml3d_lane.slurm
# Save tree (V:/PLAN_3D_SAVE_TREE.md), pool root POOL = ML3D_POOL (default /orcd/pool/005/sanaamz/ml3d):
#   data      $POOL/data/training_data_20261022/<train|val|test|train_loop|val_loop>/<case>/<run_label>/
#             {passes/, steps/, steps_log.jsonl, trace.npz, meta.json}
#   nets      $POOL/models/nets_20261022/<model name>/{weights.pkl, manifest.json, state/}
#   a priori  $POOL/results/apriori_20261022/<case>/N<size>/{json,md}
#   in loop   $POOL/results/inloop_20261022/<arm>/<case>/{json,md}   (the in-loop table AND the S5-style arm rows)
#   logs      ml3d/jobs/logs/<campaign>/ : the job log under training_data_20261022, each stage's output also in
#             ml3d/jobs/logs/<stage campaign>/<stage>.<jobid>.log (data/loopdata -> training_data, train/train_loop -> nets,
#             price -> step_profile, apriori -> apriori, inloop/arms -> inloop; all _20261022)
# Splits (ml3d/splits3d.py, design sanaa_1022): train KHr, SLABprm, H1 (64^3) | val HOT (64^3, window 31000) | test T_case
# Q1a + TGVL (64^3, fields) and T_res H1 + TGVL (128^3, metrics only: scalars + steps_log, no fields); test runs -> test/
#     STAGES="loopdata train_loop price inloop arms" sbatch ml3d/jobs/ml3d_lane.slurm
# RESUME: resubmit THE SAME command after a kill / time-out; every stage continues where it stopped:
#   data / loopdata  a run whose meta.json says finished is skipped; an unfinished run folder is cleared and redone; every
#                    file written atomically (meta.json last, via .tmp + replace); one python process per (case, rung)
#   train / train_loop  each trainer resumes from its per-epoch state <models>/<name>/state/train_state.pkl (--resume: true
#                    resume, bit-identical to an uninterrupted fit; a finished model (complete manifest, state/ removed) is
#                    skipped)
#   price            Agent A's net price stage (PRICE_CLI, default his s5_cost.py netprices command; resume-safe on its own)
#   apriori          recomputed (cheap, a-priori tables written atomically)
#   inloop           a (case, rung) whose _runs/inloop_one_<run>.json exists is skipped; the tables are rewritten atomically
#   arms             an arm whose <arm>/<case>/json/<case>__<arm>.json is complete (wall_total_s written) is skipped
# Results live in a STABLE folder ($RES, not per job) so a resubmission finds them.  DRYRUN=1 prints every command, runs nothing.
# Stages:
#   data        ml3d.v3.data generate train | val | T_case | T_res   (the base records, linear weights; save spacing
#               SAVE_SPACING, default even:16 -> full fields of 16 evenly spaced steps + all their passes; strat:16 = the
#               stratified choice, OFF by default until Sanaa rules; T_res keeps scalars + steps_log only)
#   train       N2 full + N2 separable (rate-weighted), N3, the v2 estimator, the Step-1 predictor P1 (FULL fields)
#   price       the TRAINED nets priced under the keys the arms charge (nn[<manifest name>], feat[<builder>]): PRICE_CLI
#   apriori     the a-priori tables on val and on the 64^3 test cases (band table, e_ML / e_sharp, predictor gain), per
#               (case, N, rung)
#   loopdata    ml3d.v3.data generate train | val with the N2 net in the pass loop -> train_loop | val_loop
#   train_loop  N2 retrained with the in-loop records (--loop) -> ${N2}_full_loop (the in-loop arm's model)
#   inloop      the nets in the loop vs the scheme without nets on val, per (case, N, rung, arm); the N2loop arm loads
#               ${N2}_full_loop (manifest data.loop true, checked), every row records the manifests it loaded
#   arms        the ML arms run exactly like the S5 comparator rows (error at T vs the RK3 reference, f, wall, compile),
#               one process per case (ARM_CASES, default the six cases); rhem3_N2loop loads ${N2}_full_loop
# Every data / in-loop / arms run is its own python process (the adapter caches compiled solves per process: ml3d/ctxguard.py).
# Gates (each a STOP, exit non-zero): sha256 of every ml3d / integrators file against ml3d/jobs/SHA256.txt (written on
# the laptop by ml3d/jobs/make_sha.sh after the last edit), the leak audit, GPU visible to JAX.
set -u
# CODE vs OUTPUT trees (the s5_probe.slurm pattern, 22 Oct): the code may run from a SEPARATELY deployed tree
# (experiments/S5_3d/deploy.sh --dest s5_trees/<short>) so a running job in the main tree is never overwritten:
#   CODE_ROOT = $S5_CODE_ROOT (default: the main tree) holds the code and the sha gate (D = CODE_ROOT, the cwd of every stage);
#   the python env, the E31 code / X3 heat preconditioner / references (S5_EXPERIMENTS, INTEGRATORS_EXPERIMENTS), the job and
#   stage logs and the price outputs are the MAIN tree's; the bulk data / nets / results are on the pool (ML3D_POOL).
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
CODE_ROOT=${S5_CODE_ROOT:-$MAIN}
D=$CODE_ROOT
PY=$MAIN/env/bin/python
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments S5_CODE_ROOT=$CODE_ROOT
POOL=${ML3D_POOL:-/orcd/pool/005/sanaamz/ml3d}
export ML3D_DATA=$POOL/data/training_data_20261022 ML3D_MODELS=$POOL/models/nets_20261022
RES=${ML3D_RESULTS:-$POOL/results}
LOGS=$MAIN/ml3d/jobs/logs
STAGES=${STAGES:-"data train price apriori"}
SAVE=${SAVE_SPACING:-strat:16}       # Sanaa 2026-10-22: the stratified choice is the default (even:16 selectable)
N2=${N2_NAME:-n2_dil4} N3=${N3_NAME:-n3_v1} P1=${P1_NAME:-p1_small} E2=${E2_NAME:-est2_v1}
# the trained-net price stage (Agent A's s5_cost.py netprices: skips keys already priced and names without a manifest; exit
# 2 = a case's 64^3 price table is missing (the cost job's stage 1 first), 3 = another GPU model's table or a duplicate key)
PRICE_CLI=${PRICE_CLI:-"$PY -B experiments/S5_3d/code/s5_cost.py netprices --case TGVL_64,KHr_64,SLABprm_64,Q1a_64,H1_64,HOT_64 --models-root $ML3D_MODELS --names ${N2}_full,${N2}_full_loop,${N2}_sep,$N3,$E2,$P1 --out $MAIN/experiments/S5_3d"}   # --out = the MAIN tree's S5 folder (campaign step_profile_20261022)
run() { echo "== $*"; if [ "${DRYRUN:-0}" = 1 ]; then return 0; fi; "$@" 2>&1 | tee -a "$SLOG"; return ${PIPESTATUS[0]}; }
campaign() { case $1 in data|loopdata) echo training_data_20261022 ;; train|train_loop) echo nets_20261022 ;;
             price) echo step_profile_20261022 ;; apriori) echo apriori_20261022 ;; *) echo inloop_20261022 ;; esac; }
[ "${DRYRUN:-0}" = 1 ] || cd $D
echo "== code root $CODE_ROOT  (deployed: $(head -1 $CODE_ROOT/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  env $PY"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-dry}  stages: $STAGES  pool $POOL  results $RES  save $SAVE"
if [ "${DRYRUN:-0}" != 1 ]; then
  ( cd $D && sha256sum -c --quiet ml3d/jobs/SHA256.txt ) || { echo "== STOP: code differs from ml3d/jobs/SHA256.txt"; exit 4; }
  $PY -B -m ml3d.leak3d || { echo "== STOP: leak audit"; exit 6; }
  $PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== GPU visible to JAX:', d.device_kind)" || { echo "== NO GPU visible to JAX"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 PYTHONDONTWRITEBYTECODE=1
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
[ "${DRYRUN:-0}" = 1 ] || mkdir -p $RES $ML3D_DATA $ML3D_MODELS
R="--resume"
NETS="--n2 ${N2}_full --n3 $N3 --p1 $P1"
for st in $STAGES; do
  SLOG=$LOGS/$(campaign $st)/$st.${SLURM_JOB_ID:-dry}.log
  [ "${DRYRUN:-0}" = 1 ] || mkdir -p $(dirname $SLOG)
  echo "== stage $st  $(date)  log $SLOG"
  case $st in
    data)       for sp in ${DATA_SPLITS:-train val T_case T_res}; do      # DATA_SPLITS picks groups (smaller jobs)
                  run $PY -B -m ml3d.v3.data generate $sp --root $ML3D_DATA --save-spacing $SAVE
                  run $PY -B -m ml3d.v3.data count $sp --root $ML3D_DATA
                done ;;
    train)      run $PY -B -m ml3d.v3.train N2 ${N2}_full --arch dil4 --variant full --rate-weight $R
                run $PY -B -m ml3d.v3.train N2 ${N2}_sep --arch dil4 --variant sep --rate-weight $R
                run $PY -B -m ml3d.v3.train N3 $N3 $R
                run $PY -B -m ml3d.v2.train_est $E2 $R
                run $PY -B -m ml3d.v2.train_pred $P1 --arch small $R ;;
    price)      run bash -c "$PRICE_CLI" ;;
    apriori)    for sp in val T_case; do
                  run $PY -B -m ml3d.v3.evaluate apriori $sp $NETS --out $RES/apriori_20261022
                  run $PY -B -m ml3d.v3.evaluate apriori $sp --n2 ${N2}_sep --tag sep --out $RES/apriori_20261022
                done ;;
    loopdata)   for sp in train val; do
                  run $PY -B -m ml3d.v3.data generate $sp --root $ML3D_DATA --net ${N2}_full --models $ML3D_MODELS --save-spacing $SAVE
                done ;;
    train_loop) run $PY -B -m ml3d.v3.train N2 ${N2}_full_loop --arch dil4 --variant full --rate-weight --loop $R ;;
    inloop)     run $PY -B -m ml3d.v3.evaluate inloop val $NETS --n2loop ${N2}_full_loop --out $RES/inloop_20261022 --max-steps 20 ;;
    arms)       for c in ${ARM_CASES:-TGVL_64 KHr_64 SLABprm_64 H1_64 Q1a_64 HOT_64}; do
                  run timeout 90m $PY -B -m ml3d.v3.arms run --case $c \
                      --arms ${ARMS:-rhem3_N3,rhem3_N2N3,rhem3_N2loopN3} --models $ML3D_MODELS \
                      $NETS --n2loop ${N2}_full_loop --out $RES/inloop_20261022 --repeats 3
                done ;;
    *)          echo "== unknown stage $st"; exit 7 ;;
  esac
  echo "== stage $st done  $(date)"
done
echo "== done $(date)"
exit 0
