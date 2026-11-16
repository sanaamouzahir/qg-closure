#!/bin/bash
#SBATCH -p mit_normal
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH -J wp16_rep5b
# wp_report5b.slurm (= wp_report5.slurm running wp_report5b.py: the read-wrapper fix) -- the work-precision report under Sanaa's ruling of 16 Nov (option a: measured net price headline,
# arithmetic column beside it labelled UNRELIABLE).  CPU only (no jax).  Run AFTER the main job 29362856 and the resume
# job 29369395 have both finished.  The report folder the main job wrote (superseded wp_report2) is copied first to
# report_wp_report2/ (kept, never deleted); report/ is then rewritten by wp_report5.py.
# Env (sbatch --export): RUN (the main job's run_1, -D), S5_CODE_ROOT (the tree holding wp_report5.py).
set -u
echo "== wp16_rep5 START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${RUN:?}" "${S5_CODE_ROOT:?}"
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
( cd $W && sha256sum -c --quiet $RUN/CODE_SHA256.txt ) || { echo "== STOP: the run's wp16 code changed in this tree"; exit 2; }
[ -f $RUN/tables/KHr_64__main.json ] && [ -f $RUN/tables/TGVL_64__main.json ] || { echo "== STOP: tables missing"; exit 2; }
. $R2/il2_env.sh
export RCS_NO_POOL=1 JAX_PLATFORMS=cpu IL_FAULT_LOG=$RUN/log/faulthandler JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
if [ -d $RUN/report ] && [ ! -e $RUN/report_wp_report2 ]; then cp -a $RUN/report $RUN/report_wp_report2; fi
cd $S5_CODE_ROOT
$PY -B $W/wp_report5b.py report --out $RUN --census $RUN/inputs/comparator_runs_KH_TGV.csv > $RUN/log/report5b.log 2>&1
rc=$?
echo "== report5b.rc $rc"; tail -3 $RUN/log/report5b.log
echo "$rc $(date +%F\ %T) job_${SLURM_JOB_ID:-x}" > $RUN/done/report5b.rc
echo "== wp16_rep5 END $(date)"
