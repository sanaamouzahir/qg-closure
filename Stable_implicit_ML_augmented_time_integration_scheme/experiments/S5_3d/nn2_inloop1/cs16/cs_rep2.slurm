#!/bin/bash
#SBATCH -p mit_normal
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH -J cs16_rep2
#SBATCH --open-mode=append
# cs_rep2.slurm = cs_rep.slurm with cs_report5e.py (pricing-only rc 6 test widened) and cs_runtable2.py (wp_runtable.build);
# job 29530959 reported 34 completed Eref rc 6 runs as not completed and its runtable step failed.  cs_rep.slurm -- the conduction sweep's REPORTS, CPU only (coordinator 18 Nov): job 29480557's Eref report crashed in
# wp_report5's pricing-effect table (None arithmetic net price) and the floor-only tree never got its reports (S10
# cancelled).  For each tree (RUN = floor-only HERM / HERMES, RUN/eref = HERM+Eref / HERMES+Eref): cs_report5d (V2 per
# case, measured net price = HEADLINE, arithmetic beside, UNRELIABLE; rc 6 pricing-only = completed; None-safe pricing
# effect; runs_not_completed.csv) -> wp_report6 (Pareto envelope, half decades, both norms) -> cs_runtable (per-run
# tables) -> cs_optcheck; then cs_report (kappa0 tables), cs_cmp4 (4 arms), cs_passcmp (passes floor-only vs Eref),
# cs_progress.  No jax compute (JAX_PLATFORMS=cpu); startup reads no pool.  Env: RUN, S5_CODE_ROOT; stamps _rep.
set -u
echo "== cs16 reports START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${RUN:?}" "${S5_CODE_ROOT:?}"
C=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/cs16
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2 IL_DATA_ROOT=$RUN/il_data
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $(cat $RUN/TREE_rep2.txt)" ] || { echo "== STOP: tree != TREE_rep2.txt"; exit 2; }
( cd $C && sha256sum -c --quiet $RUN/CODE_SHA256_rep2.txt ) || { echo "== STOP: cs16 code sha (rep2)"; exit 2; }
. $R2/il2_env.sh
unset IL_FAULT_LOG IL_FAULT_EVERY
export JAX_PLATFORMS=cpu PYTHONFAULTHANDLER=1
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
cd $S5_CODE_ROOT
step() { local n=$1; shift; "$@" >> $RUN/log/rep2_$n.log 2>&1; echo "== $n rc $? $(date)"; }
for T in $RUN $RUN/eref; do
  t=$(basename $T)
  step ${t}_report5d $PY -B $C/cs_report5e.py report --plan $T/plan.json --out $T --census $RUN/inputs/empty_census.csv
  step ${t}_report6 $PY -B $W/wp_report6.py --out $T
  step ${t}_runtable $PY -B $C/cs_runtable2.py --out $T
  step ${t}_optcheck $PY -B $C/cs_optcheck.py --out $T
done
step report_kappa $PY -B $C/cs_report.py --out $RUN
step cmp4 $PY -B $C/cs_cmp4.py --out $RUN
step passcmp $PY -B $C/cs_passcmp.py --out $RUN
step progress $PY -B $C/cs_progress.py --out $RUN
echo "== cs16 reports END $(date)"
