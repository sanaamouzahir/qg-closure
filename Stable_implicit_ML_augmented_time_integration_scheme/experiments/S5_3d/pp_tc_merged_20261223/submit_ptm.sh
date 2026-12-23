#!/bin/bash
# submit_ptm.sh -- submits ptm_job.slurm ("Step probe", mit_normal_gpu, 1 L40S, 16 CPUs, 128G, 5:50 segments + requeue):
# the 2-D price tables (tree PP) then the TGV comparator (tree TC) as ONE job.  Refuses unless: fewer than 3 of our jobs
# (pending included) are on mit_normal / mit_normal_gpu; all three tree stamps match; no tree is on the never-submit list;
# none of the output dirs exists.  Output roots = the two separate jobs' own (submit_pp.sh / submit_tc.sh), so
# pp_reprice.py and the TGV report read the same folders.  No python (login node).
# Run on the ORCD login node:
#   bash <merged tree>/.../pp_tc_merged_20261223/submit_ptm.sh <merged full sha> <pp full sha> <tc full sha> [--dry]
# --dry: every check run and printed, the sbatch command printed; nothing created, sbatch NOT called.
set -u
M_TREE=${1:?usage: submit_ptm.sh <merged sha> <pp sha> <tc sha> [--dry]}
PP_TREE=${2:?usage}; TC_TREE=${3:?usage}; DRY=0; [ "${4:-}" = --dry ] && DRY=1
SI=Stable_implicit_ML_augmented_time_integration_scheme
K="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
M_ROOT="$(cd "$K/../../.." && pwd)"
PP_ROOT=$HOME/s5_trees/${PP_TREE:0:8}/$SI
TC_ROOT=$HOME/s5_trees/${TC_TREE:0:8}/$SI
SCR=/orcd/scratch/orcd/010/sanaamz/paper_anchored_herm
PP_OUT=$SCR/paa_price_tables_1
TC_OUT=$SCR/tgv_train_cmp_1
M_OUT=$SCR/pp_tc_merged_1
bad=0
no() { echo "REFUSED: $1"; bad=1; [ $DRY = 1 ] || exit "${2:-2}"; }
for t in "$M_TREE" "$PP_TREE" "$TC_TREE"; do
  [ ${#t} = 40 ] || no "'$t' is not a full commit sha"
  case "${t:0:8}" in f1d3ff06|51c6b5e8|b0392e78|61729164|3f3fd734) no "tree $t is on the never-submit list" ;; esac
done
[ "$(head -1 "$M_ROOT/COMMIT.txt" 2>/dev/null)" = "commit $M_TREE" ] || no "$M_ROOT/COMMIT.txt != commit $M_TREE"
[ "$(head -1 "$PP_ROOT/COMMIT.txt" 2>/dev/null)" = "commit $PP_TREE" ] || no "$PP_ROOT/COMMIT.txt != commit $PP_TREE"
[ "$(head -1 "$TC_ROOT/COMMIT.txt" 2>/dev/null)" = "commit $TC_TREE" ] || no "$TC_ROOT/COMMIT.txt != commit $TC_TREE"
[ -x "$PP_ROOT/experiments/S5_3d/paa_price_tables_20261222/pp_job.slurm" ] || no "pp_job.slurm missing / not executable"
[ -x "$TC_ROOT/experiments/S5_3d/tgv_train_cmp_20261222/tc_job.slurm" ] || no "tc_job.slurm missing / not executable"
[ -x "$K/ptm_job.slurm" ] && [ -f "$K/ptm_state.py" ] || no "ptm_job.slurm / ptm_state.py missing"
for o in "$PP_OUT" "$TC_OUT" "$M_OUT"; do [ ! -e "$o" ] || no "$o exists"; done
U="${USER:-$(id -un)}"
Q=$(squeue -u "$U" -h -t PENDING,RUNNING,CONFIGURING,REQUEUED,SUSPENDED -o "%P") || no "squeue failed" 3
n=$(printf "%s\n" "$Q" | grep -c '^mit_normal')
case "$n" in ''|*[!0-9]*) no "job count '$n' unreadable" 3 ;; esac
[ "$n" -lt 3 ] 2>/dev/null || { squeue -u "$U" -o "%i %P %j %T"; no "$n of our jobs on mit_normal(_gpu) (cap 3, pending included)" 3; }
export M_OUT M_ROOT M_TREE PP_OUT PP_ROOT PP_TREE TC_OUT TC_ROOT TC_TREE     # passed by --export=ALL (no commas)
CMD="sbatch -o $M_OUT/slurm-%j.out --export=ALL $K/ptm_job.slurm"
if [ $DRY = 1 ]; then
  echo "DRY: M_ROOT=$M_ROOT"; echo "DRY: PP_ROOT=$PP_ROOT"; echo "DRY: TC_ROOT=$TC_ROOT"
  echo "DRY: outs $PP_OUT $TC_OUT $M_OUT; our mit_normal jobs now: $n"
  echo "DRY: would run: mkdir -p $M_OUT $PP_OUT $TC_OUT && $CMD"
  [ $bad = 0 ] && echo "DRY: all checks pass (sbatch NOT called)" || echo "DRY: would REFUSE now (sbatch NOT called)"
  exit $bad
fi
mkdir -p "$M_OUT" "$PP_OUT" "$TC_OUT" && $CMD
