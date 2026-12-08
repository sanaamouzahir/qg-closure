#!/bin/bash
# test_tg2_codelist.sh -- the code-list blocks of tg2_job.slurm (">>> code list" and ">>> overlay pins", extracted by their
# markers, run as written) on a layout shaped like the ORCD deploy: a tree holding experiments/{S5_3d,P3_*} only (as
# s5_trees/<c8>), and an overlay INTEGRATORS_EXPERIMENTS holding E6 / X3 (as inloop1/run_1/ladder/exp).  Files = the git
# blobs of COMMIT.  Cases: (1) the deploy layout passes (job 31519142 failed it on the old block); (2) a changed overlay
# file stops; (3) the OLD block (git show 2283e4f8) fails on the same layout, for the right reason (missing E6 / X3).
# Usage: bash test_tg2_codelist.sh <repo> <commit>      (exit 0 = all three as expected)
set -u
REPO=$1; C=$2; SI=Stable_implicit_ML_augmented_time_integration_scheme; KREL=experiments/S5_3d/big1_tgv2d_20261203
W=$(mktemp -d); T=$W/tree/$SI; O=$W/exp; mkdir -p $T $O
git -C $REPO -c core.autocrlf=false show $C:$SI/$KREL/tg2_code_files.txt > $W/cl.txt
for f in $(grep -v "^#" $W/cl.txt | grep .); do
  case $f in experiments/S5_3d/*|experiments/P[0-9]*) d=$T/$f;; experiments/*) d=$O/${f#experiments/};; *) d=$T/$f;; esac
  mkdir -p $(dirname $d); git -C $REPO -c core.autocrlf=false show $C:$SI/$f > $d
done
block() { git -C $REPO -c core.autocrlf=false show $1:$SI/$KREL/tg2_job.slurm | sed -n "/^# >>> $2/,/^# <<< $2/p"; }
run() { ( set -u; S5_CODE_ROOT=$T; K=$T/$KREL; RUN=$W/run_$1; mkdir -p $RUN; INTEGRATORS_EXPERIMENTS=$O
          eval "$(block $2 'code list')"; eval "$(block $2 'overlay pins')"; echo PASSED ) 2>&1 | tail -2; }
ok=0
r1=$(run 1 $C); echo "(1) deploy layout: $r1"; echo "$r1" | grep -q PASSED || ok=1
echo "# changed" >> $O/E6_scheme_ml_free/code/e6_core.py
r2=$(run 2 $C); echo "(2) changed overlay file: $r2"; echo "$r2" | grep -q "STOP: overlay" || ok=1
git -C $REPO -c core.autocrlf=false show $C:$SI/experiments/E6_scheme_ml_free/code/e6_core.py > $O/E6_scheme_ml_free/code/e6_core.py
r3=$( ( set -u; S5_CODE_ROOT=$T; K=$T/$KREL; RUN=$W/run_3; mkdir -p $RUN
        eval "$(git -C $REPO -c core.autocrlf=false show 2283e4f8:$SI/$KREL/tg2_job.slurm | sed -n '36,37p')"; echo PASSED ) 2>&1 | tail -2)
echo "(3) old block on the same layout: $r3"; echo "$r3" | grep -q -E "(e6_core|x3_heatpc).py: No such file" || ok=1
rm -rf $W
[ $ok = 0 ] && echo "ALL OK" || echo FAILED
exit $ok
