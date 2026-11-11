"""test_slurm_rc_lint.py -- the rc-propagation lint on the c_stop wrapper pattern (job 28509815) and on good patterns.
    python -B test_slurm_rc_lint.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slurm_rc_lint as R  # noqa: E402

BAD = '''#!/bin/bash
pids=()
for arm in measure nopass1; do
  ( export C_STOP_ARM=$arm
    $PY -B drive.py arms --arm $arm \
      > $A/run/$arm/task.log 2>&1; echo "== arm $arm rc $? $(date)" ) &
  pids+=($!)
done
wait "${pids[@]}"
echo "== done $(date)"
'''
GOOD = '''#!/bin/bash
PIDS=""
for i in 1 2; do
  $PY -B worker.py --wid $i > log_$i 2>&1 &
  PIDS="$PIDS $!"
done
w=0
for p in $PIDS; do wait $p; r=$?; [ $r -gt $w ] && w=$r; done
exit $w
'''
GOOD_SUB = '''#!/bin/bash
( $PY -B arm.py > t.log 2>&1; rc=$?; echo "== arm rc $rc"; exit $rc ) &
p=$!
wait $p; r=$?
exit $r
'''
ok = []
fb = R.lint_text(BAD, "bad")
ok.append(("the c_stop wrapper (echo ends the arm subshell, wait on all pids, no exit rc) -> R1, R2, R3: %s" % sorted(
    set(f[2] for f in fb)), sorted(set(f[2] for f in fb)) == ["R1", "R2", "R3"]))
ok.append(("per-pid wait + exit worst rc (the n2d3 body pattern) -> no finding: %s" % R.lint_text(GOOD), not R.lint_text(GOOD)))
ok.append(("a subshell that ends with 'exit $rc' -> no finding: %s" % R.lint_text(GOOD_SUB), not R.lint_text(GOOD_SUB)))
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
nd = R.lint_paths([os.path.join(here, "nn2_data_v3")])
ok.append(("nn2_data_v3 job scripts pass the lint: %s" % nd, not nd))
for n, v in ok:
    print("%s %s" % ("OK  " if v else "FAIL", n))
print("test_slurm_rc_lint: %d / %d OK" % (sum(v for _n, v in ok), len(ok)))
sys.exit(0 if all(v for _n, v in ok) else 1)
