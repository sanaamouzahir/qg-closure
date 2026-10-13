#!/bin/bash
# L-A2 queue (laptop, JAX CPU 2 threads, sequential, resumable).  P2 (boosted product) NOT marched: L-A1's ripple probe
# found the gradient defect at TGV amplitude (spec L-A2 section 3: record the amplitude and stop that line).
cd "$(dirname "$0")"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2" OMP_NUM_THREADS=2
PY=/c/Users/mouza/u1venv/Scripts/python.exe
L=../results/A2/logs
echo "$(date +%FT%T) run_a2 start pid=$$" >> $L/queue.log
$PY -u -W ignore a2_units.py 16 8 > $L/units_16.log 2>&1
$PY -u -W ignore a1_arnoldi.py 16 8 2 60 X0 pe_pfloor base > $L/x0_16_cfl2.log 2>&1
$PY -u -W ignore a1_arnoldi.py 16 8 4 60 X0 pe_pfloor base > $L/x0_16_cfl4.log 2>&1
for c in 1 2 3 4 6 8; do for a in H P X X3; do
  echo "$(date +%T) start 16 $c $a" >> $L/queue.log
  $PY -u -W ignore a2_march.py 16 8 $c $a > $L/march_N16_cfl${c}_$a.log 2>&1
  tail -1 $L/march_N16_cfl${c}_$a.log >> $L/queue.log
done; done
$PY -u -W ignore a2_units.py 32 4 > $L/units_32.log 2>&1
$PY -u -W ignore a2_controls.py cap400 > $L/cap400.log 2>&1
for c in 1 2 3 4 6 8; do for a in H P X X3; do
  echo "$(date +%T) start 32 $c $a" >> $L/queue.log
  $PY -u -W ignore a2_march.py 32 4 $c $a > $L/march_N32_cfl${c}_$a.log 2>&1
  tail -1 $L/march_N32_cfl${c}_$a.log >> $L/queue.log
done; done
echo "A2_QUEUE_DONE" >> $L/queue.log
