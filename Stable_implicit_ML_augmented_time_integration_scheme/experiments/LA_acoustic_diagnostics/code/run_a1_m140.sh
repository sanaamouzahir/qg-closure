#!/bin/bash
# L-A1 32^3 convergence follow-up (spec v2: if the 20 extremes move >= 1 % between 60 and 100 vectors, go to 140)
cd "$(dirname "$0")"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2" OMP_NUM_THREADS=2
PY=/c/Users/mouza/u1venv/Scripts/python.exe
LOG=../results/A1/logs/arnoldi_m140.log
until grep -q A1_ARNOLDI_DONE ../results/A1/logs/arnoldi.log; do sleep 300; done
for c in 1 2 3 4; do echo "$(date +%T) start 32 CFL $c m140" >> $LOG; $PY -u -W ignore a1_arnoldi.py 32 4 $c 140 H,P,P2,X pe_pfloor base >> $LOG 2>&1; done
echo M140_DONE >> $LOG
