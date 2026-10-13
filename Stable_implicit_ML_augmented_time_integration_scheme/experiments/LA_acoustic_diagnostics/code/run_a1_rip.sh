#!/bin/bash
# L-A1 ripple-probe extension (declared): amplitudes 0.1 c and 0.35 c (Taylor-Green's local Mach), P2 and P, CFL 2, 4
cd "$(dirname "$0")"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2" OMP_NUM_THREADS=2
PY=/c/Users/mouza/u1venv/Scripts/python.exe
LOG=../results/A1/logs/arnoldi_rip.log
for a in 0.1 0.35; do for c in 2 4; do echo "$(date +%T) start rip$a CFL $c" >> $LOG; $PY -u -W ignore a1_arnoldi.py 16 8 $c 60 P2,P pe_pfloor rip$a >> $LOG 2>&1; done; done
echo RIP_DONE >> $LOG
