#!/bin/bash
# L-A1 run side (amended by L-A2 spec section 1), gated on L1 (spec v2 launch order):
#   16^3 starts when every L1 "rep x20/x10" (weak-heater 128^3 replay) line is done;
#   32^3 starts when the L1 queue has no x20/x10 line left.
# Waits for >= 1.5 GB free RAM before each cell.  JAX CPU 2 threads.  Resumable (cells skipped if present).
cd "$(dirname "$0")"
L1Q=../../L1_continuous_limiter/code
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2" OMP_NUM_THREADS=2
PY=/c/Users/mouza/u1venv/Scripts/python.exe
LOG=../results/A1/logs/arnoldi.log
remaining() { grep -vxF -f $L1Q/queue.done $L1Q/queue.txt | grep -v '^#' | grep -v '^$'; }
freegb() { powershell -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,2)"; }
waitram() { while :; do f=$(freegb); awk -v f="$f" 'BEGIN{exit !(f>=1.5)}' && break; echo "$(date +%T) waiting RAM ($f GB)" >> $LOG; sleep 300; done; }
run() { waitram; echo "$(date +%T) start $*" >> $LOG; $PY -u -W ignore a1_arnoldi.py "$@" >> $LOG 2>&1; }
echo "$(date +%FT%T) run_a1 start pid=$$" >> $LOG
while remaining | grep -qE "rep x(20|10) "; do sleep 600; done
echo "$(date +%FT%T) L1 128^3 replays done -> 16^3" >> $LOG
for c in 1 2 3 4; do run 16 8 $c 60 H,P,P2,X pe_pfloor base; done
for c in 2 4; do run 16 8 $c 60 H,P pe_pfloor zerovel; done                 # H1/H2 discriminator (one change)
for a in 0.01 0.001 0; do for c in 2 4; do run 16 8 $c 60 P2,P pe_pfloor rip$a; done; done   # ripple probe
for c in 2 4; do run 16 8 $c 60 H,P pe_run base; done                         # weights check
while remaining | grep -qE " x(20|10)( |$)"; do sleep 600; done
echo "$(date +%FT%T) L1 has no 128^3 item left -> 32^3" >> $LOG
for c in 1 2 3 4; do run 32 4 $c 100 H,P,P2,X pe_pfloor base; done
echo "A1_ARNOLDI_DONE" >> $LOG
