#!/bin/bash
# L-A1 state builds (JAX CPU, 2 threads, laptop shared with L1): verify the 16^3 kappa x8 rebuild vs E29's, then 32^3 kappa x4
cd "$(dirname "$0")"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2" OMP_NUM_THREADS=2
PY=/c/Users/mouza/u1venv/Scripts/python.exe
$PY -W ignore a1_states.py 16 8 verify
$PY -W ignore a1_states.py 32 4
echo A1_STATES_DONE
