#!/bin/bash
# L-A1 symbol side (light; JAX CPU 2 threads)
cd "$(dirname "$0")"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2" OMP_NUM_THREADS=2
PY=/c/Users/mouza/u1venv/Scripts/python.exe
$PY -W ignore a1_symbols.py 16 8 pe_pfloor > ../results/A1/logs/symbols_16.log 2>&1
$PY -W ignore a1_symbols.py 32 4 pe_pfloor > ../results/A1/logs/symbols_32.log 2>&1
$PY -W ignore a1_symbols.py 16 8 pe_run > ../results/A1/logs/symbols_16_perun.log 2>&1
echo A1_SYMBOLS_DONE >> ../results/A1/logs/symbols_32.log
