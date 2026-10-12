#!/bin/bash
# L-A5 sweep runner b: separating the moving-flow (Doppler) mechanism from heat stiffness
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python a5_sweep.py pe_pfloor wave_m03_h0 wave_rest_h0 wave_m03_r5
echo A5B_SWEEP_DONE
