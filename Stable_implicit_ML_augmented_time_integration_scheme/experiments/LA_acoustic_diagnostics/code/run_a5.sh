#!/bin/bash
# L-A5 sweep runner (laptop, 1 BLAS thread, sequential; resumable). v2: + FH variant
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python a5_sweep.py pe_pfloor wave_rest_h30 wave_m03_h30 wave_rest_r5 wave_m03_r5 unif_m03_h30 unif_m03_r5 wave_rest_h0 wave_m03_h0
python a5_sweep.py pe_pfloor tvar2_r5 tvar5_r5 tvar27_r5 uvar010_r5 uvar035_r5 tvar27uvar035_r5
python a5_sweep.py pe_pfloor tvar2_h30 tvar5_h30 tvar27_h30 uvar010_h30 uvar035_h30 tvar27uvar035_h30
python a5_sweep.py pe_run wave_rest_h30 wave_m03_h30 wave_rest_r5 wave_m03_r5 unif_m03_r5
echo A5_SWEEP_DONE
