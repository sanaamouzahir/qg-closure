#!/usr/bin/env bash
# PART_C C6 chain: each run takes the PART_C heavy3 slot on its own (FIFO interleaves with queue3.sh; never two slots).
E13="$(cd "$(dirname "$0")/../.." && pwd)"; PY=/c/Users/mouza/u1venv/Scripts/python.exe; cd "$E13/code/C"
M=a20,afull,adiac,charadi,fftmean,schur_fft,schur_fft_0.1,schur_adi,schur_none,sne,sneR_lu,sneR_cheb20
echo "$(date +%FT%T) c6 chain start" >> "$E13/results/C/c6_chain.log"
bash "$E13/code/tools/heavy3.sh" C_c6_2d32 $PY c6_run.py 2d_N32 2 32 $M uniform,heater,heater_sym,heater_kp,vortex > "$E13/results/C/log_c6_2d32.txt" 2>&1
echo "$(date +%FT%T) 2d32 rc=$?" >> "$E13/results/C/c6_chain.log"
bash "$E13/code/tools/heavy3.sh" C_c6_1d256 $PY c6_run.py 1d_N256 1 256 $M uniform,heater,heater_sym,heater_kp > "$E13/results/C/log_c6_1d256.txt" 2>&1
echo "$(date +%FT%T) 1d256 rc=$?" >> "$E13/results/C/c6_chain.log"
bash "$E13/code/tools/heavy3.sh" C_c6_2d64 $PY c6_run.py 2d_N64 2 64 a20,afull,fftmean,schur_fft,schur_none,sne,sneR_lu uniform,heater,heater_sym,vortex > "$E13/results/C/log_c6_2d64.txt" 2>&1
echo "$(date +%FT%T) 2d64 rc=$?" >> "$E13/results/C/c6_chain.log"
bash "$E13/code/tools/heavy3.sh" C_c6_vtx0 $PY c6_run.py 2d_N64_vortex_nocpl 2 64 schur_fft,schur_none vortex 0.05,0.3,0.9 1,5,20,50 0 > "$E13/results/C/log_c6_vtx0.txt" 2>&1
echo "$(date +%FT%T) vtx0 rc=$?" >> "$E13/results/C/c6_chain.log"
bash "$E13/code/tools/heavy3.sh" C_c6_2d32b $PY c6_run.py 2d_N32 2 32 $M heater_kp,vortex > "$E13/results/C/log_c6_2d32b.txt" 2>&1
echo "$(date +%FT%T) 2d32b rc=$?" >> "$E13/results/C/c6_chain.log"
