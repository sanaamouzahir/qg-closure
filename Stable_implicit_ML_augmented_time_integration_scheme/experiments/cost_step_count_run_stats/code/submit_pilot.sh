#!/bin/bash
# E2 pilot (supervisor step 2): one group of each measurement type M1-M8 on H1 at 64^3, through the real driver,
# into results_pilot/ (never results/).  Run from code/ on the login node: bash submit_pilot.sh
set -eu
cd "$(dirname "$0")"
mkdir -p ../logs/slurm/workers
export E2_RESULTS_DIR=results_pilot
export E2_GRID_OVERRIDE=64
export E2_ONLY="M1|H1|128|C|on M2i|H1|128|C|on M2ii|H1|128|C|on M3|H1|128|C|on M3add|H1|128|on M4a|H1|64 M4b|H1|64 M4c|H1|64 M5val|H1|64 M5|H1|64|c_rand M6|H1|64|am4_hf M7|H1|128|1 M8vec|H1|128 M8gm|H1|128|r30"
sbatch --parsable -J e2_chain_P --export=ALL e2_chain.slurm P
