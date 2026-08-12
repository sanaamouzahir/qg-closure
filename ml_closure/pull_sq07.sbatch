#!/bin/bash
#SBATCH -J sq07_pull
#SBATCH -p mit_normal
#SBATCH -c 4
#SBATCH -t 01:00:00
#SBATCH --mem=32G
#SBATCH -o slurm_logs/sq07_pull.%j.out
# pull_sq07.sbatch -- reduce the FPSq-chirp ORCD lockstep twin
# (Slurm 20289456, NR_SGSBRINK_25P) against the STORED fDNS product via
# pull_fdns_final7.py (the same code path that produced the FPC
# 07_subgrid_plus_brinkman bundle -- L009 single source), then run the
# finiteness/window/sha gate (pull_sq07_verify.py) before the bundle is
# allowed to travel.  Tracked payloads, no heredocs (L017).
set -e
source ~/qg-env-piff/bin/activate
cd ~/qg-closure/ml_closure
echo "[job] deployed hashes:"
sha256sum pull_fdns_final7.py pull_sq07_verify.py pull_sq07.sbatch
python pull_fdns_final7.py sq07_subgrid_plus_brinkman
python pull_sq07_verify.py
echo "[job] done rc=0"
