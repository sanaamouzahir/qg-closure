#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH -J lk_dl
#SBATCH --open-mode=append
# lk_dl.slurm -- SUPERSEDED (Sanaa 23 Nov late: the download is lk_v.slurm's first phase; kept, not used).
# Was: CPU only, small: the paper's reference data (Zenodo 5803759, Re 1e5, drho 0, Dedalus 2048: 4 files of
# 1.51 GB) fetched into SCRATCH (never /orcd/pool, never the login node), md5-checked against the Zenodo record, their
# HDF5 layout recorded, then reduced to our grids (lk_ref.py prep: exact Fourier sampling at our cell centres, S on the
# native grid).  Resumable (curl -C -; each step skipped when its json says ok).  No afterok chain: phase V (lk_v.slurm)
# is submitted by main only after $LK_REF/prep.json says ok.
# Env (sbatch --export): LK_REF (scratch folder), S5_CODE_ROOT (the deployed tree), LK_TREE (its full commit).
set -u
echo "== lk_dl START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${LK_REF:?}" "${S5_CODE_ROOT:?}" "${LK_TREE:?}"
case "$LK_REF" in /orcd/pool*) echo "== STOP: LK_REF on the pool"; exit 2 ;; esac
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $LK_TREE" ] || { echo "== STOP: tree != LK_TREE"; exit 2; }
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export JAX_PLATFORMS=cpu PYTHONFAULTHANDLER=1
K=$S5_CODE_ROOT/experiments/S5_3d/lecoanet_kh2d
mkdir -p $LK_REF/log
( cd $S5_CODE_ROOT && sha256sum experiments/S5_3d/lecoanet_kh2d/lk_ref.py experiments/S5_3d/lecoanet_kh2d/lk_phys.py \
    experiments/S5_3d/lecoanet_kh2d/lk_dye.py ) > $LK_REF/log/CODE_SHA256_${SLURM_RESTART_COUNT:-0}.txt
$PY -c "import h5py" || { echo "== STOP: h5py missing in the env (needed by lk_ref layout / prep)"; exit 2; }
okj() { [ -f $LK_REF/$1.json ] && grep -q '"ok": true' $LK_REF/$1.json; }
okj fetch  || $PY -B $K/lk_ref.py fetch  --ref $LK_REF || { echo "== STOP: fetch (see $LK_REF/fetch.json)"; exit 2; }
okj layout || $PY -B $K/lk_ref.py layout --ref $LK_REF || { echo "== STOP: layout ($LK_REF/layout.json)"; exit 2; }
okj prep   || $PY -B $K/lk_ref.py prep   --ref $LK_REF --grids 256 512 || { echo "== STOP: prep"; exit 2; }
echo "== lk_dl END $(date): $LK_REF/prep.json ok"
