#!/bin/bash
#SBATCH -J e35_save_KHr64_x100
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E35_robustness_cost_arms/logs/%x.%j.log
# E35 save_KHr64_x100 moved off the laptop (coordinator 2026-10-15): the laptop save peaked above 5.3 GB and was still
# growing at ramp 5, with ~5.1 GB free when idle (LOG.md [JUDGMENT] 03:25).  Same code, same CPU path as the laptop queue
# item ('5.5 save_KHr64_x100 e35_save.py KHr64_x100'): JAX on CPU, float64 (e35_common sets JAX_PLATFORMS=cpu), so the
# saved step stays comparable with the laptop replays.  ONE item, no chain, no successor.  STATUS: READY, NOT SUBMITTED.
# Prerequisites when ORCD is back: the E35 code at this commit is on ORCD (git pull of the repo), and ORCD's JAX-Fluids
# is the stock commit (ORCD runs stock; the laptop assert on the Windows path is relaxed with E35_ALLOW_ANY_JF=1, and
# the path is printed below for the record).  Submit FROM experiments/E35_robustness_cost_arms/code/orcd:
#   sbatch e35_save_KHr64_x100.slurm
# Output: data/steps/KHr64_x100/ (fail / ctl_early / ctl_late) + results/save/KHr64_x100.json + logs/save_KHr64_x100.log.
# Bring back: data/steps/KHr64_x100/ and results/save/KHr64_x100.json; then append 'save_KHr64_x100 rc=0' to
# code/queue_E35.done on the laptop, which unblocks its replays (their 5.5-8.8 GB estimates may also need ORCD).
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E35=$D/experiments/E35_robustness_cost_arms
PY=$D/env/bin/python
mkdir -p $E35/logs
cd $E35/code
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  cpus ${SLURM_CPUS_PER_TASK:-?}"
[ -f $E35/results/save/KHr64_x100.json ] && { echo "== results/save/KHr64_x100.json exists: refusing to overwrite"; exit 2; }
export E35_ALLOW_ANY_JF=1 E35_TAG=save_KHr64_x100 JAX_PLATFORMS=cpu
$PY -c "import jaxfluids, jax; print('== jaxfluids', jaxfluids.__file__); print('== jax', jax.__version__)"
sha256sum e35_save.py e35_common.py e35_steps.py orcd/e35_save_KHr64_x100.slurm
/usr/bin/time -v $PY -u -W ignore e35_save.py KHr64_x100 --e35tag save_KHr64_x100
rc=$?
echo "== save_KHr64_x100 rc=$rc  $(date)"
exit $rc
