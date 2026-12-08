#!/bin/bash
#SBATCH -J ht1d_hermes
#SBATCH -p mit_normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
# ht1d_hermes_only.slurm -- ONE ORCD CPU job: the two HERMES arms (coupled 545, uncoupled 565) of the 1-D test to T = 5 again, with the
# fallback-piece stop rule of 8 Dec (a fired piece pass is tested on D = d + c), into a NEW RUN folder.  HERM is not rerun.
# CODE: git only.  The launcher is taken from git at COMMIT (ml/hermes_test_1d/ht1d_launch.sh, which itself pins the whole package
# from git blobs at COMMIT and refuses to run if its own bytes differ from that blob).  References: copied from OLD_RUN/references
# (read only; every copy sha256-verified against its source); nothing is written in OLD_RUN.
# LAUNCH (login node; the -o folder must exist; RUN must not exist or be a previous attempt of this same job):
#   sbatch -o <log dir>/ht1d_hermes_%j.out ht1d_hermes_only.slurm REPO COMMIT S5_ROOT RUN OLD_RUN [PIECE_STOP]
# TIME: job 32207181 measured the HERMES arms at 1.48 CPU-h of runs in total (564 runs; longest 148 s), plus ~3 s process start-up per
# run (~0.5 h), the 18 price tables (~10-60 s each, alone) and the fire timing: ~2 CPU-h -> ~10 min of runs on 16 workers + ~15 min of
# prices / copies; 1 h 30 asked (x 3).  MEMORY: one worker < 1 GB; 16 workers -> 32G.  Resumable: a rerun skips the DONE runs.
set -uo pipefail
die() { echo "ERROR: $*" >&2; exit 2; }
[ $# -ge 5 ] || die "usage: sbatch ht1d_hermes_only.slurm REPO COMMIT S5_ROOT RUN OLD_RUN [PIECE_STOP]"
REPO="$1"; COMMIT="$2"; S5="$3"; RUN="$4"; OLD="$5"; PSTOP="${6:-D}"
SCR=/orcd/scratch/orcd/010/sanaamz
REL=HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration/ml/hermes_test_1d
[ -n "${SLURM_JOB_ID:-}" ] || die "a job script: sbatch it"
case "$RUN" in "$SCR"/*) ;; *) die "RUN must lie under $SCR/: $RUN";; esac
case "$RUN" in /orcd/pool*|*/../*|*/..) die "RUN refused: $RUN";; esac
[ -d "$OLD/references" ] || die "no $OLD/references"
case "$(readlink -m "$RUN")/" in "$(readlink -m "$OLD")"/*) die "RUN must be outside OLD_RUN";; esac
git -C "$REPO" cat-file -e "$COMMIT^{commit}" 2>/dev/null || die "commit $COMMIT not in $REPO (fetch the pushed branch first)"
FULL="$(git -C "$REPO" rev-parse "$COMMIT^{commit}")"
git -C "$REPO" -c core.autocrlf=false show "$FULL:$REL/ht1d_hermes_only.slurm" | cmp -s - "$0" || die "this script differs from $REL/ht1d_hermes_only.slurm at $FULL"
mkdir -p "$RUN/launcher" || die "mkdir $RUN"
git -C "$REPO" -c core.autocrlf=false show "$FULL:$REL/ht1d_launch.sh" > "$RUN/launcher/ht1d_launch.sh" || die "git show ht1d_launch.sh"
echo "ht1d_hermes_only job $SLURM_JOB_ID on $(hostname) $(date -u +%FT%TZ): RUN $RUN commit $FULL old refs $OLD/references piece_stop $PSTOP"
HT1D_REPO="$REPO" HT1D_REF_SRC="$OLD/references" HT1D_PIECE_STOP="$PSTOP" \
  bash "$RUN/launcher/ht1d_launch.sh" "$RUN" "$FULL" "$S5" "${SLURM_CPUS_PER_TASK:-16}" hermes-only
RC=$?
echo "ht1d_hermes_only: launcher exit $RC ($(date -u +%FT%TZ)); report: $RUN/report/runs_all.csv"
exit $RC
