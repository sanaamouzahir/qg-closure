#!/bin/bash
# Deploy this run's code/{*.py,*.slurm,PROVENANCE.txt} and ../setup/{case_*.json,numerical_setup.json} (P3 BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6/N128_t1.0) to ORCD (copy of the P2 deploy.sh: writes files via one ssh session through the WSL socket; prints
# sha256 on both sides -- compare them).  Payload = a .sh built from the files (heredocs of file bytes, LF).
set -e
to_wsl_path() { local p="$1"; command -v cygpath >/dev/null 2>&1 && p=$(cygpath -u "$p"); printf '%s\n' "$p" | sed -E 's#[\]#/#g; s#^([A-Za-z]):/#/\1/#; s#^/([A-Za-z])/#/mnt/\L\1/#'; }
# payload guard (machine check, 2nd occurrence of escape-corrupted edits 2026-09-26; ported from E3 deploy.sh):
# refuse any file with CR bytes, control characters [\x00-\x08\x0b-\x1f] or no trailing LF -> exit 3 before ssh.
guard() {
  if grep -qU $'\r' "$1"; then echo "CR bytes in $1" >&2; exit 3; fi
  if LC_ALL=C grep -qU -P '[\x00-\x08\x0b-\x1f]' "$1"; then echo "control characters in $1 (escape-corrupted edit?)" >&2; exit 3; fi
  [ -n "$(tail -c1 "$1")" ] && { echo "no trailing LF in $1" >&2; exit 3; }
  return 0
}
L="$(cd "$(dirname "$0")" && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P3_physics_variety/cases/BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6/runs/N128_t1.0/code'
# REMOTE SIDE (machine check after the 2026-09-27 truncation incident: `cat > f` on a full HOME emptied every target):
#   set -e; every file is written to a temp name .<f>.deploytmp and only then mv'd onto the target, so a failed write
#   (quota, full disk) aborts the payload and NEVER truncates the existing file.
# LOCAL SIDE: the remote sha256 list must equal the local one line for line; a mismatch, a missing line or an
#   empty-file hash (e3b0c442...) -> "DEPLOY SHA MISMATCH", exit 1 (E3 deploy.sh form).
# Test hook: DEPLOY_REMOTE_CMD replaces the ssh transport (used by the local stub test; never set in production).
{
  echo "set -e"
  echo "mkdir -p $R $R/../logs $R/../setup && cd $R"
  for f in "$L"/*.py "$L"/*.slurm "$L"/PROVENANCE.txt; do
    guard "$f"; b=$(basename "$f"); echo "cat > .$b.deploytmp <<'__EOF_$b'"; cat "$f"; echo "__EOF_$b"; echo "mv -f .$b.deploytmp $b"
  done
  for f in "$L"/../setup/case_*.json "$L"/../setup/numerical_setup.json; do
    guard "$f"; b=$(basename "$f"); echo "cat > ../setup/.$b.deploytmp <<'__EOF_$b'"; cat "$f"; echo "__EOF_$b"; echo "mv -f ../setup/.$b.deploytmp ../setup/$b"
  done
  echo 'chmod +x *.slurm'
  echo 'sha256sum *.py *.slurm PROVENANCE.txt ../setup/case_*.json ../setup/numerical_setup.json'
} > "$L/.deploy_payload.sh"
LOCAL=$(cd "$L" && sha256sum *.py *.slurm PROVENANCE.txt ../setup/case_*.json ../setup/numerical_setup.json | sed 's# [*]#  #' | sort)
echo "local:"; echo "$LOCAL"
if [ "${1:-}" = "--dry-run" ]; then echo "DRY RUN: guard passed for every payload file; payload built, nothing sent"; exit 0; fi
echo "remote:"
if [ -n "${DEPLOY_REMOTE_CMD:-}" ]; then
  REMOTE=$(bash -c "$DEPLOY_REMOTE_CMD" < "$L/.deploy_payload.sh" | tr -d '\r' | sed 's# [*]#  #' | sort) || true
else
  REMOTE=$(wsl.exe -e bash -c "ssh orcdw bash -s < '$(to_wsl_path "$L/.deploy_payload.sh")'" | tr -d '\r' | sed 's# [*]#  #' | sort) || true
fi
echo "$REMOTE"
NL=$(printf '%s\n' "$LOCAL" | grep -c .)
if [ "$LOCAL" == "$REMOTE" ] && [ "$NL" -gt 0 ] && ! printf '%s\n' "$REMOTE" | grep -q '^e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'; then
  echo "DEPLOY OK: $NL files, sha256 equal both sides"
else
  echo "DEPLOY SHA MISMATCH (or empty/missing remote file): local $NL lines, remote $(printf '%s\n' "$REMOTE" | grep -c .) lines" >&2
  exit 1
fi
