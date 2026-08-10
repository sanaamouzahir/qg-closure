#!/bin/sh
# make_deploy_sha.sh -- regenerate DEPLOY_SHA from the DEPLOYED BYTES.
#
# WHY THIS EXISTS (2026-08-10). DEPLOY_SHA used to be a git commit id typed
# in by hand at deploy time, and every job script echoes it as `code_sha`;
# three of them export it as NR_CODE_SHA, which the payloads write into
# meta.json. On 2026-08-10 it still read de33db99 (file mtime Aug 7 19:40)
# while nr_perfect_run.py and closure_forcing.py had been replaced that
# morning (mtime Aug 10 12:24) -- established by comparing mtimes on mseas.
# The deployed tree is not git-managed there (broken .git worktree
# pointer), so NO git sha can honestly name it. A hand-maintained value
# will go stale again; a derived one cannot.
#
# What it writes, in the directory it is run from:
#   DEPLOY_SHA           one line, `tree-sha256:<64 hex>` -- safe to use as
#                        an env value, and self-labelling so nobody reads it
#                        back as a git commit.
#   DEPLOY_MANIFEST.txt  the per-file sha256 list the digest is taken over,
#                        plus when and by whom it was generated.
#
# The digest is sha256 of the sorted `sha256sum` lines of every top-level
# *.py and *.sh. -maxdepth 1 keeps _predeploy_bak_*/ and __pycache__/ out:
# those are not what runs. Run this as the last step of every deploy.
set -e
cd "$(dirname "$0")"
FILES=$(find . -maxdepth 1 \( -name '*.py' -o -name '*.sh' \) | sort)
test -n "$FILES" || { echo "no *.py/*.sh here" >&2; exit 1; }
sha256sum $FILES > .deploy_manifest.tmp
DIGEST=$(sha256sum < .deploy_manifest.tmp | cut -d' ' -f1)
{
  echo "# DEPLOY MANIFEST -- generated $(date -Is) by $(whoami)@$(hostname)"
  echo "# tree-sha256:$DIGEST = sha256 of the sorted sha256sum lines below."
  echo "# This is a CONTENT digest of the deployed bytes, not a git commit:"
  echo "# the deployed tree is not git-managed on this host."
  cat .deploy_manifest.tmp
} > DEPLOY_MANIFEST.txt
rm -f .deploy_manifest.tmp
printf 'tree-sha256:%s\n' "$DIGEST" > DEPLOY_SHA
echo "DEPLOY_SHA = tree-sha256:$DIGEST"
echo "$(grep -c '' DEPLOY_MANIFEST.txt) lines in DEPLOY_MANIFEST.txt"
