#!/bin/bash
# Relay FPCape-const_short (the TRUE geometry-OOD cape member) from mseas to
# ORCD. 2026-08-10. Runs ON mseas; streams over the existing ORCD control
# socket, so the bytes take one hop and are never base64/heredoc encoded --
# only this script travels that way.
#
# Verified before launch: scan_nans reports the member clean; the product npz
# carries 489 frames spanning t = 0.45 .. 220.05, so the cape checkpoint's
# t = [102, 120] evaluation window is covered by real frames (no tail fallback).
set -u
S=/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-simple-package-stable/src/qg/outputs/SGS_closure_ensemble_noreflection/FPCape-const_short
D='~/qg-data/SGS_closure_ensemble_noreflection/FPCape-const_short'
O="ssh -S $HOME/.ssh/cm-orcd sanaamz@orcd-login.mit.edu"

$O "mkdir -p $D" || { echo "FAIL mkdir"; exit 1; }

for f in DNS_LES_s8_specg_jac32_dl15.npz config.yaml U_of_t.npz; do
  if [ ! -f "$S/$f" ]; then echo "MISSING SOURCE $f"; exit 1; fi
  echo "=== $f  $(date +%H:%M:%S)  $(stat -c %s "$S/$f") bytes"
  $O "cat > $D/$f.part" < "$S/$f" || { echo "FAIL stream $f"; exit 1; }
  L=$(md5sum "$S/$f" | cut -d' ' -f1)
  R=$($O "md5sum $D/$f.part" | cut -d' ' -f1)
  echo "local  $L"
  echo "remote $R"
  if [ "$L" != "$R" ]; then echo "CHECKSUM MISMATCH $f -- left as .part"; exit 1; fi
  $O "mv $D/$f.part $D/$f"
  echo "OK $f  $(date +%H:%M:%S)"
done
echo "RELAY COMPLETE $(date +%H:%M:%S)"
