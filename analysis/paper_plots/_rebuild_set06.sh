#!/usr/bin/env bash
# Re-render set 06 into the STAGING tree for all three geometries.
#
# WHY: set 06 was delivered at 22:50-22:59 on 2026-08-07.  Three modules it
# depends on changed AFTER that render -- pp_style.py (00:23:01),
# pp_timeresolved.py (00:23:55) and arm_palette.py (00:21:13) -- which is
# where the H4 Okabe-Ito palette and the H1 join reach this engine.  The
# DELIVERED C3 was opened and read: it carries the SUPERSEDED palette (SMAG
# solid purple, not #CC79A7 dash-dot), so the staleness is measured, not
# assumed.  Sets 01-05 are a different engine (fr_core) and already carry
# the new palette -- verified by reading FPC/05_COMBINED/
# profile_u_rms_by_station.png.
#
# F8: --apriori-bundle runs the WHOLE suite unless --only is given, and the
# merge copies every file it finds, so an unrestricted a-priori render
# silently overwrites the rollout B2/B6/B7/B9/C1/D2 with two-arm versions.
# --only A1..A6 is load-bearing.
#
# This script writes ONLY into abcd_stage/.  Delivery into Sanaa's folder is
# deliver_set06.py, run separately and only after the sets 01-05 loop is
# done (E0: never two build loops against one delivery folder).
set -u
cd "$(dirname "$0")"

AP_DIR="C:/Users/mouza/Downloads/training_new_results/apriori_bundles"
declare -A BUNDLE=(
  [FPC-const]="$AP_DIR/apriori_FPC-const.npz"
  [FPCape-const]="$AP_DIR/apriori_FPCape-const.npz"
  [FPSub-sail_3900]="abcd_stage/pull/apriori_FPSub-sail_3900.npz"
)

for M in FPC-const FPCape-const FPSub-sail_3900; do
  echo "########## $M"
  echo "--- B/C/D battery"
  python make_paper_plots.py --abcd "$M" --out "abcd_stage/render/$M"
  echo "rc_abcd=$?"

  echo "--- A1-A6 (a-priori bundle, --only is the F8 guard)"
  python make_paper_plots.py --apriori-bundle "${BUNDLE[$M]}" \
      --member "$M" --only A1,A2,A3,A4,A5,A6 \
      --out "abcd_stage/render_ap/$M"
  echo "rc_ap=$?"

  echo "--- merge A into the set"
  python merge_apriori_into_set.py --staged "abcd_stage/render_ap/$M" \
      --target "abcd_stage/render/$M"
  echo "rc_merge=$?"
done
echo "SET06_STAGE_DONE"
