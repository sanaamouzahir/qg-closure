cd "$(dirname "$0")"
for M in FPC-const FPCape-const FPSub-sail_3900; do
  echo "===== $M"
  python make_final_rollout.py --member $M --only 01_SMAG 02_LES 03_fDNS_vs_DNS 04_LES-CNN 05_COMBINED > "rec_$M.json" 2> "err_$M.txt"
  echo "rc=$?"; tail -4 "err_$M.txt"
done
echo ALLDONE
