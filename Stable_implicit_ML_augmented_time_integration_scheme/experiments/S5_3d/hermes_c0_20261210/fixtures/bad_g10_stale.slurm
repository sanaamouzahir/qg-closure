# DELIBERATELY BAD slurm fragment for test_kh2d_g10_fresh.py's negative test: reruns G10 in the old working dir.
if ! g10ok; then
  step gate10 $PY -B $J gate10 --out $RUN --net $NET
  g10ok || { echo "== STOP"; exit 3; }
fi
