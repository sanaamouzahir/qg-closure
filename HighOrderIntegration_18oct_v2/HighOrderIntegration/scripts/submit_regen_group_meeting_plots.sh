#!/bin/bash
#$ -S /bin/bash
#$ -N gm_plots_regen
#$ -q ib.q
#$ -pe smp 4
#$ -cwd
#$ -j y
#$ -o gm_plots_regen.log
# scripts/submit_regen_group_meeting_plots.sh -- ONE mseas SGE CPU job (spec experiments/spec/GROUP_MEETING_PLOTS_FIX_spec.md v1,
# 5 Nov 2026): redraw EVERY plot of group_meeting_plots/ with the fixed plotting codes (shared style benchmark/gm_style.py).
# PLOTS ONLY: nothing is simulated or re-priced; every input table / replay / measurement is read only.
#   1 high_q_curves             (bundle HOI_nn2_high_q_curves_20261026)          main campaign + unseen equations (filtered view)
#   2 high_q_throughout_curves  (bundle HOI_nn2_high_q_throughout_curves_20261026) the 7 high-q-throughout cases (all-tested view)
#   3 itconv_job.py replot      (HighOrderIntegration/ml/nn2_1d_iteration_convergence_plots, pinned tree) from job 1904119's work/
#   4 breakeven_job.py --report-only (HighOrderIntegration/ml/nn2_1d_cost_breakeven) from job 1904679's work/
#   5 collect: a NEW folder group_meeting_plots_fixed_<UTC date>_job<id>/ with the same layout and file names as group_meeting_plots/
#     (its manifest csv maps each old source to the new run folder); group_meeting_plots/ itself is never touched.
# Each producer writes ONLY new run folders (date + time + job in the name); old run folders are never overwritten.
# Submit from the main bundle root:
#   cd /gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator && qsub scripts/submit_regen_group_meeting_plots.sh
# Queue ib.q, -pe smp 4, qg-env python; never ibamd.q, never h_vmem. Log: gm_plots_regen.log in the submit folder.
# Exit: 0 all four producers OK; 1 a producer failed (the others still ran; see the log); 2 a guard refused (nothing ran).
set -u
D=/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator
PY=/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env/bin/python3
T="$D/data/comparators/testing"; MODEL=Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only
JID="${JOB_ID:?this is a job script: qsub scripts/submit_regen_group_meeting_plots.sh}"
RD="$(date -u +%Y-%m-%d)"; RT="$(date -u +%H%M)"
B1="$D/HOI_nn2_high_q_curves_20261026"; B2="$D/HOI_nn2_high_q_throughout_curves_20261026"
ITC="$D/HighOrderIntegration/ml/nn2_1d_iteration_convergence_plots"; BEF="$D/HighOrderIntegration/ml/nn2_1d_cost_breakeven"
PIN="$ITC/pinned/721cff9d_g7rec"
GM_OLD="$D/group_meeting_plots"; GM_NEW="$D/group_meeting_plots_fixed_${RD}_job${JID}"
BE_OUT="$T/report_only/cost_breakeven_job1904679_rerender_${RD}_${RT}_job${JID}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HOI_BACKEND=banded HOI_EXPECT_BACKEND=banded HOI_DATA_BACKEND=banded HOI_MODELS="$D/models"
unset HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA HOI_NET_MAP HOI_REF_DIR
[ -z "${TMPDIR:-}" ] || export MPLCONFIGDIR="$TMPDIR/mpl"
die() { echo "REFUSED: $*"; exit 2; }
echo "gm_plots_regen job $JID on $(hostname) start $(date -u +%FT%TZ); new folder $GM_NEW"
# ------------------------------------------------------------------ guards (nothing runs if one fails)
[ -x "$PY" ] || die "no python $PY"
for b in "$B1:scripts/nn2_high_q_curves_manifest.sha256" "$B2:scripts/nn2_high_q_throughout_curves_manifest.sha256" \
         "$ITC:nn2_1d_iteration_convergence_plots_manifest.sha256" "$BEF:nn2_1d_cost_breakeven_manifest.sha256" "$ITC:$BEF/REUSED_ITCONV_FILES.sha256"; do
  dir="${b%%:*}"; man="${b#*:}"
  bad="$(cd "$dir" && LC_ALL=C sha256sum -c "$man" 2>&1 | grep -v ': OK$' | head -5)"
  [ -z "$bad" ] || die "files in $dir do not match $man (stale or partial upload): $bad"
done
for f in "$B1/HighOrderIntegration/benchmark/gm_style.py" "$B2/HighOrderIntegration/benchmark/gm_style.py" "$D/HighOrderIntegration/benchmark/gm_style.py"; do
  [ -f "$f" ] || die "missing $f (the shared style module)"
done
cmp -s "$B1/HighOrderIntegration/benchmark/gm_style.py" "$D/HighOrderIntegration/benchmark/gm_style.py" && \
cmp -s "$B2/HighOrderIntegration/benchmark/gm_style.py" "$D/HighOrderIntegration/benchmark/gm_style.py" || die "the three gm_style.py copies differ"
TAB_M="$T/csv/$MODEL/full_T_test_groups_1_and_5/all_arms_stop_trace_and_raw_runs/run_2026-10-24_rules_g6_20261023/full_T_runs_raw/csv"
W_G="$T/NN2_generalisation_high_q_test_cases_raw_work/run_2026-10-23_rules_g6_20261023"
RAW_Q="$T/csv/$MODEL/high_q_throughout_test_cases/all_cases_stop_trace_and_raw_runs/run_2026-10-26_2001_rules_g6_20261023"
JOB_IT="$T/log/$MODEL/iteration_convergence_q_above_one_and_base_fallback/job_1904119"
JOB_BE="$T/log/$MODEL/cost_breakeven_picard_vs_picard_nn2_vs_newton/job_1904679"
for d in "$TAB_M" "$W_G" "$RAW_Q" "$JOB_IT/work/replay" "$JOB_IT/work/records" "$JOB_BE/work/measure"; do [ -d "$d" ] || die "input $d missing"; done
[ -e "$GM_NEW" ] && die "$GM_NEW exists"
[ -e "$BE_OUT" ] && die "$BE_OUT exists"
RC=0
# ------------------------------------------------------------------ 1 high-q curves (filtered view; per-case kinds of the main campaign)
echo "== 1 high_q_curves $(date -u +%T)"
( cd "$B1" && PYTHONPATH="$B1" HOI_BUNDLE="$B1" HOI_ROOT="$B1" "$PY" -s -m HighOrderIntegration.benchmark.high_q_curves \
    --main-tables "$TAB_M" --gen-work "$W_G" --root "$T" --job-id "$JID" --run-date "$RD" --run-time "$RT" ) || { echo "== 1 FAILED"; RC=1; }
# ------------------------------------------------------------------ 2 high-q-throughout curves (all tested time steps: the main comparison)
echo "== 2 high_q_throughout_curves $(date -u +%T)"
( cd "$B2" && PYTHONPATH="$B2" HOI_BUNDLE="$B2" HOI_ROOT="$B2" "$PY" -s -m HighOrderIntegration.benchmark.high_q_throughout_curves \
    --raw "$RAW_Q" --root "$T" --job-id "$JID" --run-date "$RD" --run-time "$RT" ) || { echo "== 2 FAILED"; RC=1; }
# ------------------------------------------------------------------ 3 iteration convergence (replot from job 1904119)
echo "== 3 itconv replot $(date -u +%T)"
IT_PNG="$T/png/$MODEL/iteration_convergence_q_above_one_and_base_fallback/inloop_net_Dk_stop_gate_q0p2"
IT_BEFORE="$(ls -d "$IT_PNG"/run_* 2>/dev/null | sort)"
( cd "$ITC" && PYTHONPATH="$PIN:$ITC" HOI_RESULTS="$T/log/itconv_results_unused" "$PY" -s itconv_job.py replot --root "$D" --from-job 1904119 --job-id "$JID" ) \
  || { echo "== 3 FAILED (or a figure check failed: see above)"; RC=1; }
IT_NEW="$(comm -13 <(printf '%s\n' "$IT_BEFORE") <(ls -d "$IT_PNG"/run_* 2>/dev/null | sort) | tail -1)"
# ------------------------------------------------------------------ 4 break-even (report-only render of job 1904679)
echo "== 4 breakeven report-only $(date -u +%T)"
( cd "$BEF" && PYTHONPATH="$PIN:$ITC:$BEF" HOI_RESULTS="$T/log/breakeven_results_unused" "$PY" -s breakeven_job.py --report-only "$JOB_BE" --out "$BE_OUT" ) \
  || { echo "== 4 FAILED"; RC=1; }
# ------------------------------------------------------------------ 5 collect into the NEW group-meeting folder (same layout, same names)
echo "== 5 collect into $GM_NEW $(date -u +%T)"
mkdir -p "$GM_NEW"; MAN_NEW="$GM_NEW/manifest_group_meeting_plots_fixed_job${JID}.csv"; echo "source,destination,status" > "$MAN_NEW"
OLD_MAN="$(ls "$GM_OLD"/manifest_group_meeting_plots_*.csv | head -1)"
tail -n +2 "$OLD_MAN" | while IFS=, read -r src dst st; do
  [ -n "$src" ] || continue
  nsrc="$(printf '%s' "$src" | sed -e "s#/run_2026-10-26_2004_rules_g6_20261023_high_q_cases_all_rungs_curves/#/run_${RD}_${RT}_rules_g6_20261023_high_q_cases_all_rungs_curves/#" \
                                     -e "s#/run_2026-10-26_2105_rules_g6_20261023_all_rungs_curves/#/run_${RD}_${RT}_rules_g6_20261023_all_rungs_curves/#")"
  ndst="$(printf '%s' "$dst" | sed -e "s#^$GM_OLD/#$GM_NEW/#")"
  if [ -f "$nsrc" ]; then
    mkdir -p "$(dirname "$ndst")" && cp -p "$nsrc" "$ndst" && echo "$nsrc,$ndst,copied" >> "$MAN_NEW"
    [ -f "$(dirname "$nsrc")/captions.txt" ] && grep -A1 -F "$(basename "$nsrc")" "$(dirname "$nsrc")/captions.txt" | sed "s#^$(basename "$nsrc")\$#$(basename "$ndst")#" >> "$(dirname "$ndst")/captions.txt"
  else echo "$nsrc,$ndst,MISSING" >> "$MAN_NEW"; fi
done
if [ -n "$IT_NEW" ] && [ -d "$IT_NEW" ]; then
  d="$GM_NEW/iteration_convergence_q_above_one_and_base_fallback/inloop_net_Dk_stop_gate_q0p2"; mkdir -p "$d" && cp -rp "$IT_NEW" "$d/"
  echo "$IT_NEW,$d/$(basename "$IT_NEW"),copied (folder)" >> "$MAN_NEW"
else echo "itconv replot,(none),MISSING" >> "$MAN_NEW"; fi
if [ -d "$BE_OUT/png" ]; then
  d="$GM_NEW/Newton_vs_Piccard_plus_NN2/run_${RD}_${RT}_rules_g7_20261024"; mkdir -p "$d" && cp -rp "$BE_OUT/png/." "$d/"
  echo "$BE_OUT/png,$d,copied (folder)" >> "$MAN_NEW"
else echo "breakeven report-only,(none),MISSING" >> "$MAN_NEW"; fi
NC="$(grep -c ',copied' "$MAN_NEW")"; NM="$(grep -c ',MISSING' "$MAN_NEW")"
echo "collected: $NC copied, $NM missing (listed in $MAN_NEW); PNG in $GM_NEW: $(find "$GM_NEW" -name '*.png' | wc -l)"
[ "$NM" = 0 ] || RC=1
echo "gm_plots_regen job $JID end $(date -u +%FT%TZ) exit $RC"
exit $RC
