HERM 1-D plots, all cases (9 Nov 2026). herm_plots_v2.py (version 3 + all cases) and herm_exact_tables.py (unchanged).

What changed against the 9 Nov v3 samples
- --json can be the CAMPAIGN folder. The script then reads every run folder of the g7 halves rules inside it and merges them:
  job 1904765's run_2026-11-03_2217_rules_g7_20261024_halves and, once they exist, the missing-resolution runs
  run_<date>_<HHMM>_rules_g7_20261024_halves_missingM_lowq / _missingM_highq. Nothing to edit when the new runs land.
  A (case, M) found in two run folders stops the script with an error (never picked silently).
- Every render writes coverage_herm_plots_v2.csv in the output folder: one row per (case, M) with its q class
  (low q = every recorded q < 0.4, high q, mixed), the number of figures per kind, and the reason for every kind it is absent from
  (for example: one resolution only, so no curve against M). A case left out of a core figure with no reason stops the script (exit 3).
- No q filter anywhere: every case is plotted; you choose later which to show.
- Unchanged from v3: eps* titles by norm, no marker-style legend entries, linear ratio axes, ratio against M as curves with one
  PNG per error level, PNG only, captions in captions.txt, HERM in one colour everywhere.

Upload: put herm_1d_plots_allcases.zip into
/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/HighOrderIntegration/ml/hermes_1d_rerun/
(unzip -o replaces plots/herm_plots_v2.py and plots/herm_exact_tables.py there; nothing else is touched)

Commands (paste one line at a time):

P=/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/HighOrderIntegration/ml/hermes_1d_rerun
D=/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/data/comparators/testing
J=$D/json/HERMES_1d_rerun/plain_picard_halves_g7_vs_comparators
O=$D/png/HERMES_1d_rerun/plain_picard_halves_g7_vs_comparators/herm_1d_plots_allcases_20261109
Y=/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env/bin/python3
cd $P
unzip -o herm_1d_plots_allcases.zip
rm herm_1d_plots_allcases.zip
cd $P/plots
qsub -q ib.q -cwd -j y -b y -N herm_all $Y herm_plots_v2.py --exact --flat --json $J --out $O/plots_all

- Output: $O/plots_all (it must not exist yet): every PNG, captions.txt, manifest_herm_plots_v2.csv, coverage_herm_plots_v2.csv.
- Log: $P/plots/herm_all.o<job id>. It ends with "ALL HERM PLOTS OK" and a coverage line.
- Only the equal-error figures (faster): replace --exact by --exact-only.
- Only some error levels: add --eps 1e-5,1e-6,1e-8 (default: every decade level that has a curve).

After the missing-resolution jobs finish: the SAME qsub line with a new --out, for example

qsub -q ib.q -cwd -j y -b y -N herm_all2 $Y herm_plots_v2.py --exact --flat --json $J --out $O/plots_all_with_missingM

Tables of every HERM run against every comparator (all run folders merged):

qsub -q ib.q -cwd -j y -b y -N herm_tab $Y herm_exact_tables.py --json $J --out $O/tables_all
