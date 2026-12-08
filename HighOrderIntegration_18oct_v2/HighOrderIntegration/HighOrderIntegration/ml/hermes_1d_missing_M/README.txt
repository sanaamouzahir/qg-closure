HERM 1-D: the missing resolutions (9 Nov 2026). PREPARED ONLY; nothing has been submitted.

What it runs
- Only the (case, M) cells job 1904765 did not run, so every case gets M = 256, 512, 1024 and 2048.
- The same code as job 1904765: it runs ../hermes_1d_rerun/hermes_job.py, hermes_core.py, hermes_scheme.py and the pinned package
  unchanged (the submit script checks them against job 1904765's manifest, sha256 b2dea10c...). Only the case list is new
  (hermes_cases.py here: the rerun's settings and dt ladders, only the missing grids).
- HERM = plain Picard, rules g7_20261024, fallback = halves. The same 8 comparators (ARK3, ARK3-NI, SDIRK3, SSPRK3, ETDRK4, EXPRB43,
  ROS3P, BDF4), ladders, exact equal-error search, Radau references, costing and JSON schema. No change to rules or physics.
- Price tables: a (family, M) table job 1904765 measured is copied from its prices folder; every other table is measured on the
  job's node, alone, after the runs (as job 1904765 did).

Two submits, low q first
- lowq (8 cells, about 8 core-hours, wall about 1.5 to 3 h): Fisher-KPP M 512, 2048; cubic flux M 512, 2048;
  Zeldovich r = 20 M 512, 2048; steep Burgers shock M 256, 2048.
- highq (16 cells, OPTIONAL, about 25 core-hours, wall about 2.5 to 5 h): Buckley-Leverett T = 0.25 M 512, 2048; T = 0.5 M 256, 512,
  2048; sharp fronts M 256, 512, 2048; two-front bistable Burgers M 512, 2048; more diffusive M 256, 512, 2048;
  Zeldovich r = 40 M 512, 1024, 2048.
- Tier rule: lowq = at least half of the setting's stored HERM runs with a recorded q have q < 0.4.

Upload: put herm_1d_missing_M_submit.zip into
/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/HighOrderIntegration/ml/

Commands (paste one line at a time):

G=/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/HighOrderIntegration/ml
S=hermes_1d_missing_M/submit_hermes_1d_missing_M.sh
cd $G
unzip -n herm_1d_missing_M_submit.zip
rm herm_1d_missing_M_submit.zip
bash $S --tier lowq --dry-run
qsub -N hm_lowq $S --tier lowq

Optional, after (or beside) it:

bash $S --tier highq --dry-run
qsub -N hm_highq $S --tier highq

- The dry run only checks (code, cells, references, folders); it ends with "DRY RUN: READY".
- The queue is inside the script, as for job 1904765: ib.q on the four ibfdr-compute hosts, -pe smp 16 (never ibamd, never h_vmem).
- Log: $G/hm_lowq.o<job id> (and hm_highq.o<job id>).
- Resume after a kill or the deadline: the same qsub line.

Output (beside job 1904765's run folder, in the same campaign folder)
D=/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/data/comparators/testing
J=$D/json/HERMES_1d_rerun/plain_picard_halves_g7_vs_comparators
- $J/run_<date>_<HHMM>_rules_g7_20261024_halves_missingM_lowq/   (and _missingM_highq): one JSON per (case, M), same schema.
- The plotting code (herm_1d_plots_allcases.zip) reads the whole campaign folder $J and merges these with job 1904765's files.
