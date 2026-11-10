HERM 1-D: HERMES AND the 8 comparators on the four missing high-q cells (10 Nov 2026). PREPARED ONLY; nothing has been submitted.
Supersedes the HERMES-only package herm_1d_missing_M_highq_submit.zip (commit 39986302). Do not run both: see "Mode" below.

What it runs
- Two-front bistable Burgers (r = 8, a = 1.5, eps = 0.05, kappa0 = 0.05, n = 1, T = 2, fronts start, fw = 0.25) at M = 512 and 2048,
  HERMES dt ladder Nt = 48, 64, 80, 96, 128, 160, 192.
- Buckley-Leverett (default setting, T = 0.25) at M = 512 and 2048, HERMES dt ladder Nt = 4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 40, 128.
- HERMES = plain Picard, rules g7_20261024, fallback = halves (dt/2 + dt/2, a failed piece halved again, depth <= 4).
- The 8 comparators of job 1904765: ARK3, ARK3-NI, SDIRK3, SSPRK3, ETDRK4, EXPRB43, ROS3P, BDF4. For each (cell, comparator): the
  doubling ladder N = 4, 8, ... until it meets the smallest HERMES error in both norms (or stagnates / cap), then for EVERY HERMES rung and
  both norms (relative l2 and max norm at T) the exact integer search: N* = the smallest whole N whose stable comparator error is <= the
  HERMES error, N* and N* - 1 both measured and timed (1 warm-up + median of 3), N* - 2 probed as a monotonicity flag. Never interpolated.
  SSPRK3 also gets its integer stability limit (h_RK3).
- The SAME code as jobs 1904765 / 1906611: ../hermes_1d_rerun/hermes_job.py, hermes_core.py, hermes_scheme.py and the pinned package,
  checked against job 1904765's manifest (sha256 b2dea10c...). Same Radau reference (rtol 1e-12), norms, ladders, unit budget (24 h per
  (cell, comparator)), price tables (copied when 1904765 / 1906611 measured them, else measured on the job's node, alone, after the runs),
  costing and JSON schema. Only the case list is new (the rerun's own settings and ladders on these grids).
- Kept: the per-pass HERMES trace of the HERMES-only package (hermes_trace.py, unchanged): after each HERMES rung, one more traced run
  writes traces/<case>/HERMES/Nt*.trace.json.gz (steps, attempts, passes, rate tests, pieces) and checks it is identical to the stored
  record (trace_check.json). Comparator runs are not traced (the wrapper passes them through untouched).

Mode (automatic, decided by the submit script)
- fresh: no HERMES-only run of these cells exists. New run folder run_<date>_<HHMM>_rules_g7_20261024_halves_missingM_highq_withcmp.
  Stages: refs, hermes, trace_check, comparators, prices, assemble.
- reuse: the HERMES-only package already ran (run folder *_missingM_highq). That folder is CONTINUED: its references and HERMES runs are
  kept (not rerun); only comparators, prices (keys the comparators charge are appended to the same tables) and assemble run. The
  HERMES-only per-case JSONs are copied first to <work>/json_hermes_only_before_comparators/, and every HERMES row of the new JSON is
  checked equal to the old one (withcmp_check.json).
- Refused: two HERMES-only run folders; a HERMES-only run that has not finished its HERMES stage (let it finish first); a HERMES-only
  identity file without a run folder (it may be starting: check qstat); any other run folder that already holds one of the four cells.
- The new folder name (..._withcmp) cannot collide with an earlier run folder; the HERMES-only package's own guard refuses to start
  once this job's per-case JSONs exist.

Laptop proof (test_hermes_1d_missing_M_highq_withcmp.py, 9 tests, pinned package):
- the four cells, the 8 comparators per cell (= the rerun's comparators_for), the launcher binds the rerun's driver;
- HERMES numerics unchanged by the trace wrapper (bit-identical states, counters, ledgers, pass sequence);
- the comparator path is job 1904765's: two tiny cells (two-front M = 32, T = 0.5, HERMES Nt 8, 12; Buckley-Leverett M = 32, T = 0.1,
  HERMES Nt 4, 8) run in fresh processes (A) by the plain rerun modules exactly as job 1904765 imports them and (B) by this launcher,
  on the same Radau reference: all 186 run files (8 comparators + HERMES) and all 16 search files identical (counters, ledgers,
  bookkeeping counts, both errors, status, every N*, N* - 1 and flag, h_RK3); only walls and host differ, and the trace keys the
  wrapper adds to HERMES records. 64 exact pairs compared.
- the reuse helpers on synthetic files.

Upload: put herm_1d_missing_M_highq_withcmp_submit.zip into
/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/HighOrderIntegration/ml/
It unpacks ONE new folder, hermes_1d_missing_M_highq_withcmp/, beside hermes_1d_rerun/ (nothing is overwritten: unzip -n).

Commands (paste one line at a time):

G=/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/HighOrderIntegration/ml
S=hermes_1d_missing_M_highq_withcmp/submit_hermes_1d_missing_M_highq_withcmp.sh
cd $G
sha256sum herm_1d_missing_M_highq_withcmp_submit.zip
unzip -n herm_1d_missing_M_highq_withcmp_submit.zip
rm herm_1d_missing_M_highq_withcmp_submit.zip
bash $S --dry-run
qsub -N hm_hqc $S

- The sha256 must equal the one in herm_1d_missing_M_highq_withcmp_submit.zip.sha256.
- The dry run only checks (code, mode, cells, references, folders, trace anchors); it ends with "DRY RUN: READY (mode fresh)" or
  "(mode reuse)". It writes nothing.
- The queue is inside the script, as for jobs 1904765 / 1906611: ib.q on the four ibfdr-compute hosts, -pe smp 16 (never ibamd, never
  h_vmem, no time limit).
- Log: $G/hm_hqc.o<job id>, and R/log/C/job_<job id>/hermes_job.log. Resume after a kill: the same qsub line.

Output (R = /gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/data/comparators/testing,
C = HERMES_1d_rerun/plain_picard_halves_g7_vs_comparators; RUN = the fresh or the reused run folder):
- R/json/C/RUN/<case_stem>__M<M>.json: one per cell, schema hermes_1d_rerun_v1, HERMES and comparator rows, equal_error_exact filled.
- R/csv/C/raw_runs_and_work/RUN/: runs/, search/, traces/, trace_check.json, references/, prices/, stage_markers/ (+ withcmp_check.json
  and json_hermes_only_before_comparators/ in reuse mode).

Wall estimate (from job 1904765's unit times at M = 256 / 1024 for the same two settings, on the same hosts, 16 workers):
- comparators: 32 (cell, comparator) units. Longest unit = two-front M = 2048 SDIRK3, about 2.5 to 4 h (3865 s at M = 1024).
  Total about 18 to 25 core-hours, so the stage wall is set by the longest unit: about 3 to 4.5 h.
- HERMES + trace (fresh mode only): about 15 to 25 min. Price tables (fresh mode, 4 measured): about 25 to 40 min. Assemble: minutes.
- Total: about 3.5 to 5.5 h (fresh); about 3 to 5 h (reuse).

Replot after the job (all run folders merged), one line at a time:

P=$G/hermes_1d_rerun
J=/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/data/comparators/testing/json/HERMES_1d_rerun/plain_picard_halves_g7_vs_comparators
Y=/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env/bin/python3
cd $P/plots
qsub -q ib.q -cwd -j y -b y -N herm_all4 $Y herm_plots_v2.py --exact --flat --json $J --out <a new folder>
