HERM 1-D: plain Picard (HERMES) ONLY on four missing cells (10 Nov 2026). PREPARED ONLY; nothing has been submitted.

What it runs
- Two-front bistable Burgers (r = 8, a = 1.5, eps = 0.05, kappa0 = 0.05, n = 1, T = 2, fronts start, fw = 0.25) at M = 512 and 2048,
  dt ladder Nt = 48, 64, 80, 96, 128, 160, 192.
- Buckley-Leverett (default setting, T = 0.25) at M = 512 and 2048, dt ladder Nt = 4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 40, 128.
- The same ladders and settings as job 1904765 ran at M = 256 and 1024.
- HERMES = plain Picard, rules g7_20261024, fallback = halves (dt/2 + dt/2, a failed piece halved again, depth <= 4). The same code
  as jobs 1904765 and 1906611: ../hermes_1d_rerun/hermes_job.py, hermes_core.py, hermes_scheme.py and the pinned package, checked
  against job 1904765's manifest (sha256 b2dea10c...). Same references (Radau rtol 1e-12), timed runs (1 warm-up + median of 3),
  costing and JSON schema.
- NO comparator is run. In the merged plots these four cells have HERMES curves only; the equal-error figures against dt have no
  comparator there (the coverage file says why). The curves against M still use the comparators of M = 256 and 1024.

Comparators already on mseas for these cells (checked 10 Nov, read only): NONE. No run file, no search file and no per-case JSON for
two-front bistable Burgers or Buckley-Leverett at M = 512 or 2048 in the campaign folder (jobs 1904765 and 1906611), nor in the
g10-port campaign.

What is recorded (per run, per step, per attempt, per pass, per piece)
- Already in every g7 run file (unchanged): errors at T in the relative l2 and max norms, counters (steps, passes, fallbacks,
  halvings, refreshes, f, Jv), ledger counts of the whole run and at the end of the start, q_map / q_iter, run metrics (passes per
  step histogram, stop counts by test, rejects by reason, slow passes), max halving depth, wall (median of 3, all raw walls), cost.
- NEW (hermes_trace.py, record only): after each HERMES rung is run exactly as before, one more fresh run of the same rung is made
  with the existing record hooks on (fullT.attach_v3_trace, rhem3's pass_trace, rhem2's ramp_recorder, wrappers that only look).
  It writes <work>/traces/<case>/HERMES/Nt<8 digits>.trace.json.gz with five tables:
    steps     per main step: t, h, attempts, passes, fallback (rejected macro step) yes/no, stop pass and test, reject reasons,
              f count, pieces of its fallback, max halving depth, leaf sizes
    attempts  per correction attempt: passes, accepted or rejected, stop test or reject reason
    passes    per correction pass: |d_k|, |D_k|, nu = 1 + |u_P|, |D_k| / nu, the scheme's rate q, the raw ratio |D_k| / |D_{k-1}|,
              the clean ratio (k >= 2, no in-pass L refresh on passes k-1 and k), theta e_prev, the bound, floor, which test
              stopped it, the exception that rejected the attempt (a pass that raised before its update is kept, flagged aborted)
    rate_tests every rate test: rho, outcome (ok, over, refresh, slow pass, raise)
    pieces    per one-step piece (start ramp and halves fallback): parent step, h / dt, depth, passes, |du| per pass, raw ratios,
              outcome and stop reason, leaf or halved, f count
  The traced run is compared with the stored record: counters, ledgers, both errors, q_map, halving depths. trace_identical = true
  means the recorders changed nothing. The run file gets only small trace_* keys. The traced run's wall is never a wall of the row.
- Laptop proof that the numerics are unchanged (test_hermes_1d_missing_M_highq.py, 8 tests): three tiny two-front runs (M = 32, one
  with a rejected macro step and a halved piece) through the old path and the traced path: final states bit-identical, every counter
  and ledger count identical, the pass sequence identical.

Upload: put herm_1d_missing_M_highq_submit.zip into
/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/HighOrderIntegration/ml/
It unpacks ONE new folder, hermes_1d_missing_M_highq/, beside hermes_1d_rerun/ and hermes_1d_missing_M/ (nothing is overwritten).

Commands (paste one line at a time):

G=/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/HighOrderIntegration/ml
S=hermes_1d_missing_M_highq/submit_hermes_1d_missing_M_highq.sh
cd $G
sha256sum herm_1d_missing_M_highq_submit.zip
unzip -n herm_1d_missing_M_highq_submit.zip
rm herm_1d_missing_M_highq_submit.zip
bash $S --dry-run
qsub -N hm_highq $S

- The sha256 must equal the one in herm_1d_missing_M_highq_submit.zip.sha256 (also given with the zip).
- The dry run only checks (code, cells, references, folders, trace anchors); it ends with "DRY RUN: READY".
- The queue is inside the script, as for jobs 1904765 / 1906611: ib.q on the four ibfdr-compute hosts, -pe smp 16 (never ibamd,
  never h_vmem, no time limit, as before).
- Log: $G/hm_highq.o<job id>. Resume after a kill: the same qsub line.
- Do NOT run the old package's --tier highq as it is: it holds these four cells too, and the plot script refuses a (case, M) found
  in two run folders.

Output (beside the other run folders, in the same campaign folder)
D=/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/data/comparators/testing
J=$D/json/HERMES_1d_rerun/plain_picard_halves_g7_vs_comparators
- $J/run_<date>_<HHMM>_rules_g7_20261024_halves_missingM_highq/   one JSON per (case, M), same schema.
- $D/csv/HERMES_1d_rerun/plain_picard_halves_g7_vs_comparators/raw_runs_and_work/run_<same>/   runs/, traces/, trace_check.json,
  references/, prices/.

Replot after the job (all run folders merged), paste one line at a time:

P=$G/hermes_1d_rerun
O=$D/png/HERMES_1d_rerun/plain_picard_halves_g7_vs_comparators/herm_1d_plots_allcases_20261109
Y=/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env/bin/python3
cd $P/plots
qsub -q ib.q -cwd -j y -b y -N herm_all3 $Y herm_plots_v2.py --exact --flat --json $J --out $O/plots_all_with_missingM_highq

Time: about 1 hour (HERMES about 15-25 min, the four new price tables about 25-30 min, references and assembly a few minutes).
