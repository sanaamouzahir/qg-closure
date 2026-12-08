# 1-D g10-port rerun: ONE mseas job (spec HERM_1D_G10PORT_RERUN_spec.md v1)

What it runs, and which g10 changes apply in 1-D (with file:line evidence): LOG.md.

## Upload
The ZIP C:\Users\mouza\Downloads\HERM_1d_g10port_job.zip holds ONE folder, hermes_1d_g10port/. The folder C:\Users\mouza\Downloads\HERM_1d_g10port_job\hermes_1d_g10port\ holds the same files.

1. Upload the zip to

       /gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/HighOrderIntegration/ml/

2. Unzip it there:

       cd /gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/HighOrderIntegration/ml && unzip -n HERM_1d_g10port_job.zip && rm HERM_1d_g10port_job.zip

This gives ml/hermes_1d_g10port/. To REPLACE an older copy (redeploy), use `unzip -o` instead of `unzip -n` (otherwise the old files stay and the manifest check refuses). Without the zip, copy the folder's files to that same path.

That is a NEW folder beside the existing `ml/hermes_1d_rerun/`. Nothing in `ml/hermes_1d_rerun/` changes. The job imports from it read only: hermes_core.py, hermes_cases.py, hermes_scheme.py, pinned/721cff9d_wt20261103/ and plots/hermes_plots.py. The job checks their sha256 before it starts.

Files: g10_scheme.py, g10_cases.py, g10_core.py, g10_job.py, g10_refshim.py, g10_report.py, submit_hermes_1d_g10port.sh, hermes_1d_g10port_manifest.sha256, test_g10_port.py (a laptop test, not run by the job), LOG.md and README.md. Every file has LF line endings, and the job refuses CRLF.

## Submit (from D/HighOrderIntegration/ml/)
Optional dry run first (login node; it only imports and checks, and runs nothing):

    bash hermes_1d_g10port/submit_hermes_1d_g10port.sh --dry-run

The ONE qsub command:

    qsub -q ib.q@ibfdr-compute-0-0.local,ib.q@ibfdr-compute-0-1.local,ib.q@ibfdr-compute-0-2.local,ib.q@ibfdr-compute-0-4.local -pe smp 16 -cwd -j y -o 'hermes_1d_g10port_$JOB_ID.log' hermes_1d_g10port/submit_hermes_1d_g10port.sh

- The same flags are also in the script's `#$` lines, so `qsub hermes_1d_g10port/submit_hermes_1d_g10port.sh` is equivalent.
- Queue: ib.q on the ibfdr-compute hosts, the node type job 1904765 measured its prices on.
- Python: /gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env/bin/python3.
- Parallelism: 16 single-threaded workers, a multiprocessing pool matching `-pe smp 16`.
- Never ibamd.q, never h_vmem.
- To resume (exit 3 = deadline, a kill, or a lost node), resubmit the same line. Finished runs and stage markers are kept.

## Inputs read on mseas (read only)
- The rerun's work folder: D/data/comparators/testing/csv/HERMES_1d_rerun/plain_picard_halves_g7_vs_comparators/raw_runs_and_work/run_2026-11-03_2217_rules_g7_20261024_halves/. From it the job reads runs/, references/ and prices/.
- The full-T comparator campaign rows, for the 8 cells job 1904765 did not run: D/data/comparators/testing/csv/rows/T1/ and T1hiM/. These are L2 search probes only; see LOG.md.
- The NN2 weights: D/models/n2_v3_loop1/weights.pt. Their sha256 must be 4d4b8858b6900bb1a4ec62b1ba86a9c22c1b7faeffce93aadd30c04c589ecff2.

## Outputs
R = D/data/comparators/testing, C = HERMES_1d_g10port_rerun. The folders are listed in the header of submit_hermes_1d_g10port.sh:
- the JSON per (arm, cell): R/json/C/RUN/<arm>/;
- the report: R/csv/C/report/RUN/REPORT.md and report_rows.csv;
- the plots: R/png/C/RUN/<arm>/;
- the raw work: R/csv/C/raw_runs_and_work/RUN/;
- the log: R/log/C/job_<id>/g10_job.log, plus ml/hermes_1d_g10port_<id>.log.

## Estimated run time
- About 1 day of wall time (20 to 30 h) on one 16-slot ibfdr node.
- Two arms run: plain Picard on all 32 cells, Picard + NN2 on the 31 high-q cells. The arm runs take about 1 to 2 h.
- The comparator equal-error searches take most of the time. Every cell now reuses stored competitor runs: the 24 rerun cells reuse job 1904765's full records, and the 8 new full-T cells use the campaign rows as L2 probes. Only the max-norm probes and the timed N*, N* - 1 runs are new.
- The longest units are the M = 2048 explicit RK3 searches, which can take up to about 12 h each.
- The new price tables (F4 at M 512 and 2048) take about 15 min.
- No unit runs longer than 24 h (the per-unit budget). The deadline is 150 h.
