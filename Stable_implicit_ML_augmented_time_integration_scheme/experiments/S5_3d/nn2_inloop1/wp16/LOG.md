# wp16 -- work-precision job (KH + TGV, high q), LOG

## 16 Nov -- build, dry run, submit
Spec: coord/wp_job_spec.md + RULING (3) (Sanaa, 16 Nov). HERMES = the round-5 champion, fixed (zm 6ae0b75c..., unmarked
01cd5f9e...; round 6 does not enter). Code additive only (this folder); branch wp-20261116 off a477caa0.

Arms (plan.json, frozen from the census CSV by wp_plan.py):
- HERM / HERMES: KH N 20 40 80 160 320 640 1280; TGV N 20 33 65 130 260 520 1040 (28 runs).
- ARK3 warm (KH 18 N, TGV 17 N), ARK4 warm (KH 16 N, TGV 15 N): the cold ladder thinned (standard rungs + N >= 1.15 x
  the last kept + the largest cold N).
- ARK4 cold extension: KH 400 460 529 609 701 750; TGV 366 421 485 558 600.
- RK4 (both flows), RK3 (TGV): foc's explicit stability record (hfa.search, rel l2 <= 0.1), then N_lim x 1.5^k until
  eps_scheme <= 4e-11 (KH) / 6.5e-11 (TGV) or N > 8000.
- Old cold ARK3 / ARK4 / RK3 rows of ltj2 reused, stored f-eq AS IS ("priced on the pre-recost straight-line table").
Choices 1-4 (thinning / ladder rules, base dt, 5 % fit agreement, tiled net input for the measured nn price) accepted
by the coordinator 16 Nov, to be flagged to Sanaa.

Coordinator change (16 Nov): the zero-mean projection of the net output is a real scheme operation -> charged with the
net forward under both pricings (wp_report2.py, new file; wp2.slurm = wp.slurm with that report entry).

Tree: s5_trees/37d13a7d (code), main job tree = the commit that adds wp_report2.py / wp2.slurm / this LOG (see TREE.txt
of the run folder).

Dry job 29359908 (mit_normal_gpu, node4206, 14:34-14:43, all rc 0; /orcd/scratch/orcd/010/sanaamz/inloop1/wp16/dry_1):
- GPU smoke: L40S, fft round trip 1.8e-15.
- 13 dry runs, 6 steps each, 10 at a time with the job caps (0.085): every one ok, solves_k checks ok (incl. the start
  split for HERM / HERMES), ledgers consistent.
- Allocator peak per process 1.50-1.51 GB (every arm type); nvidia-smi per process <= 3.4 GB, card total <= 33.9 GB
  with 10 processes. Cap 0.085 = 4.05 GB >= 1.8 x 1.51 GB = 2.72 GB -> WP_MF_SOLVER = WP_MF_CMP = 0.085 kept.
- Step time (shared GPU, 10 processes): ARK3 warm KH 0.64 s / TGV 0.53 s; ARK4 warm KH 0.37 / TGV 0.31; ARK4 cold KH
  0.55 / TGV 0.16 (less sharing); RK4 KH 0.034 / TGV 0.040; RK3 TGV 0.018. HERM / HERMES 6 steps incl. the start:
  61-83 s. Process start-up (imports, gates, wiring) about 5.5 min when 10 start together.
- Table step (dry: 1 state, 2 tolerances): KH 74 s, TGV 46 s, peak 1.79 GB; every family + nn priced.
  nn[b8x64_ep20] (MAC/pt 2808): measured 0.94 ms = 0.19 (KH) / 0.20 (TGV) f; arithmetic 72 / 61 ms = 14.7 / 13.2 f.
  Projection norm + axpy = 0.077 f per call (about 29 % of the measured net charge, 0.5 % of the arithmetic one).
  (Dry fits are None by design: 2 tolerances < the quadratic fit's minimum points; the main table uses rcs.FAM_TOLS.)
- Smooth flux of the comparator runs = the in-loop rows: KH d 0.13150288086955494, alpha0 2.0912293758796867, start
  37d72d66, record a7374bf5; TGV d 0.09821241365715326, alpha0 1.3514367492098178, start 96c662bc, record 249ee5ef
  (the old ltj2 rows carry record 3a216615 / 30eccd17: same d / alpha0 / start, an earlier copy of the record).

Submitted 16 Nov ~14:55 EST: job 29362856 (wp2.slurm, mit_normal_gpu, 1 x L40S, 6 h, requeue on USR1), tree
s5_trees/51efd6f6, RUN /orcd/scratch/orcd/010/sanaamz/inloop1/wp16/run_1 (TREE / INPUTS / CODE sha files, census copy
76853386...). WP_NPROC 10, WP_MF_SOLVER = WP_MF_CMP = 0.085 (4.05 GB), WP_MF_TABLE 0.95 (tables alone). squeue before
submit: only round 6 (29351947); no other work-precision job. Estimate: runs about 1-1.5 h (critical path ARK3 warm KH,
4611 steps x 0.64 s), tables about 0.5-1 h (+ per-rung if the 3-dt fits disagree), report minutes: 2-3.5 h, one
segment expected. No incident fixed in this build (nothing for INCIDENT_LOG).

Final stage (16 Nov, evening):
- Main job 29362856 COMPLETED (1:33, rc 0); resume job 29369395 COMPLETED (4:21, rc 0): ARK4 warm KH N 164, 190, 222, 275,
  340, 347 all completed, solves_k checks ok (alone on the GPU: walls 31-48 s, NOT comparable to the shared-GPU walls of
  the other rows).
- Arithmetic net price found to be noise: the locked tables' 4 axpy rows sit on the launch floor, slope -> 1.010 f/call
  (KH) vs 0.509 f/call (TGV), physically impossible bandwidth (INCIDENT_LOG 16 Nov). Sanaa ruled option (a): MEASURED
  net price is the headline; the arithmetic column stays beside it, labelled UNRELIABLE.
- wp_report5.py / .slurm (309f71cb): ruling (a) + hermes_pricing_effect table. First run 29379375 failed: wp_report4's
  read wrapper lost the name default (TypeError, INCIDENT_LOG). wp_report5b.py / .slurm (b734d6da): wrapper fixed; job
  29379800 rc 0: 1385 runs, 299 paired equal-error cells (114 with a measured ratio), 6 leftover-solve repairs.
  report_wp_report2/ keeps the superseded built-in report.
- wp_runtable.py / .slurm (324c6597): per-run table per flow (report/runs_table_<case>.csv/.md); job 29381134
  (mit_quicktest; 29380647 on mit_normal cancelled while pending) rc 0.
- Cross-check, independent re-pricing from the stored ledgers / solves_k / table JSONs: ARK4 warm KH N 80 and RK4 KH
  N 1000 exact; HERMES TGV N 20 and KH N 80 exact once f_fd is priced at its own table key (0.985 f) as the report does;
  eps in both norms identical to the summaries.
- CORRECTION (coordinator, 16 Nov): HERM / HERMES cost is not monotone in N, so the ladder interpolation of wp_report
  overstated HERM's cost at equal error (KH 1e-8: ~31,500 f interpolated vs 14,955 f for N 320 which meets it).
  wp_report6.py / .slurm (ec4908af): cost at eps = Pareto lower envelope per arm (cheapest run meeting eps, log-log
  interpolation only between consecutive front points), the setting run(s) listed per cell. Job 29385970
  (mit_quicktest) rc 0: report/equal_error_envelope.csv, pareto_fronts.csv, summary_envelope.md; the ladder tables kept
  as equal_error_interp*.csv/md and summary_interp.md (superseded). INCIDENT_LOG entry.
