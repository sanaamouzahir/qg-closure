
## [X3/X4 SUBMIT 2026-10-15 ~18:23] (coordinator, Sanaa-approved one-off run from the main session, lane R)
- Runner check on ORCD: live e31_run.py dfcedb81 untouched; versioned e31_run_x3.py 151f52a4.
- The Chebyshev-free R queue was built on ORCD as code/queue_R_x3_heatpc_nocheb.txt (only non-comment +chebpc lines dropped), and its sha matched local 68b569fd31454dc2... A first attempt at 17:52 STOPPED before any sbatch, because the filter also dropped a header comment (sha mismatch); fixed, nothing was submitted by it.
- DH extra_queue_x3.txt: before f927e29d, after 6c552a02; id set verified as exactly the 6 ids SPL|H1_128|{x50,x1000,x1500}|{mgpc,pslog}, with SPL|H1_128|x1000|chebpc removed.
- Jobs, in submission order: 26002022 e31_X3pc (multigrid without Chebyshev, 12 ids, identity n31); 26002023 e31_X4hot (hot bump, 44 ids, identity n36, E_deg3 v2 exact numerators and pe_run HEM-S one_step(E_full)); 26002024 e31_X3e1 (tolerance ladder, 33 ids, Sanaa-approved stand-alone); 26002025 e31dhx3 (split comparator, 6 ids).
- First checks on landing: the identity cells must read 5.218646823913908e-09 / 5.344722958653048e-09 / 5.484508254404822e-09, else STOP that chain; +pslog cells must equal their base cells to all digits; the x3_perstep consistency flags must be true.

- 2026-10-15 ~19:00: Sanaa ruling (denominator direction): degree-5 Remez refit (pe_x3r, 2.48e-4) SHELVED, not locked, no insurance arm; target = E_deg3 (e = -1/32, E = [1, -11/16, 5/24, -1/32], 3 solves, A-stable, sum-stable on closed LHP by Thm D-triple-prime), decided by hot-bump queue (job 26002023); fallbacks if it fails on transients: degree-4 two-real-pole (8.2e-3) or locked E, not the refit. "yes i agree with your recomendation".

## [X4R READY 2026-10-15 ~21:45] rHEM2(E3) W-form (spec RHEM2_DEPLOY_SPEC.md, sha 38a7bc92) on the stability-constraining cases (Opus numerics agent)
- Report: X4_hem_novelty/scheme/RHEM2_E3_BUILD.md.
- Laptop checks, spec section 9: (a) PASS 1.1e-14; (c) PASS 2.471e-5 / 2.000e-6 / 1.409e-7 at 45 / 23 / 21 solves per step; (d) PASS 1.669e-4 / 3.762e-5 / 8.246e-6.
- Cell (b): the step code equals the companion polynomial, but the SPEC TABLE disagrees with the spec formula in 8 of 9 cells. Flagged to Sanaa; not a launch blocker.
- Other checks: order 4 (Prothero-Robinson); the E-form stagnates at |x| >= 435 while the W-form is exact to 4e-14.
- 3-D toy, full stack: T1-T3 PASS. Solve vs dense 6e-11; tangent vs finite difference O(eps^2).
- Multigrid twin: 7-8 V-cycles at |x| 10, 15-19 at 1e3-1e4; the +tcyc4 fallback arm is included.
- Files to deploy (none on ORCD yet):
  - code/e31_run_x4r.py 21f0cf68, code/e31_job_x4r.slurm 28b88fab, code/queue_R_x4r_rhem.txt 47ea84fd;
  - ../X4_hem_novelty/scheme/code/x4_re31.py 16eb352b, ../X4_hem_novelty/scheme/code/x4_rhem2.py d1ee3112;
  - x3_heatpc.py 3151edd6 (already deployed for X3; check the sha).
- Queue: 26 ids, ~85 min nominal, budget 3.0 GPU-h. Identity n47 first: it MUST read 5.218646823913908e-09 / 5.344722958653048e-09 / 5.484508254404822e-09, else STOP.
- Launch: sbatch -J e31_X4r -p mit_normal_gpu --nice=200 --export=ALL,E31_LANE=R,E31_QUEUE=queue_R_x4r_rhem.txt,E31_NICE=200 e31_job_x4r.slurm
- Supersedes the held X4N queue as the faithful spec implementation. The X4N ablations (nohess / nopred / embnd / gstop) are included at HOT_64 x1000 and H1_128 x1000 ext.
- Consistency check (L003): the 1-D errors match bench1d to 3 digits (independent code); the 3-D solve matches an independent dense solve.

[X4R LAUNCH 2026-10-15 ~21:1x EDT] rHEM2(E3) W-form round 1 submitted: job e31_X4r 26018473 (queue_R_x4r_rhem.txt 47ea84fd, 26 ids). Shas: e31_run_x4r.py 21f0cf68, e31_job_x4r.slurm 28b88fab, x4_re31.py 16eb352b, x4_rhem2.py d1ee3112. First check: identity n47 must read 5.218646823913908e-09 / 5.344722958653048e-09 / 5.484508254404822e-09, else STOP; each cell's hess_mode recorded.

[G3 AUDIT 2026-10-16 ~14:40 EDT] (Opus, read-only) N_{n-1}/Ndot_n history: RE-FORMED with the current L in every runner. StepR family: e10_reuse.py:376; rHEM2: x4_rhem2.py:413/431. Only u, f, Jf are stored, never N or Ndot. The section A-G spec was not found on the laptop. Round 1 (26018473) lacks functional corrections and the two-half-step start, so the recommendation is to stop it and its successor 26084743 as not-production-form. Report: report/G3_HISTORY_FORMATION_AUDIT_20261016.md

[X4R ROUND-1 REFERENCE 2026-10-16 ~17:30 EDT] (Opus judge) Cancelled 26018473 entries read as accuracy-only reference (full Newton, one-step start): heater W-form order 0.95-1.06 = E-form (W/E end 1.01-1.09, start excess) -> first order not the E-form solve error; hot bump one-step start 12-29x the E-form exact-history error (1-D mirror says 4-6x); HOT 2000x/3000x and H1 3000x halved = NOT complete (first two-step step fails); nohess -0.07% error, -31% regular-step wall; identity n47 exact; no STOP. Report: report/RHEM2_ROUND1_REFERENCE_20261016.md
