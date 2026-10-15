
## [X3/X4 SUBMIT 2026-10-15 ~18:23] (coordinator, Sanaa-approved one-off run from the main session, lane R)
- Runner check on ORCD: live e31_run.py dfcedb81 untouched; versioned e31_run_x3.py 151f52a4.
- The Chebyshev-free R queue was built on ORCD as code/queue_R_x3_heatpc_nocheb.txt (only non-comment +chebpc lines dropped), and its sha matched local 68b569fd31454dc2... A first attempt at 17:52 STOPPED before any sbatch, because the filter also dropped a header comment (sha mismatch); fixed, nothing was submitted by it.
- DH extra_queue_x3.txt: before f927e29d, after 6c552a02; id set verified as exactly the 6 ids SPL|H1_128|{x50,x1000,x1500}|{mgpc,pslog}, with SPL|H1_128|x1000|chebpc removed.
- Jobs, in submission order: 26002022 e31_X3pc (multigrid without Chebyshev, 12 ids, identity n31); 26002023 e31_X4hot (hot bump, 44 ids, identity n36, E_deg3 v2 exact numerators and pe_run HEM-S one_step(E_full)); 26002024 e31_X3e1 (tolerance ladder, 33 ids, Sanaa-approved stand-alone); 26002025 e31dhx3 (split comparator, 6 ids).
- First checks on landing: the identity cells must read 5.218646823913908e-09 / 5.344722958653048e-09 / 5.484508254404822e-09, else STOP that chain; +pslog cells must equal their base cells to all digits; the x3_perstep consistency flags must be true.

- 2026-10-15 ~19:00: Sanaa ruling (denominator direction): degree-5 Remez refit (pe_x3r, 2.48e-4) SHELVED, not locked, no insurance arm; target = E_deg3 (e = -1/32, E = [1, -11/16, 5/24, -1/32], 3 solves, A-stable, sum-stable on closed LHP by Thm D-triple-prime), decided by hot-bump queue (job 26002023); fallbacks if it fails on transients: degree-4 two-real-pole (8.2e-3) or locked E, not the refit. "yes i agree with your recomendation".
