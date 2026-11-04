# Results of ORCD job 27818706: halves fallback with finite-difference J·f, relative piece stop, quintic predictor, inexact solves (3 Nov 2026)

> **WARNING.** The error at T is flat against Δt in every arm: it stays between about 2e-8 and 8e-7 (relative l2) with no downward trend as Δt/h_RK3 goes from 100 to 20. It does NOT fall like Δt⁵. A parallel diagnosis is under way (DIAG_error_floor_20261103.md). Until it reports, every equal-error comparison below (the arm-to-arm error ratios and the match against ARK3) may be set by an error floor, not by the schemes. These tables are a record only; they are not interpreted here.

## Job and provenance

- ORCD job 27818706, node node3615, NVIDIA L40S. sacct: COMPLETED, exit code 0:0, elapsed 01:12:29 (finished 21:19:41).
- Log tail: "hfr stages rc=0". Both report stages print "0 check failure(s)". No traceback or error lines in the log.
- Code commit 3160b723. Grid 64³. Window T − t0 = 2000·h_RK3 for every Δt. Every run executed once.
- Arms 1 and 2 are byte-identical copies of the runs of job 27728303. The job re-ran one rung of each (KH N = 65, TGV N = 33) as an identity check. All 4 checks PASS: errors bit-equal, 0 differing fields.
- No ARK3 run was started. The ARK3 numbers are the stored runs of job 27728303 (66 KH runs, 50 TGV runs).
- Fetched into run_hfr/ (csv, json, md, png, log). The job's own reports: run_hfr/md/HFR_RESULTS.md and run_hfr/md/HFA_RESULTS.md. Plots: run_hfr/png/halves_fullT_vs_ark3_3d/.

## The four arms

- **arm 1**: Picard + NN2 with net 66884ca4 (current weights), halves fallback. Reused from job 27728303.
- **arm 2**: plain Picard (no net), halves fallback. Reused from job 27728303.
- **arm 3**: Picard + NN2 with net 66884ca4, halves fallback, plus all changes: J·f by finite difference, relative piece stop, quintic predictor, inexact inner solves, and skipping the full-Δt attempt after a fallback. New in this job.
- **arm 4**: same as arm 3, but with the retrained net 14ac168d. New in this job.

## What each column means

- **N**: number of steps across the window. **Δt** = window ÷ N. **Δt/h_RK3**: Δt in units of the RK3 stable step h_RK3. **CFL max**: the largest acoustic CFL number seen during the run.
- **error rel l2**: relative l2 error at T over all 5·N³ field entries, against the reference solution. **error scheme**: the same error in the scheme's field-weighted norm. Written "rel l2 / scheme".
- **f-eq**: cost of the whole run, in units of one f call. Each ledger count (f calls, finite-difference f calls, J·f products, real and complex solves, GMRES iterations, V-cycles, vector operations, net forwards) is multiplied by its L40S unit price (job 27564772) and summed. Feature builds are excluded. The net forward is counted at its arithmetic price.
- **f**: ordinary right-hand-side calls. **f_fd**: the extra f calls spent on finite-difference J·f products (counted apart, priced as f). **jv exact / FD**: J·f products done exactly / by finite difference. **GMRES r**, **GMRES c**: total GMRES iterations in the real and the complex inner solves. **net**: net forward calls.
- **fallbacks (fraction)**: steps that fell back to the halves schedule, and their fraction of all steps. **skipped**: steps where the full-Δt attempt was skipped (arms 3 and 4 only; "-" = rule not in that arm). **passes/step**: Picard passes per step (the job's own figure).
- **pieces (by depth)**: first the number of halves pieces tried (accepted and rejected, the job's n_pieces). In brackets, the ACCEPTED pieces by depth in the halves tree: d0 = a Δt/2 piece, d1 = Δt/4, d2 = Δt/8, d3 = Δt/16 (e.g. a step done as two halves gives d0:2). **stops**: how each accepted piece stopped: abs = absolute tolerance (old rule), theta = relative stop (correction ≤ 0.1 × estimate), floor = the 1e-9 floor. Its counts sum to the accepted pieces.
- **inexact (min / max tol)**: number of inner solves run at a loosened tolerance, with the smallest and largest tolerance used. "off" = every solve at the fixed 1e-12 tolerance.
- **status**: ok = the run reached T with finite fields. "ok/ok/ok/ok" lists arms 1/2/3/4.
- **Ratios** (the job's same-Δt pairs): cost = f-eq(X) ÷ f-eq(Y), error = error(X) ÷ error(Y) in relative l2. Below 1 means X is cheaper, or more accurate.
- **vs ARK3**: N* = the stored ARK3 run with the fewest steps whose error ≤ the arm's error. It is given only when the stored run with N* − 1 steps exists and misses the error (an exact bracket). Otherwise "no stored ARK3 run brackets this error", with the nearest stored runs that meet and miss. No interpolation.

## Kelvin-Helmholtz 64³ (8 rungs)

### A. Error and cost of every arm

| N | Δt | Δt/h_RK3 | CFL max | arm 1 error | arm 1 f-eq | arm 2 error | arm 2 f-eq | arm 3 error | arm 3 f-eq | arm 4 error | arm 4 f-eq | status 1/2/3/4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 0.03835 | 100 | 5.146 | 1.07e-07 / 4.99e-07 | 23687 | 1.34e-07 / 4.57e-07 | 23724 | 3.98e-08 / 4.28e-07 | 15403 | 4.08e-08 / 4.28e-07 | 15269 | ok/ok/ok/ok |
| 25 | 0.03068 | 80 | 4.115 | 2.48e-07 / 6.49e-07 | 27153 | 3.29e-07 / 3.77e-07 | 22169 | 8.87e-08 / 4.77e-07 | 15740 | 8.08e-08 / 4.42e-07 | 15264 | ok/ok/ok/ok |
| 33 | 0.02324 | 60.61 | 3.119 | 9.03e-08 / 5.68e-07 | 18802 | 1.18e-07 / 5.25e-07 | 30991 | 6.41e-08 / 5.09e-07 | 12088 | 6.45e-08 / 5.09e-07 | 11914 | ok/ok/ok/ok |
| 40 | 0.01917 | 50 | 2.573 | 1.95e-07 / 5.93e-07 | 20962 | 8.76e-08 / 4.4e-07 | 22100 | 3.98e-08 / 4.27e-07 | 13649 | 6.02e-07 / 1.55e-06 | 11787 | ok/ok/ok/ok |
| 50 | 0.01534 | 40 | 2.059 | 2.25e-07 / 8.43e-07 | 24951 | 2.44e-07 / 3.41e-07 | 20211 | 9.76e-08 / 6.76e-07 | 13552 | 8.66e-08 / 6.77e-07 | 13144 | ok/ok/ok/ok |
| 65 | 0.0118 | 30.77 | 1.584 | 7.28e-08 / 6.27e-07 | 16435 | 9.11e-08 / 5.14e-07 | 30128 | 6.3e-08 / 5.78e-07 | 11210 | 6.23e-08 / 5.85e-07 | 11085 | ok/ok/ok/ok |
| 80 | 0.009586 | 25 | 1.287 | 1.24e-07 / 5.48e-07 | 19040 | 9.81e-08 / 4.45e-07 | 19303 | 3.9e-08 / 4.28e-07 | 12990 | 3.88e-08 / 4.29e-07 | 12925 | ok/ok/ok/ok |
| 100 | 0.007669 | 20 | 1.029 | 2.77e-07 / 7.74e-07 | 28893 | 1.62e-07 / 3.1e-07 | 17049 | 2.36e-08 / 2.48e-07 | 17744 | 2.73e-08 / 2.8e-07 | 17213 | ok/ok/ok/ok |

CFL max agrees across the four arms to better than 1e-6 at every rung (checked).

### B. Cost parts, fallbacks, pieces and solves, per arm

**arm 1**

| N | f-eq | f | f_fd | jv exact / FD | GMRES r | GMRES c | net | fallbacks (fraction) | skipped | passes/step | pieces (by depth) | stops | inexact (min / max tol) | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 23687 | 1749 | 0 | 1747 / 0 | 12790 | 13141 | 978 | 17 (1) | - | 73.1 | 240 (d2:135 d3:2) | abs:137 | off (tol 1e-12) | ok |
| 25 | 27153 | 1966 | 0 | 1964 / 0 | 14863 | 15326 | 1236 | 22 (1) | - | 67 | 226 (d1:41 d2:94) | abs:135 | off (tol 1e-12) | ok |
| 33 | 18802 | 1383 | 0 | 1381 / 0 | 10219 | 10439 | 784 | 30 (1) | - | 32.8 | 180 (d1:120) | abs:120 | off (tol 1e-12) | ok |
| 40 | 20962 | 1562 | 0 | 1560 / 0 | 11261 | 11588 | 911 | 37 (1) | - | 31.4 | 222 (d1:148) | abs:148 | off (tol 1e-12) | ok |
| 50 | 24951 | 1792 | 0 | 1790 / 0 | 13827 | 14113 | 1196 | 47 (1) | - | 29.7 | 184 (d0:49 d1:90) | abs:139 | off (tol 1e-12) | ok |
| 65 | 16435 | 1199 | 0 | 1197 / 0 | 8997 | 9174 | 737 | 62 (1) | - | 14.2 | 124 (d0:124) | abs:124 | off (tol 1e-12) | ok |
| 80 | 19040 | 1408 | 0 | 1406 / 0 | 10351 | 10562 | 849 | 77 (1) | - | 13.6 | 160 (d0:151 d1:6) | abs:157 | off (tol 1e-12) | ok |
| 100 | 28893 | 2048 | 0 | 2046 / 0 | 15887 | 16331 | 1428 | 82 (0.845) | - | 17.2 | 164 (d0:164) | abs:164 | off (tol 1e-12) | ok |

**arm 2**

| N | f-eq | f | f_fd | jv exact / FD | GMRES r | GMRES c | net | fallbacks (fraction) | skipped | passes/step | pieces (by depth) | stops | inexact (min / max tol) | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 23724 | 1779 | 0 | 1777 / 0 | 12928 | 13251 | 0 | 17 (1) | - | 74.9 | 238 (d2:136) | abs:136 | off (tol 1e-12) | ok |
| 25 | 22169 | 1737 | 0 | 1735 / 0 | 11737 | 12073 | 0 | 22 (1) | - | 52.8 | 308 (d2:176) | abs:176 | off (tol 1e-12) | ok |
| 33 | 30991 | 2252 | 0 | 2250 / 0 | 17123 | 18099 | 0 | 30 (1) | - | 61.7 | 184 (d1:118 d2:4) | abs:122 | off (tol 1e-12) | ok |
| 40 | 22100 | 1667 | 0 | 1665 / 0 | 12026 | 12343 | 0 | 37 (1) | - | 34.2 | 222 (d1:148) | abs:148 | off (tol 1e-12) | ok |
| 50 | 20211 | 1596 | 0 | 1594 / 0 | 10714 | 10964 | 0 | 47 (1) | - | 23.4 | 282 (d1:188) | abs:188 | off (tol 1e-12) | ok |
| 65 | 30128 | 2176 | 0 | 2174 / 0 | 16747 | 17766 | 0 | 62 (1) | - | 29.8 | 130 (d0:121 d1:6) | abs:127 | off (tol 1e-12) | ok |
| 80 | 19303 | 1449 | 0 | 1447 / 0 | 10625 | 10828 | 0 | 77 (1) | - | 14.2 | 154 (d0:154) | abs:154 | off (tol 1e-12) | ok |
| 100 | 17049 | 1338 | 0 | 1336 / 0 | 9081 | 9361 | 0 | 97 (1) | - | 9.42 | 194 (d0:194) | abs:194 | off (tol 1e-12) | ok |

**arm 3**

| N | f-eq | f | f_fd | jv exact / FD | GMRES r | GMRES c | net | fallbacks (fraction) | skipped | passes/step | pieces (by depth) | stops | inexact (min / max tol) | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 15403 | 2078 | 2076 | 0 / 2076 | 7102 | 7211 | 1046 | 17 (1) | 12 | 92.9 | 238 (d2:136) | theta:136 | 2674 (1.21e-10 / 1e-06) | ok |
| 25 | 15740 | 2202 | 2200 | 0 / 2200 | 7075 | 7246 | 1214 | 22 (1) | 16 | 78.3 | 228 (d1:40 d2:96) | floor:38 theta:98 | 2978 (1.02e-10 / 1e-06) | ok |
| 33 | 12088 | 1685 | 1683 | 0 / 1683 | 5480 | 5551 | 907 | 30 (1) | 22 | 43.6 | 182 (d1:119 d2:2) | floor:1 theta:120 | 2234 (1.03e-10 / 1e-06) | ok |
| 40 | 13649 | 1964 | 1962 | 0 / 1962 | 6026 | 6084 | 1059 | 37 (1) | 27 | 42.9 | 224 (d1:147 d2:2) | floor:5 theta:144 | 2710 (1.08e-10 / 1e-06) | ok |
| 50 | 13552 | 2014 | 2012 | 0 / 2012 | 5885 | 5965 | 1228 | 47 (1) | 30 | 35.2 | 178 (d0:52 d1:84) | floor:46 theta:90 | 2916 (1.01e-10 / 1e-06) | ok |
| 65 | 11210 | 1535 | 1533 | 0 / 1533 | 5173 | 5245 | 916 | 62 (1) | 3 | 19.6 | 126 (d0:123 d1:2) | theta:125 | 2060 (1.12e-10 / 1e-06) | ok |
| 80 | 12990 | 1771 | 1769 | 0 / 1769 | 5938 | 6060 | 1029 | 77 (1) | 0 | 18.4 | 154 (d0:154) | floor:1 theta:153 | 2370 (1.07e-10 / 1e-06) | ok |
| 100 | 17744 | 2507 | 2505 | 0 / 2505 | 7692 | 8106 | 1578 | 95 (0.979) | 0 | 21.5 | 190 (d0:190) | floor:46 theta:144 | 3600 (1.01e-10 / 1e-06) | ok |

**arm 4**

| N | f-eq | f | f_fd | jv exact / FD | GMRES r | GMRES c | net | fallbacks (fraction) | skipped | passes/step | pieces (by depth) | stops | inexact (min / max tol) | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 15269 | 2059 | 2057 | 0 / 2057 | 7045 | 7146 | 1037 | 17 (1) | 12 | 91.9 | 236 (d1:1 d2:134) | theta:135 | 2644 (1.17e-10 / 1e-06) | ok |
| 25 | 15264 | 2127 | 2125 | 0 / 2125 | 6895 | 7020 | 1127 | 22 (1) | 16 | 74.8 | 230 (d1:40 d2:95 d3:2) | floor:35 theta:102 | 2820 (1.01e-10 / 1e-06) | ok |
| 33 | 11914 | 1661 | 1659 | 0 / 1659 | 5399 | 5470 | 891 | 30 (1) | 22 | 42.8 | 180 (d1:120) | floor:2 theta:118 | 2194 (1.32e-10 / 1e-06) | ok |
| 40 | 11787 | 1669 | 1667 | 0 / 1667 | 5226 | 5345 | 912 | 37 (1) | 27 | 35.5 | 206 (d0:9 d1:129 d2:2) | floor:5 theta:135 | 2192 (1.04e-10 / 1e-06) | ok |
| 50 | 13144 | 1931 | 1929 | 0 / 1929 | 5750 | 5811 | 1066 | 47 (1) | 33 | 33 | 200 (d0:41 d1:106) | floor:40 theta:107 | 2674 (1e-10 / 1e-06) | ok |
| 65 | 11085 | 1513 | 1511 | 0 / 1511 | 5125 | 5197 | 901 | 62 (1) | 3 | 19.3 | 124 (d0:124) | theta:124 | 2024 (1e-10 / 1e-06) | ok |
| 80 | 12925 | 1761 | 1759 | 0 / 1759 | 5910 | 6033 | 1019 | 77 (1) | 0 | 18.3 | 154 (d0:154) | floor:3 theta:151 | 2350 (1.06e-10 / 1e-06) | ok |
| 100 | 17213 | 2427 | 2425 | 0 / 2425 | 7474 | 7887 | 1525 | 91 (0.938) | 0 | 20.8 | 182 (d0:182) | floor:51 theta:131 | 3472 (1e-10 / 1e-06) | ok |

### C. Ratios at the same Δt (cost ratio / error ratio)

| N | Δt/h_RK3 | arm 3 ÷ arm 1 | arm 4 ÷ arm 3 | arm 3 ÷ arm 2 |
|---|---|---|---|---|
| 20 | 100 | 0.65 / 0.371 | 0.991 / 1.03 | 0.649 / 0.297 |
| 25 | 80 | 0.58 / 0.358 | 0.97 / 0.911 | 0.71 / 0.27 |
| 33 | 60.61 | 0.643 / 0.71 | 0.986 / 1.01 | 0.39 / 0.541 |
| 40 | 50 | 0.651 / 0.204 | 0.864 / 15.1 | 0.618 / 0.455 |
| 50 | 40 | 0.543 / 0.434 | 0.97 / 0.887 | 0.671 / 0.401 |
| 65 | 30.77 | 0.682 / 0.865 | 0.989 / 0.989 | 0.372 / 0.692 |
| 80 | 25 | 0.682 / 0.314 | 0.995 / 0.995 | 0.673 / 0.397 |
| 100 | 20 | 0.614 / 0.0852 | 0.97 / 1.16 | 1.04 / 0.145 |

### D. Arms 3 and 4 against the stored ARK3 runs (exact bracket only, no interpolation)

| N | arm | arm error rel l2 | arm f-eq | verdict | ARK3 N* (error, f-eq) | ARK3 N* − 1 (error) | f-eq arm ÷ ARK3 N* | nearest stored meet (N, error, f-eq) | nearest stored miss (N, error) | ARK3 at the same Δt |
|---|---|---|---|---|---|---|---|---|---|---|
| 20 | arm 3 | 3.98e-08 | 15403 | no stored ARK3 run brackets this error | - | - | - | none | 257, 7.19e-08 | breaks |
| 20 | arm 4 | 4.08e-08 | 15269 | no stored ARK3 run brackets this error | - | - | - | none | 257, 7.19e-08 | breaks |
| 25 | arm 3 | 8.87e-08 | 15740 | exact | 239 (8.73e-08, 4624) | 238 (8.95e-08) | 3.4 | none | none | breaks |
| 25 | arm 4 | 8.08e-08 | 15264 | no stored ARK3 run brackets this error | - | - | - | 252, 7.62e-08, 4849 | 246, 8.14e-08 | breaks |
| 33 | arm 3 | 6.41e-08 | 12088 | no stored ARK3 run brackets this error | - | - | - | none | 257, 7.19e-08 | breaks |
| 33 | arm 4 | 6.45e-08 | 11914 | no stored ARK3 run brackets this error | - | - | - | none | 257, 7.19e-08 | breaks |
| 40 | arm 3 | 3.98e-08 | 13649 | no stored ARK3 run brackets this error | - | - | - | none | 257, 7.19e-08 | breaks |
| 40 | arm 4 | 6.02e-07 | 11787 | no stored ARK3 run brackets this error | - | - | - | 130, 5.26e-07, 2748 | 100, 1.2e-06 | breaks |
| 50 | arm 3 | 9.76e-08 | 13552 | exact | 232 (9.68e-08, 4489) | 231 (9.86e-08) | 3.02 | none | none | breaks |
| 50 | arm 4 | 8.66e-08 | 13144 | no stored ARK3 run brackets this error | - | - | - | 246, 8.14e-08, 4760 | 240, 8.67e-08 | breaks |
| 65 | arm 3 | 6.3e-08 | 11210 | no stored ARK3 run brackets this error | - | - | - | none | 257, 7.19e-08 | breaks |
| 65 | arm 4 | 6.23e-08 | 11085 | no stored ARK3 run brackets this error | - | - | - | none | 257, 7.19e-08 | breaks |
| 80 | arm 3 | 3.9e-08 | 12990 | no stored ARK3 run brackets this error | - | - | - | none | 257, 7.19e-08 | 2.53e-06 |
| 80 | arm 4 | 3.88e-08 | 12925 | no stored ARK3 run brackets this error | - | - | - | none | 257, 7.19e-08 | 2.53e-06 |
| 100 | arm 3 | 2.36e-08 | 17744 | no stored ARK3 run brackets this error | - | - | - | none | 257, 7.19e-08 | 1.2e-06 |
| 100 | arm 4 | 2.73e-08 | 17213 | no stored ARK3 run brackets this error | - | - | - | none | 257, 7.19e-08 | 1.2e-06 |

"nearest stored meet": the stored ARK3 run with the fewest steps whose error is ≤ the arm's error. "nearest stored miss": the stored ARK3 run with the most steps whose error is still above it. Meet "none" = every stored ARK3 run is less accurate than the arm. When meet and miss are not consecutive N, the N between them were never run, so no exact N* exists. "ARK3 at the same Δt": the stored ARK3 run with the same N; "breaks" = it did not reach T.

## Taylor-Green 64³ (7 rungs)

### A. Error and cost of every arm

| N | Δt | Δt/h_RK3 | CFL max | arm 1 error | arm 1 f-eq | arm 2 error | arm 2 f-eq | arm 3 error | arm 3 f-eq | arm 4 error | arm 4 f-eq | status 1/2/3/4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 0.0408 | 100 | 3.621 | 4.91e-07 / 3.93e-07 | 27792 | 5.67e-08 / 4.45e-08 | 31591 | 6.09e-08 / 9.79e-08 | 16791 | 6.59e-08 / 1.07e-07 | 12855 | ok/ok/ok/ok |
| 25 | 0.03264 | 80 | 2.897 | 3.84e-07 / 3.32e-07 | 21077 | 1.95e-07 / 1.47e-07 | 25271 | 4.33e-08 / 6.8e-08 | 11697 | 4.36e-08 / 6.85e-08 | 9711 | ok/ok/ok/ok |
| 33 | 0.02473 | 60.61 | 2.195 | 6e-07 / 4.06e-07 | 19981 | 1.51e-07 / 1.07e-07 | 17457 | 5.81e-08 / 8.86e-08 | 10369 | 1.08e-07 / 1.81e-07 | 10447 | ok/ok/ok/ok |
| 40 | 0.0204 | 50 | 1.81 | 4.28e-07 / 3.76e-07 | 24903 | 1.88e-07 / 1.29e-07 | 36527 | 7.1e-08 / 1.12e-07 | 12457 | 6.54e-08 / 1.06e-07 | 9231 | ok/ok/ok/ok |
| 50 | 0.01632 | 40 | 1.448 | 4.09e-07 / 3.64e-07 | 19721 | 1.91e-07 / 1.44e-07 | 23307 | 4.39e-08 / 6.89e-08 | 10153 | 4.37e-08 / 6.86e-08 | 8332 | ok/ok/ok/ok |
| 65 | 0.01255 | 30.77 | 1.114 | 7.47e-07 / 4.97e-07 | 20865 | 2.67e-07 / 1.83e-07 | 15216 | 2.98e-08 / 4.45e-08 | 10457 | 2.07e-08 / 3.49e-08 | 12928 | ok/ok/ok/ok |
| 80 | 0.0102 | 25 | 0.9052 | 1.62e-07 / 2.18e-07 | 19187 | 1.81e-07 / 1.23e-07 | 13819 | 5.18e-08 / 7.16e-08 | 10960 | 1.05e-07 / 1.7e-07 | 11135 | ok/ok/ok/ok |

CFL max agrees across the four arms to better than 1e-6 at every rung (checked).

### B. Cost parts, fallbacks, pieces and solves, per arm

**arm 1**

| N | f-eq | f | f_fd | jv exact / FD | GMRES r | GMRES c | net | fallbacks (fraction) | skipped | passes/step | pieces (by depth) | stops | inexact (min / max tol) | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 27792 | 2011 | 0 | 2009 / 0 | 15434 | 15948 | 1013 | 17 (1) | - | 73.2 | 230 (d1:4 d2:128) | abs:132 | off (tol 1e-12) | ok |
| 25 | 21077 | 1503 | 0 | 1501 / 0 | 11852 | 12082 | 932 | 22 (1) | - | 50.7 | 182 (d1:63 d2:50) | abs:113 | off (tol 1e-12) | ok |
| 33 | 19981 | 1448 | 0 | 1446 / 0 | 10941 | 11495 | 930 | 30 (1) | - | 37.1 | 180 (d1:120) | abs:120 | off (tol 1e-12) | ok |
| 40 | 24903 | 1790 | 0 | 1788 / 0 | 13780 | 14426 | 1126 | 37 (1) | - | 35.8 | 196 (d0:13 d1:122) | abs:135 | off (tol 1e-12) | ok |
| 50 | 19721 | 1405 | 0 | 1403 / 0 | 11192 | 11274 | 950 | 47 (1) | - | 23.4 | 148 (d0:67 d1:54) | abs:121 | off (tol 1e-12) | ok |
| 65 | 20865 | 1466 | 0 | 1464 / 0 | 11522 | 12287 | 1057 | 62 (1) | - | 19.1 | 124 (d0:124) | abs:124 | off (tol 1e-12) | ok |
| 80 | 19187 | 1267 | 0 | 1265 / 0 | 11039 | 11289 | 1014 | 29 (0.377) | - | 13.9 | 58 (d0:58) | abs:58 | off (tol 1e-12) | ok |

**arm 2**

| N | f-eq | f | f_fd | jv exact / FD | GMRES r | GMRES c | net | fallbacks (fraction) | skipped | passes/step | pieces (by depth) | stops | inexact (min / max tol) | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 31591 | 2289 | 0 | 2287 / 0 | 17898 | 18184 | 0 | 17 (1) | - | 88.6 | 236 (d1:1 d2:134) | abs:135 | off (tol 1e-12) | ok |
| 25 | 25271 | 1752 | 0 | 1750 / 0 | 14730 | 14858 | 0 | 22 (1) | - | 64.3 | 132 (d1:88) | abs:88 | off (tol 1e-12) | ok |
| 33 | 17457 | 1295 | 0 | 1293 / 0 | 9525 | 9978 | 0 | 30 (1) | - | 32 | 180 (d1:120) | abs:120 | off (tol 1e-12) | ok |
| 40 | 36527 | 2614 | 0 | 2612 / 0 | 21001 | 21214 | 0 | 37 (1) | - | 57 | 218 (d0:2 d1:144) | abs:146 | off (tol 1e-12) | ok |
| 50 | 23307 | 1608 | 0 | 1606 / 0 | 13685 | 13760 | 0 | 47 (1) | - | 28.9 | 94 (d0:94) | abs:94 | off (tol 1e-12) | ok |
| 65 | 15216 | 1120 | 0 | 1118 / 0 | 8371 | 8791 | 0 | 62 (1) | - | 13.5 | 124 (d0:124) | abs:124 | off (tol 1e-12) | ok |
| 80 | 13819 | 1064 | 0 | 1062 / 0 | 7515 | 7644 | 0 | 77 (1) | - | 9.45 | 154 (d0:154) | abs:154 | off (tol 1e-12) | ok |

**arm 3**

| N | f-eq | f | f_fd | jv exact / FD | GMRES r | GMRES c | net | fallbacks (fraction) | skipped | passes/step | pieces (by depth) | stops | inexact (min / max tol) | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 16791 | 2172 | 2170 | 0 / 2170 | 8096 | 8680 | 1136 | 17 (1) | 12 | 83.5 | 182 (d1:30 d2:74 d3:4) | floor:83 theta:25 | 2466 (1.01e-10 / 1e-06) | ok |
| 25 | 11697 | 1562 | 1560 | 0 / 1560 | 5520 | 5806 | 904 | 22 (1) | 16 | 54.6 | 170 (d1:69 d2:38) | floor:64 theta:43 | 2052 (1e-10 / 1e-06) | ok |
| 33 | 10369 | 1423 | 1421 | 0 / 1421 | 4808 | 5004 | 909 | 30 (1) | 22 | 37.8 | 156 (d0:12 d1:96) | floor:11 theta:97 | 1938 (1.01e-10 / 1e-06) | ok |
| 40 | 12457 | 1716 | 1714 | 0 / 1714 | 5747 | 6166 | 1067 | 37 (1) | 24 | 35.5 | 154 (d0:35 d1:77 d2:2) | floor:64 theta:50 | 2296 (1.02e-10 / 1e-06) | ok |
| 50 | 10153 | 1392 | 1390 | 0 / 1390 | 4691 | 5025 | 885 | 47 (1) | 14 | 23.8 | 128 (d0:77 d1:34) | floor:53 theta:58 | 1918 (1.02e-10 / 1e-06) | ok |
| 65 | 10457 | 1384 | 1382 | 0 / 1382 | 4989 | 5117 | 866 | 62 (1) | 8 | 17.9 | 126 (d0:123 d1:2) | floor:57 theta:68 | 1854 (1.02e-10 / 4.34e-07) | ok |
| 80 | 10960 | 1446 | 1444 | 0 / 1444 | 5254 | 5361 | 912 | 66 (0.857) | 15 | 15 | 132 (d0:132) | floor:60 theta:72 | 1906 (1e-10 / 6.15e-07) | ok |

**arm 4**

| N | f-eq | f | f_fd | jv exact / FD | GMRES r | GMRES c | net | fallbacks (fraction) | skipped | passes/step | pieces (by depth) | stops | inexact (min / max tol) | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 12855 | 1570 | 1568 | 0 / 1568 | 6550 | 6843 | 727 | 17 (1) | 12 | 52.7 | 104 (d1:67 d2:2) | floor:2 theta:67 | 1574 (1.03e-10 / 1e-06) | ok |
| 25 | 9711 | 1242 | 1240 | 0 / 1240 | 4768 | 4897 | 677 | 22 (1) | 16 | 41.8 | 132 (d1:88) | floor:25 theta:63 | 1564 (1e-10 / 1e-06) | ok |
| 33 | 10447 | 1430 | 1428 | 0 / 1428 | 4940 | 5087 | 974 | 30 (1) | 21 | 39.3 | 116 (d0:32 d1:56) | floor:36 theta:52 | 2108 (1.01e-10 / 1e-06) | ok |
| 40 | 9231 | 1171 | 1169 | 0 / 1169 | 4615 | 4774 | 696 | 37 (1) | 10 | 22.4 | 80 (d0:71 d1:6) | floor:4 theta:73 | 1446 (1.39e-10 / 1e-06) | ok |
| 50 | 8332 | 1035 | 1033 | 0 / 1033 | 4164 | 4293 | 598 | 47 (1) | 1 | 16.7 | 94 (d0:94) | floor:21 theta:73 | 1288 (1.05e-10 / 1e-06) | ok |
| 65 | 12928 | 1704 | 1702 | 0 / 1702 | 6173 | 6270 | 1170 | 62 (1) | 1 | 22.9 | 124 (d0:124) | floor:62 theta:62 | 2474 (1.01e-10 / 4.34e-07) | ok |
| 80 | 11135 | 1392 | 1390 | 0 / 1390 | 5512 | 5557 | 1239 | 5 (0.0649) | 0 | 16.5 | 10 (d0:10) | floor:8 theta:2 | 2292 (1.01e-10 / 6.82e-07) | ok |

### C. Ratios at the same Δt (cost ratio / error ratio)

| N | Δt/h_RK3 | arm 3 ÷ arm 1 | arm 4 ÷ arm 3 | arm 3 ÷ arm 2 |
|---|---|---|---|---|
| 20 | 100 | 0.604 / 0.124 | 0.766 / 1.08 | 0.532 / 1.07 |
| 25 | 80 | 0.555 / 0.113 | 0.83 / 1.01 | 0.463 / 0.222 |
| 33 | 60.61 | 0.519 / 0.0968 | 1.01 / 1.87 | 0.594 / 0.385 |
| 40 | 50 | 0.5 / 0.166 | 0.741 / 0.92 | 0.341 / 0.377 |
| 50 | 40 | 0.515 / 0.107 | 0.821 / 0.995 | 0.436 / 0.23 |
| 65 | 30.77 | 0.501 / 0.0399 | 1.24 / 0.694 | 0.687 / 0.111 |
| 80 | 25 | 0.571 / 0.321 | 1.02 / 2.03 | 0.793 / 0.287 |

### D. Arms 3 and 4 against the stored ARK3 runs (exact bracket only, no interpolation)

| N | arm | arm error rel l2 | arm f-eq | verdict | ARK3 N* (error, f-eq) | ARK3 N* − 1 (error) | f-eq arm ÷ ARK3 N* | nearest stored meet (N, error, f-eq) | nearest stored miss (N, error) | ARK3 at the same Δt |
|---|---|---|---|---|---|---|---|---|---|---|
| 20 | arm 3 | 6.09e-08 | 16791 | no stored ARK3 run brackets this error | - | - | - | 220, 5.76e-08, 4255 | 164, 1.41e-07 | breaks |
| 20 | arm 4 | 6.59e-08 | 12855 | no stored ARK3 run brackets this error | - | - | - | 220, 5.76e-08, 4255 | 164, 1.41e-07 | breaks |
| 25 | arm 3 | 4.33e-08 | 11697 | no stored ARK3 run brackets this error | - | - | - | none | 224, 5.48e-08 | breaks |
| 25 | arm 4 | 4.36e-08 | 9711 | no stored ARK3 run brackets this error | - | - | - | none | 224, 5.48e-08 | breaks |
| 33 | arm 3 | 5.81e-08 | 10369 | no stored ARK3 run brackets this error | - | - | - | 220, 5.76e-08, 4255 | 164, 1.41e-07 | breaks |
| 33 | arm 4 | 1.08e-07 | 10447 | no stored ARK3 run brackets this error | - | - | - | 220, 5.76e-08, 4255 | 164, 1.41e-07 | breaks |
| 40 | arm 3 | 7.1e-08 | 12457 | no stored ARK3 run brackets this error | - | - | - | 220, 5.76e-08, 4255 | 164, 1.41e-07 | breaks |
| 40 | arm 4 | 6.54e-08 | 9231 | no stored ARK3 run brackets this error | - | - | - | 220, 5.76e-08, 4255 | 164, 1.41e-07 | breaks |
| 50 | arm 3 | 4.39e-08 | 10153 | no stored ARK3 run brackets this error | - | - | - | none | 224, 5.48e-08 | breaks |
| 50 | arm 4 | 4.37e-08 | 8332 | no stored ARK3 run brackets this error | - | - | - | none | 224, 5.48e-08 | breaks |
| 65 | arm 3 | 2.98e-08 | 10457 | no stored ARK3 run brackets this error | - | - | - | none | 224, 5.48e-08 | 2.4e-06 |
| 65 | arm 4 | 2.07e-08 | 12928 | no stored ARK3 run brackets this error | - | - | - | none | 224, 5.48e-08 | 2.4e-06 |
| 80 | arm 3 | 5.18e-08 | 10960 | no stored ARK3 run brackets this error | - | - | - | none | 224, 5.48e-08 | 1.23e-06 |
| 80 | arm 4 | 1.05e-07 | 11135 | no stored ARK3 run brackets this error | - | - | - | 220, 5.76e-08, 4255 | 164, 1.41e-07 | 1.23e-06 |

"nearest stored meet": the stored ARK3 run with the fewest steps whose error is ≤ the arm's error. "nearest stored miss": the stored ARK3 run with the most steps whose error is still above it. Meet "none" = every stored ARK3 run is less accurate than the arm. When meet and miss are not consecutive N, the N between them were never run, so no exact N* exists. "ARK3 at the same Δt": the stored ARK3 run with the same N; "breaks" = it did not reach T.

## Hand cross-check of 3 rows against the raw json

Each value was read directly from the raw run record (run_hfr/json/halves_fullT_vs_ark3_3d/runs/<arm>/<case>_N<N>.json) and compared with the job's csv/report. f-eq is not re-priced (the unit-price table stays on ORCD); its ledger inputs are checked instead. GMRES r + c is compared with the report's Krylov column.

| row | field | raw json | job report | match |
|---|---|---|---|---|
| KHr_64 N 50 arm 3 | error rel l2 | 9.75786e-08 | 9.75786e-08 | yes |
| KHr_64 N 50 arm 3 | error scheme | 6.76311e-07 | 6.76311e-07 | yes |
| KHr_64 N 50 arm 3 | CFL max | 2.05874 | 2.05874 | yes |
| KHr_64 N 50 arm 3 | f | 2014 | 2014 | yes |
| KHr_64 N 50 arm 3 | f_fd | 2012 | 2012 | yes |
| KHr_64 N 50 arm 3 | GMRES r + c | 11850 | 11850 | yes |
| KHr_64 N 50 arm 3 | net calls | 1228 | 1228 | yes |
| KHr_64 N 50 arm 3 | fallbacks | 47 | 47 | yes |
| KHr_64 N 50 arm 3 | status | ok | ok | yes |
| TGVL_64 N 33 arm 4 | error rel l2 | 1.0838e-07 | 1.0838e-07 | yes |
| TGVL_64 N 33 arm 4 | error scheme | 1.81339e-07 | 1.81339e-07 | yes |
| TGVL_64 N 33 arm 4 | CFL max | 2.19451 | 2.19451 | yes |
| TGVL_64 N 33 arm 4 | f | 1430 | 1430 | yes |
| TGVL_64 N 33 arm 4 | f_fd | 1428 | 1428 | yes |
| TGVL_64 N 33 arm 4 | GMRES r + c | 10027 | 10027 | yes |
| TGVL_64 N 33 arm 4 | net calls | 974 | 974 | yes |
| TGVL_64 N 33 arm 4 | fallbacks | 30 | 30 | yes |
| TGVL_64 N 33 arm 4 | status | ok | ok | yes |
| KHr_64 N 100 arm 2 | error rel l2 | 1.62208e-07 | 1.62208e-07 | yes |
| KHr_64 N 100 arm 2 | error scheme | 3.10367e-07 | 3.10367e-07 | yes |
| KHr_64 N 100 arm 2 | CFL max | 1.02937 | 1.02937 | yes |
| KHr_64 N 100 arm 2 | f | 1338 | 1338 | yes |
| KHr_64 N 100 arm 2 | f_fd | 0 | 0 | yes |
| KHr_64 N 100 arm 2 | GMRES r + c | 18442 | 18442 | yes |
| KHr_64 N 100 arm 2 | net calls | 0 | 0 | yes |
| KHr_64 N 100 arm 2 | fallbacks | 97 | 97 | yes |
| KHr_64 N 100 arm 2 | status | ok | ok | yes |
| KHr_64 N 50 arm 4 ÷ arm 3 | cost / error ratio, recomputed | 0.9699 / 0.8875 | 0.9699 / 0.8875 | yes |
| TGVL_64 N 33 arm 4 ÷ arm 3 | cost / error ratio, recomputed | 1.007 / 1.866 | 1.007 / 1.866 | yes |

All cross-checks match: yes.
