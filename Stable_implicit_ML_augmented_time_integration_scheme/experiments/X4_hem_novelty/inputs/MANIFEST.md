# MANIFEST
NOVEL_SCHEME_PLAN_v2.md: not in zip; transcribed from chat paste into inputs/NOVEL_SCHEME_PLAN_v2.md.

## c1_stiff_limit.py
- sha256: ad9edc8192e79f05db518ffc24f013350c414822d88e7d3e3a5315e22be5f64c
- imports: ['common', 'fractions', 'math', 'numpy']
- /home/claude paths: []
- functions: ['derivs_at_1', 'laurent']
- smoke (python -I with script dir inserted on sys.path, cwd=scratch): exit 0, 0.4s
```

Exact weights: stiff-limit term m (coefficient of -(-1)^m h p^(m)(1)/x^(m+1)) is exactly p^(m)(1).
  p(1) = N_{n+1}, p'(1) = h Ndot_{n+1} by the Hermite conditions -> first two slow-manifold terms exact.
  p''(1) vs h^2 Nddot: p''(1) = sum_j l_j''(1) N_j + l_d''(1) h Ndot; with N_j Taylor-expanded:
  p''(1) = {'N': '0', 'Nd': '0', 'Ndd': '1', 'Nddd': '0'}  (h^k scaling implied)  -> exact Nddot coefficient would be 1

Rational pe_pfloor: Laurent coefficients at x -> -inf (c_m of 1/x^m):
  exp: ['-0', '-0.0362', '-3.2484', '-105.98', '-1728.7']
  W_m1: ['-0', '-0', '-0', '0.50905', '2.2757']
  W_0: ['-0', '-0', '-0.036144', '-7.2116', '-108.66']
  W_1: ['-0', '-1', '-0', '3.4535', '0.38749']
  W_d: ['-0', '-0', '-1', '-2.9818', '-1.3737']

  coefficient of N/lam        : -1.000000   (target -1)
  coefficient of N/(lam^2 h)  : -3.614e-02   (target 0)
  coefficient of h*Ndot/lam   : 0.000e+00   (target 0; this is the O(h) defect a first-derivative method would have)
  coefficient of Ndot/lam^2   : -0.963856   (target -1)
  P/E -> -0.000e+00 + -0.0362/x : transient damped (L-stable-like) iff c_0 = 0
  coefficient of h*Nddot/lam^2: -1.807e-02 (target 0)
  coefficient of Nddot/lam^3  : -2.5877   (target -1 for third-order stiff accuracy; exact-weights value = 1.0000)
```

## c2_pr_scaling.py
- sha256: bca0055e0c59071b49c5fdfd0bf23222ea8a474962c6afd190a4098f4b87a0cb
- imports: ['common', 'math', 'numpy']
- /home/claude paths: []
- functions: ['g', 'gp', 'gpp', 'eam_weights', 'run']
- smoke (python -I with script dir inserted on sys.path, cwd=scratch): exit 0, 0.6s
```
  -1e+02     1.548e-11  1.547e-11  1.102e-08  2.151e-07
  -1e+03     1.306e-11  1.305e-11  1.012e-08  1.975e-07
  -1e+04     3.961e-12  3.957e-12  5.567e-09  1.086e-07
  -1e+05     1.312e-13  1.310e-13  1.012e-09  1.975e-08

=== C. Order in h at fixed stiffness in N: lamN = -1e3, lamL = 0 ===
  h         HER       (order)   EAM4      (order)   EAM3      (order)   RAT       (order)
  0.20000   2.67e-09  (    )  2.01e-04  (    )  7.31e-05  (    )  2.67e-09  (    )
  0.10000   2.93e-10  (3.19)  4.97e-02  (-7.95)  8.68e-04  (-3.57)  2.93e-10  (3.19)
  0.05000   3.21e-11  (3.19)  1.41e+04  (-18.11)  5.32e-01  (-9.26)  3.21e-11  (3.19)
  0.02500   3.41e-12  (3.23)  3.79e+14  (-34.65)  3.76e+04  (-16.11)  3.41e-12  (3.23)
  0.01250   3.38e-13  (3.34)  2.84e+30  (-52.73)  2.87e+08  (-12.90)  3.38e-13  (3.34)
  0.00625   3.01e-14  (3.49)  2.95e+41  (-36.59)  4.73e-09  (55.75)  3.01e-14  (3.49)

=== D. Order in h, stiffness in L only: lamL = -1e3, lamN = 0 (interpolation of N; no stiffness in N) ===
  0.20000   2.00e-08  (    )  3.80e-06  (    )  3.90e-05  (    )  2.01e-08  (    )
  0.10000   5.71e-09  (1.81)  7.42e-07  (2.36)  8.90e-06  (2.13)  5.73e-09  (1.81)
  0.05000   1.46e-09  (1.97)  1.04e-07  (2.83)  2.06e-06  (2.11)  1.46e-09  (1.98)
  0.02500   3.41e-10  (2.09)  1.29e-08  (3.01)  4.70e-07  (2.13)  3.40e-10  (2.10)
  0.01250   7.06e-11  (2.27)  1.43e-09  (3.17)  1.02e-07  (2.20)  7.06e-11  (2.27)
```

## c3_strict.py
- sha256: 1eaebaf05d5c6c641540e6d78d71bb36a58f1b178eeced582ec495920ac39a7b
- imports: ['common', 'numpy']
- /home/claude paths: []
- functions: ['build_system', 'solve_numerators', 'solve_numerators_full', 'u', 'N', 'Nd', 'place']
- smoke (python -I with script dir inserted on sys.path, cwd=scratch): exit 0, 0.4s
```

All numerators allowed degree 5 (no stiff-decay restriction):
  unknowns 30, rank 28, residual 3.65e-15 -> family dimension 2

Degree pattern with P of degree 5 (P/E -> const, not L-stable-like):
  unknowns 22, rank 21, residual 3.25e-15 -> family dimension 1

One degree lower everywhere (P3, W1 3, W0 2, Wm 1, Wd 2): is strict accuracy still attainable?
  unknowns 16, rank 16, residual 9.57e-04  (nonzero residual = no solution)

P/E - e^x at small x (regenerated): ['9.33e-15', '9.38e-11', '9.99e-07']

=== Strict accuracy + order 4 at x=0 ===
  unknowns 21, rank 21, residual 2.21e-15 -> unique
  P   ['1', '0.29939', '0.031791', '0.0013236667', '1.6933333e-05']   max|diff vs documented| = 2.0e-06
  W1  ['0.60416667', '-0.21063351', '0.045784927', '-0.0063571', '0.00047864']   max|diff vs documented| = 1.5e-06
  W0  ['0.41666667', '0.0078769067', '0.0032212933', '1.6933333e-05']   max|diff vs documented| = 7.1e-07
  Wm  ['-0.020833333', '0.0021466067', '-0.00024355333']   max|diff vs documented| = 1.9e-07
  Wd  ['-0.125', '0.029141787', '-0.0049296467', '0.00047864']   max|diff vs documented| = 7.9e-07
  P/E - e^x: ['-3.33e-15', '-3.91e-10', '-1.28e-04']
```

## c4_error_and_stability.py
- sha256: 3d8decf9798e105d1a7e83f165c343332401821a28b67fc5b40c9d1a9872d7cc
- imports: ['c3_strict', 'common', 'math', 'numpy']
- /home/claude paths: []
- functions: ['step_residual_t4', 'roots_max', 'W_om']
- smoke (python -I with script dir inserted on sys.path, cwd=scratch): exit 0, 0.6s
```

=== (b) stability in z_N for fixed real z_L (max root modulus over the left half-plane and along rays) ===
  z_L       A(alpha) in z_N   max|zeta| on imaginary z_N axis   max|zeta| over Re z_N<=0 grid
  0e+00        90 deg          1.000000                        0.999001
  -1e-01       90 deg          0.906971                        0.906076
  -1e+00       90 deg          0.481934                        0.481148
  -3e+00       90 deg          0.211185                        0.210982
  -1e+01       90 deg          0.056446                        0.056429
  -3e+01       90 deg          0.017384                        0.017380
  -1e+02       90 deg          0.005047                        0.005046
  -1e+03       90 deg          0.000511                        0.000511
  -1e+04       90 deg          0.000051                        0.000051

=== (c) embedded estimator weight W_omega(x) (exact), vs 7/60 at x=0 and -4/x^3 asymptotically ===
  x=     0.0  W_omega=1.1667e-01   7/60=1.1667e-01   -4/x^3=n/a
  x=    -0.1  W_omega=1.1021e-01   7/60=1.1667e-01   -4/x^3=4.000e+03
  x=    -1.0  W_omega=6.7255e-02   7/60=1.1667e-01   -4/x^3=4.000e+00
  x=   -10.0  W_omega=2.4405e-03   7/60=1.1667e-01   -4/x^3=4.000e-03
  x=  -100.0  W_omega=3.8224e-06   7/60=1.1667e-01   -4/x^3=4.000e-06
  x= -1000.0  W_omega=3.9820e-09   7/60=1.1667e-01   -4/x^3=4.000e-09
```

## c5_start_and_varstep.py
- sha256: eef859f8ba58c17ab969f2505eee8c7589c509d4840cbed60a3ce664337be984
- imports: ['c3_strict', 'common', 'fractions', 'math', 'numpy']
- /home/claude paths: []
- functions: ['solve_exact', 'voc_weight', 'derivs1', 'build_onestep', 'u', 'N', 'Nd', 'place']
- smoke (python -I with script dir inserted on sys.path, cwd=scratch): exit 0, 0.3s
```
  l_Nd1  derivatives at s=1: ['0', '1', '4', '6']
  -> p(1)=N1, p'(1)=h Nd1 exact: second-order stiff accuracy; p''(1) = 6 N0 + 2h Nd0 - 6 N1 + 4h Nd1 = h^2 Ndd1 + O(h^4): third term exact to O(h^4) too
  strict accuracy + order 4 at 0, same E: unknowns 20, rank 20, residual 8.9e-06 -> unique
   P    ['1', '0.29939', '0.031791', '0.00132367', '1.09363e-05']
   W1   ['0.5', '-0.199976', '0.0445953', '-0.00634616', '0.00047864']
   W0   ['0.5', '-0.000633698', '0.00416738']
   Wd0  ['0.0833333', '-0.00854838', '0.000952593']
   Wd1  ['-0.0833334', '0.0248863', '-0.00445035', '0.000473953']
  P identical to the two-step member's P? max diff = 6.0e-06
  x=0: one-step in z_N is Pade(2,2): A-stable, |R(iy)|=1 (not L-stable in N; L-modes still damped by P/E)

=== (e) variable-step two-step member, w = h_{n-1}/h_n ===
  w=1/2  x=0 weights (N_{n-1}, N_n, N_{n+1}, h Ndot_{n+1}): ['-2/27', '1/2', '31/54', '-1/9']
         p'(1) coefficients: ['0', '0', '0', '1']  (exact derivative data -> SOSA holds for every w)
  w=1    x=0 weights (N_{n-1}, N_n, N_{n+1}, h Ndot_{n+1}): ['-1/48', '5/12', '29/48', '-1/8']
         p'(1) coefficients: ['0', '0', '0', '1']  (exact derivative data -> SOSA holds for every w)
  w=2    x=0 weights (N_{n-1}, N_n, N_{n+1}, h Ndot_{n+1}): ['-1/216', '3/8', '17/27', '-5/36']
         p'(1) coefficients: ['0', '0', '0', '1']  (exact derivative data -> SOSA holds for every w)
  Rational realization: for each w the strict-accuracy system (same E, same degrees) is solved once per step ratio;
  numerators are rational functions of w. Only the scalar 21x25 solve changes; the linear algebra (E) does not.
```

## c6_nonlinear_1d.py
- sha256: 126689768f315ad0cc0774eb994bd5b4f23e2adc697e398172ef257e2f7ac335
- imports: ['common', 'math', 'numpy', 'scipy.integrate', 'scipy.linalg', 'sys']
- /home/claude paths: []
- functions: ['f', 'jac', 'Lmat', 'phi_mat', 'weights_exact', 'weights_eam4', 'weights_rational', 'newton', 'run', 'R']
- smoke (python -I with script dir inserted on sys.path, cwd=scratch): exit 0, 290.7s
```
grid 48, |lambda_max(L)| = 752.2, explicit dt limit ~ 2.66e-03, T = 0.4
 h        h|lam|      HER        (ord)    EAM4       (ord)    RAT        (ord)
 0.10000  75.2       1.020e-05 (     )  7.085e-05 (     )  1.020e-05 (     )
 0.05000  37.6       9.870e-07 ( 3.37)  5.081e-06 ( 3.80)  9.882e-07 ( 3.37)
 0.02500  18.8       8.864e-08 ( 3.48)  4.334e-07 ( 3.55)  8.878e-08 ( 3.48)
 0.01250  9.4        7.050e-09 ( 3.65)  3.538e-08 ( 3.61)  7.062e-09 ( 3.65)
 0.00625  4.7        4.945e-10 ( 3.83)  2.639e-09 ( 3.74)  4.954e-10 ( 3.83)
```

## common.py
- sha256: d59b186c606041463ef9bc01c1754f1db60a3c1ec5dda89ea301e9fc5c041a57
- imports: ['c3_strict', 'fractions', 'itertools', 'math', 'numpy', 'os']
- /home/claude paths: []
- functions: ['pev', 'pmul', 'padd', 'pscale', 'phi', 'hermite_basis', 'exact_weights', 'numerators', 'rational_weights']
- smoke: exit 0, 0.3s
```

```

numerators_exact.npy sha256: f91daaace7fad59c6509a6ba0298c2db82242ec1b1a6eb5e00e06a2afe57485a

## hem_coefficients.py (copied from Downloads, mtime 2026-10-15 14:59, 7037 bytes)
- sha256: 6c7d877980f70993a765731c36cc9211a242ef76c9a8080c94120febba999928
- imports: ['numpy']
- functions: ['_pmul', '_solve_strict', 'two_step', 'one_step', 'estimator', 'predictor_coeffs']
- smoke (python -I, script dir on sys.path, cwd=scratch): exit 0, about 1s; self-test PASS. Last 30 lines:
~~~
two-step numerators (locked E):
  P    ['1', '0.29939', '0.031791', '0.001323666667', '1.693333333e-05']   max|diff vs documented| = 2.0e-06
  EW1  ['0.6041666667', '-0.2106335133', '0.04578492667', '-0.0063571', '0.00047864']   max|diff vs documented| = 1.5e-06
  EW0  ['0.4166666667', '0.007876906667', '0.003221293333', '1.693333333e-05']   max|diff vs documented| = 7.1e-07
  EWm  ['-0.02083333333', '0.002146606667', '-0.0002435533333']   max|diff vs documented| = 1.9e-07
  EWd  ['-0.125', '0.02914178667', '-0.004929646667', '0.00047864']   max|diff vs documented| = 7.9e-07
  self-test: PASS (documented set is rounded to 6 digits)
one-step (HEM_1) numerators:
  P    ['1', '0.29939', '0.031791', '0.001323666667', '1.693333333e-05']
  EW1  ['0.5', '-0.19990048', '0.04456716', '-0.0063571', '0.00047864']
  EW0  ['0.5', '-0.00070952', '0.004195506667', '1.693333333e-05']
  EWd0 ['0.08333333333', '-0.008586426667', '0.0009742133333']
  EWd1 ['-0.08333333333', '0.02484857333', '-0.00444254', '0.00047864']
  x=0 check: EW1(0)=0.500000 (1/2), EW0(0)=0.500000 (1/2), EWd0(0)=0.083333 (1/12), EWd1(0)=-0.083333 (-1/12)
estimator numerator EW_omega: ['0.1158576267', '-0.01552308', '0.001931493333']   (EW_omega(0)=0.115858, 7/60=0.116667)
variable step omega=0.5: x=0 weights EW1,EW0,EWm,EWd = ['0.574074', '0.500000', '-0.074074', '-0.111111']
variable step omega=2.0: x=0 weights EW1,EW0,EWm,EWd = ['0.629630', '0.375000', '-0.004630', '-0.138889']
expected omega=0.5: 31/54=0.574074, 1/2, -2/27=-0.074074, -1/9=-0.111111 ; omega=2: 17/27=0.629630, 3/8, -1/216=-0.004630, -5/36=-0.138889
predictor: {'NP': {'N_{n-1}': 1.0, 'h*Ndot_n': 2.0}, 'hNdotP': {'N_{n-1}': 2.0, 'N_n': -2.0, 'h*Ndot_n': 3.0}}
~~~

## Re-check 2026-10-15
novelty_calculations.zip unchanged: 17090 bytes, mtime 2026-10-15 14:12, sha256 6481d55a006a5f196b8923dd8e29e4e9809712aa292199a7a8c0a82ff623df41 (predates earlier extraction at 14:35). No c7_degree_family_acoustic.py, c8_L_choice.py, c9_proofs_locus_restart.py, c10_predictor_hem3.py or estimator_numerator.npy in Downloads, loose or zipped.

## novelty_v3 (2026-10-15 ~15:35)
- Source: novelty_calculations (2).zip, 32222 bytes, mtime 15:17, sha256 8ca91b5454589d9a3d3ada851e06867f892c3b2d23a4d7b0446efc11b37b0248 (differs from the earlier zips 6481d55a... and 85287202...). All paths clean. Extracted to inputs/novelty_v3/.
- Present: c7_degree_family_acoustic.py, c8_L_choice.py, c9_proofs_locus_restart.py, c10_predictor_hem3.py, estimator_numerator.npy. Byte-identical to novelty_v2 for all c1-c10, common.py, numerators_exact.npy, estimator_numerator.npy.
- New vs v2: hem_coefficients.py, E3_candidate.npy (630 bytes, pickled object array; not loaded).
- Downloads/hem_coefficients (1).py (15:17, 7731 bytes) sha256 5301c70ac1249fd4e7b887d8b4b59f2c40fb3439e598cb50f59d309c0826ec3e == the copy inside the zip == novelty_v3/hem_coefficients.py. It differs from inputs/novelty/hem_coefficients.py (6c7d8779...). Defines E_DEG3 (line 23) = [1.0, -0.6965676083457748, 0.2143784055638511, -0.032761268057629855].
### novelty_v3/hem_coefficients.py
- sha256: 5301c70ac1249fd4e7b887d8b4b59f2c40fb3439e598cb50f59d309c0826ec3e
- imports: ['numpy']
- functions: ['_pmul', '_solve_strict', 'two_step', 'one_step', 'estimator', 'predictor_coeffs']
- smoke (python -I, cwd=scratch): exit 0, about 1s. Output = the earlier self-test PASS block plus a new final line: degree-3 option numerators P [1,0.303432,0.017811], EW1 [0.604167,-0.214378,0.032761], EW0 [0.416667,0.017811], EWm [-0.020833], EWd [-0.125,0.032761] (x=0 weights 29/48, 5/12, -1/48, -1/8). Full capture: scratchpad x4v3_smoke_hem/out.txt.

## sources_for_lane_20261015 (docs/papers/sources_for_lane_20261015/)
- Source: Downloads/sources_for_lane.zip, 2765319 bytes, mtime 15:17. Paths clean; extracted only, nothing opened or executed.
- Files (bytes): lambert-1.png 434114; lambert-2.png 455965; lambert-3.png 395138; lambert-4.png 421201; lambert-5.png 439810; lambert-6.png 349152; lambert-7.png 219843; cash1981siam.txt 137296; cash1981.txt 10984; enright1974.txt 78175; liniger1970.txt 172315; bct1982.txt 40875; thenery_manikantan_schutz_2024_notes.md 1183

## novelty_v2 (from "novelty_calculations (1).zip", extracted 2026-10-15)

Identical (sha256) to inputs/novelty/: common.py, c1..c6, numerators_exact.npy. No changed files. hem_coefficients.py not in zip. No plan markdown in zip.

| file | sha256 | imports | functions | smoke (exit, time) |
|---|---|---|---|---|
| c7_degree_family_acoustic.py | f6ace5b5ef76f607e86944c1bcd65b29c952aa88d59bc7ef2c8e4e739f9ea8e8 | numpy, math, fractions.Fraction, common | system_general, try_degree, solve_frac, roots | 0, 1s |
| c8_L_choice.py | 5f880f1b1bf13f12acdfb849bc03efb6571f1017d050747700f7429fded53a13 | numpy, math, scipy.integrate.solve_ivp, common, c6_nonlinear_1d | run_L | 0, 545s |
| c9_proofs_locus_restart.py | 7dbcb000141afc948669fa8ca67d121f8e0619b8d310c707a37575cf7b7d3d5d | numpy, math, common, c2_pr_scaling | coeffs, locus_min_re, run_switch | 0, 2s |
| c10_predictor_hem3.py | 79149906aaa694cdc3c34db53d2a082fcbacb6a733384231c5e9bb3d34b15fdc | numpy, math, scipy.linalg.solve, scipy.integrate.solve_ivp, common, c6_nonlinear_1d | newton_count, run_pred | 0, 198s |
| estimator_numerator.npy | 6e0eb45395209ebeb82770d6e9fbc62371c7911028d0d7960bebb40b1a016089 | data | | |

Smoke outputs (full tails): scratchpad novelty_v2_smoke_20261015/*.out. Key lines: c7 deg E=5 feasible/unique, k-step Hermite matches Enright Table 1 (k=1..4); c9 PR theorem pred/meas ratios 0.8-1.05, locus min Re z >= 0 for all z_L; c10 HEM_3 rational numerators infeasible for all 8 patterns (resid >= 2.2e-5).

## bundle_v4 (2026-10-15 ~16:10-16:40)
- Source: Downloads/new_bundle/ (4 files, all mtime 16:05): `novelty_calculations (3).zip` (72958 bytes, sha256 240ff458e258c510e55a85d0617ba46161be33561d13745e40d820e3d5ca999b; 29 members, all paths clean), `hem_coefficients (2).py` (9975 bytes), `HEM_SCHEME_v1_1.md` (22903), `SUM_STABILITY_PROOF.md` (23821).
- Copied to inputs/bundle_v4/: the zip, `zip_novelty_calculations_3/` (extracted), `loose/` (the three loose files; `hem_coefficients (2).py` saved as loose/hem_coefficients_loose.py). Nothing run from the source folder.
- `hem_coefficients (2).py` (sha 6549c37b6f5d97980e126ede87a1a84ce754b08caf5dca99b6f530251802c252) is byte-identical to the zip's hem_coefficients.py and to nothing earlier. Against novelty_v3/hem_coefficients.py (5301c70a...): 154 -> 183 lines; adds E_DEG3_RATIONAL=[1,-11/16,5/24,-1/32], deg3_family(e) closed form, HEM3_Q23 dict, a closed-form self-test line; degree-3 comment rewritten (sum-stable iff e<=-1/48). E_LOCKED and E_DEG3 values unchanged.
- The zip's HEM_SCHEME_v1_1.md and SUM_STABILITY_PROOF.md are byte-identical to the loose ones (sha 758798562c08d5d0..., 9aa65b8caa45694a...).
- Documents copied to inputs/HEM_SCHEME_v1_1_bundle_v4.md and inputs/SUM_STABILITY_PROOF_bundle_v4.md. No PDFs in the bundle, so docs/papers/bundle_v4_20261015/ was not created.

### Classification (sha256 vs inputs/novelty, novelty_v2, novelty_v3, plan/response .md)
- Identical: common.py, c1-c6, c7, c8, c9, c10, numerators_exact.npy, estimator_numerator.npy, E3_candidate.npy.
- Changed: hem_coefficients.py (see above).
- New: exact_hem.py, c11_sumstab_setup.py, c12_sumstab_exact.py, c13_sumstab_univariate.py, c14_deg3_exact.py, c15_sumstab_proof.py, c16_deg3_family.py; pickles c14_E3_exact.pkl, c14_E4_exact.pkl, c14_E5_exact.pkl, c15_certificates.pkl, c17_HEM3_Q23.pkl (not loaded by me; there is no c17 script in the zip); HEM_SCHEME_v1_1.md; SUM_STABILITY_PROOF.md.

### Scripts (sha256 | imports | functions | smoke result)

Smoke runs: python -I, cwd = scratchpad x4v4_smoke_20261015 (pickles and outputs written there; full captures in *.out). Order: hem_coefficients, exact_hem, c11, c14, c12, c13, c15, c16 (c15 reads the c14 pickle that the c14 run produced). No script exceeded 15 min (longest c11, 86 s). Last-30-line tails are in the .out files; key lines:
- hem_coefficients: exit 0, 1 s. Self-test PASS (documented 6-digit set); final line `degree-3 closed form (e=-1/32) vs solver: max diff 7.5e-16 ... PASS`.
- exact_hem: exit 1, 1 s. deg5 block ran, exact identity residuals [0]. The deg3 pass with float E_DEG3 raised `AssertionError: inconsistent system` (solve_exact line 65, via two_step_exact line 109). Likely cause: the 16-digit float E_DEG3 is on the feasible line only to about 4e-15, so the exact rational solve is inconsistent (c14 builds the exact rational E_deg3). Script not modified.
- c11_sumstab_setup: exit 0, 86 s. Min Re s on locus between -5e-17 and +1e-13 for x in [-1e4,0]; random check 0 violations; max|zeta| 0.99902 (deg5), 0.99893 (deg3).
- c14_deg3_exact: exit 0, 1 s. Left null space dim 14, 2 independent conditions, 1-dim affine family; lane E_DEG3 residuals 4.3e-15, -1.7e-15; poles 1.851+-2.705i, 2.841; x=0 weights 29/48, 5/12, -1/48, -1/8.
- c12_sumstab_exact: exit 0, 2 s. K(c,x) of degree (1,9); min K on grid 3.47e-3.
- c13_sumstab_univariate: exit 0, 2 s. `ALL PROVED: True`. FLAG: its numeric line `identity G = M^3 Re s1 Re s2 |s1+conj(s2)|^2 = (1-c)^3 K: max rel. err 37493.47` (2000 random points, relative to |rhs|+1e-300). Possibly a near-zero-rhs artefact; not diagnosed and not reconciled. The proof text uses this identity, so check it before citing.
- c15_sumstab_proof: exit 0, 26 s. `ALL UNIVARIATE INEQUALITIES PROVED: True`; numerics min Re s -2.55e-17, 0 violations, max|zeta| 0.99996.
- c16_deg3_family: exit 0, 2 s. Sign certificate holds for e in [-0.2, -0.0209] on the grid; e=-0.0328 sup|P/E-e^x| 1.19e-2; e=-0.02 fails.

### Documents: 5-line summaries vs plan v2 / Part II / Part III / Response (headings quoted, maths not interpreted)
HEM_SCHEME_v1_1_bundle_v4.md ("# The HEM scheme, v1 (15 October 2026)", 188 lines, "Version 1.1 (15 Oct, 16:20)"):
1. Standalone scheme document, "## 0. The scheme in one paragraph" through "## 10. Pending before lock"; items tagged [UNCHANGED]/[CHANGED]/[NEW]/[OPTIONAL] and [K]/[K→N]/[N]; refers to claims C1-C20 of the plan ledger.
2. New sections: "### 3.3 Variable step [NEW capability]", "## 5. Start [CHANGED]", "## 8. Differences from the base scheme, in one table", "## 9. Where the novelty is, explicitly" (eight items plus an explicit "What is *not* claimed" list).
3. Claims in "## 7. Properties (status as of 15 Oct)": sum-stability "proved for real z_L<=0", complex z_L locked E to 74.88 deg, minimal stable degree 3, feasibility lemma, Enright table for k<=4.
4. Not claimed: a new class of integrators; "exponential integrator" unqualified; A-stability in L for the degree-5 set (A(88.8 deg)); order 4 uniformly in stiffness.
5. Lane tasks in "## 10. Pending before lock": hot bump 200-1000x with E_deg3 + HEM-S start; heater ladder with the new estimator; predictor A/B; multigrid/Chebyshev factor solves; complex-z_L proof for the cubic family; Newton-Krylov iteration counts; WENO fix; per-case grid verdicts.
SUM_STABILITY_PROOF_bundle_v4.md ("# Sum-stability of rHEM$_2$: the analytic proof for real $z_L$, the degree-3 family in closed form, and the feasibility lemma", 173 lines, 15 Oct 16:10):
1. New sections "## 3. Theorem D′ and its proof", "## 4. Theorem D″: the degree-3 family in closed form", "## 5. Feasibility lemma", "## 6. Complex $z_L$"; answers the analysis lane's review of Part III (§§14-21 of X4A_REPORT).
2. New claims: sum-stability for every real z_L<=0 (both denominators); region strictly larger than the half-plane; cubic line E_lambda sum-stable iff lambda<=1/2; recommended e=-1/32; HEM_3 unique cubic Q_{2,3}; Enright k=2 closed form.
3. Withdrawn: "the stability region equals {Re(z_L+z_N)<=0}"; "verified for complex z_L to 85°" for the locked E (true only to about 79°); "Theorem E(ii)" of Part III.
4. "## 7. Replies to the rest of the review": Theorem B sign convention, 71.68 vs 75 decomposition, Theorem E(i) now "for every degree-5 E", Theorem F cites Enright p. 326; solvability sentence removed pending a Newton-Krylov run at |x|~1e3.
5. "## 8. On the launches": multigrid preconditioner runs (1.1 + 0.17 GPU-h) yes; tolerance ladder (33 runs, ~3 GPU-h) yes; hot bump with e=-1/32; the message "ended at 'One more launch condition:'" (condition missing, resend asked); complex-z_L proof for the cubic family not yet written.
No separate plan or response .md is in this bundle.

## bundle_v4 (2026-10-15 ~16:10-16:40)
- Source: Downloads/new_bundle/ (4 files, all mtime 16:05): `novelty_calculations (3).zip` (72958 bytes, sha256 240ff458e258c510e55a85d0617ba46161be33561d13745e40d820e3d5ca999b; 29 members, all paths clean), `hem_coefficients (2).py` (9975 bytes), `HEM_SCHEME_v1_1.md` (22903), `SUM_STABILITY_PROOF.md` (23821).
- Copied to inputs/bundle_v4/: the zip, `zip_novelty_calculations_3/` (extracted), `loose/` (the three loose files; `hem_coefficients (2).py` saved as loose/hem_coefficients_loose.py). Nothing run from the source folder.
- `hem_coefficients (2).py` (sha 6549c37b6f5d97980e126ede87a1a84ce754b08caf5dca99b6f530251802c252) is byte-identical to the zip's hem_coefficients.py and to nothing earlier. Against novelty_v3/hem_coefficients.py (5301c70a...): 154 -> 183 lines; adds E_DEG3_RATIONAL=[1,-11/16,5/24,-1/32], deg3_family(e) closed form, HEM3_Q23 dict, a closed-form self-test line; degree-3 comment rewritten (sum-stable iff e<=-1/48). E_LOCKED and E_DEG3 values unchanged.
- The zip's HEM_SCHEME_v1_1.md and SUM_STABILITY_PROOF.md are byte-identical to the loose ones (sha 758798562c08d5d0..., 9aa65b8caa45694a...).
- Documents copied to inputs/HEM_SCHEME_v1_1_bundle_v4.md and inputs/SUM_STABILITY_PROOF_bundle_v4.md. No PDFs in the bundle, so docs/papers/bundle_v4_20261015/ was not created.

### Classification (sha256 vs inputs/novelty, novelty_v2, novelty_v3, plan/response .md)
- Identical: common.py, c1-c6, c7, c8, c9, c10, numerators_exact.npy, estimator_numerator.npy, E3_candidate.npy.
- Changed: hem_coefficients.py (see above).
- New: exact_hem.py, c11_sumstab_setup.py, c12_sumstab_exact.py, c13_sumstab_univariate.py, c14_deg3_exact.py, c15_sumstab_proof.py, c16_deg3_family.py; pickles c14_E3_exact.pkl, c14_E4_exact.pkl, c14_E5_exact.pkl, c15_certificates.pkl, c17_HEM3_Q23.pkl (not loaded by me; there is no c17 script in the zip); HEM_SCHEME_v1_1.md; SUM_STABILITY_PROOF.md.

### Scripts (sha256 | imports | functions | smoke result)
- hem_coefficients.py | 6549c37b6f5d97980e126ede87a1a84ce754b08caf5dca99b6f530251802c252 | numpy as np; | deg3_family _pmul _solve_strict two_step one_step estimator predictor_coeffs  | hem_coefficients rc=0 secs=1
- exact_hem.py | d2b99d761abeba7a83d13e324d75fcec4dcfc5bee9581a3f99273e40a1bf5187 | fractions;numpy as np;hem_coefficients; | to_fr padd pscale pneg psub pmul pev pder pstr solve_exact strict_numerators two_step_exact  | exact_hem rc=1 secs=1
- c11_sumstab_setup.py | 78b6f054713b243a204543e53ee5b636c44d07321a948cdd087b523d663705db | numpy as np;hem_coefficients; | pev locus_roots amp_roots  | c11_sumstab_setup rc=0 secs=86
- c12_sumstab_exact.py | 48648bf3b4fdb7c216b6c29abd3d1b94cefadf7e68cfc7e210a0fc1f1c4f0045 | fractions;itertools, sys, time;exact_hem;hem_coefficients; | bp_from_x bp_const bp_add bp_neg bp_sub bp_mul bp_scale bp_eval bp_deg bp_coeff_c bp_div_1mc build  | c12_sumstab_exact rc=0 secs=2
- c13_sumstab_univariate.py | 963d7881910b83ff4cbe61f7afdc9d8548d0d0f717b325163bd8c0184fbb6ce3 | fractions;pickle, numpy as np;exact_hem;c12_sumstab_exact;c11_sumstab_setup;hem_coefficients; | sub_neg pdivmod sturm_count prove_positive  | c13_sumstab_univariate rc=0 secs=2
- c14_deg3_exact.py | 193d3807d72f755f6b044574be8d38d40a3f490e8a0f34186aaf4c31c46b150f | fractions;numpy as np;exact_hem;hem_coefficients; | system_matrix left_nullspace  | c14_deg3_exact rc=0 secs=1
- c15_sumstab_proof.py | 18f0552c3869a4002523eb8b9fff230ef8b9f2f711a3034d706114b73055bf93 | fractions;sys, pickle;numpy as np;exact_hem;c12_sumstab_exact;c13_sumstab_univariate;c11_sumstab_setup; | certificate  | c15_sumstab_proof rc=0 secs=26
- c16_deg3_family.py | a86bddd4402cef45be98665818c01a1ba56f9f46817e49bfb59a6813f8a80a52 | fractions;numpy as np, pickle;exact_hem;c12_sumstab_exact;hem_coefficients; | E_of cert_polys neg_t stability_numbers  | c16_deg3_family rc=0 secs=2

Smoke runs: python -I, cwd = scratchpad x4v4_smoke_20261015 (pickles and outputs written there; full captures in *.out). Order: hem_coefficients, exact_hem, c11, c14, c12, c13, c15, c16 (c15 reads the c14 pickle that the c14 run produced). No script exceeded 15 min (longest c11, 86 s). Last-30-line tails are in the .out files; key lines:
- hem_coefficients: exit 0, 1 s. Self-test PASS (documented 6-digit set); final line `degree-3 closed form (e=-1/32) vs solver: max diff 7.5e-16 ... PASS`.
- exact_hem: exit 1, 1 s. deg5 block ran, exact identity residuals [0]. The deg3 pass with float E_DEG3 raised `AssertionError: inconsistent system` (solve_exact line 65, via two_step_exact line 109). Likely cause: the 16-digit float E_DEG3 is on the feasible line only to about 4e-15, so the exact rational solve is inconsistent (c14 builds the exact rational E_deg3). Script not modified.
- c11_sumstab_setup: exit 0, 86 s. Min Re s on locus between -5e-17 and +1e-13 for x in [-1e4,0]; random check 0 violations; max|zeta| 0.99902 (deg5), 0.99893 (deg3).
- c14_deg3_exact: exit 0, 1 s. Left null space dim 14, 2 independent conditions, 1-dim affine family; lane E_DEG3 residuals 4.3e-15, -1.7e-15; poles 1.851+-2.705i, 2.841; x=0 weights 29/48, 5/12, -1/48, -1/8.
- c12_sumstab_exact: exit 0, 2 s. K(c,x) of degree (1,9); min K on grid 3.47e-3.
- c13_sumstab_univariate: exit 0, 2 s. `ALL PROVED: True`. FLAG: its numeric line `identity G = M^3 Re s1 Re s2 |s1+conj(s2)|^2 = (1-c)^3 K: max rel. err 37493.47` (2000 random points, relative to |rhs|+1e-300). Possibly a near-zero-rhs artefact; not diagnosed and not reconciled. The proof text uses this identity, so check it before citing.
- c15_sumstab_proof: exit 0, 26 s. `ALL UNIVARIATE INEQUALITIES PROVED: True`; numerics min Re s -2.55e-17, 0 violations, max|zeta| 0.99996.
- c16_deg3_family: exit 0, 2 s. Sign certificate holds for e in [-0.2, -0.0209] on the grid; e=-0.0328 sup|P/E-e^x| 1.19e-2; e=-0.02 fails.

### Documents: 5-line summaries vs plan v2 / Part II / Part III / Response (headings quoted, maths not interpreted)
HEM_SCHEME_v1_1_bundle_v4.md ("# The HEM scheme, v1 (15 October 2026)", 188 lines, "Version 1.1 (15 Oct, 16:20)"):
1. Standalone scheme document, "## 0. The scheme in one paragraph" through "## 10. Pending before lock"; items tagged [UNCHANGED]/[CHANGED]/[NEW]/[OPTIONAL] and [K]/[K→N]/[N]; refers to claims C1-C20 of the plan ledger.
2. New sections: "### 3.3 Variable step [NEW capability]", "## 5. Start [CHANGED]", "## 8. Differences from the base scheme, in one table", "## 9. Where the novelty is, explicitly" (eight items plus an explicit "What is *not* claimed" list).
3. Claims in "## 7. Properties (status as of 15 Oct)": sum-stability "proved for real z_L<=0", complex z_L locked E to 74.88 deg, minimal stable degree 3, feasibility lemma, Enright table for k<=4.
4. Not claimed: a new class of integrators; "exponential integrator" unqualified; A-stability in L for the degree-5 set (A(88.8 deg)); order 4 uniformly in stiffness.
5. Lane tasks in "## 10. Pending before lock": hot bump 200-1000x with E_deg3 + HEM-S start; heater ladder with the new estimator; predictor A/B; multigrid/Chebyshev factor solves; complex-z_L proof for the cubic family; Newton-Krylov iteration counts; WENO fix; per-case grid verdicts.
SUM_STABILITY_PROOF_bundle_v4.md ("# Sum-stability of rHEM$_2$: the analytic proof for real $z_L$, the degree-3 family in closed form, and the feasibility lemma", 173 lines, 15 Oct 16:10):
1. New sections "## 3. Theorem D′ and its proof", "## 4. Theorem D″: the degree-3 family in closed form", "## 5. Feasibility lemma", "## 6. Complex $z_L$"; answers the analysis lane's review of Part III (§§14-21 of X4A_REPORT).
2. New claims: sum-stability for every real z_L<=0 (both denominators); region strictly larger than the half-plane; cubic line E_lambda sum-stable iff lambda<=1/2; recommended e=-1/32; HEM_3 unique cubic Q_{2,3}; Enright k=2 closed form.
3. Withdrawn: "the stability region equals {Re(z_L+z_N)<=0}"; "verified for complex z_L to 85°" for the locked E (true only to about 79°); "Theorem E(ii)" of Part III.
4. "## 7. Replies to the rest of the review": Theorem B sign convention, 71.68 vs 75 decomposition, Theorem E(i) now "for every degree-5 E", Theorem F cites Enright p. 326; solvability sentence removed pending a Newton-Krylov run at |x|~1e3.
5. "## 8. On the launches": multigrid preconditioner runs (1.1 + 0.17 GPU-h) yes; tolerance ladder (33 runs, ~3 GPU-h) yes; hot bump with e=-1/32; the message "ended at 'One more launch condition:'" (condition missing, resend asked); complex-z_L proof for the cubic family not yet written.
No separate plan or response .md is in this bundle.

## bundle_v5 (Sanaa, 2026-10-15 evening; source C:\Users\mouza\Downloads\new_bundle_v2)
Source listing: HEM_SCHEME_v1_2.md 24646 B; SUM_STABILITY_PROOF (1).md 31660 B; novelty_calculations (3).zip 82624 B (all 2026-10-15 16:32). Zip listed before extraction: 32 entries, 0 absolute/.. paths. Stored in inputs/bundle_v5/{loose,zip_novelty_calculations_3}; zip kept as-is. Pickles present, never loaded.
Comparison vs bundle_v4/earlier (sha256):
- CHANGED HEM_SCHEME_v1_2.md (7b11c423b4cf): 188 -> 189 lines, no headings added/removed; 15 changed lines; version line 1.2 (16:45) added: Theorem D‴, numerics-lane mismatches applied, HEM3 with degree pattern (pattern-dependent minimal degree; Daniel-Moore remark in construction-uniqueness row).
- CHANGED SUM_STABILITY_PROOF.md (9379ac1c843d): 173 -> 200 lines; heading added "## 4b. Theorem D‴: the cubic family for complex z_L (proof)"; "## 6" retitled (locked degree-5 E; cubic settled in 4b); 37 changed lines. Identical to the zip's copy? loose vs zip copy checked by sha (same sizes 31660/24646).
- CHANGED c13_sumstab_univariate.py (4d89ab7bbad0): single division by (1-c), asserts zero remainder, identity now scaled error vs (1-c)^2 K, verdict includes identity.
- CHANGED exact_hem.py (3a74a3c1a831): adds E_DEG3_RATIONAL = Fractions [1,-11/16,5/24,-1/32]; float E_DEG3 attempt caught and reported; deg3 pass uses rational E.
- NEW c18_complex_zL_cubic.py (613ce1a5805a); NEW c19_F_positivity.py (12c64dcbd908).
- IDENTICAL to bundle_v4: all other scripts (common, hem_coefficients, c1-c12, c14-c16), c14/c15/c17 pickles, three .npy.
Smoke runs: python -I -B, cwd scratchpad x4v5_smoke_20261015 (full captures *.out there).
- exact_hem.py: exit 0, 1 s. Prints note that float E_DEG3 is off the feasible line (~4e-15); deg5 and deg3 (e=-1/32, Fraction E) identity residuals all Fraction(0). Self-test PASSES (no script-level assert error, unlike v4 exit 1). Last line: deg3 u=t residual [Fraction(0, 1)].
- c13_sumstab_univariate.py: exit 0, 7 s. Prints "identity  M^3 Re s1 Re s2 |s1+conj(s2)|^2 = (1-c)^2 K(c,x):  max scaled error 2.14e-11  -> PASS" and verdict "ALL PROVED (univariate inequalities AND identity check): True". Confirmed: identity error printed and in verdict.
- c18_complex_zL_cubic.py: exit 0, 7 s. F(y,theta) coefficients exact rationals at e=-1/32; min F on grid -5.9e-18 (rounding at theta~2pi, y~0); random Re s<0: 0 violations of Re x<0 in 20000, min Re x +0.387.
- c19_F_positivity.py: exit 0, 2 s. Delta=u^5 q(u), q>0 by Sturm (0 roots); P, D positive; "F > 0 for all y, theta != 0: [PROVED]" at e=-1/32. Family: PROVED at -1/40, -327613/10000000, -1/24, -1/16, -1/8; not proved by certificate at -1/48, -1/60, -1/96.
Last-30-line tails of each run are in the .out files.
Docs copied as inputs/HEM_SCHEME_v1_2_bundle_v5.md and inputs/SUM_STABILITY_PROOF_bundle_v5.md. Chat note: inputs/NOTE_bundle_v5_chat.md.

## SUM_STABILITY_PROOF_v1b.md (X4A, 2026-10-15)
- Source: C:/Users/mouza/Downloads/SUM_STABILITY_PROOF (1).md, copied as data to inputs/bundle_v5/SUM_STABILITY_PROOF_v1b.md
- sha256: 384de0ce4b3ece9bd51829533f4362f4b6f8187c0bf41f9a254555bdacc2e17e
- Diff vs bundle_v5 zip/loose version (identical to each other): three hunks only (D-double-prime necessity, C-i formula, e=-1/48 sentence). Audited in X4A_REPORT section 24.

## RHEM2_DEPLOY_SPEC rev. 21:10 (Sanaa, 2026-10-15; functional corrections) — copied 2026-10-16 by the Opus code lane (production-form build)
- Source: C:\Users\mouza\Downloads\RHEM2_DEPLOY_SPEC (1).md (263 lines), copied byte-for-byte, read-only, as inputs/RHEM2_DEPLOY_SPEC_rev2110_20261015.md
- sha256: ba3dda800f60bdb996fed6dee7a3bdea5532c49c02bb5b06990da8e88f2a5bd1
- Supersedes for the build inputs/RHEM2_DEPLOY_SPEC.md (sha 38a7bc92..., 15 Oct 20:05; kept). Diff: §0 cost sentence; §3 per-step counts (functional corrections: 3-4 actions, 10-13 solves); §4 step 7 = functional corrections with the local contraction test and Newton-GMRES fallback; §5 rewritten (rho test, rate_1 = max(min(1, crate), rho), one crate per mode); §9(b) closed form + corrected table (stale-cache fix 15 Oct 20:20); §9(c) new solve counts 15.4/13.4/12.3/10.1 and N = 128 row.
- The §A–§G agent spec named in E31 rulings 30–41 is NOT on the laptop; the production build follows this file + rulings 30–41.
