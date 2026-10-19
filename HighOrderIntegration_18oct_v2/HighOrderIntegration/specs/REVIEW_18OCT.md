# External review of 18 Oct — claims, verdicts, consequences

| § | claim | verdict | consequence in this package |
|---|---|---|---|
| 1 | exact to degree 4 for all x, degree 5 only at x = 0 | correct (R_5 = -3/10 x, R_6 = 17/10 + x/10, exact arithmetic) | tests/test_coefficients.py; wording "classical order 5, strict order 4" everywhere; per-M order study is a work package |
| 2 | alpha = h^5 N^(5)/120, estimate = 18/17 of the leading error at L=0, "bound" needs justification | correct | docs corrected (DECISIONS.md); implementation unchanged (calibration); e_bound bounds the embedded estimate for real spectra only |
| 3 | L-refresh statements conflict; which equation is solved | correct | the one algorithm is stated in DECISIONS.md and in integrators/sanaa/rhem3.py; order argument under refresh = work package |
| 4 | stop rule: q/(1-q), previous-step estimate | fair | guarantee is <= theta/(1-q) e_prev; tight-solve vs production comparison for SANAA-5 on all settings = work package |
| 5 | stability scan domain unstated; sup is 1 | correct, and the old certificate was wrong beyond that | corrected scan: theory/stability_scan_hem3.py, tests/test_stability.py (pocket up to x ≈ -1.8 when Re s > 0) |
| 6 | 9.3 solves per step | misread: ML replaces the predictor and estimator actions; 3.443 = 3 × 1.098 + 3/61 + 6/61 | counters reconstruction in results/legacy_18oct/ml/ML_RESULTS.md |
| 7 | validation leak; steep Burgers extrapolates; "on-policy" | all correct | splits.py + leak_audit.py; clean retrain (results unchanged within 1 %); wording withdrawn |
| 8 | families support a focused claim | agreed | the new ensemble (F1-F6, T0-T7) is the answer |
| 9 | novelty overstated | agreed | literature review = work package |
