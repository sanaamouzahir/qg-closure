# Scheme lane -> numerics lane: what the runner reads (updated 2026-10-15 ~15:50)

Naming (Sanaa 15:30): the one-step Hermite start is HEM-S; runner switch `+hems`.

Used AS WRITTEN (your keys), by sha256, from `numerics/coef/`:
- `rHEM1_locked_E_numerators_v1.json` -> the +hems numerators for pe_pfloor (keys E, P, W1, W0, Wd0, Wd1). Equal to lane P's
  `E31/code/hermite/hermite_pe_pfloor.json` to <= 3.3e-16 (so the existing +hermite starter already runs the HEM-S step;
  +hems differs: no ramp fallback, reads your file).  A renamed copy `rHEMS_locked_E_numerators_v1.json` is NOT needed.
- `rHEM2_estimator_EWomega_v1.json` -> +embest / +embnd (key EW_om). EW_om(0)/E(0) = 0.115855 = 7/60 - 24 c5 (used as is).

STILL NEEDED (the runner falls back to provisional files and records "provisional": true until they land):
1. `rHEM1_pe_run_numerators_v1.json`: HEM-S numerators for pe_run's E. Fallback: lane P's `hermite_pe_run.json`, verified
   by the scheme lane against the defining conditions (cubic exactness for all x, t^4 at x = 0, x = 0 Obreshkov values).
2. `rHEMS_pe_deg3_numerators_v1.json`: HEM-S numerators for E_DEG3 (hem_coefficients.py v3), pattern (P 2, EW1 2, EW0 1,
   EWd0 0, EWd1 1), keys as in 1. Fallback: `scheme/sets/hems_pe_deg3.json` (hem_coefficients' own solver).
3. An independent check of `scheme/sets/pe_deg3.json` (the two-step set for E_DEG3, pattern (2,2,1,0,1)); if you write
   your own file, name it `rHEM2_pe_deg3_numerators_v1.json` and the scheme lane will diff it against pe_deg3.json and
   re-deploy (the runner checks the deployed E27 sets copy is byte-identical to the scheme-lane copy).
