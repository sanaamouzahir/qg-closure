# DONE item 4: E1 tolerance sweep on the strong-heater ladder (Builder A, spec v1.2 §3 and §8.2)

## What was built
- Two runner tokens: `+e1f001` (E1 factor 0.01) and `+e1f0001` (factor 0.001). They run the existing X1 code
  (`x1_run.install_variant('e1f0p01' / 'e1f0p001')`), which scales s_hat by 0.1/F inside `E1Rule.shat`. The token
  only adds a parsed factor. There is no new method code.
- One combined launch queue (§8.2): `queue_R_x3_e1sweep.txt`. It holds the full h1order queue (F = 1 and 0.3, same
  order, header copied verbatim) plus F = 0.01 and 0.001 on the same rungs, including ×90 and ×450. The identity cell
  appears once, at the head, with the fresh id `SMOKE|TGVm_64|x10|n32`. It supersedes
  `E31/code/queue_R_wins_h1order.txt` for launch. That file is not edited.
- `order_fit.py` fits the observed order per F and per window group. It gives pair orders at the largest common
  checkpoint and a least-squares slope at the largest checkpoint common to all rungs. Per cell it reports the clause
  histogram, passes per step and the fraction of steps accepted by E1. A cell with less than 90 % E1 acceptances is
  listed as not measuring F and is left out of the fits. NaN-safe (L016).
- `x3_eest_calib.py`: calibration of e_est against the true local error, as a function of x (mpmath, 50 digits).

## Files, functions and lines
- `E31/code/e31_run.py:2600` `WINS_ARMS` gets the two tokens. Lines 2601, 2649-2653, 2777-2785 and 2849-2850 belong to
  item 1 (X3_ARMS). `git diff` also shows Builder B's `x3r` lines (2657, 2690-2693). Those are not mine.
- `E31/code/WINS/wins_arms.py:21-22` (ARMS) and `:52` (E1_ARMS) get the two tokens. Nothing else changed.
- New files: `code/item4_e1sweep/x3_eest_calib.py` (`one` :55, `main` :83), `order_fit.py` (`parse_name` :27,
  `cell` :47, `fit` :62, `main` :90), `test_tokens.py`, `queue_R_x3_e1sweep.txt` (33 ids).

## Checks (commands run from `code/item4_e1sweep/`; logs in `out/`)
1. `python test_tokens.py`: **PASS** (`out/test_tokens.log`).
   - `split_opts` accepts `+e1f001` and `+e1f0001`.
   - It refuses `e1f001+e1f0001`, `e1f1+e1f001`, `e1f03+e1f0001` and repeated tokens.
   - `install_variant` on a stub E1Rule gives fac 0.01, 0.001, 0.3 and 1.0. s_hat is scaled by 0.1/F exactly
     (relative difference 1e-15).
   - consistency check: the existing tokens `+e1f03` and `+e1f1` go through the same stub and give the factors already
     recorded on GPU (0.3 and 1).
2. Off identity, static (§0.7 (i)): `python ../item1_heatpc/check_off_static.py` gives **PASS** on all 13 ids
   (`../item1_heatpc/out/off_static.log`).
   - Ids without a token: `wins_arms` and `x3_heatpc` are not imported, jax is not imported, and `O.make_mheat_r2`,
     `O.install_set`, `F.E1Rule`, `F.E1Rule.shat` and `Y19.make_cond_nl` are unchanged (`is`). e6_core (C.Kernels) is
     not imported before setup_process, so it cannot have changed.
   - Ids with `+e1f001` or `+e1f0001`: `wins_arms` is imported and parsing reaches setup_process.
   - Pairs of E1 tokens are refused.
   - `py_compile` passes on every touched file. `git diff` on the existing files shows only token lines.
   - All 33 queue ids reach the setup stub through the real `run_entry` parse path (side effects stubbed).
   - consistency check: the positive controls do import the modules. So the off result is not a stub that sees
     nothing.
3. `python x3_eest_calib.py` (`out/eest_calib.json`, `out/eest_calib.log`):
   - |r(0)| = 1 to 2e-16. r(0) = −1 because err = u_scheme − u_exact = −e_est. E1 uses |e|, so the sign is harmless.
   - Both D4 forms (steps ≥ 2, and step 1) reproduce dt⁴N⁽⁴⁾ = 24 a₄ to 1e-16 on 3 quartics.
   - r(x) does not depend on the quartic's lower-degree part (≤ 1.3e-11 for |x| ≥ 0.1). This is the cubic exactness of
     the family.
   - consistency check: at |x| < 0.1 the lower-term dependence grows like 5e-14/x². That matches the float64
     coefficients satisfying E·D_J = 0 only to the set file's 1.6e-16 residual, amplified by the particular solution's
     1/x^k coefficients. It is a coefficient-rounding effect, not a scheme property.
4. `python order_fit.py` on the recorded entries (`out/order_fit.log`):
   - F = 0.1, base window: pair orders 0.979, 1.003, 1.019 and 0.998; least-squares slope 1.001 at unit 9000.
   - F = 0.3 and F = 1 (×90 and ×450 only): 0.998.
   - F = 0.1, ext window: ×1000, ×1500 and ×3000 have less than 90 % E1 acceptances. For example ×1000 has 10 E1 and
     2 S0_rel1e-6 out of 12 steps, so it does not measure F. ×2250 and ×2600 share no checkpoint.
   - consistency check: the base pair orders equal the h1order header values (0.98, 1.00, 1.02, 1.00), computed
     independently by the judge.

## Findings (scalar calibration; one line each)
- Forced part: e_est overestimates the true forced local error on stiff modes by 1/|r(x)|. The overestimate is
  1.7× at x = −1, 10× at −5, 48× at −10, 3.0e4 at −100, 2.9e7 at −1000 and 2.3e8 at −2000. The scheme damps the forced
  error there, but D4 is x-blind.
- Homogeneous part: R_P = P/E − eˣ is invisible to e_est. It is 6.4e-6 at x = −1, −1.47e-4 at −5, 1.27e-4 at −100
  and 1.7e-5 at −2000.
- So on stiff, heater-like modes, e_est is too large for the forced error and blind to the homogeneous one.
- consistency check: the recorded heater steps accept with s_hat/e_est between 4e-5 and 0.025 (medians per rung),
  far below F = 0.1. That fits an e_est inflated by stiff modes: E1 is not binding there, as the judge found.

## Queue and cost
- Queue: `code/item4_e1sweep/queue_R_x3_e1sweep.txt`, lane R. Prepared, **not launched**. The launch form is in its
  header.
- Est. GPU-h for the new cells:
  - Start from the recorded F = 0.1 wall of each rung. Add the extra passes needed: per step,
    ceil(log(q/F)/log(1/ρ_step)), capped at 10. Here q is the recorded s_hat/e_est at acceptance and ρ_step is the
    step's worst contraction. Each extra pass costs the measured wall per pass of that rung.
  - F = 0.01: 1.40 GPU-h (wall multipliers 1.00 to 1.41).
  - F = 0.001: 1.60 GPU-h (multipliers 1.00 to 1.64).
  - Total about 3.0 GPU-h, plus about 2.3 GPU-h for the h1order cells if none of them has run.
  - Why this multiplier: E1 is the clause that ends most steps (q < F already, at 0.1). Tightening F adds only the
    passes needed to push s_hat below F·e_est. Each pass reduces s_hat by about ρ.
- Expected confound (§3.1): at F = 0.001 the fail-safe S0_rel1e-6 may accept first on some steps. `order_fit.py`
  reports that per cell and drops cells below 90 % E1.
