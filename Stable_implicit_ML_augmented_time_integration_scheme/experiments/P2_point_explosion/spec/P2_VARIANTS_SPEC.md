# P2 variant lanes (2026-09-24) — exploratory set around the C3 baseline

> **Layout note (restructure 2026-09-25).** This spec was written for the old lane layout. Lane folders such as
> `experiments/P2_point_explosion/<lane>/` and `results_<N>/`, `snapshots_npy/`, `diagnostics/`, `logs/` inside them are old paths
> (old path, pre-2026-09-25). Each lane is now a run `experiments/P2_point_explosion/cases/<case>/runs/<run>/` with `code/`
> (scripts), `setup/` (case and numerical JSONs, run_meta), `output/` (JAX-Fluids h5), `snapshots/`, `tables/`, `plots/`,
> `logs/`, `preflight/`; see [`../README.md`](../README.md) for the lane -> case/run index and `PATH_MAP.md` at the
> project root for every moved file. The E1 wrapper is now `experiments/E1_ad_rung_cost/code/e1_wrapper.py`.

Purpose: many cases with different physics / limits, to choose the study case later. No interpretation in lane reports.
BASELINE = lane C3_mu1em6 (folder experiments/P2_point_explosion/C3_mu1em6/, completed): gamma = 5/3, R = 0.6, kappa = 0.216*T^3,
mu = 1e-6, rho = 1, T_s = 1, T_0 = 1e-3, r0 = 0.08, delta = 1/128, p = 0.6*T, 64^3, t_end = 1.2, save_dt = 0.05, TGV numerics,
positivity NASA + interpolation limiter, logging is_positivity true / is_only_last_stage false. Read its README for the baseline
numbers; every lane report places its tables NEXT TO the baseline values line by line.
Everything not listed under a lane is identical to the baseline. Each lane: own folder experiments/P2_point_explosion/<lane>/,
real copies of the baseline code, only the listed parameters changed (grep and parameterize any hard-coded literal that the
change touches), README.md with the change + reason + expected numbers + job ids, PROVENANCE path-scoped, deploy with sha256
both sides, CPU pre-flight at 32^3 (IC, first dt vs formula for all limits with c_p and c_v, 20 finite steps, conservation incl.
background, limiter counts; the E1-wrapper check is NOT required in variant lanes), then the GPU run, then §8 diagnostics of
P2_SPEC.md. Expected numbers below use CFL 0.5 INCLUDED, dx = 1/64 (dx^2 = 2.441e-4), c_s = 1, acoustic dt = 2.60e-3.
Heat limit (their routine): dt = 0.05*dx^2/alpha_cp, alpha_cp = kappa(T)/(rho*c_p), c_p = gamma*R/(gamma-1).

| lane | change | expected first dt (binds) | lambda_diff/lambda_ac (c_v) at t=0 | what it tests |
|---|---|---|---|---|
| C30 | kappa = 2.16*T**3 (beta = 30) | 8.48e-6 (heat, x307 over acoustic) | 614 | conduction-dominated blast (RMTV-like): thermal wave vs shock; persistence at 10x kappa0 |
| K1 | kappa = 0.216*T (exponent 1) | 8.48e-5 (heat) | 61.4 | weaker T-sensitivity -> slower decay of the stiffness |
| K1_30 | kappa = 2.16*T | 8.48e-6 (heat) | 614 | strong + slow-decaying: persistence candidate |
| K0 | kappa = 0.216 (constant, CUSTOM value 0.216 as a float, or "lambda T: 0.216 + 0.0*T") | 8.48e-5 (heat) | 61.4 | alpha ∝ 1/rho: stiffness GROWS as the core empties; dt may collapse (max alpha ~ 0.216/(0.014*0.9) = 17 -> dt ~ 7e-7) — if so, let it run within 4 h; partial outputs (every 0.05) + the dt history ARE the deliverable; report how far it got |
| C3_128 | grid 128^3 (case_C3_128.json exists in the baseline folder) | 2.12e-5 (heat); acoustic 1.30e-3 | 123 (= 2x baseline: ratio ∝ 1/dx) | the grid law; heat-bound for longer; ~4x the baseline steps at ~140 ms/step; --mem=128G -t 06:00:00 |
| C3_long | t_end = 2.5 (shock reaches the faces at ~2.8; stop before) | 8.48e-5 | 61.4 | late-time ratio and limits; ~600 steps |
| C3_g125_b3 | gamma = 1.25, R = 0.8, c_v = 3.2, c_p = 4.0, p = 0.8*T, kappa0 = 3*r0*c_v = 0.768 (beta = 3 held) | 6.36e-5 (heat) | 61.4 (by construction) | low gamma at equal beta — pairs with lane C3_g125 (kappa0 held) |
| C3_T0 | T_0 = 1e-4 (IC lambda: 1.0e-4 + 0.9999*0.5*(1 - tanh(...)); p_0 = 6e-5, still >> limiter eps 1e-10) | 8.48e-5 (heat) | 61.4 | colder ambient: shock Mach x3.2 (c_0 = 0.01), stronger rarefaction; limiter behaviour |

Rules: exactly as P2_SPEC.md §10 (socket probe-then-stop; no JAX on the login node; files only via deploy.sh; commit ONLY your lane
folder on e1-land, push e1-land:main fast-forward as SEPARATE plain commands, pull --rebase on rejection; never modify JAX-Fluids
or other lanes' folders; report only results). GPU: -p mit_normal_gpu --gres=gpu:l40s:1 -c 8 --mem=64G -t 04:00:00 (C3_128: 128G,
06:00:00). The per-user cap is 2 GPUs: expect queueing. At most ONE sub-agent per lane.
Interim message to "main" at launch (job id, node, first dt vs expected, ETA); final report per the baseline README's tables.
