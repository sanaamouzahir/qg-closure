# blast_g1.667_kappa0.216T1_mu1e-6_T01e-3 / N128_t1.2

| | |
|---|---|
| case | `blast_g1.667_kappa0.216T1_mu1e-6_T01e-3` ([case README](../../README.md)) |
| run | `N128_t1.2`: N = 128^3, end_time 1.2, save_dt 0.05 |
| old lane id | `K1_128` (lane K1 at 128^3) |
| gamma, R | 5/3, 0.6 |
| conductivity | `lambda T: 0.216 * T` |
| viscosity mu | 1e-06 (constant) |
| initial state | T_0 = 1e-3, hot sphere T_s = 1, r0 = 0.08, tanh edge delta = 1/128, rho = 1, p = R T |
| case JSON | `setup/case_K1_128.json` (byte copy of `../N64_t1.2/setup/case_K1_128.json`) |

**Status.** Done 2026-09-26. Deploy: 13 files, sha256 equal on both sides (PROVENANCE c297374).
Jobs: run 24020960 (L40S, 25 min); diagnostics 24020961 (CPU; its compare_centre step failed on float('True'), fixed);
compare_centre 24024102 (after two more fixes: zero-denominator at t = 0, the 1e-6 rounding of snapshot file times);
run.json 24023879; runplots 24023880 (check_plots PASS, videos 2 fps); P2 family 24024507 (22 runs, incl. g1.25 N128).

**Headline.** 10112 steps to t = 1.200139 (64^3: 2511; x4.03). Heat (c_p) binds at every step. First dt 2.119276e-5
(formula 2.1192763e-5). Wall 138.5 ms/step; t_f 44.05 +- 0.26 ms. Limiter counts 0. |E_total_rel| <= 4.3e-13,
|mass_rel| <= 1.2e-13. lambda_diff/lambda_ac (c_v): 122.9 (t=0), min 50.1 (t=0.10), max 117.8 (t=0.50), 81.3 (t=1.2).
128/64 ratio of ratios 1.94-2.12 at every output (2.021 at t = 1.2). max alpha_cv changes x0.97-1.06; centre-8 rho and T
agree within 6% and 0.6%. The stiffness follows the physical grid law. Table: `tables/compare_centre_64_128.csv`.

**Question.** Is K1's stiffness ratio lambda_diff/lambda_ac (c_v) (25-61 at 64^3) physical? Grid law if physical:
the ratio about doubles at 128^3 (lambda_diff ~ dx^-2, lambda_ac ~ dx^-1) and the centre quantities converge.
The same test Q1 and Q10 passed.

**The one change vs N64_t1.2: grid 64^3 -> 128^3.**
- `case_K1_128.json` vs `case_K1_64.json`: `domain/{x,y,z}/cells`, `general/case_name`, `general/save_path`
  (save_path is overridden at runtime by run_pilot.py to `<run>/output`).
- Expected first dt 2.1193e-5 (heat c_p = CFL 0.1 dx^2 / max alpha_cp, max alpha_cp = 0.216 T_max / (rho c_p) = 0.144).
  Acoustic 1.3021e-3; heat c_v 1.2716e-5; ratio (c_v) at t = 0: 122.9.
- Steps: about 4 x 2511 = 10^4 at ~145 ms/step, about 25 min. No restart chain needed (5.5 h wall guard).

**Code (real copies of `../N64_t1.2/code`).** build_case.py, diagnostics.py (gaussian imshow), kappa_law.py,
preflight.py: byte copies. run_pilot.py: hardened L018 guard (abort on dt <= 0, non-finite dt/t, non-finite
reductions). compare_centre.py: the Q1_128 template with kappa(T) from kappa_law.py and a per-output join of both runs'
diagnostics.csv (ratio c_v and its 128/64 ratio, max Mach, min rho, max T, shock radii, energy, limiter counts).
Slurm: `P2_K1_128_run128.slurm` (mit_normal_gpu, l40s, -c 8, 128G, 6 h, --wall-budget-s 19800),
`P2_K1_128_diag.slurm` (CPU diagnostics + compare_centre). Paths relative to SLURM_SUBMIT_DIR with the code/ guard.

**To launch (once the socket is up).** `bash code/deploy.sh` (sha256 both sides), then on ORCD from `<run>/code`:
`mkdir -p ../logs && sbatch P2_K1_128_run128.slurm`; after it: `sbatch P2_K1_128_diag.slurm`; then runplots.
