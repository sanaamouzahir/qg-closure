# DONE — X3 items 3 + 2(b): one constrained Remez refit of P/E (Opus Builder B, 2026-10-15)

Spec: `spec/X3_spec_v1.md` v1.2, §5 and §8.3. All numbers are from `results/remez_report.json`, `results/remez_D.json`
and `results/downstream.json`. Each was re-evaluated on a 10⁶-point check grid down to x = −10⁷, with mpmath (40 digits)
at the alternation points.

## Verdict

| set | sup over (−∞,0] of \|P/E − eˣ\| | alternation | poles | peak \|P/E(iy)\| | A(α) |
|---|---|---|---|---|---|
| (A) pe_pfloor (production) | **1.4694e-4** | 5 extrema, uneven: +2.38e-5, −1.469e-4, +1.469e-4, −6.85e-5, +1.297e-4 at x = −1.92, −5.03, −11.19, −26.12, −117.1 | 1.1128±5.1393i, 3.4495±2.5054i, 4.1570 | 1.127244 at y = 4.5812 | 88.83° |
| (B) Remez, 5 Taylor conditions, no C2 | **3.3936e-5** | 6 equal (spread 8e-10) at x = −1.73, −3.78, −6.81, −12.40, −27.55, −131.7 | 0.0797±4.9923i, 2.4590±2.4715i, 3.1274 | **9.345** at y = 4.989 | 84.08° |
| (C) Remez, 5 Taylor + \|P/E(iy)\| ≤ 1 = **THE refit, pe_x3r** | **2.4796e-4** | 4 equal (spread 1e-11) at x = −3.74, −9.42, −23.46, −117.85, **plus the C2 tangency at y\* = 4.2599** | 1.5596±5.6921i, 3.4833±2.9095i, 4.0385 | **1.000000** (c2 margin −1e-18) | **90°** (A-stable) |
| (D0) 4 Taylor conditions, no C2 (diagnostic only; P/E order 3) | **2.1046e-5** | 7 equal (n + 1 for n = 6) at x = −1.06, −2.45, −4.37, −7.36, −12.97, −28.23, −133.3 | **−0.3541±4.9175i (LEFT half plane)**, 2.0793±2.4178i, 2.7680 | 1.784 at y = 4.847 | 80.95° |
| (D1) 4 Taylor + C2 (diagnostic only; SLSQP on a grid, not KKT-polished) | 2.4796e-4 from the (C) start (the free x⁴ coefficient stays 0); 2.088e-4 from the (B) and (D0) starts but with a pole pair in Re < 0 (violates C1: rejected) | 4 + tangency | as (C) | 1.000000 | 90° |

- **The lead's 1.134e-4 is beaten by (B) = 3.394e-5**, which is 4.33× better than pe_pfloor. (B) is the true Chebyshev
  optimum of the 5-parameter problem: 6 equal alternating extrema (n + 1 for n = 5) and KKT residual 0. It is the same
  point from pe_pfloor and from E27's best "cc r" start. The "c rrr" and "rrrrr" starts gave singular Newton systems,
  because those pole layouts have no 6-point alternation. The lead's 1.134e-4 had only 4 equal extrema, so it was a
  local Nelder–Mead stall.
- **What the fifth Taylor condition costs (D).** Without C2 it costs 1.61× (D0 2.10e-5 vs B 3.39e-5). D0 is not even
  admissible: it puts a pole pair in the left half plane. With C2 and poles kept in Re > 0, dropping the fifth condition
  gave **no improvement found** (D1 = 2.4796e-4). That rests on an unpolished SLSQP grid search from three starts, so it
  is a search outcome, not a proven optimum. It suggests that the accuracy loss comes from C2, not from the fifth Taylor
  condition. (D) is diagnostic only: never written as a runner set, never queued,
  and the scheme order is unchanged.
- **The C2 price is large.** The A-stable optimum (C) has sup error 2.480e-4. That is **1.69× WORSE than pe_pfloor**
  (gain (A)/(C) = 0.593) and 7.3× worse than (B).
  - Accuracy and |P/E(iy)| ≤ 1 pull against each other. (B) reaches its accuracy by putting a pole pair at Re p = 0.08,
    almost on the imaginary axis, so |R(iy)| = 9.3.
  - With 5 Taylor conditions, |R(iy)|² = 1 + y⁶·q(y²)/|E(iy)|². C2 forces q ≤ 0 on w ≥ 0. At (C) it is active as an
    interior tangency at y\* = 4.26, not at y = 0.
- **The spec-§1.2 rule is met: the refit is NOT worth a locking change on accuracy grounds.** (C) is not ≥ 1.2× better
  than pe_pfloor; it is 1.69× worse.
  - Its only merit is A-stability: A(α) goes from 88.83° to 90°, and peak |R(iy)| from 1.127 to 1.
  - Item 2a will show whether any Δtλ of the heater operator reaches the band where pe_pfloor's |R| exceeds 1.
- **Optimality of (C).** The constrained optimum is DEGENERATE: 4 alternation points + 1 tangency = 5 active conditions
  for 6 unknowns.
  - Certified by a KKT point with all multipliers positive: λ = 0.149, 0.369, 0.354, 0.127 and μ_C2 = 0.0114. The
    normalised KKT residual is 8.6e-10.
  - It was found from 7 independent starts (pe_pfloor; random "cc r", "c rrr" and "rrrrr" layouts). All converged to
    2.4796438709e-4 with the same poles. The other 7 starts stalled in SLSQP far away (sup ≥ 3e-2) and are listed in the
    report.
  - The plain 5-point + C2 Newton is singular at this point, which is why `kkt_newton` solves the full KKT system.
- consistency check: (A) is reproduced by the same pipeline before any fit. sup 1.46940e-4, the 5 extrema, peak
  1.127244 at 4.5812 and A(α) 88.83° all match the lead's §1 table (independent script `checks/verify_numbers.py`).
  (B) satisfies the Chebyshev equioscillation characterisation independently of the optimiser: 6 equal alternating
  extrema, verified in mpmath. (C)'s |R(iy)| ≤ 1 holds both algebraically (c2 margin −1e-18) and on the dense
  1.1·10⁶-point y scan (max 1 + 2e-16).

## What changes downstream (E, p_j, e_est) — `x3_downstream.py`, `results/downstream.json`

- **E and P.** New E coefficients are in `sets/pe_x3r.json`. P = trunc₄(E·eˣ) holds to 9e-18 (mpmath). The numerators are
  rebuilt by `o1_design.poly_exact_set`: residual 2.3e-16, rank 24, identical to the stored ones. The x → 0 weights are
  29/48, 5/12, −1/48, −1/8 (max deviation 5e-17). D₀..D₃ sup ≤ 9e-16, so cubic exactness is kept.
  - The weight errors grow with R_P (`sup_summary`): R₀..R₃ = 7.2e-5, 9.6e-5, 6.9e-5, 3.9e-5, against pe_pfloor's
    3.0e-5, 3.7e-5, 2.3e-5, 1.7e-5.
- **The p_j shifts.** Poles move from {4.1570, 1.1128±5.1393i, 3.4495±2.5054i} to {4.0385, 1.5596±5.6921i,
  3.4833±2.9095i}.
  - `o1_gpu.make_mheat_r2` reads the poles from the set json, so the 6c factors (I − Δt L/p_j) follow with no code
    change.
  - Hardest factor: the smallest |p| goes 4.157 → 4.039, so CG iterations change by about √(4.157/4.039) = 1.015×
    (no change).
  - Complex-factor conditioning improves: min Re p/|p| goes 0.212 → 0.264.
- **e_est needs no change.** The coded e_est = ‖(7/1440)·Δt·D₄‖ uses neither E nor the weights.
  - 7/1440 is the x = 0 Hermite remainder. Every polynomial-exact set shares the x → 0 weights, so the true defect on
    u = s⁵ (N quartic, exactly the data D₄ measures) is |D₅(0)| = 7/12 = (7/1440)·120 for both sets. This was checked
    numerically for both: 0.583333.
  - At stiff x the true defect shrinks; e_est does not. D₅(x)/D₅(0) for pe_pfloor → pe_x3r:
    - −1: 0.746 → 0.746
    - −10: 0.0943 → 0.0944
    - −150: 5.97e-4 → 5.98e-4
    - −2000: 3.44e-6 → 3.45e-6
  - So e_est overestimates stiff modes by 1/that ratio, and the refit leaves this calibration unchanged to 3 digits.
  - e_est cannot see the homogeneous error R_P = P/E − eˣ. R_P rises from sup 1.47e-4 to 2.48e-4 under the refit.

## Files (new unless stated)

- `code/item23_refit/x3_remez.py`
  - C2 algebra: `Qpoly`, `c2_parts`, `c2_margin`, `c2_eq`, `dc2_eq` (lines 98–157).
  - Remez: `newton`, `pick`, `remez` (287–342).
  - Constrained solver: `kkt_residual`, `kkt_newton`, `sq_constrained`, `active_form`, `constrained_polish` (344–503).
  - `unit_checks` (516–606) and `main` (619–).
- `code/item23_refit/x3_remez_d.py`: deliverable (D), diagnostic only, never a set or a queue.
- `code/item23_refit/x3_downstream.py`: E / p_j / e_est consequences.
- `code/item23_refit/x3r_switch.py`: `select()` (refuses +perun and the Hermite starters) and `prechecks()` (C2 scan;
  cubic exactness through the PRODUCTION `e8_formulas` F8/Lhs8 with W swapped and restored).
- `code/item23_refit/sets/pe_x3r.json` (THE refit) and `pe_x3r0.json` ((B), diagnostic only, `queue: false`).
- ADDED file `E27_order4_recovery/results/O1/sets/pe_x3r.json`: byte copy, LF line endings, sha256 769b7a79…4a37. The switch asserts the
  deployed copy equals the lane copy. Justification: one directory of sets, so `O.install_set` / `load_set` /
  `taylor_checks` / `make_mheat_r2` need no change.
- EDITED `E31_lock_scheme/code/e31_run.py`, token lines only:
  - line 2657: `"x3r"` added to the allowed-option set;
  - lines 2690–2693: install call right after the `setname` line:
    `if "x3r" in opts: sys.path.append(<X3 item23 dir>); import x3r_switch as X3R; setname = X3R.select(opts, setname, starter, sets_dir=O.SETS)`.
  - The rest of the diff in that file is Builder A's (item 1 / 4 tokens), not mine.
- `code/item23_refit/check_off_static_x3r.py` (static off-identity) and `queue_R_x3_refit.txt`.

## Checks (commands from `code/item23_refit/`)

1. `python x3_remez.py` → `results_run.log`, `results/remez_report.json`. Unit checks:
   - U1 pipeline: pe_pfloor numbers reproduced (above).
   - U2 C2 algebra: Q(w) in float64 vs direct |P|² − |E|² in 40-digit mpmath, max rel diff 3.4e-12 (relative to |E(iy)|²;
     the y¹⁰ terms cancel). Q₀ = Q₁ = Q₂ = 0 to 1e-15.
   - U3 derivatives: derr vs FD 1.6e-10; d c2 by complex step vs FD 7.6e-9.
   - U4 known answer: the exchange code on the Chebyshev problem (best deg-4 approx of x⁵ on [−1,1]) gives
     0.062499999989 vs 2⁻⁴.
   - Acceptance on (C): Taylor residual 9.3e-18 ≤ 1e-15; poly-exact residual 2.3e-16 ≤ 1e-14; x = 0 weights exact to
     1e-15; dense max|R(iy)| ≤ 1 + 1e-12; all poles in Re > 0 (min 1.56); KKT residual ≤ 1e-8.
2. `python x3_downstream.py` → D₅(0) = 7/12 for both sets (assert).
3. `python x3_remez_d.py` → `results/remez_D.json` / `remez_D.log` (table rows D0, D1).
4. `python check_off_static_x3r.py` → `results/off_static_x3r.log`: **STATIC OFF CHECK x3r PASS** (10 ids).
   - The 5 OFF ids (`OURS|H1_128|x1000|ext+e36`, `x50|base+e36`, `OURS|TGVm_64|x10|base+e36`, the identity cell,
     `+perun`) each reach the setup stub before jax with: x3r_switch NOT imported, jax not imported, and
     O.make_mheat_r2 / O.install_set / F.E1Rule / F.E1Rule.shat / Y19.make_cond_nl unchanged (`is`).
   - The 3 ON ids import x3r_switch and pass its prechecks (set sha equal; max|R(iy)| = 1 + 2e-16; cubic exactness
     through the production e8_formulas 2.8e-16), with nothing replaced.
   - `+x3r+perun` and `+x3r+hermite` are refused.
   - The precheck's cubic-exactness metric is the implied u_{n+1} error (residual / dG/du). The raw |G| carries Horner
     round-off ~ eps·|x|⁵·c₅: 1.4e-10 relative at x = −1000 for pe_x3r, 3.2e-11 for pe_run. Negative control:
     pe_x3r0 is refused by the C2 precheck.
   - `git diff E31_lock_scheme/code/e31_run.py`: my hunks are the 2 token edits only (+5 lines).
5. `py_compile` passes for: x3_remez.py, x3_remez_d.py, x3_downstream.py, x3r_switch.py, check_off_static_x3r.py,
   e31_run.py.

RAM: every check peaked under 0.4 GB. Disclosure: the first Remez runs were started at 1.9–2.2 GB free, below the
2.5 GB start rule (each < 0.3 GB peak). All later checks were gated on > 2.5 GB free.

## Queue

`code/item23_refit/queue_R_x3_refit.txt`:
- identity cell `SMOKE|TGVm_64|x10|n33` (lead registry);
- `ONE|H1_128|x10|ts100+e36` and `ts100+e36+x3r`, `ONE|H1_128|x90|ts100+e36` and `ts100+e36+x3r` (revision 1; the queue file is authoritative);
- `OURS|TGVm_64|x10|base+e36+x3r`;
- `OURS|H1_128|x1000|ext+e36+x3r`, `x2600|ext+e36+x3r`, `x50|base+e36+x3r`.

Est. ~0.4 L40S GPU-h from the recorded walls (410 + 187 + 317 s, plus the TGV and ONE cells). No new JAX code path:
+x3r swaps coefficients through the existing `install_set`, so no GPU self-check entry is needed. The in-process numpy
prechecks run at select time. **NOT for launch until Sanaa rules.** On accuracy alone it should not be launched; it is an
A-stability arm only.

## Revision 1 (answers REVISE.md, 2026-10-15)

1. **Identity id.** The queue head is now `SMOKE|TGVm_64|x10|n33` (X3 registry). The static check list uses n33 too.
2. **ONE comparator: option (a), confirmed legal.** `one_step` → `step_setup` (e31_run.py:630–652) applies the E36 class
   and item drops whenever `+e36` is in the id. The opts parser accepts `ONE|...|ts100+e36` (H1_128 is not in
   `E36_WENO`, so the reconstruction rule holds). The queue now has base and switch pairs:
   - `ONE|H1_128|x10|ts100+e36`, `ONE|H1_128|x10|ts100+e36+x3r`;
   - `ONE|H1_128|x90|ts100+e36`, `ONE|H1_128|x90|ts100+e36+x3r`.
   - The static check gained `ONE|H1_128|x10|ts100+e36` (off) and `ONE|H1_128|x90|ts100+e36+x3r` (on). Re-run: **STATIC OFF CHECK x3r PASS, 12/12 ids** (`results/off_static_x3r.log`).
   - Est. now ~0.5 GPU-h.
3. **Queue header.** It now carries:
   - the L017 deploy note: the X3 item23 dir and the E27 set copy deployed git-anchored with sha stamps, the LF sha256
     of pe_x3r.json, and `x3r_switch.select` asserting byte equality;
   - the runner token lines;
   - the launch form in item 4's style (`sbatch -J e31_X3r ... E31_QUEUE=queue_R_x3_refit.txt ... e31_job.slurm`);
   - why no GPU self-check entry is needed.
4. **D1 wording.** The verdict bullet now says "no improvement found", from an unpolished SLSQP grid search. It is not
   presented as a result.
5. **Spec §8.1 (laptop JAX).** The +x3r path has no JAX code: `x3r_switch` is numpy and the production `e8_formulas` is
   backend-agnostic. So item 23 has no local JAX re-check. Its runner-level identity is the lead's single CPU identity
   run.
