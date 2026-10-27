# E15 analysis findings (laptop only; fetched copies of 2026-10-08 20:48–20:55 EDT)

Status of this file: T1, T2, T3, T5, Unreconciled and lessons check complete. Report draft: E15_report_draft.md.

Data: `<SCRATCH>/sup/f2/E15_final_config_validation/results/` (entries, steps, plans), `<SCRATCH>/sup/f2/E15_tables.md`,
E12 entries `experiments/E12_cheap_variant_decisive/results_orcd_20261008/`. Helper scripts and their raw outputs:
`<SCRATCH>/sup/out/code/` (t1_lock.py/.out, t1_runA.py → `../E15_T1_runA_steps.md`, t1_consist.py/.out,
t1_scaling.py/.out, t1d_300.py/.out). The previous agent's T1 scripts were checked line by line against the code
(below) and reused.

Population for every number in T1: every step of the named cell (10 lockstep steps for Run D; every new-scheme step of
the march for Run A). No filtering. Error norm: scheme norm (per-field RMS over every cell / max|u_ref,field|, then RMS
over the 5 fields; no mask).

## T1. E1 together with reuse item 2 (weak heater 128³, Δx = 1/128, h_RK3 = 2.30968e-5, heat-limited)

### How the pass kinds were identified (checked against the code)
- `e10_reuse.StepR.run` (lines 465–531): after each inner solve, the true G (2 f) is evaluated and counted only if
  item 2 is off, or the linear residual meets `thr = max(rule.rel·g0, fac·floor)`. Otherwise the next right side is the
  linear residual `r = rlin` ("linear" pass). The stop rule's `update()` is called only at counted true-G evaluations.
- `e15_gpu.E1Rule.rel` returns 1e300 when the E1 test on the update norms passes with the last estimate. That forces
  the counted true G at that pass. `E1Rule.update` logs one `e1_log` entry per counted true-G pass, with
  `pass = len(d_per_pass)` at that moment.
- So: the passes listed in `e1_log` (pass > 0) are the true-G passes. The right side of pass k > 1 is the true G if pass
  k−1 is in that list, else the linear residual of pass k−1. Pass 1 uses G0 (item-5 extrapolated slope after step 1).
  This is what t1_lock.py / t1_runA.py do. Confirmed.
- "True contraction per pass" = ‖G(u_k)‖/‖G(u_{k−1})‖ from StepR's uncounted diagnostic true-G evaluations
  (`contraction_per_pass`). It is a diagnostic, not seen by the rule.

### T1a. Per-step records, Run D (lockstep, 10 steps per cell)
Full per-step tables: `code/t1_lock.out`. Summary per cell (every step listed there):

| cell | passes | right side per pass | d_k (pass 1, 2, 3) | ρ at the E1 stop | true contraction of the last pass | ŝ at stop | 0.1·e_raw at stop | true ‖G‖/‖G0‖ accepted | answer ratio ‖u−u_tight‖/one-step error |
|---|---|---|---|---|---|---|---|---|---|
| 20 h_RK3 = 4.619e-4, arm a (item 2 on) | 2 every step | G0, linear | 1.5e-6, 6.5–7.1e-9 | 0.0044–0.0047 | 0.86–0.94 | 2.8–3.4e-11 | 6.8e-10–1.5e-9 | 2.2e-3–4.5e-3 | 0.17 (step 1); 2.6–7.1 (steps 2–10) |
| 20 h_RK3, arm c (item 2 off) | 2 (step 1), 3 | G0, true, true | 1.5e-6, 0.85–1.3e-7, 2.7–9.2e-10 | 0.0024–0.008 (pass 3); 0.006 (step 1) | 0.0036–0.03 | 6.4e-13–5.3e-11 | 6.7e-10–1.5e-9 | 7.8e-8–4.6e-7 (step 1: 2.1e-5) | 8.9e-5–2.1e-3 |
| 90 h_RK3 = 2.0787e-3, arm a | 2 (step 1), 3 | G0, linear, linear | 3.1–3.3e-5, 1.7–1.9e-6, 1.5e-9–6.8e-8 | 8.3e-4–0.036 (step 1: 0.055) | pass 2: 0.80–0.91; pass 3: 1.0 | 1.2e-12–2.5e-9 (step 1: 1.0e-7) | 2.6–3.4e-8 (step 1: 1.2e-7) | 2.2e-3–6.9e-3 | 0.43 (step 1); 3.1–3.9 (steps 2–10) |
| 90 h_RK3, arm c | 2 (step 1), 3 | G0, true, true | 3.1–3.3e-5, 3.9–4.8e-6, 6.4e-8–1.1e-7 | 0.016–0.024 (step 1: 0.059) | 0.02–0.045 | 1.1e-9–2.8e-9 (step 1: 1.2e-7) | 2.6–3.4e-8 | 1.6e-6–4.5e-6 (step 1: 5.4e-4) | 1.1e-3–0.023; step 10: 0.26 |

Reading: in arm a, the pass that triggers E1 solves the chord system with the linear residual of the previous pass
as right side. That residual is the inner-solve leftover (τ_in = 3e-2 target, reached 5e-3 here), so d_k drops by the
inner reduction factor, ρ_k ≈ 0.005, and the E1 test passes. The true residual barely moves on that pass (true
contraction 0.80–1.0). The step is accepted at ‖G‖/‖G0‖ ≈ 2e-3–7e-3. In arm c every pass uses the true G, ρ_k tracks the
true contraction (ρ 0.06–0.15 at pass 2 vs true contraction 0.003–0.03 at pass 1 → ρ is the conservative one), and the
step is accepted at ‖G‖/‖G0‖ ≈ 1e-7–5e-6.

Run A (the long marches), same pattern on every step (per-step tables in `E15_T1_runA_steps.md`):

| cell | steps | clauses | stop pass had a linear-residual right side | passes min/med/max | true ‖G‖/‖G0‖ at acceptance min/med/max |
|---|---|---|---|---|---|
| 10 h_RK3, arm a | 269 | E1 269 | 250 of 269 | 2 / 2 / 5 | 3.1e-7 / 3.5e-3 / 0.023 |
| 10 h_RK3, arm c | 269 | E1 269 | 0 | 2 / 3 / 3 | 1.5e-7 / 8.5e-7 / 7.7e-5 |
| 20 h_RK3, arm a | 134 | E1 134 | 134 of 134 | 2 / 2 / 2 | 6.4e-4 / 1.5e-3 / 4.6e-3 |
| 20 h_RK3, arm c | 134 | E1 134 | 0 | 2 / 3 / 3 | 7.3e-8 / 2.9e-7 / 5.5e-5 |
| 50 h_RK3, arm a | 53 | E1 53 | 53 of 53 | 2 / 2 / 2 | 1.2e-3 / 2.2e-3 / 8.5e-3 |
| 50 h_RK3, arm c | 53 | E1 53 | 0 | 2 / 3 / 3 | 3.5e-7 / 6.9e-7 / 2.0e-4 |
| 90 h_RK3, arm a | 29 | E1 29 | 29 of 29 | 2 / 3 / 3 | 2.4e-3 / 5.0e-3 / 7.9e-3 |
| 90 h_RK3, arm c | 29 | E1 29 | 0 | 2 / 3 / 3 | 1.3e-6 / 3.1e-6 / 5.4e-4 |
| 100 h_RK3, arm a | 26 | E1 26 | 26 of 26 | 3 / 3 / 3 | 3.1e-3 / 6.2e-3 / 9.3e-3 |
| 100 h_RK3, arm c | 26 | E1 26 | 0 | 3 / 3 / 3 | 2.8e-6 / 3.7e-6 / 1.3e-5 |
| 300 h_RK3, arm a | 8 | E1 8 | 8 of 8 | 2 / 2 / 4 | 1.2e-3 / 0.022 / 0.046 |
| 300 h_RK3, arm c | 8 | E1 8 | 0 | 5 / 5 / 6 | 1.0e-5 / 2.4e-5 / 8.5e-5 |

(min/med/max over the march's steps: footnote-level scatter of each cell.)

### T1b. ŝ at the E1 stop vs the actual solve error ‖u − u_tight‖ (Run D, per step)

| step | 20 h arm a: ŝ / ‖u−u_tight‖ | 20 h arm c | 90 h arm a | 90 h arm c |
|---|---|---|---|---|
| 1 | 8.7e-3 | 1.2 | 0.21 | 4.7 |
| 2 | 2.7e-4 | 0.70 | 6.7e-5 | 0.35 |
| 3 | 2.5e-4 | 0.43 | 1.0e-4 | 0.39 |
| 4 | 2.3e-4 | 0.69 | 1.6e-5 | 0.78 |
| 5 | 2.5e-4 | 0.45 | 9.2e-7 | 0.76 |
| 6 | 2.8e-4 | 0.61 | 6.0e-4 | 1.3 |
| 7 | 2.9e-4 | 0.25 | 4.6e-7 | 0.068 |
| 8 | 3.3e-4 | 0.31 | 4.3e-6 | 0.38 |
| 9 | 2.6e-4 | 1.8 | 3.1e-7 | 0.46 |
| 10 | 2.9e-4 | 1.8 | 9.9e-7 | 3.6e-3 |

- Arm a: ŝ is below the real solve error by 3.0e3–4.4e3× at 20 h (steps 2–10) and by 1.7e3–3.2e6× at 90 h (steps
  2–10). Step 1 (no item-5 memory, pass 1 from the true G0) is less wrong: 115× and 5×.
- Arm c: ŝ is within a factor 0.25–4.7 of the real solve error on 18 of 20 steps. Exceptions, both at 90 h: step 7
  (ŝ 15× low; the step still passes, ratio 0.016) and step 10 (ŝ 280× low; the step fails, ratio 0.26).
- Caveat (not a verdict): the tight answer is not certified. Every tight solve ended "unreachable_stall" at ‖G‖/‖G0‖ =
  1.9e-8–1.4e-7 (one at 1.0e-6: 90 h step 9). The "tight spread" check is 0 because the two repeat runs are bitwise
  identical (a deterministic code), so it measures determinism, not convergence.

### T1c. Consistency check (rule 3): Run A vs Run D, and arm c vs E12
Run A error ratio at the last common error checkpoint (E12 measure of f-count; from `E15_tables.md`, recomputed in
`code/t1_consist.out` at every common checkpoint):

| Δt | last common checkpoint | E12 error | arm a error | a/E12 | arm c error | c/E12 | f-count a/E12 | wall a/E12 | f-count c/E12 | wall c/E12 |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 h_RK3 | j = 18 (E12 failed at interval 23) | 2.33e-8 | 2.75e-8 | 1.18 | 2.33e-8 | 1.00 | 0.421 | 0.331 | 0.676 | 0.517 |
| 20 h_RK3 | T_end | 2.13e-7 | 2.33e-7 | 1.09 | 2.13e-7 | 1.00 | 0.457 | 0.364 | 0.723 | 0.562 |
| 50 h_RK3 | T_end | 1.35e-6 | 1.81e-6 | 1.34 | 1.35e-6 | 1.00 | 0.413 | 0.343 | 0.636 | 0.532 |
| 90 h_RK3 | T_end | 4.23e-6 | 8.12e-6 | 1.92 | 4.24e-6 | 1.00 | 0.475 | 0.396 | 0.504 | 0.422 |
| 100 h_RK3 | T_end | 5.21e-6 | 1.07e-5 | 2.05 | 5.13e-6 | 0.985 | 0.451 | 0.376 | 0.497 | 0.415 |

- Arm c vs E12 at every common checkpoint: c/E12 = 0.9855–1.001; absolute differences ≤ 1e-8 except the last three
  checkpoints at 100 h (−6e-8 to −7.6e-8, c lower). Arm c reproduces E12's answer.
- Sign: Run D says arm a's answer is off by 2.6–7.1 (20 h) and 3.1–3.9 (90 h) one-step errors; Run A says arm a's error
  is larger than E12's (1.09–2.05). Same sign. Arm c passes Run D (19 of 20 steps) and equals E12 in Run A. Same sign.
- Size: Run D gives arm a's per-step solve error ‖u − u_tight‖ ≈ 1.0–1.6e-7 (20 h) and 3.9–4.5e-6 (90 h). If the solve
  errors added up over 134 or 29 steps, arm a would be 10–100× worse than E12. It is not: the excess over E12 at T_end is
  2.0e-8 (20 h) and 3.9e-6 (90 h), i.e. about ONE step's solve error. Check: the error of arm a at T_end lies between the
  orthogonal sum √(e12² + s²) and the plain sum e12 + s, with s = one step's Run D solve error:
  20 h: √(2.13² + 1.2²)e-7 = 2.44e-7, sum 3.33e-7, observed 2.33e-7 (4 % below the orthogonal sum);
  90 h: √(4.23² + 4.3²)e-6 = 6.0e-6, sum 8.5e-6, observed 8.12e-6.
  So the two routes agree if each step's solve error is mostly removed by the following steps (damped), leaving roughly
  the last step's. That mechanism is plausible for a heat-dominated stiff error, but it is NOT verified from the records
  (it needs the spectrum or a field map of u − u_tight). Listed under Unreconciled (partially reconciled).

### T1d. The 9× gap at 300 h_RK3 (Δt = 300 × 2.30968e-5 = 6.929e-3; 8 new-scheme steps; no E12 cell, E12 M_obs = 90)
Confirmed from the entries: error at T_end arm a 3.50e-4, arm c 3.83e-5 (ratio 9.1). Per interval (`code/t1d_300.out`):

| j | t/h_RK3 | arm a error | increment | arm a ‖G‖/‖G0‖ | arm a passes | arm c error | increment | arm c ‖G‖/‖G0‖ | arm c passes | a/c |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 (RK3) | 300 | 9.34e-11 | | | | 9.34e-11 | | | | 1 |
| 2 | 600 | 2.09e-4 | 2.09e-4 | 0.038 | 2 | 2.13e-5 | 2.13e-5 | 8.5e-5 | 5 | 9.85 |
| 3 | 900 | 2.45e-4 | 3.6e-5 | 0.046 | 2 | 2.89e-5 | 7.6e-6 | 3.1e-5 | 6 | 8.51 |
| 4 | 1200 | 2.68e-4 | 2.3e-5 | 0.026 | 2 | 3.21e-5 | 3.3e-6 | 2.5e-5 | 5 | 8.35 |
| 5 | 1500 | 2.80e-4 | 1.1e-5 | 0.023 | 2 | 3.42e-5 | 2.1e-6 | 3.2e-5 | 5 | 8.18 |
| 6 | 1800 | 2.29e-4 | −5.1e-5 | 0.0012 | 4 | 3.51e-5 | 9.0e-7 | 1.1e-5 | 5 | 6.53 |
| 7 | 2100 | 3.23e-4 | 9.4e-5 | 0.022 | 2 | 3.58e-5 | 7.2e-7 | 2.0e-5 | 5 | 9.02 |
| 8 | 2400 | 3.45e-4 | 2.2e-5 | 0.021 | 2 | 3.76e-5 | 1.8e-6 | 2.3e-5 | 5 | 9.18 |
| 9 | 2700 | 3.50e-4 | 4.4e-6 | 0.016 | 3 | 3.83e-5 | 7.0e-7 | 1.0e-5 | 5 | 9.13 |

- Every arm-a step was accepted by E1 with a linear-residual stop pass, at ‖G‖/‖G0‖ = 0.0012–0.046 (true contraction of
  the linear pass 0.62–1.0). ŝ = 3.2e-9–3.9e-7 vs 0.1·e_raw = 8.3e-7–2.9e-6. Arm c needed 5–6 true-G passes per step
  (ρ at stop 0.18–0.27) and stopped at ‖G‖/‖G0‖ = 1.0e-5–8.5e-5.
- The gap is created at the FIRST new-scheme step (j = 2: 2.09e-4 vs 2.13e-5, ×9.85) and then persists. Arm a's error
  tracks its accepted residual: the only step that reached ‖G‖/‖G0‖ = 1.2e-3 (j = 6, 4 passes, one true-G pass in the
  middle) is the only one where its error fell (−5.1e-5); the next 2-pass step at 0.022 added 9.4e-5.
- e_raw vs Δt⁵: the median e_raw over each march scales with local slopes 2.6, 2.4, 2.5, 1.9, 3.1 between M = 10, 20,
  50, 90, 100, 300 (Δt⁵ would give 5). Median e_raw 1.26e-9 at 10 h → 1.04e-5 (a) / 8.6e-6 (c) at 300 h. So the
  estimate is not in its asymptotic regime on this ladder; it is relatively large at small Δt. The global error of arm c
  at T_end has local slopes 1.8–2.0 (6.17e-8 at 10 h → 3.83e-5 at 300 h). Hypothesis (not verified): the fourth
  divided difference behind N⁽⁴⁾ is dominated by non-smooth content (solve error, stiff modes) at small Δt.
- No arm-c step was accepted with a large true residual (max 8.5e-5 ‖G0‖). Every arm-a step at 300 h was (≥ 1.2e-3
  ‖G0‖). The floor fail-safe never acted: E1 fired first on every step.
- Cost note for the readouts: the 300 h march's f-count 1273.1 includes the RK3 start interval, 903 f (71 %); wall 37.3
  of 58.1 s. The same start is in every new-scheme march (3M + 3 f).

### Proposed configuration change for ruling: reuse item 2 off when E1 is the stop (PROPOSAL; the adopted configuration is NOT replaced in any table)
- Proposal: on the heaters, when E1 is the stop rule, run with reuse items 1+3+5 (item 2 off). E1's ρ is then formed
  between consecutive true-residual iterates, as in E14 where E1 was derived.
- Evidence (weak heater 128³, per cell above):
  1. Mechanism verified from the code and records: with item 2 on, the E1-triggering pass has a linear-residual right
     side on 100 % of steps at 20–300 h (250 of 269 at 10 h); its d_k falls by the inner-solve factor (ρ ≈ 0.005) while
     the true residual falls by only 0–38 % on that pass (true contraction 0.62–1.0 over the Run D and 300 h steps).
  2. ŝ under-reads the actual solve error by 3e3–3e6× with item 2 on (Run D, steps 2–10); within a factor 0.25–4.7 with
     item 2 off (18 of 20 steps).
  3. Answer check: item 2 on fails 20 of 20 steps (ratios 0.17–7.15); item 2 off passes 19 of 20 (ratios 8.9e-5–0.26).
  4. Error at the last common checkpoint: item 2 on = 1.09–2.05 × E12; item 2 off = 0.985–1.00 × E12.
  5. Cost of the change: item 2 off costs 1.06–1.61 × item 2 on in f-count (10 h 1.61, 20 h 1.58, 50 h 1.54, 90 h 1.06,
     100 h 1.10, 300 h 1.42 including the start interval), and is still 0.50–0.72 × E12's f-count and 0.42–0.56 × E12's
     wall at equal error.
  6. At the largest step (300 h_RK3, beyond E12's M_obs = 90) item 2 on gives 9.1× the error of item 2 off.
- Open before ruling: (a) the strong heater arm-c cells and its Run D (450 h) are not yet fetched; (b) the one failing
  arm-c step (90 h step 10, ratio 0.26) is unexplained (see Unreconciled); (c) an alternative that keeps item 2 —
  forming ρ only between true-residual iterates — was not tested (it would be a second change).

## T2. Where the 1e-6 clause fires before E1 (strong heater 10 h; Taylor–Green 2, 5, 10 h)
Scripts: `code/t2.py` (→ `code/t2.out`, per-step appendix `E15_T2_steps.md`), `code/t2_eraw.py` (→ `code/t2_eraw.out`).
"need" = ŝ / (0.1·e_raw) at a true-G pass; E1 fires iff need ≤ 1 and ρ < 0.9. Population: every new-scheme step of
each march. Per cell, not pooled.

### Strong heater 128³ at 10 h_RK3 (Δx 1/128, Δt = 10 × 2.80206e-6 = 2.80206e-5, heat-limited h_RK3; 899 steps; items 1+2+3+5)

| clause | steps | passes | right side per pass | f-count/step (mean) | wall/step s (mean) | true ‖G‖/‖G0‖ accepted min/med/max |
|---|---|---|---|---|---|---|
| E1 | 5 | 2 | G0(x), linear | 9.40 | 0.571 | 8.2e-4 / 8.2e-4 / 8.3e-4 |
| 1e-6 | 894 | 3 | G0x, linear, true | 14.03 | 0.831 | 2.6e-7 / 3.6e-7 / 5.6e-7 |

- Every step has the same shape: pass 1 (d ≈ 1.3e-4), pass 2 on the linear residual (d ≈ 2.1e-8, ρ_2 ≈ 2e-4), true G
  forced by E1's candidate test at pass 2 (‖G‖/‖G0‖ ≈ 8e-4), pass 3 on that true G (d ≈ 6.5e-8), ‖G‖/‖G0‖ ≈ 3–6e-7 →
  the 1e-6 clause.
- What blocked E1: at pass 2, ŝ > 0.1·e_raw on 894 steps (need = 1.0–19, median 3.1); on 5 steps need ≤ 1 and E1
  accepted at ‖G‖/‖G0‖ ≈ 8e-4. At pass 3, ρ_3 = d_3/d_2 = 3.1–3.3 on all 894 steps (ŝ = ∞). ρ_3 > 1 is structural:
  d_2 is the tiny update of the linear-residual pass, d_3 the update from the true residual. So with item 2 on, E1
  can never fire at pass 3 on this cell, and when it fires at pass 2 it does so on the item-2 artefact of T1.
- If E1 had fired at pass 2 on every step: 9.40 instead of 14.03 f per step (−33 %), 0.571 instead of 0.831 s, but at
  ‖G‖/‖G0‖ ≈ 8e-4 instead of 4e-7, i.e. the weak-heater failure of T1. No legitimate saving from E1 is visible on this
  cell with item 2 on. Arm c (item 2 off) at 10 h is the test; it is not in the fetched copy.
- Run A result of the cell: error at T_end 4.63e-8 vs E12 4.52e-8 (×1.02); f-count 12528 vs 12497 (×1.00); wall 747.6
  vs 916.8 s (×0.815; E12's heater wall includes StepR's diagnostics, E15's excludes them).
- Declared approximation broken: the E1 candidate test between true residuals uses the last estimate; at pass 2 that is
  the pass-0 estimate at the predictor. e_raw(pass 0)/e_raw(first true-G pass) = 98–2680 (median 440) on this cell.
  So the forced true G at pass 2 is triggered on every step by a stale estimate 2–3 orders too large (cost 2 f per step;
  that evaluation then serves as the right side of pass 3, so it is not wasted in this cell). SPEC B1 cites E14 for
  "< 1 % change between passes"; that holds between true-G passes k ≥ 1 on the weak heater (median 1e-4–8e-3) and the
  blasts (median 2e-5–2e-3), but not from pass 0 on the strong heater, and not at all on Taylor–Green (below).

### Taylor–Green 128³ (Δx 1/128, h_RK3 = 1.01999e-4, flow settings: item 1 only, τ_in 3e-3, chord at u_n; true G every pass)

| Δt | steps | clauses | E1 steps: passes, f/step | 1e-6 steps: passes, f/step | need at the 1e-6 pass (min/med/max) | error at T_end E15 / E12 | f-count E15/E12 | wall E15/E12 |
|---|---|---|---|---|---|---|---|---|
| 2 h_RK3 = 2.04e-4 | 199 | 1e-6 141, E1 56, floor 2 | 2–4 (51 at 3), 29.6 | 2–6, 27.2 | 1.0 / 18 / 660 (all earlier true-G passes) | 1.31e-9 / 1.14e-9 = 1.15 | 0.998 | 1.01 |
| 5 h_RK3 = 5.10e-4 | 79 | 1e-6 59, E1 16, floor 4 | 3–5, 47.6 | 3–7, 46.7 | 1.1 / 31 / 3300 | 7.36e-9 / 4.21e-9 = 1.75 | 0.993 | 0.997 |
| 10 h_RK3 = 1.02e-3 | 39 | 1e-6 27, E1 7, floor 5 | 5, 65.9 | 4–8, 65.6 | 1.0 / 75 / 1700 (one pass with ρ = 1.2) | 2.06e-8 / 2.06e-8 = 1.00 | 1.00 | 1.01 |

- On the 1e-6 steps E1 was never close: ŝ would have had to be 18× (2 h), 31× (5 h), 75× (10 h) smaller (medians).
  On the E1 steps the stop came at the same pass count as E12's 1e-6 stop on almost every step, so E1 saved nothing:
  f-count E15/E12 = 0.993–1.00 (the E1 estimate adds one exact-L history product per step).
- But E1 accepted one stalled step per march that E12 resolved, and that one step sets the error gap for the rest of
  the march:
  - 2 h, step 116: E1 at pass 2, ‖G‖/‖G0‖ = 3.0e-5 (E12: 6 passes, 3.7e-7). Error identical to E12 through j = 112
    (1.579e-9 both), then 2.32e-9 vs 1.44e-9 at j = 116.
  - 5 h, step 50: E1 at pass 3, ‖G‖/‖G0‖ = 2.3e-5 (E12: 7 passes, 5.5e-7). Error identical through j = 48 (6.778e-9
    both), then 1.41e-8 vs 6.32e-9 at j = 50, 7.55e-9 vs 4.25e-9 at j = 78.
- Mechanism on those steps (true G at every pass, so not item 2):
  1. ρ from update norms does not see a stalled chord iteration: step 50 at 5 h, ‖G‖ went 8.8e-5 → 2.3e-5 (true
     contraction 0.26) while ρ = d_3/d_2 = 0.009.
  2. e_raw evaluated at the unconverged iterate is inflated: 0.1·e_raw = 1.3e-10 at step 50 vs 9.5e-12 at the
     converged steps 48–49 (×14); 1.6e-11 at step 116 vs 0.9–1.0e-12 at steps 113–115 (×16). The threshold loosens
     exactly when the solve is poor.
  On Taylor–Green e_raw changes by a median 46–48 % (max ×19) between consecutive true-G passes, and the pass-0 value
  is 28–1150× the first true-G value. The "previous estimate" approximation of SPEC B1 does not hold on this case.
- The floor clause accepted 2, 4, 5 steps (2, 5, 10 h) at ‖G‖/‖G0‖ = 1e-5–4.8e-5, as in E12 (2, 4, 5 floor steps).
- Taylor–Green errors are 1e-9–2e-8 against e_ref ≤ 3e-11: no new-scheme cell is reference-limited.

## T3. Blasts (record only)
Script `code/t3.py` (→ `code/t3.out`). Scheme under test: new scheme, chord rebuilt at the iterate every pass (kept
space cleared), 6c, GCRO(10) item 1, τ_in 3e-3, E1 stop with the ruled fail-safe, caps 10/100 (E12 arm b + E1).
Population: every new-scheme step of each march.

Which limit binds h_RK3: not recorded in any E15/E12 plan or REFCHK file. The split's own max step (acoustic CFL 0.9)
averages 16.7 h_RK3 (128³) and 8.57 h_RK3 (64³), consistent with ALL_RUNS_TABLE §2 (acoustic CFL of h_RK3 = 0.054
and 0.111). So h_RK3 is NOT the acoustic limit on the blasts; by elimination it is the conduction limit. Inference, not
a record (see Unreconciled). The brief's "acoustic CFL for the blasts" does not match this.

### Run A per cell

| cell | Δt | steps | clauses | passes | accepted ‖G‖/‖G0‖ min/med/max | ŝ/(0.1·e_raw) at stop min/med/max | error at T_end | E12 arm b | E12 arm a |
|---|---|---|---|---|---|---|---|---|---|
| blast 128³ (Δx 1/128) | 1 h_RK3 = 1.01145e-3 | 199/199 | E1 199 | 2 (all) | 5.7e-7 / 1.4e-6 / 1.0e-4 | 3.6e-4 / 1.2e-3 / 0.051 | 1.10e-6 | ok, 1.10e-6 (×1.00); f 0.79, wall 0.81 | ok, 1.10e-6; f 0.69, wall 0.70 |
| blast 128³ | 2 h_RK3 = 2.02291e-3 | 99/99 | E1 99 | 2 (97), 3 (2) | 2.3e-6 / 2.9e-5 / 2.5e-3 | 2.2e-3 / 0.025 / 0.67 | 4.62e-6 | FAILED at interval 91 (floor 1.19e-3 ‖G0‖); at j = 88: 4.48e-6 both (×1.00); f 0.65, wall 0.66 | FAILED at 91; f 0.55, wall 0.54 |
| blast 64³ (Δx 1/64) | 1 h_RK3 = 4.33369e-3 | 119/119 | E1 119 | 2 (114), 3 (5) | 1.6e-6 / 2.6e-5 / 5.7e-3 | 1.3e-3 / 0.021 / 0.96 | 6.21e-6 | FAILED at interval 44 (floor 4.85e-3 ‖G0‖); at j = 36: 8.48e-6 vs 8.47e-6; f 0.65, wall 0.66 | FAILED at 44; f 0.56, wall 0.56 |
| blast 64³ | 2 h_RK3 = 8.66738e-3 | 59/59 | E1 59 | 2 (all) | 1.8e-4 / 6.0e-4 / 1.1e-2 | 0.11 / 0.34 / 0.93 | 2.75e-5 | FAILED at interval 3 (floor 1.14e-3 ‖G0‖); at j = 2: 1.80e-5 vs 1.81e-5; f 0.48, wall 0.46 | FAILED at 3; f 0.42, wall 0.39 |

(f and wall = E15/E12 to the last common checkpoint, E12 measure of f-count, from E15_tables.md. Medians are
footnote scatter of each cell.)

- Failure mechanism of E12 (from the records): at the failing step the true residual stalls at pass 2→3 just above
  1e-3 ‖G0‖ (128³ 2 h step 91: 1, 3.4e-3, 1.2e-3, 1.2e-3; 64³ 1 h step 44: 1, 6.9e-3, 4.8e-3, 4.9e-3; 64³ 2 h step 3:
  1, 4.4e-2, 1.8e-3, 1.1e-3, 1.2e-3). The ruled rule then fails the step (floor > 1e-3 ‖G0‖). Arms a and b stall at
  the same level (U-23: a residual floor of non-smooth f, not the chord).
- E15 at the same steps: E1 accepts at pass 2 at the same residual level (1.19e-3, 4.85e-3, 1.83e-3 ‖G0‖) because
  ŝ ≤ 0.1·e_raw there. So E15 completes every blast march by accepting residuals the ruled rule refuses. The floor
  fail-safe never acted (E1 fired first on every step). On the blast the E1 estimate is stable between passes (e_raw
  changes by median 2e-5–2e-3 between true-G passes; pass 0 vs pass 1 within ×0.93–2.2).
- Positivity: min ρ = 0.080 (64³) / 0.122 (128³); min p = 6.0e-4 and min T = 1.0e-3 on every step of E15 and E12
  (equal to the ambient values T₀ = 1e-3 and p = 6e-4 to 12 digits). No positivity event; not a failure mechanism.
- Run D (blast 128³, 2 h_RK3, 10 lockstep steps): 10 of 10 pass; ratios 5.8e-5–7.6e-3; E1 at pass 2 (step 10 at
  pass 3) with ‖G‖/‖G0‖ = 2.3e-6–6.9e-4. Caveat: the tight solve itself stalled at ‖G‖/‖G0‖ = 6.9e-4 (step 2),
  1.2e-5 (step 6) and 1.2e-4 (step 7). At step 2 the production residual equals the tight one (6.93e-4), so the check
  there compares two equally unconverged iterates; it is not informative. The other 7 steps had the tight solve at
  ~2e-9, and production at up to 3.0e-4 ‖G0‖ still passed (ratios ≤ 7.6e-3).
- Split curves (error at T_end, Strang; own max = acoustic CFL 0.9):

| case | M | τ_CG 1e-6: error, slope, f, wall s | τ_CG 1e-10: error, slope, f, wall s |
|---|---|---|---|
| blast 128³ | 1 | 3.55e-6, –, 661.1, 29.40 | 7.57e-7, –, 680.3, 30.41 |
| blast 128³ | 2 | 1.50e-5, 2.08, 331.6, 14.90 | 5.60e-6, 2.89, 345.0, 15.47 |
| blast 128³ | 5 | 8.04e-5, 1.83, 135.2, 6.24 | 8.04e-5, 2.91, 141.6, 6.48 |
| blast 128³ | 10 | 3.76e-4, 2.23, 68.9, 3.27 | 3.77e-4, 2.23, 73.1, 3.43 |
| blast 128³ | own max (12 steps, mean 16.7 h) | 1.49e-3, 42.1, 1.87 | 1.49e-3, 45.6, 2.05 |
| blast 64³ | 1 | 9.26e-6, –, 398.7, 3.57 | 6.36e-6, –, 410.1, 3.70 |
| blast 64³ | 2 | 5.68e-5, 2.62, 200.2, 1.94 | 4.94e-5, 2.96, 207.4, 1.96 |
| blast 64³ | 3 | 1.53e-4, 2.44, 134.5, 1.36 | 1.52e-4, 2.77, 139.7, 1.39 |
| blast 64³ | 5 | 5.03e-4, 2.33, 81.6, 0.89 | 5.03e-4, 2.34, 85.0, 0.91 |
| blast 64³ | own max (14 steps, mean 8.57 h) | 3.72e-3, 48.1, 0.45 | 3.72e-3, 50.8, 0.47 |

  At τ_CG 1e-10 the 128³ curve has local slopes 2.9 at 1–5 h (above Strang's 2; the flow RK3 error enters), 2.2 at
  5–10 h. τ_CG 1e-6 limits only the 1–2 h points.
- Equal-error readouts, recomputed independently (own log–log interpolation along the Δt ordering of each curve, from
  E15_curves.json); they agree with E15_tables.md to the printed digits:

| new-scheme point | its error, f, wall s | split τ 1e-6: f, wall at equal error (split cheaper by) | split τ 1e-10: f, wall at equal error (split cheaper by) |
|---|---|---|---|
| blast 128³, 1 h | 1.10e-6, 3959.8, 219.52 | outside the curve | 600.0, 26.84 (6.6× f, 8.2× wall) |
| blast 128³, 2 h | 4.62e-6, 2090.0, 114.13 | 583.0, 25.98 (3.6×, 4.4×) | 368.5, 16.52 (5.7×, 6.9×) |
| blast 64³, 1 h | 6.21e-6, 2651.4, 31.61 | outside (more accurate than every split point) | outside |
| blast 64³, 2 h | 2.75e-5, 1546.9, 18.66 | 263.8, 2.48 (5.9×, 7.5×) | 252.2, 2.35 (6.1×, 7.9×) |

  "Split 6–8× cheaper at equal error": confirmed against the τ 1e-10 curves (5.7–6.6× in f-count, 6.9–8.2× in wall);
  against τ 1e-6 it is 3.6× / 4.4× (128³, 2 h) and 5.9× / 7.5× (64³, 2 h). Error at equal cost: every new-scheme
  point costs more than the most expensive split point, so no equal-cost readout exists (outside the curve).
  RK3 at h_RK3 (equal time) is both cheaper and more accurate than the new scheme on the blast 128³ (7.50e-7, 600 f,
  25.2 s) and equal in error on the 64³ (6.39e-6 vs 6.21e-6 at 1 h; 360 f, 2.1 s vs 2651 f, 31.6 s).

## T5. Verdict input (facts only; no verdict)
Adopted configuration = E1 + reuse item 2 on the heaters (arm a); E1 + chord rebuilt every pass on the blasts (arm b);
E1 + chord at u_n, item 1 on Taylor–Green (arm a). Arm c = heaters with item 2 off. "Cost" = E15/E12 to the last
common error checkpoint, E12's f-count measure; wall = plain seconds (E12 heater walls include diagnostics).

| case, cell | arm | answer check (Run D, steps passing) | error vs E12 (same checkpoint) | f-count vs E12 | wall vs E12 | completes the march? |
|---|---|---|---|---|---|---|
| weak heater 128³, 10 h | a | – | 1.18 (j = 18) | 0.421 | 0.331 | yes (E12 failed at 23) |
| weak heater 128³, 20 h | a | 0 of 10 (0.17–7.15) | 1.09 | 0.457 | 0.364 | yes |
| weak heater 128³, 50 h | a | – | 1.34 | 0.413 | 0.343 | yes |
| weak heater 128³, 90 h | a | 0 of 10 (0.43–3.92) | 1.92 | 0.475 | 0.396 | yes |
| weak heater 128³, 100 h | a | – | 2.05 | 0.451 | 0.376 | yes |
| weak heater 128³, 300 h (M_run; M_obs 400) | a | – | no E12 cell; 9.1 × arm c | – | – | yes |
| weak heater 128³, 10 h | c | – | 1.00 (j = 18) | 0.676 | 0.517 | yes |
| weak heater 128³, 20 h | c | 10 of 10 (8.9e-5–2.1e-3) | 1.00 | 0.723 | 0.562 | yes |
| weak heater 128³, 50 h | c | – | 1.00 | 0.636 | 0.532 | yes |
| weak heater 128³, 90 h | c | 9 of 10 (1.1e-3–0.26) | 1.00 | 0.504 | 0.422 | yes |
| weak heater 128³, 100 h | c | – | 0.985 | 0.497 | 0.415 | yes |
| weak heater 128³, 300 h | c | – | no E12 cell | – | – | yes |
| strong heater 128³, 10 h | a | pending (450 h cell) | 1.02 | 1.00 | 0.815 | yes |
| strong heater 128³, other cells, arm c, Run D | a, c | pending fetch | | | | |
| blast 128³, 1 h | b | – | 1.00 | 0.79 (vs E12 b) | 0.81 | yes |
| blast 128³, 2 h | b | 10 of 10 (5.8e-5–7.6e-3; steps 2 and 7 not informative, tight solve unconverged) | 1.00 (j = 88) | 0.647 | 0.656 | yes (E12 failed at 91) |
| blast 64³, 1 h | b | – (no Run D cell) | 1.00 (j = 36) | 0.652 | 0.662 | yes (E12 failed at 44) |
| blast 64³, 2 h | b | – | 0.994 (j = 2) | 0.484 | 0.459 | yes (E12 failed at 3) |
| Taylor–Green 128³, 2 h | a | – (no Run D cell) | 1.15 | 0.998 | 1.01 | yes |
| Taylor–Green 128³, 5 h (M_run; M_obs 6) | a | – | 1.75 | 0.993 | 0.997 | yes |
| Taylor–Green 128³, 10 h | a | – | 1.00 | 1.00 | 1.01 | yes |

Against the other comparators (equal time / equal error):
- Weak heater: RK3 at h_RK3 reaches 1.67e-10 at 8100 f / 335 s. New-scheme cells are 1.9–8.5× cheaper in f and
  1.4–6.8× in wall, with errors 370–2e6 × RK3's. Split τ_CG 1e-10 at equal error: arm a cheaper by 3.8× (f) at 20 h,
  equal at 50 h, 3.5–4.1× MORE expensive at 90–100 h, 29× more at 300 h; arm c cheaper by 2.6× at 20 h, 1.2× more
  expensive at 50 h, 2.3–2.7× more at 90–100 h, 15× more at 300 h (τ 1e-10 curve; my recomputation agrees with
  E15_tables.md). The 10 h points lie below the curve's error range.
- Blasts: split τ 1e-10 is 5.7–6.6× cheaper in f (6.9–8.2× in wall) at equal error; RK3 at h_RK3 is cheaper and as or
  more accurate at equal time.
- Taylor–Green: no equal-error readout possible (split τ 1e-10 has one valid point in the fetched copy, 1 h: 5.18e-9;
  2–20 h and own max pending fetch). RK3 at h_RK3 is 2.2–4.5× cheaper in f (3.1–6.5× wall) and 7–117× more accurate
  at equal time.

## Unreconciled (each a STOP item, not a finding)
1. Run D vs Run A size, weak heater arm a (T1c): per-step solve error 3–7 one-step errors, yet the global excess over
   E12 is about one step's solve error. Coherent if each step's solve error is damped by the following steps; not
   verified. Needed: spectrum or field map of u − u_tight in the lockstep cells.
2. Arm c, weak heater 90 h, step 10: ratio 0.26 at a true residual (3.2e-6 ‖G0‖) equal to the passing steps; ‖u −
   u_tight‖ is 100× the other steps; ŝ 280× low. Either the tight answer is off at that step or the residual is a poor
   error proxy there. Same question, smaller, at step 7 (ŝ 15× low).
3. The tight solve never reaches its 1e-9 target in any Run D cell (all "unreachable_stall", 2e-9–1e-6; blast steps
   2/6/7 at 6.9e-4/1.2e-5/1.2e-4). The "tight spread" (0 everywhere) compares two runs of a deterministic code, so
   "judgeable: yes" is not a convergence certificate.
4. Weak heater split curve at τ_CG 1e-10: local slope 0.94–1.08 at 1–20 h_RK3, 1.2–1.6 at 50–100 h. Strang predicts
   2. The τ 1e-6 curve is non-monotone (9.5e-5 at 1 h vs 2.98e-5 at 100 h): tolerance-limited. Not explained.
5. e_raw = ‖(7/1440)Δt⁵N⁽⁴⁾‖ scales as Δt^1.9–3.1 on the weak-heater ladder, not Δt⁵ (T1d).
6. SPEC B1's declared approximation ("e_est changes < 1 % between passes", E14) fails: pass 0 → first true-G pass
   ×98–2680 (strong heater) and ×28–1150 (Taylor–Green); between true-G passes median 46–48 % on Taylor–Green. On
   Taylor–Green e_raw at an unconverged iterate is 14–16× the converged value on the steps E1 accepted too early.
7. Blast h_RK3: which limit binds is not recorded; the split's own-max data say it is not the acoustic CFL (CFL of
   h_RK3 = 0.054 / 0.111). The brief and report template assume acoustic.
8. Equal-error interpolation on non-monotone curves: `e15_tables.interp` sorts the curve by error, so on the
   non-monotone weak-heater τ 1e-6 curve it can join points that are not neighbours in Δt. Along the curve, 100 h arm a
   has two crossings (236.7 and 565.2 f; tables print 236.7); 300 h arm a gives 34.6 f (tables 70.7, which interpolates
   between the 1 h point and own max); 300 h arm c has four crossings (99, 1711, 2109, 5745 f; tables 884.2). The
   τ 1e-10 and blast readouts are unaffected (monotone curves; values agree).
9. Table caption defect: the Run D blocks for arm c print the arm-a scheme text ("reuse items 1+2+3+5"); arm c is
   items 1+3+5. The Run A blocks for arm c are labelled correctly.
10. New-scheme march cost includes the RK3 start interval (3M + 3 f): 903 of 1273 f (71 %) at 300 h, 303 of 972 at
    100 h. The split curves have no such start. Equal-error ratios at large M are biased against the new scheme by this
    amount. Not wrong per SPEC B3/B7, but it should be stated next to every readout.
11. Strong heater 10 h error larger than at 20 h (U-21) persists in E15 (4.63e-8; E12 4.52e-8).
12. Taylor–Green 128³ split at τ_CG 1e-10 (2, 5, 10, 20 h and own max): completed on ORCD, not in the fetched copy
    (pending fetch). The fetched table shows "None".

## Lessons check (~/.claude/lessons.yaml)
- L003 consistency before verdict: Run D "judgeable: yes" rests on a repeat-run spread of a deterministic code (always
  0); it is not an independent diagnostic of the tight answer (Unreconciled 3). The LOG's 18:47 "diagnosis confirmed"
  is supported by two independent routes (Run D and Run A); the T1c magnitude check is only partially reconciled.
- L014 comments are claims: SPEC B1 states "E14 data: e_est changes < 1 % between passes" as the justification of the
  E1 candidate test; false on the strong heater (pass 0) and on Taylor–Green (Unreconciled 6). The arm-c Run D caption
  states the wrong reuse items (Unreconciled 9).
- L010 no wrong data under neutral keys: `tight_spread_max = 0` / `judgeable: yes` reads as a convergence certificate
  but is a determinism check.
- L009 metric single source: the equal-error readout has one implementation (e15_tables.interp) whose result depends on
  point ordering for non-monotone curves; my independent along-Δt recomputation differs there (Unreconciled 8).
- L001 population: complied. Every error is the stated scheme norm over every cell (no mask), stated in each table.
- L004 truth-is-target-by-reuse: complied. E15 uses E12's reference files, REFCHK bitwise equal, sha manifest.
- L016 reporting integrity: "error at T_end" is at the true T_end (ok_end checks j = n_intervals); E12's failed cells
  are compared at the labelled last common checkpoint. Complied. My scripts guard ŝ with math.isfinite.
