"""Lane S summary block prepended to report/stage0_S_ladders.md by s_report.py (numbers from the entries, checked)."""
SUMMARY = r"""Lane S, E31 Stage 0, spec v2.2. Runner `code/e31_run.py` (lane R; sha 5c4b9a41 -> b278ba30 during the chain, options added only: oracle/ts1/conv). Jobs 25667783, 25667888 (mit_normal_gpu L40S, deterministic flag, float64, no clipping). 176 entries in `results/S/entries/`. Errors vs lane DS references (RK3 Δt_RK3/4, same reconstruction); cells run before their reference were scored afterwards by `code/e31_rescore.py` (equal to the in-run error to 1e-16 relative where both exist).

**Summary**
- f-count law: held on every step and ramp step of every cell; the only exceptions are 2 failed slab steps that stopped early (non-finite). Totals = start + steps on every entry.
- Ceilings, ours (≥ 5 accepted Δt steps, next rung failing; table below): TGV128 200×, TGV64 98×, P3 122×, KHr 61× (75× completes only 4 steps on 400 h, not counted), KHm 173×, slab 20×; WENO5-Z arm: KHr 1×, KHm 2×.
- Identity (§4.3): TGV128 120× (1200 h) vs weekend E29 base: passes and clauses equal on all 9 steps, inner within 0–5, ‖G⁰‖ within 5 % (equivalent up to the start: ramp here, RK3 then). KHr 10× linear j=2 equals the weekend E30 cell to 3 digits. TGV64: no pe_pfloor weekend cell exists.
- Table B scheme order (converged solve, ruling 8), 2→5 / 5→10: TGV128 2.37 / 2.96 — dominated by an A·M² term (A = 4.6e-13 at 400 h); not reference-limited, not solve-limited (every step stopped at ‖δ‖ ≤ 1e-12); NOT the scheme order. TGV64 2.49 / 2.88; P3 3.17 / 3.33; KHr 2.12 / 2.21; KHm 1.62 / 1.65 (weak reference check, p 1.97). Production TGV128 2→5 = −1.75 is the S0_rel1e-6 / E1 acceptance floor (production 2× error = 80× converged).
- §4.3(b) re-check: flags only TGV64 5× (e_est 11× jump j=3→4, inside the non-uniform post-ramp window) and five slab cells (plane-scale limiter flips); lane R's audit found the resets present, so no reruns.
- Findings for Sanaa: (i) KH WENO5-Z with the S settings (frozen chord) stalls at the floor from 1.4× (KHr) and 3.2× (KHm) — frozen chord vs WENO's solution-dependent weights; DS also finds RK3 near first order on WENO5-Z KH. (ii) An O(Δt²) term limits the small-M order on TGV128 / TGV64 / KH; the Stage-1 oracle cells will separate the start from a per-step source.

**Deviations from Table 1 / spec:** none in the runs. Non-divisor rungs end at floor(window/M)·M (TGV64 80× 560 h, KHr 75× 375 h, slab 3× 399 h; bisection rungs likewise). Bisection rungs: TGV64 98×, P3 122×, KHr 61×, KHm 173×, slab 32× (bracket 1.6 after the one allowed bisection), TGV128 245× (3 steps on 1200 h: informative only), KHr-WENO 1.4×, KHm-WENO 3.2×. Old TIGHT cells quarantined by lane R and not used. Variant ledger: none tried — Table 1 only, plus the spec's `+conv` scheme-order arm.

**§4.3(b) flag, Taylor–Green 64³ at 5× (owed addendum).** The cell is `OURS|TGVL_64|x5|base`: Δt = 5 × 4.080e-4 = 2.040e-3, Δx 1/64, 200 h window, ramp K = 1 (two ramp steps of 2.5 Δt_RK3).
- **Which criterion fired:** the e_est jump of more than 10× between consecutive steps. The kept-space criterion (inner/pass more than 2×, or ‖G₁‖/‖G⁰‖ more than 10× worse at the first Δt step) did not fire.
- **e_est per step** (E1's raw e of the accepted iterate):

| step | ramp 1 | ramp 2 | j=2 | j=3 | j=4 | j=5 | j=6 | j=7 | j=8 | j=9 | j=10 | j=11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e_est | 8.77e-9 | 1.01e-9 | 7.28e-9 | 2.427e-9 | **2.186e-10** | 8.25e-11 | 8.40e-11 | 7.78e-11 | 7.21e-11 | 8.74e-11 | 7.94e-11 | 6.40e-11 |

  - The flag is j=3 → j=4: 2.427e-9 / 2.186e-10 = 11.1×.
  - The steady level from j=5 on is about 8e-11. j=2 is 90× above it and j=3 is 30× above. These are the steps whose five-node window still holds the ramp's half-size nodes, where the step-1 fallback estimator is used (the §4.2a non-uniform window).
  - The guarded e_g (the maximum of the last three accepted e) therefore stays at 7.28e-9 through j=5 and at 2.43e-9 at j=6. It reaches the steady level only at j=7–8. E1's tolerance was 30–90× looser on j=2–6.
- **Inner iterations and contraction ‖G_{k+1}‖/‖G_k‖ per pass:**

| step | passes | inner per pass | contraction per pass |
|---|---|---|---|
| ramp 1 | 2 | 2, 2 | 2.30e-3, 2.19e-3 |
| ramp 2 | 3 | 2, 2, 3 | 2.31e-3, 2.20e-3, 2.89e-4 |
| j=2 (first Δt step) | 2 | 3, 3 | 1.27e-3, 1.77e-3 |
| j=3 | 3 | 3, 3, 3 | 1.28e-3, 1.74e-3, 2.94e-3 |
| j=4 to j=11 | 3 | 3, 3, 3 | ≈1.1–1.3e-3, 1.6–1.7e-3, ≈2.9e-3 |

  - First versus second Δt step: 3.0 versus 3.0 inner iterations per pass, and ‖G₁‖/‖G⁰‖ of 1.27e-3 versus 1.28e-3. The kept space is clean.
  - The only visible effect of the loose e_g is that j=2 was accepted after 2 passes, where later steps take 3.
- **Reading:** this is an estimator transient after the ramp, not a reset defect. Lane R's audit found the resets present, so there is no rerun. The end error is unaffected: production 1.32e-9 against converged-solve 1.25e-9 at 200 h."""
