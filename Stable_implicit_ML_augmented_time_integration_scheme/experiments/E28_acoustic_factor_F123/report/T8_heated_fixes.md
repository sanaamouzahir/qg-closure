# E28 T8: heated-failure fixes (laptop, option-B weights)

## ARM TO CARRY INTO 3D (lane E29 reads this first)

**F3adA-k2-F2(a) + temperature-form heat block, abbreviated "P+TH".** Read it from the inside out:

- **Heat block.** Every heat factor (I − γΔtL) is inverted exactly in temperature form, by the exact block-triangular
  inverse. ρ and m pass through unchanged. The energy update is
  δE = M_EE⁻¹(r_E − e_T) + e_T, with e_T = u·δm − ½|u|²δρ + c_v T δρ.
  The E-row solve is CG at 1e-3, the production tolerance. This replaces production 6c, which reaches e_T only through
  one Richardson correction per factor. The 3D lane found the same defect independently.
- **Base preconditioner F2(a).** F2(a) = μ(B_a)⁻¹ H_T⁻¹.
  - B_a = Δt × (upwind-5 flux-split derivative with the operator's own Roe |Â|), heat-consistent and boosted to the
    local velocity. This is T7 candidate (a).
  - μ⁻¹ is applied by the complex shift. The one-solve form μ⁻¹q = Im[(B − r₁)⁻¹q]/(a₂ Im r₁) is adopted by
    Sanaa. The 1D runs here used the two-solve form.
- **Outer form F3.** k = 2 inner GMRES iterations on A_lin = E(X) − EW₁(X)B − EW_d(X)B(X + B), preconditioned by the
  base above, with B = (a) at w = 0. This is the adiabatic B (Sanaa's ruling) carried by the frozen linear-weight J.
- **Solver settings.** GCRO(10); scalar tolerance 1e-6; true-residual check on (this is the main thread's standing
  rule while Sanaa is away, not a ruling by Sanaa).
- **Optional, a declared one-change extra.** Empty the GCRO kept space when a pass makes no progress. On the heated
  Mach-0.3 wave at CFL 8 it changes nothing once TH is in: TH alone completes the march. Without TH it is what
  rescues P.

**Why this arm.** On the heated Mach-0.3 wave (heat 30) it is the only arm that completes 30 guarded steps at CFL 8 at
low cost:

| arm | f/step at CFL 8 | error |
|---|---|---|
| P+TH | 55.6 | 0.219 |
| P + kept-space reset | 271 | 0.219 |
| P, P + E25 band | fails at step 1 (floor) | – |

At CFL 2 and 4 it matches P's error to 4 digits with 0–16 % fewer f-calls and about 37 % fewer heat-operator products.

**Cost of M⁻¹ per application.**
- Two-solve form, measured in 1D: T7 gives 2.42× heat-only H for F3adA-k2-F2(a). That figure is loaded and uses the
  1D sparse-LU F2(a) base.
- With TH the heat block costs less than 6c: Lx products per step at CFL 4 are 313 against 496.
- One-solve form, derived and not run: per F3(k = 2) application there are 2 base applications, each with one
  μ⁻¹. With T4's FFT-conditioned scalar solves that is 2 × 0.29 f (0.37 f max) for μ⁻¹, instead of 2 × 0.58 f in
  the two-solve form. On top of that come 2 A_lin products and 2 H_T applications.
- The 3D cost of F2(a)'s nested inverse with variable velocity is still not derived (open, T7).

**What it does NOT fix** (do not expect these in 3D):
- **Heated wave at rest, CFL 8.** It fails at step 1 on the floor rule, with or without reset.
- **Density spots at CFL 4.** It fails on the floor rule, at step 27 for Mach 0.3 and step 1 at rest, exactly like
  P. The density-spot stall is not the heat-block defect. It is T3's frozen-chord stall.
- **Accuracy beyond CFL 4.** The error at CFL 8 is 0.22: stable, but not accurate.

---

## Ledger (one change each from P = F3adA-k2-F2(a), the T7 choice; true-residual check on; scalar tolerance 1e-6)

**Cases.** The heated wave at rest and the heated wave at Mach 0.3 use heat ratio 30. For the inner solves the density
spots at rest and at Mach 0.3 also use heat 30. 1D, N = 128, Δx = 1/128, γ = 5/3, R = 0.6. Δt is set by CFL =
(c+|u|)Δt/Δx; CFL 2 / 4 / 8 is M = 66.7 / 133.3 / 266.7 × Δt_RK3. For the wave at Mach 0.3 that gives Δt = 0.0119 /
0.0238 / 0.0476. Marches follow the T2 protocol: RK3 start + 30 steps, T = 31Δt, reference RK3 at Δt_RK3/4. Wall times
are "loaded" (shared laptop), so f-calls and products are the primary cost.

| # | change | evidence | effect | verdict |
|---|---|---|---|---|
| 1 | adiabatic c in (a)'s Roe dissipation only (`ac`) | symbol (results/T8/T8_symbols.md); dense ripple probe; inner solves | At rest with heat it is WORSE: F1/F2 min Re at CFL 8 / 12 / 16 is 0.39 / 0.15 / −0.08, against 0.49 / 0.32 / 0.09 for (a). The heated Mach-0.3 symbol is unchanged. Inner solves on the wave at rest: 64–73 iterations at CFL 4–32. | rejected |
| 2 | heat CG 1e-5 / 1e-7 / 1e-10 inside the preconditioner (`cg5` / `cg7` / `cg10`) | inner solves; marches on the wave at Mach 0.3 | Mach 0.3, CFL 4 / 8: 5 / 10 iterations for all three, against P's unstable true-checked solve. The CFL-4 march costs 22.6 f/step (cg5) against 27.7 (P), at equal error, but needs 4218 scalar heat matvecs per step against 3649. On the wave at rest, cg7 and cg10 diverge where cg5 takes 9 iterations, which is non-monotone (see the note under "Remaining queue"). CFL-8 march for cg5: VOID (its wall cap counted the laptop sleep), rerun queued. | Partly. A tighter CG lowers f-calls slightly but raises heat matvecs. TH gives the same gain (23.2 f/step) at CG 1e-3, with fewer heat products, and also reaches CFL 8. Total wall per step is not decidable under load. **Prefer TH over tightening the CG.** |
| 3A | F2 boost with the local \|u\| (`absu`) | dense ripple probe (results/T8/T8_dense_probe.md) | Worse: ripple at CFL 8 gives 0.11 against 0.37. | rejected |
| 3B | boost off where u changes sign (`offsc`) | dense ripple probe; inner solves | Marginal. Ripple at CFL 8 / 16 / 32 gives 0.40 / −0.47 / −5.1 against 0.37 / −0.69 / −7.9, and it stays negative from CFL 16. Inner solves on the wave at rest: 45–70 iterations. | not adopted (no rung gained) |
| 4 | E25 floor band, rescue pass at τ_in/10 (`P+band`) | marches on the wave at Mach 0.3 | At CFL 8 the band fires but the rescue fails (G/G0 3.0e-3) and the march fails at step 1. Kept-space reset (`P+reset`) completes 30 steps (err 0.219, 271 f/step). | The band does not rescue; the reset does. This confirms T3: the cause is drift in the recycled space. |
| 5 | temperature-form heat block (`TH`) | defect measure (results/T8/T8_heatblock*.md); inner solves; marches | Defect present in 1D: the forward error of 6c against the dense exact E(X)⁻¹ is 2–7e-4 at every CFL, against 5e-7 in temperature form. The residual measure ‖E(X)Hv − v‖/‖v‖ grows with cond E(X) ~ x⁴, matching the 3D value (about 4 for ρ noise) at \|x\| ≈ 20–40. Inner solves: Mach 0.3 at CFL 2 / 4 / 8 take 3 / 5 / 11 iterations; the Mach-0.3 spot at CFL 4 takes 6 (P 9); the spot at rest takes 7 (P 16); the wave at rest at CFL 2 / 4 / 8 takes 2 / 9 / cap. Marches: see the table below. | **adopted**: the arm to carry |
| 6 | temperature form in heat-only H (`TH-H`) | inner solves; marches | Inner solves improve on the wave at rest (5 / 25 against 42 / 34 at CFL 4 / 8). But every march fails at step 1 (floor) at CFL 2–8, as Hprod does. | The heat block alone does not make H march; the acoustic factor is still needed. |
| 7 | F2(a) base also adiabatic (`adbase`, from T1's report) | inner solves | Mach 0.3 at CFL 4 / 8: 87 / 58 iterations, worse than P and TH; 59–72 on the wave at rest. | rejected |
| 8 | k = 3 / k = 4 (extra lever, declared) | inner solves | Mach 0.3 at CFL 4 / 8: k3 4 / 13, k4 3 / 9. On the wave at rest k4 diverges and k3 needs 14–72. | not adopted; TH is better at k = 2 |

### Marches (30 steps; raw f per step; error at T against RK3 Δt_RK3/4)

| state | arm | CFL 2 | CFL 4 | CFL 8 | CFL 16 |
|---|---|---|---|---|---|
| wave Mach 0.3, heat 30 | heat-only H (production) | 114.1, err 9.9e-4 | fails step 1 (floor) | fails step 1 | – |
| | P | 18.0, 9.86e-4 | 27.7, 8.97e-3 | fails step 1 | fails step 1 |
| | P + band | 18.0, 9.86e-4 | 27.7, 8.97e-3 | fails step 1 (rescue failed) | fails step 1 |
| | P + reset | 18.0 | 29.0 | **271, 0.219** | fails step 1 |
| | **P + TH** | **18.0, 9.86e-4** | **23.2, 8.97e-3** | **55.6, 0.219** | (queued) |
| | P + TH + reset | 18.0 | 24.5 | 60.5, 0.219 | – |
| | P + cg5 | 17.8 | 22.6 | 58.3, 0.219 (rerun after the sleep-void cell) | fails step 1 |
| | P + cg7 | 17.8 | 23.0 | 56.8, 0.219 | fails step 1 |
| | P + cg7 + reset | 18.0 | 23.9 | 59.4, 0.219 | fails step 1 |
| | P + k3 / P + k4 | 14.0 / 14.0 | 22.6 / 18.6 | fails step 1 / step 2 | fails step 1 |
| | P + adbase | fails step 1 | fails step 1 | fails step 1 | fails step 1 |
| | P + reset + band | 18.0 | 29.0 | 271, 0.219 (rerun after the sleep-void cell) | fails step 1 |
| | heat-only H + TH | fails step 1 | fails step 1 | fails step 1 | – |
| wave at rest, heat 30 | heat-only H (production) | fails step 1 | fails step 1 | fails step 1 | – |
| | P | 14.1, 2.70e-3 | 32.4, 3.45e-2 | fails step 1 | fails step 1 |
| | P + band / P + reset / P + reset + band | 14.1 / 14.7 / 14.7 | 32.4 / 30.6 / 30.6 | all fail step 1 | all fail step 1 |
| | P + cg5 / P + cg7 | 14.2 / 14.9 | 28.2 / 30.6 | fail step 1 | fail step 1 |
| | P + k4 | 10.4 | 17.2 | fails step 1 | fails step 1 |
| | P + adbase | fails step 1 | fails step 1 | fails step 1 | fails step 1 |
| | **P + TH** | **14.6, 2.69e-3** | **28.9, 3.43e-2** | fails step 1 (floor) | – |
| | P + TH + reset | 14.2 | 27.9 | fails step 1 | – |
| | heat-only H + TH | fails step 1 | fails step 1 | fails step 1 | – |
| spot at rest, heat 30, CFL 4 | heat-only H / P / P + TH / H + TH | – | all fail step 1 (floor); f/step 95 / 37 / 19 / 91 | – | – |
| spot Mach 0.3, heat 30, CFL 4 | heat-only H / P / P + TH / H + TH | – | H and H+TH fail step 1; P and P+TH fail step 27 (floor) | – | – |

**Heat-operator products per step, wave at Mach 0.3, CFL 4:** Lx is 313 for P+TH against 496 for P. Scalar matvecs
are 3246 against 3649. Wall per step: VOID for any march active during the laptop sleep (04:03-13:04); the earlier 0.70 s vs 5.14 s figures are withdrawn, so do
not read that as a cost ratio.

**Against RK3 on the same f, wave at Mach 0.3 with heat 30.** P+TH at CFL 2 (error 9.9e-4) costs 18.0 / 0.0119 ≈
1.5e3 raw f per unit time, starting cost excluded. RK3 needs 16814 at target 1e-3 (T2), so P+TH costs about 0.09×
RK3. The previous best arm in T2 needed 3484 (spec F3 on F2 at CFL 2). Heat CG matvecs are left out for both, as in T2.

### Notes and consistency
- **True-checked isolated solves on the heated wave at rest are erratic.** P at CFL 4–32 runs to the 400 cap with
  diverging true residuals. cg7 and cg10 diverge where cg5 converges in 9. Meanwhile the marches complete CFL 4 with P
  (T7) and with P+TH.
  - Reading (a hypothesis, consistent with T1 and T3): the true-check restart continues GCRO from the true residual on
    a non-additive FD chord (scaled condition about 1e10). There the restarted Krylov process itself diverges. In the
    march, the outer chord iteration corrects a falsely converged inner solve.
  - Consequence: on that state, rank arms by marches, not by isolated true-checked solves. This is not reported as a
    finding.
- **Item 2's wall-time question** (does a tighter heat CG lower total cost per step?) needs the quiet-window
  re-timing. On counts, cg5 trades fewer f-calls for more heat matvecs, and TH dominates both.
- **The 1D/3D defect magnitude gap is reconciled** (results/T8/T8_heatblock_reconcile.md). It comes from stiffness
  entering the residual norm through ‖E(X)‖. The forward-error defect is the same.

### Remaining queue: FINISHED 2026-10-10 13:48 (rows added above). Nothing beats P+TH at CFL 8. Tighter heat CG
(cg5 / cg7) also completes the Mach-0.3 wave at CFL 8 (58.3 / 56.8 against 55.6 f/step for TH), at more heat
matvecs. k = 4 is cheaper at CFL 2–4 (18.6 / 17.2 f/step) but loses CFL 8; T9 later found that k = 3 combined with
chord refresh keeps it. On the wave at rest no single change from P passes CFL 8; T9 names the binding pieces
(stop rule + frozen chord).
(Original text of this section, kept for the record:)
Arms cg5 at CFL 8, cg7, k4, adbase, k3 and cg7+reset marches on the wave at Mach 0.3; P, P+band, P+reset,
P+reset+band, cg5, cg7, k4 and adbase marches on the wave at rest; the T7 re-check of the heat-1000 wave at rest.
They can only add rows; they do not change the arm above unless a single-change arm beats P+TH. Rebuild with the
march files in results/T8/march_optionB/.

### Rerun with E27's weights
From code/: `E28_WEIGHTS=<json> bash ../results/T8/logs/queue_T8b.sh`. The symbol, dense-probe and heat-block checks
are `python t8_symbols.py`, `python t8_dense_probe.py`, `python t8_heatblock.py`, `python t8_heatblock_reconcile.py`.

Provenance: the T8 helper agent stalled at about 04:00 (stream watchdog). The coordinator wrote this report at
2026-10-10 13:09 EDT, from the finished result files and the T8 LOG entries.
