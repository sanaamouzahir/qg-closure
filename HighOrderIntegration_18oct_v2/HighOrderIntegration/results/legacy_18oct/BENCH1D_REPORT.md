# 1-D benchmark of rHEM₂ — report (15 Oct 2026, 22:00)

*Companion files: `BENCH1D_PLAN.md` (the agreed plan and every implementation decision, §11–12), `CHEAPER_AND_NOVELTY.md`
(the evening's cost work and the new results), `tables.md` (acceptance tables generated from the CSVs), the figures
F1–F9 (+F10 when its run finishes), `rows_<case>.csv` / `rows_ours_<case>.csv` (every run with raw counters),
`novelty/RHEM2_DEPLOY_SPEC.md` (what the lanes implement), `novelty/SUM_STABILITY_PROOF.md` (proofs, now with §10).*

*Also in the bundle: `F10_acoustics.png` (clipped axis; × = unstable).*

## 1. The consensus, in five lines

1. **Order and stability claims hold.** Fourth order on every problem where the asymptotic regime is reached (3.7–4.9
   observed; the hot-spot ladders end before it for every scheme); the stability region in the split is exactly the
   unsplit problem's half-plane (F1), the largest stable step is the cap T/4 on every case but the steep Burgers front
   (where it is the largest of all implicit-in-N schemes except full Newton), the ablations confirm each design element.
2. **Cost, against the whole field.** With the production solver found this evening (functional corrections, one
   shared-denominator action per vector, estimator-coupled stopping), ours is **the second-cheapest scheme on four of the
   five cases and the cheapest below ≈5·10⁻⁷ on the heater**. The cheapest at 10⁻³…10⁻⁶ everywhere is the IMEX
   Runge–Kutta **ARK3** (ARS(3,4,3): three *linear* heat solves and four f per step), by 1.5–4.5× over ours. Every
   fourth-order competitor (ETDRK4, exprb43, exp-AM4, BDF4, HEM₂ with exact φ) and the implicit RK/multistep schemes
   are behind ours on every case except the convective Burgers, where exprb43 is ahead.
3. **Why ARK3 wins here and what that means.** Its explicit treatment of N is stability-limited (Δt_max = 7.9·10⁻³ on
   the heater, 2.0·10⁻³ on the hot spot, against T/4 for ours), but on these 1-D problems that limit still gives errors
   of 10⁻⁵–10⁻⁶, so it never costs it anything at the tolerances a user would ask for. Our unconditional stability turns
   into a cost advantage only where the explicit-N limit forces steps far below the accuracy-required one, or at tight
   tolerances where fourth order beats third. The 1-D problems, as designed, do not stress that; the strong-contrast
   3-D cases are meant to. **The cluster comparison must include the lanes' IMEX-RK.**
4. **Cost came down 10–20× since the afternoon** without touching the scheme: 174 → 10–13 shifted solves per step. The
   full-Newton version (the apples-to-apples line against the other implicit schemes, which are solved to 10⁻⁹) is 3–6×
   dearer than the production line and is on every figure as a dashed line.
5. **New since the afternoon** (details in `CHEAPER_AND_NOVELTY.md`): Proposition W (the W-form Newton operator is
   within (29/48)Δt‖J−L‖ of the identity independently of the stiffness — the basis of the functional corrections);
   a real-arithmetic variant with a single real pole (rHEM₂-R₄: four solves of one operator, 1.1–1.5× the cost of E₃);
   the finding that the locked degree-5 E is **not A-stable in L** (|P/E| reaches 1.127 on the imaginary axis; E₃ is
   A- and L-stable in L); and the sharp embedded estimate as the stop criterion.

## 2. What was run

- **Problems** (`problems.py`): P1a heater (M = 128, T = 0.3; conductivity u³, source switching on), P1b hot spot
  (κ contrast 64, T = 0.1), P2 Burgers + u³ conduction: smooth (κ₀ = 0.2), steep front (κ₀ = 0.2), convective (κ₀ = 0.02),
  all M = 128, T = 1; T1 scalar test (F1), T2 Prothero–Robinson (F2), P4 acoustics (F10). P3 compressible NS parked.
  P5 (low-Mach heater: stiff acoustics in N, c = 200) was added this evening as a smoke test only (§6).
- **Schemes** (`schemes.py`, one `Integrator` subclass each, only `step()` differs): SSPRK3; BDF2, BDF4, SDIRK3
  (Alexander), Enright k = 2; SBDF2, CNAB2, ARK3 (ARS(3,4,3)); ETDRK4 (Krogstad), exp-AM4, exp-AB3, exprb43; ROS3P;
  HEM₂ with exact φ; ours rHEM₂ with E₃ (production), E₅, R₄; ablations of ours.
- **Fairness contract** (`BENCH1D_PLAN.md` §2): one Problem interface (counted f, tangents, L-applications, shifted
  solves), one Newton–GMRES (full GMRES rtol 10⁻⁹, exact tangents incl. the Hessian term for the two-derivative schemes,
  damped Newton to 10⁻⁹ for every implicit scheme; ours additionally has its production stop rule, shown against its own
  full-Newton line), exact forward start from the reference, constant Δt = T/N, reference Radau rtol 10⁻¹²,
  error = relative L₂ at T. **Cost** C = n_f + n_J + ½n_L + 5n_S (a shifted heat solve = 5 f; a φ-action = 5 solves +
  5 L-applications); raw counters in every CSV; F9 varies the weight 1…20.
- **Figures.** F1 stability regions in the (z_L, z_N) plane; F2 Prothero–Robinson order (λ in L and in N); F3
  work–precision and F3′ error-vs-Δt per case; F4 largest stable Δt per case; F7 ablations (heater); F8 cost-at-target
  heat map; F9 weight sensitivity; F10 acoustic transparency.

## 3. Results by question

**Q1 — stability (F1, F4).** On u' = (z_L + z_N)u, ours is stable exactly on Re(z_L + z_N) < 0 for every real z_L
tested (−1 … −1000) and complex z_L (Theorem D‴); SBDF2/ARK3/ETDRK4/exp-AB3 have bounded regions in z_N that shrink
relative to |z_L|. Largest stable step: ours at the cap T/4 on heater, hot spot, Burgers smooth/convective; on the steep
front 6.25·10⁻² (ARK3 4.2·10⁻², ETDRK4 6.25·10⁻², exprb43 7.7·10⁻², ROS3P 8.3·10⁻²; the explicit-N schemes are
limited by the convective CFL, ours by the corrections at CFL ≳ 1.6 — Proposition W).

**Q2 — accuracy and order (F2, F3′).** Prothero–Robinson (λ = −10³): order 4 with λ in L and with λ in N (the latter
where exponential multistep schemes explicit in N lose order). Observed orders on the finest three ladder points:
heater 3.70, Burgers smooth/steep/convective 3.7–4.9; hot spot 2.4 (pre-asymptotic for every scheme: BDF4 2.55, ETDRK4
2.75, exprb43 3.83). Error constants: E₃ ≈ ETDRK4 on the heater at equal Δt (2.0·10⁻⁶ vs 7·10⁻⁷ at N = 32, i.e. ours needs
≈1.3× smaller steps than ETDRK4 for equal error, but each step is 2–3× cheaper).

**Q3 — cost at equal error (F3, F8).** Cost C at error 10⁻⁶ (interpolated on the ladders; full table in `tables.md`):

| case | ours (production) | ARK3 | next best | ETDRK4 | exprb43 | BDF4 | ROS3P | SBDF2 |
|---|---|---|---|---|---|---|---|---|
| heater | **3 464** | 1 799 | ROS3P 7 116 | 7 517 | 9 899 | 12 249 | 7 116 | 14 841 |
| hot spot | **10 636** | 4 466 | CNAB2 11 534 | 27 708 | 31 056 | 28 474 | 17 931 | 12 391 |
| Burgers smooth | **2 648** | 932 | exprb43 2 892 | 2 915 | 2 892 | 7 102 | 10 060 | 5 549 |
| Burgers steep | **8 224** | 6 136 | ETDRK4 19 544 | 19 544 | 28 867 | 34 594 | 53 418 | 26 876 |
| Burgers convective | 5 835 | 1 154 | exprb43 3 085 | 5 710 | 3 085 | 8 682 | 14 371 | 9 231 |

At 10⁻⁷ (where the ladders reach it): heater ours 5 430 (N = 64) vs ARK3 ≈ 9 700, ETDRK4 ≈ 12 000; Burgers steep ours
11 846 vs ARK3 ≈ 11 000, ETDRK4 ≈ 31 000. At 10⁻³: ARK3, ROS3P and the second-order IMEX pairs are 3–60× cheaper than
ours on every case (ours' cost at the coarsest steps is dominated by the Newton–GMRES fallback the contraction test
engages there). F9: the ranking ours vs ETDRK4/exprb43 is insensitive to the heat-solve weight; ARK3 stays first at every weight.

**Q4 — ablations (F7, heater).** Cost at 10⁻⁶ relative to production (1.00): Newton–GMRES corrections with the same stop
rule 1.85; full Newton to 10⁻⁹ 4.17; exactly one Newton correction 1.78 (and 3.7 error at Δt = T/4); exactly two 3.11;
Ṅ term off: order 1 on PR, 3 on conduction (no 10⁻⁶ reached); L at uₙ instead of the predictor 2.88; chord Newton 13.1
(fails at the three coarsest steps); Hessian term dropped 2.26; wrong partition L = J_cond/2 4.56; E₅ 1.54; R₄ 1.45.
The L = 0 line reproduces Enright k = 2 to 5·10⁻¹⁵ (identity test c).

**Q5 — acoustics (F10, M = 64, ε = 10⁻², amplitude of the k = 1 mode after 10 periods relative to the reference).**
Ours: 1.0000 at ≥ 32 steps per period, 0.9998 at 16, 0.9933 at 8, 0.805 at 4 (unconditionally stable, mild damping of
the unresolved modes); Enright k = 2 is the same to three digits (L = diffusion is weak here, the acoustics sit in N for
both). ARK3 and ETDRK4 (explicit in N) are unstable at ≤ 16 steps per period; SDIRK3 damps to 0.91 at 16 and 0.54 at 8,
BDF2 to 0.53 at 16 and 0.06 at 8. exprb43 is exact (1.0000 everywhere) because it exponentiates the full Jacobian of a
linear problem — in 3-D those φ-actions are not heat-multigrid solves, so its cost model in this benchmark flatters it.

## 4. The production form (what changed this evening and why)

Three changes, none to the scheme (`CHEAPER_AND_NOVELTY.md` §2 has the table of everything tried):
1. One shared-denominator action per vector (the five weights share E(X)): 174 → 24 solves per step.
2. Corrections stopped by the scheme's own embedded local-error estimate (sharp form, one action; CVODE's contraction
   test with θ = 0.1), instead of solving to 10⁻⁹.
3. Functional (Picard) corrections instead of Newton–GMRES whenever the local contraction estimate
   ρ = (29/48)Δt‖(J−L)δ‖/‖δ‖ ≤ 0.5, with Newton–GMRES as the fallback: 24 → 10–13 solves per step. Justified by
   Proposition W (`SUM_STABILITY_PROOF.md` §10): the W-form operator is within (29/48)Δt‖J−L‖ of the identity,
   independently of the stiffness of L.

Per step on the heater at N ≥ 32: one f, three tangents, 3–4 rational actions (10–13 solves). Identity tests unchanged
(orders nominal, rHEM₂(L=0) = Enright to 5·10⁻¹⁵, rational → exact 2.9·10⁻¹⁰, conservation 10⁻¹⁶). The deployment spec
is updated to this loop (§4–5, §9c).

## 5. Acceptance tables

See `tables.md` (per case: observed order, largest stable Δt, C at 10⁻³ and 10⁻⁶, ratio to ours; generated by
`make_tables.py` from the CSVs, nothing typed by hand). Two reading notes: "*" marks a stability-limited entry (the
largest stable step already beats the target, so the cost is the cost at that step); the `L = 0` ablation is charged
rational actions although E(0) = I, so its cost column is not meaningful (its purpose is the Enright identity).

## 6. Caveats, stated plainly

- The other implicit schemes are solved to 10⁻⁹ because their estimators are not implemented here; ours is shown both
  ways. A BDF4 with a Milne estimator and the same stop rule would come down (my estimate: by ≤ 2×, from its full-Newton
  3.5× of ours); it would not reach ARK3, which has no Newton at all. Not done.
- ARK3's implicit stages are linear solves because L is frozen over the step — the same freedom every split scheme
  here has. Its cost model is therefore the most favourable one for it; F9 shows the ranking is robust to the weight.
- Cost weights (5 per solve, 5 solves + 5 L per φ-action) come from the 3-D multigrid model; the spec asks the lanes to
  log the measured V-cycle counts so the weight can be replaced by the real number.
- **P5 smoke test (stiff acoustics in N, c = 200, M = 64):** ours is stable at every step (ARK3 is unstable up to N = 128
  — its CFL needs N ≳ 410) but the unpreconditioned Newton–GMRES fallback costs ≈100 Krylov vectors per step
  (C ≈ 1 200 per step) and the error plateaus at 7·10⁻⁵ from the unresolved acoustic ringing; at equal cost ARK3 at its
  CFL step is more accurate. Implicit-in-N stiffness is handled robustly but not cheaply without a preconditioner for
  the N-part — a clear item for the next round, and the regime P3 would have exercised.
- The hot-spot orders are pre-asymptotic for every scheme (ladders stop at the 5·10⁻⁷ floor); the cost ranking there
  is still valid (same error, same floor), the order column is not.

## 7. Recommendation for the cluster

Deploy the production form per `RHEM2_DEPLOY_SPEC.md` on the stability-constraining cases, **with the lanes' IMEX-RK
(ARK3 or whatever ARS-type scheme they have) as the primary comparator**, not only the explicit and the
exponential schemes: the question the cluster must answer is whether, on the strong-contrast 3-D cases, the explicit-N
stability limit of IMEX-RK forces steps small enough that our 2–4× higher cost per step is repaid. On the 1-D cases
it is not; at tight tolerances (≤10⁻⁷) and wherever the IMEX limit binds, it should be. Log the counters of §10 of
the spec; keep the full-Newton line as the apples-to-apples reference.

## 8. Files

`bench1d/`: `core.py`, `problems.py`, `schemes.py` (+ `schemes_v1_separate_actions.py`, the first implementation),
`runner.py`, `run_p1.py`, `run_p2.py`, `run_ours.py`, `run_ablation.py`, `plots.py`, `stability.py`, `pr_experiment.py`,
`acoustics_experiment.py`, `make_tables.py`, `tests.py`; data `rows_*.csv`, `rows_ours_*.csv`, `lims_*.pkl`,
`F1_regions.pkl`, `F2_pr.pkl`, `F8_cost_at_target.csv`; figures `F*.png`; documents `BENCH1D_PLAN.md`,
`BENCH1D_REPORT.md`, `CHEAPER_AND_NOVELTY.md`, `tables.md`. `novelty/`: `hem_coefficients.py`, `c20_single_pole.py`,
`c21_real_pole_scan.py`, `SUM_STABILITY_PROOF.md`, `RHEM2_DEPLOY_SPEC.md`, and the earlier bundle.
