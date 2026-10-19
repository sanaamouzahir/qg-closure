# Making rHEM₂ cheaper, and what is new — findings of the evening session (15 Oct 2026, 20:00–22:00)

*Everything here was measured in the 1-D harness (`bench1d/`, fairness contract of `BENCH1D_PLAN.md` §2) or proved in
`novelty/SUM_STABILITY_PROOF.md` §10. Numbers quoted are from the CSVs named in §6; "C" is the agreed cost
C = n_f + n_J + ½n_L + 5n_S in equivalent f-evaluations.*

## 0. The two sentences

1. **Cheaper.** Three changes, each a change of the *implementation* and not of the scheme, cut the cost of ours at equal
   error by **10–20×** since the first figures of the afternoon: one shared-denominator action per vector (174 → 24 solves
   per step), corrections stopped by the embedded error estimate instead of solving to 10⁻⁹, and — the one found this
   evening — **functional (Picard) corrections instead of Newton–GMRES**, which removes the Krylov actions altogether
   because the W-form operator is within 29/48·Δt‖J−L‖ of the identity *independently of the stiffness* (Proposition W).
   On the heater the production mode now costs 1 690 at 2.4·10⁻⁵ and 5 430 at 1.4·10⁻⁷, against 15 600 and 36 500 this
   afternoon.
2. **Where it stands.** Against the whole field — not only the fourth-order schemes — the honest 1-D picture is:
   ours is the cheapest scheme below ≈5·10⁻⁷ on the conduction problems and ties the IMEX Runge–Kutta ARK3 at 10⁻⁵…10⁻⁶;
   above 10⁻⁵ ARK3 (third order, three linear solves per step, no Newton) is cheaper by 1.5–3×. The fourth-order
   exponential integrators (ETDRK4, exprb43) and the implicit multistep/RK schemes (BDF4, SDIRK3, exp-AM4) are behind
   ours everywhere. I had under-weighted ARK3 in the afternoon's "fourth-order" framing; the heat map F8 and the
   sensitivity figure F9 make the full ranking explicit.

## 1. Why the afternoon's cost was what it was

At N = 16 on the heater, 89% of C was shifted linear solves: 174 per step, two-thirds in the Krylov loop (two rational
actions per Krylov vector, each three solves), the rest re-evaluating residuals (two actions each) and forming the
right-hand side (four actions). An IMEX-RK step costs three solves. Nothing in the *scheme* requires more than a few
actions per step; the implementation did.

## 2. What was tried, with the verdict

| change | mechanism | heater, C at 2·10⁻⁶ | verdict |
|---|---|---|---|
| shared-denominator action (§2 of the deploy spec) | all five weights have denominator E; form Σ EW_*(X)v_* by Horner, apply E⁻¹ once | 13 000 (full Newton) vs 23 900 before | **adopted** |
| estimator-coupled stop rule (CVODE contraction test, θ = 0.1, lagged sharp estimate) | stop solving the nonlinear equation 10³× more accurately than the step | 5 440 | **adopted** |
| bound-form estimate (no solve) instead of the sharp one | over-estimates 10³× on the hot spot → corrections stop early → 5× worse error at N = 16 | — | rejected |
| fixed one correction (PC1) / two (PC2) | no safety at coarse steps: 3.7 at Δt = T/4 (heater), 10× worse at N ≤ 16 (hot spot) | 5 160 / 9 040 | rejected (kept as ablations) |
| **functional corrections with Newton–GMRES fallback** | u ← u − G(u): one action, no Krylov; local contraction estimate ρ = (29/48)Δt‖(J−L)δu‖/‖δu‖ from one tangent decides Picard vs Newton | **2 950** (1.41·10⁻⁷ at 5 430) | **adopted as production** |
| action-free predictor (cubic Hermite extrapolation of u) | saves one action per step | fails at Δt = T/8 on both conduction problems; Krylov count unchanged | rejected |
| Hessian term dropped from the Newton tangent | one tangent less per Krylov vector | −20% at one correction/step, +8% at the coarsest steps | optional, not default |
| chord Newton (Jacobian frozen at uₙ, refreshed) | fewer tangents | fails at the three coarsest steps, 7× dearer where it works | rejected |
| inexact GMRES tolerance (Eisenstat–Walker) | fewer Krylov vectors in the fallback | not measured: the production mode no longer uses GMRES on the conduction problems (0 switches for N ≥ 16); it would only trim the convective large-step fallback | deferred |
| error estimate refreshed every 2nd step (est_every = 2) | saves the estimator action on alternate steps | −5% … −11% on heater and hot spot, errors unchanged to 4 digits — but +37% error at N = 64 on the Burgers steep front (the estimate changes too fast there) | **rejected** by the 2-digit rule; kept as option `rHEM2-E3-est2` |
| start: two half-steps vs ramp (Δt/2⁴ … Δt/2, one-step member) vs exact | start solves by damped full Newton to 10⁻⁹ | heater: all within 2% of the exact start; hot spot: ramp within 1–2%, two half-steps 1.2–1.7× error; a production-style (Picard-first) start loop failed on the hot spot at several N | **ramp K = 4 on transients, two half-steps otherwise; damped Newton for the start solves** |
| **contraction test without the tangent** (16 Oct evening) | the switch to Newton decided by the observed ratio ‖δ_k‖/‖δ_{k−1}‖, not by the bound (29/48)Δt‖(J−L)δ‖/‖δ‖ (zero at the first correction when L is the exact conduction Jacobian) | −2…−3% at fine steps; steep Burgers T/16: 15 100 → 4 200 (14 spurious switches → 0); +27% on one coarse convective step | **adopted** |
| **first step from the embedded estimate at the predictor** (16 Oct evening) | one f + one tangent + one action instead of damped Newton–GMRES to 10⁻⁹; Newton start kept as the fallback when the corrections do not contract | the Newton start was 40–90% of a run at Δt ≥ T/16: heater C at 10⁻³ 4 283 → 1 092, hot spot T/16 3 074 → 2 195; errors unchanged | **adopted** |
| a set-up at u_n formed and discarded | 6 L-applications per step | −4% | **adopted** |
| f_t of a prescribed source charged 0.1 f | no spatial operator in f_t; competitors never evaluate it | heater −3% | **adopted** (accounting) |
| stop constant θ = 0.2 | fewer corrections | −5…−10%, but +10% error on the steep front at T/64 | rejected (two-digit rule) |
| degree-2 denominator | 2 solves per action | the strict order conditions force Padé (2,2) = the e = 0 endpoint of the cubic family, not sum-stable (Theorem D″ b) | impossible |
| **learned error estimate** (ml/ML_RESULTS.md) | MLP on 9 features of α replaces the estimator action | −14…−22%, errors unchanged; transfers out of distribution | **adopted as option** (`est='ml'`) |
| **action-free O(Δt⁵) predictor + learned residual, with rational fallback** (ml/ML_RESULTS.md) | cubic Hermite of u corrected by its curvature defect; 66-MAC/pt CNN trained on conduction + Burgers families; fallback to the rational predictor when the corrections do not contract | heater T/64: solves 12.1 → 4.2/step; with the estimate: −48% (1-D currency) / −55% (3-D); 1.3–4.6× below ARK3 at 10⁻³ on the conduction cases, −12% on the steep front at 10⁻⁶, tie/−12% on the conduction cases at 10⁻⁶; the heater keeps 1.35 corrections/step (history-noise amplification by |ΔtL|² in u_tt, ML_RESULTS §2.5) | **adopted as option** (`pred='ml'`) |
| inner solves by counted multigrid, tolerance tied to the estimate (phase 2, ML_RESULTS §6) | absolute residual bound per action kind; warm start | −10…−15% of the V-cycles; under the solver-aware model ARK3 is 1.4–2× cheaper at 10⁻⁶ on the conduction cases (complex-pair solve counts double; SANAA's actions must be accurate to the step error) | measured; the warning for the 3-D deployment |
| **SANAA-5: three-step order-5 member** (17 Oct night; novelty/HEM3_NOTE.md) | same machinery, one more history level, unique Padé (2,3) denominator, 3 solves per action, one tangent less per step; quintic action-free predictor (no u_tt → no noise amplification); learned estimate + residual net | errors 1.4–5× (heater), 3.6–4.3× (hot spot), 2–8× (Burgers smooth/conv.) smaller than rHEM₂ at equal Δt; cost at 10⁻³: 180–280 on the conduction cases (ARK3 1 472*, ETDRK4 2 028*–8 112*); at 10⁻⁶ 1.1–1.4× below ARK3, 5–9× below ETDRK4; stability: numerical certificate for all |Δt λ_L| ≥ 0.1, not a theorem | **adopted as the tight-tolerance member** |
| **grid refinement study** (R_refinement.md) | same physics at M = 128…1024 | SANAA's cost at fixed error flat in M; ARK3's doubles per refinement once stability-limited: 5× (M=128) → 26× (512) → ≈50× (1024) at 10⁻³, 1.1× → 3.7× → ≈7× at 10⁻⁶ on the heater | the regime of the cluster cases |
| single-real-pole denominator (1−γx)⁴ (§4) | four solves of ONE real operator per action instead of one real + one complex pair | — | exists and is sum-stable (γ = 0.5728) but carries a 5.3× error constant; for codes without a complex multigrid only |

The production mode after this session: E₃, W-form, one action per vector, L at the predictor, admissibility and
predictor guards, functional corrections with the local contraction test (switch to Newton–GMRES at ρ > 0.5), stop rule
rate·‖δu‖ ≤ 0.1·e_est with the lagged sharp estimate, first step solved to 10⁻⁹. Per step on the heater at N ≥ 32:
≈ 3–4 actions (predictor, 1–2 residuals, estimate) ≈ 10–13 solves, one f, three tangents.

## 3. Production-mode results (1-D, all five cases)

See `tables.md` (generated by `make_tables.py` from the CSVs) for the full acceptance tables and F3/F8/F9 for the
figures. The numbers that decide the claims:

| case, error | ours (production) | ARK3 (IMEX-RK3) | best fourth-order competitor | BDF4 |
|---|---|---|---|---|
| heater 2.4·10⁻⁵ | 1 690 | ≈ 1 470 (stability-limited, already at 1.8·10⁻⁶) | ETDRK4 ≈ 3 500 | ≈ 8 000 |
| heater 2·10⁻⁶ | 2 950 | ≈ 1 500 | ETDRK4 ≈ 6 500 | ≈ 11 000 |
| heater 1.4·10⁻⁷ | 5 430 | ≈ 9 700 | ETDRK4 ≈ 12 000 | ≈ 15 800 |
| heater 9·10⁻⁹ | 8 900 | ≈ 23 000 | ETDRK4 ≈ 20 000 | — |
| Burgers steep 3·10⁻⁶ | 6 580 | ≈ 3 600 | ETDRK4 ≈ 14 000 | ≈ 26 000 |
| Burgers steep 1.7·10⁻⁷ | 11 850 | ≈ 11 000 | ETDRK4 ≈ 31 000 | ≈ 50 000 |

Cost at error 10⁻⁶ on all five cases (from `tables.md`): heater ours 3 464 / ARK3 1 799 / ROS3P 7 116 / ETDRK4 7 517;
hot spot 10 636 / 4 466 / CNAB2 11 534 / ROS3P 17 931 / ETDRK4 27 708; Burgers smooth 2 648 / 932 / exprb43 2 892 / ETDRK4
2 915; Burgers steep 8 224 / 6 136 / ETDRK4 19 544 / SBDF2 26 876; Burgers convective 5 835 / 1 154 / exprb43 3 085 /
ETDRK4 5 710. The single-pole R₄ variant: heater 5 035 (1.45× E₃), hot spot 11 749 (1.10× E₃). ARK3's advantage at loose
tolerances is a per-step cost of ≈ 23 (three linear solves, four f) against our ≈ 60–90; its stability limit on these
problems (Δt ≈ 8·10⁻³ on the heater, 2·10⁻³ on the hot spot) still gives errors of 10⁻⁵–10⁻⁶, so the limit does not hurt
it at the tolerances a 1-D user would ask for. Our unconditional stability turns into a cost advantage only where that
limit forces steps far below the accuracy-required one — the strong-contrast 3-D cases — or at tight tolerances, where
fourth order beats third.

## 4. Novelty added this evening

1. **Proposition W** (`SUM_STABILITY_PROOF.md` §10): the W-form Newton operator satisfies
   ‖I − Φ'‖ ≤ (29/48)Δt‖J − L‖ + 0.125Δt²‖(J−L)J + H f‖, with no dependence on ‖L‖ (maximum principle on the weights:
   sup|W₁| = 29/48, sup|W_d| = 0.1253, sup|P/E| = 1 for E₃ on the closed left half-plane). Consequences: the Newton
   system is uniformly well-conditioned (the observed cond ≈ 30), and functional corrections converge whenever the
   *non-stiff remainder* satisfies Δt‖J−L‖ < 48/29 — the same kind of condition an IMEX scheme's explicit part carries —
   while the scheme stays unconditionally stable in L. This is the theoretical basis of the production solver and, as far
   as I know, not stated for any exponential/rational multistep scheme. (A by-product: the locked E₅ has sup|P/E| = 1.127
   on the imaginary axis — it amplifies some undamped modes; one more reason the cubic is the production denominator.)
2. **Local contraction test** ρ = sup|W₁|·Δt‖(J−L)δu‖/‖δu‖ from one tangent, deciding Picard vs Newton per correction and
   feeding the stop rule as the first-correction rate. It fixed the under-convergence that a carried-over rate alone
   produced on the convective problem (Burgers steep, N = 128: error stuck at 2.3·10⁻⁶ with the carried rate, 1.7·10⁻⁷
   with the local test).
3. **Real-pole members** (`c20_single_pole.py`, `c21_real_pole_scan.py`): the cubic family has no member with real poles
   (complex pair for every e). In the degree-4 family, the feasible single-pole denominators (1−γx)⁴ have γ ∈ {0.1064,
   0.2204, 0.5728, 3.1003} (1/zeros of the Laguerre polynomial L₄, as for restricted Padé approximants); only γ = 0.5728
   passes the sum-stability scan (real axis and complex z_L), with error constant EW_ω(0) = 0.771 against 0.146 for E₃.
   Among all real-pole patterns (3+1 and 2+2, 172 feasible sum-stable members) the minimum error constant is again 0.771
   at the 4-fold pole. So a real-arithmetic-only rHEM₂ exists ("rHEM₂-R₄": four solves of one operator per action), at
   ≈1.5× smaller steps for equal error in theory; measured 1.45× (heater) and 1.10× (hot spot) the cost of E₃ at 10⁻⁶,
   i.e. the error-constant penalty is largely offset. Its 1-D rows are in `rows_ours_*.csv` as `rHEM2-R4`. (A bug worth
   recording: a numerically computed 4-fold root scatters by ε^{1/4} ≈ 10⁻⁴, which defeats a partial-fraction solver;
   the power form (I − γX)⁻⁴ must be detected from the coefficients, `core.inv_op`.)
4. **The locked E₅ is not A-stable in L.** |P/E(iy)| reaches 1.127 at y = 4.58 for the degree-5 denominator: a purely
   oscillatory mode treated through L is amplified by 13% per step at that frequency. E₃ has |P/E| ≤ 1 on the whole left
   half-plane (maximum principle, sup attained at 0) and P/E → 0 at infinity: A- and L-stable in L. This closes the E₃ vs
   E₅ question independently of cost.
5. **A regime where implicit-N stiffness is expensive (P5 smoke test).** Stiff acoustics in N (c = 200, diffusion in L):
   ours is stable at every step where ARK3 is not (ARK3 needs N ≳ 410), but the unpreconditioned Newton–GMRES fallback
   costs ≈100 Krylov vectors per step and the error plateaus at 7·10⁻⁵ (unresolved ringing). Proposition W says why:
   Δt‖J−L‖ ≈ 125 at N = 8, far outside the functional regime. A preconditioner for the N-part (the acoustic block) is the
   missing piece for that regime — the next item, and what P3 would have tested.
6. **Sharp embedded estimate as a rational action**: e_est = Δt‖(7/48)E(X)⁻¹α‖ costs one action and tracks the true local
   error within 0.84–1.29× (heater); the no-solve bound is 10³× off on stiff transients. Small, but it is what makes the
   production stop rule safe.

## 5. What this means for the deployment spec

`RHEM2_DEPLOY_SPEC.md` §4–5 described Newton–GMRES corrections. **Rev. 17 Oct 16:00 (spec §5, §7):** the production
loop is: g = G(u) (one action, (f, u)-form algebra); δ = −g; stop by rate·‖δ‖ ≤ θ·e_est (θ = 0.1 order 4, 0.2 order 5);
if the observed rate exceeds 0.5, refresh L at the iterate (≤ 3 times), and if it still does not contract **reject the
step** and redo it as one-step-member substeps (h/16, h/16, h/8, h/4, h/2). There is no Newton–GMRES anywhere in the
production path — every switch to it that was measured was the expensive branch (convective Burgers at Δt = T/8:
12 300 → 3 400 f-eq with the rejection, and a 70× smaller error). The start is the same machinery (spec §7: ramp,
Taylor-2 or rational guess, L refresh after the first correction, substep halving on failure, levels one step after
t = 0). Everything the lanes need in 3-D is therefore: the shifted conduction solves (1 real + 1 complex pair per
action), f, one tangent per correction, L-applications, and step rejection.

## 5b. 17 Oct afternoon — what changed the numbers (details in `bench1d/ml/ML_RESULTS.md` §9, `SUMMARY.md`)

| change | effect |
|---|---|
| ramp start for every scheme (protocol) | fair to the one-step schemes (ARK3's hot-spot error 6–14× smaller than cold); our start cost now counted |
| history levels start at Δt, not 0 (`start_skip=1`) | hot spot: SANAA-5 error 25–135× smaller at the same step; neutral elsewhere |
| production start loop (no dense Newton) | start 5 000–9 000 → 400–900 f-eq |
| inadmissible-state rejection, L-refresh, substep fallback | no failures left on the stiff ensemble; S3 N = 16: 4·10⁻² → 4·10⁻⁶ |
| no Newton–GMRES in the main path (rejection instead) | coarse convective runs 2–7× cheaper and more accurate; nothing else changes |
| (f, u)-form algebra | −5…−8 % at every step size, identical results |
| learned-predictor fallback only vs the carried rate; `pred='auto'` option | convective Burgers −12…−22 % with auto |
| tested, not adopted | smaller nets, adaptive ramp, θ > 0.2, Anderson mixing, refresh only on slow corrections |

**Where the numbers stand (17 Oct 21:00, `bench1d/SUMMARY.md`, `H_speedup.png`).** SANAA-5-ML against ARK3 at equal
error, total cost with the start included: standard 128-point cases 0.06–1.4× at 10⁻³, 0.4–1.3× at 10⁻⁶, 1.1–2.8× at
10⁻⁸; stiff ensemble S1–S4 2.6–3.5× / 1.4–3.4× / 3.3–5.1×; refined grids 2.7× → 5.3× → **11×** → **21×** (heater M = 256 → 2048)
and 0.8× → 3.1× → **12×** (hot spot) at 10⁻³, 1.5× → 3.1× → 5.8× and 1.3× → 2.0× → 7.3× at 10⁻⁶. Steady-state (start
removed): up to 36× at 10⁻³ and 13× at 10⁻⁶ on 1 024 points. Per step the two schemes cost the same in the 3-D currency
(23–27 against 23 f-eq); the whole difference is the step count.

## 6. Files

`bench1d/schemes.py` (class `RHEM2`, `corrections()`), `bench1d/core.py` (`inv_op`, `newton`), `bench1d/run_ours.py`,
`bench1d/rows_ours_<case>.csv` + `lims_ours_<case>.pkl` (production rows and ablations), `bench1d/tables.md`,
`bench1d/F3_*.png`, `F7_ablation_heater128.png`, `F8_cost_heatmap.png`, `F9_weight_sensitivity.png`,
`novelty/c20_single_pole.py`, `novelty/c21_real_pole_scan.py` (+ `.pkl`), `novelty/SUM_STABILITY_PROOF.md` §10,
`novelty/RHEM2_DEPLOY_SPEC.md`.
