# ML inside SANAA — results (16 Oct 2026, evening; phase 1 + the solver-aware phase 2)

Scope: the five nonlinear 1-D cases of the benchmark (heater, hot spot, Burgers–conduction smooth / steep / convective),
same harness, same references, same counted cost model and competitors as `BENCH1D_REPORT.md`; the ML is inside SANAA
only, every competitor runs exactly as before. Figures: `ML_error_vs_cost.png` (ML charged in the 1-D currency),
`ML_error_vs_cost_3d.png` (3-D currency), `ML_convergence.png`, `ML_error_vs_cost_solver.png` (solver-aware, §6);
tables `ML_counts.md`. The learned components were trained on heater / hot-spot / Burgers *families* whose parameters
bracket but exclude the five benchmark settings (all five are held out).

## 1. Design rule and what is learned

A learned component is allowed only where its output is corrected by an exact operation or iterated to a checked
tolerance. The accepted step is still the fixed point of the exact rHEM₂(E₃) equation (W-form, L frozen at the predicted
state) to the stop tolerance, so Theorem D‴ (stability in the split) and the order are inherited; the ML decides how much
exact work a step needs, never what the answer is.

| component | replaces | model | cost | validation (held-out families) |
|---|---|---|---|---|
| **learned error estimate** | the estimator action (3 shifted solves per step) | MLP 9→16→16→1 on 9 features of the defect vector α: log of the bound-form estimate, log of a frozen-coefficient spectral estimate (2 FFTs), log Δt, log of the stiffness Δt·4κ_max/Δx², three spectral band fractions, flatness | 416 MAC + 2 FFTs per step | within a factor 1.07 rms of the exact sharp estimate (max 2.5×); the bound form is 3× rms, the spectral estimate 2.1× |
| **learned predictor** | the predictor action (3 solves per step) | periodic CNN (10→2→1 channels, kernel 3, 66 MAC/pt) predicting the residual of an **action-free O(Δt⁵) predictor** u_Q in units of its own defect | 66 MAC/pt per step | median error 0.15–0.5× the rational predictor's on resolved steps (conduction and Burgers); useless on unresolved transient steps (see fallback) |

**The action-free predictor** (new, no ML): u_Q = u_H − 2D with u_H the cubic Hermite extrapolation of u through
(u_{n−1}, f_{n−1}, u_n, f_n) and D = 6(u_{n−1} − u_n) + Δt(2f_{n−1} + 4f_n) − Δt² u_tt(t_n) the Hermite curvature defect
(u_tt = Jf + f_t is cached by the scheme). On smooth solutions u_{n+1} − u_H = (Δt⁴/6)u_tttt + … = −2D + O(Δt⁵), so u_Q is
O(Δt⁵) and |D| is the natural scale of the remaining error: the network target (u_{n+1} − u_Q)/max|D| is O(1) uniformly
in Δt (rms 0.3–0.5), ≈ 0 on resolved steps and O(1) on coarse stiff steps. This is what made a tiny network sufficient;
a first network that predicted the step increment directly had an error that was a fixed 2–3% of the increment at every
Δt (doubling the corrections at fine steps).

**Fallback.** Neither the extrapolation nor a 7-point CNN can do the global smoothing E⁻¹ does on an unresolved stiff
transient (hot-spot start: worst case 100× the rational predictor's error). So: if the predictor is inadmissible, or the
functional corrections started from it fail the contraction test (observed rate > 0.5 at any correction, or a solver
exception), the step is redone from the exact rational predictor. The cost of a bad learned step is bounded (one f, one
tangent, one action wasted). If half of the last 8 steps fell back, the learned predictor is switched off for 8 steps.
Fallbacks: 1–2 per run at Δt ≥ T/16 on the conduction cases, none at finer steps; on the convective Burgers case (out of
distribution) up to a third of the steps, which is where the switch-off keeps the damage at +8…+45%.

## 2. Scheme changes found on the way (no ML; adopted for production)

1. **Tangent-free contraction test.** The switch from functional corrections to Newton was decided by
   ρ = (29/48)Δt‖(J−L)δ‖/‖δ‖, one tangent per correction. With L at the predictor and L the exact conduction Jacobian,
   ρ = 0 at the first correction (it could never fire), and at later corrections the observed ratio ‖δ_k‖/‖δ_{k−1}‖ is the
   actual contraction. Production now uses the observed ratio only. Errors unchanged to 2–3 digits on all five cases;
   cost −2…−3% at fine steps, −62% on the steep Burgers front at Δt = T/16 (the bound was triggering spurious Newton
   switches: 14 → 0), +27% on one coarse convective step.
2. **First step from the embedded estimate.** With an exact start the first scheme step had no lagged estimate and was
   solved by damped Newton–GMRES to 10⁻⁹: 40–90% of the whole run at Δt ≥ T/16 (hot spot T/16: 73%). Now the embedded
   estimate is evaluated at the predictor (one f, one tangent, one action) and the production corrections run with it;
   if they fail to contract (unresolved hot-spot start at Δt ≥ T/8) the Newton start is taken from the predictor.
   Heater: C at 10⁻³ 4 283 → 1 092; hot spot T/16: 3 074 → 2 195 — the exact-start comparisons in the locked figures
   were paying for a start no practical run would use.
3. **A set-up formed and discarded** (6 L-applications per step) removed; **exact estimate check** every 32nd step in the
   ML variants; **f_t of a prescribed source** charged 0.1 f (no spatial operator; competitors never evaluate it).
4. **L refreshed at the iterate** (L_at = 'iterate') for the ML variants: removes most coarse-step fallbacks, errors
   unchanged, +5% L-applications; not needed for production.
5. **Why the learned predictor still needs a second correction on a third of the heater steps — history noise
   amplification.** A step accepted after one correction carries an iteration error ≈ rate·‖δ₁‖ ≈ 10⁻² e (allowed by the
   stop rule). The action-free predictor uses u_tt = Jf + f_t at that state, and L·L·ε amplifies the stiff part of the
   noise by |Δt L|² (≈ 2·10⁴ on the heater at T/64): the next predictor is off by 100–400 e instead of 10 e, costs a second
   correction, which removes the noise, and the pattern repeats with period 2–3 (measured: with θ = 0.01 the spikes vanish;
   the Hermite extrapolation, gain |Δt L|, shows none; smoothing u_tt destroys the clean signal; on-policy training data
   does not teach the net to filter it). The rational predictor is immune because N = f − Lu and Ṅ are noise-free when L is
   the exact conduction Jacobian and u_n enters only through P/E (bounded). Consequence: 1.35 corrections per step on the
   heater at T/64, 1.06–1.25 on the hot spot (|Δt L| smaller), ≈ 1.0 where the noise gain is below the stop margin.
   Fixing it needs an implicit filter, i.e. an action — the one thing the design rule reserves for the exact correction.
6. Tested and **not adopted**: stop constant θ = 0.2 (−5…−10% cost, but +10% error on the steep front at T/64 — fails the
   two-digit rule); a 744-MAC/pt network (no fewer corrections than the 99-MAC one); a degree-2 denominator (the two
   strict order conditions force Padé (2,2), the e = 0 endpoint of the cubic family, which Theorem D″(b) shows is not
   sum-stable — 3 solves per action is the minimum).

## 3. Results (counted cost; 1-D currency = ML charged at 30 flops per point, the harshest possible)

Cost at target error, SANAA-ML = learned predictor + learned estimate (99-MAC net), vs production SANAA and ARK3
(the cheapest competitor on these cases; * = stability-limited: ARK3's largest stable step already beats the target).

| case | error | SANAA | SANAA-ML | learned estimate only | learned predictor only | ARK3 | ETDRK4 |
|---|---|---|---|---|---|---|---|
| heater | 10⁻³ | 1 092 | **317** | 1 027 | 368 | 1 472* | 2 028* |
| | 10⁻⁶ | 2 907 | 1 848 | 2 388 | 2 374 | **1 799** | 7 517 |
| hot spot | 10⁻³ | 4 352 | **1 106** | 4 259 | 1 188 | 1 472* | 8 112* |
| | 10⁻⁶ | 9 679 | 5 013 | 7 554 | 7 084 | **4 466** | 27 708 |
| Burgers steep | 10⁻³ | 11 712 | 2 080 | 11 072 | 7 171 | **756** | 5 380 |
| | 10⁻⁶ | 7 315 | **5 409** | 6 248 | 6 616 | 6 136 | 19 544 |
| Burgers smooth | 10⁻⁶ | 1 835 | 1 610 | 1 611 | 1 836 | **932** | 2 915 |
| Burgers convective | 10⁻⁶ | 4 800 | 5 727 | 4 349 | 6 149 | **1 154** | 5 710 |

(All five settings held out of the training families: conduction families S ∈ {30, 75, 110}, τ ∈ {0.03, 0.08},
w ∈ {0.3, 0.55}, κ₀ ∈ {0.6, 1.7, 3}, A ∈ {2, 4.5, 6}; Burgers families κ₀ ∈ {0.1, 0.3, 0.015, 0.03}, (mean, amplitude,
steepness) around the benchmark values; Δt = T/4 … T/96.)

Per step at Δt = T/64 (heater): solves 12.1 → 4.2, corrections 2.0 → 1.35, f 3.4 → 2.6, tangents 3.0 → 2.4,
L-applications 22 → 15, plus 66 MAC per point; cost per step 76 → 40 (1-D currency), → 35 (3-D currency).
Errors: identical to 2–3 digits at every resolved step (heater ±4%, Burgers ±8%); at the coarse hot-spot steps
(Δt ≥ T/32, unresolved start) the ML variant is 20–50% *more* accurate, because its first step stops near a better point
than the exact scheme's own fixed point on that step (the stop rule only solves the step to its own error).

Reading, against the competitors (which run unchanged): SANAA-ML is the cheapest scheme at 10⁻³ on both conduction cases
(4.6× below ARK3 on the heater, 1.3× on the hot spot; the explicit-in-N schemes are stability-limited there) and at 10⁻⁶ on
the steep Burgers front (−12% vs ARK3); it ties ARK3 at 10⁻⁶ on the heater (+3%) and is 12% behind on the hot spot at
10⁻⁶. On the smooth and convective Burgers cases ARK3 is 2–5× cheaper: those are not stiff enough to need an implicit
scheme (and the convective one, κ₀ = 0.02, is outside the regime of a conduction-only L: the learned predictor's error is
amplified by the weak Picard contraction and the self-protection switches it off half the time). The two components
separately: estimate −14…−22% where the step count is unchanged; predictor −17…−50% on the conduction cases. Why the
hot spot does not go below ARK3 at 10⁻⁶: both schemes' errors at fine steps are the damped remnant of the unresolved
start (effective orders 2.3 and 2.7), so the fourth order does not pay off there; on the heater the orders are 3.8 vs 2.8
and the crossover sits at 10⁻⁶.

## 4. What the floor is now and what is left

Per step with both learned components and exact inner solves: one correction (3 shifted solves, one f, one tangent),
the next level's f and tangent, 12–15 L-applications and 66 MAC/pt ≈ 32–40 f-equivalents; half of it is the three
shifted solves of the one unavoidable correction, which the ML cannot touch under the design rule. The remaining
directions: (i) corrections 1.35 → 1.0 on the heater — blocked by the noise amplification of §2.5 (an action-free
predictor cannot filter it); (ii) the inner solves, measured in §6; (iii) accuracy per step on the hot spot, where the
unresolved start dominates every scheme — only a start ramp (substeps) changes that, and it would have to be given to the
competitors too.

A limitation found and fixed: the learned estimate alone failed the error rule at the coarsest heater step (Δt = T/4 was
outside the training range of Δt; +450% error). Fixed by (i) clipping the network's output at the provable bound
e_sharp ≤ e_bound and (ii) adding Δt = T/4, T/6 to the training families and retraining; errors now match production
at every step.

## 5. Phase 2 — the inner solves, measured with a counted multigrid (solver-aware cost)

Every shifted solve of every scheme goes through `mg1d.MultigridBackend` (1-D geometric multigrid, Galerkin coarsening,
damped Jacobi 2+2, coarsest level by LU, warm start from the last solution of the same shift; a complex-shift cycle counts
2; the rare Newton–GMRES fallback uses direct solves charged as before). Cost C_mg = n_f + n_J + n_L/2 + 2.5 n_V.
Inner-tolerance policies: relative residual 10⁻⁸ or 10⁻⁶ (ARK3), and for SANAA also an absolute residual bound tied to
the embedded estimate (predictor action: ≤ e, corrections: ≤ 0.01 e, estimate: one digit; e = lagged estimate capped by
the last correction size). Errors unchanged to 3 digits under every policy. Figure `ML_error_vs_cost_solver.png`.

| case | error | SANAA @1e-8 | SANAA @est | SANAA-ML @1e-8 | SANAA-ML @est | ARK3 @1e-8 | ARK3 @1e-6 |
|---|---|---|---|---|---|---|---|
| heater | 10⁻³ | 3 192 | 2 722 | 2 359 | **1 112** | 2 982* | 2 152* |
| | 10⁻⁶ | 8 054 | 6 063 | 4 155 | 4 234 | 3 460 | **2 514** |
| hot spot | 10⁻³ | 5 739 | 5 147 | 3 383 | 3 284 | 2 314* | **1 780*** |
| | 10⁻⁶ | 17 412 | 17 774 | 9 621 | 7 651 | 5 189 | **3 880** |
| Burgers steep | 10⁻³ | 16 179 | 13 432 | 5 236 | 4 987 | 1 650 | **1 211** |
| | 10⁻⁶ | 12 227 | 9 180 | 7 050 | **6 640** | 8 517 | 7 618 |

What this says, and it is the warning for the 3-D deployment: (i) V-cycles per solve are 4–6 for both schemes, but a
SANAA action is one real plus one complex-pair solve (counted 3 cycles per cycle round), and its corrections must be
solved to a fraction of the step's own error, whereas ARK3's stage solves at 10⁻⁶ relative are enough for its accuracy;
(ii) the estimate-tied tolerance buys only 10–15% because of (i); (iii) under this model ARK3 is 1.4–2× cheaper at 10⁻⁶ on
the conduction cases and SANAA-ML keeps the lead at 10⁻³ on the heater and at 10⁻⁶ on the steep front. The counted model's
"5 f per solve" flatters SANAA relative to a real multigrid unless the complex-shift solve is as cheap as a real one. A
learned initial guess for the solves would save at most ~1 of the ~5 cycles per solve; not built.

## 6. SANAA-5: the three-step, order-5 member (17 Oct, night) — `novelty/HEM3_NOTE.md`

Same construction with three history levels; the strict order conditions with a cubic denominator have a unique
solution (Padé (2,3)), so the action still costs 3 shifted solves and one tangent per step is saved. Numerical stability
certificate on the split test equation: every tested point with |Δt λ_L| ≥ 0.1 is stable (330 000 points, max|ζ| 0.9875);
the only unstable pocket is the non-stiff oscillatory corner (|x| < 0.08, 0.1 ≤ |s| ≤ 3.2) that no three-step order-5
formula can avoid — unreachable for a conduction splitting, and not reached by the Burgers runs. (This is a certificate,
not Theorem D‴, which covers rHEM₂ on the whole half-plane.) Its action-free predictor is the quintic Hermite
extrapolation through the three levels (no u_tt, so the history-noise gain is 18|ΔtL| instead of |ΔtL|²: the noise
amplification of §2.5 is gone); its learned components are the same two (estimate MLP on α₃, 180-MAC/pt residual CNN,
θ = 0.2 — errors within 5% of θ = 0.1, cost −5…−18%).

Accuracy at equal Δt vs the order-4 scheme: heater 1.4× (T/16) → 5.2× (T/64) smaller, hot spot 3.6–4.3×, Burgers
smooth 2–8×, convective 2–6×; steep front 6× better at T/32 but 1.7–2.4× worse at T/64–T/128 (order reduction on the
front). No instability on any case at any ladder step. Cost at target error (1-D currency, M = 128):

| case | error | SANAA-ML (4) | SANAA-5 (exact) | SANAA-5-ML | SANAA-5, estimate only | ARK3 | ETDRK4 |
|---|---|---|---|---|---|---|---|
| heater | 10⁻³ | 317 | 254 | 278 | **218** | 1 472* | 2 028* |
| | 10⁻⁶ | 1 848 | 2 319 | 1 658 | **1 414** | 1 799 | 7 517 |
| | 10⁻⁷ | — | 3 821 | **2 198** | 2 309 | ≈ 4 000 | 12 967 |
| hot spot | 10⁻³ | 1 106 | 234 | 199 | **180** | 1 472* | 8 112* |
| | 10⁻⁶ | 5 013 | 6 855 | 4 229 | **3 186** | 4 466 | 27 708 |
| | 10⁻⁷ | — | 16 139 | 10 244 | **7 211** | ≈ 9 300 | 61 665 |
| Burgers steep | 10⁻⁶ | 5 409 | 8 878 | 6 926 | **6 069** | 6 136 | 19 544 |
| Burgers smooth | 10⁻⁶ | 1 610 | 1 607 | **1 162** | 1 292 | 932 | 2 915 |
| Burgers convective | 10⁻⁶ | 5 727 | 8 140 | 8 131 | 9 542 | **1 154** | 5 710 |

The learned predictor pays in the 1-D currency only where it removes a correction (heater T/64: 124 → 69 corrections);
elsewhere its 180 MAC/pt cost it (hot spot). In the 3-D currency it is free and SANAA-5-ML is the cheapest variant everywhere.

## 7. Grid refinement: where the orders of magnitude are — `R_refinement.png`, `R_refinement.md`

Same physics on M = 128, 256, 512, 1024 points. SANAA's step is set by accuracy and its cost at fixed error is flat in M;
the IMEX scheme's step is set by stability and shrinks with Δx (ARK3: Δt_max 7.9·10⁻³ → 3.6·10⁻³ → 1.6·10⁻³ on the
heater), so its cost at any error ≤ 10⁻³ doubles with every refinement; ETDRK4's and ROS3P's steps are accuracy-limited
on the heater (their cost is flat but 5–30× ours); on the hot spot ETDRK4 is stability-limited as well.

| cost at error, heater | M = 128 | M = 256 | M = 512 | M = 1024 |
|---|---|---|---|---|
| SANAA-5-ML @10⁻³ | 278 | 227 | 229 | ≈ 230 |
| ARK3 @10⁻³ | 1 472* | 2 944* | 5 888* | ≈ 11 800* |
| ratio | 5.3× | 13× | **26×** | **≈ 50×** |
| SANAA-5-ML @10⁻⁶ | 1 658 | 1 675 | 1 579 | — |
| ARK3 @10⁻⁶ | 1 799 | 2 944* | 5 888* | ≈ 11 800* |
| ratio | 1.1× | 1.8× | **3.7×** | **≈ 7×** |

Hot spot: SANAA-5-ML 199 → 176 → 168 at 10⁻³ against ARK3 1 472* → 2 944* → 2 944* (7–17×); at 10⁻⁶ 4 229 → 3 978 → 4 043
against 4 466 → 4 504 (1.1×). Against the schemes that are not stability-limited (ETDRK4, ROS3P, BDF4, SDIRK3) the
factor is 4–30× at every M and both tolerances.

**Where the structural limit is.** On a coarse grid at a moderate tolerance (M = 128, 10⁻⁶) the IMEX-RK step is both
stable and accurate enough, and its step costs 4 f + 3 real solves ≈ 19 f-equivalents: no scheme implicit in N can
beat that per step, and the fifth order only buys a factor 1.1–1.4 there. Everywhere stability binds — coarser
tolerances, finer grids, stiffer conduction, i.e. the regime the cluster cases are in — the factor is 7–50×, and it
grows with the grid.

## 9. 17 Oct afternoon — the ramp protocol, the production start, robustness, and the regenerated results

**Protocol change (every figure and table from here on).** The benchmark's "exact start" (SANAA's history from the
reference; the one-step schemes taking their first full step cold) is replaced by the lanes' **ramp for every scheme**:
the first step is taken as the substeps Δt/16, Δt/16, Δt/8, Δt/4, Δt/2 — one-step schemes then continue, SANAA builds its
history with its one-step member and pays for it. Two things forced this. (i) The exact start was unfair to the one-step
schemes on a start-up transient: on the hot spot ARK3's error at N = 64 is 2.1·10⁻⁵ cold and 1.5·10⁻⁶ ramped (ETDRK4:
3.9·10⁻⁶ → 2.5·10⁻⁷). (ii) It was *also* bad for us: the level at t = 0 (the un-smoothed spike) is not on the solution
branch the multistep formula interpolates, and it poisoned the first steps — starting the levels one step later
(`start_skip = 1`: levels Δt, 2Δt, 3Δt) cut SANAA-5's hot-spot error 25–135× (N = 16: 4.2·10⁻⁵ → 1.5·10⁻⁶; N = 64:
2.6·10⁻⁶ → 1.3·10⁻⁸) and is neutral elsewhere. Multistep competitors (BDF4, exp-AM4, exp-AB3, Enright-2, HEM₂) keep the exact history —
a start they get for free and we do not. The old rows are in `rows_exact/`; §3 and §7 above are the exact-start numbers
and are superseded by `SUMMARY.md`, `S_stiff.png/.md`, `R_refinement.png/.md`, `H_speedup.png`.

**The start was the hidden cost (fixed).** The start solves used a damped dense Newton — 128 tangents per iteration —
5 000–9 000 f-eq on the hot spot, as much as the whole run. Replaced by the production loop (spec §7): functional
corrections, L refreshed at the iterate after the first correction and whenever the rate exceeds 0.2, stiff-safe initial
guess (Taylor-2 unless its second-order term is large, then the rational guess), stop at 10⁻⁷(1 + ‖u‖), **substep
halving** on non-contraction / inadmissible state instead of a Newton fallback (Newton–GMRES inside the start burned
80 Krylov vectors per iteration on the S = 150 heater and stalled; halving costs ~130). Start cost now 400–900 f-eq
(hot spot 650–900, heater 400–550), 2 000 on the S = 150 heater at Δt = T/4 with 6 halvings. It is still the dominant
cost of a short coarse run (S1 at N = 8: 1 264 of 1 911), which is why `SUMMARY.md` and `H_speedup.png` also report the
**steady-state cost** (start removed) — what a long run pays.

**Robustness (adopted, counted).** (a) Inadmissible accepted states (u ≤ 0 with κ = u³) are rejected and the macro step
redone as one-step-member substeps (`nsubfb`; fixed the stiff hot spot S3 at N = 16: 4·10⁻² → 4·10⁻⁶). (b) Quasi-Newton
L-refresh in the corrections before the Newton switch (`nLrefresh`; S1 at N = 8 from a solver failure to 7·10⁻⁵).
(c) Learned-predictor fallback only when the rate is clearly worse than the carried one (ρ > max(0.5, 2·crate)): on the
convective Burgers case the slow rate is the iteration's, and redoing the step from the rational predictor was waste.
(d) `pred='auto'`: online selection between the action-free (learned) predictor and the rational one by measured cost
per step (8-step epochs, trial of the other candidate only when the current one needs ≥ 1.6 corrections per step).
The quintic predictor is noise-limited at fine steps on the convective Burgers case (2.4 corrections per step against
1.05 with the rational one — the 18|ΔtL| history-noise gain, §2.5); auto is −12…−22% there and +3…+8% elsewhere (its
exploration epochs in 16–128-step runs), so the flagship stays `SANAA5-ML` and auto is the documented option for
convection-dominated runs. Anderson mixing of the corrections (m = 1, 2) was tested in the start and in the steps:
nothing to gain with 2–3 corrections per step; not adopted.

**Two more production changes (16:00).** (e) **No Newton–GMRES in the main path**: a functional iteration that does not
contract after the L refreshes is a rejected step, redone as one-step-member substeps — every Newton switch measured was
the expensive path (convective Burgers at Δt = T/8: 12 300 → 3 400 f-eq and the error 4.6·10⁻⁵ → 6.2·10⁻⁷; S = 150
heater at T/4, rHEM₂: 21 000 → 2 900), nothing changes where Newton never engaged; the 3-D code therefore needs no
Krylov solver on the W-form operator. (f) **(f, u)-form algebra**: r, the correction term and the estimate's α are
evaluated as single Horner polynomials in X with N = f − Xu/Δt substituted (13 → 7–8 L-applications per step,
−5…−8 % cost, identical results). Tested and not adopted: a smaller predictor net (66 or 126 MAC/pt: cheaper at fine
steps in the 1-D currency, +60 % corrections at mid steps on the heater — the 180-MAC net stays; in the 3-D currency the
MACs are 0.1 f-eq per step anyway), an adaptive ramp (misjudges the hot spot at fine steps), θ = 0.35–1.0 (≤ 7 % and
unsafe on the convective case), refreshing L only on slow corrections (+30 % on S1).

**Tried after the regeneration (18 Oct, 01:00–02:00), not adopted.** (i) Forming the history levels with the scheme
itself at the half step (ramp to Δt, then SANAA-5 at Δt/2 from the ramp's own states) instead of pairs of one-step-member
solves: −5…−27 % at the coarsest steps, but the accuracy loss is not uniform (hot spot T/64: 1.9·10⁻⁸ → 4.2·10⁻⁸; S1 T/4:
1.6·10⁻³ → 2·10⁻²) — the scheme's first stencils then sit in the start-up transient; option `start_half='scheme'`.
(ii) `start_tol = 10⁻⁶`: −6…−10 % at 10⁻³ and identical errors on the conduction cases, but on the convective Burgers case
the coarse runs (one-step-member substeps) lose 45 % accuracy and the cost at 10⁻⁶ rises 3 391 → 4 042; kept at 10⁻⁷.
(iii) A deeper ramp (K = 5–7) does not move the hot-spot error floor (2.2·10⁻⁸ at T/128, 8.5·10⁻⁹ at T/256): with EXACT
history levels at (Δt, 2Δt, 3Δt) the error is *larger* (7·10⁻⁸ at T/128), so the floor is the multistep formula's own
error on the still-decaying transient, not the start — the one fix is a variable step (small early, large late), which is
the next frontier. K = 5 helps only the stiffer S3 (3.1·10⁻⁶ → 1.2·10⁻⁶ at T/64, +60 f-eq everywhere); not adopted.

**Per-step cost at steady state (final scheme; start excluded; per step, in f-equivalents).**

| case, Δt | scheme | f | J | L-appl. | solves | MAC/pt | corr./step | 1-D currency | 3-D currency |
|---|---|---|---|---|---|---|---|---|---|
| heater T/64 | SANAA-5-ML | 2.3 | 2.1 | 6.7 (3.3) | 3.44 (17.2) | 192 (12.8) | 1.10 | **37.8** | **25.1** |
| heater T/64 | SANAA-5 (exact pred./est.) | 3.3 | 3.0 | 19.0 (9.5) | 12.05 (60.2) | 0 | 2.00 | 76.1 | 76.1 |
| heater T/64 | SANAA-ML (order 4) | 2.7 | 2.4 | 9.1 (4.5) | 4.31 (21.5) | 80 (5.3) | 1.39 | 36.5 | 31.2 |
| heater T/64 | ARK3 | 4.0 | 0 | 8.0 (4.0) | 3.00 (15.0) | 0 | — | **23.0** | **23.0** |
| heater T/256 | SANAA-5-ML | 2.2 | 2.0 | 6.2 (3.1) | 3.18 (15.9) | 195 (13.0) | 1.02 | 36.2 | 23.4 |
| hot spot T/64 | SANAA-5-ML | 2.3 | 2.3 | 7.2 (3.6) | 3.79 (18.9) | 192 (12.8) | 1.21 | 39.9 | 27.2 |
| hot spot T/256 | SANAA-5-ML | 2.1 | 2.1 | 6.4 (3.2) | 3.34 (16.7) | 195 (13.0) | 1.08 | 37.1 | 24.2 |

(parentheses: the f-equivalents of that column; solves at 5, L-applications at 0.5, MACs at 2 flops / (30 or 3000 flops
per f-point).) So in the 3-D currency **SANAA-5-ML and ARK3 cost the same per step (23–27 against 23)**, with order 5
against 3 and no stability limit: the speed-up at fixed error is the ratio of step counts. In the 1-D currency the learned
predictor adds 13 f-eq per step (it still pays for itself: it saves 0.9 corrections against the rational predictor, whose
variant costs 76 per step). This is the structural floor of the design: one action (3 solves) per correction, ~1.1
corrections per step, two cached evaluations per step; nothing in the step is left that an exact method could drop.

**What the regenerated results say** (`SUMMARY.md`, `S_stiff.md`, `R_refinement.md`, `H_speedup.png`; total cost
with the start included | steady-state cost, i.e. the same run at the per-step rate after the start).

| SANAA-5-ML vs ARK3, cost ratio at equal error | 10⁻³ | 10⁻⁶ | 10⁻⁸ |
|---|---|---|---|
| heater (M = 128) | 1.4× \| 4.8× | 1.0× \| 1.2× | 2.8× \| 3.2× |
| hot spot (M = 128) | 0.3× \| 0.6× | 1.3× \| 2.3× | 2.1× \| 2.2× |
| Burgers smooth | 0.2× \| 0.1× | 0.7× \| 0.7× | 1.8× \| 1.8× |
| Burgers steep front | 0.3× \| 0.3× | 0.9× \| 1.0× | 1.9× \| 1.9× |
| Burgers convective (κ₀ = 0.02) | 0.06× \| 0.03× | 0.4× \| 0.3× | 1.1× \| 1.1× |
| S1 heater S = 150 | 3.5× \| 16× | 3.4× \| 5.1× | 3.6× \| 4.1× |
| S2 heater κ₀ = 10 | 3.1× \| 9× | 2.4× \| 3.6× | 3.3× \| 3.8× |
| S3 hot spot A = 5, κ₀ = 3 | 2.6× \| 18× | 1.4× \| 1.8× | 5.1× \| 5.4× |
| S4 heater κ₀ = 3, M = 256 | 2.9× \| 9× | 2.2× \| 3.0× | 3.7× \| 4.3× |
| heater M = 256 | 2.7× \| 9× | 1.5× \| 1.8× | 2.4× \| 2.6× |
| heater M = 512 | 5.3× \| 18× | 3.1× \| 3.8× | — |
| heater M = 1024 | **11×** \| 36× | **5.8×** \| 7× | — |
| hot spot M = 256 | 0.8× \| 2.3× | 1.3× \| 2.4× | 2.2× \| 2.3× |
| hot spot M = 512 | 3.1× \| 9× | 2.0× \| 3.7× | — |
| hot spot M = 1024 | **12×** \| 36× | **7.3×** \| 13× | 2.2× \| 2.3× |
| heater M = 2048 | **21×** \| 72× | **11×** \| 14× | — |

(`R_refinement.md`: SANAA-5-ML's cost at fixed error is flat in M — 1 128 / 1 128 / 1 127 / 1 127 at 10⁻³ and
1 983 / 1 998 / 1 911 / 2 052 at 10⁻⁶ on the heater for M = 128…1024 — while ARK3's doubles with every refinement,
1 564 → 3 036 → 5 980 → 11 868 → 23 644, its largest stable step 7.9·10⁻³ → 3.5·10⁻⁴ (M = 2048: SANAA-5-ML 1 127 /
2 067, i.e. 21× / 11×). The 10⁻⁸ ladders were capped at 10⁻⁷ for M ≥ 512 and at 10⁻⁶ for M = 2048.) Read it as three regimes. (1) **Mildly stiff, loose
tolerance** (the 128-point cases at 10⁻³…10⁻⁶): the IMEX step is already stable and cheap, our start-up (400–900 f-eq,
1–2 % of a 3-D run but up to half of a 4–16-step benchmark run) and our rejections on the convective cases dominate,
and ARK3 wins or ties — the convective Burgers case at 10⁻³ by 16×. (2) **Tight tolerance** (10⁻⁸ on every case):
order 5 against 3, 2–5×. (3) **Stiff** (S1–S4, refined grids): ARK3 is stability-limited and the factor is 2.4–3.5×
in total cost at 10⁻⁶ on S1–S4, 9–18× in steady cost at 10⁻³, and it doubles with every grid refinement: 11–12×
total at 10⁻³ and 5.8–7.3× at 10⁻⁶ on 1 024 points (36× / 7–13× steady). Against the schemes that are not stability-limited (ROS3P, BDF4,
SDIRK3, ETDRK4, exprb43) the factor at 10⁻⁶ is 3–25× on the stiff settings; at 10⁻³ the cheap L-stable Rosenbrock
ROS3P beats our total cost on S1–S4 (0.3–0.9×, start-up again) and loses 1–4× in steady cost. The per-step floor of
the table above is why the standard cases cannot show more: both schemes pay ≈ 23–27 f-eq per step in the 3-D currency,
so only the step count separates them.



## 10. 18 Oct, 01:00–03:00 — adaptive step size (constant-tolerance runs) — `A_adaptive.png`, `A_adaptive.md`

The scheme now runs at a **constant tolerance** (`Integrator.advance_adaptive`, `run_adapt.py`): the embedded estimate
of each step (sharp or learned) is the local error estimate; accept if e ≤ tol (1 + ‖u‖), step factor
0.9 (bound/e)^{1/6} in [0.2, 3] with a dead band [0.85, 1.4] (a step change re-grids the history), rejection otherwise.
Three pieces are specific to a multistep scheme and all are counted: (i) **re-gridding** — on a step change the three
history levels are re-interpolated at the new spacing by quintic Hermite interpolation through three stored levels
(error O(h⁶)), f and Jf + f_t at the new levels evaluated, the lagged estimate rescaled by (h_new/h_old)⁶; growth is
limited by the stored span (up to 10 levels kept); (ii) **start rejection** — the ramp start carries a Richardson check
of its first two substeps (one extra one-step solve of 2 h_sub) against the error-per-unit-step budget, and is redone at
a smaller step while it fails; if the first multistep step is still rejected the start is redone again (the history
itself carries the error); (iii) the first step is taken from the tolerance, h₀ = (T/16)(tol/10⁻³)^{1/6}. Competitors
with an estimate: ARK3 with an embedded second-order combination of its own stages (b̂ with Σb̂ = 1, Σb̂c = ½, b̂₃ = 0;
no extra stage), ROS3P with the Lang–Verwer embedded weights (verified order 2 on the heater). Same controller for all.

**Result (work-precision, cost at the achieved error; `A_adaptive.md`).** SANAA-5-ML against ARK3: at 10⁻⁶ 2.4–2.7× on
the hot spot, S1, S2; 1.0–1.6× on the heater, S3, S4, steep Burgers; 0.4–0.9× on smooth and convective Burgers; at 10⁻⁸
2.4–11× everywhere (S4 11×, S1 8×, S2 6×, S3 5×, hot spot 5×, heater 3×); at 10⁻³ ARK3 wins on 6 of 9 (the start
search). Against ROS3P 3–8× at 10⁻⁶ and 7–16× at 10⁻⁸. (Start-rejection step factor r^(−1/2): one Richardson restart
instead of three on the hot spots, −8 %.) The adaptive SANAA run costs 1.2–2× more than the best
constant-step run at the same error on these short cases (the start search, 7–22 re-grids, ~1.8 corrections per step
right after a re-grid against 1.1 at constant step), while ARK3's adaptive run is as efficient as its constant-step one;
the qualitative picture of §9 is unchanged. What the capability buys is not the cost on these 16–512-step cases but
the production behaviour: the error tracks the tolerance (hot spot: 3.6·10⁻⁹ at tol 10⁻⁸ against an uncontrolled floor
of 8.5·10⁻⁹ at constant step), transients are handled by the controller instead of by hand, and no N has to be chosen.
**Variable-step member (03:30, `hem3_varstep.py`, option `varstep=True`, registry `SANAA5-VS`).** The strict order
conditions of the three-step member were solved for arbitrary step ratios ω₁ = h_{n−1}/h_n, ω₂ = h_{n−2}/h_n (nodes
−(ω₁+ω₂), −ω₁, 0, 1, 1′) with E free: **the system is uniquely solvable for every ratio tried (0.25–4) and E and P
are the same Padé (2,3) pair for all of them** — only the N-weights, the estimate's α and EW_ω and the predictor weights
move with the nodes (a 16×16 + three small solves per distinct ratio pair, cached). So a step change costs no new
shifted-solve set-up, the A-/L-stability in L is unchanged, and no history interpolation is needed. Verified: identical
to SANAA-5-ML on uniform steps; on a prescribed ratio pattern (1, 2, 0.7) applied in the smooth part of the hot spot
the error equals the uniform run's (1.9·10⁻⁸ at T/64, 8.5·10⁻⁹ at T/256); applied inside the start-up transient, large
ratios (≥ 2) amplify the transient error (order drops to ≈ 1.5 there — a variable-step multistep fact: keep ratios in
[0.5, 1.5] on transients). In the adaptive runs it matches the re-gridding version in cost and error (hot spot 10⁻⁸:
5 763 vs 5 743; S1 10⁻⁸ with ratios in [0.5, 1.5]: 9 212 vs 10 161; hot spot 10⁻⁶: 3 977 vs 3 019 — the learned
components are switched off on the 2–3 non-uniform steps after every change, so half the steps run exact there).
Open: train the learned estimate/predictor with the ratios as inputs (then the variable-step member is strictly better
than re-gridding), and a cheaper start search.

## 8. Files

`ml/features.py` (features, action-free predictor, data loader), `ml/nn.py` (numpy CNN/MLP, periodic and dilated
convolutions, Adam, early stopping), `ml/data.py` (training families), `ml/train_estimator.py`, `ml/train_predictor2.py`
(sizes tiny/small/medium/dilated), `ml/models/*.pkl`, scheme options in `schemes.RHEM2`: `pred='ml'|'quartic'`,
`est='ml'`, `pred_size`, `pred_fallback`, `L_at='iterate'`, `rho_first`, `first_step='estimate'`, `est_check`;
registry `SANAA-ML` (66-MAC net `tiny2_all`, estimator `estimator_all`), `SANAA-mlEst`, `SANAA-mlPred`, `SANAA-quartic`; order 5: class `RHEM3`, `rHEM3` (exact), `rHEM3-quintic`, `SANAA5-ML` (`small_h3` + `estimator3`), `SANAA5-mlEst`; data `ml/data/*_hem3.pkl`, `ml/train_predictor3.py`, `ml/train_estimator3.py`; refinement `run_refine.py`, `plots_refine.py`;
`ml/run_ml_ladders.py`, `ml/plots_ml.py`; phase 2: `mg1d.py` (multigrid + backend), `run_mg.py`, `ml/plots_mg.py`, `rows_mg_*.csv`.
