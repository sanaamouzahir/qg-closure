# SANAA-5: the three-step, order-5 member (17 Oct 2026, night)

**What it is.** (Start-up and robustness: `RHEM2_DEPLOY_SPEC.md` §5, §7, rev. 17 Oct 15:00.) The same construction as rHEM₂(E₃) — a rational Hermite exponential multistep formula, W-form, one
shared-denominator action per vector, functional corrections with the observed-rate switch, the estimator-coupled stop
rule, L at the predicted state refreshed at the iterate, first step from the embedded estimate — with **three** history
levels. Nodes (−2, −1, 0, 1, 1′): N at the three old levels and the new one, Ṅ at the new level only. The strict order
conditions (exact for u = t^k, k ≤ 4, identically in x; exact on t⁵ at x = 0) with a cubic denominator have a **unique**
solution, and it is the Padé (2,3) denominator (`hem_coefficients.HEM3_Q23`, verified to 1.7·10⁻¹⁶):

    E   = 1 − (3/5)x + (3/20)x² − (1/60)x³          P   = 1 + (2/5)x + (1/20)x²
    EW₁ = 307/540 − (3/20)x + (1/60)x²              EW₀ = 19/40 + (1/20)x
    EW₋₁ = −1/20                                     EW₋₂ = 7/1080
    EW_d = −19/180 + (1/60)x                         EW_ω = 3/10   (embedded estimate, see below)

Classical order 5 (strict 4), the same 3 shifted solves per action (one real pole, one complex pair), and one tangent
less per step than rHEM₂ (Ṅ is not needed at the old levels). No order-6 member exists with a cubic denominator (the
four-step strict system is over-determined for every degree pattern tried, and no cubic on a fine grid admits one).

**Embedded estimate.** α₃ = −(1/36)N_{n−2} + (1/4)N_{n−1} + (1/4)N_n + (1/2)ΔtṄ_n − (17/36)N_{n+1} + (1/6)ΔtṄ_{n+1}
(the unique combination of the six data that annihilates N ∈ P₄ and equals Δt⁵N⁽⁵⁾ on P₅), and
e_est = Δt‖E⁻¹(X)·(3/10)·α₃‖ — one action, same recipe as rHEM₂'s (EW_ω = −(step residual on u = t⁵)/x).

**Predictors.** Rational (one action): N^P = −½N_{n−2} + 3N_{n−1} − (3/2)N_n + 3ΔtṄ_n,
ΔtṄ^P = −(5/4)N_{n−2} + 7N_{n−1} − (23/4)N_n + (11/2)ΔtṄ_n (cubic through the three levels and Ṅ_n), then the W-form
action. **Action-free quintic Hermite extrapolation** of u through the three levels (values and f):
u_Q = 10u_{n−2} + 3Δtf_{n−2} + 9u_{n−1} + 18Δtf_{n−1} − 18u_n + 9Δtf_n (exact on P₅; error Δt⁶u⁽⁶⁾/20). It needs no
u_tt, so its history-noise gain is 18|ΔtL| instead of the |ΔtL|² of the order-4 quartic predictor — the noise
amplification that kept rHEM₂-ML at 1.35 corrections per step is gone. The learned residual (66-MAC/pt CNN on 10
channels, target (u_{n+1} − u_Q)/max|u_Q − u_H|) halves its error at coarse and medium steps.

**Stability (numerical certificate, `c22` scan in the session log).** In L alone, P/E is the Padé (2,3) approximant:
A-stable and L-stable (sup|P/E|(iy) = 1, |P/E|(−10⁵) = 3·10⁻⁵). On the split test equation u′ = λ_L u + λ_N u
(x = Δtλ_L real ≤ 0, s = Δtλ_N complex, Re(x + s) < 0), the characteristic polynomial
[E − sEW₁ − s(x+s)EW_d]ζ³ − [P + sEW₀]ζ² − sEW₋₁ζ − sEW₋₂ was scanned over 465 192 points (x ∈ {0} ∪ −[10⁻³, 10⁴],
|s| ∈ [10⁻³, 10⁴], 91 arguments): **for every x ≤ −0.1 all 329 511 points are stable, max|ζ| = 0.9875.** The only
unstable pocket is |x| < 0.08 with 0.1 ≤ |s| ≤ 3.2 and s complex (max|ζ| = 1.06): the Adams-like finite stability region
of the N-treatment when there is *no* stiff part — a three-step order-5 formula cannot be A-stable in N (Dahlquist).
For a conduction splitting (L = the conduction Jacobian) the modes with |ΔtL| < 0.08 are the smooth ones, on which
N = f − Lu is small, so the pocket is not reached; the Burgers runs (convective N) did not reach it either at any tested
step. This is a numerical certificate on the stiff regime, not a theorem; Theorem D‴ (whole half-plane) is for rHEM₂ only.

**Results, 17 Oct 20:00 (ramp protocol for every scheme, start-up included; `bench1d/SUMMARY.md`, `S_stiff.md`,
`R_refinement.md`).** SANAA-5-ML against ARK3 at 10⁻³ / 10⁻⁶ / 10⁻⁸: heater 1.4× / 1.0× / 2.8×, hot spot 0.3× / 1.3× /
2.1×, Burgers smooth 0.2× / 0.7× / 1.8×, steep 0.3× / 0.9× / 1.9×, convective 0.06× / 0.4× / 1.1×; stiff ensemble S1–S4
2.6–3.5× / 1.4–3.4× / 3.3–5.1× (steady-state view 9–18× / 1.8–5× / 3.8–5.4×). Per step SANAA-5-ML costs 23–27 f-eq in the
3-D currency against ARK3's 23; the difference is the step count only. Errors at equal Δt vs rHEM₂ unchanged from the
paragraph below; the production configuration and the start are in `RHEM2_DEPLOY_SPEC.md` §5, §7, §14.

**Results, 17 Oct night (superseded protocol: exact start; kept for the equal-Δt comparison with rHEM₂).** Errors at equal Δt vs rHEM₂: heater 1.4× (T/16) →
2.6× (T/32) → 5.2× (T/64) smaller (order 4.5–4.9 observed); hot spot 3.6–4.3× smaller at every Δt; Burgers smooth 2–8×,
convective 2–6×; Burgers steep front 6× better at T/32 but 1.7–2.4× worse at T/64–T/128 (order reduction on the front).
Costs per step equal to rHEM₂'s (2 corrections at fine steps). No instability on any case at any step of the ladders.
With the learned estimate and the quintic + learned predictor (`SANAA5-ML`, θ = 0.2): see `bench1d/ml/ML_RESULTS.md` §8.
