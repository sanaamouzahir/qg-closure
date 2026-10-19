# rHEM₂(E₃) — deployment specification for the 3-D lanes

*Sanaa / Claude, 15 Oct 2026 (rev. 16 Oct 13:40: functional corrections; corrections F.1–F.7 of LANES_RESPONSE_v1.md: W_d limit, inner tolerance, predictor multigrid, two-half-step start, tangent weight; **rev. 16 Oct 20:30: §5 contraction test without the tangent, §7 first step from the embedded estimate, §13 the learned components — see `bench1d/ml/ML_RESULTS.md`**). This is the scheme to try on the stability-constraining cluster cases. Everything below is
the production form validated in the 1-D benchmark (`bench1d/`, class `RHEM2` in `schemes.py`, `inv_op` and `newton` in
`core.py`); the coefficients are exact rationals from `hem_coefficients.py` (`E_DEG3_RATIONAL`, `two_step`, `one_step`,
`estimator`). Nothing here is a rounded value.*

---

## 0. What it is, in one paragraph

A two-step, fourth-order time integrator for u' = f(u, t) with a stiff linear part L (the conduction Jacobian) split off:
N(u) = f(u) − L u. It is **implicit in N** (one Newton solve per step, normally one correction) and treats L through
**rational** matrix functions with the single cubic denominator

    E(x) = 1 − (11/16) x + (5/24) x² − (1/32) x³ ,   x = Δt·L ,

so every matrix function in the step is applied as **one real + one complex-pair shifted heat solve** — that is the
multigrid part: the only linear algebra the scheme needs is solves of (I − γΔtL) w = v for three fixed complex
numbers γ. No φ-functions, no Krylov exponentials. Stability: zero-stable for every x; unconditionally stable in the
split in the sense that for the scalar test u' = (z_L + z_N)u with Re z_L ≤ 0 the step is stable **exactly** on
Re(z_L + z_N) < 0 (strict sum-stability, proved for E₃ on the complex half-plane — Theorem D‴ in
`SUM_STABILITY_PROOF.md`). Cost in 1-D at equal error (production mode of §5): the cheapest scheme of the field below ≈5·10⁻⁷ on the conduction
problems, a tie with the IMEX-RK ARK3 at 10⁻⁵–10⁻⁶ (ARK3 is 1.5–3× cheaper above that), ahead of ETDRK4, exprb43, ROS3P,
BDF4, SDIRK3 and exp-AM4 everywhere.

## 1. The formula

W-form (**implement this one**; the E-form below it is for reference only and must not be implemented — it has
condition number ~|x|³ and fails in double precision at |x| ≳ 10³):

    u_{n+1} − Δt W₁(X) N(u_{n+1}) − Δt² W_d(X) Ṅ(u_{n+1})  =  (P/E)(X) u_n + Δt W₀(X) N_n + Δt W₋₁(X) N_{n−1}

    X = Δt L ,   W_*(x) = EW_*(x) / E(x) ,   N(u) = f(u, t) − L u ,   Ṅ(u) = J(u) f(u) + f_t(u) − L f(u)

(E-form, reference: E(X)u_{n+1} − Δt EW₁(X)N_{n+1} − Δt² EW_d(X)Ṅ_{n+1} = P(X)u_n + Δt EW₀(X)N_n + Δt EW₋₁(X)N_{n−1}.)

Because every weight has the same denominator, every vector that needs weights is formed as

    E(X)⁻¹ [ Σ_* EW_*(X) v_* ]   =   one Horner pass of L-applications  +  ONE partial-fraction action (3 solves).

## 2. Coefficients (exact), poles, residues, checks

Polynomials as coefficient lists in increasing powers of x:

| | coefficients | degree |
|---|---|---|
| E | [1, −11/16, 5/24, −1/32] | 3 |
| P | [1, 5/16, 1/48] | 2 |
| EW₁ | [29/48, −5/24, 1/32] | 2 |
| EW₀ | [5/12, 1/48] | 1 |
| EW₋₁ | [−1/48] | 0 |
| EW_d | [−1/8, 1/32] | 1 |
| EW_ω (error estimate) | [7/48] | 0 |

Partial fractions of 1/E:  1/E(x) = Σ_k A_k /(x − ρ_k), A_k = 1/E'(ρ_k):

| k | pole ρ_k | residue A_k | shift γ_k = 1/ρ_k (per unit Δt) | weight c_k = −A_k/ρ_k |
|---|---|---|---|---|
| 1 | 2.885665842 | −3.762201808 | 0.346540471 | 1.303755193 |
| 2 | 1.890500411 + 2.741405338 i | 1.881100904 − 0.682863844 i | 0.170479758 − 0.247211868 i | −0.151877595 + 0.581444933 i |
| 3 | conj(ρ₂) | conj(A₂) | conj(γ₂) | conj(c₂) |

so that

    E(X)⁻¹ v  =  c₁ (I − γ₁ Δt L)⁻¹ v  +  2 Re[ c₂ (I − γ₂ Δt L)⁻¹ v ] .

Checks to put in the first identity cell:
- 1/E(−3) = 0.172972973 = Σ_k A_k/(−3 − ρ_k) (real part; imaginary parts cancel to round-off).
- At x = 0 (L = 0) the weights are W₁ = 29/48, W₀ = 5/12, W₋₁ = −1/48, W_d = −1/8, P/E = 1: **the scheme reduces to
  Enright's k = 2 second-derivative multistep formula** u_{n+1} = u_n + Δt(29/48 f_{n+1} + 5/12 f_n − 1/48 f_{n−1}) − (Δt²/8) f'_{n+1}.
  The benchmark verifies |rHEM₂(L=0) − Enright₂| = 5·10⁻¹⁵.
- Large-|x| behaviour: W₁ → −1/x, W_d → −1/x², P/E → −2/(3x) (so the stiff components are solved implicitly and damped).

## 3. The 1/E action and the multigrid

The scheme needs, per action, one solve of (I − 0.34654 Δt L) w = v (real) and one solve of (I − (0.17048 − 0.24721 i) Δt L) w = v
(complex). These are heat-type systems with the same operator L as an implicit heat step; the multigrid preconditioner that
is already built is the solver for them. Three requirements:

1. **The multigrid is used as a solver, not as a preconditioner.** The 1/E action sits inside the Newton tangent that GMRES
   applies, so it must be a fixed linear operator: converge every shifted solve to relative residual
   min(10⁻³, 0.05·θ·e_est/‖u‖) with a floor of 10⁻¹⁰ (count the V-cycles); a plain 10⁻³ inner tolerance — adequate for a
   preconditioner — is NOT adequate here. If that needs more than ~8 cycles, switch GMRES to FGMRES and use a fixed
   cycle count — then re-check identity cell (c) below (errors must still match to 3 digits). The predictor's action is the
   same solves and uses the same multigrid (today it runs unpreconditioned, up to 280 CG iterations per step: A4).
2. **The complex shift.** Two acceptable implementations: (a) run the same V-cycle in complex arithmetic (the operator
   I − γΔtL with Re γ > 0 and L ≤ 0 has eigenvalues with real part ≥ 1, so damped Jacobi / Gauss–Seidel smoothers and the
   coarse-grid correction work unchanged — this is the recommended route in JAX, dtype complex128); (b) the real block form
   [[I − aΔtL, bΔtL], [−bΔtL, I − aΔtL]] [w_r; w_i] = [v_r; v_i] with γ = a + ib, solved by GMRES preconditioned by two
   real-shift V-cycles. The 1-D benchmark charged the complex solve as two real solves (3 solves per action in total);
   measure the actual V-cycle counts on the cluster and report them.
3. **Variable coefficients.** L = ∂(conduction)/∂u at the predicted state (κ = u³ varies 64× across the hot spot); the
   multigrid must take the frozen-coefficient operator of the current step (it is rebuilt once per step, after the
   predictor — §4 step 5).

Per step, normal operation (functional corrections, §5): 1 action (predictor) + 1–2 (residuals) + 1 (error estimate)
≈ 3–4 actions ≈ 10–13 solve-equivalents, one f, three tangents. The heater at Δt = T/32 measured 13.4 solves per step;
when the local contraction test sends a correction to Newton–GMRES, add one action per Krylov vector (k ≈ 4–6).

## 4. The step (constant Δt)

State carried between steps: u_n, u_{n−1}; cached f_n, f_{n−1}; cached (Jf + f_t)_n; the previous step's error estimate
e_prev (a norm) and the Newton contraction rate `crate` (init 1.0).

```
1  L  ← L(u_n);  X-apply(v) := Δt·L·v
2  N_n ← f_n − L u_n ;  N_{n−1} ← f_{n−1} − L u_{n−1} ;  Ṅ_n ← (Jf + f_t)_n − L f_n
3  r  ← P(X) u_n + Δt EW₀(X) N_n + Δt EW₋₁(X) N_{n−1}               (combine the vectors by power of X, then Horner)
4  predictor (explicit Hermite extrapolation of N and Δt·Ṅ to t_{n+1}):
       N^P ← N_{n−1} + 2Δt Ṅ_n ;   (ΔtṄ)^P ← 2N_{n−1} − 2N_n + 3Δt Ṅ_n
       u^P ← E(X)⁻¹ [ r + Δt EW₁(X) N^P + Δt EW_d(X) (ΔtṄ)^P ]                    ← action 1
   guard: if u^P is inadmissible (u ≤ 0, NaN) or ‖u^P − u_n‖ > 3‖u_n − u_{n−1}‖ + ½‖u_n‖ :
       u^P ← 2u_n − u_{n−1} if admissible else u_n
5  re-form with L ← L(u^P): repeat 1–3 with the new L (cheap: L-applications only; the multigrid operator is rebuilt here)
6  residual   G(u) = u − E(X)⁻¹ [ r + Δt EW₁(X) N(u) + Δt² EW_d(X) Ṅ(u) ]                       ← 1 action per evaluation
   tangent    J_G v = v − E(X)⁻¹ [ Δt EW₁(X)(J(u) − L)v + Δt² EW_d(X)( (J(u) − L) J(u) v + H(u)[v] f(u) ) ]   ← 1 action per Krylov vector
              with H(u)[v] f = d/dε J(u + εv) f(u) |_{ε=0}  (in JAX: jax.jvp of the map u ↦ jvp(f, u, f0) in direction v)
7  corrections from u^P (§5): functional correction u ← u − G(u) while the local contraction estimate ρ ≤ 0.5, otherwise a
   Newton step with GMRES on J_G (no restart, rtol 10⁻⁹ as validated; no preconditioner — J_G ≈ I with L at the predictor);
   stopped by the rule of §5. On failure (no convergence in 10 corrections, GMRES stagnation, inadmissible iterate): halve Δt
   and restart the run from the last accepted state (constant-step multistep: the history must be rebuilt — §7).
8  error estimate at the accepted u_{n+1} (§6); store f(u_{n+1}) and (Jf + f_t)(u_{n+1}) — they are the next step's cached data.
9  shift the history.
```

Every quantity that needs weights goes through ONE E⁻¹ action. Never apply W₁, W₀, W₋₁, W_d, P/E separately (that was the
first implementation: 5 actions where 1 suffices, 174 solves per step instead of 24).

## 5. The corrections and when to stop them (production rule)

Each correction starts from the residual g = G(u) (one action). The Picard update is δ_P = −g, taken as the update
(no linear solve) while the functional iteration contracts; non-contraction is decided by the **observed contraction**
(rev. 17 Oct 16:00: it leads to an L refresh, then to a rejected step — see the bullets below; the Newton–GMRES switch
of the earlier revisions is kept as the option `newton_switch=True` only)

    ρ_k = ‖δ_k‖ / ‖δ_{k−1}‖   for k ≥ 2 ;   switch when ρ_k > 0.5.

(rev. 16 Oct 20:30: the tangent-based bound ρ = (29/48)Δt‖(J−L)δ_P‖/‖δ_P‖ of the previous revision is no longer computed.
With L at the predictor and L the exact conduction Jacobian it is identically zero at the first correction, so it could
never fire there, and at later corrections the observed ratio is the actual contraction; the bound was triggering
spurious Newton switches at coarse steps — steep Burgers front, Δt = T/16: 14 switches → 0, cost −62%, same error. The
first correction is always functional; a non-contracting first correction costs one extra functional correction before
the switch. Theorem/Proposition W still bound the contraction by (29/48)Δt‖J − L‖; the test just measures it.)

Stop test after correction k (CVODE's contraction-rate test with the tolerance replaced by θ·e_est):

    stop if  rate_k · ‖δ_k‖ ≤ θ · e_prev ,   θ = 0.1
    rate_1 = min(1, crate)  (the carried rate of the mode: crate for functional, crate_N for Newton)
    rate_k = ‖δ_k‖ / ‖δ_{k−1}‖  for k ≥ 2 ;  after the 2nd correction:  crate ← max(0.3·crate, rate_2)   (one crate per mode)

- e_prev is the embedded local-error estimate of the previous accepted step (§6), in the same norm as ‖δ‖ (one norm
  everywhere; the benchmark uses the plain 2-norm of the state vector).
- The first step after a start (no lagged estimate yet) **evaluates the embedded estimate at the predictor** (one f, one
  tangent, one action: α of §6 formed with N(u^P), Ṅ(u^P)) and runs these corrections with it; only if they fail to
  contract is the step solved by damped full Newton from the predictor to ‖δu‖ ≤ 10⁻⁹(1 + ‖u‖) (rev. 16 Oct 20:30: the
  Newton start was 40–90% of a whole 1-D run at Δt ≥ T/16; the estimate-first start matches it to the printed digits on
  the five cases and falls back to it on the unresolved hot-spot start at Δt ≥ T/8).
- Validated behaviour (1-D): identical error to full Newton at every step size on the heater, the hot spot and the Burgers
  cases (to the printed digits; at most 4% lower on the heater), two functional corrections per step for N ≥ 16, no Newton
  fallback on the conduction problems for N ≥ 16; on the convective Burgers front the fallback engages at Δt ≥ T/16
  (convective CFL ≳ 1.6, i.e. ρ > 0.5), as Proposition W predicts.
- The observed-rate switch keeps the convective safety: steep Burgers front at N = 128 gives 1.67·10⁻⁷ (the earlier
  carried-rate-only variant, which had no switch at all, stalled at 2.3·10⁻⁶).
- **Quasi-Newton refresh (17 Oct, adopted; SANAA-5 and rHEM₂ with `L_at='iterate'`):** when the functional iteration
  does not contract (ρ_k > 0.5), L is first refreshed at the current iterate (the frozen L is stale on a transient;
  with L = J_cond(u_k) the iteration contracts again), at most 3 times per step, before the switch to Newton–GMRES
  (counter `nLrefresh`). On the S = 150 heater at Δt = T/8 this turned a solver failure into 7·10⁻⁵ at ≈ 800 f-eq.
- **No Newton in the main path (17 Oct 16:00, adopted — `newton_switch = False`).** When the functional iteration
  does not contract after the L refreshes, the step is **rejected** and redone as one-step-member substeps (h/16, h/16,
  h/8, h/4, h/2; the substep fallback of §7), instead of switching to Newton–GMRES on the W-form operator. Measured:
  every switch to Newton–GMRES was the expensive path — convective Burgers at Δt = T/8: 12 300 → 3 400 f-eq *and* the
  error 4.6·10⁻⁵ → 6.2·10⁻⁷ (the substeps resolve the convection); at T/16: 8 700 → 4 300; S = 150 heater at T/4
  (rHEM₂): 21 000 → 2 900; steep Burgers at T/8: 23 000 → 6 600. Unchanged wherever Newton never engaged (all standard
  runs at N ≥ 32). Consequence for the 3-D code: **the production scheme needs no Krylov solver on the W-form operator
  at all** — only the shifted conduction solves, functional corrections, L refreshes and step rejection.
- **(f, u)-form algebra (17 Oct 16:00, adopted — `fform = True`; identical results to the printed digits).** The known
  right-hand side r = P(X)u_n + Δt EW₀(X)N_n + ⋯ and the correction term Δt EW₁(X)N(u) + Δt² EW_d(X)Ṅ(u) are evaluated
  with N_k = f_k − X u_k/Δt and Ṅ = (Jf + f_t) − X f/Δt substituted, i.e. as ONE Horner polynomial in X on combined
  coefficient vectors, instead of forming the N-vectors first: r costs 2 L-applications instead of 6 (rHEM₂: 2 instead
  of 4), each correction 3 instead of 4, the estimate's α one instead of 2 + the N-vectors. Per step: 13 → 7–8
  L-applications; counted cost −5…−8 % at every N. The N-vectors are formed only on the paths that need them (rational
  predictor, first-step estimate).
- **Learned-predictor fallback trigger (17 Oct):** the step is redone from the rational predictor only when the observed
  rate is clearly worse than the carried one, ρ_k > max(0.5, 2·crate); a slow rate the carried rate already shows is the
  iteration's (convective Burgers at coarse Δt), not the predictor's, and redoing the step was wasted work.
- Do not use the no-solve "bound form" of the estimate (EW_ω(0)·Δt·‖α‖) inside the stop rule: it over-estimates the
  stiff components by ~|x|³/35 (your ladders; ~10³ on the 1-D hot spot) and lets the corrections stop early — measured on
  the 1-D hot spot at N = 16: error 9.0·10⁻⁴ with the bound form against 1.7·10⁻⁴ with the sharp one. This is a statement
  about the stop rule fed with the bound form, not about the estimator's own accuracy. Do not use a fixed single correction (PC1): 10× worse at the coarsest
  hot-spot steps, blows up at Δt = T/4 on the heater.

## 6. Embedded error estimate (sharp form, one action per step)

    α     = Δt Ṅ_n + ¼ N_{n−1} + N_n − (5/4) N(u_{n+1}) + ½ Δt Ṅ(u_{n+1})        (= 0 for N polynomial of degree ≤ 3 in t)
    e_est = Δt ‖ (7/48) · E(X)⁻¹ α ‖

N(u_{n+1}), Ṅ(u_{n+1}) use the step's L (from the predictor) and the f, Jf + f_t at u_{n+1} that are cached for the next
step, so the estimate costs one action and a few L-applications. Validated against the true local error (one step from
exact history vs Radau rtol 10⁻¹²): ratio e_est/e_true = 0.84, 1.24, 1.28, 1.29 at N = 16, 32, 64, 128 on the heater;
2.5 → 1.55 on the hot spot (its violent initial transient). Use it for the stop rule and for monitoring/rejection; **not**
for continuous step-size adaptation — the two-step coefficients are derived for constant Δt (a variable-step variant is not derived).

## 7. Start-up (rev. 17 Oct 15:00 — the production start; supersedes the 16 Oct rule)

**Protocol.** Every scheme in the benchmark now starts the same way, the lanes' **ramp**: the first step [0, Δt] is taken
as the substeps Δt/16, Δt/16, Δt/8, Δt/4, Δt/2 (they sum to Δt); one-step schemes then continue with constant steps,
and SANAA builds its history with its one-step member. The old "exact start" (history from the reference) is gone from
every figure: it gave the one-step competitors their worst case (a first full step on the hot-spot transient: ARK3's
error 6–14× larger than with the ramp) and gave us free history. All costs below include the start.

**Where the history levels sit (`start_skip = 1`, adopted).** After the ramp the one-step member takes **one more macro
step (two half-steps)** before the levels are formed, so the multistep formula starts from the levels (Δt, 2Δt) (rHEM₂)
or (Δt, 2Δt, 3Δt) (SANAA-5) — never from t = 0. On a start-up transient the level at t = 0 is not on the smooth solution
branch the formula interpolates, and it poisons the first steps: hot spot, SANAA-5, N = 16: error 4.2·10⁻⁵ with the
t = 0 level, 1.5·10⁻⁶ without (N = 64: 2.6·10⁻⁶ → 1.3·10⁻⁸). Neutral on the heater and the Burgers cases (same error to
three digits, +3–7% cost). Two half-steps per skipped macro step, not one full step (one full step loses 5–40× accuracy
on the hot spot). So: 5 + 2 (rHEM₂) or 5 + 4 (SANAA-5) one-step-member solves per start.

**The one-step member (same E, Padé (2,2) Hermite–Obreschkoff form):**

    u₁ − Δt W₁⁽¹⁾(X) N(u₁) − Δt² W_{d1}(X) Ṅ(u₁) = (P/E)(X) u₀ + Δt W₀⁽¹⁾(X) N₀ + Δt² W_{d0}(X) Ṅ₀

| | coefficients (numerators over the same E) |
|---|---|
| P | [1, 5/16, 1/48] |
| EW₁⁽¹⁾ | [1/2, −5/24, 1/32] |
| EW₀⁽¹⁾ | [1/2, 1/48] |
| EW_{d0} | [1/12] |
| EW_{d1} | [−1/12, 1/32] |

(at x = 0: u₁ = u₀ + Δt(f₀ + f₁)/2 + Δt²(f'₀ − f'₁)/12, local error O(Δt⁵).) For SANAA-5 the one-step member is built
from its own cubic E the same way (`one_step(E)`).

**How each start solve is done (the production loop; never a dense Jacobian).**
- Initial guess: Taylor-2, u₀ + h f₀ + ½h² (Jf + f_t)₀ (both vectors are already cached), **unless** its second-order
  term exceeds 0.2× the first (a stiff transient: the explicit series overshoots — on the S = 150 heater the guess was
  25% off); then the rational guess: the one-step member evaluated with the old-level N, Ṅ in place of the new ones
  (one action; exact for constant N; the stiff part goes through E⁻¹P). Extrapolated guesses (Hermite through the
  previous substep) were tried and are worse: a stiff transient is not polynomial, the extrapolation overshoots.
- Functional corrections δ = −G(u) with the observed-rate test, **L refreshed at the iterate after the first correction
  and whenever ρ_k > 0.2** (at most 3 refreshes; a refresh is a new r and 1/E operator, no extra G evaluation — the
  refresh is applied before the next G, not by recomputing the current one). The refresh is what makes these solves
  cheap: with L frozen at u₀ the rate on the hot-spot transient is 0.3–0.45 (8–16 corrections); refreshed it is ≈0.02.
- Stop: rate·‖δ‖ ≤ 10⁻⁷ (1 + ‖u‖), rate = 1 at the first correction (no contraction evidence yet). 10⁻⁶ changes no
  benchmark error at targets ≥ 10⁻⁸ (it shows at 10⁻⁹ on the weakly diffusive Burgers case); 10⁻⁸ costs 5–8% more.
- If the corrections do not contract after the refreshes (ρ > 0.5), or the result is non-finite or inadmissible
  (u ≤ 0 with κ = u³): **the substep is halved** (step rejection, depth ≤ 4; counter `nstarthalve`). A Newton–GMRES
  fallback inside the start was tried and removed: on the S = 150 heater at Δt = T/8 it burned 80 Krylov vectors per
  iteration and stalled (cost 17 000 → 2 200 with halving instead). The main steps keep their Newton–GMRES switch.
- Measured start cost (1-D, 128 points, both members): hot spot 650–900 f-eq, heater 400–550, steep Burgers 500–1 200,
  S = 150 heater at Δt = T/4 ≈ 2 000 with 6 halvings. The old damped dense Newton start cost 5 000–9 000 (128 tangents
  per iteration) — that was the "start costs 9 000" of the 17 Oct morning note; it is gone.

**Rejection of a macro step (`substep_fallback`, adopted).** If a production step throws (solver failure) or returns a
non-finite or inadmissible state, the macro step is redone as the ramp of one-step-member substeps (h/16, h/16, h/8,
h/4, h/2), the history stays uniform, the cost is counted (`nsubfb`), and the next step starts as a first step
(estimate at the predictor). This is what fixed the stiff hot spot S3 at N = 16 (an accepted state with u < 0 had given
an error of 4·10⁻²; now 4·10⁻⁶).

**Multistep competitors (BDF4) keep the exact history** under the ramp protocol — a start they get for free and SANAA
does not; the comparison is conservative for SANAA (counter `nexactstart` says when it happened).

## 8. What NOT to change (each was tried as an ablation, heater, 1-D)

| variant | effect |
|---|---|
| E-form instead of W-form | GMRES "converges" to a wrong answer at \|x\| ≳ 10³ (cond ~\|x\|³); unusable |
| L at u_n instead of at the predictor | Krylov vectors per solve 5 → 28, cost 1.5–2× |
| chord Newton (Jacobian frozen at u_n, refreshed) | fails at the three coarsest steps, 7× cost where it works |
| Ṅ term dropped (values-only formula) | order 4 → 1 on Prothero–Robinson, → 3 on conduction |
| Hessian term dropped from the tangent | same error, 20% cheaper at one correction per step, 8% dearer at the coarsest steps — allowed as an option, not the default |
| degree-5 locked E instead of E₃ | 1.5× cost, fails at Δt = T/4, stability only in a 78.8° sector |
| no predictor guard / no admissibility guard | Newton divergence from u < 0 states at the coarsest steps |

## 9. Identity cells to pass on the laptop before launching (all values from `bench1d/`)

(a) **L = 0 reduces to Enright k = 2**: run the heater with L ≡ 0 and with an independent Enright-2 implementation; agree to 10⁻¹⁴.

(b) **Linear amplification** on u' = (z_L + z_N)u, Δt = 1, from two exact history values; max |ζ| over the companion
matrix. Closed form for the scalar test (x = Δt z_L, w = Δt z_N; Ṅ = w(x + w)u):

    [E(x) − EW₁(x) w − EW_d(x) w (x + w)] ζ² − [P(x) + EW₀(x) w] ζ − EW₋₁(x) w = 0 ,   stable ⇔ max|ζ| ≤ 1.

| z_L | z_N | max\|ζ\| |
|---|---|---|
| 0 | −1 | 0.369919 (exact e⁻¹ = 0.367879) |
| 0 | 50 i | 0.091077 |
| −10 | −1 | 0.019042 |
| −10 | +9.9 | 0.904834 |
| −10 | +10.5 | 1.644513 (unstable: Re(z_L+z_N) > 0) |
| −1000 | −20 | 0.000659 |
| −1000 | 20 i | 0.000653 |
| −1000 | +999 | 0.322873 |
| −1000 | +1001 | 2.393275 |

(Values from the scheme's own step on the scalar problem and from the closed form, which agree to all digits. An earlier
copy of this table carried wrong numbers from a stale-cache bug in the test helper, fixed 15 Oct 20:20.)

(c) **1-D heater mirror** (P1a): u_t = (u³u_x)_x + S g(x)(1 − e^{−t/τ}) on [0, 2π] periodic, M = 128 cells at
x_i = (i + ½)Δx, flux form with κ_{i+½} = ½(u_i³ + u_{i+1}³), S = 50, g = exp(−((x − π)/0.4)²), τ = 0.05, u₀ ≡ 1, T = 0.3,
L = the analytic conduction Jacobian (periodic tridiagonal), reference = Radau rtol 10⁻¹², error = relative L₂ at T.
Constant Δt = T/N from exact history:

| N | error | solves per step | corrections per step (functional / Newton) |
|---|---|---|---|
| 16 | 2.38·10⁻⁵ | 15.4 | 1.9 / 0 |
| 32 | 2.00·10⁻⁶ | 13.4 | 2.0 / 0 |
| 64 | 1.41·10⁻⁷ | 12.3 | 2.0 / 0 |
| 128 | 9.2·10⁻⁹ | 10.1 | 1.3 / 0 |

Match the errors to 2 digits and the solve counts to ±20% (with the one-step start the N = 16 error may move in the second
digit). The Newton–GMRES version of the same loop (ablation `abl-newtonKrylov`) gives 48 / 25.5 / 24 solves per step at the
same errors; full Newton to 10⁻⁹ gives 81 / 61 / 45.

(d) **Hot spot** (P1b): u_t = (u³u_x)_x, u₀ = 1 + 3 exp(−((x − π)/0.4)²), T = 0.1, same discretisation: N = 16 → 1.67·10⁻⁴, N = 32 → 3.76·10⁻⁵, N = 64 → 8.25·10⁻⁶.

## 10. What to log on the cluster (for the cost comparison)

Per run: n_f (f evaluations), n_J (Jacobian-vector products, Hessian products included), n_L (L applications), n_S (shifted
solves, a complex solve = 2; plus the V-cycle count per solve), Newton corrections, Krylov vectors, e_est per step, wall
time per step, and the step-size ladder Δt = T/N with the error against the fine reference. Cost on every plot:
C = n_f + n_J + ½ n_L + 5 n_S (equivalent f-evaluations), raw counters in the CSV, absolute axes, all schemes on one figure.
Report the measured f-equivalents of one multigrid solve so the weight 5 can be replaced by the measured value, and use
the measured tangent weight (2.3 f per exact tangent, A10) as a second cost column next to the counted one.

## 11. Claims this run is allowed to make, and the ones it must not

May state: order 4 (two-step, constant Δt); zero-stable for all x; strict sum-stability on Re(z_L + z_N) < 0 for complex z_L
(E₃, proved); stability region in the split exactly the unsplit problem's half-plane; cost per step = 1 f + ~6 tangents +
~8 rational actions of 3 shifted solves; 1-D: ties ETDRK4/ROS3P at equal error from 10⁻⁶ down, ahead of BDF4/SDIRK3/exprb43/exp-AM4.

Must also state the envelope (16 Oct, P5 test and the lanes' KH ceiling): the scheme is for conduction-stiff problems
(L = the heat operator); with stiff acoustics in N it stays stable at any step but the Newton fallback is not economical
without an acoustic solver and the unresolved ringing floors the error — run it at acoustic CFL ≲ 1.6 in a compressible
code. And the implementation rule that the 1-D tests single out: store f and Jf + f_t at the history levels and re-form
N_{n−1} = f_{n−1} − L_n u_{n−1} and Ṅ_n with the CURRENT L_n every step (a stale N_{n−1} gives first order and blow-up).

Must not state: that it is cheaper than every scheme at every tolerance (ROS3P and the second-order IMEX pairs win at
10⁻³–10⁻⁵ in 1-D); A-stability of the degree-5 E; anything about variable-step operation.

**Rev. 17 Oct 20:00 (ramp protocol, start included, `bench1d/SUMMARY.md`).** May state, for SANAA-5-ML: per step it
costs the same as ARK3 in the 3-D currency (23–27 against 23 f-eq) at order 5 against 3 with no stability limit, so
the speed-up at equal error is the step-count ratio; on the stiff settings (S1–S4) 2.4–3.5× cheaper than ARK3 at 10⁻⁶ in total
cost and 9–18× in steady-state cost at 10⁻³; on refined grids the factor doubles with every refinement (heater / hot spot
on 1 024 points: 11× / 12× at 10⁻³ and 5.8× / 7.3× at 10⁻⁶ in total cost, 36× and 7–13× steady; heater on 2 048 points:
21× and 11×), 3–25× cheaper than ROS3P/ETDRK4/exprb43/BDF4/
SDIRK3 at 10⁻⁶; at 10⁻⁸ 2–5× cheaper than ARK3 on every case. Must state: on the mildly stiff 128-point cases at
10⁻³…10⁻⁶ ARK3 wins or ties (hot spot 10⁻³: 0.3×; convective Burgers 10⁻³: 0.06×, 10⁻⁶: 0.4×) because its step is not
yet stability-limited and our start-up (400–900 f-eq) and rejections dominate short runs; that on S1–S4 at 10⁻³ ROS3P's
total cost is below ours (0.3–0.9×) for the same reason; that the factor "10×" appears only in the steady-state view
and on the stiffest settings, never on the standard cases at 10⁻⁶. The protocol that produced all earlier numbers
("exact start": history from the reference, one-step schemes cold) is withdrawn: it was unfair to the one-step schemes
(their hot-spot error 6–14× larger cold than ramped) and, it turned out, to us as well (the t = 0 level in the history).

## 13. Learned components (optional add-ons, 16 Oct evening; `bench1d/ml/ML_RESULTS.md`)

Two of the four actions of a step can be replaced by learned components without touching the fixed point (the accepted
step is still the solution of the exact equation to the stop tolerance, so §0–§6 and Theorem D‴ are unchanged):

1. **Learned error estimate** (replaces the estimator action, 3 solves/step): an MLP 9→16→16→1 on nine cheap features of
   the defect vector α (two FFTs, norms); output = log₁₀(e_sharp/e_bound), clipped at 0 (e_sharp ≤ e_bound is exact, since
   ‖E⁻¹‖ ≤ 1 on the left half-plane). Within a factor 1.07 rms of the exact estimate on held-out problems. Keep the exact
   estimate every 32nd step and log the ratio. −14…−22% of the step cost; transfers out of distribution (Burgers: −1…−10%).
2. **Learned predictor** (replaces the predictor action): first the action-free O(Δt⁵) predictor
   u_Q = u_H − 2D (u_H = cubic Hermite extrapolation of u through (u_{n−1}, f_{n−1}, u_n, f_n), D = 6(u_{n−1}−u_n) +
   Δt(2f_{n−1}+4f_n) − Δt² u_tt(t_n), u_tt = Jf + f_t cached), then a periodic CNN (10→2→1 channels, kernel 3, 66 MAC/pt)
   adds a correction in units of max|D|. **Mandatory fallback:** if the prediction is inadmissible or the functional
   corrections from it do not contract (observed rate > 0.5 at any correction, or a solver exception), redo the step from
   the rational predictor of §4; if half of the last 8 steps fell back, use the rational predictor for 8 steps. Never on
   the first step after a start. With both components: heater Δt = T/64 solves per step 12.1 → 4.2, cost −48% (1-D
   currency) / −55% (3-D currency), errors identical to 2–3 digits. Expect 1.0–1.35 corrections per step: an accepted
   one-correction state carries ~10⁻² e of iteration noise, and the action-free predictor amplifies its stiff part by
   |ΔtL|² through u_tt, so on the stiffest cases every second or third step needs the second correction
   (`bench1d/ml/ML_RESULTS.md` §2.5). The predictor is problem-family specific: train it on the target family (the 1-D nets
   were trained on conduction and Burgers families with the five benchmark settings held out); the estimate's features
   are generic. Solver-aware warning (ML_RESULTS §6): with a real multigrid, a SANAA action costs one real and one
   complex-pair solve, each to a fraction of the step error (4–6 V-cycles); ARK3's stage solves need 10⁻⁶ relative. If
   the complex-shift solve is not as cheap as a real one, the counted model's 5 f per solve flatters SANAA.

Cost accounting for ML: count multiply–accumulates and report them in two currencies (per f-point: 30 flops = the 1-D
conduction f, 3 000 flops = a declared 3-D compressible f), never hide them in wall time.

## 14. SANAA-5: the order-5 three-step member (17 Oct night; `HEM3_NOTE.md`, `bench1d/ml/ML_RESULTS.md` §6–7)

The same machinery with one more history level, Padé (2,3) denominator (unique), 3 solves per action, one tangent less
per step. Coefficients in `HEM3_NOTE.md`; implementation `bench1d/schemes.py` class `RHEM3`. Stability: A- and L-stable
in L; on the split test equation stable at every tested point with |Δt λ_L| ≥ 0.1 (numerical certificate, 330 000
points); unstable only in the non-stiff oscillatory corner |Δt λ_L| < 0.08, 0.1 ≤ |Δt λ_N| ≤ 3.2 — not a theorem.
For the conduction-stiff cluster cases: use SANAA-5 when the tolerance is 10⁻⁵ or tighter (1.3–1.5× cheaper than
rHEM₂ there, 5× more accurate at equal step); keep rHEM₂(E₃) where the whole-half-plane theorem matters (strong
non-stiff oscillatory N, e.g. acoustics in N). Start: three exact-or-ramped levels; the first step from the embedded
estimate as in §7. Embedded estimate: α₃ of `HEM3_NOTE.md` with EW_ω = 3/10. Action-free predictor: the quintic Hermite
extrapolation (weights 10, 3, 9, 18, −18, 9 on u_{n−2}, Δtf_{n−2}, u_{n−1}, Δtf_{n−1}, u_n, Δtf_n) with the rational
fallback of §13; θ = 0.2 allowed (errors within 5%).

**The production configuration (17 Oct 16:00, `SANAA5-ML` in `bench1d/schemes.py`):** `RHEM3(solver='hybrid',
est='ml', est_model='estimator3', pred='ml3', pred_model='small_h3', L_at='iterate', est_check=32,
first_step='estimate', E1=0.2)` with the defaults `fform=True` ((f, u)-form algebra), `newton_switch=False` (rejection
instead of Newton), `substep_fallback=True`, `start='ramp'`, `start_skip=1`, `start_halves=True`, `start_tol=1e-7`,
`start_refresh_first=True`, `start_refresh_rate=0.2`, `start_guess='auto'`, `pred_fallback=True`, `picard_rate=0.5`,
`max_refresh=3`. Without the learned components (`rHEM3`): the rational predictor and the exact estimate, same policies.
Options kept for study only: `pred='auto'` (online predictor selection), `start_ramp='adaptive'`, `anderson`,
`L_at='adaptive'`, `newton_switch=True`, `first_newton=True`.

What the grid study and the stiff ensemble say for the deployment: see `bench1d/SUMMARY.md`, `H_speedup.png`,
`S_stiff.png`, `R_refinement.png` (all under the ramp protocol, start included, with the steady-state view alongside).
In one sentence: at fixed error SANAA-5's cost does not change with the grid or the stiffness, the IMEX-RK cost doubles
with every refinement once its step is stability-limited; on the standard 128-point cases at 10⁻³…10⁻⁶ the two are at
parity (the IMEX step is already stable and cheap there), and the factor grows to one order of magnitude in the stiff
regime and at tight tolerances.

## 15. Adaptive step size (18 Oct; `bench1d/ml/ML_RESULTS.md` §10, `A_adaptive.png`)

The constant-step formula is run at a constant tolerance with a standard controller on the embedded estimate; a step
change re-grids the history by quintic Hermite interpolation (three stored levels, O(h⁶)), the start carries a
Richardson check and is redone at a smaller step when it fails, and the first step is set from the tolerance. All of it
is counted. Against ARK3 with an embedded estimate at equal achieved error: 1.1–2.7× at 10⁻⁶ on the conduction cases,
2.4–11× at 10⁻⁸; the start search costs more than ARK3's at 10⁻³. For the 3-D code: use the controller as specified
(`core.Integrator.advance_adaptive`), keep ≥ 10 history levels for the re-grid, and note that a step change costs one
re-grid (2 f + 2 tangents + interpolation) and ~1 extra correction on the next step — change the step by factors ≥ 1.4
or ≤ 0.85 only.

**Variable step without re-gridding (18 Oct 03:30; `bench1d/hem3_varstep.py`).** For SANAA-5 the strict order
conditions at arbitrary ratios ω₁ = h_{n−1}/h_n, ω₂ = h_{n−2}/h_n have a unique solution with **the same E and P**
(Padé (2,3)) for every ratio; the N-weights EW₁, EW₀, EW₋₁, EW₋₂, EW_d, the estimate's α (annihilates P₄ on the six
data, = 1 on s⁵) and EW_ω, and the predictor weights are solved per ratio pair (16×16 and three ≤ 6×6 systems; cache
them). Production rule: use these weights instead of interpolating the history; keep the ratio in [0.5, 1.5] while the
estimate is large relative to its trend (a transient), [0.2, 3] otherwise; the learned components apply only to uniform
steps until they are retrained with the ratios as inputs. Option `varstep=True` of `RHEM3`; registry `SANAA5-VS`.

## 12. Files

`novelty/hem_coefficients.py` (coefficients, `two_step`, `one_step`, `estimator`), `bench1d/schemes.py` (class `RHEM2`: the
reference implementation of §4–§7 minus the one-step start), `bench1d/core.py` (`inv_op`, `newton` with the stop rule,
counters), `bench1d/stability.py` (`amplification` for cell (b)), `novelty/SUM_STABILITY_PROOF.md` (the proofs),
`bench1d/BENCH1D_PLAN.md` §11–12 (every implementation decision and why).
