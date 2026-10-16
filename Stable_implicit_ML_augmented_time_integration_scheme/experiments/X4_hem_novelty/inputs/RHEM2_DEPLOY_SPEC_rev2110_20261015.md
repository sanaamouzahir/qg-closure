# rHEM₂(E₃) — deployment specification for the 3-D lanes

*Sanaa / Claude, 15 Oct 2026 (rev. 21:10: functional corrections). This is the scheme to try on the stability-constraining cluster cases. Everything below is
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
- Large-|x| behaviour: W₁ → −1/x, W_d → −1/x, P/E → −2/(3x) (so the stiff components are solved implicitly and damped).

## 3. The 1/E action and the multigrid

The scheme needs, per action, one solve of (I − 0.34654 Δt L) w = v (real) and one solve of (I − (0.17048 − 0.24721 i) Δt L) w = v
(complex). These are heat-type systems with the same operator L as an implicit heat step; the multigrid preconditioner that
is already built is the solver for them. Three requirements:

1. **The multigrid is used as a solver, not as a preconditioner.** The 1/E action sits inside the Newton tangent that GMRES
   applies, so it must be a fixed linear operator: converge every shifted solve to relative residual ≤ 10⁻¹⁰ (count the
   V-cycles). If that needs more than ~8 cycles, switch GMRES to FGMRES and use a fixed cycle count — then re-check
   identity cell (c) below (errors must still match to 3 digits).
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

Each correction starts from the residual g = G(u) (one action). The Picard update is δ_P = −g. One tangent gives the
**local contraction estimate**

    ρ = (29/48) · Δt · ‖(J(u) − L) δ_P‖ / ‖δ_P‖          (29/48 = sup_{Re x ≤ 0} |W₁(x)|; Proposition W in SUM_STABILITY_PROOF.md §10)

- if ρ ≤ 0.5: take the functional update δ = δ_P (no linear solve);
- else: switch to Newton for the rest of the step, δ = −J_G⁻¹ g by GMRES (one action per Krylov vector).

Stop test after correction k (CVODE's contraction-rate test with the tolerance replaced by θ·e_est):

    stop if  rate_k · ‖δ_k‖ ≤ θ · e_prev ,   θ = 0.1
    rate_1 = max( min(1, crate), ρ )  for a functional first correction,  min(1, crate_N) for a Newton one
    rate_k = ‖δ_k‖ / ‖δ_{k−1}‖  for k ≥ 2 ;  after the 2nd correction:  crate ← max(0.3·crate, rate_2)   (one crate per mode)

- e_prev is the embedded local-error estimate of the previous accepted step (§6), in the same norm as ‖δ‖ (one norm
  everywhere; the benchmark uses the plain 2-norm of the state vector).
- The first step after a start is solved by full Newton to ‖δu‖ ≤ 10⁻⁹(1 + ‖u‖) (damped by residual backtracking) and seeds crate_N.
- Validated behaviour (1-D): identical error to full Newton at every step size on the heater, the hot spot and the Burgers
  cases (to the printed digits; at most 4% lower on the heater), two functional corrections per step for N ≥ 16, no Newton
  fallback on the conduction problems for N ≥ 16; on the convective Burgers front the fallback engages at Δt ≥ T/16
  (convective CFL ≳ 1.6, i.e. ρ > 0.5), as Proposition W predicts.
- Why the local test is needed: with the carried-over rate alone, a convective run at N = 128 accepted under-converged
  iterates (error stuck at 2.3·10⁻⁶ instead of 1.7·10⁻⁷). ρ costs one tangent and removes that failure mode.
- Do not use the no-solve "bound form" of the estimate (EW_ω(0)·Δt·‖α‖): it over-estimates by ~10³ on the hot spot and lets
  the corrections stop early (5× worse error). Do not use a fixed single correction (PC1): 10× worse at the coarsest
  hot-spot steps, blows up at Δt = T/4 on the heater.

## 6. Embedded error estimate (sharp form, one action per step)

    α     = Δt Ṅ_n + ¼ N_{n−1} + N_n − (5/4) N(u_{n+1}) + ½ Δt Ṅ(u_{n+1})        (= 0 for N polynomial of degree ≤ 3 in t)
    e_est = Δt ‖ (7/48) · E(X)⁻¹ α ‖

N(u_{n+1}), Ṅ(u_{n+1}) use the step's L (from the predictor) and the f, Jf + f_t at u_{n+1} that are cached for the next
step, so the estimate costs one action and a few L-applications. Validated against the true local error (one step from
exact history vs Radau rtol 10⁻¹²): ratio e_est/e_true = 0.84, 1.24, 1.28, 1.29 at N = 16, 32, 64, 128 on the heater;
2.5 → 1.55 on the hot spot (its violent initial transient). Use it for the stop rule and for monitoring/rejection; **not**
for continuous step-size adaptation — the two-step coefficients are derived for constant Δt (a variable-step variant is not derived).

## 7. Start-up

The scheme needs u₋₁. Take the first step with the **one-step member of the same family** (fourth-order rational
Hermite–Obreschkoff, same E, same machinery):

    u₁ − Δt W₁⁽¹⁾(X) N(u₁) − Δt² W_{d1}(X) Ṅ(u₁) = (P/E)(X) u₀ + Δt W₀⁽¹⁾(X) N₀ + Δt² W_{d0}(X) Ṅ₀

| | coefficients (numerators over the same E) |
|---|---|
| P | [1, 5/16, 1/48] |
| EW₁⁽¹⁾ | [1/2, −5/24, 1/32] |
| EW₀⁽¹⁾ | [1/2, 1/48] |
| EW_{d0} | [1/12] |
| EW_{d1} | [−1/12, 1/32] |

(at x = 0 this is the classical fourth-order formula u₁ = u₀ + Δt(f₀ + f₁)/2 + Δt²(f'₀ − f'₁)/12.) Solve it with the
same Newton/GMRES, to 10⁻⁹. After a step rejection, restart the same way from the last accepted state at the halved Δt.
(The benchmark used an exact reference start; the one-step start is the production equivalent and is order 4, so it does not change the error curve.)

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
Report the measured f-equivalents of one multigrid solve so the weight 5 can be replaced by the measured value.

## 11. Claims this run is allowed to make, and the ones it must not

May state: order 4 (two-step, constant Δt); zero-stable for all x; strict sum-stability on Re(z_L + z_N) < 0 for complex z_L
(E₃, proved); stability region in the split exactly the unsplit problem's half-plane; cost per step = 1 f + ~6 tangents +
~8 rational actions of 3 shifted solves; 1-D: ties ETDRK4/ROS3P at equal error from 10⁻⁶ down, ahead of BDF4/SDIRK3/exprb43/exp-AM4.

Must not state: that it is cheaper than every scheme at every tolerance (ROS3P and the second-order IMEX pairs win at
10⁻³–10⁻⁵ in 1-D); A-stability of the degree-5 E; anything about variable-step operation.

## 12. Files

`novelty/hem_coefficients.py` (coefficients, `two_step`, `one_step`, `estimator`), `bench1d/schemes.py` (class `RHEM2`: the
reference implementation of §4–§7 minus the one-step start), `bench1d/core.py` (`inv_op`, `newton` with the stop rule,
counters), `bench1d/stability.py` (`amplification` for cell (b)), `novelty/SUM_STABILITY_PROOF.md` (the proofs),
`bench1d/BENCH1D_PLAN.md` §11–12 (every implementation decision and why).
