# GPU diagnostic: frozen-weight residual on Taylor–Green 128³ (status and prepared analysis)

Date: 2026-10-07. **This is a diagnostic only.** It is not the sound-in-L pilot, and no production rule is changed.

## Status (updated 2026-10-07 after the ORCD outage)

**Job 25112506 ran (started 04:47:48 UTC, 35 s, exit 0) but produced no data: the Taylor–Green entry recorded `status=error` at its first call.**
- Error: `AttributeError: 'WENO5Z' object has no attribute 'weno5z'`, raised inside `e9_frozen_primal.patch_stencil` (capture mode) during `make_frozen_primal`. That is before H1 and before any step.
- Cause: the lane's JAX-Fluids on ORCD (`~/Stable_implicit_ML_augmented_time_integration_scheme/JAXFLUIDS`) is a different version from my laptop copy (the U1 upstream clone). Its WENO5Z class has no `weno5z()` method; the weights are computed inline in `reconstruct_xi`.
  - My Part G unit test ran against the laptop copy, so it could not catch this.
  - E10's lever-3a patch works on ORCD because it uses only the attributes `s_`, `_dr`, `eps` and `_cr`.
- The blast 64³ entry was correctly recorded as `not_run:condition` (0 of 10 Taylor–Green steps, because the Taylor–Green entry errored).
- **No Part H numbers exist; the GPU question is still open.**

**Fix prepared, not deployed: `code/partH/e9_frozen_primal_v2.py`.**
- The wrapper now computes the candidate polynomials and the WENO5-Z weights itself, with E10 patch_frozen's formulas, using only `s_`, `_dr`, `eps` and `_cr`.
- In capture mode its primal value is the original method's output, so production f is reproduced bit for bit.
- It calls no version-specific method (checked by grep).
- Laptop check on a real JAX-Fluids WENO5Z instance:
  - capture vs original: 4.4e-16;
  - use mode at the capture point vs original: 6.7e-16;
  - v2 weights vs the library's own weights: 1.8e-15.
- **Resubmitted (coordinator go-ahead), 2026-10-07: job 25166741**, detached, PENDING (Priority) at submission.
  - `e9_h.py` imports v2.
  - Its first action is a fail-fast check: if capture or fwn does not reproduce production f to 1e-10, it records `error:self_check` and exits within seconds.
  - New entry IDs `H2|TGVr_128|x20` and `H2|B2_64|x5`; the first run's `H|…` entries stay untouched.
  - Redeploy: sha-checked, LF, atomic, 5 files equal on both sides; PROVENANCE regenerated.
  - Fetch with `python code/partH/e9_h_tables.py` (its ID list now points at the H2 entries).

Earlier deploy facts (still valid): sha256-checked, LF-only, atomic deploy with PROVENANCE; the ORCD copies of the read-only E8 and E10 imports match the laptop copies.

## What the job does (`e9_h.py`)

The scheme is the plain new scheme: production `Step8`, E8 configuration. That means L = heat Jacobian only, option-B weights, the exact-L predictor, the heat-only preconditioner, FGMRES(10), production τ_in, production caps, the S0 stop, and the production norm. The design is lockstep: the production arm marches (its trajectory is the deciding run's), and each step both arms start from its history. The start is the deciding run's: the stored Taylor–Green 128³ state, with u_n = RK3 to Δt.

- **H1 (self-check of `make_frozen_primal`):**
  - capture vs production f, and fwn at the capture point;
  - use-mode linearity of fwn and of its JVP on 3 random pairs (additivity, homogeneity);
  - the JIT cache size of fwn, JVP and capture across two states;
  - the call-count assertion.
- **H2 (Taylor–Green 128³, M = 20, 10 steps):**
  - arm (a): production G with the FD chord;
  - arm (b): `Gwn`, i.e. f in G = WENO5-Z with the weights captured at u_n and held fixed, chord product = its JVP at u_n, production norm (one change at a time);
  - per step and arm: passes, inner iterations per pass, inner-cap hits, stop clause, final |G|/|G0|, cost in t_f, f and JVP counts, the one-step error against RK3 at Δt/⌈M⌉ from the same u_n, and |u_Gwn − u_prod| / error;
  - step 1 also runs a **tight production-G solve** (stop only on |G| ≤ 1e-8|G0|, floor clause off, 20 passes). If it reaches ≤ 1e-6, the weight lag = |u_Gwn − u_full| / error; otherwise the report says it was not reachable.
  - Timings: t_fwn/t_f, t_jvp_frozen/t_f, t_capture/t_f, and the production stable-JVP/t_f.
- **H3 (blast 64³, M = 5, 5 steps):** runs only if arm (b) meets the 1e-6 clause on at least 8 of the 10 H2 steps; otherwise it is recorded as `not_run:condition`.

## Laptop smoke test of the same code (CPU JAX; the 1D-equivalent toy from Part G, M = 20, 2 steps)

It runs the same `h1`, `timings` and `lockstep` functions; only the context differs.

| check | result |
|---|---|
| capture vs production f | 2.7e-14 |
| fwn additivity / homogeneity at a 1e-6 perturbation | 9e-7 / 9e-7 (the quadratic HLLC and characteristic-transform remainder, as expected) |
| JVP additivity | 3.9e-16 |
| JIT cache (fwn, jvp, capture) before / after a second state | (1, 1, 1) / (1, 1, 1) |
| step 1: production | **10·floor clause**, 5 passes, \|G\|/\|G0\| = 2.8e-4 |
| step 1: Gwn | **1e-6 clause**, 3 passes, \|G\|/\|G0\| = 5.2e-7 |
| step 1: Gwn vs production | 0.045 of the one-step error |
| step 2: production | **10·floor clause**, \|G\|/\|G0\| = **1.0e-2** |
| step 2: Gwn | **1e-6 clause**, 3 passes |
| step 2: Gwn vs production | 0.55 of the one-step error (the production arm is under-solved) |
| tight production-G solve, step 1 | **not reachable**: 20 passes, stalled at \|G\|/\|G0\| = 2.6e-4 |

The toy reproduces the Taylor–Green symptom: the production residual stalls, and the 10·floor clause accepts it. It also shows the frozen-at-u_n residual converging through the 1e-6 clause. Whether this carries over to the real Taylor–Green 128³ is exactly what H2 decides.

## The weight lag and the asymptotic order (stated plainly)

With the weights frozen at u_n, the residual's flux differs from the true one by (ω(u_n) − ω(u_{n+1}))·(candidate-polynomial differences). That is O(Δt·∂ω/∂t) per evaluation. It enters the step multiplied by Δt, so:
- the **local error has a term O(Δt²·∂ω/∂t)**;
- the **global error has a term O(Δt·∂ω/∂t)**, which is first order.

**Therefore, as Δt → 0 at a fixed grid, the frozen-at-u_n scheme degrades to first order in time.** Its 4th order holds only while the 4th-order truncation error dominates the lag, which means at the large Δt the scheme exists for.
- The lag's constant is small for smooth resolved flow: on smooth data WENO-Z's weights stay within O(Δx^k) of the linear weights, so ∂ω/∂t is small. It grows near steep features.
- On the Part G entropy spot it already dominates at M = 1 (Δt at convective CFL 0.125): 1.27e-6 against 4.3e-7 for the full residual, which pulls the M = 1 → 2 slope down to 2.4.

Two ways to remove the order loss, for the user's ruling. Neither is implemented here.
1. **Freeze the weights at the predictor u^P in the primal** (nonlinear, not linearised). The lag becomes ω(u^P) − ω(u_{n+1}) = O(predictor error) = O(Δt³), so the local term is O(Δt⁴) and the global term O(Δt³).
   - The answer then depends on u^P only through the weights. That is much weaker than the linearised form's measured 0.4–17%, but non-zero.
   - Part F measured this variant (weights frozen at u^P, nonlinear): 6–7 of 9 in-limit cells passed.
2. **Re-capture the weights once at the converged iterate and take one more chord pass.** The lag becomes the change in the weights over the last correction, O(Δt·solve tolerance).
   - Cost: one capture plus one pass per step.
   - It keeps G's smoothness during the iteration.

## Tables (filled when job 25112506 reports)

`python code/partH/e9_h_tables.py` prints:
- H1;
- per step and arm (stop clause, passes, inner iterations per pass, cap hits, final |G|/|G0|, cost in t_f, one-step error, Gwn vs production / error, weight lag / error);
- the tight-solve row;
- the summary and the verdict line (1e-6-clause count per arm);
- H3, or its `not_run` reason.

## Verdict

- **No verdict on Taylor–Green yet.** The job failed at its first call, a code-to-library mismatch in my wrapper, not a numerical result. The portable fix (v2) is verified on the laptop and awaits redeploy and resubmission.
- The decision rule is fixed in advance. If arm (b) meets the 1e-6 clause on at least 8 of 10 Taylor–Green steps while arm (a) keeps falling to the 10·floor clause, then the Taylor–Green stall is in G, not in A, and the frozen-weight residual is the fix (with the order caveat above). Lever 3T, which changes A only, is the complementary test.
