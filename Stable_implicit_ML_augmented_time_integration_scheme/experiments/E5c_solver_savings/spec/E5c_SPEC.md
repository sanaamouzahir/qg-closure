# E5c: two solver savings — no final preconditioner application, and an outer tolerance set by the step's own error estimate

Amendment to E5 / E5b. Same conventions (double precision, same commit, JAX-Fluids unmodified, fresh JVPs, warm-up excluded, 10 timed calls, `t_f` of the same job, true residual recomputed, failures recorded as results, resumable, numbers only). Same cases, grids and step order as E5b (20× first, then 10×), same history and reference construction as E5 Section 4. Apply both changes to the best two preconditioner configurations of E5b at each case (and to E5's best heat-only configuration as the reference).

## 1. Change A — no final preconditioner application

- With right preconditioning, the outer solver works on A M⁻¹ y = r and returns δ = M⁻¹ y. In flexible GMRES (FGMRES) the preconditioned vectors z_j = M⁻¹ v_j are already stored, and the solution is δ = Σ_j y_j z_j (Saad, SIAM J. Sci. Comput. 14, 1993).
- Implement δ = Z y from the stored z_j. Do not apply M⁻¹ again after the solve.
- Check: on one 64³ state at 20×, δ from Z y and δ from M⁻¹(V y) agree to the inner-solve tolerance when M⁻¹ is applied exactly (direct line solves), and the step result is identical to round-off.
- Record: time saved per step (one M⁻¹ application), memory of the stored Z (k extra vectors).

## 2. Change B — outer tolerance from the step's own error estimate

### 2.1 The estimate (no extra operator applications)

- The right side r (E5 Section 2.4) contains the top-rung contribution, the terms multiplying N̂⁽⁴⁾:
  e_est := ‖ Δt⁵ [ −(19/720) I + (1/288) ΔtL − (1/96) Δt²L² ] N̂⁽⁴⁾ ‖.
- It is already computed while building r (the three coefficient vectors of N̂⁽⁴⁾ in w₀, w₁, w₂ and their Horner contraction): keep that partial sum as a separate vector and take its norm. No extra JVP.
- Meaning: it is the size of the order-5 terms the scheme adds; the step's remaining local error is smaller (order 6). It is therefore a conservative (pessimistic) scale for the step error.

### 2.2 The stopping rule

Stop the outer solver at the first iteration k where

  ‖ r − A δ_k ‖ ≤ η · e_est,

with the true residual recomputed (never the solver's internal estimate), and a floor: never below 10 × the round-off floor of r measured in E5's check S1 for that state (≈ 10⁻¹⁶ ‖u_n‖ per term of r).

Sweep η ∈ {0.01, 0.1, 1}. Also run the fixed tolerances 10⁻⁶ and 10⁻⁸ (relative to ‖r‖) as references.

### 2.3 What to record per step

- e_est, the stopping threshold, k, the true final residual.
- The actual step error ‖u_{n+1} − u_ref‖ (absolute RMS per field and relative), and the step error of the same configuration solved to 10⁻¹² (the "converged" step).
- The solve-induced error: ‖u_{n+1}(η) − u_{n+1}(10⁻¹²)‖, and its ratio to e_est and to the actual step error. This calibrates η.
- Cost per step in t_f with the full split (E5b Section 4).

### 2.4 Marched check

On H1, B2 and KH_k2 at 64³ and 20×, march 40 steps with each η (and with 10⁻¹²): record per step k, cost, and the error against RK3 marched to the same times. Report whether the marched error with η differs from the 10⁻¹² run by more than 10 %.

## 3. Report

Numbers only. Per case, grid, step: table of η (and fixed tolerances) × {k, cost per step in t_f, step error, solve-induced error / e_est, solve-induced error / step error}. The marched-check table. Time and memory saved by Change A. Every unconverged entry and every deviation.

## 4. What not to do

- Do not reconstruct f(u_{n+1}) from stored Jacobian products; always evaluate f(u_{n+1}).
- Do not add a fifth history level.
- No learned component; R = 0.
