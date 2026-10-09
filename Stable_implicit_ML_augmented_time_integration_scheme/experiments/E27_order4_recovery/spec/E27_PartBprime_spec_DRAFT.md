# E27 Part B′ — DRAFT spec for Sanaa (not started; needs your ruling)

Status: written by the E27 agent after Part A. Nothing in this file has been run. Numbers are filled in from Part A
(report/A3_tables.md, report/A4_tables.md, LOG.md).

## Why a B′-type study (alongside a revised B)
Part A: in 3D the exact weights cut the Taylor–Green error 9–17× (order 2.43 → 3.34), so the weights are the main part
of the 3D floor, but 3.34 < 3.8 remains with exact weights. In 1D exact = running at every rung and the order falls
with |x| for both; freezing κ / linear heat lowers the errors and lifts the order at small |x| (heat nonlinearity over
the step is part of it), but even with linear heat the order is ~1.8 at |x| = 150 (stiff-regime behaviour of the
Hermite step itself; scalar model: exact-weight error ~ Δt⁴/x²). B′ targets the part that survives exact weights.

## The mechanism, in one formula
H(u) − L_n u = H(u_n) − L_n u_n + ½ H''(u_n)[δu, δu] + …,  δu = u(t) − u_n = O(t − t_n).
H'' carries the stiff operator (κ''(T) and κ'(T) times the second difference), so the time derivatives of N contain
stiff terms of size |λ| |δu|²-ish. The cubic Hermite interpolant of N through N_{n−1}, N_n, N_{n+1}, Ṅ_{n+1} then has an
error ∝ Δt⁵ N⁽⁴⁾ with N⁽⁴⁾ ∝ |λ|: the defect is O(Δt⁴ |x|) instead of O(Δt⁵), whatever the weights. Rebuilding L closer to
the solution over the step shrinks δu in that expansion.

## Candidates (one change each, all keep the weights, the step structure, the solver)
1. **L at the predictor**: build L once per step at u^P (SBDF2 predictor, already computed) instead of u_n. Cost: one
   exact-JVP context build per step (no extra f); history N_n, N_{n−1} re-formed with the new L (2 L applications).
2. **Mid-step L**: L at ½(u_n + u^P). Same cost as 1.
3. **Two-stage correction**: converge the step with L_n, rebuild L at the converged u_{n+1}^(1), re-solve from it
   (chord restarts; the preconditioner rebuilt). Cost ≈ a second solve (passes + 2 f per pass).
4. (Reference only, not a candidate) **L at the reference u(t_{n+1/2})** (oracle): bounds what any L-placement can give.

## Laptop tests (1D mirror of A2, same cases, same ladder, same reference, same read-out)
- Cases: 1D entropy wave with conduction and 1D heated pulse, κ = κ0 T³, |x|max ∈ {2, 8, 34, 150, 600}, 20 steps + the
  half-step pair to the same end time; tight solve (floor-limited) beside the adopted solver.
- Per candidate: error, pair order, f calls, L applications, wall; running and exact weights both (to confirm the weights
  stay irrelevant once the L placement is fixed).
- Pass: pair order ≥ 3.8 at every |x|max ≤ 600 with the running weights.
- Then the 3D check exactly as A4 (Taylor–Green 128³, 10× and 20×, window 400 h) with the passing candidate.

## Open points for Sanaa
- Is the predictor-placed L acceptable for the κ′ preconditioner (6c is built from L)? The preconditioner would follow
  the new L (same algorithm, different state).
- The adopted solver's S0 1e-6|G0| clause leaves a solve error up to 60× the time error at small |x| in 1D (A3, ewave
  |x| = 2). This is separate from the order question but contaminates small-Δt order readings; a tight arm is reported
  beside every adopted arm.
