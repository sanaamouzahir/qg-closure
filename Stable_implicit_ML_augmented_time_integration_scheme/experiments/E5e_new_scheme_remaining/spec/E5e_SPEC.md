# E5e: remaining tests on the new reference scheme — queue everything to run unattended overnight

Amendment to E5–E5d. The scheme is the E5d reference scheme (two stored levels, Hermite rungs, (I − γΔtL)⁵ heat factor). Same conventions as E5 (double precision, same commit, JAX-Fluids unmodified, fresh JVPs, true residuals, t_f of the same job, failures recorded as results, resumable, numbers only, plain-English case names). Cases: clouds, TGV, KH, blasts, heaters (E5b list). Use the best preconditioner configuration of E5d on each case as the default; if E5d has not finished for a case, use M8a (ADI heat × Beam–Warming flow, H4 stencil, Rusanov) with FGMRES(10) and η = 0.1.

## 0. Execution

- **Queue every run in this document now, detached from the interactive session, so that everything keeps running unattended overnight without anyone watching.** Do not wait for a reply between stages; do not stop for interim reports.
- Order of the queue: Section 1 (stability and accuracy) first, then Section 2 (solver), then Section 3 (implementation details), then Section 4.
- Make every job resumable and write each result as soon as it is measured. If a job fails, record the failure and continue with the next one.
- Write one short status file that is updated as jobs finish (job, state, start/end time), so progress can be read in the morning.
- Report once, when everything has finished (or in the morning with whatever has finished, marking the rest as pending).

## 1. Stability and accuracy of the new scheme (marched)

- S1 Long marched runs: 300 steps at 10× and at 20× h_RK3, on every case, at 64³. Start from the RK3-marched history (E5 Section 4, two levels). Record per step: ‖u‖, the step's δ norm, e_est, k, and the error against RK3 marched to the same time. Flag any run whose error grows faster than the RK3-marched solution's own variation, and any non-finite state.
- S2 Convergence: on every case at 64³, single steps and 20-step marches at Δt = h_RK3 × {1, 2, 5, 10, 20}; error against the RK3 reference; observed order between consecutive step sizes; error constant per case.
- S3 Largest stable step: on every case at 64³, march 100 steps at multiples 20, 30, 40, 60, 80 (stop a case at the first multiple that becomes unstable or non-finite); record the last stable multiple and how the instability starts (which field, where).

## 2. Outer solver and reuse between steps

- O1 Outer solver comparison on every case at 64³ and 128³, at 20× and 10×: FGMRES(10), FGMRES(20), GCR(10), and BiCGStab (BiCGStab only with the direct ADI line-solve preconditioner, which is a fixed operator). Record k, full JVPs per step, time per step, true residual, step error, failures.
- O2 Initial guess: δ₀ = 0 against δ₀ extrapolated from the last two steps' corrections (δ₀ = 2δ_{n} − δ_{n−1}, rescaled if the step size changes), inside 40-step marches on H1, B2, KH_k2 at 64³ and 20×.
- O3 Krylov recycling (GCRO-DR): keep 2 and 5 recycled vectors between steps, same marches as O2. Record k per step and the extra memory.
- O4 Preconditioner rebuild frequency on the new scheme: rebuild every 1, 5, 20 steps, same marches as O2.

## 3. Implementation details

- D1 Batched JVPs: the two full JVPs at u^P (slope g = f′(u^P)[f^P] and the top rung f′(u^P)[û⁽⁴⁾]). Since û⁽⁴⁾ depends on g, test (a) two sequential calls, (b) a batched call with û⁽⁴⁾ computed from the previous step's slope as a stand-in (record the effect on the step error), and (c) jax.linearize at u^P used for both products (two applications). Time each at 128³.
- D2 Flow-factor coefficient in the preconditioner: c ∈ {29/48, 1/2, γ = 0.278, 3/8}; record k and time on every case at 20×, 64³.
- D3 Memory at 128³ for each outer solver and restart (stored Krylov vectors, Z vectors, recycled vectors), peak per job.

## 4. One configuration for all cases?

- X1 Take the single best configuration over all cases (lowest geometric-mean cost per unit simulated time at 20× among those that converge on every case) and run it on every case and grid at 10× and 20×. Report per case its cost and step error next to that case's own best configuration.

## 5. Report

Numbers only. Tables for S1 (stability flags, final errors), S2 (orders, error constants), S3 (largest stable multiple per case), O1–O4, D1–D3, X1, each with cost in t_f of the same job and cost per unit simulated time against RK3. Every unfinished or failed entry with its status; every deviation from these instructions and why.

## 6. What not to do

- No learned component; R = 0.
- Do not reconstruct f(u_{n+1}) from Jacobian products; do not add history levels; do not modify JAX-Fluids.
- Do not stop on a solver's internal residual estimate.
- No conclusions in the report.
