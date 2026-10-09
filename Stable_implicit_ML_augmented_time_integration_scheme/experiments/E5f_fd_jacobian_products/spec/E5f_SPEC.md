# E5f: replace each full JVP by a one-sided difference of f (1 evaluation instead of 2.9)

Amendment to E5–E5e. Same conventions (double precision, same commit, JAX-Fluids unmodified, true residuals, t_f of the same job, failures recorded as results, resumable, numbers only, plain-English case names). Add every run below to the overnight queue, detached, after the E5e jobs already queued; do not stop for interim reports.

## 1. What is tested

Every full Jacobian product of the reference scheme (E5d) is f′(u^P)[v]: the slope g = f′(u^P)[f^P], the top rung f′(u^P)[û⁽⁴⁾], and one per outer iteration inside A·v. Replace it by

  f′(u^P)[v] ≈ ( f(u^P + h v) − f(u^P) ) / h,

with f(u^P) = f^P already computed (so each product costs one evaluation of f), and

  h = ε_h · (1 + ‖u^P‖) / ‖v‖,  ε_h ∈ {10⁻⁶, 10⁻⁷, 10⁻⁸}

(norms over all cells and fields; the standard Jacobian-free Newton–Krylov choice, Knoll & Keyes, J. Comput. Phys. 193, 2004). Also test the central difference ( f(u^P + h v) − f(u^P − h v) ) / (2h) with ε_h ∈ {10⁻⁴, 10⁻⁵} (two evaluations per product).

## 2. Checks (all cases, 64³ and 128³, at 10× and 20×)

- F1 Accuracy of the product: relative difference ‖FD − JVP‖ / ‖JVP‖ (JVP with the stable WENO tangent) for v ∈ {f^P, û⁽⁴⁾, a random unit vector, the first three Krylov vectors of an outer solve}. Report also the maximum cell-wise difference normalised by the field maximum, and where it occurs (shocks, cloud edges).
- F2 Time per product: FD one-sided, FD central, JVP, in t_f of the same job.
- F3 Effect inside the solve: run the E5d step with (a) all JVPs, (b) FD for the slope and top rung only, (c) FD everywhere (slope, top rung, every A·v). Record k, true residual (computed with the JVP-based A for (c), to measure the true solve accuracy), step error against the RK3 reference, time per step split by phase.
- F4 Marched check: 100 steps at 20× on H1, B2, KH_k2, the clouds and TGV at 64³ with configurations (a) and (c); record the error against RK3 per step and any growth.

## 3. Report

Numbers only: F1 table (by case, direction, ε_h, one-sided/central), F2 costs, F3 per-case k / step error / cost per step / cost per unit time against RK3, F4 marched errors; every failure and deviation.

## 4. What not to do

- No learned component; R = 0.
- Do not change the stored f levels (always f(u_{n+1}) evaluated exactly).
- Do not modify JAX-Fluids.
