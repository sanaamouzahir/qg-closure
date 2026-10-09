# E5e deviations (and why); decisions F1-F8 applied, plus E5 D15/D16

1. **D16 steps**: S1 at 20x and 30x; S2 at {1, 2, 5, 20, 30}; O1, X1 at 20x then 30x.
2. **S1 flag**: first step where ||u - u_RK3|| > ||u_RK3(t) - u_RK3(t0)|| (the RK3 solution's own variation); diagnostics
   (||u||, kinetic, internal, enstrophy with central differences, max Mach, min p, min rho) for both runs every step.
3. **S3 instability rule**: non-finite, or ||u|| or max Mach > 10x initial, or min rho / min p <= 0; the first unstable
   step records max |delta| (field, cell, value) or the first non-finite cell.
4. **GCRO-DR**: right preconditioning folded into the operator (A M^-1), so a final M^-1 is applied; the recycle space
   (k harmonic Ritz vectors) is carried between consecutive systems and C = A U recomputed for each new system (Parks
   et al. 2006, Alg. 1).
5. **BiCGStab** only with M8a/M8b (direct ADI); if a case's best configuration is M8c, BiCGStab uses the F5 default.
6. **D1 (b)**: the stand-in top-rung direction uses the previous step's slope; its effect on the step error is measured
   by the exact solve with N4 replaced by the stand-in product.
7. **D3**: stored-vector memory is analytic per solver; measured process peaks (cumulative) are in the O1 128^3 rows.
8. **X1** cost metric: geometric mean over cases of (t_step / t_f) / m (cost per unit simulated time).
