# E5c deviations from E5c_SPEC.md (and why); decisions C1-C6 are applied as written

1. **Change A in E5**: E5's outer FGMRES (E4 code) already forms delta = Z y, so E5/E5b FGMRES entries never applied a
   final M^-1 (E5's split shows (e) = 0 for FGMRES). E5c measures the identity and the saving against the
   GMRES-style delta = M^-1(V y): fgmres_ab (a copy of E4's fgmres) records u_c = V_c y_c per cycle; the saving is one
   M^-1 application per cycle; Z memory = restart vectors.
2. **e_est cost**: the N4 partial of the Horner right side needs two heat JVPs (X = dt L applied at Horner levels 2
   and 1); it cannot be read off the combined Horner evaluation without them. It is timed as its own phase (c2).
   The plumbing check compares it with the term-by-term form and with r(N4) - r(0).
3. **Floor (C5)**: 10 eps sum_k ||X^k w~_k||, w~_k the cellwise sum of |coefficient x vector| over w_k's terms (10 heat
   JVPs, computed once per state and multiple, untimed; in the marched check per step, excluded from the step time).
4. **Converged step (1e-12)**: computed once per configuration in the same worker (untimed) and cached; the
   solve-induced error is ||u(eta) - u(1e-12)|| in the stacked 2-norm (C1), with energy-row and per-field RMS versions.
5. **eta entries** run the same FGMRES restart as their base configuration; fixed tolerances 1e-6 and 1e-8 are
   relative to ||r||.
6. **Inexact-preconditioner Change A row** (E5 reference, CG inner): recorded against 10 x the inner tolerance and not
   used as a gate; the exact (direct M7) row gates at 1e-12 (C3).
