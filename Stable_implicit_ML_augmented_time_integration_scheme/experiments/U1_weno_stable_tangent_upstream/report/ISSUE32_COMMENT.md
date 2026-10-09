Pull request: #33.

While writing the tests I found one more case: a near-flat stencil next to a jump (a step line, 1.0 / 0.125 with 1e-14 noise in the flat parts). There, the rule as described above still had a second cancellation, in the weight tangent dω_k = (dα_k − ω_k Σ dα_j)/A with ω_k → 1. On that line the dot-product defect was 2.7e-5 to 4.2e-5 (stock 6e-3) and jacfwd vs jacrev differed by 2.9e-3 (stock 0.34).

The PR also rewrites the weight tangent as dω_k = ((Σ_{j≠k} ω_j) dα_k − ω_k Σ_{j≠k} dα_j)/A. On the step line this gives a dot-product defect of 4.7e-17, additivity 2.6e-16 and jacfwd vs jacrev 7.8e-16. Flat and smooth data are unchanged, and the primal is still bitwise identical.
