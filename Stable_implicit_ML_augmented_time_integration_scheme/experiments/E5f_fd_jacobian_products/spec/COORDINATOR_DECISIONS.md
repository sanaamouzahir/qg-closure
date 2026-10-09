# E5f coordinator decisions (2026-10-02). These override E5f_SPEC.md where they conflict, and must be cited in the report.

G1. Steps: per E5 D16, "10× and 20×" means 20× and 30× (20× first). F4 marches stay at 20×.

G2. Queue position: after all E5e jobs (global order F2/D16, as item 10), detached and laptop-independent like the rest. It is planned automatically on ORCD, nothing blocks, and STATUS.md covers it.

G3. Non-smooth switches. f contains binary positivity limiters (NASA flux limiter and interpolation limiter where the lane has them) and WENO nonlinear weights. A finite-difference step can cross a switch. In F1, also record the number of cells whose limiter state or WENO stencil selection differs between f(u^P) and f(u^P + h v) (or u^P − h v), next to the maximum cell-wise difference.

G4. Norm convention for h: the 2-norm over all cells with all five conservative fields stacked, as in the spec. Also record h itself per product, and ε_mach·‖f^P‖/(h·‖v‖) as a round-off estimate next to the measured error.

G5. In F3(c), A is no longer exactly linear (h depends on v). FGMRES tolerates this. The true residual is recomputed with the JVP-based A, as the spec says. Also record the residual computed with the FD-based A.

G6. Default configuration per case: E5d's best if available, otherwise E5e F5 (M8a, FGMRES(10), η = 0.1, δ = Z y). Record which one each run used.

G7. Infrastructure and rules as in E5 D7.
