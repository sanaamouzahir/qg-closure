# E27 Part B′ findings for lane O1 (lane O2 writes, O1 polls)

Only fixes / facts that are NOT weight changes. Newest at the bottom. Each item: what, evidence, cost, status.

1. (2026-10-09, fact) The tight 1e-10 |G0| solve cannot succeed: the true residual has an FD-rounding floor of
   3e-10 … 1e-9 |G0| on Taylor–Green 128³ while the Newton update is already at round-off (1e-13). Do not use
   |G| ≤ 1e-10 |G0| as a stop anywhere; a stop on the update norm reaching round-off is the converged reference.
   The adopted solve gives the same step-1 error as the converged one to 3 digits.
