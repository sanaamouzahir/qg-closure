B5c shows two false alarms among the five marginal stiff-heat failures. Sound in L with the exact factor
   (option-B and q ≡ 0 weights) at M = 64 completes with error 3.2e-4 when the threshold is 1e-2, but fails at step 1
   under 1e-3 (floors 1.40e-3 and 1.71e-3). PART_E's "largest stable Δt" for these two arms is therefore set by the
   threshold (M = 32 instead of ≥ 64). The other three marginal failures are true alarms at either threshold. On the
   cell marches (B2), a 1e-2 threshold would have let through stalls that later went non-finite (5.7e-3, 7.8e-3,
   8.4e-3). Options for the user: keep 1e-3 everywhere (safe; costs the M = 64 point on two arms), or keep it and
   report PART_E's largest stable Δt with the floor margin of the failing step as a footnote. A threshold scaled by
   the scheme's own error estimate (S-comb in B1, never measured) could in principle separate these cases.
