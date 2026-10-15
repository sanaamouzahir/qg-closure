# S1 summary
- c1_stiff_limit: exit 0, wall 0 s (1 s resolution)
- c3_strict: exit 0, wall 1 s (1 s resolution)
- c4_error_and_stability: exit 0, wall 1 s (1 s resolution)
- c5_start_and_varstep: exit 0, wall 0 s (1 s resolution)

sha check: all 8 files MATCH (see S1_sha_check.txt). Scripts run on copy x4_inputs_copy, cwd x4_run_cwd (holds numerators_exact.npy from c3_strict).

## Comparison to MANIFEST smoke excerpts (line by line for lines present there)
- c1_stiff_limit: all excerpt lines identical (Laurent coefficients, all 7 coefficient lines). No differing number.
- c3_strict: all excerpt lines identical (from "All numerators allowed degree 5" to the final P/E - e^x line). No differing number.
  Not in the excerpt (leading block, informational): "Documented degree pattern (P4,W1 4,W0 3,Wm 2,Wd 3)": rank 20 of 21, 1-parameter family; regenerated P/W1/W0/Wm/Wd differ from documented, max|diff| 9.3e-03 / 4.2e-02 / 5.6e-02 / 1.4e-02 / 2.8e-02 (family member, not the unique strict solution; the later strict+order-4 block reproduces documented to <=2e-06).
- c4_error_and_stability: all excerpt lines identical ((b) stability table and (c) W_omega table). No differing number. Sections (a) and restricted-denominator g-table are not in the excerpt.
- c5_start_and_varstep: all excerpt lines identical. No differing number. (Output begins at "(d) one-step Hermite member"; excerpt starts at the l_Nd1 line.)
