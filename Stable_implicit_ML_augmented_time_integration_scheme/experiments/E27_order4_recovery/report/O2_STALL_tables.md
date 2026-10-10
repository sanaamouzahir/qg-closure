# Weak-heater Newton floor (20× step 122, 10× step 198): replay diagnostics

Cell: weak heater 128³ (Δx = 1/128), linear reconstruction weights, running weight set, E26 arm g (items 1+3+5, τ_in 3e-2), E25 guard with band, deterministic XLA ops. The failing step is replayed from the saved history, one change per arm. Per pass: true |G|/|G0|, Newton update |δ_k| (scheme norm), contraction |G_k|/|G_{k−1}|, GCRO claimed vs true linear residual. Per Newton iterate: positivity-limiter faces (count, newly limited, released vs the previous iterate) and HLLC selection-code changes per axis (cell-centred indicator).

## REP / Q1a_128 / x10 / base — ok
step 198: FAIL_floor_gt_1e-3, passes 2, |G0| 2.00e-06, floor/G0 4.34e-01, f 7 (+3 diagnostic), wall 2.8 s, error —

| pass | true |G|/|G0| | contraction | |δ_k| | GCRO claimed | GCRO true | new vecs | kept in |
|---|---|---|---|---|---|---|---|
| 1 | 4.35e-01 | 4.35e-01 | 1.58e-06 | 2.32e-03 | 2.32e-03 | 1 | 0 |
| 2 | 4.34e-01 | 9.98e-01 | 8.70e-07 | 2.44e-03 | 2.44e-03 | 1 | 1 |

| iterate | limited faces (ρ-mask+p-mask sum) | newly limited | released | HLLC code changes x/y/z |
|---|---|---|---|---|
| 0 | [14520.0, 0.0] | — | — | — |
| 1 | [14472.0, 0.0] | 0 | 48 | [4764, 4764, 4716] |

## REP / Q1a_128 / x10 / eps01 — ok
step 198: FAIL_floor_gt_1e-3, passes 2, |G0| 2.00e-06, floor/G0 4.34e-01, f 7 (+3 diagnostic), wall 2.5 s, error —

| pass | true |G|/|G0| | contraction | |δ_k| | GCRO claimed | GCRO true | new vecs | kept in |
|---|---|---|---|---|---|---|---|
| 1 | 4.35e-01 | 4.35e-01 | 1.58e-06 | 2.32e-03 | 2.32e-03 | 1 | 0 |
| 2 | 4.34e-01 | 9.98e-01 | 8.70e-07 | 2.44e-03 | 2.44e-03 | 1 | 1 |

| iterate | limited faces (ρ-mask+p-mask sum) | newly limited | released | HLLC code changes x/y/z |
|---|---|---|---|---|
| 0 | [14520.0, 0.0] | — | — | — |
| 1 | [14472.0, 0.0] | 0 | 48 | [18703, 18703, 18538] |

## REP / Q1a_128 / x10 / nofloor — ok
step 198: cap_hit, passes 15, |G0| 2.00e-06, floor/G0 —, f 33 (+16 diagnostic), wall 4.7 s, error —

| pass | true |G|/|G0| | contraction | |δ_k| | GCRO claimed | GCRO true | new vecs | kept in |
|---|---|---|---|---|---|---|---|
| 1 | 4.35e-01 | 4.35e-01 | 1.58e-06 | 2.32e-03 | 2.32e-03 | 1 | 0 |
| 2 | 4.34e-01 | 9.98e-01 | 8.70e-07 | 2.44e-03 | 2.44e-03 | 1 | 1 |
| 3 | 4.34e-01 | 1.00e+00 | 8.68e-07 | 6.91e-03 | 6.91e-03 | 0 | 2 |
| 4 | 4.34e-01 | 1.00e+00 | 8.68e-07 | 2.45e-03 | 2.45e-03 | 0 | 2 |
| 5 | 4.34e-01 | 1.00e+00 | 8.68e-07 | 6.91e-03 | 6.91e-03 | 0 | 2 |
| 6 | 4.34e-01 | 1.00e+00 | 8.68e-07 | 2.45e-03 | 2.45e-03 | 0 | 2 |
| 7 | 4.34e-01 | 1.00e+00 | 8.68e-07 | 6.91e-03 | 6.91e-03 | 0 | 2 |
| 8 | 4.34e-01 | 1.00e+00 | 8.68e-07 | 2.45e-03 | 2.45e-03 | 0 | 2 |
| 9 | 4.34e-01 | 1.00e+00 | 8.68e-07 | 6.91e-03 | 6.91e-03 | 0 | 2 |
| 10 | 4.34e-01 | 1.00e+00 | 8.68e-07 | 2.45e-03 | 2.45e-03 | 0 | 2 |
| 11 | 4.34e-01 | 1.00e+00 | 8.68e-07 | 6.91e-03 | 6.91e-03 | 0 | 2 |
| 12 | 4.34e-01 | 1.00e+00 | 8.68e-07 | 2.45e-03 | 2.45e-03 | 0 | 2 |
| 13 | 4.34e-01 | 1.00e+00 | 8.68e-07 | 6.91e-03 | 6.91e-03 | 0 | 2 |
| 14 | 4.34e-01 | 1.00e+00 | 8.68e-07 | 2.45e-03 | 2.45e-03 | 0 | 2 |
| 15 | 4.34e-01 | 1.00e+00 | 8.68e-07 | 6.91e-03 | 6.91e-03 | 0 | 2 |

| iterate | limited faces (ρ-mask+p-mask sum) | newly limited | released | HLLC code changes x/y/z |
|---|---|---|---|---|
| 0 | [14520.0, 0.0] | — | — | — |
| 1 | [14472.0, 0.0] | 0 | 48 | [4764, 4764, 4716] |
| 2 | [14520.0, 0.0] | 48 | 0 | [5191, 5191, 5034] |
| 3 | [14472.0, 0.0] | 0 | 48 | [6231, 6231, 6111] |
| 4 | [14520.0, 0.0] | 48 | 0 | [24223, 24223, 24055] |
| 5 | [14472.0, 0.0] | 0 | 48 | [25427, 25427, 25391] |
| 6 | [14520.0, 0.0] | 48 | 0 | [35204, 35204, 34927] |
| 7 | [14472.0, 0.0] | 0 | 48 | [27305, 27305, 27238] |
| 8 | [14520.0, 0.0] | 48 | 0 | [25725, 25725, 25672] |
| 9 | [14472.0, 0.0] | 0 | 48 | [26947, 26947, 26860] |
| 10 | [14520.0, 0.0] | 48 | 0 | [26945, 26945, 26858] |
| 11 | [14472.0, 0.0] | 0 | 48 | [27024, 27024, 27045] |
| 12 | [14520.0, 0.0] | 48 | 0 | [5130, 5130, 5100] |
| 13 | [14472.0, 0.0] | 0 | 48 | [26980, 26980, 26942] |
| 14 | [14520.0, 0.0] | 48 | 0 | [5880, 5880, 5780] |

## REP / Q1a_128 / x10 / reset — ok
step 198: FAIL_floor_gt_1e-3, passes 2, |G0| 2.00e-06, floor/G0 4.34e-01, f 7 (+3 diagnostic), wall 2.5 s, error —

| pass | true |G|/|G0| | contraction | |δ_k| | GCRO claimed | GCRO true | new vecs | kept in |
|---|---|---|---|---|---|---|---|
| 1 | 4.35e-01 | 4.35e-01 | 1.58e-06 | 2.32e-03 | 2.32e-03 | 1 | 0 |
| 2 | 4.34e-01 | 9.98e-01 | 8.70e-07 | 2.83e-03 | 2.83e-03 | 1 | 0 |

| iterate | limited faces (ρ-mask+p-mask sum) | newly limited | released | HLLC code changes x/y/z |
|---|---|---|---|---|
| 0 | [14520.0, 0.0] | — | — | — |
| 1 | [14472.0, 0.0] | 0 | 48 | [3842, 3842, 3808] |

## REP / Q1a_128 / x20 / base — ok
step 122: FAIL_floor_gt_1e-3, passes 2, |G0| 5.40e-05, floor/G0 2.05e-02, f 7 (+3 diagnostic), wall 2.7 s, error —

| pass | true |G|/|G0| | contraction | |δ_k| | GCRO claimed | GCRO true | new vecs | kept in |
|---|---|---|---|---|---|---|---|
| 1 | 2.05e-02 | 2.05e-02 | 5.50e-06 | 7.33e-04 | 7.33e-04 | 1 | 0 |
| 2 | 2.05e-02 | 9.99e-01 | 1.10e-06 | 4.73e-03 | 4.73e-03 | 1 | 1 |

| iterate | limited faces (ρ-mask+p-mask sum) | newly limited | released | HLLC code changes x/y/z |
|---|---|---|---|---|
| 0 | [14328.0, 0.0] | — | — | — |
| 1 | [14376.0, 0.0] | 48 | 0 | [3930, 3930, 3973] |

## REP / Q1a_128 / x20 / eps01 — ok
step 122: FAIL_floor_gt_1e-3, passes 2, |G0| 5.40e-05, floor/G0 2.05e-02, f 7 (+3 diagnostic), wall 2.5 s, error —

| pass | true |G|/|G0| | contraction | |δ_k| | GCRO claimed | GCRO true | new vecs | kept in |
|---|---|---|---|---|---|---|---|
| 1 | 2.05e-02 | 2.05e-02 | 5.50e-06 | 7.33e-04 | 7.33e-04 | 1 | 0 |
| 2 | 2.05e-02 | 9.99e-01 | 1.10e-06 | 4.73e-03 | 4.73e-03 | 1 | 1 |

| iterate | limited faces (ρ-mask+p-mask sum) | newly limited | released | HLLC code changes x/y/z |
|---|---|---|---|---|
| 0 | [14328.0, 0.0] | — | — | — |
| 1 | [14376.0, 0.0] | 48 | 0 | [10860, 10860, 11081] |

## REP / Q1a_128 / x20 / eps10 — ok
step 122: FAIL_floor_gt_1e-3, passes 2, |G0| 5.40e-05, floor/G0 2.05e-02, f 7 (+3 diagnostic), wall 2.8 s, error —

| pass | true |G|/|G0| | contraction | |δ_k| | GCRO claimed | GCRO true | new vecs | kept in |
|---|---|---|---|---|---|---|---|
| 1 | 2.05e-02 | 2.05e-02 | 5.50e-06 | 7.35e-04 | 7.35e-04 | 1 | 0 |
| 2 | 2.05e-02 | 9.99e-01 | 1.10e-06 | 4.73e-03 | 4.73e-03 | 1 | 1 |

| iterate | limited faces (ρ-mask+p-mask sum) | newly limited | released | HLLC code changes x/y/z |
|---|---|---|---|---|
| 0 | [14328.0, 0.0] | — | — | — |
| 1 | [14376.0, 0.0] | 48 | 0 | [3672, 3672, 3672] |

## REP / Q1a_128 / x20 / nofloor — ok
step 122: cap_hit, passes 15, |G0| 5.40e-05, floor/G0 —, f 34 (+16 diagnostic), wall 4.9 s, error —

| pass | true |G|/|G0| | contraction | |δ_k| | GCRO claimed | GCRO true | new vecs | kept in |
|---|---|---|---|---|---|---|---|
| 1 | 2.05e-02 | 2.05e-02 | 5.50e-06 | 7.33e-04 | 7.33e-04 | 1 | 0 |
| 2 | 2.05e-02 | 9.99e-01 | 1.10e-06 | 4.73e-03 | 4.73e-03 | 1 | 1 |
| 3 | 2.05e-02 | 1.00e+00 | 1.10e-06 | 2.31e-03 | 2.31e-03 | 1 | 2 |
| 4 | 2.05e-02 | 1.00e+00 | 1.10e-06 | 4.73e-03 | 4.73e-03 | 0 | 3 |
| 5 | 2.05e-02 | 1.00e+00 | 1.10e-06 | 2.31e-03 | 2.31e-03 | 0 | 3 |
| 6 | 2.05e-02 | 1.00e+00 | 1.10e-06 | 4.73e-03 | 4.73e-03 | 0 | 3 |
| 7 | 2.05e-02 | 1.00e+00 | 1.10e-06 | 2.31e-03 | 2.31e-03 | 0 | 3 |
| 8 | 2.05e-02 | 1.00e+00 | 1.10e-06 | 4.73e-03 | 4.73e-03 | 0 | 3 |
| 9 | 2.05e-02 | 1.00e+00 | 1.10e-06 | 2.31e-03 | 2.31e-03 | 0 | 3 |
| 10 | 2.05e-02 | 1.00e+00 | 1.10e-06 | 4.73e-03 | 4.73e-03 | 0 | 3 |
| 11 | 2.05e-02 | 1.00e+00 | 1.10e-06 | 2.31e-03 | 2.31e-03 | 0 | 3 |
| 12 | 2.05e-02 | 1.00e+00 | 1.10e-06 | 4.73e-03 | 4.73e-03 | 0 | 3 |
| 13 | 2.05e-02 | 1.00e+00 | 1.10e-06 | 2.31e-03 | 2.31e-03 | 0 | 3 |
| 14 | 2.05e-02 | 1.00e+00 | 1.10e-06 | 4.73e-03 | 4.73e-03 | 0 | 3 |
| 15 | 2.05e-02 | 1.00e+00 | 1.10e-06 | 2.31e-03 | 2.31e-03 | 0 | 3 |

| iterate | limited faces (ρ-mask+p-mask sum) | newly limited | released | HLLC code changes x/y/z |
|---|---|---|---|---|
| 0 | [14328.0, 0.0] | — | — | — |
| 1 | [14376.0, 0.0] | 48 | 0 | [3930, 3930, 3973] |
| 2 | [14328.0, 0.0] | 0 | 48 | [10025, 10025, 10133] |
| 3 | [14376.0, 0.0] | 48 | 0 | [10425, 10425, 10516] |
| 4 | [14328.0, 0.0] | 0 | 48 | [6942, 6942, 7031] |
| 5 | [14376.0, 0.0] | 48 | 0 | [4164, 4164, 4201] |
| 6 | [14328.0, 0.0] | 0 | 48 | [8964, 8964, 9163] |
| 7 | [14376.0, 0.0] | 48 | 0 | [8529, 8529, 8691] |
| 8 | [14328.0, 0.0] | 0 | 48 | [9448, 9448, 9553] |
| 9 | [14376.0, 0.0] | 48 | 0 | [7203, 7203, 7254] |
| 10 | [14328.0, 0.0] | 0 | 48 | [8994, 8994, 9196] |
| 11 | [14376.0, 0.0] | 48 | 0 | [3937, 3937, 4054] |
| 12 | [14328.0, 0.0] | 0 | 48 | [10306, 10306, 10629] |
| 13 | [14376.0, 0.0] | 48 | 0 | [6529, 6529, 6767] |
| 14 | [14328.0, 0.0] | 0 | 48 | [4421, 4421, 4513] |

## REP / Q1a_128 / x20 / reset — ok
step 122: FAIL_floor_gt_1e-3, passes 2, |G0| 5.40e-05, floor/G0 2.05e-02, f 7 (+3 diagnostic), wall 2.5 s, error —

| pass | true |G|/|G0| | contraction | |δ_k| | GCRO claimed | GCRO true | new vecs | kept in |
|---|---|---|---|---|---|---|---|
| 1 | 2.05e-02 | 2.05e-02 | 5.50e-06 | 7.33e-04 | 7.33e-04 | 1 | 0 |
| 2 | 2.05e-02 | 9.99e-01 | 1.10e-06 | 5.97e-03 | 5.97e-03 | 1 | 0 |

| iterate | limited faces (ρ-mask+p-mask sum) | newly limited | released | HLLC code changes x/y/z |
|---|---|---|---|---|
| 0 | [14328.0, 0.0] | — | — | — |
| 1 | [14376.0, 0.0] | 48 | 0 | [8008, 8008, 8098] |

## REP / Q1a_128 / x20 / tin — ok
step 122: FAIL_floor_gt_1e-3, passes 2, |G0| 5.40e-05, floor/G0 2.05e-02, f 9 (+3 diagnostic), wall 2.8 s, error —

| pass | true |G|/|G0| | contraction | |δ_k| | GCRO claimed | GCRO true | new vecs | kept in |
|---|---|---|---|---|---|---|---|
| 1 | 2.05e-02 | 2.05e-02 | 5.51e-06 | 4.84e-05 | 4.84e-05 | 2 | 0 |
| 2 | 2.05e-02 | 9.99e-01 | 1.10e-06 | 7.09e-05 | 7.09e-05 | 2 | 2 |

| iterate | limited faces (ρ-mask+p-mask sum) | newly limited | released | HLLC code changes x/y/z |
|---|---|---|---|---|
| 0 | [14328.0, 0.0] | — | — | — |
| 1 | [14376.0, 0.0] | 48 | 0 | [68807, 68807, 68908] |

## SAVE / Q1a_128 / x10 / 198 — failed_step
march: 197 steps, failed at 198, clauses {'FAIL_floor_gt_1e-3': 1, 'E1': 196}; saved True
step 198: FAIL_floor_gt_1e-3, passes 2, |G0| 2.00e-06, floor/G0 4.34e-01, f 7 (+3 diagnostic), wall 0.8 s, error —

| pass | true |G|/|G0| | contraction | |δ_k| | GCRO claimed | GCRO true | new vecs | kept in |
|---|---|---|---|---|---|---|---|
| 1 | 4.35e-01 | 4.35e-01 | 1.58e-06 | 2.32e-03 | 2.32e-03 | 1 | 0 |
| 2 | 4.34e-01 | 9.98e-01 | 8.70e-07 | 2.44e-03 | 2.44e-03 | 1 | 1 |

| iterate | limited faces (ρ-mask+p-mask sum) | newly limited | released | HLLC code changes x/y/z |
|---|---|---|---|---|
| 0 | [14520.0, 0.0] | — | — | — |
| 1 | [14472.0, 0.0] | 0 | 48 | [4764, 4764, 4716] |

## SAVE / Q1a_128 / x20 / 122 — failed_step
march: 121 steps, failed at 122, clauses {'E1': 120, 'FAIL_floor_gt_1e-3': 1}; saved True
step 122: FAIL_floor_gt_1e-3, passes 2, |G0| 5.40e-05, floor/G0 2.05e-02, f 7 (+3 diagnostic), wall 0.8 s, error —

| pass | true |G|/|G0| | contraction | |δ_k| | GCRO claimed | GCRO true | new vecs | kept in |
|---|---|---|---|---|---|---|---|
| 1 | 2.05e-02 | 2.05e-02 | 5.50e-06 | 7.33e-04 | 7.33e-04 | 1 | 0 |
| 2 | 2.05e-02 | 9.99e-01 | 1.10e-06 | 4.73e-03 | 4.73e-03 | 1 | 1 |

| iterate | limited faces (ρ-mask+p-mask sum) | newly limited | released | HLLC code changes x/y/z |
|---|---|---|---|---|
| 0 | [14328.0, 0.0] | — | — | — |
| 1 | [14376.0, 0.0] | 48 | 0 | [3930, 3930, 3973] |

