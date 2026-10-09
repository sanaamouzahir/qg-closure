
### Cells, floored norm


#### frozen at u_n, floored norm

Ruled rule:

| cell | acoustic CFL | outcome | steps accepted | by 1e-6 | by floor | at pass cap | accepted with a capped pass | failed by rule | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | scheme err, last accepted step | f-equiv. per step | inner its per step | PASS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 0.89 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 5.1e-07 | 0.99994 (0.99994) | 6.3e-05 | 23 | 6 | pass |
| wave at rest, y = 1 | 2.55 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 8.6e-07 | 0.99945 (0.99945) | 8.8e-03 | 36 | 13 | pass |
| wave at rest, y = 2 | 5.09 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 3.6e-08 | 0.98889 (0.98887) | 3.3e-01 | 106 | 44 | pass |
| wave at rest, y = 3.5 | 8.91 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 1.8e-07 | 0.92965 (0.92964) | 1.1e+00 | 355 | 156 | pass |
| wave at rest, y = 7 | 17.83 | **rule FAIL at step 8** (pass 3, floor ‖G‖/‖G0‖ 3.1e-01) | 7 | 5 | 0 | 2 | 7 | 1 (step 8) | 1.3e-05 | 0.72863 (0.72863) | 9.1e-01 | 1652 | 743 | fail |
| wave at rest, y = 18 | 45.84 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 7.6e-02) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| against Mach 0.3, y = 1 | 2.55 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 9.5e-07 | 0.99911 (0.99883) | 2.0e-02 | 70 | 28 | pass |
| against Mach 0.3, y = 2 | 5.09 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 2.2e-08 | 0.97131 (0.96079) | 4.8e-01 | 448 | 199 | pass |
| against Mach 0.3, y = 3.5 | 8.91 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 3.0e-02) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| entropy spot, conv. CFL 0.5 | 1.67 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 4.0e-08 | ρ err 2.7e-04 | 1.2e-04 | 98 | 40 | pass |
| entropy spot, conv. CFL 1 | 3.33 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 4.6e-07 | ρ err 3.3e-03 | 3.2e-03 | 337 | 146 | pass |
| entropy spot, conv. CFL 2 | 6.67 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 4.6e-01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |

Old production rule S0 on the same code and histories, and E9 Part F (old rule):

| cell | S0 outcome | by 1e-6 | by floor | at pass cap | capped | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | S0 PASS | E9 Part F: PASS, status |
|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 20 steps | 20 | 0 | 0 | 0 | 5.1e-07 | 0.99994 (0.99994) | pass | pass, ok |
| wave at rest, y = 1 | 20 steps | 20 | 0 | 0 | 0 | 8.6e-07 | 0.99945 (0.99945) | pass | pass, ok |
| wave at rest, y = 2 | 20 steps | 20 | 0 | 0 | 0 | 3.6e-08 | 0.98889 (0.98887) | pass | pass, ok |
| wave at rest, y = 3.5 | 20 steps | 20 | 0 | 0 | 0 | 1.8e-07 | 0.92965 (0.92964) | pass | pass, ok |
| wave at rest, y = 7 | non-finite at step 14 | 5 | 6 | 2 | 13 | 3.5e+00 | 3.57747 (0.72863) | fail | fail, wall limit after 4 steps |
| wave at rest, y = 18 | non-finite at step 3 | 0 | 2 | 0 | 2 | 2.0e-01 | – | fail | fail, nonfinite at step 3 |
| against Mach 0.3, y = 1 | 20 steps | 20 | 0 | 0 | 0 | 9.5e-07 | 0.99911 (0.99883) | pass | pass, ok |
| against Mach 0.3, y = 2 | 20 steps | 20 | 0 | 0 | 0 | 2.2e-08 | 0.97131 (0.96079) | pass | pass, ok |
| against Mach 0.3, y = 3.5 | non-finite at step 7 | 0 | 6 | 0 | 6 | 4.2e-01 | 5.32980 (0.60644) | fail | fail, nonfinite at step 7 |
| entropy spot, conv. CFL 0.5 | 20 steps | 20 | 0 | 0 | 0 | 4.0e-08 | ρ err 2.7e-04 | pass | pass, ok |
| entropy spot, conv. CFL 1 | 20 steps | 20 | 0 | 0 | 0 | 4.6e-07 | ρ err 3.3e-03 | pass | pass, ok |
| entropy spot, conv. CFL 2 | non-finite at step 10 | 0 | 9 | 0 | 9 | 1.7e+00 | – | fail | fail, nonfinite at step 10 |

PASS counts (of 12; criterion of E9 Part F: 20 finite steps, no capped step, wave ratio within 2% of the prediction): ruled rule 8, old S0 here 8, E9 Part F 8.


#### linearised about u^P, floored norm

Ruled rule:

| cell | acoustic CFL | outcome | steps accepted | by 1e-6 | by floor | at pass cap | accepted with a capped pass | failed by rule | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | scheme err, last accepted step | f-equiv. per step | inner its per step | PASS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 0.89 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 1.1e-07 | 0.99994 (0.99994) | 1.9e-05 | 23 | 6 | pass |
| wave at rest, y = 1 | 2.55 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 6.6e-07 | 0.99945 (0.99945) | 8.9e-03 | 32 | 10 | pass |
| wave at rest, y = 2 | 5.09 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 1.0e-06 | 0.98888 (0.98887) | 3.3e-01 | 57 | 22 | pass |
| wave at rest, y = 3.5 | 8.91 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 1.4e-01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| wave at rest, y = 7 | 17.83 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 5.3e-02) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| wave at rest, y = 18 | 45.84 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 5.6e-02) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| against Mach 0.3, y = 1 | 2.55 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 8.9e-07 | 0.99911 (0.99883) | 2.0e-02 | 66 | 27 | pass |
| against Mach 0.3, y = 2 | 5.09 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 9.7e-07 | 0.97131 (0.96079) | 4.8e-01 | 299 | 132 | pass |
| against Mach 0.3, y = 3.5 | 8.91 | **rule FAIL at step 1** (pass 3, floor ‖G‖/‖G0‖ 5.6e-02) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| entropy spot, conv. CFL 0.5 | 1.67 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 7.8e-07 | ρ err 2.7e-04 | 1.3e-04 | 68 | 27 | pass |
| entropy spot, conv. CFL 1 | 3.33 | **rule FAIL at step 15** (pass 3, floor ‖G‖/‖G0‖ 1.1e-03) | 14 | 14 | 0 | 0 | 1 | 1 (step 15) | 9.3e-07 | – | 2.4e-03 | 262 | 115 | fail |
| entropy spot, conv. CFL 2 | 6.67 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 3.3e-01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |

Old production rule S0 on the same code and histories, and E9 Part F (old rule):

| cell | S0 outcome | by 1e-6 | by floor | at pass cap | capped | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | S0 PASS | E9 Part F: PASS, status |
|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 20 steps | 20 | 0 | 0 | 0 | 1.1e-07 | 0.99994 (0.99994) | pass | pass, ok |
| wave at rest, y = 1 | 20 steps | 20 | 0 | 0 | 0 | 6.6e-07 | 0.99945 (0.99945) | pass | pass, ok |
| wave at rest, y = 2 | 20 steps | 20 | 0 | 0 | 0 | 1.0e-06 | 0.98888 (0.98887) | pass | pass, ok |
| wave at rest, y = 3.5 | 20 steps | 1 | 17 | 2 | 19 | 4.3e-01 | 1.33852 (0.92964) | fail | fail, wall limit after 11 steps |
| wave at rest, y = 7 | non-finite at step 8 | 0 | 7 | 0 | 7 | 5.3e-01 | 33.09895 (0.72863) | fail | fail, nonfinite at step 8 |
| wave at rest, y = 18 | non-finite at step 6 | 0 | 5 | 0 | 5 | 5.6e-01 | – | fail | fail, nonfinite at step 6 |
| against Mach 0.3, y = 1 | 20 steps | 20 | 0 | 0 | 0 | 8.9e-07 | 0.99911 (0.99883) | pass | pass, ok |
| against Mach 0.3, y = 2 | 20 steps | 20 | 0 | 0 | 0 | 9.7e-07 | 0.97131 (0.96079) | pass | pass, ok |
| against Mach 0.3, y = 3.5 | non-finite at step 15 | 3 | 10 | 1 | 14 | 3.4e-01 | 2.60154 (0.89111) | fail | fail, nonfinite at step 15 |
| entropy spot, conv. CFL 0.5 | 20 steps | 20 | 0 | 0 | 0 | 7.8e-07 | ρ err 2.7e-04 | pass | pass, ok |
| entropy spot, conv. CFL 1 | 20 steps | 19 | 1 | 0 | 2 | 1.1e-03 | ρ err 3.2e-03 | fail | fail, ok |
| entropy spot, conv. CFL 2 | non-finite at step 10 | 0 | 9 | 0 | 9 | 8.3e-01 | – | fail | fail, nonfinite at step 10 |

PASS counts (of 12; criterion of E9 Part F: 20 finite steps, no capped step, wave ratio within 2% of the prediction): ruled rule 6, old S0 here 6, E9 Part F 6.


#### full residual, floored norm

Ruled rule:

| cell | acoustic CFL | outcome | steps accepted | by 1e-6 | by floor | at pass cap | accepted with a capped pass | failed by rule | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | scheme err, last accepted step | f-equiv. per step | inner its per step | PASS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 0.89 | 20 steps | 20 | 19 | 1 | 0 | 18 | 0 | 4.7e-06 | 0.99994 (0.99994) | 6.7e-06 | 640 | 213 | fail |
| wave at rest, y = 1 | 2.55 | 20 steps | 20 | 0 | 12 | 8 | 20 | 0 | 8.5e-05 | 0.99945 (0.99945) | 8.8e-03 | 1771 | 793 | fail |
| wave at rest, y = 2 | 5.09 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 1.4e-01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| wave at rest, y = 3.5 | 8.91 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 2.3e+00) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| wave at rest, y = 7 | 17.83 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 3.3e+00) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| wave at rest, y = 18 | 45.84 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 1.8e+01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| against Mach 0.3, y = 1 | 2.55 | **rule FAIL at step 6** (pass 4, floor ‖G‖/‖G0‖ 3.6e-03) | 5 | 3 | 0 | 2 | 5 | 1 (step 6) | 2.1e-06 | – | 6.5e-03 | 2052 | 908 | fail |
| against Mach 0.3, y = 2 | 5.09 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 1.3e+01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| against Mach 0.3, y = 3.5 | 8.91 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 9.4e-01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| entropy spot, conv. CFL 0.5 | 1.67 | **rule FAIL at step 19** (pass 5, floor ‖G‖/‖G0‖ 1.2e-02) | 18 | 0 | 3 | 15 | 18 | 1 (step 19) | 5.3e-04 | – | 1.2e-04 | 2116 | 912 | fail |
| entropy spot, conv. CFL 1 | 3.33 | **rule FAIL at step 1** (pass 4, floor ‖G‖/‖G0‖ 1.5e-01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| entropy spot, conv. CFL 2 | 6.67 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 9.3e-01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |

Old production rule S0 on the same code and histories, and E9 Part F (old rule):

| cell | S0 outcome | by 1e-6 | by floor | at pass cap | capped | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | S0 PASS | E9 Part F: PASS, status |
|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 20 steps | 19 | 1 | 0 | 18 | 4.7e-06 | 0.99994 (0.99994) | fail | fail, ok |
| wave at rest, y = 1 | 20 steps | 0 | 12 | 8 | 20 | 8.5e-05 | 0.99945 (0.99945) | fail | fail, wall limit after 7 steps |
| wave at rest, y = 2 | non-finite at step 9 | 0 | 8 | 0 | 8 | 1.6e+00 | 2.50884 (0.98887) | fail | fail, nonfinite at step 9 |
| wave at rest, y = 3.5 | non-finite at step 5 | 0 | 4 | 0 | 4 | 6.1e+00 | – | fail | fail, nonfinite at step 5 |
| wave at rest, y = 7 | non-finite at step 4 | 0 | 3 | 0 | 3 | 3.3e+00 | – | fail | fail, nonfinite at step 4 |
| wave at rest, y = 18 | non-finite at step 1 | 0 | 0 | 0 | 0 | – | – | fail | fail, nonfinite at step 1 |
| against Mach 0.3, y = 1 | 20 steps | 6 | 1 | 13 | 20 | 3.6e-03 | 0.99911 (0.99883) | fail | fail, wall limit after 7 steps |
| against Mach 0.3, y = 2 | non-finite at step 5 | 0 | 3 | 1 | 4 | 1.4e+03 | – | fail | fail, nonfinite at step 5 |
| against Mach 0.3, y = 3.5 | non-finite at step 5 | 0 | 4 | 0 | 4 | 1.2e+00 | – | fail | fail, nonfinite at step 5 |
| entropy spot, conv. CFL 0.5 | 20 steps | 0 | 4 | 16 | 20 | 1.2e-02 | ρ err 2.7e-04 | fail | fail, wall limit after 7 steps |
| entropy spot, conv. CFL 1 | non-finite at step 11 | 0 | 10 | 0 | 10 | 1.9e+00 | – | fail | fail, nonfinite at step 11 |
| entropy spot, conv. CFL 2 | non-finite at step 4 | 0 | 3 | 0 | 3 | 9.3e-01 | – | fail | fail, nonfinite at step 4 |

PASS counts (of 12; criterion of E9 Part F: 20 finite steps, no capped step, wave ratio within 2% of the prediction): ruled rule 0, old S0 here 0, E9 Part F 0.


### Cells, production norm


#### frozen at u_n, production norm

Ruled rule:

| cell | acoustic CFL | outcome | steps accepted | by 1e-6 | by floor | at pass cap | accepted with a capped pass | failed by rule | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | scheme err, last accepted step | f-equiv. per step | inner its per step | PASS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 0.89 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 4.8e-07 | 0.99994 (0.99994) | 6.3e-05 | 25 | 7 | pass |
| wave at rest, y = 1 | 2.55 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 6.6e-07 | 0.99945 (0.99945) | 8.8e-03 | 36 | 12 | pass |
| wave at rest, y = 2 | 5.09 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 8.8e-07 | 0.98889 (0.98887) | 3.3e-01 | 111 | 46 | pass |
| wave at rest, y = 3.5 | 8.91 | **rule FAIL at step 2** (pass 2, floor ‖G‖/‖G0‖ 5.1e-02) | 1 | 0 | 1 | 0 | 1 | 1 (step 2) | 7.8e-05 | – | 3.2e-01 | 693 | 310 | fail |
| wave at rest, y = 7 | 17.83 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 4.0e-02) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| wave at rest, y = 18 | 45.84 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 9.6e-02) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| against Mach 0.3, y = 1 | 2.55 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 9.5e-07 | 0.99911 (0.99883) | 2.0e-02 | 70 | 28 | pass |
| against Mach 0.3, y = 2 | 5.09 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 9.8e-07 | 0.97131 (0.96079) | 4.8e-01 | 410 | 181 | pass |
| against Mach 0.3, y = 3.5 | 8.91 | **rule FAIL at step 4** (pass 3, floor ‖G‖/‖G0‖ 3.1e-02) | 3 | 3 | 0 | 0 | 3 | 1 (step 4) | 9.0e-07 | – | 5.8e-01 | 1705 | 767 | fail |
| entropy spot, conv. CFL 0.5 | 1.67 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 4.5e-08 | ρ err 2.7e-04 | 1.2e-04 | 98 | 39 | pass |
| entropy spot, conv. CFL 1 | 3.33 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 4.2e-07 | ρ err 3.3e-03 | 3.2e-03 | 354 | 154 | pass |
| entropy spot, conv. CFL 2 | 6.67 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 5.6e-01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |

Old production rule S0 on the same code and histories, and E9 Part F (old rule):

| cell | S0 outcome | by 1e-6 | by floor | at pass cap | capped | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | S0 PASS | E9 Part F: PASS, status |
|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 20 steps | 20 | 0 | 0 | 0 | 4.8e-07 | 0.99994 (0.99994) | pass | pass, ok |
| wave at rest, y = 1 | 20 steps | 20 | 0 | 0 | 0 | 6.6e-07 | 0.99945 (0.99945) | pass | pass, ok |
| wave at rest, y = 2 | 20 steps | 20 | 0 | 0 | 0 | 8.8e-07 | 0.98889 (0.98887) | pass | pass, ok |
| wave at rest, y = 3.5 | 20 steps | 0 | 20 | 0 | 20 | 1.2e-01 | 1.25564 (0.92964) | fail | fail, wall limit after 14 steps |
| wave at rest, y = 7 | non-finite at step 6 | 0 | 5 | 0 | 5 | 5.7e-01 | – | fail | fail, nonfinite at step 6 |
| wave at rest, y = 18 | non-finite at step 4 | 0 | 3 | 0 | 3 | 7.2e+00 | – | fail | fail, nonfinite at step 4 |
| against Mach 0.3, y = 1 | 20 steps | 20 | 0 | 0 | 0 | 9.5e-07 | 0.99911 (0.99883) | pass | pass, ok |
| against Mach 0.3, y = 2 | 20 steps | 20 | 0 | 0 | 0 | 9.8e-07 | 0.97131 (0.96079) | pass | pass, ok |
| against Mach 0.3, y = 3.5 | non-finite at step 14 | 3 | 10 | 0 | 13 | 7.3e-02 | 1.87148 (0.85488) | fail | fail, wall limit after 13 steps |
| entropy spot, conv. CFL 0.5 | 20 steps | 20 | 0 | 0 | 0 | 4.5e-08 | ρ err 2.7e-04 | pass | pass, ok |
| entropy spot, conv. CFL 1 | 20 steps | 20 | 0 | 0 | 0 | 4.2e-07 | ρ err 3.3e-03 | pass | pass, ok |
| entropy spot, conv. CFL 2 | non-finite at step 9 | 0 | 8 | 0 | 8 | 5.6e-01 | – | fail | fail, nonfinite at step 9 |

PASS counts (of 12; criterion of E9 Part F: 20 finite steps, no capped step, wave ratio within 2% of the prediction): ruled rule 7, old S0 here 7, E9 Part F 7.


#### linearised about u^P, production norm

Ruled rule:

| cell | acoustic CFL | outcome | steps accepted | by 1e-6 | by floor | at pass cap | accepted with a capped pass | failed by rule | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | scheme err, last accepted step | f-equiv. per step | inner its per step | PASS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 0.89 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 2.5e-07 | 0.99994 (0.99994) | 1.9e-05 | 24 | 6 | pass |
| wave at rest, y = 1 | 2.55 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 7.2e-07 | 0.99945 (0.99945) | 8.9e-03 | 30 | 10 | pass |
| wave at rest, y = 2 | 5.09 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 9.2e-07 | 0.98888 (0.98887) | 3.3e-01 | 63 | 25 | pass |
| wave at rest, y = 3.5 | 8.91 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 7.8e-03) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| wave at rest, y = 7 | 17.83 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 2.4e-02) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| wave at rest, y = 18 | 45.84 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 1.0e-01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| against Mach 0.3, y = 1 | 2.55 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 8.9e-07 | 0.99911 (0.99883) | 2.0e-02 | 66 | 27 | pass |
| against Mach 0.3, y = 2 | 5.09 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 9.7e-07 | 0.97131 (0.96079) | 4.8e-01 | 301 | 133 | pass |
| against Mach 0.3, y = 3.5 | 8.91 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 6.9e-02) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| entropy spot, conv. CFL 0.5 | 1.67 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 8.5e-07 | ρ err 2.7e-04 | 1.3e-04 | 70 | 28 | pass |
| entropy spot, conv. CFL 1 | 3.33 | 20 steps | 20 | 20 | 0 | 0 | 1 | 0 | 9.7e-07 | ρ err 3.2e-03 | 3.2e-03 | 256 | 112 | fail |
| entropy spot, conv. CFL 2 | 6.67 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 4.5e-01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |

Old production rule S0 on the same code and histories, and E9 Part F (old rule):

| cell | S0 outcome | by 1e-6 | by floor | at pass cap | capped | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | S0 PASS | E9 Part F: PASS, status |
|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 20 steps | 20 | 0 | 0 | 0 | 2.5e-07 | 0.99994 (0.99994) | pass | pass, ok |
| wave at rest, y = 1 | 20 steps | 20 | 0 | 0 | 0 | 7.2e-07 | 0.99945 (0.99945) | pass | pass, ok |
| wave at rest, y = 2 | 20 steps | 20 | 0 | 0 | 0 | 9.2e-07 | 0.98888 (0.98887) | pass | pass, ok |
| wave at rest, y = 3.5 | 20 steps | 3 | 17 | 0 | 18 | 4.1e-01 | 1.61750 (0.92964) | fail | fail, wall limit after 13 steps |
| wave at rest, y = 7 | non-finite at step 8 | 0 | 7 | 0 | 7 | 4.6e-01 | 2.16429 (0.72863) | fail | fail, nonfinite at step 8 |
| wave at rest, y = 18 | non-finite at step 5 | 0 | 4 | 0 | 4 | 2.8e-01 | – | fail | fail, nonfinite at step 5 |
| against Mach 0.3, y = 1 | 20 steps | 20 | 0 | 0 | 0 | 8.9e-07 | 0.99911 (0.99883) | pass | pass, ok |
| against Mach 0.3, y = 2 | 20 steps | 20 | 0 | 0 | 0 | 9.7e-07 | 0.97131 (0.96079) | pass | pass, ok |
| against Mach 0.3, y = 3.5 | grew > 1e3x at step 13 | 2 | 10 | 1 | 13 | 2.7e-01 | 12.87253 (0.85488) | fail | fail, grew > 1e3x at step 13 |
| entropy spot, conv. CFL 0.5 | 20 steps | 20 | 0 | 0 | 0 | 8.5e-07 | ρ err 2.7e-04 | pass | pass, ok |
| entropy spot, conv. CFL 1 | 20 steps | 20 | 0 | 0 | 1 | 9.7e-07 | ρ err 3.2e-03 | fail | fail, ok |
| entropy spot, conv. CFL 2 | non-finite at step 9 | 0 | 8 | 0 | 8 | 7.6e-01 | – | fail | fail, nonfinite at step 9 |

PASS counts (of 12; criterion of E9 Part F: 20 finite steps, no capped step, wave ratio within 2% of the prediction): ruled rule 6, old S0 here 6, E9 Part F 6.


#### full residual, production norm

Ruled rule:

| cell | acoustic CFL | outcome | steps accepted | by 1e-6 | by floor | at pass cap | accepted with a capped pass | failed by rule | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | scheme err, last accepted step | f-equiv. per step | inner its per step | PASS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 0.89 | 20 steps | 20 | 16 | 4 | 0 | 16 | 0 | 1.2e-04 | 0.99994 (0.99994) | 6.7e-06 | 796 | 272 | fail |
| wave at rest, y = 1 | 2.55 | 20 steps | 20 | 3 | 8 | 9 | 20 | 0 | 4.8e-05 | 0.99945 (0.99945) | 8.8e-03 | 1801 | 806 | fail |
| wave at rest, y = 2 | 5.09 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 3.1e+00) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| wave at rest, y = 3.5 | 8.91 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 5.8e+00) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| wave at rest, y = 7 | 17.83 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 5.7e+01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| wave at rest, y = 18 | 45.84 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 3.5e+04) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| against Mach 0.3, y = 1 | 2.55 | **rule FAIL at step 6** (pass 2, floor ‖G‖/‖G0‖ 5.7e-03) | 5 | 1 | 2 | 2 | 5 | 1 (step 6) | 2.3e-04 | – | 6.5e-03 | 1778 | 785 | fail |
| against Mach 0.3, y = 2 | 5.09 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 9.6e+00) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| against Mach 0.3, y = 3.5 | 8.91 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 8.4e+01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| entropy spot, conv. CFL 0.5 | 1.67 | **rule FAIL at step 3** (pass 2, floor ‖G‖/‖G0‖ 2.1e-02) | 2 | 0 | 2 | 0 | 2 | 1 (step 3) | 4.4e-05 | – | 6.0e-05 | 2225 | 951 | fail |
| entropy spot, conv. CFL 1 | 3.33 | **rule FAIL at step 1** (pass 8, floor ‖G‖/‖G0‖ 8.4e-03) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| entropy spot, conv. CFL 2 | 6.67 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 1.1e+00) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |

Old production rule S0 on the same code and histories, and E9 Part F (old rule):

| cell | S0 outcome | by 1e-6 | by floor | at pass cap | capped | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | S0 PASS | E9 Part F: PASS, status |
|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 20 steps | 16 | 4 | 0 | 16 | 1.2e-04 | 0.99994 (0.99994) | fail | fail, ok |
| wave at rest, y = 1 | 20 steps | 3 | 8 | 9 | 20 | 4.8e-05 | 0.99945 (0.99945) | fail | fail, wall limit after 7 steps |
| wave at rest, y = 2 | non-finite at step 7 | 0 | 6 | 0 | 6 | 3.1e+00 | 2.48775 (0.98887) | fail | fail, nonfinite at step 7 |
| wave at rest, y = 3.5 | non-finite at step 4 | 0 | 3 | 0 | 3 | 5.8e+00 | – | fail | fail, nonfinite at step 4 |
| wave at rest, y = 7 | non-finite at step 1 | 0 | 0 | 0 | 0 | – | – | fail | fail, nonfinite at step 1 |
| wave at rest, y = 18 | non-finite at step 1 | 0 | 0 | 0 | 0 | – | – | fail | fail, nonfinite at step 1 |
| against Mach 0.3, y = 1 | non-finite at step 16 | 1 | 12 | 2 | 9 | 7.2e+00 | 1.99937 (0.99888) | fail | fail, nonfinite at step 16 |
| against Mach 0.3, y = 2 | non-finite at step 8 | 0 | 7 | 0 | 7 | 9.6e+00 | 1.90773 (0.95948) | fail | fail, nonfinite at step 8 |
| against Mach 0.3, y = 3.5 | non-finite at step 1 | 0 | 0 | 0 | 0 | – | – | fail | fail, nonfinite at step 1 |
| entropy spot, conv. CFL 0.5 | non-finite at step 18 | 0 | 17 | 0 | 8 | 5.0e+00 | – | fail | fail, nonfinite at step 18 |
| entropy spot, conv. CFL 1 | non-finite at step 2 | 0 | 1 | 0 | 1 | 8.4e-03 | – | fail | fail, nonfinite at step 2 |
| entropy spot, conv. CFL 2 | non-finite at step 5 | 0 | 4 | 0 | 4 | 1.4e+00 | – | fail | fail, nonfinite at step 5 |

PASS counts (of 12; criterion of E9 Part F: 20 finite steps, no capped step, wave ratio within 2% of the prediction): ruled rule 0, old S0 here 0, E9 Part F 0.


### Smooth order problems (production tolerances; global error at T = 64h vs RK3 CFL 0.1)


#### sound wave (2 wavelengths, amplitude 1e-2, N = 64), floored norm

| form | M | Δt | steps | ruled: outcome | accepted | by 1e-6 | by floor | at pass cap | failed by rule | max accepted ‖G‖/‖G0‖ | global err | f-equiv/step | old S0: outcome | S0 global err | S0 1e-6/floor/cap | S0 max ‖G‖/‖G0‖ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| frozen at u_n | 1 | 7.812e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 9.3e-07 | 2.493e-06 | 18 | ok | 2.493e-06 | 63/0/0 | 9.3e-07 |
| frozen at u_n | 2 | 1.562e-02 | 31 | ok | 31 | 31 | 0 | 0 | 0 | 8.5e-07 | 9.042e-06 | 23 | ok | 9.042e-06 | 31/0/0 | 8.5e-07 |
| frozen at u_n | 4 | 3.125e-02 | 15 | ok | 15 | 15 | 0 | 0 | 0 | 5.8e-08 | 1.594e-04 | 48 | ok | 1.594e-04 | 15/0/0 | 5.8e-08 |
| frozen at u_n | 8 | 6.250e-02 | 7 | ok | 7 | 7 | 0 | 0 | 0 | 3.4e-07 | 2.827e-03 | 105 | ok | 2.827e-03 | 7/0/0 | 3.4e-07 |
| linearised about u^P | 1 | 7.812e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 3.6e-07 | 2.264e-05 | 19 | ok | 2.264e-05 | 63/0/0 | 3.6e-07 |
| linearised about u^P | 2 | 1.562e-02 | 31 | ok | 31 | 31 | 0 | 0 | 0 | 5.3e-07 | 1.252e-05 | 23 | ok | 1.252e-05 | 31/0/0 | 5.3e-07 |
| linearised about u^P | 4 | 3.125e-02 | 15 | ok | 15 | 15 | 0 | 0 | 0 | 7.2e-07 | 2.087e-04 | 32 | ok | 2.087e-04 | 15/0/0 | 7.2e-07 |
| linearised about u^P | 8 | 6.250e-02 | 7 | ok | 7 | 7 | 0 | 0 | 0 | 9.4e-07 | 3.184e-03 | 80 | ok | 3.184e-03 | 7/0/0 | 9.4e-07 |
| full residual | 1 | 7.812e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 9.7e-07 | 2.717e-06 | 44 | ok | 2.717e-06 | 63/0/0 | 9.7e-07 |
| full residual | 2 | 1.562e-02 | 31 | ok | 31 | 30 | 1 | 0 | 0 | 1.4e-04 | 8.579e-06 | 124 | ok | 8.579e-06 | 30/1/0 | 1.4e-04 |
| full residual | 4 | 3.125e-02 | 15 | **rule FAIL at step 3** | 2 | 1 | 0 | 1 | 1 (step 3) | 1.1e-06 | – | 214 | ok | 1.708e-04 | 6/5/4 | 2.8e-02 |
| full residual | 8 | 6.250e-02 | 7 | ok | 7 | 6 | 1 | 0 | 0 | 1.8e-03 | 2.827e-03 | 471 | ok | 2.827e-03 | 6/1/0 | 1.8e-03 |

#### entropy spot (amplitude 0.2, width 0.05, Mach 0.3, N = 128), floored norm

| form | M | Δt | steps | ruled: outcome | accepted | by 1e-6 | by floor | at pass cap | failed by rule | max accepted ‖G‖/‖G0‖ | global err | f-equiv/step | old S0: outcome | S0 global err | S0 1e-6/floor/cap | S0 max ‖G‖/‖G0‖ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| frozen at u_n | 1 | 3.255e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 3.3e-07 | 1.275e-06 | 25 | ok | 1.275e-06 | 63/0/0 | 3.3e-07 |
| frozen at u_n | 2 | 6.510e-03 | 31 | ok | 31 | 31 | 0 | 0 | 0 | 9.8e-07 | 6.762e-06 | 31 | ok | 6.762e-06 | 31/0/0 | 9.8e-07 |
| frozen at u_n | 4 | 1.302e-02 | 15 | ok | 15 | 15 | 0 | 0 | 0 | 5.2e-08 | 1.045e-04 | 99 | ok | 1.045e-04 | 15/0/0 | 5.2e-08 |
| frozen at u_n | 8 | 2.604e-02 | 7 | ok | 7 | 7 | 0 | 0 | 0 | 7.8e-07 | 1.542e-03 | 462 | ok | 1.542e-03 | 7/0/0 | 7.8e-07 |
| linearised about u^P | 1 | 3.255e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 6.4e-08 | 6.104e-07 | 25 | ok | 6.104e-07 | 63/0/0 | 6.4e-08 |
| linearised about u^P | 2 | 6.510e-03 | 31 | ok | 31 | 31 | 0 | 0 | 0 | 5.3e-07 | 8.125e-06 | 29 | ok | 8.125e-06 | 31/0/0 | 5.3e-07 |
| linearised about u^P | 4 | 1.302e-02 | 15 | ok | 15 | 15 | 0 | 0 | 0 | 9.2e-07 | 1.114e-04 | 68 | ok | 1.114e-04 | 15/0/0 | 9.2e-07 |
| linearised about u^P | 8 | 2.604e-02 | 7 | ok | 7 | 7 | 0 | 0 | 0 | 9.8e-07 | 1.543e-03 | 263 | ok | 1.543e-03 | 7/0/0 | 9.8e-07 |
| full residual | 1 | 3.255e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 8.4e-07 | 4.256e-07 | 158 | ok | 4.256e-07 | 63/0/0 | 8.4e-07 |
| full residual | 2 | 6.510e-03 | 31 | ok | 31 | 31 | 0 | 0 | 0 | 1.0e-06 | 6.718e-06 | 1228 | ok | 6.718e-06 | 31/0/0 | 1.0e-06 |
| full residual | 4 | 1.302e-02 | 15 | **rule FAIL at step 3** | 2 | 0 | 1 | 1 | 1 (step 3) | 8.3e-06 | – | 2340 | non-finite at step 11 | – | 0/9/1 | 1.9e+00 |
| full residual | 8 | 2.604e-02 | 7 | **rule FAIL at step 1** | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | ok | 3.745e-01 | 0/7/0 | 2.8e+00 |

#### sound wave (2 wavelengths, amplitude 1e-2, N = 64), production norm

| form | M | Δt | steps | ruled: outcome | accepted | by 1e-6 | by floor | at pass cap | failed by rule | max accepted ‖G‖/‖G0‖ | global err | f-equiv/step | old S0: outcome | S0 global err | S0 1e-6/floor/cap | S0 max ‖G‖/‖G0‖ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| frozen at u_n | 1 | 7.812e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 2.0e-07 | 2.427e-06 | 21 | ok | 2.427e-06 | 63/0/0 | 2.0e-07 |
| frozen at u_n | 2 | 1.562e-02 | 31 | ok | 31 | 31 | 0 | 0 | 0 | 9.5e-07 | 9.042e-06 | 24 | ok | 9.042e-06 | 31/0/0 | 9.5e-07 |
| frozen at u_n | 4 | 3.125e-02 | 15 | ok | 15 | 15 | 0 | 0 | 0 | 8.0e-08 | 1.594e-04 | 46 | ok | 1.594e-04 | 15/0/0 | 8.0e-08 |
| frozen at u_n | 8 | 6.250e-02 | 7 | ok | 7 | 7 | 0 | 0 | 0 | 2.4e-07 | 2.827e-03 | 108 | ok | 2.827e-03 | 7/0/0 | 2.4e-07 |
| linearised about u^P | 1 | 7.812e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 2.5e-08 | 2.264e-05 | 21 | ok | 2.264e-05 | 63/0/0 | 2.5e-08 |
| linearised about u^P | 2 | 1.562e-02 | 31 | ok | 31 | 31 | 0 | 0 | 0 | 7.4e-07 | 1.252e-05 | 23 | ok | 1.252e-05 | 31/0/0 | 7.4e-07 |
| linearised about u^P | 4 | 3.125e-02 | 15 | ok | 15 | 15 | 0 | 0 | 0 | 7.1e-07 | 2.087e-04 | 32 | ok | 2.087e-04 | 15/0/0 | 7.1e-07 |
| linearised about u^P | 8 | 6.250e-02 | 7 | ok | 7 | 7 | 0 | 0 | 0 | 8.9e-07 | 3.185e-03 | 71 | ok | 3.185e-03 | 7/0/0 | 8.9e-07 |
| full residual | 1 | 7.812e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 9.9e-07 | 2.717e-06 | 67 | ok | 2.717e-06 | 63/0/0 | 9.9e-07 |
| full residual | 2 | 1.562e-02 | 31 | ok | 31 | 30 | 1 | 0 | 0 | 1.4e-04 | 8.580e-06 | 145 | ok | 8.580e-06 | 30/1/0 | 1.4e-04 |
| full residual | 4 | 3.125e-02 | 15 | **rule FAIL at step 3** | 2 | 1 | 0 | 1 | 1 (step 3) | 1.4e-06 | – | 338 | ok | 1.718e-04 | 6/5/4 | 3.1e-02 |
| full residual | 8 | 6.250e-02 | 7 | ok | 7 | 6 | 1 | 0 | 0 | 7.9e-04 | 2.827e-03 | 447 | ok | 2.827e-03 | 6/1/0 | 7.9e-04 |

#### entropy spot (amplitude 0.2, width 0.05, Mach 0.3, N = 128), production norm

| form | M | Δt | steps | ruled: outcome | accepted | by 1e-6 | by floor | at pass cap | failed by rule | max accepted ‖G‖/‖G0‖ | global err | f-equiv/step | old S0: outcome | S0 global err | S0 1e-6/floor/cap | S0 max ‖G‖/‖G0‖ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| frozen at u_n | 1 | 3.255e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 4.9e-07 | 1.275e-06 | 25 | ok | 1.275e-06 | 63/0/0 | 4.9e-07 |
| frozen at u_n | 2 | 6.510e-03 | 31 | ok | 31 | 31 | 0 | 0 | 0 | 8.1e-07 | 6.762e-06 | 31 | ok | 6.762e-06 | 31/0/0 | 8.1e-07 |
| frozen at u_n | 4 | 1.302e-02 | 15 | ok | 15 | 15 | 0 | 0 | 0 | 6.6e-08 | 1.045e-04 | 99 | ok | 1.045e-04 | 15/0/0 | 6.6e-08 |
| frozen at u_n | 8 | 2.604e-02 | 7 | ok | 7 | 6 | 1 | 0 | 0 | 1.5e-06 | 1.542e-03 | 470 | ok | 1.542e-03 | 6/1/0 | 1.5e-06 |
| linearised about u^P | 1 | 3.255e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 3.8e-08 | 6.104e-07 | 25 | ok | 6.104e-07 | 63/0/0 | 3.8e-08 |
| linearised about u^P | 2 | 6.510e-03 | 31 | ok | 31 | 31 | 0 | 0 | 0 | 6.0e-07 | 8.123e-06 | 29 | ok | 8.123e-06 | 31/0/0 | 6.0e-07 |
| linearised about u^P | 4 | 1.302e-02 | 15 | ok | 15 | 15 | 0 | 0 | 0 | 8.3e-07 | 1.114e-04 | 70 | ok | 1.114e-04 | 15/0/0 | 8.3e-07 |
| linearised about u^P | 8 | 2.604e-02 | 7 | ok | 7 | 7 | 0 | 0 | 0 | 9.6e-07 | 1.548e-03 | 266 | ok | 1.548e-03 | 7/0/0 | 9.6e-07 |
| full residual | 1 | 3.255e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 9.8e-07 | 4.256e-07 | 157 | ok | 4.256e-07 | 63/0/0 | 9.8e-07 |
| full residual | 2 | 6.510e-03 | 31 | ok | 31 | 31 | 0 | 0 | 0 | 9.2e-07 | 6.718e-06 | 1259 | ok | 6.718e-06 | 31/0/0 | 9.2e-07 |
| full residual | 4 | 1.302e-02 | 15 | **rule FAIL at step 3** | 2 | 0 | 0 | 2 | 1 (step 3) | 3.1e-06 | – | 2226 | non-finite at step 11 | – | 0/8/2 | 4.1e+00 |
| full residual | 8 | 2.604e-02 | 7 | **rule FAIL at step 1** | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | non-finite at step 2 | – | 0/1/0 | 1.0e-02 |

### Every ruled-rule failure and what old S0 did on the same history

Population: the 40 marches (of 72) in which the ruled rule failed a step; the other 32 are step-for-step identical to old S0 (asserted in classify_fail.py).

| residual form | norm | cell | ruled rule fails at step | at pass | stall floor ‖G‖/‖G0‖ | old S0 at that step | old S0 afterwards | old S0 max accepted ‖G‖/‖G0‖ |
|---|---|---|---|---|---|---|---|---|
| frozen at u_n | floored norm | wave at rest, y = 7 | 8 | 3 | 3.1e-01 | floor accept, 3.1e-01 | non-finite at 14 | 3.5e+00 |
| frozen at u_n | floored norm | wave at rest, y = 18 | 1 | 2 | 7.6e-02 | floor accept, 7.6e-02 | non-finite at 3 | 2.0e-01 |
| frozen at u_n | floored norm | against Mach 0.3, y = 3.5 | 1 | 2 | 3.0e-02 | floor accept, 3.0e-02 | non-finite at 7 | 4.2e-01 |
| frozen at u_n | floored norm | entropy spot, conv. CFL 2 | 1 | 2 | 4.6e-01 | floor accept, 4.6e-01 | non-finite at 10 | 1.7e+00 |
| linearised about u^P | floored norm | wave at rest, y = 3.5 | 1 | 2 | 1.4e-01 | floor accept, 1.4e-01 | completed, ratio off 44% | 4.3e-01 |
| linearised about u^P | floored norm | wave at rest, y = 7 | 1 | 2 | 5.3e-02 | floor accept, 5.3e-02 | non-finite at 8 | 5.3e-01 |
| linearised about u^P | floored norm | wave at rest, y = 18 | 1 | 2 | 5.6e-02 | floor accept, 5.6e-02 | non-finite at 6 | 5.6e-01 |
| linearised about u^P | floored norm | against Mach 0.3, y = 3.5 | 1 | 3 | 5.6e-02 | floor accept, 5.6e-02 | non-finite at 15 | 3.4e-01 |
| linearised about u^P | floored norm | entropy spot, conv. CFL 1 | 15 | 3 | 1.1e-03 | floor accept, 1.1e-03 | completed, rho err 3.2e-03 (frozen-floor reference 3.3e-03) | 1.1e-03 |
| linearised about u^P | floored norm | entropy spot, conv. CFL 2 | 1 | 2 | 3.3e-01 | floor accept, 3.3e-01 | non-finite at 10 | 8.3e-01 |
| full residual | floored norm | wave at rest, y = 2 | 1 | 2 | 1.4e-01 | floor accept, 1.4e-01 | non-finite at 9 | 1.6e+00 |
| full residual | floored norm | wave at rest, y = 3.5 | 1 | 1 | 2.3e+00 | floor accept, 2.3e+00 | non-finite at 5 | 6.1e+00 |
| full residual | floored norm | wave at rest, y = 7 | 1 | 2 | 3.3e+00 | floor accept, 3.3e+00 | non-finite at 4 | 3.3e+00 |
| full residual | floored norm | wave at rest, y = 18 | 1 | 1 | 1.8e+01 | nonfinite, nan | non-finite at 1 | – |
| full residual | floored norm | against Mach 0.3, y = 1 | 6 | 4 | 3.6e-03 | floor accept, 3.6e-03 | completed, ratio within 0.03% of prediction | 3.6e-03 |
| full residual | floored norm | against Mach 0.3, y = 2 | 1 | 1 | 1.3e+01 | pass-cap accept, 1.4e+03 | non-finite at 5 | 1.4e+03 |
| full residual | floored norm | against Mach 0.3, y = 3.5 | 1 | 1 | 9.4e-01 | floor accept, 9.4e-01 | non-finite at 5 | 1.2e+00 |
| full residual | floored norm | entropy spot, conv. CFL 0.5 | 19 | 5 | 1.2e-02 | floor accept, 1.2e-02 | completed, rho err 2.7e-04 (frozen-floor reference 2.7e-04) | 1.2e-02 |
| full residual | floored norm | entropy spot, conv. CFL 1 | 1 | 4 | 1.5e-01 | floor accept, 1.5e-01 | non-finite at 11 | 1.9e+00 |
| full residual | floored norm | entropy spot, conv. CFL 2 | 1 | 1 | 9.3e-01 | floor accept, 9.3e-01 | non-finite at 4 | 9.3e-01 |
| frozen at u_n | production norm | wave at rest, y = 3.5 | 2 | 2 | 5.1e-02 | floor accept, 5.1e-02 | completed, ratio off 35% | 1.2e-01 |
| frozen at u_n | production norm | wave at rest, y = 7 | 1 | 2 | 4.0e-02 | floor accept, 4.0e-02 | non-finite at 6 | 5.7e-01 |
| frozen at u_n | production norm | wave at rest, y = 18 | 1 | 2 | 9.6e-02 | floor accept, 9.6e-02 | non-finite at 4 | 7.2e+00 |
| frozen at u_n | production norm | against Mach 0.3, y = 3.5 | 4 | 3 | 3.1e-02 | floor accept, 3.1e-02 | non-finite at 14 | 7.3e-02 |
| frozen at u_n | production norm | entropy spot, conv. CFL 2 | 1 | 2 | 5.6e-01 | floor accept, 5.6e-01 | non-finite at 9 | 5.6e-01 |
| linearised about u^P | production norm | wave at rest, y = 3.5 | 1 | 2 | 7.8e-03 | floor accept, 7.8e-03 | completed, ratio off 74% | 4.1e-01 |
| linearised about u^P | production norm | wave at rest, y = 7 | 1 | 2 | 2.4e-02 | floor accept, 2.4e-02 | non-finite at 8 | 4.6e-01 |
| linearised about u^P | production norm | wave at rest, y = 18 | 1 | 2 | 1.0e-01 | floor accept, 1.0e-01 | non-finite at 5 | 2.8e-01 |
| linearised about u^P | production norm | against Mach 0.3, y = 3.5 | 1 | 2 | 6.9e-02 | floor accept, 6.9e-02 | stopped by the driver: seeded amplitude grew > 1e3x at step 13 | 2.7e-01 |
| linearised about u^P | production norm | entropy spot, conv. CFL 2 | 1 | 2 | 4.5e-01 | floor accept, 4.5e-01 | non-finite at 9 | 7.6e-01 |
| full residual | production norm | wave at rest, y = 2 | 1 | 1 | 3.1e+00 | floor accept, 3.1e+00 | non-finite at 7 | 3.1e+00 |
| full residual | production norm | wave at rest, y = 3.5 | 1 | 1 | 5.8e+00 | floor accept, 5.8e+00 | non-finite at 4 | 5.8e+00 |
| full residual | production norm | wave at rest, y = 7 | 1 | 1 | 5.7e+01 | nonfinite, nan | non-finite at 1 | – |
| full residual | production norm | wave at rest, y = 18 | 1 | 1 | 3.5e+04 | nonfinite, nan | non-finite at 1 | – |
| full residual | production norm | against Mach 0.3, y = 1 | 6 | 2 | 5.7e-03 | floor accept, 5.7e-03 | non-finite at 16 | 7.2e+00 |
| full residual | production norm | against Mach 0.3, y = 2 | 1 | 1 | 9.6e+00 | floor accept, 9.6e+00 | non-finite at 8 | 9.6e+00 |
| full residual | production norm | against Mach 0.3, y = 3.5 | 1 | 1 | 8.4e+01 | nonfinite, nan | non-finite at 1 | – |
| full residual | production norm | entropy spot, conv. CFL 0.5 | 3 | 2 | 2.1e-02 | floor accept, 2.1e-02 | non-finite at 18 | 5.0e+00 |
| full residual | production norm | entropy spot, conv. CFL 1 | 1 | 8 | 8.4e-03 | floor accept, 8.4e-03 | non-finite at 2 | 8.4e-03 |
| full residual | production norm | entropy spot, conv. CFL 2 | 1 | 1 | 1.1e+00 | floor accept, 1.1e+00 | non-finite at 5 | 1.4e+00 |
