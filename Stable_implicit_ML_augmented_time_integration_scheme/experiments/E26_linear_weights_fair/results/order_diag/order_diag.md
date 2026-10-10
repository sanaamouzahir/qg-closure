# E26 order diagnostic - Taylor-Green 128^3, linear-weight f (2026-10-09T23:35:43+00:00)

Scheme as frozen (E15 arm c config for flow: item 1, tau_in 3e-3, chord at u_n, E1 + guard 1e-3) = 'base'. Each other variant changes ONE thing (DIAGNOSTIC, not a scheme change): tight = accept only at |G| <= 1e-10 |G0|, tau_in 1e-8, pass cap 30; eps10 / eps01 = every FD epsilon x10 / x0.1; start4 = RK3 start interval at h/4. Errors at the common end times 100, 200, 300, 400 h_RK3 (every M divides them) vs E17's linear-weight RK3 h/4 reference. h_RK3 = 1.0200e-4, t0 = 1.20002502, dx = 1/128. Raw f = full-f calls (start interval + steps), wall = measured s.

| variant | M | status | steps | clauses | e(100) | e(200) | e(300) | e(400) | raw f | wall s | passes | inner its | inner-cap hits | max |G|/|G0| accepted | eps_C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 2 | ok | 199/199 | {'S0_rel1e-6': 199} | 8.9e-11 | 1.35e-10 | 1.47e-10 | 1.58e-10 | 2795 | 206.1 | 398 | 796 | 0 | 4.96e-08 | 1e-07 |
| base | 5 | ok | 79/79 | {'E1': 2, 'S0_rel1e-6': 77} | 3.34e-10 | 4.26e-10 | 3.98e-10 | 3.66e-10 | 1674 | 128.3 | 237 | 512 | 0 | 5.94e-09 | 1e-07 |
| base | 10 | ok | 39/39 | {'E1': 2, 'S0_rel1e-6': 37} | 2.17e-09 | 2.88e-09 | 2.83e-09 | 2.75e-09 | 977 | 78.2 | 117 | 316 | 0 | 2.41e-08 | 1e-07 |
| base | 20 | ok | 19/19 | {'E1': 3, 'S0_rel1e-6': 16} | 9.87e-09 | 1.33e-08 | 1.43e-08 | 1.48e-08 | 667 | 54.8 | 57 | 226 | 0 | 4.56e-07 | 1e-07 |
| tight | 2 | failed_step | 1/199 | {'cap_hit': 1} | — | — | — | — | 371 | 36.1 | 30 | 150 | 0 | — | 1e-07 |
| tight | 5 | failed_step | 1/79 | {'cap_hit': 1} | — | — | — | — | 500 | 49.7 | 30 | 210 | 0 | — | 1e-07 |
| tight | 10 | failed_step | 1/39 | {'cap_hit': 1} | — | — | — | — | 631 | 62.8 | 30 | 268 | 0 | — | 1e-07 |
| tight | 20 | failed_step | 1/19 | {'cap_hit': 1} | — | — | — | — | 891 | 92.2 | 30 | 383 | 0 | — | 1e-07 |
| eps10 | 2 | ok | 199/199 | {'S0_rel1e-6': 199} | 8.92e-11 | 1.36e-10 | 1.48e-10 | 1.58e-10 | 2795 | 205.9 | 398 | 796 | 0 | 4.96e-08 | 1e-06 |
| eps10 | 5 | ok | 79/79 | {'E1': 2, 'S0_rel1e-6': 77} | 3.34e-10 | 4.26e-10 | 3.98e-10 | 3.66e-10 | 1674 | 128.2 | 237 | 512 | 0 | 5.83e-09 | 1e-06 |
| eps10 | 10 | ok | 39/39 | {'E1': 2, 'S0_rel1e-6': 37} | 2.17e-09 | 2.88e-09 | 2.83e-09 | 2.75e-09 | 977 | 78.1 | 117 | 316 | 0 | 2.41e-08 | 1e-06 |
| eps10 | 20 | ok | 19/19 | {'E1': 3, 'S0_rel1e-6': 16} | 9.87e-09 | 1.33e-08 | 1.43e-08 | 1.48e-08 | 667 | 54.8 | 57 | 226 | 0 | 2.44e-07 | 1e-06 |
| eps01 | 2 | ok | 199/199 | {'S0_rel1e-6': 199} | 8.9e-11 | 1.35e-10 | 1.47e-10 | 1.58e-10 | 2795 | 205.9 | 398 | 796 | 0 | 4.97e-08 | 1e-08 |
| eps01 | 5 | ok | 79/79 | {'E1': 2, 'S0_rel1e-6': 77} | 3.34e-10 | 4.26e-10 | 3.98e-10 | 3.66e-10 | 1674 | 128.3 | 237 | 512 | 0 | 1.28e-08 | 1e-08 |
| eps01 | 10 | ok | 39/39 | {'E1': 2, 'S0_rel1e-6': 37} | 2.17e-09 | 2.88e-09 | 2.83e-09 | 2.75e-09 | 977 | 78.2 | 117 | 316 | 0 | 4.65e-08 | 1e-08 |
| eps01 | 20 | ok | 19/19 | {'E1': 3, 'S0_rel1e-6': 16} | 9.87e-09 | 1.33e-08 | 1.43e-08 | 1.48e-08 | 667 | 54.9 | 57 | 226 | 0 | 4.44e-06 | 1e-08 |
| start4 | 2 | ok | 199/199 | {'S0_rel1e-6': 199} | 8.89e-11 | 1.35e-10 | 1.47e-10 | 1.58e-10 | 2813 | 206.3 | 398 | 796 | 0 | 4.96e-08 | 1e-07 |
| start4 | 5 | ok | 79/79 | {'E1': 2, 'S0_rel1e-6': 77} | 3.34e-10 | 4.26e-10 | 3.98e-10 | 3.66e-10 | 1719 | 129.7 | 237 | 512 | 0 | 5.94e-09 | 1e-07 |
| start4 | 10 | ok | 39/39 | {'E1': 2, 'S0_rel1e-6': 37} | 2.17e-09 | 2.88e-09 | 2.83e-09 | 2.75e-09 | 1067 | 80.7 | 117 | 316 | 0 | 2.41e-08 | 1e-07 |
| start4 | 20 | ok | 19/19 | {'E1': 3, 'S0_rel1e-6': 16} | 9.87e-09 | 1.33e-08 | 1.43e-08 | 1.48e-08 | 847 | 59.9 | 57 | 226 | 0 | 4.57e-07 | 1e-07 |

Slopes log(e2/e1)/log(M2/M1) at each common time (about 4 expected for a 4th-order scheme):

| variant | t/h_RK3 | 2->5 | 5->10 | 10->20 |
|---|---|---|---|---|
| base | 100 | 1.44 | 2.70 | 2.19 |
| base | 200 | 1.25 | 2.76 | 2.21 |
| base | 300 | 1.08 | 2.83 | 2.34 |
| base | 400 | 0.92 | 2.91 | 2.43 |
| tight | 100 | — | — | — |
| tight | 200 | — | — | — |
| tight | 300 | — | — | — |
| tight | 400 | — | — | — |
| eps10 | 100 | 1.44 | 2.70 | 2.19 |
| eps10 | 200 | 1.25 | 2.76 | 2.21 |
| eps10 | 300 | 1.08 | 2.83 | 2.34 |
| eps10 | 400 | 0.91 | 2.91 | 2.43 |
| eps01 | 100 | 1.44 | 2.70 | 2.19 |
| eps01 | 200 | 1.25 | 2.76 | 2.21 |
| eps01 | 300 | 1.09 | 2.83 | 2.34 |
| eps01 | 400 | 0.92 | 2.91 | 2.43 |
| start4 | 100 | 1.44 | 2.70 | 2.19 |
| start4 | 200 | 1.25 | 2.76 | 2.21 |
| start4 | 300 | 1.08 | 2.83 | 2.34 |
| start4 | 400 | 0.92 | 2.91 | 2.43 |

RK3 at h_RK3 on the same f: error at 100/200/300/400 h = ['3.07e-12', '3.83e-12', '4.01e-12', '4.06e-12'].

Reading guide (not a verdict): if 'tight' restores a slope near 4 the stop/solve tolerance limits the order; if eps10/eps01 move the errors the FD slope truncation/rounding does; if start4 moves them the start interval does; a slope that changes with the end time points to accumulation rather than a local defect.
