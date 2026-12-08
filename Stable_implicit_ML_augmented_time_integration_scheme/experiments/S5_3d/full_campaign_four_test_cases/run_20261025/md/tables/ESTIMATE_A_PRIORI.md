# Learned estimate, a-priori, per case and M (full_campaign_four_test_cases_20261025)

Trained on 310 steps (hot bump, slab, Kelvin-Helmholtz variant), validated on 131 (Taylor-Green variant). TEST = Kelvin-Helmholtz, Taylor-Green, strong heater, weak heater (never used for fitting or selection). Run-time estimate e = e_bound 10^min(0, net); an under-estimate loosens the stop test.

| set | case | M | n | median log10(est/exact) | rms | under 2x | under 10x | worst |
|---|---|---|---|---|---|---|---|---|
| test | strong heater | 28.25 | 29 | -0.116 | 0.124 | 0% | 0% | -0.21 |
| test | strong heater | 56.5 | 13 | -0.232 | 0.233 | 0% | 0% | -0.28 |
| test | strong heater | 113 | 5 | -0.203 | 0.199 | 0% | 0% | -0.23 |
| test | Kelvin–Helmholtz | 2.5 | 77 | -0.024 | 0.031 | 0% | 0% | -0.08 |
| test | Kelvin–Helmholtz | 5 | 37 | -0.013 | 0.022 | 0% | 0% | -0.05 |
| test | Kelvin–Helmholtz | 10 | 17 | +0.000 | 0.002 | 0% | 0% | -0.01 |
| test | weak heater | 16.75 | 37 | -0.296 | 0.291 | 32% | 0% | -0.35 |
| test | weak heater | 33.5 | 17 | -0.302 | 0.304 | 53% | 0% | -0.33 |
| test | weak heater | 67 | 7 | -0.327 | 0.329 | 100% | 0% | -0.35 |
| test | Taylor–Green | 2.5 | 77 | +0.000 | 0.010 | 0% | 0% | -0.08 |
| test | Taylor–Green | 5 | 37 | +0.000 | 0.005 | 0% | 0% | -0.03 |
| test | Taylor–Green | 10 | 17 | +0.001 | 0.008 | 0% | 0% | -0.00 |
| val | Taylor–Green variant | 2.5 | 77 | +0.004 | 0.009 | 0% | 0% | -0.06 |
| val | Taylor–Green variant | 5 | 37 | +0.012 | 0.012 | 0% | 0% | +0.00 |
| val | Taylor–Green variant | 10 | 17 | -0.137 | 0.130 | 0% | 0% | -0.15 |
| train | hot conduction bump | 50 | 29 | +0.031 | 0.036 | 0% | 0% | -0.04 |
| train | hot conduction bump | 100 | 13 | -0.020 | 0.034 | 0% | 0% | -0.04 |
| train | hot conduction bump | 200 | 5 | +0.000 | 0.055 | 0% | 0% | -0.03 |
| train | hot conduction bump | 400 | 1 | +0.071 | 0.071 | 0% | 0% | +0.07 |
| train | Kelvin–Helmholtz variant | 2.5 | 77 | -0.005 | 0.039 | 0% | 0% | -0.11 |
| train | Kelvin–Helmholtz variant | 5 | 37 | -0.000 | 0.020 | 0% | 0% | -0.07 |
| train | Kelvin–Helmholtz variant | 10 | 17 | -0.000 | 0.016 | 0% | 0% | -0.04 |
| train | slab with pressure | 2.5 | 77 | -0.000 | 0.026 | 0% | 0% | -0.07 |
| train | slab with pressure | 5 | 37 | -0.020 | 0.032 | 0% | 0% | -0.07 |
| train | slab with pressure | 10 | 17 | -0.000 | 0.026 | 0% | 0% | -0.08 |
