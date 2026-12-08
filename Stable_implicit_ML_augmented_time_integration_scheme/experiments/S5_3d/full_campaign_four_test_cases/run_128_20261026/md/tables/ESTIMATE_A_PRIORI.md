# Learned estimate, a-priori, per case and M (full_campaign_four_test_cases_128_20261026)

Trained on 356 steps (hot conduction bump, slab with pressure, Kelvin–Helmholtz variant, hot conduction bump 128^3), validated on 131 (Taylor–Green variant). TEST = Kelvin-Helmholtz 128^3, Taylor-Green 128^3, strong heater 128^3, weak heater 128^3 (never used for fitting or selection). Run-time estimate e = e_bound 10^min(0, net); an under-estimate loosens the stop test.

| set | case | M | n | median log10(est/exact) | rms | under 2x | under 10x | worst |
|---|---|---|---|---|---|---|---|---|
| test | strong heater 128^3 | 226 | 37 | -0.173 | 0.173 | 0% | 0% | -0.21 |
| test | strong heater 128^3 | 452 | 17 | -0.099 | 0.104 | 0% | 0% | -0.13 |
| test | Kelvin-Helmholtz 128^3 | 5 | 37 | -0.023 | 0.025 | 0% | 0% | -0.04 |
| test | Kelvin-Helmholtz 128^3 | 10 | 17 | -0.050 | 0.051 | 0% | 0% | -0.07 |
| test | weak heater 128^3 | 67 | 36 | -0.154 | 0.153 | 0% | 0% | -0.17 |
| test | weak heater 128^3 | 134 | 17 | -0.209 | 0.209 | 0% | 0% | -0.22 |
| test | Taylor-Green 128^3 | 5 | 37 | +0.014 | 0.017 | 0% | 0% | +0.00 |
| test | Taylor-Green 128^3 | 10 | 17 | +0.003 | 0.007 | 0% | 0% | +0.00 |
| val | Taylor–Green variant | 2.5 | 77 | +0.004 | 0.005 | 0% | 0% | -0.01 |
| val | Taylor–Green variant | 5 | 37 | +0.012 | 0.012 | 0% | 0% | +0.00 |
| val | Taylor–Green variant | 10 | 17 | -0.072 | 0.070 | 0% | 0% | -0.08 |
| train | hot conduction bump 128^3 | 400 | 28 | +0.007 | 0.014 | 0% | 0% | -0.01 |
| train | hot conduction bump 128^3 | 800 | 13 | -0.014 | 0.022 | 0% | 0% | -0.02 |
| train | hot conduction bump 128^3 | 1600 | 5 | -0.003 | 0.031 | 0% | 0% | -0.03 |
| train | hot conduction bump | 50 | 29 | +0.006 | 0.014 | 0% | 0% | -0.02 |
| train | hot conduction bump | 100 | 13 | +0.003 | 0.015 | 0% | 0% | -0.02 |
| train | hot conduction bump | 200 | 5 | -0.012 | 0.021 | 0% | 0% | -0.02 |
| train | hot conduction bump | 400 | 1 | +0.051 | 0.051 | 0% | 0% | +0.05 |
| train | Kelvin–Helmholtz variant | 2.5 | 77 | -0.001 | 0.009 | 0% | 0% | -0.04 |
| train | Kelvin–Helmholtz variant | 5 | 37 | -0.002 | 0.010 | 0% | 0% | -0.03 |
| train | Kelvin–Helmholtz variant | 10 | 17 | -0.000 | 0.017 | 0% | 0% | -0.02 |
| train | slab with pressure | 2.5 | 77 | -0.000 | 0.008 | 0% | 0% | -0.03 |
| train | slab with pressure | 5 | 37 | -0.011 | 0.014 | 0% | 0% | -0.03 |
| train | slab with pressure | 10 | 17 | -0.000 | 0.013 | 0% | 0% | -0.04 |
