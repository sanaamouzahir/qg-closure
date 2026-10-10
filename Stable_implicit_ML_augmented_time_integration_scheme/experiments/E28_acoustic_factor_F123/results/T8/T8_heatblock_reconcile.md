# T8 heat-block defect reconciliation (code/t8_heatblock_reconcile.py); heated wave at rest, heat 30, N 128

| CFL | x_max | field | norm | residual defect 6c | residual T-form | forward err 6c vs dense E^-1 | forward err T-form vs dense | cond E(X) |
|---|---|---|---|---|---|---|---|---|
| 0.05 | 3.8 | rho | weighted | 4.2e-03 | 1.1e-06 | 2.4e-04 | 2.1e-07 | 6.4e+01 |
| 0.05 | 3.8 | rho | raw-state-scaled | 3.8e-03 | 9.7e-07 | 2.2e-04 | 2.0e-07 | 6.4e+01 |
| 0.05 | 3.8 | all | weighted | 2.2e-03 | 9.3e-07 | 1.6e-04 | 2.4e-07 | 6.4e+01 |
| 0.05 | 3.8 | all | raw-state-scaled | 2.7e-03 | 1.2e-06 | 2.1e-04 | 3.0e-07 | 6.4e+01 |
| 0.1 | 7.5 | rho | weighted | 3.8e-02 | 2.7e-06 | 3.8e-04 | 3.5e-07 | 5.1e+02 |
| 0.1 | 7.5 | rho | raw-state-scaled | 3.4e-02 | 2.4e-06 | 3.6e-04 | 3.3e-07 | 5.1e+02 |
| 0.1 | 7.5 | all | weighted | 2.0e-02 | 2.4e-06 | 2.8e-04 | 3.2e-07 | 5.1e+02 |
| 0.1 | 7.5 | all | raw-state-scaled | 2.5e-02 | 3.0e-06 | 3.5e-04 | 4.1e-07 | 5.1e+02 |
| 0.25 | 18.8 | rho | weighted | 1.2e+00 | 8.0e-06 | 5.8e-04 | 5.5e-07 | 1.7e+04 |
| 0.25 | 18.8 | rho | raw-state-scaled | 1.1e+00 | 7.3e-06 | 5.5e-04 | 5.1e-07 | 1.7e+04 |
| 0.25 | 18.8 | all | weighted | 6.5e-01 | 6.7e-06 | 4.4e-04 | 4.1e-07 | 1.7e+04 |
| 0.25 | 18.8 | all | raw-state-scaled | 8.2e-01 | 8.3e-06 | 5.6e-04 | 5.2e-07 | 1.7e+04 |
| 0.5 | 37.6 | rho | weighted | 2.3e+01 | 1.8e-05 | 6.8e-04 | 6.4e-07 | 3.6e+05 |
| 0.5 | 37.6 | rho | raw-state-scaled | 2.1e+01 | 1.6e-05 | 6.4e-04 | 6.0e-07 | 3.6e+05 |
| 0.5 | 37.6 | all | weighted | 1.2e+01 | 1.3e-05 | 5.2e-04 | 5.4e-07 | 3.6e+05 |
| 0.5 | 37.6 | all | raw-state-scaled | 1.5e+01 | 1.6e-05 | 6.5e-04 | 6.7e-07 | 3.6e+05 |
| 1 | 75.3 | rho | weighted | 4.6e+02 | 4.1e-05 | 6.7e-04 | 6.4e-07 | 9.1e+06 |
| 1 | 75.3 | rho | raw-state-scaled | 4.2e+02 | 3.7e-05 | 6.3e-04 | 6.1e-07 | 9.1e+06 |
| 1 | 75.3 | all | weighted | 2.3e+02 | 2.4e-05 | 4.9e-04 | 5.1e-07 | 9.1e+06 |
| 1 | 75.3 | all | raw-state-scaled | 2.9e+02 | 3.0e-05 | 6.2e-04 | 6.4e-07 | 9.1e+06 |
| 2 | 150.6 | rho | weighted | 8.1e+03 | 1.0e-04 | 5.2e-04 | 4.0e-07 | 2.6e+08 |
| 2 | 150.6 | rho | raw-state-scaled | 7.3e+03 | 9.0e-05 | 4.9e-04 | 3.8e-07 | 2.6e+08 |
| 2 | 150.6 | all | weighted | 4.1e+03 | 4.9e-05 | 3.5e-04 | 2.8e-07 | 2.6e+08 |
| 2 | 150.6 | all | raw-state-scaled | 5.1e+03 | 6.1e-05 | 4.4e-04 | 3.5e-07 | 2.6e+08 |
| 4 | 301.2 | rho | weighted | 1.6e+05 | 6.2e-04 | 4.4e-04 | 3.2e-07 | 7.9e+09 |
| 4 | 301.2 | rho | raw-state-scaled | 1.4e+05 | 5.6e-04 | 4.1e-04 | 3.0e-07 | 7.9e+09 |
| 4 | 301.2 | all | weighted | 1.0e+05 | 2.7e-04 | 3.2e-04 | 2.3e-07 | 7.9e+09 |
| 4 | 301.2 | all | raw-state-scaled | 1.3e+05 | 3.3e-04 | 4.0e-04 | 2.9e-07 | 7.9e+09 |
| 8 | 602.4 | rho | weighted | 4.8e+06 | 8.5e-03 | 4.9e-04 | 6.1e-07 | 2.5e+11 |
| 8 | 602.4 | rho | raw-state-scaled | 4.3e+06 | 7.6e-03 | 4.6e-04 | 5.8e-07 | 2.5e+11 |
| 8 | 602.4 | all | weighted | 3.1e+06 | 4.6e-03 | 4.8e-04 | 1.1e-06 | 2.5e+11 |
| 8 | 602.4 | all | raw-state-scaled | 3.9e+06 | 5.7e-03 | 6.0e-04 | 1.4e-06 | 2.5e+11 |
