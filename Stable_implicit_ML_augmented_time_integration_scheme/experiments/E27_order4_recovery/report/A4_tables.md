# E27 A4 — Taylor–Green 128³, linear weights: exact (Krylov) vs rational weights

Case: Taylor–Green 128³, Δx = 1/128, h_RK3 = 1.0200e-4 (heat-limited), t0 = 1.2000250, window 400 h_RK3; scheme = E26 arm 'gt' (adopted config) with ONE change per arm. Error = scheme norm vs E17's certified linear-weight RK3 h/4 reference at T = 400 h. Order = log2(e(20×)/e(10×)) at the common end time.

| arm | M × h_RK3 (Δt) | steps | status | clauses | passes | inner its | err at 400 h | f raw (steps+start) | wall s | Krylov calls / L / m max / est max |
|---|---|---|---|---|---|---|---|---|---|---|
| rat | 10 (1.020e-03) | 39 | ok | {'E1': 2, 'S0_rel1e-6': 37} | 117 | 316 | 2.751e-09 | 977 | 79 | 0 / 0 / 0 / 0.0e+00 |
| rat | 20 (2.040e-03) | 19 | ok | {'E1': 3, 'S0_rel1e-6': 16} | 57 | 226 | 1.484e-08 | 667 | 56 | 0 / 0 / 0 / 0.0e+00 |
| kex | 10 (1.020e-03) | 39 | ok | {'E1': 13, 'S0_rel1e-6': 26} | 114 | 345 | 1.575e-10 | 1029 | 353 | 551 / 8007 / 17 / 5.0e-11 |
| kex | 20 (2.040e-03) | 19 | ok | {'E1': 19} | 56 | 279 | 1.596e-09 | 771 | 400 | 393 / 7842 / 23 / 5.0e-11 |
| ratu | 10 (1.020e-03) | 39 | ok | {'E1': 39} | 117 | 351 | 2.748e-09 | 1047 | 1761 | 1160 / 31880 / 32 / 9.9e-11 |
| ratu | 20 (2.040e-03) | 19 | ok | {'E1': 19} | 56 | 278 | 1.482e-08 | 769 | 1955 | 804 / 29028 / 40 / 9.6e-11 |

| arm | order 10× → 20× |
|---|---|
| rat | 2.43 |
| kex | 3.34 |
| ratu | 2.43 |

Errors along the window (every 20 h):

| arm | M | 40 | 80 | 120 | 160 | 200 | 240 | 280 | 320 | 360 | 400 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rat | 10 | 1.60e-09 | 2.17e-09 | 2.19e-09 | 2.58e-09 | 2.88e-09 | 2.87e-09 | 2.83e-09 | 2.84e-09 | 2.81e-09 | 2.75e-09 |
| rat | 20 | 4.62e-09 | 9.40e-09 | 9.86e-09 | 1.11e-08 | 1.33e-08 | 1.41e-08 | 1.42e-08 | 1.45e-08 | 1.48e-08 | 1.48e-08 |
| kex | 10 | 3.39e-10 | 2.01e-10 | 2.64e-10 | 2.59e-10 | 2.36e-10 | 2.08e-10 | 1.83e-10 | 1.69e-10 | 1.62e-10 | 1.58e-10 |
| kex | 20 | 9.60e-10 | 1.00e-09 | 1.26e-09 | 1.41e-09 | 1.49e-09 | 1.56e-09 | 1.60e-09 | 1.61e-09 | 1.60e-09 | 1.60e-09 |
| ratu | 10 | 1.60e-09 | 2.17e-09 | 2.19e-09 | 2.57e-09 | 2.87e-09 | 2.86e-09 | 2.82e-09 | 2.84e-09 | 2.81e-09 | 2.75e-09 |
| ratu | 20 | 4.61e-09 | 9.33e-09 | 9.81e-09 | 1.11e-08 | 1.32e-08 | 1.41e-08 | 1.42e-08 | 1.45e-08 | 1.48e-08 | 1.48e-08 |

## Smoke

```
[
 {
  "status": "ok",
  "M20": {
   "identity_rel": 5.683012072786006e-10,
   "tol_1e-10_vs_1e-12_rel": 1.6090909927944734e-11,
   "wall_s": 3.4080468309111893,
   "stats": {
    "calls": 4,
    "L": 74,
    "substeps": 4,
    "m_max": 20,
    "est_max_rel": 1.71857746483949e-11,
    "breakdowns": 0
   },
   "x_max_power": 19.91283719689425
  },
  "M2": {
   "identity_rel": 1.0988677504586479e-12,
   "tol_1e-10_vs_1e-12_rel": 0.0,
   "wall_s": 1.024824719876051,
   "stats": {
    "calls": 8,
    "L": 114,
    "substeps": 8,
    "m_max": 20,
    "est_max_rel": 1.71857746483949e-11,
    "breakdowns": 0
   },
   "x_max_power": 1.9912837196894253
  },
  "rational_check_M2_rel": 9.344747587338495e-15,
  "verdict": "pass",
  "entry_wall_s": 17.101711140945554,
  "guard": {
   "c": 0.001,
   "family": "taylor_green",
   "on": true,
   "theta_clause": false
  },
  "krylov_stats": {
   "calls": 9,
   "L": 130,
   "substeps": 8,
   "m_max": 20,
   "est_max_rel": 1.71857746483949e-11,
   "breakdowns": 0
  }
 },
 {
  "krylov_stats": {
   "calls": 40,
   "L": 804,
   "substeps": 40,
   "m_max": 23,
   "est_max_rel": 4.460606670916569e-11,
   "breakdowns": 0
  },
  "krylov_tol": 1e-10,
  "krylov_m_max": 60,
  "arm": "kex",
  "arm_desc": "exact phi-weights by Krylov (tol 1e-10, m <= 60, time stepping), unmultiplied form, M_u^-1 = M^-1 E",
  "M": 20,
  "smoke": true,
  "status": "ok",
  "step": {
   "stop_fired": "E1",
   "passes": 3,
   "inner_its_per_pass": [
    5,
    5,
    5
   ],
   "G0": 0.00018725080499887208,
   "G_final_over_G0": 6.7891116518731435e-09,
   "failed": false,
   "fail_reason": null,
   "n_f": 38,
   "n_L": 518,
   "n_Lk": 1214,
   "wall_s": 21.083553431089967,
   "guard_refusals": 0,
   "guard_c": 0.001,
   "items": [
    1
   ],
   "finite": true
  },
  "verdict": "pass",
  "entry_wall_s": 80.52328334096819,
  "guard": {
   "c": 0.001,
   "family": "taylor_green",
   "on": true,
   "theta_clause": false
  }
 },
 {
  "krylov_stats": {
   "calls": 82,
   "L": 2970,
   "substeps": 0,
   "m_max": 40,
   "est_max_rel": 9.29633864825225e-11,
   "breakdowns": 2
  },
  "krylov_tol": 1e-10,
  "krylov_m_max": 60,
  "arm": "ratu",
  "arm_desc": "running rational weights by Krylov rational functions, unmultiplied form, M_u^-1 = M^-1 E",
  "M": 20,
  "smoke": true,
  "status": "ok",
  "step": {
   "stop_fired": "E1",
   "passes": 3,
   "inner_its_per_pass": [
    5,
    5,
    5
   ],
   "G0": 0.00018724420087989826,
   "G_final_over_G0": 6.032213897684678e-09,
   "failed": false,
   "fail_reason": null,
   "n_f": 38,
   "n_L": 1601,
   "n_Lk": 1214,
   "wall_s": 106.96541141113266,
   "guard_refusals": 0,
   "guard_c": 0.001,
   "items": [
    1
   ],
   "finite": true
  },
  "verdict": "pass",
  "entry_wall_s": 250.98321494227275,
  "guard": {
   "c": 0.001,
   "family": "taylor_green",
   "on": true,
   "theta_clause": false
  }
 }
]
```
