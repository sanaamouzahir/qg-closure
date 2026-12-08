# Floor check 08: numerical noise and the error metric

Verdict: RULED OUT. Solver noise, FD J·f, inexact solves, float64 round-off, the reference, the metric and T-hitting all sit 2 to 4 decades below the floor.

Sources:
- Rows: ORCD `run_hfr/json/halves_fullT_vs_ark3_3d/runs/<arm>/*.json`.
- Reference: `reference/{KHr_64,TGVL_64}.json`.
- Code at 3160b723: `hfa.py`, `ft3d.py`, `rhem3.py`, `nnj.py`.

## 1. FD and inexact solves: arms 1–2 show the same floor
Arms 1–2 come from job 27728303. They use exact J·v (`jf` not set) and MG-GMRES at 1e-12 (`solve_tol '1e-12'`), with no inexact solves.

Relative l2 error at T:

| TGV, N | 80 | 65 | 50 | 40 | 33 | 25 | 20 |
|---|---|---|---|---|---|---|---|
| arm 1 (NN2 + halves, exact) | 1.62e-7 | 7.47e-7 | 4.09e-7 | 4.28e-7 | 6.00e-7 | 3.84e-7 | 4.91e-7 |
| arm 2 (plain + halves, exact) | 1.81e-7 | 2.67e-7 | 1.91e-7 | 1.88e-7 | 1.51e-7 | 1.95e-7 | 5.67e-8 |
| arm 3 (66884ca4, FD + inexact) | 5.18e-8 | 2.98e-8 | 4.39e-8 | 7.10e-8 | 5.81e-8 | 4.33e-8 | 6.09e-8 |
| arm 4 (14ac168d, FD + inexact) | 1.05e-7 | 2.07e-8 | 4.37e-8 | 6.54e-8 | 1.08e-7 | 4.36e-8 | 6.59e-8 |

| KH, N | 100 | 80 | 65 | 50 | 40 | 33 | 25 | 20 |
|---|---|---|---|---|---|---|---|---|
| arm 1 | 2.77e-7 | 1.24e-7 | 7.28e-8 | 2.25e-7 | 1.95e-7 | 9.03e-8 | 2.48e-7 | 1.07e-7 |
| arm 2 | 1.62e-7 | 9.81e-8 | 9.11e-8 | 2.44e-7 | 8.76e-8 | 1.18e-7 | 3.29e-7 | 1.34e-7 |
| arm 3 | 2.36e-8 | 3.90e-8 | 6.30e-8 | 9.76e-8 | 3.98e-8 | 6.41e-8 | 8.87e-8 | 3.98e-8 |
| arm 4 | 2.73e-8 | 3.88e-8 | 6.23e-8 | 8.66e-8 | 6.02e-7 | 6.45e-8 | 8.08e-8 | 4.08e-8 |

- The exact arms are just as flat against Δt, and 2 to 10 times HIGHER than the FD and inexact arms.
- FD and inexact solves therefore neither cause the floor nor raise it.
- Noise sizes in arms 3–4:
  - FD step: eps = √eps_mach·(1+|u|)/|v|, with √eps_mach = 1.49e-8 (`rhem3.py:238`, `:684`). In every row, `fd_jv.n_nonfinite_eps` = 0.
  - Inexact solves: tol_k = max(1e-10, min(1e-6, 0.1·|D_(k−1)|/(1+|u^P|))) (`rhem3.py:232-234`, `:781-782`). The rows record a minimum of about 1.0e-10 and a maximum of 1e-6. Each tolerance scales with the correction it feeds, so it shrinks as the iteration converges.

## 2. The reference is about 1e4 below the floor
- The reference is RK3 at h_RK3/4 on the same RHS (`case.prob._f`, `hfa.py:348`). It was checked against h/8 over the whole window.
- Its own error at T is:
  - KH: rel 3.24e-11, scheme norm 6.79e-11.
  - TGV: rel 4.95e-12, scheme norm 5.90e-12.
- On every grid point c = 100…2000, this error stays between 1.8e-12 and 3.1e-11.
- Two further reference checks pass: the stored c = 0 file equals u0 bit-exactly (`base_c0_equals_u0` True), and the last stored state is reproduced bit-exactly (`bitexact_last_stored` True, max diff 0.0).
- The run cases use the same u0. `nnj.case_of(name, cend)` (`nnj.py:124-132`) changes only `spec['cend']`.

## 3. Metric and population: the same grid, no interpolation
- The reference state is loaded only at integer c (`hfa.py:297`). It is float64 with exactly the run's shape (assert at `hfa.py:310`). Nothing is interpolated or resampled.
- The run and the reference share one spatial operator: the 64³ grid and its dealias, through `case.prob`.
- Relative l2 is taken over every entry of the full state (`ft3d.py:128-136`). The scheme norm is `Norm(u_ref)(u − u_ref)` (`hfa.py:313-315`).
- Both norms are flat. Their ratio is about constant across N: scheme/rel ≈ 1.3–1.6 on TGV and ≈ 5–11 on KH. So the choice of norm does not create the floor.
- A fixed operator mismatch is excluded too. It would give the same error in every arm. Instead, the TGV floor drops 4–5× from the exact arms to arms 3–4, which have tighter iteration stops and the same L and f.

## 4. T is hit exactly
- Every row has `lands_on_T` True and `Nt` = N.
- |`end_time_minus_T`| ≤ 8.9e-15 (largest at KH N100). `c_T` ranges from 1999.99999999999 to 2000.00000000002 and rounds to 2000 (`hfa.py:698`).
- Row T equals reference T (TGV 2.016032557282657, KH 2.367274944152448).
- A time offset of 1e-14 gives an error of about |∂u/∂t|·1e-14/|u|, roughly 1e-14. That is 6 decades below the floor.

## 5. What the rows show instead (pointer for the other candidates, not this one)
- **The fallback leaf size barely depends on N.** These are accepted pieces, in units of h_RK3:
  - TGV arm 2: 12.5 (N 80), 15.4 (N 65), 20 (N 50), 12.5 (N 40), 15.2 (N 33), 20 (N 25), 12.5 (N 20).
  - KH arm 3 at N 80, 40 and 20 all integrate with 12.5·h_RK3 leaves. Their error trajectories agree to 3–4 digits over the whole window: scheme norm at T 4.27899e-7, 4.2672e-7 and 4.27897e-7.
- **The size of the last iteration correction follows the stop rule and tracks the floor:**
  - Arms 1–2 use the 'abs' stop, min(1,rate)·|D| ≤ 1e-7·(1+|u^P|) (`rhem3.py:1346`). Their median last correction is 2–3e-7, and their errors are 1–7e-7.
  - Arm 3 uses the relative stop (piece floor 1e-9). Its median last correction is 2–5e-9, and its errors are 2–10e-8.
- **The error is already at floor level at c = 100–200**, for example TGV arm 3 N 80: 1.7e-7 at c = 100. Part of the floor comes from the start ramp.

## Code-comment inconsistency (not a cause)
- The `rhem3.py:210` docstring gives the relative-stop floor as 1e-12·(1+|u^P|).
- The constant actually used is PIECE_FLOOR = 1e-9 (`rhem3.py:241`). The rows record `piece_floor` 1e-9.
