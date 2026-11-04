# Floor check 01: the reference

Verdict: **RULED OUT.** The reference's own error at T is ≈ 4e-11 (KH) and ≈ 6e-12 (TGV), relative l2. That is
600× to 2.5e4× below the measured errors (2e-8 to 7e-7). The ~1e-7 floor is also already there inside the original
E31 base window (c ≤ 400 / 600), so the extension is not the cause either.

## 1. How each reference was made

Both jobs use the same two reference records. md5 checked on ORCD:
- KHr_64.json a165e6a9… in both run_hfa and run_hfr
- TGVL_64.json 2486c662… in both

Job 27818706 (hfr) reuses 27728303's reference records byte for byte (hfr.py:6, :154). Both were written by job
27728303 on an L40S.

| part | scheme | step | span | source |
|---|---|---|---|---|
| E31 base KHr_64 | SSP-RK3, linear-weight f (UPWIND5, positivity limiters on), float64, `--xla_gpu_deterministic_ops=true` | h_RK3/4 = 9.586e-5 (1600 steps) | c = 0..400 | E31/results/DS/entries/REF__KHr_64.json |
| E31 base TGV64 | same | h_RK3/4 = 1.020e-4 (2400 steps) | c = 0..600 | REF__TGV64.json |
| extension (both cases) | `integrators/baseline/rk3.make_rk3(case.prob._f)` | h_RK3/4 | c_base → 2000 (= 2000·h_RK3), saved every 100 | hfa.py:348, :392-399 |
| own-error check | same RK3 | h_RK3/8, from u0 over the whole 0..2000 | grid every 100 | hfa.py:403-415 |

Other facts:
- Explicit RK3, so there are no solver tolerances. Precision is float64, and the loader asserts it (hfa.py:310).
- h_RK3: KH = 3.8346e-4, TGV = 4.0802e-4. T − t0 = 2000·h_RK3.
- The extension continues the base exactly. From the stored state at c_base − 1, four h/4 steps reproduce the stored
  c_base file bit for bit: `bitexact_last_stored True`, max |diff| 0.0, in both records (hfa.py:378-390).
- The c = 0 file equals u0 bitwise.
- The reference and the scheme use the same f:
  - the reference uses case.prob._f = cx.ops._f (jaxfluids_heat.py:77, :106)
  - RHEM3.f → RHEM2.f → self.p.f (rhem3.py:651, rhem2.py:251-253)

## 2. Own error at T

The errors below are |u_h4 − u_h8|, read from reference/*.json, key own_error_h4_vs_h8.

| case | c | rel l2 | scheme norm | part |
|---|---|---|---|---|
| KH | 100 | 1.96e-11 | 4.25e-11 | base |
| KH | 400 (c_base) | 2.31e-11 | 3.94e-11 | base |
| KH | 2000 (T) | 3.24e-11 | 6.79e-11 | extension |
| TGV | 100 | 2.36e-12 | 2.82e-12 | base |
| TGV | 600 (c_base) | 2.06e-12 | 2.48e-12 | base |
| TGV | 2000 (T) | 4.95e-12 | 5.90e-12 | extension |

There is an independent check from E31: |h/2 − h/4| in the scheme norm, from RK3H__*.json.
- KH: 2.54e-10 at c = 400.
- TGV: 1.92e-11 at c = 600.

Observed order, from the ratio of the two differences:
- KH: 2.54e-10 / 3.94e-11 = 6.4, so p ≈ 2.7.
- TGV: 1.92e-11 / 2.48e-12 = 7.7, so p ≈ 2.95.

Both are close to RK3's order 3, so the two checks agree.

Richardson estimate: e(h/4) ≈ |h4 − h8| / (1 − 2^−p), with factor 1.14 at p = 3 and 1.19 at p = 2.7.

| case / part | ref error, rel l2 | ref error, scheme norm |
|---|---|---|
| KH, base end (c = 400) | 2.7e-11 | 4.7e-11 |
| KH, at T (extension) | 3.9e-11 | 8.1e-11 |
| TGV, base end (c = 600) | 2.3e-12 | 2.8e-12 |
| TGV, at T (extension) | 5.6e-12 | 6.7e-12 |

## 3. Comparison with the measured errors at T

The rows below are err_T_rel_l2 from json/*/runs/<arm>/<case>_N*.json.

| case | arm (job) | measured rel l2 at T, all rungs | min / ref error at T |
|---|---|---|---|
| KH | arm 1 NN2 66884ca4 + halves (27728303, reused) | 7.3e-8 … 2.8e-7 | 1900× |
| KH | arm 2 plain + halves (27728303, reused) | 8.8e-8 … 3.3e-7 | 2300× |
| KH | arm 3 66884ca4 + all (27818706) | 2.4e-8 … 9.8e-8 | 600× |
| KH | arm 4 14ac168d + all (27818706) | 2.7e-8 … 6.0e-7 | 700× |
| TGV | arm 1 | 1.6e-7 … 7.5e-7 | 2.9e4× |
| TGV | arm 2 | 5.7e-8 … 2.7e-7 | 1.0e4× |
| TGV | arm 3 | 3.0e-8 … 7.1e-8 | 5300× |
| TGV | arm 4 (N 80/65/50/40/33/25 = 1.05e-7/2.07e-8/4.37e-8/6.54e-8/1.08e-7/4.36e-8, matches the brief) | 2.1e-8 … 1.1e-7 | 3700× |

In the scheme norm the gap is larger: KH measured 2.5e-7 to 1.6e-6 against a reference error of 8e-11.

The floor is already present in the base window, where only the original E31 files are used. Measured rel l2:

| case / arm | N | c = 100 | c = 400 |
|---|---|---|---|
| KH arm 4 | 80 | 8.8e-8 | 3.7e-8 |
| TGV arm 4 | 80 | 1.2e-7 | 6.3e-8 |
| TGV arm 2 | 80 | 1.8e-7 | 1.2e-7 |

At those same points the reference's own error is 2e-11 (KH) and 2e-12 (TGV). So neither the base nor the extension
explains the floor.

## 4. Limits of this check

- |h4 − h8| cannot see error shared by both runs, i.e. the spatial discretisation. The scheme marches the same f
  (§1), so the spatial error cancels in the error at T. It is not a floor term.
- Time alignment: the error is read only where c_T is an integer on the grid (hfa.py:596-603, :697-701). The
  reference sits exactly at t0 + 2000·h_RK3.

## 5. Consistency

- The two independent own-error checks (h/2 vs h/4 from E31, h/4 vs h/8 from 27728303) agree with order ≈ 3.
- The base-window and extension own errors are the same size (2e-11 against 3e-11 for KH).
- No contradiction among these numbers.

## Pointer for the other candidates (evidence only, not judged here)

- rhem3.py:668-702: the jf 'fd' option uses J·v ≈ [f(u + εv) − f(u)] / ε with ε ≈ √eps_mach. Its docstring states a
  relative error of about 1.5e-8.
- Arms 1 and 2 also sit at ~1e-7. Which arms enable jf 'fd' was not checked here.
