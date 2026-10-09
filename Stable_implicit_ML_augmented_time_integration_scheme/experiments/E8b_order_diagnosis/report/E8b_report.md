# Why the order test gave a slope of about 1.8: Step 1 result (laptop)

**Verdict: Step 1 FAILS. The GPU steps were not run, as the spec requires.**
- Global slopes are about 1 (0.98, 0.95, 0.87); 3.8 or more was required.
- One-step slopes are about 1.8 (1.85, 1.73, 1.55); 4.8 or more was required.
- The reference is clean: its error is at most 0.5% of the smallest scheme error (conservative estimate).
- The problem is not stiff: max |Δt λ| is 0.076 at the largest step. So stiff order reduction is excluded, and no reduced-heat rerun was needed.
- f is smooth here: no limiters, no WENO. So the order loss sits in the step itself, not in a non-smooth f.

## Setup
- **Toy problem.** The 8³ periodic toy from the E8 dry run.
  - f = real scalar heat term H(T), with κ = 0.05 T³ and ideal gas γ = 1.4;
  - plus an artificial advection term: −0.3 × central difference along axis 1, + 0.01 (ρ − 1)².
  - h_RK3 = 2e-4.
- **Step code.** The production step (`e8_step.Step8`) and the worker's history helpers are imported, not re-implemented.
  - Solve setting: ‖G‖ ≤ 1e-9 ‖G0‖, outer cap 50, the same as the E8 order test.
- **Global test.** u_{n−1} = toy state at t0; u_n = reference at t0 + Δt. March to t0 + 64 h_RK3 for every Δt = M · h_RK3, M = 1, 2, 4, 8 (63, 31, 15 and 7 steps after the start step).
- **One-step test.** Fixed state u_n = reference at t0 + 8 h_RK3; u_{n−1} = reference at t_n − Δt. One step, compared with the reference at t_n + Δt.
- **Reference.** RK3 at h_RK3/16, Richardson-extrapolated (p = 3) against h_RK3/8.
- **Error norm** (for scheme errors and reference errors alike): the RMS over the 5 fields of the RMS over cells of x / max|u_ref, field|.
- **Reference error estimates**, both in that norm:
  - A = |fine − coarse| / 7. This is the error of the un-extrapolated h/16 march, a conservative bound. The pass check uses A.
  - B = |Richardson(h/16, h/8) − Richardson(h/8, h/4)|. This is the error of the coarser extrapolation, so it bounds the reference's error.

## Global error at t0 + 64 h_RK3 (reference: RK3 at h/16, Richardson against h/8)

| Δt | steps | error | slope to next | passes per step (min / mean / max) | capped | stalled | not ok | non-finite |
|---|---|---|---|---|---|---|---|---|
| 1 × h_RK3 | 63 | 6.365e-12 | 0.98 | 2 / 2.00 / 2 | 0 | 0 | 0 | 0 |
| 2 × h_RK3 | 31 | 1.255e-11 | 0.95 | 2 / 2.03 / 3 | 0 | 0 | 0 | 0 |
| 4 × h_RK3 | 15 | 2.428e-11 | 0.87 | 2 / 2.07 / 3 | 0 | 0 | 0 | 0 |
| 8 × h_RK3 | 7 | 4.427e-11 | – | 4 / 11.7 / 50 | 1 | 0 | 1 | 0 |

- Reference error at the end time: A = 1.84e-14 (0.29% of the smallest error); B = 1.42e-13 (2.2%).
- At 8 × h_RK3, one step reached the 50-pass cap with ‖G‖/‖G0‖ = 4.8e-9, just short of 1e-9. That residual is far too small to change a 4e-11 error.

## One-step error (reference: RK3 at h/16, Richardson against h/8)

| Δt | error | slope to next | passes | ‖G‖/‖G0‖ | reference error A | reference error B |
|---|---|---|---|---|---|---|
| 1 × h_RK3 | 7.089e-13 | 1.85 | 2 | 7.0e-11 | 3.5e-15 | 2.6e-14 |
| 2 × h_RK3 | 2.560e-12 | 1.73 | 2 | 2.6e-10 | 3.8e-15 | 2.9e-14 |
| 4 × h_RK3 | 8.471e-12 | 1.55 | 2 | 7.6e-10 | 4.5e-15 | 3.5e-14 |
| 8 × h_RK3 | 2.489e-11 | – | 4 | 8.5e-11 | 5.8e-15 | 4.5e-14 |

- Worst ratio of reference error to scheme error: A 0.49%, B 3.7%.

## Stiffness (max |Δt λ|, dense eigenvalues at t0 and at the end time; the larger value is used)

| Δt | heat Jacobian L | full Jacobian J |
|---|---|---|
| 1 × h_RK3 | 0.0095 | 0.0094 |
| 2 × h_RK3 | 0.0189 | 0.0189 |
| 4 × h_RK3 | 0.0379 | 0.0377 |
| 8 × h_RK3 | 0.0757 | 0.0754 |

- max |λ(L)| = 47.3 (real, negative). The full Jacobian adds imaginary parts up to 2.4.
- Every value is far below 0.5, so the reduced-heat arm was not needed.

## Consistency check
- The global slope (about 1) equals the one-step slope (about 1.8) minus one, so the two tests agree.
- A one-step error of order Δt² means each step carries an error that does not shrink with Δt, multiplied by Δt². In the step's equation, the slope term Ṅ enters exactly with Δt² · W_d. So an error in Ṅ that does not depend on Δt would give this signature. The finite-difference slope, with its fixed ε, is one such error.
- This is an inference, not a measurement. Step 3 (varying ε) was designed to test it, and it was not run.
- The old dry-run numbers agree too: at 1, 2 and 4 × h_RK3 they showed ratios of about 1.9 and 1.7, the same low order.

## Deviations
- The one-step test fixes u_n (at t0 + 8 h_RK3) and takes u_{n−1} = reference at t_n − Δt. That way every Δt starts from the same u_n.
- The end time is 64 h_RK3, not the minimum of 32, to match the GPU test.
- The spectrum is computed at two states (t0 and the end time), not along the whole trajectory.

## Files
- Code: `code/e8b_toy.py` (toy problem, copied from the dry-run scratch script, with κ as a parameter) and `code/e8b_step1.py` (the test). The E8 code is imported read-only; nothing in E8 was edited.
- Result: `results/step1/step1_base_k16.json`. Local git HEAD 8e1cbba (files uncommitted).
- Run: CPU jax 0.11.2, `python e8b_step1.py --k 16 --tag base`, wall time 93 s.

---

# Follow-up on the laptop: which part of the step loses the order

**Verdict: the cause is the finite-difference slope.**
- In `e8_step.py:186-188` (`Step8.Geval`), the slope's directional derivative J f(u) is a one-sided finite difference with ε = 1e-7 (1 + ‖u‖₂)/‖f(u)‖₂, set by `EPS_C` at `e8_step.py:25`.
- Its truncation error, (e/2) f''[f, f], does not shrink with Δt.
- It enters the step multiplied by Δt² W_d (`e8_formulas.py:35` and `:38-40`). So each step carries an error of order ε Δt², and the global error is of order ε Δt.
- With the exact slope, the step is fourth order: one-step slopes are about 4.7 and global slopes about 3.8–3.9, wherever the errors are above round-off.

## What changed (nothing in E8 was edited)
- `code/e8b_step1b.py` defines a minimal subclass of the production `Step8`. It overrides only `Geval`, and only the line that computes J f(u):
  - production (`e8_step.py:187-188`): `e = EPS_C*(1+|u|)/|f|; Jfu = (f(u + e f) - f)/e`
  - exact variant: `Jfu = ops._jC(u, fu)`, i.e. `jax.jvp(f, (u,), (f(u),))[1]`. Ṅ = J f − L f is formed as before, by `e8_formulas.NNd`.
  - ε variants: `e = c*(1+|u|)/|f|`, with c = 1e-5, 1e-6, 1e-8 and 1e-9. The chord matrix keeps 1e-7.
  - L = 0 variant: `self.L = Lop(ops, un, "zero")`.
- **Reference: RK3 at h/16, Richardson-extrapolated (p = 3) against h/8, with compensated (TwoSum) summation of the state.**
  - This is the same RK3, written as u + Δt/6 (k0 + k1 + 4 k2).
  - Why it was needed: the plain fine-step reference gathers round-off with its step count. Its error estimate grew with refinement: A was 1.8e-14 at h/16, 2.4e-14 at h/32 and 5.5e-14 at h/64. That is fine for the production errors (≥ 6e-13) but not for the exact-slope errors.
  - Compensated reference error, in the scheme norm: global A 1.1e-15, B 1.2e-16; one-step A ≤ 1.1e-15, B ≤ 1.5e-16. h/32 agrees with h/16 to 2e-17 on the exact-slope errors.
- Solve setting: ‖G‖ ≤ 1e-9 ‖G0‖, cap 50. Tests: one step from u_n at t0 + 8h, and global to t0 + 64h, as in Step 1.

## Slope error δṄ = ‖Ṅ_FD − Ṅ_exact‖ / ‖Ṅ_exact‖ at u_n (t0 + 8h)
‖Ṅ_exact‖ = 74.9 in plain L2, and 947 in the scheme norm.

| ε factor c | e | δṄ (plain L2) | δṄ (scheme norm) |
|---|---|---|---|
| 1e-5 | 1.96e-5 | 1.18e-4 | 1.68e-5 |
| 1e-6 | 1.96e-6 | 1.18e-5 | 1.68e-6 |
| 1e-7 (production) | 1.96e-7 | 1.18e-6 | 1.69e-7 |
| 1e-8 | 1.96e-8 | 1.57e-7 | 2.48e-8 |
| 1e-9 | 1.96e-9 | 7.69e-7 | 2.22e-7 |

- From 1e-5 down to 1e-7, δṄ falls in proportion to ε: this is truncation error.
- Below that, round-off takes over, and δṄ rises again at 1e-9.

## One-step error (reference: compensated RK3 h/16, Richardson against h/8; its error ≤ 1.1e-15 in the same norm)

| variant | 1 × h | 2 × h | 4 × h | 8 × h | slopes |
|---|---|---|---|---|---|
| production (c = 1e-7) | 7.09e-13 | 2.56e-12 | 8.47e-12 | 2.49e-11 | 1.85, 1.73, 1.55 |
| c = 1e-5 | 7.09e-11 | 2.56e-10 | 8.53e-10 | 2.57e-9 | 1.85, 1.74, 1.59 |
| c = 1e-6 | 7.09e-12 | 2.56e-11 | 8.53e-11 | 2.56e-10 | 1.85, 1.74, 1.59 |
| c = 1e-8 | 8.93e-14 | 3.81e-13 | 1.02e-12 | 2.75e-12 | 2.09, 1.42, 1.43 |
| c = 1e-9 | 7.11e-13 | 1.95e-12 | 8.46e-12 | 2.87e-11 (not converged) | 1.45, 2.12, 1.76 |
| exact slope | 2.72e-16 | 6.98e-15 | 6.53e-14 | 1.55e-12 | 4.68, 3.22, 4.57 |
| L = 0, FD slope | 7.09e-13 | 2.55e-12 | 8.47e-12 | 2.49e-11 | 1.84, 1.73, 1.55 |
| L = 0, exact slope | 3.42e-16 | 2.47e-15 | 7.19e-14 | 1.60e-12 | 2.85, 4.86, 4.48 |

## Global error at t0 + 64h (same reference; its error 1.1e-15)

| variant | 1 × h | 2 × h | 4 × h | 8 × h | slopes | capped steps (1/2/4/8 × h) |
|---|---|---|---|---|---|---|
| production (c = 1e-7) | 6.39e-12 | 1.26e-11 | 2.43e-11 | 4.43e-11 | 0.98, 0.95, 0.87 | 0/0/0/2 |
| c = 1e-5 | 6.38e-10 | 1.26e-9 | 2.44e-9 | 4.58e-9 | 0.98, 0.96, 0.91 | 0/0/0/0 |
| c = 1e-6 | 6.38e-11 | 1.26e-10 | 2.44e-10 | 4.56e-10 | 0.98, 0.96, 0.90 | 0/0/0/0 |
| c = 1e-8 | 6.46e-13 | 1.24e-12 | 2.27e-12 | 3.34e-12 | 0.94, 0.87, 0.55 | 0/0/0/6 |
| c = 1e-9 | 7.89e-13 | 2.23e-12 | 4.32e-12 | 1.92e-11 | 1.50, 0.95, 2.15 | 0/2/0/7 |
| exact slope | 1.55e-14 | 1.89e-13 | 2.18e-13 | 2.71e-12 | 3.61, 0.20, 3.63 | 0/0/0/0 |
| L = 0, FD slope | 6.39e-12 | 1.26e-11 | 2.43e-11 | 4.44e-11 | 0.98, 0.95, 0.87 | 0/0/0/1 |
| L = 0, exact slope | 1.94e-14 | 1.56e-14 | 4.68e-13 | 3.51e-12 | −0.31, 4.90, 2.91 | 0/0/0/0 |

- No run had a stalled or non-finite step.
- With the exact slope, the errors at 1 × h and 2 × h (and the global error at 4 × h) sit at float64 round-off: about 1e-16 per step, roughly 1e-14 after 63 steps. Slopes taken there are noise.

## Larger steps, so the exact-slope errors clear round-off
4, 8, 16 and 32 × h; end time t0 + 128h; one step from u_n at t0 + 32h. Same compensated reference; its error is ≤ 1.1e-15 (global B 5.2e-17). max |Δt λ| at 32 × h is 0.30.

| variant | one-step 4 / 8 / 16 / 32 × h | one-step slopes | global 4 / 8 / 16 / 32 × h | global slopes |
|---|---|---|---|---|
| exact slope | 2.31e-14 / 6.19e-13 / 1.65e-11 / 3.96e-10 | 4.75, 4.74, 4.59 | 2.92e-13 / 2.89e-12 / 4.31e-11 / 5.93e-10 | 3.31, 3.90, 3.78 |
| L = 0, exact slope | 3.66e-14 / 7.06e-13 / 1.96e-11 / 5.12e-10 | 4.27, 4.80, 4.71 | 8.22e-13 / 4.81e-12 / 7.16e-11 / 9.80e-10 | 2.55, 3.90, 3.77 |
| production | 2.89e-12 / 1.02e-11 / 2.90e-11 / 3.47e-10 | 1.82, 1.51, 3.58 | 2.57e-11 / 4.87e-11 / 7.90e-11 / 5.19e-10 | 0.92, 0.70, 2.72 |

## Consistency checks
- The errors scale exactly with ε: from 1e-5 to 1e-6 to 1e-7, every entry drops by 10.0×, just as δṄ does.
- **Size check:** δṄ × ‖Ṅ‖ = 1.69e-7 × 947 = 1.6e-4, and Δt²/8 at 1 × h is 5e-9. Their product, 8e-13, predicts the one-step error; the measured value is 7.1e-13.
- Setting L = 0 changes nothing for the FD variant: the errors match production to 3 digits. So the L/x-weight part is not involved.
- With the exact slope and L = 0, the step is the plain x = 0 form, u_{n+1} = u_n + Δt[(29/48) N_{n+1} + (5/12) N_n − (1/48) N_{n−1}] − (Δt²/8) Ṅ_{n+1}. Its order matches the full step.
- I also checked by hand that these x = 0 weights satisfy the Taylor conditions for N, N′, N″ and N‴: 1, −1/2, 1/6 and −1/24. So the weights themselves give a one-step error of order Δt⁵.
- **Side finding:** with the FD slope at c ≤ 1e-7, the 1e-9 solve sometimes cannot be reached. Production caps 2 of 7 steps at 8 × h; c = 1e-9 caps 7 of 7. With the exact slope it never caps. The round-off noise of the FD slope in G sets a floor on G. This matches the GPU gate's "1e-9 not reached in 50 passes".

## Not run
Items (ii)(b) and (ii)(c), the scalar ODE test and the full audit, were conditional on the exact slope NOT restoring the order. It does restore it, so they were not run.

## Proposed fix (not applied)
The slope error must be of order Δt³ or smaller, so that Δt² × error stays at fifth order. A one-sided FD with a fixed ε cannot do that.
- **Option 1:** take Ṅ from the forward-mode JVP, `ops._jC(u, f(u))` (stable WENO tangent, already built). This costs about one JVP instead of one f.
- **Option 2:** a central difference, (f(u + e f) − f(u − e f))/(2e). Its error is of order e² f‴: about 1e-10 relative at c ≈ 1e-5, with round-off near 1e-11. This costs one extra f.
- Either change touches only `e8_step.py:186-188`.
- The chord-matrix FD products (`e8_step.py:171-181`) do not move the converged answer and can stay.
- On the GPU heater, the production slope gave about 1.8, not 1, which suggests a second error source mixes in there (limiters or WENO switching). The GPU ε test (Step 3) or a JVP-slope rerun would separate the two.

Files: `code/e8b_step1b.py`; results in `results/step1b/` (`step1b_slope.json` uses the uncompensated h/16 reference; `step1b_exact_k32.json` and `_k64.json` show the reference round-off growth; `step1b_exact_kahan_k16.json`, `_k32.json`, `step1b_all_kahan_k16.json` and `step1b_bigM_kahan_k16.json` are the clean ones).

---

# GPU job (ORCD, one L40S): order on the real cases, cost at working multiples, and the redesigned FD gate

**Verdict.**
- **On the real cases, the slope is not what limits the order.** On the weak heater (κ₀/100) and on Taylor–Green, the exact (JVP) slope and the production FD slope give the same errors to 3–4 digits at every step size.
  - On the weak heater, the global slope stays near 2 (1.7–2.2) with either slope.
  - On the heater, the one-step slopes are 2.3–3.0, not 5.
  - So on the real cases a second error source dominates, much larger than the FD-slope floor the toy showed. The FD-slope floor exists, but it is far below these errors.
- **At working multiples (10, 20, 30 × h_RK3, original κ₀), the slope choice does not change the answer.** FD, exact and central slopes give the same one-step error to 4 digits.
  - The exact slope costs 3.87 t_f per residual evaluation, against 2.06 for FD and 3.10 for central.
  - That makes a step 9–16% dearer for exact and 5–9% dearer for central.
- **The redesigned FD gate**, along f, passes on the weak heater, the strong heater and the blast at 128³. It fails on Taylor–Green 128³ (1.8e-5) and only just fails on the blast at 64³ (1.14e-6).
- **Stiffness flags:**
  - Weak heater: the largest heat eigenvalue grows from 473 at t₀ to 1245 at t₀ + 512h. So max|x| at 64 × h is 0.70 at t₀ but 1.84 at the end; 64 × h is flagged stiff. 32 × h reaches 0.92.
  - Taylor–Green: max|x| is 1.16 already at 1 × h (max|λ(L)| = 1.13e4 at its own h_RK3). So the whole Taylor–Green ladder is in the stiff regime, and that test cannot separate stiffness from other causes.

Job: chain job 25080449, run 2026-10-06 20:27–22:09 UTC, 1 h 44 min, COMPLETED. Its queued successor 25080769 was cancelled by the chain itself when every entry was recorded. Nothing in E8 was touched; the E8 jobs ran and ended under their own chain. PAUSE_J10 was not touched.

**Deploy.** 4 files, sha256 equal on both sides, LF only (`code/PROVENANCE.txt`). The E8 code on ORCD was checked byte-identical to the laptop copy and imported read-only. Local git HEAD is 8e1cbba (files uncommitted).

**Slope variants.** Each is a subclass of the production step that overrides only the J f(u) line:
- FD: one-sided, c = 1e-7 (production);
- exact: the JVP with the stable WENO tangent;
- central: [f(u + e f) − f(u − e f)]/(2e), with c = 1e-5.

The chord-matrix products stay FD in every variant.

**Reference for the order tests: RK3 at h/8, Richardson-extrapolated (p = 3) against h/4, with compensated (TwoSum) summation of the state.** Its own error is given in the scheme norm, two ways:
- A = |fine − coarse|/7, the error of the un-extrapolated h/8 march;
- B = |R(h/8, h/4) − R(h/4, h/2)|, the error of the coarser Richardson value, which bounds the reference's error.
- B is larger than A on these cases (4.4e-12 against 4.2e-13 on the heater). So I quote B as the safe bound.

## Weak heater 128³, κ₀/100, h = the original h_RK3 = 2.31e-5, global error at t₀ + 64h
Reference: compensated RK3 h/8, Richardson against h/4. Its error at t₀ + 64h: A 4.2e-13, B 4.4e-12, which is 3.2% of the smallest scheme error.

| slope | 1 × h | 2 × h | 4 × h | 8 × h | slopes |
|---|---|---|---|---|---|
| FD | 1.379e-10 | 5.008e-10 | 1.745e-9 | 5.714e-9 | 1.86, 1.80, 1.71 |
| exact | 1.379e-10 | 5.008e-10 | 1.745e-9 | 5.713e-9 | 1.86, 1.80, 1.71 |

| slope | M | steps | max|x| at t₀ / at t₀+512h | passes mean / max | capped | stalled | non-finite |
|---|---|---|---|---|---|---|---|
| FD | 1 | 63 | 0.011 / 0.029 | 2.0 / 3 | 0 | 0 | 0 |
| FD | 2 | 31 | 0.022 / 0.058 | 2.4 / 4 | 0 | 0 | 0 |
| FD | 4 | 15 | 0.044 / 0.115 | 3.1 / 5 | 0 | 0 | 0 |
| FD | 8 | 7 | 0.087 / 0.230 | 3.4 / 4 | 0 | 0 | 0 |
| exact | 1 | 63 | 0.011 / 0.029 | 2.0 / 3 | 0 | 0 | 0 |
| exact | 2 | 31 | 0.022 / 0.058 | 2.4 / 4 | 0 | 0 | 0 |
| exact | 4 | 15 | 0.044 / 0.115 | 3.1 / 5 | 0 | 0 | 0 |
| exact | 8 | 7 | 0.087 / 0.230 | 3.4 / 4 | 0 | 0 | 0 |

The FD numbers reproduce the E8 order test exactly: 1.379e-10, 5.008e-10, 1.745e-9, 5.714e-9.

## Weak heater, κ₀/100, global error at t₀ + 512h
Reference: as above. Its error at t₀ + 512h: A 1.2e-12, B 1.3e-11, which is 0.06% of the smallest error.

| slope | 8 × h | 16 × h | 32 × h | 64 × h | slopes |
|---|---|---|---|---|---|
| FD | 2.196e-8 | 8.722e-8 | 3.940e-7 | 1.628e-6 | 1.99, 2.18, 2.05 |
| exact | 2.196e-8 | 8.722e-8 | 3.940e-7 | 1.628e-6 | 1.99, 2.18, 2.05 |

| slope | M | steps | max|x| at t₀ / at t₀+512h | passes mean / max | capped (50 passes) | stalled | non-finite | worst final ‖G‖/‖G0‖ |
|---|---|---|---|---|---|---|---|---|
| FD | 8 | 63 | 0.087 / 0.230 | 4.3 / 50 | 1 | 0 | 0 | 1.0e-5 |
| FD | 16 | 31 | 0.175 / 0.460 | 6.1 / 50 | 1 | 0 | 0 | 2.8e-5 |
| FD | 32 | 15 | 0.349 / 0.920 | 30.3 / 50 | 8 | 0 | 0 | 2.5e-3 |
| FD | 64 | 7 | 0.698 / 1.841 (stiff) | 50.0 / 50 | 7 | 0 | 0 | 1.3e-5 |
| exact | 8 | 63 | 0.087 / 0.230 | 4.3 / 50 | 1 | 0 | 0 | 1.0e-5 |
| exact | 16 | 31 | 0.175 / 0.460 | 6.1 / 50 | 1 | 0 | 0 | 2.9e-5 |
| exact | 32 | 15 | 0.349 / 0.920 | 13.0 / 50 | 2 | 0 | 0 | 2.5e-3 |
| exact | 64 | 7 | 0.698 / 1.841 (stiff) | 21.9 / 50 | 1 | 0 | 0 | 1.3e-5 |

- Some steps at 32 × h hit the cap with ‖G‖/‖G0‖ up to 2.5e-3. Even so, FD and exact agree on the error to 4 digits.
- The exact slope caps far less often (2 against 8 steps at 32 × h; 1 against 7 at 64 × h). This matches the laptop finding that FD slope noise puts a floor under G.

## Weak heater, κ₀/100, one-step error from a single state (u_n at t₀ + 64h)
Reference: as above. Its error at t_n + Δt: A 4.3–5.6e-13, B 4.4–5.9e-12.
- At 1 × h, B is 52% of the scheme error, so that point is not trustworthy.
- From 2 × h on, B is at most 10% of the error.

| M | FD error | exact error | FD passes | exact passes | max|x| at t₀ / at t₀+512h |
|---|---|---|---|---|---|
| 1 | 8.478e-12 | 8.477e-12 | 2 | 2 | 0.011 / 0.029 |
| 2 | 4.199e-11 | 4.199e-11 | 2 | 2 | 0.022 / 0.058 |
| 4 | 3.458e-10 | 3.458e-10 | 3 | 3 | 0.044 / 0.115 |
| 8 | 2.834e-9 | 2.834e-9 | 3 | 3 | 0.087 / 0.230 |
| 16 | 1.527e-8 | 1.527e-8 | 4 | 4 | 0.175 / 0.460 |
| 32 | 1.148e-7 | 1.148e-7 | 4 | 4 | 0.349 / 0.920 |
| 64 | 7.308e-7 | 7.308e-7 | 50 (capped, ‖G‖/‖G0‖ 3.5e-9) | 19 | 0.698 / 1.841 |

Slopes, the same for both: 2.31, 3.04, 3.04, 2.43, 2.91, 2.67. Expected about 5.

## Taylor–Green 128³, its own h_RK3 = 1.02e-4, global error at t₀ + 64h
Reference: as above. Its error at t₀ + 64h: A 1.3e-12, B 1.4e-11, which is 4% of the smallest error.

**Every multiple is stiff here.** max|x| is 1.16 / 2.32 / 4.63 / 9.26 at 1 / 2 / 4 / 8 × h (max|λ(L)| = 1.13e4, relative Ritz residual 3.3e-3).

| slope | 1 × h | 2 × h | 4 × h | 8 × h | slopes |
|---|---|---|---|---|---|
| FD | 3.310e-10 | 1.156e-9 | 2.638e-9 | 7.357e-9 | 1.80, 1.19, 1.48 |
| exact | 3.293e-10 | 1.154e-9 | 2.636e-9 | 7.352e-9 | 1.81, 1.19, 1.48 |

| slope | M | passes mean / max | capped | stalled | non-finite |
|---|---|---|---|---|---|
| FD | 1 / 2 / 4 / 8 | 3.9/8, 5.2/8, 12.5/50, 50/50 | 0, 0, 3, 7 | 0 | 0 |
| exact | 1 / 2 / 4 / 8 | 3.9/8, 5.1/8, 12.0/50, 13.7/50 | 0, 0, 2, 1 | 0 | 0 |

One step from u_n at t₀ + 8h (reference error: A ≤ 2.4e-14, B ≤ 4.0e-13):

| slope | 1 × h | 2 × h | 4 × h | 8 × h | slopes |
|---|---|---|---|---|---|
| FD | 1.272e-12 | 1.195e-11 | 8.026e-11 | 6.244e-10 (capped) | 3.23, 2.75, 2.96 |
| exact | 1.255e-12 | 1.194e-11 | 8.040e-11 | 6.248e-10 | 3.25, 2.75, 2.96 |

## Weak heater 128³, original κ₀: one step at working multiples
Setup: from the stored state, u_{n−1} = the stored state and u_n = RK3 at h_RK3 over Δt. Solve setting S0 (E8 instructions), outer cap 10.

**Reference: RK3 at h_RK3 from the same u_n over the same Δt. This is a TRUE one-step error.** Its own error is estimated by the difference with RK3 at h_RK3/2, in the same norm: 5.2e-12 at 10 × h, 2.2e-11 at 20 × h and 3.7e-11 at 30 × h.

The error norm is the E8 step-error norm, with the scales of u_n. t_f = 44.29 ms, measured in this job. Costs are measured wall time in t_f units.

| M | slope | error | passes | one residual evaluation (t_f) | step cost (t_f) | predictor | residual evaluations | chord products | preconditioner CG | other | f evals | JVPs | FGMRES its |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | FD | 3.822e-9 | 2 | 2.06 | 38.1 | 0.6 | 7.9 | 24.3 | 4.0 | 1.3 | 24 | 0 | 7 |
| 10 | exact | 3.822e-9 | 2 | 3.87 | 44.1 | 0.6 | 13.5 | 24.8 | 4.0 | 1.3 | 21 | 3 | 7 |
| 10 | central | 3.821e-9 | 2 | 3.11 | 41.5 | 0.6 | 10.9 | 24.7 | 4.0 | 1.3 | 27 | 0 | 7 |
| 20 | FD | 2.155e-8 | 3 | 2.10 | 73.3 | 0.7 | 10.9 | 49.4 | 10.2 | 2.2 | 44 | 0 | 15 |
| 20 | exact | 2.155e-8 | 3 | 3.87 | 80.4 | 0.7 | 18.0 | 49.3 | 10.2 | 2.2 | 40 | 4 | 15 |
| 20 | central | 2.155e-8 | 3 | 3.10 | 77.0 | 0.7 | 14.8 | 49.1 | 10.3 | 2.2 | 48 | 0 | 15 |
| 30 | FD | 1.255e-7 | 3 | 2.10 | 85.0 | 0.7 | 10.7 | 57.3 | 13.7 | 2.6 | 50 | 0 | 18 |
| 30 | exact | 1.255e-7 | 3 | 3.87 | 92.5 | 0.7 | 17.9 | 57.7 | 13.6 | 2.6 | 46 | 4 | 18 |
| 30 | central | 1.255e-7 | 3 | 3.10 | 88.9 | 0.7 | 14.4 | 57.6 | 13.6 | 2.6 | 54 | 0 | 18 |

- Every run stopped on the S0 1e-6 rule.
- "Other" covers building the right side, building the preconditioner, and the Krylov work outside the operator and preconditioner calls.
- One JVP measured about 1.8 t_f.
- The chord products are 56–67% of every step.

## Redesigned FD gate
GATED: J_FD f against J_AD f along v = f(u)/‖f(u)‖, with c = 1e-7; pass if ≤ 1e-6. AD is the JVP with the stable WENO tangent. REPORTED, not gated: 5 random unit directions, J(Jv), and additivity of A (the step's chord matrix from the start history at the multiple shown).

| state | gated error along f | verdict | random directions, worst J | worst J(Jv) | worst additivity of A | A built at |
|---|---|---|---|---|---|---|
| weak heater 128³ | 7.80e-7 | pass | 5.05e-1 | 2.31e-3 | 2.89e-3 | 20 × h |
| strong heater 128³ | 5.35e-7 | pass | 1.12e-1 | 6.61e-5 | 2.09e-4 | 20 × h |
| Taylor–Green 128³ | 1.79e-5 | fail | 6.11e-5 | 6.12e-5 | 7.54e-6 | 1 × h |
| blast 64³ | 1.14e-6 | fail (marginal) | 5.63e-1 | 7.75e-1 | 1.51e-1 | 1 × h |
| blast 128³ | 9.77e-7 | pass | 5.31e-1 | 7.64e-1 | 1.24e-1 | 1 × h |

## What this means
- The toy's order loss came from the FD slope. That error is real but tiny on the real cases, for two reasons:
  - The real truncation errors are far larger: on the heater the one-step error is 8e-12 at 1 × h, against a toy FD floor near 7e-13 at h = 2e-4.
  - FD along f is accurate on these states, to 1e-6 or better (the gate).
- What holds the weak heater at order about 2 is something else. It is not the slope, and it is not stiffness: at 1–8 × h, max|x| ≤ 0.23 and the slope is already 1.7–1.9.
- The remaining suspect from the original spec is non-smoothness of f in time (positivity limiters and WENO weight switching). The limiter-off arm was in the original Steps 2–3 but was replaced by this addendum, so it has not been run.
- Taylor–Green cannot settle it, because its whole ladder is stiff (x > 1).

## Deviations
- **max|x|** comes from a 40-step Arnoldi on the exact heat Jacobian, at t₀ and at the end of the ladder (t₀ + 512h for the weak heater). The tables show both values.
  - The expected "≲ 0.7 at 64 × h" holds at t₀ (0.698) but not at t₀ + 512h (1.84), because heating raises κ ∝ T³.
- **One-step tests** are added to Taylor–Green as well. Single state: t₀ + 64h for the weak heater, t₀ + 8h for Taylor–Green.
- **The reference's own error** is quoted two ways (A and B, defined above). B is the larger and is used for the 0.1× check; one point fails it (weak heater, one step at 1 × h).
- **The Part C reference error** is the RK3(h) against RK3(h/2) difference.
- **The 1e-9 solve could not always be reached.** Capped steps are listed. They are kept in the error tables, because FD and exact agree to 4 digits even where one of them capped.

Files:
- Code: `code/e8b_gpu.py`, `code/e8b_chain.slurm`, `code/deploy_e8b.sh`, `code/e8b_tables.py`, `code/PROVENANCE.txt`.
- Fetched entries: `results/orcd_entries/` (38 JSON files).
- Rendered tables: `results/e8b_tables.md`.
- On ORCD: `/orcd/pool/005/sanaamz/E8b/results`, which includes the reference cache.

---

# GPU job 2 (ORCD, one L40S): RK3's own order, limiters off, Taylor–Green growth, exact chord products for sound, hot conduction bump

Job: chain job 25091103, run 2026-10-06 23:52 – 2026-10-07 00:51 UTC (59 min), COMPLETED. Its queued successor 25092924 was cancelled by the chain once every entry was recorded.
- Deploy is sha-checked, LF only (`code/PROVENANCE.txt`).
- Imported read-only, byte-identical on the laptop and ORCD: the E8 code (as changed by another agent after job 1; the production step and its configuration are unchanged), my first E8b module, and the E9 wave builder module.
- The fair control was not rerun.
- Untouched: strong heater 90×, the deciding runs, the E9 and E10 chains, PAUSE_J10.
- The slope is FD (c = 1e-7) everywhere.

## Verdicts
1. **RK3 itself is only second order on the weak heater (κ₀/100).**
   - Global slopes 2.14, 1.89, 2.07. One-step slopes are irregular: 1.8, 2.4, 1.2, 4.8, 3.3, 2.3.
   - So f is not smooth in time on this problem, and no scheme can show order 4 here. That explains the new scheme's slope of about 1.8: its errors (1.38e-10 … 5.71e-9) behave like RK3's own (4.2e-11 … 2.9e-9).
   - **The positivity limiters are NOT the source.** With them switched off, every number is unchanged: the new scheme's errors match to 4 digits (1.379e-10 / 5.008e-10 / 1.745e-9 / 5.714e-9), and so do RK3's.
   - On this state the limiters never activate. The remaining non-smooth piece is in the unlimited f: WENO-Z weight switching is the leading candidate. It has not been tested, because no clean linear-weight switch was found (see Part 1b).
2. **Taylor–Green growth at M = 2 is not a scheme instability.**
   - Two identical runs agree to at most 5.6e-18.
   - Every jump in the scheme's error (steps 5, 13–14, 17) coincides with a jump in RK3's own error at the same step: ratios 3.29 vs 3.26 at step 5, and 2.89 vs 11.0 at step 17.
   - Between jumps, both ratios sit at 0.95–1.01.
   - With the 1e-9 stop, the late ratios are 0.96–0.98 (steps 39–50); no persistent 1.67 growth appears.
3. **Exact (AD) chord products do not lift the sound cap.** They make it worse.
   - With AD products the inner solves converge in far fewer iterations: max 17 vs 100 at y = 0.35, and 55 vs 100 at y = 0.7 (16 cells per wavelength).
   - But the outer chord iteration stalls. At y = 0.7, 19 of 20 steps stop on the floor rule, ‖G‖/‖G0‖ climbs to 1–3, and the wave amplitude ratio swings 0.81–3.3. FD, by contrast, holds 0.9998 with every step inner-capped.
   - At y = 1.5 (16 cells) the AD march goes non-finite at step 7, while FD stays finite (inner-capped every step).
   - At y = 3 both go non-finite (AD at step 6, FD at step 6 in E9).
   - 4 cells per wavelength: AD and FD give the same amplitudes at y = 0.35 and 0.7. At y = 1.5 AD needs fewer inner iterations but its amplitude ratio wanders more (0.68–1.31 against 0.78–1.07). At y = 3 both go non-finite.
   - Reading: the FD non-additivity was what drove the inner iteration counts to the 100 cap. Exact products remove that, but the AD tangent (the stable WENO tangent) is not the derivative of the actual residual on this near-flat, 1e-4-amplitude wave. So the chord iteration no longer contracts. The cap does not move up: acoustics plus the residual's non-differentiability set it.
4. **The hot conduction bump is strongly conduction-limited, and the scheme is stable there.**
   - h_cond = 3.23e-8 against h_ac = 1.13e-2.
   - At 20, 30, 50 and 100 × h_cond (z_L = −45, −68, −113, −227; largest |z_N| ≤ 8e-4), all 50 steps stay finite.
   - The error decays: ratios 0.25 → 0.98, never above 1. Final errors 5.7e-7 / 1.0e-6 / 2.0e-6 / 4.4e-6.
   - Only 1–2 early steps hit the 10-pass cap, at 50 × and 100 ×. Inner iterations are at most 7.

## Part 1a: RK3 alone, weak heater 128³, κ₀/100, h = the original h_RK3 = 2.31e-5
**References:**
- (i) plain RK3 at h/16 with Kahan (TwoSum) summation;
- (ii) the first GPU job's Richardson reference: compensated RK3 at h/8, extrapolated against h/4. Its own error estimates are A 4.2e-13 and B 4.4e-12 at t₀ + 64h.

The two references differ by 9.0e-13 at t₀ + 64h in the scheme norm (between 5e-14 and 1.0e-12 over t₀ + 64h … t₀ + 128h). That is below every RK3 error measured here (smallest 3.6e-12).

| Δt | steps | RK3 error vs Kahan h/16 | RK3 error vs Richardson |
|---|---|---|---|
| 1 × h | 64 | 4.203e-11 | 4.209e-11 |
| 2 × h | 32 | 1.857e-10 | 1.857e-10 |
| 4 × h | 16 | 6.861e-10 | 6.860e-10 |
| 8 × h | 8 | 2.888e-9 | 2.888e-9 |

Global slopes, the same against both references: 2.14, 1.89, 2.07.

One RK3 step from u_n at t₀ + 64h (the same state as the first job's one-step test):

| Δt | 1 × h | 2 × h | 4 × h | 8 × h | 16 × h | 32 × h | 64 × h |
|---|---|---|---|---|---|---|---|
| vs Kahan h/16 | 3.62e-12 | 1.24e-11 | 6.46e-11 | 1.50e-10 | 4.14e-9 | 4.11e-8 | 2.05e-7 |
| vs Richardson | 3.61e-12 | 1.24e-11 | 6.47e-11 | 1.50e-10 | 4.14e-9 | 4.11e-8 | 2.05e-7 |

One-step slopes: 1.77, 2.38, 1.22, 4.78, 3.31, 2.31. For a smooth f, RK3's one-step slope would be 4.

## Part 1b: positivity limiters off
**The switch:**
- `cost_step_count_run_stats/code/e2_wrapper.py:43-45`: with limiters = "off", `numerical_setup_for` removes the lane's `conservatives.positivity` block.
- The value reaches it from `State.lane_limiters`, through `e6_state.py:82` (`State.residual`); it is set at `e6_state.py:73`.
- I set it to "off" in memory, with a State subclass in `e8b_gpu2.ctx_limiters_off`. No file was edited.
- The lane's block was flux limiter NASA plus the interpolation limiter.
- JAX-Fluids then reads its defaults: `jaxfluids/input/numerical_setup/read_positivity.py`, `default_value = False` (line 13).
- The parsed setup, read back in the job, shows flux_limiter False, is_interpolation_limiter False, and every other limiter False.

**Linear-weight WENO:** the shock-capturing registry (`stencils/reconstruction/shock_capturing/weno/__init__.py`) offers WENO5-JS, WENO5-Z, their ADAP variants and others, but no linear-weight WENO5 entry. A file `stencils/reconstruction/upwind/upwind5.py` exists, but I found no registry name for it (`upwind/__init__.py` holds no keys). **So no clean switch was confirmed, and nothing was run.**

**Reference (limiters off):** compensated RK3 at h/8, Richardson against h/4, plus Kahan RK3 at h/16. Its error at t₀ + 64h: A 4.2e-13, B 4.4e-12; Kahan h/16 minus Richardson 9.0e-13.

The largest heat eigenvalue, by Arnoldi, is 553.7 (at t₀ and t₀ + 72h).

| Δt | new scheme, global error at t₀ + 64h | RK3 alone, global error (vs Kahan h/16 / vs Richardson) | max|x| | passes mean / max | capped / stalled / non-finite |
|---|---|---|---|---|---|
| 1 × h | 1.379e-10 | 4.203e-11 / 4.209e-11 | 0.013 | 2.0 / 3 | 0 / 0 / 0 |
| 2 × h | 5.008e-10 | 1.857e-10 / 1.857e-10 | 0.026 | 2.4 / 4 | 0 / 0 / 0 |
| 4 × h | 1.745e-9 | 6.861e-10 / 6.860e-10 | 0.051 | 3.1 / 5 | 0 / 0 / 0 |
| 8 × h | 5.714e-9 | 2.888e-9 / 2.888e-9 | 0.102 | 3.4 / 4 | 0 / 0 / 0 |

- Slopes: new scheme 1.86, 1.80, 1.71; RK3 2.14, 1.89, 2.07.
- One-step, new scheme: 8.478e-12 / 4.199e-11 / 3.458e-10 / 2.834e-9, slopes 2.31, 3.04, 3.04. Reference error at those times: A ≤ 4.4e-13, B ≤ 4.6e-12.
- One-step, RK3: 3.73e-12 / 1.24e-11 / 6.46e-11 / 1.50e-10, slopes 1.73, 2.38, 1.22.
- **All of these equal the limiter-on values to 3–4 digits.**

## Part 2: Taylor–Green 128³, M = 2, stop ‖G‖ ≤ 1e-9 ‖G0‖ (cap 50), 50 steps, twice
- Both runs were on node4200, NVIDIA L40S, with the same start state and code.
- **Reference: the accumulated RK3 march at h_RK3, from the same u_n (E8's march driver).**
  - Its own error, estimated from the half-step march, is 6.9e-12 at step 1 and grows to 1.6e-10 by step 50 (column "RK3 h vs h/2").
- **RK3's own error:** RK3 at h_RK3 against compensated RK3 at h/4, Richardson-extrapolated against h/2, from the same u_n. That finer reference's own error is A ≤ 4.8e-12.
- No step was capped or stalled.
- Errors use the scales of the reference at that time. The ratio is err_k / err_{k−1}.

Selected steps (the full 50-step table is in the appendix):

| step | error run 1 | error run 2 | run 1 − run 2 | ratio | RK3's own error | RK3's own ratio | final ‖G‖/‖G0‖ | passes |
|---|---|---|---|---|---|---|---|---|
| 1 | 7.591e-12 | 7.591e-12 | 1.1e-18 | – | 2.029e-12 | – | 4.1e-10 | 6 |
| 5 | 5.197e-11 | 5.197e-11 | 2.7e-19 | 3.292 | 9.594e-12 | 3.263 | 3.4e-10 | 5 |
| 13 | 1.013e-10 | 1.013e-10 | 1.8e-18 | 2.001 | 1.193e-11 | 1.303 | 9.4e-10 | 7 |
| 14 | 5.129e-10 | 5.129e-10 | 8.4e-19 | 5.064 | 2.483e-11 | 2.080 | 3.4e-10 | 6 |
| 17 | 1.427e-9 | 1.427e-9 | 1.0e-18 | 2.894 | 2.776e-10 | 11.020 | 3.5e-10 | 7 |
| 20 | 1.249e-9 | 1.249e-9 | 9.8e-19 | 0.953 | 2.453e-10 | 0.942 | 3.6e-10 | 4 |
| 30 | 1.229e-9 | 1.229e-9 | 1.8e-18 | 1.079 | 1.863e-10 | 0.988 | 7.3e-10 | 7 |
| 40 | 1.359e-9 | 1.359e-9 | 4.1e-18 | 0.989 | 1.718e-10 | 0.994 | 5.1e-10 | 5 |
| 50 | 1.012e-9 | 1.012e-9 | 4.0e-18 | 0.982 | 1.534e-10 | 0.988 | 3.4e-10 | 4 |

- The error grows only in jumps, at the same steps as RK3's own jumps (non-smooth events in f). Between jumps it holds or decays.
- The scheme's error is 5–20 times RK3's own error at each step. The scheme takes Δt = 2h, so a larger error than RK3 at h is expected.

## Part 3: sound waves, exact (AD) chord products against FD products
**Setup:**
- The waves are E9's sound-wave states, read-only: 64³, κ₀ = 0, amplitude 1e-4.
- y = mode frequency × Δt, with M = y / y₁ from E9's Arnoldi.
- 20 steps, S0 stop, caps 10 passes / 100 inner iterations.
- The FD cells at y = 1.5 and 3 are E9's own entries. Those at 0.35 and 0.7 were run here.

**Reference:** the accumulated RK3 march at h_RK3 from the same u_n. Its amplitude ratio per step is shown for comparison.

| cells/λ | y | products | steps done | passes mean / max | max inner its | capped steps | amplitude ratio min / max | RK3 amplitude ratio | min p / p₀ | status |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 0.35 | AD | 20 | 5.0 / 10 | 17 | 1 | 0.999929 / 0.999940 | 0.999335 | 0.999834 | not converged |
| 16 | 0.35 | FD | 20 | 4.6 / 10 | 100 | 2 | 0.999929 / 0.999940 | 0.999335 | 0.999834 | not converged |
| 16 | 0.7 | AD | 20 | 2.5 / 10 | 55 | 0 (19 stalled) | 0.814 / 3.308 | 0.998670 | 0.909 | not converged |
| 16 | 0.7 | FD | 20 | 6.2 / 8 | 100 | 20 | 0.999790 / 0.999829 | 0.998670 | 0.999834 | not converged |
| 16 | 1.5 | AD | 7 | 1.9 / 4 | 100 | 6 | 0.995 / 19.9 | 0.998085 | −16.4 | non-finite |
| 16 | 1.5 | FD (E9) | 20 | 8.8 / 10 | 100 | 20 | 0.994978 / 0.995437 | 0.998086 | 0.999834 | not converged |
| 16 | 3 | AD | 6 | 1.7 / 4 | 100 | 5 | 0.905 / 11.2 | 0.994994 | −3.97 | non-finite |
| 16 | 3 | FD (E9) | 6 | 1.3 / 2 | 100 | 5 | 0.906 / 6.16 | 0.994994 | −2.26 | non-finite |
| 4 | 0.35 | AD | 20 | 5.7 / 9 | 3 | 0 | 0.939049 / 0.963138 | 0.951256 | 0.999851 | ok |
| 4 | 0.35 | FD | 20 | 5.7 / 9 | 6 | 0 | 0.939049 / 0.963138 | 0.951256 | 0.999851 | ok |
| 4 | 0.7 | AD | 20 | 8.8 / 10 | 3 | 6 | 0.874838 / 0.919274 | 0.895394 | 0.999886 | not converged |
| 4 | 0.7 | FD | 20 | 8.9 / 10 | 12 | 7 | 0.874838 / 0.919274 | 0.895394 | 0.999886 | not converged |
| 4 | 1.5 | AD | 20 | 5.0 / 10 | 21 | 0 | 0.682 / 1.311 | 0.787812 | 0.999910 | not converged |
| 4 | 1.5 | FD (E9) | 20 | 8.7 / 10 | 100 | 9 | 0.778 / 1.070 | 0.787812 | 0.999910 | not converged |
| 4 | 3 | AD | 14 | 3.1 / 10 | 59 | 1 | 0.300 / 13.1 | 0.568869 | −0.122 | non-finite |
| 4 | 3 | FD (E9) | 9 | 2.7 / 9 | 100 | 2 | 0.646 / 10.6 | 0.570149 | −0.715 | non-finite |

The per-step inner iterations per pass, passes, capped flag, amplitude ratio and min p for every cell are in the appendix.

## Part 4: conduction bump on a hot background, 64³
**State:**
- T_bg = 0.392556, the max T (core) of the stored weak-heater 64³ state; that state's median T is 0.001.
- Uniform p = 6.0e-4, the weak heater's median p.
- Rest gas. Gaussian bump in T with peak 4 T_bg and σ = 6 cells, at the domain centre.
- κ = 0.216 T³ (the heater's), with the heater source off.

**Step sizes:**
- Conduction-limited RK3 step: h_cond = 0.9 × 2.51 / |λ_max(J_G)| = 3.23e-8, with λ_max = −6.99e7 by power iteration (Arnoldi gives −7.02e7).
- Acoustic step at CFL 0.9: h_ac = 1.13e-2.
- Conduction is the smaller, by a factor of 3.5e5, so Part 4 ran.

**z values:** z_L = M h_cond λ_L is −45.3 / −68.0 / −113.3 / −226.7 at 20 / 30 / 50 / 100 × h_cond. The largest |z_N| (Arnoldi on the FD J − L, |λ| = 257) is 1.7e-4 / 2.5e-4 / 4.1e-4 / 8.3e-4.

**Reference: a tight RK3 march at h_cond (M substeps per scheme step), accumulated from the same u_n.** Its own error, from the half-step march, peaks at 1.4e-7 / 8.3e-8 / 4.0e-8 / 1.6e-8 and ends at 8.9e-10 / 5.6e-10 / 3.2e-10 / 1.5e-10.

| M | steps | error at step 1 | error at step 50 | ratio (steps 2–6) | max ratio (steps 5–50) | capped | stalled | passes mean / max | max inner its | min ρ | min p | min T |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 50 | 1.40e-4 | 5.71e-7 | 0.26, 0.46, 0.65, 0.76, 0.81 | 0.977 | 0 | 0 | 3.8 / 9 | 5 | 6.42e-4 | 3.09e-4 | 0.392556 |
| 30 | 50 | 2.07e-4 | 1.03e-6 | 0.25, 0.51, 0.68, 0.76, 0.82 | 0.978 | 0 | 0 | 4.0 / 10 | 5 | 6.42e-4 | 2.88e-4 | 0.392556 |
| 50 | 50 | 2.94e-4 | 1.98e-6 | 0.28, 0.53, 0.71, 0.81, 0.82 | 0.978 | 1 (step 1, pass cap) | 0 | 4.7 / 10 | 5 | 6.42e-4 | 2.63e-4 | 0.392556 |
| 100 | 50 | 4.59e-4 | 4.35e-6 | 0.30, 0.61, 0.74, 0.81, 0.84 | 0.979 | 2 (steps 1–2, pass cap) | 0 | 5.0 / 10 | 7 | 6.42e-4 | 2.33e-4 | 0.392556 |

- min p falls from 6.0e-4 as the bump cools at fixed density. Over these 50 steps (at most 1.6e-4 time units) the acoustic time is far longer, so the density does not adjust yet.
- min T stays at T_bg. Nothing went non-finite.

## Deviations
- **Part 1a one-step reference.** The Kahan h/16 reference was marched from the first job's Richardson state at t₀ + 64h, not from t₀.
- **Part 1b.** It also includes the new scheme's one-step test (u_n at t₀ + 64h, M = 1–8).
- **Part 2 RK3's own error** uses the same u_n as E8's march driver (two RK3 steps of h from the stored state), and is reported at the scheme's step times.
- **Part 3.** The FD cells at y = 1.5 and 3 are E9's existing entries, as the spec allows. y = 0.35 and 0.7 were run here because E9 has no matching y. The AD-products arm swaps only the chord matrix's `jfd_n` for `jax.jvp` at u_n, by an in-memory patch of `e8_step.Step8` used through E8's march driver; it was restored afterwards.
- **Part 4.** σ = 6 cells is the Gaussian standard deviation, as in E8's original conduction bump. The builder is a copy of E8's bump builder with T_bg = max T instead of median T.
- **Laptop tests.** Every new code path ran on the laptop toy before deploy, except the three that need JAX-Fluids: the limiter-off context, the E9 wave contexts and the hot-bump builder. All three worked on ORCD.
- **The wait** stopped once on the non-finite AD wave entries. Those are results, not code errors, so I restarted it with that trigger off.

Files:
- Code: `code/e8b_gpu2.py`, `code/e8b_chain2.slurm`, `code/e8b_tables2.py`, `code/PROVENANCE.txt`.
- Entries: `results/orcd_entries/P*.json` (33).
- Full tables, every per-step row: `results/e8b_tables2.md`, also appended below.
- On ORCD: `/orcd/pool/005/sanaamz/E8b/results`, which includes the reference caches and the hot-bump state.

## Appendix: full per-part tables (generated by `code/e8b_tables2.py --full`)

## Part 1a: RK3 alone, weak heater 128^3, kappa0/100, h = original h_RK3

Reference difference |Kahan RK3 h/16 - E8b Richardson (h/8 vs h/4)| in the scheme norm, with the E8b Richardson error estimates A/B:

| time (x h) | Kahan16 - Richardson | E8b A | E8b B |
|---|---|---|---|
| 64 | 9.04e-13 | 4.2e-13 | 4.4e-12 |
| 65 | 5.35e-14 | 4.3e-13 | 4.4e-12 |
| 66 | 5.96e-14 | 4.3e-13 | 4.4e-12 |
| 68 | 3.25e-13 | 4.4e-13 | 4.6e-12 |
| 72 | 3.24e-13 | 4.4e-13 | 4.6e-12 |
| 80 | 4.31e-13 | 4.5e-13 | 4.7e-12 |
| 96 | 9.08e-13 | 5.4e-13 | 5.5e-12 |
| 128 | 1.04e-12 | 5.6e-13 | 5.9e-12 |

RK3 alone 1a (limiters on), global error at t0 + 64 h:

| dt | steps | err vs Kahan RK3 h/16 | err vs Richardson h/8-h/4 |
|---|---|---|---|
| 1 x h | 64 | 4.203e-11 | 4.209e-11 |
| 2 x h | 32 | 1.857e-10 | 1.857e-10 |
| 4 x h | 16 | 6.861e-10 | 6.860e-10 |
| 8 x h | 8 | 2.888e-09 | 2.888e-09 |

slopes: vs Kahan16 2.14, 1.89, 2.07; vs Richardson 2.14, 1.89, 2.07

RK3 one step from u_n at t0 + 64 h:

| dt | err vs Kahan16 | err vs Richardson |
|---|---|---|
| 1 x h | 3.623e-12 | 3.609e-12 |
| 2 x h | 1.238e-11 | 1.241e-11 |
| 4 x h | 6.457e-11 | 6.473e-11 |
| 8 x h | 1.504e-10 | 1.503e-10 |
| 16 x h | 4.140e-09 | 4.139e-09 |
| 32 x h | 4.113e-08 | 4.113e-08 |
| 64 x h | 2.046e-07 | 2.046e-07 |

slopes: vs Kahan16 1.77, 2.38, 1.22, 4.78, 3.31, 2.31; vs Richardson 1.78, 2.38, 1.22, 4.78, 3.31, 2.31

RK3 alone 1b (limiters off), global error at t0 + 64 h:

| dt | steps | err vs Kahan RK3 h/16 | err vs Richardson h/8-h/4 |
|---|---|---|---|
| 1 x h | 64 | 4.203e-11 | 4.209e-11 |
| 2 x h | 32 | 1.857e-10 | 1.857e-10 |
| 4 x h | 16 | 6.861e-10 | 6.860e-10 |
| 8 x h | 8 | 2.888e-09 | 2.888e-09 |

slopes: vs Kahan16 2.14, 1.89, 2.07; vs Richardson 2.14, 1.89, 2.07

RK3 one step from u_n at t0 + 64 h:

| dt | err vs Kahan16 | err vs Richardson |
|---|---|---|
| 1 x h | 3.731e-12 | 3.609e-12 |
| 2 x h | 1.241e-11 | 1.241e-11 |
| 4 x h | 6.458e-11 | 6.473e-11 |
| 8 x h | 1.504e-10 | 1.503e-10 |

slopes: vs Kahan16 1.73, 2.38, 1.22; vs Richardson 1.78, 2.38, 1.22

## Part 1b: limiters off

Limiter state: `{"lane_limiters": "off", "registry": "on", "positivity_readback_as_parsed": {"flux_limiter": false, "flux_partition": "UNIFORM", "is_interpolation_limiter": false, "limit_velocity": false, "is_thinc_interpolation_limiter": false, "is_volume_fraction_limiter": false, "is_acdi_flux_limiter": false}, "switch": "e2_wrapper.py:43-45 numerical_setup_for(limiters='off') pops conservatives.positivity; value passed by e6_state.py:82 (State.residual) from State.lane_limiters (e6_state.py:73), set to 'off' by e8b_gpu2.ctx_limiters_off"}`

Reference (limiters off): compensated RK3 h/8 Richardson vs h/4; A = |fine-coarse|/7, B = vs Richardson(h/4,h/2); and Kahan RK3 h/16.  max|lambda(L)| = 553.7

| time (x h) | A | B | Kahan16 - Richardson |
|---|---|---|---|
| 0 | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| 1 | 6.7e-15 | 4.0e-14 | 1.8e-14 |
| 2 | 1.1e-14 | 9.2e-14 | 3.2e-14 |
| 4 | 1.4e-14 | 1.3e-13 | 3.7e-14 |
| 8 | 2.5e-14 | 2.4e-13 | 7.4e-14 |
| 56 | 2.8e-13 | 2.8e-12 | 7.6e-13 |
| 60 | 3.9e-13 | 3.8e-12 | 8.6e-13 |
| 62 | 4.1e-13 | 4.3e-12 | 8.9e-13 |
| 63 | 4.3e-13 | 4.4e-12 | 9.0e-13 |
| 64 | 4.2e-13 | 4.4e-12 | 9.0e-13 |
| 65 | 4.3e-13 | 4.4e-12 | 9.1e-13 |
| 66 | 4.3e-13 | 4.4e-12 | 9.1e-13 |
| 68 | 4.4e-13 | 4.6e-12 | 9.6e-13 |
| 72 | 4.4e-13 | 4.6e-12 | 9.6e-13 |

New scheme (FD slope, 1e-9 stop, cap 50), limiters off, global error at t0 + 64 h:

| M | error | max|x| | passes mean / max | capped | stalled | not ok | non-finite | status |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.379e-10 | 0.013 | 2.0 / 3 | 0 | 0 | 0 | 0 | ok |
| 2 | 5.008e-10 | 0.026 | 2.4 / 4 | 0 | 0 | 0 | 0 | ok |
| 4 | 1.745e-09 | 0.051 | 3.1 / 5 | 0 | 0 | 0 | 0 | ok |
| 8 | 5.714e-09 | 0.102 | 3.4 / 4 | 0 | 0 | 0 | 0 | ok |

slopes: 1.86, 1.80, 1.71

New scheme one step from u_n at t0 + 64 h (limiters off):

| M | error | passes | G/G0 | status | ref A | ref B |
|---|---|---|---|---|---|---|
| 1 | 8.478e-12 | 2 | 2.2e-11 | ok | 4.3e-13 | 4.4e-12 |
| 2 | 4.199e-11 | 2 | 3.2e-10 | ok | 4.3e-13 | 4.4e-12 |
| 4 | 3.458e-10 | 3 | 3.5e-10 | ok | 4.4e-13 | 4.6e-12 |
| 8 | 2.834e-09 | 3 | 6.2e-10 | ok | 4.4e-13 | 4.6e-12 |

slopes: 2.31, 3.04, 3.04

## Part 2: Taylor-Green 128^3, M = 2, 1e-9 stop, 50 steps, twice

run 1: ok, host node4200, device NVIDIA L40S, steps done 50
run 2: ok, host node4200, device NVIDIA L40S, steps done 50

| step | err run 1 | err run 2 | run1 - run2 | ratio run 1 | ratio run 2 | RK3 own err | RK3 own ratio | RK3-ref A | RK3 err est (h vs h/2) | G/G0 run 1 | G/G0 run 2 | passes 1 / 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.591e-12 | 7.591e-12 | 1.1e-18 | � | � | 2.029e-12 | � | 2.5e-14 | 6.9e-12 | 4.1e-10 | 4.1e-10 | 6 / 6 |
| 2 | 1.130e-11 | 1.130e-11 | 5.6e-18 | 1.488 | 1.488 | 2.412e-12 | 1.189 | 3.6e-14 | 6.6e-12 | 3.5e-10 | 3.5e-10 | 6 / 6 |
| 3 | 1.257e-11 | 1.257e-11 | 2.9e-18 | 1.113 | 1.113 | 2.690e-12 | 1.115 | 4.1e-14 | 6.4e-12 | 9.9e-10 | 9.9e-10 | 4 / 4 |
| 4 | 1.579e-11 | 1.579e-11 | 1.0e-18 | 1.255 | 1.255 | 2.941e-12 | 1.093 | 5.1e-14 | 6.2e-12 | 9.5e-10 | 9.5e-10 | 4 / 4 |
| 5 | 5.197e-11 | 5.197e-11 | 2.7e-19 | 3.292 | 3.292 | 9.594e-12 | 3.263 | 3.7e-13 | 1.3e-11 | 3.4e-10 | 3.4e-10 | 5 / 5 |
| 6 | 5.096e-11 | 5.096e-11 | 1.0e-18 | 0.981 | 0.981 | 9.350e-12 | 0.975 | 3.6e-13 | 1.3e-11 | 6.8e-10 | 6.8e-10 | 4 / 4 |
| 7 | 5.038e-11 | 5.038e-11 | 1.3e-18 | 0.989 | 0.989 | 9.156e-12 | 0.979 | 3.5e-13 | 1.3e-11 | 6.4e-10 | 6.4e-10 | 4 / 4 |
| 8 | 4.990e-11 | 4.990e-11 | 2.0e-18 | 0.991 | 0.991 | 9.051e-12 | 0.988 | 3.5e-13 | 1.3e-11 | 5.8e-10 | 5.8e-10 | 4 / 4 |
| 9 | 4.971e-11 | 4.971e-11 | 4.0e-19 | 0.996 | 0.996 | 9.020e-12 | 0.997 | 3.4e-13 | 1.2e-11 | 5.2e-10 | 5.2e-10 | 4 / 4 |
| 10 | 4.970e-11 | 4.970e-11 | 1.5e-18 | 1.000 | 1.000 | 9.039e-12 | 1.002 | 3.4e-13 | 1.2e-11 | 4.6e-10 | 4.6e-10 | 4 / 4 |
| 11 | 5.015e-11 | 5.015e-11 | 1.8e-18 | 1.009 | 1.009 | 9.086e-12 | 1.005 | 3.4e-13 | 1.2e-11 | 4.5e-10 | 4.5e-10 | 4 / 4 |
| 12 | 5.061e-11 | 5.061e-11 | 1.4e-18 | 1.009 | 1.009 | 9.159e-12 | 1.008 | 3.4e-13 | 1.2e-11 | 4.4e-10 | 4.4e-10 | 5 / 5 |
| 13 | 1.013e-10 | 1.013e-10 | 1.8e-18 | 2.001 | 2.001 | 1.193e-11 | 1.303 | 3.7e-13 | 1.4e-11 | 9.4e-10 | 9.4e-10 | 7 / 7 |
| 14 | 5.129e-10 | 5.129e-10 | 8.4e-19 | 5.064 | 5.064 | 2.483e-11 | 2.080 | 3.9e-12 | 2.1e-11 | 3.4e-10 | 3.4e-10 | 6 / 6 |
| 15 | 4.921e-10 | 4.921e-10 | 1.9e-19 | 0.959 | 0.959 | 2.505e-11 | 1.009 | 3.9e-12 | 1.9e-11 | 3.7e-10 | 3.7e-10 | 5 / 5 |
| 16 | 4.930e-10 | 4.930e-10 | 3.7e-20 | 1.002 | 1.002 | 2.519e-11 | 1.005 | 3.8e-12 | 1.8e-11 | 5.7e-10 | 5.7e-10 | 8 / 8 |
| 17 | 1.427e-09 | 1.427e-09 | 1.0e-18 | 2.894 | 2.894 | 2.776e-10 | 11.020 | 4.4e-12 | 3.0e-10 | 3.5e-10 | 3.5e-10 | 7 / 7 |
| 18 | 1.367e-09 | 1.367e-09 | 2.6e-19 | 0.959 | 0.959 | 2.751e-10 | 0.991 | 4.3e-12 | 2.9e-10 | 3.6e-10 | 3.6e-10 | 5 / 5 |
| 19 | 1.310e-09 | 1.310e-09 | 8.0e-19 | 0.958 | 0.958 | 2.603e-10 | 0.946 | 4.2e-12 | 2.8e-10 | 8.2e-10 | 8.2e-10 | 4 / 4 |
| 20 | 1.249e-09 | 1.249e-09 | 9.8e-19 | 0.953 | 0.953 | 2.453e-10 | 0.942 | 4.1e-12 | 2.6e-10 | 3.6e-10 | 3.6e-10 | 4 / 4 |
| 21 | 1.197e-09 | 1.197e-09 | 3.6e-19 | 0.959 | 0.959 | 2.325e-10 | 0.948 | 4.1e-12 | 2.5e-10 | 3.7e-10 | 3.7e-10 | 4 / 4 |
| 22 | 1.156e-09 | 1.156e-09 | 3.3e-19 | 0.966 | 0.966 | 2.222e-10 | 0.955 | 4.1e-12 | 2.4e-10 | 4.7e-10 | 4.7e-10 | 4 / 4 |
| 23 | 1.124e-09 | 1.124e-09 | 5.0e-19 | 0.972 | 0.972 | 2.139e-10 | 0.963 | 4.1e-12 | 2.3e-10 | 3.4e-10 | 3.4e-10 | 5 / 5 |
| 24 | 1.099e-09 | 1.099e-09 | 5.3e-19 | 0.978 | 0.978 | 2.074e-10 | 0.970 | 4.1e-12 | 2.2e-10 | 3.5e-10 | 3.5e-10 | 5 / 5 |
| 25 | 1.079e-09 | 1.079e-09 | 9.6e-20 | 0.981 | 0.981 | 2.020e-10 | 0.974 | 4.1e-12 | 2.2e-10 | 3.7e-10 | 3.7e-10 | 6 / 6 |
| 26 | 1.061e-09 | 1.061e-09 | 1.6e-19 | 0.984 | 0.984 | 1.975e-10 | 0.978 | 4.1e-12 | 2.1e-10 | 5.8e-10 | 5.8e-10 | 5 / 5 |
| 27 | 1.050e-09 | 1.050e-09 | 1.2e-19 | 0.990 | 0.990 | 1.937e-10 | 0.981 | 4.0e-12 | 2.1e-10 | 3.4e-10 | 3.4e-10 | 5 / 5 |
| 28 | 1.038e-09 | 1.038e-09 | 3.9e-19 | 0.989 | 0.989 | 1.903e-10 | 0.983 | 4.0e-12 | 2.0e-10 | 6.9e-10 | 6.9e-10 | 5 / 5 |
| 29 | 1.139e-09 | 1.139e-09 | 1.9e-18 | 1.097 | 1.097 | 1.885e-10 | 0.990 | 4.1e-12 | 2.0e-10 | 5.2e-10 | 5.2e-10 | 8 / 8 |
| 30 | 1.229e-09 | 1.229e-09 | 1.8e-18 | 1.079 | 1.079 | 1.863e-10 | 0.988 | 4.1e-12 | 2.0e-10 | 7.3e-10 | 7.3e-10 | 7 / 7 |
| 31 | 1.282e-09 | 1.282e-09 | 2.7e-18 | 1.043 | 1.043 | 1.843e-10 | 0.989 | 4.0e-12 | 1.9e-10 | 5.9e-10 | 5.9e-10 | 6 / 6 |
| 32 | 1.322e-09 | 1.322e-09 | 2.2e-18 | 1.031 | 1.031 | 1.824e-10 | 0.990 | 4.0e-12 | 1.9e-10 | 3.6e-10 | 3.6e-10 | 5 / 5 |
| 33 | 1.349e-09 | 1.349e-09 | 2.8e-18 | 1.020 | 1.020 | 1.805e-10 | 0.990 | 4.0e-12 | 1.9e-10 | 3.5e-10 | 3.5e-10 | 4 / 4 |
| 34 | 1.367e-09 | 1.367e-09 | 2.5e-18 | 1.013 | 1.013 | 1.786e-10 | 0.990 | 3.9e-12 | 1.9e-10 | 3.5e-10 | 3.4e-10 | 5 / 5 |
| 35 | 1.377e-09 | 1.377e-09 | 3.4e-18 | 1.007 | 1.007 | 1.768e-10 | 0.990 | 3.9e-12 | 1.9e-10 | 4.0e-10 | 4.0e-10 | 5 / 5 |
| 36 | 1.382e-09 | 1.382e-09 | 3.6e-18 | 1.004 | 1.004 | 1.750e-10 | 0.990 | 3.8e-12 | 1.8e-10 | 3.5e-10 | 3.5e-10 | 4 / 4 |
| 37 | 1.384e-09 | 1.384e-09 | 2.9e-18 | 1.001 | 1.001 | 1.732e-10 | 0.990 | 3.8e-12 | 1.8e-10 | 4.3e-10 | 4.3e-10 | 4 / 4 |
| 38 | 1.391e-09 | 1.391e-09 | 3.0e-18 | 1.005 | 1.005 | 1.735e-10 | 1.002 | 4.4e-12 | 1.8e-10 | 6.9e-10 | 6.9e-10 | 9 / 9 |
| 39 | 1.374e-09 | 1.374e-09 | 3.5e-18 | 0.988 | 0.988 | 1.729e-10 | 0.996 | 4.6e-12 | 1.8e-10 | 4.1e-10 | 4.1e-10 | 7 / 7 |
| 40 | 1.359e-09 | 1.359e-09 | 4.1e-18 | 0.989 | 0.989 | 1.718e-10 | 0.994 | 4.7e-12 | 1.8e-10 | 5.1e-10 | 5.1e-10 | 5 / 5 |
| 41 | 1.333e-09 | 1.333e-09 | 4.7e-18 | 0.981 | 0.981 | 1.704e-10 | 0.992 | 4.8e-12 | 1.7e-10 | 3.8e-10 | 3.8e-10 | 4 / 4 |
| 42 | 1.297e-09 | 1.297e-09 | 4.3e-18 | 0.973 | 0.973 | 1.688e-10 | 0.991 | 4.8e-12 | 1.7e-10 | 4.0e-10 | 4.0e-10 | 5 / 5 |
| 43 | 1.253e-09 | 1.253e-09 | 4.0e-18 | 0.966 | 0.966 | 1.671e-10 | 0.990 | 4.8e-12 | 1.7e-10 | 3.5e-10 | 3.5e-10 | 5 / 5 |
| 44 | 1.205e-09 | 1.205e-09 | 3.3e-18 | 0.962 | 0.962 | 1.653e-10 | 0.989 | 4.8e-12 | 1.7e-10 | 3.4e-10 | 3.4e-10 | 4 / 4 |
| 45 | 1.158e-09 | 1.158e-09 | 3.1e-18 | 0.962 | 0.962 | 1.634e-10 | 0.989 | 4.8e-12 | 1.7e-10 | 3.4e-10 | 3.4e-10 | 5 / 5 |
| 46 | 1.116e-09 | 1.116e-09 | 3.0e-18 | 0.964 | 0.964 | 1.614e-10 | 0.988 | 4.7e-12 | 1.7e-10 | 7.2e-10 | 7.2e-10 | 5 / 5 |
| 47 | 1.082e-09 | 1.082e-09 | 2.1e-18 | 0.970 | 0.970 | 1.593e-10 | 0.987 | 4.5e-12 | 1.6e-10 | 3.5e-10 | 3.5e-10 | 4 / 4 |
| 48 | 1.054e-09 | 1.054e-09 | 3.7e-18 | 0.974 | 0.974 | 1.573e-10 | 0.987 | 4.4e-12 | 1.6e-10 | 6.1e-10 | 6.1e-10 | 4 / 4 |
| 49 | 1.031e-09 | 1.031e-09 | 2.7e-18 | 0.978 | 0.978 | 1.553e-10 | 0.987 | 4.2e-12 | 1.6e-10 | 7.0e-10 | 7.0e-10 | 4 / 4 |
| 50 | 1.012e-09 | 1.012e-09 | 4.0e-18 | 0.982 | 0.982 | 1.534e-10 | 0.988 | 4.1e-12 | 1.6e-10 | 3.4e-10 | 3.4e-10 | 4 / 4 |

(errors in the norm with the scales of the RK3 reference at that time; ratio = err_k / err_{k-1} in the E8 march convention, scales of u_n)

## Part 3: sound waves, AD (exact) chord products vs FD products

| n | y | products | M | steps | passes mean / max | max inner its | capped steps | amp ratio min / max | RK3 amp ratio | min p / p0 | status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 0.35 | AD | 0.99 | 20 | 5.0 / 10 | 17 | 1 | 0.999929 / 0.999940 | 0.999335 | 0.999834 | not_converged |
| 16 | 0.35 | FD | 0.99 | 20 | 4.6 / 10 | 100 | 2 | 0.999929 / 0.999940 | 0.999335 | 0.999834 | not_converged |
| 16 | 0.7 | AD | 1.98 | 20 | 2.5 / 10 | 55 | 0 | 0.814320 / 3.308389 | 0.998670 | 0.909376 | not_converged |
| 16 | 0.7 | FD | 1.98 | 20 | 6.2 / 8 | 100 | 20 | 0.999790 / 0.999829 | 0.998670 | 0.999834 | not_converged |
| 16 | 1.5 | AD | 4.24 | 7 | 1.9 / 4 | 100 | 6 | 0.995407 / 19.857511 | 0.998085 | -16.437302 | nonfinite |
| 16 | 1.5 | FD (E9 entry) | 4.24 | 20 | 8.8 / 10 | 100 | 20 | 0.994978 / 0.995437 | 0.998086 | 0.999834 | not_converged |
| 16 | 3 | AD | 8.49 | 6 | 1.7 / 4 | 100 | 5 | 0.904823 / 11.199148 | 0.994994 | -3.969349 | nonfinite |
| 16 | 3 | FD (E9 entry) | 8.49 | 6 | 1.3 / 2 | 100 | 5 | 0.905503 / 6.155198 | 0.994994 | -2.256613 | nonfinite |
| 4 | 0.35 | AD | 0.277 | 20 | 5.7 / 9 | 3 | 0 | 0.939049 / 0.963138 | 0.951256 | 0.999851 | ok |
| 4 | 0.35 | FD | 0.277 | 20 | 5.7 / 9 | 6 | 0 | 0.939049 / 0.963138 | 0.951256 | 0.999851 | ok |
| 4 | 0.7 | AD | 0.553 | 20 | 8.8 / 10 | 3 | 6 | 0.874838 / 0.919274 | 0.895394 | 0.999886 | not_converged |
| 4 | 0.7 | FD | 0.553 | 20 | 8.9 / 10 | 12 | 7 | 0.874838 / 0.919274 | 0.895394 | 0.999886 | not_converged |
| 4 | 1.5 | AD | 1.19 | 20 | 5.0 / 10 | 21 | 0 | 0.682333 / 1.310775 | 0.787812 | 0.999910 | not_converged |
| 4 | 1.5 | FD (E9 entry) | 1.19 | 20 | 8.7 / 10 | 100 | 9 | 0.777634 / 1.069682 | 0.787812 | 0.999910 | not_converged |
| 4 | 3 | AD | 2.37 | 14 | 3.1 / 10 | 59 | 1 | 0.299949 / 13.078573 | 0.568869 | -0.122190 | nonfinite |
| 4 | 3 | FD (E9 entry) | 2.37 | 9 | 2.7 / 9 | 100 | 2 | 0.646438 / 10.640911 | 0.570149 | -0.715483 | nonfinite |

### n=16 y=0p35 EX per step

| step | inner its per pass | passes | capped | amp ratio | min p / p0 |
|---|---|---|---|---|---|
| 1 | [4, 8, 17] | 3 | False | 0.999934 | 0.999834 |
| 2 | [4, 8, 9, 8] | 4 | False | 0.999934 | 0.999834 |
| 3 | [4, 6, 10, 10, 10, 10] | 6 | False | 0.999930 | 0.999834 |
| 4 | [4, 9, 10, 10] | 4 | False | 0.999929 | 0.999834 |
| 5 | [4, 9, 10, 10] | 4 | False | 0.999930 | 0.999834 |
| 6 | [4, 9, 9, 9, 9, 9] | 6 | False | 0.999933 | 0.999834 |
| 7 | [4, 8, 9, 9, 9, 9, 9, 9, 9, 9] | 10 | True | 0.999937 | 0.999835 |
| 8 | [4, 7, 10, 9] | 4 | False | 0.999939 | 0.999836 |
| 9 | [4, 7, 9] | 3 | False | 0.999940 | 0.999836 |
| 10 | [4, 8, 11] | 3 | False | 0.999937 | 0.999835 |
| 11 | [4, 8, 9, 9, 9, 9] | 6 | False | 0.999934 | 0.999834 |
| 12 | [4, 8, 10, 10, 10, 10, 10] | 7 | False | 0.999930 | 0.999834 |
| 13 | [4, 8, 10, 10] | 4 | False | 0.999929 | 0.999834 |
| 14 | [4, 9, 10, 10] | 4 | False | 0.999930 | 0.999834 |
| 15 | [4, 10, 9, 9, 9, 9, 9] | 7 | False | 0.999933 | 0.999834 |
| 16 | [4, 9, 9, 9, 9, 9, 9, 9, 9] | 9 | False | 0.999937 | 0.999835 |
| 17 | [4, 8, 9] | 3 | False | 0.999939 | 0.999836 |
| 18 | [4, 8, 9, 9] | 4 | False | 0.999939 | 0.999836 |
| 19 | [4, 9, 10] | 3 | False | 0.999937 | 0.999835 |
| 20 | [4, 8, 9, 9, 9, 9] | 6 | False | 0.999933 | 0.999834 |

### n=16 y=0p35 FD per step

| step | inner its per pass | passes | capped | amp ratio | min p / p0 |
|---|---|---|---|---|---|
| 1 | [4, 12, 19, 47, 25, 42, 30, 39, 28, 39] | 10 | True | 0.999934 | 0.999834 |
| 2 | [4, 10, 20, 45] | 4 | False | 0.999934 | 0.999834 |
| 3 | [4, 9, 30] | 3 | False | 0.999930 | 0.999834 |
| 4 | [4, 12, 22, 23] | 4 | False | 0.999929 | 0.999834 |
| 5 | [4, 12, 22, 26] | 4 | False | 0.999930 | 0.999834 |
| 6 | [4, 12, 36, 23] | 4 | False | 0.999933 | 0.999834 |
| 7 | [4, 9, 21, 14, 26] | 5 | False | 0.999937 | 0.999835 |
| 8 | [4, 9, 100, 20] | 4 | True | 0.999939 | 0.999836 |
| 9 | [4, 9, 18] | 3 | False | 0.999940 | 0.999836 |
| 10 | [4, 10, 22, 15, 26, 22, 39, 22, 31, 22] | 10 | False | 0.999937 | 0.999835 |
| 11 | [4, 10, 27, 27] | 4 | False | 0.999934 | 0.999834 |
| 12 | [4, 10, 19, 17] | 4 | False | 0.999930 | 0.999834 |
| 13 | [4, 17, 24, 26] | 4 | False | 0.999929 | 0.999834 |
| 14 | [4, 13, 23, 21] | 4 | False | 0.999930 | 0.999834 |
| 15 | [4, 11, 34, 23] | 4 | False | 0.999933 | 0.999834 |
| 16 | [4, 10, 20, 24] | 4 | False | 0.999937 | 0.999835 |
| 17 | [4, 10, 23] | 3 | False | 0.999939 | 0.999836 |
| 18 | [4, 10, 15] | 3 | False | 0.999939 | 0.999836 |
| 19 | [4, 12, 21, 25, 20, 16, 22] | 7 | False | 0.999937 | 0.999835 |
| 20 | [4, 13, 27, 26] | 4 | False | 0.999934 | 0.999834 |

### n=16 y=0p7 EX per step

| step | inner its per pass | passes | capped | amp ratio | min p / p0 |
|---|---|---|---|---|---|
| 1 | [5, 29, 30, 28, 33, 30, 24, 24, 24, 25] | 10 | False | 0.999790 | 0.999834 |
| 2 | [6, 26, 27] | 3 | False | 0.999808 | 0.999834 |
| 3 | [7, 36, 33] | 3 | False | 0.999814 | 0.999835 |
| 4 | [13, 38, 32] | 3 | False | 0.999827 | 0.999836 |
| 5 | [12, 46] | 2 | False | 0.999893 | 0.999834 |
| 6 | [19, 48] | 2 | False | 1.000056 | 0.999834 |
| 7 | [21, 32] | 2 | False | 0.999816 | 0.999834 |
| 8 | [25, 32] | 2 | False | 1.001254 | 0.999834 |
| 9 | [29, 31] | 2 | False | 0.987899 | 0.999834 |
| 10 | [27] | 1 | False | 1.033008 | 0.999811 |
| 11 | [31, 30, 36, 39] | 4 | False | 0.948754 | 0.999833 |
| 12 | [37] | 1 | False | 1.044340 | 0.999622 |
| 13 | [25, 26] | 2 | False | 0.956454 | 0.999332 |
| 14 | [29] | 1 | False | 1.164518 | 0.998325 |
| 15 | [25, 47] | 2 | False | 0.814320 | 0.999205 |
| 16 | [33, 38] | 2 | False | 1.199984 | 0.998407 |
| 17 | [30] | 1 | False | 3.308389 | 0.985839 |
| 18 | [29, 35, 40] | 3 | False | 0.911686 | 0.981979 |
| 19 | [26, 31] | 2 | False | 1.897340 | 0.947432 |
| 20 | [27, 40, 55] | 3 | False | 2.527449 | 0.909376 |

### n=16 y=0p7 FD per step

| step | inner its per pass | passes | capped | amp ratio | min p / p0 |
|---|---|---|---|---|---|
| 1 | [6, 39, 54, 100, 100] | 5 | True | 0.999790 | 0.999834 |
| 2 | [6, 44, 76, 100, 100, 100] | 6 | True | 0.999807 | 0.999834 |
| 3 | [5, 46, 62, 100, 100, 100] | 6 | True | 0.999820 | 0.999835 |
| 4 | [6, 47, 92, 68, 100, 100, 100] | 7 | True | 0.999829 | 0.999836 |
| 5 | [6, 41, 100, 88, 100] | 5 | True | 0.999820 | 0.999834 |
| 6 | [6, 42, 100, 100, 100, 100, 100] | 7 | True | 0.999807 | 0.999834 |
| 7 | [6, 58, 100, 100, 100, 100, 100] | 7 | True | 0.999813 | 0.999835 |
| 8 | [7, 40, 100, 100, 84] | 5 | True | 0.999826 | 0.999837 |
| 9 | [7, 48, 83, 100, 100, 100] | 6 | True | 0.999826 | 0.999835 |
| 10 | [8, 45, 100, 100, 100, 100, 95] | 7 | True | 0.999813 | 0.999834 |
| 11 | [8, 100, 100, 100, 100, 100, 56, 100] | 8 | True | 0.999807 | 0.999834 |
| 12 | [8, 38, 100, 100, 100, 73] | 6 | True | 0.999820 | 0.999836 |
| 13 | [8, 40, 100, 100, 100, 100, 100] | 7 | True | 0.999828 | 0.999836 |
| 14 | [8, 39, 100, 100, 61, 100] | 6 | True | 0.999820 | 0.999835 |
| 15 | [8, 57, 100, 100, 96, 92, 100] | 7 | True | 0.999806 | 0.999834 |
| 16 | [7, 56, 100, 100, 100, 100] | 6 | True | 0.999813 | 0.999835 |
| 17 | [8, 36, 100, 87, 98, 100] | 6 | True | 0.999826 | 0.999837 |
| 18 | [8, 33, 100, 100, 100] | 5 | True | 0.999826 | 0.999836 |
| 19 | [8, 40, 100, 100, 100, 100, 93] | 7 | True | 0.999813 | 0.999834 |
| 20 | [8, 75, 100, 100] | 4 | True | 0.999807 | 0.999834 |

### n=16 y=1p5 EX per step

| step | inner its per pass | passes | capped | amp ratio | min p / p0 |
|---|---|---|---|---|---|
| 1 | [20, 100] | 2 | True | 0.995407 | 0.999834 |
| 2 | [100, 100] | 2 | True | 1.001438 | 0.999836 |
| 3 | [100, 100, 100, 100] | 4 | True | 1.075146 | 0.999782 |
| 4 | [100] | 1 | True | 2.984903 | 0.995010 |
| 5 | [100, 100] | 2 | True | 2.154033 | 0.983895 |
| 6 | [100, 100] | 2 | True | 2.952121 | 0.421114 |
| 7 | [] | 0 | False | 19.857511 | -16.437302 |

### n=16 y=1p5 FD per step

| step | inner its per pass | passes | capped | amp ratio | min p / p0 |
|---|---|---|---|---|---|
| 1 | [98, 100, 100, 100, 100, 100, 100, 100, 100, 100] | 10 | True | 0.995437 | 0.999834 |
| 2 | [55, 100, 100, 100, 100, 100, 100, 100, 100] | 9 | True | 0.995022 | 0.999836 |
| 3 | [49, 100, 100, 100, 100, 100, 100, 100, 100, 100] | 10 | True | 0.994993 | 0.999839 |
| 4 | [55, 100, 100, 100, 100, 100, 100, 100, 100, 100] | 10 | True | 0.995013 | 0.999838 |
| 5 | [64, 100, 100, 100, 100, 100, 100, 100, 100, 100] | 10 | True | 0.994980 | 0.999838 |
| 6 | [86, 100, 100, 100, 100, 100, 100, 100, 100] | 9 | True | 0.995011 | 0.999839 |
| 7 | [47, 100, 100, 100, 100, 100, 100, 100] | 8 | True | 0.994987 | 0.999842 |
| 8 | [74, 100, 100, 100, 100, 100, 100] | 7 | True | 0.995015 | 0.999841 |
| 9 | [70, 100, 100, 100, 100, 100, 100, 100] | 8 | True | 0.994978 | 0.999841 |
| 10 | [58, 100, 100, 100, 100, 100, 100, 100, 100, 100] | 10 | True | 0.995010 | 0.999842 |
| 11 | [55, 100, 100, 100, 100, 100, 100, 100, 100] | 9 | True | 0.994991 | 0.999845 |
| 12 | [52, 100, 100, 100, 100, 100, 100] | 7 | True | 0.995010 | 0.999844 |
| 13 | [58, 100, 100, 100, 100, 100, 100, 100, 100, 100] | 10 | True | 0.994984 | 0.999844 |
| 14 | [59, 100, 100, 100, 100, 100, 100] | 7 | True | 0.995002 | 0.999846 |
| 15 | [49, 100, 100, 100, 100, 100, 100] | 7 | True | 0.995000 | 0.999849 |
| 16 | [52, 100, 100, 100, 100, 100, 100, 100, 100] | 9 | True | 0.994999 | 0.999847 |
| 17 | [52, 100, 100, 100, 100, 100, 100, 100, 100] | 9 | True | 0.994989 | 0.999847 |
| 18 | [57, 100, 100, 100, 100, 100, 100, 100, 100, 100] | 10 | True | 0.994992 | 0.999849 |
| 19 | [44, 100, 100, 100, 100, 100, 100, 100] | 8 | True | 0.995010 | 0.999852 |
| 20 | [57, 100, 100, 100, 100, 100, 100, 100, 100] | 9 | True | 0.994989 | 0.999850 |

### n=16 y=3 EX per step

| step | inner its per pass | passes | capped | amp ratio | min p / p0 |
|---|---|---|---|---|---|
| 1 | [46, 100, 100, 100] | 4 | True | 0.904823 | 0.999853 |
| 2 | [100] | 1 | True | 5.207340 | 0.996966 |
| 3 | [100, 100, 100] | 3 | True | 4.383162 | 0.994755 |
| 4 | [100] | 1 | True | 4.046334 | 0.967465 |
| 5 | [100] | 1 | True | 2.967989 | 0.665221 |
| 6 | [] | 0 | False | 11.199148 | -3.969349 |

### n=16 y=3 FD per step

| step | inner its per pass | passes | capped | amp ratio | min p / p0 |
|---|---|---|---|---|---|
| 1 | [100, 100] | 2 | True | 0.905503 | 0.999849 |
| 2 | [100] | 1 | True | 6.155198 | 0.999015 |
| 3 | [100] | 1 | True | 4.185812 | 0.995774 |
| 4 | [100, 100] | 2 | True | 4.154358 | 0.981301 |
| 5 | [100, 100] | 2 | True | 4.094962 | 0.854996 |
| 6 | [] | 0 | False | 3.874062 | -2.256613 |

### n=4 y=0p35 EX per step

| step | inner its per pass | passes | capped | amp ratio | min p / p0 |
|---|---|---|---|---|---|
| 1 | [2, 2, 2, 2, 3] | 5 | False | 0.943117 | 0.999851 |
| 2 | [2, 2, 2, 2, 3, 3] | 6 | False | 0.963138 | 0.999861 |
| 3 | [2, 2, 2, 2, 3] | 5 | False | 0.955644 | 0.999886 |
| 4 | [2, 2, 2, 2, 2] | 5 | False | 0.953331 | 0.999894 |
| 5 | [2, 2, 3] | 3 | False | 0.939049 | 0.999881 |
| 6 | [2, 2, 2, 2, 2, 2, 3] | 7 | False | 0.949041 | 0.999884 |
| 7 | [2, 2, 2, 3, 3, 3, 3, 3] | 8 | False | 0.961217 | 0.999898 |
| 8 | [2, 2, 2, 2, 3] | 5 | False | 0.952872 | 0.999924 |
| 9 | [2, 2, 2, 3] | 4 | False | 0.950525 | 0.999908 |
| 10 | [2, 2, 2, 3, 3, 3] | 6 | False | 0.942443 | 0.999905 |
| 11 | [2, 2, 2, 3, 3, 3, 2, 1, 1] | 9 | False | 0.962520 | 0.999911 |
| 12 | [2, 2, 2, 2, 3] | 5 | False | 0.955902 | 0.999927 |
| 13 | [2, 2, 2, 2, 3] | 5 | False | 0.953327 | 0.999932 |
| 14 | [2, 2, 2] | 3 | False | 0.939583 | 0.999924 |
| 15 | [2, 2, 2, 2, 2, 2, 3] | 7 | False | 0.948903 | 0.999925 |
| 16 | [2, 2, 2, 3, 3, 3, 3, 3] | 8 | False | 0.961529 | 0.999934 |
| 17 | [2, 2, 2, 3, 3] | 5 | False | 0.952885 | 0.999951 |
| 18 | [2, 2, 2, 3] | 4 | False | 0.950847 | 0.999941 |
| 19 | [2, 2, 2, 3, 3, 3] | 6 | False | 0.941854 | 0.999939 |
| 20 | [2, 2, 2, 3, 3, 3, 2, 1] | 8 | False | 0.961939 | 0.999943 |

### n=4 y=0p35 FD per step

| step | inner its per pass | passes | capped | amp ratio | min p / p0 |
|---|---|---|---|---|---|
| 1 | [2, 2, 2, 2, 3] | 5 | False | 0.943117 | 0.999851 |
| 2 | [2, 2, 2, 2, 3, 4] | 6 | False | 0.963138 | 0.999861 |
| 3 | [2, 2, 2, 2, 3] | 5 | False | 0.955644 | 0.999886 |
| 4 | [2, 2, 2, 2, 3] | 5 | False | 0.953331 | 0.999894 |
| 5 | [2, 2, 3] | 3 | False | 0.939049 | 0.999881 |
| 6 | [2, 2, 2, 2, 2, 2, 3] | 7 | False | 0.949041 | 0.999884 |
| 7 | [2, 2, 2, 3, 3, 3, 3, 3] | 8 | False | 0.961217 | 0.999898 |
| 8 | [2, 2, 2, 3, 3] | 5 | False | 0.952872 | 0.999924 |
| 9 | [2, 2, 2, 3] | 4 | False | 0.950525 | 0.999908 |
| 10 | [2, 2, 2, 3, 3, 3] | 6 | False | 0.942443 | 0.999905 |
| 11 | [2, 2, 2, 3, 4, 3, 3, 3, 3] | 9 | False | 0.962520 | 0.999911 |
| 12 | [2, 2, 2, 2, 3] | 5 | False | 0.955902 | 0.999927 |
| 13 | [2, 2, 2, 3, 3] | 5 | False | 0.953327 | 0.999932 |
| 14 | [2, 2, 2] | 3 | False | 0.939583 | 0.999924 |
| 15 | [2, 2, 2, 2, 2, 2, 3] | 7 | False | 0.948903 | 0.999925 |
| 16 | [2, 2, 2, 3, 3, 3, 3, 3] | 8 | False | 0.961529 | 0.999934 |
| 17 | [2, 2, 2, 4, 6] | 5 | False | 0.952885 | 0.999951 |
| 18 | [2, 2, 2, 3] | 4 | False | 0.950847 | 0.999941 |
| 19 | [2, 2, 2, 3, 3, 3] | 6 | False | 0.941854 | 0.999939 |
| 20 | [2, 2, 2, 3, 4, 3, 3, 3] | 8 | False | 0.961939 | 0.999943 |

### n=4 y=0p7 EX per step

| step | inner its per pass | passes | capped | amp ratio | min p / p0 |
|---|---|---|---|---|---|
| 1 | [2, 2, 2, 3, 3, 3, 3, 3] | 8 | False | 0.914149 | 0.999891 |
| 2 | [2, 2, 2, 3, 3, 3, 3, 3, 3, 3] | 10 | True | 0.874838 | 0.999886 |
| 3 | [2, 2, 2, 2, 3, 3, 3, 3] | 8 | False | 0.909153 | 0.999904 |
| 4 | [2, 2, 2, 3, 3, 3, 3, 3, 3, 3] | 10 | True | 0.906423 | 0.999912 |
| 5 | [2, 2, 3, 3, 2, 2, 3, 3] | 8 | False | 0.919274 | 0.999914 |
| 6 | [2, 2, 2, 3, 3] | 5 | False | 0.914353 | 0.999935 |
| 7 | [2, 2, 2, 2, 2, 2, 2, 2, 2, 2] | 10 | True | 0.908650 | 0.999927 |
| 8 | [2, 2, 3, 3, 3, 3, 3, 3, 3, 3] | 10 | False | 0.915176 | 0.999952 |
| 9 | [2, 2, 2, 2, 2, 2, 2, 2, 2] | 9 | False | 0.890036 | 0.999940 |
| 10 | [2, 2, 2, 2, 3, 3, 3, 3] | 8 | False | 0.913405 | 0.999955 |
| 11 | [2, 2, 2, 3, 3, 3, 3, 3, 3, 2] | 10 | True | 0.876941 | 0.999953 |
| 12 | [2, 2, 2, 2, 2, 2, 2, 3] | 8 | False | 0.909890 | 0.999960 |
| 13 | [2, 2, 2, 3, 3, 3, 3, 3, 3] | 9 | False | 0.907777 | 0.999964 |
| 14 | [2, 2, 2, 3, 2, 3, 3, 3, 3, 3] | 10 | False | 0.918990 | 0.999964 |
| 15 | [2, 2, 2, 3, 3] | 5 | False | 0.914602 | 0.999973 |
| 16 | [2, 2, 2, 2, 2, 2, 2, 2, 3, 3] | 10 | True | 0.908721 | 0.999970 |
| 17 | [2, 2, 3, 3, 3, 3, 3, 3, 3, 3] | 10 | False | 0.915399 | 0.999980 |
| 18 | [2, 2, 2, 3, 3, 3, 3, 3, 3] | 9 | False | 0.887765 | 0.999975 |
| 19 | [2, 2, 2, 2, 2, 3, 2, 3] | 8 | False | 0.912667 | 0.999981 |
| 20 | [2, 2, 2, 2, 3, 3, 3, 3, 3, 3] | 10 | True | 0.878191 | 0.999981 |

### n=4 y=0p7 FD per step

| step | inner its per pass | passes | capped | amp ratio | min p / p0 |
|---|---|---|---|---|---|
| 1 | [2, 2, 2, 3, 3, 5, 5, 7] | 8 | False | 0.914149 | 0.999891 |
| 2 | [2, 2, 2, 3, 3, 5, 6, 5, 5, 4] | 10 | True | 0.874838 | 0.999886 |
| 3 | [2, 2, 2, 2, 3, 3, 3, 3] | 8 | False | 0.909153 | 0.999904 |
| 4 | [2, 2, 2, 3, 3, 4, 5, 3, 3, 3] | 10 | True | 0.906423 | 0.999912 |
| 5 | [2, 2, 3, 3, 2, 3, 3, 7] | 8 | False | 0.919274 | 0.999914 |
| 6 | [2, 2, 2, 3, 5] | 5 | False | 0.914353 | 0.999935 |
| 7 | [2, 2, 2, 2, 2, 2, 2, 2, 2, 2] | 10 | True | 0.908650 | 0.999927 |
| 8 | [2, 2, 3, 3, 3, 3, 3, 4, 4, 4] | 10 | False | 0.915176 | 0.999952 |
| 9 | [2, 2, 2, 2, 2, 2, 2, 2, 2] | 9 | False | 0.890035 | 0.999940 |
| 10 | [2, 2, 2, 2, 3, 3, 5, 5, 5, 9] | 10 | False | 0.913405 | 0.999955 |
| 11 | [2, 2, 2, 3, 3, 3, 3, 3, 3, 1] | 10 | True | 0.876941 | 0.999953 |
| 12 | [2, 2, 2, 2, 2, 2, 3, 3] | 8 | False | 0.909891 | 0.999960 |
| 13 | [2, 2, 2, 3, 3, 3, 3, 3, 3] | 9 | False | 0.907777 | 0.999964 |
| 14 | [2, 2, 2, 3, 2, 2, 3, 6, 7, 10] | 10 | True | 0.918990 | 0.999964 |
| 15 | [2, 2, 2, 3, 5, 7] | 6 | False | 0.914601 | 0.999973 |
| 16 | [2, 2, 2, 2, 2, 2, 2, 2, 3, 3] | 10 | True | 0.908721 | 0.999970 |
| 17 | [2, 2, 3, 3, 3, 3, 5, 7, 12, 10] | 10 | False | 0.915399 | 0.999980 |
| 18 | [2, 2, 2, 2, 2, 2, 3, 2, 4] | 9 | False | 0.887765 | 0.999975 |
| 19 | [2, 2, 3, 2, 2, 2, 2, 3] | 8 | False | 0.912667 | 0.999981 |
| 20 | [2, 2, 3, 3, 3, 3, 3, 3, 3, 3] | 10 | True | 0.878191 | 0.999981 |

### n=4 y=1p5 EX per step

| step | inner its per pass | passes | capped | amp ratio | min p / p0 |
|---|---|---|---|---|---|
| 1 | [2, 2, 3, 3, 3, 3, 3, 3, 3, 3] | 10 | False | 0.848276 | 0.999910 |
| 2 | [2, 2, 2, 2, 3, 3, 3, 3, 3] | 9 | False | 0.886184 | 0.999913 |
| 3 | [2, 3, 3, 3, 3, 3, 3] | 7 | False | 0.869008 | 0.999919 |
| 4 | [3, 3, 3, 3, 3] | 5 | False | 0.764132 | 0.999936 |
| 5 | [3, 3, 3, 3, 3, 4] | 6 | False | 0.828925 | 0.999946 |
| 6 | [3, 3, 3, 3] | 4 | False | 0.723984 | 0.999963 |
| 7 | [3, 3, 4, 7] | 4 | False | 0.720456 | 0.999973 |
| 8 | [5, 6, 8] | 3 | False | 0.682333 | 0.999978 |
| 9 | [11, 12, 13] | 3 | False | 0.716207 | 0.999982 |
| 10 | [15, 17, 17] | 3 | False | 0.778697 | 0.999977 |
| 11 | [18, 20, 18, 18, 18, 19, 19] | 7 | False | 0.791616 | 0.999980 |
| 12 | [17, 19, 19, 20] | 4 | False | 0.807068 | 0.999984 |
| 13 | [17, 18, 17, 18, 20, 21] | 6 | False | 0.804116 | 0.999987 |
| 14 | [15, 18, 18, 17, 17] | 5 | False | 0.805410 | 0.999988 |
| 15 | [14, 15, 16, 15, 15, 15] | 6 | False | 0.817743 | 0.999990 |
| 16 | [13, 15, 15, 14, 15, 17, 18] | 7 | False | 0.827643 | 0.999990 |
| 17 | [12, 15] | 2 | False | 0.838825 | 0.999991 |
| 18 | [15, 16, 15, 15] | 4 | False | 0.841931 | 0.999991 |
| 19 | [14, 15] | 2 | False | 0.821530 | 0.999991 |
| 20 | [18, 19] | 2 | False | 1.310775 | 0.999988 |

### n=4 y=1p5 FD per step

| step | inner its per pass | passes | capped | amp ratio | min p / p0 |
|---|---|---|---|---|---|
| 1 | [2, 3, 3, 3, 3, 7, 17, 27, 22] | 9 | False | 0.848272 | 0.999910 |
| 2 | [2, 2, 4, 3, 10, 11, 11, 25, 24] | 9 | False | 0.886193 | 0.999913 |
| 3 | [2, 2, 2, 2, 2, 4, 6, 9, 8, 14] | 10 | True | 0.868786 | 0.999919 |
| 4 | [4, 5, 5, 5, 5, 5] | 6 | False | 0.777634 | 0.999937 |
| 5 | [4, 5, 4, 4, 4, 4, 5, 8, 8, 9] | 10 | True | 0.784408 | 0.999950 |
| 6 | [6, 6] | 2 | False | 1.069682 | 0.999949 |
| 7 | [5, 4, 4, 5, 5, 6, 6, 6, 5, 6] | 10 | True | 0.778470 | 0.999959 |
| 8 | [5, 6, 8, 8, 8, 8, 8, 8, 8, 9] | 10 | True | 0.798596 | 0.999968 |
| 9 | [5, 5, 8, 8, 8, 9, 9, 9, 10, 25] | 10 | True | 0.814085 | 0.999974 |
| 10 | [3, 4, 7, 7, 10, 15, 31, 39, 100] | 9 | True | 0.823844 | 0.999979 |
| 11 | [3, 2, 5, 9, 8, 16, 47, 100] | 8 | True | 0.828847 | 0.999983 |
| 12 | [4, 5, 7, 7, 10, 15, 37, 100, 100] | 9 | True | 0.830305 | 0.999986 |
| 13 | [4, 5, 4, 8, 10, 12, 22, 32, 33, 35] | 10 | False | 0.829702 | 0.999989 |
| 14 | [4, 5, 5, 8, 12, 15, 32, 31, 32] | 9 | False | 0.828129 | 0.999991 |
| 15 | [4, 5, 8, 13, 18, 50, 38] | 7 | False | 0.827482 | 0.999993 |
| 16 | [4, 5, 5, 6, 8, 11, 30, 31, 38] | 9 | False | 0.830022 | 0.999995 |
| 17 | [4, 5, 5, 6, 7, 8, 14, 21, 33, 31] | 10 | False | 0.842596 | 0.999995 |
| 18 | [4, 4, 5, 6, 6, 9, 18, 23, 67] | 9 | False | 0.875890 | 0.999995 |
| 19 | [4, 4, 6, 8, 8, 10, 16, 15, 17, 17] | 10 | True | 0.887968 | 0.999995 |
| 20 | [4, 5, 5, 7, 6, 11, 15, 32] | 8 | False | 0.811804 | 0.999996 |

### n=4 y=3 EX per step

| step | inner its per pass | passes | capped | amp ratio | min p / p0 |
|---|---|---|---|---|---|
| 1 | [3, 3, 3, 3] | 4 | False | 0.611820 | 0.999944 |
| 2 | [3] | 1 | False | 13.078573 | 0.999232 |
| 3 | [3, 3, 3, 3, 3] | 5 | False | 0.299949 | 0.999814 |
| 4 | [3, 3, 3, 3, 3] | 5 | False | 0.685659 | 0.999874 |
| 5 | [4] | 1 | False | 3.896237 | 0.999053 |
| 6 | [3, 5, 15, 17] | 4 | False | 0.521009 | 0.999672 |
| 7 | [22, 27, 44] | 3 | False | 1.175847 | 0.999701 |
| 8 | [29, 33, 36, 39, 35, 35] | 6 | False | 0.927269 | 0.999678 |
| 9 | [53, 59, 59, 59, 55, 59, 59, 58, 57, 59] | 10 | True | 0.809809 | 0.999766 |
| 10 | [43, 55] | 2 | False | 1.520944 | 0.995438 |
| 11 | [46] | 1 | False | 6.022347 | 0.967420 |
| 12 | [45] | 1 | False | 2.806908 | 0.931249 |
| 13 | [48] | 1 | False | 7.024880 | 0.478536 |
| 14 | [] | 0 | False | 2.195083 | -0.122190 |

### n=4 y=3 FD per step

| step | inner its per pass | passes | capped | amp ratio | min p / p0 |
|---|---|---|---|---|---|
| 1 | [5, 7, 7, 3] | 4 | False | 0.646438 | 0.999936 |
| 2 | [6, 4, 4, 4, 6, 6, 7, 8, 8] | 9 | False | 0.735922 | 0.999969 |
| 3 | [12, 22, 28, 51] | 4 | False | 0.677349 | 0.999970 |
| 4 | [100] | 1 | True | 2.330265 | 0.999791 |
| 5 | [40] | 1 | False | 2.266284 | 0.999234 |
| 6 | [100] | 1 | True | 6.033166 | 0.976051 |
| 7 | [43, 57] | 2 | False | 5.160222 | 0.936366 |
| 8 | [28, 39] | 2 | False | 10.640911 | 0.614268 |
| 9 | [] | 0 | False | 2.431390 | -0.715483 |

## Part 4: conduction bump on a hot background (64^3)

build status: ok 

T_bg = 0.392556 (max T of the weak heater 64^3; its median T = 0.001), p = 0.0006 (median p), peak 4 T_bg, sigma 6 cells; kappa {'model': 'CUSTOM', 'value': 'lambda T: 0.216 * T**3'}

RK3 conduction-limited step h_cond = 3.23048e-08 (0.9 x 2.51/|lambda_max(J_G)|, lambda = -69927710.09351459), acoustic step h_ac = 0.0112662 (CFL 0.9); used h = 3.23048e-08

| M | z_L (heat eigenvalue x dt) | largest |z_N| |
|---|---|---|
| 20 | -45.332 +0.000i | 0.000 |
| 30 | -67.998 +0.000i | 0.000 |
| 50 | -113.330 +0.000i | 0.000 |
| 100 | -226.661 +0.000i | 0.001 |

| M | steps done | final err | max err ratio (steps 5-50) | capped | stalled | passes mean / max | max inner its | min rho | min p | min T | status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 50 | 5.705e-07 | 0.977 | 0 | 0 | 3.8 / 9 | 5 | 0.00064184 | 0.000308536 | 0.392556 | ok |
| 30 | 50 | 1.027e-06 | 0.978 | 0 | 0 | 4.0 / 10 | 5 | 0.00064184 | 0.000287548 | 0.392556 | ok |
| 50 | 50 | 1.979e-06 | 0.978 | 1 | 0 | 4.7 / 10 | 5 | 0.00064184 | 0.000263014 | 0.392556 | not_converged |
| 100 | 50 | 4.352e-06 | 0.979 | 2 | 0 | 5.0 / 10 | 7 | 0.00064184 | 0.000233476 | 0.392556 | not_converged |

### M = 20 per step

| step | err | ratio | RK3 ref err est | capped | stalled | passes | inner its | min rho | min p | min T |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.404e-04 | � | 1.4e-07 | False | False | 9 | [5, 5, 5, 5, 5, 4, 4, 4, 4] | 0.00064184 | 0.000495746 | 0.392556 |
| 2 | 3.635e-05 | 0.259 | 5.3e-08 | False | False | 8 | [5, 4, 4, 3, 3, 3, 3, 3] | 0.00064184 | 0.000473695 | 0.392556 |
| 3 | 1.653e-05 | 0.455 | 3.0e-08 | False | False | 7 | [5, 4, 3, 3, 3, 3, 3] | 0.00064184 | 0.000457262 | 0.392556 |
| 4 | 1.068e-05 | 0.646 | 2.1e-08 | False | False | 6 | [4, 4, 3, 3, 3, 3] | 0.00064184 | 0.000444183 | 0.392556 |
| 5 | 8.065e-06 | 0.755 | 1.5e-08 | False | False | 6 | [4, 3, 3, 3, 3, 3] | 0.00064184 | 0.000433342 | 0.392556 |
| 6 | 6.530e-06 | 0.810 | 1.2e-08 | False | False | 6 | [4, 3, 3, 3, 3, 3] | 0.00064184 | 0.0004241 | 0.392556 |
| 7 | 5.464e-06 | 0.837 | 9.8e-09 | False | False | 5 | [4, 4, 3, 3, 3] | 0.00064184 | 0.00041606 | 0.392556 |
| 8 | 4.758e-06 | 0.871 | 8.3e-09 | False | False | 5 | [4, 4, 3, 3, 3] | 0.00064184 | 0.000408953 | 0.392556 |
| 9 | 4.156e-06 | 0.874 | 7.1e-09 | False | False | 5 | [4, 4, 3, 3, 3] | 0.00064184 | 0.000402594 | 0.392556 |
| 10 | 3.725e-06 | 0.896 | 6.2e-09 | False | False | 5 | [4, 3, 3, 3, 3] | 0.00064184 | 0.000396846 | 0.392556 |
| 11 | 3.333e-06 | 0.895 | 5.6e-09 | False | False | 4 | [4, 3, 3, 3] | 0.00064184 | 0.000391606 | 0.392556 |
| 12 | 3.037e-06 | 0.911 | 5.0e-09 | False | False | 4 | [4, 3, 3, 3] | 0.00064184 | 0.000386796 | 0.392556 |
| 13 | 2.783e-06 | 0.916 | 4.5e-09 | False | False | 4 | [4, 3, 3, 3] | 0.00064184 | 0.000382353 | 0.392556 |
| 14 | 2.540e-06 | 0.913 | 4.1e-09 | False | False | 4 | [4, 3, 3, 3] | 0.00064184 | 0.000378229 | 0.392556 |
| 15 | 2.335e-06 | 0.919 | 3.8e-09 | False | False | 4 | [4, 3, 3, 3] | 0.00064184 | 0.000374383 | 0.392556 |
| 16 | 2.160e-06 | 0.925 | 3.5e-09 | False | False | 4 | [4, 3, 3, 3] | 0.00064184 | 0.000370781 | 0.392556 |
| 17 | 2.010e-06 | 0.931 | 3.2e-09 | False | False | 4 | [4, 3, 3, 3] | 0.00064184 | 0.000367396 | 0.392556 |
| 18 | 1.878e-06 | 0.934 | 3.0e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000364206 | 0.392556 |
| 19 | 1.760e-06 | 0.937 | 2.8e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000361189 | 0.392556 |
| 20 | 1.656e-06 | 0.941 | 2.6e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000358329 | 0.392556 |
| 21 | 1.564e-06 | 0.944 | 2.5e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000355612 | 0.392556 |
| 22 | 1.481e-06 | 0.947 | 2.3e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000353025 | 0.392556 |
| 23 | 1.406e-06 | 0.949 | 2.2e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000350557 | 0.392556 |
| 24 | 1.338e-06 | 0.952 | 2.1e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000348197 | 0.392556 |
| 25 | 1.277e-06 | 0.954 | 2.0e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000345938 | 0.392556 |
| 26 | 1.220e-06 | 0.956 | 1.9e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000343771 | 0.392556 |
| 27 | 1.169e-06 | 0.958 | 1.8e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000341691 | 0.392556 |
| 28 | 1.121e-06 | 0.959 | 1.8e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.00033969 | 0.392556 |
| 29 | 1.077e-06 | 0.961 | 1.7e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000337764 | 0.392556 |
| 30 | 1.037e-06 | 0.962 | 1.6e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000335907 | 0.392556 |
| 31 | 9.990e-07 | 0.964 | 1.6e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000334114 | 0.392556 |
| 32 | 9.639e-07 | 0.965 | 1.5e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000332383 | 0.392556 |
| 33 | 9.311e-07 | 0.966 | 1.5e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000330709 | 0.392556 |
| 34 | 9.006e-07 | 0.967 | 1.4e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000329088 | 0.392556 |
| 35 | 8.715e-07 | 0.968 | 1.4e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000327518 | 0.392556 |
| 36 | 8.422e-07 | 0.966 | 1.3e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000325996 | 0.392556 |
| 37 | 8.147e-07 | 0.967 | 1.3e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000324519 | 0.392556 |
| 38 | 7.888e-07 | 0.968 | 1.2e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000323084 | 0.392556 |
| 39 | 7.646e-07 | 0.969 | 1.2e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.00032169 | 0.392556 |
| 40 | 7.418e-07 | 0.970 | 1.2e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000320335 | 0.392556 |
| 41 | 7.202e-07 | 0.971 | 1.1e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000319016 | 0.392556 |
| 42 | 6.999e-07 | 0.972 | 1.1e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000317732 | 0.392556 |
| 43 | 6.806e-07 | 0.973 | 1.1e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000316482 | 0.392556 |
| 44 | 6.624e-07 | 0.973 | 1.0e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000315262 | 0.392556 |
| 45 | 6.451e-07 | 0.974 | 1.0e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000314073 | 0.392556 |
| 46 | 6.287e-07 | 0.975 | 9.8e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000312913 | 0.392556 |
| 47 | 6.131e-07 | 0.975 | 9.5e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.00031178 | 0.392556 |
| 48 | 5.982e-07 | 0.976 | 9.3e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000310674 | 0.392556 |
| 49 | 5.840e-07 | 0.976 | 9.1e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000309593 | 0.392556 |
| 50 | 5.705e-07 | 0.977 | 8.9e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000308536 | 0.392556 |

### M = 30 per step

| step | err | ratio | RK3 ref err est | capped | stalled | passes | inner its | min rho | min p | min T |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2.071e-04 | � | 8.3e-08 | False | False | 10 | [5, 5, 5, 5, 5, 5, 4, 4, 4, 4] | 0.00064184 | 0.000473953 | 0.392556 |
| 2 | 5.234e-05 | 0.253 | 3.1e-08 | False | False | 9 | [5, 4, 4, 3, 3, 3, 3, 3, 3] | 0.00064184 | 0.000450473 | 0.392556 |
| 3 | 2.666e-05 | 0.509 | 1.8e-08 | False | False | 8 | [5, 4, 3, 3, 3, 3, 2, 2] | 0.00064184 | 0.000433382 | 0.392556 |
| 4 | 1.803e-05 | 0.676 | 1.2e-08 | False | False | 7 | [5, 3, 3, 3, 2, 2, 2] | 0.00064184 | 0.000419972 | 0.392556 |
| 5 | 1.370e-05 | 0.760 | 9.0e-09 | False | False | 7 | [5, 3, 3, 3, 3, 3, 2] | 0.00064184 | 0.000408968 | 0.392556 |
| 6 | 1.120e-05 | 0.818 | 7.1e-09 | False | False | 6 | [4, 3, 3, 3, 2, 2] | 0.00064184 | 0.000399661 | 0.392556 |
| 7 | 9.498e-06 | 0.848 | 5.9e-09 | False | False | 6 | [4, 3, 3, 2, 2, 2] | 0.00064184 | 0.000391613 | 0.392556 |
| 8 | 8.250e-06 | 0.869 | 5.0e-09 | False | False | 6 | [4, 3, 3, 3, 2, 2] | 0.00064184 | 0.000384537 | 0.392556 |
| 9 | 7.303e-06 | 0.885 | 4.3e-09 | False | False | 5 | [4, 3, 3, 3, 2] | 0.00064184 | 0.000378233 | 0.392556 |
| 10 | 6.449e-06 | 0.883 | 3.8e-09 | False | False | 5 | [4, 3, 3, 2, 2] | 0.00064184 | 0.000372557 | 0.392556 |
| 11 | 5.784e-06 | 0.897 | 3.3e-09 | False | False | 5 | [4, 3, 3, 3, 3] | 0.00064184 | 0.0003674 | 0.392556 |
| 12 | 5.232e-06 | 0.905 | 3.0e-09 | False | False | 5 | [4, 3, 3, 3, 3] | 0.00064184 | 0.000362679 | 0.392556 |
| 13 | 4.770e-06 | 0.912 | 2.7e-09 | False | False | 4 | [4, 3, 3, 3] | 0.00064184 | 0.000358332 | 0.392556 |
| 14 | 4.380e-06 | 0.918 | 2.5e-09 | False | False | 4 | [4, 3, 3, 3] | 0.00064184 | 0.000354305 | 0.392556 |
| 15 | 4.050e-06 | 0.925 | 2.3e-09 | False | False | 4 | [4, 3, 3, 3] | 0.00064184 | 0.000350558 | 0.392556 |
| 16 | 3.764e-06 | 0.930 | 2.1e-09 | False | False | 4 | [4, 3, 3, 3] | 0.00064184 | 0.000347057 | 0.392556 |
| 17 | 3.516e-06 | 0.934 | 2.0e-09 | False | False | 4 | [4, 3, 3, 3] | 0.00064184 | 0.000343773 | 0.392556 |
| 18 | 3.296e-06 | 0.937 | 1.8e-09 | False | False | 4 | [4, 3, 3, 3] | 0.00064184 | 0.000340682 | 0.392556 |
| 19 | 3.102e-06 | 0.941 | 1.7e-09 | False | False | 4 | [4, 3, 3, 3] | 0.00064184 | 0.000337765 | 0.392556 |
| 20 | 2.928e-06 | 0.944 | 1.6e-09 | False | False | 4 | [3, 3, 3, 3] | 0.00064184 | 0.000335004 | 0.392556 |
| 21 | 2.774e-06 | 0.947 | 1.5e-09 | False | False | 4 | [3, 3, 3, 3] | 0.00064184 | 0.000332384 | 0.392556 |
| 22 | 2.634e-06 | 0.950 | 1.5e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000329893 | 0.392556 |
| 23 | 2.508e-06 | 0.952 | 1.4e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000327519 | 0.392556 |
| 24 | 2.385e-06 | 0.951 | 1.3e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000325252 | 0.392556 |
| 25 | 2.271e-06 | 0.952 | 1.3e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000323085 | 0.392556 |
| 26 | 2.167e-06 | 0.954 | 1.2e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000321009 | 0.392556 |
| 27 | 2.072e-06 | 0.956 | 1.1e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000319017 | 0.392556 |
| 28 | 1.985e-06 | 0.958 | 1.1e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000317104 | 0.392556 |
| 29 | 1.904e-06 | 0.960 | 1.0e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000315263 | 0.392556 |
| 30 | 1.830e-06 | 0.961 | 1.0e-09 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.00031349 | 0.392556 |
| 31 | 1.762e-06 | 0.962 | 9.7e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000311781 | 0.392556 |
| 32 | 1.698e-06 | 0.964 | 9.3e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000310131 | 0.392556 |
| 33 | 1.639e-06 | 0.965 | 9.0e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000308537 | 0.392556 |
| 34 | 1.583e-06 | 0.966 | 8.7e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000306995 | 0.392556 |
| 35 | 1.531e-06 | 0.967 | 8.4e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000305503 | 0.392556 |
| 36 | 1.483e-06 | 0.968 | 8.1e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000304057 | 0.392556 |
| 37 | 1.437e-06 | 0.969 | 7.9e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000302655 | 0.392556 |
| 38 | 1.394e-06 | 0.970 | 7.6e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000301294 | 0.392556 |
| 39 | 1.354e-06 | 0.971 | 7.4e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000299973 | 0.392556 |
| 40 | 1.316e-06 | 0.972 | 7.2e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000298689 | 0.392556 |
| 41 | 1.280e-06 | 0.973 | 7.0e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000297441 | 0.392556 |
| 42 | 1.246e-06 | 0.973 | 6.8e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000296226 | 0.392556 |
| 43 | 1.213e-06 | 0.974 | 6.6e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000295043 | 0.392556 |
| 44 | 1.183e-06 | 0.975 | 6.5e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000293891 | 0.392556 |
| 45 | 1.153e-06 | 0.975 | 6.3e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000292768 | 0.392556 |
| 46 | 1.126e-06 | 0.976 | 6.1e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000291673 | 0.392556 |
| 47 | 1.099e-06 | 0.976 | 6.0e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000290605 | 0.392556 |
| 48 | 1.074e-06 | 0.977 | 5.9e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000289562 | 0.392556 |
| 49 | 1.050e-06 | 0.978 | 5.7e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000288543 | 0.392556 |
| 50 | 1.027e-06 | 0.978 | 5.6e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000287548 | 0.392556 |

### M = 50 per step

| step | err | ratio | RK3 ref err est | capped | stalled | passes | inner its | min rho | min p | min T |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2.944e-04 | � | 4.0e-08 | True | False | 10 | [5, 5, 5, 5, 4, 4, 4, 4, 4, 4] | 0.00064184 | 0.000444815 | 0.392556 |
| 2 | 8.208e-05 | 0.279 | 1.6e-08 | False | False | 10 | [5, 4, 3, 3, 3, 3, 3, 3, 2, 2] | 0.00064184 | 0.000420134 | 0.392556 |
| 3 | 4.327e-05 | 0.527 | 9.0e-09 | False | False | 9 | [5, 3, 3, 3, 2, 2, 2, 2, 2] | 0.00064184 | 0.000402679 | 0.392556 |
| 4 | 3.083e-05 | 0.713 | 6.3e-09 | False | False | 8 | [5, 3, 3, 3, 2, 2, 2, 2] | 0.00064184 | 0.000389199 | 0.392556 |
| 5 | 2.500e-05 | 0.811 | 4.8e-09 | False | False | 7 | [4, 3, 2, 2, 2, 2, 2] | 0.00064184 | 0.00037826 | 0.392556 |
| 6 | 2.056e-05 | 0.823 | 3.8e-09 | False | False | 7 | [4, 3, 2, 2, 2, 2, 2] | 0.00064184 | 0.000369084 | 0.392556 |
| 7 | 1.744e-05 | 0.848 | 3.1e-09 | False | False | 7 | [4, 3, 2, 2, 2, 2, 2] | 0.00064184 | 0.000361205 | 0.392556 |
| 8 | 1.510e-05 | 0.866 | 2.6e-09 | False | False | 6 | [4, 3, 2, 2, 2, 2] | 0.00064184 | 0.000354315 | 0.392556 |
| 9 | 1.331e-05 | 0.881 | 2.3e-09 | False | False | 6 | [4, 3, 3, 2, 2, 2] | 0.00064184 | 0.000348207 | 0.392556 |
| 10 | 1.188e-05 | 0.892 | 2.0e-09 | False | False | 6 | [4, 3, 2, 2, 2, 2] | 0.00064184 | 0.000342729 | 0.392556 |
| 11 | 1.072e-05 | 0.903 | 1.8e-09 | False | False | 6 | [4, 3, 2, 2, 2, 2] | 0.00064184 | 0.00033777 | 0.392556 |
| 12 | 9.760e-06 | 0.910 | 1.6e-09 | False | False | 5 | [4, 3, 2, 2, 2] | 0.00064184 | 0.000333247 | 0.392556 |
| 13 | 8.957e-06 | 0.918 | 1.5e-09 | False | False | 5 | [4, 3, 2, 2, 2] | 0.00064184 | 0.000329093 | 0.392556 |
| 14 | 8.272e-06 | 0.924 | 1.4e-09 | False | False | 5 | [4, 3, 2, 2, 2] | 0.00064184 | 0.000325256 | 0.392556 |
| 15 | 7.627e-06 | 0.922 | 1.3e-09 | False | False | 5 | [4, 3, 2, 2, 2] | 0.00064184 | 0.000321694 | 0.392556 |
| 16 | 7.073e-06 | 0.927 | 1.2e-09 | False | False | 5 | [3, 3, 2, 2, 2] | 0.00064184 | 0.000318374 | 0.392556 |
| 17 | 6.593e-06 | 0.932 | 1.1e-09 | False | False | 5 | [4, 3, 2, 2, 2] | 0.00064184 | 0.000315265 | 0.392556 |
| 18 | 6.172e-06 | 0.936 | 1.0e-09 | False | False | 5 | [3, 3, 2, 2, 2] | 0.00064184 | 0.000312346 | 0.392556 |
| 19 | 5.801e-06 | 0.940 | 9.4e-10 | False | False | 5 | [3, 3, 2, 2, 2] | 0.00064184 | 0.000309596 | 0.392556 |
| 20 | 5.471e-06 | 0.943 | 8.9e-10 | False | False | 5 | [3, 3, 2, 2, 2] | 0.00064184 | 0.000306997 | 0.392556 |
| 21 | 5.177e-06 | 0.946 | 8.4e-10 | False | False | 4 | [3, 3, 2, 2] | 0.00064184 | 0.000304535 | 0.392556 |
| 22 | 4.912e-06 | 0.949 | 7.9e-10 | False | False | 4 | [3, 3, 2, 2] | 0.00064184 | 0.000302198 | 0.392556 |
| 23 | 4.672e-06 | 0.951 | 7.5e-10 | False | False | 4 | [3, 3, 2, 2] | 0.00064184 | 0.000299974 | 0.392556 |
| 24 | 4.455e-06 | 0.953 | 7.2e-10 | False | False | 4 | [3, 3, 2, 2] | 0.00064184 | 0.000297854 | 0.392556 |
| 25 | 4.257e-06 | 0.956 | 6.9e-10 | False | False | 4 | [3, 3, 2, 2] | 0.00064184 | 0.00029583 | 0.392556 |
| 26 | 4.076e-06 | 0.957 | 6.6e-10 | False | False | 4 | [3, 3, 2, 2] | 0.00064184 | 0.000293893 | 0.392556 |
| 27 | 3.909e-06 | 0.959 | 6.3e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000292036 | 0.392556 |
| 28 | 3.756e-06 | 0.961 | 6.0e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000290256 | 0.392556 |
| 29 | 3.614e-06 | 0.962 | 5.8e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000288544 | 0.392556 |
| 30 | 3.482e-06 | 0.964 | 5.6e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000286898 | 0.392556 |
| 31 | 3.360e-06 | 0.965 | 5.4e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000285312 | 0.392556 |
| 32 | 3.246e-06 | 0.966 | 5.2e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000283784 | 0.392556 |
| 33 | 3.140e-06 | 0.967 | 5.0e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000282308 | 0.392556 |
| 34 | 3.040e-06 | 0.968 | 4.9e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000280882 | 0.392556 |
| 35 | 2.947e-06 | 0.969 | 4.7e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000279503 | 0.392556 |
| 36 | 2.859e-06 | 0.970 | 4.6e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000278168 | 0.392556 |
| 37 | 2.776e-06 | 0.971 | 4.5e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000276874 | 0.392556 |
| 38 | 2.698e-06 | 0.972 | 4.3e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000275621 | 0.392556 |
| 39 | 2.622e-06 | 0.972 | 4.2e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000274404 | 0.392556 |
| 40 | 2.547e-06 | 0.971 | 4.1e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000273223 | 0.392556 |
| 41 | 2.476e-06 | 0.972 | 4.0e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000272075 | 0.392556 |
| 42 | 2.409e-06 | 0.973 | 3.9e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000270959 | 0.392556 |
| 43 | 2.345e-06 | 0.974 | 3.8e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000269874 | 0.392556 |
| 44 | 2.285e-06 | 0.974 | 3.7e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000268817 | 0.392556 |
| 45 | 2.227e-06 | 0.975 | 3.6e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000267788 | 0.392556 |
| 46 | 2.173e-06 | 0.975 | 3.5e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000266785 | 0.392556 |
| 47 | 2.121e-06 | 0.976 | 3.4e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000265807 | 0.392556 |
| 48 | 2.071e-06 | 0.977 | 3.3e-10 | False | False | 3 | [3, 3, 3] | 0.00064184 | 0.000264854 | 0.392556 |
| 49 | 2.024e-06 | 0.977 | 3.2e-10 | False | False | 3 | [3, 3, 2] | 0.00064184 | 0.000263923 | 0.392556 |
| 50 | 1.979e-06 | 0.978 | 3.2e-10 | False | False | 3 | [3, 3, 2] | 0.00064184 | 0.000263014 | 0.392556 |

### M = 100 per step

| step | err | ratio | RK3 ref err est | capped | stalled | passes | inner its | min rho | min p | min T |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 4.586e-04 | � | 1.6e-08 | True | False | 10 | [7, 7, 5, 5, 4, 4, 4, 4, 4, 4] | 0.00064184 | 0.000404037 | 0.392556 |
| 2 | 1.380e-04 | 0.301 | 6.3e-09 | True | False | 10 | [5, 4, 3, 2, 2, 2, 2, 2, 2, 2] | 0.00064184 | 0.000378593 | 0.392556 |
| 3 | 8.441e-05 | 0.612 | 3.8e-09 | False | False | 10 | [6, 4, 3, 3, 3, 2, 3, 2, 2, 2] | 0.00064184 | 0.000361346 | 0.392556 |
| 4 | 6.264e-05 | 0.742 | 2.6e-09 | False | False | 9 | [4, 3, 2, 2, 2, 2, 2, 2, 2] | 0.00064184 | 0.000348284 | 0.392556 |
| 5 | 5.064e-05 | 0.808 | 2.0e-09 | False | False | 8 | [4, 3, 3, 2, 2, 2, 2, 2] | 0.00064184 | 0.00033782 | 0.392556 |
| 6 | 4.245e-05 | 0.838 | 1.6e-09 | False | False | 7 | [3, 3, 2, 2, 2, 2, 2] | 0.00064184 | 0.000329127 | 0.392556 |
| 7 | 3.652e-05 | 0.860 | 1.4e-09 | False | False | 7 | [4, 3, 2, 2, 2, 2, 2] | 0.00064184 | 0.00032172 | 0.392556 |
| 8 | 3.157e-05 | 0.865 | 1.2e-09 | False | False | 7 | [3, 2, 2, 2, 2, 2, 2] | 0.00064184 | 0.000315285 | 0.392556 |
| 9 | 2.777e-05 | 0.880 | 1.0e-09 | False | False | 6 | [3, 3, 2, 2, 2, 2] | 0.00064184 | 0.000309611 | 0.392556 |
| 10 | 2.476e-05 | 0.892 | 8.9e-10 | False | False | 6 | [3, 2, 2, 2, 2, 2] | 0.00064184 | 0.000304548 | 0.392556 |
| 11 | 2.233e-05 | 0.902 | 7.9e-10 | False | False | 6 | [3, 2, 2, 2, 2, 2] | 0.00064184 | 0.000299985 | 0.392556 |
| 12 | 2.032e-05 | 0.910 | 7.2e-10 | False | False | 6 | [3, 2, 2, 2, 2, 2] | 0.00064184 | 0.000295839 | 0.392556 |
| 13 | 1.864e-05 | 0.917 | 6.6e-10 | False | False | 6 | [3, 2, 2, 2, 2, 2] | 0.00064184 | 0.000292045 | 0.392556 |
| 14 | 1.721e-05 | 0.923 | 6.0e-10 | False | False | 5 | [3, 3, 2, 2, 2] | 0.00064184 | 0.000288551 | 0.392556 |
| 15 | 1.598e-05 | 0.929 | 5.6e-10 | False | False | 5 | [3, 2, 2, 2, 2] | 0.00064184 | 0.000285319 | 0.392556 |
| 16 | 1.492e-05 | 0.933 | 5.2e-10 | False | False | 5 | [3, 2, 2, 2, 2] | 0.00064184 | 0.000282313 | 0.392556 |
| 17 | 1.399e-05 | 0.938 | 4.9e-10 | False | False | 5 | [3, 2, 2, 2, 2] | 0.00064184 | 0.000279508 | 0.392556 |
| 18 | 1.317e-05 | 0.941 | 4.6e-10 | False | False | 5 | [3, 2, 2, 2, 2] | 0.00064184 | 0.000276879 | 0.392556 |
| 19 | 1.244e-05 | 0.945 | 4.3e-10 | False | False | 5 | [3, 2, 2, 2, 2] | 0.00064184 | 0.000274408 | 0.392556 |
| 20 | 1.175e-05 | 0.945 | 4.1e-10 | False | False | 5 | [3, 2, 2, 2, 2] | 0.00064184 | 0.000272079 | 0.392556 |
| 21 | 1.112e-05 | 0.946 | 3.9e-10 | False | False | 5 | [3, 2, 2, 2, 2] | 0.00064184 | 0.000269877 | 0.392556 |
| 22 | 1.055e-05 | 0.949 | 3.7e-10 | False | False | 5 | [3, 2, 2, 2, 2] | 0.00064184 | 0.000267791 | 0.392556 |
| 23 | 1.004e-05 | 0.951 | 3.5e-10 | False | False | 5 | [3, 2, 2, 2, 2] | 0.00064184 | 0.00026581 | 0.392556 |
| 24 | 9.573e-06 | 0.954 | 3.3e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000263925 | 0.392556 |
| 25 | 9.149e-06 | 0.956 | 3.2e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000262128 | 0.392556 |
| 26 | 8.760e-06 | 0.958 | 3.0e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000260412 | 0.392556 |
| 27 | 8.404e-06 | 0.959 | 2.9e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.00025877 | 0.392556 |
| 28 | 8.075e-06 | 0.961 | 2.8e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000257198 | 0.392556 |
| 29 | 7.771e-06 | 0.962 | 2.7e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000255689 | 0.392556 |
| 30 | 7.489e-06 | 0.964 | 2.6e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.00025424 | 0.392556 |
| 31 | 7.227e-06 | 0.965 | 2.5e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000252846 | 0.392556 |
| 32 | 6.983e-06 | 0.966 | 2.4e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000251504 | 0.392556 |
| 33 | 6.755e-06 | 0.967 | 2.3e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000250211 | 0.392556 |
| 34 | 6.541e-06 | 0.968 | 2.3e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000248963 | 0.392556 |
| 35 | 6.341e-06 | 0.969 | 2.2e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000247757 | 0.392556 |
| 36 | 6.152e-06 | 0.970 | 2.1e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000246592 | 0.392556 |
| 37 | 5.975e-06 | 0.971 | 2.1e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000245465 | 0.392556 |
| 38 | 5.808e-06 | 0.972 | 2.0e-10 | False | False | 4 | [3, 2, 2, 2] | 0.00064184 | 0.000244373 | 0.392556 |
| 39 | 5.650e-06 | 0.973 | 2.0e-10 | False | False | 4 | [3, 2, 2, 2] | 0.000641841 | 0.000243315 | 0.392556 |
| 40 | 5.500e-06 | 0.974 | 1.9e-10 | False | False | 4 | [3, 2, 2, 2] | 0.000641841 | 0.000242289 | 0.392556 |
| 41 | 5.358e-06 | 0.974 | 1.9e-10 | False | False | 4 | [3, 2, 2, 2] | 0.000641841 | 0.000241294 | 0.392556 |
| 42 | 5.224e-06 | 0.975 | 1.8e-10 | False | False | 4 | [3, 2, 2, 2] | 0.000641841 | 0.000240327 | 0.392556 |
| 43 | 5.096e-06 | 0.976 | 1.8e-10 | False | False | 4 | [3, 2, 2, 2] | 0.000641841 | 0.000239388 | 0.392556 |
| 44 | 4.974e-06 | 0.976 | 1.7e-10 | False | False | 4 | [3, 2, 2, 2] | 0.000641841 | 0.000238474 | 0.392556 |
| 45 | 4.858e-06 | 0.977 | 1.7e-10 | False | False | 4 | [3, 2, 2, 2] | 0.000641841 | 0.000237586 | 0.392556 |
| 46 | 4.747e-06 | 0.977 | 1.6e-10 | False | False | 4 | [3, 2, 2, 2] | 0.000641841 | 0.000236721 | 0.392556 |
| 47 | 4.642e-06 | 0.978 | 1.6e-10 | False | False | 3 | [3, 3, 3] | 0.000641841 | 0.000235878 | 0.392556 |
| 48 | 4.541e-06 | 0.978 | 1.6e-10 | False | False | 3 | [3, 3, 2] | 0.000641841 | 0.000235057 | 0.392556 |
| 49 | 4.444e-06 | 0.979 | 1.5e-10 | False | False | 3 | [3, 3, 2] | 0.000641841 | 0.000234257 | 0.392556 |
| 50 | 4.352e-06 | 0.979 | 1.5e-10 | False | False | 3 | [3, 3, 3] | 0.000641841 | 0.000233476 | 0.392556 |

