# L1: continuous positivity limiter, laptop replay probe (report)

Spec: `spec/L1_spec.md`. Filed as v1 (16:10), now v1.1 (18:55; renamed references only, no test changed). The study ran on 2026-10-12, laptop only (CPU JAX 0.11.2, float64, JAX-Fluids 819edcd). No GPU job, no cluster job, nothing in E31/E33 touched. Costs are not reported (replay harness).

## Recommendation (spec §5 reading rule)

**No (δ, S) qualifies.** On all three replays, every continuous arm (C² at δ = 0.05 / 0.1 / 0.2, and C¹ at δ = 0.1) is accepted by E1 with a monotone residual, and θ = 0 equals the hard limiter's limited set on every f call. Every arm fails the one-step criterion: the change of f moves one Δt by **6.7–94 × e_est** against the required ≤ 0.1 × e_est. FD consistency at the random-direction level (worst kept/update direction ≤ 10 × random, at the chord point u_n) also fails on both weak-heater replays for δ ≤ 0.1 and for C¹. Only C², δ = 0.2 passes it (5–8 ×), and that arm has the largest f change. The smallest f change is C², δ = 0.05 (6.7 / 22 / 47 × e_est): it is not "within the step error" either. The continuous limiter is **not a candidate for the final set-up as specified**.

## Verdict per replay (one line each)

- **Blast 64³, 1× (step 12).** Base reproduces the recorded cycle (1, 0.3024, 0.3042; CPU vs GPU agree to 1.6e-11). Frozen mask reproduces E.14 (E1 at pass 4, unfrozen check 1.963 %), but the accepted state's residual under the true f is **0.302 ‖G⁰‖**. All continuous arms are accepted by E1 at pass 2, monotone. The f change is 2.0–4.1 %, i.e. 6.7–27 × e_est.
- **Weak heater 128³, 20× (step 122).** Base reproduces O2-31 (1, 2.048e-2, 2.046e-2; agreement 1e-7). Frozen reproduces O2-34 (E1 at pass 4, 5.45e-4 / 5.42e-4, unfrozen check 0.5744 %), but its accepted state's true-f residual is **2.05e-2 ‖G⁰‖**, the cycle floor itself. Continuous arms: E1 at pass 3, monotone. The f change is 22–52 × e_est, and the FD kept/update errors are 7–22 × random.
- **Weak heater 128³, 10× (step 198).** Base reproduces O2-31 (0.4348, 0.4341). Frozen fails, reproducing E.13 (floor 0.434). Continuous arms: E1 at pass 2–3, monotone. The f change is 47–94 × e_est, the FD kept/update errors are 5–63 × random, and the accepted states' residual under the hard f is 1.35–1.63 ‖G⁰‖.

## What the numbers say (consistency checked before the verdict)

1. **The mechanism is confirmed, and the continuous f removes it.** With a continuous f no arm cycles: contraction falls to 0.003–0.08 per pass, against 0.999–1.01 for base. The hard-limited count stays fixed across the iterates of every continuous arm (no switch crossing), and the GCRO claimed and true linear residuals agree (e.g. x20 C², δ = 0.1: 5.2e-4 / 5.2e-4; 8.1e-3 / 8.1e-3).
2. **The price is the size of the change of f, not smoothness.** The band 0 < m < δ holds about 100–5600 face sides on top of the 3550–14 520 hard-limited ones. Σ(1−θ) rises by about 50–2600 first-order equivalents, and inside the one-cell band f changes by 2–17 % of max|f|. ‖f_cont − f_hard‖/‖f_hard‖ = 2.0–4.5 %. Over one Δt this is 3.8e-6–1.1e-4 in the scheme norm, against e_est = 8.2e-8 (x10), 2.9e-7 (x20) and 4.2e-6 (blast). **Consistency:** the RK3 h/4 difference agrees with its independent first-order prediction Δt‖f_cont(u_n) − f_hard(u_n)‖ within a factor 0.49–1.00 in every cell. The accepted continuous states' residuals under the hard f (0.10–1.6 ‖G⁰‖) are of the size this f change predicts (at x10 the one-step change, 4–8e-6, exceeds the step's whole G⁰ = 2.0e-6). No contradiction was found.
3. **The frozen-mask candidate solves the wrong step.** The frozen-mask accepted states keep the full cycle floor under the true f (0.302, 2.05e-2, 0.434 ‖G⁰‖). The ledger's 0.57 % / 1.96 % "unfrozen check" is a relative difference of f, and it hides a true residual 20–300 × above the guard c.
4. **FD products of the continuous f are consistent (error ∝ ε: ε/10 gives 4.6–10 × smaller everywhere) but larger along Newton/Krylov directions.** Those directions concentrate on the band faces, where θ has curvature ~S″/δ². The error rises as δ falls (x10: 63 × random at δ = 0.05, 19 × at 0.1, 5 × at 0.2).

## Deviations, incidents, items not run

- **Bit-for-bit vs CPU.** The recorded cycles ran on an L40S. A CPU replay cannot match GPU bits, so "base bit-identical" is shown as follows. (a) The switch's hard mode is the production f, bitwise (o1_frozen selftest: off / capture / apply all bitwise on the same CPU), and the re-evaluated f-history matches the stored GPU one to 9e-16 (q to 1.4e-9). (b) The recorded ‖G‖ histories, clauses, passes and ±48-face toggles are reproduced (max relative difference 1.6e-11 blast, 1.1e-7 x20, 4.7e-10 x10).
- **Blast history** was never saved on ORCD. It was regenerated on the laptop by marching the recorded E30 cell (11 steps). Steps 1–12 match the recorded VAR base in passes and clauses, with G within 2e-6.
- **Replay design (found during the run, logged).** The saved histories carry hard-f values (f_{n−2}, f_{n−1}, f_n and the slope memory q). A continuous arm must re-evaluate them with its own f on the same states; otherwise every chord product mixes two f's (first attempt: GCRO true/claimed 107 / 2e-3, quarantined). The control arm "hard f, history re-evaluated" reproduces base on all three replays.
- **Configuration vs E31 Table 1.** The replays use the recorded configurations: floor band on (blast and heater), running weights on the heater, pe_pfloor + T-form 6c + chord rebuilt on the blast, stall2g only inside the frozen arm. These are not Table 1 (no band, stall2g everywhere), which is what reproducing the recorded cycles requires. The frozen arm is the recorded s2gfz (stall2g + freeze, two changes vs base, as recorded).
- **Spec reading:** the "blast accepted at pass 4, 0.57 %" in §3 combines O2-34 (weak heater: pass 4, 0.57 %) with E.14 (blast: pass 4, 1.96 %). Each replay is compared with its own record; both are reproduced.
- **Margin adaptation (Step 0).** It is per face side (the hard limiter's unit), shifted by the hard thresholds 1e-12 / 1e-10, so that θ = 0 is exactly the hard mask (up to the tie m = 0).
- **FD rows for the frozen arm at u_n** (10^3–10^4) are not a property of f. They are (f_frozen(u_n + εv) − f_true(u_n))/ε, the same two-f mixture the frozen arm's chord products carry after the freeze. They are listed, but not judged.
- **Not run (information item):** the reference shift, i.e. the two RK3 h/4 runs continued to the weak-heater window end. On CPU it costs about 4.7 h per run at 20× (1120 substeps × 3 f × ~4 s), about 9 h for the pair. It would have held the laptop while L-A1 waits on L1, and the verdict does not depend on it (the one-step criterion already fails by 22–94 ×). It is ready to run: `python l1_rep.py rk3end x20 base` and `... rk3end x20 c2_005` (from `code/`).
- **E31 note:** E31's blast now also runs WENO5-Z (K family). That arm is outside this spec; all L1 replays use the linear upwind-5 f (E26 LinState) of the recorded cycles.
- **Incidents** (docs/INCIDENT_LOG.md + LOG.md): the 128³ OOM, and a queue that kept running after the harness stop. Fixed by synchronous CPU dispatch, scalar-only stats, and a queue that records its PIDs.
- **Not listed by the spec but recorded:** a second hard switch exists, the NASA flux limiter. Its sum was 0 at every f call of every arm.

## Files

- Tables (generated, full): `results/tables_L1.md`; machine summary `results/summary_L1.json`; figure `results/fig_residual_history.png` (‖G_k‖/‖G⁰‖ per pass, all arms).
- Per-run records: `results/runs/<job>/result.json` + `log.txt`. Machine checks: `results/checks/pure.json`, `results/checks/state_{B12,x20,x10}.json` (all PASS).
- Code: `code/l1_common.py` (bootstrap + switchable limiter), `code/l1_rep.py` (save / rep / rk3), `code/l1_checks.py`, `code/l1_tables.py`, `code/l1_plots.py`, `code/l1_fetch.sh`, `code/l1_queue2.sh`.

## Data cleanup (coordinator policy as amended: L-A2 spec §0)

Kept: the three stall-replay histories (`data/pool/E27/O2/stall/hist_Q1a_128_x20_j122.npz`, `..._x10_j198.npz` and their `.json`; `data/scratch/hist_B2_64_x1_j12.npz` + `.json`); the E30 blast reference states (`data/pool/E30/ref/B2_64/h4_00000{1,2,5}.npy`, `h4_000010.npy`); the one-step RK3 h/4 reference states (`data/scratch/rk3_*.npy`, 15 files, 0.88 GB); the state folders the contexts load (`data/exp/`, 0.19 GB); every result JSON, log, check file and table; the quarantined cells (small JSON and logs, evidence of the incidents).

To be deleted (scratch arrays inside `experiments/L1_continuous_limiter/` only, nothing on ORCD):
- `data/scratch/iters_<replay>_<arm>.npz`: 21 files, 4 676 669 022 bytes (the Newton iterates saved for the identity checks; the checks are recorded in `results/checks/`).
- `data/scratch/f_un_<replay>_<arm>.npy`: 15 files, 891 291 520 bytes (f(u_n) per arm, used once for the cross-check column of table E, whose values are in `results/summary_L1.json`).

Free disk and RAM before and after: see the last section.

---

# L1 Step 0: the positivity limiter as coded

Source: JAX-Fluids 0.2.1 at commit 819edcd (the ORCD install; laptop copy `u1reg/stock/src`, byte-equal to `git archive 819edcd` up to CRLF). The residual is built by `cost_step_count_run_stats/code/e2_wrapper.py` with the lane's numerical setup. Its `positivity` block is kept ("limiters on"). The setup is the same for both states:

```
convective: GODUNOV, HLLC, signal speed EINFELDT, reconstruction_variable CHAR-PRIMITIVE,
            stencil WENO5-Z in the file -> replaced by UPWIND5 (d = 1/10, 6/10, 3/10; E17 make_upwind5, E26 LinState)
positivity: is_interpolation_limiter = true, limit_velocity = false, flux_limiter = "NASA", flux_partition = UNIFORM
precision:  double -> interpolation-limiter eps = (density 1e-12, pressure 1e-10, volume fraction 1e-12)
```

**Where it acts.** `HighOrderGodunov.compute_flux_xi` reconstructs first. The characteristic variables are formed from the cell primitives over the stencil window, reconstructed with UPWIND5, and transformed back. This gives the primitive face states $W^L_h$ (j = 0) and $W^R_h$ (j = 1) at every face along the axis. Next, `PositivityLimiterInterpolation.limit_interpolation_xi` runs once for j = 0 and once for j = 1, so each side of a face is tested and limited **independently**. Only then does the HLLC solver see the face states.

**The test (SINGLE-PHASE branch), per face side j:**
1. Density mask: `mask = rho_h < eps.density` ($10^{-12}$, strict, absolute; not $\le 0$). On masked sides, ρ **and** p are replaced by the first-order value (`limit_ids = [ρ, p]`, because `limit_velocity` is false). The velocity keeps its high-order value.
2. Pressure mask, evaluated on the result of step 1: `mask = p + p_b < eps.pressure` ($10^{-10}$; $p_b = 0$ for this ideal gas). Masked sides again get first-order ρ and p. A side already limited in step 1 has the positive cell value of p, so it is never counted twice. This is the "second, pressure-only mask": it is sequential and on the same side. O2-31 recorded 0 firings of it at the weak-heater replays.
3. Counter = number of masked sides (density mask + pressure mask), summed over L and R and over the three axes. This is the "limited faces" number in the ledgers (3648 / 3696 blast; 14 328 / 14 376 and 14 520 / 14 472 weak heater).

**The fallback.** `first_order_stencil = WENO1`: the j = 0 side takes the left cell's primitive value and the j = 1 side takes the right cell's. These are cell values of the primitives, not characteristic values.

**Equivalent mask.** A side is hard-limited iff $\rho_h<\varepsilon_\rho$ or $p_h+p_b<\varepsilon_p$. Its face state is then $(\rho_1,\mathbf u_h,p_1)$; otherwise it stays $(\rho_h,\mathbf u_h,p_h)$.

**A second hard switch exists outside the interpolation limiter: the NASA flux limiter** (`limiter_flux.py`, Wong et al. 2021). It is a binary switch between the high-order flux and the first-order (WENO1 + HLLC) flux, based on a pseudo-integration with $\Delta t = h_{RK3}$ fixed at `set_point`. Its counter, Σ(1 − θ_flux), is the second number returned by E17's `make_counted`. It was **0** at every recorded state of the blast march (limlog arm) and of the weak-heater replays (O2-31 `lim_count[1]`). L1 re-records it at every f call of every arm. It is not changed by L1.

**What the continuous version reduces to (adaptation of spec §2).** The unit is the face side, as in the hard limiter. The margin is shifted by the hard thresholds:
$$m=\min\Big(\frac{\rho_h-\varepsilon_\rho}{\rho_1},\ \frac{p_h+p_b-\varepsilon_p}{p_1+p_b}\Big)$$
Then $\theta=S(\mathrm{clip}(m/\delta,0,1))$ and $(\rho,p)_{\rm face}=\theta(\rho,p)_h+(1-\theta)(\rho,p)_1$; the velocity is untouched (as hard). With this margin, $m<0$ holds exactly when the hard mask fires; IEEE subtraction preserves the sign, and the only exception is the tie $m=0$, where the hard limiter does not fire and θ = 0. On those sides θ = 0 gives the hard face state bitwise ($0\cdot q_h+1\cdot q_1$, the same expression as `apply_limiter`). Where $m\ge\delta$, θ = 1 exactly ($S(1)=1$ in IEEE for both S) and the face state is $q_h$ bitwise. The min over L and R in spec §2 is applied per side instead: the hard limiter treats L and R independently, so a joint min would also blend the untested side where the hard limiter fires on one side only.

Implementation: a class-level switch on `PositivityLimiterInterpolation.limit_interpolation_xi` (`code/l1_common.py`). Mode "hard" calls the original function object, so the f is the production f bitwise. Mode "cont" is the formula above. The mode is read at trace time, and each arm is a fresh process.

**One caveat on smoothness (recorded, not changed).** $m=\min(m_\rho,m_p)$ has a kink where $m_\rho=m_p$. Inside the blend band, θ is $C^2$ only away from that set. At these replays the pressure mask never fires, so in the band $m=m_\rho$ wherever $m_p\ge\delta$; the per-arm records show whether any band face has $m_p<\delta$.

---

# Tables per replay

## blast 64^3, 1x (dt = 4.334e-3), step 12

**A. Pass history** (true ||G_k||/||G0||; d_k = update norm; contraction = ||G_k||/||G_{k-1}||; clause that ends the step)

| arm | accepted | clause | passes | ||G_k||/||G0|| | d_k | contraction | inner its | f (step) | monotone | recorded (GPU) max rel. diff |
|---|---|---|---|---|---|---|---|---|---|---|
| base (hard limiter) | **no** | FAIL_floor_gt_1e-3 | 2 | 1, 0.3024, 0.3042 | 9.26e-05, 2.81e-05 | 0.302, 1.01 | [2, 2] | 14 | no | 1.6e-11 |
| control: hard, history f re-evaluated | **no** | FAIL_floor_gt_1e-3 | 2 | 1, 0.3024, 0.3042 | 9.26e-05, 2.81e-05 | 0.302, 1.01 | [2, 2] | 14 | no | — |
| frozen mask (s2gfz) | yes | E1 | 4 | 1, 0.3024, 0.3042, 0.0002372, 3.991e-07 | 9.26e-05, 2.81e-05, 2.81e-05, 2.18e-08 | 0.302, 1.01, 0.00078, 0.00168 | [2, 2, 2, 2] | 26 | no | 3.0e-05 |
| C2, delta 0.05 | yes | E1 | 2 | 1, 0.003747, 3.891e-05 | 7.97e-05, 2.98e-07 | 0.00375, 0.0104 | [2, 3] | 16 | yes | — |
| C2, delta 0.1 | yes | E1 | 2 | 1, 0.01287, 0.0004142 | 7.14e-05, 9.31e-07 | 0.0129, 0.0322 | [3, 2] | 16 | yes | — |
| C2, delta 0.2 | yes | E1 | 2 | 1, 0.01368, 6.665e-05 | 6.11e-05, 8.33e-07 | 0.0137, 0.00487 | [3, 2] | 16 | yes | — |
| C1, delta 0.1 | yes | E1 | 2 | 1, 0.007355, 0.000138 | 6.75e-05, 5.03e-07 | 0.00736, 0.0188 | [3, 2] | 16 | yes | — |

**B. Limiter per f call** (min–max over the step's f calls; theta_lt1 = sides with theta < 1; n_hard = sides with m < 0, the hard limiter's decision on the same state; flux = NASA flux-limiter sum)

| arm | f calls | n(theta<1) | sum(1-theta) | n(theta=0) | n_hard | theta=0 == hard on every call | flux | hard instrument at iterates: count (new / released) |
|---|---|---|---|---|---|---|---|---|
| base (hard limiter) | 18 | 3648–3696 | 3648.0–3696.0 | 3648–3696 | 3648–3696 | yes | 0 | 3696 (None/None); 3648 (0/48); 3696 (48/0) |
| control: hard, history f re-evaluated | 18 | 3648–3696 | 3648.0–3696.0 | 3648–3696 | 3648–3696 | yes | 0 | 3696 (None/None); 3648 (0/48); 3696 (48/0) |
| frozen mask (s2gfz) | — | — | — | — | — | — | — | 3696 (None/None); 3648 (0/48); 3696 (48/0); 3648 (0/48); 3648 (0/0) |
| C2, delta 0.05 | 20 | 3744–3792 | 3743.9–3744.0 | 3648–3696 | 3648–3696 | yes | 0 | 3696 (None/None); 3648 (0/48); 3648 (0/0) |
| C2, delta 0.1 | 20 | 4104–4104 | 3814.1–3825.3 | 3600–3696 | 3600–3696 | yes | 0 | 3696 (None/None); 3600 (0/96); 3600 (0/0) |
| C2, delta 0.2 | 20 | 4608–4608 | 4095.5–4103.2 | 3552–3648 | 3552–3648 | yes | 0 | 3648 (None/None); 3552 (0/96); 3552 (0/0) |
| C1, delta 0.1 | 20 | 4104–4104 | 3826.3–3836.6 | 3600–3696 | 3600–3696 | yes | 0 | 3696 (None/None); 3600 (0/96); 3600 (0/0) |

**C. Identity checks on the same states** (u_n and the base arm's iterates; per face side: far = m >= delta, neg = m < 0; mismatches vs the hard limiter's face state, bitwise; xor = theta=0 set vs hard set; max|f_cont - f_hard| outside / inside the one-cell band around theta < 1 sides)

| arm | state | mism far | mism neg | n theta=0 | n hard | xor | n theta<1 | outside band | inside band / max|f| | pass |
|---|---|---|---|---|---|---|---|---|---|---|
| C2, delta 0.05 | u_n | 0 | 0 | 3552 | 3552 | 0 | 3888 | 0.0e+00 | 1.03e-01 | yes |
| C2, delta 0.05 | it0 | 0 | 0 | 3696 | 3696 | 0 | 3792 | 0.0e+00 | 2.02e-02 | yes |
| C2, delta 0.05 | it1 | 0 | 0 | 3648 | 3648 | 0 | 3744 | 0.0e+00 | 1.54e-01 | yes |
| C2, delta 0.05 | it2 | 0 | 0 | 3696 | 3696 | 0 | 3744 | 0.0e+00 | 2.01e-02 | yes |
| C2, delta 0.1 | u_n | 0 | 0 | 3552 | 3552 | 0 | 4056 | 0.0e+00 | 1.58e-01 | yes |
| C2, delta 0.1 | it0 | 0 | 0 | 3696 | 3696 | 0 | 4104 | 0.0e+00 | 3.61e-02 | yes |
| C2, delta 0.1 | it1 | 0 | 0 | 3648 | 3648 | 0 | 4104 | 0.0e+00 | 1.54e-01 | yes |
| C2, delta 0.1 | it2 | 0 | 0 | 3696 | 3696 | 0 | 4104 | 0.0e+00 | 3.34e-02 | yes |
| C2, delta 0.2 | u_n | 0 | 0 | 3552 | 3552 | 0 | 4752 | 0.0e+00 | 1.69e-01 | yes |
| C2, delta 0.2 | it0 | 0 | 0 | 3696 | 3696 | 0 | 4608 | 0.0e+00 | 1.19e-01 | yes |
| C2, delta 0.2 | it1 | 0 | 0 | 3648 | 3648 | 0 | 4608 | 0.0e+00 | 1.54e-01 | yes |
| C2, delta 0.2 | it2 | 0 | 0 | 3696 | 3696 | 0 | 4608 | 0.0e+00 | 1.22e-01 | yes |
| C1, delta 0.1 | u_n | 0 | 0 | 3552 | 3552 | 0 | 4056 | 0.0e+00 | 1.51e-01 | yes |
| C1, delta 0.1 | it0 | 0 | 0 | 3696 | 3696 | 0 | 4104 | 0.0e+00 | 3.58e-02 | yes |
| C1, delta 0.1 | it1 | 0 | 0 | 3648 | 3648 | 0 | 4104 | 0.0e+00 | 1.54e-01 | yes |
| C1, delta 0.1 | it2 | 0 | 0 | 3696 | 3696 | 0 | 4104 | 0.0e+00 | 3.49e-02 | yes |

**D. FD products and the final state** (fdacc2: one-sided product at EPS_C vs the 4th-order central reference at EPS_C, arm's f, at the step's final state; ratio = worst of kept/update over random; true residual = ||G(u_final)|| with the HARD-limiter f; ||f_hard - f_arm|| / ||f_hard|| at u_final)

| arm | kept first | kept last | random | last Newton update | ratio | ref self-check (rand) | true residual / ||G0|| (hard f) | own residual / ||G0|| | f_hard vs f_arm |
|---|---|---|---|---|---|---|---|---|---|
| base (hard limiter) @ u_n | 3.77e-06 | 2.25e-06 | 1.24e-06 | 3.68e-06 | 3.04 (eps/10 scaling >= 2.0) | 6.4e-06 | 3.042e-01 | 3.042e-01 | 0.000e+00 |
| base (hard limiter) @ u_final | 2.51e-06 | 1.74e-06 | 1.21e-06 | 2.47e-06 | 2.06 (eps/10 scaling >= 2.0) | 6.3e-06 | 3.042e-01 | 3.042e-01 | 0.000e+00 |
| control: hard, history f re-evaluated @ u_n | 3.77e-06 | 2.25e-06 | 1.24e-06 | 3.68e-06 | 3.04 (eps/10 scaling >= 2.0) | 6.4e-06 | 3.042e-01 | 3.042e-01 | 0.000e+00 |
| control: hard, history f re-evaluated @ u_final | 2.51e-06 | 1.74e-06 | 1.21e-06 | 2.47e-06 | 2.06 (eps/10 scaling >= 2.0) | 6.3e-06 | 3.042e-01 | 3.042e-01 | 0.000e+00 |
| frozen mask (s2gfz) @ u_n | 1.15e+04 | 1.61e+04 | 7.64e+03 | 1.13e+04 | 2.11 (eps/10 scaling >= 0.1) | 6.4e-06 | 3.023e-01 | 3.991e-07 | 1.963e-02 |
| frozen mask (s2gfz) @ u_final | 2.25e-06 | 1.10e-06 | 1.22e-06 | 2.16e-06 | 1.85 (eps/10 scaling >= 2.0) | 6.3e-06 | 3.023e-01 | 3.991e-07 | 1.963e-02 |
| C2, delta 0.05 @ u_n | 1.44e-05 | 1.09e-05 | 2.30e-05 | 1.44e-05 | 0.63 (eps/10 scaling >= 9.7) | 6.1e-06 | 3.554e-01 | 3.891e-05 | 2.008e-02 |
| C2, delta 0.05 @ u_final | 5.68e-06 | 9.73e-06 | 6.80e-06 | 7.16e-06 | 1.43 (eps/10 scaling >= 7.6) | 6.3e-06 | 3.554e-01 | 3.891e-05 | 2.008e-02 |
| C2, delta 0.1 @ u_n | 4.03e-05 | 6.84e-05 | 7.15e-06 | 4.34e-05 | 9.56 (eps/10 scaling >= 7.6) | 6.3e-06 | 5.755e-01 | 4.142e-04 | 2.369e-02 |
| C2, delta 0.1 @ u_final | 6.97e-05 | 7.85e-05 | 5.03e-06 | 7.19e-05 | 15.62 (eps/10 scaling >= 6.5) | 6.2e-06 | 5.755e-01 | 4.142e-04 | 2.369e-02 |
| C2, delta 0.2 @ u_n | 2.41e-06 | 3.01e-05 | 3.93e-06 | 2.49e-06 | 7.66 (eps/10 scaling >= 5.4) | 6.4e-06 | 1.165e+00 | 6.665e-05 | 4.124e-02 |
| C2, delta 0.2 @ u_final | 9.79e-06 | 2.06e-05 | 3.01e-06 | 1.02e-05 | 6.86 (eps/10 scaling >= 4.6) | 6.2e-06 | 1.165e+00 | 6.665e-05 | 4.124e-02 |
| C1, delta 0.1 @ u_n | 2.56e-05 | 3.13e-05 | 6.71e-06 | 2.76e-05 | 4.66 (eps/10 scaling >= 7.4) | 6.3e-06 | 6.287e-01 | 1.380e-04 | 2.434e-02 |
| C1, delta 0.1 @ u_final | 1.76e-05 | 2.68e-05 | 5.91e-06 | 1.84e-05 | 4.53 (eps/10 scaling >= 7.1) | 6.2e-06 | 6.287e-01 | 1.380e-04 | 2.434e-02 |

Frozen arm: armed at pass 1, 16 frozen f calls, unfrozen check 1.9632 % (recorded 1.9632 %).

**E. One-step change of f** (RK3 at h_RK3/4 over one dt from u_n, continuous minus hard, scheme norm of u_n; e_est = the base step's final e_raw; cross-check = dt ||f_cont(u_n) - f_hard(u_n)||, the first-order prediction of the same difference)

| arm | ||u_RK3,cont - u_RK3,hard|| | e_est | ratio | <= 10 % | cross-check dt||df|| | diff / cross-check |
|---|---|---|---|---|---|---|
| C2, delta 0.05 | 2.787e-05 | 4.151e-06 | 6.713 | **no** | 5.632e-05 | 0.49 |
| C2, delta 0.1 | 6.268e-05 | 4.151e-06 | 15.100 | **no** | 1.001e-04 | 0.63 |
| C2, delta 0.2 | 1.120e-04 | 4.151e-06 | 26.980 | **no** | 1.202e-04 | 0.93 |
| C1, delta 0.1 | 6.334e-05 | 4.151e-06 | 15.259 | **no** | 9.585e-05 | 0.66 |

## weak heater 128^3, 20x (dt = 4.619e-4), step 122

**A. Pass history** (true ||G_k||/||G0||; d_k = update norm; contraction = ||G_k||/||G_{k-1}||; clause that ends the step)

| arm | accepted | clause | passes | ||G_k||/||G0|| | d_k | contraction | inner its | f (step) | monotone | recorded (GPU) max rel. diff |
|---|---|---|---|---|---|---|---|---|---|---|
| base (hard limiter) | **no** | FAIL_floor_gt_1e-3 | 2 | 1, 0.02048, 0.02046 | 5.5e-06, 1.1e-06 | 0.0205, 0.999 | [1, 1] | 7 | yes | 1.1e-07 |
| control: hard, history f re-evaluated | **no** | FAIL_floor_gt_1e-3 | 2 | 1, 0.02048, 0.02046 | 5.5e-06, 1.1e-06 | 0.0205, 0.999 | [1, 1] | 7 | yes | — |
| frozen mask (s2gfz) | yes | E1 | 4 | 1, 0.02048, 0.02046, 0.0005446, 0.0005419 | 5.5e-06, 1.1e-06, 1.1e-06, 6.62e-10 | 0.0205, 0.999, 0.0266, 0.995 | [1, 1, 2, 1] | 14 | yes | 4.1e-06 |
| C2, delta 0.05 | yes | E1 | 3 | 1, 0.01818, 0.0003205, 5.565e-06 | 3.28e-06, 9.67e-07, 1.71e-08 | 0.0182, 0.0176, 0.0174 | [1, 1, 1] | 10 | yes | — |
| C2, delta 0.1 | yes | E1 | 3 | 1, 0.009432, 8.082e-05, 5.705e-07 | 3.38e-06, 5.08e-07, 3.51e-09 | 0.00943, 0.00857, 0.00706 | [1, 1, 2] | 11 | yes | — |
| C2, delta 0.2 | yes | E1 | 3 | 1, 0.002259, 4.892e-05, 2.041e-07 | 5.29e-06, 1.2e-07, 7.45e-10 | 0.00226, 0.0217, 0.00417 | [1, 1, 2] | 11 | yes | — |
| C1, delta 0.1 | yes | E1 | 3 | 1, 0.007948, 6.523e-05, 4.279e-07 | 3.51e-06, 4.28e-07, 2.4e-09 | 0.00795, 0.00821, 0.00656 | [1, 1, 2] | 11 | yes | — |

**B. Limiter per f call** (min–max over the step's f calls; theta_lt1 = sides with theta < 1; n_hard = sides with m < 0, the hard limiter's decision on the same state; flux = NASA flux-limiter sum)

| arm | f calls | n(theta<1) | sum(1-theta) | n(theta=0) | n_hard | theta=0 == hard on every call | flux | hard instrument at iterates: count (new / released) |
|---|---|---|---|---|---|---|---|---|
| base (hard limiter) | 10 | 14328–14472 | 14328.0–14472.0 | 14328–14472 | 14328–14472 | yes | 0 | 14328 (None/None); 14376 (48/0) |
| control: hard, history f re-evaluated | 10 | 14328–14472 | 14328.0–14472.0 | 14328–14472 | 14328–14472 | yes | 0 | 14328 (None/None); 14376 (48/0) |
| frozen mask (s2gfz) | — | — | — | — | — | — | — | 14328 (None/None); 14376 (48/0); 14328 (0/48); 14328 (0/0) |
| C2, delta 0.05 | 14 | 15672–15816 | 15009.3–15148.2 | 14328–14472 | 14328–14472 | yes | 0 | 14328 (None/None); 14328 (0/0); 14328 (0/0) |
| C2, delta 0.1 | 15 | 16752–17184 | 15605.0–15761.0 | 14328–14472 | 14328–14472 | yes | 0 | 14328 (None/None); 14328 (0/0); 14328 (0/0) |
| C2, delta 0.2 | 15 | 19776–19920 | 16948.1–17039.3 | 14328–14472 | 14328–14472 | yes | 0 | 14328 (None/None); 14328 (0/0); 14328 (0/0) |
| C1, delta 0.1 | 15 | 16752–17184 | 15605.2–15740.9 | 14328–14472 | 14328–14472 | yes | 0 | 14328 (None/None); 14328 (0/0); 14328 (0/0) |

**C. Identity checks on the same states** (u_n and the base arm's iterates; per face side: far = m >= delta, neg = m < 0; mismatches vs the hard limiter's face state, bitwise; xor = theta=0 set vs hard set; max|f_cont - f_hard| outside / inside the one-cell band around theta < 1 sides)

| arm | state | mism far | mism neg | n theta=0 | n hard | xor | n theta<1 | outside band | inside band / max|f| | pass |
|---|---|---|---|---|---|---|---|---|---|---|
| C2, delta 0.05 | u_n | 0 | 0 | 14472 | 14472 | 0 | 15672 | 0.0e+00 | 1.03e-01 | yes |
| C2, delta 0.05 | it0 | 0 | 0 | 14328 | 14328 | 0 | 15816 | 0.0e+00 | 1.19e-01 | yes |
| C2, delta 0.05 | it1 | 0 | 0 | 14376 | 14376 | 0 | 15816 | 0.0e+00 | 1.19e-01 | yes |
| C2, delta 0.1 | u_n | 0 | 0 | 14472 | 14472 | 0 | 17184 | 0.0e+00 | 1.39e-01 | yes |
| C2, delta 0.1 | it0 | 0 | 0 | 14328 | 14328 | 0 | 16752 | 0.0e+00 | 1.36e-01 | yes |
| C2, delta 0.1 | it1 | 0 | 0 | 14376 | 14376 | 0 | 16752 | 0.0e+00 | 1.36e-01 | yes |
| C2, delta 0.2 | u_n | 0 | 0 | 14472 | 14472 | 0 | 19776 | 0.0e+00 | 1.48e-01 | yes |
| C2, delta 0.2 | it0 | 0 | 0 | 14328 | 14328 | 0 | 19920 | 0.0e+00 | 1.42e-01 | yes |
| C2, delta 0.2 | it1 | 0 | 0 | 14376 | 14376 | 0 | 19920 | 0.0e+00 | 1.42e-01 | yes |
| C1, delta 0.1 | u_n | 0 | 0 | 14472 | 14472 | 0 | 17184 | 0.0e+00 | 1.36e-01 | yes |
| C1, delta 0.1 | it0 | 0 | 0 | 14328 | 14328 | 0 | 16752 | 0.0e+00 | 1.33e-01 | yes |
| C1, delta 0.1 | it1 | 0 | 0 | 14376 | 14376 | 0 | 16752 | 0.0e+00 | 1.33e-01 | yes |

**D. FD products and the final state** (fdacc2: one-sided product at EPS_C vs the 4th-order central reference at EPS_C, arm's f, at the step's final state; ratio = worst of kept/update over random; true residual = ||G(u_final)|| with the HARD-limiter f; ||f_hard - f_arm|| / ||f_hard|| at u_final)

| arm | kept first | kept last | random | last Newton update | ratio | ref self-check (rand) | true residual / ||G0|| (hard f) | own residual / ||G0|| | f_hard vs f_arm |
|---|---|---|---|---|---|---|---|---|---|
| base (hard limiter) @ u_final | 3.47e-06 | 6.40e-06 | 5.83e-06 | 6.40e-06 | 1.10 (eps/10 scaling >= 9.9) | 9.2e-07 | 2.046e-02 | 2.046e-02 | 0.000e+00 |
| control: hard, history f re-evaluated @ u_n | 3.22e-06 | 6.23e-06 | 5.82e-06 | 6.23e-06 | 1.07 (eps/10 scaling >= 9.9) | 9.2e-07 | 2.046e-02 | 2.046e-02 | 0.000e+00 |
| control: hard, history f re-evaluated @ u_final | 3.47e-06 | 6.40e-06 | 5.83e-06 | 6.40e-06 | 1.10 (eps/10 scaling >= 9.9) | 9.2e-07 | 2.046e-02 | 2.046e-02 | 0.000e+00 |
| frozen mask (s2gfz) @ u_final | 3.47e-06 | 6.37e-06 | 5.83e-06 | 8.48e-06 | 1.46 (eps/10 scaling >= 9.9) | 9.2e-07 | 2.047e-02 | 5.419e-04 | 5.744e-03 |
| C2, delta 0.05 @ u_n | 4.06e-05 | 6.51e-05 | 6.28e-06 | 8.36e-05 | 13.32 (eps/10 scaling >= 9.9) | 9.2e-07 | 9.934e-02 | 5.565e-06 | 2.348e-02 |
| C2, delta 0.05 @ u_final | 2.26e-05 | 1.42e-04 | 6.16e-06 | 1.38e-04 | 23.04 (eps/10 scaling >= 9.9) | 2.0e-06 | 9.934e-02 | 5.565e-06 | 2.348e-02 |
| C2, delta 0.1 @ u_n | 1.65e-05 | 1.01e-04 | 5.89e-06 | 6.03e-05 | 17.11 (eps/10 scaling >= 9.9) | 9.2e-07 | 1.342e-01 | 5.705e-07 | 3.301e-02 |
| C2, delta 0.1 @ u_final | 8.13e-06 | 8.63e-05 | 5.86e-06 | 7.65e-05 | 14.71 (eps/10 scaling >= 9.9) | 9.2e-07 | 1.342e-01 | 5.705e-07 | 3.301e-02 |
| C2, delta 0.2 @ u_n | 6.65e-06 | 2.20e-05 | 5.82e-06 | 3.98e-05 | 6.83 (eps/10 scaling >= 9.9) | 9.2e-07 | 1.828e-01 | 2.041e-07 | 4.494e-02 |
| C2, delta 0.2 @ u_final | 1.08e-05 | 2.37e-05 | 5.83e-06 | 3.40e-05 | 5.83 (eps/10 scaling >= 9.9) | 9.2e-07 | 1.828e-01 | 2.041e-07 | 4.494e-02 |
| C1, delta 0.1 @ u_n | 2.04e-05 | 1.27e-04 | 5.85e-06 | 1.11e-04 | 21.75 (eps/10 scaling >= 9.9) | 9.2e-07 | 1.315e-01 | 4.279e-07 | 3.241e-02 |
| C1, delta 0.1 @ u_final | 1.34e-05 | 7.92e-05 | 5.85e-06 | 6.13e-05 | 13.54 (eps/10 scaling >= 9.9) | 9.2e-07 | 1.315e-01 | 4.279e-07 | 3.241e-02 |

Frozen arm: armed at pass 1, 9 frozen f calls, unfrozen check 0.5744 % (recorded 0.5744 %).

**E. One-step change of f** (RK3 at h_RK3/4 over one dt from u_n, continuous minus hard, scheme norm of u_n; e_est = the base step's final e_raw; cross-check = dt ||f_cont(u_n) - f_hard(u_n)||, the first-order prediction of the same difference)

| arm | ||u_RK3,cont - u_RK3,hard|| | e_est | ratio | <= 10 % | cross-check dt||df|| | diff / cross-check |
|---|---|---|---|---|---|---|
| C2, delta 0.05 | 6.577e-06 | 2.934e-07 | 22.417 | **no** | 7.273e-06 | 0.90 |
| C2, delta 0.1 | 1.027e-05 | 2.934e-07 | 35.003 | **no** | 1.032e-05 | 1.00 |
| C2, delta 0.2 | 1.525e-05 | 2.934e-07 | 51.967 | **no** | 1.543e-05 | 0.99 |
| C1, delta 0.1 | 1.001e-05 | 2.934e-07 | 34.132 | **no** | 1.007e-05 | 0.99 |

## weak heater 128^3, 10x (dt = 2.310e-4), step 198

**A. Pass history** (true ||G_k||/||G0||; d_k = update norm; contraction = ||G_k||/||G_{k-1}||; clause that ends the step)

| arm | accepted | clause | passes | ||G_k||/||G0|| | d_k | contraction | inner its | f (step) | monotone | recorded (GPU) max rel. diff |
|---|---|---|---|---|---|---|---|---|---|---|
| base (hard limiter) | **no** | FAIL_floor_gt_1e-3 | 2 | 1, 0.4348, 0.4341 | 1.58e-06, 8.7e-07 | 0.435, 0.998 | [1, 1] | 7 | yes | 4.7e-10 |
| control: hard, history f re-evaluated | **no** | FAIL_floor_gt_1e-3 | 2 | 1, 0.4348, 0.4341 | 1.58e-06, 8.7e-07 | 0.435, 0.998 | [1, 1] | 7 | yes | — |
| frozen mask (s2gfz) | **no** | FAIL_floor_gt_1e-3 | 3 | 1, 0.4348, 0.4341, 0.4341 | 1.58e-06, 8.7e-07, 8.68e-07 | 0.435, 0.998, 1 | [1, 1, 0] | 9 | yes | 4.7e-10 |
| C2, delta 0.05 | yes | E1 | 3 | 1, 0.08428, 0.0005713, 8.464e-06 | 1.28e-06, 1.5e-07, 1.02e-09 | 0.0843, 0.00678, 0.0148 | [1, 1, 1] | 10 | yes | — |
| C2, delta 0.1 | yes | E1 | 3 | 1, 0.01751, 5.889e-05, 5.427e-07 | 1.88e-06, 3.93e-08, 1.25e-10 | 0.0175, 0.00336, 0.00921 | [1, 1, 1] | 10 | yes | — |
| C2, delta 0.2 | yes | E1 | 2 | 1, 0.003997, 2.091e-05 | 2.6e-06, 1.14e-08 | 0.004, 0.00523 | [1, 1] | 7 | yes | — |
| C1, delta 0.1 | yes | E1 | 3 | 1, 0.01339, 3.887e-05, 4.476e-07 | 1.85e-06, 2.98e-08, 7.74e-11 | 0.0134, 0.0029, 0.0115 | [1, 1, 1] | 10 | yes | — |

**B. Limiter per f call** (min–max over the step's f calls; theta_lt1 = sides with theta < 1; n_hard = sides with m < 0, the hard limiter's decision on the same state; flux = NASA flux-limiter sum)

| arm | f calls | n(theta<1) | sum(1-theta) | n(theta=0) | n_hard | theta=0 == hard on every call | flux | hard instrument at iterates: count (new / released) |
|---|---|---|---|---|---|---|---|---|
| base (hard limiter) | 10 | 14472–14520 | 14472.0–14520.0 | 14472–14520 | 14472–14520 | yes | 0 | 14520 (None/None); 14472 (0/48) |
| control: hard, history f re-evaluated | 10 | 14472–14520 | 14472.0–14520.0 | 14472–14520 | 14472–14520 | yes | 0 | 14520 (None/None); 14472 (0/48) |
| frozen mask (s2gfz) | — | — | — | — | — | — | — | 14520 (None/None); 14472 (0/48); 14520 (48/0) |
| C2, delta 0.05 | 14 | 15672–15816 | 15110.0–15175.1 | 14472–14520 | 14472–14520 | yes | 0 | 14472 (None/None); 14472 (0/0); 14472 (0/0) |
| C2, delta 0.1 | 14 | 16776–16824 | 15714.7–15777.1 | 14472–14520 | 14472–14520 | yes | 0 | 14472 (None/None); 14472 (0/0); 14472 (0/0) |
| C2, delta 0.2 | 10 | 19776–19968 | 16841.4–16858.4 | 14472–14520 | 14472–14520 | yes | 0 | 14472 (None/None); 14472 (0/0) |
| C1, delta 0.1 | 14 | 16776–16824 | 15713.4–15769.4 | 14472–14520 | 14472–14520 | yes | 0 | 14472 (None/None); 14472 (0/0); 14472 (0/0) |

**C. Identity checks on the same states** (u_n and the base arm's iterates; per face side: far = m >= delta, neg = m < 0; mismatches vs the hard limiter's face state, bitwise; xor = theta=0 set vs hard set; max|f_cont - f_hard| outside / inside the one-cell band around theta < 1 sides)

| arm | state | mism far | mism neg | n theta=0 | n hard | xor | n theta<1 | outside band | inside band / max|f| | pass |
|---|---|---|---|---|---|---|---|---|---|---|
| C2, delta 0.05 | u_n | 0 | 0 | 14520 | 14520 | 0 | 15672 | 0.0e+00 | 1.43e-01 | yes |
| C2, delta 0.05 | it0 | 0 | 0 | 14520 | 14520 | 0 | 15816 | 0.0e+00 | 1.18e-01 | yes |
| C2, delta 0.05 | it1 | 0 | 0 | 14472 | 14472 | 0 | 15816 | 0.0e+00 | 1.36e-01 | yes |
| C2, delta 0.1 | u_n | 0 | 0 | 14520 | 14520 | 0 | 16824 | 0.0e+00 | 1.52e-01 | yes |
| C2, delta 0.1 | it0 | 0 | 0 | 14520 | 14520 | 0 | 16776 | 0.0e+00 | 1.44e-01 | yes |
| C2, delta 0.1 | it1 | 0 | 0 | 14472 | 14472 | 0 | 16776 | 0.0e+00 | 1.44e-01 | yes |
| C2, delta 0.2 | u_n | 0 | 0 | 14520 | 14520 | 0 | 19776 | 0.0e+00 | 1.54e-01 | yes |
| C2, delta 0.2 | it0 | 0 | 0 | 14520 | 14520 | 0 | 19968 | 0.0e+00 | 1.53e-01 | yes |
| C2, delta 0.2 | it1 | 0 | 0 | 14472 | 14472 | 0 | 19968 | 0.0e+00 | 1.53e-01 | yes |
| C1, delta 0.1 | u_n | 0 | 0 | 14520 | 14520 | 0 | 16824 | 0.0e+00 | 1.49e-01 | yes |
| C1, delta 0.1 | it0 | 0 | 0 | 14520 | 14520 | 0 | 16776 | 0.0e+00 | 1.39e-01 | yes |
| C1, delta 0.1 | it1 | 0 | 0 | 14472 | 14472 | 0 | 16776 | 0.0e+00 | 1.39e-01 | yes |

**D. FD products and the final state** (fdacc2: one-sided product at EPS_C vs the 4th-order central reference at EPS_C, arm's f, at the step's final state; ratio = worst of kept/update over random; true residual = ||G(u_final)|| with the HARD-limiter f; ||f_hard - f_arm|| / ||f_hard|| at u_final)

| arm | kept first | kept last | random | last Newton update | ratio | ref self-check (rand) | true residual / ||G0|| (hard f) | own residual / ||G0|| | f_hard vs f_arm |
|---|---|---|---|---|---|---|---|---|---|
| base (hard limiter) @ u_n | 7.39e-06 | 1.66e-05 | 5.69e-06 | 1.83e-05 | 3.22 (eps/10 scaling >= 9.9) | 1.1e-06 | 4.341e-01 | 4.341e-01 | 0.000e+00 |
| base (hard limiter) @ u_final | 7.99e-06 | 1.96e-05 | 5.69e-06 | 2.19e-05 | 3.85 (eps/10 scaling >= 9.9) | 2.2e+00 | 4.341e-01 | 4.341e-01 | 0.000e+00 |
| control: hard, history f re-evaluated @ u_n | 7.39e-06 | 1.66e-05 | 5.69e-06 | 1.83e-05 | 3.22 (eps/10 scaling >= 9.9) | 1.1e-06 | 4.341e-01 | 4.341e-01 | 0.000e+00 |
| control: hard, history f re-evaluated @ u_final | 7.99e-06 | 1.96e-05 | 5.69e-06 | 2.19e-05 | 3.85 (eps/10 scaling >= 9.9) | 2.2e+00 | 4.341e-01 | 4.341e-01 | 0.000e+00 |
| frozen mask (s2gfz) @ u_n | 7.00e+03 | 6.94e+03 | 3.38e+02 | 6.91e+03 | 20.72 (eps/10 scaling >= 0.1) | 1.1e-06 | 4.341e-01 | 4.341e-01 | 0.000e+00 |
| frozen mask (s2gfz) @ u_final | 5.57e-06 | 1.06e-05 | 5.69e-06 | 1.16e-05 | 2.04 (eps/10 scaling >= 9.9) | 9.5e-07 | 4.341e-01 | 4.341e-01 | 0.000e+00 |
| C2, delta 0.05 @ u_n | 3.60e-05 | 3.93e-04 | 6.21e-06 | 3.80e-04 | 63.20 (eps/10 scaling >= 9.9) | 1.1e-06 | 1.355e+00 | 8.464e-06 | 2.278e-02 |
| C2, delta 0.05 @ u_final | 2.45e-05 | 1.85e-04 | 6.58e-06 | 1.82e-04 | 28.15 (eps/10 scaling >= 9.6) | 9.6e-07 | 1.355e+00 | 8.464e-06 | 2.278e-02 |
| C2, delta 0.1 @ u_n | 1.32e-05 | 1.11e-04 | 5.75e-06 | 1.08e-04 | 19.26 (eps/10 scaling >= 9.9) | 1.1e-06 | 1.500e+00 | 5.427e-07 | 3.213e-02 |
| C2, delta 0.1 @ u_final | 1.39e-05 | 1.25e-04 | 5.72e-06 | 1.23e-04 | 21.80 (eps/10 scaling >= 9.9) | 9.5e-07 | 1.500e+00 | 5.427e-07 | 3.213e-02 |
| C2, delta 0.2 @ u_n | 6.32e-06 | 2.98e-05 | 5.69e-06 | 2.99e-05 | 5.25 (eps/10 scaling >= 9.9) | 1.1e-06 | 1.630e+00 | 2.091e-05 | 4.350e-02 |
| C2, delta 0.2 @ u_final | 5.75e-06 | 2.12e-05 | 5.69e-06 | 2.13e-05 | 3.74 (eps/10 scaling >= 9.9) | 9.5e-07 | 1.630e+00 | 2.091e-05 | 4.350e-02 |
| C1, delta 0.1 @ u_n | 1.35e-05 | 1.90e-04 | 5.72e-06 | 1.82e-04 | 33.17 (eps/10 scaling >= 9.9) | 1.1e-06 | 1.487e+00 | 4.476e-07 | 3.162e-02 |
| C1, delta 0.1 @ u_final | 9.39e-06 | 1.67e-04 | 5.72e-06 | 1.61e-04 | 29.18 (eps/10 scaling >= 9.8) | 9.5e-07 | 1.487e+00 | 4.476e-07 | 3.162e-02 |

Frozen arm: armed at pass 1, 3 frozen f calls, unfrozen check 0.0000 % (recorded 0.0000 %).

**E. One-step change of f** (RK3 at h_RK3/4 over one dt from u_n, continuous minus hard, scheme norm of u_n; e_est = the base step's final e_raw; cross-check = dt ||f_cont(u_n) - f_hard(u_n)||, the first-order prediction of the same difference)

| arm | ||u_RK3,cont - u_RK3,hard|| | e_est | ratio | <= 10 % | cross-check dt||df|| | diff / cross-check |
|---|---|---|---|---|---|---|
| C2, delta 0.05 | 3.823e-06 | 8.190e-08 | 46.681 | **no** | 4.181e-06 | 0.91 |
| C2, delta 0.1 | 5.435e-06 | 8.190e-08 | 66.360 | **no** | 5.641e-06 | 0.96 |
| C2, delta 0.2 | 7.668e-06 | 8.190e-08 | 93.620 | **no** | 7.787e-06 | 0.98 |
| C1, delta 0.1 | 5.346e-06 | 8.190e-08 | 65.272 | **no** | 5.558e-06 | 0.96 |

## Reading rule (spec section 5), per continuous arm

| arm | B12 | x20 | x10 | candidate |
|---|---|---|---|---|
| C2, delta 0.05 | E1+monotone ok; FD ok; f-change **fail**; theta0=hard ok | E1+monotone ok; FD **fail**; f-change **fail**; theta0=hard ok | E1+monotone ok; FD **fail**; f-change **fail**; theta0=hard ok | no |
| C2, delta 0.1 | E1+monotone ok; FD ok; f-change **fail**; theta0=hard ok | E1+monotone ok; FD **fail**; f-change **fail**; theta0=hard ok | E1+monotone ok; FD **fail**; f-change **fail**; theta0=hard ok | no |
| C2, delta 0.2 | E1+monotone ok; FD ok; f-change **fail**; theta0=hard ok | E1+monotone ok; FD ok; f-change **fail**; theta0=hard ok | E1+monotone ok; FD ok; f-change **fail**; theta0=hard ok | no |
| C1, delta 0.1 | E1+monotone ok; FD ok; f-change **fail**; theta0=hard ok | E1+monotone ok; FD **fail**; f-change **fail**; theta0=hard ok | E1+monotone ok; FD **fail**; f-change **fail**; theta0=hard ok | no |

---

## Cleanup done (2026-10-12 23:01 EDT)

Deleted exactly the two lists above (36 files, 5 567 960 542 bytes, all inside experiments/L1_continuous_limiter/data/scratch/). Free disk on C: before 718G, after 723G. Free RAM before 4.42 GB, after 4.83 GB (15.45 GB total; no L1 process running). L1 data left: 2527256119 bytes (histories, reference states, state folders).

---

## Clean-up 2026-10-13 (freeze lifted by Sanaa)

Inventory of experiments/L1_continuous_limiter/: data/ 2527256119 bytes (2.4 GB), everything else under 1 MB (spec, LOG, code, report, results, quarantine; 114 tracked files, none of them under data/ or results bulk).
Deletion list: EMPTY. The 2026-10-12 23:01 clean-up above already removed all scratch (iters_*.npz, f_un_*.npy). What remains is entirely in the KEEP classes: the stall-replay histories (two 671 MB npz, x20 j122 and x10 j198, plus blast j12 62.9 MB), E30 blast reference states (4 x 10.5 MB), one-step RK3 h/4 reference states data/scratch/rk3_*.npy (15 files, 0.88 GB), the data/exp state folders the contexts load (0.19 GB), result JSONs, quarantine evidence. No duplicate state copies found. Bytes deleted: 0. Free disk C: 722G before and after; free RAM 2.52 GB before and after.
