# Frozen-weight residual: predictor dependence, order, GPU primal wrapper, stop-rule finding (laptop)

Date: 2026-10-07. Setup:
- 1D prototype from Part F: relaxed weights, sound in L at rest, WENO5-Z + HLLC mirror, floored momentum norm. The slope is the production finite difference (c = 1e-7).
- Code: `code/partG/` and `code/partD_pilot/`. Numbers: `results/partG/*_v2.json` and `results/partD_pilot/e9_toy_g_v2.json`.

**Tight solve** means τ_in = 1e-9 and a stop only on |G| ≤ 1e-8·|G0|, with the "10 × floor" clause disabled, up to 15 passes.
- The first attempt used 1e-11. That is unreachable: every residual form stalls at |G|/|G0| ≈ 1e-8 to 1e-7, the production FD-slope round-off floor. Those v1 outputs are kept, not deleted.
- At 1e-8, steps that do not reach the stop end at the 15-pass cap with |G|/|G0| ≤ 2e-7. The exception is the full residual, whose stalls are reported separately below.

## Verdicts

1. **Predictor dependence.**
   - The **frozen-at-u_n form is predictor-independent**: the spread over the three predictors is ≤ 1e-6 of the one-step error in every cell.
   - The **linearised-about-u^P form (the Part F GPU form) leaks**: the spread is **0.4–17% of the one-step error**, largest (17%) on the rest wave at y = 1, where the one-step error is smallest.
   - That leakage is far below the earlier scheme's 28–1000× gap, but it is not zero.
   - The full production residual does not converge in 3 of the 5 cells.
2. **Order.** On smooth problems both frozen forms keep 4th order in the large-step range, M = 2 → 4 → 8. The global slopes are 3.9–4.15, identical to the full residual, and the one-step slopes reach about 5.
   - One plain caveat: at the smallest step (M = 1) on the entropy spot, the frozen-at-u_n form's error is 3× the full residual's (1.27e-6 against 4.3e-7). That excess is the weight-lag term, of order Δt·∂ω/∂t, and it lowers the M = 1 → 2 slope to 2.4, where the full residual gives 4.0.
   - The term is invisible from M = 2 on, but it would dominate at small Δt. The linearised form shows a smaller version (5.9e-7, slope 3.5).
   - **Neither form drops below ≈ 3.5 where the full residual gives ≈ 4, except the frozen-at-u_n form between M = 1 and 2 on the spot.**
3. **Frozen-at-u_n primal on the GPU: prototyped (not submitted) and verified.** It is a wrapper on a separate residual instance's WENO5Z `reconstruct_xi` and edits no solver file.
   - On a real JAX-Fluids WENO5Z instance it is bit-faithful (≤ 6.7e-16), exactly linear in the state (2e-16), and does not recompile when the weights change.
   - Through the pilot `Step9`, it reproduces the 1D frozen-at-u_n step to ≤ 1.2e-9 of the step change. It also reproduces the 1D pass/fail pattern: passes at rest y = 3.5 where the linearised form caps.
4. **Recommendation:** use **the frozen-at-u_n primal (resid 'Gwn') with the floored norm** in the GPU pilot instead of the linearised form.
   - It is predictor-free.
   - It passes more cells (Part F: 8 of 9 against 6 of 9).
   - It is 4th order in the working step range.

   Its cost is one weight-capture evaluation per step plus a frozen-weight f or JVP per residual and product.
5. **Production finding (for the user's ruling; nothing changed):** the S0 stop rule accepts unconverged iterates. Details and a proposed fix are in Section 4.

## 1. Predictor dependence (one step, three predictors, tight solves)

The spread is the largest pairwise difference between the answers from the three predictors (τ_P = 1e-3, τ_P = 1e-6, and u^P = u_n), divided by the one-step error |u − u_RK3| (fine RK3 from the same u_n). The one-step error is given relative to the step change |u_RK3 − u_n|.

| cell | one-step error | frozen at u_n | linearised about u^P | full production residual |
|---|---|---|---|---|
| rest wave, y = 1 | 4.7e-4 | **1.0e-6** | **0.170** | 3.7e-6 |
| rest wave, y = 2 | 1.1e-2 | **8.0e-8** | **9.8e-3** | 1.6e-2 (not converged: \|G\|/\|G0\| 1.5e-2) |
| counter-flow wave, y = 1 | 4.0e-3 | **4.7e-7** | **2.3e-2** | 1.7e-7 |
| counter-flow wave, y = 2 | 3.3e-2 | **2.0e-8** | **3.9e-3** | 1.73 (not converged: \|G\|/\|G0\| 5.7e2) |
| entropy spot, convective CFL 1 | 6.3e-3 | **9.0e-8** | **2.5e-2** | 3.2e-3 (not converged: \|G\|/\|G0\| 9.8e-3) |

In the frozen-at-u_n form, u^P enters only as the start of the chord iteration, so the spread is just the solve tolerance. In the linearised form, the answer moves with u^P by roughly |J − J_fz|·|u − u^P|, where u − u^P is the predictor's own error. Its leakage relative to the step error is largest when the step error is smallest.

## 2. Order on smooth problems

- **Wave:** a smooth sound wave of amplitude 1e-2 (two wavelengths on 64 cells), base step h at acoustic CFL 0.5.
- **Spot:** the entropy spot (amplitude 0.2, Mach 0.3, 128 cells), base step h at convective CFL 0.125.
- Δt = M·h with M = 1, 2, 4, 8 and a fixed end time T = 64h. History from the fine RK3. Relaxed weights, sound in L, tight solves.
- Reference: RK3 at CFL 0.1 with full WENO5-Z. Errors are relative to the reference's perturbation.

| problem | residual | global error, M = 1 / 2 / 4 / 8 | global slopes | one-step slopes | reference's own error |
|---|---|---|---|---|---|
| wave | full (production) | 2.72e-6 / 8.79e-6 / 1.60e-4 / 2.83e-3 | 1.69 / **4.19** / **4.14** | 1.69 / 2.82 / 5.48 | 1.75e-6 (limits M = 1) |
| wave | frozen at u_n | 2.42e-6 / 9.04e-6 / 1.59e-4 / 2.83e-3 | 1.90 / **4.14** / **4.15** | 3.40 / 2.23 / 5.46 | 1.75e-6 |
| wave | linearised about u^P | 2.86e-6 / 1.25e-5 / 2.07e-4 / 3.17e-3 | 2.13 / **4.05** / **3.94** | 2.27 / 2.97 / 5.25 | 1.75e-6 |
| spot | full (production) | 4.26e-7 / 6.72e-6 / 1.05e-4 / **nonfinite at step 2** (stalled at \|G\|/\|G0\| = 4.8e-3) | **3.98** / **3.97** / – | 5.09 / 5.21 / 5.13 | 1.3e-8 |
| spot | frozen at u_n | 1.27e-6 / 6.77e-6 / 1.05e-4 / 1.54e-3 | **2.41** / 3.95 / 3.88 | 3.47 / 5.10 / 5.13 | 1.3e-8 |
| spot | linearised about u^P | 5.87e-7 / 6.85e-6 / 1.05e-4 / 1.54e-3 | 3.55 / 3.94 / 3.88 | 4.65 / 5.21 / 5.13 | 1.3e-8 |

- The wave's M = 1 errors sit at the reference's own error (1.75e-6), which is why every wave slope from M = 1 to 2 is low, including the full residual's. The wave one-step slopes at small M are noisy for the same reason.
- At M ≥ 2, the frozen forms and the full residual differ by ≤ 3% (wave) and ≤ 2% (spot).
- The full residual hit the stall floor at M ≥ 2 on the wave (|G|/|G0| up to 1.6e-3), yet its error is the same.
- Spot, full residual (added after hand-back): M = 4 gives 1.05e-4, the same as both frozen forms, with slope 3.97. **At M = 8 (convective CFL 1) the full production residual goes nonfinite at step 2**: it stalls at |G|/|G0| = 4.8e-3 even with tight solves. Both frozen forms complete M = 8 (error 1.54e-3). At M = 2 and 4 all three residuals agree to within 2%.
- The entropy spot at M = 1 is the one cell where the reference is clean (1.3e-8) and the frozen-at-u_n weight lag shows. The full residual's slope there is 3.98; the frozen-at-u_n form's is 2.41.

## 3. Frozen-at-u_n primal flux for the GPU (prototype, not submitted)

`code/partD_pilot/e9_frozen_primal.py`:
- `patch_stencil(rs)` replaces the bound `reconstruct_xi` of one WENO5Z instance, in memory. In capture mode it calls the unchanged `weno5z` and records (ω₀, ω₁, ω₂) per call in call order. In use mode it combines the stored weights with `polynomials(...)`.
- `make_frozen_primal(cx)` builds a **separate** residual instance (`cx.S.residual("C", False)`, the same construction as lever 3a), patches its stencil, and returns:
  - `capture(u) → (f(u), W)`;
  - `fwn(u, W)`, the flux with the weights W held fixed, where W is a jit argument so a new u_n does not recompile;
  - `jvp(u, v, W)`, the frozen-weight JVP, identical to lever 3a's tangent.

  It also self-checks `capture(u_n) == production f(u_n)` and `fwn(u_n, W_n) == f(u_n)`.
- `e9_step.Step9` gains `resid='Gwn'`. The weights W_n are captured once per step at u_n. G uses `fwn(·, W_n)`, the chord products use `jvp(u_n, ·, W_n)`, and the history gets the full f(u_{n+1}).

Laptop checks (`e9_toy_g.py`, CPU JAX):

| check | result |
|---|---|
| real JAX-Fluids WENO5Z (nh = 5, 3D buffer): capture vs original | max \|Δ\| = 6.7e-16 |
| use mode with captured W vs original at the same point | 6.7e-16 |
| use mode linearity in the buffer | 1.9e-16 |
| JIT cache entries before / after new weights | 1 / 1 (no recompilation) |
| 1D-equivalent toy (JAX port of the Part C flux, x-only 64×2×2): toy f vs the 1D numpy f | identical (same formulas) |
| one step, pilot 'Gwn' vs 1D frozen-at-u_n step (tight), rest y = 1 / y = 2 | 5.4e-10 / 1.2e-9 of the step change |
| one step, pilot 'Glin' vs 1D linearised step, rest y = 1 / y = 2 | 3.8e-9 / 2.7e-8 |
| 5-step marches through the pilot, production stop rule: rest y = 2 | full: NaN at step 5; Glin: passes (3 passes); Gwn: stable, 10 passes (outer cap) |
| rest y = 3.5 | full: NaN at step 3; **Glin: capped at 100 inner iterations every pass** (as in 1D); **Gwn: passes, 3–4 passes, about 50 iterations, 0 capped** (1D: 52 iterations, 3 passes) |
| counter-flow y = 2 | full: NaN at step 4; Glin: stable, 3 passes; Gwn: stable, up to 10 passes |

Flag: through the pilot, 'Gwn' needs more passes under the production stop rule than the 1D step did (10 against 3 at rest y = 2), even though the one-step answers agree to 1e-9. The likely cause is the stop rule interacting with the 5-field norm and the FD-slope floor; it should be checked in the first GPU entry.

## 4. Production finding: the S0 "10 × floor" clause accepts unconverged iterates

**Where:** `experiments/E8_implicit_slope_first_march/code/e8_step.py`:
- **lines 43–45** register the floor at the first stall as `min(hist)`, where `hist` includes |G0| itself;
- **lines 51–52** return `True, "S0_10x_floor"` whenever |G| ≤ 10·floor;
- `cap_flags` (**lines 66–67**) only labels such a step "stalled" (floor > 1e-4·|G0|). The step is still accepted by the S0 branch of `run()` (the `if arm == "S0" and st0:` branch).

**Observed (1D, Part F):** steps accepted with |G|/|G0| up to 7.4. When the first pass fails to reduce G (g₁ ≥ 0.9·g₀), the floor becomes |G0| and anything up to 10·|G0| is accepted. That triggered the WENO5-Z blow-ups.

**Proposed fix (not applied; for the user's ruling):**
```python
FLOOR_ACCEPT_MAX = 1e-3          # a floor counts only if the solve has gained >= 3 orders on G0

# line 44: the floor is the smallest |G| over the PASSES, never G0 itself
self.floor = float(min(x for x in self.hist[1:] if np.isfinite(x)))

# lines 51-52
if self.floor is not None and g <= self.fac * self.floor:
    if self.floor <= FLOOR_ACCEPT_MAX * self.g0:
        return True, "S0_10x_floor", thr
    return False, "S0_stalled_high_floor", thr   # not accepted
```
Under this fix:
- A step that reaches the outer cap after a high stall is flagged capped and stalled, and is **rejected**, i.e. reported as a failed step rather than marched on. A retry at a smaller Δt is the user's call.
- `cap_flags` keeps its "stalled" label. The difference is that the step no longer counts as converged.

## Deviations

1. The tight stop is 1e-8 rather than the requested 1e-9 or tighter. The FD-slope round-off floor (about 1e-8 to 2e-7 of G0) makes 1e-9 unreachable for every form, so steps end at the 15-pass cap with |G|/|G0| ≤ 2e-7.
2. Item 3's equivalence toy uses a JAX port of the Part C 1D flux on x-only 3D states. The real-JAX-Fluids check is a unit test on a standalone WENO5Z stencil, not a full JAX-Fluids residual. The production residual wiring (`make_frozen_primal`) runs only on ORCD.
3. Nothing was deleted. The first-attempt (1e-11) outputs and logs are kept; the reruns write `*_v2` files.
