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
