# The locked scheme as of 2026-10-14 (evening)

Written read-only from the sources below. Nothing in the code or the specs was changed.

Authority, in order:
1. `spec/E31_spec.md` v2.4 (14 Oct, 14:30), Table 1 (§2) and §4.2 / §4.2a.
2. `spec/E31_rulings.md`, rulings 1–25. Rulings 19–25 are today's evening rulings.
3. `E36_exact_product_variant/spec/E36_spec.md` v1.3, §1 (exact products) and §3 (accounting).
4. The code. It is the truth for constants:
   - the runner `code/e31_run.py`. It was being edited while this was written: 3151 lines, uncommitted. Line numbers are from that working copy.
   - the modules it imports: E27 `o1_gate.py`, `o1_gpu.py`, `e25_guard_band_copy.py`; E15 `e15_gpu.py`; E12 `e12_gpu.py`; E10 `e10_reuse.py`, `e10_prec.py`, `e10_lev6.py`; E8 `e8_step.py`, `e8_formulas.py`, `e8_scheme.py`, `e8_paths.py`, `e6_core.py`; E17 `e17_gpu.py`; E26 `e26_gpu.py`.

Paths in this document are relative to `experiments/`, so `E31/...` means `E31_lock_scheme/...`.

**What "locked" means here.** The base is the E31 Table-1 scheme with these changes:
- exact products: tangent JVPs for the chord, and the exact slope (E36 §1);
- start = the ramp (ruling 23);
- item 5 dropped (ruling 20);
- the chord-kept arm superseded (ruling 21);
- block orthogonalisation parked (ruling 22);
- weights pe_pfloor until Stage 2 rules;
- reconstruction: linear upwind-5 on every case. WENO5-Z is held pending the WENO fix. The weak heater carries both reconstructions as arms.

In runner terms this is an entry with the `+e36` token, default start, default set. On the cloud, blast, slab and weak heater it also needs `+lin` (see Discrepancy D3).

---

## 1. The PDE and the operator split

**PDE.** These are the compressible Navier–Stokes equations with nonlinear heat conduction, discretised by JAX-Fluids finite volumes on periodic boxes:

$$\partial_t u = f(u),\qquad u=(\rho,\ \rho\mathbf v,\ E),$$

$$f(u) = -\nabla\!\cdot\!F_{\rm conv}(u) + \nabla\!\cdot\!F_{\rm visc}(u) + \nabla\!\cdot\!\big(\kappa(T)\nabla T\big) + s_{\rm heater}\ (\text{H states only}).$$

The three flux terms are, in order, the convective flux (HLLC), the viscous flux and the heat flux.

- **Ideal gas.** $T=(\gamma-1)(E-\tfrac12|\rho\mathbf v|^2/\rho)/(\rho R)$, with $c_v=R/(\gamma-1)$ (`E8/code/e6_core.py:139-142`, `:104`). γ and R come from each case's `case.json`.
- **Conductivity.** $\kappa=\kappa_0T^3$, a CUSTOM lambda in each case file, read by `e6_core.py:111-114`. Values of κ0 as recorded in the runs' own entries or in local copies of the case files:

  | case | κ0 | source |
  |---|---|---|
  | strong heater | 0.216 | `E31/results/DH/entries/SPL__H1_128__x3000.json:26`; `E35/data/exp/cost_step_count_run_stats/states/H1_128/setup/case.json:90` |
  | weak heater | 0.216 | `E12/results_orcd_20261008/entries/NEWS2__Q1a_128__x100__a.json:4015` (pre-E31 entry) |
  | hot bump | 0.216 | `E31/results/DH/entries/ONE__HOT_64__rk3h.json:26` |
  | Taylor–Green 128³ and 64³ | 0.05 | `E31/results/S/entries/ONE__TGVL_128__x2__ts100.json:248`, `ONE__TGVL_64__x40__ts100.json:248` |
  | Taylor–Green P3 | 0.05 | `E31/results/DS/entries/SPLF__TGVm_64__K400.json:26` |
  | Kelvin–Helmholtz, both states | 3e-3 | `E31/results/DS/entries/SMOKE__KHr_64.json:26`, `T0__KHm_64.json:26`; `E35/data/exp/E4_followups/states/KH*_64/setup/case.json:81` |
  | slab | 0.648 | `E31/results/DS/entries/RK3L__SLABprm_64__x1p25.json`; `E35/.../SLABprm_64/setup/case.json:81` |
  | cloud | 2.5e-2 | `E31/results/K/entries/ONE__BLOBcm_64__x75__spl.json:26`; `E35/.../BLOBcm_64/setup/case.json:81` |
  | blast | 0.216 | `E31/results/K/entries/ONE__B2_64__x10__spl.json:26` |

- **Viscosity.** μ = 1e-6, constant, in the five local case copies (`case.json:76`, or `:85` for H1). It was not checked for the other cases.
- **Precision.** float64 throughout, with no clipping. The runner asserts this (`e31_run.py:573-576`, `common31`). Reductions are deterministic: `--xla_gpu_deterministic_ops=true` is set before jax is imported (`e31_run.py:58-62`).

**The split** (spec Table 1, rows "step" and "L, N"):
- **L** is the exact Jacobian of the heat term alone at $u_n$: $Lv=\mathrm{jvp}(f_{\rm heat},u_n;v)$, κ′ included (`e6_core.py:203,208`; `E8/code/e8_scheme.py:157-179`, Lop "exact").
  - Its rows are the energy row only.
  - Its columns are ρ, m and E, through $T(u)$.
  - It is rebuilt every step at the step's own $u_n$.
- **N** is everything else: $N(u)=f(u)-Lu$ (`E8/code/e8_formulas.py:38-40`). This is the convective flux, the viscous flux, the heater source, and the nonlinear remainder of the heat term.
- **The history is re-formed.** $N_n=f_n-Lu_n$ and $N_{n-1}=f_{n-1}-Lu_{n-1}$ are rebuilt every step from the stored f values with the current L (`E10/code/e10_reuse.py:376`).
- **No acoustics in L or in the preconditioner** (Table 1).

## 2. The step equation

With $x=\Delta t\,L$ (an operator), spec Table 1 and `e8_formulas.py:5-6`:

$$E(x)\,u_{n+1}-\Delta t\,EW_{n+1}(x)\,N(u_{n+1})-\Delta t^2\,EW_d(x)\,\dot N(u_{n+1}) = P(x)\,u_n+\Delta t\,EW_n(x)\,N_n+\Delta t\,EW_{n-1}(x)\,N_{n-1}.$$

**Definitions.**
- $E$ is the denominator polynomial and $P$ is the numerator of the $e^x$ approximant.
- $EW_\bullet$ are the numerator polynomials $E(x)W_\bullet(x)$. The weights themselves are $W_\bullet=EW_\bullet/E$; the code never divides by E.
- All of them are applied by Horner in $X=\Delta tL$: $\sum_k c_kX^kv$ (`e8_formulas.py:16-21`).
  - Right side: `F8`, `e8_formulas.py:28-30`, one Horner pass of degree 4.
  - Left side: `Lhs8`, `:33-35`, degree 5.
- $\dot N(u)$ is the time derivative of N along the flow. With L frozen in the step, $\dot N(u)=J(u)f(u)-Lf(u)$, where $J=\partial f/\partial u$.
  - **Locked (exact):** $J(u)f(u)$ is one forward-mode tangent, `jax.jvp(f, u; f(u))`, with no ε (`e31_run.py:1328-1334`; E36 §1).
  - The FD form $[f(u+\varepsilon f)-f]/\varepsilon$ with $\varepsilon=10^{-7}(1+\|u\|_2)/\|f\|_2$ (`E8/code/e8_step.py:25,218-226`) is the superseded Table-1 slope.

**Weights: pe_pfloor** (`E27/results/O1/sets/pe_pfloor.json`, installed by `E27/code/o1_gpu.py:285-313`; set name at `e31_run.py:85`, config `E31/code/gatecfg/config.json`). Coefficients are listed in ascending powers of x.

| polynomial | coefficients $c_0,c_1,\dots$ | json line |
|---|---|---|
| $E$ (deg 5) | 1.0, −0.7006085568297601, 0.23240144373267047, −0.04743911428204897, 0.006357145324864983, −0.00047864309651467636 | 2 |
| $P$ (deg 4) | 1.0, 0.2993914431702399, 0.03179288690291024, 0.0013247177024080976, 1.732677085788849e-05 | 10 |
| $EW_{n+1}$ (deg 4) | 0.6041666666666666, −0.2106321051310911, 0.045785521907819975, −0.006357145324864983, 0.00047864309651467636 | 17 |
| $EW_n$ (deg 4) | 0.4166666666666667, 0.007876792938414562, 0.0032219633176089075, 1.7326770857888504e-05, −1.535529376720026e-20 | 24 |
| $EW_{n-1}$ (deg 4) | −0.02083333333333332, 0.0021467553629163335, −0.00024365324097180786, 1.7872058900224447e-19, 3.439327982102047e-22 | 31 |
| $EW_d$ (deg 3) | −0.125, 0.029141248745794025, −0.004929879420749902, 0.0004786430965146763 | 38 |

- **Values at x = 0** (E(0) = 1): $W_{n+1}=29/48$, $W_n=5/12$, $W_{n-1}=-1/48$, $W_d=-1/8$. These match spec §8.2 and `E8/code/e8_weights.py:63`.
- **Poles of E** (json:47): $1.112756461670451\pm5.139273716300031i$, $3.449532353441982\pm2.5053971978458396i$, and $4.157020644472195$. So
  $$E(x)=\prod_j(1-x/p_j),$$
  and the leading coefficient checks: $-1/\prod_j|p_j|=-4.786\times10^{-4}$.
- **Design** (json:69): the polynomial-exact family, exact on every cubic in time for every x ($E\,D_J\equiv0$, $J=0..3$). Its denominator minimises $\sup_{[-2000,0]}|P/E-e^x|$ (P-floor 1.47e-4). Order 4.
- **The chord operator** (Newton matrix, frozen at the chord point $u_A$):
  $$A v = E v-\Delta t\,EW_{n+1}(J_Av-Lv)-\Delta t^2EW_d(J_A-L)J_Av.$$
  The f″ term is dropped (`e8_formulas.py:43-48`; `e10_reuse.py:327-332` with item 3 off).

## 3. The algorithm for one step

Code sign: $G_c(u)=F-\mathrm{Lhs}(u)$, with $|G_c|=|G_{\rm spec}|$ (`e8_formulas.py:8-9`). Each step is a fresh object (`E15/code/e15_gpu.py:538-550`, `run_step`).

**Family settings.** The case lists are in `e31_run.py:126-152`.
- **H**: the heaters and the hot bump.
- **S**: Taylor–Green, Kelvin–Helmholtz and the slab.
- **K**: the cloud and the blast.

**Steps 1–3: history, predictor, right side.**
1. **History and L.** Build $L$ at $u_n$, then $N_n$ and $N_{n-1}$ (`e10_reuse.py:376`).
2. **Predictor $u^0$.** On H (not the hot bump), S and K this is exact-L SBDF2 (`e8_step.py:117-158`):
   $$(I-\tfrac23\Delta tL)u^P=\tfrac23\big[2u_n-\tfrac12u_{n-1}+\Delta t(2N_n-N_{n-1})\big].$$
   - The right side is formed at lines 124-125.
   - ρ and m pass through. The energy row is solved by FGMRES(10), right-preconditioned, to relative residual $\tau_P=10^{-3}$, with maxiter 3000 (`E8/code/e6_core.py:62`) and a wall limit of 600 s (line 148).
   - Its preconditioner is energy-row Jacobi-CG of $(I-\tfrac23\Delta tL_\kappa)$ (frozen κ) to $10^{-3}$, maxit 3000 (lines 133-146).
   - $u_{n-1}$ is the step's own history node.
   - The predictor runs on ramp steps too (ruling 9; `RAMP_PREDICTOR = sbdf2`, `e31_run.py:916`).
   - **Hot bump:** $u^0=u_n$ (E16 arm ii; `e31_run.py:622-626`; `E27/code/e25_guard_band_copy.py:55`).
3. **Right side.** $F=P u_n+\Delta tEW_nN_n+\Delta tEW_{n-1}N_{n-1}$ (`F8`).

**Step 4: the heat-block preconditioner $M^{-1}$ (6c, temperature form).** Built once per step at $u_n$ (`e10_reuse.py:387`). It is applied as a right preconditioner inside GCRO.
- **Factors.** One factor per pole of E (`o1_gpu.py:199-280`, `MHeatR2`).
  - Real pole r: solve $(I-\tfrac1r\Delta tL_{\kappa,EE})$, coefficient vector $[1,-1/r]$.
  - Each complex pair $p,\bar p$: ONE complex solve with $[1,-1/p]$, then partial fractions: $z_E\leftarrow2\,\mathrm{Re}(A\,y_E)$ with $A=1/(1-p/\bar p)$ (lines 225, 274).
  - Order: the real factor first, then the pairs.
- **Each factor solve** is frozen-κ, energy-row, Jacobi-preconditioned CG to $\tau_{CG}=10^{-3}$, maxit 3000 (`o1_gpu.py:236-251`). The complex pairs use the same kernel in complex arithmetic (the COCG of spec §6.3). The diagonal comes from `jacobi_diag` (`e6_core.py:430-437`).
- **Richardson.** Then one exact-L Richardson correction: $w=w_0+M_{\rm fac}^{-1}\big(z-(I-s\Delta tL_{\rm exact})w_0\big)$ (`o1_gpu.py:259-264`). This is a second CG solve per factor.
- **Temperature form** (`E27/code/o1_gate.py:489-539`, asserted `"T"` at `e31_run.py:2736-2737`): ρ and m rows are identity, and
  $$\delta E=e_T+M_E^{-1}(r_E-e_T),\qquad e_T=\mathbf u\cdot\delta\mathbf m-\tfrac12|\mathbf u|^2\delta\rho+c_vT\,\delta\rho\ \text{ at }u_n.$$

**Step 5: pass 0.** True residual $G^0=G_c(u^0)$ (`e10_reuse.py:443`). Locked cost: 1 f plus 1 tangent (the slope). Item 5 is OFF, so there is no extrapolated pass-0 slope. Set $g_0=\|G^0\|$.
- **Scheme norm** (`e8_scheme.py:77-90`): $\|x\|=\big(\sum_i\sum_{\rm cells}(x_i/s_i)^2/(5N_{\rm cell})\big)^{1/2}$, with $s_i=\max|u_{n,i}|$.

**Step 6: Newton–chord loop.** At most 10 passes, `outer_cap` (`E8/code/e8_paths.py:59-60`; asserted at `e31_run.py:612-613`). Pass k:
- **(a) Solve $A\delta=G$ by GCRO(m = 10)** (`e10_reuse.py:90-198`, restart 10).
  - Tolerance: relative residual $\le\tau_{in}\|b\|$, with $\tau_{in}=3\cdot10^{-2}$ on H and $3\cdot10^{-3}$ on S and K (`E12/code/e12_gpu.py:48-49`; `e31_run.py:605`).
  - **Inner cap:** 100 new vectors per solve (`inner_cap`, `e10_reuse.py:121,134`). Hitting the cap is not a failure; the pass continues with the iterate it has.
  - **Kept space** $(U,C)$, $AU=C$, $C^TC=I$ (item 1). It is reused across the passes of one step and is fresh at every step (`Kept()` at `e10_reuse.py:409`).
  - Kept-space pair cap: $\max(10,\min(200,\lfloor10^{10}/(2\cdot8\cdot5N^3)\rfloor))$ (`e10_reuse.py:406-408`). That is 59 pairs at 128³ and 200 at 64³.
  - Appends are skipped when R is singular to 1e-14 (line 206); re-orthogonalised vectors with norm ≤ 1e-10 are dropped (line 234).
  - Item 2 (linear-residual update) is OFF: a true G is formed every pass.
- **(b) Chord products (locked = exact).** Each Krylov vector costs TWO tangents, $J_Av$ and $J_A(J_Av)$ (`e31_run.py:1336-1341`; item 3 off, `:636`).
  - Chord point $u_A=u_n$ on H and S.
  - On K the chord is rebuilt every pass at the current iterate, $f(u^k)$ reused, and the kept space cleared every pass (`e12_gpu.py:455-468`, `StepRB`).
- **(c) Update and residual.** $u^{k+1}=u^k+\delta$, then the true residual $G(u^{k+1})$ (1 f plus 1 tangent), then the stop rule (`e10_reuse.py:471-526`).

**Step 7: the stop rule (E1 + guard + fail-safe + stall2g + divergence guard; band OFF).** These are applied in the order the code tests them (`e15_gpu.py:269-337` wrapped by `e25_guard_band_copy.py:177-232`, then stall2g at `e31_run.py:466-516`). Let $d_k=\|\delta_k\|$ (scheme norm) and $\rho_k=d_k/d_{k-1}$.
- **Divergence guard:** if $g_k>10g_0$ or $g_k$ is non-finite, the step fails at once with `FAIL_divergence_guard` (`e31_run.py:488-494`).
- **E1:** accept if $\hat s=\rho d_k/(1-\rho)\le0.1\,e_{\rm est}$, where $\hat s=\infty$ when $\rho\ge0.9$ (`e15_gpu.py:290-295,325`).
  - It needs two updates, so it cannot fire on pass 1.
  - $e_{\rm est}$ is the raw estimate at the current iterate.
- **Guard:** E1 is refused unless $g_k\le c\,g_0$, with $c=10^{-3}$ on H and S and $10^{-2}$ on K (`e25_guard_band_copy.py:50-55,162-175`; `e31_run.py:155`). A refused pass falls through to the next clauses.
- **Fail-safe:** accept `S0_rel1e-6` if $g_k\le10^{-6}g_0$ (`e15_gpu.py:275,327`).
- **Floor:** once registered (next bullet), take $\text{floor}=\min_{j\ge1}g_j$.
  - If $\text{floor}\le10^{-3}g_0$ (`FLOOR_MAX`, line 272), accept `S0_floor_passes` when $g_k\le10\cdot$floor (fac 10, line 275).
  - If $\text{floor}>10^{-3}g_0$, the step fails with `FAIL_floor_gt_1e-3` (line 334).
- **stall2g:** the floor is registered only after TWO consecutive passes with $g_k\ge0.9\,g_{k-1}$. The first such pass is deferred (`e31_run.py:497-513`).
- **Band:** OFF, asserted (`e31_run.py:614,2606-2608`). The θ clause is off (`:616`).
- **Pass cap:** no acceptance after 10 passes gives `cap_hit`, which is a failure.
- **Failure kinds:** `FAIL_floor_gt_1e-3`, `cap_hit`, `nonfinite`, `nonfinite_before_solve` (`e15_gpu.py:60`), plus `FAIL_divergence_guard` (`e31_run.py:475-477`).

**Error estimate $e_{\rm est}$ (as coded, ruling 11).** From `e8_formulas.py:51-67` via `e12_gpu.py:657-720`: $e_{\rm est}=\|\tfrac{7}{1440}\Delta t\cdot D_4\|$, where $D_4\approx\Delta t^4N^{(4)}$ is the confluent difference (the 7/1440 is defined at line 13).
- **Steps with $N_{n-2}$:** $D_4=4\Delta t\dot N_{n+1}-\tfrac{22}{3}N_{n+1}+12N_n-6N_{n-1}+\tfrac43N_{n-2}$.
- **Step-1 form** (ramp steps and the first step at Δt): $D_4=12\Delta t\dot N_{n+1}-30N_{n+1}+24N_n+24\Delta t\dot N_n+6N_{n-1}$.

**Step 8: accept or reject.** There is no step-size control and no retry.
- **Accepted clauses:** E1, `S0_rel1e-6`, `S0_floor_passes`.
- **A failed clause ends the cell.** The last accepted state is saved as `lastgood`, the status is `failed_step`, and the clause is recorded (`e31_run.py` march loop near `:2369-2374`).
- **The returned f and slope belong to the returned u.** If the last true G was not at the returned u, one extra counted G is formed (`e10_reuse.py:532-536`).

**Step 9: what is carried to the next step** (`e31_run.py:2376-2379`):
- the history $\{u_{n-1},f_{n-1},u_n,f_n,u_{n+1},f_{n+1}\}$ (f values stored; N is re-formed with the next L);
- the last 3 raw $e_{\rm est}$ (only used in the logged `e_guarded`; no clause reads it; `e15_gpu.py:286-288`);
- `mem` = {} (item 5 off).

Nothing else is carried: L, the weights at x, the kept space, the heat factors and the rule state are all per step.

## 4. The start: the ramp (ruling 23; spec §4.2)

- **Sizes.** Over $[t_0,t_0+\Delta t]$ the step sizes are $h_r,h_r,2h_r,\dots,\Delta t/2$, with $h_r=\Delta t/2^K$ and $K=\max\big(1,\lceil\log_2(M/8)\rceil\big)$ (`e31_run.py:163,274-280`; `H_RAMP = 8.0`).
  - That is K+1 ramp steps, and the sizes sum to Δt (asserted).
  - M is in units of $\Delta t_{\rm RK3}$, or $\Delta t_{\rm cond}$ on the hot bump.
- **First ramp step: the ts1 history at size $h_r$** (`taylor_hist`, `e31_run.py:893-905`): $u_{-1}=u_0-h_rf_0$, $f_{-1}=f_0-h_rJf_0$. Under the exact base, $Jf_0$ is one tangent, counted in the start (`:2716-2722`). This gives $N_{-1}=N_0-h_r\dot N_0$ exactly.
- **Later ramp steps** use history $(u_0,f_0)$ at $t_0$ and the previous ramp state with its slope (`:2196`). Every step's history spacing therefore equals that step's size.
- **Predictor and estimate on ramp steps.** The predictor is SBDF2 (ruling 9; hot bump $u^0=u_n$). $e_{\rm est}$ uses the step-1 form, keeping the ts1 node (ruling 10).
- **Resets.** At every change of size, and at the switch to Δt, `size_change_reset` runs (`:920-937`). It clears the e-floor history and logs one line. Everything else is per step by construction.
- **March.** From $t_0+\Delta t$ with history $(u_0,f_0)$, $(u(t_0+\Delta t),f,Jf)$ (`:2245`). The first step at Δt uses the step-1 estimator; later steps use the 4-difference.
- The ramp's f is logged apart. The RK3 start is forbidden: every RK3 builder raises (`:452-460`).
- The spec text that M is in $\Delta t_{\rm RK3}$ units matches the code (spec §4.2).

## 5. Reconstruction, Riemann solver, limiters

- **Reconstruction (locked):** linear upwind-5 on every case. It is WENO5's slices and polynomials with fixed weights $d=(1/10,6/10,3/10)$ (`E17/code/e17_gpu.py:226-243`; `E26/code/e26_gpu.py:58`). The runner asserts the live stencil equals the entry's arm (`e31_run.py:580-581`).
  - The lane swaps only the stencil. The recorded setup keeps `reconstruction_variable: CHAR-PRIMITIVE`.
  - **WENO5-Z** (Borges 2008, exponent 1, ε = 1e-30; `e31_run.py:1410-1425`) is held pending the WENO fix.
  - **Weak heater:** both reconstructions are run as arms (spec v2.4 §1 status).
- **Riemann solver:** HLLC with EINFELDT signal speeds. This is from the local copies of `numerical_setup.json` for H1, BLOBcm, KHr, KHm and SLABprm (`E35/data/exp/.../setup/numerical_setup.json:11-12`) and from the runner's HLLC assertion (`e31_run.py:1486`). It was not checked locally for TGV, HOT, Q1a or B2.
- **Dissipative fluxes:** CENTRAL4 reconstruction and derivative stencils (`numerical_setup.json:17-21`).
- **Positivity:** JAX-Fluids positivity limiters on ("lane limiters on"). That is the NASA flux limiter with UNIFORM partition, an interpolation limiter, and no velocity limiter (`numerical_setup.json:22-27`; recorded in every entry's `recon_info.positivity_readback`). There is no other clipping (`clipping: none`). This is finite volume, so there is no dealiasing.

## 6. f-count laws and FD-equivalent cost

**Locked (exact products), per scheme step** (`e31_run.py:796-803`, checked against the counters on every step):

$$n_f=n_p+1,\qquad n_{\rm tan}=(n_p+1)+2n_K.$$

Here $n_p$ is passes and $n_K$ is Krylov vectors over all passes. Each true residual costs 1 f plus 1 tangent (the slope), and each Krylov vector costs 2 tangents. The start adds the ts1 history (1 f + 1 tangent) and its ramp steps, which follow the same law.

The superseded FD law (spec §2) was $f=2(n_p+1)-\delta+c_vn_K$, with $c_v=1$ on H and 2 on S and K (`e31_run.py:154,283-301`).

There are two FD-equivalent conventions in the sources. They are not the same:
- **(i) E36 §3, as coded** (`e31_run.py:1352-1359`, `e36_accounting` near `:2117-2150`):
  - $f_{\rm eq}=\sum[2(n_p+1)-\delta+c_vn_K]$, with δ = 1 on H steps after the first regular step, plus 2 for the ts1 history;
  - $W_{\rm eq}=W_{\rm true}-n_{\rm tan}t_{\rm tan}+(f_{\rm eq}-f_{\rm true})t_f$.
  - $t_{\rm tan}/t_f$ is measured per cell: interleaved, median of 11 (`tangent_cost`, `:1223`).
- **(ii) Ruling 25, as read by the coordinator:** each tangent counts as ONE f, and the tangent wall share is divided by 3:
  - $f_{\rm eq3}=f_{\rm true}+n_{\rm tan}$;
  - $W_{\rm eq3}=W_{\rm true}-n_{\rm tan}t_{\rm tan}+n_{\rm tan}t_{\rm tan}/3$.
  - Raw and FD-equivalent columns are both reported.
  - The ruling says this is implemented in the WINS lane, but it is not in `e31_run.py` as read (see D1).

## 7. Constants

| constant | value | file:line |
|---|---|---|
| weight set | pe_pfloor | `E31/code/e31_run.py:85`; `E31/code/gatecfg/config.json:2` |
| E, P, EW coefficients, poles | §2 table | `E27/results/O1/sets/pe_pfloor.json:2,10,17,24,31,38,47` |
| $W(0)$: 29/48, 5/12, −1/48, −1/8 | — | `E8/code/e8_weights.py:63` |
| heat form | T | `E31/code/gatecfg/config.json:3`; `e31_run.py:2736-2737` |
| FD ε (superseded slope / chord) | $10^{-7}(1+\|u\|_2)/\|v\|_2$ | `E8/code/e8_step.py:25` |
| predictor | exactL_pc (SBDF2) | `E8/code/e8_paths.py:59` |
| $\tau_P$ (predictor FGMRES) | 1e-3 | `e8_paths.py:59`; asserted at `e31_run.py:613` |
| predictor FGMRES restart, wall | 10, 600 s | `e8_step.py:148`; `e6_core.py:62` |
| $\tau_{CG}$ (predictor PC) | 1e-3 | `e8_paths.py:59` |
| $\tau_{CG}$ (heat factors) | 1e-3 | `e8_paths.py:60`; `e10_reuse.py:387` |
| CG / FGMRES maxit | 3000 | `E8/code/e6_core.py:62` |
| Richardson corrections per factor | 1 | `E27/code/o1_gpu.py:259-264` |
| GCRO restart m | 10 | `e8_paths.py:60` (`restart`) |
| pass cap | 10 | `e8_paths.py:60` (`outer_cap`) |
| inner cap (new vectors per pass) | 100 | `e8_paths.py:60` (`inner_cap`); `E10/code/e10_reuse.py:121` |
| $\tau_{in}$ H / S / K | 3e-2 / 3e-3 / 3e-3 | `E12/code/e12_gpu.py:48-49`; `e31_run.py:605` |
| kept-space pair cap | max(10, min(200, 1e10/(2·8·5N³))) | `e10_reuse.py:406-408` |
| GCRO singular / drop thresholds | 1e-14 / 1e-10 | `e10_reuse.py:206,234` |
| E1 factor | 0.1 | `E15/code/e15_gpu.py:302,325` |
| E1 contraction bound | ρ < 0.9 | `e15_gpu.py:295` |
| fail-safe relative | 1e-6 | `e15_gpu.py:275` |
| floor factor / floor max | 10 / 1e-3 | `e15_gpu.py:275,272` |
| stall threshold (floor, stall2g) | 0.9 | `e15_gpu.py:311`; `e31_run.py:497` |
| stall2g consecutive passes | 2 | `e31_run.py:499` |
| divergence guard | $g>10g_0$ | `e31_run.py:488` |
| guard c H / S / K | 1e-3 / 1e-3 / 1e-2 | `e31_run.py:155`; `E27/code/e25_guard_band_copy.py:50-55` |
| floor band | OFF (lo 1e-3, hi 2e-3 if on) | `e25_guard_band_copy.py:66`; `e31_run.py:2606` |
| $e_{\rm est}$ constant | 7/1440 | `E8/code/e8_formulas.py:13` |
| $e_{\rm est}$ history kept | 3 | `e31_run.py:2378` |
| ramp $H_{\rm ramp}$ | 8 ($K=\max(1,\lceil\log_2(M/8)\rceil)$) | `e31_run.py:163,276` |
| linear weights d | 0.1, 0.6, 0.3 | `E17/code/e17_gpu.py:240,525`; `E26/code/e26_gpu.py:58` |
| WENO5-Z ε (held) | 1e-30 | spec §1; `e31_run.py:578` |
| tangent-cost timing | median of 11, interleaved | `e31_run.py:1223-1240` |
| deterministic XLA flag | on | `e31_run.py:58-62` |
| converged-solve mode (Table B only, not production) | $\|\delta\|\le10^{-12}$, or $\le10^{-9}$ and $\ge0.5\|\delta_{prev}\|$; cap 50 | `e31_run.py:527-528`; ruling 8 |
| norm scales | $s_i=\max|u_{n,i}|$, weight $1/(s_i\sqrt{5N_{\rm cell}})$ | `E8/code/e8_scheme.py:81-86` |

## 8. Not locked yet

- **Stage 1 (start):** trimmed per spec v2.4 §5.0 and ruling 18, on the exact base.
  - Candidates: the ramp (default and in use, ruling 23), Hermite plus ramp fallback, ts2, two Hermite half-steps (`+herm2`), and the oracle as comparator.
  - Reading rule §5.4.
- **Stage 2 (denominator):** pe_run ($E=(1-\gamma x)^5$, γ = 0.2780538411) against pe_pfloor. pe_pfloor stays until then (spec §6).
- **Stage 3:** the rerun with the approved start and set. Block orthogonalisation is parked until after Stage 1 (ruling 22). The slope ε item of §7(ii) is moot under exact products.
- **Stage 4:** the quartic blend at θ = 0.6 and θ = 0.7 (spec §8; ruling 3).
- **E1 factor** 0.3 or 1 (`+e1f03`, `+e1f1`) and the **FFT heat preconditioner** (`+fftpc`). Both are under test (ruling 19). They are defined in `E31/code/WINS/wins_arms.py:3-7` and are not yet wired into `e31_run.py` as read.
- **WENO fix:** `+fwr_p`, `+fwr_n`, `+fwr_fix` (frozen weights in the residual within a step) and `+sweno<k>` (smoothed weights). They are defined in `e31_run.py:1526-1556`; held.
- **The FD-equivalent denominator** (the accounting convention): see §6 and D1.

## 9. Pre-Stage-1 base (PENDING)

Per ruling 25 and the coordinator. These join the locked base only after their runs are approved. Then this document is reissued as the full locked scheme.

| pending item | what runs | decision criterion |
|---|---|---|
| **PENDING: E1 accept factor**, 0.3 or 1 (now 0.1) | every case, exact base, GPU (ruling 19) | joins only if it wins on **every** case (ruling 25 lock rule) on the tri-objective: no ceiling lost, error not worse, lower FD-equivalent f and wall |
| **PENDING: FFT heat preconditioner** (factor COCG preconditioner Jacobi → diagonally scaled FFT at mean face κ and mean D; same τ, factors and Richardson) | every case, exact base, GPU | same: wins on every case |
| **PENDING: WENO fix**, frozen weights in the residual within a step (`+fwr_p`, `+fwr_n`, `+fwr_fix`) or smoothed weights (`+sweno<k>`) | WENO-needing cases: cloud, blast, slab, weak heater | Sanaa's approval. Expected evidence: the WENO5-Z rungs that failed under the exact base (cloud 1×, blast step 201) complete, and accuracy is measured against the WENO5-Z references. If approved, WENO5-Z returns on those cases |
| **PENDING: spatial-resolution verdicts, per case** (priority over the WENO fixes, ruling 24) | the convergence checks, e.g. the cloud at 128³ (`BLOBcm_128`, CDX lane, jobs 25873102–108) | a per-case verdict that the grid resolves the window's physics. Until then each case's rows carry the grid as a stated limitation |

**Accounting rule for the pre-Stage-1 tables** (ruling 25, the coordinator's reading; Sanaa may correct it):
- every JVP tangent counts as ONE FD-equivalent f;
- the tangent wall share is divided by 3: $f_{\rm eq3}=f_{\rm true}+n_{\rm tan}$, $W_{\rm eq3}=W_{\rm true}-\tfrac23n_{\rm tan}t_{\rm tan}$;
- raw and FD-equivalent columns are both printed.

## Discrepancies (listed, not resolved)

- **D1. FD-equivalent accounting.**
  - Ruling 25 (tangent = 1 f, tangent wall ÷ 3) differs from E36 §3, which is what `e36_accounting` and `fd_equiv` compute (`e31_run.py:1352-1359`, `:2148`). E36 §3 uses the family FD law, and its wall replaces the tangent wall by $(f_{\rm eq}-f_{\rm true})t_f$.
  - On S and K the two f counts coincide. On H they differ, because the FD law has $c_v=1$ (item 3 lagged) and δ (item 5).
  - Ruling 25 says $f_{\rm eq3}$ / $W_{\rm eq3}$ are "implemented (WINS lane)". No such code was found in `e31_run.py` or `code/WINS/` as read.
- **D2. Spec Table 1 still states FD products, the FD slope and item 5.** Today's rulings (exact products; ruling 20 drops item 5) and E36 §1 supersede it. The spec text has not been updated, and the spec is not to be edited.
- **D3. Reconstruction on the exact base.**
  - Today's instruction is linear upwind-5 on all cases, with WENO5-Z held.
  - The runner enforces E36 §1.1 instead. With `+e36`, `assert ("weno5z" in opts) == (case in E36_WENO)` (`e31_run.py:2637`, list at `:1308`) makes WENO5-Z mandatory on cloud, blast, slab, weak heater and the 128³ cloud. Linear weights there need the `+lin` token (`:2634-2635`).
  - Spec v2.4 Table 1 says "linear (WENO5-Z pending exact products)" for K. E36 §1 says WENO5-Z on four cases.
- **D4. GCRO kept space.**
  - Spec Table 1 and §4.2a say "kept space across passes, cleared at every change of step size".
  - The code creates a fresh kept space at every step (`e10_reuse.py:409`), so it is cleared at every step, not only at size changes. Equivalently, it is never carried across steps.
- **D5. e-floor history at a size change.**
  - Spec §4.2a says rescale by $(\Delta t_{\rm new}/\Delta t_{\rm old})^5$ (clearing also admitted).
  - The code clears it (`size_change_reset`, `e31_run.py:937`).
  - That history only enters the logged `e_guarded` (`e15_gpu.py:286-288`). No clause reads it, because E1 uses the raw $e_{\rm est}$ (`:325`).
- **D6. Heat-block notation.**
  - Spec Table 1 writes $(I-\gamma\Delta tL_{EE})^{-1}$, which is pe_run's single real pole.
  - pe_pfloor's code applies five pole factors: one real, plus two complex pairs by partial fractions (`o1_gpu.py:199-280`). There is no single γ.
- **D7. The runner is being edited concurrently.** `e31_run.py` has 490 uncommitted inserted lines (WRES / CDX). It was 2677 lines at the start of this audit and 3151 at the end, so cited line numbers may drift.
- **D8. The CDX case `BLOBcm_128` is in the runner but not in spec §1.** The runner says so itself (`e31_run.py:148-151`).
