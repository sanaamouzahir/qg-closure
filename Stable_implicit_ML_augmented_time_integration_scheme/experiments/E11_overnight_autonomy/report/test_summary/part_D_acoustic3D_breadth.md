# Part D — The acoustic factor in 3D, and case breadth

This part covers two weekend studies.

- **The acoustic factor in the preconditioner, in 3D** (lane A1, folder `experiments/E29_acoustic_factor_3D`). Tests D1–D22.
- **Case breadth for the provisional base** (lane R1, folder `experiments/E30_case_breadth`, findings in `E27_order4_recovery/report/R1_findings.md`). Tests D23–D35.

Sources: each study's `LOG.md`, `spec/`, `report/` and `results/` files, the code, `ALL_RUNS_TABLE.md` (rows 240 A1 to 245 A1, and section 12) and `docs/INCIDENT_LOG.md`. Some numbers are in no LOG and were read straight from the result files. Those places say "from the result file". "Not recorded" means no file I read holds the value. The last section lists the discrepancies.

---

## D0. Definitions used throughout this part

**State and grid.** Every 3D case sits on the periodic unit box $[0,1]^3$, so $\Delta x = 1/N$. The state is the conserved vector $u=(\rho,m_x,m_y,m_z,E)$. The gas has $\gamma = 5/3$, $R = 0.6$ and $c_v = 0.9$, with constant $\mu = 10^{-6}$ and $\kappa=\kappa_0T^3$.

**$f$.** $f$ is the JAX-Fluids right-hand side: HLLC flux with Einfeldt speeds, and reconstruction on characteristic primitives with **linear** upwind-5 weights $d=(1/10,6/10,3/10)$. Positivity limiters are on. Viscous (CENTRAL4) and heat terms are included. Precision is float64, with no clipping. $L$ is the exact heat Jacobian at $u_n$ (a JVP, $\kappa'$ included), and $N=f-Lu$.

**$h_{\rm RK3}$.** This is JAX-Fluids' own RK3 step at CFL 0.5 on the most restrictive limit, read from the state. JAX-Fluids computes the acoustic limit as $0.5\,\Delta x/\max(|u|+|v|+|w|+3c)$ (`p3_cases.dt_limits`). Every $\Delta t$ is written $M\times h_{\rm RK3}$.

**Acoustic CFL.** In E29 it is $(c+|\mathbf u|)_{\max}\Delta t/\Delta x$, computed at the start state (`e29_step.acoustic_cfl`). E30 did not record it. E30 gives the ratio of the acoustic limit to $h_{\rm RK3}$ instead.

**Heat $|x|_{\max}$.** E29 records two estimates, from 2026-10-10 02:01 onward:
- the stencil estimate $\Delta t\,(56/27)\max|{\rm diag}\,L_{EE}|$ (frozen $\kappa$);
- a 20-iteration power estimate of the exact $L$ energy block.

**The step (implicit slope), as coded** (`e29_step.F8w / Lhs8w / A8w`; the E26/E15/E10 production code on the GPU), with $x=\Delta tL$:

$$E(x)u_{n+1}-\Delta t\,EW_{n+1}(x)N(u_{n+1})-\Delta t^2\,EW_d(x)\dot N(u_{n+1}) = P(x)u_n+\Delta t\,EW_n(x)N_n+\Delta t\,EW_{n-1}(x)N_{n-1}.$$

- Each polynomial is evaluated by Horner in $x$.
- The FD slope is $\dot N(u)=[f(u+\varepsilon f)-f]/\varepsilon - Lf$, with $\varepsilon=10^{-7}(1+\|u\|)/\|f\|$.
- The residual is $G(u)=F-{\rm Lhs}(u)$. Each true $G$ costs 2 $f$.
- The chord is frozen at $u_n$: $Av = E(x)v-\Delta t\,EW_{n+1}(x)(J_nv-Lv)-\Delta t^2EW_d(x)(J_n J_nv - LJ_nv)$. Each $Av$ costs 2 FD products, i.e. 2 $f$.
- The predictor is exact-$L$ SBDF2, $(\tfrac32I-\Delta tL)u^P = 2u_n-\tfrac12u_{n-1}+\Delta t(2N_n-N_{n-1})$, solved by FGMRES to $\tau_P=10^{-3}$.
- The Krylov solver is GCRO(10), keeping its space across passes (item 1). Inner tolerance $\tau_{in}=3\cdot10^{-3}$ (Taylor–Green family). Caps: 10 passes, 100 inner iterations.

**Weight sets** (coefficient lists in `E27 results/O1/sets/*.json`; option B in `ALL_RUNS_TABLE` §1.1). All three share the $x\to0$ values $W_{n+1}(0)=29/48$, $W_n(0)=5/12$, $W_{n-1}(0)=-1/48$, $W_d(0)=-1/8$.
- **Option B:** $E=(1-\gamma x)^5$ with $\gamma=0.2780538411$.
- **pe_run** ("polynomial-exact, running denominator"): the same $E$ and $P$, with numerators chosen so the step is exact on every cubic-in-time solution for every $x$.
- **pe_pfloor** (the provisional base, sha `79139cbf…`): polynomial-exact numerators over a degree-5 $E$ with two complex pole pairs and one real pole. The poles are $1.1128\pm5.1393i$, $4.1570$ and $3.4495\pm2.5054i$.

**Heat preconditioner "6c".** There is one factor solve $(I-\gamma_j\Delta t L_\kappa)$ per pole of $E$ (frozen-$\kappa$ energy-row Jacobi-CG at $\tau_{CG}=10^{-3}$). Each solve is followed by one exact-$L$ Richardson correction, $w=w_0+M_\kappa^{-1}(r-(I-\gamma\Delta tL)w_0)$. A complex pole pair gets one complex solve.
- **Production form:** the block acts on the energy row; $\rho$ and $m$ pass through.
- **Temperature form** (the E29 finding, D10): keep $\delta\rho,\delta m$ and set $\delta E = M_{EE}^{-1}(r_E-e_T)+e_T$, with $e_T=\mathbf u\cdot\delta\mathbf m-\tfrac12|\mathbf u|^2\delta\rho+c_vT\delta\rho$ evaluated at $u_n$.

**Stop rule "E1 + guard + floor band"** (`e15_gpu.E1Rule`, `e25_guard`).
- Let $d_k$ be the update norms and $\rho=d_k/d_{k-1}$. The remaining Newton error is estimated as $\hat s=\rho\,d_k/(1-\rho)$ (for $\rho<0.9$).
- Accept when $\hat s\le0.1\,e_g$. Here $e_g=\max(e,\ \text{last 3 accepted }e,\ 10^{-7}\|G^0\|)$ and $e=\|(7/1440)\Delta t^5N^{(4)}\|$ from divided differences.
- The guard also requires $\|G_k\|\le c\|G^0\|$: $c=10^{-3}$ for the Taylor–Green family, $10^{-2}$ for the blast family.
- Fail-safe (the ruled rule): accept at $\|G\|\le10^{-6}\|G^0\|$ (clause "S0_rel1e-6"), or at $10\cdot$floor only if floor $\le10^{-3}\|G^0\|$.
- Floor band: one rescue pass at $\tau_{in}/10$ when $10^{-3}<$ floor $\le2\cdot10^{-3}\|G^0\|$.
- Otherwise the step fails ("FAIL_floor_gt_1e-3", "cap_hit", "nonfinite").

**Start interval.** RK3 runs over the first interval with $\lceil M\rceil$ substeps of $\Delta t/\lceil M\rceil$, plus 3 $f$ for the history. So a march of "$N$ intervals" is 1 start interval plus $N-1$ scheme steps, and it ends at $t_0+N\Delta t$.

**Production norm** (`e6_scheme.Norm`, used for every error and every $G$). Each field is scaled by $s_i=\max|u_{{\rm ref},i}|$ over all cells:

$$e=\Big[\frac{1}{5N^3}\sum_{i=1}^{5}\sum_{\rm cells}\Big(\frac{u_i-u_{{\rm ref},i}}{s_i}\Big)^2\Big]^{1/2}.$$

That is the per-field RMS over all cells divided by max|ref|, then the RMS over the 5 fields. There is no mask; the population is every cell.

**Orders.** $p=\ln(e_2/e_1)/\ln(\Delta t_2/\Delta t_1)$, always at a common end time. "Production order" includes the solver error. "Scheme order" uses a tight solve.

**Machines.**
- Laptop: CPU, JAX with 2 threads. Walls flagged "LOADED" (≈93 % CPU) are not comparable. Cells that spanned the 04:03–13:04 EDT sleep have VOID walls.
- GPU: ORCD, one NVIDIA L40S per job. E29 used mit_normal_gpu (nodes node3511, node4205) or mit_preemptable (node4503). E30 used mit_preemptable (node4208, node4505, node4402) or mit_normal_gpu (node3008). The deterministic flag `--xla_gpu_deterministic_ops=true` was on.

---

# Study 1 — The acoustic factor in the preconditioner, 3D

**The object under test** (`e29_ops.py`, `e29_step.AcPrec`).

- **The heat-only base** leaves the factor $\mu(z)=1-\tfrac{29}{48}z+\tfrac18z^2$ on every mode, with $z=\Delta t\lambda(J-L)$. This factor is indefinite past $|{\rm Im}\,z|=2\sqrt2$. The spec predicted that GCRO stalls from acoustic CFL ≈ 2.
- **The acoustic factor** is $M^{-1}r\approx A_{lin}^{-1}r$, computed by $k$ flexible GMRES iterations on $A_{lin}$ from zero. The GMRES is right-preconditioned by the product $P^{-1}=\mu(B_P)^{-1}M_{heat}^{-1}$, heat factors first. It runs in the production norm weights.
- **The linear chord.** With $x=\Delta tL$ and $B=\Delta tL_{lin}$:

  $$A_{lin}=E(x)-EW_{n+1}(x)B-EW_d(x)B(x+B).$$

  It is evaluated in ONE Horner pass over the combined coefficients from 2026-10-10 00:36: 6 $x$-applications and 2 $L_{lin}$ per product. Before that it took 13 $x$-applications.
- **$L_{lin}=L_{conv}+L_{visc}$, frozen at $u_n$.**
  - "Cell" form (`ConvLin`): $L_{conv}v=\sum_d[-D6_d(A_dv)+\delta^6_d(|A_d|v)/(60\Delta x)]$. $A_d$ is the cell Euler flux Jacobian. $|A_d|v=p_d(A_d)v$, with $p_d$ the quadratic that interpolates $|\lambda|$ at $u_d-c,\,u_d,\,u_d+c$. $D6$ is the 6th-order central derivative and $\delta^6$ the undivided 6th difference.
  - "Face" form (`ConvFace`): the exact JVP of a replica residual — primitive linear upwind-5 reconstruction plus a Roe flux with $|A|$ frozen at the base face Roe averages.
  - $L_{visc}$ is the JVP of the production viscous residual on the laptop. It is off on the GPU.
- **$B_P=\Delta tL_{ac}$**, the heat-consistent at-rest acoustic operator with central-6 $D$:

  $$L_{ac}(\delta\rho,m,\delta E)=(-\nabla\!\cdot m,\ -\nabla\pi,\ -\nabla\!\cdot(\eta m)),\qquad \pi=\alpha\delta\rho+\beta\delta E,$$

  with $s=\Delta t|{\rm diag}L_{EE}|$, $w=s/(1+s)$, $\alpha=wp/\rho$, $\beta=(1-w)(\gamma-1)$ and $\eta=(1-w)h+wp/((\gamma-1)\rho)$.
- **One complex solve.** $\mu(B_P)=\tfrac18(B_P-a)(B_P-\bar a)$, with $a=\tfrac{29}{12}+i\sqrt{8-(29/12)^2}=2.416667+1.469599i$. For real $r$:

  $$\mu(B_P)^{-1}r=\frac{1}{a_2\,{\rm Im}\,a}{\rm Im}\big[(B_P-a)^{-1}r\big],\qquad a_2=\tfrac18.$$

  This replaces the two-solve partial fractions $[(B_P-a)^{-1}-(B_P-\bar a)^{-1}]r/(a_2(a-\bar a))$.
- **The shifted solve** reduces to one complex scalar Helmholtz equation, solved by COCG to $\tau_{ac}$ with an FFT inverse at mean coefficients as conditioner (GMRES fallback):

  $$S\pi=\pi-g^2\textstyle\sum_d[\alpha D_dD_d\pi+\beta D_d(\eta D_d\pi)]={\rm rhs},\qquad g=\Delta t/a.$$

  The remaining fields follow by back-substitution: $m=-(q_m+\Delta t\nabla\pi)/a$, $\delta\rho=-(q_\rho+\Delta t\nabla\!\cdot m)/a$, $\delta E=-(q_E+\Delta t\nabla\!\cdot(\eta m))/a$.

**Arm names.**
- "H": production heat-only (6c in production form).
- "HT": heat-only in temperature form.
- "AC $k$": the acoustic factor with $k$ GMRES iterations; $k=1$ is the plain product.
- "face" / "cell": the $L_{conv}$ form.
- "bp=a": E28 candidate (a), an at-rest $B_P$ with upwind-type $|\hat A|$.
- "bp=ac": the same with dissipation speed rescaled to the adiabatic $c$.
- "bp=f2k": Doppler-boosted.

The laptop step uses the full chord: the $W_d$ term is kept (item 3 OFF) on every case. That deviates from the heaters' production items (1, 3, 5) and is declared in the LOG.

---

## D1. One complex solve vs two, 1D

**Goal.** Does the ruled one-solve form of $\mu(B_P)^{-1}$ equal the two-solve partial fractions to round-off? What does it save?

**What it does.**
- Uses E28's 1D operators read-only (`code/p1_onesolve_1d.py`).
- At each state and CFL: builds the step at the start pair and applies $\mu^{-1}$ both ways, with three variants of the shifted solve: F1 with exact scalar LU, F1 with Jacobi-COCG at $10^{-6}$, and F2 (Doppler elimination with exact scalar LU).
- Right sides: the step's $q=H^{-1}G^0$ (production heat block) and a fixed white-noise vector.
- Then runs one full isolated GCRO(10) inner solve with each form (F1, COCG $10^{-6}$, cap 100).
- Addendum (`p1_onesolve_exh.py`): the same GCRO comparison with the exact heat block (CG $10^{-10}$), one change.

**Equations.** The one-solve and two-solve formulas above. Metrics:
- max-norm relative difference $\max|z_1-z_2|/\max|z_2|$;
- backward error $\|\mu(B)z-q\|_2/\|q\|_2$ against the dense $\mu(B)$;
- GCRO solution difference $\max|\delta_1-\delta_2|/\max|\delta_2|$.

**Case and grid.** E28's 9 1D states, $N=128$, $\Delta x=1/128$:
- waves at rest with heat ratio 0, 30 and 1000;
- spot at rest, heat 30;
- wave in Mach-0.3 flow with heat 0 and 30;
- wave in Mach-0.7 flow with heat 0 and 30;
- spot in Mach-0.3 flow, heat 30.

The state formulas are defined in E28, not re-read here.

**Time steps.** Acoustic CFL 1, 4, 8, 16 and 32. $M$ depends on the state, for example wave at rest heat 0: $M$ = 1.1/4.4/8.9/17.8/35.6; heat 30: 33.3–1066.7; heat 1000: 1111–35 556. Absolute $\Delta t$ is not tabled.

**Simulation time.** None (step-1 right side, no march).

**Error.** Not an accuracy test. The one-vs-two difference and the backward error are listed above.

**Cost.** Shifted solves and scalar $S$ matvecs, counted. Wall is the median of 5 repeats on the laptop.

**Results.**

| quantity | value |
|---|---|
| worst one-vs-two max-norm difference, 270 cells | 2.11e-16 |
| backward errors, exact scalar solves | equal for both forms; 1e-16 … 2.5e-13 |
| worst backward error with COCG $10^{-6}$ (both forms) | 1.26e-4 (CFL 32, white) |
| shifted solves / $S$ matvecs | exactly halved (e.g. F1 COCG, CFL 16, $H^{-1}G^0$: 52 → 26) |
| GCRO, unheated states (15 cells) | identical iteration counts |
| GCRO, heated states, production heat CG $10^{-3}$ | counts differ by 1–3; solutions differ up to O(1) relative |
| laptop wall per $M^{-1}$ | 10–45 % lower (LOG; laptop loaded) |

Exact-heat addendum (heat CG $10^{-10}$), from `results/P1/onesolve_1d_exH.json`:

| state | CFL | GCRO its two / one (COCG $10^{-6}$) | (exact LU) | solution difference |
|---|---|---|---|---|
| wave rest, heat 30 | 4 / 8 | 5/5, 15/15 | 5/5, 15/15 | 1.8e-5 … 7.2e-4 |
| spot rest, heat 30 | 4 / 8 | 11/11, 28/28 | 11/11, 28/28 | 4.4e-6 … 4.7e-3 |
| wave Mach 0.3, heat 30 | 4 / 8 | 51/51, 59/59 | 50/50, 59/59 | 5.4e-5 … 2.6e-4 |
| wave Mach 0.7, heat 30 | 4 / 8 | 74/74, 88/88 | **69/71**, 88/88 | 9.5e-5 … 1.0e-2 |
| spot Mach 0.3, heat 30 | 4 / 8 | 89/89, 100/100 (cap) | 89/89, 100/100 (cap) | 1.9e-5 … 2.5e-4 |
| wave rest, heat 1000 | 4 / 8 | **54/55, 62/63** | 56/56, **63/72** | 0.08, 0.52, 0.19, **1.99** |

**Verdict and later corrections.**
- One solve equals two to round-off and halves the shifted-solve work. It was adopted as the E29 default (`MuInv` mode "one").
- The LOG says that with the exact heat block the counts are "IDENTICAL … in every cell run". The result file contradicts this in 4 of 24 cells (bold). See Discrepancies.

## D2. 3D operator unit tests (incl. one vs two on a 6³ dense case)

**Goal.** Are the 3D operators correct against dense matrices and analytic forms before any run?

**What it does.** `code/test_e29_ops.py` → `results/unit/test_e29_ops.json`. It runs on random smooth 4³/6³ states, with $w$ heat-consistent ("hc") and $w=0$ ("ad").

**Equations.** The checks compare each operator with its dense or analytic counterpart, by the relative max or 2-norm stated in the test.

**Case and grid.** Random smooth states, 4³ and 6³ (Δx = 1/4, 1/6). Option-B weights.

**Time steps.** Not applicable. **Simulation time.** None. **Error.** Identity residuals only. **Cost.** Seconds on the laptop. $S$-matvec counts: one solve 20 vs two 40 (hc), 11 vs 22 (ad).

**Results.**

| check | value | tolerance |
|---|---|---|
| $|A|v$ polynomial vs eigen-decomposition (Mach 0 / 0.5 / 1.6) | 9.7e-15 | 1e-12 |
| $A v$ (JVP) vs analytic Euler Jacobian | 4.3e-16 | 1e-13 |
| $L_{conv}$ on a uniform state vs its symbol | 5.0e-15 | 1e-12 |
| $B_P$ matvec vs dense (hc / ad) | 1.9e-16 / 1.9e-16 | 1e-14 |
| $\pi$-elimination (exact $S$) vs dense shifted solve (hc / ad) | 1.0e-15 / 2.3e-15 | 1e-12 |
| COCG + FFT at $10^{-12}$ vs dense (hc 18 its / ad 10 its) | 6.0e-13 / 4.1e-13 | 1e-9 |
| $\mu^{-1}$ one vs two, 6³ (hc / ad) | 6.1e-16 / 1.2e-15 | 1e-14 |
| backward error $\mu(B)z-q$, one solve (hc / ad) | 3.9e-13 / 5.7e-13 | 1e-11 |
| $A_{lin}$ matvec vs dense | 3.8e-16 | 1e-12 |
| inner GMRES with $k=n$ vs dense $A_{lin}^{-1}$ | 3.8e-15 | 1e-8 |

Later tests, recorded in the LOG only:
- T9 (candidate-(a) $B_P$): passed; no number tabled.
- $A_{lin}$ single Horner pass vs dense assembly: 3.7e-16.
- Boosted operator AcF2A: equals rest (a) at $u=0$ to 1.4e-16; equals exact Euler $L_{conv}$ at $w=0$ to 2.3e-16; one-solve backward error 1.5e-12.
- jit-once kernels vs per-instance (cluster wall fix): $S$ / rhs / back 0 / 2.2e-16 / 0; face $L_{conv}$ 3.8e-16.

**Verdict.** All 17 checks in the file pass (`all_pass: true`). A first AcF2A version applied $D6$ along the wrong array axis. These tests caught it before any run.

## D3. $L_{lin}$ vs $J$ check

**Goal.** Does $\Delta tL_{lin}$ reproduce the linear part of $\Delta tJ$ to $10^{-10}$ (spec §1)?

**What it does.** `code/p3_llin_check.py` → `results/P3/llin_check.json`.
- (a) A uniform state with mean flow in all three directions ($\rho=1$, $\mathbf u=(0.3,-0.2,0.15)$, $p=0.6$), heat on. $J$ is exactly linear there.
- (b) The developed Taylor–Green 16³ state, as information only.
- Directions: one random smooth, one white noise.

**Equations.** $r=\|\Delta t(J-L)v-\Delta tL_{lin}v\|_2/\|\Delta t(J-L)v\|_2$, with $Jv$ by JVP of the real $f$. Also $Jv$ by the production FD product ($\varepsilon=10^{-7}$). Cell-form $L_{conv}$.

**Case and grid.** 16³, Δx = 1/16. Uniform state; Taylor–Green (D11) at $t=1.20$.

**Time steps / time.** One operator application; no march. **Cost.** Not recorded.

**Results.**

| state | direction | JVP vs $L_{lin}$ | FD vs $L_{lin}$ | FD vs JVP | viscous share |
|---|---|---|---|---|---|
| uniform flow | smooth | 5.2e-16 | 9.6e-7 | 3.4e-7 | 1.0e-5 |
| uniform flow | white | 5.3e-16 | 1.6e-6 | 3.9e-7 | 3.3e-5 |
| developed TGV 16³ | smooth | 7.13e-2 | 7.13e-2 | 3.5e-7 | 1.1e-5 |
| developed TGV 16³ | white | 7.61e-2 | 7.61e-2 | 3.9e-7 | 2.9e-5 |

**Verdict.** PASS on the uniform state (5e-16, well below 1e-10). The 7 % on the developed state is not a pass criterion; D4 explains it.

## D4. Gap decomposition: cell vs face form, HLLC vs Roe

**Goal.** Which piece makes the 7 % gap between $L_{lin}$ and the real $J$? (Coordinator request.)

**What it does.** `code/p6_gap_decomp.py` → `results/P6/gap_TGV_16_ks1.json`. It builds a telescoping chain of EXACT JVPs at $u_n$, one change per link, and reports $\|J_kv-J_{k+1}v\|/\|J_0v\|$.

**Equations.** The links:
- $J_0$: the real residual, convective + viscous (term set C minus heat).
- $J_1$: convective (term set A) + viscous.
- $J_2$: limiters off.
- $J_3$: own replica (primitive upwind-5 + HLLC/Einfeldt). Primal agreement with the real residual: 3.5e-14.
- $J_4$: Roe flux $\tfrac12(F_L+F_R)-\tfrac12|A_{roe}|(U_R-U_L)$.
- $J_5$: $|A|$ frozen at the base face Roe averages.
- $J_6$: conserved-variable reconstruction.
- $J_7$: cell-centred $L_{conv}$.

**Case and grid.** Developed Taylor–Green 16³, $t=1.2002$.

**Time / steps.** None. **Cost** (laptop, 2 threads, at 16³): $f$ 25.5 ms; viscous JVP 15.3 ms; heat JVP 9.9 ms; full $J$ JVP 81.8 ms; face $L_{conv}$ 18.2 ms; cell $L_{conv}$ 13.0 ms.

**Results.**

| link | smooth | white |
|---|---|---|
| real C − heat → convective + viscous JVP (additivity) | 2.8e-16 | 4.2e-16 |
| limiters on → off | 4.4e-16 | 3.0e-16 |
| real → own replica | 8.1e-16 | 5.4e-16 |
| (i) HLLC → Roe | 5.4e-4 | 8.1e-4 |
| (ii) Roe → Roe with frozen $|A|$ | 2.9e-3 | 1.7e-3 |
| (iii) primitive → conserved reconstruction | 1.1e-2 | 7.0e-2 |
| (iii′) face frozen form → cell-centred $L_{conv}$ | 7.1e-2 | 8.5e-2 |
| total real → $L_{lin}$ | 7.1e-2 | 7.6e-2 |
| face form ($J_5$-type) vs real, white (LOG) | — | 1.9e-3 |

**Verdict.**
- HLLC vs Roe is not the cause. Viscous, heat and limiters are exact. The gap is the frozen-coefficient PLACEMENT: cell products differentiated by $D6/\delta^6$, against the scheme's face states.
- The face form was added as arm "llin=face".
- Correction 2026-10-10 15:15: on the heater the face Roe average took $\sqrt{p<0}$ where the reconstruction overshoots, giving NaN. A positivity fallback to the cell-pair Roe average was added. The Taylor–Green gap is unchanged (1.863e-3). The heater gap vs $J$ is 8.2 %.

## D5. First 3D step smoke and developed-state smoke

**Goal.** Does one acoustic-factor step run? Where does the heat-only base stop converging?

**What it does.** `code/p3_smoke.py`, `e29_step.march`: 1 RK3 start interval + 1 scheme step per cell.

**Equations.** The step (D0). Heat-only "H" vs "AC $k=2$" with cell $L_{conv}$, central-6 $B_P$, COCG $10^{-6}$ and production heat block. Option-B weights.

**Case and grid.** Taylor–Green 16³ (Δx = 1/16), P3 case TGV_k2 ($\kappa=0.05T^3$; IC in D23).
- (i) The $t=0$ IC.
- (ii) The developed state at $t=1.20$: $h_{\rm RK3}=6.53\cdot10^{-3}$, acoustic CFL of $h_{\rm RK3}$ = 0.134.

**Time steps.**
- (i) CFL 1 and 4.
- (ii) CFL 1, 2, 4, 8, i.e. $M$ = 7.5, 15.0, 29.9, 59.8 and $\Delta t$ = 0.0488, 0.0976, 0.195, 0.390.

**Simulation time.** $t_0$ → $t_0+2\Delta t$ (start interval of $\lceil M\rceil$ substeps + 1 step).

**Error.** None. **Cost.** Raw $f$ counted; laptop wall (loaded).

**Results** (developed state):

| CFL | M | arm | status | passes | inner per pass | f | wall s |
|---|---|---|---|---|---|---|---|
| 1 | 7.5 | H | ok (E1) | 2 | 9, 10 | 44 | 31.9 |
| 1 | 7.5 | AC k=2 | ok (E1) | 2 | 3, 3 | 18 | 37.5 |
| 2 | 15.0 | H | ok | 3 | 38, 32, 27 | 202 | 49.2 |
| 2 | 15.0 | AC k=2 | ok | 3 | 6, 5, 6 | 42 | 33.4 |
| 4 | 29.9 | H | FAIL floor | 5 | 100 ×5 | 1012 | 264.6 |
| 4 | 29.9 | AC k=2 | ok | 4 | 22, 24, 25, 18 | 188 | 110.3 |
| 8 | 59.8 | H | FAIL floor | 1 | 100 | 204 | 54.1 |
| 8 | 59.8 | AC k=2 | FAIL floor | 1 | 100 | 204 | 159.4 |

$t=0$ IC: at CFL 1, H took 4 passes (inner 9/10/8/8, 80 $f$) and AC $k=2$ took 4 passes (3/3/3/3, 34 $f$). At CFL 4, H hit the inner cap in pass 1. On the IC the chord already contracted poorly at CFL 2–3 for both arms, because the temperature field diffuses on the step.

**Verdict.**
- The heat-only ceiling lies between CFL 2 and 4. AC $k=2$ passes CFL 4 but fails CFL 8, and its inner counts are not flat (3 → 6 → 22).
- From here on, the small-grid tests use developed states (one declared change).

## D6. CFL-8 isolated inner-solve diagnosis (all arms)

**Goal.** Why does CFL 8 fail? Is the weak link the outer operator, $A_{lin}$, or the inner product preconditioner?

**What it does.**
- One isolated GCRO(10) solve of $A\delta=G^0$ on the step-1 right side, with an empty kept space ($\tau=3\cdot10^{-3}$, cap 100). Code: `e29_step.isolated_solve`, `code/p5_inner_diag.py` → `results/P5/*.jsonl`.
- One change per arm from AC $k=2$.
- The true residual $\|b-A\delta\|/\|b\|$ is recorded. It costs one chord product, and is the standing rule from 2026-10-09 21:00.
- "Inner residual" means the median over applications of $\|b-A_{lin}x\|/\|b\|$ after the $k$ iterations.

**Equations.** As in the object description. Options: heat CG tolerance inside $P$; frozen-$\kappa$ $x$ in $A_{lin}$ ("xL=frozen"); adiabatic $B_P$ ($w=0$); candidate (a), (a′) and the boost (D-part intro).

**Case and grid.** Developed TGV 16³, CFL 8 ($M$ = 59.79, $\Delta t$ = 0.3902). One CFL-4 cell ($\Delta t$ = 0.1951). Option-B weights; production heat block unless stated.

**Time / steps.** One solve; no march. **Error.** None (the true residual is reported).

**Cost.** Raw $f$ (2 per inner iteration + 2), $L$, $S$ matvecs and $L_{lin}$, counted. Walls LOADED.

**Results.**

| arm (CFL 8 unless stated) | outer its | true residual | f | L | S | L_lin | inner residual |
|---|---|---|---|---|---|---|---|
| H, CFL 4 | 100 cap | 8.0e-2 | 202 | 707 | — | — | — |
| AC k=2 cell, CFL 4 | 22 ok | 2.3e-3 | 48 | 740 | 176 | 88 | — |
| AC k=2 face, CFL 4 | 21 ok | 2.6e-3 | 46 | 707 | 168 | 84 | — |
| AC k=1 (cell) | 100 cap | 1.36e-1 | 202 | 707 | 300 | 0 | — |
| AC k=2 (cell) | 100 cap | 2.05e-1 | 202 | 3307 | 801 | 400 | — |
| AC k=5 (cell) | 100 cap | 1.89e-1 | 202 | 7207 | 1503 | 1000 | — |
| AC k=10 (cell) | 100 cap | 3.75e-2 | 202 | 13707 | 3005 | 2000 | — |
| AC k=30 (cell) | 22 ok | 2.89e-3 | 46 | 8741 | 1982 | 1320 | — |
| AC k=2, adiabatic $w=0$ | 100 cap | 3.27e-1 / 3.33e-1 (face) | 202 | 3307 | 600 | 400 | 0.71 |
| H, heat CG $10^{-10}$ | 100 cap | 7.04e-2 | 202 | 707 | — | — | — |
| AC k=1, heat CG $10^{-10}$ | 100 cap | 4.48e-2 | 202 | 707 | 301 | 0 | — |
| AC k=2, heat CG $10^{-10}$ | 100 cap | 2.33e-1 | 202 | 3307 | 600 | 400 | — |
| AC k=2 face | 100 cap | 5.32e-2 | 202 | 3307 | 800 | 400 | — |
| AC k=2 bp=a | 100 cap | 9.71e-2 | 202 | 3307 | 800 | 400 | — |
| AC k=2 face + bp=a (bundle) | 100 cap | 8.33e-2 | 202 | 3307 | 801 | 400 | — |
| … + heat CG $10^{-10}$ | 100 cap | 3.67e-2 | 202 | 3307 | 801 | 400 | — |
| AC k=5 face + bp=a | 100 cap | 3.91e-2 | 202 | 7207 | 2003 | 1000 | — |
| AC k=10 face + bp=a, frozen $x$ | 100 cap | 5.07e-2 | 202 | 707 (+$L_\kappa$) | 4002 | 2000 | — |
| AC k=10 face + bp=a | 100 cap | 4.10e-2 | 202 | 13707 | 4001 | 2000 | — |
| AC k=1 face, bp=f2k (boosted) | 100 cap | 3.92e-1 | 202 | 707 | 2976 | 0 | — |
| AC k=30 face | 21 ok | 2.97e-3 | 46 | 8351 | 2524 | 1260 | — |
| AC k=30 face, frozen $x$ | 100 cap | 2.94e-2 | 202 | 707 | 12011 | 6000 | — |
| AC k=10 face | 72 ok | 2.93e-3 | 148 | 9878 | 2884 | 1440 | 0.67 |
| AC k=10 face, heat CG $10^{-10}$ | 72 ok | 2.83e-3 | 148 | 9878 | 2885 | 1440 | 0.69 |
| AC k=30 face + bp=a | 95 ok | 2.83e-3 | 194 | 37729 | 11403 | 5700 | 0.69 |
| AC k=2 face, heat CG $10^{-5}$ | 100 cap | 6.91e-2 | 202 | 3307 | 801 | 400 | 0.88 |
| AC k=2 face, heat CG $10^{-7}$ | 100 cap | 4.32e-2 | 202 | 3307 | 802 | 400 | 0.89 |
| AC k=2 face, bp=ac (a′) | 100 cap | 1.51e-1 | 202 | 3307 | 800 | 400 | 0.66 |
| AC k=10 face, bp=ac (a′) | 100 cap | 7.54e-2 | 202 | 13707 | 4003 | 2000 | 0.71 |
| AC k=2 face, heat in temperature form | 100 cap | 4.34e-2 | 202 | 1907 | 800 | 400 | 0.89 |

The k=10 rows run after 00:36 report 6 $L$ per $A_{lin}$ product; earlier rows report 13.

**Verdict.**
- At CFL 8, $A_{lin}^{-1}$ is good enough: $k=30$ converges in 21–22 outer iterations. The inner product preconditioner is the weak link. On this state $w=0.97$ (sound is nearly isothermal at the acoustic scale) and Mach is 0.35.
- The heat CG tolerance does not bind ($10^{-3}$ … $10^{-10}$ all cap, or all give 72).
- The adiabatic base, the boosted product and (a′) are worse. Frozen $x$ in $A_{lin}$ was dropped.
- The true-residual check found no false convergence in these solves. Later (16:03) the rule became monitor-only, because it never helped in 3D.

## D7. Closeness of $A_{lin}$ to the production chord $A$

**Goal.** How far is $A_{lin}$ from $A$ at CFL 8 and CFL 2?

**What it does.** `code/p5_alin_vs_A.py`. Directions: a smooth field $\propto\sin(2\pi(x+y)+k)\cos2\pi z$ scaled per field, white noise, and $G^0$.

**Equations.** $\|(A-A_{lin})v\|_w/\|Av\|_w$ and $\|\Delta t(J-L)v-Bv\|_w/\|\Delta t(J-L)v\|_w$, in the production-norm weights $w$.

**Case and grid.** Developed TGV 16³. **Time steps.** CFL 8 ($\Delta t$ = 0.390) and CFL 2 (0.0976). **Time / error / cost.** One application; none; not recorded.

**Results** (LOG only; no result file was saved).

| quantity | smooth | white | $G^0$ |
|---|---|---|---|
| $B$ vs $\Delta t(J-L)$, CFL 8 | 2.6 % | 5.8 % | 4.4 % |
| $A$ vs $A_{lin}$, CFL 8 | 73 % | 1.6–2 % | 1.6–2 % |
| $A$ vs $A_{lin}$, CFL 2 | 18 % | not recorded | not recorded |

**Verdict.** The operator mismatch is a few percent. On smooth directions, $A$ vs $A_{lin}$ is large at CFL 8.

## D8. Ritz-value scans

**Goal.** What does the acoustic factor do to the spectrum of the preconditioned operator?

**What it does.**
- `code/p7_ritz.py` → `results/P7/ritz.jsonl`: a 40-step Arnoldi from $G^0$ in the scaled space.
- LINEAR preconditioners (heat CG $10^{-10}$, COCG $10^{-10}$, $k=1$), so that the Ritz values describe operators.
- Run 2026-10-09 23:36, before the temperature-form default: production-form heat block.

**Equations.** The Ritz values of $A_{lin}P^{-1}$ (inner) and $AP^{-1}$ (outer). $P$ is $M_{heat}$ alone or the product $\mu(B_P)^{-1}M_{heat}^{-1}$.

**Case and grid.** Developed TGV 16³, CFL 8 ($M$ = 59.79). **Time / error / cost.** None / none / not recorded.

**Results.**

| operator | min Re | max abs | min abs | negative Re (of 40) |
|---|---|---|---|---|
| $A_{lin}M_{heat}^{-1}$ (heat only) | −25.3 | 38.3 | 4.0 | 27 |
| $A_{lin}P^{-1}$, central-6 product (face) | 0.21 | 38.4 | 0.49 | 0 |
| $A_{lin}P^{-1}$, candidate (a) | −0.12 | 13.5 | 1.13 | 2 |
| $A_{lin}P^{-1}$, boosted F2(a) | −1.46 | 13.3 | 0.49 | 9 |
| $A_{lin}P^{-1}$, (a′) speed-matched | 0.062 | 13.3 | 0.90 | 0 |
| $AP^{-1}$, central-6 product | 0.23 | 38.4 | 0.54 | 0 |
| $AM_{heat}^{-1}$ | −25.4 | 38.4 | 3.1 | 27 |

**Verdict.**
- The acoustic factor removes the indefiniteness: 27 negative Ritz values become 0. The spread stays wide (|λ| 0.5–38).
- Candidate (a) cuts the top to 13.5 but adds 2 negative values.
- (a′) has no negative value but performed worse in GCRO (D6).

## D9. Inner GMRES residual histories

**Goal.** Does plain GMRES on $A_{lin}P^{-1}$ make progress?

**What it does.** `code/p8_inner_hist.py` → `results/P8/inner_hist.jsonl`: 40 GMRES iterations, recording $\|b-A_{lin}P^{-1}y\|/\|b\|$.

**Case.** Developed TGV 16³, CFL 8. Right sides $G^0$ and white noise. Face $L_{conv}$, with central-6 or candidate-(a) $B_P$.

**Time / error / cost.** None / none / not recorded.

**Results.** Relative residual after 2 / 5 / 10 / 20 / 40 iterations:

| arm | rhs | 2 | 5 | 10 | 20 | 40 |
|---|---|---|---|---|---|---|
| face | $G^0$ | 0.929 | 0.682 | 0.641 | 0.525 | 0.269 |
| face | white | 1.00 | 1.00 | 1.00 | 1.00 | 0.999 |
| face + bp=a | $G^0$ | 0.921 | 0.790 | 0.707 | 0.590 | 0.246 |
| face + bp=a | white | 1.00 | 1.00 | 1.00 | 0.999 | 0.999 |

**Verdict.** No progress on white noise. This led to the heat-block measurement (D10).

## D10. Heat-block defect: production form vs temperature form

**Goal.** Is the production 6c block an accurate inverse of $E(x)$ on every field?

**What it does.**
- `code/p8b_white.py` takes a white-noise vector $v$, restricted to one field group at a time.
- It applies the heat block $H$ (exact, heat CG $10^{-10}$) and measures $E(x)Hv$ against $v$.
- Then it repeats with the temperature-form block.

**Equations.**
- Defect $=\|(E(x)Hv-v)\,w\|_2/\|v\,w\|_2$, in the production-norm weights.
- Temperature form: $\delta E=M_{EE}^{-1}(r_E-e_T)+e_T$, $e_T=\mathbf u\cdot\delta\mathbf m-\tfrac12|\mathbf u|^2\delta\rho+c_vT\delta\rho$.
- Reason: $E(x)$ is block-triangular, since $x=\Delta tL$ has only an energy row and $L$ acts on $T(\rho,m,E)$.

**Case and grid.** Developed TGV 16³, CFL 8 ($\Delta t$ = 0.390). One application each.

**Time / cost.** None / not recorded. The output was printed to the console; no result file was saved. The numbers are from the LOG.

**Results.**

| block | E-noise | ρ-noise | m-noise | all fields |
|---|---|---|---|---|
| production 6c | 5.1e-3 | 5.1e+2 | 1.3e+1 | not recorded |
| temperature form (same CG, same factors) | 5.1e-3 | 4.6e-3 | 1.6e-4 | 2.6e-3 |

Confirmation on the production GPU code, reported by the coordinator in the E29 LOG (02:01): on Taylor–Green 128³ at 135×, the ρ-noise defect was 3.4e4 in production form and 2.7e-2 in temperature form. With the temperature form alone, the 150× ceiling was restored (pe_run).

**Verdict.**
- The production block is accurate only on the energy row. Its ρ/m → E coupling goes through one Richardson correction per factor, and that error is amplified by $|E(x)|\sim10^5$ at CFL 8.
- From 2026-10-10 02:01 the temperature form is the DEFAULT inside $P^{-1}$ in E29. "HT" is the new heat-only base and "H" is a control.
- A first CFL-8 arm with it still capped (D6, last row). So the heat block is not the only limiter.
- The production heat-only preconditioner of the base has the same defect. The base was not edited by E29; it adopted the temperature form through O1 (provisional base).

## D11. Laptop Taylor–Green 16³ ladder 1 (fixed step count) — INVALID for accuracy

**Goal.** First small-grid table of ceiling and cost, plus (as first claimed) accuracy.

**What it does.** `code/p4_ladder.py`, fixed-step mode. Each cell runs 1 RK3 start interval + 5 scheme steps. Arms: H, AC $k=2$ face, AC $k=2$ cell. Option-B weights, production heat block. A form is stopped after 2 consecutive failed CFLs.

**Equations.** The step and the arms as in D0 and the Study 1 intro.

**Case and grid.** Taylor–Green 16³, Δx = 1/16.
- P3 TGV_k2 IC (D23), $\kappa=0.05T^3$.
- Advanced by JAX-Fluids RK3 to $t_0=1.20022$.
- $h_{\rm RK3}=6.5263\cdot10^{-3}$; acoustic CFL of $h_{\rm RK3}$ = 0.1338; $v_{\max}=(c+|u|)_{\max}=1.2813$.

**Time steps.**

| CFL | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| $M$ | 7.47 | 14.95 | 22.42 | 29.90 | 44.84 | 59.79 |
| $\Delta t$ | 0.048777 | 0.097555 | 0.146332 | 0.19511 | 0.292665 | 0.39022 |
| end time $t_0+6\Delta t$ | 1.49288 | 1.78555 | 2.07821 | 2.37088 | 2.95621 | 3.54153 |

Heat $|x|_{\max}$ was not recorded in this run. The same state and $\Delta t$ give 8.3 / 16.5 / 24.8 / 33.1 / 49.6 (power) at CFL 1–6 in D13.

**Simulation time.** $t_0$ → $t_0+6\Delta t$, which **differs per cell**. The start interval has $\lceil M\rceil$ substeps.

**Error.**
- Reference: RK3 at $\le h_{\rm RK3}/4$ from $t_0$, with substeps landing exactly on each cell's end time.
- Period: one value per cell, at its own end time.
- Norm: the production norm with the reference's scales.

**Cost.** Medians per step of raw $f$ and inner iterations. Wall LOADED.

**Results.**

| CFL | M | arm | steps | passes | inner/step | f/step | error at own end (NOT comparable) |
|---|---|---|---|---|---|---|---|
| 1 | 7.5 | H | 5/5 | 2 | 20 | 50 | 2.016e-5 |
| 1 | 7.5 | AC face / cell | 5/5 | 2 | 6 / 6 | 22 / 22 | 2.015e-5 |
| 2 | 14.9 | H | 5/5 | 3 | 105 | 224 | 4.388e-4 |
| 2 | 14.9 | AC face / cell | 5/5 | 3 | 18 / 18 | 50 / 50 | 4.388e-4 |
| 3 | 22.4 | H | 5/5 | 3–4 (every pass at the cap) | 400 | 810 | 2.164e-3 |
| 3 | 22.4 | AC face / cell | 5/5 | 3 | 33 / 34 | 80 / 82 | 2.163e-3 |
| 4 | 29.9 | H | FAILED step 1 (floor) | 5 | 500 | 1012 | — |
| 4 | 29.9 | AC face / cell | 5/5 | 4 | 77 / 79 | 172 / 176 | 5.683e-3 |
| 6 | 44.8 | H | FAILED step 1 | 3 | 300 | 608 | — |
| 6 | 44.8 | AC face / cell | 5/5 | 4 / 5 | 235 / 329 | 488 / 678 | 5.908e-3 |
| 8 | 59.8 | all three | FAILED step 1 | — | — | — | — |

**Verdict and later corrections.**
- INVALID for accuracy (incident 2026-10-10, logged). The orders first written (4.4 / 3.9 / 3.4, then 0.1 between CFL 4 and 6) compared errors at DIFFERENT end times. With $N$ fixed, $e\sim N\Delta t^{p+1}$, and its time dependence also contaminates the ratio.
- The stability and cost columns stand. AC is stable to CFL 6; H only to CFL 3.
- Machine check: `p4_ladder.py` asserts equal end times before printing any ratio.

## D12. Fixed-window ladder, option B, with the tight-solve control and error anatomy

**Goal.** Accuracy and order on equal end times. Is the error saturation solve error or physics?

**What it does.**
- Fixed-window mode "W36@1": the common window is $T=36\,\Delta t({\rm CFL}\,1)$. Each cell runs 1 start interval + $(N-1)$ steps, with integer $N$ asserted.
- Arms: AC $k=2$ face and H (production heat, option B).
- Tight control (`win36_tight_prod`): AC $k=2$ face with $\tau_{in}=10^{-6}$ instead of $3\cdot10^{-3}$, at CFL 3 and 6. One change.
- Error anatomy from the saved end states: the dilatational share of the velocity error, and the relative velocity error.

**Equations.** The step. Order $p=\ln(e_2/e_1)/\ln({\rm CFL}_2/{\rm CFL}_1)$; the $\Delta t$ ratio equals the CFL ratio.

**Case and grid.** As D11.

**Time steps.** CFL 1/2/3/4/6 = $M$ 7.47/14.95/22.42/29.90/44.84, $\Delta t$ as in D11, with $N$ = 36 / 18 / 12 / 9 / 6 intervals. Heat $|x|_{\max}$ (power, from D13 on the same state) 8.3 / 16.5 / 24.8 / 33.1 / 49.6.

**Simulation time.** $t_0=1.20022$ → $T=2.95621$ ($t_0+1.756$), the same for all cells. The RK3 start interval is included.

**Error.** Against RK3 at $\le h_{\rm RK3}/4$ to $T$ (one reference). Period: the whole window. Norm: the production norm at $T$.

**Cost.** Medians per step. Laptop wall LOADED. At CFL 1: H 8.9 s, AC 33.2 s.

**Results** (from `results/P4/win36/`, `win36_tight_prod/`).

| CFL | N | AC k=2 face: steps, error | H: steps, error | AC f/step, inner | H f/step, inner | order (AC) |
|---|---|---|---|---|---|---|
| 1 | 36 | 35/35, 3.0427e-5 | 35/35, 3.0421e-5 | 22, 6 | 50, 20 | — |
| 2 | 18 | 17/17, 4.6828e-4 | 17/17, 4.6820e-4 | 50, 18 | 218, 102 | 3.94 |
| 3 | 12 | 11/11, 2.15653e-3 | 11/11, 2.15658e-3 | 78, 32 | 608, 300 | 3.77 |
| 4 | 9 | 8/8, 5.0810e-3 | FAILED step 1 | 170, 76 | 1012, 500 | 2.98 |
| 6 | 6 | 5/5, 5.9077e-3 | FAILED step 1 | 488, 235 | 608, 300 | 0.37 |

Tight-solve control ($\tau_{in}=10^{-6}$):

| CFL | error, production solve | error, tight solve | f/step tight |
|---|---|---|---|
| 3 | 2.156534e-3 | 2.156572e-3 | 208 |
| 6 | 5.907713e-3 | 5.907837e-3 | 810 |

Error anatomy (AC arm, LOG): the velocity error is 96–100 % DILATATIONAL at every CFL. The relative velocity error at CFL 1/2/3/4/6 is 8.2e-5 / 1.3e-3 / 5.9e-3 / 1.39e-2 / 1.38e-2.

**Verdict and later corrections.**
- Order ≈ 4 through CFL 3 on equal end times. Beyond acoustic CFL ≈ 3 the error saturates near 5–6e-3.
- The tight control agrees to 4–5 digits, so the saturation is NOT solve error. It is the unresolved acoustic content (≈1.4 % of the velocity), which any implicit scheme would show.
- The CFL-6 window cell reproduces ladder 1's CFL-6 cell exactly: deterministic CPU, a consistency check.
- The 13:22 LOG note confirms these orders stand (common end time).

## D13. Fixed-window ladder on the provisional base (pe_run + temperature form)

**Goal.** The same ladder with the O1 candidate weights and the temperature-form heat block. Compare HT (heat-only, temperature form) and H (production control).

**What it does.** `win36_peT`. Arms AC $k=2$ face (temperature-form heat inside $P$), HT and H. Weights pe_run (via `E28_WEIGHTS`, $\mu$ unchanged).

**Equations.** As D12.

**Case and grid / time steps / simulation time.** As D12. The window ends at $T=2.95621$.

**Error.** As D12.

**Cost.** Medians per step. Laptop wall: the HT CFL-2 cell spans the sleep (VOID).

**Results** (`results/P4/win36_peT/`).

| CFL | M | heat $|x|_{\max}$ stencil / power | AC k=2: steps, error, f/step, inner | HT: steps, error, f/step, inner | H: steps, error, f/step, inner |
|---|---|---|---|---|---|
| 1 | 7.5 | 8.7 / 8.3 | 35/35, 3.1286e-5, 22, 6 | 35/35, 3.1281e-5, 50, 20 | 35/35, 3.1280e-5, 50, 20 |
| 2 | 14.9 | 17.6 / 16.5 | 17/17, 4.7814e-4, 50, 18 | 17/17, 4.7793e-4, 216, 101 | 17/17, 4.7792e-4, 220, 103 |
| 3 | 22.4 | 26.4 / 24.8 | 11/11, 2.16958e-3, 78, 32 | 11/11, 2.16928e-3, 608, 300 | 11/11, 2.16957e-3, 608, 300 |
| 4 | 29.9 | 35.2 / 33.1 | 8/8, 5.0113e-3, 169, 76 | FAILED at step 2 (1 step ok) | FAILED step 1 |
| 6 | 44.8 | 52.5 / 49.6 | 5/5, 5.6948e-3, 466, 224 | FAILED step 1 | FAILED step 1 |

Orders (AC, common end time): 3.93 (1→2), 3.73 (2→3), 2.91 (3→4), 0.31 (4→6). Recomputed from the table: 3.934, 3.730, 2.910, 0.315.

**Verdict and later corrections.**
- The same picture as D12: the acoustic factor lifts the ceiling from CFL 3 to ≥ 6, with order ≈ 4 to CFL 3, then saturation.
- Raw $f$ per step at CFL 3: AC 78 vs HT 608.
- Correction (coordinator 2026-10-10): the first-written orders 3.78 / 2.96 had been computed from the option-B errors.

## D14. $\tau_{ac}$ arm and the $k=1$ product at CFL 4

**Goal.** Choose $\tau_{ac}$ (spec draft §3.2). Is $k=1$ cheaper than $k=2$?

**What it does.** An isolated GCRO(10) solve, as in D6 (`diag11b`). Temperature-form heat, face $L_{conv}$, CFL 4. One change per arm.

**Equations.** As D6. The GPU-cost reading uses the per-inner-iteration costs from D18: $k=2$ 5.5 $f$, $k=1$ 2.86 $f$.

**Case.** Developed TGV 16³, CFL 4 ($\Delta t$ = 0.1951). pe_run weights.

**Time / error.** None.

**Cost.** Counted; laptop wall not comparable.

**Results.**

| arm | outer its | true residual | f | S matvecs | L_lin |
|---|---|---|---|---|---|
| k=2, $\tau_{ac}=10^{-6}$ | 22 | 1.6e-3 | 48 | 176 | 88 |
| k=2, $\tau_{ac}=10^{-3}$ | 21 | 2.0e-3 | 46 | 126 | 84 |
| k=2, $\tau_{ac}=10^{-1}$ | 21 | 2.4e-3 | 46 | 84 | 84 |
| k=1, $\tau_{ac}=10^{-6}$ | 36 | 2.1e-3 | 76 | 144 | 0 |

GPU-cost reading: $k=2$ gives 22 × 5.5 = 121 $f$-equivalents; $k=1$ gives 36 × 2.86 = 103.

**Verdict.**
- Equal outer counts at half the shifted-solve work with $\tau_{ac}=10^{-1}$, in agreement with E28 T4.
- At GPU unit costs, $k=1$ is cheaper than $k=2$ at CFL 4.

## D15. Heater probes, 16³ and 32³ (laptop)

**Goal.** Run the fixed-window ladder on the weak heater at small N.

**What it does.** `p4_ladder.py` with fixed windows.
- 16³ W24@1: AC $k=2$ face, HT, AC $k=1$ face.
- 16³ u_n start (W8@1, `E29_CFG={"start":"un"}`, one change): AC $k=2$ and HT.
- 32³ W8@1: AC $k=2$ and HT.
- pe_run weights; temperature-form heat inside $P$.

**Equations.** As D12. The u_n arm starts Newton from $u^0=u_n$ instead of the SBDF2 predictor.

**Case and grid.** Weak heater (P2 case "Q1", folder `blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3`):
- IC: $\rho=1$, $\mathbf u=0$, $p=0.6\,[10^{-3}+0.999\cdot\tfrac12(1-\tanh(128(r-0.08)))]$, with $r=|\mathbf x-(0.5,0.5,0.5)|$. The tanh width 1/128 is kept at every N.
- Steady source on the pressure equation: $0.836\,e^{-r^2/0.005}$.
- $\kappa=0.216T^3$.
- Advanced to $t_0=0.6002$. Temperature from $10^{-3}$ to 0.38.
- 16³: $h_{\rm RK3}=1.7577\cdot10^{-3}$, acoustic CFL of $h$ = 0.01845.
- 32³: $h_{\rm RK3}=3.7407\cdot10^{-4}$, acoustic CFL of $h$ = 0.00802.

**Time steps.**

| grid | CFL | M | $\Delta t$ | heat $|x|_{\max}$ (power) |
|---|---|---|---|---|
| 16³ | 1 / 2 / 3 / 4 / 6 | 54.2 / 108.4 / 162.6 / 216.8 / 325.2 | 0.0953 / 0.1905 / 0.2858 / 0.3811 / 0.5716 | 62 / 160 / 289 / 425 / 703 |
| 32³ | 1 / 2 / 4 | 124.7 / 249.4 / 498.8 | 0.0466 / 0.0933 / 0.1866 | 144 / 328 / 729 |

**Simulation time.**
- 16³ W24: $t_0$ → 2.88677.
- 16³ u_n arm W8: → 1.36242.
- 32³ W8: → 0.97346.
- Start intervals of 168–1500 $f$.

**Error.** None (no cell completed).

**Cost.** Not meaningful (step-1 failures).

**Results.** Every cell failed at scheme step 1:

| grid / arm set | CFL 1 | CFL ≥ 2 |
|---|---|---|
| 16³ W24 | AC k=2: floor failure; HT and AC k=1: non-finite during the solve | non-finite at the predictor, all arms |
| 16³ u_n start | AC k=2 and HT: floor failure | CFL 2: non-finite (inner 100 / 88); CFL 4: AC floor after 2 capped passes, HT non-finite |
| 32³ W8 | AC k=2 and HT: floor failure | non-finite at the predictor |

LOG: with the u_n start, $G/G^0$ = 241 at CFL 1.

**Verdict.** The small-grid heaters are beyond the base's chord at these steps, heat-only included: cold gas at $T=10^{-3}$ next to the hot core, heat $|x|$ 62–730. Not a crash. The heaters moved to the cluster (128³ states); no heater cell is in the synced results.

## D16. Taylor–Green 16³ with κ×8 (heat/acoustic ratio of 128³)

**Goal.** Test the hypothesis for the 16³ vs 128³ difference. The heat/acoustic stiffness ratio is about 8× larger at 128³ at equal acoustic CFL.

**What it does.**
- Fixed-window ladder W12@1 on the TGV 16³ state with $\kappa$ scaled by 8 (one change).
- Arms: AC $k=2$ face, HT and AC $k=1$ face. pe_run weights.
- Started at 16:14. The results are in `results/P4/tgv16_ks8/`; the LOG ends before them.

**Equations.** As D12.

**Case and grid.** TGV 16³ with $\kappa=8\times0.05T^3$, developed to $t_0=1.20037$. $h_{\rm RK3}=7.2554\cdot10^{-4}$; acoustic CFL of $h$ = 0.01519.

**Time steps.**

| CFL | M | $\Delta t$ | N intervals | heat $|x|_{\max}$ (power) |
|---|---|---|---|---|
| 1 | 65.83 | 0.047764 | 12 | 68.4 |
| 2 | 131.66 | 0.095527 | 6 | 133.3 |
| 3 | 197.49 | 0.143291 | 4 | 199.3 |
| 4 | 263.33 | 0.191054 | 3 | 271.0 |

**Simulation time.** $t_0$ → 1.77354 for every cell. The start interval is included (201–795 $f$).

**Error.** Against RK3 at $\le h_{\rm RK3}/4$ to 1.77354; production norm.

**Cost.** Medians per step; laptop.

**Results** (from the result file).

| CFL | AC k=2: steps, error, f/step, inner | HT: steps, error, f/step, inner | AC k=1: steps, error, f/step, inner |
|---|---|---|---|
| 1 | 11/11, 2.4996e-4, 62, 22 | 11/11, 2.4994e-4, 86, 34 | 11/11, 2.5001e-4, 86, 34 |
| 2 | FAILED step 1 (floor; 36 inner) | FAILED step 1 (32) | FAILED step 1 (54) |
| 3 | FAILED step 1 (100) | FAILED step 1 (85) | FAILED step 1 (100) |
| 4 | FAILED step 1 (100) | FAILED step 1 (100) | FAILED step 1 (100) |

**Verdict.**
- With the 128³ heat stiffness, the 16³ case behaves like 128³. Every arm fails beyond CFL 1, and the acoustic factor's inner-iteration gain shrinks to 22 vs 34 (from 6 vs 20 at κ×1).
- This supports the hypothesis. The LOG has no verdict line for it.

## D17. GPU PREP entries

**Goal.** Measure the acoustic CFL of $h_{\rm RK3}$ on the stored 128³ state, to convert $M$ to CFL.

**What it does.** `PREP|E29_TGV128` (job 25507943) and `PREP|E29_TGV128L` (job 25510245, mit_preemptable, node2643).

**Case and grid.** Taylor–Green 128³, Δx = 1/128:
- P3 TGV IC (D23), $\kappa=0.05T^3$;
- stored state at $t_0=1.2000250$;
- $h_{\rm RK3}=1.019993\cdot10^{-4}$, heat-limited.

**Results.** $v_{\max}=(c+|u|)_{\max}=1.36356$; acoustic CFL of $h_{\rm RK3}$ = 0.017803. The planned estimate was 0.01673. So 10/20/40/80/120/200 $h_{\rm RK3}$ = CFL 0.18/0.36/0.71/1.42/2.14/3.56.

**Time / error / cost.** None.

## D18. GPU COST entries (unit costs), and the corrected in-situ heat-block table

**Goal.** Measure GPU unit costs, to decide $k$ (break-even).

**What it does.**
- COST probe: median walls on the stored TGV 128³ state at $\Delta t=40h_{\rm RK3}=4.08\cdot10^{-3}$, with a random input vector.
- `COST|E29_TGV128`: job 25508509, node3511. `COST|E29_TGV128L`: node2643. Deterministic flag on.
- Corrected in-situ table (STOP-and-reconcile, 16:14): from the base cells' own counters.

**Equations.**
- Cost per outer inner iteration = 2 $f$ (chord FD products) + the cost of $M^{-1}$.
- Heat-only: $2+h$. $k=2$: $2+2h+2\cdot A_{lin}+2\mu^{-1}$. $k=1$: $2+h+\mu^{-1}$. Here $h$ is the heat-block cost.
- One heat-block apply = 10 CG solves: 5 factors × (frozen-$\kappa$ solve + Richardson correction).

**Case.** TGV 128³ (D17).

**Results: COST probe** (seconds, and units of one $f$).

| item | s (TGV128) | ÷ f (TGV128) | ÷ f (TGV128L) |
|---|---|---|---|
| f | 0.06115 | 1 | 1 |
| exact heat JVP L | 0.00231 | 0.038 | 0.037 |
| L_lin (face, viscous off) | 0.01443 | 0.236 | 0.234 |
| A_lin product (6 L + 2 L_lin, one Horner) | 0.05483 | 0.897 | 0.897 |
| μ⁻¹, one COCG/FFT solve to 1e-6 (3 its) | 0.01312 | 0.214 | 0.211 |
| temperature-form 6c heat block (CG 1e-3; 5–9 its per factor) | 0.03945 | 0.645 | 0.633 |
| full M⁻¹, k = 2 | 0.2143 | 3.50 | 3.44 |

Per inner iteration with the probe numbers: heat-only 2.65 $f$; $k=2$ 5.50 $f$; $k=1$ 2.86 $f$. So $k=2$ pays only if it cuts the inner iterations by > 2.1×, and $k=1$ by > 1.08×.

**Results: in-situ heat block (corrected).**

| M | CG its per apply | per CG solve | wall per apply (Minv_s / n_Minv) | in f |
|---|---|---|---|---|
| 10 | 39.9 | 4.0 | 0.100 s | 1.64 |
| 20 | 54.1 | 5.4 | 0.122 s | 2.00 |
| 40 | 67.6 | 6.8 | 0.147 s | 2.40 |
| 80 | 87.4 | 8.7 | 0.180 s | 2.94 |
| 120 | 100.6 | 10.1 | 0.199 s | 3.25 |
| 200 (long window) | 113.4 | 11.3 | 0.223 s | 3.64 |

In-situ $k=2$ profile at 80× (step 3, the cell's own counters): heat 0.157 s per apply (74 CG its), and two heat applies per $M^{-1}$. The $M^{-1}$ wall of 18.3 s split into heat 11.6 s, $\mu^{-1}$ 1.4 s and $A_{lin}$ 4.9 s. The base used 0.17 s per heat-block $M^{-1}$ and 0.15 s per chord product.

**Verdict and later corrections.**
- The probe's 0.65 $f$ heat cost was wrong for the marches. The probe used a random vector (≈32 CG its per apply vs 68 in situ at 40×), a different node, and timed the heat apply alone.
- Corrected COST line: the heat block costs 1.6 $f$ (10×) to 3.6 $f$ (200×), growing with $\Delta t$.
- Recomputed break-even at 120×: base $2+3.25=5.25$ $f$; $k=2$: $2+6.5+0.9+0.42=9.8$ $f$. So $k=2$ must cut inner iterations by 1.9×.

## D19. GPU reference and RK3 comparators

**Goal.** Provide the error reference and the RK3 cost comparator on the two windows.

**What it does.** REF: RK3 at $h_{\rm RK3}/4$ ($\Delta t=2.55\cdot10^{-5}$), states saved at the checkpoints. RK3: RK3 at $h_{\rm RK3}$ on the same window. Counted linear-weight $f$ (3 per RK3 step).

**Case.** TGV 128³ (D17).

**Simulation time.**
- K = 1200: $t_0$ → $t_0+0.1224$ = 1.32243; REF 4800 steps.
- K = 2400: → 1.44483; REF 9600 steps.

**Error.**
- RK3 at $h$ vs REF at the window end, production norm.
- The reference self-error is estimated as $e_{\rm RK3}(h)/(4^3-1)$, assuming order 3. No RK3 $h/2$ was run on this case, so the order is assumed, not measured.

**Cost.** L40S. RK3 at $h$: 0.159 s per RK3 step. REF walls: 763 s (K = 1200, job 25508509) and 1532 s (K = 2400, node4503).

**Results.**

| window | RK3 at h: error at K | f | wall s | reference self-error estimate |
|---|---|---|---|---|
| K = 1200 | 3.34e-12 | 3600 | 191 | 5.3e-14 |
| K = 2400 | 3.07e-12 | 7200 | 383 | 4.9e-14 |

**Verdict.** The reference is adequate for every scheme error measured: the smallest is 1.08e-9.

## D20. GPU Taylor–Green 128³ ladder, window K = 1200 (base, k = 2, k = 1)

**Goal.** Cost and accuracy of the acoustic factor at 128³, against the heat-only base and RK3.

**What it does.** `code/e29_gpu.py` drives E27/E26 production cells on the base:
- pe_pfloor weights;
- temperature-form 6c (`o1_gate.install_heat_wrapper(tform=True)`);
- E25 guard with band; deterministic flag.

The acoustic factor is the OUTERMOST heat-block wrapper: AcPrec with $k=2$ ("ac") or $k=1$ ("ack1"), $\tau_{ac}=10^{-6}$, face $L_{lin}$, viscous part off. The heat block inside AcPrec is the installed temperature-form block.

**Equations.** D0 plus the Study 1 intro. Family settings: GCRO(10) item 1, $\tau_{in}=3\cdot10^{-3}$, guard $c=10^{-3}$, caps 10/100.

**Case.** TGV 128³ (D17). Heat $|x|_{\max}$ was not recorded per cell; the LOG gives ≈200 at 120×. Acoustic CFL of $h$ = 0.0178.

**Time steps.**

| M | 10 | 20 | 40 | 80 | 120 |
|---|---|---|---|---|---|
| $\Delta t$ | 1.020e-3 | 2.040e-3 | 4.080e-3 | 8.160e-3 | 1.2240e-2 |
| acoustic CFL | 0.18 | 0.36 | 0.71 | 1.42 | 2.14 |
| N intervals (start + steps) | 120 (1+119) | 60 (1+59) | 30 (1+29) | 15 (1+14) | 10 (1+9) |

**Simulation time.** $t_0=1.2000250$ → 1.32243 for every cell. The start interval is $M$ RK3 substeps at $h_{\rm RK3}$ (3M + 3 $f$).

**Error.** Against REF (D19) at the window end, $t_0+0.1224$. Production norm, all cells. Orders are production orders.

**Cost.** Raw $f$ and wall s, split start / steps / total; L40S. The 10×/20× cells ran on node3511, the others on node4205.

**Results** (`results/GPU/tables_E29_TGV128.md` and the entries).

| M | CFL | arm | steps | error | f start / steps / total | wall start / steps / total | passes | inner | cap hits | clauses |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 0.18 | base | 119/119 | 1.078e-9 | 33 / 2824 / 2857 | 2 / 336 / 338 | 340 | 953 | 0 | E1 24, S0 95 |
| 20 | 0.36 | base | 59/59 | 1.134e-9 | 63 / 1882 / 1945 | 3 / 248 / 252 | 177 | 705 | 0 | E1 9, S0 50 |
| 40 | 0.71 | base | 29/29 | 2.696e-8 | 123 / 1582 / 1705 | 7 / 241 / 247 | 110 | 652 | 0 | E1 7, S0 22 |
| 80 | 1.42 | base | 14/14 | 2.025e-7 | 243 / 1400 / 1643 | 13 / 264 / 277 | 35 | 651 | 0 | E1 14 |
| 80 | 1.42 | ac k=2 | 14/14 | 2.036e-7 | 243 / 1060 / 1303 | 13 / 354 / 367 | 28 | 488 | 0 | E1 14 |
| 80 | 1.42 | ack1 k=1 | 14/14 | 2.037e-7 | 243 / 1812 / 2055 | 13 / 359 / 372 | 28 | 864 | 0 | E1 14 |
| 120 | 2.14 | base | 9/9 | 6.000e-7 | 363 / 2136 / 2499 | 19 / 429 / 448 | 20 | 1039 | 0 | E1 9 |
| 120 | 2.14 | ac k=2 | 9/9 | 5.991e-7 | 363 / 3156 / 3519 | 19 / 1161 / 1180 | 18 | 1551 | 6 | E1 9 |

Production orders (base, recomputed from the entries): 10→20 0.07 (solve floor); 20→40 4.57; 40→80 2.91; 80→120 2.68. ac 80→120: 2.66.

Cost at target error (cheapest cell with window-end error ≤ target; start included / steps only):

| target | RK3 at h | base | ac k=2 | ack1 |
|---|---|---|---|---|
| 1e-8 | 3600 f / 191 s | 1945 / 252 (20×); 1882 / 248 | — | — |
| 1e-7 | 3600 / 191 | 1705 / 247 (40×); 1582 / 241 | — | — |
| 1e-6 … 1e-4 | 3600 / 191 | 1643 / 277 (80×); 1400 / 264 | 1303 / 367 (80×); 1060 / 354 | 2055 / 372; 1812 / 359 |

The corrected split (E26 `run_split` at 10/20/40×) was queued. No split entry is in the synced results.

**Verdict and later corrections.**
- At 80× (CFL 1.4) the heat-only solve is not acoustic-limited (2–3 passes, about 39–47 inner per step).
  - Raw $f$, start included: $k=2$ uses 21 % less (1303 vs 1643); steps only, 24 % less (1060 vs 1400).
  - Wall: $k=2$ costs 32 % more (367 vs 277 s).
  - $k=1$ costs more in both.
- At 120× the acoustic factor INCREASES the inner iterations (1551 vs 1039, 6 inner-cap hits) and costs 2.6× the wall. This is unlike 16³ (CFL 3: 300 → 32 inner per step). Hypothesis: the heat/acoustic stiffness ratio; D16 supports it.
- The 10×/20× errors sit on the ≈1e-9 solve floor (labelled 16:03). A floor-free arm "base_tight" was queued; it is not in the synced results.
- Against RK3: the base is cheaper in raw $f$ (e.g. 1945 vs 3600 at 1e-8) but dearer in wall (252 vs 191 s).
- Superseded: see D22.

## D21. GPU long window K = 2400 at 200×

**Goal.** Test the ceiling for sustained marching (the gate's 200× pass covered only 2 steps).

**What it does.** As D20, on `E29_TGV128L` (mit_preemptable, node4503, job 25510245). Planned 300/400/600×; only 200× is in the synced results.

**Case.** TGV 128³. **Time steps.** $M=200$: $\Delta t=2.040\cdot10^{-2}$, CFL 3.56, 12 intervals (1 + 11 steps).

**Simulation time.** $t_0$ → $t_0+0.2448$ planned; the march ended earlier (below).

**Error.** Against the K = 2400 REF. Only the errors before the failure exist.

**Cost.** L40S node4503.

**Results.**

| arm | outcome | accepted steps | f start / steps / total | wall s | passes / inner (cap hits) | last error |
|---|---|---|---|---|---|---|
| base | failed at the 9th scheme step (interval 10): pass cap without acceptance | 8 (E1) | 603 / 16178 / 16781 | 32 / 3369 / 3401 | 80 / 8000 (80) | 9.89e-7 at 2000 h (the failing step's iterate) |
| ac k=2 | failed at the 1st scheme step: 10 passes × 100 cap | 0 | 603 / 2022 / 2625 | 32 / 783 / 815 | 10 / 1000 (10) | 1.22e-5 at 400 h (unaccepted iterate) |

Every base step hit the inner cap in every pass; the accepted $\|G\|/\|G^0\|$ reached up to 3.5e-4. In-situ for the ac arm: the heat block took 188.6 CG its per $M^{-1}$; the inner residual median was 0.61; $w$ mean 0.991.

**Verdict.** The Taylor–Green base ceiling for sustained marching lies below 200×. The acoustic factor fails at the first step there.

## D22. Superseded and invalid GPU entries (incidents)

**Goal.** Record the entries removed and why. All are logged in the E29 LOG and `docs/INCIDENT_LOG.md`.

| item | symptom | cause | action |
|---|---|---|---|
| ac / ack1 at 10×, ac at 20× (first runs) | identical to the base (same 2857 $f$, 953 inner); 0 acoustic-factor instances | `install_ac` set the heat class once; the march re-installs it every cell (`e10_prec.install`), overwriting it | wrapper moved onto `e10_prec.install`; an arm with 0 instances records `error:acoustic_factor_not_applied`; entries moved to `results/GPU/superseded_ac_not_applied/` and rerun |
| 10× ac rerun | 32 s per step vs 2.8 s for the base | new `jax.jit` closures built per instance: ≈25–30 s of compile per step | jit-once module kernels (checks in D2); the cell was cancelled. Acoustic arms then started at 80× (CFL 0.7 and below: H already converges in 2.9 passes / 8 inner) |
| COST entry, first try | code error | AcPrec read `ops._jV` unconditionally | getattr + assert visc = off; error record moved to `superseded_code_error/` |
| job 25508416 | cuInit failure on node3006 | GPU fault | the GPU guard refused to record; resubmitted excluding node3006 |
| laptop | wait loop failed (PowerShell quoting); a queued diagnostic took the ladder's RAM | process-name query | diagnostic stopped by PID; rule: wait on a file or a recorded PID |

---

# Study 2 — Case breadth for the provisional base (lane R1)

**Scheme under test, unchanged** (`E30 spec`, `e30_gpu.py`, which imports E27's `o1_gate.run_new_gate` and E26's `run_new` read-only):
- pe_pfloor weights; temperature-form 6c (one real solve plus complex solves for the pole pairs);
- exact-$L$ SBDF2 predictor; GCRO(10) item 1; $\tau_{in}=3\cdot10^{-3}$; caps 10/100;
- E1 + guard + ruled fail-safe + floor band; deterministic GPU reductions;
- RK3 start over the first interval.

Two family configurations:
- **Smooth family** (Kelvin–Helmholtz, Taylor–Green P3, slab): chord frozen at $u_n$, guard $c=10^{-3}$ (E26 arm "gt").
- **Shock family** (blast, shocked cloud): chord rebuilt at every pass, guard $c=10^{-2}$ (E25 "gb").

stall2g was NOT used (see Discrepancies). The per-case window is $K=400\,h_{\rm RK3}$. The ladder is $M\in\{1,2,5,10,20,50,100\}$. All grids are 64³, Δx = 1/64.

## D23. Case definitions (initial conditions and parameters)

From `P3_physics_variety/shared_code/p3_cases.py`, plus the P2 blast JSON. Common: $\gamma=5/3$, $R=0.6$, $\mu=10^{-6}$. Each "state" is a stored, verified 64³ restart at $t_0$.

| case (state) | IC (at $t=0$) | κ | $t_0$ | $h_{\rm RK3}$ (binding) | acoustic limit ÷ $h_{\rm RK3}$ | family |
|---|---|---|---|---|---|---|
| blast (B2) | P2 point blast: $\rho=1$, $\mathbf u=0$, $p=0.6[10^{-3}+0.999\cdot\tfrac12(1-\tanh(128(r-0.08)))]$, $r=|\mathbf x-\tfrac12\mathbf 1|$; no heater (state source "e2", not re-traced) | $0.216T^3$ | 0.502068 | 4.3337e-3 (heat) | 1.57 (acoustic 6.78e-3) | shock |
| shocked cloud (BLOBcm), largest-Mach state | BLOBS_cold: ambient $\rho_1=1$, $p_1=0.6$; Mach-2 post-shock state $p_2=2.85$, $\rho_2=16/7$, $u_2=1.125$ in slab $H(x)=\tfrac12[\tanh((x-0.1)/d_s)-\tanh((x-0.3)/d_s)]$, $d_s=1/256$; three cold dense clouds $b_k=\tfrac12[1-\tanh((|\mathbf x-\mathbf x_k|-0.08)/(1/128))]$, $T_{amb}=1+(0.2-1)\sum b_k$ ($\rho_b=5$), centres (0.45,0.5,0.5), (0.62,0.3,0.35), (0.62,0.7,0.65); $\rho=H\rho_2+(1-H)p_1/(RT_{amb})$, $p=Hp_2+(1-H)p_1$, $u=Hu_2$ | $2.5\cdot10^{-2}T^3$ (try 1) | 0.150037 | 1.4733e-4 (heat) | 10.1 | shock |
| Kelvin–Helmholtz (KHr), lowest-stiffness state | $s(y)=\tfrac12[\tanh((y-0.25)/0.03)-\tanh((y-0.75)/0.03)]$; $u=s-\tfrac12$ ($\Delta U=1$); $T=1+3s$; $p=0.6$; $\rho=p/(RT)$; $v=0.01\sin(4\pi x)(1+0.25\cos2\pi z)[e^{-(y-0.25)^2/(2\cdot0.05^2)}+e^{-(y-0.75)^2/(2\cdot0.05^2)}]$; $w=0$ | $3\cdot10^{-3}T^3$ (try 2) | 1.600356 | 3.8346e-4 (heat) | 4.17 | smooth |
| Taylor–Green P3 (TGVm), largest-Mach state | $u=V_0\sin2\pi x\cos2\pi y\cos2\pi z$, $v=-V_0\cos2\pi x\sin2\pi y\cos2\pi z$, $w=0$, $V_0=0.35$; $p=0.6+\tfrac{V_0^2}{16}(\cos4\pi x+\cos4\pi y)(\cos4\pi z+2)$; $T=1+0.5\cos2\pi x\cos2\pi y\cos2\pi z$; $\rho=p/(RT)$ | $0.05T^3$ (try 2) | 0.300147 | 2.7306e-4 (heat) | 8.2 | smooth |
| slab with pressure (SLABprm) | $S(x)=\tfrac12[\tanh((x-0.45)/\delta)-\tanh((x-0.55)/\delta)]$, $\delta=1/128$; $T=10^{-3}+(1-10^{-3})S$; $\rho=1$; $p=RT$; $\mathbf u=0$ | $0.648T^3$ (try 2) | 0.720429 | 1.2296e-3 (heat) | 4.6 | smooth |
| Kelvin–Helmholtz (KHm), largest-Mach state | as KHr | $3\cdot10^{-3}T^3$ | 0.300002 | 1.1267e-4 | not recorded | smooth |
| shocked cloud (BLOBcr), late | as BLOBcm | $2.5\cdot10^{-2}T^3$ | 0.900100 | 2.0049e-4 | not recorded | shock (defined; not run in the synced results) |

Window ends $t_0+400h_{\rm RK3}$: blast 2.23555; cloud 0.20897; KHr 1.75374; TGVm 0.40937; slab 1.21226; KHm 0.34507.

## D24. Capacity check on mit_preemptable

**Goal.** Find GPU capacity beyond the 2-GPU cap of mit_normal_gpu.

**What it does.** Checked on Sat 2026-10-10 at 13:38 EDT with `sinfo`, `sacctmgr` and `sbatch --test-only` (WEEKEND_ORDERS).

**Results.**
- mit_preemptable is open to the account (mit_general, QOS normal; partition QOS mit_preemptable).
- Up to 4 GPUs per user, separate from mit_normal_gpu's 2.
- Wall limit 2 days. About 80 L40S nodes (4 GPUs each), plus H100/H200/A100.
- PreemptMode = REQUEUE, so a preempted job restarts from the top and only restartable chains belong there.
- `--test-only` predicted a start about 3 h out (at 13:37).

**Verdict and later corrections.**
- Coordinator ruling at about 13:42: R1 and O2 get up to 2 GPUs each, L40S pinned, no nice.
- Incident 15:50: R1's preemptable gen-2 links sat at nice 0, ahead of C1 (100) and O2 (1000). They were cancelled and replaced by one chain e30_P at nice 1000 (at most 1 GPU there).
- Later new cases ran as one-entry jobs on mit_normal_gpu at nice 800 (chains e30_C1/C2).
- Rule: read squeue's nice column before submitting.

## D25. Reference quality check (RK3 at $h$ and $h/2$), all cases

**Goal.** Is the RK3 $h/4$ reference converged enough to quote errors?

**What it does.**
- REF: RK3 at $h_{\rm RK3}/4$ over $K=400h$ (1600 steps, about 30 s each).
- RK3 at $h$ and at $h/2$ (counted linear-weight $f$), each compared with REF at $K$.

**Equations** (corrected 15:56; incident logged). Both errors are measured against the $h/4$ reference, so $e(h)/e(h/2)=R=2^p+1$. Then:

$$p=\log_2(R-1),\qquad e_{\rm ref}\approx\frac{e(h/2)}{2^p-1}.$$

The first-written order used $\log_2R$. A case with $p\le0.5$ is flagged "REFERENCE NOT CONVERGED", and all its error-based columns are blanked.

**Case.** D23. **Simulation time.** $t_0$ → $t_0+400h$.

**Cost.** RK3 at $h$: 1200 $f$, 7.6–7.7 s per case (L40S).

**Results.**

| case | e(h) | e(h/2) | R | p corrected (first written) | $e_{\rm ref}$ | status |
|---|---|---|---|---|---|---|
| blast | 1.076e-4 | 5.07e-5 | 2.12 | 0.17 (1.09) | 4.17e-4 | NOT CONVERGED |
| shocked cloud | 1.83e-8 | 2.03e-9 | 9.00 | 3.00 (3.17) | 2.91e-10 | ok |
| Kelvin–Helmholtz | 2.15e-9 | 2.54e-10 | 8.46 | 2.90 (3.08) | 3.93e-11 | ok |
| Taylor–Green P3 | 2.79e-10 | 3.10e-11 | 9.00 | 3.00 (3.17) | 4.42e-12 | ok |
| slab with pressure | 1.47e-5 | 7.85e-6 | 1.87 | −0.20 | — | NOT CONVERGED |
| KH largest Mach | not run | not run | — | — | — | not checked |

**Verdict and later corrections.**
- Every blast error (≈1e-4, all below $e_{\rm ref}\approx4\cdot10^{-4}$) was WITHDRAWN. The blast and slab verdicts rest on robustness alone.
- Machine check: `e30_tables.py` prints no error for a case that fails the check.

## D26. Blast 64³: ladder and diagnostic arms

**Goal.** Does the base run on a shocked blast? If not, why?

**What it does.**
- The NEW ladder at $M$ = 1 … 100.
- Then one-change arms on the 1× cell (`VAR|B2_64|x1|…`): base (reproducibility), limlog (limiter counts per $f$ call), frozenlim (limiter frozen at the union within the step, E27 o1_frozen), floor2 (floor registered at the second stall), armgt (chord frozen at $u_n$).
- And u_n-start arms at 10× and 20×.

**Equations.** The base with the shock family (chord rebuilt every pass, guard $10^{-2}$).

**Case.** Blast (D23).

**Time steps.** $M$ = 1/2/5/10/20/50/100: $\Delta t$ = 4.334e-3 / 8.667e-3 / 2.167e-2 / 4.334e-2 / 8.667e-2 / 0.2167 / 0.4334. Acoustic CFL not recorded; the acoustic limit is 1.57 $h$.

**Simulation time.** Planned $t_0$ → 2.23555 (400 $h$); every cell ended early (below).

**Error.** Reference NOT converged (D25). Errors withdrawn.

**Cost.** L40S, node4208 (job 25509942).

**Results.**

| M | status | steps done / planned | f start / steps / total | wall s | passes / inner | clauses |
|---|---|---|---|---|---|---|
| 1 | failed step 12 (floor > 1e-3‖G⁰‖) | 11 / 399 | 6 / 176 / 182 | 3.2 | 22 / 55 | E1 10, FAIL 1 |
| 2 | failed step 6 (floor) | 5 / 199 | 9 / 96 / 105 | 1.8 | 12 / 31 | E1 4, FAIL 1 |
| 5 | failed step 31 (floor) | 30 / 79 | 18 / 940 / 958 | 17.8 | 93 / 347 | E1 29, FAIL 1 |
| 10 / 20 / 50 / 100 | failed step 2: $f$ non-finite at the predictor $u^P$ | 1 / 39, 19, 7, 3 | 34 / 64 / 154 / 304 | 0.3–2.0 | 0 / 0 | nonfinite_before_solve |

Diagnostic arms at 1×; $\|G\|/\|G^0\|$ history of step 12:

| arm | result | step-12 history |
|---|---|---|
| base | bitwise reproduction; fails step 12 | 1, 0.3024, 0.3042 |
| limlog | interpolation limiter active on 3048–3696 faces at every state (of 3·64³ = 786 432); constant within a step except step 8 (3288 → 3336; E1 accepted it at 2.7e-5, 10× worse than its neighbours) and step 12 (3648 → 3696, +48 faces) | as base |
| frozenlim | same failure | 1, 0.3024, 0.3042 |
| floor2 | same failure, a 2-cycle | 1, 0.3024, 0.3042, 0.3024 |
| armgt | same failure | 1, 0.3023, 0.3025 |
| u_n start, 10× | no longer non-finite; 22 E1 steps, then fails step 24 (floor 2.54e-3‖G⁰‖, just above the band); 1599 $f$, 31.8 s | — |
| u_n start, 20× | non-finite at step 2 (in the solve, 42 inner) | — |

**Verdict and later corrections.**
- The base does not run on the blast. $f$ is non-smooth at all times (thousands of limited faces). When a Newton iterate crosses a limiter switch, the residual cycles at about 0.3‖G⁰‖, and no stop tolerance can accept the step.
- What is needed is a limiter treatment that makes $G$ smooth inside a step. It was handed to O2 (R1_findings) as a 30-s reproducible test.
- WITHDRAWN 15:56: the u_n-start 10× error comparison (1.6e-3 vs RK3 9.1e-5 at 20 $h$) and the split 5× error (reference not converged).

## D27. Shocked cloud 64³: ladder

**Goal.** Ceiling, order and cost on the second shock case.

**What it does.** The NEW ladder (shock family), with comparators D25 and D32.

**Case.** Shocked cloud (D23).

**Time steps.** $M$ = 1/2/5/10/20/50/100: $\Delta t$ = 1.473e-4 / 2.947e-4 / 7.367e-4 / 1.473e-3 / 2.947e-3 / 7.367e-3 / 1.473e-2. The acoustic limit is 10.1 $h$, so $M$ = 50 is about 5× the acoustic step at CFL 0.5. Heat $|x|$ not recorded.

**Simulation time.** $t_0=0.150037$ → 0.20897 (400 $h$). The RK3 start interval is included ($M$ substeps; $3M+3$ $f$).

**Error.**
- Against REF ($h/4$) at $K$, production norm, whole box.
- Pair orders at the common window end. "Reference-limited" when the smaller error is < 10 × $e_{\rm ref}$ (2.91e-10).

**Cost.** L40S node4505 (job 25509943).

**Results.**

| M | status | steps | error at K | pair order | f start / steps / total | wall s total | passes / inner | max accepted ‖G‖/‖G⁰‖ |
|---|---|---|---|---|---|---|---|---|
| 1 | ok | 399/399 | 1.25e-9 | — | 6 / 5586 / 5592 | 99.3 | 798 / 1596 | 7.4e-8 |
| 2 | ok | 199/199 | 4.69e-9 | 1→2: 1.91 (reference-limited) | 9 / 2786 / 2795 | 50.0 | 398 / 796 | 7.1e-7 |
| 5 | ok | 79/79 | 5.01e-8 | 2→5: 2.59 | 18 / 1398 / 1416 | 26.9 | 158 / 462 | 3.3e-6 |
| 10 | ok | 39/39 | 7.19e-7 | 5→10: 3.84 | 33 / 702 / 735 | 14.3 | 78 / 234 | 3.0e-5 |
| 20 | ok | 19/19 | 1.11e-5 | 10→20: 3.94 | 63 / 428 / 491 | 9.8 | 38 / 157 | 1.4e-4 |
| 50 | ok | 7/7 | 3.66e-4 | 20→50: 3.82 | 153 / 410 / 563 | 11.9 | 14 / 184 | 1.4e-3 |
| 100 | failed step 2 (non-finite at the predictor) | 1/3 | 8.34e-9 at 100 h (start only) | — | 303 / 1 / 304 | 2.0 | 0 / 0 | — |

Every step was accepted by E1, with no guard refusals and no band rescue. Orders recomputed from the entries: 1.906, 2.586, 3.843, 3.942, 3.820.

u_n start at 100× (`VAR|BLOBcm_64|x100|unstart`): no longer non-finite, but step 2 fails on the floor (1 pass, 85 inner).

**Verdict.**
- The ceiling on the ladder is 50×.
- Order ≈ 3.8–3.9 from 5× up. The low-$M$ pair orders (1.91, 2.59) are explained in D28.
- Consistency checks passed: totals = start + steps; ours at 1× is more accurate than RK3 at $h$ (1.25e-9 vs 1.83e-8).

## D28. Shocked cloud: tight-solve, FD-ε and start-error arms

**Goal.** Find the source of the low-$M$ order deficit (1→2: 1.91, 2→5: 2.59).

**What it does.** One change per arm vs the NEW cell:
- **tight** (`o1_gate.run_tightmarch`): accept only at $\|G\|\le10^{-9}\|G^0\|$, cap 50 passes, stall 8. This is the floor-free scheme error. Run at 2×, 5× and 10×.
- **eps10 / eps01**: every FD ε (slope and Krylov products) ×10 ($10^{-6}$) or ×0.1 ($10^{-8}$), at 2×.
- **start4**: the RK3 start interval run at $h_{\rm RK3}/4$ ($4M$ substeps, $12M$ $f$), at 2× and 5×.

**Case / time.** As D27. **Error.** As D27, at $K$.

**Cost.** start4 at 2×: start 27 $f$ (24 + 3), total 2813 $f$, 50.0 s. The eps arms used 2795 $f$, 49.6–49.8 s.

**Results** (errors at $K$).

| M | production | tight | eps ×0.1 | eps ×10 | start4 |
|---|---|---|---|---|---|
| 2 | 4.6860e-9 | 4.6856e-9 | 4.6865e-9 | 4.6846e-9 | 4.6872e-9 |
| 5 | 5.0109e-8 | 5.0125e-8 | — | — | 5.0104e-8 |
| 10 | 7.1931e-7 | 7.1987e-7 | — | — | — |

Tight orders: 2→5 2.587, 5→10 3.844, the same as production.

**Verdict.**
- The solve adds nothing.
- The FD ε changes the error by < 0.3 % (it is excluded).
- The RK3 start error is excluded too: start4 changes the error by < 0.03 %. The LOG (15:21) left it as "a candidate, not proven yet". The start4 entries settle it, but that result is not written in the LOG.
- An extra error component of about 1–4e-9 at small $M$ remains unexplained.

## D29. Kelvin–Helmholtz 64³ (lowest stiffness): ladder, tight and start arms

**Goal.** Ceiling, order and cost on a smooth sheared flow.

**What it does.** The NEW ladder (smooth family). Tight arms at 2×, 5× and 10×. start4 arms at 2× and 5×.

**Case.** KHr (D23).

**Time steps.** $M$ = 1/2/5/10/20/50/100: $\Delta t$ = 3.835e-4 / 7.669e-4 / 1.917e-3 / 3.835e-3 / 7.669e-3 / 1.917e-2 / 3.835e-2. The acoustic limit is 4.17 $h$. Heat $x=\Delta t\lambda_{heat}$ is 2.5–12 in the 2×–5× range (LOG); otherwise not recorded.

**Simulation time.** $t_0=1.600356$ → 1.75374. Start interval included.

**Error.** Against REF at $K$; $e_{\rm ref}=3.93\cdot10^{-11}$; reference-limited when < 10 $e_{\rm ref}$.

**Cost.** L40S node4208 (job 25509942). The start4 arms ran on node4402 (job 25510106).

**Results.**

| M | status | steps | error at K | pair order | f start / steps / total | wall s | passes / inner (caps) | clauses / refusals |
|---|---|---|---|---|---|---|---|---|
| 1 | ok | 399/399 | 1.54e-9 | — | 6 / 5586 / 5592 | 99.4 | 798 / 1596 | E1 373, S0 26 |
| 2 | ok | 199/199 | 6.91e-9 | 2.17 | 9 / 2906 / 2915 | 52.7 | 402 / 852 | E1 46, S0 153 |
| 5 | ok | 79/79 | 3.56e-8 | 1.79 | 18 / 1814 / 1832 | 36.8 | 182 / 646 | E1 79 |
| 10 | ok | 39/39 | 1.62e-7 | 2.19 | 33 / 1078 / 1111 | 24.1 | 78 / 422 | E1 39 |
| 20 | ok | 19/19 | 1.21e-6 | 2.90 | 63 / 902 / 965 | 23.5 | 38 / 394 | E1 19 |
| 50 | ok | 7/7 | 2.56e-5 | 3.34 | 153 / 3016 / 3169 | 145.4 | 21 / 1480 | E1 7 / 7 refusals |
| 100 | failed step 2 (floor) | 1/3 | 1.61e-3 at 200 h | — | 303 / 1214 / 1517 | 58.6 | 6 / 600 (6) | FAIL 1 |

Tight and start4 errors at $K$:

| M | production | tight | start4 |
|---|---|---|---|
| 2 | 6.9135e-9 | 5.1279e-9 | 6.9123e-9 |
| 5 | 3.5572e-8 | 3.5573e-8 | 3.5573e-8 |
| 10 | 1.6203e-7 | 1.6204e-7 | — |

Tight orders: 2→5 2.11, 5→10 2.19.

**Verdict.**
- KH runs to 50×.
- Order ≈ 2 is genuine in the 2–10× range (the tight solve removes only part of the 2× error). That range sits in the stiff band $x$ 2.5–12, where the gate found order ≈ 2 for every weight set.
- The start error is excluded (start4 unchanged).

## D30. Taylor–Green P3 64³ (largest Mach): ladder, tight and start arms

**Goal.** Ceiling, order and cost on the P3 Taylor–Green flow.

**What it does.** The NEW ladder (smooth family). Tight arms at 2× and 5×. start4 at 2×.

**Case.** TGVm (D23).

**Time steps.** $M$ = 1/2/5/10/20/50/100: $\Delta t$ = 2.731e-4 / 5.461e-4 / 1.365e-3 / 2.731e-3 / 5.461e-3 / 1.365e-2 / 2.731e-2. The acoustic limit is 8.2 $h$. 100× = start + 3 steps; no larger rung fits with ≥ 2 scheme steps.

**Simulation time.** $t_0=0.300147$ → 0.40937. Start interval included.

**Error.** Against REF at $K$; $e_{\rm ref}=4.42\cdot10^{-12}$.

**Cost.** L40S node4505.

**Results.**

| M | steps | error at K | pair order | f start / steps / total | wall s | passes / inner | clauses / refusals |
|---|---|---|---|---|---|---|---|
| 1 | 399/399 | 2.03e-11 | — | 6 / 5586 / 5592 | 98.9 | 798 / 1596 | S0 399 |
| 2 | 199/199 | 1.98e-10 | 3.29 (reference-limited) | 9 / 2786 / 2795 | 50.5 | 398 / 796 | S0 199 |
| 5 | 79/79 | 2.13e-10 | 0.08 | 18 / 1640 / 1658 | 32.1 | 207 / 534 | E1 57, S0 22 |
| 10 | 39/39 | 3.43e-9 | 4.01 | 33 / 1080 / 1113 | 22.9 | 115 / 386 | E1 39 |
| 20 | 19/19 | 5.33e-8 | 3.96 | 63 / 670 / 733 | 15.9 | 56 / 260 | E1 19 |
| 50 | 7/7 | 1.87e-6 | 3.88 | 153 / 490 / 643 | 15.3 | 21 / 217 | E1 7 |
| 100 | 3/3 | 2.32e-5 | 3.63 | 303 / 1290 / 1593 | 68.8 | 9 / 633 | E1 3 / 3 refusals |

Tight and start4 (from the result files):

| M | production | tight | start4 |
|---|---|---|---|
| 2 | 1.9839e-10 | 6.6076e-12 | 1.9808e-10 |
| 5 | 2.1273e-10 | 2.1282e-10 | — |

**Verdict and later corrections.**
- The case runs to 100×, the largest rung. Order ≈ 3.6–4.0 from 5× up.
- The 2→5 anomaly (0.08) is solve error at 2×. Every 2× step was accepted on the S0 $10^{-6}\|G^0\|$ clause, and the tight 2× error is 30× smaller.
- The tight 2→5 order is 3.79, but it is reference-limited (6.6e-12 < 10 × 4.4e-12).
- These tight results are not written in the LOG.

## D31. Slab with pressure 64³: ladder and diagnostic arms

**Goal.** Robustness on a conduction front into a cold background.

**What it does.** The NEW ladder (smooth family). Then one-change arms at 5×: armg (heater-family configuration: items 1+3+5, $\tau_{in}=3\cdot10^{-2}$), limlog, frozenlim and u_n start. u_n-start arms at 50× and 100× were queued and are not in the synced results.

**Case.** SLABprm (D23).

**Time steps.** $M$ = 1/2/5/10/20/50/100: $\Delta t$ = 1.230e-3 / 2.459e-3 / 6.148e-3 / 1.230e-2 / 2.459e-2 / 6.148e-2 / 0.1230. The acoustic limit is 4.6 $h$.

**Simulation time.** $t_0=0.720429$ → 1.21226 planned.

**Error.** Reference NOT converged (D25). No errors are quoted.

**Cost.** L40S node4505.

**Results.**

| M | status | steps | f start / steps / total | wall s | passes / inner | clauses / refusals |
|---|---|---|---|---|---|---|
| 1 | ok | 399/399 | 6 / 5604 / 5610 | 99.7 | 801 / 1602 | E1 348, S0 51 |
| 2 | ok | 199/199 | 9 / 3038 / 3047 | 54.5 | 437 / 883 | E1 199 |
| 5 | failed step 2: pass 1 RAISES ‖G‖ to 2.28‖G⁰‖ (3 inner) | 1/79 | 18 / 10 / 28 | 0.3 | 1 / 3 | FAIL 1 |
| 10 | ok | 39/39 | 33 / 912 / 945 | 17.8 | 111 / 306 | E1 39 / 3 refusals |
| 20 | ok | 19/19 | 63 / 686 / 749 | 14.3 | 78 / 246 | E1 19 / 2 refusals |
| 50, 100 | failed step 2: non-finite at the predictor | 1 | 154 / 304 | 1.0 / 2.0 | 0 / 0 | nonfinite_before_solve |

5× arms:

| arm | result |
|---|---|
| limlog | interpolation-limited face count jumps between 8192 and 24 576 (2·64² and 6·64², whole planes) between $f$ calls, already in the warm-up step |
| armg (heater config) | same failure ($\|G\|$ 2.28‖G⁰‖) |
| frozenlim | same failure (2.28) |
| u_n start | pass 1 reaches 0.0027‖G⁰‖, pass 2 rises to 0.052 (floor); 1 guard refusal; fails |

**Verdict.**
- By the spec rule the ceiling is 2×, because 5× fails between passing rungs. The failure is non-monotone in $\Delta t$, as on the weak heater.
- Same class as the blast and the weak heater: positivity-limiter switching, here at plane scale. The cold background sits at the limiter threshold.
- Handed to O2 (R1_findings, 16:20).

## D32. Corrected split comparator (all cases)

**Goal.** Give the split's error and cost on the same ladder, and its own largest stable step.

**What it does.** E26's split function, unchanged:
- Strang: conduction $\Delta t/2$, then RK3 on $f-f_{heat}$ with substeps at acoustic CFL 0.9, then conduction $\Delta t/2$.
- Conduction is L-stable SDIRK2 ($\gamma=1-1/\sqrt2$) on the energy row, with $\rho$, $m$ and kinetic energy fixed. $\kappa$ and the Jacobi diagonal are re-evaluated at every stage, with ≤ 3 fixed-point updates to $|dy|/|y|\le10^{-10}$ and Jacobi-CG at $10^{-10}$.
- Linear-weight $f$.
- Rungs above the split's own maximum step were not run. "Own max" is a separate run at the split's largest stable step.

**Case.** D23. **Simulation time.** 400 $h$. **Error.** As D27, against REF at $K$.

**Cost.** Raw $f$ and wall, as recorded by the function. L40S.

**Results** (error at K; f; wall s).

| case | 1× | 2× | 5× | 10× | 20× | own max (mean step, error, f, wall) |
|---|---|---|---|---|---|---|
| blast (errors withdrawn) | —; 1200; 16.6 | —; 600; 8.6 | —; 240; 3.8 | not run (> max 8.11 h) | not run | 10.53 h; —; 114; 1.8 |
| shocked cloud | 6.67e-7; 1200; 18.8 | 2.77e-6; 600; 9.4 | 1.91e-5; 240; 4.0 | 8.82e-5; 120; 2.2 | 4.31e-4; 60; 1.3 | 36.36 h; 1.79e-3; 33; 0.7 |
| Kelvin–Helmholtz | 1.26e-7; 1200; 16.5 | 5.69e-7; 600; 8.6 | 3.68e-6; 240; 3.5 | 1.55e-5; 120; 2.0 | not run (> 18.42 h) | 18.18 h; 5.42e-5; 66; 1.1 |
| Taylor–Green P3 | 8.25e-8; 1200; 16.6 | 3.69e-7; 600; 8.4 | 2.33e-6; 240; 3.7 | 9.45e-6; 120; 2.1 | 3.88e-5; 60; 1.1 | 36.36 h; 1.35e-4; 33; 0.6 |
| slab (errors not meaningful) | —; 1200; 16.9 | —; 600; 8.5 | —; 240; 3.7 | —; 120; 2.0 | —; 60; 1.1 | 22.22 h; —; 54; 0.9 |

**Verdict.** The split runs on every case, including the blast and the slab where ours fails. It is first order in conduction, with errors 50–4000× above ours at equal $M$ on the smooth cases.

## D33. Cost at equal error (E27 `o1_cost_equal.py`, unmodified)

**Goal.** Compare our cost with RK3 at $h$ and with the split at equal error.

**What it does.** Our cost is read on our error curve: cells that completed the window, log-log interpolation in error, no extrapolation. It is read at each comparator's error, and the split's cost at each of our errors. Three accountings:
- (a) as run, start included;
- (b) scheme steps only, with the error still at the window end, so it still carries the start's accuracy;
- (c) the start amortised over 10 windows.

RK3 and the split use their own complete costs.

**Equations.** Ratio = ours ÷ comparator, in raw $f$ and in wall s, at equal error. $\ln C$ is interpolated linearly in $\ln e$ between the bracketing cells.

**Case.** Cloud, KH and TGV P3. The slab also appears (see below).

**Results** (a: start included; b: steps only).

| case | comparison | comparator error, cost | ours (a), ratio f / wall | ours (b), ratio f / wall |
|---|---|---|---|---|
| shocked cloud | vs RK3 at h | 1.83e-8; 1200 f, 7.6 s | 1891 f, 35.0 s; 1.58 / 4.60 | 1874, 34.9; 1.56 / 4.58 |
| shocked cloud | split at our 10× error (7.19e-7) | split 1156 f, 18.1 s | 735, 14.3; **0.64 / 0.79** | 702, 14.1; **0.61 / 0.78** |
| shocked cloud | vs split 1× | 6.67e-7; 1200, 18.8 | 749, 14.6; 0.62 / 0.77 | 716, 14.3; 0.60 / 0.76 |
| shocked cloud | vs split 2× | 2.77e-6; 600, 9.4 | 1.00 / 1.26 | 0.92 / 1.22 |
| shocked cloud | split at our 20× / 50× | 311 f, 5.1 s / 64 f, 1.3 s | 1.58 / 1.91; 8.74 / 8.92 | 1.38 / 1.83; 6.36 / 8.18 |
| Kelvin–Helmholtz | vs RK3 at h | 2.15e-9; 1200, 7.6 | 4838, 86.3; 4.03 / 11.32 | 4831, 86.3; 4.03 / 11.31 |
| Kelvin–Helmholtz | split at our 10× / 20× / 50× | 1068, 14.8 / 415, 6.0 / 94, 1.6 | 1.04 / 1.62; 2.32 / 3.90; 33.6 / 92.6 | 1.01 / 1.61; 2.17 / 3.83; 32.0 / 92.0 |
| Taylor–Green P3 | vs RK3 at h | 2.79e-10; 1200, 7.6 | 1595, 31.0; 1.33 / 4.07 | 1575, 30.9; 1.31 / 4.05 |
| Taylor–Green P3 | vs split 1× | 8.25e-8; 1200, 16.6 | 721, 15.8; **0.60 / 0.96** | 645, 15.3; **0.54 / 0.93** |
| Taylor–Green P3 | vs split 2× | 3.69e-7; 600, 8.4 | 1.14 / 1.85 | 0.94 / 1.76 |
| Taylor–Green P3 | split at our 50× / 100× | 268, 4.1 / 77, 1.4 | 2.40 / 3.73; 20.6 / 48.4 | 1.83 / 3.49; 16.7 / 47.0 |

Spot recomputations:
- TGV P3 (b) vs split 1×: interpolating between 20× (5.33e-8, 670 $f$) and 50× (1.87e-6, 490 $f$) at 8.25e-8 gives 645 $f$; ratio 0.54 ✓.
- KH vs RK3: between 1× and 2× at 2.15e-9, 4838 $f$; ratio 4.03 ✓.
- Cloud 10× vs the split: 735/1156 = 0.64 ✓.

**Verdict.**
- The shocked cloud and Taylor–Green P3 are the first cases where the base beats the split at equal error, in raw $f$. On the cloud it also wins in wall (0.79). On TGV P3 it is near break-even in wall (0.93–0.96).
- RK3 at $h$ beats ours at RK3's own error on every case.
- KH: no win.
- The same report also prints slab errors and ratios (8.5–14×) although the slab reference is NOT converged. Those slab numbers should be disregarded (Discrepancies).

## D34. Kelvin–Helmholtz 64³ (largest Mach), 1× only

**Goal.** The next case in the breadth order.

**What it does.** The NEW ladder as a one-entry job on mit_normal_gpu (chain e30_C1, node3008, job 25516213). Only 1× is in the synced results. The REF exists (node4104); RK3, RK3 $h/2$ and the split do not.

**Case.** KHm (D23). **Time steps.** 1× = $1.1267\cdot10^{-4}$. **Simulation time.** 0.300002 → 0.34507.

**Error.** 1.08e-8 at $K$ vs REF. The reference quality is UNCHECKED (no RK3 $h/2$).

**Cost.** 5592 $f$ (6 + 5586), 99.4 s. Clauses: E1 110, S0 289.

**Verdict.** It runs at 1×. Nothing more is in the synced results.

## D35. Incidents and corrections in lane R1

| time | item | correction |
|---|---|---|
| 15:55 | blast order quoted 1.09 and reference error 4.5e-5, from $\log_2R$ | corrected to $p=\log_2(R-1)=0.17$, $e_{\rm ref}\approx4\cdot10^{-4}$; every blast error withdrawn; 14 ALL_RUNS rows rewritten; smooth cases changed only slightly (cloud p 3.17 → 3.00, $e_{\rm ref}$ 2.5e-10 → 2.9e-10) |
| 15:50 | preemptable links at nice 0 | replaced by one chain e30_P at nice 1000 (D24) |
| 16:18 | slab reference not converged (p = −0.2) | robustness-only verdict |

---

## Discrepancies (consistency check of this part)

1. **E29 P1 addendum.** The LOG (and ALL_RUNS row 240 A1) says that with the exact heat block the one- and two-solve GCRO counts are "IDENTICAL … in every cell run", with solution differences 5e-6 … 5e-3. `results/P1/onesolve_1d_exH.json` shows 4 of 24 cells with different counts: wave Mach 0.7 heat 30, CFL 4, exact LU, 69/71; wave at rest heat 1000, CFL 4 COCG 54/55, CFL 8 COCG 62/63, CFL 8 exact LU 63/72. Their solution differences reach 0.08, 0.19, 0.52 and 1.99. The heat-1000 rows were probably not finished when the LOG line was written, but the Mach-0.7 row contradicts it too.
2. **E29 P1, unheated GCRO.** The LOG says the solutions agree to ≤ 7e-16 (2.9e-9 in one capped cell). The table shows wave Mach 0.7 heat 0 at 3.2e-15 (CFL 8), 1.5e-14 and 1.2e-13 (capped CFL 16/32), and wave Mach 0.3 CFL 32 at 4.7e-14. These are still round-off, but above the bound quoted.
3. **E29 P1 backward error with COCG.** The LOG calls it "the COCG tolerance level". The file's worst value is 1.26e-4 (CFL 32, white noise), about 100× the COCG tolerance of 1e-6, presumably amplified by $\mu$. Equal for both forms, so the verdict stands.
4. **E29 heater 16³ (16:03 note).** The note says "CFL 1: floor failure". The result file shows only AC $k=2$ failed on the floor at CFL 1; HT and AC $k=1$ went non-finite during the step-1 solve.
5. **E29 GPU 200× base.** The LOG says "FAILED at step 10 (pass cap; 9 steps …)" and the table says "steps 9/11". The entry has 8 accepted steps (E1 8) and fails on the 9th scheme step (interval 10). "9 steps" counts the failed one.
6. **ALL_RUNS_TABLE.** Row numbers 240–243 are used twice (O1 rows and A1 rows). Row 245 (A1, fixed-window ladder) still reads "pending" for result, cost and verdict, though the LOG and result files hold the results (D12/D13).
7. **Results without a LOG verdict.** The TGV 16³ κ×8 ladder (D16), the E30 start4 arms (D28–D30: the start error is excluded as the low-$M$ source, while the LOG still calls it a candidate) and the TGV P3 tight arms (D30: the 2→5 anomaly is solve error at 2×) are in result files only.
8. **stall2g adoption time.** WEEKEND_ORDERS records "stall2g ADOPTED into the provisional base" at 13:43 EDT on 10-10. The E30 spec (13:45) and `results/OURS/config.json` say stall2 was not adopted, and every E30 cell ran without it. So the E30 verdicts (blast, slab, KH 100×) are for the pre-stall2g base.
9. **E30 cost report vs the reference rule.** `report/E30_cost_equal_error.md` (from `o1_cost_equal.py`) prints slab errors (4.35e-5 … 6.01e-4) and slab cost ratios (5.8–14.3×), although the slab reference is NOT converged; the reference-check guard is in `e30_tables.py` only. It also prints the KH largest-Mach 1× error (1.08e-8) with no reference-quality check, because RK3 $h/2$ was not run.
10. **Recomputed numbers that match** (no discrepancy):
    - E29 window orders 3.94 / 3.77 / 2.98 / 0.37 and 3.93 / 3.73 / 2.91 / 0.31;
    - GPU 10→20 order 0.07; 80× raw-$f$ saving 21 % (total) and wall +32 %;
    - in-situ heat table; break-even 2.08× / 1.08× / 1.9×; $\tau_{ac}$ $f$-equivalents 121 vs 103;
    - E30 corrected orders and $e_{\rm ref}$ for all five cases;
    - E30 pair orders for the cloud, KH and TGV P3;
    - cost ratios checked by recomputation (TGV P3 0.54, KH 4.03, cloud 0.64).
