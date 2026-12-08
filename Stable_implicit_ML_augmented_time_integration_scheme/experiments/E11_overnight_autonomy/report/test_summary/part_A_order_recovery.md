# Part A — Order recovery: floor band (E25), fair comparators (E26), order 4 (E27 Parts A, B and lane O1)

Every test run from Friday 9 October 2026 (≈13:00 EDT) to Saturday 10 October 2026 (≈13:30 EDT, last sync) in:
- the floor-band unit tests and the offline band replay (study folder `experiments/E25_e1_guard`);
- the fair-comparison comparator runs, the Taylor–Green order diagnostic, the tight-tolerance arms and the split-failure replay (`experiments/E26_linear_weights_fair`);
- order-4 recovery Part A, Part B and lane O1 incl. the gate (`experiments/E27_order4_recovery`).

Lanes C1 (cost/starters), O2 (Part B′) and R1 (E30) are not in this part, except where an O1 test reads them.

Sources: the LOG.md, report/*.md, results/*.json and code of the three folders; `E11_overnight_autonomy/report/ALL_RUNS_TABLE.md` rows 226–243; `docs/INCIDENT_LOG.md` (repo root). Every number below was copied from those files or recomputed from them. Recomputed numbers say so. "Not recorded" means no file holds the value.

---

## A.0 Definitions used throughout this part

### A.0.1 The implicit-slope step (as coded: `E8_implicit_slope_first_march/code/e8_step.py`, `e8_weights.py`)

$$E(X)\,u_{n+1}-\Delta t\,[EW_{n+1}](X)\,N(u_{n+1})-\Delta t^2\,[EW_d](X)\,\dot N(u_{n+1}) = P(X)\,u_n+\Delta t\,[EW_n](X)\,N_n+\Delta t\,[EW_{n-1}](X)\,N_{n-1}$$

- $X=\Delta t\,L$. $L$ is the exact heat-conduction Jacobian at $u_n$, including $\kappa'$. It acts on the energy row only and is rebuilt every step. The heat law is $\kappa=\kappa_0T^3$.
- $N(u)=f(u)-Lu$, where $f$ is the full JAX-Fluids right-hand side.
- The slope is a one-sided finite difference: $\dot N(u)=\dfrac{f(u+\varepsilon f(u))-f(u)}{\varepsilon}-L\,f(u)$, with $\varepsilon=10^{-7}(1+\|u\|_2)/\|f(u)\|_2$.
- The residual is $G(u)=F-[\,E u-\Delta t\,EW_{n+1}N(u)-\Delta t^2EW_d\dot N(u)\,]$. It costs 2 f per evaluation.
- The chord matrix is frozen at $u_n$: $A v=E v-\Delta t\,EW_{n+1}(J_n v-Lv)-\Delta t^2EW_d(J_n-L)J_n v$, with FD products.
  - Taylor–Green uses 2 f per inner iteration.
  - The heaters and the hot bump use 1 f, because reuse item 3 lags the second product.
- Predictor: exact-L SBDF2, $(\tfrac32 I-\Delta tL)u^P=2u_n-\tfrac12u_{n-1}+\Delta t(2N_n-N_{n-1})$, solved to $\tau_P=10^{-3}$. The hot bump instead starts from $u^0=u_n$ (arm "ii5g").
- Krylov solver: GCRO(10).
  - Heaters and hot bump: reuse items 1+3+5, item 2 off, $\tau_{in}=3\cdot10^{-2}$.
  - Taylor–Green: item 1, $\tau_{in}=3\cdot10^{-3}$.
- Heat preconditioner "6c", for a real pole $p$: the factor $(I-X_\kappa/p)$ is solved by frozen-$\kappa$ Jacobi-CG to $\tau_{CG}=10^{-3}$. One exact-$L$ Richardson correction follows: $w=w_0+M_\kappa^{-1}\big(r-(I-X/p)w_0\big)$.

**Weight sets** (coefficients constant first, in $x$; full precision in the json files named).

| set | $E$ | $P$ | $EW_{n+1}$ | $EW_n$ | $EW_{n-1}$ | $EW_d$ |
|---|---|---|---|---|---|---|
| running (production, "option B") | $(1-\gamma x)^5$, $\gamma=0.2780538411364523$ | $T_4(Ee^x)$: $1-0.390269x-0.117130x^2+0.0296971x^3+0.0114377x^4$ | $\tfrac{29}{48}-0.627454x+0.226916x^2-0.0184496x^3+0.00166205x^4$ | $\tfrac5{12}-0.279279x+0.0202917x^2$ | $-\tfrac1{48}+0.0164639x-0.00253646x^2$ | $-\tfrac18+0.115450x-0.0329279x^2+\gamma^5x^3$ |
| pe_run (O1: polynomial-exact numerators, running $E$, $P$) | as running | as running | $\tfrac{29}{48}-0.627454x+0.223454x^2-0.0298872x^3+0.00166205x^4$ | $\tfrac5{12}-0.279279x+0.0249076x^2+0.0114377x^3$ | $-\tfrac1{48}+0.0164639x-0.00369044x^2$ | $-\tfrac18+0.115450x-0.0306199x^2+0.00166205x^3$ |
| pe_pfloor (O1: polynomial-exact numerators, $E$ minimising $\sup\lvert P/E-e^x\rvert$ on $[-2000,0]$) | $1-0.700609x+0.232401x^2-0.0474391x^3+0.00635715x^4-0.000478643x^5$; poles $1.11276\pm5.13927i$, $3.44953\pm2.50540i$, $4.15702$ | $1+0.299391x+0.0317929x^2+0.00132472x^3+1.73268\cdot10^{-5}x^4$ | $\tfrac{29}{48}-0.210632x+0.0457855x^2-0.00635715x^3+0.000478643x^4$ | $\tfrac5{12}+0.00787679x+0.00322196x^2+1.73268\cdot10^{-5}x^3$ | $-\tfrac1{48}+0.00214676x-0.000243653x^2$ | $-\tfrac18+0.0291412x-0.00492988x^2+0.000478643x^3$ |
| r2_4443 (B2 per-weight minimax, 2 complex pairs + 1 real pole) | $1-0.689180x+0.224970x^2-0.0452703x^3+0.00599908x^4-0.000446087x^5$ | $1+0.310820x+0.0357900x^2+0.00177635x^3+1.70846\cdot10^{-5}x^4$ | $\tfrac{29}{48}-0.203942x+0.0436857x^2-0.00602079x^3+0.000446164x^4$ | $\tfrac5{12}+0.0129255x+0.00361993x^2+4.07635\cdot10^{-5}x^3+2.797\cdot10^{-7}x^4$ | $-\tfrac1{48}+0.00183695x-0.000258928x^2-1.963\cdot10^{-6}x^3-1.568\cdot10^{-8}x^4$ | $-\tfrac18+0.0278561x-0.00465627x^2+0.000445479x^3$ |
| pe_r2 | the r2_4443 $E$ and $P$; numerators from the polynomial-exact system | | | | | |

Sources: `e8_weights.py`, `results/O1/sets/*.json`, `results/B/set_route2_4443.json`.

Exact φ-weights (derived in A1 below). With $\Delta t\,W_X$ the weights of the variation-of-constants step:

$$W_{n+1}=\tfrac{-4x^3+5x^2e^x+4xe^x+14x-18e^x+18}{4x^4},\quad W_n=\tfrac{x^3e^x-x^2e^x-2xe^x-4x+6e^x-6}{x^4},$$
$$W_{n-1}=\tfrac{-x^2e^x+4xe^x+2x-6e^x+6}{4x^4},\quad W_d=\tfrac{-x^2e^x/2-x^2-3x+3e^x-3}{x^4},\qquad P/E\to e^x .$$

When the denominator has complex poles (r2_4443, pe_r2, pe_pfloor), the preconditioner follows it:
- one real 6c solve per real pole;
- one complex 6c solve per conjugate pair, by partial fractions, $[(I-X/p)(I-X/\bar p)]^{-1}v=2\,\mathrm{Re}[A(I-X/p)^{-1}v]$ with $A=1/(1-p/\bar p)$;
- the complex solve is COCG with complex Jacobi plus one exact-L Richardson correction (`code/o1_gpu.py`).

**Temperature form of 6c ("T form", E27 code/o1_gate.py `install_heat_wrapper`).**
- $\delta E=M^{-1}(r_E-e_T)+e_T$, with $e_T=u\cdot\delta m-\tfrac12|u|^2\delta\rho+c_vT\,\delta\rho$ evaluated at $u_n$.
- $\rho$ and $m$ pass through unchanged.
- It changes the solve path only, not the discrete scheme.

### A.0.2 Stop rule (E1 + guard + ruled fail-safe + floor band; `E15…/e15_gpu.py` E1Rule, `E25_e1_guard/code/e25_guard.py`)

At each pass $k$ the rule sees the true residual $\|G_k\|$ and the update norm $\|\delta_k\|$. It computes $\rho_k=\|\delta_k\|/\|\delta_{k-1}\|$, and $\hat s=\frac{\rho_k}{1-\rho_k}\|\delta_k\|$ if $\rho_k<0.9$, else $\hat s=\infty$.

1. **E1:** accept if $\hat s\le 0.1\,e_{est}$. Here $e_{est}$ is the step's error estimate, $\|(7/1440)\Delta t^5N^{(4)}\|$ from divided differences (ALL_RUNS §1.1).
2. **Guard (Sanaa ruling 2026-10-09, amended form):** E1 may accept only if $\|G_k\|\le c\|G_0\|$. $c=10^{-3}$ for the heaters, Taylor–Green and the hot bump; $10^{-2}$ for blasts. If the guard refuses, the ruled clauses below decide.
3. **Ruled fail-safe:**
   - accept if $\|G_k\|\le10^{-6}\|G_0\|$;
   - a floor registers at the first pass with $\|G_k\|\ge0.9\|G_{k-1}\|$, as floor $=\min_{\text{passes}}\|G\|$;
   - if floor $\le10^{-3}\|G_0\|$, accept at $\|G_k\|\le10\cdot$floor;
   - otherwise the step fails (clause FAIL_floor_gt_1e-3);
   - the pass cap of 10 is a failure (cap_hit); the inner cap is 100;
   - a failed step ends the march.
4. **Floor band (Ruling A, 2026-10-09 evening; default ON in new studies):**
   - if $10^{-3}<$ floor $\le2\cdot10^{-3}\|G_0\|$, one rescue pass at $\tau_{in}/10$;
   - after it, accept if $\|G\|\le10^{-3}\|G_0\|$ (clause S0_band_rescue) or if E1 + guard accept; otherwise fail.

### A.0.3 Error norm ("scheme norm"; `e8_scheme.Norm`, used by E26/E27 3D)

$$e(u)=\Big(\frac1{5N_c}\sum_{i=1}^{5}\sum_{\text{cells}}\Big(\frac{u_i-u_i^{ref}}{s_i}\Big)^2\Big)^{1/2},\qquad s_i=\max_{\text{cells}}|u_i^{ref}| .$$

- The sum runs over the 5 conserved fields $(\rho,m_x,m_y,m_z,E)$.
- This equals the RMS over the 5 fields of (per-field RMS ÷ max|reference field|).
- Population: every cell of the box, no mask.
- The 1D studies use their own norm, stated in their subsections.

### A.0.4 3D march conventions

- $h_{RK3}$ is the RK3 step at CFL 0.5 on the most restrictive of the acoustic, viscous and heat limits, taken from the stored start state.
- A cell at $M$ has $\Delta t=M h_{RK3}$ and ends at $T_M=t_0+\lfloor K/M\rfloor M h_{RK3}$, with $K$ the window in $h_{RK3}$.
- **Start interval:**
  - $u_{n-1}=u(t_0)$; $u_n$ is RK3 at $h_{RK3}$ over the first interval ($\lceil M\rceil$ substeps).
  - Its cost is $3M$ f plus 3 f of history: start f $=3M+3$.
  - The step counter $j=1$ is the start interval. Scheme steps are $j\ge2$, and there are $\lfloor K/M\rfloor-1$ of them.
  - "Failed at $j$" therefore means the $(j-1)$-th scheme step.
- Orders: $p=\ln(e_2/e_1)/\ln(\Delta t_2/\Delta t_1)$, always at a common time stated with the number.

### A.0.5 Cost and machines

- **Raw f:** counted full-f calls. Wall: measured seconds, device-synced, after a JIT warm-up, diagnostics excluded.
- **Cluster:** ORCD L40S GPU nodes; the node id is in each entry.
- **Deterministic flag.** Every O1 gate cell and gate diagnostic ran with `--xla_gpu_deterministic_ops=true`. The E26 comparators, the A4 cells and the O1 3D candidate cells did not. The measured time of one f differs:

| jobs | flag | $t_f$ on 128³ | $t_f$ on 64³ |
|---|---|---|---|
| E26, A4, O1 candidate cells | off | 36.6–37.1 ms | 4.19–4.24 ms |
| gate cells | on | 61.0–61.7 ms | 7.04–7.15 ms |
| weak-heater replay "nodet" (flag off; base twin with flag on) | off | 37.23 ms (twin 61.65 ms) | — |

  Wall seconds measured with and without the flag are not on the same clock (Discrepancies D1).
- **Laptop:** the 1D, scalar, design and unit-test work ran on the laptop CPU. Several 1D jobs ran there at the same time (E27 LOG ~17:00–19:30), so the laptop walls are indicative only.

---

## A.1 Floor-band unit tests (E25 Ruling A; `E25_e1_guard/code/test_e25_band.py`, run inside `test_e25_guard.py`)

**Goal.** Before any GPU use, check on the laptop that the floor tolerance band does exactly what Ruling A says.
- It fires only for $10^{-3}<$ floor $\le2\cdot10^{-3}\|G_0\|$.
- It runs one rescue pass at $\tau_{in}/10$, then accepts or fails.
- It changes nothing when it does not fire.

**What it does.**
- A fake GCRO solver records the tolerance of every solve.
- Scripted sequences of $(\|\delta_k\|,\|G_k\|)$ are fed to the guarded E1 rule. Clauses, tolerances and band records are checked.
- The test file holds 30 band checks (A0–A9). The guard file holds 29 checks of the guard and the item-2 rule. Total: 59.

**Equations.** The band of A.0.2. The heater inner tolerance is $\tau_{in}=3\cdot10^{-2}$, so a rescue solve must run at $3\cdot10^{-3}$. Floor and E1 logic as in A.0.2.

**Case and grid.** No grid.
- The main pattern is the logged strong-heater 1000 h_RK3 step 2: $\|G_k\|/\|G_0\|=2.0587\cdot10^{-2},1.3042\cdot10^{-2},1.0579\cdot10^{-3},1.0294\cdot10^{-3}$, contractions 0.0744, 0.279, 0.741, $e_{est}=3.87\cdot10^{-6}$.
- Blast-family sequences use $c=10^{-2}$.
- Random sequences use seed 2611.

**Time steps.** None (the rule is driven directly).

**Simulation time.** None.

**Error (reference / period / norm).** No numerical error; pass/fail checks only.

**Cost.** Laptop, seconds; wall not recorded. Re-executed for this summary on 2026-10-12 (laptop, `python test_e25_guard.py`): 59/59 PASS.

**Results.**

| check | what | outcome |
|---|---|---|
| A0 | the solver patch wraps GCRO once | PASS |
| A5 | band OFF: the logged pattern fails at pass 4 (as E25 ran) | PASS |
| A1 | band ON: arms at pass 4; rescue solve at $3\cdot10^{-3}$ = $\tau_{in}/10$; inner cap unchanged; rescue $9.5\cdot10^{-4}$ accepted (S0_band_rescue); exactly $10^{-3}$ accepted; tolerance reset to 1 | PASS |
| A1b | blast floor $1.15\cdot10^{-2}>2\cdot10^{-3}$: no rescue even with $c=10^{-2}$ | PASS |
| A1c / A1d | rescue accepted by E1 + guard (heater, $8\cdot10^{-4}$); E1 passes at $1.5\cdot10^{-3}$ but the guard refuses → step fails | PASS |
| A2 | rescue reaches $1.01\cdot10^{-3}$ → fails; non-finite rescue → fails; only one rescue pass | PASS |
| A3 | floor $2.5\cdot10^{-3}$ → fails at once, tolerance untouched | PASS |
| A4 | floor $=2\cdot10^{-3}$ → band; floor $=10^{-3}$ → old clause; decision table (unchanged, band, band, fail) | PASS |
| A9 | band armed on the cap pass → outcome "armed_not_run"; a new step resets the tolerance | PASS |
| A6 | 4000 random sequences: no fire → identical to band OFF on 3907/3907; fires → identical up to the arming pass on 93/93 | PASS |
| A7 | arming without the solver patch raises | PASS |
| A8 | Ruling B registry (hot bump starts from $u_n$, arm ii5g, items 1,3,5, $c=10^{-3}$; heaters keep the predictor; band constants in the source) | PASS |
| guard file (29 checks) | family $c$; refusal and fall-through; $\|G\|=c\|G_0\|$ accepted; identical to E1Rule on 2000/2000 random satisfied sequences (477 E1 accepts); amended = combined form on 2000/2000; item 2 + E1 raises; install idempotent | PASS |

**Verdict and later corrections.**
- 59/59 PASS. The band is implemented as ruled and is a no-op when it does not fire.
- The GPU validation (`spec/BAND_VALIDATION_TODO.md`) was never run; it was deferred by the coordinator on 2026-10-10.
- The band was then used ON in every O1 gate cell, through a sha-asserted byte copy, `code/e25_guard_band_copy.py`. Only one gate arm has a band record with the band firing: the weak-heater replay "unstart" at 20× (A.32).

## A.2 Offline replay of the logged floors through the band (`E25_e1_guard/code/e25_band_replay.py` → `report/E25_band_replay.md`, `results/band_replay.json`)

**Goal.** Say what the band would have decided on every floor that the E25 GPU runs recorded with the band OFF. Above all: does it rescue the strong heater at 1000 h_RK3, where 3 of 4 runs failed on floor $1.03\cdot10^{-3}$, a GPU-noise cliff?

**What it does.**
- It reads every per-pass step record of E25 (`results/steps/*/step_*.json`; 36 cells).
- For each registered floor it applies `band_decision`.
- It records the reduction a rescue would have to deliver, $10^{-3}/$floor, and the last logged pass contraction.
- It is not a run: the outcome of a rescue pass is unknown.

**Equations.** decision = unchanged if $f\le10^{-3}$; band if $10^{-3}<f\le2\cdot10^{-3}$; fail if $f>2\cdot10^{-3}$, with $f=$ floor$/\|G_0\|$. Needed reduction $=10^{-3}/f$. Last contraction $=g_k/g_{k-1}$.

**Case and grid.** As run in E25:
- strong heater 128³ (Δx = 1/128; blast with κ = 0.216T³, Gaussian heater of power 1.646e-2);
- blast 64³ (Δx = 1/64);
- weak heater 128³;
- hot bump 64³;
- the replicas of the strong heater.

**Time steps.** As run in E25. The focus cells:
- strong heater 1000 × h_RK3 = 2.802e-3 (h_RK3 = 2.8021e-6);
- blast 64³ 2 × h_RK3 = 8.667e-3 (h_RK3 = 4.3337e-3).

**Simulation time.** As run in E25. Strong heater: t₀ = 1.1000020, window 9000 h_RK3; the failures were at step $j=2$.

**Error (reference / period / norm).** None (decisions only).

**Cost.** Laptop, seconds; not recorded.

**Results.**

| cell | step | ‖G_k‖/‖G0‖ per pass (as run) | floor/‖G0‖ | band decision | rescue must cut ‖G‖ by | last logged contraction |
|---|---|---|---|---|---|---|
| strong heater 1000 h, ladder cell | 2 | 0.02059, 0.01304, 0.001058, 0.001029 | 1.02936e-3 | band → rescue (outcome unknown) | ×0.9715 | 0.973 |
| replica r2 | all 8 | no floor registered | — | not consulted | — | — |
| replica r3 | 2 | same sequence | 1.02904e-3 | band | ×0.9718 | 0.973 |
| replica r4 | 2 | same sequence | 1.02929e-3 | band | ×0.9715 | 0.973 |
| blast 64³, 2 h | 50 | 0.01688, 0.0106, 0.009589 | 9.589e-3 | fail | — | — |

Over all 36 E25 cells:
- 7 cells registered a floor.
- The band would fire on 3 of them (the three failed 1000 h steps).
- 4 floors stay failures (floor > 2e-3‖G0‖): blast 64³ 2 h; hot bump 200 Δt_cond (arm i5g); 3000 Δt_cond (ii5g); and the smoke twin of the 200 Δt_cond cell.
- No other floor lies in the band.

Recomputed checks:
- $10^{-3}/1.02936\cdot10^{-3}=0.97148$ ✓;
- $0.001029/0.001058=0.973$ ✓.

**Verdict and later corrections.**
- The band would arm on exactly the three GPU-noise failures. Whether the τ/10 rescue reaches $10^{-3}$ is unknown: it needs −2.9 %, and the last logged pass gave −2.7 %.
- The blast stays a failure.
- No GPU validation followed. Later, the gate showed that the strong heater at 1000 h fails for every weight set in that configuration, with floor ≈ 0.020–0.043 ‖G0‖, far outside the band (A.24, A.27).

---

## A.3 E26 smoke: identity check of the linear-weight f and one step of each case (`E26…/results/entries/SMOKE__*`)

**Goal.**
- Prove that E26's f, with the linear reconstruction weights $(1/10,6/10,3/10)$, HLLC and limiters on, is E17's f bit for bit.
- Take one scheme step, one RK3 step and one split substep on each of the five cases before the chains start.

**What it does.**
- 40 RK3 steps at $h/4$ from $t_0$ on Taylor–Green 128³, compared with E17's stored checkpoint h4_000010.
- One scheme step (j = 2) per case with the frozen E15-arm-c configuration and the amended guard.
- For the hot bump: $\|f_{lin}-f_{WZ}\|/\|f_{WZ}\|$ at $t_0$, and a re-measured $\Delta t_{cond}$.

**Equations.**
- Scheme of A.0.1 with running weights.
- Hot bump: $\Delta t_{cond}=0.9\cdot2.51/|\lambda_{max}(J f)|$, with $\lambda_{max}$ by Arnoldi-40, seed 7001.

**Case and grid.**
- Taylor–Green 128³ (1/128) and 64³ (1/64): Taylor–Green vortex, Mach 0.35, ΔT 0.5, γ = 5/3, μ = 1e-6, κ = 0.05T³. The velocity formula is not recorded in the files read.
- Weak heater 128³: blast, Gaussian heater power 1.646e-3, κ = 0.216T³, T₀ = 1e-3.
- Strong heater 128³: the same with power 1.646e-2.
- Hot bump 64³: gas at rest, $T_{bg}=0.392556$, $p=6\cdot10^{-4}$, Gaussian T bump of peak $4T_{bg}$, σ = 6 cells, κ = 0.216T³.

**Time steps.**

| step | Δt |
|---|---|
| TGV 128³ | 10 × 1.0200e-4 = 1.020e-3 |
| TGV 64³ | 4 × 4.0802e-4 = 1.632e-3 |
| weak heater | 100 × 2.3097e-5 = 2.310e-3 |
| strong heater | 90 × 2.8021e-6 = 2.522e-4 |
| hot bump | 200 × Δt_cond = 6.461e-6 |

**Simulation time.** One RK3 start interval plus one scheme step from each case's $t_0$.

**Error (reference / period / norm).** Identity: maximum relative difference per field against E17's state after 40 RK3 h/4 steps. No time error was measured.

**Cost.** One job: 25428338, 14 min, node3501. Per-step raw f is in the results.

**Results.**
- Identity: bitwise. Maximum relative difference 0 on all 5 fields.
- Hot bump: $\|f_{lin}-f_{WZ}\|/\|f_{WZ}\|=2.63\cdot10^{-18}$ at $t_0$. Δt_cond: $|\lambda_{max}|=7.01633\cdot10^7$ for both f, ratio 0.99999967. The stored 3.230479e-8 was kept.

| case | clause | passes | ‖G‖/‖G0‖ final | raw f | wall s |
|---|---|---|---|---|---|
| TGV 128³ 10× | E1 | 3 | 1.76e-8 | 26 | 2.15 |
| TGV 64³ 4× | E1 | 2 | 5.68e-7 | 18 | 0.30 |
| weak heater 100× | E1 | 2 | 7.56e-4 | 10 | 1.09 |
| strong heater 90× | E1 | 2 | 1.26e-5 | 9 | 0.93 |
| hot bump 200 Δt_cond (predictor start) | FAIL_floor_gt_1e-3 | 2 | 0.535 | 8 | 0.15 |

**Verdict and later corrections.** SMOKE_PASS. The hot-bump failure is the known predictor-start failure at ≥ 200 Δt_cond; it was recorded and did not gate the smoke. The scheme cells themselves were paused (Sanaa ruling 2026-10-09, 15:05) before any ran.

## A.4 E26 RK3 at its own step h_RK3 on the linear-weight f (5 cases; entries `RK3__*`)

**Goal.** Give the explicit baseline its error and cost at its own stable step on the same f, for the cost-at-target-error comparison.

**What it does.** SSP-RK3 at $M=1$ over each window, with counted f. It records the error at every reference checkpoint and raw f / wall at every interval end.

**Equations.** SSP-RK3, 3 f per step (traced 3, runtime 3.0).

**Case and grid.** The five linear-weight cases of A.3.

**Time steps.** 1 × h_RK3 on each case (table). Acoustic CFL of h_RK3, derived from the split's first own-max step at CFL 0.9 (A.7) as $0.9/(\text{own max}/h)$:

| case | h_RK3 | acoustic CFL |
|---|---|---|
| TGV 128³ | 1.0200e-4 | 0.0178 |
| TGV 64³ | 4.0802e-4 | 0.0353 |
| weak heater | 2.3097e-5 | 1.91e-3 |
| strong heater | 2.8021e-6 | 3.11e-4 |
| hot bump | Δt_cond 3.2305e-8 | 2.58e-6 |

**Simulation time.**

| case | t₀ → T | steps |
|---|---|---|
| TGV 128³ | 1.200025 → 1.2408247 | 400 |
| TGV 64³ | 1.2000025 → 1.2816055 | 200 |
| weak heater | 0.60000039 → 0.66236162 | 2700 |
| strong heater | 1.100002 → 1.1252205 | 9000 |
| hot bump | 0 → 3.0043e-3 | 93000 |

There is no start interval.

**Error (reference / period / norm).**
- Against the RK3 h/4 reference of A.5, scheme norm A.0.3, at each checkpoint; the window-end value is quoted.
- Hot bump: at each cell's end time 31 M Δt_cond.

**Cost.** ORCD L40S, flag off.

| case | raw f | wall s | wall per step s | t_f ms |
|---|---|---|---|---|
| TGV 128³ | 1200 | 34.1 | 0.0853 | 36.70 |
| TGV 64³ | 600 | 2.1 | 0.0107 | 4.19 |
| weak heater | 8100 | 232.3 | 0.086 | 36.94 |
| strong heater | 27000 | 773.1 | 0.0859 | 37.11 |
| hot bump | 279000 | 965.0 | 0.0104 | 4.24 |

**Results.**

| case | error at window end |
|---|---|
| TGV 128³ | 4.06e-12 (= E17, maximum difference 0 over 40 checkpoints) |
| TGV 64³ | 1.75e-10 |
| weak heater | 6.36e-7 |
| strong heater | 8.42e-8 |
| hot bump at 1550 / 3100 / 6200 / 15500 / 31000 / 93000 Δt_cond | 6.06e-10 / 2.81e-10 / 1.36e-10 / 5.25e-11 / 2.66e-11 / 1.45e-11 |

**Verdict and later corrections.**
- RK3's error lies below every scheme error on every case. No equal-error ratio against RK3 exists without extrapolation (A.36).
- The strong-heater RK3 error is not a converged number: RK3 runs at order 0.56–0.88 on that case (A.34), while the reference-error estimate assumes order 3 (D2).

## A.5 E26 RK3 h/4 references (5 cases; entries `REF__*`, `REFCHK__TGVL_128`)

**Goal.** Provide the truth for every 3D error in E26 and E27.

**What it does.**
- SSP-RK3 at $h_{RK3}/4$ from $t_0$, storing the state at every checkpoint.
- Taylor–Green 128³ re-uses E17's certified files, after the identity check of A.3 and a sha-manifest check.

**Equations.** Self-error estimate $e_{ref}\approx e_{RK3}(h)/63$ (assumes order 3).

**Case and grid.** As A.4.

**Time steps.** h_RK3/4:

| case | Δt |
|---|---|
| TGV 128³ | 2.54998e-5 |
| TGV 64³ | 1.02004e-4 |
| weak heater | 5.77419e-6 |
| strong heater | 7.00515e-7 |
| hot bump | 8.0762e-9 |

**Simulation time.** The full windows of A.4:

| case | steps | wall s |
|---|---|---|
| TGV 64³ | 800 | 8 |
| weak heater | 10800 | 928 |
| strong heater | 36000 | 3092 |
| hot bump | 372000 | 3862 |
| TGV 128³ | E17's files | — |

**Error (reference / period / norm).** Estimated self-errors:
- TGV 128³: 6.5e-14 (E17, h/2 march). E27 lane O2 later measured RK3 h/8 vs h/4 = 2.5e-14 (40 h) and 8.5e-14 (400 h).
- weak heater: 1.01e-8 (= e_RK3/63);
- strong heater: 1.34e-9 (= e_RK3/63; invalid there, see D2);
- TGV 64³: 2.8e-12;
- hot bump: per checkpoint, e.g. 9.97e-12 at 1500 Δt_cond.

**Cost.** In the table above (ORCD L40S, flag off).

**Results.** All five complete. TGV 128³: the plan checkpoints equal E17's, none missing.

**Verdict and later corrections.**
- Converged by at least 10³ against the scheme errors on Taylor–Green, the weak heater and the hot bump.
- On the strong heater the order-3 estimate is not valid (D2). The reference's own error there is not recorded. A first-order estimate from the h/2 run gives ≈ 1.8e-8 at 1000 h (derived, D2). That is still more than 10× below the scheme errors (≥ 1.58e-6 at 9000 h), so the scheme verdicts stand.

## A.6 E26 corrected split ladders (5 cases; entries `SPL__*`)

**Goal.** Build the fair stiff comparator's error/cost curve on the same f, and measure its order.

**What it does.** Strang splitting per step:
1. conduction over Δt/2;
2. RK3 on $f-f_{heat}$ with acoustic substeps at CFL 0.9;
3. conduction over Δt/2.

Cells above the split's own acoustic maximum are not run.

**Equations.**
- Conduction: two-stage L-stable SDIRK2, $\gamma=1-1/\sqrt2$, on the energy row ($\rho$, $m$, kinetic energy fixed).
- κ and the Jacobi diagonal are re-evaluated at every stage, with ≤ 3 fixed-point updates to $|\delta y|/|y|\le10^{-10}$.
- Jacobi-CG at $\tau_{CG}=10^{-10}$ per solve.
- Flow: SSP-RK3 on $f-f_{heat}$ (E19 arm ii / E23 code).

**Case and grid.** As A.4.

**Time steps (M × h_RK3; absolute) and results.**

| case | M (Δt) | substeps | error at T_M | raw f | wall s | CG solves / its | κ evals | Picard stages > tol |
|---|---|---|---|---|---|---|---|---|
| TGV 128³ | 2 (2.04e-4) | 200 | 1.48e-8 | 600 | 27.2 | 1600 / 4297 | 1200 | 0 |
| | 5 (5.10e-4) | 80 | 7.89e-8 | 240 | 11.6 | 800 / 2590 | 640 | 0 |
| | 10 (1.02e-3) | 40 | 3.08e-7 | 120 | 6.3 | 480 / 1821 | 400 | 0 |
| | 20 (2.04e-3) | 20 | 1.18e-6 | 60 | 3.4 | 240 / 1324 | 200 | 0 |
| | 40 (4.08e-3) | 10 | 4.46e-6 | 30 | 2.0 | 120 / 1030 | 100 | 0 |
| | 80, 120, 150 | not run (above split max) | | | | | | |
| TGV 64³ | 1 (4.08e-4) | 200 | 4.53e-8 | 600 | 6.0 | 1980 / 4400 | 1580 | 0 |
| | 2 (8.16e-4) | 100 | 1.78e-7 | 300 | 3.3 | 1200 / 2800 | 1000 | 0 |
| | 4 (1.632e-3) | 50 | 7.14e-7 | 150 | 1.7 | 600 / 1766 | 500 | 0 |
| | 10 (4.08e-3) | 20 | 4.37e-6 | 60 | 0.8 | 240 / 1103 | 200 | 0 |
| | 20 (8.16e-3) | 10 | 1.66e-5 | 30 | 0.5 | 120 / 830 | 100 | 0 |
| | 40 | not run | | | | | | |
| weak heater | 10 (2.31e-4) | 270 | 6.02e-6 | 810 | 45.9 | 4320 / 18780 | 3780 | 0 |
| | 20 (4.62e-4) | 135 | 1.23e-5 | 405 | 25.4 | 2160 / 14223 | 1890 | 11 |
| | 50 (1.155e-3) | 54 | 2.93e-5 | 162 | 12.7 | 864 / 10496 | 756 | 216 |
| | 90 (2.079e-3) | 30 | 5.57e-5 | 90 | 8.5 | 480 / 8379 | 420 | 120 |
| | 100 (2.310e-3) | 27 | 6.08e-5 | 81 | 7.9 | 432 / 8052 | 378 | 108 |
| | 300 (6.929e-3) | 9 | 2.78e-4 | 27 | 3.9 | 144 / 5028 | 126 | 36 |
| | 400 (9.239e-3) | 6 | 4.13e-4 (at 2400 h) | 18 | 3.0 | 96 / 3917 | 84 | 24 |
| strong heater | 10 (2.80e-5) | 900 | 8.24e-7 | 2700 | 147.8 | 12600 / 57600 | 10800 | 0 |
| | 20 (5.60e-5) | 450 | 1.63e-6 | 1350 | 80.5 | 7200 / 39951 | 6300 | 0 |
| | 50 (1.401e-4) | 180 | 4.46e-6 | 540 | 38.6 | 2880 / 27901 | 2520 | 584 |
| | 90 (2.522e-4) | 100 | 9.64e-6 | 300 | 25.1 | 1600 / 22678 | 1400 | 400 |
| | 450 (1.261e-3) | 20 | 1.50e-4 | 60 | 8.9 | 320 / 11826 | 280 | 80 |
| | 1000 (2.802e-3) | 9 | 5.75e-4 | 27 | 5.5 | 144 / 8310 | 126 | 36 |
| hot bump | 50 Δt_cond (1.615e-6) | 31 | 6.39e-5 | 93 | 1.5 | 496 / 3120 | 434 | 48 |
| | 100 (3.23e-6) | 31 | 1.05e-4 | 93 | 1.5 | 496 / 3734 | 434 | 51 |
| | 200 (6.461e-6) | 31 | 1.70e-4 | 93 | 1.5 | 496 / 4382 | 434 | 54 |
| | 500 (1.615e-5) | 31 | 2.94e-4 | 93 | 1.6 | 496 / 5306 | 434 | 44 |
| | 1000 (3.23e-5) | 31 | 4.24e-4 | 93 | 1.7 | 496 / 6016 | 434 | 39 |
| | 3000 (9.691e-5) | 31 | 6.82e-4 | 93 | 1.7 | 475 / 7138 | 413 | 31 |

**Simulation time.**
- The windows of A.4. Cells end at $T_M$; the weak heater at 400 h ends at 2400 h.
- Hot bump: each cell is 31 steps from $t_0=0$ to 31 M Δt_cond.
- There is no start interval; Strang runs from $t_0$.

**Error (reference / period / norm).** Against the A.5 reference, scheme norm, at each checkpoint. The table gives the error at the cell's end.

**Cost.** In the table above (ORCD L40S, flag off): raw f = 3 × substeps in every cell (consistency check by the E26 sync agent).

**Results (orders).** Adjacent-pair slopes at the latest common checkpoint, and the median over the asymptotic range:

| case | pair slopes | median |
|---|---|---|
| TGV 128³ | 1.83, 1.96, 1.94, 1.92 | 1.93 |
| TGV 64³ | 1.98, 2.00, 1.98, 1.93 | 1.98 |
| weak heater | 1.03, 0.95, 1.09, 0.83, 1.38, 1.56 | 1.06 |
| strong heater | 0.99, 1.10, 1.31, 1.70, 1.68 | 1.31 |
| hot bump | 1.84, 1.75, 1.64, 1.53, 1.42 | 1.64 |

Recomputed checks:
- TGV 128³ 2→5: $\ln(7.89\text{e-}8/1.48\text{e-}8)/\ln2.5=1.83$ ✓;
- hot bump 50→100 at c = 1500 Δt_cond: $\ln(2.371\text{e-}4/6.626\text{e-}5)/\ln2=1.84$ ✓ (from the entry files; the end-time errors in the table are at different times and do not give it).

**Verdict and later corrections.**
- The split is second order on Taylor–Green and about first order on both heaters.
- On the heaters the SDIRK2 fixed-point loop missed its 1e-10 target in many stages from M = 20 on ("Picard stages > tol"). This was recorded and not investigated.
- The comparator curves were used unchanged by the gate (A.36).

## A.7 E26 split at its own largest stable step (5 cases; entries `SPLF__*`)

**Goal.** Find the split's largest step: at every step, Δt = the acoustic CFL 0.9 limit recomputed from the current state.

**What it does.** Strang as in A.6, with an adaptive step $\Delta t=0.9\Delta x/\max(c+|v|)$, capped at the window end.

**Equations.** As A.6 and the step formula above.

**Case and grid.** As A.4.

**Time steps.** First step from the record ($dt/h$ at $u_0$):

| case | first step / h | first step absolute | acoustic limit |
|---|---|---|---|
| TGV 128³ | 50.56 | 5.16e-3 | |
| TGV 64³ | 25.50 | 1.04e-2 | |
| weak heater | 471.9 | 1.09e-2 | |
| strong heater | 2898.4 | 8.12e-3 | |
| hot bump | 93000 (window cap) | 3.00e-3 | 348746 Δt_cond |

**Simulation time.** The whole window from $t_0$.

| case | steps |
|---|---|
| TGV 128³, TGV 64³ | 8 |
| weak heater | 6 |
| strong heater | 2, the second non-finite |
| hot bump | 1, non-finite |

**Error (reference / period / norm).** Against A.5, scheme norm, at the window end.

**Cost.**

| case | raw f | wall s | CG its | κ evals |
|---|---|---|---|---|
| TGV 128³ | 24 | 1.5 | 939 | 80 |
| TGV 64³ | 24 | 0.3 | 755 | 80 |
| weak heater | 18 | 2.9 | 4156 | 84 |
| strong heater | 6 | 1.1 | 1590 | 20 |
| hot bump | 3 | 0.1 | 1067 | 10 |

**Results.**

| case | status | error at window end |
|---|---|---|
| TGV 128³ | ok | 6.79e-6 |
| TGV 64³ | ok | 2.52e-5 |
| weak heater | ok | 4.98e-4 |
| strong heater | NON-FINITE (step 2) | — |
| hot bump | NON-FINITE (step 1) | — |

**Verdict and later corrections.**
- Label defect (E26 LOG 21:55): the tables' "mean Δt" is window ÷ number of steps. Strong heater "4500 h" is not a step: the only completed step was 2898 h. Hot bump "93000" is the window cap, not a stability limit.
- The cause of the two failures was found by the replay of A.10. The split's largest stable step on the strong heater lies between 1000 h (completes, A.6) and 2898 h.

## A.8 E26 Taylor–Green 128³ order diagnostic (arms base / ε×10 / ε×0.1 / start at h/4; entries `DIAG__TGVL_128__x*__{base,eps10,eps01,start4}`)

**Goal.** Explain why the running scheme shows order ≈ 2 rather than 4 on linear-weight Taylor–Green (E17). Change one thing at a time:
- the FD slope ε (×10, ×0.1);
- the start interval (RK3 at h/4);
- the error read at common end times.

The tight-solve arm is A.9.

**What it does.** Runs the frozen scheme ("base": running weights, E15 arm c flow configuration, item 1, $\tau_{in}=3\cdot10^{-3}$, E1 + guard $10^{-3}$) and the three variants at $M=2,5,10,20$. Errors are read at 100, 200, 300, 400 h_RK3, which every M divides.

**Equations.**
- A.0.1 with running weights.
- eps10/eps01: every FD ε × 10 or × 0.1 ($\varepsilon_C=10^{-6}$ / $10^{-8}$; both the slope and the Krylov FD products).
- start4: the start interval by RK3 at $h/4$.

**Case and grid.** Taylor–Green 128³, Δx = 1/128, $h_{RK3}=1.0200\cdot10^{-4}$, $t_0=1.20002502$.

**Time steps.**

| M | Δt | scheme steps |
|---|---|---|
| 2 | 2.04e-4 | 199 |
| 5 | 5.10e-4 | 79 |
| 10 | 1.020e-3 | 39 |
| 20 | 2.040e-3 | 19 |

$|x|_{max}\approx0.996M$: 19.9 at 20×, 10.0 at 10× (A4 power iteration). Acoustic CFL ≈ 0.018 M.

**Simulation time.** $t_0\to t_0+400h$ (T = 1.2408247). The start interval (M RK3 substeps) is included; start4 uses 4M substeps.

**Error (reference / period / norm).**
- Reference: E17's linear-weight RK3 h/4, self-error 6.5e-14.
- Period: errors at the common times 100/200/300/400 h after the whole march.
- Norm: scheme norm.
- Order: production order (solver error included), adjacent pairs at each common time.

**Cost.** ORCD L40S, flag off.

| arm | raw f at M = 2 / 5 / 10 / 20 | wall s at M = 2 / 5 / 10 / 20 |
|---|---|---|
| base | 2795 / 1674 / 977 / 667 | 206.1 / 128.3 / 78.2 / 54.8 |
| start4 | 2813 / 1719 / 1067 / 847 | 206.3 / 129.7 / 80.7 / 59.9 |

eps10 and eps01 have the same f as base.

**Results.**

| arm | M | clauses | e(100) | e(200) | e(300) | e(400) | max ‖G‖/‖G0‖ accepted |
|---|---|---|---|---|---|---|---|
| base | 2 | S0 1e-6 ×199 | 8.9e-11 | 1.35e-10 | 1.47e-10 | 1.58e-10 | 4.96e-8 |
| base | 5 | E1 2, S0 77 | 3.34e-10 | 4.26e-10 | 3.98e-10 | 3.66e-10 | 5.94e-9 |
| base | 10 | E1 2, S0 37 | 2.17e-9 | 2.88e-9 | 2.83e-9 | 2.75e-9 | 2.41e-8 |
| base | 20 | E1 3, S0 16 | 9.87e-9 | 1.33e-8 | 1.43e-8 | 1.48e-8 | 4.56e-7 |
| eps10 | 2–20 | as base | 8.92e-11 … 9.87e-9 | | | 1.58e-10, 3.66e-10, 2.75e-9, 1.48e-8 | |
| eps01 | 2–20 | as base | identical to base (3 digits) | | | | |
| start4 | 2–20 | as base | 8.89e-11 … identical | | | | |

Slopes (2→5, 5→10, 10→20):

| common time | slopes, all four arms |
|---|---|
| 100 h | 1.44, 2.70, 2.19 |
| 200 h | 1.25, 2.76, 2.21 |
| 300 h | 1.08 (eps01 1.09), 2.83, 2.34 |
| 400 h | 0.92 (eps10 0.91), 2.91, 2.43 |

Recomputed checks at 400 h:
- $\ln(3.66/1.58)/\ln2.5=0.917$ ✓;
- $\ln(2.75\text{e-}9/3.66\text{e-}10)/\ln2=2.91$ ✓;
- $\ln(1.48\text{e-}8/2.75\text{e-}9)/\ln2=2.43$ ✓.

**Verdict and later corrections.**
- The FD ε and the start interval do not limit the order: errors identical to 3–4 digits.
- E27 found that the limit at 10→20 is the weights (A.16, A.21).
- The M = 2 cell sits on a solver floor (all steps accepted by the 1e-6 clause; the gate repeats 1.57e-10).

## A.9 E26 tight-tolerance arms (Taylor–Green 128³; entries `DIAG__TGVL_128__x*__tight`)

**Goal.** Remove the solve error to see the pure scheme order.

**What it does.** As base, except:
- accept only at $\|G\|\le10^{-10}\|G_0\|$ (no E1, no floor clause);
- $\tau_{in}=10^{-8}$;
- pass cap 30.

**Equations.** As A.8 with that stop rule.

**Case and grid.** As A.8.

**Time steps.** M = 2, 5, 10, 20, i.e. 2.04e-4 … 2.04e-3.

**Simulation time.** Planned $t_0\to+400h$. Every cell ended at its first scheme step (j = 2).

**Error (reference / period / norm).** None: no step completed.

**Cost.** Raw f / wall to the failure, ORCD L40S:

| M | raw f | wall s |
|---|---|---|
| 2 | 371 | 36.1 |
| 5 | 500 | 49.7 |
| 10 | 631 | 62.8 |
| 20 | 891 | 92.2 |

**Results** (step records `results/steps/DIAG__*tight/step_00002.json`).

| M | G0 | ‖G‖ per pass (first 4) | floor/‖G0‖ | update norms | clause |
|---|---|---|---|---|---|
| 2 | 5.41e-5 | 5.41e-5 → 2.35e-9 → 2.59e-14 → 1.82e-14 (flat) | 3.36e-10 | 5.1e-5, 1.2e-9, 8.5e-15, 3.5e-15 … | cap_hit (30 passes) |
| 5 | 2.94e-4 | → 2.88e-7 → 1.12e-11 → 3.49e-13 | 1.18e-9 | … 1.2e-14 | cap_hit |
| 10 | 4.86e-3 | → 9.81e-6 → 1.60e-9 → 4.77e-12 | 9.55e-10 | … 3.1e-14 | cap_hit |
| 20 | 0.169 | → 4.13e-4 → 2.56e-7 → 2.90e-10 → 8.18e-11 | 4.84e-10 | 1.7e-4, 2.4e-7, 1.5e-10, 1.3e-13, 9.3e-14 flat | cap_hit |

**Verdict and later corrections.**
- Not a solver failure. The Newton updates reach round-off while $\|G\|$ stalls 3–12× above $10^{-10}\|G_0\|$. That is the float64 noise floor of the FD-slope residual.
- The fail_reason text says "pass cap (10)", although the cap was 30 and 30 passes ran. This is a label defect (E26 LOG).
- E27 lane O2 confirmed it: the tight step-1 error equals the adopted step-1 error to 3 digits.
- The floor-free order was later measured with a converged solve that stops on update round-off (A.28).

## A.10 E26 split-failure replay (sub-part attribution; job 25457845; `results/splf_diag/{H1_128,HOT_64}.json`)

**Goal.** Find which sub-part of the split's own-largest step makes the non-finite states: conduction half 1, RK3 stages 1–3, or conduction half 2.

**What it does.**
- Replays the first own-max step from the same context. It records the state after each sub-part: finite counts per field; min ρ, p, T and internal energy with their location; the Picard record.
- Isolation arms: RK3 alone at Δt, Δt/2, Δt/4; conduction alone (both halves from $u_0$).
- Faithfulness: the manual RK3 stages reproduce the production RK3 step to $4.4\cdot10^{-16}$ (strong heater) and $4.3\cdot10^{-19}$ (hot bump).

**Equations.** As A.6.

**Case and grid.**
- Strong heater 128³ (1/128), $t_0=1.1000020$.
- Hot bump 64³ (1/64), $t_0=0$.

**Time steps.**
- Strong heater: 2898.4 × h_RK3 = 8.121e-3 (acoustic CFL 0.9). The conduction half-step is 4.06e-3.
- Hot bump: 93000 × Δt_cond = 3.004e-3 (the window cap; the acoustic limit is 348746 Δt_cond). The conduction half-step is 1.5e-3.

**Simulation time.** One step from $t_0$.

**Error (reference / period / norm).** None. Positivity and finiteness diagnostics only.

**Cost.** One GPU job: 25457845, node3512, 3 min (wall 16.4 s and 15.9 s per case). The CPU twin 25457959 failed at context build by design (the context asserts an L40S).

**Results.**

| case | after conduction half 1 | RK3 stages 1–3 | after conduction half 2 | isolation arms |
|---|---|---|---|---|
| strong heater | positive; Picard converged (last changes 4.2e-6, 1.2e-6) | positive; min p 5.9e-4; max T 0.58 → 1.93 | 208 cells T ≤ 0: min T −0.374, min p −0.0123 at (64,64,64); ρ ≥ 0.0548; Picard not converged (4.0e-4, 9.4e-3 vs 1e-10) | RK3 alone at Δt, Δt/2, Δt/4 positive; conduction alone positive |
| hot bump | 480 cells T ≤ 0: min T −0.668 at (31,31,31); max T 1.56 → 0.45; Picard 2.9e-2 not converged | f non-finite in 744 cells in all 5 fields at stage 1; 2000–5280 cells by stage 3 | — | RK3 alone finite and positive; conduction alone reproduces the 480 cells |

**Verdict and later corrections.**
- The split's conduction SDIRK2 sub-solve (≤ 3 fixed-point κ updates) undershoots below zero temperature at large conduction steps when κ(T) ∝ T³ changes strongly inside the step. The explicit part stays inside its limit.
- The sha256 of both json files was re-verified against ORCD at 00:50 (462d978c…, 4b422f36…).

---

## A.11 E27 A1 — exact φ-weights derived and checked (laptop, symbolic; `code/a1_exact_weights.py` → `results/A1/a1_exact_weights.json`)

**Goal.** Get the exact weights the running rational weights try to approximate, and check them. They must return the $x\to0$ values $\tfrac{29}{48},\tfrac5{12},-\tfrac1{48},-\tfrac18$ and satisfy the four joint fourth-order conditions identically. Then locate where the running weights differ.

**What it does.**
- Derives the weights with sympy from the variation-of-constants formula and the cubic Hermite interpolant of $N$ through $N_{n-1}$ ($s=-1$), $N_n$ ($s=0$), $N_{n+1}$ ($s=1$) and $\Delta t\dot N_{n+1}$ (slope at $s=1$).
- Runs checks (a)–(f).

**Equations.**
- $u_{n+1}=e^xu_n+\Delta t\int_0^1e^{(1-s)x}p(s)\,ds$, so $W_X(x)=\int_0^1e^{(1-s)x}b_X(s)\,ds$.
- Hermite basis: $b_{n+1}=-\tfrac34s^3+\tfrac12s^2+\tfrac54s$, $b_n=s^3-s^2-s+1$, $b_{n-1}=-\tfrac14s^3+\tfrac12s^2-\tfrac14s$, $b_d=\tfrac12s^3-\tfrac12s$.
- Closed forms as in A.0.1.
- Joint conditions with numerators $n_X=EW_X$:
  - $R_0=n_1+n_n+n_m-E\psi_0$;
  - $R_1=-n_n-2n_m+n_d+E\psi_1$;
  - $R_2=(n_n+4n_m)/2-E\psi_2$;
  - $R_3=(-n_n-8n_m)/6+E\psi_3$;
  - with $\psi_m=\sum_j x^j/(j!(m+j+1)m!)$.
- Hermite remainder weight $\frac{-4x^2-18x+(x^3-2x^2-6x+24)e^x-24}{24x^5}\to\tfrac7{1440}$.

**Case and grid.** None (scalar functions of $x$).

**Time steps.** None. The table is evaluated at $x=-0.1,-1,-2,-8,-34,-150,-600,-2000$.

**Simulation time.** None.

**Error (reference / period / norm).** Symbolic identities. The cross-check against E6's ψ-formulas at $x\in\{-1,-22,-1000,-0.01\}$ gives worst relative difference 0.0.

**Cost.** Laptop, seconds; not recorded.

**Results.**
- (a) The $x\to0$ values are exactly 29/48, 5/12, −1/48, −1/8.
- (b) All four $R_m/E$ simplify to 0 symbolically; their Taylor coefficients are 0 through $x^9$.
- (c) E6 agreement 0.0.
- (d) Running numerators equal $E\times$exact through $x^1$; each first differs at $x^2$.
- (e) The running $P$ matches $Ee^x$ through $x^5$.
- (f) Hermite remainder weight 7/1440.

Rational vs exact on the stiff axis:

| x | P/E (running) | e^x | W_n running / exact | W_{n+1} running / exact |
|---|---|---|---|---|
| −1 | 0.36801 | 0.36788 | 0.21004 / 0.20728 | 0.43363 / 0.43651 |
| −8 | 0.0811 | 3.35e-4 | 0.01133 / 0.00630 | 0.1044 / 0.1193 |
| −34 | 0.1121 | 1.71e-15 | 2.67e-4 / 9.73e-5 | 0.02588 / 0.02933 |
| −600 | 0.01108 | ≈0 | 5.61e-8 / 1.85e-8 | 1.648e-3 / 1.667e-3 |
| −2000 | 3.41e-3 | 0 | 1.52e-9 / 5.00e-10 | 4.98e-4 / 5.00e-4 |

**Verdict and later corrections.**
- PASS. The exact set is the right target.
- The running weights are $O(1)$ wrong for $|x|\gtrsim1$: $P/E\sim-6.9/x$; $W_n$ and $W_{n-1}$ are ≈ 3× the exact values at $|x|\ge34$.

## A.12 E27 A2/A3 — 1D ladders with the adopted solver (arms rational, rational_u, exact_u, krylov_u; laptop; `code/a2_ladder.py`, `e27_step1d.py`; `results/A2/{ewave,hpulse}_{rational,rational_u,exact_u,krylov_u}.json`)

**Goal.** Ask whether the order loss is the weights. Under the adopted solver, compare the running rational weights with the exact φ-weights on a ladder of heat stiffness $|x|_{max}$.

**What it does.** The adopted heat-only step mirrored in 1D (E18 StepA), with:
- linear reconstruction weights;
- the E25 guard $10^{-3}$;
- FGMRES(10) in place of GCRO (declared deviation).

Each arm changes one thing:
- **rational**: running weights, production E-multiplied form.
- **rational_u**: running weights, unmultiplied form, with right preconditioner $M_u^{-1}=M^{-1}E(X)$ (form check).
- **exact_u**: exact weights, dense matrix functions, unmultiplied form.
- **krylov_u**: exact weights through the A4 Krylov code.

There are two readings:
- **ladder**: 20 steps at Δt, error at $21\Delta t$.
- **pair**: the same end time with 41 steps at Δt/2, starting from $u(\Delta t/2)$.

**Equations.**
- Step of A.0.1, in 1D.
- Unmultiplied form: $u-\Delta tW_1N(u)-\Delta t^2W_d\dot N(u)=Ru_n+\Delta tW_nN_n+\Delta tW_mN_{n-1}$, with chord $A_u=I-\Delta tW_1(J-L)-\Delta t^2W_d(J-L)J$.
- Pair order $p=\log_2[e(\Delta t)/e(\Delta t/2)]$ at the common time $21\Delta t$.
- Ladder slope: $\log$ err vs $\log\Delta t$ over the rungs at fixed $n=20$; order = slope − 1.

**Case and grid.** 1D periodic $[0,1)$, $N=128$, Δx = 1/128, γ = 5/3, R = 0.6, κ = κ₀T³. κ₀ is chosen so that $|x|_{max}=600$ falls at acoustic CFL 0.5 (heat ratio $h_{ac}/h_{heat}=478$).
- **Entropy wave with conduction ("ewave")**: $\rho=1+0.2e^{-(d/0.05)^2}$, $u=0.3$, $p=0.6$; κ₀ = 2.351; $h_{RK3}=1.1313\cdot10^{-5}$ ($h_{ac}=5.4087\cdot10^{-3}$); $|\lambda(L_{EE})|_{max}=1.9968\cdot10^5$ at $u_0$.
- **Heated pulse ("hpulse")**: $\rho=1$, $u=0$, $p=0.6(1+0.5e^{-(d/0.05)^2})$; κ₀ = 0.7071; $h_{RK3}=1.2020\cdot10^{-5}$ ($h_{ac}=5.7468\cdot10^{-3}$); $|\lambda|_{max}=1.8793\cdot10^5$.

**Time steps.** $\Delta t=|x|/|\lambda|_{max}$:

| \|x\|max | M × h_RK3 | Δt ewave | Δt hpulse | acoustic CFL |
|---|---|---|---|---|
| 2 | 0.885 | 1.0016e-5 | 1.0642e-5 | 0.0017 |
| 8 | 3.541 | 4.0064e-5 | 4.2569e-5 | 0.0067 |
| 34 | 15.05 | 1.7027e-4 | 1.8092e-4 | 0.0283 |
| 150 | 66.40 | 7.5120e-4 | 7.9817e-4 | 0.125 |
| 600 | 265.6 | 3.0048e-3 | 3.1927e-3 | 0.500 |

**Simulation time.**
- Start: $u_0$ is the initial state; $u_1=u(\Delta t)$ by fine RK3 at $h_{RK3}/16$ (exact start, not counted as a scheme step).
- Ladder: 20 scheme steps to $T=21\Delta t$. Ewave $T$: 2.103e-4, 8.41e-4, 3.58e-3, 1.578e-2, 6.31e-2. Hpulse: 2.235e-4 … 6.705e-2.
- Pair: 41 steps at Δt/2 to the same $T$.

**Error (reference / period / norm).**
- Reference: classical RK4 at $h_{RK3}/32$ on the same f. Self-error against $h_{RK3}/16$: 1.4e-15 … 3.2e-14.
- The spec's SSP-RK3 at $h_{RK3}/4$ was not converged at small $|x|$: 1.9e-10 (ewave) and 1.2e-9 (hpulse) at $|x|=2$, the level of the scheme errors. It was replaced (declared deviation) and is still reported per cell.
- Norm: $\|(u-u_{ref})w\|_2$ with $w=1/(\max|u_{0,f}|\sqrt{3N})$ — the 3 fields $(\rho,m,E)$, all 128 cells, scaled by the initial state.
- Period: the end time $21\Delta t$ (one value per march).

**Cost.** Raw f of the 20-step march. Laptop wall s for a 20-step march: rational 1–4 s (82 s at 600); exact_u 32–54 s (167 s at 600); krylov_u 101–157 s. Several jobs ran concurrently and the exact_u jobs were restarted with resume (LOG ~17:00), so the walls are indicative only.

**Results.** e(Δt) / e(Δt/2) / pair order; clauses of the 20-step march; raw f.

Ewave:

| \|x\| | rational | rational_u | exact_u |
|---|---|---|---|
| 2 | 1.055e-9 / 7.82e-12 / 7.08 (S0 17, E1 3; 281 f) | 1.055e-9 / 7.82e-12 / 7.08 | 1.056e-9 / 7.76e-12 / 7.09 (281 f) |
| 8 | 1.859e-9 / 4.50e-9 / −1.27 (E1 20; 383) | 1.883e-9 / 4.48e-9 / −1.25 | 2.054e-9 / 4.48e-9 / −1.13 (383) |
| 34 | 1.032e-7 / 2.03e-8 / 2.34 (359) | 1.197e-7 / 2.13e-8 / 2.49 | 1.301e-7 / 2.37e-8 / 2.46 (355) |
| 150 | 4.646e-6 / 6.53e-7 / 2.83 (429) | 4.271e-6 / 6.57e-7 / 2.70 | 4.042e-6 / 6.67e-7 / 2.60 (429) |
| 600 | 4.466e-5 (FAILED step 3, FAIL_floor_gt_1e-3) / 1.588e-5 / 1.49 (657) | 4.440e-5 / 1.568e-5 / 1.50 (493) | 3.736e-5 / 1.369e-5 / 1.45 (521) |

Hpulse:

| \|x\| | rational | rational_u | exact_u | krylov_u |
|---|---|---|---|---|
| 2 | 3.666e-10 / 2.91e-11 / 3.65 (E1 20; 361) | 3.661e-10 / 2.91e-11 / 3.65 | 3.456e-10 / 2.84e-11 / 3.60 | not run |
| 8 | 1.312e-8 / 1.38e-9 / 3.25 | 1.308e-8 / 1.37e-9 / 3.25 | 1.429e-8 / 1.50e-9 / 3.25 | 1.429e-8 / 1.50e-9 / 3.25 |
| 34 | 3.834e-7 / 7.47e-8 / 2.36 (419) | 3.841e-7 / 7.71e-8 / 2.32 | 4.623e-7 / 9.32e-8 / 2.31 | 4.625e-7 / 9.32e-8 / 2.31 |
| 150 | 6.526e-6 / 2.18e-6 / 1.58 (467) | 6.523e-6 / 2.18e-6 / 1.58 | 7.708e-6 / 2.64e-6 / 1.54 | not run |
| 600 | 5.336e-4 (FAILED step 7; 4 floor-clause entries in the clause count) / 1.770e-5 / 4.91 | 5.386e-5 (FAILED step 1) / 1.763e-5 / 1.61 | 5.972e-5 (FAILED step 1) / 2.051e-5 / 1.54 | not run |

Ladder slopes − 1 (2→8, 8→34, 34→150, 150→600):

| case | rational | rational_u | exact_u |
|---|---|---|---|
| ewave | −0.59, 1.78, 1.56, 0.63 | −0.58, 1.87, 1.41, 0.69 | −0.52, 1.87, 1.32, 0.60 |
| hpulse | 1.58, 1.33, 0.91, 2.18 | 1.58, 1.34, 0.91, 0.52 | 1.69, 1.40, 0.90, 0.48 |

Recomputed check: hpulse rational, $|x|=8$: $\log_2(1.312\text{e-}8/1.376\text{e-}9)=3.25$ ✓.

**Verdict and later corrections.**
- In 1D, exact and running weights give the same errors (within ≈ 20 %) at every rung, and the form change moves nothing (≤ 15 %). The weights are not the limiting 1D error.
- The ewave orders 7.08 and −1.27 at $|x|=2$ and 8 are artifacts, not time orders. With the adopted solver the S0 $10^{-6}\|G_0\|$ clause accepts a solve error (1.05e-9) 60× the time error (1.7e-11, tight arm A.13).
- The failed 600 cells (floor clause) give pair values that mix a failed march with a completed one; hpulse rational 4.91 is not an order.
- A3_tables.md is a snapshot taken before every tight cell finished. Its "pending" cells and "-" ladder slopes are filled in the json files read here (D3).

## A.13 E27 A2 — 1D tight-solve arms (rational_tight, rational_u_tight, exact_u_tight)

**Goal.** The same comparison as A.12 with the solve error removed, so that the time error alone is compared.

**What it does.** As A.12, with the stop rule "tight":
- accept at $\|G\|\le10^{-10}\|G_0\|$ (clause tight_1e-10), or within 2× the registered floor when floor ≤ $10^{-5}\|G_0\|$ (tight_floor);
- $\tau_{in}=10^{-8}$; caps 30 passes / 100 inner.

$10^{-10}$ alone is unreachable in 1D: the FD slope floors $\|G\|$ near $1.5\cdot10^{-7}\|G_0\|$ (probe at $|x|=8$: 15 passes × 300 inner, wall limit).

**Equations.** As A.12.

**Case and grid.** As A.12.

**Time steps.** As A.12.

**Simulation time.** As A.12.

**Error (reference / period / norm).** As A.12.

**Cost.** Raw f of the 20-step march (laptop). Ewave rational_tight: 921 / 10981 / 14467 / 27677 / 38837 at $|x|$ = 2 / 8 / 34 / 150 / 600. The other arms are lower (table). Walls 7–2091 s, laptop, concurrent jobs.

**Results.** e(Δt) / e(Δt/2) / pair order (20-step f).

| case, \|x\| | rational_tight | rational_u_tight | exact_u_tight |
|---|---|---|---|
| ewave 2 | 1.735e-11 / 3.707e-12 / 2.23 (921) | same (671) | 1.599e-11 / 3.631e-12 / 2.14 (691) |
| ewave 8 | 1.770e-9 / 1.617e-10 / 3.45 | same (1205) | 1.942e-9 / 1.727e-10 / 3.49 (1205) |
| ewave 34 | 1.111e-7 / 1.819e-8 / 2.61 | same (1703) | 1.365e-7 / 2.105e-8 / 2.70 (1743) |
| ewave 150 | 4.308e-6 / 6.638e-7 / 2.70 | same (2777) | 4.075e-6 / 6.714e-7 / 2.60 (2663) |
| ewave 600 | 4.466e-5 / 1.584e-5 / 1.50 | 4.477e-5 / 1.583e-5 / 1.50 (32003) | 3.757e-5 / 1.382e-5 / 1.44 (32353) |
| hpulse 2 | 3.724e-10 / 3.043e-11 / 3.61 (1369) | same (1353) | 3.515e-10 / 2.976e-11 / 3.56 (1323) |
| hpulse 8 | 1.305e-8 / 1.368e-9 / 3.25 | same | 1.421e-8 / 1.496e-9 / 3.25 |
| hpulse 34 | 3.824e-7 / 7.439e-8 / 2.36 | same | 4.607e-7 / 9.022e-8 / 2.35 |
| hpulse 150 | 6.526e-6 / 2.178e-6 / 1.58 | same | 7.724e-6 / 2.650e-6 / 1.54 |
| hpulse 600 | 4.549e-5 / 1.770e-5 / 1.36 | same | 5.332e-5 / 2.066e-5 / 1.37 |

Ladder slopes − 1:

| case | rational_tight | exact_u_tight |
|---|---|---|
| ewave | 2.34, 1.86, 1.46, 0.69 | 2.46, 1.94, 1.29, 0.60 |
| hpulse | 1.57, 1.33, 0.91, 0.40 | 1.67, 1.40, 0.90, 0.39 |

**Verdict and later corrections.**
- Tight solves confirm A.12: exact = running within ≈ 20 % at every rung. Pair orders fall from ≈ 3.5 to ≈ 1.4 as $|x|$ grows, for both sets.
- B3's pass criterion (1D order ≥ 3.8 up to $|x|=600$) is unattainable even with exact weights.

## A.14 E27 A2 — 1D attribution arms (constant κ, linear heat, 3D-like start)

**Goal.** Attribute the 1D order loss. One change each, tight solve, running vs exact weights.

**What it does.**
- **kconst**: constant conductivity $\kappa=\kappa_0T_{max}^3$ (heat linear in T; T(u) unchanged).
- **klin**: fully linear heat, i.e. constant κ and $T=E/(\rho_0c_v)$ in the heat term, so L is exact and N = flow only.
- **start3d**: the start interval as in 3D, RK3 at $h_{RK3}$ instead of the exact start.

**Equations.** As A.12.

**Case and grid.** As A.12. κ₀ is recomputed so that $|x|_{max}=600$ stays at CFL 0.5: ewave klin κ₀ = 1.974; hpulse kconst and klin κ₀ = 0.6595.

**Time steps.** The same Δt per $|x|$ as A.12. Rungs 2, 8, 34, 150 (start3d: 8, 34).

**Simulation time.** As A.12. start3d replaces the exact $u_1$ by RK3 at $h_{RK3}$ over the first interval.

**Error (reference / period / norm).** As A.12. Each arm has its own RK4 h/32 reference with the same change, self-error ≤ 1e-14.

**Cost.** 20-step f 451–18551; laptop walls 74–1237 s, concurrent.

**Results.** e(Δt) / e(Δt/2) / pair order.

| arm | \|x\| = 2 | 8 | 34 | 150 |
|---|---|---|---|---|
| ewave kconst, running | 1.026e-11 / 7.12e-13 / 3.85 | 1.626e-9 / 1.406e-10 / 3.53 | 1.599e-7 / 1.911e-8 / 3.06 | 5.698e-6 / 1.266e-6 / 2.17 |
| ewave kconst, exact | 1.040e-11 / 7.22e-13 / 3.85 | 1.705e-9 / 1.456e-10 / 3.55 | 1.697e-7 / 2.016e-8 / 3.07 | 5.843e-6 / 1.329e-6 / 2.14 |
| ewave klin, running | 7.812e-13 / 5.15e-14 / 3.92 | 1.478e-10 / 1.166e-11 / 3.66 | 1.508e-8 / 1.913e-9 / 2.98 | 4.169e-7 / 1.111e-7 / 1.91 |
| ewave klin, exact | 7.730e-13 / 5.20e-14 / 3.89 | 1.539e-10 / 1.195e-11 / 3.69 | 1.604e-8 / 2.023e-9 / 2.99 | 4.160e-7 / 1.144e-7 / 1.86 |
| ewave start3d, running | — | 1.785e-9 / 1.743e-10 / 3.36 | 1.112e-7 / 1.822e-8 / 2.61 | — |
| ewave start3d, exact | — | 1.958e-9 / 1.852e-10 / 3.40 | 1.365e-7 / 2.108e-8 / 2.70 | — |
| hpulse kconst, running | 1.578e-11 / 9.89e-13 / 4.00 | 2.828e-9 / 2.229e-10 / 3.67 | 2.921e-7 / 3.725e-8 / 2.97 | 8.809e-6 / 2.459e-6 / 1.84 |
| hpulse kconst, exact | 1.475e-11 / 1.022e-12 / 3.85 | 2.944e-9 / 2.287e-10 / 3.69 | 3.117e-7 / 3.950e-8 / 2.98 | 9.110e-6 / 2.591e-6 / 1.81 |
| hpulse klin, running | 1.577e-11 / 9.88e-13 / 4.00 | 2.826e-9 / 2.228e-10 / 3.67 | 2.926e-7 / 3.734e-8 / 2.97 | 9.203e-6 / 2.626e-6 / 1.81 |
| hpulse klin, exact | 1.475e-11 / 1.022e-12 / 3.85 | 2.943e-9 / 2.286e-10 / 3.69 | 3.122e-7 / 3.960e-8 / 2.98 | 9.510e-6 / 2.765e-6 / 1.78 |
| hpulse start3d, running | — | 1.271e-8 / 1.355e-9 / 3.23 | 3.826e-7 / 7.471e-8 / 2.36 | — |
| hpulse start3d, exact | — | 1.396e-8 / 1.515e-9 / 3.20 | 4.609e-7 / 9.057e-8 / 2.35 | — |

**Verdict and later corrections.**
- Removing the κ(T) nonlinearity restores ≈ 3.9–4.0 at $|x|=2$, but the order still falls to ≈ 3.0 at 34 and ≈ 1.8–2.2 at 150, for both weight sets.
- The 3D-like start changes nothing.
- In 1D the weights never matter for $|x|\le150$.
- Lane O2 later traced the small-Δt part of the 1D loss to the κ(T) nonlinearity carried in N with L frozen. That is outside this part.

## A.15 E27 scalar Prothero–Robinson model (laptop; `code/a2_scalar.py` → `results/A2/scalar.json`, `scalar_set_route2_4443.json`; O1: `results/O1/design/pr_scalar_pe_run.{json,md}`)

**Goal.** Cross-check A.12–A.14 on the classic stiff order-reduction problem: running vs exact weights, then the B2 candidate r2_4443 and the O1 set pe_run.

**What it does.** Solves the scalar implicit step exactly (converged chord) for $u'=\lambda_Lu+N(u,t)$ with:
- $N=\lambda_Nu+g(t)$, $g=\varphi'-(\lambda_L+\lambda_N)\varphi$;
- exact solution $u=\varphi(t)=\cos\omega t$.

Readings:
- ladder: 20 steps from the exact $u_0$, $u_1$, error at $21\Delta t$;
- pair: 41 steps at Δt/2 to the same end;
- fixedT: global error at $T=1$ with $n=\mathrm{round}(1/\Delta t)$.

**Equations.** $E u-\Delta t(EW_1)N(u,t_1)-\Delta t^2(EW_d)\dot N(u,t_1)=Pu_n+\Delta t(EW_n)N_n+\Delta t(EW_m)N_{n-1}$, with $\dot N=\lambda_Nf+g'$.

**Case and grid.** $\lambda_L=-10^4$; $\lambda_N\in\{0,0.3i\}$; $\omega\in\{1,10\}$.

**Time steps.** $\Delta t=|x|/10^4$: 2e-4, 8e-4, 3.4e-3, 1.5e-2, 6e-2 for $|x|$ = 2, 8, 34, 150, 600.

**Simulation time.** Ladder end $21\Delta t$; fixedT $T=1$ (5000 … 17 steps).

**Error (reference / period / norm).** $|u-\cos\omega t|$ against the exact solution, at the end time.

**Cost.** Laptop, seconds.

**Results.** err20 / pair order. $\lambda_N=0$ and $0.3i$ give the same values except at round-off.

| set | ω | \|x\| = 2 | 8 | 34 | 150 | 600 |
|---|---|---|---|---|---|---|
| running | 1 | 1.94e-8 / 3.12 | 1.92e-6 / 1.99 | 3.25e-5 / 0.61 | 1.92e-4 / 0.10 | 6.36e-4 / 0.02 |
| exact | 1 | 1.1e-16 / – | 4.4e-16 / – | 1.68e-14 / 2.24 | 3.47e-13 / 2.05 | 2.02e-12 / 2.08 |
| route2_4443 | 1 | 3.37e-6 / 3.62 | 1.34e-4 / 2.21 | 5.09e-4 / 0.60 | 6.66e-4 / 0.13 | 2.55e-4 / 0.12 |
| pe_run | 1 | 2.2e-16 / – | 7.8e-16 / – | 4.0e-14 / 2.40 | 9.3e-13 / 2.08 | 5.6e-12 / 2.10 |
| running | 10 | 1.94e-6 / 3.12 | 1.91e-4 / 1.99 | 3.00e-3 / 0.62 | 4.56e-4 / 1.21 | 1.78e-3 / 1.15 |
| exact | 10 | 6.21e-14 / 3.84 | 5.60e-12 / 2.99 | 1.29e-10 / 2.22 | 3.62e-9 / 2.04 | 5.54e-8 / 1.93 |
| route2_4443 | 10 | 3.36e-6 / 3.62 | 1.31e-4 / 2.21 | 3.74e-4 / 0.61 | 6.97e-4 / 0.13 | 6.83e-4 / −0.08 |
| pe_run | 10 | 6.0e-14 / 3.94 | 8.1e-12 / 3.40 | 3.1e-10 / 2.47 | 9.7e-9 / 2.07 | 1.5e-7 / 1.90 |

fixedT orders (running, ω = 1): 2.33, 0.96, 0.20, 0.03.

Pair "orders" at round-off level (exact and pe_run at ω = 1, $|x|\le8$) are meaningless.

**Verdict and later corrections.**
- Running weights collapse to an error flat near 5e-4 for $|x|\ge34$. Exact weights are 4–8 decades smaller, with a pair order ≈ 2 at large $|x|$: the exact integrator's own PR behaviour, local error ≈ $\Delta t^4/x^2$.
- Reading rule: in the stiff range the order alone cannot separate weight sets on a PR problem; the error level does.
- r2_4443 is no better than running at $|x|\ge34$, and worse at $|x|=2$ (3.4e-6 vs 1.9e-8). The per-weight minimax objective is wrong.
- pe_run tracks the exact weights within 2.7× (A.19). The 3D cell later disagreed with the scalar ranking of r2_4443 (A.21).

## A.16 E27 A4 — 3D exact-weight check by Krylov (Taylor–Green 128³; job 25433033, node3408; `results/A4/entries`, `report/A4_tables.md`)

**Goal.** The definitive test: in 3D, do exact φ-weights recover the order the running weights lose?

**What it does.** The E26 arm "gt" cell (adopted configuration: 6c, GCRO(10) item 1, $\tau_{in}=3\cdot10^{-3}$, E1 + guard $10^{-3}$, caps 10/100), with one change per arm:
- **rat**: running weights, production form.
- **kex**: exact φ-weights applied by Krylov, in the unmultiplied form with right preconditioner $M^{-1}E(X)$.
- **ratu**: running weights in the same unmultiplied Krylov form. This separates the weight change from the form/solver change.

Smoke entries: SMOKE|KRY (Krylov identity, tolerance, rational check on the real 128³ operator) and one step of kex and of ratu at 20×.

**Equations.**
- $e^Xv_0+\sum_{k=1}^p\varphi_k(X)w_k$ = the top block of $\exp(\tilde A)[v_0;e_p]$, with augmented matrix $\tilde A=\begin{bmatrix}X&W\\0&J\end{bmatrix}$ (Al-Mohy & Higham).
- Arnoldi with a scaled inner product, Expokit time stepping, Saad error estimate, tolerance $10^{-10}$ relative, $m\le60$.
- $W_X=\sum_kc_{X,k}k!\varphi_{k+1}(X)$, with $c$ the Hermite basis coefficients.
- Order $=\log_2(e(20\times)/e(10\times))$ at 400 h.

**Case and grid.** Taylor–Green 128³, Δx = 1/128, linear weights, $h_{RK3}=1.0200\cdot10^{-4}$, $t_0=1.2000250$.

**Time steps.**
- 10 × h_RK3 = 1.020e-3: 39 scheme steps, $|x|_{max}=10.0$.
- 20 × h_RK3 = 2.040e-3: 19 steps, $|x|_{max}=19.9$ (power iteration).

**Simulation time.** $t_0\to t_0+400h$, with the RK3 start interval (10 or 20 substeps, 33 or 63 f) included.

**Error (reference / period / norm).** E17's certified RK3 h/4 reference (self-error 6.5e-14), scheme norm, at 400 h (and every 40 h). Production order: solve error included; kex accepted every 20× step by E1.

**Cost.** Raw f (steps + start) and wall s, ORCD L40S, flag off, $t_f$ ≈ 36.6–37.0 ms.

| arm | 10× f / wall | 20× f / wall | Krylov calls / L / m max 10× ; 20× |
|---|---|---|---|
| rat | 977 / 79 | 667 / 56 | — |
| kex | 1029 / 353 | 771 / 400 | 551 / 8007 / 17 ; 393 / 7842 / 23 |
| ratu | 1047 / 1761 | 769 / 1955 | 1160 / 31880 / 32 ; 804 / 29028 / 40 |

**Results.**

| arm | clauses 10× ; 20× | passes / inner 10× ; 20× | e(400 h) 10× | e(400 h) 20× | order 10→20 |
|---|---|---|---|---|---|
| rat | E1 2, S0 37 ; E1 3, S0 16 | 117 / 316 ; 57 / 226 | 2.751e-9 | 1.484e-8 | 2.43 |
| kex | E1 13, S0 26 ; E1 19 | 114 / 345 ; 56 / 279 | 1.575e-10 | 1.596e-9 | 3.34 |
| ratu | E1 39 ; E1 19 | 117 / 351 ; 56 / 278 | 2.748e-9 | 1.482e-8 | 2.43 |

Errors along the window (20×), after one scheme step (40 h) → 400 h:
- rat 4.62e-9 → 1.48e-8;
- kex 9.60e-10 → 1.60e-9;
- kex 10× decays from 3.39e-10 at 40 h to 1.58e-10 at 400 h.

Smoke: Krylov identity 5.68e-10; tolerance $10^{-10}$ vs $10^{-12}$ differs by 1.61e-11; rational check 9.3e-15; one step each E1.

Recomputed checks: $17.47\times$ and $9.30\times$ (rat/kex); $\log_2(1.596\text{e-}9/1.575\text{e-}10)=3.34$ ✓.

**Verdict and later corrections.**
- In 3D the weights matter: 17× / 9.3× smaller error, order 2.43 → 3.34, still below 3.8.
- ratu = rat to 3 digits, so the gain is the weights, not the form or the solver.
- The first-step / start-layer hypothesis written here was refuted by O1. A set with the running P/E (pe_run) gets the same gain (A.21). Lane O2's developed-start runs show the start costs ≤ 25 %.
- Label defect: A4_tables.md says "every 20 h" for the along-window table, but the columns are every 40 h (D4).

---

## A.17 E27 B1 — Route 1: repeated-pole weights, $E=(1-\gamma x)^5$ (laptop; `code/b_design.py`, `b12_routes.py` → `results/B/route1.json`)

**Goal.** Ask whether rational weights with the production denominator can be made uniformly accurate, with sup error ≤ $10^{-3}$ on $x\in[-2000,0]$, while keeping the Taylor conditions at 0.

**What it does.** For each $\gamma$ on a scan and each set of numerator degrees, a linear program finds the numerators that minimise the joint sup error:
- under the ten joint conditions at $x=0$;
- with $W_d\le0$ on the grid;
- with $P=T_4(Ee^x)$ fixed by the order condition.

**Equations.**
- Objective $S=\max\big(\sup|P/E-e^x|,\ \max_k\sup|W_k-W_k^{ex}|/(|W_k^{ex}|+10^{-3})\big)$.
- The grid is dense on $[-2000,0]$: 1500 points on $[-10,0]$ plus 2500 log-spaced points.

**Case and grid.** Scalar, no grid.

**Time steps.** None.

**Simulation time.** None.

**Error (reference / period / norm).** Sup over the grid against the exact φ-weights (A.11).

**Cost.** Laptop; "minutes–hours" (ALL_RUNS row 236). Not recorded precisely.

**Results.**

| numerator degrees ($EW_{n+1},EW_n,EW_{n-1},EW_d$) | best γ | joint sup S | $\sup\lvert P/E-e^x\rvert$ |
|---|---|---|---|
| 4,2,2,3 | 0.269 | 0.143 | 0.143 |
| 4,3,3,3 | 0.481 | 0.0906 | 0.0903 |
| 4,4,4,3 | 0.431 | 0.0696 | 0.0696 |

Other values:
- Minimum over γ of $\sup|P/E-e^x|$: 1.9e-2 at γ = 0.355.
- Running γ = 0.278: 0.128.
- Running set per weight (relative, floor 1e-3): $P$ 0.128, $W_{n+1}$ 0.144, $W_n$ 0.78, $W_{n-1}$ 0.18, $W_d$ 0.094.

**Verdict and later corrections.** Route 1 cannot reach $10^{-3}$: $P/E$ alone is ≥ 1.9e-2 for any γ.

## A.18 E27 B2/B3 — Route 2: distinct (complex) poles, and the B3 checks (laptop; `code/b12_routes.py`, `b2_pfloor.py`, `b2_focus.py`, `b3_checks.py` → `results/B/route2_P_floor.json`, `route2_focus.json`, `set_route2_4443.json`, `b3_checks.json`)

**Goal.**
- Find denominators $E=\prod_{j=1}^5(1-x/p_j)$ with complex-conjugate poles whose weights are uniformly accurate on $[-2000,0]$.
- Check the candidates: the $x\to0$ values, ρ ≤ 1 on the option-B map extended to $z_L=-2000$, the Hermite constant unchanged.

**What it does.**
- (i) **P-floor**: for each pole layout, minimises $\sup|P/E-e^x|$ with $P$ fixed by the order condition, by Nelder–Mead over the pole positions.
- (ii) **Focus search**: starts from the floor poles, with the LP of A.17 for the numerators inside a Nelder–Mead over the poles (10 starts per layout).
- (iii) **B3**: checks the $x\to0$ values and the scalar stability map.

**Equations.** As A.17. The stability model is the scalar chord-converged step on the option-B map (the A.20 equation).

**Case and grid.** Scalar.

**Time steps.** None.

**Simulation time.** None.

**Error (reference / period / norm).** Sup over the grid against the exact weights.

**Cost.** Laptop, minutes–hours; not recorded precisely.

**Results.**

| layout | P-floor $\sup\lvert P/E-e^x\rvert$ |
|---|---|
| 2 complex pairs + 1 real ("cc r") | 1.47e-4 (poles $1.11\pm5.14i$, $3.45\pm2.51i$, $4.16$) |
| 1 pair + 3 real | 6.1e-4 |
| 5 real | 1.89e-2 |

| focus set (2 pairs + 1 real), degrees | joint sup S (search / grid / dense check) | x→0 values | ρ_max on the map | stable |
|---|---|---|---|---|
| 4,2,2,3 | 4.17e-3 / 4.18e-3 / 4.19e-3 | 29/48, 5/12, −1/48, −1/8 | 1.0 (at $z_L=z_N=0$) | yes |
| 4,3,3,3 | 1.84e-3 / 1.88e-3 / 1.94e-3 | same | 1.0 | yes |
| 4,4,4,3 ("r2_4443") | 1.15e-3 / 1.16e-3 / 1.24e-3 | same | 1.0 | yes |

The scalar PR check of r2_4443 is in A.15: no gain over running at $|x|\ge34$, worse at $|x|=2$.

**Verdict and later corrections.**
- Route 2 reaches ≈ 1.2e-3 jointly (not ≤ 1e-3).
- The per-weight minimax objective is the wrong target. The step defect (joint moment residuals $R_m/E$) is what the exact set zeroes.
- Stopped before B4 / Part C, for Sanaa's ruling (report/E27_report.md). The rulings of the evening started lane O1: judge only in 3D, objective = step defect, put the 4443 set in 3D.

## A.19 E27 O1 — polynomial-exact weight design (laptop; `code/o1_design.py`; `results/O1/sets/*.json`, `results/O1/design/*`)

**Goal.** Design weight sets by step defect rather than per-weight error, keeping $\mu$ (the $x\to0$ values), 7/1440 and ρ ≤ 1.

**What it does.**
- Defines the local defect $D_J(x)$ of the step on polynomial-in-time solutions $u=s^J$ (with $N=u'-Lu$).
- Imposes $E\,D_J\equiv0$ as polynomials in $x$ for $J=0..3$, plus the $x\to0$ values. For any degree-5 $E$ this gives exactly one set (the "polynomial-exact" family).
- Builds pe_run, pe_r2 and pe_pfloor (A.0.1).
- Probes quartic exactness ($J=0..4$).

**Equations.**
- $D_J(x)=1-[R\,\delta_{J0}+W_1(J-x)+W_n(\delta_{J1}-x\delta_{J0})+W_m(J(-1)^{J-1}-x(-1)^J)+W_dJ(J-1-x)]$, with $R=P/E$.
- Joint residuals $R_m$ as in A.11.
- For polynomial-exact sets, $R_m=\beta_m(x)R_P$ with $R_P=P/E-e^x$.
- The linear system (`poly_exact_set`) has 36 rows × 24 unknowns, rank 24, and is consistent.
- $P=T_4(Ee^x)$ and the joint conditions follow automatically.

**Case and grid.** Scalar; defects on the A.17 grid of $[-2000,0]$.

**Time steps.** None. Scalar PR ladders as A.15.

**Simulation time.** None.

**Error (reference / period / norm).** Sup of each defect over the grid. PR: as A.15.

**Cost.** Laptop, seconds.

**Results.** Sup over $x\in[-2000,0]$ (GATE_STATUS defect table):

| set | sup D_0..D_3 | sup R_0 / R_1 / R_2 / R_3 | sup \|P/E − e^x\| | sup \|W − W^ex\| ($W_{n+1}$ / $W_n$ / $W_{n-1}$ / $W_d$) |
|---|---|---|---|---|
| running | 0.20 ($D_0\equiv0$) | 1.0e-2 / 1.1e-2 / 4.3e-3 / 1.2e-3 | 0.13 | — |
| pe_run | 9e-16 | 1.0e-2 / 1.1e-2 / 6.5e-3 / 2.5e-3 | 0.13 | 1.4e-3 / 1.1e-2 / 8.5e-4 / 6.2e-4 |
| pe_pfloor | 7e-16 | 3.0e-5 / 3.7e-5 / 2.3e-5 / 1.7e-5 | 1.5e-4 | 3.6e-5 / 5.2e-5 / 1.8e-5 / 2.2e-5 |
| r2_4443 | 1.7e-3 | 1.2e-4 / 4.0e-5 / 4.2e-5 / 9.4e-6 | 8.7e-4 | 1.1e-4 / 1.1e-4 / 7.0e-6 / 5.8e-5 |

Further results:
- The running set has $D_1..D_3$ up to 0.15–0.20 at $|x|$ = 5–20.
- pe_run as installed on the GPU: $\max|P-T_4(Ee^x)|=5.6\cdot10^{-17}$, $x\to0$ deviation 6.9e-18, joint low coefficients 1.1e-16.
- Scalar PR (A.15): polynomial-exact sets reproduce the exact-weight errors (running $E$ within 2.6–2.7×; 4443 $E$ identical), 4–8 decades below running and r2_4443.
- Quartic probe (`code/o1_quartic_probe.py`, degrees 5, 6, 7): exactness for $J=0..4$ is solvable, but the weights have a real pole at $x=-2.906$ ($R=971$ there). Unusable.
- Degree-4 $E$ is inconsistent. Degree 6 leaves one free parameter.

**Verdict and later corrections.**
- Polynomial exactness is the design target.
- One more order of stiff accuracy would need one more datum (e.g. $N_{n-2}$), i.e. a change of step structure. This was recorded for Sanaa and not acted on.
- Wording slip: the LOG calls the system "24 × 24"; the code solves 36 × 24 (D5).

## A.20 E27 O1 — scalar stability scan of the weight sets (laptop; `code/o1_stab.py` → `results/O1/design/stability.json`, `stability_per_zL.json`)

**Goal.** Check that every candidate keeps ρ ≤ 1 on the option-B map extended to $z_L=-2000$, and along the imaginary $z_N$ axis to 1000.

**What it does.** Evaluates the spectral radius of the two-step scalar recursion of the chord-converged step:
- (A) option-B map: $z_L\in-\{0,0.5,1..100,150,300,600,1000,2000\}$, $z_N=re^{i\theta}$, θ from 90° to 180° in 1° steps, $r\in[0,100]$ (401 points);
- (B) imaginary direction $z_N=iy$, $y\in[0,1000]$ (4001 points);
- (C) a fine scan for $|z_L|,|z_N|\le2$.

**Equations.**
- $\big[E-(EW_1)z_N-(EW_d)z_N(z_L+z_N)\big]u_{n+1}=\big[P+(EW_n)z_N\big]u_n+(EW_m)z_Nu_{n-1}$.
- $\rho=\max|$roots of $\lambda^2-a\lambda-b|$, with $a=(R+W_nz_N)/D$, $b=W_mz_N/D$, $D=1-W_1z_N-W_dz_N(z_L+z_N)$.
- The trivial root at $z_L=z_N=0$ is excluded.

**Case and grid.** Scalar.

**Time steps.** None.

**Simulation time.** None.

**Error (reference / period / norm).** None.

**Cost.** Laptop, seconds.

**Results.**
- All five sets (running, pe_run, r2_4443, pe_r2, pe_pfloor): maximum ρ = 0.99999989 on maps (A) and (B), at the $z_L=0$ boundary; (C) 0.9999999999999994.
- Over $z_L<0$: max ρ = 0.99005, at $z_L=-0.01$, $z_N=0.5i$, for pe_run and for running alike (the physical root).
- Per-$z_L$ maxima, pe_run: 0.656 (−0.5), 0.485 (−1), 0.307 (−2), 0.119 (−5) … 3.4e-3 (−2000).
- pe_pfloor at −2000: 8.6e-5.

**Verdict and later corrections.** PASS for every set.

## A.21 E27 O1 — 3D cell for every weight set (Taylor–Green 128³; job 25452609, node4205; `results/O1/entries`, `report/O1_tables.md`)

**Goal.** Judge each candidate set in the 3D cell of A4 (the ruled pass test), at production cost (no Krylov).

**What it does.** The A4 cell (E26 arm gt), with one change: the weight set, applied by Horner in the production E-multiplied form. The preconditioner follows the denominator: real 6c per real pole, one complex 6c solve per pair.

Sets: r2_4443, pe_run, pe_r2, pe_pfloor. The A4 arms rat and kex are shown beside them.

Smoke per set (SMOKE|PREC, SMOKE|STEP x20):
- partial fractions vs product form;
- $E(X_\kappa)M^{-1}v=v$ on the energy row;
- one scheme step.

**Equations.**
- A.0.1 with the set's coefficients.
- Complex pair solve $2\,\mathrm{Re}[A(I-X/p)^{-1}v]$, $A=1/(1-p/\bar p)$.
- Order $=\log_2(e(20\times)/e(10\times))$ at 400 h.

**Case and grid.** Taylor–Green 128³, 1/128, linear weights, $h_{RK3}=1.0200\cdot10^{-4}$, $t_0=1.2000250$.

**Time steps.** 10× = 1.020e-3 (39 steps) and 20× = 2.040e-3 (19 steps); $|x|_{max}$ 10.0 / 19.9.

**Simulation time.** $t_0\to t_0+400h$, RK3 start interval included (33 / 63 f).

**Error (reference / period / norm).** E17 RK3 h/4 (6.5e-14), scheme norm, at 400 h and every 40 h. Production order (solve error included).

**Cost.** ORCD L40S, flag off, $t_f$ = 36.6–36.8 ms.

**Results.**

| set | e(400 h) 10× | e(400 h) 20× | order | raw f 10× / 20× | wall s 10× / 20× | clauses 10× ; 20× | precond. solves real + complex (CG its), 20× |
|---|---|---|---|---|---|---|---|
| rat (A4) | 2.751e-9 | 1.484e-8 | 2.43 | 977 / 667 | 79 / 56 | E1 2, S0 37 ; E1 3, S0 16 | production 5 real |
| kex (A4) | 1.575e-10 | 1.596e-9 | 3.34 | 1029 / 771 | 353 / 400 | E1 13, S0 26 ; E1 19 | production |
| r2_4443 | 1.385e-10 | 1.674e-9 | 3.60 | 1039 / 663 | 94 / 62 | E1 25, S0 14 ; S0 11, E1 8 | 470 + 940 (3065 + 7243) |
| pe_run | 1.422e-10 | 1.777e-9 | 3.64 | 987 / 665 | 79 / 55 | S0 33, E1 6 ; E1 5, S0 14 | 2370 + 0 (17582) |
| pe_r2 | 1.290e-10 | 1.590e-9 | 3.62 | 1039 / 663 | 94 / 62 | E1 25, S0 14 ; S0 11, E1 8 | 470 + 940 (3065 + 7242) |
| pe_pfloor | 1.289e-10 | 1.627e-9 | 3.66 | 1039 / 667 | 94 / 63 | E1 24, S0 15 ; E1 5, S0 14 | 476 + 952 (3121 + 7331) |

Smoke checks:

| set | partial fractions vs product | $E(X)M^{-1}v-v$ |
|---|---|---|
| pe_run | 0 (real poles) | 8.9e-10 |
| r2_4443 | 2.77e-13 | 2.56e-10 |
| pe_r2 | 2.77e-13 | 2.56e-10 |
| pe_pfloor | 2.69e-13 | 3.19e-10 |

One step at 20×: pe_run E1 (3 passes); pe_pfloor E1; pe_r2 and r2_4443 S0 1e-6. All pass.

Recomputed orders: 3.60, 3.64, 3.62, 3.66 ✓ (from the tabled errors).

**Verdict and later corrections.**
- All four new sets are within noise of each other and of the exact weights: order 3.60–3.66, errors 9–11× below running.
- pe_run changes only the numerators (same $E$, $P$, preconditioner) and gets the full gain. The gain is polynomial exactness, not $P/E$ damping of a start layer; the A4 hypothesis is refuted.
- pe_run was chosen for the gate (cheapest of sets within noise; coordinator rule 4).
- The 3D cell ranks r2_4443 opposite to the scalar PR model (A.15).

---

## The O1 gate (weekend orders): common setup for A.22–A.33

**Spec.** `spec/O1_gate_spec.md`, written before the runs. The gate cells are E26's cell code, unpaused, with one change: the weight set.

**Configurations.** Three, with identical cells:
- **GATE**: pe_run + production 6c. Chains 25454278/79, 25456783, 25464139/40.
- **GATE_T**: pe_run + 6c in temperature form. Chains 25473067–69, from ≈ 02:00 on 10 Oct.
- **GATE_TP**: pe_pfloor + T form. Chain 25478687, from ≈ 03:38. Subset of cells.

**Common to every cell.**
- Floor band ON, through the byte copy of E25's guard (sha asserted).
- Deterministic XLA flag on.
- Each chain stops on any code error.
- Arms: Taylor–Green "gt" (item 1, $\tau_{in}=3\cdot10^{-3}$); heaters "g" (items 1+3+5, $\tau_{in}=3\cdot10^{-2}$, SBDF2 predictor); hot bump "ii5g" ($u^0=u_n$, items 1+3+5, guard $10^{-3}$).

**Pass criteria.**
- Order ≥ 3.5.
- No failed guarded step up to each case's ceiling (strong heater 450 h, weak heater 400 h).
- Answer checks pass at two cells per case.
- A cost-at-target-error table against RK3 and the split.

**Sync and incidents.**
- All entries were synced at 13:14–13:26 on 10 Oct: GATE 87, GATE_T 35, GATE_TP 20 entries.
- Incidents that delayed cells (INCIDENT_LOG):
  - `sbatch --export` split a comma list, so TGV 64³, the weak heater and the hot bump never queued in the first chains. They were resubmitted as A2 25464139 and C 25464140.
  - A DIAGRUN counter bug caused an empty-successor spiral (4 empty jobs).
  - One job saw no GPU; its 2 hot-bump entries were voided and requeued.

**Wall clock.** Every wall in A.22–A.33 is measured with the deterministic flag on, $t_f\approx61.4$ ms on 128³ (D1).

## A.22 Gate ladder — Taylor–Green 128³ (three configurations; entries `NEW__TGVL_128__x*__gt`)

**Goal.** Measure order, accuracy, ceiling and cost of the new weights on the smooth case, where order 4 can be judged.

**What it does.** Marches every ladder cell $t_0\to T_M$ under the gate configuration. Records the error at every 20-h checkpoint, clauses, passes, inner iterations and cost.

**Equations.** A.0.1 (set per configuration), A.0.2, A.0.3. Orders are adjacent pairs at the latest common checkpoint.

**Case and grid.** Taylor–Green 128³: Δx = 1/128, linear weights, κ = 0.05T³, $h_{RK3}=1.0200\cdot10^{-4}$ (heat-limited), $t_0=1.200025024$, window $K=400h$ (T = 1.2408247).

**Time steps.** $M\times h_{RK3}$: 2 (2.04e-4), 5 (5.10e-4), 10 (1.020e-3), 20 (2.040e-3), 40 (4.080e-3), 80 (8.160e-3), 120 (1.224e-2), 150 (1.530e-2), and 200 (2.040e-2; T form only).
- $|x|_{max}\approx0.996M$ (19.9 at 20×).
- Acoustic CFL ≈ 0.0178 M (0.36 at 20×, 2.7 at 150×, 3.6 at 200×).

**Simulation time.** $t_0\to T_M$. The RK3 start interval ($M$ substeps; $3M+3$ f) is included.

| M | scheme steps | end |
|---|---|---|
| 2 | 199 | 400 h |
| 5 | 79 | 400 h |
| 10 | 39 | 400 h |
| 20 | 19 | 400 h |
| 40 | 9 | 400 h |
| 80 | 4 | 400 h |
| 120 | 2 | 360 h |
| 150 | 1 | 300 h |
| 200 | 1 | 400 h |

Start-interval errors: 1.33e-11 (10×), 1.48e-12 (20×), 1.76e-12 (40×).

**Error (reference / period / norm).**
- Reference: E17 RK3 h/4 (6.5e-14; lane O2 measured RK3 h/8 vs h/4 = 8.5e-14 at 400 h).
- Norm: scheme norm, at $T_M$.
- Orders are **production orders**: solve error included.

**Cost.** Raw f (start included) and wall s (flag on). Start f = $3M+3$.

**Results.**

| M | GATE (pe_run, production 6c): error / clauses / f / wall | GATE_T (pe_run, T form) | GATE_TP (pe_pfloor, T form) |
|---|---|---|---|
| 2 | 1.572e-10 / S0 199 / 2795 / 275.1 | 1.570e-10 / S0 199 / 2795 / 278.6 | not run |
| 5 | 3.135e-11 / E1 2, S0 77 / 1684 / 170.5 | 3.105e-11 / E1 2, S0 77 / 1686 / 173.1 | not run |
| 10 | 1.422e-10 / S0 33, E1 6 / 987 / 103.3 | 1.426e-10 / S0 33, E1 6 / 989 / 105.1 | 1.296e-10 / E1 23, S0 16 / 1037 / 123.5 |
| 20 | 1.777e-9 / E1 5, S0 14 / 665 / 70.8 | 1.638e-9 / S0 12, E1 7 / 663 / 72.9 | 1.598e-9 / E1 9, S0 10 / 665 / 83.3 |
| 40 | 4.839e-8 / E1 9 / 533 / 56.0 | 4.102e-8 / E1 3, S0 6 / 611 / 69.6 | 4.261e-8 / E1 2, S0 7 / 611 / 80.2 |
| 80 | 2.558e-7 / E1 4 / 597 / 63.3 | 2.538e-7 / E1 4 / 577 / 63.1 | 2.536e-7 / E1 4 / 577 / 73.4 |
| 120 | 6.915e-7 (360 h) / E1 2 / 851 / 92.6 | 6.943e-7 / E1 2 / 793 / 89.4 | 6.938e-7 / E1 2 / 793 / 105.1 |
| 150 | **FAILED** at j = 2: 3 passes, 100 inner each, floor 7.66e-3‖G0‖ > band, 1 guard refusal; 1061 f / 112.5 s | 8.776e-7 (300 h) / E1 1 (3 passes, 1 refusal) / 1053 / 121.1 | 8.774e-7 / E1 1 / 1053 / 143.2 |
| 200 | not in the ladder | 1.479e-6 (400 h) / E1 1 (7 passes, all 100-inner capped) / 2019 / 260.5 | 1.479e-6 / E1 1 / 2019 / 313.7 |

Production orders (adjacent pairs; checkpoint 400 h unless stated):

| pair | GATE | GATE_T | GATE_TP |
|---|---|---|---|
| 2→5 | −1.76 | −1.77 | — |
| 5→10 | 2.18 | 2.20 | — |
| 10→20 | **3.64** | 3.52 | 3.62 |
| 20→40 | 4.77 | 4.65 | 4.74 |
| 40→80 | 2.40 | 2.63 | 2.57 |
| 80→120 (at 240 h) | 2.16 (2.12e-7 → 5.09e-7) | 2.18 | 2.18 |

Recomputed: all pairs ✓ from the entry files.

The tables' "median over the asymptotic range" (2.29 GATE, 2.41 GATE_T) includes the negative 2→5 pair and the floor-affected 5→10 pair, so it is not a meaningful order (D6).

Comparators (E26, flag off; A.4, A.6): RK3 at h: 4.06e-12 for 1200 f / 34.1 s. Split 2× … 40×: 1.48e-8 … 4.46e-6.

Cross-check against E17 (running weights, no guard) at 400 h, rel. diff: 2× 0.006; 5× 0.91; 10× 0.95; 20× 0.88; 40× 0.25 (GATE) / 0.37 (GATE_T). These are listed as STOP items by the E26 table code, but they are expected: the weights differ.

**Verdict and later corrections.**
- Order item: PASS in the non-stiff range, 3.64 (10→20) production.
  - The floor-free scheme order is 3.86 (20→40) and 3.46 (40→80) (A.28).
  - The 2× and 5× cells sit on a solver floor: 2× = 1.57e-10 = E26 running 1.58e-10. The 5× error (3.1e-11) is below the 10× error.
  - 20→40 (4.77, T form 4.65) exceeds 4 because the 40× cell carries solve error. It is not a scheme order.
  - Stiff range (40→120): ≈ 2.2–2.6.
- Ceiling: production 6c fails at 150×, within [135, 150) (A.27). The T form passes 150× and 200×; 200× is the largest M the 400-h window allows.
- Cost: FAIL against RK3 (RK3's error is below the whole curve) and against the split (A.36).
- The T form changes answers only through the solve error: 0.13 % (2×), 0.94 % (5×), 0.32 % (10×), 0.76 % (80×), 0.41 % (120×). At 20× and 40× it moves closer to the tight-solve trajectory: 1.638e-9 vs 1.777e-9 (tight 1.593e-9); 4.10e-8 vs 4.84e-8 (tight 2.318e-8).
- GATE_STATUS calls pe_pfloor "the same or smaller errors" than pe_run + T. At 40× pe_pfloor is 4 % larger (4.26e-8 vs 4.10e-8) (D7).

## A.23 Gate cell — Taylor–Green 64³ at 20× (entries `NEW__TGVL_64__x20__gt`)

**Goal.** Check the coarser grid at one rung.

**What it does.** As A.22.

**Equations.** As A.22.

**Case and grid.** Taylor–Green 64³, Δx = 1/64, $h_{RK3}=4.0802\cdot10^{-4}$, $t_0=1.2000025$, window 200 h (T = 1.2816055).

**Time steps.** 20 × h_RK3 = 8.160e-3. Acoustic CFL ≈ 0.71 (0.0353 per $h$, derived as in A.4).

**Simulation time.** $t_0\to t_0+200h$: start interval (20 substeps, 63 f) plus 9 scheme steps. Start error 8.87e-11.

**Error (reference / period / norm).** Own RK3 h/4 reference (A.5), scheme norm, at 200 h.

**Cost.** Flag on, $t_f$ 7.09 / 7.04 ms.
- GATE: 405 f / 8.5 s.
- GATE_T: 399 f / 8.4 s.

**Results.**
- GATE: 1.111e-7, E1 9, max ‖G‖/‖G0‖ accepted 3.97e-5.
- GATE_T: 1.110e-7.
- Comparators: RK3 1.75e-10 (600 f / 2.1 s). Split at 20×: 1.66e-5 (30 f / 0.5 s).
- Split cost at our error (log-log interpolation): 381 f / 4.1 s, so ours ÷ split = 1.05 f / 2.08 wall (start included).

**Verdict and later corrections.** Completes. Single rung: no order. The answer checks at 4× and 20× were never run ("pending").

## A.24 Gate ladder — strong heater 128³ (entries `NEW__H1_128__x*__g`)

**Goal.** Order, ceiling and cost on the stiffest heater.

**What it does.** As A.22.

**Equations.** As A.22.

**Case and grid.** Strong heater 128³: Δx = 1/128, blast with a Gaussian energy source of power 1.646e-2, γ = 5/3, μ = 1e-6, κ = 0.216T³, initial cold background $T_{bg}=10^{-3}$; $h_{RK3}=2.8021\cdot10^{-6}$ (heat-limited), $t_0=1.100002012$, window 9000 h (T = 1.1252205).

**Time steps.** 10 (2.802e-5), 20 (5.604e-5), 50 (1.401e-4), 90 (2.522e-4), 450 (1.261e-3), 1000 (2.802e-3).
- $|x|_{max}\approx1.1M$ (spec: ≈ 1100 at 1000×).
- Acoustic CFL ≈ 3.1e-4 M (0.14 at 450×, 0.31 at 1000×; derived).

**Simulation time.** $t_0\to t_0+9000h$. The start interval is included.

| M | scheme steps | start f | start error |
|---|---|---|---|
| 10 | 899 | 33 | 1.36e-10 |
| 20 | 449 | 63 | 1.36e-10 |
| 50 | 179 | 153 | 3.35e-9 |
| 90 | 99 | 273 | 6.44e-9 |
| 450 | 19 | 1353 | 1.60e-8 |
| 1000 | 8 planned | 3003 | 2.66e-8 |

**Error (reference / period / norm).**
- Own RK3 h/4 reference (A.5), scheme norm, at 9000 h. Production order.
- The tabled $e_{ref}$ of 1.34e-9 assumes RK3 order 3, which does not hold here (D2).

**Cost.** Raw f / wall s, flag on.

**Results.**

| M | GATE (pe_run, prod. 6c): error / clauses / f / wall | GATE_T | GATE_TP |
|---|---|---|---|
| 10 | 1.576e-6 / E1 886, S0 13 / 6328 / 757.3 | 1.576e-6 / same / 6328 / 749.5 | — |
| 20 | 3.107e-6 / E1 449 / 3241 / 398.1 | 3.106e-6 / E1 449 / 3208 / 392.5 | — |
| 50 | 7.786e-6 / E1 179 / 1477 / 181.2 | 7.786e-6 / E1 179 / 1410 / 169.8 | — |
| 90 | 1.418e-5 / E1 99 / 980 / 108.1 | 1.418e-5 / E1 99 / 977 / 106.8 | 1.418e-5 / E1 99 / 977 / 124.6 |
| 450 | 7.052e-5 / E1 18, S0 1 / 1580 / 112.0 | 7.052e-5 / E1 19 / 1566 / 107.8 | 7.052e-5 / E1 19 / 1562 / 122.1 |
| 1000 | **FAILED** j = 2: ‖G‖/‖G0‖ 0.02163, 0.02025, floor 0.02025 (G0 404.685), 1 refusal; 3016 f / 162.7 s | FAILED j = 2: floor 0.04298; 3013 / 161.7 | FAILED j = 2: floor 0.04172 (G0 115.85); 3013 / 162.7 |

Orders at 9000 h: 10→20 0.98, 20→50 1.00, 50→90 1.02, 90→450 1.00 (same in GATE_T) ✓.

Running weights at 10× and 20× (ALT cells, A.27): 1.576e-6 and 3.107e-6, identical to pe_run to 4–5 digits.

Comparators: RK3 8.42e-8 (27000 f / 773.1 s); split ladder A.6. Equal-error: A.36.

**Verdict and later corrections.**
- Order not judgeable. Every method is ≈ first order on this case: ours 0.98–1.02, split 0.99–1.70, RK3 0.56–0.88 in the front band (A.34). Weights are irrelevant.
- No failed step up to 450 h, the ruled ceiling. 1000 h fails at its first scheme step for every set, and for the running weights (DIAGRUN, A.27). The floors (0.020–0.043‖G0‖) are far outside the band.
- Lane O2 later showed that the 1000 h failure is a loose-inner-tolerance chord stall. With the "stall2" rule it completes, but that is outside this part.

## A.25 Gate ladder — weak heater 128³ (entries `NEW__Q1a_128__x*__g`)

**Goal.** Order, ceiling and cost on the milder heater.

**What it does.** As A.22.

**Equations.** As A.22.

**Case and grid.** Weak heater 128³: Δx = 1/128, the same blast with heater power 1.646e-3; $h_{RK3}=2.3097\cdot10^{-5}$, $t_0=0.6000003902$, window 2700 h (T = 0.66236162).

**Time steps.** 10 (2.310e-4), 20 (4.619e-4), 50 (1.155e-3), 90 (2.079e-3), 100 (2.310e-3), 300 (6.929e-3), 400 (9.239e-3).
- Acoustic CFL ≈ 1.91e-3 M (0.57 at 300×; derived).
- $|x|_{max}$ not recorded.

**Simulation time.** $t_0\to t_0+2700h$ (the 400× cell ends at 2400 h). The start interval is included.

| M | scheme steps | start f |
|---|---|---|
| 10 | 269 | 33 |
| 20 | 134 | 63 |
| 50 | 53 | 153 |
| 90 | 29 | 273 |
| 100 | 26 | 303 |
| 300 | 8 | 903 |
| 400 | 5 | 1203 |

**Error (reference / period / norm).** Own RK3 h/4 reference (self-error 1.01e-8), scheme norm, at 2700 h (failed cells: at their last checkpoint).

**Cost.** Raw f / wall s, flag on.

**Results.**

| M | GATE (pe_run, prod. 6c) | GATE_T | GATE_TP |
|---|---|---|---|
| 10 | **FAILED** at j = 198 (197th scheme step): floor 0.432‖G0‖ (G0 2.01e-6, 2 passes); error 1.052e-5 at 1980 h; 1413 f / 166.4 s | FAILED j = 198, floor 0.426; 1413 / 171.2 | — |
| 20 | **FAILED** at j = 19: pass-1 ‖G‖ = 138.2‖G0‖ (G0 3.83e-5); error 7.906e-6 at 360 h; 204 f / 21.4 s | FAILED j = 19 (136.1‖G0‖); 192 / 20.0 | — |
| 50 | 5.747e-5 / E1 53 / 602 / 68.2 | 5.747e-5 / 582 / 66.1 | 5.747e-5 / E1 53 / 575 / 73.8 |
| 90 | 1.005e-4 / E1 28, floor-accept 1 / 547 / 53.0 | 1.005e-4 / 528 / 50.6 | 1.005e-4 / E1 28, floor 1 / 524 / 57.0 |
| 100 | 1.073e-4 / E1 25, floor 1 / 563 / 53.3 | 1.073e-4 / 543 / 50.5 | — |
| 300 | 3.361e-4 / E1 7, floor 1, 1 refusal / 1149 / 95.4 | 3.369e-4 / E1 7, floor 1 / 1067 / 76.6 | 3.369e-4 / E1 6, floor 2 / 1049 / 82.0 |
| 400 | **FAILED** j = 2: floor 0.0339 (G0 6.508); 1222 / 67.8 | FAILED j = 2: floor 0.0362; 1215 / 66.3 | FAILED j = 2: floor 0.0366; 1216 / 67.4 |

Orders at 2700 h: 50→90 0.95, 90→100 0.62, 100→300 1.04 ✓.

Running weights (ALT, A.27): 10× fails at j = 198 identically (1.052e-5 at 1980 h); 20× fails at j = 122; 400× fails at j = 2.

Comparators: RK3 6.36e-7 (8100 f / 232.3 s); split ≈ first order (A.6).

**Verdict and later corrections.**
- Order ≈ first order, as for the split. Not judgeable.
- The small-step failures at 10× and 20× are a configuration property, not a weight effect: the same cells fail with the running weights. Diagnosed in A.32 (step 19: a positivity-limiter flip; steps 122/198: a floor common to every arm, handed to lane O2, which found a period-2 limiter cycle).
- 400× fails at the first step for every set: the ceiling is 300×.
- The gate's stated ceiling (400 h) is not met.

## A.26 Gate ladder — hot conduction bump 64³ (arm ii5g; entries `NEW__HOT_64__x*__ii5g`)

**Goal.** Accuracy, ceiling and cost on a pure conduction transient with its own start layer.

**What it does.** 30 scheme steps per cell after one RK3 start interval, start $u^0=u_n$ (Ruling B). Comparison is at equal time per cell.

**Equations.** As A.22, arm ii5g.

**Case and grid.** Hot bump 64³: Δx = 1/64; gas at rest, $T_{bg}=0.392556$, $p=6\cdot10^{-4}$; Gaussian T bump of peak $4T_{bg}$, σ = 6 cells; κ = 0.216T³; $t_0=0$; $\Delta t_{cond}=3.2305\cdot10^{-8}=0.9\cdot2.51/|\lambda_{max}|$.

**Time steps.** 50 (1.615e-6), 100 (3.230e-6), 200 (6.461e-6), 500 (1.615e-5), 1000 (3.230e-5), 3000 (9.691e-5) × Δt_cond.
- $|x|_{max}=2.259M$ at $t_0$ (derived from the Δt_cond definition): 113 … 6777.
- Acoustic CFL ≈ 2.6e-6 M.

**Simulation time.** $0\to31M\Delta t_{cond}$: start interval ($M$ RK3 substeps; $3M+3$ f) plus 30 steps. Start errors 4.07e-8 (50) … 2.91e-10 (3000).

**Error (reference / period / norm).**
- Own RK3 Δt_cond/4 reference (A.5), scheme norm, at each cell's end.
- Orders between cells at the latest common checkpoint.

**Cost.** Raw f / wall s, flag on, $t_f$ ≈ 7.1 ms.

**Results.**

| M | GATE (pe_run, prod. 6c) | GATE_T | GATE_TP (pe_pfloor) |
|---|---|---|---|
| 50 | 3.517e-6 / E1 30 (1 refusal) / 458 / 8.1 | 3.532e-6 / 458 / 8.2 | 3.423e-6 / 454 / 8.1 |
| 100 | 8.171e-6 (1) / 614 / 9.4 | 8.175e-6 / 615 / 9.6 | 7.592e-6 / 609 / 10.0 |
| 200 | 1.698e-5 (3) / 927 / 11.6 | 1.706e-5 / 921 / 11.7 | 1.473e-5 / 915 / 12.4 |
| 500 | 3.787e-5 (9) / 1855 / 18.6 | 3.792e-5 / 1849 / 18.4 | 2.976e-5 (3) / 1833 / 18.7 |
| 1000 | **FAILED** j = 2, pass cap: ‖G‖/‖G0‖ 0.199 → 0.0014 over 10 passes, 8 guard refusals; 3054 / 20.7 | FAILED (same pattern); 3051 / 20.5 | **E1 30, 4.526e-5** (7 refusals) / 3368 / 31.2 |
| 3000 | FAILED j = 2, pass cap (0.506 → 0.0036; 8 refusals); 9082 / 60.3 | FAILED j = 2; 9081 / 60.3 | FAILED j = 3 (after one E1 step), pass cap (0.109 → 0.0016); 9142 / 64.8 |

Orders at common checkpoints:

| pair | GATE | GATE_TP |
|---|---|---|
| 50→100 (at 1500) | 2.31 | 2.24 |
| 100→200 (at 3000) | 2.10 | 2.00 |
| 200→500 (at 6000) | 1.91 | 1.80 |
| 500→1000 (at 15000) | — | 1.61 |

Equal time against the comparators (E26): RK3 errors 6.06e-10 … 2.66e-11; split errors 6.39e-5 … 4.24e-4 at 93 f each.
- Ours ÷ split in f, start included: GATE 4.9–19.9.
- Split error ÷ ours: GATE 18.2, 12.9, 10.0, 7.8 (M = 50…500); GATE_TP 18.7, 13.8, 11.5, 9.9, 9.4 (50…1000).

**Verdict and later corrections.**
- 500 passes with pe_run in both forms. 1000 fails with pe_run (pass cap, ‖G‖ still falling) but passes with the running weights and with pe_pfloor (A.27).
- 3000 fails for every set (expected from E25).
- GATE_STATUS quotes "9–17× more accurate" than the split. The recomputed ratios span 7.8–18.7 depending on set and M (D8).
- The answer checks at 50 and 200 were never run ("pending").

## A.27 Gate ceiling cells, one change each (entries `ALT__*`, `TFORM__*`, `DIAGRUN__*` in `results/GATE`)

**Goal.** At each failing or borderline ceiling, change exactly one thing to attribute the failure:
- the weights (running or pe_pfloor instead of pe_run);
- the heat-preconditioner form (T form instead of production);
- a bisection cell.

**What it does.** Each entry is the gate cell (flag on, band on) with the one change named in the table.

**Equations.** As A.22. The T form is defined in A.0.1.

**Case and grid.** As A.22, A.24, A.25, A.26.

**Time steps.** As listed in the table.

**Simulation time.**
- Taylor–Green 135× ends at 270 h; 150× at 300 h. Both have 1 scheme step after the start interval (405 / 450 RK3 substeps).
- Heaters: 9000 / 2700 h windows. Hot bump: 30 steps.

**Error (reference / period / norm).** As the base cells.

**Cost.** Raw f / wall s, start included, flag on.

**Results.**

| cell | change | outcome | error | raw f / wall s |
|---|---|---|---|---|
| TGV 128³ 135× (Δt 1.377e-2) | bisection, pe_run, production 6c | E1, 2 passes, 173 inner | 6.845e-7 at 270 h | 760 / 74.0 |
| TGV 128³ 150× | base: pe_run, production 6c | FAILED j = 2 (floor 7.66e-3, 1 refusal) | — | 1061 / 112.5 |
| TGV 128³ 150× | running weights | E1, 4 passes, 400 inner, 1 refusal | 1.026e-6 at 300 h | 1263 / 141.6 |
| TGV 128³ 150× | pe_pfloor (production 6c) | E1, 4 passes, 400 inner, 1 refusal | 8.771e-7 | 1263 / 163.6 |
| TGV 128³ 150× | T-form 6c (pe_run) | E1, 3 passes, 296 inner, 1 refusal | 8.776e-7 | 1053 / 124.3 |
| strong heater 450 h | T-form 6c (pe_run) | E1 19 | 7.052e-5 (= production) | 1566 / 108.9 (production 1580 / 112.0) |
| strong heater 1000 h | running weights ("DIAGRUN", 2 steps) | FAILED j = 2: G0 404.6817, floor 0.02086 ‖G0‖, passes 2, inner [3, 4] | — | entry wall 222.6 s |
| strong heater 10×, 20× | running weights | completes | 1.576e-6, 3.107e-6 (= pe_run to 4–5 digits) | 6328 / 755.5; 3257 / 399.7 |
| weak heater 10× | running weights | FAILED j = 198 (floor 0.4341) | 1.052e-5 at 1980 h (= pe_run) | 1413 / 166.3 |
| weak heater 20× | running weights | FAILED j = 122 (floor 0.02046) | 2.155e-5 at 2400 h | 1031 / 126.9 |
| weak heater 400× | running weights | FAILED j = 2 (floor 0.0319) | — | 1225 / 68.5 |
| hot bump 1000 | running weights | E1 30 (13 refusals) | 5.161e-5 | 3390 / 29.6 |
| hot bump 1000 | pe_pfloor (production 6c) | E1 30 (7 refusals) | 4.520e-5 | 3369 / 29.9 |
| hot bump 3000 | pe_pfloor (production 6c) | FAILED j = 2 (floor 0.0949, G0 0.0913) | — | 9020 / 57.2 |

**Verdict and later corrections.**
- Taylor–Green: pe_run's pointwise weight errors with production 6c lower the ceiling to [135, 150). Running weights, pe_pfloor and the T form all pass 150×. The T form is the cheapest of these (1053 f).
- Strong heater 1000 h fails with running weights too, so the gate ceiling is 450 h (coordinator).
- Weak heater: the failures are configuration properties. The running weights fail the same cells, at 20× even later.
- Hot bump 1000: a second ceiling loss of pe_run. Running weights and pe_pfloor complete.
- Outcome: the provisional gate candidate became pe_run + T form (coordinator, about 02:00 on 10 Oct). Then pe_pfloor + T form became the recommended adopted set, for Sanaa (13:26 on 10 Oct).

## A.28 Floor-free "tight-solve trajectory" marches (Taylor–Green 128³; entries `TIGHT__TGVL_128__x{20,40,80}__{pe_run,running}`)

**Goal.** Measure the scheme order with the solve error removed (the A.9 approach failed), and compare pe_run with the running weights.

**What it does.** Marches the whole window with the answer-check engine at every step: tight solve to $\|G\|\le10^{-9}\|G_0\|$, cap 50 passes, stop on stall after 8 passes (E14/E15 design). Errors every 20 h.

**Equations.** A.0.1 with each weight set.

**Case and grid.** As A.22.

**Time steps.** 20× (2.040e-3), 40× (4.080e-3), 80× (8.160e-3).

**Simulation time.** $t_0\to t_0+400h$ with the RK3 start interval (error 1.48e-12 / 1.76e-12 / 2.73e-12 at its end). Scheme steps: 19 / 9 / 4.

**Error (reference / period / norm).**
- E17 RK3 h/4 (6.5e-14), scheme norm, at every checkpoint.
- Orders are **scheme orders** (tight solve), adjacent pairs at common times.

**Cost.**

| arm | wall s at 20× / 40× / 80× |
|---|---|
| pe_run | 226 / 173 / 323 |
| running | 228 / 181 / 328 |

Raw f is not recorded in these entries. Flag on.

**Results.**

| weights | M | e(80 h) | e(160 h) | e(240 h) | e(320 h) | e(400 h) |
|---|---|---|---|---|---|---|
| pe_run | 20 | 9.98e-10 | 1.401e-9 | 1.561e-9 | 1.610e-9 | 1.593e-9 |
| pe_run | 40 | 9.16e-9 | 1.862e-8 | 2.182e-8 | 2.316e-8 | 2.318e-8 |
| pe_run | 80 | — | 1.465e-7 | 2.112e-7 | 2.434e-7 | 2.545e-7 |
| running | 20 | 9.33e-9 | 1.105e-8 | 1.412e-8 | 1.448e-8 | 1.482e-8 |
| running | 40 | 2.109e-8 | 3.208e-8 | 4.219e-8 | 4.631e-8 | 4.861e-8 |
| running | 80 | — | 1.577e-7 | 2.128e-7 | 2.335e-7 | 2.345e-7 |

Scheme orders at 400 h:
- pe_run: **3.86** (20→40), **3.46** (40→80).
- running: 1.71, 2.27.

Recomputed at the other common times (pe_run):

| pair | 80 h | 160 h | 240 h | 320 h |
|---|---|---|---|---|
| 20→40 | 3.20 | 3.73 | 3.80 | 3.85 |
| 40→80 | — | 2.98 | 3.27 | 3.39 |

**Verdict and later corrections.** pe_run is fourth order in the non-stiff range (3.86 at 20→40), against 1.71 for the running weights. At 40→80 ($|x|_{max}$ 40–80) the order falls to 3.46, the stiff tail present for every weight set.

## A.29 Answer checks, lockstep against a tight-solve answer (entries `LOCK__*`, `ALTLOCK__TGVL_128__x40__running`; GATE and GATE_T)

**Goal.** Check that the production solve's answer is within 0.1 × the one-step error of a tight-solve answer, step by step, with deterministic GPU reductions.

**What it does.** 10 steps in lockstep (E15 Run D / E14 design):
- every step starts from the tight answer's history;
- the production step passes when $\|u-u_{tight}\|\le0.1\times$ the one-step error, measured against RK3 at $h/2$ over the step;
- tight solve: $10^{-9}\|G_0\|$, cap 50, stall 8;
- the check is judgeable when two tight solves agree to ≤ 0.1 × the one-step error.

**Equations.** Ratio $=\|u-u_{tight}\|/e_{1step}$, scheme norm.

**Case and grid.** Taylor–Green 128³ (10×, 40×); strong heater 128³ (90×, 450×); weak heater 128³ (20×, 90×). Hot bump 50/200 and Taylor–Green 64³ 4/20: never run.

**Time steps.**

| case | Δt |
|---|---|
| TGV 10× / 40× | 1.020e-3 / 4.080e-3 |
| strong heater 90× / 450× | 2.522e-4 / 1.261e-3 |
| weak heater 20× / 90× | 4.619e-4 / 2.079e-3 |

**Simulation time.** 10 lockstep steps from $t_0$ (after the start interval).

**Error (reference / period / norm).** The tight answer, per step; the one-step error against RK3 h/2 over one Δt; scheme norm. The tight-solve spread was 0 in every check.

**Cost.** Entry wall, flag on; raw f not recorded:

| check | entry wall s |
|---|---|
| TGV 10× / 40× | 225 / 474 |
| H1 90× / 450× | 590 / 2460 |
| Q1a 20× / 90× | 233 / 609 |
| ALTLOCK | 479 |

GATE_T entries are within ±3 %.

**Results.** Passes / 10; ratio min / median / max.

| cell | GATE (pe_run, prod. 6c) | GATE_T (pe_run, T form) |
|---|---|---|
| TGV 10× | 4/10; 0.00469 / 0.133 / 0.650 | 5/10; 0.00491 / 0.109 / 0.172 |
| TGV 40× | 3/10; 0.00216 / 1.99 / 7.18 | 9/10; 0.00217 / 0.0442 / 8.63 |
| TGV 40×, running weights (ALTLOCK) | 4/10; 1.33e-4 / 0.459 / 1.76 | — |
| strong heater 90× | 10/10; 3.80e-5 / 8.75e-5 / 3.48e-3 | 10/10; 7.68e-5 / 8.52e-4 / 1.25e-3 |
| strong heater 450× | 9/10; 1.29e-5 / 4.62e-4 / 0.193 | 9/10; 5.36e-5 / 5.69e-4 / 0.193 |
| weak heater 20× | 10/10; 1.51e-5 / 2.44e-5 / 6.99e-5 | 10/10; 1.38e-5 / 4.31e-5 / 4.45e-4 |
| weak heater 90× | 10/10; 3.47e-5 / 1.03e-3 / 5.44e-3 | 10/10; 1.74e-4 / 9.74e-4 / 3.57e-3 |

**Verdict and later corrections.**
- The heaters pass, except one step at 450× (0.193).
- Taylor–Green fails the 10-of-10 criterion at both cells: the production solve leaves solve error above 0.1 × the one-step error. The T form improves 40× from 3/10 to 9/10.
- Gate item "answer checks": not all pass.

## A.30 Determinism quartet (strong heater 128³, 1000 h; entries `DET__H1_128__x1000__{off1,off2,on1,on2}`)

**Goal.** Verify that `--xla_gpu_deterministic_ops=true` makes GPU runs bitwise reproducible. E25 had shown that run-to-run noise of 1e-8 in $G_0$ flips floor verdicts.

**What it does.**
- 4 fresh processes, 2 with the flag and 2 without, run 2 steps of the strong heater at 1000 h on the same node.
- Each step's $G_0$, $G/G_0$, passes, inner iterations and error are compared bitwise.

**Equations.** As A.24 (pe_run, production 6c).

**Case and grid.** Strong heater 128³ (1/128).

**Time steps.** 1000 × h_RK3 = 2.802e-3.

**Simulation time.** The start interval (1000 RK3 substeps) plus scheme step j = 2.

**Error (reference / period / norm).** None. Fingerprints compared.

**Cost.** Job 25454279, node3402. Entry wall: flag off 130.2 / 129.9 s; flag on 223.0 / 223.8 s.

**Results.**

| entry | G0 | G/G0 | passes | inner |
|---|---|---|---|---|
| off1 | 404.68523718481885 | 0.020223496736090033 | 2 | [3, 4] |
| off2 | 404.68523718481885 | 0.02022342173850723 | 2 | [3, 4] |
| on1 | 404.6852414600889 | 0.02025451079335811 | 2 | [3, 4] |
| on2 | 404.6852414600889 | 0.02025451079335811 | 2 | [3, 4] |

**Verdict and later corrections.**
- The flag works: the on pair is bitwise equal, the off pair differs at $10^{-6}$ relative in $G/G_0$.
- The flag also costs wall time: entry walls 1.71× longer (D1).

## A.31 Heat-preconditioner defect measurement, production vs temperature form (entries `PRECCHK__Q1a_128__x20`, `PRECCHK__TGVL_128__x{20,135}`)

**Goal.** Check A1's finding (E29 LOG 00:59 on 10 Oct) on the production GPU path: the production 6c heat preconditioner is wrong on density and momentum perturbations, and the temperature form fixes it.

**What it does.** At every preconditioner construction (every step) of a production march, apply both forms of the preconditioner $H$ to white noise:
- in ρ only;
- in m only;
- in E only;
- in all fields;

scaled by the field maxima of $u_n$. Then measure the defect.

**Equations.**
- Defect $\|E(X)Hv-v\|_w/\|v\|_w$ in the scheme-norm weights.
- $E(X)$ is applied by the production Horner with the exact heat JVP $L$ at $u_n$.
- Production: $H$ = 6c on the energy row, with ρ and m passing through.
- T form: as A.0.1.

**Case and grid.** Weak heater 128³ at 20×; Taylor–Green 128³ at 20× and 135×.

**Time steps.** 4.619e-4 (Q1a 20×); 2.040e-3 and 1.377e-2 (TGV).

**Simulation time.**
- Weak heater: the 20× march to its failure at j = 19 (18 steps + 1 warm-up record).
- TGV 20×: the full 400 h (19 steps + warm-up).
- TGV 135×: 1 step + warm-up.

**Error (reference / period / norm).** The defect above, at every step. The march errors equal the gate cells.

**Cost.**

| march | raw f / wall s | flag | job, node |
|---|---|---|---|
| Q1a 20× | 204 / 33.7 | on | 25464139, node3207 |
| TGV 20× | 665 / 87.9 | on | 25469818, node3508 |
| TGV 135× | 760 / 76.8 | on | 25469818, node3508 |

**Results.** Range over the steps; production / T form.

| state | ρ-noise | m-noise | E-noise (both forms) | all fields |
|---|---|---|---|---|
| weak heater 20× | 3.62–4.34 / 1.94e-3–3.19e-3 | 0.0327–0.0385 / 5.5e-5–1.04e-4 | 3.1e-4–7.3e-4 | 1.70–2.04 / 8.8e-4–1.66e-3 |
| TGV 20× | 3.16–3.21 / 4.07e-5–4.21e-5 | 0.114–0.116 / 1.48e-6–1.53e-6 | 4.17e-5–4.36e-5 | 1.42–1.43 / 2.6e-5–2.7e-5 |
| TGV 135× | 3.36e4–3.37e4 / 0.0196–0.0268 | 1.22e3 / 7.1e-4–9.8e-4 | 0.020–0.027 | 1.50e4–1.51e4 / 0.0167–0.0175 |

**Verdict and later corrections.**
- Confirmed: production 6c is wrong by $O(1)$ on density and momentum perturbations (3.4e4 on ρ-noise at 135×). The T form brings the defect down to the energy-row level.
- This led to the T form as provisional base (A.22, A.27).
- The GATE_STATUS/LOG summary rounds the weak-heater ranges (D9).

## A.32 Weak-heater failure replays, one change per arm (entries `VAR__Q1a_128__x{10,20}__*`)

**Goal.** Explain why the weak heater fails at small steps (10× at j = 198, 20× at j = 19), independent of the weights. Test the stop-rule candidates floor2 and gabs, and a frozen-limiter diagnostic.

**What it does.** Reruns the full gate march (pe_run, arm g, band on, flag on), one change per arm:
- **base**: rerun, to check reproducibility.
- **baselog**: logs the true linear residual $\|b-A\delta\|/\|b\|$ beside GCRO's claimed one (one extra product per solve).
- **noitem3 / noitem5**: reuse item 3 / item 5 off.
- **gcroreset**: kept space cleared at every solve.
- **unstart**: start $u^0=u_n$ instead of the SBDF2 predictor.
- **bandoff**: floor band off.
- **nodet**: deterministic flag off.
- **tform**: 6c in temperature form.
- **floor2** (stop-rule candidate): hide the first stall from the floor registration, so the floor is taken at the second stall.
- **gabs** (stop-rule candidate): when the floor clause would fail, accept if the update satisfies $\|\delta_k\|\le0.1e_{est}$ (clause S0_floor_abs_cand).
- **frozenlim** (diagnostic, `code/o1_frozen.py` v3, off by default): positivity-interpolation-limiter decisions frozen within a step.
  - f calls are grouped by base state ($|u-\text{base}|\le10^{-6}|\text{base}|$).
  - The first call of a group captures the masks.
  - Later calls apply the union of the captured and the current decisions.
  - v1 (captured masks alone) went non-finite at the first $G_0$ (a face un-limited by the freeze reconstructed a negative pressure).
  - v2 (one capture per step) mixed $u_n$ and $u^P$ decisions; unfrozen check 1.7e-2.
  - v1 and v2 are documented only in the code docstring; their run records are not in the synced folders (D10).
- **limlog / limlog_run**: record the limiter counter of every concrete f call (pe_run / running weights).

**Equations.** A.0.1–A.0.2 with the change named. Frozen limiter: limited where captured mask OR current mask.

**Case and grid.** Weak heater 128³ (1/128), $h_{RK3}=2.3097\cdot10^{-5}$, $t_0=0.6000004$.

**Time steps.** 10 × h_RK3 = 2.310e-4; 20 × h_RK3 = 4.619e-4.

**Simulation time.** $t_0$ up to the failing step, out of planned windows of 2700 h (269 / 134 scheme steps). The start interval (33 / 63 f) is included.

**Error (reference / period / norm).** Own RK3 h/4 reference, scheme norm, at the last checkpoint reached: 1980 h (10×), 360 h (20×, fail at 19), 2400 h (20×, fail at 122).

**Cost.** Raw f / wall s, flag on except nodet; job 25464139, node3207.

**Results.** 10× (fails at j = 198 in every arm):

| arm | clause at j = 198 | floor/‖G0‖ (G0) | error at 1980 h | raw f / wall s |
|---|---|---|---|---|
| base | FAIL floor, 2 passes | 0.4321 (2.0116e-6) | 1.052e-5 | 1413 / 166.7 |
| baselog | same | 0.4321 | 1.052e-5 | 1807 / 201.0 |
| floor2 | FAIL floor, 3 passes | 0.4321 | 1.053e-5 | 1415 / 167.0 |
| frozenlim | same as base | 0.4321 | 1.052e-5 | 1413 / 192.8 |
| gabs | same as base | 0.4321 | 1.052e-5 | 1413 / 166.6 |
| noitem3 | FAIL floor | 0.4327 (2.0088e-6) | 1.052e-5 | 1807 / 193.0 |
| noitem5 | FAIL floor | 0.3856 (2.2539e-6) | 1.052e-5 | 1609 / 172.1 |
| unstart | FAIL floor, 3 passes | 0.002615 (3.324e-4; above the band) | 1.053e-5 | 2016 / 223.7 |

20×:

| arm | outcome | detail | error | raw f / wall s |
|---|---|---|---|---|
| base | FAIL j = 19 | pass-1 ‖G‖ = 138.24‖G0‖ (G0 3.833e-5) | 7.906e-6 at 360 h | 204 / 21.4 |
| baselog | FAIL j = 19 | same; GCRO claimed vs true linear residual over 37 solves: 0.98e-3–2.66e-3, true/claimed ≤ 1.0003 | 7.906e-6 | 239 / 24.4 |
| bandoff | FAIL j = 19 | same | 7.906e-6 | 204 / 21.4 |
| gcroreset | FAIL j = 19 | 138.28‖G0‖ | 7.906e-6 | 204 / 21.4 |
| nodet (flag off) | FAIL j = 19 | 138.24‖G0‖ | 7.906e-6 | 204 / 16.3 ($t_f$ 37.23 ms) |
| tform | FAIL j = 19 | 136.14‖G0‖ | 7.907e-6 | 192 / 19.6 |
| limlog | FAIL j = 19 | same as base | 7.906e-6 | 204 / 31.3 |
| floor2 | FAIL j = 19 | second pass NON-FINITE | 7.906e-6 | 206 / 21.8 |
| gabs | j = 19 ACCEPTED by S0_floor_abs_cand at ‖G‖ = 138‖G0‖; FAIL j = 20 NON-FINITE | | 7.906e-6 | 207 / 21.9 |
| noitem3 | passes j = 19; FAIL j = 122 | floor 0.02094 (G0 5.279e-5) | 2.142e-5 at 2400 h | 1333 / 146.4 |
| noitem5 | passes 19; FAIL j = 122 | floor 0.03111 (G0 3.551e-5) | 2.142e-5 | 1160 / 131.5 |
| unstart | passes 19; FAIL j = 122 | floor 1.6355e-3 is in the band; band armed at pass 3; rescue pass 4 at $\tau_{in}/10$ reached 1.6350e-3 → rescue_failed | 2.143e-5 | 1340 / 149.2 |
| frozenlim (v3) | passes 19; FAIL j = 122 | floor 0.02017; self-tests bitwise (off, capture, apply-own-masks = production); 372 captures, 730 frozen evaluations | 2.142e-5 | 1030 / 145.0 |
| limlog_run (running weights) | passes 19; FAIL j = 122 | floor 0.02046 | 2.155e-5 | 1031 / 193.3 |

Recomputed: the absolute floors at step 122 (‖G0‖ × floor ratio) are 1.105e-6 in every arm, and at step 198 8.69e-7 in every arm. They are identical to 3–4 digits, as the LOG states.

**Verdict and later corrections.**
- Step 19 (20×) is a positivity-interpolation-limiter flip: 48 faces un-limited during the Newton pass (A.33). The frozen limiter v3 rescues it. Item 3 off, item 5 off and the $u_n$ start also move the failure to step 122.
- GCRO is honest (claimed = true), and recycled-space reset, band off, flag off and the T form do not rescue.
- Neither stop-rule candidate rescues: the post-flip iterate is genuinely bad, and the next pass or step goes non-finite.
- The floors at steps 122 and 198 are common to every arm (weights, items, start, T form, candidates, frozen limiter): another non-smooth source. Handed to lane O2, which found a period-2 limiter cycle (48 faces toggling every pass; O2 report, outside this part).
- This is the only gate-era record with the band firing (unstart 20×, step 122): the band did not rescue.

## A.33 Limiter-count diagnostics (strong-heater reference `LIMCOUNT__H1_128__ref`; weak-heater per-call logs in `VAR__Q1a_128__x20__limlog*`)

**Goal.**
- Strong heater: count positivity-limiter activations along the reference, and the cells sitting at the cold background. Is the case regular?
- Weak heater: see whether the limiter state changes inside the failing Newton passes.

**What it does.**
- Strong heater: evaluates E17's counted f at $u(t_0)$ and at every reference checkpoint ≤ 1000 h, giving JAX-Fluids counters (interpolation-limited faces; flux-limiter sum of $1-\theta$). Also counts cells with $T\le1.0001T_{bg}$ and the sizes of pre-registered regions.
- Weak heater: per concrete f call, the counter during the 20× march, grouped by step.

**Equations.**
- Regions are defined from the reference temperature only, before the errors (gate spec addendum 23:05):
  - front band: $1.05T_{bg}<T_{ref}<20T_{bg}$, dilated by 2 cells (periodic);
  - hot: $T_{ref}\ge20T_{bg}$ outside the band;
  - cold: the rest.
- $T_{bg}=10^{-3}$ (the initial background).

**Case and grid.** Strong heater 128³ (2,097,152 cells), reference states at h/4. Weak heater 128³ 20× march.

**Time steps.** Reference checkpoints at 0, 10, 20, 50, 90, 450, 900, 1000 h_RK3. Weak heater: Δt = 4.619e-4.

**Simulation time.** Strong heater $t_0\to t_0+1000h$ (2.80e-3). Weak heater up to j = 19 (pe_run) or j = 122 (running).

**Error (reference / period / norm).** None. Counts only.

**Cost.**

| entry | wall s | job |
|---|---|---|
| LIMCOUNT | 17.8 | 25456783 |
| limlog (VAR) | 31.3 | |
| limlog_run (VAR) | 193.3 | |

**Results.** Strong heater:

| c (h_RK3) | interp-limited faces | flux limiter | cells at T ≤ 1.0001 T_bg | T_min | front / hot / cold cells |
|---|---|---|---|---|---|
| 0 | 39 792 | 0 | 1 219 392 | 1.000e-3 | — |
| 10 | 39 840 | 0 | 1 218 696 | 1.000e-3 | 334 424 / 571 536 / 1 191 192 |
| 90 | 40 056 | 0 | 1 191 264 | 0.99999998e-3 | 334 376 / 571 632 / 1 191 144 |
| 450 | 40 392 | 0 | 1 188 216 | 0.99930e-3 | 338 840 / 572 448 / 1 185 864 |
| 1000 | 40 536 | 0 | 1 183 584 | 0.99762e-3 | 342 776 / 573 336 / 1 181 040 |

Weak heater, limited-face counts per f call:
- Normal steps keep a constant count within each iterate group, e.g. 14 352 at the start.
- Failing step 19 (pe_run): 14 472, 14 472, 14 616, 14 472, **14 424**. The pass-1 iterate has 48 fewer limited faces than the step's base, and ‖G‖ jumps to 138‖G0‖.
- Running weights, failing step 122: 14 376, 14 376, 14 472, 14 328, 14 328, 14 472, 14 376, 14 376. The count flips while ‖G‖ stalls at 2e-2‖G0‖.

**Verdict and later corrections.**
- The strong heater has ≈ 40 000 interpolation-limited faces in every state (≈ 0.6 % of the 6.29 M faces). $T_{bg}$ is the initial background (1.18–1.22 M cells), not a clamp. $T_{min}$ dips just below $T_{bg}$ near the front.
- Together with A.34, the strong heater's order is limited by the case (a degenerate-κ front plus an active positivity limiter) for every method.
- The weak-heater failures coincide with limiter flips: f is non-smooth.

## A.34 RK3 at h/2 and the front-band error decomposition (strong heater; entries `RK3H__H1_128__half`, `RK3H__H1_128__regions`)

**Goal.** Measure RK3's own observed order on the strong heater (h vs h/2 against the h/4 reference), and find where the error lives (front band / hot / cold).

**What it does.**
- "half": SSP-RK3 at $h_{RK3}/2$ (counted linear-weight f, limiters on), errors against the E26 h/4 reference at checkpoints ≤ 1000 h.
- "regions" (rerun): RK3 at $h$ and at $h/2$ alongside, with errors split by the pre-registered regions of A.33.

**Equations.**
- Region error: $\sqrt{\frac1{n_R}\sum_{c\in R}\frac15\sum_i\big((u_i-u_i^{ref})/s_i\big)^2}$, with $s_i=\max|u_i^{ref}|$ over the whole box.
- Order $p=\log_2[e(h)/e(h/2)]$ at each checkpoint.

**Case and grid.** Strong heater 128³ (1/128), $t_0=1.1000020$.

**Time steps.** $h_{RK3}=2.8021\cdot10^{-6}$ and $h/2=1.4010\cdot10^{-6}$. The reference uses $h/4$.

**Simulation time.** $t_0\to t_0+1000h$ (2000 steps at h/2; 1000 at h). Checkpoints 10, 20, 50, 90, 450, 900, 1000 h.

**Error (reference / period / norm).** E26 RK3 h/4 reference; scheme norm (whole box) and region RMS; at each checkpoint.

**Cost.** Job 25456783, node4102, flag on. Entry wall: half 357.7 s; regions 519.1 s.

**Results.**

| c | e(h) | e(h/2) | p (whole box) | front e(h) / e(h/2) / p | hot e(h) / e(h/2) | cold e(h) / e(h/2) |
|---|---|---|---|---|---|---|
| 10 | 1.365e-10 | 4.093e-10 | −1.58 | 3.42e-10 / 1.02e-9 / −1.58 | 3.6e-16 / 2.5e-16 | 9.5e-16 / 6.5e-15 |
| 20 | 1.364e-10 | 4.092e-10 | −1.58 | 3.42e-10 / 1.02e-9 / −1.58 | 6.9e-16 / 4.6e-16 | 3.8e-15 / 1.5e-14 |
| 50 | 3.348e-9 | 3.730e-9 | −0.16 | 8.39e-9 / 9.34e-9 / −0.16 | 1.7e-15 / 1.1e-15 | 4.7e-13 / 6.3e-13 |
| 90 | 6.437e-9 | 3.903e-9 | 0.72 | 1.61e-8 / 9.77e-9 / 0.72 | 3.0e-15 / 1.9e-15 | 2.1e-12 / 1.9e-12 |
| 450 | 1.599e-8 | 1.081e-8 | 0.56 | 3.98e-8 / 2.69e-8 / 0.56 | 1.4e-14 / 9.4e-15 | 1.4e-11 / 1.7e-11 |
| 900 | 2.637e-8 | 1.436e-8 | 0.88 | 6.52e-8 / 3.55e-8 / 0.88 | 2.8e-14 / 1.9e-14 | 3.3e-11 / 3.8e-11 |
| 1000 | 2.660e-8 | 1.468e-8 | 0.86 | 6.58e-8 / 3.63e-8 / 0.86 | 3.1e-14 / 2.1e-14 | 3.7e-11 / 4.2e-11 |

All orders recomputed here from the tabled errors. The h-run error at 450 h (1.599e-8) equals the start-interval error of the 450× gate cell (1.599e-8) ✓.

**Verdict and later corrections.**
- RK3 itself is below first order on this case: −1.6 (h/2 worse) at 10–20 h, −0.16 at 50 h, 0.56–0.88 from 90 h on. The error sits entirely in the front band (6.6e-8 front vs 3e-14 hot, 4e-11 cold at 1000 h).
- Order is therefore not judgeable on the strong heater for any method.
- The h/4 reference's order-3 error estimate is invalid here (D2).
- The LOG/GATE_STATUS range "0.56–0.88" holds only from 90 h on (D11).
- The smoothed-background arm specified in the addendum (raise $T_{bg}$ to remove the degenerate κ) is coded (`run_smooth`) but was never run.

## A.35 Cost decomposition per scheme step of the gate cells (derived from the entries; `code/o1_cost_decomp.py` → `report/GATE_cost_decomposition.md`)

**Goal.** Show where the cost of our scheme goes: start interval vs scheme steps, f by purpose, passes, inner iterations, heat CG, wall by phase. Input for the cost lane.

**What it does.** Reads every NEW cell of GATE, GATE_T and GATE_TP and averages over each cell's scheme steps (failed steps excluded). Check: steps × f/step + start f = cell total, exact for every cell.

**Equations.**
- f per scheme step = res_base (f(u) of each true residual) + res_slope ($f(u+\varepsilon f)$) + prod1 ($Jv$) + prod2 ($JJv$).
- f per inner iteration = (prod1 + prod2) / inner iterations.

**Case and grid.** The gate cells (A.22–A.26).

**Time steps.** The gate ladders.

**Simulation time.** The gate windows. The start interval is reported separately.

**Error (reference / period / norm).** None.

**Cost.** Laptop analysis of recorded numbers (flag-on walls).

**Results.** Selected rows (full table in the report). Per scheme step:

| cell (config) | passes | inner/pass | raw f/step [base+slope+prod1+prod2] | f per inner it | wall s/step [A / M⁻¹] | start f / wall s | cell total f |
|---|---|---|---|---|---|---|---|
| H1 10× (GATE) | 2.00 | 1.00 | 7.0 [3+2+2+0] | 1 | 0.840 [0.172 / 0.124] | 33 / 1.9 | 6328 |
| H1 450× (GATE) | 2.68 | 2.06 | 11.9 [3.7+2.7+5.5+0] | 1 | 2.095 [0.472 / 0.858] | 1353 / 72.2 | 1580 |
| H1 450× (GATE_T) | 2.74 | 1.71 | 11.2 | 1 | 1.876 | 1353 / 72.1 | 1566 |
| H1 450× (GATE_TP) | 2.74 | 1.63 | 11.0 | 1 | 2.628 [0.383 / 1.503] | 1353 / 72.2 | 1562 |
| Q1a 300× (GATE) | 4.00 | 5.41 | 30.8 | 1 | 5.898 | 903 / 48.2 | 1149 |
| Q1a 300× (GATE_T) | 4.38 | 2.43 | 20.5 | 1 | 3.555 | 903 / 48.2 | 1067 |
| HOT 1000 (GATE_TP) | 3.07 | 1.63 | 12.2 | 1 | 0.412 | 3003 / 18.9 | 3368 |
| TGV 20× (GATE) | 3.00 | 3.95 | 31.7 [4+4+11.8+11.8] | 2 | 3.546 [1.816 / 0.827] | 63 / 3.4 | 665 |
| TGV 120× (GATE) | 2.00 | 59.5 | 244.0 | 2 | 36.65 | 363 / 19.3 | 851 |
| TGV 150× (GATE_T) | 3.00 | 98.7 | 600.0 | 2 | 96.98 | 453 / 24.1 | 1053 |
| TGV 200× (GATE_T) | 7.00 | 100.0 | 1416.0 | 2 | 228.4 | 603 / 32.1 | 2019 |

**Verdict and later corrections.**
- On the large-M heater and hot-bump cells the RK3 start interval is 85–90 % of the cell's f: H1 450 h 1353 of 1566; Q1a 300× 903 of 1067; HOT 1000 3003 of 3368.
- Per scheme step the heaters cost 7–20 raw f. A floor of 7 f: 3 residual f + 2 slope f + 2 chord products.
- Taylor–Green cost is dominated by inner iterations: 2–4 per pass at 10–20×, 52–100 at 120–200×. This is the acoustic stiffness, which is not in L.
- Lane C1 reproduced the decomposition digit for digit (outside this part).

## A.36 Cost at equal error — three accountings (derived; `code/o1_cost_equal.py` → `report/GATE_cost_equal_error.md`; GATE_STATUS cost section)

**Goal.** Compare our cost with the corrected split and RK3 at the same error, with the start interval counted three ways:
- (a) as run;
- (b) scheme steps only;
- (c) start amortised over 10 gate windows.

**What it does.**
- Our curve: GATE_T or GATE_TP cells that complete the full window.
- Comparators: the E26 entries at their own complete cost (A.4, A.6).
- Equal error: the comparator's cost at our error, interpolated log-log on the comparator's curve (no extrapolation), and our cost at the comparator's error.
- Hot bump: equal time, per cell.

**Equations.**
- (a) $f_{ours}=f_{steps}+f_{start}$.
- (b) $f_{steps}$, with the error still at the window end, so it still carries the RK3 start's accuracy (caveat stated in the report).
- (c) $f_{steps}+f_{start}/10$.
- Interpolation: $\log f$ linear in $\log e$ between adjacent comparator cells. Ratio = ours ÷ comparator, raw f and wall s.

**Case and grid.** As the gate cases.

**Time steps.** The gate and E26 ladders.

**Simulation time.** The windows (errors at the window end; hot bump at each cell's end).

**Error (reference / period / norm).** As A.22–A.26 and A.4/A.6.

**Cost.** Ours: flag on. Comparators: flag off (D1).

**Results.** GATE_TP (pe_pfloor + T form), split cost at our error:

| our cell (error) | split f / wall at that error | (a) f / wall | (b) f / wall | (c) f / wall |
|---|---|---|---|---|
| TGV 40× (4.26e-8) | 336 / 15.9 | 1.82 / 5.05 | 1.45 / 4.63 | 1.49 / 4.68 |
| TGV 80× (2.54e-7) | 132 / 6.8 | 4.36 / 10.7 | 2.52 / 8.83 | 2.71 / 9.02 |
| TGV 200× (1.48e-6) | 53 / 3.1 | 37.9 / 101.7 | 26.6 / 91.3 | 27.7 / 92.3 |
| strong heater 90× (1.42e-5) | 239 / 21.7 | 4.08 / 5.75 | 2.94 / 5.08 | 3.06 / 5.15 |
| strong heater 450× (7.05e-5) | 93 / 11.8 | 16.7 / 10.4 | 2.24 / 4.24 | 3.69 / 4.85 |
| weak heater 50× (5.75e-5) | 87 / 8.3 | 6.63 / 8.94 | 4.87 / 7.94 | 5.04 / 8.04 |
| weak heater 90× (1.00e-4) | 56 / 6.3 | 9.30 / 9.09 | 4.45 / 6.76 | 4.94 / 6.99 |
| weak heater 300× (3.37e-4) | 24 / 3.5 | 44.4 / 23.1 | 6.18 / 9.53 | 10.0 / 10.9 |

Hot bump, equal time (ours (b) ÷ split): GATE_TP 3.24 / 3.29 / 3.35 / 3.55 / 3.92 in f and 4.86 / 5.56 / 5.60 / 5.84 / 7.44 in wall, at M = 50 / 100 / 200 / 500 / 1000.

GATE_T (pe_run + T form) is within ≈ 15 %. Examples: strong heater 450× (b) 2.28 / 3.03; TGV 40× 1.42 / 3.89.

RK3: its error lies below our whole curve on every case: TGV 4.1e-12; strong heater 8.4e-8; weak heater 6.4e-7. So no equal-error ratio exists. On the heaters RK3 costs far more f (27 000 and 8 100) than any of our cells (≤ 6328).

Recomputed checks:
- strong heater 450×: split curve between 90× (9.64e-6, 300 f) and 450× (1.50e-4, 60 f) gives 93.4 f at 7.052e-5 ✓; (b) 209/93 = 2.24 ✓.
- (c): 209 + 1353/10 = 344 ✓.

Coordinator reconciliation (in GATE_STATUS): the split is not linear in Δt on the strong heater (slope 1.70 between 90× and 450×), so it reaches 7.05e-5 at ≈ 93 f, not ≈ 225 f.

**Verdict and later corrections.**
- FAIL in every accounting, but much less than the as-run numbers once the start is excluded or amortised:
  - TGV 1.5–2.5× f (5–9× wall);
  - strong heater 2.2–3× f (4–5× wall);
  - weak heater 5–6× f (8–10× wall);
  - hot bump 3.3–3.7× f at 9.4–18.7× better accuracy (recomputed; D8).
- The wall ratios are inflated by the deterministic flag on our side only (D1).
- The Taylor–Green ratios at the split's 20× target and at our 200× cell come from a cost curve that rises again: 577 f at 80×, 2019 f at 200×, and 200× is a one-scheme-step cell (D13).
- Lane C1 later attacked the start term with cheap starters (outside this part).

## A.37 Taylor–Green 128³ inner-iteration profile at large Δt (derived; `report/O1_tgv_inner_profile.md`)

**Goal.** Give the acoustic-factor work (E29 / lane A1) the baseline it must beat: inner iterations per pass on Taylor–Green at large Δt.

**What it does.** Tabulates, per scheme step of the gate cells at 40/80/120/150/200× (GATE_TP and GATE_T): passes, inner iterations per pass, inner-cap hits, accepted ‖G‖/‖G0‖, raw f, wall (A and M⁻¹ parts) and heat CG iterations.

**Equations.** Inner iterations = GCRO new vectors per pass; each costs 2 FD products = 2 raw f.

**Case and grid.** Taylor–Green 128³ (1/128), $h_{RK3}=1.0200\cdot10^{-4}$, window 400 h.

**Time steps.** 40× (4.080e-3), 80× (8.160e-3), 120× (1.224e-2), 150× (1.530e-2), 200× (2.040e-2). Acoustic CFL ≈ 0.71, 1.4, 2.1, 2.7, 3.6.

**Simulation time.** Each cell's window (A.22).

**Error (reference / period / norm).** None beyond A.22. The accepted ‖G‖/‖G0‖ per step is listed.

**Cost.** In the results (flag on).

**Results.** pe_pfloor + T form:

| M | inner its per pass (per step) | raw f per step | wall s per step | inner-cap hits |
|---|---|---|---|---|
| 40 | [3, 9, 5] … [3, 9, 5, 7] | 36–60 | 5.3–9.2 | 0 |
| 80 | ≈ [18–20, 18–21] | 82–84 | 14.7–15.3 | 0 |
| 120 | [49, 48], [50, 62] | 200–230 | 40.2–45.6 | 0 |
| 150 | [96, 100, 100] | 600 | 119.1 | 2 |
| 200 | 100 on all 7 passes | 1416 | 281.6 | 7 |

pe_run + T form has the same inner counts, with the M⁻¹ part ≈ 36–38 % cheaper in wall: real factors only (recomputed from the per-step rows).

**Verdict and later corrections.** The inner Krylov iteration (acoustic stiffness not in L) is the whole cost growth on Taylor–Green. GCRO residual histories inside a pass are not recorded by this code.

---

## Discrepancies (found by recomputing from the files; none changes a verdict unless stated)

- **D1 — Wall ratios compare different clocks (material for every wall ratio of A.22–A.26 and A.36).**
  - Every O1 gate cell and diagnostic ran with `--xla_gpu_deterministic_ops=true`: $t_f$ = 61.0–61.7 ms (128³), 7.0–7.2 ms (64³).
  - The E26 comparators (RK3, split), the A4 cells and the O1 candidate cells ran without it: $t_f$ = 36.6–37.1 ms (128³), 4.19–4.24 ms (64³).
  - Same cell, flag on vs off (weak heater 20×, base vs nodet): wall 21.4 s vs 16.3 s for identical f (204), $t_f$ 61.65 vs 37.23 ms.
  - Determinism quartet: entry walls 223 s (on) vs 130 s (off).
  - GATE_tables, GATE_cost_equal_error and GATE_STATUS do not state this, so their wall ratios against RK3 and the split are biased against our scheme by up to ≈ 1.67× on the f share of the wall.
  - The raw-f ratios are unaffected.
  - Same-config pairs across the two clocks: pe_run 20× gate 665 f / 70.8 s vs O1 candidate cell 665 f / 54.7 s.
- **D2 — Reference-error estimate invalid on the strong heater.**
  - The tables' $e_{ref}=e_{RK3}(h)/63$ assumes RK3 order 3, but RK3's measured order on this case is −1.6 to 0.88 (A.34).
  - A first-order estimate from the h/2 run (derived here, not in any file) puts the h/4 reference's own error near $e(h/2)/(2^{0.86}-1)\approx1.8\cdot10^{-8}$ at 1000 h, against the tabled 1.34e-9.
  - RK3-at-h's quoted error (8.42e-8 at 9000 h) is therefore not a converged number.
  - The scheme errors (≥ 1.58e-6) are still more than 10× above any plausible reference error, so the scheme verdicts stand.
- **D3 — `E27/report/A3_tables.md` is stale.** It shows "pending" for cells that later finished, e.g. the ewave tight arms at |x| = 600 and hpulse tight 600, and "-" for tight-arm ladder slopes. The json files in `results/A2` hold the complete values used in A.12–A.14.
- **D4 — `A4_tables.md` label.** "Errors along the window (every 20 h)" — the columns are every 40 h (40 … 400). The same table in O1_tables.md says "every 40 h" correctly.
- **D5 — Polynomial-exact system size.** The LOG says "a square linear system (24 × 24, rank 24)". `o1_design.poly_exact_set` builds 36 rows × 24 unknowns (rank 24, consistent): 4 values of J × 8 coefficients + 4 value conditions.
- **D6 — Median slopes in the gate tables.** "Median over the asymptotic range" (TGV 2.29 GATE, 2.41 GATE_T) includes the negative 2→5 pair (−1.76) and the floor-affected 5→10 pair. It is not an order estimate.
- **D7 — "Same or smaller errors" (GATE_STATUS, pe_pfloor + T vs pe_run + T).** At TGV 40× pe_pfloor is 4.26e-8 vs pe_run + T 4.10e-8 (+4 %). The other cells hold.
- **D8 — Hot-bump accuracy factor.** GATE_STATUS: "ours 9–17× more accurate" than the split at equal time. Recomputed (split error ÷ ours):
  - GATE_TP 18.7, 13.8, 11.5, 9.9, 9.4 (M = 50 … 1000);
  - GATE_T 18.1, 12.8, 10.0, 7.8 (50 … 500);
  - the range is 7.8–18.7 depending on set.
- **D9 — Rounded preconditioner-defect ranges (GATE_STATUS / LOG 01:42).** Weak heater 20×, stated → data:
  - ρ-noise "3.8–4.3" → 3.62–4.34;
  - E-noise "3–5e-4" → 3.1e-4–7.3e-4;
  - "all 1.8 (1e-3)" → 1.70–2.04 (T form 0.88e-3–1.66e-3).
  - Also "hot bump 50–500 within 0.4 %" (T form vs production): 50 is +0.43 % and 200 is +0.47 %.
- **D10 — Frozen limiter v1 and v2 have no run records here.** ALL_RUNS row 243 lists "frozen limiter v1–v3". Only v3 has entries (`VAR__Q1a_128__x{10,20}__frozenlim`, committed a07a8d48). v1 ("non-finite at the first G0") and v2 ("unfrozen check 1.7e-2") are documented only in the `o1_frozen.py` docstring.
- **D11 — RK3 order range on the strong heater.**
  - LOG 23:40 and GATE_STATUS give "0.56–0.88" (and LOG "ratio 0.33 at 10–20 h"). Recomputed orders: −1.58 (10, 20 h), −0.16 (50 h), 0.72 (90 h), 0.56 (450 h), 0.88 (900 h), 0.86 (1000 h).
  - The quoted range holds only from 90 h on.
  - The LOG mixes a ratio ($e_h/e_{h/2}$ = 0.33) with orders.
- **D12 — GCRO claimed residual range.** LOG 01:42: "GCRO claimed linear residual = true residual in every solve (1.0–2.0e-3)". The baselog record (37 solves) spans 0.98e-3–2.66e-3, with true/claimed ≤ 1.0003. The verdict (honest) holds.
- **D13 — Non-monotone cost curve in the TGV equal-error interpolation.**
  - GATE_cost_equal_error's Taylor–Green curve includes the 200× cell, which has one scheme step and is excluded from curves by the E26 rule. The cost curve also rises from 80× (577 f) to 200× (2019 f).
  - The ratios 28.6× (at the split's 20× error) and 37.9× (at our 200× cell) are interpolations across that rise. They are not representative of the scheme's best cost at those errors.
  - The E26-code table (GATE_tables) has the same non-monotone scheme curve: 2× costlier and less accurate than 5×; 80× costlier than 40×.
- **D14 — E26 label defects** (already logged by the E26 agent; numbers right, words wrong): "split at its own largest step … mean Δt" is window ÷ steps (strong heater "4500 h", hot bump "93000" are not steps); the tight arm's fail_reason reads "pass cap (10)" though the cap was 30.
- **D15 — Failed-cell error printed as "error at T_M".** GATE_tables lists 1.13e-6 for the failed TGV 150× cell (production 6c). That is the state of a step that was not accepted.
- **D16 — GATE_STATUS bookkeeping.**
  - Its "Pending" section still lists the temperature-form rerun and the cost tables, both complete (sync 13:14–13:26).
  - Its evidence table shows "—" for the 135× cell's cost, which is recorded (760 f / 74.0 s).
