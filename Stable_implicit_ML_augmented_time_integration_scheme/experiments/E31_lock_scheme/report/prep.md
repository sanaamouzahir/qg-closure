# E31 lane P: preparation (spec v2, §5.2, §8.2, §6.3)

Laptop items 1 and 2 are float64 numpy/scipy. Item 3: laptop part done; GPU cells still queued (§3). Sets: E27 `results/O1/sets/pe_pfloor.json` and `pe_run.json`, with E and P unchanged in every derived set.

**Two items need Sanaa.**
- (1d) The Hermite start fails the "within 1 % of the oracle" check at M = 4, 8, 16. Its excess error falls like Δt⁵, so the start keeps the order, and it passes at M = 2.
- (2) On pe_pfloor, the quartic x = 0 values cannot all equal the spec's values. This follows from P, not from the code.

---

## 1. Hermite step-1 one-step form (spec §5.2)

Code: `code/p_hermite_design.py` (numerators and checks a–c), `code/p_hermite_1d.py` (1D order), `code/p_hermite_1step.py` (attribution diagnostic). Results: `results/P/hermite/` (`hermite_<set>.json`, `design.json`, `1d_<set>.json`, `1step_<set>.json`, logs).

**Form.** $E u_1-\Delta t\,EW^H_1N(u_1)-\Delta t^2EW^H_d\dot N(u_1)=Pu_0+\Delta t\,EW^H_0N_0+\Delta t^2EW^H_{d0}\dot N_0$, with $x=\Delta tL$.

**Construction.** Take $u=s^J$, so $N=u'-xu$ and $\dot N=u''-xu'$. Then
$ED_J=E-[P\delta_{J0}+n_1(J-x)+n_d(J(J-1)-xJ)+n_0(\delta_{J1}-x\delta_{J0})+n_{d0}(2\delta_{J2}-x\delta_{J1})]$,
and $ED_J\equiv0$ is required as a polynomial in x for J = 0..3.

**Minimal degrees.** These come from an exhaustive search: the smallest total degree that gives a consistent system.

**x = 0 values are not imposed.** The J = 1..3 rows at $x^0$ give three conditions. The fourth is $D_4(0)=0$. It is implied because $\sum_{J\ge4}\frac{x^J}{J!}ED_J=P-Ee^x=O(x^5)$ (take $u=e^{xs}$), and both sets have $P=T_4(Ee^x)$.

| | pe_pfloor | pe_run |
|---|---|---|
| min degrees $(n_1,n_d,n_0,n_{d0})$ | (4, 3, 3, 2) | (4, 3, 3, 2) |
| rows × unknowns, rank, residual | 24 × 16, 16, 1.3e-16 | 24 × 16, 16, 3.7e-16 |
| at degrees + 1: rank, max coefficient change | 20/20, 1.1e-16 (unique) | 20/20, 2.2e-16 (unique) |
| x = 0 values $(W_1,W_d,W_0,W_{d0})$ | 0.5, −1/12, 0.5, 1/12, err 3.3e-16 | same, err 2.2e-16 |
| exactness on cubic N, rel. error of $u_1$ at x = 0, −1, −10, −100, −1000 | 4.4e-16, 2.2e-16, 2.0e-16, 4.4e-16, 1.8e-16 | 5.5e-16, 3.3e-16, 2.9e-16, 3.4e-16, 3.0e-16 |
| same, sup over 6001 x in [−2000, 0] | 7.5e-16 | 7.6e-16 |
| $ED_4(0)/4!$, $ED_5(0)/5!$ | 9e-18, 1/720 | 0, 1/720 |
| max \|g\| on the box (grid + Nelder–Mead) | 1 + 2.2e-16 at zL = 0, \|zN\| = 0.0106, 90° | 1 + 2.2e-16, same place |

The numerator coefficients (constant term first) are in `results/P/hermite/hermite_<set>.json`.

**Error measure.** Exactness is $|u_1-u(1)|/\max(|u(1)|,\max_k|c_k|)$, the worst of 20 random cubics. The floor $\max|c_k|$ only guards against $u(1)\approx0$. A first version used a floor of $10^{-3}\sum|{\rm terms}|/|E|$; it gave up to 8.9e-15 at x = 0 because a draw had $u(1)\approx0$.

**Amplification.** The box is $z_L\in\{0\}\cup-[10^{-3},2000]$ (401 log points), rays 90°…180° in 0.5° steps, and $|z_N|\in[0.01,1000]$ (1201 log points). It is evaluated as $g=[P+n_0z_N+n_{d0}z_N(z_L+z_N)]/[E-n_1z_N-n_dz_N(z_L+z_N)]$. The maximum of |g| is the (2,2)-Padé unit modulus on the imaginary axis. **Checks a–c PASS on both sets.**

**(d) 1D order.** Setting: O2-10 "nl" (entropy wave with conduction, κ = κ0T³, N = 128), developed start at 100 h, window 160 h, tight solve.
- h = Δt_RK3 = 1.1313e-5. The reference is RK4 at h/32, with self-error 3.3e-15.
- One declared change against O2-10: the set's rational weights replace the exact φ-weights, because the start and the march must share E and P.
- Consistency check: these oracle errors agree with O2-10's exact-φ errors within 1 % (2.23e-9 against 2.24e-9 at M = 16, …, 2.242e-12 against 2.254e-12 at M = 2).

| set | M | Δt | e(oracle) | e(Hermite) | ratio | step-1 error | step-1 passes / f (tight solve, diagnostic) |
|---|---|---|---|---|---|---|---|
| pe_pfloor | 16 | 1.810e-4 | 2.2274e-9 | 2.5365e-9 | **1.139** | 1.30e-9 | 6 / 232 |
| pe_pfloor | 8 | 9.050e-5 | 1.6739e-10 | 1.7837e-10 | **1.066** | 6.23e-11 | 5 / 182 |
| pe_pfloor | 4 | 4.525e-5 | 1.3015e-11 | 1.3360e-11 | **1.026** | 2.45e-12 | 4 / 136 |
| pe_pfloor | 2 | 2.263e-5 | 2.2420e-12 | 2.2483e-12 | 1.0028 | 8.4e-14 | 4 / 124 |
| pe_run | 16 | 1.810e-4 | 2.1445e-9 | 2.4153e-9 | **1.126** | 7.28e-10 | 6 / 84 |
| pe_run | 8 | 9.050e-5 | 1.6430e-10 | 1.7455e-10 | **1.062** | 3.51e-11 | 5 / 64 |
| pe_run | 4 | 4.525e-5 | 1.2938e-11 | 1.3271e-11 | **1.026** | 1.87e-12 | 4 / 48 |
| pe_run | 2 | 2.263e-5 | 2.2472e-12 | 2.2525e-12 | 1.0024 | 7.6e-14 | 5 / 60 |

Pair orders, Hermite against oracle:
- pe_pfloor: 3.83 vs 3.73 (8→16), 3.74 vs 3.68 (4→8), 2.57 vs 2.54 (2→4).
- pe_run: 3.79 vs 3.71, 3.72 vs 3.67, 2.56 vs 2.53.

**Verdict on (d): FAIL at M = 4, 8, 16; pass at M = 2.**

Attribution (`p_hermite_1step.py`; one step from exact data, against the reference):
- **Not the FD product.** The Hermite step-1 error barely moves with ε_c ∈ {1e-6, 1e-7, 1e-8}: 1.29/1.30/1.30e-9 at M = 16, and 2.14/2.45/2.47e-12 at M = 4 (pe_pfloor). It moves only at M = 2, where the error is 4e-14 to 1.2e-13, near the solve floor.
- **The Hermite step does what it was designed to do.** Its one-step error divided by the regular step's one-step error is 0.44/0.35/0.27/0.13 (pe_pfloor) and 0.30/0.22/0.22/0.12 (pe_run) at M = 16/8/4/2. The non-stiff prediction is (1/720)/(7/1440) = 0.286.
- **Why it still misses 1 %.** The excess e(H) − e(O) is 3.1e-10, 1.1e-11, 3.4e-13, 6.3e-15 (pe_pfloor, M = 16 → 2). That falls about 32× per halving, i.e. like Δt⁵, so the start is order-safe. But the window is only 9–79 steps and conduction damps, so the end error is a few local errors. A start error of 0.3 regular local errors is therefore 13 % at M = 16.
- So the 1 % criterion fails for this one-time local error at this window length. A start with a smaller error constant would be needed to pass. **Needs Sanaa:** accept the Δt⁵ excess (order kept), or keep the 1 % rule as written, which this start fails at M ≥ 4.

---

## 2. Quartic numerators, blend, option-B ρ maps (spec §8.2)

Code: `code/f_quartic_design.py`, `code/f_stab_map.py` (from the stopped lane, reviewed and extended), `code/p_quartic_rho_supp.py` (new). Results: `results/F/design.json`, `sets/quartic_<set>.json`, `sets/blend_<set>_t0{5,6,7,8}.json`, `stab_map.json`, `rho_supp.json`.

**Review of the stopped lane's code.**
- The construction is correct: $ED_J\equiv0$ in x for J = 0..4, and the defect form above with the $n_{dn}(2\delta_{J2}-x\delta_{J1})$ term added.
- The minimal-degree search, the blend, and ρ (larger root without cancellation, smaller root = −B/(D r₁); the scalar model $\dot N=\lambda_N(\lambda_L+\lambda_N)u$) are correct.

**What I changed.**
- Added θ = 0.8.
- Added the stricter relative error of $u_1$ (the measure from §1).
- Added a uniqueness check against degrees + 1.
- Wrote the x = 0 identity into the docstring.
- Replaced a non-UTF-8 "§" byte.
- Ran the ρ map. It had never been run; there was no `stab_map.json`.

| | pe_pfloor | pe_run |
|---|---|---|
| min degrees $(W_{n+1},W_d,W_n,W_{dn},W_{n-1})$ | (4, 3, 3, 2, 2) | (4, 3, 3, 2, 2) |
| rows × unknowns, rank, residual | 30 × 19, 19, 4.3e-16 | 30 × 19, 19, 5.9e-16 |
| degrees + 1: rank, max coefficient change | 24/24, 1.4e-16 | 24/24, 4.4e-16 |
| exactness on quartic, rel. $u_1$, max over x ∈ {0, −1, −10, −100, −1000} | 6.4e-16 | 5.5e-16 |
| cubic set on cubics; blends θ = 0.5–0.8 on cubics | 4.4e-16; ≤ 6.0e-16 | 4.4e-16; ≤ 7.2e-16 |
| quartic x = 0 values $(W_{n-1},W_n,W_{dn},W_{n+1},W_d)$ | 0.0081304, 0.5325214, 0.1158548, 0.4593482, −0.0670726 | 1/120, 8/15, 7/60, 11/24, −1/15 (err 1.1e-16) |
| quartic x = 0 error against the spec values | **1.0e-3** | PASS |
| cubic x = 0 (−1/48, 5/12, 0, 29/48, −1/8) | err 1.4e-17 | err 6.9e-18 |
| local constant $ED_5(0)/5!$: cubic, quartic | 7/1440, 3.38e-5 | 7/1440, 1.4e-18 |

**Why pe_pfloor misses the spec's x = 0 values (math, not a bug).**
- The J ≤ 4 identities fix only four combinations at x = 0.
- The fifth comes from $u=e^{xs}$: $\sum_{J\ge5}\frac{x^J}{J!}ED_J(x)=P-Ee^x$, so $ED_5(0)/5!=[P-Ee^x]_5$.
- The spec's values are the x = 0 quadrature that is exact on quartic N, i.e. $D_5(0)=0$.
- pe_run: $R_P=O(x^6)$ and $[P-Ee^x]_5=1.2\times10^{-17}$, so its values are the spec's.
- pe_pfloor: $R_P=O(x^5)$ and $[P-Ee^x]_5=-3.38\times10^{-5}$, so no quartic-exact numerators on its (E, P) can have those values.
- The pe_pfloor quartic set is still exact on quartics for every x, and its local constant is 144× below the cubic's. But its order stays 4, because $R_P$ already has a $\Delta t^5$ local error.
- **Needs Sanaa:** keep these numerators (exactness kept, x = 0 check waived for pe_pfloor), or change P (the spec fixes E and P).
- Blend x = 0 errors are θ × 1.0e-3 on pe_pfloor and ≤ 1.1e-16 on pe_run.

**ρ map.** Box as in §1 (NL 401, NR 1201, 0.5°), then Nelder–Mead from the 5 worst points. The requirement is max ρ ≤ 1 + 1e-12.

| set | θ | max ρ | at (zL, \|zN\|, angle) | pass | max ρ for \|zN\| ≥ 0.1 | ρ(0, 1000i) | c₆ = lim (ρ−1)/y⁶ |
|---|---|---|---|---|---|---|---|
| pe_pfloor | 0.5 | 1.000000000000000 | 0, 0.0101, 90° | yes | 1 − 2.2e-10 (0, 0.1, 90°) | 0.603 | −2.24e-4 |
| pe_pfloor | 0.6 | 1.000000000000000 | 0, 0.0102, 90° | yes | 1 − 1.3e-10 | 0.770 | −1.32e-4 |
| pe_pfloor | 0.7 | 1.000000000000000 | 0, 0.0100, 90° | yes | 1 − 2.3e-11 | 0.960 | −2.30e-5 |
| pe_pfloor | 0.8 | **1.178310** | 0, 1000, 90° | **no** (193 zL fail, zL ∈ [−1.02, 0]) | 1.178 | 1.178 | +1.03e-4 |
| pe_run | 0.5 | 1.000000000000000 | 0, 0.0103, 90° | yes | 1 − 2.2e-10 | 0.609 | −2.21e-4 |
| pe_run | 0.6 | 1.000000000000000 | 0, 0.0103, 90° | yes | 1 − 1.3e-10 | 0.778 | −1.28e-4 |
| pe_run | 0.7 | 1.000000000000000 | 0, 0.0101, 90° | yes | 1 − 1.7e-11 | 0.970 | −1.72e-5 |
| pe_run | 0.8 | **1.191487** | 0, 1000, 90° | **no** (181 zL fail, zL ∈ [−0.66, 0]) | 1.191 | 1.191 | +1.10e-4 |

Reference rows: θ = 0 gives 1.0 on both sets (pass). θ = 1 gives 1.7273 on pe_pfloor and 1.7500 on pe_run, which matches the spec's "up to 1.75".

**Where the maximum sits.** For θ ≤ 0.7 the maximum is the trivial ρ → 1 at zN → 0 on the imaginary axis. Away from that corner, ρ < 1 everywhere.

**Stability limit θ\*.** Bisection on the box gives θ\* = 0.7193 (pe_pfloor) and 0.7143 (pe_run). Independently, the sign change of c₆ falls at 0.719291 and 0.714287. pe_run's value equals 5/7 = 0.714286 to 1e-6.
- **θ = 0.7 is stable on both sets, but only 0.014 (pe_run) and 0.019 (pe_pfloor) below the limit.**
- The first failure is on the imaginary axis near zL = 0: undamped acoustic-like modes, at both small and large |zN|.

---

## 3. Real-arithmetic cost of pe_pfloor's complex factor solves (spec §6.3)

Code: `code/p_realforms.py`, `code/p_realforms_check.py`, `code/p_cost_gpu.py`, `code/p_cost.slurm`, `code/deploy_p.sh` (commit 84bac542). Results: `results/P/cost/laptop_check.json`; GPU output goes to `results/P/cost/COST__<case>.json`.

**What production does now.** The path is `o1_gpu.make_mheat_r2`, under `install_heat_wrapper(tform=True)`.
- Real factor: 6c (Jacobi-CG, then one exact-L Richardson correction).
- Complex pair: partial fractions, $z=2\,\mathrm{Re}[A(I-X/p)^{-1}z]$ with $A=1/(1-p/p^*)$, so one complex solve per pair.
- That solve is COCG on the energy row $Sy=b$, with $S=D+c_1\Delta tK$ and $c_1=-1/p$.
  - Preconditioner: the complex Jacobi diagonal $d$.
  - Stop: $\tau_{CG}=10^{-3}$ on the recursive residual.
  - Then one complex Richardson correction (two real JVPs).
- Per $M^{-1}$: pe_pfloor = 2 real + 4 complex solves; pe_run = 10 real solves.

**Real forms.** Write $c_1=a+ib$. Then $S=A+iB$, with $A=D+a\Delta tK$ (SPD) and $B=b\Delta tK$, both real symmetric. The unknown is $y=x+iz$ and the right side is $r+is$.
- **Nonsymmetric form:** $\begin{bmatrix}A&-B\B&A\end{bmatrix}\begin{bmatrix}x\z\end{bmatrix}=\begin{bmatrix}r\s\end{bmatrix}$, solved by GMRES(50) with right preconditioning. The preconditioner is the complex Jacobi written as real 2×2 blocks, which is identical to dividing by $d$.
- **Symmetric-indefinite form:** $\begin{bmatrix}A&B\B&-A\end{bmatrix}\begin{bmatrix}x\-z\end{bmatrix}=\begin{bmatrix}r\s\end{bmatrix}$, solved by MINRES with the SPD preconditioner blockdiag(|d|, |d|).
  - On the laptop at x_max = 1e3 / 1e4, |d| took 62 / 103 iterations. Re d took 83 / 135 and D took 322 / 2433.
- **Cost per matvec:** one real-form matvec = 2 real K applications = 1 complex K application.
- **Stopping rule, same for every form:** $\|b-Sy\|\le\tau\|b\|$ in the unpreconditioned 2-norm.
  - COCG: its recursive residual.
  - MINRES: a recursive true residual, not its preconditioned-norm estimate.
  - GMRES: the Arnoldi residual, with the true residual recomputed at each restart.
- **Unchanged:** the real factor, the Richardson correction, the $2\,\mathrm{Re}[Ay]$ recombination and the T-form wrapper. Only the inner Krylov solve of a complex factor changes.

**Laptop check: PASS.** Model energy row on a 16³ periodic grid, frozen κ = T³ faces, heater-like T. Both complex poles of pe_pfloor, at x_max = 50, 1e3 and 1e4.

| x_max | pole | τ=1e-12: its COCG / MINRES / GMRES | τ=1e-12: rel. diff to COCG, MINRES / GMRES | τ=1e-3: its COCG / MINRES / GMRES | τ=1e-3: true rel. residual | 6c factor: rel. diff to COCG, MINRES / GMRES |
|---|---|---|---|---|---|---|
| 50 | 1.113+5.139i | 21 / 63 / 30 | 7.3e-13 / 9.5e-13 | 7 / 21 / 11 | ≤ 8.6e-4 | 4.4e-5 / 3.0e-5 |
| 50 | 3.450+2.505i | 21 / 65 / 28 | 4.7e-13 / 1.7e-13 | 7 / 21 / 9 | ≤ 9.0e-4 | 2.6e-5 / 2.4e-5 |
| 1e3 | 1.113+5.139i | 36 / 150 / 49 | 1.4e-13 / 3.1e-13 | 13 / 62 / 21 | ≤ 7.7e-4 | 1.3e-5 / 1.4e-5 |
| 1e3 | 3.450+2.505i | 35 / 147 / 46 | 1.7e-13 / 1.8e-13 | 13 / 61 / 19 | ≤ 9.3e-4 | 8.6e-6 / 1.2e-5 |
| 1e4 | 1.113+5.139i | 47 / 223 / 80 | 9.4e-14 / 3.8e-13 | 19 / 103 / 29 | ≤ 8.0e-4 | 7.6e-6 / 1.0e-5 |
| 1e4 | 3.450+2.505i | 43 / 221 / 76 | 8.0e-14 / 3.1e-13 | 17 / 101 / 27 | ≤ 9.7e-4 | 8.6e-6 / 1.3e-5 |

- Both real forms reproduce the complex solve: to round-off at τ = 1e-12, and to O(τ) at the production τ.
- Each iteration costs the same in all three forms, so they differ only in iteration count. Against COCG, MINRES needs 3–6× the iterations (its spectrum is mirrored ±) and GMRES 1.4–1.8× (plus orthogonalisation).
- **On the laptop the complex solve is the cheapest of the three, so the complex arithmetic is no implementation handicap there.**

**GPU cells: PENDING.** Job 25665568 (mit_preemptable, L40S, requeue) has been waiting for about 1 h ("Priority", 1822 jobs ahead, no start estimate).
- It is restartable: per-case JSON is written atomically, and recorded cases are skipped on restart.
- **Cases:** strong heater 128³ 450×, weak heater 128³ 300×, Taylor–Green 128³ 40× and 120×, each from its stored developed state.
- **Arms:** pe_pfloor with COCG, with MINRES, with GMRES; pe_run with 5 real factors.
- **Protocol:** deterministic flag, float64, warm-up excluded, 5 device-synced repetitions.
- **Reported:** wall per $M^{-1}$ (median [min, max]), iterations per solve, and the relative difference of each form's result to the complex one.
- **Caveat:** `p_cost_gpu.py` has not run yet, not even as a smoke test (no JAX on the laptop). Its first run may need an integration fix.

