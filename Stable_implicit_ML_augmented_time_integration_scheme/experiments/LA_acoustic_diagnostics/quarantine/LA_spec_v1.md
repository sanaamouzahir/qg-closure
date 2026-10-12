(Sanaa's spec, 2026-10-12, verbatim, with her amendment of the start line: 'starts once E31 is running; independent of E32'.)

# L-A1 / L-A5 — Acoustic diagnostics on the laptop: where the product preconditioner fails, mode by mode

**Version 1 — 2026-10-12, 16:40 EDT.** Laptop only (1D library of E28 and the 16³/32³ Taylor–Green copies). Starts once E31 is running; independent of E32 (amended by Sanaa, 2026-10-12). Touches nothing in E31/E32. No preconditioner is built here except for diagnosis; L-A2 (the per-mode inverse) and L-A3 follow only if these diagnostics confirm the picture below.

## 0. The claim to test

The acoustic factor applies the weights at $x=0$: $\mu_0(B)=I-\tfrac{29}{48}B+\tfrac18B^2$. Per Fourier mode the chord is $E(x_k)\big[I-W_{n+1}(x_k)B_k-W_d(x_k)B_k(x_k+B_k)\big]$ with $W=EW/E$ at the mode's own heat stiffness $x_k=\Delta t\lambda_{\rm heat}(k)<0$. The product is an inverse only where $W(x_k)\approx W(0)$. On the modes where $\mu$ turns indefinite ($|B_k|\approx2$–3) heat has stiffness
$$|x_k|\approx\frac{4\,\kappa}{\rho c_v\,(c+|u|)^2\,\Delta t}\qquad\big(\lambda_{\rm heat}(k)\approx-\kappa k^2/(\rho c_v),\ |\lambda_{\rm ac}(k)|=(c+|u|)k,\ \Delta t(c+|u|)k=2\big),$$
and the weights there (pe_run) are $W_{n+1}(-1)=0.44$, $W_{n+1}(-6)=0.16$, $W_{n+1}(-10)=0.10$ against $0.60$; $W_d(-10)=-0.008$ against $-0.125$. Prediction: Taylor–Green 16³ at CFL 3 has $|x_k|\approx1$ (factor works), 16³ with κ×8 and 128³ at 120× have $|x_k|\approx5$–10 (factor over-corrects 6–16× on exactly the modes that matter). The diagnostics must confirm or correct this, with the critical band located in the run, not only in the formula.

## 1. States

- **1D (E28 library):** the heated wave at rest and the heated Mach-0.3 wave at heat ratio 30; one new 1D state with the 128³ stiffness ratio (κ chosen so that $|x_k|/|B_k|\approx5$ at CFL 2); the uniform gas with uniform flow as the exactness control.
- **3D copies:** Taylor–Green 16³ ($\Delta x=1/16$) with $\kappa_0=0.4$ (= κ×8; the D16 state at $t_0=1.20037$) and Taylor–Green 32³ ($\Delta x=1/32$) with $\kappa_0=0.2$, both the P3 Taylor–Green initial condition developed by RK3 to $t_0=1.20$. Record $\Delta t_{\rm RK3}$, the acoustic CFL of $\Delta t_{\rm RK3}$, $|x|_{\max}$ (power estimate) and the ratio $|x_k|/|B_k|$ at the critical mode from the mean coefficients; it must be within 20 % of the 128³ value (≈ 5 at CFL 2), else adjust $\kappa_0$ and say so. Caveat on record: scaling κ changes the developed field; the match is of the stiffness ratio.
- Weights pe_pfloor (base) and pe_run (one check); temperature-form heat block throughout.

## 2. L-A1 — Fourier-band spectrum of $M^{-1}A$ on the 3D copies

**Symbol side (no run).** For each mode $\mathbf k$ of the grid, with the mean state $\bar U$ of the developed field: build $\hat A(\mathbf k)$ (appendix), the heat-only preconditioner symbol $\hat M_H=E(\hat x)$ (T form is exact for the constant-coefficient block), the product $\hat M_P=E(\hat x)\mu_0(\hat B_P)$ with the heat-consistent at-rest $B_P$ as coded in E29, and compute the eigenvalues of $\hat M^{-1}\hat A$. Tabulate by band of $|\mathbf k|_\infty$ (eight bands) and by CFL ∈ {1, 2, 3, 4}: min Re, max |λ|, min |λ|, count of Re < 0, and the band's $|x_k|/|B_k|$. Mark the predicted critical band.

**Run side.** On the real variable-coefficient operator, Arnoldi with 60 vectors from $G^0$ (scaled variables) for $M^{-1}A$ with the heat-only block and with the product, at CFL 1, 2, 3, 4, inner solves exact ($10^{-10}$) so the Ritz values describe operators: Ritz extremes and, for the ten Ritz vectors of smallest real part and the ten of largest modulus, their Fourier-band energy distribution (which band each lives in). Then the production GCRO count at each CFL for both preconditioners (one isolated solve, true residual recorded).

**Reading rule.** The claim holds if the negative or large Ritz values of the product live in the band predicted by the formula (within one band) at every CFL where the product's count exceeds the heat-only count, on both copies. Otherwise the formula is corrected from the measured bands before anything is built.

## 3. L-A5 — 1D mirror with dense truth

On the 1D states (N = 128, dense $3N\times3N$ operators available): eigenvalues of $M^{-1}A$ for $M$ = heat-only (T form), product, and the **per-mode exact inverse at the mean state** $\mathcal F^{-1}\hat A(\bar U,k)^{-1}\mathcal F$ applied to the real variable-coefficient $A$ (appendix) — min Re, max/min |λ|, count Re < 0 — at CFL 1, 2, 4, 8; GCRO(10) counts (true residual on) for the three; exactness control on the uniform state (per-mode inverse: $M^{-1}A=I$ to $10^{-12}$, one GCRO iteration); degradation study of the per-mode inverse against the amplitude of the temperature variation (κ varying 2×, 5×, 27× across the domain, as on Taylor–Green) and of the velocity variation (0, 0.1, 0.35 of $c$), one change each; the band analysis of §2 repeated in 1D (exact here).

**Reading rule.** The per-mode inverse is worth building in 3D (L-A2) if its GCRO count stays below the heat-only count on the heated 1D states at CFL 4–8 with the 27× κ variation and the 0.35 c velocity variation; the degradation curves say how much a Richardson correction (L-A3) would have to recover.

## 4. Deliverables

One table per state per test; the band-located spectra as plots with math-only labels ($\mathrm{Re}\,\lambda$, $|\lambda|$, $|\mathbf k|_\infty$, CFL); the measured critical bands against the formula; a one-line verdict per state; the ledger of every variant tried. Costs not reported (laptop, diagnostics). Nothing posted outside the project.

## Appendix — the per-mode block $\hat A(\mathbf k)$ (for §2 and §3; the object L-A2 would invert)

Mean state $\bar U=(\bar\rho,\bar{\mathbf u},\bar p)$, $\bar T=\bar p/(R\bar\rho)$, $\bar\kappa=\kappa(\bar T)$, $\gamma=5/3$, $R=0.6$, $c_v=0.9$.
- Heat row: from $\bar\rho c_v\delta T=\delta E-\bar{\mathbf u}\cdot\delta\mathbf m+(\tfrac12|\bar{\mathbf u}|^2-c_v\bar T)\delta\rho$,
$$\hat x=e_5\ell^T,\quad \ell^T=\lambda\big(\tfrac12|\bar{\mathbf u}|^2-c_v\bar T,\,-\bar u_x,\,-\bar u_y,\,-\bar u_z,\,1\big),\quad \lambda=-\frac{\Delta t\,\bar\kappa\,\sigma_2(\mathbf k)}{\bar\rho c_v},$$
with $\sigma_2$ the code's discrete $-\nabla^2$ symbol (1D: $-G(\theta)/\Delta x^2$, $G(\theta)=-\tfrac{\sin(\theta/2)}{6}(27\sin\tfrac\theta2-\sin\tfrac{3\theta}2)$; 3D: summed over directions). κ′ is absent at a uniform mean state ($\nabla\bar T=0$); it stays in the variable-coefficient remainder.
- Rank one: $\hat x^2=\lambda\hat x$, hence $q(\hat x)=q(0)I+\frac{q(\lambda)-q(0)}{\lambda}\hat x$ for every weight polynomial $q\in\{E,EW_{n+1},EW_d\}$.
- Non-heat part: $\hat K=\Delta t(\hat J_{\rm conv}+\hat J_{\rm visc})$, $\hat J_{\rm conv}=-\sum_d\big[\tfrac{i s_6(\theta_d)}{\Delta x}\mathcal A_d(\bar U)+\tfrac{d_6(\theta_d)}{\Delta x}|\mathcal A_d(\bar U)|\big]$, $s_6=(45\sin\theta-9\sin2\theta+\sin3\theta)/30$, $d_6=\tfrac2{15}(1-\cos\theta)^3$, $\mathcal A_d$ the Euler flux Jacobian, $|\mathcal A_d|=R|\Lambda|R^{-1}$ (E28 verified this against FD columns of the real $f$: dispersive $10^{-10}$, dissipative $8\times10^{-8}$; HLLC vs Roe $5$–$8\times10^{-4}$). $\hat J_{\rm visc}=-\bar\mu\,\sigma^{(4)}_2V(\bar U)$, negligible at $\mu=10^{-6}$, kept for completeness.
- Block: $\hat A(\mathbf k)=E(\hat x)-EW_{n+1}(\hat x)\hat K-EW_d(\hat x)\hat K(\hat x+\hat K)$. Checks: on a uniform state with uniform flow, $\hat A$ equals the chord's dense symbol to $10^{-12}$ and $M^{-1}A=I$; the product form is recovered by replacing $q(\lambda)$ by $q(0)$ and dropping $\hat K\hat x$.
- Application (L-A2, not built here): $M^{-1}r=\mathcal F^{-1}[\hat A(\mathbf k)^{-1}\hat r(\mathbf k)]$ — five forward FFTs, one $5\times5$ complex solve per mode, five inverse FFTs, real part taken ($\hat A(-\mathbf k)=\overline{\hat A(\mathbf k)}$). Cost estimate ≈ 0.3 f at 32³ from E28's FFT timing (0.03 f per scalar FFT apply) plus the solves.
