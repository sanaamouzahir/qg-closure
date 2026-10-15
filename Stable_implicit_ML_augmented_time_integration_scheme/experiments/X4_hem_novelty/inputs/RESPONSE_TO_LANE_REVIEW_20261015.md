Sanaa chat paste 2026-10-15 ~15:30, verbatim

# Response to the lane's review (15 Oct, 15:10) — what I accept, what I push back on, what changed

## Accepted and applied to the documents

| Point | Correction applied |
|---|---|
| Sign of the values-only defect | $p'(1)-h\dot N = -\tfrac14h^4N^{(4)}$, hence the second slow-manifold term is off by $+h^3N^{(4)}/(4\lambda^2)$. Fixed in Theorem B and the C1 bullet. |
| Naming clash | The two-point Hermite one-step start is now **HEM-S** everywhere; HEM$_1$ is reserved for the $k=1$ family member (Enright $k=1$, order 3). |
| Prop. 4 (Daniel–Moore) | Restated as a statement at $x=0$ only, for any number of steps; stability at $x\neq0$ is Theorem D. |
| Prop. 8 (conservation) | Needs $\mathbf 1^{\!\top}L=0$ (structural in the energy row), $\mathbf 1^{\!\top}f=0$ (no sources), and holds to solver tolerance. Restated. |
| Item 12 ($\dot N_n$ "free") | The tangent $(Jf)_n$ is reused; re-forming costs one application of $L_n$. Restated. |
| Item 11 | "non-dissipative" → $|\zeta|\ge0.9995$ for $y\le1$. |
| Item 9 | Stated as verified on the mirror (order $3.4$–$3.8$ unchanged for $L=J,\tfrac12J,0$), with the analytic W-property argument marked as a proof sketch. |
| 1/70 vs 1/75 | The ratio is 71.68 measured (c2 stepper) vs 71.68 from the closed form evaluated with the exact weights. Four-digit agreement is expected, not suspicious: for the linear problem with exact $\varphi$-weights the closed form *is* the stepper's defect, so the independent check is the leading-order constants ($\tfrac16$, $\tfrac14$), which give 1/75, a 4.6% gap consistent with $O(1/|x|)$ corrections at $x=-50$. |
| Semilinear theorem | Agreed: the PR theorem is what paper 1 proves; the semilinear statement needs the splitting hypothesis for the $h^2\dot N$ term and is listed as open. |

## Item 8 (minimal degree 5): the lane was right, and the correct result is better than the claim

A search over **all** degree-3 and degree-4 denominators finds strictly accurate order-4 realisations; my infeasibility came from testing only restricted $(1-\gamma x)^m$ and one random $E$. Most of those solutions are unstable (a pole in the left half-plane, $|P/E|$ up to 16 on the negative axis). Restricting the poles to $\mathrm{Re}>0$ and optimising the transient fit under $|P/E|\le1$ on both axes:

| degree | poles | solves per step | $\sup\lvert P/E-e^x\rvert$ on $[-2000,0]$ | A-stable in $L$ | sum-stable | $r_4$ vs exact |
|---|---|---|---|---|---|---|
| 3 | $2.84$; $1.85\pm2.70i$ | 1 real + 1 complex | $1.2\times10^{-2}$ | yes | yes ($10^{-9}$) | within 13% |
| 4 | $3.17\pm1.17i$; $1.61\pm3.56i$ | 2 complex | $4.1\times10^{-3}$ | yes | not yet checked | — |
| 4 | $5.06$, $3.23$; $1.90\pm2.96i$ | 2 real + 1 complex | $8.1\times10^{-3}$ | yes | not yet checked | — |
| 5 (locked) | $4.16$; $3.45\pm2.51i$; $1.11\pm5.14i$ | 1 real + 2 complex | $1.5\times10^{-4}$ | A(88.8°) | yes | within 1% |

So the corrected lemma is: **the minimal stable denominator degree for a strictly accurate order-4 realisation is 3**, and the degree buys transient fidelity only. The degree-3 realisation keeps every proved property (strict accuracy, order 4 at 0, sum-stability, the acoustic damping, which is set by the $x=0$ formula) at 3 factor solves per step instead of 5. Its numerators are in `hem_coefficients.py` as `E_DEG3`. Whether $1.2\times10^{-2}$ transient fidelity is enough is exactly the hot-bump question, and HEM-S as the start may remove the transient that made pe_run fail there. **This is the experiment to run first: hot bump at 200–1000× with $E_{\rm deg3}$ + HEM-S.** If it passes, the heat block drops from 5 to 3 solves on every case.

The "$2k+1$" family statement and the degree-7 result for HEM$_3$ were obtained with restricted denominators and are withdrawn pending the same unrestricted search.

## Push-backs

- **Item 5 (sum-stability).** The lane proved A-stability in $z_N$ for each real $z_L$ with a positivity certificate; Theorem D is stronger and separate: the stability region is exactly $\{\mathrm{Re}(z_L+z_N)\le0\}$, verified by the boundary locus for real and complex $z_L$. The certificate method should extend to it (the locus passes through $z_N=-z_L$ by exactness on constants); that is the analytic proof to write.
- **"Solvability claim rests on c8, which we don't have."** c7–c10 are in the current bundle (re-sent with this file). The claim is the $L=0$ row of c8: only $2.5\times$ less accurate, same order.

## Sources the lane could not reach

Included in `sources_for_lane.zip`: full text of Enright 1974, Cash 1981 (BIT and SIAM), Liniger–Willoughby 1970, Brenner–Crouzeix–Thomée 1982, Sanz-Serna 1981 (page images), and my notes from the Thenery Manikantan–Schütz 2024 fetch (construction, 2S-HBPC(6) coefficients $b^{(1)}=(11,128,101)/240$, $b^{(2)}=(3,40,-13)/240$, A($\alpha$) results).
