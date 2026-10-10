# E29 = Sanaa's "E20" — acoustic factor in the preconditioner, 3D (verbatim)

Folder note: "E20" is already taken (E20_supervisor_gates), so this study lives in E29_acoustic_factor_3D.
Sanaa's "E21" = E27_order4_recovery. Sanaa's "E20-L" = E28_acoustic_factor_F123.
Received 2026-10-09. The pasted text ENDS after §1 (mid-spec). Sections after §1 (test ladder, k choice,
tau_ac, pass criteria) were not received: the build agent drafts them in spec/E29_rest_DRAFT.md, marked
DRAFT, consistent with E28 T1–T7 and the conventions below, and Sanaa may overrule on return.

Rulings in the same message (2026-10-09):
- mu(B_P)^{-1} by ONE complex solve (partial fractions) is RULED; a lane tests it (one vs two solves, to round-off, plus cost).
- "yes" to the four order-recovery recommendations: 3D-only pass test on the Taylor–Green cell; design objective = step defect R_m/E uniformly in x; remaining-loss (Part B') study in parallel; put the two-pole-pair (4443) weights into the 3D cell.
- Weekend autonomy: agents fix everything as it appears, monitor ORCD, launch new tests and cost/stability fixes autonomously. Goal on return: a scheme that is 4th order, as stable as possible (largest Δt), as cheap as possible.

---

E20 — The acoustic factor in the preconditioner, 3D: autonomous build and test on the heat-dominated cases

Status: starts only after the gate in §0 is met. Supersedes the chat-only E20 text; E20-L (laptop tests) feeds it. Scope: weak heater 128³ (Δx = 1/128), strong heater 128³ (Δx = 1/128), Taylor–Green 128³ and 64³ (Δx = 1/128, 1/64), hot bump 64³ (Δx = 1/64), all with linear weights. Blasts and shocked cases out of scope.

Conventions: $\Delta t_{\mathrm{RK3}}$ = the RK3 step at CFL number 0.5 on the most restrictive of the acoustic, viscous and heat limits; every Δt written $M\times\Delta t_{\mathrm{RK3}}$ with its value and as acoustic CFL $(c_{\max}+|u|_{\max})\Delta t/\Delta x$; errors against RK3 at $\Delta t_{\mathrm{RK3}}/4$ on the same $f$; numbers in tables; one change per run, each in a ledger; failures are results; nothing posted; the base configuration is never edited by this study.

0. Gate and the base
Start when E21 has reported, on linear weights: order ≥ 3.5 from the error ladders on Taylor–Green 128³, weak heater and strong heater; no failed guarded step up to each case's current ceiling; answer checks passing at two cells per case; the cost-at-target-error tables against RK3 and the corrected split recorded. Until then nothing here runs on the cluster.
The base is the scheme as signed off by E21 — the implicit-slope scheme with whatever $E,P,W_k$ E21 adopted, κ′ heat preconditioner (real factors for Route 1, complex-shifted factors for Route 2), linear-residual update off, E1 with the guard $\|G_k\|\le10^{-3}\|G^0\|$ and the floor band, GCRO(10) with the per-family settings, predictor start on the heaters and Taylor–Green, start from $u_n$ on the hot bump. This study adds one object, the acoustic part of the preconditioner, and changes nothing else. If E21's weights keep the Taylor conditions at 0, the scalar factor $\mu$ below is unchanged ($W_{n+1}(0)=\tfrac{29}{48}$, $W_d(0)=-\tfrac18$); if not, $\mu(z)=1-W_{n+1}(0)z-W_d(0)z^2$ with the new values.
Determinism: every answer-check and validation run in this study uses the deterministic-reduction mode of the GPU backend, so that pass/fail is a property of the scheme and not of the run (the strong heater at $1000\times$ differed by $2.4\cdot10^{-8}$ in $G^0$ between identical runs and by outcome).

1. The one preconditioner
Chord as it runs: $Av=E(x)v-\Delta t\,EW_{n+1}(x)(J_*v-Lv)-\Delta t^2EW_d(x)(J_*-L)J_*v$, $J_*v$ by FD products (one $f$ each). The heat-only preconditioner $M_{heat}\approx E(x)$ leaves on every mode the factor $\mu(z)=1-\tfrac{29}{48}z+\tfrac18z^2$, $z=\Delta t\lambda(J-L)$ — indefinite past $|{\rm Im}\,z|=2\sqrt2$ — so GCRO stalls from acoustic CFL ≈ 2 regardless of heat. That is the ceiling this study removes.
Linear chord. With linear weights, constant μ and a constant source, the convective and viscous parts of $f$ have an exact frozen-coefficient Jacobian at $u_n$: $L_{lin}=L_{conv}+L_{visc}$, with $L_{conv}v=-\sum_dD^{(5)}_d\big(\mathcal A_d(u_n)v\big)-\sum_d\mathcal D_d\big(|\mathcal A_d(u_n)|,v\big)$ — the upwind-5 derivative of its own flux and the Roe-type dissipation from the same matrix (fix (a) of E20-L: with it $\Delta tL_{lin}$ reproduces the linear part of $\Delta tJ$ to $10^{-10}$; with the central-6 derivative alone the dissipation mismatch caps the product at CFL ≈ 12). Then

$$A_{lin}=E(x)-EW_{n+1}(x)\,B-EW_d(x)\,B\,(x+B),\qquad B=\Delta tL_{lin},\quad x=\Delta tL,$$

is the chord with $J_*$ replaced by $L+L_{lin}$: it differs from $A$ only by the FD error and by what is not linear (positivity limiter, inactive here). $A_{lin}v$ costs about 10 applications of $L$ and 3 of $L_{lin}$ and no $f$.
The preconditioner: $M^{-1}r\approx A_{lin}^{-1}r$, computed by $k$ iterations of GMRES on $A_{lin}$ from a zero start, preconditioned by the product

$$P^{-1}=\mu(B_P)^{-1}\,M_{heat}^{-1}\quad(\text{heat factors first; the reverse order is catastrophic}),\qquad \mu(B_P)=I-\tfrac{29}{48}B_P+\tfrac18B_P^2,$$

$B_P=\Delta tL_{ac}$ the heat-consistent acoustic operator at rest (E14 §3.2: $s=\Delta t|L_{EE}|$, $w=s/(1+s)$, $\alpha=w\,p/\rho$, $\beta=(1-w)(\gamma-1)$, $\eta=(1-w)h+w\,p/((\gamma-1)\rho)$, 6th-order central $\nabla_D$). Why a product inside and the coupled operator outside: the product cannot represent heat–sound coupling (near-singular with the adiabatic closure, weak in heated moving gas), but as the preconditioner of an $f$-free inner solve its weakness costs inner iterations, not $f$; the coupled $A_{lin}$ carries the coupling exactly.
$\mu(B_P)^{-1}$ by one complex solve (partial fractions; ruled): $\mu(B_P)=\tfrac18(B_P-a)(B_P-\bar a)$, $a=2.416667+1.469599\,i$, and for real $r$

$$\mu(B_P)^{-1}r=\frac{8}{\operatorname{Im}a}\operatorname{Im}\big[(B_P-a)^{-1}r\big],$$

the shifted solve by the elimination to one complex scalar Helmholtz equation in $\pi=\alpha v_\rho+\beta v_E$ (E14 §3.3), COCG to $\tau_{ac}$. Verified in E20-L: partial fractions to $8.7\cdot10^{-17}$; elimination to $5.5\cdot10^{-15}$ (1D).

[END OF RECEIVED TEXT]
