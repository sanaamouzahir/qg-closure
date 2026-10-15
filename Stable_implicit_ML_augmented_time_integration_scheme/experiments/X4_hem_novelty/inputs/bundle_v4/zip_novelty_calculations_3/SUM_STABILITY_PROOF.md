# Sum-stability of rHEM$_2$: the analytic proof for real $z_L$, the degree-3 family in closed form, and the feasibility lemma

15 Oct, 16:10. Code: `exact_hem.py`, `c11`–`c16` (all exact rational arithmetic; numpy only for the numerical confirmations). This file also answers the analysis lane's review of Part III (§§14–21 of X4A_REPORT) — the review and this derivation were done independently and agree on every number; where I had claimed more than is true, the claim is withdrawn below.

---

## 0. What is established

| Statement | Status |
|---|---|
| **Theorem D′** — for every real $z_L\le0$ and every $z_N$ with $\mathrm{Re}(z_L+z_N)\le0$, both characteristic roots satisfy $|\zeta|\le1$, with $|\zeta|=1$ only at $z_L+z_N=0$ (simple root $\zeta=1$); i.e. *splitting into $L$ and $N$ loses nothing on the real $L$-axis.* | **proved** (locked degree-5 $E$ and the degree-3 family); proof = three exact identities + ten explicit polynomials in $t=-z_L$ whose coefficients are all positive |
| The stability region is **strictly larger** than the half-plane: the locus leaves the origin to the right at fourth order, $\mathrm{Re}\,s=\tfrac{\rho_4(x)}{24(A-D)}\theta^4+\dots>0$ | proved (same identities); the lane's "ρ = 0.12 at $z_L=-10,z_N=+20$" is this |
| Complex $z_L$: locked $E$ sum-stable for $|\arg(-z_L)|\le74.88°$ (lane certificate), fails from $78.95°$ at $|z_L|\approx3.9$ | lane; my sweep agrees (78°: $+5\cdot10^{-6}$, 79°: $-2\cdot10^{-6}$ at $|z_L|=4.25$) |
| Complex $z_L$: degree-3 family sum-stable for the **whole** closed left half-plane | lane certificate to $88.8°$; numerical to $90°$ (mine: $+8\cdot10^{-18}$ at $90°$ for $e=-1/32$) — proof not yet written |
| **Theorem D″** — the cubic denominators admitting a strictly accurate order-4 realisation form the line $E_\lambda=\lambda Q_{2,2}+(1-\lambda)Q_{1,3}$ through the Padé(2,2) and Padé(1,3) denominators; all numerators are affine in $\lambda$ in closed form; rHEM$_2(E_\lambda)$ is **sum-stable iff $\lambda\le\tfrac12$**, A-stable in $L$ for every $\lambda<1$ with $|E|^2-|P|^2 = \big(\tfrac{1-\lambda}{24}\big)^2y^6$ exactly | proved (iff: sufficiency by the certificate, necessity by the $\theta=0$ root) |
| **Recommended degree-3 set**: $\lambda=\tfrac14$ ($e=-1/32$): all coefficients rational, transient fit $9.9\times10^{-3}$ (best on the line; lane's point $1.19\times10^{-2}$) | computed |
| **Feasibility lemma** — $E$ of degree $d$ admits a strictly accurate HEM$_k$ realisation iff the Taylor coefficients of $E(x)e^x$ of orders $d,\dots,k+2$ vanish; affine family of dimension $2d-k-3$; contains the Padé denominators $Q_{m,d}$, $k+2-d\le m\le d-1$; minimal degree $\lceil(k+3)/2\rceil$; for odd $k$ the minimal denominator is unique = subdiagonal Padé | exact for $k=1,2,3$, $d\le8$ (left-null-space computation); general $k$ conjectured from the structure |
| HEM$_3$ (order 5) has a **unique cubic** denominator, $E=Q_{2,3}=1-\tfrac35x+\tfrac3{20}x^2-\tfrac1{60}x^3$ (L-stable Padé), numerators exact rational (§5) | computed exactly |
| Enright's $k=2$ A-stability in closed form: $\mathrm{Re}(s_1+s_2)=\tfrac13(15+10\cos\theta-\cos^2\theta)$, $\ \mathrm{Re}\,s_1\,\mathrm{Re}\,s_2\,|s_1+\bar s_2|^2=\tfrac89(1-\cos\theta)^3(3-\cos\theta)$ | proved (the $x=0$ case of Theorem D′) |

Withdrawn: "the stability region equals $\{\mathrm{Re}(z_L+z_N)\le0\}$" (it contains it); "verified for complex $z_L$ to $85°$" for the locked $E$ (true only to $\approx79°$; my earlier grid $|x|\in\{1,10,100\}$ straddled the critical band $|z_L|\in[3,5]$); "Theorem E(ii)" as stated in Part III.

Novelty, reworded as the lane suggests: *sum-stability is automatic for an A-stable method applied without splitting; what is new is that the rHEM$_2$ split into an exponential part in $L$ and an implicit Hermite part in $N$ loses nothing on the real $L$-axis, and for the cubic family on the whole $L$ half-plane — a property no exponential multistep method (explicit in $N$) can have, and which the standard IMEX splittings (SBDF, ARK) do not have.*

---

## 1. Setting

Test problem $u'=\lambda_Lu+\lambda_Nu$, $N(u)=\lambda_Nu$, $\dot N=\lambda_N(\lambda_L+\lambda_N)u$; $x=z_L=h\lambda_L$, $z_N=h\lambda_N$, $s=z_L+z_N$ (the step times the eigenvalue of the unsplit problem). The two-step member

$$E(x)u_{n+1}-z_N\,EW_1(x)u_{n+1}-z_Ns\,EW_d(x)u_{n+1}=P(x)u_n+z_N\,EW_0(x)u_n+z_N\,EW_m(x)u_{n-1}$$

has characteristic polynomial $\chi(\zeta)=a\zeta^2+b\zeta+c$,
$a=E-z_NEW_1-z_NsEW_d$, $b=-(P+z_NEW_0)$, $c=-z_NEW_m$, $z_N=s-x$.

Notation (all polynomials in $x$, real for real $x$): $M:=-EW_d$, $A:=E+xEW_1$, $D:=xEW_m$, $S:=EW_1+EW_0+EW_m$.

Three exact identities from strict accuracy (verified in exact rational arithmetic, `exact_hem.py`):

- (I0) exactness on $u=1$: $E-P+xS=0$, i.e. $P=E+xS$.
- (I1) exactness on $u=t$: $E-S+x(EW_1-EW_m+EW_d)=0$, i.e. $S+xM=A-D$.
- (I4) residual on $u=t^4$: $\rho_4(x):=E-EW_1(4-x)-EW_d(12-4x)-EW_m(-4-x)=-x\,EW_\omega(x)$, $EW_\omega$ the embedded-estimator numerator ($\rho_4(0)=0$ is the order-4-at-zero condition).

Also $P$ is the degree-$(d-1)$ Taylor truncation of $E(x)e^x$ (exact for the locked $E$; see §5).

## 2. Three lemmas

**Lemma 1 (boundary locus).** $\zeta=e^{i\theta}$ is a root of $\chi$ iff $s$ solves
$$\alpha s^2+\beta s+\gamma=0,\quad \alpha=-EW_d\zeta^2,\ \ \beta=xEW_d\zeta^2-EW_1\zeta^2-EW_0\zeta-EW_m,\ \ \gamma=(\zeta-1)\big[(E+xEW_1)\zeta-xEW_m\big].$$
*Proof.* Substitute $z_N=s-x$ in $\chi$ and collect powers of $s$; the constant term is $E\zeta^2-P\zeta+x(EW_1\zeta^2+EW_0\zeta+EW_m)$, which (I0) factors as stated. $\square$

So $s=0$ is on the locus at $\theta=0$ for every $x$ (the tangency point $z_N=-z_L$); the other root at $\theta=0$ is $s_2^{(0)}=(A-D)/M$ by (I1).

**Lemma 2 (Routh–Hurwitz for complex quadratics, in root form).** For $p^2+bp+c$ with roots $p_1,p_2$ and $b=b_1+ib_2$, $c=c_1+ic_2$:
$$b_1^2c_1+b_1b_2c_2-c_2^2=\mathrm{Re}(-p_1)\,\mathrm{Re}(-p_2)\,|p_1+\bar p_2|^2,\qquad b_1=-\mathrm{Re}(p_1+p_2).$$
*Proof.* Write $p_k=-u_k+iv_k$; then $b_1=u_1+u_2$, $b_2=-(v_1+v_2)$, $c_1=u_1u_2-v_1v_2$, $c_2=-(u_1v_2+u_2v_1)$, and expanding gives $u_1u_2[(u_1+u_2)^2+(v_1-v_2)^2]$. $\square$
Hence both roots lie in $\mathrm{Re}\,p<0$ iff $b_1>0$ and the left side is $>0$.

Apply it to $p=-s$ with $b=-\beta/\alpha$, $c=\gamma/\alpha$. On the unit circle $\bar\zeta=1/\zeta=:w$, so
$$b=x+\frac{EW_1+EW_0w+EW_mw^2}{M}=:\frac{B}{M},\qquad c=\frac{(1-w)\,(A-Dw)}{M}=:\frac{C}{M}.$$
With $c_\theta=\cos\theta$, $\sigma=\sin\theta$: $B_1=xM+EW_1+EW_0c_\theta+EW_m(2c_\theta^2-1)$, $B_2=-\sigma(EW_0+2c_\theta EW_m)$, $C_1=(1-c_\theta)[A-D(1+2c_\theta)]$, $C_2=\sigma(A+D-2Dc_\theta)$.

**Lemma 3 (the two locus functions are polynomials in $\cos\theta$).**
$$\mathrm{Re}(s_1+s_2)=\frac{B_1(c_\theta,x)}{M(x)},\qquad M^3\,\mathrm{Re}\,s_1\,\mathrm{Re}\,s_2\,|s_1+\bar s_2|^2=G:=B_1^2C_1+B_1B_2C_2-MC_2^2=(1-c_\theta)^2\,K(c_\theta,x),$$
where $K=k_0(x)+k_1(x)c_\theta+k_2(x)c_\theta^2$ is **quadratic** in $c_\theta$, and
$$K(1,x)=\frac{\rho_4(x)\,(A-D)^2}{6}=-\frac{x\,EW_\omega(x)\,(A-D)^2}{6},\qquad K(c,0)=\frac{(1-c)(3-c)}{576}.$$
*Proof.* $\sigma^2=1-c_\theta^2$ removes $\sigma$; $(1-c_\theta)\mid C_1$ and $(1-c_\theta^2)\mid B_2C_2,\,C_2^2$ give the first factor $(1-c_\theta)$; exact division (`c12`) shows the quotient $H$ is cubic in $c_\theta$ and vanishes identically at $c_\theta=1$ (remainder $0$ as a polynomial in $x$), which is the order-4 property: on the principal branch $\zeta=e^s(1+C_4s^4+\dots)$ with real $C_4$, so $\mathrm{Re}\,s=-C_4\theta^4+O(\theta^6)$ on the locus and $G=O(\theta^4)=O((1-c_\theta)^2)$. The closed form of $K(1,x)$ follows from $G\approx\mathrm{Re}\,s_1\cdot(A-D)^3$ near $\theta=0$ (Lemma 2 with $s_2\to(A-D)/M$) and $C_4=-\rho_4/(24(A-D))$ (first-order perturbation of $\chi(e^s,s)=e^s\sum_{k\ge4}s^k\rho_k/k!$ with $\partial_\zeta\chi(1,0)=A-D$); it is also verified as an exact polynomial identity. $\square$

The interpretation is worth stating in the paper: **the direction in which the sum-stability boundary leaves the tangency point is set by the stiff error constant $\rho_4(x)=-xEW_\omega(x)$ — the same quantity the embedded estimator measures.** $EW_\omega>0$ on $x<0$ means the boundary bends into $\mathrm{Re}\,s>0$: the region contains the half-plane strictly (this is the lane's "ρ = 0.12 at $z_L=-10$, $z_N=+20$"). At $x=0$, $\rho_4=0$ and the contact is of sixth order (Enright).

## 3. Theorem D′ and its proof

**Theorem D′.** Let $E$ be the locked degree-5 denominator, or $E_\lambda$ of §4 with $\lambda\le\tfrac12$. For every real $x=z_L\le0$ and every $s$ with $\mathrm{Re}\,s\le0$, both roots of $\chi$ satisfy $|\zeta|\le1$; $|\zeta|=1$ only for $s=0$, where the roots are $\zeta=1$ (simple) and $\zeta=D/A\in[0,1)$.

*Proof.* Write $t=-x\ge0$.

(i) *No root escapes to infinity.* $a(s)=Ms^2-(EW_1+xM)s+A$ with $M,\ EW_1+xM,\ A>0$ (table below), so both zeros of $a$ have positive real part (sum and product positive); $a\ne0$ on $\mathrm{Re}\,s\le0$ and the roots $\zeta_{1,2}(s)$ are continuous there. As $s\to-\infty$ along the real axis, $-b/a=EW_0/(Ms)+\dots\to0$ and $c/a=-EW_m/(Ms)+\dots\to0$: both roots tend to $0$.

(ii) *The locus stays in $\mathrm{Re}\,s\ge0$.* Fix $\theta\in(0,2\pi)$. By Lemma 3, $\mathrm{Re}(s_1+s_2)=B_1/M$, and $B_1$ is concave in $c_\theta$ ($EW_m<0$), so $B_1\ge\min\{B_1(1,x),B_1(-1,x)\}=\min\{A-D,\ xM+EW_1-EW_0+EW_m\}>0$. By Lemma 3 again, $M^3\,\mathrm{Re}\,s_1\mathrm{Re}\,s_2|s_1+\bar s_2|^2=(1-c_\theta)^2K$, and on $[-1,1]$ the Bernstein form $K=K(-1)\big(\tfrac{1-c}{2}\big)^2+2(k_0-k_2)\tfrac{1-c}{2}\tfrac{1+c}{2}+K(1)\big(\tfrac{1+c}{2}\big)^2$ has coefficients $K(-1,x)>0$, $k_0-k_2>0$, $K(1,x)=-xEW_\omega(A-D)^2/6\ge0$ (zero only at $x=0$, where $K(c,0)=(1-c)(3-c)/576>0$ for $c<1$). Hence $K>0$ for $c_\theta<1$, so $\mathrm{Re}\,s_1\mathrm{Re}\,s_2>0$ and (with the positive sum) $\mathrm{Re}\,s_1,\mathrm{Re}\,s_2>0$. At $\theta=0$ the roots are $s=0$ and $s=(A-D)/M>0$.

(iii) *Count.* On the connected set $\Omega=\{\mathrm{Re}\,s<0\}$ the number of roots with $|\zeta|>1$ is locally constant (no root crosses the circle by (ii), none escapes by (i)), hence constant, hence $0$ by the limit in (i). On $\partial\Omega$ continuity gives $|\zeta|\le1$, and (ii) excludes $|\zeta|=1$ except at $s=0$. At $s=0$: $\chi=A\zeta^2-(P-xEW_0)\zeta+xEW_m$, roots $1$ and $D/A$, and $0\le D<A$ (table). $\square$

**The ten polynomials** (locked $E$; every coefficient positive, so each is $>0$ for all $t\ge0$ — no Sturm sequence needed):

| | $p(-t)$ |
|---|---|
| $M$ | $0.125+0.0291418t+0.00492965t^2+0.00047864t^3$ |
| $EW_1+xM$ | $0.604167+0.0856335t+0.0166431t^2+0.00142745t^3$ |
| $A$ | $1+0.0964433t+0.0217675t^2+0.00165407t^3$ |
| $-EW_m$ | $0.0208333+0.00214661t+0.000243553t^2$ |
| $A-D=B_1(1,x)$ | $1+0.07561t+0.0196209t^2+0.00141052t^3$ |
| $B_1(-1,x)$ | $0.166667+0.0913638t+0.0131783t^2+0.00144439t^3$ |
| $EW_\omega$ | $0.115858+0.0155231t+0.00193149t^2$ |
| $K(-1,x)$ | $0.0138889+0.0168561t+0.008488t^2+0.00258231t^3+5.69\cdot10^{-4}t^4+9.13\cdot10^{-5}t^5+1.12\cdot10^{-5}t^6+9.93\cdot10^{-7}t^7+6.11\cdot10^{-8}t^8+1.98\cdot10^{-9}t^9$ |
| $k_0-k_2$ | $0.00347222+0.0191303t+0.00703057t^2+0.00204048t^3+3.97\cdot10^{-4}t^4+6.01\cdot10^{-5}t^5+6.96\cdot10^{-6}t^6+5.91\cdot10^{-7}t^7+3.64\cdot10^{-8}t^8+1.08\cdot10^{-9}t^9$ |
| $D/x=EW_m\le0$ | (same as $-EW_m$) |

Exact rational coefficients: `c15_certificates.pkl`; the printed values are rounded. Note $A=E+xEW_1$ is only cubic: the $x^4,x^5$ terms cancel because $(EW_1)_4=-e_5$ and $(EW_1)_3=-e_4$ — the top coefficients of $EW_1$ are forced by (I0)/(I1), which is the stiff-decay structure $EW_1/E\sim1/x$.

To the lane's remark "the analytic proof isn't reachable from the identities alone — the sign of the rest depends on $E$": agreed, and the rest is exactly these ten univariate polynomials. The identities do all the work in $\theta$ (two trigonometric degrees of freedom reduced to a quadratic in $\cos\theta$ and a tangency factor divided out exactly); what remains in $E$ is a sign pattern one reads off.

**Corollary (Enright 1974, $k=2$).** At $x=0$: $\mathrm{Re}(s_1+s_2)=\tfrac13(15+10c-c^2)>0$ and $\mathrm{Re}\,s_1\mathrm{Re}\,s_2|s_1+\bar s_2|^2=\tfrac89(1-c)^3(3-c)>0$ for $c=\cos\theta<1$: A-stability of Enright's second-derivative two-step formula in two lines, with sixth-order contact at the origin.

## 4. Theorem D″: the degree-3 family in closed form

**Lemma 4.** A cubic $E$ admits a strictly accurate order-4 realisation (pattern $(2,2,1,0,1)$) iff $[E(D)t^3](1)=[E(D)t^4](1)=0$, i.e. $e_0+3e_1+6e_2+6e_3=0$ and $e_0+4e_1+12e_2+24e_3=0$. With $e_0=1$ and $e:=e_3$:
$$E_e(x)=\underbrace{1-\tfrac x2+\tfrac{x^2}{12}}_{Q_{2,2}}+e\,x(x^2-4x+6)=\lambda Q_{2,2}+(1-\lambda)Q_{1,3},\quad\lambda=1+24e,\quad Q_{1,3}=1-\tfrac34x+\tfrac14x^2-\tfrac1{24}x^3.$$
The line also contains $Q_{2,3}$ ($e=-1/60$, $\lambda=3/5$). The numerators are affine in $e$:
$$P=1+(\tfrac12+6e)x+(\tfrac1{12}+2e)x^2,\quad EW_1=\tfrac{29}{48}-(\tfrac1{12}-4e)x-ex^2,\quad EW_0=\tfrac5{12}+(\tfrac1{12}+2e)x,\quad EW_m=-\tfrac1{48},\quad EW_d=-\tfrac18-ex,\quad EW_\omega=\tfrac1{12}-2e.$$
(Exact: `c16`; the lane's $E_{\rm deg3}$ is $e=-0.0327613$, $\lambda=0.214$, and its 16-digit coefficients satisfy the two conditions to $4\cdot10^{-15}$ — it was found on this line numerically.)

**Theorem D″.** For $E_e$: (a) $P/E$ is A-stable in $x$ for every $e<0$, with $|E(iy)|^2-|P(iy)|^2=e^2y^6$ exactly, all poles in $\mathrm{Re}\,x>0$ (Hurwitz: $(\tfrac12-6e)(\tfrac1{12}-4e)>-e$), and $P/E\sim2/x$ as $x\to-\infty$; (b) rHEM$_2(E_e)$ is **sum-stable on the real $z_L$-axis iff $e\le-\tfrac1{48}$ ($\lambda\le\tfrac12$)**.
*Proof.* (a) Direct: $E-P=-x+ex^2(x-6)>0$ and $E+P=2+\tfrac{x^2}6+ex(x^2-2x+12)>0$ for $x<0,e<0$; the $y^6$ identity by expansion; the maximum principle finishes. (b) *Sufficiency:* with $e=-\tfrac1{48}-u$, $u\ge0$, the ten polynomials of §3 become
$M=\tfrac18+(\tfrac1{48}+u)t$, $EW_1+xM=\tfrac{29}{48}+(\tfrac1{24}+4u)t$, $A=1+(\tfrac1{48}+6u)t$, $-EW_m=\tfrac1{48}$, $A-D=1+6ut$, $B_1(-1)=\tfrac16+(\tfrac1{12}+2u)t$, $EW_\omega=\tfrac18+2u$,
$K(-1)=\tfrac1{72}+(\tfrac{25}{1728}+\tfrac5{12}u)t+(\tfrac7{1728}+\tfrac{19}{72}u+4u^2)t^2+(\tfrac1{6912}+\tfrac1{36}u+\tfrac{13}{12}u^2+12u^3)t^3$,
$k_0-k_2=\tfrac1{288}+(\tfrac{17}{864}+\tfrac{17}{48}u)t+(\tfrac1{576}+\tfrac{13}{48}u+4u^2)t^2+(\tfrac1{96}u+\tfrac{11}{12}u^2+12u^3)t^3$ —
all coefficients non-negative for $u\ge0$, so Theorem D′'s proof applies verbatim. *Necessity:* for $e>-\tfrac1{48}$, $A-D=1-(\tfrac18+6e)t$ becomes negative for $t>1/(\tfrac18+6e)$, so the $\theta=0$ locus root $s_2=(A-D)/M$ is a point of the boundary locus with $\mathrm{Re}\,s<0$; the method is not sum-stable there (numerically, $|\zeta|$ reaches $25$ at $e=-1/60$). $\square$

So $Q_{2,3}$ itself ($\lambda=0.6$) is *not* admissible, $Q_{1,3}$ is, and the lane's point and the fit optimum are inside.

**Recommended point: $e=-\tfrac1{32}$ ($\lambda=\tfrac14$).** Transient fit $\sup_{[-2000,0]}|P/E-e^x|=9.87\times10^{-3}$ — the minimum on the line (scan step $10^{-4}$: optimum $e=-0.0313$) and better than the lane's $1.19\times10^{-2}$; poles $2.886$, $1.890\pm2.741i$; sum-stable by the certificate ($u=1/96$); complex sweep clean to $90°$ ($+8\cdot10^{-18}$). **All coefficients are small rationals:**
$$E=1-\tfrac{11}{16}x+\tfrac5{24}x^2-\tfrac1{32}x^3,\quad P=1+\tfrac5{16}x+\tfrac1{48}x^2,\quad EW_1=\tfrac{29}{48}-\tfrac5{24}x+\tfrac1{32}x^2,\quad EW_0=\tfrac5{12}+\tfrac1{48}x,\quad EW_m=-\tfrac1{48},\quad EW_d=-\tfrac18+\tfrac1{32}x,\quad EW_\omega=\tfrac7{48}.$$
This is the set I would lock for the degree-3 hot-bump run (`hem_coefficients.deg3_family(-1/32)`); the lane's point is equally certified if they prefer to keep it.

With the lane's three advantages (3 solves, exact A-stability in $L$, full-half-plane sum-stability) the cubic is now the better-founded choice unless the hot bump says otherwise.

## 5. Feasibility lemma (which denominators admit a strictly accurate realisation)

The strict-accuracy system $\mathcal A\,\mathbf n=\mathbf b(E)$ has $\mathbf b$ *linear* in $E$, so the feasible $E$ form the affine subspace $\{E:\ Y^{\!\top}\mathbf b(E)=0\}$, $Y$ = left null space of $\mathcal A$ (independent of $E$). Computed exactly (`c14`) for the stiff-decay pattern ($P,EW_1$: $d-1$; $EW_0,EW_d$: $d-2$; history nodes: $d-3$):

| method | $d=2$ | $d=3$ | $d=4$ | $d=5$ | $d=6$ | $d=7$ |
|---|---|---|---|---|---|---|
| HEM$_1$ (order 3) | unique: $E=Q_{1,2}$ | 2-dim | all | all | all | all |
| HEM$_2$ (order 4) | impossible | line (§4) | 3-dim, $[E(D)t^4](1)=0$ | all (numerators unique for **every** degree-5 $E$) | all, numerators not unique | all |
| HEM$_3$ (order 5) | impossible | unique: $E=Q_{2,3}$ | 2-dim | 4-dim | all | all, not unique |

In every case the conditions are exactly $[E(D)t^j](1)=0$ for $j=d,\dots,k+2$, where $[E(D)t^j](1)=\sum_ie_i\,j!/(j-i)!$. Since $\sum_j\tfrac{\lambda^j}{j!}[E(D)t^j](1)=E(\lambda)e^\lambda$, this says: **$E$ is feasible iff $E(x)e^x$ has no Taylor terms of orders $d,\dots,k+2$**, i.e. iff its degree-$(d-1)$ truncation $P$ satisfies $P/E=e^x+O(x^{k+3})$ — and that $P$ is the scheme's $P$ (verified: the locked $P$ is the degree-4 truncation of $Ee^x$). Dimension $2d-k-3$; minimal degree $\lceil(k+3)/2\rceil$. The Padé denominators are feasible points because $Q_{m,n}(\lambda)e^\lambda=P_{m,n}(\lambda)+O(\lambda^{m+n+1})$ gives $[Q_{m,n}(D)t^j](1)=0$ for $m+1\le j\le m+n$ (verified exactly for $m\le5,n\le6$); so $Q_{m,d}\in$ family iff $k+2-d\le m\le d-1$. For odd $k$ at minimal degree the family is a point: HEM$_1\to Q_{1,2}$, HEM$_3\to Q_{2,3}$, both L-stable subdiagonal Padé denominators.

HEM$_3$ with $E=Q_{2,3}$, exact numerators (pattern $(2,2,1,0,0,1)$): $P=1+\tfrac25x+\tfrac1{20}x^2$, $EW_1=\tfrac{307}{540}-\tfrac3{20}x+\tfrac1{60}x^2$, $EW_0=\tfrac{19}{40}+\tfrac1{20}x$, $EW_{-1}=-\tfrac1{20}$, $EW_{-2}=\tfrac7{1080}$, $EW_d=-\tfrac{19}{180}+\tfrac1{60}x$ ($x=0$ weights = Enright $k=3$). Its stability has not been analysed; it closes the "minimal degree for HEM$_3$" item: **3**, not 7 — the lane's finding, now with the explicit $E$.

The general-$k$ statement is verified for $k\le3$, $d\le8$; the mechanism (top-power coefficients of the $t^j$ identities leave no free numerator coefficient below level $d-3$) suggests it holds for all $k$, but I have not written that proof.

## 6. Complex $z_L$

Lemma 2 holds for complex coefficients, and Lemma 1 holds for complex $x$, so the complex case is again "$\mathrm{Re}\,b>0$ and $Q>0$ for all $\theta$"; what is lost is the reduction to $\cos\theta$ (the even/odd symmetry needs real $x$) and the exact $(1-c)^2$ factor (the contact is still fourth order, $\mathrm{Re}\,s=-\mathrm{Re}\,C_4\,\theta^4+\mathrm{Im}\,C_5\,\theta^5+\dots$, but no longer a polynomial factor in $\cos\theta$). For the lane's $89.9°$ computation this reduction should still help: divide $Q(\theta)$ by $\theta^4$ analytically (the quotient is a trigonometric polynomial of lower degree with no tangency zero), and the positivity certificate no longer has to resolve a zero of order four.

Numbers (mine, consistent with the lane's certificates): locked $E$ — sum-stable for $|\arg(-z_L)|\le78°$ at every $|z_L|$ tested, violated from $79°$ with the minimum at $|z_L|\approx4.25$ ($\mathrm{Re}\,s=-2.4\cdot10^{-6}$), $-1.2\cdot10^{-4}$ at $80°$, $-0.14$ at $85°$, $-1.17$ at $90°$; cubic family ($e=-1/32$ and the lane's point) — no violation to $90°$. The locked $E$ keeps A($88.8°$) in $x$ alone; it is the *interaction* with $z_N$ that fails beyond $79°$. For the heat-conduction $L$ (real spectrum to the accuracy of the $\kappa'$ term) Theorem D′ is the relevant statement; for any extension of $L$ to convective terms, the cubic family is the one with the property.

## 7. Replies to the rest of the review

Accepted and to be applied in the next revision of the scheme document and Part III:

- **Theorem B, one sign convention.** Define the *defect of the $m$-th slow-manifold term* $\delta_m:=$ (computed) $-$ (exact) $=\dfrac{\omega^{(m)}(1)}{4!}\,\dfrac{h^{4-m}N^{(4)}}{\lambda^{m+1}}$, from $N-p=N^{(4)}\omega/4!$ and $u_{n+1}\to-\sum_mhp^{(m)}(1)/x^{m+1}$. HEM$_2$: $\omega_3=(s+1)s(s-1)^2$, $\omega_3(1)=\omega_3'(1)=0$, $\omega_3''(1)=4$ ⇒ $\delta_0=\delta_1=0$, $\delta_2=h^2N^{(4)}/(6\lambda^3)$. EAM4: $\omega_4=(s+2)(s+1)s(s-1)$, $\omega_4'(1)=6$ ⇒ $\delta_1=h^3N^{(4)}/(4\lambda^2)$. Everything else in Theorems B/C is stated in terms of $\delta_m$; the "$p'(1)-h\dot N=-\tfrac14h^4N^{(4)}$" form is dropped.
- 71.68 vs 75: the lane's decomposition ($+1.8\%$ from $O(1/|x|)$, $-6.1\%$ from the $O(h)$ Peano-centre shift) replaces my one-line explanation.
- "One power of $\varepsilon$ smaller in both partitions" → in the stiff-$N$ partition the comparison methods are unstable; the statement is only for the stiff-$L$ partition.
- EAM4 real stability interval $(-3,0)$.
- Positioning: "Krylov grows with stiffness" → "polynomial Krylov grows like $\sqrt{h\|L\|}$; rational Krylov removes the growth, at the price of solves — which is what the partial-fraction preconditioner is". Ostermann–Roche → order reduction only; the inexact-Jacobian/W-method reference is Steihaug–Wolfbrandt.
- Solvability: c8 supports "the exponential part buys at most $2.5\times$ accuracy and no order"; the solvability sentence is removed until a Newton–Krylov run at $|x|\sim10^3$ with iteration counts exists (that is the multigrid-preconditioner run below).
- Theorem E(ii) withdrawn; Theorem E(i) now reads "for every degree-5 $E$".
- Theorem F: cite Enright p. 326 and uniqueness, not Table 1.

Not changed: Theorem C constants ($\tfrac16,\tfrac14$, $7/180$ asymptotic vs $7/90$ bound), the nine c9 ratios, Props. 4 and 8, the Thenery Manikantan–Schütz weights, the Brenner–Crouzeix–Thomée definition — all confirmed.

## 8. On the launches

- **Multigrid preconditioner runs (1.1 + 0.17 GPU-h): yes.** The flat 2–5 CG iterations against Jacobi's 4→82 is the $\sqrt{\Delta t/\Delta t_{\rm par}}$ prediction; the split comparator with the same preconditioner is the right control. Please record per step: CG iterations per factor solve, operator applications, and wall time with and without the deterministic flag, so the 25–40% estimate becomes a number and the solvability sentence (§7) can be written from it.
- **Tolerance ladder (33 runs, ~3 GPU-h): yes**, as approved. The laptop calibration (estimate overstates stiff-mode error $10\times$ up to $2\cdot10^8\times$) is the $|x|^3/35$ mechanism of F5; since the estimator cannot see the rational-fit error ($10^{-4}$ for degree 5, $10^{-2}$ for degree 3), I expect the ladder to move few acceptances, which would put the strong-heater first order upstream of the solve — the ladder is still the way to close that.
- Your message ended at "One more launch condition:" — the condition itself did not come through; send it and I will answer.
- Hot bump with the cubic: use $e=-1/32$ (§4) unless the lane prefers its own point; both are certified. Switching costs nothing — the coefficients are in `hem_coefficients.deg3_family`.

## 9. Files

`exact_hem.py` (exact numerators, polynomial tools), `c11_sumstab_setup.py` (locus/amplification roots), `c12_sumstab_exact.py` (bivariate $G,H,K$), `c13_sumstab_univariate.py` (sign/Sturm provers), `c14_deg3_exact.py` (feasible affine families), `c15_sumstab_proof.py` (the full certificate, both denominators), `c16_deg3_family.py` (the cubic line, closed forms, scan), `c15_certificates.pkl`, `c14_E{3,4,5}_exact.pkl`, `c17_HEM3_Q23.pkl`. `hem_coefficients.py` gains `deg3_family(e)` and `E_DEG3_RATIONAL`.
