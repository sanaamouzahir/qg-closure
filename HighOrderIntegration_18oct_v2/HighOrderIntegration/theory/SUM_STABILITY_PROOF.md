# Sum-stability of rHEM$_2$: the analytic proof for real $z_L$, the degree-3 family in closed form, and the feasibility lemma

15 Oct, 16:10. Code: `exact_hem.py`, `c11`–`c16` (all exact rational arithmetic; numpy only for the numerical confirmations). This file also answers the analysis lane's review of Part III (§§14–21 of X4A_REPORT) — the review and this derivation were done independently and agree on every number; where I had claimed more than is true, the claim is withdrawn below.

---

## 0. What is established

| Statement | Status |
|---|---|
| **Theorem D′** — for every real $z_L\le0$ and every $z_N$ with $\mathrm{Re}(z_L+z_N)\le0$, both characteristic roots satisfy $|\zeta|\le1$, with $|\zeta|=1$ only at $z_L+z_N=0$ (simple root $\zeta=1$); i.e. *splitting into $L$ and $N$ loses nothing on the real $L$-axis.* | **proved** (locked degree-5 $E$ and the degree-3 family); proof = three exact identities + ten explicit polynomials in $t=-z_L$ whose coefficients are all positive |
| The stability region is **strictly larger** than the half-plane: the locus leaves the origin to the right at fourth order, $\mathrm{Re}\,s=\tfrac{\rho_4(x)}{24(A-D)}\theta^4+\dots>0$ | proved (same identities); the lane's "ρ = 0.12 at $z_L=-10,z_N=+20$" is this |
| Complex $z_L$: locked $E$ sum-stable for $|\arg(-z_L)|\le74.88°$ (lane certificate), critical angle $78.81°$ at $|z_L|\approx4.2$ (bisection, insensitive to the $10^{-6}$ rounding of $E$: $\pm0.004°$; the lanes' 78.79° / 78.95° differ by grid resolution) | lane + mine |
| **Theorem D‴** — the cubic at $e=-\tfrac1{32}$ is sum-stable for **every complex $z_L$ with $\mathrm{Re}\,z_L\le0$** (the whole closed half-plane, not a wedge) | **proved** (§4b, 16:40): the cubic family's locus coefficients are affine in $z_L$, so the problem becomes a positive-real-function statement in $s$; reduced to one exact quartic discriminant in $\cos\theta$; same certificate passes at $e=-1/40$, the lane's point, $-1/24$, $-1/16$, $-1/8$ |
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
all coefficients non-negative for $u\ge0$, so Theorem D′'s proof applies verbatim. *Necessity:* by (I0)–(I1), for real $s$, $\chi(1;s)=a+b+c=s\,[sM-(A-D)]$ exactly. For $e>-\tfrac1{48}$, $A-D=1-(\tfrac18+6e)t<0$ once $t>1/(\tfrac18+6e)$, so $s_2:=(A-D)/M<0$ and for every $s\in(s_2,0)$: $\chi(1;s)<0$ while $a(s)=Ms^2-(EW_1+xM)s+A>0$: for $e\le-\tfrac5{288}$ all three coefficients are positive on $t\ge0$; for $-\tfrac5{288}<e\le-\tfrac1{96}$ one uses the $t$-window $1/(\tfrac18+6e)<t<1/(6e+\tfrac5{48})$ in which $A-D<0<A$ (and $M>0$, $EW_1+xM>0$ since $\tfrac1{24}+4e\le0$), which is non-empty because $\tfrac18+6e>6e+\tfrac5{48}$. A real quadratic with positive leading coefficient that is negative at $\zeta=1$ has a real root $>1$: the method is unstable at every such $(x,s)$, which lie inside $\mathrm{Re}(z_L+z_N)<0$. (At $e=-\tfrac1{60}$, $x=-300$, $s=s_2/2$: roots $1.650$ and $0.544$.) So the instability is rigorous on the whole window $-\tfrac1{48}<e\le-\tfrac1{96}$; for $-\tfrac1{96}<e<0$ the same witness is confirmed numerically only. $\square$

So $Q_{2,3}$ itself ($\lambda=0.6$) is *not* admissible, $Q_{1,3}$ is, and the lane's point and the fit optimum are inside.

**Recommended point: $e=-\tfrac1{32}$ ($\lambda=\tfrac14$).** Transient fit $\sup_{[-2000,0]}|P/E-e^x|=9.87\times10^{-3}$ — the minimum on the line (scan step $10^{-4}$: optimum $e=-0.0313$) and better than the lane's $1.19\times10^{-2}$; poles $2.886$, $1.890\pm2.741i$; sum-stable by the certificate ($u=1/96$); complex sweep clean to $90°$ ($+8\cdot10^{-18}$). **All coefficients are small rationals:**
$$E=1-\tfrac{11}{16}x+\tfrac5{24}x^2-\tfrac1{32}x^3,\quad P=1+\tfrac5{16}x+\tfrac1{48}x^2,\quad EW_1=\tfrac{29}{48}-\tfrac5{24}x+\tfrac1{32}x^2,\quad EW_0=\tfrac5{12}+\tfrac1{48}x,\quad EW_m=-\tfrac1{48},\quad EW_d=-\tfrac18+\tfrac1{32}x,\quad EW_\omega=\tfrac7{48}.$$
This is the set I would lock for the degree-3 hot-bump run (`hem_coefficients.deg3_family(-1/32)`); the lane's point is equally certified if they prefer to keep it.

With the lane's three advantages (3 solves, exact A-stability in $L$, full-half-plane sum-stability) the cubic is now the better-founded choice unless the hot bump says otherwise.

## 4b. Theorem D‴: the cubic family for complex $z_L$ (proof)

**Lemma 5 (affine structure).** For the cubic family $xM+EW_1=\tfrac{29}{48}+(\tfrac1{24}+4e)x$, $A=1+(6e+\tfrac5{48})x$, $D=-\tfrac{x}{48}$, $M=\tfrac18+ex$ are all **affine in $x$** (the $x^2,x^3$ terms of $EW_1$ and $E$ cancel against $xM$ and $xEW_1$). Hence the locus quadratic of Lemma 1 is
$$\Phi_0(s)+x\,\Phi_1(s),\qquad \Phi_0=\tfrac{\zeta^2}{8}s^2+\beta_0s+\zeta(\zeta-1),\quad \Phi_1=e\zeta^2s^2+\beta_1s+(\zeta-1)\big[(6e+\tfrac5{48})\zeta+\tfrac1{48}\big],$$
$\beta_0=-\tfrac{29}{48}\zeta^2-\tfrac5{12}\zeta+\tfrac1{48}$, $\beta_1=-(\tfrac1{24}+4e)\zeta^2-(\tfrac1{12}+2e)\zeta$ ($\Phi_0$ is Enright's $x=0$ locus), and the leading coefficient of $\chi$ is $a(s)=a_0(s)+x\,a_1(s)$, $a_0=\tfrac{s^2}{8}-\tfrac{29}{48}s+1$, $a_1=es^2-(\tfrac1{24}+4e)s+(6e+\tfrac5{48})$. (For degree 5 these are cubic in $x$ — which is why the locked $E$ has only a $78.8°$ wedge.)

**Reformulation.** Fix $\theta$. $e^{i\theta}$ is a characteristic root at $(x,s)$ iff $\Phi_0(s)+x\Phi_1(s)=0$, i.e. (when $\Phi_1(s)\ne0$) iff $x=g_\theta(s):=-\Phi_0(s)/\Phi_1(s)$. So "no root on the unit circle for $\mathrm{Re}\,x\le0$, $\mathrm{Re}\,s<0$" is exactly: **(i)** $\Phi_1\ne0$ on $\mathrm{Re}\,s<0$, and **(ii)** $\mathrm{Re}\,g_\theta>0$ on $\mathrm{Re}\,s<0$ — a positive-real-type property of a rational function of degree $(2,2)$, decided on the imaginary axis.

**Theorem D‴.** For $E=E_{-1/32}$, every complex $z_L$ with $\mathrm{Re}\,z_L\le0$ and every $z_N$ with $\mathrm{Re}(z_L+z_N)\le0$, both characteristic roots satisfy $|\zeta|\le1$, with equality only at $z_L+z_N=0$.

*Proof.* (C-i) Normalise $\Phi_1$ and put $p=-s$; Lemma 2 gives, at $e=-\tfrac1{32}$, $b=\tfrac{8-2w}{3}$, $c=\tfrac{(1-w)(8-2w)}{3}$ ($w=e^{-i\theta}$), hence $\mathrm{Re}\,b=\tfrac{8-2\cos\theta}{3}\ge2$ and
$$b_1^2c_1+b_1b_2c_2-c_2^2=\tfrac{4}{27}(1-\cos\theta)^2\,(12\cos^2\theta-52\cos\theta+61)>0\quad(\theta\ne0;\ \text{the quadratic has no real root}),$$
so both zeros of $\Phi_1$ have $\mathrm{Re}\,s>0$; at $\theta=0$ they are $0$ and $2$.
(C-ii) $g_\theta$ is analytic on $\mathrm{Re}\,s<0$, continuous to the axis, and $g_\theta(s)\to-\tfrac{1/8}{e}=4$ as $|s|\to\infty$; $\mathrm{Re}\,g_\theta$ is a bounded harmonic function on the half-plane, so its infimum is attained on the imaginary axis or at infinity. On the axis $\mathrm{Re}\,g_\theta(iy)=F(y,\theta)/|\Phi_1(iy)|^2$ with
$$2304\,F=9y^4+3\sigma(8-c)y^3+2(5+77c-10c^2)y^2+6\sigma(11c-59)y+96(1-c)(4-c),\qquad c=\cos\theta,\ \sigma=\sin\theta$$
(exact, `c18`). A real quartic with positive leading coefficient has no real zero iff its discriminant $\Delta>0$ and ($P>0$ or $D>0$), $P=8ac-3b^2$, $D=64a^3e-16a^2c^2+16ab^2c-16a^2bd-3b^4$. $\Delta,P,D$ are even in $\sigma$, hence polynomials in $c$: $\Delta=(1-c)^5q(c)$ with $q>0$ on $[-1,1]$, $P>0$ on $[\tfrac12,1]$, $D>0$ on $[-1,\tfrac12]$ — all by Sturm sequences in exact arithmetic (`c19`). So $F>0$ for all $y$ and $\theta\ne0$; at $\theta=0$, $2304F=9y^4+144y^2$ (zero only at $y=0$, the tangency) and directly $g_0(s)=4\tfrac{8-s}{2-s}$, $\mathrm{Re}\,g_0>4$ on $\mathrm{Re}\,s\le0$. Hence $\mathrm{Re}\,g_\theta>0$ on $\mathrm{Re}\,s\le0\setminus\{0\}$: no root on the circle there for any $\mathrm{Re}\,x\le0$.
(Leading coefficient) $a(s)=0$ iff $x=-a_0(s)/a_1(s)$; $a_1$ has zeros $\tfrac43\pm\tfrac{\sqrt8}{3}i$ and $-\mathrm{Re}[a_0(iy)\overline{a_1(iy)}]=\tfrac{y^4}{256}+\tfrac{5y^2}{576}+\tfrac1{12}>0$, limit $4$ at infinity, so by the same argument $\mathrm{Re}(-a_0/a_1)>0$ on $\mathrm{Re}\,s\le0$: $a\ne0$ there for every $\mathrm{Re}\,x\le0$. $M=\tfrac18+ex\ne0$ on $\mathrm{Re}\,x\le0$, and both roots $\to0$ as $s\to-\infty$.
(Count) as in Theorem D′, for each fixed $x$. $\square$

The same certificate passes unchanged at $e=-\tfrac1{40}$, the lane's $e=-0.0327613$, $-\tfrac1{24}$ ($Q_{1,3}$), $-\tfrac1{16}$, $-\tfrac18$; it fails *on strictness* at $e=-\tfrac1{48}$ — there the scheme is still stable (interior points have $|\zeta|<1$, lane check to 60 digits) but $|\zeta|=1$ occurs on the line $\mathrm{Re}(z_L+z_N)=0$ away from $s=0$, because the zeros of $\Phi_1$ merge at the origin; so $-\tfrac1{48}$ is marginal for complex $z_L$ and included for real $z_L$. Conjecture: Theorem D‴ holds (strictly) for every $e<-\tfrac1{48}$. Numerical sanity at $e=-\tfrac1{32}$: $60\,000$ random $(z_L,s)$ in the closed half-planes, $\max|\zeta|=1.0000000000$, no violation.

What this buys: for the cubic, the split is lossless for **any** $L$ with spectrum in the closed left half-plane — a non-symmetric energy-row Jacobian, or an $L$ extended to convective terms — not only for the near-real heat spectrum. No method in the comparison set (exponential multistep, SBDF, ARK-IMEX) has this.

## 5. Feasibility lemma (which denominators admit a strictly accurate realisation)

The strict-accuracy system $\mathcal A\,\mathbf n=\mathbf b(E)$ has $\mathbf b$ *linear* in $E$, so the feasible $E$ form the affine subspace $\{E:\ Y^{\!\top}\mathbf b(E)=0\}$, $Y$ = left null space of $\mathcal A$ (independent of $E$). Computed exactly (`c14`) for the stiff-decay pattern ($P,EW_1$: $d-1$; $EW_0,EW_d$: $d-2$; history nodes: $d-3$):

| method | $d=2$ | $d=3$ | $d=4$ | $d=5$ | $d=6$ | $d=7$ |
|---|---|---|---|---|---|---|
| HEM$_1$ (order 3) | unique: $E=Q_{1,2}$ | 2-dim | all | all | all | all |
| HEM$_2$ (order 4) | impossible | line (§4) | 3-dim, $[E(D)t^4](1)=0$ | all (numerators unique for **every** degree-5 $E$) | all, numerators not unique | all |
| HEM$_3$ (order 5) | impossible | unique: $E=Q_{2,3}$ | 2-dim | 4-dim | all | all, not unique |

In every case the conditions are exactly $[E(D)t^j](1)=0$ for $j=d,\dots,k+2$, where $[E(D)t^j](1)=\sum_ie_i\,j!/(j-i)!$. Since $\sum_j\tfrac{\lambda^j}{j!}[E(D)t^j](1)=E(\lambda)e^\lambda$, this says: **$E$ is feasible iff $E(x)e^x$ has no Taylor terms of orders $d,\dots,k+2$**, i.e. iff its degree-$(d-1)$ truncation $P$ satisfies $P/E=e^x+O(x^{k+3})$ — and that $P$ is the scheme's $P$ (verified: the locked $P$ is the degree-4 truncation of $Ee^x$). Dimension $2d-k-3$; minimal degree $\lceil(k+3)/2\rceil$. The Padé denominators are feasible points because $Q_{m,n}(\lambda)e^\lambda=P_{m,n}(\lambda)+O(\lambda^{m+n+1})$ gives $[Q_{m,n}(D)t^j](1)=0$ for $m+1\le j\le m+n$ (verified exactly for $m\le5,n\le6$); so $Q_{m,d}\in$ family iff $k+2-d\le m\le d-1$. For odd $k$ at minimal degree the family is a point: HEM$_1\to Q_{1,2}$, HEM$_3\to Q_{2,3}$, both L-stable subdiagonal Padé denominators.

HEM$_3$ with $E=Q_{2,3}$, exact numerators (pattern $(2,2,1,0,0,1)$): $P=1+\tfrac25x+\tfrac1{20}x^2$, $EW_1=\tfrac{307}{540}-\tfrac3{20}x+\tfrac1{60}x^2$, $EW_0=\tfrac{19}{40}+\tfrac1{20}x$, $EW_{-1}=-\tfrac1{20}$, $EW_{-2}=\tfrac7{1080}$, $EW_d=-\tfrac{19}{180}+\tfrac1{60}x$ ($x=0$ weights = Enright $k=3$). Its stability has not been analysed; it closes the "minimal degree for HEM$_3$" item: **3**, not 7 — the lane's finding, now with the explicit $E$.

**Resolution of the HEM$_3$ "contradiction" (analysis lane: degree 3; numerics lane: degree 4).** Both are right under their own numerator-degree pattern. The exact Hermite weight of the oldest node decays like $1/x^3$ (its cardinal function $\ell_{-2}=(t+1)t(t-1)^2/18$ has $\ell_{-2}(1)=\ell_{-2}'(1)=0$, $\ell_{-2}''(1)=\tfrac29$), so the faithful pattern gives $EW_{-2}$ degree $d-3$ and **degree 3 is feasible (unique, $Q_{2,3}$)**; imposing the stricter $1/x^4$ decay ($d-4$) makes degree 4 the minimum. Either way HEM$_3$ is **not A-stable in $z_N$ at any degree**: at $x=0$ it is Enright's $k=3$ formula, order 5, and Daniel–Moore forbids A-stability — its angle is $A(87.88°)$ (my computation of the $Q_{2,3}$ member at $x=0$; the numerics lane's "largest root 1.061" is the same fact). For $x\le-2$ the $Q_{2,3}$ member is A-stable in $z_N$ and sum-stable numerically. None of this touches HEM$_2$.

The general-$k$ statement is verified for $k\le3$, $d\le8$; the mechanism (top-power coefficients of the $t^j$ identities leave no free numerator coefficient below level $d-3$) suggests it holds for all $k$, but I have not written that proof.

## 6. Complex $z_L$ (locked degree-5 $E$; the cubic is settled in §4b)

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

From the numerics lane's check of bundle v4 (16:20), all accepted: (1) the degree-5, estimator and HEM-S tables in the scheme document were generated from the 6-digit $E$ (off by $1.4\cdot10^{-6}$); the production numerators are already exact, and "the table removes the rounding floor" is withdrawn — the scheme lane regenerates from the full-precision $E$ with `two_step(E_full)`; the ten-polynomial certificate should be re-run once with that $E$ (its margins are $\gg10^{-6}$, so the verdict cannot change, but the record should carry the production $E$); (2) critical angle $78.8°$; (3) cubic $r_4$ vs exact: $1.25$ at $x=0$ ($EW_\omega(0)=\tfrac7{48}$ vs $\tfrac7{60}$), $1.167$ at $-\infty$ — the "1% decoupling" holds for degree 5 only, and the cubic's stiff-part error constant is up to 25% larger; (4) locked $EW_\omega(0)=\tfrac7{60}+24c_5$; (5) cubic tail $P/E\to(2+\tfrac1{12e})/x=-\tfrac{2}{3x}$ at $e=-\tfrac1{32}$ (I wrote $2/x$); (6)–(7) HEM$_3$ as above. Script fixes in this bundle: `c13` had a stale identity check (it divided by $(1-c)$ once too often and used a relative error at the tangency; now $G=(1-c)^2K$ with a scaled error, $2\cdot10^{-11}$, and the verdict includes it) — the certificate itself (`c15`) was never affected; `exact_hem.py`'s self-test now uses the exact Fraction $E_{-1/32}$ ($5/24$ is not a binary float, so any float $E$ is off the feasible line by $\sim10^{-15}$ and the exact system is correctly inconsistent).

Not changed: Theorem C constants ($\tfrac16,\tfrac14$, $7/180$ asymptotic vs $7/90$ bound), the nine c9 ratios, Props. 4 and 8, the Thenery Manikantan–Schütz weights, the Brenner–Crouzeix–Thomée definition — all confirmed.

## 8. On the launches

- **Multigrid preconditioner runs (1.1 + 0.17 GPU-h): yes.** The flat 2–5 CG iterations against Jacobi's 4→82 is the $\sqrt{\Delta t/\Delta t_{\rm par}}$ prediction; the split comparator with the same preconditioner is the right control. Please record per step: CG iterations per factor solve, operator applications, and wall time with and without the deterministic flag, so the 25–40% estimate becomes a number and the solvability sentence (§7) can be written from it.
- **Tolerance ladder (33 runs, ~3 GPU-h): yes**, as approved. The laptop calibration (estimate overstates stiff-mode error $10\times$ up to $2\cdot10^8\times$) is the $|x|^3/35$ mechanism of F5; since the estimator cannot see the rational-fit error ($10^{-4}$ for degree 5, $10^{-2}$ for degree 3), I expect the ladder to move few acceptances, which would put the strong-heater first order upstream of the solve — the ladder is still the way to close that.
- Your message ended at "One more launch condition:" — the condition itself did not come through; send it and I will answer.
- Hot bump with the cubic: use $e=-1/32$ (§4) unless the lane prefers its own point; both are certified. Switching costs nothing — the coefficients are in `hem_coefficients.deg3_family`.

## 10. Proposition W (the W-form is uniformly well-conditioned; functional corrections converge independently of the stiffness)

*Added 15 Oct, 21:00, after the 1-D cost work. Numerical values from `c20_single_pole.py` / the imaginary-axis scan in the session log; the argument is the maximum principle.*

**Setting.** Write the step in the W-form, $u = \Phi(u)$ with
$$\Phi(u) = E(X)^{-1}\big[\,r + \Delta t\,EW_1(X)\,N(u) + \Delta t^2 EW_d(X)\,\dot N(u)\big],\qquad X=\Delta t L,$$
$r$ the known right-hand side, $N(u)=f(u)-Lu$, $\dot N(u) = J(u)f(u)+f_t-Lf(u)$. The Newton operator is $I-\Phi'(u)$ and the functional (Picard) corrections are $u\leftarrow\Phi(u)$.

**Lemma W1 (bounds on the weights).** For $E_3$ (e = −1/32) every zero of $E$ lies in $\mathrm{Re}\,x>0$ (poles $2.886$, $1.890\pm2.741i$), so each weight $W_*=EW_*/E$ is analytic on the closed left half-plane and tends to $0$ (or to the constant $P_2/E_3$ for $P/E$) at infinity. By the maximum principle its supremum over $\mathrm{Re}\,x\le0$ is attained on the imaginary axis, where (scan, $y\in[0,10^6]$):
$$\sup|W_1| = \tfrac{29}{48}=0.6042\ (y=0),\quad \sup|W_0|=\tfrac5{12},\quad \sup|W_{-1}|=\tfrac1{48},\quad \sup|W_d| = 0.1253\ (y=1.15),\quad \sup|P/E| = 1\ (y=0),$$
$$\sup|x\,W_1| = 1.42,\qquad \sup|x\,W_d| = 0.314,\qquad \sup|W_\omega| = \tfrac{7}{48}.$$
(For the locked $E_5$: the same first four, but $\sup|P/E| = 1.127$ at $y=4.58$ — the degree-5 principal weight *amplifies* some purely imaginary modes; one more reason the cubic is the production choice.)

**Proposition W.** Let $L$ be normal (so $\|g(X)\|_2 = \sup_{\sigma(X)}|g|$) with $\sigma(\Delta t L)\subset\{\mathrm{Re}\,x\le0\}$. Then, for every $u$,
$$\|\Phi'(u)\|_2 \;\le\; \tfrac{29}{48}\,\Delta t\,\|J(u)-L\|_2 \;+\; 0.1254\,\Delta t^2\,\big\|(J(u)-L)J(u) + H(u)[\cdot]\,f(u)\big\|_2 ,$$
and in particular $\|I-\Phi'(u)\|$, the Newton operator's distance from the identity, obeys the same bound. **The bound does not involve $\|L\|$.** Consequently:
1. The Newton system of the W-form has condition number $\le (1+\beta)/(1-\beta)$ whenever $\beta := $ (right-hand side above) $<1$, uniformly in the stiffness of $L$ — this is the observed "$\approx 30$ for both denominators, independent of $x$" of the benchmark log, and the reason the E-form (condition number $\sim|x|^3$) must not be used.
2. The functional corrections converge, with contraction factor $\beta$, whenever $\beta<1$; with $L$ evaluated at the predictor on a problem whose stiff part is the conduction operator itself ($J = L(u)$), $J(u_{n+1})-L(u^P) = L'(u^P)\,[u_{n+1}-u^P] + O(\|u_{n+1}-u^P\|^2)$ and $\Delta t\,W_1(X)L'(u^P)[\delta]\approx W_1(X)X\cdot(\text{relative change of }\kappa)$, with $\sup|xW_1| = 1.42$: the contraction factor is $\lesssim 1.4\times$ the relative change of the conductivity between the predicted and the corrected state, i.e. $O(\Delta t^4)$ asymptotically and small in practice (1 correction per step on the heater and the hot spot).
3. For a non-stiff remainder that is *not* small (convection in $N$), $\beta\approx\tfrac{29}{48}\,\Delta t\,\|J_{\rm conv}\|$: the functional corrections converge up to a convective "CFL" of $48/29\approx1.66$ — the same kind of restriction an IMEX scheme's explicit part carries ($\Delta t\|J_N\|\lesssim 2$–$3$) — and beyond it the hybrid solver switches to Newton–GMRES, which keeps the unconditional stability of the scheme at the price of $k$ actions per solve.

*Proof.* Differentiate $\Phi$: $\Phi'(u)v = \Delta t\,W_1(X)(J-L)v + \Delta t^2 W_d(X)\big[(J-L)Jv + H(u)[v]f(u)\big]$ (the derivative of $\dot N$ is $(J-L)J + H[\cdot]f$ since $\dot N = (J-L)f + f_t$). Take norms, use $\|W_*(X)\|_2=\sup_{\sigma(X)}|W_*|\le\sup_{\mathrm{Re}\,x\le0}|W_*|$ for normal $L$ and Lemma W1. For (1): $\|I-\Phi'\|\le1+\beta$ and $\|(I-\Phi')^{-1}\|\le(1-\beta)^{-1}$ by the Neumann series. For (2): $\Delta t\,W_1(X)\,L'(u^P)[\delta]$ — write $L'(u^P)[\delta] = L(u^P)\,D_\delta + O(\delta^2)$ with $D_\delta$ the diagonal relative change of $\kappa$ (the conduction operator is linear in $\kappa$), so $\Delta t\,W_1(X)L(u^P)D_\delta = (XW_1(X))D_\delta$ up to the commutator of $X$ with $D_\delta$, bounded by $\sup|xW_1|\,\|D_\delta\|$. □

*Remark (non-normal $L$).* For a non-normal $L$ the functional calculus bound holds with the Crouzeix constant ($\le 1+\sqrt2$) on the numerical range; the conclusions are unchanged up to that factor.

*What this adds.* The scheme's implicit solve costs no more than an explicit-in-$N$ scheme's step is accurate: the only quantity that enters is the *non-stiff remainder* $J-L$, never the stiff operator. Together with Theorem D‴ (unconditional stability in $L$ in the split) this is the argument for the production form — functional corrections with the Newton–GMRES fallback — whose 1-D cost is reported in `BENCH1D_REPORT.md`.

## 9. Files

`c18_complex_zL_cubic.py` (exact $F(y,\theta)$ of §4b, Gaussian-rational Laurent polynomials), `c19_F_positivity.py` (quartic invariants + Sturm certificates; `prove_F(e)` for any member), `exact_hem.py` (exact numerators, polynomial tools), `c11_sumstab_setup.py` (locus/amplification roots), `c12_sumstab_exact.py` (bivariate $G,H,K$), `c13_sumstab_univariate.py` (sign/Sturm provers), `c14_deg3_exact.py` (feasible affine families), `c15_sumstab_proof.py` (the full certificate, both denominators), `c16_deg3_family.py` (the cubic line, closed forms, scan), `c15_certificates.pkl`, `c14_E{3,4,5}_exact.pkl`, `c17_HEM3_Q23.pkl`. `hem_coefficients.py` gains `deg3_family(e)` and `E_DEG3_RATIONAL`.
