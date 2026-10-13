# L1 — Continuous positivity limiter: laptop replay probe

**Version 1.1 — 2026-10-12, 18:55 EDT** (version 1 of 16:10, launched by Sanaa, with the renamed references and the changelog only; no replay, arm or rule changed). Laptop only; replays of saved steps; no 3D run, no cost reported; nothing in the running studies (E31, later E33) changes. Any change of $f$ that comes out of this is tried on the final set-up only, after E33's T1 diagnostics are in — and then with every reference and comparator recomputed on the same $f$.

## 0. Why

The blast 64³ ($\Delta x=1/64$) fails at step 12 of its 1× march, and the weak heater 128³ ($\Delta x=1/128$) at step 122 (20×) and step 198 (10×), by the same mechanism: the positivity limiter is a hard per-face switch (a face whose reconstructed state has $\rho\le0$ or $p\le0$ falls back to first-order reconstruction), the Newton iterates cross that switch on a few dozen faces (blast: 3648 → 3696 limited faces; weak heater: 14 328 ↔ 14 376), so $G(u)$ is discontinuous between iterates and the residual cycles with period 2 at a floor set by the size of the flux jump (0.30‖G⁰‖, 2.05e-2‖G⁰‖, 0.43‖G⁰‖). No solver setting moves it (FD ε, kept-space reset, $\tau_{in}$, chord frozen or rebuilt, floor rules). Freezing the mask inside the step breaks the cycle (blast completes 399/399) but makes the accepted step solve a slightly different problem (true-$f$ residual off by up to 2 %). A continuous limiter makes $f$ differentiable, so Newton and the FD products see one function.

## 1. Step 0 — the limiter as coded (one page, before anything else)

From the code, not from memory: which reconstructed variables are tested (ρ, p, both sides of the face?), on which reconstruction (characteristic primitives after the WENO/linear step?), the exact test ($\le0$, or a threshold), the fallback (first-order = cell values on both sides?), and whether there is a second, pressure-only mask. This page is the reference the continuous version must reduce to.

## 2. The continuous limiter (one change to $f$)

- Per face, a dimensionless positivity margin of the high-order reconstruction relative to the adjacent cell values,
$$m=\min\!\Big(\frac{\rho^L_h}{\rho_L},\ \frac{\rho^R_h}{\rho_R},\ \frac{p^L_h}{p_L},\ \frac{p^R_h}{p_R}\Big),$$
adapted to whatever variables Step 0 shows the hard limiter tests.
- A blend weight $\theta=S(m/\delta)$ with $S$ a smooth step clamped to $[0,1]$: $C^2$ "smootherstep" $S(\xi)=6\xi^5-15\xi^4+10\xi^3$ (primary), $C^1$ $S(\xi)=3\xi^2-2\xi^3$ (secondary); $\delta\in\{0.05,\,0.1,\,0.2\}$.
- Face state $q_{\rm face}=\theta\,q_h+(1-\theta)\,q_1$ on the reconstructed variables, with $q_1$ the first-order (cell) state.
- Properties (the justification): $\theta=0$ for $m\le0$, so wherever the hard limiter fires the face is first order exactly as before; $\theta=1$ for $m\ge\delta$, so faces with a comfortable margin are untouched; for $0<m<\delta$ the blend is convex between two states that are both positive, so $\rho$ and $p$ stay positive; $S\in C^2$ makes $f$ a $C^2$ function of $u$, so the FD products $[f(u+\varepsilon v)-f(u)]/\varepsilon$ are consistent (additive to $O(\varepsilon)$) across former switch points. The price: faces with $0<m<\delta$ are mildly limited where the hard limiter was not — a change of $f$, hence of every scheme's solution.

## 3. Replays (saved histories, one step each)

| replay | $\Delta t$ | what the hard limiter does there |
|---|---|---|
| blast 64³, 1× ($4.33\times10^{-3}$), step 12 | $\Delta t_{\rm RK3}$ | 48 faces newly limited at the iterate; cycle 1, 0.3024, 0.3042, … |
| weak heater 128³, 20× ($4.62\times10^{-4}$), step 122 | $20\,\Delta t_{\rm RK3}$ | 48 faces alternate; floor $2.05\times10^{-2}$‖G⁰‖ |
| weak heater 128³, 10× ($2.31\times10^{-4}$), step 198 | $10\,\Delta t_{\rm RK3}$ | 48 faces released at pass 1, then stable; floor 0.43‖G⁰‖ |

Arms per replay, one change each from the base step (Table 1 of E31): base (must reproduce the recorded cycle bit for bit); frozen mask (must reproduce O2-34 / E.14: blast accepted at pass 4, 0.57 % unfrozen check); continuous limiter, $C^2$, $\delta$ = 0.05 / 0.1 / 0.2; continuous limiter, $C^1$, $\delta$ = 0.1.

## 4. What is recorded, per arm

- Pass history: $\|G_k\|/\|G^0\|$, $d_k$, contraction ratio, inner iterations, the clause that ends the step; passes to acceptance.
- The continuous analogue of the mask: number of faces with $\theta<1$ and $\sum(1-\theta)$ per $f$ call; the number of faces with $\theta=0$ (should equal the hard limiter's count where $m\le0$).
- Identity far from the threshold: on the same state, faces with $m\ge\delta$ give the hard-limiter flux to round-off.
- FD-product consistency across the former switch (fdacc2 protocol): one-sided product error against the 4th-order central reference along two kept directions and one random direction; and the chord's pass-to-pass contraction on the replay.
- One-step accuracy of the changed $f$: from the same history, RK3 at $\Delta t_{\rm RK3}/4$ over one $\Delta t$ with the hard limiter and with the continuous limiter; their difference relative to the scheme's one-step error estimate $e_{\rm est}$ (must be ≤ 10 % of it for the change to count as "within the step error"); as information, the same two RK3 runs continued to the window end on the weak heater (the reference shift).
- The accepted state's true residual under the hard-limiter $f$ (the analogue of the "unfrozen check").

## 5. Deliverable and reading rule

One table per replay (arms × the quantities above) and one line of recommendation ($\delta$, $S$). A continuous limiter is a candidate for the final set-up if, on all three replays: the step is accepted by E1 with a monotone residual; the FD products are consistent to the random-direction level; the one-step $f$ change is ≤ 10 % of $e_{\rm est}$; the $\theta=0$ count equals the hard limiter's. Costs are not reported (replay harness, laptop). Nothing posted outside the project; the chronology page untouched.

---

## Changelog

| version | date, time (EDT) | change |
|---|---|---|
| 1 | 2026-10-12, 16:10 | first text; launched by Sanaa the same afternoon |
| 1.1 | 2026-10-12, 18:55 | "E32" → "E33" (the name E32 is retired; E33 carries T1); changelog added; nothing else changed |
