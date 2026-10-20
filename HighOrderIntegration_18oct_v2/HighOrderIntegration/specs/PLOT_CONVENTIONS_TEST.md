# Plot conventions for the test campaign (T0–T7, M = 128 … 4096)

Status: agreed 18 Oct 2026 (Sanaa + Claude); sample figures approved on mock data (F-S on the real coefficients) before the code was written. These rules bind `benchmark/compare.py` and the figure scripts the agents
write. A figure that breaks a rule is not a deliverable. The four figure types are F-S (stability regions), F-M (cost vs
resolution), F-E (cost vs error), F-D (step size vs stiffness).

## 0. Rules common to every figure

- Schemes shown: SANAA-5 (`SANAA5-ML`, the flagship, the only SANAA version on any figure) and the competitors of
  order ≥ 3: `ARK3`, `ARK3-NI`, `ETDRK4`, `EXPRB43`, `ROS3P`, `SDIRK3`, `BDF4`, and `SSPRK3` as the explicit reference.
  Second-order schemes (`SBDF2`, `CNAB2`, `BDF2`) and the exact-component twin `rHEM3` appear in the tables only.
- One fixed hue per scheme, identical on every figure; twelve distinct hues (blue, orange, purple, green, pink, brown,
  cyan, red, olive, dark grey, gold, grey), never shades of one hue. SANAA is the thick blue line (`lw 2.6`), everything
  else `lw 1.4`. Solid lines; no markers, no crosses, no leader lines, no direct labels; identity by legend only.
- Line style carries one meaning only: solid = the quantity is set by accuracy; dashed = set by stability (the scheme's
  coarsest stable step already beats the target). A point at the ladder cap $T/4$ is solid (the cap is neither; the
  caption states the cap). Nothing else is dashed, except the half-plane edge and SANAA's boundary on F-S.
- A legend lists only the schemes present in that panel. An isolated point (one $M$ only) is drawn as a short
  horizontal tick of width ±12 % in $M$, same line style — never a marker.
- Axis labels, legends, titles: mathematical symbols only, LaTeX-rendered. No English words on the figure, no
  "ours/theirs", no verdict words (pass/fail/better/limited). Scheme names in the legend are the registry names.
  Each subplot title is the equation of the setting (and $M$), e.g. $u_t=(\kappa_0u^3u_x)_x+S\,g(x)(1-e^{-t/\tau}),\;M=512$.
- Every axis in the quantity's own units: $\Delta t$ in the problem's time units, $C$ in counted $f$-equivalents, error as
  the relative $L^2$ error at $T$. No normalisation by $\Delta t_{\exp}$ anywhere; the explicit limit appears only as a
  thin grey reference line on F-D.
- Cost appears in both currencies, same layout, two figures: `cost` (solve = 5 $f$, 1-D MAC price) and `cost1d`
  (solve = 1 $f$). The currency is printed on the $y$-axis label as $C_{5}$ or $C_{1}$. Wall time (banded solver, one
  run, one core) is a third figure with the same layout, $y$-label $t_{\mathrm{wall}}\,[\mathrm{s}]$, appendix only.
- Log axes everywhere except $\mathrm{Re}\,z_N$, $\mathrm{Im}\,z_N$ (linear). $M$ on a $\log_2$ axis with ticks 128 … 4096.
- Ramp start for every scheme, start-up cost included (protocols.py). The steady-state view (start removed) is a table,
  not a figure.
- One CSV per figure beside it (`results/figures/<name>.csv`) with every plotted number and its source row paths; a
  figure without its CSV is not a deliverable. File names: `F-S_<group>.png`, `F-M_<family>_<setting>_<currency>.png`,
  `F-E_<label>.png`, `F-D_<family>.png`.
- Fonts: the deck's (IBM Plex Sans for words in captions, Computer Modern for math); figure width 7.0 in (one column)
  or 14 in (grid), 300 dpi, PNG + PDF.

## 1. F-S — stability regions on the split test equation

- Test equation: $u'=\lambda_L u+\lambda_N u$, $z_L=h\lambda_L$, $z_N=h\lambda_N$, scheme told that $L=\lambda_L$,
  $N(u)=\lambda_N u$. Computed from the coefficients (no runs): characteristic polynomial of the recurrence, stable where
  $\max_i|\zeta_i|\le1$ (strict for the interior). For SANAA-5 the polynomial is the one in `theory/stability_scan_hem3.py`.
- Layout: a grid, one column per $z_L\in\{-1,\,-10,\,-100,\,-10^{3}\}$ (real), one row per scheme, SANAA first. Each panel
  shows that scheme's stable set in the $z_N$ plane filled in the scheme's hue (alpha 0.35); the unsplit problem's edge
  $\mathrm{Re}(z_L+z_N)=0$ as a thin dashed black line in every panel; SANAA's boundary as a dashed blue line in every
  competitor panel.
- Window per column: $\mathrm{Re}\,z_N\in[-2|z_L|,\,2|z_L|]$, $\mathrm{Im}\,z_N\in[-4|z_L|,\,4|z_L|]$ (wider on the
  imaginary side, for the acoustic damping), ticks in absolute $z_N$ (not divided by $|z_L|$). Grid 401 × 802 points.
  Axis labels $\mathrm{Re}\,z_N$, $\mathrm{Im}\,z_N$. The boundary $\max_i|\zeta_i|=1$ is also drawn as a thin solid
  contour in the scheme's hue (the fill alone hides thin islands).
- ARK3-NI coincides with ARK3 on this test equation (the split is exact, so Newton on $L$ changes nothing); it is not a
  row of F-S, and the caption says so.
- Both signs of $\mathrm{Re}\,z_N$ are scanned (the remainder may be anti-damping); the stable set is drawn as computed, so
  an island inside the half-plane or stability outside it shows as such.
- Companion table (`F-S_table.md`): for each scheme and $z_L$, the largest $|z_N|$ on the negative real axis and on the
  imaginary axis that is stable, and the $A(\alpha)$ angle of $P/E$ (or of the implicit part) in $z_L$.
- Every competitor is drawn as implemented in `integrators/competitors` (ARK3 linearly implicit, ARK3-NI with Newton on
  the full $L$, ROS3P with the full Jacobian, exponential schemes with exact $\varphi$).

## 2. F-M — cost at fixed error vs resolution

- $x$: $M$ ($\log_2$), $M\in\{128,256,512,1024,2048,4096\}$ for F1, F2, F5; $\{128,\dots,1024\}$ for F3, F4, F6.
- $y$: $C_{5}$ (or $C_{1}$, $t_{\mathrm{wall}}$) at the target error, read from each scheme's own ladder by log–log
  interpolation (`cost.cost_at`). One panel per target $\|e\|\in\{10^{-3},10^{-6},10^{-8}\}$, three panels side by side,
  shared $y$-range. One line per scheme; dashed segments where the point is stability-limited.
- A scheme that never reaches the target at some $M$ has no point there and its line is interrupted (no extrapolation,
  no annotation). EXPRB43 stops at $M=512$ on F5 only (dense Jacobian, global coupling); elsewhere both exponential schemes run the full ladder (decision 19 Oct).
- One figure per physics setting (the T0 nine, the T1 interpolation points, T5); title = equation of the setting.
- Companion: `F-M_<...>.csv` with $(M,\ \mathrm{scheme},\ C,\ \mathrm{how},\ N_t)$ and the slope of $\log C$ vs
  $\log M$ per scheme (fitted over the available $M$).

## 3. F-E — cost vs error (work–precision)

- $x$: relative $L^2$ error at $T$ (log, decreasing to the right is NOT used — standard orientation, error increases to
  the right). $y$: $C_{5}$ (or $C_{1}$, $t_{\mathrm{wall}}$) (log). One line per scheme, points are the ladder
  $N_t=4\cdot2^k$, joined, no markers. Each curve runs exactly as far as that scheme's ladder: its coarse end is its
  largest stable step, its fine end the error floor $10^{-9}$ or $N_t=2^{15}$.
- One figure per (setting, $M$); all schemes on it; SANAA-5 alone for ours (no exact-component twin, no other SANAA
  version). Title = equation and $M$.
- Main-text selection: each T0 setting at $M=128$ and at the largest $M$ run; the rest in the appendix set.
- Reference-floor band: a light grey horizontal band is NOT drawn (the reference is Radau at $10^{-12}$; the floor is
  stated in the caption, not on the figure).
- Companion: the rows themselves (`results/rows/<group>/`), plus `F-E_<label>.csv` listing the plotted (err, C) pairs.

## 4. F-D — step size vs stiffness

- Stiffness number of a (setting, $M$): $\sigma=\max_t 4\kappa_{\max}(t)/\Delta x^{2}$, the largest diffusion eigenvalue
  magnitude over the run, measured from the Radau reference (units 1/time). Justification: for the 2nd-order conduction
  stencil the eigenvalues of $L$ lie in $[-4\kappa_{\max}/\Delta x^2,\,0]$ (Gershgorin on the tridiagonal rows).
- Four panels, same $x$ ($\sigma$, log) and shared $y$ (log):
  (a) $y=\Delta t_{\max}$ — the largest stable step per scheme (`protocols.stability_limit`, bisection; a point at the
      ladder cap $T/4$ is drawn at $T/4$). One point per (setting, $M$); points of one scheme joined across $M$ within a
      setting (thin line), so each setting gives a short curve. Thin grey reference line $\Delta t=C_{\mathrm{RK3}}/\sigma$
      (the explicit limit, $C_{\mathrm{RK3}}\approx2.51$) — the only reference line allowed.
  (b)–(d) $y=\Delta t(\|e\|)$ for $\|e\|\in\{10^{-3},10^{-6},10^{-8}\}$ — the step each scheme needs for the target,
      from its ladder by log–log interpolation. Same points and joining rule. Schemes at the cap $T/4$ overlap in (a);
      the companion table resolves them.
- Reading (for the caption, not the figure): where a scheme's (a) lies below its (b)–(d), stability binds at that
  target; the vertical distance is what it pays. No shading or arrows on the figure.
- Settings on F-D: every conduction setting of T0–T3 (F1, F2, F5) at every $M$; Burgers settings excluded (their limit
  is convective, not $\sigma$).
- Companion: `F-D_<family>.csv` with $(\mathrm{setting},\,M,\,\sigma,\,\mathrm{scheme},\,\Delta t_{\max},\,\mathrm{capped},\,\Delta t_{10^{-3}},\,\Delta t_{10^{-6}},\,\Delta t_{10^{-8}})$.

## 5. Tables that accompany the four figures

- Cost at target error per (setting, $M$, scheme) in both currencies, with `*` for stability-limited (existing
  `compare.table`).
- Steady-state cost (start removed), same layout.
- Observed order per (scheme, setting, $M$) from the three finest stable ladder points.
- Largest stable step and $\sigma$ per (setting, $M$).
- Every table cell traces to a row file; the table generator prints the group path in its header.
