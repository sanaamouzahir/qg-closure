# L-A2 — Acoustic laptop follow-on: amendments to L-A1, the per-mode inverse in marches, the boosted product in 3D, and the clean-up rule

**Version 1.1 — 2026-10-12, 18:55 EDT** (version 1 of 18:20 with the renamed references and the changelog only; nothing else changed). Laptop only. Launch when the current laptop runs (L1, L-A1) have reported and their artefacts are cleaned up per §0. Nothing here touches E31/E33/E34 or any cluster run. No 128³ cell is launched from this spec; §5 says what would justify one later.

## 0. Clean-up rule before launch

- Delete: superseded and quarantined cells older than the current spec version, intermediate Arnoldi bases, duplicate copies of the 16³/32³ states, FD-probe scratch arrays, any `.npz` of a failed replay whose record is in the ledger. Keep: every result file referenced by a report table, every log, every reference state, the κ-scaled states (one copy each), the stall-replay histories used by L1 (blast step 12, weak heater steps 122 and 198).
- Before deleting anything, write the list of what will be deleted into the report and keep it; the never-delete rule for anything referenced by a table stands.
- Free disk and RAM are reported before and after.

## 1. What L-A5 established and what it changes (the premises of L-A1, amended)

- **Not confirmed in 1D:** the heat-weight-mismatch mechanism (weights at $x=0$ vs $x_k$). Heat alone never broke the product: at rest it beats heat-only by 2.5–7× in GCRO count even at $|x_k|/|B_k|=15.7$.
- **Supported in 1D:** the Doppler mechanism. The product fails only with heat *and flow*; its worst modes sit where the dispersive symbol $s_6(\theta)$ peaks ($\theta\approx0.62\pi$), i.e. $|B|\in[4,6)$ at CFL 2 and $[8,\infty)$ at CFL 4–8; boosting $B_P$ to the local velocity removes them (max |λ| 34.7 → 5.2; GCRO on white noise 100 → 46 at Mach 0.3, CFL 4).
- **Corrections to the premises:** the stiffness ratio $|x_k|/|B_k|$ at CFL 2 is ≈ 8 on all three grids ($\kappa_0/\Delta x=6.4$ for each); Taylor–Green's κ varies 1.10× at $t_0$, not 27×; the 27× rule applies to the heaters, which never reach acoustic CFL 1 at their ceilings — so the κ-variation weakness of the per-mode inverse is not a Taylor–Green problem.
- **Caution carried from 3D and from E28:** at 16³ the boosted product was tried once at CFL 8 (E29 D6) and did not rescue the solve, and E28 T8 found that the boosted heat-consistent product has a defect of its own under a *velocity gradient* with stiff heat (the ripple probe: dense min Re −0.69 at CFL 16 vs symbol +0.10). Uniform-flow 1D cannot see that defect; Taylor–Green has zero mean velocity and local Mach 0.35, i.e. it is all gradient. So in 3D the two candidates may fail for different reasons, and L-A1 must separate them.

**L-A1 amendments (apply before its Arnoldi runs start):**
- Two hypotheses, each with its prediction per band at each CFL: **H1** heat-weight mismatch — worst modes in $|B|\in[2,4)$, present also at rest; **H2** Doppler mismatch — worst modes at the $s_6$ peak ($|B|\in[4,6)$ at CFL 2, higher at larger CFL), absent at rest, removed by the boost. The symbol-side table carries both predictions; the run side decides.
- Arms: heat-only; product (at-rest $B_P$); boosted product (local velocity in $B_P$); per-mode inverse at the mean state. Depth 60/100 as in L-A1 v2.
- **Ripple probe in 3D** (one change, 16³ κ×8 state): add to the state a pure velocity ripple of amplitude $10^{-2}c$, $10^{-3}c$ (uniform ρ, p) and repeat the boosted-product Arnoldi at CFL 2 and 4. If its negative Ritz values scale with the ripple amplitude as in E28's 1D probe, the boost's gradient defect is present in 3D and H2's fix is not a fix on Taylor–Green.
- Reading rule: H1 confirmed if the product's bad Ritz values sit in $[2,4)$ *and* appear in a zero-velocity copy of the state (velocity set to zero, one change); H2 confirmed if they sit at the $s_6$ peak, vanish at zero velocity, and the boost removes them without the ripple defect. Both can be partly true; the table says which bands each explains.

## 2. L-A2 proper — the per-mode mean-state inverse as the preconditioner, in marches

**Object.** $M_X^{-1}r=\mathcal F^{-1}\big[\hat A(\bar U,\mathbf k)^{-1}\hat r(\mathbf k)\big]$, the exact inverse of the chord linearised at the volume-mean state (L-A1 appendix), used as GCRO's preconditioner in place of the heat block + acoustic factor. Mean velocity on Taylor–Green is zero, so $\hat A$ carries no Doppler; that is the point of the test.

**Marches** (E29's fixed-window protocol: common end time, RK3-free start = the ramp of E31 §4.2, R-gate stop rule with stall2g, deterministic CPU):
- Taylor–Green 16³ κ×8 and 32³ κ×4; CFL 1, 2, 3, 4, 6, 8 (Δt = CFL × Δx/(c+|u|)_max; M recorded).
- Arms: heat-only (T form), product, boosted product, per-mode inverse, and the hybrid **L-A3**: per-mode inverse followed by one Richardson correction with the exact chord, $w\leftarrow w_0+M_X^{-1}(r-Aw_0)$ (2 f per application; removes the first-order error of the mean-state approximation).
- Recorded per cell: completed steps, passes, inner iterations per pass, cap hits, clause, end error vs RK3 at $\Delta t_{\rm RK3}/4$, raw f, and the counted cost of each $M^{-1}$ in f-equivalents (FFT applies measured against one f on the same machine, same round, interleaved, median of 11).
- Reading rule: an arm is a candidate for 3D if it keeps inner iterations flat (≤ 2× the CFL-1 count) to CFL 4 on both copies at ≤ 1.5× the heat-only cost per application, and loses no rung the heat-only base reaches.

**κ-variation guard (heaters are out of scope here, but the rule must be written):** the per-mode inverse is used only on families where κ varies by less than 3× across the domain at $t_0$ (S and K); H keeps the heat block. Report the κ range of every state so the rule is checkable.

## 3. The boosted product in 3D, as a candidate in its own right

If §1's ripple probe shows no gradient defect at Taylor–Green's amplitudes, the boosted product (E29 arm "bp=f2k", heat-consistent $B_P$ shifted to the local velocity, one complex solve per application via the portable FFT-conditioned GMRES of E28 T9) is marched on the same ladders as §2 and read by the same rule. If the defect is present, record the amplitude at which it appears and stop this line.

## 4. One-change controls that close old questions (cheap, run once)

- Zero-velocity copy of the 16³ κ×8 state (velocity set to 0, everything else kept): product vs heat-only Arnoldi at CFL 2 and 4 — the H1/H2 discriminator.
- Per-mode inverse built at the mean state but with the weights replaced by their $x=0$ values (one change): isolates how much of its gain is the mode-dependent weights (H1's remedy) and how much the exact coupling.
- Heat-only block with the acoustic factor *removed* but the inner cap raised to 400 at CFL 3 on 32³: does the base converge at all, or stall — tells whether the ceiling is slow convergence or no convergence.

## 5. What would justify one 128³ cell (not launched from here)

An arm from §2 or §3 that halves the inner-iteration count against heat-only at CFL 2–4 on the 32³ κ×4 copy at ≤ 1.5× the per-application cost. Then one Taylor–Green 128³ cell at 120× and one at 200× would be proposed to Sanaa as a separate item, on the locked base, with E31's Tables A/B/C columns.

## Report
One table per section, arms as rows, CFL as columns; the H1/H2 table of §1 with the measured bands beside each prediction; FFT and f unit timings with their spread; the deleted-artefact list from §0; plots with math-only labels ($\mathrm{Re}\,\lambda$, $|\lambda|$, $|B_k|$, CFL); nothing posted outside the project; costs reported as counted f-equivalents only (laptop walls not comparable).

---

## Changelog

| version | date, time (EDT) | change |
|---|---|---|
| 1 | 2026-10-12, 18:20 | first text: clean-up rule, L-A5 findings as amended premises (H1 not confirmed in 1D, H2 supported) with the L-A1 amendments, per-mode inverse and L-A3 hybrid in marches, boosted product in 3D, one-change controls, what would justify one 128³ cell |
| 1.1 | 2026-10-12, 18:55 | "E32" → "E33/E34" in the scope line; changelog added; nothing else changed |
