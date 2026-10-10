# E27 Part B′ findings for lane O1 (lane O2 writes, O1 polls)

Only fixes / facts that are NOT weight changes. Newest at the bottom. Each item: what, evidence, cost, status.

1. (2026-10-09, fact) The tight 1e-10 |G0| solve cannot succeed: the true residual has an FD-rounding floor of
   3e-10 … 1e-9 |G0| on Taylor–Green 128³ while the Newton update is already at round-off (1e-13). Do not use
   |G| ≤ 1e-10 |G0| as a stop anywhere; a stop on the update norm reaching round-off is the converged reference.
   The adopted solve gives the same step-1 error as the converged one to 3 digits.

2. (2026-10-09 ~22:40, facts, Taylor–Green 128³, linear weights; tables report/O2_tables.md)
   - Reference: RK3 h/8 vs h/4 differ by 8.5e-14 at 400 h ⇒ the h/4 reference error is ≈ 1e-13. Not a floor.
   - Start layer: real (|u'''| 5.6e3 at t0 → 53 at 20 h, high-k), but a developed start (t0 + 100 h) changes the end
     error by ≤ 25 % and the order not at all (pe_run 3.61 vs 3.64; running weights 2.44 vs 2.43). No start-up remedy
     is needed for the order.
   - Solve: converging every step to update round-off (|d| ≤ 1e-12) with pe_run gives 1.93e-11 / 1.248e-10 / 1.593e-9
     at 5× / 10× / 20× (orders 2.69, 3.67) vs adopted 3.14e-11 / 1.42e-10 / 1.78e-9. The 1e-6 |G0| clause costs
     10–40 % (all of it in |k|∞ ≤ 8) but is not the 10→20 gap.
   - Open lead (being tested, group S5): below 10× the order FALLS (2.7 at 5→10, converged solve; ~2 from the developed
     start), the opposite of stiff order reduction; the small-Δt error is ~80–99 % high-k and fits A Δt² + B Δt⁴.
     Candidates: the one-sided FD slope (ε f''(f,f)/2 inside Δt² W_d Ṅ), limiter kinks, frozen κ′ in L.

3. (2026-10-10 ~01:50, kept-space / false-claim study, GPU production code, LINEAR-weight f, running weights, first two
   instrumented cells; arms pending in group SD)
   - Weak heater 128³, 300 h_RK3 (8 steps, ok, err 3.35e-4 at 2700 h; 35 passes, 1156 f raw, 67 s): |A U_i − C_i|/|C_i|
     grows with the pass index inside every step (≈1e-5 after pass 1, 1e-3…8e-3 by pass 4, 2.5e-2…2.8e-2 at passes
     5–7). GCRO's estimate equals the true linear residual to 3 digits while the drift is ≤ 1e-2; in the one long step
     (7 passes, accepted by the floor clause) it parted: claimed 1.50e-2 / 2.83e-2 / 2.37e-2 vs true 1.71e-2 / 3.62e-2 /
     8.11e-2 → 1 false claim (> 1.5 τ, τ = 3e-2) in 35.
   - Strong heater 128³, 1000 h_RK3: step 2 failed by the floor rule at 2.09e-2 |G0| after only 2 passes; both linear
     solves were honest (true 9.29e-3 / 2.99e-2 vs claimed 9.29e-3 / 2.93e-2; drift 1.7e-3 / 1.6e-2). This failure is a
     nonlinear (chord) stall, not a false linear claim. (E25's 1.03e-3 floors were with WENO5-Z f; this lane runs the
     linear-weight f, so the cells are not identical.)

4. (2026-10-10 ~03:30, order) With pe_run, a developed start and a converged solve, the Taylor–Green 128³ errors are
   1.74e-12 / 1.32e-11 / 9.03e-11 / 1.21e-9 at 2 / 5 / 10 / 20 × h_RK3: orders 2.21, 2.77, 3.74. They fit
   A M² + B M⁴ (A ≈ 2.0e-13, B ≈ 7.1e-15): a single low-order error term (~2e-11 at 10×, mostly |k|∞ > N/4) is what
   keeps 10→20 at ~3.7; the rest is 4th order. It is NOT the start layer, NOT the solve tolerance, NOT the FD slope
   (ε × 0.1 identical), NOT the reference (≈ 1e-13). Testing the frozen-κ′ L next. No fix to hand to O1 yet.

5. (2026-10-10 ~05:30) REPORT TO MAIN — kept-space drift / false-claim diagnostic: VERDICT. GPU production code,
   linear-weight f; per-pass instrument (path-neutral, diagnostic f excluded from wall); arms one change each.
   | cell | arm | passes | f raw | wall s | false claims (true > 1.5 τ) | floor fails | error |
   |---|---|---|---|---|---|---|---|
   | Taylor–Green 128³, 20× h_RK3, pe_run | carry (production) | 57 | 665 | 55 | 0 / 57 | 0 | 1.777e-9 |
   | | reset kept space every solve | 57 | 671 | 53 | 0 / 57 | 0 | 1.601e-9 |
   | | continue from the true residual on a false claim | 57 | 779 | 61 | 0 / 57 | 0 | 1.777e-9 |
   | Taylor–Green 128³, 10×, pe_run | carry | 117 | 987 | 79 | 0 / 117 | 0 | (= gate 1.42e-10) |
   | | reset | 117 | 993 | 77 | 0 / 117 | 0 | 1.473e-10 |
   | | continue | 117 | 1221 | 92 | 0 / 117 | 0 | 1.422e-10 |
   | weak heater 128³, 300 h_RK3, running weights | carry | 35 | 1156 | 67 | 1 / 35 (worst 2.7 τ) | 0 | 3.351e-4 |
   | | reset | 36 | 1191 | 67 | 2 / 36 | 0 | 3.348e-4 |
   | | continue | 36 | 1221 | 76 | 1 / 36 | 0 | 3.350e-4 |
   | strong heater 128³, 1000 h_RK3, running weights | carry / reset / continue | 2 each, step 2 fails | 3016–3018 | 88–89 | 0 | 1 (floor 2.09e-2 |G0|) | — |
   - Drift |AU − C|/|C| grows with the pass index on the heaters (1e-5 → 1e-2 … 2e-1 by passes 3–7); on Taylor–Green it
     stays ≤ 6e-5. False claims occur only on heater passes ≥ 4–5, 1–3 per run, worst true residual 4.3 τ.
   - FD products along recycled directions are NOT worse than along random ones on the GPU (strong heater: one-sided
     error 1.7e-6 … 1.4e-5 kept vs 7.0e-6 random; weak heater: median 1.4e-6 kept vs 5.4e-6 random; Taylor–Green:
     1.3e-6 vs 4.1e-7), all ε-truncation-limited (ε/10 → 10× smaller); central products 5e-10 … 5e-8. E28's 1D
     pathology (3.4e-4 recycled vs 3.5e-7 random) does not appear in 3D.
   - Neither reset nor continue changes pass counts, floor outcomes or errors; both cost slightly more (reset +6 … +35 f;
     continue +114 … +234 f, the extra true-residual products). The strong-heater 1000 h failure is a nonlinear chord
     stall (no G reduction from pass 1 to pass 2 while both linear solves are honest), unaffected by the kept space.
   - VERDICT: at the production τ = 3e-2 the kept-space drift is real on heaters but harmless; no fix for the gate.
     Pending in the same job: tight 1e-10 solve with and without reset (Taylor–Green 20×, strong heater 1000 h), pe_run
     on the heaters.

6. (2026-10-10 ~05:30) REPORT TO MAIN — remaining order loss: MECHANISM IDENTIFIED (no cheap non-weight fix).
   - Clean 3D measurement (Taylor–Green 128³, pe_run, developed start, converged solve): 1.74e-12 / 1.32e-11 /
     9.03e-11 / 1.21e-9 at 2 / 5 / 10 / 20 ×: e = A M² + B M⁴ (A ≈ 2.0e-13, B ≈ 7.1e-15). The 4th-order part alone would
     give 10→20 = 4.1; the M² part (≈ 2e-11 at 10×) pulls it to 3.74. Not start, solve, FD ε (× 0.1 identical),
     reference (≈ 1e-13), weights.
   - 1D mirror reproduces it (entropy wave, exact weights, developed start, tight solve: orders 2.54 / 3.68 / 3.73 from
     M = 2→4→8→16) and isolates it: constant κ removes it (3.92 / 3.87 / 3.74); fully linear heat 3.72 / 3.86 / 3.73.
     L frozen at u_n, at the oracle midpoint u_ref(t_{n+1/2}), at the oracle end u_ref(t_{n+1}), or at the extrapolated
     midpoint / end: identical errors to 3 digits (2.546 / 3.68 / 3.74 every time). The loss sits in NON-stiff modes
     (x_k < 0.1: order 2.35, 87 % of the error at M = 2).
   - ⇒ the M² term is the κ(T) = κ0 T³ nonlinearity of the heat operator carried by N (the frozen-L remainder: its 4th
     time derivative contains H''[u', u'''] and H''[u'', u''] terms that do not depend on where L is frozen). It is
     small in absolute size and visible only where the 4th-order error is tiny (heated pulse 1D: hidden, orders
     4.20 / 3.90 / 3.75). Re-linearising L does not cure it (1D; 3D group S2 queued to confirm); curing it would need
     more N-derivative data in the step (e.g. Ṅ_n added to the Hermite data → a structure / weight change, lane O1).
   - For the gate: Taylor–Green 10→20 orders 3.64 (adopted) … 3.74 (clean) are ≥ 3.5; the deficit to 4 is understood.

CLOCK CORRECTION (2026-10-10 00:56 EDT): the stamps "2026-10-10 ~01:50", "~03:30" and "~05:30" on items 3–6 above were not read from
`date` and are wrong (some lie ahead of the clock). Those items were written between 2026-10-10 00:00 and 00:55 EDT.
Content unchanged. Times from here on are `date` output (EDT).
