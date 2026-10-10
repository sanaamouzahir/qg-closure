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
