# E27 Part B′ findings for lane O1 (lane O2 writes, O1 polls)

Only fixes / facts that are NOT weight changes. Newest at the bottom. Each item: what, evidence, cost, status.

1. (2026-10-09, fact) The tight 1e-10 |G0| solve cannot succeed: the true residual has an FD-rounding floor of
   3e-10 … 1e-9 |G0| on Taylor–Green 128³ while the Newton update is already at round-off (1e-13). Do not use
   |G| ≤ 1e-10 |G0| as a stop anywhere; a stop on the update norm reaching round-off is the converged reference.
   The adopted solve gives the same step-1 error as the converged one to 3 digits.

2. (2026-10-09 21:11 EDT [stamp corrected from git commit a0775f02→78119cb1 time], facts, Taylor–Green 128³, linear weights; tables report/O2_tables.md)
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

3. (2026-10-09 21:51 EDT [stamp corrected, commit 62f45a81], kept-space / false-claim study, GPU production code, LINEAR-weight f, running weights, first two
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

4. (2026-10-09 23:13 EDT [stamp corrected, commit ba3036d1], order) With pe_run, a developed start and a converged solve, the Taylor–Green 128³ errors are
   1.74e-12 / 1.32e-11 / 9.03e-11 / 1.21e-9 at 2 / 5 / 10 / 20 × h_RK3: orders 2.21, 2.77, 3.74. They fit
   A M² + B M⁴ (A ≈ 2.0e-13, B ≈ 7.1e-15): a single low-order error term (~2e-11 at 10×, mostly |k|∞ > N/4) is what
   keeps 10→20 at ~3.7; the rest is 4th order. It is NOT the start layer, NOT the solve tolerance, NOT the FD slope
   (ε × 0.1 identical), NOT the reference (≈ 1e-13). Testing the frozen-κ′ L next. No fix to hand to O1 yet.

5. (2026-10-10 00:24 EDT [stamp corrected, commit 9846a224]) REPORT TO MAIN — kept-space drift / false-claim diagnostic: VERDICT. GPU production code,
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

6. (2026-10-10 00:24 EDT [stamp corrected, commit 9846a224]) REPORT TO MAIN — remaining order loss: MECHANISM IDENTIFIED (no cheap non-weight fix).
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

7. (2026-10-10 01:19 EDT) FOR O1 + REPORT TO MAIN — a structure change that removes the remaining loss (accuracy only; stability
   and the rational form are O1's job). Add Ṅ_n (the slope at the OLD point) to the step's N data: quartic Hermite on
   N_{n-1}, N_n, Ṅ_n, N_{n+1}, Ṅ_{n+1} instead of the cubic on N_{n-1}, N_n, N_{n+1}, Ṅ_{n+1}:
       u_{n+1} − Δt W1 N(u) − Δt² Wd Ṅ(u) = e^X u_n + Δt Wn N_n + Δt Wm N_{n−1} + Δt² Wdn Ṅ_n,
   W = Σ_k c_k k! φ_{k+1}(X) for the quartic basis (code/o2_h5.py; machine check: exact for quartic N, 2e-14).
   1D mirror (entropy wave, κ0 T³, exact weights, developed start, tight solve), error at the common end time:
   | M (×h_RK3) | |x|max | production cubic (ε 1e-7) | quartic + Ṅ_n (ε 1e-7) | quartic + Ṅ_n (ε 1e-8) | ratio cubic / quartic (ε 1e-8) |
   |---|---|---|---|---|---|
   | 16 | 36 | 2.244e-9 | 8.896e-11 | 8.663e-11 | 26 |
   | 8 | 18 | 1.688e-10 | 5.288e-12 | 3.437e-12 | 49 |
   | 4 | 9 | 1.315e-11 | 1.582e-12 | 2.360e-13 | 56 |
   | 2 | 4.5 | 2.254e-12 | 7.663e-13 | 8.457e-14 | 27 |
   Orders (ε 1e-8): 4.66 (8→16), 3.86 (4→8); below M = 4 the 1D tight-solve FD-noise floor (~5e-14 … 1e-13, the same
   with constant κ: 4.8e-14 at M = 2) is reached. With ε 1e-7 the quartic step floors at ~1e-12 (∝ ε: ε 1e-6 gives
   1.5e-11 at M = 4): the one-sided FD error of the slope products now matters, so Ṅ_n (and Ṅ_{n+1}) want ε ~1e-8 or a
   central product. In production Ṅ_n is the previous step's stored slope product (reuse item 5's q = J f(u_{n+1})),
   so the change costs one L application per step and NO f call (plus one f if a central product is wanted).
   Equal-error step gain ≈ (26…56)^{1/4} ≈ 2.3…2.7× at fixed order. NOT tested: stability (ρ map of a rational form),
   3D. The κ(T) M² term of the cubic step disappears in this variant (nl 2.36e-13 vs constant κ 1.34e-13 at M = 4).
   L placement in 3D confirmed irrelevant (Taylor–Green 128³, pe_run, developed start, converged solve: L at
   (u_n + u^P)/2 → 1.320e-11 / 9.031e-11 / 1.210e-9 at 5/10/20×, L at u^P → 9.030e-11 at 10×; L at u_n → 1.320e-11 /
   9.031e-11 / 1.210e-9; the patch is active: G0 differs in the 4th digit).
   Stability preview (2026-10-10 01:20 EDT, code/o2_h5_stab.py, scalar u' = (λ_L + λ_N)u, exact weights, converged step, z_L ∈ {0} ∪
   −[1e-2, 2000]): negative-real z_N: both stable to |z_N| = 3. Imaginary z_N (acoustic-like): the cubic has ρ ≤ 1 for
   all z_L up to |z_N| = 3 (ρ(z_L = 0) = 0.999547 at |z_N| = 1, 0.979 at 2); the quartic exceeds 1 ONLY at z_L ≈ 0:
   ρ − 1 = 6e-6 (|z_N| = 0.5), 3.7e-4 (1), 1.7e-2 (2); with any heat damping (z_L = −10: ρ = 0.042 at |z_N| = 1) it is
   stable. ⇒ the quartic gives up the cubic's slight acoustic dissipation on undamped modes; fine at acoustic numbers ≲ 0.5,
   marginal near 1 in long runs. For O1 to weigh (accuracy 26–56× vs this).

8. (2026-10-10 02:02 EDT) FOR O1 — strong-heater 1000 h failure = premature floor detection (stop rule), candidate fix being tested.
   Strong heater 128³, 1000 h_RK3 (Δt = 2.802e-3), step 2, true |G|/|G0| per pass:
   | run | pass 1 | pass 2 | pass 3 | pass 4 | pass 5 | pass 6 | outcome |
   |---|---|---|---|---|---|---|---|
   | gate config (pe_run, τ_in 3e-2) | 2.16e-2 | 2.03e-2 | — | | | | FAIL_floor_gt_1e-3 (floor 2.0e-2) |
   | τ_in 3e-3 (one change) | — | floor 6.1e-3 | — | | | | FAIL (2 passes, 24 f, 6 s) |
   | τ_in 3e-4 (one change) | 3.84e-3 | 5.06e-3 | — | | | | FAIL (floor 3.84e-3; 26 f, 7 s) |
   | tight (τ_in 1e-8, reset, accept only 1e-10; running weights) | 3.54e-3 | 4.69e-3 | 9.37e-5 | 2.07e-5 | 1.02e-6 | 3.1e-7 | converged to update round-off; "fails" only at the 1e-10 cap |
   One non-monotone pass (G up ~30 % at pass 2) makes the floor rule (first pass without a 10 % decrease = floor;
   floor > 1e-3 |G0| → FAIL; the band rescues only floors ≤ 2e-3) end a step that converges two passes later.
   τ_in alone does not fix it and costs more at 450 h (227 → 271 → 348 f; 40 → 51 → 73 s; error unchanged 7.05e-5).
   Testing now (gate configuration, ONE change): register the floor only after TWO consecutive no-progress passes
   ('stall2', code/o2_cg.py entries ST|…) on strong heater 1000 / 450 h, Taylor–Green 20 / 120 / 150 × (150× failed in
   the gate), weak heater 400 h.

9. (2026-10-10 02:29 EDT) REPORT TO MAIN / FOR THE GATE (follow-up arm candidate) — 'stall2' stop rule raises the heater ceilings.
   ONE change against the gate cell (o1_gate.run_new_gate: pe_run, production Horner form, E25 guard WITH band,
   --xla_gpu_deterministic_ops): the floor is registered only after TWO consecutive passes without a 10 % decrease of
   the true |G| (code/o2_cg.py make_stall2; deferred passes are logged). Everything else, every acceptance clause and
   the band, unchanged.
   | cell | gate (production rule) | stall2 | deferred stalls |
   |---|---|---|---|
   | strong heater 128³, 1000 h_RK3 (Δt 2.802e-3) | FAIL at step 2 (floor 2.0e-2 |G0|) | ok 8/8 steps, 35 passes, 231 f raw, 55 s, error 1.433e-4 at 9000 h | 5 |
   | strong heater 128³, 450 h_RK3 | ok 19/19, 51 passes, 227 f, 40 s, 7.052e-5 | identical (227 f, 39 s, 7.052e-5) | 0 |
   | weak heater 128³, 400 h_RK3 (Δt 9.239e-3) | FAIL at step 2 (floor) | ok 5/5 steps, 23 passes, 229 f, 50 s, error 4.140e-4 at 2000 h | 4 |
   | Taylor–Green 128³, 20× | ok, 57 passes, 602 f, 67 s, 1.777e-9 | identical | 0 |
   | Taylor–Green 128³, 120× | ok, 4 passes, 488 f, 73 s, 6.915e-7 | identical | 0 |
   | Taylor–Green 128³, 150× | FAIL at step 2 (pass 3) | FAIL at step 2 (pass 4) | 2 |
   Mechanism (strong heater, true |G|/|G0| per pass with a tight inner solve): 3.5e-3 → 4.7e-3 → 9.4e-5 → 2.1e-5 →
   1.0e-6 → 3e-7 — one non-monotone pass, then quadratic-ish convergence; the production rule declares the floor at
   the non-monotone pass. Tightening τ_in alone does not cure it (3e-3: floor 6.1e-3; 3e-4: floor 3.8e-3; both FAIL) and
   costs +19 … +53 % f at 450 h. Not yet done: replicas (deterministic ops make the cells reproducible), the hot bump,
   the answer checks of the rescued cells, the strong heater beyond 1000 h. stall2 costs at most one extra pass per
   genuinely stalled step (a real floor is then confirmed one pass later).

STAMP FIX (2026-10-10 03:59 EDT): the wrong stamps of items 2–6 are now replaced inline by the commit times of the commits that added
them (git log of this file); content unchanged.

10. (2026-10-10 13:11 EDT) FOR O1 — block to paste into GATE_STATUS.md (coordinator: record as a CANDIDATE FOR SANAA, not adopted):
    > **Candidate for Sanaa (lane O2, not adopted): stop rule 'stall2g'.** The floor is registered only after TWO
    > consecutive passes without a 10 % decrease of the true ‖G‖ (O1's 'floor2' hides only the first stall of a step);
    > divergence guard: fail at once if ‖G_k‖ > 10‖G0‖ or the residual is non-finite. One change against the gate cell
    > (pe_run, production 6c, band, deterministic ops): strong heater 128³ 1000 h_RK3 8/8 steps (231 f, 55 s, error
    > 1.433e-4 at 9000 h) and weak heater 128³ 400 h_RK3 5/5 steps (229 f, 50 s, error 4.140e-4 at 2000 h), where the gate
    > fails at step 2 in both; bit-identical to the gate where no stall occurs (Taylor–Green 20×, 120×, strong heater
    > 450 h); Taylor–Green 150× still fails. Mechanism (strong heater 1000 h, tight solve): ‖G‖/‖G0‖ 3.5e-3 → 4.7e-3 →
    > 9.4e-5 → 2.1e-5 → 1.0e-6: one non-monotone pass, then convergence. Pending (ORCD down): the guard version on the
    > rescued cells, strong heater 1500/2250/3000 h, weak heater 540/900 h, hot bump 200/1000/3000 Δt_cond, two
    > deterministic replicas, weak heater 20× step 19 (pe_run; floor2 went non-finite there) and the step-122 / 198 floors.
    > Resulting heater ceilings beyond 450 h (strong) and 300 h (weak) are candidates only. (Results: E27 report/
    > PartBprime_findings.md items 8–9, report/O2_CG_tables.md.)

11. (2026-10-10 13:27 EDT) REPORT TO MAIN / FOR O1 — weak-heater Newton floor (20× step 122, 10× step 198): VERDICT = a period-2
    POSITIVITY-LIMITER CYCLE. Replays from the saved history (running weights, gate configuration, deterministic ops;
    run during the ORCD outage, o2_STALL 25475617; tables report/O2_STALL_tables.md):
    | replay (one change) | true |G|/|G0| per pass | |δ_k| per pass | limiter, density mask | GCRO claimed / true |
    |---|---|---|---|---|
    | 20× step 122, floor never registered, cap 15 | 2.05e-2, 2.05e-2, … (contraction 0.999, 1.000, …) | 5.5e-6, then 1.10e-6 every pass | 14328 ↔ 14376 limited faces: the SAME 48 faces newly limited / released at alternate iterates | equal (7e-4 … 5e-3) |
    | 10× step 198, same | 0.435, 0.434, … (|G0| = 2.0e-6) | 1.58e-6, then 8.68e-7 every pass | 14520 ↔ 14472, the same 48 faces | equal (2e-3 … 7e-3) |
    | FD ε × 10 / × 0.1 | identical to 3 digits | identical | identical toggle | equal |
    | kept space reset every solve | identical | identical | identical | equal |
    | τ_in 3e-2 → 3e-4 (20×) | identical (2.05e-2) | identical | — | 5e-5 … 7e-5, equal |
    The iteration alternates between two states that differ only in whether 48 faces use the first-order (limited)
    reconstruction; |G| is the same in both, so the floor equals the residual jump of the limiter switch (~1e-6 absolute
    here) and no solver setting can go below it. (a) yes: 48 faces flip at every pass; (b) the HLLC selection codes
    (cell-centred indicator) change in thousands of faces with no pattern matching |G| (ties of the min/max arguments in
    uniform regions): NOT the cause; (c) FD slope: no effect; (d) GCRO honest (claimed = true), reset no effect; (e)
    contraction 1.000 with a constant |δ_k|: neither a stalled chord nor a noise floor — a limit cycle. The pressure
    mask never fires (count 0). Base-solver robustness issue, independent of the weights.
    Candidate fixes (not tested here; each a change to f inside the Newton iteration or to the stop rule, for Sanaa):
    freeze the limiter mask after a detected 2-cycle at the UNION of the two states (positivity-safe; O1's frozen-v3
    froze from the first evaluation and did not rescue 122 — the freeze point matters), or accept the limited member of
    a detected limiter 2-cycle when |δ_k| ≤ c · e_est (O1's gabs with c = 0.1 did not accept: |δ| > 0.1 e_est here).

12. (2026-10-10 13:36 EDT) CORRECTION to items 8–10 (coordinator): the f and wall quoted for stall2 / τ_in / τ_cg cells (e.g. "1000 h:
    231 f, 55 s"; "1500 h: 178 f, 50 s"; "540 h: 313 f, 81 s"; "Q1a 400 h τ_cg 1e-5: 121 f, 27 s") were SCHEME STEPS ONLY
    (start EXCLUDED). With the RK3 start interval (3 f per RK3 substep over the first interval = 3M f):
    strong heater 1000 h 3003 + 231 = 3234 f, 160 + 55 = 215 s; 1500 h 4503 + 178 = 4681 f, 242 + 50 = 292 s; weak heater
    400 h (stall2) 1203 + 229 = 1432 f, 64 + 50 = 114 s; 540 h 1623 + 313 = 1936 f, 87 + 81 = 168 s; weak heater 400 h
    τ_cg 1e-5 1203 + 121 = 1324 f, 64 + 27 = 91 s. Every cell, start / steps / total: report/O2_cost_split.md.
    Cost at equal error (O1's code/o1_cost_equal.py unchanged; set GATE_ST = the gate ladder with the stall2 cells added,
    cells without a deferred stall bit-identical; report/O2_stall2_cost_equal_error.md), ours ÷ split at the split's error:
    | case, split cell | split f / wall | ours (a) start included | ours (b) start excluded | ours (c) start / 10 |
    |---|---|---|---|---|
    | strong heater, split 20× (1.63e-6) | 1350 / 80.5 | 4.53 / 9.09 | 4.50 / 9.07 | 4.50 / 9.07 |
    | strong heater, split 90× (9.64e-6) | 300 / 25.1 | 4.25 / 6.01 | 3.53 / 5.54 | 3.60 / 5.59 |
    | strong heater, split 450× (1.50e-4) | 60 / 8.9 | 56.1 / 25.1 | 3.74 / 6.13 | 9.02 / 8.04 |
    | weak heater, split 100× (6.08e-5) | 81 / 7.9 | 7.36 / 8.40 | 5.27 / 7.25 | 5.49 / 7.36 |
    | weak heater, split 300× (2.78e-4) | 27 / 3.9 | 37.8 / 22.2 | 9.19 / 11.6 | 12.2 / 12.7 |
    ⇒ stall2 raises the heater step ceilings (strong ≥ 1500 h, weak ≥ 540 h) but the scheme stays 3.5–9× the split in f
    (start excluded) at equal error on the heaters; with the start included the large-step cells are 37–97×. Item 10's
    paste block is corrected accordingly: its cost figures are scheme steps only, start excluded, and the equal-error
    ratios above must travel with it.
    Frozen limiter v3 vs the candidate (point 2, from code/o1_frozen.py): v3 groups f calls by base state — a call within
    1e-6·‖b‖ of an existing base reuses that base's captured masks (∪ the current decisions), any other state is a NEW base
    captured afresh. FD products (ε ~ 1e-7) stay with their base, but successive Newton iterates differ by ≳ 1e-6, so
    every iterate is a new base with its own (true) decisions: v3 never freezes ACROSS iterates and the 48-face toggle
    survives. The candidate applies ONE mask — the union of the two states — to every f call for the rest of the step,
    triggered by a stalled pass whose iterate changes the mask; it needs stall2g so that a third iterate exists. Built as
    a diagnostic replay arm only (flag off by default), queued after the stall2g cells.

13. (2026-10-10 13:59 EDT) FOR O1 — Ṅ_n data, the STABLE version. The full quartic (θ = 1) is ruled out: in the scalar model
    (converged step, exact weights, all z_L ∈ {0} ∪ −[1e-3, 2000], z_N on rays 90°…180°, |z_N| ≤ 1000) max ρ = 1.75
    (imaginary axis, |z_N| = 1000, z_L = 0; negative real axis 1.73). The blend W = θ·W_quartic + (1 − θ)·W_cubic (cubic
    exactness kept ⇒ 4th order) has max ρ = 1.000 for θ ≤ 0.7, 1.19 at 0.8, 1.45 at 0.9. 1D mirror, θ = 0.7, exact
    weights, developed start, tight solve, ε 1e-8 (code/o2_h5.py, env O2_H5_THETA):
    | case, M | production cubic | θ = 0.7 blend | ratio |
    |---|---|---|---|
    | entropy wave 16 / 8 / 4 / 2 | 2.244e-9 / 1.688e-10 / 1.315e-11 / 2.254e-12 | 6.075e-10 / 4.730e-11 / 3.312e-12 / 2.221e-13 | 3.7 / 3.6 / 4.0 / 10 |
    | heated pulse 16 / 8 / 4 / 2 | 8.371e-7 / 6.225e-8 / 4.161e-9 / 2.259e-10 | 2.278e-7 / 1.781e-8 / 1.249e-9 / 8.277e-11 | 3.7 / 3.5 / 3.3 / 2.7 |
    Orders 3.68 / 3.84 / 3.90 (entropy wave; the cubic's small-Δt drop to 2.54 is gone) and 3.68 / 3.83 / 3.92 (heated
    pulse). Equal-error step gain ≈ 3.5^{1/4} ≈ 1.37×. Cost: Ṅ_n = the previous step's stored slope product (reuse item 5)
    − L f_n: one L application, no f (production would need its rational form + the option-B ρ map: O1). 3D exact-weight
    check of θ = 0.7 queued (O2 chain A, group S7: Taylor–Green 128³ developed start, converged solve, 5/10/20×;
    comparator exact cubic 9.022e-11 / 1.209e-9 at 10 / 20×). 3D θ = 1 for the record: 7.19e-12 / 3.63e-11 / 1.75e-10.

14. (2026-10-10 14:20 EDT) PHASE 2 progress (O2). (a) stall2g on the PROVISIONAL BASE (pe_pfloor + T-form 6c, band, deterministic):
    Taylor–Green 20× (1.5978521425e-9, 602 step f), 120× (6.9381845590e-7, 430 f) and strong heater 450 h (7.0517899070e-5,
    209 f) are BIT-IDENTICAL to the base's own cells (results/GATE_TP), 0 deferred stalls. Ceiling cells on the base
    running (chain B, preemptable). (b) Limiter-2-cycle freeze candidate (diagnostic arm s2gfz = stall2g + union mask
    after a stalled pass with a mask change), weak heater 20× step 122 replay: the cycle breaks — |G|/|G0| 2.05e-2 →
    2.05e-2 → 5.45e-4 → 5.42e-4, E1 accepts at pass 4 (last update 6.6e-10; the base rule failed at pass 2); the 48 faces
    stay limited from pass 3. Caveat: at the accepted state the TRUE f differs from the frozen f by 0.57 % (relative
    norm): the accepted state solves the step with those 48 faces limited, which the true limiter would not limit there.
    Full marches with the freeze armed in every step (20× and 10×, comparator stall2g alone) queued (chain A) — the
    candidate is judged on them (does the march pass 122 / 198, error vs the reference, the per-step unfrozen check).
