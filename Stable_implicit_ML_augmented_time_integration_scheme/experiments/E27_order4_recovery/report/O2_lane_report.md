# Lane O2 — remaining order loss, solver robustness, larger steps (weekend 2026-10-09/10)

Plain-English summary of everything lane O2 established. Details, every number and the run descriptions: report/PartBprime_findings.md (items 1–14), report/O2_tables.md, report/O2_CG_tables.md, report/O2_STALL_tables.md, report/O2_cost_split.md, report/O2_stall2_cost_equal_error.md, LOG.md, and the run rows in E11 ALL_RUNS_TABLE.md (study "E27-B′ O2").

## 1. Why the exact weights gave order 3.3–3.7 and not 4 (Part B′ question)
Case: Taylor–Green 128³ (Δx = 1/128, h_RK3 = 1.02e-4, window 400 h_RK3), error against E17's RK3 h/4 reference.

| hypothesis | test (one change) | result | verdict |
|---|---|---|---|
| (e) reference not converged | RK3 at h/8 vs h/4 | h/4 reference error ≈ 1e-13 (scheme errors ≥ 1e-12) | not it |
| (a) fast transient in the start state | time-derivative norms; scheme started from the reference at t0 + 100 h | transient real (|u‴| 5.6e3 → 53 in 20 h) but the order is unchanged (pe 3.61 vs 3.64) | not it |
| (b) start history values | RK3 start error 1.3e-11 ≪ step error; RK3 h/4 start changes nothing | — | not it |
| (c) solve / FD slope / stop floor | Newton converged to round-off; ε × 10, × 0.1 | converged solve: 10→20 order 3.67 (vs 3.64); ε × 0.1 identical | not it |
| (d) where L (κ′) is frozen | L at u_n vs midpoint vs predictor vs oracle reference state | identical to 4 digits (3D) / 0.5 % (1D) | not it |
| what is it then | clean measurement 2/5/10/20× + 1D isolation | e = A Δt² + B Δt⁴; the Δt² term vanishes when κ is constant; it sits in non-stiff modes | **the κ(T) = κ₀T³ nonlinearity carried in N** |

Clean Taylor–Green numbers (pe weights, developed start, converged solve): 1.74e-12 / 1.32e-11 / 9.03e-11 / 1.21e-9 at 2 / 5 / 10 / 20 × h_RK3. Without the Δt² term the 10→20 order would be 4.1. The term is small in absolute size; it shows only where the 4th-order error is tiny. Moving L does not remove it, because the fourth time derivative of the nonlinear remainder contains terms that do not depend on where L is frozen.

**More N data removes it.** Adding the slope at the old point, Ṅ_n (already computed by the previous step), to the interpolation data gives a quartic instead of a cubic. In 1D it is 22–87× more accurate (about 5th order); in 3D (exact weights) 2.5× at 10× and 6.9× at 20×. But the full quartic is **unstable** on undamped acoustic modes (ρ up to 1.75 at |z_N| = 1000). A blend 0.7·quartic + 0.3·cubic stays stable everywhere tested (ρ ≤ 1 over the left half-plane to |z_N| = 1000) and is 2.7–10× more accurate than the cubic in 1D (orders 3.7–3.9; step gain ≈ 1.37× at equal error). Its 3D check is queued. It needs a rational form and an option-B stability map before production (lane O1).

## 2. Solver robustness
| problem | what we found | fix status |
|---|---|---|
| tight 1e-10 solve "fails" | the true residual has an FD-rounding floor (3e-10 … 1e-9 ‖G0‖) while the iterate is converged to 1e-13 | explained; do not use 1e-10 as a stop |
| GCRO recycled-space drift / false convergence (E28 lead) | drift real on heaters (up to 0.2), 1–3 false claims per run, but reset / continue / conditional reset change nothing at the production tolerance; FD products along recycled directions are no worse than along random ones in 3D | harmless; no change |
| strong heater 1000 h, weak heater 400 h fail at step 2 | one non-monotone Newton pass (‖G‖ up 30 %) trips the floor rule; the step converges two passes later | **stall2g ADOPTED** (floor only after two consecutive stalls + divergence guard ‖G‖ > 10‖G0‖) |
| weak heater 20× step 122 / 10× step 198 floor | a period-2 cycle of the positivity limiter: the same 48 faces switch on/off at alternate iterates | candidate fix: freeze the union mask after detection (breaks the cycle in replay; full marches queued) |

stall2g evidence: rescued strong heater 1000 h and 1500 h, weak heater 400 h and 540 h; bit-identical wherever no stall occurs (Taylor–Green 20×, 120×, strong heater 450 h — on the gate configuration AND on the provisional base); deterministic replicas bit-identical; the guard fails the divergent step 19 cleanly.

## 3. Cost — the honest picture on the heaters
At equal error (O1's module), the heaters cost 3.5–9× the corrected split in raw f with the RK3 start excluded, 37–97× with it included at the largest steps. stall2g raises the step ceiling (strong heater ≥ 1500 h, weak heater ≥ 540 h) but does not make the heaters competitive; the RK3 start interval dominates the large-step cost (lane C1, cheap starter). A tighter heat-CG tolerance (1e-5) rescues the weak heater at 400 h with half the step cost of stall2 (121 vs 229 step f) — per-family test on the provisional base queued.

## 4. Open (queued on the preemptable partition, 1 job per chain)
- Provisional base (pe_pfloor + T-form 6c): stall2g ceiling cells (strong heater 1000/1500/2250 h, weak heater 400/540/675/900 h, hot bump 1000/3000 Δt_cond, Taylor–Green 150/200×) + replicas; heat-CG 1e-5 heater ladder.
- Taylor–Green beyond 200×: a 1600 h_RK3 window with its own reference (300/400/600/800×).
- Freeze candidate: full weak-heater marches 20× and 10×.
- 0.7 blend in 3D; Taylor–Green 64³ resolution cells (first attempt landed on a node without a GPU — void, requeued).

## Decisions for Sanaa
1. stall2g (adopted provisionally, reversible).
2. The limiter freeze after a detected 2-cycle (changes f inside one Newton iteration; accepted states differ from the true-limiter solution by ~0.6 % in f locally).
3. The Ṅ_n blend (structure change: extra history term, new weights; accuracy 2.7–10× in 1D, stable at θ ≤ 0.7).
4. Per-family heat-CG tolerance (pending the base runs).
