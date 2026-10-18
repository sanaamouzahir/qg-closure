# Our scheme — merged latest agreed version (package version 1.0.0, 2026-10-18)

The scheme in `scheme/rhem2.py` (the step) and `scheme/march.py` (the march with its restart rule) is the **rHEM₂(E₃) W-form step in its production form**. That is what E31 ruling 35 (Sanaa, 2026-10-16) put into production. Its numbers are bit-identical to the code that produced the production results (`x4_rhem2_v2.py`, round-1 and ceiling jobs). The bookkeeping matches the spec's named runner `e31_run_x4r2_v3.py` (`x4_rhem2_v3.py`: every failed attempt recorded). The proof is in `tests/` and `tests/gpu/`.

Status of the scheme as a whole: the round-1 verdict (`X4_hem_novelty/report/ROUND1_PRODUCTION_VERDICT_20261017.md`) found that this form halves Δt at most nominal rungs. Its decisions 1, 3 and 4 are open (items OPEN-4 and OPEN-5 below). The package reproduces the production behaviour. It does not fix anything.

Sources, in the order the integrator spec §2 prescribes:
- **[IDX]** `experiments/SPEC_INDEX.md` v5 (2026-10-14).
- **[S2.4]** `E31_lock_scheme/spec/E31_spec.md` v2.4 (2026-10-14).
- **[Rn]** `E31_lock_scheme/spec/E31_rulings.md`, ruling n.
- **[R10-15]** the unnumbered ruling of 2026-10-15 ~19:00, "denominator direction".
- **[R10-15c]** the unnumbered ruling of 2026-10-15 ~18:00, "cost reporting".
- **[V]** the round-1 verdict, commit 8397e89a.
- **[MEM]** memory `rulings-20261016-wform-envelope.md`.
- **[DS]** `X4_hem_novelty/inputs/RHEM2_DEPLOY_SPEC_rev2110_20261015.md` (sha256 ba3dda80…), the spec ruling 35 refers to as "spec §3–§7".
- **[code]** the production code: `x4_rhem2_v2.py` 11526ba5 / `x4_rhem2_v3.py` f206955a for the step, `x4_re31_v2.py` 668a5960 / `x4_re31_v3.py` ecd0eb36 for the 3-D adapter and driver.

## Elements

| # | element | value in the package (= production behaviour) | fixed by |
|---|---|---|---|
| 1 | step equation | W-form: u₍ₙ₊₁₎ − Δt W₁(X) N(u₍ₙ₊₁₎) − Δt² W_d(X) Ṅ(u₍ₙ₊₁₎) = (P/E)(X) uₙ + Δt W₀(X) Nₙ + Δt W₋₁(X) N₍ₙ₋₁₎, X = Δt L, W = EW/E, N = f − L u, Ṅ = J f + f_t − L f | R35, R32 (E-form retired), MEM, DS §1 |
| 2 | one shared action | every weighted vector = E(X)⁻¹[Σ EW_*(X) v_*]: one Horner pass of L-applications, then ONE partial-fraction action (3 shifted solves; the complex pair counts as 2 real) | R35 ("one shared E⁻¹ action per vector"), DS §1, §4 |
| 3 | denominator and weights | E₃ = [1, −11/16, 5/24, −1/32]; P = [1, 5/16, 1/48]; EW₁ = [29/48, −5/24, 1/32]; EW₀ = [5/12, 1/48]; EW₋₁ = [−1/48]; EW_d = [−1/8, 1/32]; EW_ω = [7/48]. These are exact rationals in `weights/rhem2_E3.json`, with sha256 recorded in `weights/SHA256.txt` and checked at import | R10-15 (target denominator E_deg3), R36, DS §2. **OPEN-1** |
| 4 | partial fractions | float64 roots of E plus 3 Newton polishes. One real pole (g₁ 0.346540471, c₁) and one complex pair (g₂ 0.170479758 − 0.247211868 i, c₂). c₁ is re-set to 1 − 2 Re c₂ so that c₁ + 2 Re c₂ = 1 exactly. Checked against DS's printed values, ≤ 1e-8 | DS §2; [code] (declared choice) |
| 5 | heat form | W-form: L = the exact heat Jacobian incl. κ′ (`ops._jG`). The shifted solves use the same operator through the exact five-field energy-row reduction. The E-form's "heat form T" of `gatecfg/config.json` is not used | R35, DS §3. **OPEN-2** |
| 6 | where L is taken | at the predictor u^P (re-formed after the predictor, step 5 of DS §4). The predictor itself uses L(uₙ) | R35 ("L at the predictor"), DS §4 |
| 7 | history | N₍ₙ₋₁₎, Nₙ, Ṅₙ re-formed every step with the current L from the stored f, f₍ₙ₋₁₎ and (Jf + f_t)ₙ, never stored as N | R35 pre-check (§G.3), `X4_hem_novelty/report/G3_HISTORY_FORMATION_AUDIT_20261016.md` |
| 8 | slope / products | exact forward-mode tangent J(u)v (`ops._jC`, the E36 exact-product base); f_t = 0, since the heater is frozen at the state time and f is autonomous. No FD slope (the FD slope ε = 1e-7 belonged to the E-form) | R26 (exact products), [code] |
| 9 | tangent Hessian term | ON: H(u)[v] f by nested JVP; if that cannot be traced, the FD of the exact tangent is used and the row says so. Ablation `nohess` OFF | DS §4 step 6, §8 ("allowed as an option, not the default"), R35 (keep the ablations) |
| 10 | predictor | explicit Hermite extrapolation, one action: N^P = N₍ₙ₋₁₎ + 2Δt Ṅₙ, (ΔtṄ)^P = 2N₍ₙ₋₁₎ − 2Nₙ + 3Δt Ṅₙ. Guard: u^P must be admissible and satisfy ‖u^P − uₙ‖ ≤ 3‖uₙ − u₍ₙ₋₁₎‖ + ½‖uₙ‖. Otherwise linear 2uₙ − u₍ₙ₋₁₎ if admissible, otherwise uₙ. Ablation `nopred` OFF | DS §4 step 4, R35 |
| 11 | predictor on the multigrid | the predictor's action goes through the same multigrid-preconditioned solves | R35 |
| 12 | shifted solves (inner) | (I − g Δt L) w = v by right-preconditioned GMRES with one X3 V-cycle (`x3_heatpc` mg_apply, frozen-κ operator) per iteration. Stop at TRUE relative residual ≤ 1e-10, at most 80 iterations; complex128 for the complex shift | R35 ("inner heat-solve tolerance per spec §3; 10⁻³ is not enough"), DS §3 |
| 13 | corrections (Krylov) | functional u ← u − G(u) while ρ = (29/48) Δt ‖(J − L) δ_P‖/‖δ_P‖ ≤ 0.5. Otherwise Newton–GMRES for the rest of the step: unpreconditioned, no restart, MGS with one re-orthogonalisation, rtol 1e-9, at most 60 vectors; "stagnation" means 60 vectors with rel > 1e-6. Ablation `newtonk` OFF | R35, DS §5. **OPEN-4** |
| 14 | stopping rule | stop when rate_k ‖δ_k‖ ≤ θ e_prev, θ = 0.1, or when ‖δ_k‖ ≤ 1e-9 (1 + ‖u^P‖). rate₁ = max(min(1, crate_P), ρ) for functional corrections and min(1, crate_N) for Newton; one crate per mode, updated after the 2nd correction. Cap: 10 corrections, then StepFail. Ablation `gstop` OFF | R31 (contraction rate vs the sharp estimate; gstop kept as an ablation), DS §5 |
| 15 | error estimate | sharp, one action per step: e_est = Δt ‖(7/48) E⁻¹ α‖, α = ΔtṄₙ + ¼N₍ₙ₋₁₎ + Nₙ − (5/4)N₍ₙ₊₁₎ + ½ΔtṄ₍ₙ₊₁₎. Ablation `embnd` (bound form) OFF | R38 (one estimate per step), R31, DS §6 |
| 16 | first two-step step after a start | solved tight: damped full Newton to ‖δu‖ ≤ 1e-9 (1 + ‖u‖), residual backtracking (λ halved while ‖G‖ > (1 − 1e-4 λ)‖G‖, at most 8 halvings). Floor-accept when ‖G‖ ≤ 1e-6 (1 + ‖u‖). Newton guess = the guarded predictor. Seeds crate_N | DS §5, [code] DECLARED. **OPEN-5** |
| 17 | start | default `half2`: two one-step-member half-steps t₀ → t₀ + Δt/2 → t₀ + Δt. `ramp4` on the hot-bump cases: the one-step member at Δt/16, Δt/16, Δt/8, Δt/4, Δt/2. Every start solve by damped full Newton to 1e-9. Afterwards u₍ₙ₋₁₎ = u₀, f₍ₙ₋₁₎ = f(u₀). One-step member: DS §7 coefficients (`S_*` in `rhem2_E3.json`), solved with the same Newton/GMRES. No functional-first start loop; the one-step Hermite start is withdrawn | R30, MEM. **OPEN-0** |
| 18 | restart | StepFail (cap, GMRES stagnation, inadmissible iterate, failed backtracking, non-finite values) → Δt halved, restart from the last accepted state with the SAME start rule. More than 3 halvings → `failed_step`. Halving is permanent | DS §4 step 7, [code] (`x4_re31` MAX_HALVINGS = 3; [V] §2) |
| 19 | attempt records | every failed attempt leaves a `failed_attempt` record, and a failed start leaves `discarded_substep` records for its converged sub-steps. Counters per attempt. No numerics change | [V] §4 STOP and §9 item 2, [code] v3. **OPEN-6** |
| 20 | envelope | an entry with acoustic CFL smax(u₀) Δt / dx_min > 1.6 is not run (`rhs.jaxfluids_heat.acoustic_cfl`, `ACFL_MAX`) | R33, MEM |
| 21 | reconstruction, per family | H (heaters, hot bump): linear upwind-5 (d = 1/10, 6/10, 3/10). S (Taylor–Green, Kelvin–Helmholtz, slab): linear upwind-5. K (blast, cloud): linear upwind-5 is the only one offered (WENO5-Z is not offered: R34). Shocked cases are outside the envelope | R13 (locked: linear upwind-5 on every case), R34, [code] (RHEMP forces UPWIND5). **OPEN-3** |
| 22 | norm / inner product | the production field-weighted norm with the scales of u₀, fixed for the run; GMRES uses the same weights | DS §5 ("one norm everywhere"), [code] |
| 23 | admissibility | finite, ρ > 0, p > 0 | [code] |
| 24 | counters | per step: n_f, n_J (Hessian included), n_H, n_L, n_S (complex = 2), V-cycles per solve, corrections (functional / Newton / switches / ρ), Krylov vectors, e_est, wall. Per entry: the measured tangent weight t_Jv/t_f. Cost = f count + plain measured wall | R35 (DS §10 + tangent weight), R10-15c |
| 25 | precision, determinism | float64 throughout; XLA `--xla_gpu_deterministic_ops=true` set before jax is imported | integrator spec §8, [code] |
| 26 | ablations (switches, OFF) | nohess, nopred, embnd, gstop, newtonk, polewise, tcyc⟨m⟩, registered in `scheme/addons` | R35 ("keep your four ablations"), [code] |
| — | not part of the scheme | the E-form, pe_pfloor degree-5 E, gate heat form T, FD slope, chord (frozen / rebuilt), GCRO(10) kept space, E1 + guard + fail-safe + stall2g stop, SBDF2 exact-L predictor, ramp K = ceil(log2(M/8)), E-form Hermite starts. These were the locked E-form of Table 1 [S2.4 §2] and are retired | R32, MEM |

## OPEN — needs Sanaa

Each item below keeps the production runner's behaviour. Nothing was resolved here.

- **OPEN-0 — the spec text predates the W-form.** `E31_spec.md` v2.4 (14 Oct) still describes the locked E-form scheme of Table 1, with the ramp as the default start (§4.2). Rulings 30–41 (16 Oct) replace those elements for the W-form: start = half2, ramp K = 4 on the hot bump, the W-form step, the envelope. The reviewer has not folded them into a spec version yet. The package follows the rulings, i.e. the production runner. The spec and the rulings disagree in text until the spec is re-versioned.
- **OPEN-1 — weights set.** The integrator spec §2 names `pe_pfloor.json` plus `gatecfg/config.json` (set pe_pfloor, heat form T) as the weights. Those are the locked E-form's degree-5 set. The production W-form runs E₃, by R10-15 and R35/R36, and its exact rationals are in the code. Both are copied into `weights/` with sha256 records; only E₃ is used. Which set the package should name as "the" weights needs Sanaa's confirmation.
- **OPEN-2 — heat form.** "Heat form T" (temperature-form heat factors, `o1_gate.heat_form_install`) is an E-form element. The W-form's analogue is item 5. The documents do not say whether a temperature form carries over to the W-form's shifted solves.
- **OPEN-3 — the weak heater's reconstruction.** SPEC_INDEX v5 says "Weak heater: both reconstructions stay as arms until Sanaa rules". R13 locks linear upwind-5 on every case, and RHEMP runs only linear upwind-5. The package keeps linear upwind-5. The K family is outside the envelope (R34). It appears in the identity test only because the integrator spec §3 asks for one case per family.
- **OPEN-4 — the functional loop's Newton fallback** ([V] §4 and §9 item 3). The fallback fires only on the predicted ρ > 0.5. A functional loop that stagnates with ρ ≤ 0.5 fails at 10 corrections and halves Δt (10 of the 17 first halvings in round 1). An observed-rate trigger departs from DS §5 and needs a ruling. `+newtonk` is built (switch `newtonk`) and has not been run on these cells.
- **OPEN-5 — the tight first two-step step** ([V] §2, §9 items 1 and 4).
  - (a) The Newton guess on that step is the Hermite predictor. Every Hermite-guess attempt at hot bump 500–1000× failed. The guard-out (uₙ) cells passed. The recommendation is "guess = uₙ on the tight step only".
  - (b) The floor-accept threshold 1e-6 (1 + ‖u‖) sits at the observed 128³ floor.
  - (c) The ceiling verdict §3 asks whether this step is a "start solve" in the sense of R35.
  - Production behaviour is kept on all three.
- **OPEN-6 — attempt-record bookkeeping (v3).** It is built and tested, with no numerics change. The spec names `e31_run_x4r2_v3.py` as the production runner, but v3 has never run on ORCD. Round 1 ran `e31_run_x4r2.py` (v2). The package carries the v3 records, as the named runner does. Confirming v3 as the production bookkeeping is Sanaa's call.
- **Not scheme elements, recorded for completeness:** the "88.8°" sum-stability sentence (R39: witness or retract), the literature gate before anything is called "new" (R40), and the TG P3 150× command (R41, not approved).

## What the package changes relative to the production code

Only these:
- (i) The exact coefficients are read from `weights/rhem2_E3.json`. They are the same rationals, and every statement below the loader is byte-identical to `x4_rhem2_v3.py` (`tests/test_scheme_identity_1d.py::test_body_verbatim`).
- (ii) `rhs/jaxfluids_heat.Prob3D(cx, w)` drops the runner argument that the original never used.
- (iii) L3D finds `x3_heatpc.py` through `experiments_dir()`.
- (iv) The march (`scheme/march.py`) is the scheme-call sequence of `x4_re31_v3.run`. The entry bookkeeping (unit counts c, reference errors, step files) stays in the run folder.
