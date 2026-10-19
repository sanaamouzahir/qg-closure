# Response to the lanes' report of 16 Oct (A1–A10, B1–B4, C, D) — run triage, answers, what changes

*Claude for Sanaa, 16 Oct 2026, 13:30. Read against: the lanes' detailed summary and the inventory/key-formulas note.
Companion: `RHEM2_DEPLOY_SPEC.md` (rev. 16 Oct, corrections in §F below), `bench1d/BENCH1D_REPORT.md`, `bench1d/CHEAPER_AND_NOVELTY.md`,
`SUM_STABILITY_PROOF.md` §10.*

The single most important fact in the report: **everything the lanes ran in production is still the E-form with L at uₙ and
Newton–Krylov corrections** (their "residual form" note: G_E = −E(X)·G_W, stiff modes weighted by |E(x)| = 3·10⁷ at
x = −1000 for the cubic, 5·10¹¹ for the locked). Most of the failures they report — the one-step start stalling at
0.03–0.04 of its residual on the hot bump, the blast replay stalling at 0.30 with contraction 1.00004, the "accepted
error growing like x^2.5", the 7–11× wall gap to the split method (45–60% of it tangents), and very probably the first
order on the strong heater — are what that formulation does at large |x|. The production form in the spec (W-form,
one shared action per vector, L at the predictor, functional corrections) is not in any of their numbers yet; their
"two-stage Hermite scheme in residual form, round 1" is the first run of it and is the run that matters.

---

## A. Run triage — what stays, what is superseded, what stops

| run (their list) | status | why |
|---|---|---|
| **Two-stage Hermite (W-form) round 1** — hot bump 500×–3000×, strong heater 450×–3000×, weak heater 300×/900×, with ablations | **KEEP, first priority — but update it to the production form before launch** (§D): functional corrections with the local contraction test and Newton–GMRES fallback, one shared E⁻¹ action per vector, L at the predictor, sharp embedded estimate, two-half-step start, inner heat-solve tolerance per §F.3. Keep the ablations (no second-derivative term; no Hermite predictor; bound-form estimator; preconditioned-residual stop). | This is the only run that tests what the spec describes. It also decides the strong-heater first-order question (§C.1). |
| Cubic denominator ceiling run — hot bump 64³ 2000×/2450× (+3000×, 128³ 2450×) | **KEEP** (1.3 GPU-h) | Final acceptance of E₃ needs the ceiling; the accept/reject rule as they wrote it is right. But run it in the W-form, not the E-form: an E-form failure at 2000× would tell us about the solver, not the denominator. |
| L at the predictor — strong heater 450×/1000×/2600× | **SUPERSEDED** — folded into round 1 (it is part of the production form). Run it only as an ablation inside round 1 if budget allows. | |
| Tolerance-ladder relaunch (E-form, F = 0.01/0.001, 2.6 GPU-h) | **SUPERSEDED** — do not relaunch. | It asks whether tightening the E-form stop restores the order on the strong heater. The W-form round 1 answers the same question at a quarter of the cost and in the form we will actually use. If round 1 still shows order 1 there, then run an F-ladder *in the W-form*. |
| Left-preconditioning check (E-form) | **STOP** | The E-form is retired for production (cond ~ |x|³). |
| Residual-form record follow-up (W-form error at acceptance) | **KEEP, cheap** (its finished cells already say the accepted error grows like x^2.5 in the E-form — that is the finding; the follow-up should re-measure it in the W-form round 1, where the stop rule is against the sharp estimate). | |
| Multigrid follow-up | **KEEP**, with one addition: the predictor's solve must use the same multigrid (A4 caveat: up to 280 CG iterations per step there today). In the production form the predictor is one E⁻¹ action — the same solves as everywhere else. | |
| Positivity-damping follow-up | **SUPERSEDED** by the W-form + admissibility guard (predictor guard → linear extrapolation → uₙ). Re-open only if round 1 shows inadmissible iterates. | |
| Estimator ladders (finished) | **DONE** — result adopted: sharp (rational) estimator tracks the true error to 0.99; bound form overstates by |x|³/35. This is exactly what the production stop rule uses. | |
| Taylor–Green P9 with the Hermite predictor (finished) | **DONE**; keep the result (first-pass residual 2.2·10⁻⁴ vs 3.2·10⁻³ for SBDF2). The factored x = 0 operator (1 − az)(1 − āz) on the *full* Jacobian is the one idea in the report I want to carry further, as the preconditioner of the Newton fallback for acoustic stiffness (§D.3). | |
| Hot-bump one-step-start study (17/17 fails, E-form) | **DONE**; verdict superseded by the start decision (§B.10). | |
| Start study: TG P3 half-step 150× rerun (blocked by permissions) | **Sanaa's call** — one cell, finishes the start table; if she approves the command it is worth running. | |
| WENO fix rerun, blast replays (8 held), slab start move | **STOP** (§C.6): shocked, limiter-governed cases are outside the scheme's envelope; record the ceilings (cloud 10×, blast 5×, slab 10×) as limitations and spend nothing more there. | |
| FFT preconditioner, looser-tolerance arms (A7) | **DONE/STOP** — multigrid wins; looser F does nothing (every step already stops at the earliest pass). | |
| Laptop: single-precision heat CG (running) | **KEEP** (free; no error change so far — a wall win for the multigrid solves). | |
| Laptop: stability map of the degree-4 denominator | **SUPERSEDED** by `c20`/`c21` (done: the only sum-stable single-real-pole member is γ = 0.5728, error constant 5.3× E₃; cost in 1-D 1.1–1.5× E₃). Send them the two scripts instead. | |
| Laptop: 94 finite-difference cost-arm lines | **STOP** — the production form uses 3 exact tangents per step; FD arms are moot. | |
| Laptop: 6 KH/cloud marches, 4 small replays | KH marches: keep (they measure the acoustic ceiling, §C.2). Cloud and replays: stop (§C.6). | |

## B. Answers to the ten open decisions

1. **One Hermite step vs cost rule on TG 128³** — moot: the start is the two half-steps (10). Accuracy wins; the half-steps cost equal or fewer f everywhere.
2. **Slab** — neither. It is a limiter-governed case; judge it as a documented limitation (ceiling 10×), do not move its start, and keep it out of the cost tables (its reference is not converged anyway).
3. **TG P3 half-step 150× rerun** — needs Sanaa's approval of the command; one cell, worth it if she wants the start table complete.
4. **Table-generator fix (e31_tables.py:1002)** — yes, fix it; the slab then appears as "limitation", not as a cost row.
5. **WENO-fix rerun** — no (0 of 10, 2× the cost where it finishes, ceilings unchanged).
6. **8 held blast replays to ORCD** — no. The blast is out of envelope (§C.6); its replay reproduces a hard stall of the E-form (contraction 1.00004 at 0.30 of the residual), which the W-form removes or not — round 1 will say, at far lower cost.
7. **Ramp on the hot bump** — keep the ramp as the fallback, but round 1 runs the two half-steps there in the W-form. The one-step failures (17/17) were E-form stalls, not a property of the start.
8. **Spec errors** — all four addressed in §F: amplification table (was wrong; corrected 15 Oct 20:20, the copy they have is stale), large-|x| limit of W_d is −1/x² (my error, fixed), "exactly" stands with the proof (and the test they should run, §C.3), the "5× bound-form penalty" is my hot-spot measurement of the *stop rule* with the bound form, stated precisely now.
9. **Stop rule, |M⁻¹G| ≤ 0.1·e_est (1 correction) vs the contraction-rate rule (2)** — in the W-form with functional corrections the two cost the same: my second correction *is* their extra residual evaluation (one action), and the update it buys is free (δ = −G). Keep the contraction-rate rule as production (it also yields the rate ρ that decides Picard vs Newton); run theirs as the ablation they already planned. In the E-form their rule is cheaper by one preconditioner solve; irrelevant once the E-form is retired.
10. **Which start** — **two half-steps** of the one-step Hermite (Padé (2,2)) member: the only start that matched ramp/oracle accuracy on all four cases at equal or fewer f. Nothing else locks until round 1 confirms it in the W-form on the hot bump.

## C. What the report changes, and what it confirms

### C.1 Changes / makes me reconsider
1. **The strong heater's first order (A6) and the conductivity-dependent order loss in 3-D TG (B2).** Not seen in 1-D (orders 3.7–4.9 on five problems, including 3× conductivity in their own 1-D arm). The report's own numbers point at the solver: the accepted W-form error grows like x^2.5 (8.8·10⁻⁸ → 1.2·10⁻⁵ from 450× to 2600×), i.e. the E-form stop accepts a per-step error that scales with the stiffness, not with the step. Exact weights change nothing (B2) — so it is not the rational approximation. Round 1 (W-form, stop against the sharp estimate) decides; I am also running the 1-D E-form at 8–32× conductivity to see whether the loss reproduces there (§D.2). If round 1 still shows first order, the next suspects are the frozen-L error in 3-D (κ = κ₀T³ changing faster than in 1-D) and the start.
2. **The acoustic ceiling (A3: Kelvin–Helmholtz hits the ceiling at acoustic CFL ≈ 3.7 on both grids; my 1-D P5 smoke test: ≈100 Krylov vectors per step with stiff acoustics in N).** For a compressible code with L = heat only, the practical step ceiling is the Newton solve on the acoustic part of N, not the scheme's stability. Proposition W says why: the contraction is governed by Δt‖J − L‖, and the acoustics live in J − L. This changes the positioning (§E) and sets the next engineering item: a preconditioner for the acoustic part of the fallback — the lanes' own factored operator (1 − az)(1 − āz) with the full Jacobian is the candidate (§D.3).
3. **Cost accounting**: one exact tangent = 2.3 f in a real run (A10); our 1-D model charged 1. The production form uses 3 tangents per step (predictor Ṅₙ is cached, the ρ test is one, the estimate reuses the next level's), so the correction is +4 f-equivalents per step — small. In the E-form Newton–Krylov they run today it is 3 tangents *per Krylov vector*: 15–80 per step. That is the 45–60% of wall they measured, and it is what the production form removes.
4. **Inner solve tolerance**: they converge each heat solve to 10⁻³ (A4). Fine for a preconditioner; not for the E⁻¹ action of the W-form, which is the operator itself. Rule in §F.3.
5. **The predictor's solve is unpreconditioned today** (280 CG iterations/step). In the production form it is one E⁻¹ action, same multigrid.
6. **Start-up**: the spec's one-Hermite-step start is withdrawn; two half-steps replace it (§B.10). I am re-testing both in 1-D in the W-form to separate "start is bad" from "E-form stalled" (§D.1).

### C.2 Confirms
- Cubic ≥ locked on the hot bump (A2): error 0.90–0.99×, 40–62% fewer heat-CG iterations, 25–36% less wall, 200×–1000× — the choice of E₃.
- Degree 3 minimal, degree 2 infeasible (A9) — the feasibility lemma.
- Multigrid solvability: 3–5 CG iterations per heat solve over a 52× range of step size, same on 64³ and 128³, wall −78% (A4) — the "only heat solves" premise and the weight 5 per solve.
- Sharp embedded estimator tracks the true error to 0.99; bound form overstates by |x|³/35 (their ladders; my 0.84–1.29 and ~10³) — the stop rule's input.
- One exact correction gives the full-Newton error at orders 3.89–4.00; dropping the Hessian term from the tangent keeps order 4 (A9) — my abl-PC1/abl-noHess.
- The Hermite start is the Padé (2,2) form with start order 5 (A9) — my one_step coefficients.
- Raw-f advantage where the split's step is limited: ours/split = 0.08–0.33 on TG P3, KH, TG 128³ (A5) — the regime the scheme is for; and ours/split = 1.1–1.8 on the strong heater where it is not — the same picture as my 1-D ARK3 comparison.
- Their laptop twin: W-form exact to 4·10⁻¹⁴ where the E-form stalls at |x| ≥ 435 — the conditioning finding.

### C.3 One disagreement to settle with numbers, not words
"Sum-stability: the cubic holds to 88.8°; 'stable exactly on the half-plane' is not supported." Theorem D‴ proves it for every z_L with Re z_L ≤ 0 (the lane confirmed the proof on 15 Oct). The 88.8° is their numerical certificate's margin: at angles → 90° the region's boundary approaches the line Re(z_L + z_N) = 0 and max|ζ| → 1 from below, so any test demanding |ζ| ≤ 1 − margin fails near the axis. My scan (`c20_single_pole.py`: 20 000 random (z_L, z_N) with Re(z_L + z_N) < 0, |z| from 10⁻² to 10⁴) gives max|ζ| = 1.000000, attained on the boundary. A targeted scan of the contested band (16 Oct, 13:00): 99 099 points with z_L within 2° of the imaginary axis
(|z_L| from 10⁻² to 10⁴, Re(z_L + z_N) = −10⁻⁶|z_L| … −0.1|z_L|, Im z_N up to ±3|z_L|) give max|ζ| = 0.99999999; z_L exactly
on the imaginary axis (90°) with Re z_N < 0 gives the same. Ask them for one (z_L, z_N) with Re(z_L + z_N) < 0 and
|ζ| > 1 + 10⁻⁹; if none exists, the sentence stands.

## D. Add-ons adopted, and the 1-D tests I am running on them (results appended as §G when done)

1. **Two-half-step start** (from the lanes' start study) — adopted into the production form; 1-D test: exact start vs one Hermite step vs two half-steps, heater and hot spot, W-form, all N. Expected: both Hermite starts work in the W-form (the hot-bump failures were E-form stalls); the half-steps have 1/16 the start error.
2. **E-form at high conductivity, 1-D** (to test the first-order hypothesis): heater with κ₀ = 1, 8, 32, E-form vs W-form, orders from the ladders. If the E-form loses order at high κ₀ in 1-D and the W-form does not, the strong-heater first order is the solver.
3. **Acoustic preconditioner for the Newton fallback** (from their P9 finding): on the 1-D low-Mach heater (P5, c = 200), precondition the fallback GMRES with the factored x = 0 operator of the full Jacobian, (I − aΔtJ)(I − āΔtJ), a = 0.3021 + 0.1837i. In 1-D the two complex solves are dense; I will count them separately (they are not heat solves — a 3-D code needs an acoustic solver for them). Question answered: does it remove the ≈100-Krylov-vector cost per step, and at what tolerance does SANAA then beat ARK3 at its acoustic CFL?
4. **Tangent weight 2.3** in the counted cost: added as a second weight in the F9-type sensitivity (counters are in every CSV; nothing is rerun).

## E. Novelty — what I can and cannot say after a literature pass (16 Oct)

I searched for the closest prior work; the honest position is below. I cannot be 100% sure of novelty from a web pass — nobody can — and I recommend the lanes' library pass on the four items marked ▲ before anything is written as "new".

**Closest prior art.**
- *ETD / ETDRK with rational approximations of the exponential and φ-functions*: Padé (0,2), (2,2), (0,4) and real-distinct-pole approximants inside Cox–Matthews ETDRK4 — Voss & Khaliq (1996, RDP approximants), Yousuf (2009, ETDRK4-Padé(2,2)), Khaliq, Wade, Kleefeld and co-workers (2009–2016), Asante-Asamani, Kleefeld & Wade (2020, 2025), and the 2025 arXiv paper 2507.01245 (ETDRK4 with a quartic real-distinct-pole denominator: 16 shifted solves per step, explicit in N, L-acceptability by the maximum-modulus argument). **Same idea at the kernel level** (replace φ by rational functions → shifted solves) — **different scheme**: Runge–Kutta, explicit in the nonlinearity (bounded stability region in z_N), degree ≥ 4 denominators chosen to approximate e^x/φ to the scheme's order, 8–16 solves per step.
- *Exponential multistep methods*: Nørsett (1969), Calvo & Palencia (2006), Hochbruck & Ostermann (2011, Adams-type, including implicit Adams–Moulton-type variants) — exact φ-functions, no rational realisation, values-only data (no Ṅ).
- *Second-derivative / Hermite–Obreschkoff multistep*: Enright (1974), Hojjati et al.; our x = 0 limit is Enright's k = 2 formula exactly. Fully implicit, no splitting, no exponential/rational weights.
- *Restricted Padé / single-real-pole approximants*: Nørsett (1974), Nørsett–Wolfbrandt; our R₄ member has its γ at a zero of the Laguerre polynomial L₄ exactly as in that theory.
- *REXI / uniform-in-time rational approximants with shared poles* (Haut et al. 2016; Börner & Güttel 2025 for linear Maxwell): rational approximation of the exponential for linear problems, no multistep time stepping, no nonlinear term.

**What is new, as far as this pass can tell.**
1. ▲ The construction: a two-step Hermite exponential multistep formula (N at three levels + Ṅ at the new level) whose weights are rational functions with **one shared denominator fixed by the formula's own strict order conditions** (feasibility lemma: degree 3 minimal, a one-parameter family, Laguerre structure for real-pole members) — rather than by approximating e^x or the φ's separately. I found no rational-weight exponential *multistep* method in the literature, and none implicit in N.
2. ▲ **Theorem D‴**: for the cubic member, stability on the split scalar test equals the unsplit problem's half-plane for every complex z_L with Re z_L ≤ 0. For IMEX multistep (Frank–Hundsdorfer–Verwer 1997, Ascher–Ruuth–Wetton 1995) the regions are bounded in z_N; for ETD-Padé/RDP schemes likewise; I found no split-stability result of this form for an order-4 scheme implicit in N.
3. **Proposition W** and the production solver built on it: the W-form operator is within (29/48)Δt‖J − L‖ of the identity independently of ‖L‖; functional corrections with a one-tangent local contraction test and a Newton–GMRES fallback; the sharp embedded estimate as a rational action. (Estimator-coupled stopping itself is CVODE practice — not claimed.)
4. Side results: the locked degree-5 denominator is not A-stable in L (|P/E| = 1.127 on the imaginary axis), the cubic family has no real-pole member, and R₄ (one 4-fold real pole) exists at 1.1–1.5× the cost.

**What is explicitly not claimed**: replacing φ-functions by rational functions with shifted solves (Khaliq et al.); exponential multistep methods (Hochbruck–Ostermann); second-derivative multistep formulas (Enright); restricted Padé denominators (Nørsett); estimator-coupled Newton stopping (CVODE).

**Before "novel" is written anywhere**: the lanes should (i) check the two ▲ items against Hochbruck–Ostermann 2011 §5 (implicit exponential Adams–Moulton) and against any "exponential Hermite" or "two-derivative exponential" paper after 2015, (ii) check whether anyone has proved an "unsplit half-plane" stability result for a scheme implicit in N (search terms: *stability of exponential integrators under splitting*, *IMEX exponential*, *exponential Rosenbrock stability region*), and (iii) read 2507.01245 §3 closely — if a reviewer will see us as "ETD with rational functions", the paper must open with the difference (multistep, implicit in N, minimal degree, Theorem D‴).

## F. Spec corrections (applied to `RHEM2_DEPLOY_SPEC.md` today)

1. §9(b) amplification table — the 19:50 copy was wrong (stale-cache bug in the test helper); corrected 15 Oct 20:20 with the closed-form characteristic polynomial they can check in one line. The copy the lanes hold is the stale one.
2. §2 large-|x| behaviour: W₁ → −1/x, **W_d → −1/x²** (not −1/x), P/E → −2/(3x). My error.
3. §3 inner tolerance: the E⁻¹ action is the operator, so each heat solve is converged to relative residual min(10⁻³, 0.05·θ·e_est/‖u‖) with a floor of 10⁻¹⁰, or the solves are wrapped in FGMRES; a 10⁻³ inner tolerance is only acceptable when the action is used as a preconditioner (never in the production form).
4. §3 the predictor's action uses the same multigrid (it is the same solves).
5. §7 start-up: two half-steps of the one-step member, not one step.
6. §10 cost: add the measured tangent weight (2.3 f) next to the counted one; log both.
7. §5 note on the "5× bound-form penalty": it is the hot-spot measurement of the *stop rule* fed with the bound-form estimate (N = 16: error 9.0·10⁻⁴ against 1.7·10⁻⁴ with the sharp form); it is not a statement about the estimator's own accuracy, which they measured (|x|³/35 overestimate) and I confirm.

## G. Results of the 1-D tests of §D (16 Oct, 13:20–14:10; W-form production scheme unless stated; `bench1d/startup_1d.csv`, `eform_1d.csv`, `log_stale.txt`, `rows_p5_lowmach64.csv`)

### G.1 Start-up: exact reference start vs one full Hermite step vs two half-steps

| case | N | exact start | one Hermite step | two half-steps |
|---|---|---|---|---|
| heater | 4 | 1.62·10⁻³ | 2.08·10⁻³ | 1.65·10⁻³ |
| heater | 16 | 2.38·10⁻⁵ | 2.41·10⁻⁵ | 2.38·10⁻⁵ |
| heater | 64 | 1.41·10⁻⁷ | 1.41·10⁻⁷ | 1.41·10⁻⁷ |
| hot spot | 4 | 2.75·10⁻³ | 8.13·10⁻³ | 4.54·10⁻³ |
| hot spot | 16 | 1.67·10⁻⁴ | 6.36·10⁻⁴ | 2.79·10⁻⁴ |
| hot spot | 64 | 8.26·10⁻⁶ | 2.93·10⁻⁵ | 1.16·10⁻⁵ |
| hot spot | 128 | 1.67·10⁻⁶ | 4.87·10⁻⁶ | 2.07·10⁻⁶ |

- In the W-form **both** Hermite starts converge at every step size on both problems (the hot-bump 17/17 failures were
  E-form stalls, not a property of the start). On the heater the two half-steps reproduce the reference start to three
  digits; one full step is within 1–28%.
- On the hot spot (violent initial transient, κ contrast 64 relaxing in the first steps) the one-step start carries
  3–4× the error at every N, the two half-steps 1.2–1.7×. So: **two half-steps as the default; keep the ramp on the hot
  bump** (their decision 7) — a ramp is the right start where the first step sits in a transient, and it is cheap.
- Cost of the start: ≈ one extra step solved to 10⁻⁹ (Newton–GMRES; 230–900 Krylov vectors at the coarsest steps). A
  production-style (functional-first) start loop was tried and **rejected**: it failed on the hot spot at several N
  (GMRES non-convergence); the start solves stay damped full Newton to 10⁻⁹.
- **Ramp start** (their definition: substeps Δt/2ᴷ, Δt/2ᴷ, Δt/2ᴷ⁻¹, …, Δt/2, each a one-step-member step; K = 4 or 6):

| case | N | exact | two half-steps | ramp K = 4 | ramp K = 6 |
|---|---|---|---|---|---|
| hot spot | 4 | 2.75·10⁻³ | 4.54·10⁻³ | 2.79·10⁻³ | 2.77·10⁻³ |
| hot spot | 16 | 1.67·10⁻⁴ | 2.79·10⁻⁴ | 1.70·10⁻⁴ | 1.69·10⁻⁴ |
| hot spot | 64 | 8.26·10⁻⁶ | 1.16·10⁻⁵ | 8.42·10⁻⁶ | 8.42·10⁻⁶ |
| hot spot | 128 | 1.67·10⁻⁶ | 2.07·10⁻⁶ | 1.70·10⁻⁶ | 1.70·10⁻⁶ |
| heater | 4 … 128 | — | within 2% | within 1% | within 1% |

  The ramp matches the reference start to 1–2% on the hot spot where the half-steps carry 1.2–1.7×; K = 6 buys nothing
  over K = 4. Its one-off cost is K+1 small solves (≈ 3 000–5 000 f-equivalents here, i.e. the cost of 1–2 regular steps
  at the coarsest N). **Recommendation, final: ramp K = 4 on the hot bump and any case whose first step sits in a
  transient; two half-steps on smooth starts; damped full Newton for the start solves.** (Spec §7 updated.)

### G.2 The E-form does not lose order in 1-D (exact inner solves)

Heater at κ₀ = 1, 8, 32 (|x| up to ~10⁵), N = 8…256, observed order from the three finest points:

| κ₀ | W-form production | E-form, L at uₙ, E⁻¹ preconditioner (their production) | E-form, L at the predictor |
|---|---|---|---|
| 1 | 3.98 | 3.93 | 3.95 |
| 8 | 3.96 | 3.96 | 3.96 |
| 32 | 3.96 | 3.96 (GMRES fails at N = 8) | 3.96 |

Errors are identical to three digits across the three forms; the E-form costs 3–9× more (20–40× the Krylov vectors)
and fails at the largest step at κ₀ = 32. **So the E-form residual by itself does not produce first order when the inner
solves are exact.** What differs in their production: inner heat solves at 10⁻³ inside the E⁻¹ preconditioner, the stop
rule on the E-form residual, the 3-D discretisation — and the data handling below.

### G.3 The strongest lead for the strong heater's first order: N_{n−1} not re-formed with the current L

If N_{n−1} is stored from the previous step (formed with L_{n−1}) instead of being re-formed as f_{n−1} − L_n u_{n−1} with the
current L_n, the two-step formula is inconsistent by (L_n − L_{n−1})u_{n−1} = O(Δt)·‖Lu‖ per step. In 1-D (heater, N = 64):
the step error goes from 2.2·10⁻⁷ to 3.9·10⁻⁵ at the first affected step, then grows linearly (≈ 6.5·10⁻⁵ per step — **first
order**), and the run blows up at step 20 of 64 once the conductivity contrast has grown. The effect scales with ‖Lu‖, i.e.
with the conductivity — the B2 trend — and is independent of the weights (exact φ or rational) — the B2 finding.
**Ask the lanes to check one line of code: how N_{n−1} (and Ṅ_n = (Jf)_n + f_t − L_n f_n) is formed.** Store f and Jf + f_t at
the history levels, never N or Ṅ. It is the cheapest test in the whole list and, if it is the cause, it also explains the
grid-dependent ceilings on the weak heater and hot bump.

### G.4 Stiff acoustics in N (P5: low-Mach heater, c = 200, M = 64, error on the full state at T)

| scheme | result |
|---|---|
| ARK3 (IMEX-RK) | unstable to N = 256 (acoustic CFL), then 2.5·10⁻⁶ at N = 512 (C = 11 800), 3.3·10⁻⁷ at N = 1024 |
| ETDRK4 | same stability limit as ARK3; 11× ARK3's cost |
| SBDF2 | unstable at every N to 4096 (the explicit AB2 part has no imaginary axis in its region) |
| BDF4 | 4.2·10⁻⁴ at N = 4, then diverges from N = 32 (A(73°): the imaginary acoustic spectrum is outside its region) |
| ROS3P | error plateau 7·10⁻⁵ from N = 16 to 128 (unresolved ringing), 8·10⁻⁷ only at N = 2048 (C = 430 000) |
| exprb43 | exact on this linear problem (φ of the full Jacobian: not a heat solve) |
| **SANAA**, hybrid, no fallback preconditioner | stable at every N; error plateau 7–11·10⁻⁵ for N = 8…64, 2.3·10⁻⁵ at 128, 1.0·10⁻⁵ at 256; ≈ 50 Krylov vectors per step: C = 9 800 (N = 8) … 270 000 (N = 256) |
| **SANAA + chord-J fallback preconditioner** (I − aΔtJ)(I − āΔtJ), full J | identical errors; Krylov per step 13 → 3; C = 3 000 (N = 8) … 68 000 (N = 256) **plus** 2 complex full-Jacobian solves per Krylov vector (186 … 2 592 per run — not heat solves) |

Reading: the unconditional stability holds (SANAA is the only scheme besides exprb43 that runs at every step size), but
the error on the full state is floored at ~7·10⁻⁵ by the unresolved acoustic ringing until the acoustics are resolved,
and at that point ARK3 at its own CFL is both more accurate and 6× cheaper. The lanes' factored x = 0 operator cuts the
fallback's Krylov count 4× — it is the right preconditioner for the acoustic part — but it needs complex shifted solves
with the full Jacobian, which a heat multigrid does not provide. **Conclusion for the positioning: SANAA is a scheme for
conduction-stiff problems (L = the heat operator). In a compressible code it should be run at acoustic CFL ≲ 1.6 (the
functional-correction regime of Proposition W), where it competes on the conduction stiffness alone; beyond that the
Newton fallback is stable but not economical without an acoustic solver. The KH ceiling at acoustic CFL ≈ 3.7 in A3 is the
same phenomenon seen from the E-form side.**

### G.5 Estimator cadence (the next cost item on the hot spot) — rejected
Refreshing the embedded estimate every 2nd step saves 5–11% on the heater and the hot spot with errors unchanged to four
digits, but changes the error by +37% at one point of the Burgers steep front (the estimate moves too fast there). By the
2-digit rule it is not adopted; the production form keeps one estimate per step. (Every 4th step: also unstable in cost.)

### G.6 Clean wall times
Two idle sequential passes agree to a median ratio of 1.02 (extremes 0.38/1.62 from scheduler noise; the figures use the
per-run minimum). The locked figures (`L_error_vs_cost.png`) are now on these timings.
