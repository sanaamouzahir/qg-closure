# E27 lane O1 — new weights by step-defect design (sub-spec, written before running)

Lane O1 of the weekend orders (experiments/E11_overnight_autonomy/report/WEEKEND_ORDERS_20261009.md). Rulings in force
(2026-10-09): judge candidates only in 3D on the E27 A4 cell; design objective = the step defect, small uniformly on
x ∈ [−2000, 0]; keep the x → 0 values (μ unchanged), 7/1440, ρ ≤ 1 on the option-B map to z_L = −2000; put the
4443 Route-2 set into the 3D cell.

## 1. The 3D cell (unchanged from A4)
Taylor–Green 128³, Δx = 1/128, linear reconstruction weights (0.1, 0.6, 0.3), h_RK3 = 1.0200e-4 (heat-limited),
t0 = 1.2000250, window 400 h_RK3 (T = t0 + 0.0408), Δt = 10 h_RK3 = 1.020e-3 (39 steps) and 20 h_RK3 = 2.040e-3
(19 steps); start interval = RK3 at h_RK3; error = scheme norm vs E17's certified RK3 h/4 reference at 400 h; order =
log2(e(20×)/e(10×)). Scheme = E26 arm 'gt' (adopted configuration) with ONE change: the weight set.

**Cheap application (code/o1_gpu.py).** The candidate set is used exactly like the production set: the polynomials
E, P, EW_{n+1}, EW_n, EW_{n−1}, EW_d (real coefficients, degrees ≤ 5, 4, 5, 4, 4, 5) are applied by Horner in the
E-multiplied form (the e8_weights module attributes swapped in memory; no Krylov). The heat preconditioner follows
the denominator: E = Π_j (1 − x/p_j); a real pole r → the production 6c factor solve with shift 1/r; a complex pair
p, p̄ → ONE complex 6c solve, [(I − X/p)(I − X/p̄)]⁻¹ v = 2 Re[A (I − X/p)⁻¹ v], A = 1/(1 − p/p̄) (partial fractions;
COCG on the frozen-κ energy row with the complex Jacobi diagonal + one exact-L Richardson correction with the complex
shift, exact L of a complex vector = L Re + i L Im). Cost per preconditioner application for 2 pairs + 1 real: 2 complex
+ 1 real solves (production: 5 real).
Smoke per set (GPU, real 128³ operator at u_0, Δt = 20 h): partial fractions vs product form (two complex solves per
pair) ≤ 1e-9 at τ 1e-12; E(X_κ) M⁻¹ v = v on the energy row ≤ 1e-8; the Taylor/joint conditions of the installed
coefficients recomputed; one scheme step finite with an E1/S0 stop. Laptop: code/test_o1_prec.py (numpy stand-ins:
the same identities to 1e-14, and the 6c quality of the Route-2 apply = the production 5-factor apply).
Recorded per cell: error at 400 h and along the window, order, raw f calls (steps + start), wall s, stop clauses, passes,
inner iterations, preconditioner solves (real / complex) and CG iterations.

## 2. Design objective (laptop)
Step: E u_{n+1} − Δt (EW_{n+1}) N_{n+1} − Δt² (EW_d) Ṅ_{n+1} = P u_n + Δt (EW_n) N_n + Δt (EW_{n−1}) N_{n−1}.
Defects (functions of x = Δt λ, divided by E):
- R_P(x) = P/E − e^x;
- R_0 = (n1 + nn + nm)/E − ψ0, R_1 = (−nn − 2nm + nd)/E + ψ1, R_2 = (nn + 4nm)/(2E) − ψ2, R_3 = (−nn − 8nm)/(6E) + ψ3,
  ψ_m(x) = (1/m!) ∫₀¹ e^{xσ} σ^m dσ (the joint moment residuals; all identically zero for the exact φ-weights).
- The local defect on a smooth solution u(t_n + sΔt) = Σ a_J s^J (N = u' − Lu): D_J(x) = 1 − [R δ_J0 + W1(J − x) +
  Wn(δ_J1 − x δ_J0) + Wm(J(−1)^{J−1} − x(−1)^J) + Wd J(J − 1 − x)], J = 0..3 (zero for the exact set). D_J is a fixed
  combination of R_P and x·R_m — it shows that R_m enters the step multiplied by x.
Objectives tried (each a minimax over a dense grid of [−2000, 0], linear program in the numerators for a given E;
E from the poles by Nelder–Mead over pole positions, many starts):
- O-a: max_m sup_x |R_m(x)| (absolute; Sanaa's ruling), with sup |R_P| as part of the max;
- O-b: O-a with a small-|x| weight w(x) = (|x|/(|x| + x_c))^q (forces Taylor-like accuracy at small |x|, where most of
  the 3D solution content lives), x_c and q scanned;
- O-c: max_J sup_x |D_J(x)| (the x-weighted local defect), optionally with the same w(x).
Constraints in every design: the ten joint conditions at x = 0 (keeps 29/48, 5/12, −1/48, −1/8 → μ unchanged);
P = T4(E e^x) (order condition); W_d ≤ 0 on the grid; degrees n1 ≤ 4, nn, nm ≤ 4, nd ≤ 3 (W → 0 as x → −∞); after
the design: ρ ≤ 1 + 1e-6 on the option-B map extended to z_L = −2000 (b3_checks grid); the Hermite interpolant is
not touched, so 7/1440 holds automatically. Extra Taylor conditions at 0 are an optional knob.
Pole structures: 2 complex pairs + 1 real (Route 2); 1 pair + 3 real; repeated real (Route 1, reference); 2 pairs + 1
real with the pair repeated (one distinct complex shift); degree-6 denominators only if degree 5 stalls (needs a
formula patch — declared then).

## 3. Ranking (laptop) and selection
- Accuracy: sup and profile of |R_m|, |R_P|, |D_J| over x; scalar Prothero–Robinson model (code/a2_scalar.py: λ_L =
  −1e4, λ_N ∈ {0, 0.3i}, ω ∈ {1, 10}) at |x| = 2 … 2000; error relative to the exact set and to the running set.
- Cost: preconditioner solves per application (real = 1, complex = 1 complex), and the factor condition numbers
  max_x |1 − x/p| over [−|x|max, 0] (CG iterations ~ their square root).
- Send the best 2–4 into the 3D cell (results/O1/sets/<name>.json; each set carries its design record).

## 4. After a set reaches order ≥ 3.5 on Taylor–Green 128³
The gate of the weekend orders (error ladders on weak and strong heater 128³, guarded stepping to each case's ceiling,
answer checks at two cells per case with deterministic GPU reductions, cost-at-target-error vs RK3 and the corrected
split), written to E27_order4_recovery/GATE_STATUS.md; then E26 unpaused with the new weights (HOT_64 → ii5g) and
E25 BAND_VALIDATION_TODO. Separate spec addendum before any of it runs.

## What does not change
Step structure, L, slope, residual, chord, GCRO, E1 + guard, fail-safe, caps, ε values, linear weights, predictor,
start interval, error estimate. One change per 3D arm: the weight set (its preconditioner factors follow it).
