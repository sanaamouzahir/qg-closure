# PART_C: moving gas (scalar model + 1D prototype, laptop)

Read `spec/COMMON.md` first. Folder tag: `C`.

## Background (digest A1, A4, A5, C1)
With L_ac linearised about the gas at rest, the Doppler part of sound (z_N ≈ −i·Ma·y against the flow) sits in N.
Option B weights then give ρ > 1 (up to 2.1 in |z_N| ≤ 2). Two fixes so far:
- Relaxed weights (free per step): ρ ≤ 1 for |z_N| ≤ 2; fails at Doppler |z_N| > 2.12 (y = 7 at Mach 0.3); the inner
  operator becomes indefinite in a Mach-0.3 flow from acoustic CFL ≈ 5 (18–40 negative-Re eigenvalues of the
  preconditioned chord operator at counter-flow y = 2 / 3.5).
- Velocity in L (L = full Euler flux Jacobian): removes the instability for all |z_N| but its factor solve, by FGMRES
  preconditioned with the at-rest elimination, costs 13–165× the at-rest factor at θ·CFL 20–50 and fails at Mach 0.9.

## Sub-studies
C1. Limits of the relaxed weights in moving gas. 1D waves with and against uniform flow at Mach 0.1, 0.3, 0.5, 0.7,
    y swept up to failure (fine steps near the edge); frozen-at-u_n residual + floored norm (the at-rest winner);
    production caps. Plus the entropy spot at convective CFL 0.5–4. For each failure, say WHICH limit: scalar ρ > 1
    (check with `scalar_roots` at the Doppler point and with `partC4.companion`), inner-operator indefiniteness (dense
    eigenvalues of the preconditioned chord operator at N = 64, min Re), or solver stall. Give the acoustic-CFL limit
    as a function of Mach.
C2. Weights for |z_N| ≤ 3 (and 2.5). Re-run the weight search (`baseE/ewlib.py`, `partE_b4.py` pattern) with the
    target box restricted to |z_N| ≤ 3; degrees 4, 5, 6; γ_E fixed and free; also try relaxing W_d < 0 only where
    it is not needed, if justified. Hard barriers (the E9 incident: a soft penalty returned an inadmissible optimum).
    Report max ρ on the target, min Re μ, dissipation limit (acoustic CFL where Re μ = 0 on the sound locus), local
    error constant vs option B, and the pole obstruction. Then the 1D check of any new set (as digest A5's table).
C3. Advection preconditioners for velocity in L. The factor (I − θΔt L_euler) v = r. Candidates (implement in 1D,
    keep 3D portability in mind and say what each costs in 3D):
    (a) baseline: FGMRES + at-rest elimination (partE_a_factor.py);
    (b) exact uniform-flow scalar route (euler_lin.py docstring): S_p p' = [1 − g²(c² − u²)D₂]p' + 2guD p', then the
        advection inverse (1 + guD)⁻¹ — with the local u as preconditioner for variable u;
    (c) approximate factorisation / ADI-type: (I − θΔt A_adv)(I − θΔt L_ac), each factor cheap (advection by an
        upwind or central banded solve per line; acoustic by the elimination), FGMRES fixes the O(Δt²) splitting error;
    (d) flow-direction Gauss–Seidel / LU-SGS sweeps on the advection part;
    (e) your own ideas. Measure iterations and cost (units: one at-rest factor; and one L_ac application) at Mach
        0.05 / 0.3 / 0.9, θ·CFL 1, 5, 20, 50, uniform background and the heater-like background with heat (as
        partE_a_factor.py). Then put the best one into a 1D step with velocity in L and run the moving-gas waves and
        the spot (frozen-at-u_n residual), option B weights and relaxed weights.
C4. Hybrid routes, e.g.: (i) L = L_ac + ū·D with ū = the domain-mean velocity (uniform; exact FFT/periodic inverse in
    1D) so only the velocity fluctuation stays in N; (ii) velocity in L but the factor solved loosely (τ 1e-1), since
    M is only a preconditioner; (iii) relaxed weights + velocity in L. Scalar model first (does ρ stay ≤ 1 for the
    residual Doppler part?), then 1D.
C5. U5 (digest Unreconciled): counter-flow Mach 0.3, y = 2, relaxed weights: measured 0.9713 vs linear prediction
    0.9608 (1.1% apart), attributed to a mode-mixing transient without proof. Resolve: project the march onto the
    companion matrix's eigenvectors (both acoustic families and the entropy mode), run 60+ steps, compare per-mode
    ratios with the eigenvalues.

## Literature
Advection preconditioning (ADI/approximate factorisation, LU-SGS, line-implicit, physics-based preconditioning) is
prior art; PART_L is shortlisting it into docs/papers/. State how our variant differs.

## Deliverable
`report/parts/PART_C.md`: per-test format; end with a recommended route for moving gas and its Δt limit as a
function of Mach, and its cost.
