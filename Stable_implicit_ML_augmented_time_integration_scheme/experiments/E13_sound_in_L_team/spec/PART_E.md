# PART_E: cost of the sound-in-L step against the heat-only step, and the largest stable Δt (1D, laptop)

Read `spec/COMMON.md` first. Folder tag: `E`.

## Background
Sound in L should lift the acoustic cap of the heat-only scheme (GPU: Δt ≈ 0.85–1.42 h_RK3 on seeded waves, digest B1)
at the price of a costlier preconditioner (one elimination factor = 2.6–3.9× a heat-only factor, five per M⁻¹; digest
A2). Nobody has yet compared the two steps head to head at equal Δt on the same problem, with heat present.

## Tasks
E1. A 1D f WITH heat: add the energy-row conduction term ∇·(κ∇T), κ = κ₀T³, to the 1D Euler f (copy `euler1d.py` to
    code/E/ and extend; use the CENTRAL4 face interpolation and 4th-order face gradient of `lac1d.Lk`, so the exact
    heat Jacobian is consistent with lac1d's heat operator). Verify: the heat part's Jacobian vs FD, conservation.
E2. Two steps on identical problems and Δt:
    - heat-only step (the production scheme): L = exact heat Jacobian at u_n (frozen-κ form in the preconditioner, as
      production: M = (I − γΔt L_κ)⁵ by energy-row Jacobi-CG), option B weights, full WENO5-Z residual, production norm,
      production predictor (energy-row), production stop rule.
    - sound-in-L step: L = L_heat + L_ac, relaxed weights, frozen-at-u_n residual, floored norm, elimination M
      (lac1d 'sym' heat), production caps.
    - baselines: RK3 at its stable step; RK3 + Strang-split implicit heat (E11 FULL_REPORT Part 0.5) at the acoustic
      step.
    Declare that the two steps differ in more than one thing (L, weights, residual, norm); run the ablations needed to
    attribute the difference (at least: heat-only step with frozen-at-u_n residual; sound-in-L step with option B
    weights at rest).
E3. Problems (1D, periodic): (a) sound wave at rest with uniform heat (κ₀ such that the heat limit binds h_RK3 by a
    factor 10–100); (b) heater-like profile (T = 1e-3 + 0.5 exp(−((x−0.5)/0.08)²), p = 6e-4, κ = 0.216T³, γ = 5/3, as
    digest A2) with a small acoustic perturbation; (c) entropy spot in Mach-0.3 flow with heat; (d) a smooth pressure
    pulse (blast-like, smooth) with heat. N = 128 or 256.
E4. Measurements: for each problem and step, Δt sweep from h_RK3 to the failure: (i) largest stable Δt (definition:
    the march of a fixed end time finishes finite with no capped step, and the error vs a fine RK3 reference stays
    below a stated bound — choose the bound once, e.g. 10× the error at the smallest Δt, and keep it); (ii) cost per
    unit simulated time, in COUNTED units (f evaluations + measured t_L/t_f × L applications + t_CG-op/t_f × CG matvecs;
    measure these ratios on the laptop and also give the counts) and in WALL time; (iii) error vs fine RK3 at the end
    time. Present cost vs error (work–precision) for both steps and the baselines, and the cost ratio at equal Δt.
E5. U3 (digest Unreconciled): the at-rest factor cost differs between E9 part C (19/61/159/288; heater 293/297/287/300)
    and part E-a (19/60/171/235–240; 277/303/303/307) for the same operator, N = 256, CG 1e-3. Read both scripts
    (`code/base/partC.py`, `code/baseE/partE_a_factor.py`), find the difference (right-hand side? cost unit? counting
    of D6 vs Lk? background?), rerun both on identical inputs and resolve it.

## Deliverable
`report/parts/PART_E.md`: per-test format; a cost table at equal Δt; the largest stable Δt per step and problem (in
h_RK3 units and acoustic CFL); work–precision tables; a plain statement of when sound in L pays.
