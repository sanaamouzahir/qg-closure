# P3 — new cases with different physics (nonlinear conduction, low viscosity)

Sanaa approved 2026-09-26 ("launch more cases that could be relevant / show different physics"; own folder).
Folder: experiments/P3_physics_variety/{README.md, spec, family_plots/{png,pdf,json}, cases/<case>/README.md + runs/<run>/{code,setup,output,snapshots,tables,logs,plots,preflight}} — same hierarchy as P2. ORCD mirror under ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P3_physics_variety/.

## Common set-up (unless a case says otherwise)
Periodic unit box; gamma 5/3, R = 1/gamma; mu = 1e-6 (Sanaa: keep viscosity low in new cases); kappa = kappa0 T^b via the P2 kappa_law code path; JAX-Fluids 819edcd numerics as in P2 (WENO5-Z, HLLC, RK3, CFL 0.5, NASA flux + interpolation positivity limiters). Case names carry the parameters (like P2).

## Relevance criterion (pre-registered; decide kappa0 from it at 32³/64³ BEFORE the long runs)
lambda_diff/lambda_ac (c_v, 3|v|max+c) at 64³ between ~5 and ~100 over most of the horizon, AND real motion (max Mach ≥ 0.3 somewhere after the start). A case that cannot meet both is reported as such, not tuned forever (max 3 kappa0 tries).

## Cases (each shows physics the P2 blasts do not)
1. TGV_kT3 — Taylor–Green vortex (JAX-Fluids TGV example IC, Mach ~0.1–0.3 as in the example) with a smooth temperature perturbation (e.g. T = T̄(1 + 0.5 cos 2πx cos 2πy cos 2πz)) and kappa ∝ T^3. Smooth vortical flow + vortex stretching/cascade + conduction; NO shock. Stiffness spread over the whole box instead of a hot core.
2. SLAB_kT3 — planar hot slab (|x − 0.5| < 0.05, tanh edge, T_s/T0 as in P2 with rho = p/(R T) at uniform p, i.e. an ISOBARIC slab, plus a separate PRESSURIZED variant if the isobaric one has no motion): a planar thermal (Marshak-like) front that first outruns the hydro, then is overtaken by the shock it launches. 1D physics in 3D; a clean test of the heat-front → shock transition.
3. KH_kT3 — Kelvin–Helmholtz shear layer (two tanh layers for periodicity, velocity jump ~Mach 0.5, small sinusoidal perturbation) with a temperature/density contrast across the layer (hot light stream, cold dense stream) and kappa ∝ T^3. Shear instability + conduction smoothing the thermal interface.
4. BLOBS_SHOCK — a planar shock (Mach ~2, Rankine–Hugoniot state, periodic → a slab of shocked gas driving two shocks) running into 3 hot low-density blobs with kappa ∝ T^3: shock–bubble interaction (vorticity baroclinically generated) + conduction evaporating the blobs.

## Per case
32³ pre-flight (build_case --check, first dt vs formula, finiteness, relevance criterion), then 64³ to the horizon (horizon: until the physics has developed — ≥ 2 eddy/crossing times; state it), then 128³ for the grid test IF it passes the relevance criterion (ratio of ratios ≈ 2, centre/interface quantities converged; compare_centre-style script WITH the check_diag_columns guard; smoke-test comparison scripts on real tables before deploy). Hardened step guard. Diagnostics (lambda_diff/lambda_ac history, max Mach, binding limit, energy/mass conservation, limiter counts), runplots set (make_runjson, plot_run, check_plots PASS; every symbol defined in the footer — include each IC formula), P3 family figures, 2-fps videos into experiments/videos_group_meeting/<case>__<run>/ (only the two mp4s). README per case and run (IC formulas, parameters, jobs, first dt, headline numbers).

## Hand-off to E3
When a case passes its grid test, notify main ("P3 case ready for E3: <case>") — the coordinator adds it to the E3 ladder.

## Rules
ORCD only via the WSL socket (probe once; on failure stop, never retry). No JAX on the login node. At most ONE GPU job at a time for P3 (E3 uses the other). Sha-checked LF deploys, payloads as .py files, PROVENANCE with commit + sha. Never modify JAX-Fluids or existing runs. Never delete data. Agents do not commit. Plots: interpolation='gaussian', definitions footer from the case JSON, PNG-only subfolders. Log resolved errors in docs/INCIDENT_LOG.md. Read ~/.claude/projects/C--Users-mouza-Downloads-qg-closure/memory/lessons.yaml and flag violations.
