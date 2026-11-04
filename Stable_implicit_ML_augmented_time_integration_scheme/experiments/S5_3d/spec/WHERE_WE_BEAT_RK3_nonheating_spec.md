# Where did the implicit scheme beat RK3 on cases that are not just heating? — spec

**Version 1 — 2026-11-01.** Supervisor, at Sanaa's instruction ("one lane investigates in which settings we were better than RK3 where the case was not just a heating case (maybe we just have to add more conduction)"). Binding. Agents do not edit it.

## 0. Background
- experiments/S5_3d/cost_like_1d/run_highq/EXPLAIN_newton_old_vs_new_20261101.md: old wins were on heat-stiff cases (strong heater 128³ 0.04–0.58× RK3; hot bump 0.05–0.16×; 1-D heater vs ARK3 3.4–21×). KH/TGV 64³ never beat RK3 (Δt only 20–50 h_RK3; RK3 at 2h is 85–1400× more accurate than the scheme's root).

## 1. Phase 1 — read-only (no GPU)
1. Every past result (1-D and 3-D, any solver: Picard, Picard + NN, Newton) where our scheme beat RK3 or ARK3 at equal error or equal Δt, on a case whose stiffness is NOT only a heat/conduction source: e.g. viscous, acoustic / low-Mach, advection at large CFL, mixed. Per (case, Δt): Δt and Δt/h_RK3, what limits h_RK3 (which eigenvalue: conduction, viscosity, acoustic, advection — compute from the case parameters), cost ratio, comparison convention. Search bounded: this repo's experiments/, git log on all branches, the HOI laptop root C:/Users/mouza/Downloads/qg-closure/HighOrderIntegration_18oct_v2/HighOrderIntegration/ results and md, memory notes in C:/Users/mouza/.claude/projects/C--Users-mouza-Downloads-qg-closure/memory/.
2. The rule behind it: a cost model, per case, of when an implicit step wins — ratio of h_RK3 (stiffest eigenvalue) to the accuracy-limited step, and Picard passes needed (q). Check it against every past cell (wins AND losses, incl. the 8 high-q KH/TGV cells).
3. "Add more conduction": for KH and TGV at 64³, which conduction / viscosity (Prandtl, Reynolds, Péclet) makes h_RK3 conduction-limited by a factor ≥ 20–100 while the flow stays the same physics (state the physical regime honestly); where the NN2 training distribution is (KH/TGV/HOT families) and whether new cases are in it. Also any other non-heating stiffness (acoustic: low Mach) that the 3-D scope can express. Cases stay within the 3-D scope rulings (64³, UPWIND5, no slab, no shocked cases; ARK3 not run on ORCD).
4. Literature protocol (LAB_DOCTRINE): shortlist prior art on IMEX/implicit vs explicit cost crossover for stiff diffusion-advection, the supervisor judges.

## 2. Phase 2 — a proposed job (do not build or submit without the supervisor's go)
A short spec of ONE job that would test it: cells (case, parameters, Δt ladder in absolute Δt and Δt/h_RK3), arms (plain Picard, Picard + in-loop NN2, Newton, RK3), GPU-h. Pack everything into one job.

## 3. Rules
Read-only on code and ORCD/mseas (no jobs, no deploys). Temp files only under %TEMP%/claude/, deleted and listed at the end. Write REPORT to experiments/S5_3d/where_beat_rk3/REPORT_20261101.md (new folder ok). Plain English, plain Unicode formulas, no LaTeX, per (case, Δt) never pooled only, no internal code names in headlines.
