# P2 — Point explosion with nonlinear heat conduction (spec, 2026-09-24)

> **Layout note (restructure 2026-09-25).** This spec was written for the old lane layout. Lane folders such as
> `experiments/P2_point_explosion/<lane>/` and `results_<N>/`, `snapshots_npy/`, `diagnostics/`, `logs/` inside them are old paths
> (old path, pre-2026-09-25). Each lane is now a run `experiments/P2_point_explosion/cases/<case>/runs/<run>/` with `code/`
> (scripts), `setup/` (case and numerical JSONs, run_meta), `output/` (JAX-Fluids h5), `snapshots/`, `tables/`, `plots/`,
> `logs/`, `preflight/`; see [`../README.md`](../README.md) for the lane -> case/run index and `PATH_MAP.md` at the
> project root for every moved file. The E1 wrapper is now `experiments/E1_ad_rung_cost/code/e1_wrapper.py`.

Successor of P1 (experiments/P1_hotspots_thermal_wave/spec/P1_SPEC.md (was experiments/P1_thermal_wave_pilot/P1_SPEC.md, old path, pre-2026-09-25) and the two lane folders there — reuse their
build_case / preflight / run_pilot / diagnostics / deploy / PROVENANCE pattern; same JAX-Fluids commit 819edcd,
venv ~/Stable_implicit_ML_augmented_time_integration_scheme/env, Slurm, double precision).
Three lanes, one per kappa0. Each lane is self-contained in experiments/P2_point_explosion/<lane>/ (lane = S | C03 | C3).

## 1. Why
P1: a hot spot at uniform pressure cools into equilibrium; conduction stiffness fades (T^4), front freezes, Mach < 1e-2.
P2 needs the opposite: dissipative stiffness that DOMINATES the acoustic one at the grid scale and PERSISTS, plus a real
flow through the convective residual. Point explosion with heat conduction (Reinicke & Meyer-ter-Vehn 1991; Kamm
LA-UR-00-4304; ExactPack `rmtv`): a blast wave (strong shock, expansion) plus a thermal wave (kappa ∝ T^3) through the
hot rarefied interior. The pilot returns the two stiffness rates over time and the flow; persistence decides the study case.

## 2. Equations / material (as P1)
Compressible NS, kappa(T) = kappa0*T^3 (CUSTOM lambda, LITERAL kappa0), constant mu, ideal gas gamma=5/3, R=0.6
(c_v=0.9, c_p=1.5). nondimensionalization_parameters all 1.0. Lane S: kappa0=0 -> thermal_conductivity CUSTOM value 0.0
(a float, so the heat-flux path is exercised with zero flux; keep is_heat_flux true in all lanes).

## 3. Initial state
rho = 1.0 everywhere (plain float in the case file). v = 0.
T(x) = T0 + (Ts - T0) * 0.5*(1 - tanh((r - r0)/delta)), r = |x - (0.5,0.5,0.5)|, Ts=1, T0=1e-3, r0=0.08, delta=1/128 (both grids).
p = rho*R*T = 0.6*T -> p_s=0.6, p_0=6e-4. Lambda (inline, only jnp available):
  p: "lambda x, y, z: 0.6*(1.0e-3 + 0.999*0.5*(1.0 - jnp.tanh((jnp.sqrt((x-0.5)**2+(y-0.5)**2+(z-0.5)**2) - 0.08)*128.0)))"
Derived (verified by hand 2026-09-24): c_s = 1; c_0 = 0.03162; E0 = (p_s-p_0)/(gamma-1)*(4/3)pi r0^3 = 1.928e-3;
Sedov gamma=5/3: xi0=1.152, r_s = 0.330 t^0.4, rdot_s = 0.132 t^-0.6, shock Mach 4.17 t^-0.6 (16.6 / 6.3 / 4.2 at t=0.1/0.5/1),
r_s=0.5 at t=2.83, r_s(1.2)=0.355. Post-shock p2 = 2 rho0 rdot^2/(gamma+1) = 0.0131 t^-1.2 -> p2/p0 = 22 at t=1, 17 at t=1.2.
Background thermal energy p0/(gamma-1)*1 = 9.0e-4 (half of E0): count it in the energy budget.
Horizon t_end = 1.2, save_dt = 0.05 (25 outputs incl. t=0).

## 4. Lanes
beta = alpha_s/(r0 c_s), alpha_s = kappa0*Ts^3/(rho0 c_v) = kappa0/0.9 -> beta = 13.9 kappa0.
| lane | kappa0 | beta | mu = 0.7*kappa0/1.5 |
| S    | 0      | 0    | 1.0e-6 (kept so the viscous path runs) |
| C03  | 0.0216 | 0.3  | 1.008e-2 |
| C3   | 0.216  | 3    | 1.008e-1 |
Only kappa0 and mu differ between lanes. Numerics identical.

## 5. Numerics
TGV numerical_setup.json (halo 5, RK3, CFL 0.5, GODUNOV WENO5-Z/HLLC/EINFELDT/CHAR-PRIMITIVE, CENTRAL4 x3), all three
physics flags true, double precision. POSITIVITY LIMITERS ON: interpolation limiter AND flux limiter as JAX-Fluids
provides them for single-phase ideal gas — the supervisor reads input/numerical_setup/read_positivity.py and
data_types/numerical_setup/conservatives.py at 819edcd and records the exact block used (keys, values) in README.md.
Record limiter activation counts per output (positivity_counter from the step callback / logger); if zero throughout, say so.

## 6. Expected step sizes (CFL 0.5 INCLUDED; hand-verified). dt = 0.5*min(dx/max sum_axes(|u|+c), (3/14)dx^2/max nu, 0.1 dx^2/max kappa(T)/(rho c_p)).
At t=0 in the spot (T=1, rho=1, c=1):
| grid  | dx        | acoustic | heat C3   | heat C03  | viscous C3 | viscous C03 |
| 64^3  | 1.5625e-2 | 2.60e-3  | 8.48e-5   | 8.48e-4   | 2.6e-4     | 2.6e-3      |
| 128^3 | 7.8125e-3 | 1.30e-3  | 2.12e-5   | 2.12e-4   | 6.5e-5     | 6.5e-4      |
(viscous: nu = mu/rho = 0.1008 (C3) / 0.01008 (C03): (3/14)dx^2/nu*0.5 — NOTE in C3 the viscous limit is only 3x the heat limit
and both are far below acoustic; in C03 viscous ≈ acoustic. Report which binds at every output.)
Heat binds by ~31x (C3) / ~3x (C03) over acoustic at t=0. Lane S: acoustic-bound, 2.6e-3 (64^3).
RISK (must be diagnosed, not assumed): in the Sedov interior rho -> 0 near the centre (rho ∝ r^4.5 for gamma=5/3), so
T = p/(rho R) grows; lane S's acoustic limit and the conduction lanes' alpha = kappa T^3/(rho c_v) can collapse dt.
Report min rho, max T, max c, and the dt history; the 64^3 step counts decide whether 128^3 is affordable
(heat-bound C3 at 128^3 with T=1: 1.2/2.12e-5 = 5.7e4 steps x ~83 ms = 79 min; a collapsing centre multiplies this).

## 7. Runs
1. CPU pre-flight at 32^3 (every lane): IC checks on the interior (rho == 1 exactly; max T within 1e-6 of the sampled
   analytic T at the cell centres; min T = 1e-3 (±1e-9); p == 0.6*T to 1e-15; v == 0); limiter counts at t=0; 20 RK3 steps
   finite; mass/momentum/energy conservation (energy budget INCLUDING the 9e-4 background); first dt vs §6 formula on the
   actual fields (all limits separately, with c_p and c_v). Lane C3 additionally: E1 wrapper (experiments/E1_ad_rung_cost/code/
   e1_wrapper.py, read-only import) equals one EULER step of the SimulationManager (dt by least squares; rel err < 1e-11)
   with CUSTOM kappa AND limiters active; one jax.jvp of f in direction f(u) finite.
2. 64^3 GPU run to t=1.2 (one L40S: -p mit_normal_gpu --gres=gpu:l40s:1 -c 8 --mem=64G -t 04:00:00), all lanes.
   Step callback logs step, t, dt (shifted so each row is the dt USED — see P1 10k0 lane), positivity counts; abort on non-finite dt.
3. 128^3: ONLY on explicit instruction from the coordinator after the 64^3 diagnostics (lane S and the persistent conduction lane).
   Time limit 06:00:00 (partition max) when it comes.

## 8. Diagnostics per output time (all lanes, both grids) -> diagnostics.csv + PNGs
1. Stiffness rates from the fields: lambda_diff = 12*alpha_max/dx^2 with alpha = kappa(T)/(rho c_v) (Jacobian) AND the c_p
   version; lambda_ac = 3*(|v|+c)_max/dx; ratio lambda_diff/lambda_ac (c_v); radius from the centre of each maximum.
2. dt used and which limit set it; cumulative steps; wall per step (steps >= 10); t_f with the E1 wrapper on the t=0.5 snapshot
   (1 warm-up + 10 timed calls).
3. Flow: max Mach (local |v|/c(T)); shock radius (position of max |d rho/dr| along +x,+y,+z axes from the centre, and of the
   pressure jump); thermal-front radius = outermost radius where T = 0.1 (=100 T0) along the axes; max T; min rho; min p;
   kinetic vs thermal energy partition (thermal = p/(gamma-1) summed; kinetic = 0.5 rho |v|^2 summed).
4. Conservation of mass, momentum, total energy (relative to t=0, energy incl. background); limiter counts.
5. Lane S ONLY, at 128^3 (and at 64^3 as a preview): radial profiles of rho, p, |v| (shell-averaged over radius bins of width dx)
   at t=0.5 and 1.0 vs the Sedov solution (gamma=5/3, E0=1.928e-3, rho0=1): shock-radius error and profile rel-l2 over
   0 < r < 1.2 r_s. Reference: ExactPack `sedov` if it installs in the env under numpy 2.5; else a self-contained
   Kamm–Timmes (2007) Sedov integrator validated on alpha(gamma=5/3) = 1.152 and the standard tabulated profile
   (state which was used and its validation).
6. Slices through the centre (z=0.5 plane) of T, rho, p, |v| at t=0.1, 0.5, 1.0 (cmap='seismic', aspect-preserving,
   no annotations beyond axes/colorbar, raw units); ONE iso-surface each of the shock (rho = 2) and thermal front (T=0.1)
   at t=0.5; sphericity: front radii along the 3 axes and the 4 body diagonals, max/min ratio.
7. Conservative snapshots (5,N,N,N) float64 .npy at every output (E1 format, via JAX-Fluids' own
   get_conservatives_from_primitives, checked once against the manager buffer at t=0) with sidecar json.

## 9. Deliverables per lane
case_*.json, numerical_setup.json, diagnostics.csv, steps.csv, timing.json, plots, snapshots, README.md (setup, knobs
incl. the exact positivity block, expected numbers, job ids, ETA), and the lane report: lambda ratio history, flow numbers,
Sedov comparison (lane S), deviations from this spec and why. No interpretation beyond the numbers.

## 10. Rules (binding; same as P1 §10)
ORCD only via the WSL socket (probe `ssh -O check orcdw`; on Permission denied/timeout/missing socket STOP, never retry).
Never initialize JAX on the login node. Files reach ORCD only through deploy.sh; payloads are .py files. numpy>=2 safe.
Never modify JAX-Fluids; never touch E1/P1 folders except read-only imports/copies. Commit ONLY your lane folder on branch
e1-land, push e1-land:main fast-forward (pull --rebase on rejection). Job logs print commit sha + sha256 of every deployed file.
Report only results: no command echoes, logs, listings. Never change numerics between lanes; never skip a planned entry silently.
