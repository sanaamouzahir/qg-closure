# P1 — Thermal-wave pilot in JAX-Fluids (spec, 2026-09-24)

> **Layout note (restructure 2026-09-25).** This spec was written for the old lane layout. Lane folders such as
> `experiments/P1_thermal_wave_pilot/<lane>/` and `results_<N>/`, `snapshots_npy/`, `diagnostics/`, `logs/` inside them are old paths
> (old path, pre-2026-09-25). Each lane is now a run `experiments/P1_hotspots_thermal_wave/cases/<case>/runs/<run>/` with `code/`
> (scripts), `setup/` (case and numerical JSONs, run_meta), `output/` (JAX-Fluids h5), `snapshots/`, `tables/`, `plots/`,
> `logs/`, `preflight/`; see [`../README.md`](../README.md) for the lane -> case/run index and `PATH_MAP.md` at the
> project root for every moved file. The E1 wrapper is now `experiments/E1_ad_rung_cost/code/e1_wrapper.py`.

Two lanes, one run each. Lane `k0`: kappa0 = 4.5e-7 at 64^3, then 128^3. Lane `10k0`: kappa0 = 4.5e-6 at 64^3 only.
Everything else identical. Each lane is self-contained in its own folder; both read this spec.

## 1. Purpose
Check the JAX-Fluids pipeline on a nonlinear heat-conduction case (kappa ∝ T^3, Zel'dovich thermal wave) with
induced acoustics, and measure empirically which explicit step-size limit binds, front speed, induced Mach, min rho.
The pair of kappa0 values answers the z_L* question. Snapshots feed later rung / R-hat target computations.

## 2. Nondimensional choices (all four nondimensionalization_parameters = 1; write numbers as typed)
L=1, rho0=1, p0=1/gamma=0.6, R=1/gamma=0.6 -> c0=1, T0=1, and rho(x,0)=1/T(x,0) exactly (p = rho R T).
gamma=5/3, c_v=R/(gamma-1)=0.9, c_p=gamma c_v=1.5. c(T)=sqrt(gamma R T)=sqrt(T).

## 3. Case setup (case JSON)
- general: case_name thermal_wave_pilot_<lane>_<N>; end_time 2.0; save_dt 0.1; save_path per run.
- restart: is_restart false.
- domain: x,y,z cells N (64 or 128), range [0.0, 1.0]; decomposition split 1/1/1.
- boundary_conditions: PERIODIC on east, west, north, south, top, bottom.
- initial_condition, primitives as lambda strings in x, y, z. Helper T (NOT a primitive, must be INLINED):
    T(x,y,z) = 1 + 9*sum_{k=1..3} exp(-|x - x_k|^2 / (2*0.08^2)),   A=10, sigma=0.08,
    x_1=(0.30,0.30,0.30), x_2=(0.70,0.50,0.40), x_3=(0.40,0.70,0.70).
  rho: "lambda x, y, z: 1.0/(1.0 + 9.0*(jnp.exp(-((x-0.30)**2+(y-0.30)**2+(z-0.30)**2)/0.0128) + jnp.exp(-((x-0.70)**2+(y-0.50)**2+(z-0.40)**2)/0.0128) + jnp.exp(-((x-0.40)**2+(y-0.70)**2+(z-0.70)**2)/0.0128)))"
  u, v, w: 0.0 ; p: 0.6.   (2*sigma^2 = 0.0128.)  Only jnp is available inside the lambda; no helpers, no np/math.
- material_properties: equation_of_state IdealGas, specific_heat_ratio 1.6666666666666667, specific_gas_constant 0.6.
  transport: dynamic_viscosity {model CUSTOM, value 2.1e-7} (constant; = Pr*kappa0/c_p with Pr=0.7 for lane k0 — keep 2.1e-7 in BOTH lanes, so only kappa changes);
  bulk_viscosity 0.0; thermal_conductivity {model CUSTOM, value "lambda T: 4.5e-7 * T**3"} (lane 10k0: "lambda T: 4.5e-6 * T**3").
  The number must be a LITERAL inside the lambda (eval namespace has only jax/jnp). Lambda argument exactly T.
- nondimensionalization_parameters: density_reference 1.0, length_reference 1.0, velocity_reference 1.0, temperature_reference 1.0.
- output: primitives ["density","velocity","pressure","temperature"]. No forcings.

## 4. Numerical setup
examples/examples_3D/01_tgv/numerical_setup.json from the JAX-Fluids clone (halo_cells 5, RK3, CFL 0.5, GODUNOV WENO5-Z / HLLC / EINFELDT / CHAR-PRIMITIVE, dissipative CENTRAL4 x3), with
active_physics is_convective_flux, is_viscous_flux, is_heat_flux ALL true (is_volume_force false); precision double compute+output.
Positivity: OFF (the TGV defaults) — record explicitly in the run README as a knob; revisit if min rho approaches 0.

## 5. Expected numbers (verified by hand, 2026-09-24; the run must reproduce them)
Their dt = CFL * min( dx / max_x sum_axes(|u_i|+c) ,  (3/14) dx^2 / max nu ,  0.1 dx^2 / max kappa(T)/(rho c_p) ).
At t=0, hot spot T=10 (c=3.162, rho=0.1): alpha_cp,max = kappa0*T^4/1.5 = 3.0e-3 (k0) / 3.0e-2 (10k0); alpha_cv,max = kappa0*T^4/0.9 = 5.0e-3 / 5.0e-2.
| grid | acoustic dt | heat dt k0 | heat dt 10k0 | viscous dt |
| 64^3  | 8.23e-4 | 4.07e-3 | 4.07e-4 | ~25 |
| 128^3 | 4.12e-4 | 1.02e-3 |   -     | ~6  |
So k0: acoustic governs (x4.9 at 64^3, x2.5 at 128^3). 10k0 at 64^3: heat governs by x2.0. Steps to t=2: ~2400 (64^3 k0), ~4900 (128^3 k0), ~4900 (64^3 10k0; dt grows as the peak cools).
Face tail at t=0: max |T-1| on the periodic faces = 9*exp(-0.3^2/(2*0.08^2)) = 8.0e-3 (nearest spot 0.3 from a face along one axis).
Spot separations 0.458 (1-2), 0.469 (2-3), 0.574 (1-3): fronts meet at radius 0.23-0.29. sqrt(alpha_cv,max * 2) = 0.10 (k0), 0.32 (10k0) upper bounds.
Conduction time sigma^2/alpha_cv,max = 1.28 (k0).

## 6. Pre-flight (CPU Slurm job, mit_normal, 32^3, no GPU) — all must pass before the GPU run
a. Build the case at 32^3; evaluate the IC through JAX-Fluids' own InitializationManager. Assert on the interior: max|rho*T - 1| < 1e-12 where T = p/(rho R); min rho = 0.1 (±1e-6); max T = 10 (±1e-3, grid sampling); p uniform 0.6; u=v=w=0.
b. max |T-1| on the six periodic faces at t=0: report; expect ~8.0e-3.
c. Read the dt their stepper picks for the first step at 32^3 and compare with the formula in §5 evaluated on the actual fields (all three limits separately, with c_p as they do AND with c_v). Report all.
d. Take 20 RK3 steps: all fields finite; mass, momentum, total energy conservation (relative change) reported.
e. E1 wrapper check: import experiments/E1_ad_rung_cost/code/e1_wrapper.py (read-only, sys.path) Residual on this case (term set C flags as in §4), state after the 20 steps: one EULER step of the SimulationManager equals u + dt f(u) (dt by least squares; see audit_jet.py / run_E1.py check0 recipe); rel error < 1e-11 expected. One jax.jvp of f in direction f(u) is finite. This exercises the CUSTOM kappa(T) path never used in E1.

## 7. Production run (GPU, one L40S: -p mit_normal_gpu --gres=gpu:l40s:1 -c 8 --mem=64G -t 04:00:00)
Use SimulationManager.simulate() so their h5 outputs (primitives + temperature) land every save_dt=0.1 (21 files incl. t=0).
Log their per-step wall clock. After the run, in the SAME job:
- convert every h5 output to conservatives (5,N,N,N) float64 .npy via JAX-Fluids' OWN get_conservatives_from_primitives (interior only, no halos), checked ONCE against the manager's buffer at t=0 (max abs diff reported); save with a sidecar json (t, N, kappa0, case sha, commit).
- time f (E1 wrapper, term set C) on the t=1.0 snapshot: 1 warm-up + 10 timed calls, mean/std/min ms — this is the convective-set t_f on this case at this grid.
- their logged wall-clock per step (mean over the run) alongside.

## 8. Diagnostics (per output time; CPU job or same GPU job; write CSV + PNGs)
- max T, min T, min rho, max |v|, max local Mach = max(|v|/c(T)), max p, min p, mean p (pressure uniformity).
- the three explicit limits computed from the actual fields: acoustic (3-axis sum), heat with c_p (their routine), heat with c_v (the Jacobian's), viscous; and the dt actually used (history from the log) and cumulative step count.
- conservation: total mass, momentum (3), total energy relative to t=0.
- front radius per spot at two levels: T = 5.5 (=(1+A)/2, while the peak exceeds it) and T = 2.0: radius = (3 V_iso / 4 pi)^(1/3) of the connected iso-region around each centre (label connected components; report "merged" once components join).
- wall time per step (their log) and t_f (§7).
Plots (cmap='seismic', aspect-preserving, no annotations/labels beyond axes+colorbar, raw units): mid-plane slices (z through spot 1, i.e. z=0.30) of T, rho, p at t=0, 0.5, 1.0, 2.0; time series of the scalars above; ONE 3D iso-surface of T=2 at t=1.0 (skimage.measure.marching_cubes + Poly3DCollection; pip install scikit-image in the env if absent).

## 9. Layout and provenance
Local: experiments/P1_thermal_wave_pilot/<lane>/ (lane = k0 | 10k0): build_case.py (writes case_*.json + numerical_setup.json), preflight.py, run_pilot.py, diagnostics.py, P1_<lane>.slurm files, deploy.sh (copy of E1's, target ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/P1_thermal_wave_pilot/<lane>/), README.md (what was set up, knobs, expected numbers, job ids, ETA).
Remote: mirror path; outputs under results_<N>/ (h5 from JAX-Fluids, snapshots_npy/, diagnostics/), logs/.
Git: commit ONLY your lane folder (git add <lane dir>), branch e1-land (== origin/main), push e1-land:main fast-forward; on push rejection: git pull --rebase then push; on index.lock: wait and retry. Commit style "[fable-authored][green] P1 <lane>: ..." + blank line + "Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>". Every job log prints sha256sum of the .py/.json/.slurm files and the commit sha (PROVENANCE.txt pattern from E1).

## 10. Rules (binding)
- ORCD only via the WSL socket: wsl.exe -e bash -c 'ssh orcdw "<cmd>"'; probe `ssh -O check orcdw` first; on Permission denied/timeout/missing socket STOP and report, never retry.
- Never initialize JAX on the login node; every python that imports jax runs via sbatch (CPU: -p mit_normal -c 8 --mem=32G; GPU as §7). Plain python3 json/csv parsing on the login node is fine.
- Files reach ORCD only through deploy.sh. No scp. Payloads are .py files invoked by slurm scripts, never inline heredoc python.
- Numpy>=2 on the cluster: no np.trapz/np.float_/np.in1d etc.
- Never modify JAX-Fluids. Never touch the E1 folder (read-only import).
- Report only results; no command echoes, raw logs or listings in reports.
