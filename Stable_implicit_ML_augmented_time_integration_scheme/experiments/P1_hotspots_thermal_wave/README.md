# P1 hot spots / thermal wave (was `P1_thermal_wave_pilot`, old path, pre-2026-09-25)

Three Gaussian hot spots (T_max 10, sigma 0.08) in a uniform-pressure (p = 0.6) periodic unit box, rho = 1/T,
gamma 5/3, R 0.6, T^3 conduction; JAX-Fluids 819edcd. Spec: [`spec/P1_SPEC.md`](spec/P1_SPEC.md).

Case names carry the parameters: `hotspots3_Tmax10_sigma0.08_uniformP0.6_g{gamma}_kappa{kappa0}T3_mu{mu}`.

Layout: `cases/<case>/README.md` + `cases/<case>/runs/<run>/{code,setup,output,snapshots,tables,logs,plots,...}`;
run names `N<grid>_t<end_time>`. Family figures (runplots): `family_plots/{png,pdf,json}/` (ORCD).



| case | old lane id(s) | parameters | runs | headline |
|---|---|---|---|---|
| [`hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7`](cases/hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7/README.md) | `k0` | gamma 1.667, R 0.6, lambda T: 4.5e-7 * T**3, mu 2.1e-07 | [`N64_t2.0`](cases/hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7/runs/N64_t2.0/README.md), [`N128_t2.0`](cases/hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7/runs/N128_t2.0/README.md) | N64_t2.0: 2109 steps, acoustic-bound; t_f 3.49 ms / N128_t2.0: 4218 steps, acoustic-bound; t_f 30.5 ms |
| [`hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7`](cases/hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7/README.md) | `10k0` | gamma 1.667, R 0.6, lambda T: 4.5e-6 * T**3, mu 2.1e-07 | [`N64_t2.0`](cases/hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7/runs/N64_t2.0/README.md) | N64_t2.0: 1797 steps; heat -> acoustic at t = 0.041; t_f 3.49 ms |
