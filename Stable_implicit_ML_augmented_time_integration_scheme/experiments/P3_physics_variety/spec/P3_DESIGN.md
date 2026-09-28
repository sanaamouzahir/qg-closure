# P3 design (supervisor, 2026-09-26) — concrete ICs, kappa0 tries, contracts

Implements `P3_SPEC.md`. Where this file and P3_SPEC.md disagree, P3_SPEC.md wins; flag it.

## 0. Common
- Periodic unit box [0,1]^3, all six faces PERIODIC. gamma = 5/3 (1.6666666666666667), R = 0.6 (= 1/gamma, so c^2 = T),
  c_v = 0.9, c_p = 1.5. mu = 1.0e-6 constant (CUSTOM), bulk viscosity 0.
  kappa = "lambda T: <kappa0> * T**3" (CUSTOM, literal kappa0; parsed by the P2 kappa_law.py, byte copy).
- numerical_setup.json: BYTE COPY of P2 `cases/blast_g1.667_kappa0.216T1_mu1e-6_T01e-3/runs/N64_t1.2/setup/numerical_setup.json`
  (WENO5-Z/HLLC/EINFELDT/CHAR-PRIMITIVE, RK3, CFL 0.5, CENTRAL4 x3, three physics flags on, double precision,
  positivity {flux_limiter NASA, flux_partition UNIFORM, is_interpolation_limiter true, limit_velocity false},
  logging {is_positivity true, is_only_last_stage false}). build_case.py still derives it from the TGV example file and
  --check byte-compares (as P2).
- Primitives given to JAX-Fluids: rho, u, v, w, p as inline lambdas (only jnp). Every case defines T(x) and p(x); rho = p/(R T).
- Stiffness ratio (primary, pre-registered): ratio = lambda_diff_cv / lambda_ac_3vmag, lambda_diff_cv = 12 max(alpha_cv)/dx^2,
  alpha_cv = kappa(T)/(rho c_v), lambda_ac_3vmag = 3 max(|v|+c)/dx (P2 diagnostics.py definitions, all N^3 cells).
- dt formula (P2 sec. 6): dt = CFL*min(dx/max sum_i(|u_i|+c), (3/14)dx^2/max nu, 0.1 dx^2/max alpha_cp).
- Cost model (P2 measured, L40S): 64^3 22 ms/step, 128^3 145 ms/step. 128^3 wall guard 5.5 h => <= ~130k steps.

## 1. Cases, ICs (these exact formulas go into the case JSON, the numpy analytic check and the README/plots footer)

### 1.1 TGV_kT3 — name `TGV_M0.35_dT0.5_g1.667_kappa<k>T3_mu1e-6`
JAX-Fluids 01_tgv example (tgv.json, domain 2pi, V0 = 1, rho = 1, p = 1/(1.4*0.1^2) + ..., i.e. Mach 0.1) rescaled to the unit box
(x_example = 2 pi x) and Mach raised to 0.35:
  u =  V0 sin(2 pi x) cos(2 pi y) cos(2 pi z),  v = -V0 cos(2 pi x) sin(2 pi y) cos(2 pi z),  w = 0,   V0 = 0.35
  p = p0 + (rho0 V0^2/16) (cos 4 pi x + cos 4 pi y)(cos 4 pi z + 2),   p0 = rho0 R Tbar = 0.6,  rho0 = 1,  Tbar = 1
  T = Tbar (1 + 0.5 cos 2 pi x cos 2 pi y cos 2 pi z),   rho = p/(R T)
V0 = 0.35 (not 0.3): with c(Tbar) = 1 the max local Mach at t = 0 is ~0.35 and the pre-registered criterion needs >= 0.3
after the start; deviation from "Mach ~0.1-0.3", flag it in the README.
Eddy time t_c = L/V0, L = 1/(2 pi): t_c = 0.4547. Horizon t_end = 4.5 (9.9 t_c; covers the TGV dissipation peak t/t_c ~ 9).
save_dt 0.15 (31 outputs). Slice plane z = 0.5.
kappa0 tries: 0.025, 0.05, 0.1   (estimated ratio64: t=0 ~23/46/92; after the T perturbation diffuses ~5/10/21).

### 1.2 SLAB_kT3 — two variants, both built and scanned
Slab indicator (smooth, periodic to machine precision): S(x) = 0.5 [tanh((x - 0.45)/delta) - tanh((x - 0.55)/delta)],
delta = 1/128 (both grids, as P2). T = T0 + (Ts - T0) S(x), Ts = 1, T0 = 1e-3.
- isobaric  `SLAB_iso_Ts1_T01e-3_w0.05_g1.667_kappa<k>T3_mu1e-6`:  p = p0 = R rho0 T0 = 6e-4 uniform, rho = p0/(R T) (1 outside, 1e-3 in the slab), v = 0.
    kappa0 tries: 6e-5, 2e-4, 6e-4 (ratio64 t=0 ~17/57/171).
- pressurized `SLAB_pres_Ts1_T01e-3_w0.05_g1.667_kappa<k>T3_mu1e-6`: rho = 1 uniform, p = R T (P2 ball analogue), v = 0.
    kappa0 tries: 0.216, 0.648, 1.944 (ratio64 t=0 61/184/552).
Horizon t_end = 1.0 (planar-blast estimate x_s - 0.5 ~ 0.45 t^(2/3): the two shocks meet at x = 0 near t ~ 1.1; the scan
measures it; if they meet earlier, shorten t_end to just before the collision and state it). save_dt 0.04 (26 outputs).
Pre-registered choice: the pressurized variant becomes THE slab case if the isobaric scan shows max Mach < 0.3 for all
three tries; if the isobaric one passes the criterion, both continue.
Slice plane z = 0.5. 1D physics: every (y,z) line identical in exact arithmetic -> planarity = max over x of the (y,z)
std of rho relative to its mean (reported).

### 1.3 KH_kT3 — name `KH_dU1_Th4_Tc1_a0.03_g1.667_kappa<k>T3_mu1e-6`
No KH example exists in JAX-Fluids 819edcd (examples_2D/3D and notebooks checked 2026-09-26) — IC designed here
(double periodic shear layer, McNally et al. 2012 ApJS 201:18 form with tanh layers):
  s(y) = 0.5 [tanh((y - 0.25)/a) - tanh((y - 0.75)/a)],  a = 0.03   (s ~ 1 in the middle stream, ~0 outside; periodic to 1e-7)
  u = dU (s - 1/2),  dU = 1         (middle hot stream +0.5, outer cold stream -0.5: local Mach 0.5 in the cold gas,
                                      convective Mach dU/(c_c + c_h) = 1/3)
  T = Tc + (Th - Tc) s,  Tc = 1, Th = 4;   p = p0 = 0.6 uniform;   rho = p0/(R T)   (cold 1, hot 0.25)
  v = A sin(4 pi x) (1 + 0.25 cos 2 pi z) [exp(-(y - 0.25)^2/(2 sigma^2)) + exp(-(y - 0.75)^2/(2 sigma^2))],  A = 0.01, sigma = 0.05
  w = 0
Crossing time L/dU = 1. Horizon t_end = 2.0 (2 crossing times; linear growth rate ~ k dU sqrt(rho_c rho_h)/(rho_c+rho_h) = 5.0 for
k = 4 pi, so roll-up by t ~ 1). save_dt 0.05 (41 outputs). Slice plane z = 0.5 (x-y plane shows the layers).
kappa0 tries: 1e-3, 3e-3, 9e-3 (ratio64 t=0 ~29/87/262; after thermal mixing to Teq ~1.6: ~1/3/10).

### 1.4 BLOBS_SHOCK — name `BLOBS_SHOCK_Ms2_Tb5_rb0.08_g1.667_kappa<k>T3_mu1e-6`
Ambient: rho1 = 1, p1 = 0.6 (T = 1, c1 = 1), v = 0. Mach-2 shock, gamma = 5/3, exact Rankine-Hugoniot post-shock state:
  p2/p1 = (2 gamma Ms^2 - (gamma-1))/(gamma+1) = 4.75 -> p2 = 2.85;  rho2/rho1 = (gamma+1)Ms^2/((gamma-1)Ms^2+2) = 16/7 -> rho2 = 2.2857142857142856
  u2 = Ms c1 (1 - rho1/rho2) = 1.125;  T2 = p2/(rho2 R) = 2.078125;  shock speed W = Ms c1 = 2 (+x).
Periodic box -> the shocked gas is a slab H(x) = 0.5 [tanh((x - 0.1)/ds) - tanh((x - 0.3)/ds)], ds = 1/256, moving with u2;
its right face is the exact Mach-2 shock; its left face is the Riemann problem (ambient at rest | slab at u2, p2), whose exact
solution is two rarefactions (weak; p* slightly below p1) — NOT a second shock (spec wording "driving two shocks"; flag it).
Blobs (isobaric in the ambient): b_k(x) = 0.5 [1 - tanh((|x - x_k| - rb)/db)], rb = 0.08, db = 1/128, Tb = 5,
  x_1 = (0.45, 0.50, 0.50), x_2 = (0.62, 0.30, 0.35), x_3 = (0.62, 0.70, 0.65)   (no overlap with each other or the slab)
  T_amb(x) = 1 + (Tb - 1) sum_k b_k,  rho_amb = p1/(R T_amb)
Full IC: rho = H rho2 + (1 - H) rho_amb,  p = H p2 + (1 - H) p1,  u = H u2,  v = w = 0.
Blob crossing time 2 rb/W = 0.08; domain crossing 1/W = 0.5. Horizon t_end = 1.0 (2 domain crossings). save_dt 0.025 (41 outputs).
Slice plane z = 0.5 (through blob 1).
kappa0 tries: 1.2e-2, 3.6e-2, 1.0e-1 (ambient ratio64 pre-/post-shock ~3/5, 10/16, 28/44; the blobs start at ratio ~5^3.5 = 280x
the ambient and evaporate within ~r_b^2/alpha_b ~ 1e-4..1e-3 at these kappa0 — record it; do not tune around it).

## 2. Pre-registered kappa0 selection (before any 64^3 run)
For each case (and slab variant), the three tries run to t_end at 32^3 (one GPU job per case, runs sequential inside it).
From each try's diagnostics.csv: ratio64_est(t) = 2 ratio32(t) (grid law lambda_diff/lambda_ac ~ 1/dx).
  in_band = fraction of outputs t > 0 with 5 <= ratio64_est <= 100;  moves = max over outputs t > 0 of max Mach >= 0.3;
  steps128_est = 16 x (32^3 step count) (heat-bound dt ~ dx^2; conservative if partly acoustic-bound).
PASS = in_band >= 0.5 AND moves AND steps128_est <= 120000. Choose the passing try with the largest in_band; tie (|diff| <= 0.05)
-> the smaller kappa0. None passes -> the case is reported as not meeting the criterion (the try with the largest in_band still
runs at 64^3 only if it moves; no 4th try). The 64^3 run then confirms with its own ratio64 (same in_band/moves test).

## 3. Grid test (128^3, passing cases only), pre-registered
compare_grid.py (compare_centre-style, WITH check_diag_columns guard; smoke-tested on real 32^3/64^3 tables before deploy):
per matched output time (tolerance 1e-6 on the cons_t%.6f file time), diagnostics.csv columns of both runs + 128/64 ratios.
PASS = ratio of ratios (ratio_cv_over_ac_3vmag 128/64) in [1.7, 2.3] at >= 80% of outputs t > 0 AND the case's
centre/interface quantities within 10% (128 vs 64) at >= 80% of outputs t > 0:
  TGV: centre-8 T and rho (8 cells touching (0.5,0.5,0.5)); E_kin/E_kin(0) up to t = 2 t_c (enstrophy after transition is
       ILES-dominated and NOT gated — reported only)
  SLAB: thermal-front half-width x_T and shock half-width x_s (below); plane-averaged rho, T in the SAME physical x-bins of width 1/64
  KH: momentum thickness theta and thermal thickness theta_T up to t = 1 (post-roll-up reported only)
  BLOBS: shock position x_s up to the first wrap (t < 0.35); hot volume V(T > 3) and plane-averaged p in 1/64 x-bins
Verdict line "P3 case ready for E3: <case>" only on PASS.

## 4. diagnostics.csv contract (per output time; one row per snapshot; all N^3 cells unless stated)
Keep the P2 generic columns with their P2 names (t, status, step_row, cum_steps, max_alpha_cv, max_alpha_cp, lambda_diff_cv,
lambda_diff_cp, lambda_ac_axissum, lambda_ac_3vmag, ratio_cv_over_ac_3vmag, ratio_cp_over_ac_3vmag, ratio_*_over_ac_axissum,
dt_acoustic, dt_viscous, dt_heat_cp, dt_heat_cv, dt_field_min, binding_field, dt_next_steps, dt_used_next_row,
binding_next_steps, dtmin_recorder, relerr_*, n_interp_lim_interval, n_flux_lim_interval, n_interp_lim_cum, n_flux_lim_cum,
min_rho_stages_interval, min_p_stages_interval, n_steps_interval, wall_*, max_mach, max_vmag, max_T, min_T, min_rho, max_rho,
min_p, max_p, max_c, E_thermal, E_kinetic, E_total, identity_relerr_Eth_plus_Ek_vs_Etot, mass, momx, momy, momz, mass_rel,
momx_over_mass0, momy_over_mass0, momz_over_mass0, E_total_rel, h5_*). Location columns: x,y,z of the max alpha_cv cell.
Drop all radial/sphericity columns. Add geometry columns (and define each in summary.json "conventions"):
  common: enstrophy = sum |curl v|^2 dx^3 (2nd-order central differences, periodic), E_kin_over_E_kin0 (null if E_kin0 = 0).
  TGV (geometry "periodic_3d"): c8_T, c8_rho (centre-8 means), T_rms = rms(T - <T>), T_contrast = max T - min T.
  SLAB (geometry "planar_x", symmetric about x = 0.5): from plane averages <f>(x) over (y,z):
     x_T = mean over both sides of max{|x - 0.5| : <T> >= 100 T0}  (thermal-front half-width)
     x_s = mean over both sides of max{|x - 0.5| : <p> >= 2 p_bg}, p_bg = background pressure at t = 0 (pressure-jump half-width)
     x_s_grad = mean over both sides of argmax_{|x-0.5|} (-d<rho>/d|x-0.5|);  planarity = max_x std_yz(rho)/mean_yz(rho)
  KH (geometry "shear_y"): theta = int (1/4 - (<u>_xz/dU)^2) dy / 2 ; theta_T = int (<T>-Tc)(Th-<T>)/(Th-Tc)^2 dy / 2;
     v_rms = rms(v); T_contrast_y = max_y <T>_xz - min_y <T>_xz.
  BLOBS (geometry "planar_x"): x_s = position of max |d<p>/dx| (plane average over (y,z)), unwrapped while t < 0.35, null after;
     V_hot = volume with T > 3; T_max_blob = max T; enstrophy (baroclinic vorticity).
Also tables/profiles_<t>.csv at 4 times (0, early, middle, end): planar_x -> <rho>,<p>,<T>,<u> vs x (plane averages over y,z);
shear_y -> <rho>,<T>,<u>,<v rms> vs y (averages over x,z); periodic_3d -> T, rho, |v| along the cell-centre line nearest (y,z) = (0.5,0.5), vs x.

## 5. run.json contract (runplots; written by make_runjson from the run's own case JSON + run_meta, verified against the lambdas)
Existing keys (name, lane, gamma, R, kappa0, kappa_exponent, mu, N, T0, case, run, case_file, domain, bulk_viscosity,
slice_planes_z) plus "geometry" in {"periodic_3d","planar_x","shear_y"} and "ic":
  {"kind":"tgv","V0","p0","rho0","Tbar","dT":0.5}
  {"kind":"slab","variant":"isobaric"|"pressurized","Ts","T0","xc":0.5,"w":0.05,"delta", "p0" (isobaric) | "rho" (pressurized)}
  {"kind":"kh","dU","Th","Tc","a","y1":0.25,"y2":0.75,"p0","A","sigma","kx":2,"kz_amp":0.25}
  {"kind":"shock_blobs","Ms","rho1","p1","rho2","p2","u2","x_slab":[0.1,0.3],"ds","Tb","rb","db","centres"}
lane ids (colours/file stems): TGV_k<i>, SLABi_k<i>, SLABp_k<i>, KH_k<i>, BLOB_k<i> with i = 1,2,3 the try index
(e.g. TGV_k2); grid variants suffixed _32/_128 (base_lane rule).
T0 in run.json = the reference/background temperature of the case (TGV Tbar=1, SLAB 1e-3, KH Tc=1, BLOBS 1).

## 6. Layout
experiments/P3_physics_variety/{README.md, spec/, family_plots/{png,pdf,json}/, cases/<case>/{README.md, runs/<run>/{code,setup,
output,snapshots,tables,logs,plots,preflight}}}. Every try is its own case (name carries kappa0); its 32^3 scan run is
`N32_t<t_end>` (CPU pre-flight under that run's preflight/N32/). The chosen try gets `N64_t<t_end>` and (if passing) `N128_t<t_end>`.
Unchosen tries keep their N32 run (never deleted). Each run's code/ is self-contained (byte copies of the shared P3 sources +
its own deploy.sh / slurm), as P2.

## 7. COORDINATOR RULING 2026-09-26 — BLOBS_SHOCK: cold dense clouds replace the hot blobs (supersedes §1.4 blobs part)
Reason: at criterion-meeting kappa0 the hot low-density blobs evaporate (~1e-4..1e-3) before the shock arrives, so no
shock-bubble physics. Replacement = classic shock-cloud interaction with conductive evaporation (Cowie-McKee):
- Name `BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa<k>T3_mu1e-6`; lane ids BLOBc_k<i> (i = 1,2,3).
- Unchanged: exact Mach-2 RH slab (p2 = 2.85, rho2 = 16/7, u2 = 1.125, T2 = 2.078125, W = 2), H(x), ds = 1/256, t_end 1.0,
  save_dt 0.025, slice z = 0.5, centres x_1 = (0.45,0.50,0.50), x_2 = (0.62,0.30,0.35), x_3 = (0.62,0.70,0.65), rb = 0.08, db = 1/128.
- Clouds isobaric with the ambient: T_amb(x) = 1 + (Tb - 1) sum_k b_k with Tb = 0.2  ->  rho_b = p1/(R Tb) = 5; rho_amb = p1/(R T_amb).
  Shock reaches cloud 1 (left edge x = 0.37) at t = 0.035 (< 0.1 required).
- Stiffness sits in the hot post-shock gas from t = 0: alpha_cv,2 = kappa0 T2^3/(rho2 c_v) = 4.36 kappa0,
  max(|v|+c) ~ u2 + sqrt(T2) = 2.57 -> ratio64 ~ 256*4.36 kappa0/2.57 = 434 kappa0. Clouds (T = 0.2) are conduction-inert
  (alpha 1e-3 x ambient); conduction erodes their edges from the hot side.
- kappa0 tries (re-derived): 2.5e-2, 5.0e-2, 1.0e-1 (ratio64 ~11/22/43; steps128_est <= ~9e4).
- BLOBS gates (§3/§4) adapted: V_hot -> cloud volume V(T < 0.6) and cloud mass M(T < 0.6); x_s as before.
  run.json ic kind shock_blobs gains "rhob" (Tb = 0.2).
- The hot-blob tries (Tb5, BLOB_k<i>) already built/queued/run are KEPT as extra labelled tries (not deleted, not selected).

## 8. Verdict log (2026-09-26)
- TGV_k2, KH_k2, SLABp_k2 (t_end 0.72): 64^3 §2 PASS, 128^3 §3 grid test PASS -> handed to E3 by the coordinator.
- SLAB_iso: §2 FAIL at all three kappa0 (no shock, thermal front stalls) -> negative physics result, no 64^3.
- BLOBS hot (Tb5): superseded by §7 (blobs evaporate ~100x before the shock arrives); kept as labelled tries.
- BLOBc_k1 (kappa0 2.5e-2): 64^3 §2 PASS; 128^3 grid test FAIL (pre-registered verdict stands, gate NOT relaxed or re-windowed):
  G1 ratio of ratios 39/40 PASS; x_s 13/13 PASS; binned <p> 40/40 PASS; V_cold 29/40 = 0.725 FAIL; M_cold 28/40 = 0.70 FAIL (need 0.8).
  Cloud half-life (M_cold -> 50%) converged: 0.126 / 0.128 / 0.130 at 32 / 64 / 128; time to full evaporation not converged: 0.35 / 0.475 / 0.50.
  No E3 hand-off unless Sanaa rules otherwise.
- BLOBc_k1 256^3 check (Sanaa "run 256"; N256_t0.6, coordinator horizon 0.6): 128 vs 256 grid test FAIL, same gates, no re-windowing.
  G1 24/24 PASS (1.942-2.186); x_s 13/13 PASS; binned <p> 24/24 PASS; V_cold 19/24 = 0.792 FAIL; M_cold 18/24 = 0.750 FAIL (denominator = 24 paired outputs 0 < t <= 0.6).
  Three grids 64/128/256: t50 = 0.1280/0.1298/0.1319 (spread 1.7%, differences not decreasing -> no order);
  last cold gas (M_cold < 1e-3 M_cold(0), interpolated) = 0.4531/0.4830/0.4928, observed order p = 1.62, Richardson 0.497.
  Verdict: FAIL stands; no E3 hand-off. The erosion tail converges (order ~1.6) but not yet within 10% pointwise at 128 vs 256.
