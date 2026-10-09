# E7b — scheme with the slope at the converged u_{n+1}, no top rung: CPU checks (user spec, 2026-10-05, verbatim core)

The scheme to check is: the cubic we run today (data N_{n+1}, Ndot_{n+1}, N_n, N_{n-1}), with the slope
Ndot evaluated at the converged u_{n+1}, and no top rung:

  E(x) u_{n+1} - dt (EW_{n+1})(x) N(u_{n+1}) - dt^2 (EW_d)(x) Ndot(u_{n+1})
      = P(x) u_n + dt (EW_n)(x) N_n + dt (EW_{n-1})(x) N_{n-1}

N(u) = f(u) - L u,  Ndot(u) = ( f(u + eps f(u)) - f(u) ) / eps - L f(u).
Residual G contains both; chord matrix A v = E v - dt (EW_{n+1})(J v - L v) - dt^2 (EW_d)(J - L) J v, f'' dropped.
E(x) = (1 - gamma x)^5, gamma = 0.278053841136. CPU only, three checks:

1. Re-fit EW_d. The exact W_d = -psi_1 + 3 psi_2 - 3 psi_3 is negative for all x<0; the running cubic
   numerator turns positive at x ~ -5.7. With the slope implicit, the mode coefficient
   1 - W_{n+1} z_N - W_d z_N (z_L + z_N) then crosses zero for z_N <~ -10 at z_L = -22 (rho ~ 18).
   New numerator: same order conditions at x=0, W_d < 0 on the whole negative axis; report its values at
   x = 0, -2, -5, -10, -22, -50 against the exact ones.
   (Coordinator note: check the psi_k convention against the running weights' x=0 values -1/8 etc.;
   state the order conditions explicitly; if degree <=4 cannot satisfy them with W_d<0 everywhere, say so
   and give the minimal-degree option; re-derive the other weights only if the order conditions force it.)

2. Full map with the re-fitted weights: z_N on both axes and the sector between, z_L in [-100, 0],
   rho <= 1 + 1e-6; mode-family growth on the measured spectra; side by side with the version running now
   (bounded weights, Ndot frozen at u^P, top rung N4 hat). Also include the exact-weight row
   (user claim to verify: rho <= 1 for every direction of z_N at z_L=0; max rho <= 0.95 over
   z_N in [-50,0] at every z_L down to -100, imaginary axis included).

3. Inner operator on flow-stiff modes: the eigenvalue of A per mode is
   1 - W_{n+1} z_N - W_d z_N (z_L + z_N) (normalised by E); report its range over the measured spectra of
   Taylor-Green and the blast at 10x and 20x, with the heat-only preconditioner, against today's
   1 - W_{n+1} z_N.

Inputs: existing measured spectra / Ritz values from the E5e/E6/E6b stability studies (find them; state
which files). Weights: experiments/E6b_stabilised_step/code/e6_weights*.{py,json}.
Rules: CPU only (local laptop python or ORCD CPU job — never JAX on the ORCD login node); no commits;
never delete data. Report: plain English, every quantity with its formula, tables, no case IDs alone.
Cost note to state neutrally in the report: this scheme costs 2 f per outer pass and 2 FD products per A v.
