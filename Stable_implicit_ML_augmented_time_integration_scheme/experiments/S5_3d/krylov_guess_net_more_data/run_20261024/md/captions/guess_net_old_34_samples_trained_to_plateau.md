# Captions: guess_net_old_34_samples_trained_to_plateau

**loss_vs_optimizer_step.png** -- Training and validation mean-squared error of the network output against the target y = (u* - u_k - dup_k)/s (s = max|dup_k| per field) vs optimizer steps; budget 5000 steps, plateau reached.

**target_recovered_per_case_and_rung.png** -- Each dot is one recorded Newton-Krylov iterate (sample); the black bar is the median per (set, case, M). 1 = the exact correction, 0 = no better than the Picard increment.

**guess_error_with_vs_without_network.png** -- Each dot is one sample; below the dotted diagonal the network improves the initial guess.

**field_slices_target_vs_network.png** -- Mid-plane (z = N/2) slices of the target and the network output for one validation sample and one test sample (validation = KHr_64 M=30 step 0 k=0; test = TGVL_64 M=20 step 0 k=0); first iterate k = 0. Same colour limits for target and network; the difference has its own symmetric limits.

