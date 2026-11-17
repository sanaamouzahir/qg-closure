# cs16 -- conduction-strength (kappa0) sweep, HERM vs HERMES, LOG

## 16 Nov -- build, probe, dry runs, Job A
Spec: coord/cs_build_spec.md + Sanaa's rulings (16 Nov). Branch cs-20261116 off wp-20261116; new files only.

Rulings in force:
- kappa0: TGV 0.1 0.2 0.252 0.317 0.4 0.8; KH 0.0101 0.0336 0.0502 0.075 0.112 0.373. Endpoints reused (TGV 0.05 / KH 0.003
  = wp16 run_1; TGV 1.242 = TGC_64 g10s records, no HERMES; KH 1.242 not run).
- Stage 1 (Job A, approved 16 Nov): build + references + price tables + q probe for TGV (all 6) and KH 0.0101 0.0336
  0.0502 0.075. KH 0.112 / 0.373 LEFT OUT for now. Stage 2 (HERM / HERMES ladders) waits for Sanaa's go on the q table.
- HERMES = round-5 champion (zm 6ae0b75c..., unmarked 01cd5f9e...): round 6 (29351947) had not finished (requeued at its
  6 h limit). Every new kappa0 is OUTSIDE the net's training range.

h_RK3 probe (job 29391773, alone on the L40S): h at u(0) and at the parent's developed start with kappa swapped. Findings:
- ljc's h rule at the parents' own state and kappa0 gives 1.91 x the stored parent h (TGV and KH): the new cases' h are
  on ljc's (TGC's) scale; dt / h_RK3 is NOT comparable with the endpoints -> every table in absolute dt.
- The developed-state estimate is ~17 % high vs TGC_64's own record (1.242: 3.29e-5 vs 2.80e-5).
- KH u(0) is ~16 x stiffer than its developed state: the fixed-step spin-up (ljc rule) cost 2-22 h per KH case.

Deviations (Sanaa 16 Nov, cost cuts):
- (b) ADAPTIVE spin-up (cs_case.spinup_adaptive): same stability rule h = 0.9 x 2.51 / |lambda_max(J(u))| (40 power its,
  seed 7001, operators traced at dt 1.0) re-measured every 1000 steps; step = the adopted h, re-adopted and the stepping
  operators rebuilt when the measured h is below it or > 1.10 x it; last step lands on t0. ljc's rule: fixed step
  t0 / ceil(t0 / h(u(0))).
- (c) Reference (cs_ref.py): RK3 h/4 over the FULL window (unchanged); the h/8 and h/2 self-convergence legs over the
  sub-window c = 0 .. min(2000, W) h_RK3 only; observed order + Richardson error (8/7)|h4 - h8| at the sub-window end,
  linear-growth extrapolation to T beside it (labelled ESTIMATE); grid points after the sub-window carry None.
- Window: the spec's fixed physical window W = round(2000 x h_parent / h_RK3) (not 2000 own h).
- Price table for nof's in-run cost (ljc.prices) + the g7 feature-build key (cs_prices.py; excluded from cost). Headline
  cost = the V2 table (cs_table.py = wp_table.py), HERMES families at 3 dts of the q-probe rungs (smallest, middle,
  largest); its sample states computed in the packed phase (cs_samples.py, rcs.gen_states).
- q probe: HERM (g10p) --max-steps 3 at 13 rungs per case = wp16's ladders interleaved by sqrt(2) (the same physical dt
  as the parents: same T_phys).

Dry runs (mit_preemptable): 29392052 / 29396349 (fixes: HERMES unpriced, dry rung rule; INCIDENT_LOG), 29399238
(tree d7209617, TGV 0.1 + KH 0.075, every task type incl. the full table step: all rc 0), 29401525 (tree eb758c0e,
allocator peaks at the production caps). Allocator peaks (polled): setup 0.96 GB, reference 1.56, samples 1.51,
prices 2.55, HERM / HERMES / q 1.51, V2 table 3.2 (alone). Caps (1.8 x peak, L40S 47.7 GB): 0.085 (4.05 GB) for setup /
ref / samples / q; 0.10 (4.77 GB) for prices; 0.95 for the tables (alone). The 4.3 GB nvidia-smi process of dry 2 was
the prices task at cap 0.085 (XLA's pool grows to the cap; its allocator peak is 2.55 GB -> 1.8 x = 4.59 GB > 4.05: cap
raised to 0.10).
