# S5_3d — the three-step scheme on every non-shock 64³ case, and the 3-D comparator runs

One driver, `code/s5_run.py`, runs a time integrator on one case per process. The integrator is the three-step scheme (`--scheme rhem3`, production defaults) or one of the comparators RK3 (`rk3`) and ARK3 (`ark3`). For each rung M, with Δt = M·h_RK3, it records:
- the error at the end time against the case's existing RK3 reference (h_RK3/4);
- the observed order between adjacent rungs;
- the f count and the full cost ledger;
- passes per step, Newton fallbacks, halvings, the predicted contraction rate and the acoustic CFL;
- the wall time: one warm-up run, then the median of 3 timed runs, every timer device-synchronised. Compile time is the cold-run wall minus that median; it is kept apart.

Results: one JSON per (case, scheme) and one table `S5_TABLE.md` (`s5_run.py table`).

- `s5_rhem3.slurm`: tonight's one ORCD job. Three-step scheme on H1_64, Q1a_64, HOT_64, TGVL_64, KHr_64, SLABprm_64.
- `s5_comparators.slurm`: RK3 (M ∈ {1, 1.25, 1.5, 2, 3}) and ARK3 on the same cases. Written, not launched.
- `code/ctx16.py`: 16³ contexts (Taylor–Green, hot slab), used only for laptop wiring runs. Their reference is the package's own RK3 at h/4.
