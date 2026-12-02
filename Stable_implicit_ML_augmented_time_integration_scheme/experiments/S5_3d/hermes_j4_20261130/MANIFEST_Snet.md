# MANIFEST — S-net (Sanaa's direct order, 2 Dec 2026 ~08:10)

"Can we do the same in-loop experiment we did for the linear map": HERMES in the solver with NN-OOL's network as the
corrector, on the 28 rungs, measured as S-cheap (C2) and S-stop (A3). New files only; no existing file is edited.
NN-OOL's code (j4_nn.py, 376760e2) is brought in by the merge f90011e2 and imported, not re-implemented.

| File | What |
|---|---|
| `j4_snet_entry.py` | Child entry (S-fit's pattern). Binds in memory `j4_sc.STENCILS` (+NET-LS, NET-R1, R-1P), `j4_sc.load_stencil`, `j4_sc.StencilCorr` (-> `NetCorr`, a subclass) and, for the `ss` child, `j4_ss.parser`'s `--stencil` choices (restored after). The fire uses `j4_nn.feats_full`, `j4_nn.lin_y`, `j4_nn.make_fns`. Weights guarded by sha256 `PARAMS_SHA` (exit 2). `--check` compares every fire with j4_nn's own LS forward (NET-LS, 1e-4) or S-cheap's roll map (NET-R1, 1e-12). |
| `j4_snet.py` | Driver: `all`, `memgate`, `time`, `tables`, `plan`. |
| `j4_snet.slurm` | Copy of `j4_sf.slurm`, adapted. `mit_normal_gpu,mit_preemptable`, 1 L40S, 2 h, requeue, USR1 600 s, the 14-node exclude list. Copies the pinned weights to `$NIGHT/snet/W/` and checks the sha256 of source and copy. Writes only `$NIGHT/snet`. |
| `test_j4_snet.py` | 8 laptop tests. |

## Arms (ALT, gate 0.4, exit rule ON, 28 rungs)

| Arm | Corrector | Stop test | Child |
|---|---|---|---|
| NET | NET-LS = R-1 frozen + network, L_log, seed 2 | present | `j4_sc.run_child` (via entry `sc`) |
| NETT3 | NET-LS | T3 (S-stop's wrappers, unchanged) | `j4_ss.run_child` (via entry `ss`) |

References read, never rerun: HERM, AA1 (j2r2); C2 (sc); A3 (sstop).

## Order inside the job
1. Guards: weights (source + copy) sha256; references present; output folder.
2. Memory gate (exit 6): 3 fire programs compiled at 5 x 64³; need = weights + largest program ≤ 0.5 × 46068 MiB.
3. Smoke on KHr_64 N 203, 3 steps (exit 5): R1P (S-cheap's StencilCorr with R-1) vs NETR1 (network replaced by R-1 alone): bitwise or within 1e-6 relative, fires equal ≥ 1; NET and NETT3 with `--check`; NETT3 also S-fit's T3 conditions.
4. Timing of the fire and N2 (`j4_taskp.med`), price check on the smoke runs.
5. 56 runs. 6. Tables: `sn_table.csv`, `sn_fire_counts.csv`, `sn_equal_error.csv`, `sn_status.json`.

## Pricing
The ledger charges every fire as `j4_sc.charge_of(7)` (what `sc_variant.json` records); `j4_sc.fire_price` removes it and adds the measured fire: (t_fire / t_N2) × the case's N2 price + 1 axpy.
