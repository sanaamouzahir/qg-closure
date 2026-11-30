# MANIFEST — S-record (TO_LANE_012 Part B: S-X0, S-X2, S-X3; TO_LANE_013; TO_LANE_015 section 3)

The solver job of TO_LANE_012 is two jobs since TO_LANE_015: S-quick (S-X1, S-X4: `MANIFEST_Squick.md`) and S-record (this file).

Folder: `experiments/S5_3d/hermes_j4_20261130/` (new files only). No solver file is edited: `integrators/scheme/rhem3.py`,
`hermlocked.py`, `eqerr_20261122/eq_passes.py`, `hermes_night_20261129/hn_inloop.py`, `v2_trainer_20261122/v2_rec.py`,
`v2_stageb.py`, `v2_ops3d.py`, `v2_unroll.py` are imported as they are. Exit rule ON on every run.

Job script: `j4_sx.slurm` → `j4_sx.py all`. Output: `$NIGHT/sx` (`SMOKE_ONLY=1` → `$NIGHT/sx_smoke`). Reads `$NIGHT/j2r2` (never written).

## B2 tasks

| Task | File : function | Output |
|---|---|---|
| S-X0 reader (no run) | `j4_sx0.py:main`, `table`, `rejected_after_fire` | `report/sx0_rejected_attempts.csv`, `sx0_summary.csv`, `sx0_info.json` (count checked against 34; missing runs / unpriced runs named) |
| S-X1 | moved to S-quick (`j4_sq.py`) | |
| table A of the recorded reruns (next to the ladder's HERM) | `j4_sx.py:price_row`, `fire_price`, `fire_stats`, `ref_row`, `ratios`, `tables` | `report/sx_recorded_runs_table_A.csv` |
| TO_LANE_015: held-out rung KHk0p0336_64 N 215 (HERM, LIN ONE 0.5, LIN ONE 0.4), every file marked H | `j4_sx.py:H_RUNG`, `H_ARMS`, `plan`, `rec_tag` (folders `*_rec_H`), `run_child` (`--held-out` → `HELD_OUT_H.txt`); `j4_sxrec.py:RecX.held` (column `heldout`) | no S-X3 capture on it; its records never enter a J4 fit or training |
| S-X2 recording runs | `j4_sx.py:run_child` (`--sx2`), `j4_sxrec.py:make_recx` (class `RecX`), `wrap_step` | per run: `sx2_passes.csv`, `sx2_attempts.csv`, `sx2_fields/`, `sx2_sample.json`, `sx2_size_report.json`, `sx2_info.json`; job: `report/sx2_*.csv` |
| S-X3 records after a fire | `j4_sx.py:run_child` (`--sx3-traj`), `after_fire`, `pack`, `load_after_fire`; step choice `j4_sxrec.py:fired_steps` | `sx3/<case>_N<rung>/step*.npz`, `records.csv`, `size_report.json`, `README.txt`; `report/sx3_table.csv`, `sx3_runs.csv` |
| runs in parallel on one card | `j4_sx.py:runs` (`cs.run_dag`, caps from the smoke peak, ≤ 9 processes, as hn_j23) | |
| smoke stage / SMOKE_ONLY | `j4_sx.py:smoke`, `main` (`--smoke-only`) | `smoke/results/SMOKE_SUMMARY.json` |

## B3 — recorder (`j4_sxrec.py`, class `RecX`, subclass of `hn_inloop.Rec`)

Rule "the recorder must not change the iteration": `RecX` only reads the events of the scheme's own `pass_hook` (as
`hn_inloop.Rec` and `v2_rec` do) and the arguments of `sch.step` (`wrap_step`); it makes host copies; it calls no
charged function. Proof on the laptop: `test_j4_sx.py:test_recorder` (real rhem3 / hermlocked / eq_passes, numpy toy):
final state, counters, ledger, error log, pass sequences, pieces identical with and without it, for a zero and for a
firing correction. On ORCD: `j4_sx.py:identity` (hl_job.identity_compare against the same run of J2-fast, the I1 label
rule of hn_inloop for the HERM run) → `report/sx_identity_vs_j2fast.csv`; a difference ends the job with rc 5.

| Group | Quantity | Where (`RecX._pass` unless said) |
|---|---|---|
| update | ‖d_k‖_S (`nd`; the solver's own `nd_solver` beside it, largest deviation in `sx2_info.json`), ‖d_k‖ and max\|d_k\| per field, position of the maximum | `nd`, `nd_f*`, `ndS_f*`, `max_f*`, `argmax_f*` |
| rate | q_k (the rate the stop rule read), q_d, q_D, gate rate; λ̂_k and cos(d_k, d_{k−1}) total and per field | `q`, `q_d`, `q_D`, `q_gate`, `lam`, `lam_f*`, `cos`, `cos_f*` |
| scale | share of ‖d_k‖² above \|m\| > N/4 and > N/8, per field and total | `hw_half*`, `hw_quarter*` (`j4_common.hw_shares`) |
| gate | G1 … G4, gate rate, fire | `gate_flags`; `fire` = the event's `net_on` |
| fire | ‖c‖_S and per field, cos(c, d_k), ‖D_k‖_S, shares of c | `nc`, `nc_f*`, `cos_c_d`, `nD`, `c_hw_*` |
| tests | floor threshold; θ test: F(q), F(q)‖d‖, θ e_ref; exit rule: target, predicted passes, budget; decision, reason | `RecX._tests` (`rhem3.fac_g7`, `hermlocked.exit_decide`, pure functions re-evaluated on the event's numbers); `act`, `test` |
| linear solves | every solve since the previous pass event: all scalar keys `prob_raw.solves` stores (iterations = `vcycles`, residual = `rel_true`) | `RecX._solves` → `solves` (json), `n_solves`, `solve_its`, `solve_rel_max` |
| cost | ledger increment since the previous event, by ledger key | `RecX._led` → `ledger` (json) |
| per attempt | step, Δt, h, full / piece, ‖d_0‖_S and per field, q_1, previous step fired / rejected (= fell back), ‖u^(0) − u_n‖_S and per field, passes, stop reason, classes | `RecX._end` |
| fields | classes R / S2 / S1 / Q1, up to 20 per class; d_j of every pass, c, u^(k) at the fire, u_n; HERM run: same steps, same pass window | `classify`, `RecX._end`, `RecX.dump`; size report before writing; above the run's share of 20 GB (nine recording runs): 10 per class, then trimmed |

Tables of B3: `j4_sx.py:sx2_tables` → `sx2_after_the_fire.csv`, `sx2_first_rate.csv` (`un_diff` for sampled steps), `sx2_linear_solves.csv`.

## B4 — records after a fire

| Item | Where |
|---|---|
| 20 attempts that fired, spread evenly | `fired_steps` on the SAME run's `rate_trajectories.csv` of J2-fast (the rerun is bit-identical; checked) |
| passes k, k+1, k+2 | `run_child` (`pick`), capture by `v2_rec.install` (arm A's recorder) |
| u* by Newton + tight solves as arm A | `after_fire` → `v2_stageb.ustar`, `label_ok` (accepted attempts: continuation first; rejected: Newton first) |
| d_j with tight solves | `after_fire` → `v2_unroll.phi_forward` on `v2_ops3d.Ops3D` |
| labels, table | `LABELS`; `tables` → `sx3_table.csv` (n, median r of LIN, measured factor at the fire, rate band, shares of e at both cuts) |
| size report, > 10 GB stop | `after_fire` (per run: its sixth of 10 GB; worst case of the layout 8.8 GB for 360 records, tested) |

## Not reachable without a solver edit (and the edit it would need)

| Quantity | Why | Edit |
|---|---|---|
| ledger increment split inside one pass (L setup / the two solves / vector work) | the scheme calls the hook once per pass; the ledger is read between two hook calls, so the increment is per pass and per ledger key, not per phase | hook calls (or ledger snapshots) inside `eq_passes.make_passes._passes_v3` around `setup(u)` and `G(u)` |
| final residual of a linear solve other than what `prob_raw.solves` stores | the recorder copies every scalar key of the solve records (`vcycles`, `rel_true`, …); a quantity the solver does not put there is not seen | add it to the record in `jaxfluids_heat.L3D.solve*` |
| per-field numbers, gate, fields of PIECE attempts | piece attempts run rhem3's own loop; their events are recorded as scalars (passes, rates, decision, solves, ledger) only | none needed for fields in principle (`d` is in the event); left out on purpose: pieces are plain HERM and B3 asks for the full attempts' classes |
| the θ test's and the exit rule's numbers "as the solver computed them" | they are recomputed by the solver's own pure functions on the event's numbers (same inputs, same code), not read from inside `_v3_decide` | return / log the intermediate values in `rhem3._v3_decide` and `hermlocked.install_exit_rule._v3_decide` |
| ‖u_n(stencil) − u_n(HERM)‖_S for EVERY step with q_1 > 1 | needs u_n of both runs; stored only for the sampled steps (≤ 20 per class) | none; a larger sample (storage) |
| measured factor ‖u* − u^(k+1)‖/‖u* − u^(k)‖ for every fire | u* exists only for the 20 S-X3 attempts per run | none; more S-X3 attempts (time: one Newton / continuation solve each) |

## Deviations and limits

1. S-X2 and S-X3 share runs: the six LIN ONE 0.5 reruns carry the S-X3 capture; three of them also carry the S-X2 recorder. With the three HERM recordings and the held-out rung (three runs): 12 runs.
2. HERM reference numbers of table A (C, passes, error) are read from the ladder's own priced record of that run (`hl_records_v2/runs.csv` in its run folder, `j4_sx.py:ref_row`): pricing a ladder run again would write into `j2r2/`. Passes per step include the start passes (column `pps_with_start`). A ladder run that is missing or not priced yet is named, not guessed.
3. S-X3 file layout is leaner than an arm-A record (u's float64, updates float32, iterates rebuilt as u_fire + updates) to stay under 10 GB; the scalars of every record are computed from the float64 fields at record time.
4. Smoke: the recording runs are compared with un-recorded three-step runs of the same job (gating) and, record only, with the first three steps of the J2-fast runs (`prefix_compare`).
5. Field sample stores d_j and c in float32; the HERM run stores the passes j ≤ fire pass + 2 of the sampled steps.
6. The recorder's gate flags use the run's own threshold (0.5; 0.4 for the LIN ONE 0.4 run of the held-out rung; 0.5 for HERM).
7. The exit-rule counters `r4_pass_budget` / `r4_log` are the scheme's own; nothing of the recorder touches them.
