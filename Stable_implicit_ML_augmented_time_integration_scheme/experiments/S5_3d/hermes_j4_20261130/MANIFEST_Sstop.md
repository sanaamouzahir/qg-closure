# MANIFEST — S-stop (TO_LANE_053 §4, changed by TO_LANE_054 §3: the θ test on the pass after a fire)

Folder: `experiments/S5_3d/hermes_j4_20261130/`. New files only: `j4_ss.py`, `test_j4_ss.py`, `j4_ss.slurm`, this file. No existing file is edited: `j4_sc.py`, `j4_sx.py`, `hn_inloop.py`, `eq_passes.py`, `hermlocked.py`, `rhem3.py`, every other solver file and every test are imported or run as they are. Built on 6491ae09 (S-cap, held; its files untouched).
Job script: `j4_ss.slurm` → `j4_ss.py all`. Output: `$NIGHT/sstop` only (smoke inside it). Scalars and csv only.
Read in place, never written: `$NIGHT/j4a/cf/W/A-L1.npz` (sha256 `084780b8…`), `$NIGHT/j4a/cf/W/LIN5.npz` (S-cheap's timing), `$NIGHT/lin/lin_W.npz`, S-cheap's table `$NIGHT/sc/report/sc_table_A.csv` and runs `$NIGHT/sc/runs/C2_AL1_ALT_g0p4_exiton/`, the ladder's runs `$NIGHT/j2r2/runs/{HERM,AA1}_exiton/`, the staged inputs.
Exit rule: ON on every run, stated on every row (`rule` = `exit rule ON`).

| Row of the orders | File : function | Notes |
|---|---|---|
| Fact 4: no solver file edited; the rate of the θ test after a fire set by instance wrappers | `j4_ss.py:make_install_ss`, `wrap_corr`, `wrap_scheme` | In the child `eq_passes.install_corr` is replaced by a wrapper (installed before S-cheap's own wrapper, so S-cheap's stencil object reaches it). It calls eq_passes' install_corr, then wraps the correction object's `correct` / `gate_open` (record the fire: attempt, k, q_g, ‖d‖; count gates open after a fire) and the scheme's `_passes_v3` (attempt id) and `_v3_decide` (the variant). `hermlocked.install` runs after it, so the exit rule wraps this `_v3_decide` and reads the loop's (‖d‖, q_d) as today. Test 2 checks the nesting. |
| T1 | `j4_ss.py:decide_after_fire` | Pass after a fire (previous pass of the SAME full attempt fired): rhem3's decision first; floor stop and rate reject kept; else θ stop iff q_g < 1 and `fac_g7(q_g)`·‖d‖ ≤ θ e_ref. q_g = the `qg` the loop handed to `correct` at that fire (= `q_phi` of the fire row). `fac_g7` caps q at 0.98 (F ≤ 49), the solver's own F. |
| T2 | same | a θ stop on that pass becomes no decision |
| T3 (TO_LANE_054) | same | θ stop iff ‖d‖ ≤ θ e_ref (F = 1) |
| off | same | decision passed through; smoke 1 |
| Arms | `j4_ss.py:ARMS_SS`, `plan` | A1 (T1), A2 (T2), A3 (T3): A-L1, ALT, gate 0.4, exit rule on (C2's settings), S-cheap's child `j4_sc.run_child` unchanged. 28 rungs × 3 = 84 runs. No C-5 arm (TO_LANE_054). |
| `sstop_afterfire.csv` per run | `wrap_scheme._v3_decide`, `AF_COLS`, `write_log` | every pass after a fire: scheme, attempt, t1, h, k, k_fire, ‖d‖, q_d, q_g, ‖d‖ at the fire, e_ref, θ, threshold, F(q_d)‖d‖, F(q_g)‖d‖, F=1: ‖d‖, value used, decision before / after, changed, violation |
| Child asserts (smoke, `--check`) | `rule_holds`; `wrap_corr.gate_open` | on every pass after a fire the decision equals the variant's rule recomputed from the logged numbers; `gate_open_after_fire` is 0 (the gate wrapper raises if a gate opens on a pass after a fire). Without `--check` the same are counted in `sstop_variant.json` and the table row requires 0 violations. |
| Cross-check against the recorder | `check_afterfire` (child, after the run) | the log against the run's own `passes.csv` (nof_core's recorder): same passes after a fire in the same order, ‖d‖ == `nd_stop`, q_g == the fire row's `q_phi`, θ stop in `passes.csv` ⇔ `stop:theta` in the log; T2: no θ stop after a fire; T1 / T3: every such stop passes the variant's test and none that passes it is missing. Test 4. |
| Smoke 1: off is bit for bit | `j4_ss.py:smoke_items`, `smoke`, `IDENT` | S-cheap's two identity pairs (hn_inloop LIN ONE 0.5 / 0.4 against this child, variant off, the ladder's W) on TGVk0p2_64 N 156, and C2 (S-cheap's child) against this child (off, C2's settings) on KHk0p0336_64 N 192; `j4_sx.identity` (passes / pieces / steps without timing, ledger, errors) and equal fires. Laptop: test 2 (14 toy marches, bit for bit). |
| Smoke 2: three steps on KHk0p0336_64 N 192 per variant | same | T1, T2, T3 with `--check`; each: accepted run, 0 violations, 0 gates open after a fire, ≥ 1 pass after a fire logged, cross-check ok. Both numbers (F(q_d)‖d‖ and F(q_g)‖d‖, and ‖d‖) per pass in `smoke/results/SMOKE_SUMMARY.json`. On the C2 laptop copy, steps 1 and 2 of this rung each have a θ stop on the pass after a fire. |
| References read, never rerun | `ref_dirs`, `tables` | HERM, AA1: the ladder's priced records (`j4_sc.ladder_row`); C2: S-cheap's table row (`j4_sc.sc_row`); their stop columns from their own `passes.csv`. |
| Price of a fire | `timing` → `j4_sc.sc_timing`; `own_row` → `j4_sc.fire_price` | S-cheap's rule on this job's card, as S-gate. |
| Tables per rung and variant | `tables` → `report/ss_table.csv`, `ss_fire_counts.csv`, `ss_afterfire_all.csv`, `ss_status.json` | C, C_without_fire, C_ops; C / HERM, C / AA1, C / C2 (and the same for the final-time error); accepted full steps, steps redone in pieces; rejected after a fire by number of fires; fires per step; passes per accepted full step, and after the first fire (`ppafs_after_first_fire`); stops by kind; θ stops after a fire (after an accelerated pass for AA1); median last ‖d‖ / e_ref at acceptance; median ‖d_0‖; share of steps with a first-pass rate above 1; attempts whose pass after a fire was stopped / not stopped by the variant (`af_attempts_stopped`, `af_attempts_not_stopped`). Column legend in `ss_status.json`. |
| Output `$NIGHT/sstop` only | `out_guard`; `j4_ss.slurm` | Python: exit 2 if the output is a folder the job reads or is not `$NIGHT/sstop`; shell: the same read list. |
| Guards in the style of j4_sl / j4_cap | `j4_ss.slurm`; `ref_guard`, `stencil_guard` | tree == HN_TREE; LIN present; A-L1 present + sha256 `084780b8`; LIN5 present; S-cheap done with its table; the ladder's runs; staged-input sha; pool trace; L40S; code sha256 log; unit tests once (`done/unit_tests.ok`). Shell names: H, T, TN, R2, PY, CF, SCHEAP, SMOKE, CS16_RUN, CH, CT, MONP — none of MAIN, D, POOLR, SCR, LAD, IL2_GUARD. |
| One L40S, 4 h, requeue | `j4_ss.slurm` header | `--gres=gpu:l40s:1`, 16 CPUs, 160G, 04:00:00, `--requeue`, USR1 at 600 s → requeue; resume by done markers. |

## Order of the driver
1. `out_guard`; `lin/DONE`; `ref_guard`; `stencil_guard` (`done/ss_stencils.json`; a changed file between segments stops).
2. Smoke (two waves): identity pairs and C2 reference; then C2 off and T1 / T2 / T3. Failure → exit 5, `done/smoke_FAILED.json`.
3. The fire's timing on this card (S-cheap's `sc_timing`).
4. The 84 runs, ≤ 9 at once, caps from the smoke peak (`cs.run_dag`).
5. Tables. A run whose row is not ok (no price, wrong stencil / variant, a violation) → no `DONE`, exit 5. Nothing is deleted.

## Size and runtime (estimates; not measured)
| Item | Estimate | Basis |
|---|---|---|
| Disk | < 0.5 GB (csv / json / logs of 84 runs + 9 smoke runs; no field) | S-cheap's run folders |
| Wall | about 2 to 2.5 h: smoke ~15 min (9 three-step runs in two waves), timing ~5 min, 84 runs ~1.5–2 h (S-cheap: 121 runs in 2 h 05 at ≤ 9 at once; T2 and T3 runs take more passes per step than C2) | not measured; requested 4 h with requeue |

## Limits
1. ORCD was down while this was built: no run on the card, no 3-D smoke. The toy covers the wrappers, the nesting under the exit rule, the variants and the bit-for-bit off path; the 3-D path is S-cheap's child unchanged.
2. The cross-check compares the first scheme instance's log with `passes.csv` (S-cheap's runs build one scheme per run, `sc_variant.json` `schemes` = 1); a run with more instances is reported, not guessed.
3. On the toy T1 changed 1 decision in 47 (it adds stops where q_g is small); T2 / T3 removed 24 of 49. The toy is not the 3-D regime.
