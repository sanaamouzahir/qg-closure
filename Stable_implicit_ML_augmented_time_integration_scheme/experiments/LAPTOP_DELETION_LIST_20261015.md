# Laptop deletion list, 2026-10-15 (list only; nothing deleted; Sanaa approves)

Scope: bulk intermediates (states, checkpoints, frames, npy/npz/h5, scratch) inside this repo and in `C:\Users\mouza\u1reg`. Bounded search only (no whole-disk scan). Inventory taken 14:16 EDT.
Rule applied: SAFE = study reported AND not an input to any queued, running, READY, moved or failed item (laptop or ORCD deploy). Policy: `memory/laptop-study-cleanup-policy.md` (keep spec, logs, reports, result JSONs, code, every reference state, the L1 stall-replay histories; ORCD/E31 exempt).

Lesson from 2026-10-14 night (B2/Q1a `f_C_lane.npy` deleted while a queue needed them): every state root that another study's code searches is KEEP, even when the owning study is finished.

## Evidence base
- Queue/runner files grepped: 632 files (`queue*`, `*.moved`, `*.failed*`, `*queue*.sh`, `*.slurm`, `.deploy_payload*`, `deploy*.sh`), including E35 `queue_E35.txt` (549 items, 71 done), `queue_E35.failed` (46 items, to be retried after the Smart App Control fix), `queue_E35.moved` (save_KHr64_x100 -> ORCD, READY not submitted), L-O1, E36, X1 (paused), X3 and all E31 R/S/K/stage1 queues.
- Code path roots read: `E35/code/e35_common.py` STATE_ROOTS = [E35 data/exp, **L1 data/exp**, **X1 data/exp**], REF_ROOTS = [E35 data/ref, **X1 data/ref**], `e35_checks.py` reads **L1 data/pool/E27/O2/stall/hist_Q1a_128_*.npz**; JAX-Fluids on PYTHONPATH = **u1reg/stock/src** (E35, E36, L1).
- Live at inventory: E35 laptop queue (last END 14:14, `march_TGVL_64_x10_M2_m20`; next items RAM-gated), 3 python processes.

## Table

| # | path | bytes | study | status | reason / reference |
|---|---|---|---|---|---|
| S1 | `C:\Users\mouza\u1reg\runs\01_tgv\stock\tgv\domain\` | 28,022,904 | U1 | SAFE | JAX-Fluids example output (h5 only). U1 reported (report/U1_report.md, issue posted). Summarised in u1reg/c11_examples_v2.json + U1 results JSONs (kept). Pattern `u1reg/runs`, `u1reg\runs`, `c11_examples_v2`: 0 hits in 632 queue/runner files and 0 in code. Other hits for `01_tgv`, `domain/data_` are ORCD JAX-Fluids example paths and generic globs, not this folder. Regenerable by u1reg/run.sh |
| S2 | `C:\Users\mouza\u1reg\runs\01_tgv\patched\tgv\domain\` | 28,022,904 | U1 | SAFE | as S1 |
| S3 | `...\runs\06_woodward_shock_tube\{stock,patched}\woodward\domain\` | 2 x 1,675,440 | U1 | SAFE | as S1 |
| S4 | `...\runs\09_twophase_sod\{stock,patched}\twophasesod\domain\` | 2 x 1,553,671 | U1 | SAFE | as S1 (h5 + xdmf) |
| S5 | `...\runs\02_sod_shock_tube\{stock,patched}\sod\domain\` | 2 x 651,000 | U1 | SAFE | as S1 |
| S6 | `...\runs\05_shock_density_interaction\{stock,patched}\shock_density_interaction\domain\` | 2 x 619,400 | U1 | SAFE | as S1 |
| S7 | `...\runs\07_modified_sod\{stock,patched}\modified_sod\domain\` | 2 x 574,392 | U1 | SAFE | as S1 |
| S8 | repo root `C\uF03AUsersmouzaAppDataLocalTemp\` (name contains U+F03A, a mangled colon) | 0 (empty dirs only) | none | SAFE | artefact of a mis-quoted Windows path (mirrors u1reg/runs tree, 0 files). Pattern `UsersmouzaAppData`: 0 hits anywhere |
| K1 | `experiments\L1_continuous_limiter\data\exp\` | 188,923,509 | L1 | KEEP | E35 STATE_ROOTS (B2_64, Q1a_128 state + f_C_lane); E35 failed items rep_B264_x1_* and save_B264_x1_wz need B2_64; the 10-14 incident files |
| K2 | `experiments\L1_continuous_limiter\data\pool\E27\` (hist_Q1a_128_x10_j198, x20_j122) | 1,342,181,392 | L1 | KEEP | policy: L1 stall-replay histories; read by E35 `e35_checks.py` line 103 and L1 `l1_tables.py` |
| K3 | `experiments\L1_continuous_limiter\data\pool\E30\ref\B2_64\` | 41,943,552 | L1 | KEEP | reference states (policy); the only local B2_64 reference (E36 LOG step-201 judgment) |
| K4 | `experiments\L1_continuous_limiter\data\scratch\hist_B2_64_x1_j12.npz` | 62,916,141 | L1 | KEEP | policy: blast step-12 stall-replay history |
| K5 | `experiments\E35_robustness_cost_arms\data\` (all) | 893,582,189 | E35 | KEEP | live queue; 46 failed items to retry; data/steps feed rep_*; data/ref + data/exp are march inputs; KHr_64 state needed by the moved ORCD save (code + state deploy pending); study not reported |
| K6 | `experiments\X1_autonomous_improvements\data\` | 421,691,827 | X1 | KEEP | X1 paused (queue not finished); data/exp and data/ref are E35 STATE_ROOTS / REF_ROOTS |
| K7 | `experiments\E31_lock_scheme\` (results, report) | 856,665,330 | E31 | KEEP | exempt by policy (ORCD study; refs/states reused) |
| K8 | `C:\Users\mouza\u1reg\stock\` | 5,528,147 | U1 | KEEP | JAX-Fluids stock src on PYTHONPATH of E35/E36/L1 runners (asserted by e35_common) |
| K9 | `C:\Users\mouza\u1reg\runs\**\*.log`, `u1reg\c11_examples_v2.json`, `run.sh`, `run.log` | ~27,478,000 | U1 | KEEP | logs and result JSON (policy) |
| A1 | `experiments\E36_exact_product_variant\data\wres\` (13 runs x u_00..u_03) | 545,266,176 | E36 | ASK | no pending item reads it (WRES lap queue EMPTY 00:10, w_eval done; WRES-EXT is an ORCD queue using ORCD data). But the lap_wres results are listed as "landed, not yet reported" in STATUS_20261015_midday.md, and `e36_wres_lap.py` eval re-reads `data/wres/*_x1_base/u_kk.npy` if re-run. SAFE once you confirm you have seen the WRES laptop verdict (E36 LOG 01:30) |
| A2 | `experiments\E36_exact_product_variant\data\e31\states\` (22 lastgood/u states) | 230,689,536 | E36 | ASK | written by the E36 lap/WRES runs (rescore is ORCD-only, POOL_STATES on /orcd); no queue reads them. Same reporting question as A1 |
| A3 | `experiments\E36_exact_product_variant\data\steps\` (B264_x1_j201, BLOB64_x2_j4) | 146,846,440 | E36 | ASK | saved failing-step inputs (the step-201 replay basis; base replay bitwise equal). No queued rep_* item now, but they are the E36 analogue of the stall-replay histories the policy keeps. Step-201 verdict written today, not yet reported |
| A4 | `experiments\group_meeting_plots_v3\taylor_green\frames_taylor_green_slices_rerender\` | 43,117,846 | videos | ASK | video review items still open (percentile-limit render, KH slice); frames may be reused |
| A5 | `experiments\E15_final_config_validation\results\slices\` | 29,077,416 | E15 | ASK | ORCD study fetches (policy exempts ORCD data); report plots derive from them |
| A6 | `experiments\E16_positivity_and_heat_limit\results\slices\` | 8,904,832 | E16 | ASK | as A5 |
| A7 | `experiments\E28_acoustic_factor_F123\results\**\ck\` (7 dirs) | 6,578,096 | E28 | ASK | march checkpoints; `t2_tables.py` / `t3_tables.py` read `ck/` to rebuild tables |
| A8 | `experiments\E12_cheap_variant_decisive\results\slices\` | 5,124,856 | E12 | ASK | as A5 |

## Totals
- SAFE: 66,193,614 bytes = **0.066 GB** (63.1 MiB): S1-S7 (U1 regression h5) + S8 (0 bytes).
- KEEP: about 3.88 GB (L1 1.64, E35 0.89, E31 0.86, X1 0.42, u1reg stock + logs 0.03).
- ASK: 1,015,605,198 bytes = **1.02 GB** (E36 0.92 of it; A1 alone 0.55).
- Not counted: session scratchpad (outside scope of this list).

## Commands (SAFE items only; PowerShell; paste one line at a time)

Free space before (run again after):
```powershell
Get-PSDrive C | Select-Object @{n='FreeGB';e={[math]::Round($_.Free/1GB,2)}}, @{n='UsedGB';e={[math]::Round($_.Used/1GB,2)}}
```

Preferred: move to the Recycle Bin. Load once:
```powershell
Add-Type -AssemblyName Microsoft.VisualBasic
```
Then one line per item:
```powershell
[Microsoft.VisualBasic.FileIO.FileSystem]::DeleteDirectory('C:\Users\mouza\u1reg\runs\01_tgv\stock\tgv\domain','OnlyErrorDialogs','SendToRecycleBin')
[Microsoft.VisualBasic.FileIO.FileSystem]::DeleteDirectory('C:\Users\mouza\u1reg\runs\01_tgv\patched\tgv\domain','OnlyErrorDialogs','SendToRecycleBin')
[Microsoft.VisualBasic.FileIO.FileSystem]::DeleteDirectory('C:\Users\mouza\u1reg\runs\06_woodward_shock_tube\stock\woodward\domain','OnlyErrorDialogs','SendToRecycleBin')
[Microsoft.VisualBasic.FileIO.FileSystem]::DeleteDirectory('C:\Users\mouza\u1reg\runs\06_woodward_shock_tube\patched\woodward\domain','OnlyErrorDialogs','SendToRecycleBin')
[Microsoft.VisualBasic.FileIO.FileSystem]::DeleteDirectory('C:\Users\mouza\u1reg\runs\09_twophase_sod\stock\twophasesod\domain','OnlyErrorDialogs','SendToRecycleBin')
[Microsoft.VisualBasic.FileIO.FileSystem]::DeleteDirectory('C:\Users\mouza\u1reg\runs\09_twophase_sod\patched\twophasesod\domain','OnlyErrorDialogs','SendToRecycleBin')
[Microsoft.VisualBasic.FileIO.FileSystem]::DeleteDirectory('C:\Users\mouza\u1reg\runs\02_sod_shock_tube\stock\sod\domain','OnlyErrorDialogs','SendToRecycleBin')
[Microsoft.VisualBasic.FileIO.FileSystem]::DeleteDirectory('C:\Users\mouza\u1reg\runs\02_sod_shock_tube\patched\sod\domain','OnlyErrorDialogs','SendToRecycleBin')
[Microsoft.VisualBasic.FileIO.FileSystem]::DeleteDirectory('C:\Users\mouza\u1reg\runs\05_shock_density_interaction\stock\shock_density_interaction\domain','OnlyErrorDialogs','SendToRecycleBin')
[Microsoft.VisualBasic.FileIO.FileSystem]::DeleteDirectory('C:\Users\mouza\u1reg\runs\05_shock_density_interaction\patched\shock_density_interaction\domain','OnlyErrorDialogs','SendToRecycleBin')
[Microsoft.VisualBasic.FileIO.FileSystem]::DeleteDirectory('C:\Users\mouza\u1reg\runs\07_modified_sod\stock\modified_sod\domain','OnlyErrorDialogs','SendToRecycleBin')
[Microsoft.VisualBasic.FileIO.FileSystem]::DeleteDirectory('C:\Users\mouza\u1reg\runs\07_modified_sod\patched\modified_sod\domain','OnlyErrorDialogs','SendToRecycleBin')
Remove-Item -LiteralPath ('C:\Users\mouza\Downloads\qg-closure\Stable_implicit_ML_augmented_time_integration_scheme\C' + [char]0xF03A + 'UsersmouzaAppDataLocalTemp') -Recurse
```
(S8 is empty folders, so it uses Remove-Item; the U+F03A character is built with `[char]0xF03A` because it cannot be typed.)

Alternative without the Recycle Bin (permanent), same paths:
```powershell
Remove-Item -LiteralPath 'C:\Users\mouza\u1reg\runs\01_tgv\stock\tgv\domain' -Recurse
Remove-Item -LiteralPath 'C:\Users\mouza\u1reg\runs\01_tgv\patched\tgv\domain' -Recurse
Remove-Item -LiteralPath 'C:\Users\mouza\u1reg\runs\06_woodward_shock_tube\stock\woodward\domain' -Recurse
Remove-Item -LiteralPath 'C:\Users\mouza\u1reg\runs\06_woodward_shock_tube\patched\woodward\domain' -Recurse
Remove-Item -LiteralPath 'C:\Users\mouza\u1reg\runs\09_twophase_sod\stock\twophasesod\domain' -Recurse
Remove-Item -LiteralPath 'C:\Users\mouza\u1reg\runs\09_twophase_sod\patched\twophasesod\domain' -Recurse
Remove-Item -LiteralPath 'C:\Users\mouza\u1reg\runs\02_sod_shock_tube\stock\sod\domain' -Recurse
Remove-Item -LiteralPath 'C:\Users\mouza\u1reg\runs\02_sod_shock_tube\patched\sod\domain' -Recurse
Remove-Item -LiteralPath 'C:\Users\mouza\u1reg\runs\05_shock_density_interaction\stock\shock_density_interaction\domain' -Recurse
Remove-Item -LiteralPath 'C:\Users\mouza\u1reg\runs\05_shock_density_interaction\patched\shock_density_interaction\domain' -Recurse
Remove-Item -LiteralPath 'C:\Users\mouza\u1reg\runs\07_modified_sod\stock\modified_sod\domain' -Recurse
Remove-Item -LiteralPath 'C:\Users\mouza\u1reg\runs\07_modified_sod\patched\modified_sod\domain' -Recurse
```

## Note
The real reclaim is in ASK (1.02 GB, mostly E36 laptop WRES/lap data). One answer settles A1-A3: "I have seen the E36 laptop WRES and step-201 verdicts". Then they move to SAFE (A3 only if you also release the saved step inputs). L1's 1.64 GB stays KEEP while E35 runs and its failed items await retry.

## Done (2026-10-15 15:47-15:50 EDT, Opus agent)
Approval: Sanaa ~15:50, verbatim "laptop; approved". Covers SAFE S1-S8 and ASK A1-A3 (E36 laptop data). A4-A8 and every KEEP item untouched.

Re-verification before any move (WSL relaunch 15:03, X3/X4 started since the list):
- Grepped 1,026 files: all queue files (`queue*`, `*.moved*`, `*.failed*` incl. `.pre_sac_*` / `.pre_fix_*` backups), runner scripts (`*queue*.sh` incl. both `*_queue_wsl.sh` WSL copies, `*runner*`, `WSL_RUNNER_READY.md`), `.deploy_payload*`, `deploy*.sh`, `*.slurm`, all of `experiments/X3_numerics_lane/` and `experiments/X4_hem_novelty/` (<5 MB files), and the E31 notes/queues mentioning READY (72 files).
- Patterns: `u1reg/runs`, `u1reg\runs`, the seven example dir names, `UsersmouzaAppData`, `E36_exact_product_variant/data`, `data/wres`, `wres/`, `e31/states`, `B264_x1_j201`, `BLOB64_x2_j4`.
- U1 hits: only generic JAX-Fluids example paths (`examples/examples_3D/01_tgv/numerical_setup.json`, U1 ORCD slurm loop). None point at `u1reg\runs`.
- E36 hits: only E36's own laptop queues (`queue_lap_E36.txt`, `queue_lap_WRES.txt`), every item already in `.done` (0 pending), `.failed` empty, `STOP_WRESLAP` present, no E36 runner process. `e31_tables.py` only WRITES `E36/report/*.md`. "e36" tokens in X3 queues are an E31 option flag, not a data path.
- Running processes (Windows: X3 `x3_spectrum.py` H1_128 / HOTCOND_64, X3 `check_item1.py`, X4 `x4_jprime.py`, `x4a_sumstab_certificate.py`; WSL: none at check time): X3 states come from `E35/data/exp/...` (KEEP); X4 reads its own `inputs/`.
- Result: nothing newly referenced. No item moved to KEEP. No INCIDENT_LOG entry needed.

Moved to the Recycle Bin (one `DeleteDirectory(..., 'SendToRecycleBin')` per path, all rc=0):
| # | path | bytes |
|---|---|---|
| S1-S7 | the 12 `C:\Users\mouza\u1reg\runs\...\domain` folders | 66,193,614 |
| A1 | `experiments\E36_exact_product_variant\data\wres` | 545,266,176 |
| A2 | `experiments\E36_exact_product_variant\data\e31\states` | 230,689,536 |
| A3 | `experiments\E36_exact_product_variant\data\steps` | 146,846,440 |
| | total | 988,995,766 (0.99 GB) |
Kept beside them: u1reg `*.json` / `output.log` per run; `E36/data/e31/steps/` (1.7 MB, not on the list).

Skipped:
- S8 (repo-root `C` + U+F03A + `UsersmouzaAppDataLocalTemp`, empty folders, 0 bytes): the move was DENIED by the permission system (auto-mode classifier, "Irreversible Local Destruction"). Not retried. Command for Sanaa to run herself (PowerShell):
  `Add-Type -AssemblyName Microsoft.VisualBasic; [Microsoft.VisualBasic.FileIO.FileSystem]::DeleteDirectory(('C:\Users\mouza\Downloads\qg-closure\Stable_implicit_ML_augmented_time_integration_scheme\C' + [char]0xF03A + 'UsersmouzaAppDataLocalTemp'),'OnlyErrorDialogs','SendToRecycleBin')`
  Note: A1-A3 were issued in the same parallel batch as S8 and had already run when the denial came back; no move was issued after it.

Free space on C: before 766,267,670,528 B (15:47), after 766,265,876,480 B (15:50). No change because the Recycle Bin stays on C:. The 0.99 GB is reclaimed only when the Recycle Bin is emptied (other live jobs also write meanwhile).
