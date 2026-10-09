# Ruling A band + Ruling B hot-bump default — GPU validation TODO (ready to run, NOT queued)

Written 2026-10-09. Do NOT queue before order 4 is recovered (Sanaa paused our scheme on the cluster). Run with the
NEW weights (post order-4 recovery), the band ON (`e25_guard.BAND["on"] = True`, the default), one fresh python process
per entry, L40S, float64 asserted. Deploy the laptop `code/` (sha-stamped) — the band needs `install()` AFTER
`F._imports()` so that `e10_reuse.GCRO` is patched (the rule raises otherwise).

## Entries
| # | entry id (E25 driver form) | what | pass criterion / what to record |
|---|---|---|---|
| 1 | `NEW\|H1_128\|x1000\|g` | strong heater 128³, 1000 h_RK3 (K = 9000, 9 steps), band ON | all steps accepted; per step `band.fired/outcome`, rescue ‖G‖/‖G0‖; error at T vs E15 arm c 9.84e-6 |
| 2–4 | `REP\|H1_128\|x1000\|g\|r2..r4` | 3 replicas of #1 (fresh process each) | 4/4 complete is the target; report how many steps the band fired on and every rescue outcome |
| 5 | `NEW\|B2_64\|x2\|gb` | blast 64³, 2 h_RK3 (K = 120), c = 1e-2 | replay says floor 9.6e-3 > 2e-3 → still fails at step 50 unless the new weights change the floor; record floor and clause |
| 6 | `NEW\|Q1a_128\|x300\|g` | spot regression: weak heater 300 h_RK3 | band must not fire (or record why); clauses vs the band-OFF run of the same weights |
| 7 | `NEW\|H1_128\|x450\|g` | spot regression: strong heater 450 h_RK3 | as #6 |
| 8 | `NEW\|B2_128\|x2\|gb` | spot regression: blast 128³ 2 h_RK3 | as #6 |
| 9 | `NEW\|HOT_64\|x200\|ii5g`, `x1000`, `x3000` | Ruling B recheck: hot bump at the adopted default (u⁰ = u_n, items 1+3+5, guard 1e-3) | converge at 200/1000 (E25: 2 / 12 refusals); 3000 expected to fail; errors vs own reference |
| 10 | #6–#8 with `band=False` | band-OFF twins with the same weights | identical clauses to band ON wherever the band did not fire (laptop test A6 says so; confirm on GPU, within GPU non-determinism) |

## Readout
- Per (case × Δt) table: steps, clause counts incl. `S0_band_rescue`, band fires, rescue outcomes, error at T, cost.
- Any step where the band fired: floor/‖G0‖, rescue ‖G‖/‖G0‖, inner its of the rescue pass (cost of the rescue).
- Compare against the offline replay (`report/E25_band_replay.md`): the replay predicted band fires on the three failed
  1000 h steps (floor 1.029e-3; rescue must cut ‖G‖ by 2.9 %) and none on the blast.
