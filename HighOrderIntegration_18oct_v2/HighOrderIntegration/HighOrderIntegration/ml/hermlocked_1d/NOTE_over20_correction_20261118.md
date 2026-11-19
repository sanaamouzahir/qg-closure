# Correction to the lock note about full steps above 20 passes (1-D, 18 Nov 2026, late evening)

This note corrects one sentence of `experiments/spec/HERM_LOCKED_spec_20261118.md`, Sanaa's ruling 6 of the late evening. That file is not edited.

## What the lock note says

Under "Two checks to add for the 1-D rerun", the note says:

> Exit rule: list every exit-rule reject on a run that had no rejected step before. Expected none on the 288 regular runs, since no step there takes more than 16 passes.

## What the stored records show

The source is the 411 stored g7 HERM runs, jobs 1904765 and 1906611. The file is `Downloads\herm_locked_gate1_20261118\1d\pstar\over20_per_run.csv`, made by `code/pstar_1d.py` from the stored per-run counters.
- **369 runs** have no accepted full step above 20 passes. This is exact.
- **42 runs** can have one. Among them:
  - **34 runs certainly have at least one.** For 6 of them the count is exact:
    - Fisher-KPP front, M 256, 512, 1024 and 2048, N_t 6: two steps each;
    - advection-diffusion with varying velocity, n = 3, M 1024 and 2048, N_t 16: one step each.
  - The 34 runs hold between 115 and 496 such steps in total.
- 39 of the 42 runs are completed, not in the rejected regime. By family:

  | family | runs |
  |---|---|
  | advection-diffusion | 9 |
  | Buckley-Leverett | 8 |
  | low-Mach gas heating | 6 |
  | Zeldovich | 5 |
  | Fisher-KPP | 4 |
  | viscous Burgers | 4 |
  | bistable Burgers | 3 |
  | cubic flux transport | 3 |

So the sentence "no step there takes more than 16 passes" does not hold for the stored runs as a whole. Accepted full steps above 20 passes occur in at least 34 stored runs. Under the lock, the exit rule rejects them by k = 19, or by k = 13 with B = 13. Those runs will change.

I cannot say whether these runs are among the "288 regular runs": that list is not on the laptop.

## Corrected expectation

- Exit-rule rejects are expected on the 42 runs of over20_per_run.csv. In the 34 runs with a certain step above 20 passes, the lock must reject at least one step each, as fallbacks.
- On the other 369 runs, exit rejects can still occur: a step that would have needed 18 to 20 passes is rejected too. For a typical rate, the exit rule predicts the overrun before the pass count reaches it.
- The before / after table for the 42 runs is built by the campaign job, from `hl_post.py` and `expected/before_42.csv` (made by `build_before42.py`). It covers exit rejects, fallbacks, cost and the errors at T, for each of the four series. Section 12's list of "every exit reject on a run that had no rejected step before" comes from the campaign records.
