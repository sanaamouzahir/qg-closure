# PRE-REGISTRATION — Run A (`NR_HL_SGSONLY_20P`) and Run B (`NR_COMMUT_20P`)

Registered 2026-08-07, **before either run produced a stats frame**. Both
were PENDING at the time of writing (job ids below). Nothing is cancelled;
the cape/sub Brinkman arms and job 19824068 were left alone.

| | Run A | Run B |
|---|---|---|
| job id | **19828745** (`hlsgs20`) | **19828746** (`commut20`) |
| `NR_SGS` | `sgsonly` — `Pi_jac = Jbar(t) − j32(qbar(t))` | `commut` — `G[source_fine(t)] − source_coarse(t)` |
| `NR_HOULI` | **1** | **0** (see note) |
| horizon | 20 T_shed | 20 T_shed |
| member / IC | FPC-const / `fine_ic_t45p09.npz`, t_start 45.09 | same |
| `NR_SNAP_EVERY` | 5000 | 5000 |
| `NR_CODE_SHA` | `payload_nr_perfect_run_788bcb47da9fa4b5` | same |

Snapshots land at exactly **3.0 T_shed** without needing `NR_SNAP_EVERY`:
`snap_phases` p=2 evaluates at `t0_stats + 2·T_shed = t_start + 3·T_shed`
(step 35669, the step the 3-period runs ended on), and `{n_steps}` gives the
20 T_shed frame. `NR_SNAP_EVERY=5000` adds periodic frames and incremental
saving, matching `NR_SGSBRINK_20P`.

**Run B filter setting.** `NR_HOULI=0` is deliberate. Run B completes the
comparison against case 02 (`NR_SGSONLY_20P`) and case 07
(`NR_SGSBRINK_20P`), and both ran with the filter OFF
(`NR_SGSBRINK_20P` meta: `sgs_flags.NR_HOULI = 0`), as did the 3 T_shed
`commut` run it extends (`NR_E_OPENLOOP_COMMUT_3P`, launched 2026-08-06
13:16, before the Hou-Li block existed). Turning it on would break the
like-for-like.

`code_sha` is the sha256 of the actual payload computed at submit time, not
a job name — the defect that forced cases 02/03/06 to be identified from
slurm logs.

---

## 1. THE PREDICTION AS STATED IS NOT YET FALSIFIABLE — the baseline mixes
## two metrics and two rigs

The registered expectation was: *Run A "stays materially WORSE than
no-closure (rel 1.403 with the filter)"*, citing `NR_SGSONLY_20P` at
**err_rel median 1.724** and `NR_HL_SGSONLY` at **1.598**.

Those three numbers are not commensurable:

| number | quantity | where it comes from | rig |
|---|---|---|---|
| 1.724, 1.598 | **`err_rel`** = `max|q̂_c − T_next| / max|T_next|`, a SPECTRAL MAX-NORM ratio, sampled at stats cadence | `stats.npz` / the `[perfect] DONE` log line | ORCD lockstep |
| 1.403 | **`rel`** = valid-masked physical-space relative L2 (`metrics.metric_row`, metric_version 4) | `progress.csv` | **mseas** `NR_ref_none_houli` |

Two different metrics, and the "no-closure" leg is from a **different rig
with a different truth object** — mseas `nr_ref_run.py` compares against
stored `omega_bar` frames, the lockstep rig against the live filtered fine
twin. A verdict built on that comparison would not be about the closure.

**The like-for-like comparison exists and I have pulled it.** Same rig, same
`progress.csv` `rel`/`corr`, same metric_version 4, same valid mask:

| run | arm | Hou-Li | T | `rel` med | `rel` last | `corr` med | `corr` last |
|---|---|---|---|---|---|---|---|
| `NR_E_NOSOURCE` | nosource | off | 3 | 1.4096 | 1.9493 | 0.3095 | 0.1017 |
| `NR_HL_NOSOURCE` | nosource | **ON** | 3 | **1.2667** | **1.3570** | 0.3161 | 0.1326 |
| `NR_E_SGS_ONLY` | sgsonly | off | 3 | 1.2973 | 1.5487 | 0.5622 | 0.4929 |
| `NR_HL_SGSONLY` | sgsonly | **ON** | 3 | **1.3258** | **1.5962** | **0.5507** | **0.4796** |
| `NR_SGSONLY_20P` | sgsonly | off | 20 | 1.6324 | 1.5501 | 0.4367 | 0.4795 |
| `NR_SGSBRINK_20P` | sgs_brink | off | 20 | 0.0048 | 0.0030 | 1.0000 | 1.0000 |
| `NR_E_OPENLOOP_COMMUT_3P` | commut | off | 3 | 0.0000 | 0.0000 | 1.0000 | 1.0000 |

**The correct baseline for Run A is `NR_HL_NOSOURCE`: `rel` median 1.2667,
last 1.3570** — not 1.403, and not an `err_rel` number.

---

## 2. RESTATED, AND NOW FALSIFIABLE

**Prediction A1 (the coordinator's, on the corrected baseline).** At 20
T_shed with the filter ON, `NR_HL_SGSONLY` has `rel` median **> 1.267**
(the `NR_HL_NOSOURCE` median) — the sub-grid term alone remains worse than
no closure on the norm.
*Direction already supported at 3 T_shed:* 1.3258 vs 1.2667 (+4.7% on the
median), 1.5962 vs 1.3570 (+17.6% on the last frame). Run A tests
persistence to 20 T_shed.
**Falsified if** `rel` median ≤ 1.267. Flag immediately if so.

**Prediction A2 (mine, and it qualifies A1 — register both).** The
"materially worse" reading is TRUE ONLY ON THE NORM. On correlation the same
arm is much BETTER than no closure: `corr` median **0.5507 vs 0.3161**
(1.74×) and last-frame **0.4796 vs 0.1326** (3.6×). I predict Run A keeps
`corr` median **> 0.40**, i.e. well above the no-closure 0.316, while `rel`
stays above the no-closure value.
**Consequence:** "a partial correction is worse than none" must not be
reported from `rel` alone — that violates the tri-objective law (never one
axis without the others). The honest statement is *the sub-grid term
substantially improves pattern agreement and degrades amplitude*.
**Falsified if** `corr` median ≤ 0.32 (no better than no closure).

**Prediction A3 (mine — the sharpest, and it reassigns the cause).** The
"worse than none" conclusion is **created by the Hou-Li filter, not by the
closure term**. With the filter OFF at 3 T_shed the sub-grid term BEATS no
closure on the norm (1.2973 vs 1.4096, −8%); with it ON, it loses (1.3258 vs
1.2667, +4.7%). The filter improves the no-closure baseline by 10%
(1.4096 → 1.2667) and makes the closure arm slightly worse (1.2973 → 1.3258).
So the two treatments are not additive and the filter is doing the work the
closure is being credited/blamed for.
**Falsified if** Run A's `rel` median comes in below `NR_SGSONLY_20P`'s
1.6324, i.e. if the filter helps the closure arm at long horizon the way it
helps the baseline at short horizon.

**Prediction B.** Run B (`commut`, filter off) reproduces
`NR_E_OPENLOOP_COMMUT_3P`'s machine-precision tracking at 20 T_shed:
`err_rel` median < 1e-10, `corr` > 0.9999, `rel` < 0.01 — bracketing
`NR_SGSBRINK_20P` (rel 0.0048) from below, since `commut` contains the
sponge/BC commutator that `sgs_brink` withholds.
**Falsified if** `rel` median > 0.01, which would mean the full commutator
does not close the coarse equation at long horizon and something in the
lockstep is drifting.

---

## 3. A GAP THAT BLOCKS THE 20 T_shed VERDICT — decision needed

**There is no 20-period no-closure run on the lockstep rig, with or without
the filter.** Every `nosource` run is 3 T_shed. So Run A can be compared
against a 20-period baseline only by borrowing the 3 T_shed number, which is
exactly the kind of cross-horizon comparison CONVENTIONS §8 bans for field
panels and which is no safer for a scalar.

The project's own standing rule is in `nr_nn_run.py`'s docstring: *"arm =
'none': no closure at all — the mandatory baseline. A closure result without
its baseline is uninterpretable."*

**Recommendation:** queue one more job, `NR_SGS=nosource`, `NR_HOULI=1`,
20 periods, same IC — call it `NR_HL_NOSOURCE_20P`. It is the cheapest run in
the set (no fine Jacobian, no filter chain on the fine side; the 3-period
version took 402 s, so ~45 min for 20). It costs a queue slot and nothing
else, and without it predictions A1 and A3 cannot be evaluated at the horizon
they are stated for.

I did **not** submit it: GPUs are contended, the coordinator's priority order
was explicit, and adding a third job unasked is a resource decision that
isn't mine. One command, ready to go.

---

## 4. Provenance

Numbers in §1 read from each run's own `progress.csv` (`metric_version 4`)
on ORCD, 2026-08-07, via the `rel`/`corr` columns only — no re-derivation.
`err_rel` values quoted from the `[perfect] DONE` lines of slurm logs
19796664 and 19805156. Preflight (`preflight.py`) passed clean on
`nr_perfect_run.py`, `nr_common.py`, `closure_forcing.py`, `jacobian32.py`,
`refilter_specg.py`, `metrics.py` before either sbatch.
