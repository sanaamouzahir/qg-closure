# PRE-REGISTRATION — cape `LES-M2` (`NR_COMMUT_11P`), job 19833855

Registered 2026-08-07, **before the run produced any frame** (submitted
PENDING behind six jobs). Nothing cancelled.

## The run

| | |
|---|---|
| job id | **19833855** (`capecommut11`) |
| out | `FPCape-const/NR_COMMUT_11P` |
| arm | `NR_SGS=commut` — `G[source_fine(t)] − source_coarse(t)`, the FULL non-Jacobian commutator **plus** `Pi_jac`, recomputed live every step |
| filter | `NR_HOULI=0` |
| IC / t_start | `fine_ic_t45p00.npz`, t = 45.0 |
| horizon | 11 T_shed, T_shed 6.302658, dt 1.25e-4, 554,634 steps |
| `NR_SNAP_EVERY` | 5000; the 3.0 T_shed frame is automatic via `snap_phases` p=2 |
| `code_sha` | `payload_nr_perfect_run_29cb36d3721a4d00` |

`NR_HOULI=0` is deliberate and matches the FPC `commut20` (19828746) as
instructed — it keeps the run like-for-like with cape's own `LES-M0`
(`NR_SGSONLY_11P`) and `LES-M1` (`NR_SGSBRINK_11P`), both of which ran
filter-off (verified from the absent `[hou-li]` banner and
`sgs_flags.NR_HOULI = 0`).

## Why this run settles the cape question

Measured `eps` against each run's **own twin**:

| geometry | `LES-M1` (sgs_brink) `eps` | steps | withheld absolute norm (median) |
|---|---|---|---|
| FPC 20 T | 0.0030 | 237,792 | 8.42 |
| sub 8 T | 0.0246 | 597,294 | 11.21 |
| **cape 11 T** | **0.185** (range 0.16–0.31) | 554,634 | **28.83** |

`LES-M1` withholds the sponge/BC commutator, the mean-flow-advection term and
the Jacobian-ordering term; `LES-M2` supplies all of them. If cape's `LES-M2`
reaches machine precision, the missing piece is unambiguously what `LES-M1`
withheld on that geometry, and the `withheld_abs × steps` account is complete.

## PREDICTIONS — registered before any frame

**P1 (coordinator's, primary).** Cape `LES-M2` reaches machine precision
against its twin: **`eps` < 1e-10**, matching FPC's
`NR_E_OPENLOOP_COMMUT_3P` at 2.58e-14, because `commut` injects the full
residual by construction and that is geometry-independent.
**Falsified if `eps` > 1e-6**, which would mean the residual decomposition is
incomplete on cape and would be a significant finding.

**P2 (mine — the quantitative form of the same claim, and a sharper test).**
`commut` is not merely "small": on FPC it is *exactly* the required source, so
its `eps` is set by float64 round-off accumulating over the step count, not by
physics. FPC reached 2.58e-14 median in 35,669 steps. Cape runs 554,634 steps
— **15.5×** more. If the residual is complete, cape's `eps` should land within
about one to two orders of that, i.e. **1e-14 to 1e-12**, and should *grow
slowly with step count* rather than plateau at a physical level.
**Falsified if** cape's `eps` plateaus at a fixed value ≫ 1e-10 while the
identity `p_nonjac_open == commut_brink + commut_bc + mean_adv + jac_order`
still closes at round-off — that combination would mean the decomposition is
self-consistent but does not span the actual residual, which is the
significant finding P1 is guarding against.

**P3 (mine — what I expect if P1 fails, stated so it is not invented
afterwards).** Cape's obstacle sits at `xc = 5.025, yc = 1.403` with
`D = 2.6471`, i.e. within ~0.53 D of the y-boundary, unlike FPC's centred
body (`xc = yc = 12.550`). If cape's `LES-M2` does *not* reach round-off, the
first thing to check is the **sponge/BC patch interacting with the obstacle**,
because that is the one structural difference between the geometries that the
commutator decomposition treats as a single bundled `param.bc` callable. I am
registering this now so that, if P1 fails, this is a pre-stated hypothesis and
not a post-hoc story.

## Consistency check already available

Cape's `LES-M1` split identity closes at **rel_med 2.857e-16, max 4.177e-16**
over its 200 verified steps — so the *decomposition* is exact on cape. P1 and
P2 test whether the decomposed pieces **span** the residual, which is a
different question and the one that matters here.
