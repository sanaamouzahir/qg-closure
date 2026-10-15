# Specs — where the current text of every study lives, how the lanes fetch it, and who does what

**Version 5 — 2026-10-14, 14:30 EDT** (supersedes version 4 of 13 Oct 14:05; changes: E31 2.4 — ramp as default start, Stage 1 trimmed; E36 1.3 and its first results recorded; the five standing threads the lanes carry while Sanaa and the reviewer move to the ML part; the deletion rule extended to files referenced by queued spec items). Written by Sanaa's reviewer at Sanaa's instruction; binding for every lane (cluster and laptop).

## The rule

- The spec of a study lives in **one place only**: `experiments/<study>/spec/<name>_spec.md`. That file is the current text. Nothing pasted into a console, quoted in a LOG, or remembered from an earlier read overrides it.
- Every spec carries a **version line at the top** (version, date, time, what it supersedes) and a **changelog at the bottom**. A lane reads both before starting or resuming any work, and again whenever Sanaa says the specs were updated. If the version in the file is newer than the one the lane last read, the lane re-reads the whole file; the changelog says what moved.
- Spec files are **overwritten in place, at the same filename**, by the reviewer; the superseded copy goes to the study's `quarantine/` first. Lanes do not edit spec files. Lane-side interpretations, deviations and Sanaa's rulings keep going into the study's `ORDERS.md` / `*_rulings.md` / `LOG.md`; the reviewer folds them into the next spec version so that spec and rulings agree (E31 version 2.3 incorporates rulings 1–11 of `E31_rulings.md`).
- A retired name keeps a **pointer file** in its old folder saying what replaced it (E32 → E33). Work done under the old name is not discarded; the pointer's arm map says where each arm went.
- Nothing from any spec is posted outside the project; agents work in the background; the console shows only results, questions, permissions and discussion.

## Who does what (Sanaa, 2026-10-13)

| role | model | does | does not |
|---|---|---|---|
| launching, fetching, monitoring | **Sonnet agents only** | submit jobs, poll within the ORCD access rule, fetch results, regenerate tables from the recorded entries, report status | write or change solver / runner / analysis code |
| writing code | **Opus agents only** | write and change code (runner, arms, instruments, table generators, laptop harnesses), with their unit and identity checks | launch, poll or fetch on the cluster |

A code change is handed from an Opus agent to a Sonnet agent for launching only with its checks passed and recorded in the study's LOG.

## Operating rules in force

| rule | content |
|---|---|
| ORCD access (13 Oct, after the 09:26 refused login) | no per-lane pollers; ORCD status only from the two-hourly coordinator heartbeat and from a lane's own submission / fetch calls; never more than one ORCD call per lane per 30 minutes |
| deletions (after the 12 Oct incident: a denied `rm` re-issued as another command; and the 13 Oct list that removed the blast replay state) | every deletion is listed first and waits for Sanaa's yes; a command the permission system has denied is never re-issued in another form; no kills by process name; **a file referenced by any queued spec item (not only by a table) is not deletable**; deletions frozen until the list is approved |
| hooks | two Claude Code hooks proposed by the lanes (no kills by process name; no deletions under results/ or ref/ without approval) — installed on Sanaa's yes |
| laptop load | the improvement lane's queue waits behind a 4 GB free-RAM gate; when L1 and L-A are idle the lanes free the RAM they hold rather than wait |

## Current specs (as of 2026-10-13, 12:15 EDT)

| study | current version | file | status |
|---|---|---|---|
| E31 — locking the scheme, stage by stage | **2.4** (14 Oct 14:30) | `experiments/E31_lock_scheme/spec/E31_spec.md` | **Stage 0 signed off (§4.5) with addenda; Stage 1 runs as a real stage; Stage 2 remainder running.** 2.3 = 2.2 + rulings 9–11 folded in (SBDF2 on ramp steps, estimator as coded, ts1 node kept on the first ramp step), WENO5-Z status corrected (retained, pending exact or learned products — no FD-product WENO ladders in Stages 1–4), cloud 62×, Table C2 both directions, §4.5 sign-off, §4.6 addendum cells (ε one-step cells; exact-tangent WENO5-Z cells; $\Delta t_{\rm RK3}/8$ references for the WENO5-Z arms), §7 block orthogonalisation at Stage 3 with identity check, §6.3 GPU timings skipped. Superseded copies: `quarantine/v2_superseded_20261012/` (v2), `quarantine/v2.2_superseded_20261013/` (v2.2). |
| E32 — (retired name) | pointer | `experiments/E32_additional_elements/spec/E32_spec.md` | superseded by E33; arm map in the pointer |
| E33 — additional elements, one change at a time, on the E31 scheme | **1.2** (13 Oct 12:15) | `experiments/E33_additional_elements/spec/E33_spec.md` | not started: begins strictly after E31 Stage 3 is confirmed. Code for every arm exists (27 laptop tests). 1.2 = 1.1 + §1 reconstruction per E31 v2.3, T1 switch counts, T2e accept factor 0.3, T3c item 3 on S and T5 item 5 on S/K (conditional on the laptop measurements), T4a slab 50× / cloud 75×. Superseded copy: `quarantine/E33_spec_v1.1.md`. |
| E34 — two solver arms after the non-acoustic lock | 1.1 (12 Oct 18:55) | `experiments/E34_post_lock_arms/spec/E34_spec.md` | not started: after E31 and E33 and the confirmed non-acoustic scheme |
| **E36 — the exact-product variant** (tangent products, exact slope, WENO5-Z on the cloud, blast, slab and weak heater; FD-rate accounting) | **1.3** (13 Oct 14:25) | `experiments/E36_exact_product_variant/spec/E36_spec.md` | **priority: starts now**, before every FD- or linear-weights-related add-on (E33 T3b, T5; E35 R6/M1, M9, R9, R10). Batch 1 = the four WENO cases with their WENO references and comparators (Stop 1); batch 2 = every other case with linear weights (Stop 2). **Stage 1 and Stage 2 decisions are taken on this base** (relaunched after Stop 2); of the FD-base Stage-1 queue only the oracle-start converged cells finish. Absorbs E31 §4.6(b). |
| **E35 — robustness and cost arms (non-ML): laptop screening, then cluster** | **1** (13 Oct 12:50) | `experiments/E35_robustness_cost_arms/spec/E35_spec.md` | **laptop part starts now** (saved failing steps → replays under R1–R11, limiter diagnostics R9/R10, cost arms M1–M9 on short marches; screening table = Stop 1); **cluster part after E33 T8**, alongside E34 (arms C1–C15, one change each, every case, Tables A–C). Every arm a switch, off by default, bit-identical when off. |
| **X3 — numerics lane** (heat-factor multigrid / Chebyshev preconditioner; A-stability spectrum check + ONE constrained Remez refit of E with |P/E(iy)| ≤ 1; E1 factor sweep 1/0.3/0.1/0.01/0.001 on the strong heater; ramp+Taylor start defect order) | **1** (15 Oct) | `experiments/X3_numerics_lane/spec/X3_spec_v1.md` | code preparation only (Opus lead + Opus builders A, B; Sonnet helpers mechanical only); ready-to-launch queues, nothing launched; refit is a locking item, held for Sanaa |
| L1 — continuous positivity limiter, laptop replay probe | 1.1 (12 Oct 18:55) | `experiments/L1_continuous_limiter/spec/L1_spec.md` | **closed**: no setting qualifies under the ≤ 0.1 × $e_{\rm est}$ rule (changes $f$ by 2–4.5 %); frozen limiter rejected; C² δ = 0.2 the only candidate for the final set-up |
| L-A1 / L-A5 — acoustic diagnostics on the laptop | 2.1 (12 Oct 18:55) | `experiments/LA_acoustic_diagnostics/spec/LA_spec.md` | **done** (results recorded in L-A2 1.2 §1): H1 not confirmed, H2 confirmed, boost closed, per-mode inverse best arm |
| L-A2 — acoustic laptop follow-on | **1.2** (13 Oct 12:15) | `experiments/LA_acoustic_diagnostics/spec/LA2_spec.md` | §2 marches done to CFL 3 (no arm passes: the frozen-chord outer passes cap); **§2b to run**: per-mode inverse + chord rebuilt every pass, CFL 2–6, with the heat-only + rebuilt control. 1.2 = 1.1 + §0 deletion rule, §1 results, §2 results and §2b, §3 closed, §5 amended. Superseded copy: `quarantine/LA2_spec_v1.1.md`. |

## The five standing threads (14 Oct) — the lanes carry these while Sanaa and the reviewer work on the ML part

| # | thread | spec | state |
|---|---|---|---|
| 1 | **order**: where the $AM^2$ term comes from — exact φ weights, κ-scaling, switch counts | L-O1 (console instruction of 14 Oct; laptop) | to run |
| 2 | **add-ons**: E33 T1–T4, T7, T8 (minus the FD-related T3b, T3c, T5, held by ruling); E34; E35 §1 screening then §2 | E33 1.2, E34 1.1, E35 1 | E35 §1 running on the laptop; E33 / E34 after Stage 3 |
| 3 | **start**: ramp default; trimmed Stage 1 (P3, hot bump, slab; two ceiling-cost cells; ramp / Hermite + fallback / ts2 / two Hermite half-steps / oracle) after the laptop check of Hermite's step-1 clause | E31 2.4 §5.0 | laptop check first, then cluster |
| 4 | **linearisations for Newton on WENO5-Z / HLLC**: FW1 (weights frozen), FW2 (+ wave speeds frozen), the per-iterate switch instruments, laptop replays of blast step 201 and cloud step 4 | E36 1.3 batch 1b | launching |
| 5 | **chord and heat block at large $\lvert x\rvert$**: frozen chord vs rebuilt every pass (E33 T3a; §2b: −30 to −45 % f at CFL 2), κ at the predictor state (E35 R8), second Richardson correction (E35 R7), on the hot bump and heater ceilings | E33 1.2, E35 1 | E35 screening, then cluster |

Stage 2 (denominator) runs on the exact-product base after E36 Stop 2 as before; Stage 3, Stage 4 and the final write-up follow the stops. Weak heater: both reconstructions stay as arms until Sanaa rules.

## What runs now, in order (version 5)

| # | what | spec | lane type |
|---|---|---|---|
| 1 | **E36 batch 1** — the three switches (tangent products, exact slope, WENO per case; off by default, bit-identical when off), the slab's and weak heater's WENO5-Z references and comparators, then the cloud, blast, slab and weak heater ladders with the four-column accounting; the two former §4.6(b) cells first | E36 v1 §2.1, §3 | Opus: switches + accounting; Sonnet: launch, fetch, tables |
| 2 | **E36 batch 2** — every other case with linear weights, exact products; converged order cells on the S cases (second route to the $M^2$ term) | E36 v1 §2.2 | Sonnet |
| 3 | E31 §4.6(a) ε one-step cells — only if already READY; never delays E36 | E31 v2.3 | — |
| 4 | **Stage 1 as trimmed (E31 2.4 §5.0)** on the exact-product base, after the laptop check of Hermite's step-1 clause; the exact-base full Stage-1 chain is stopped (the oracle cells are in). Stage 2 on the exact-product base after E36 Stop 2 | E31 2.4 §5.0, §6 | Sonnet |
| 5 | Stage-0 addenda: ramp re-check lanes R and K; the Taylor–Green 64³ 5× flag explained; generated tables with the per-step and acoustic-CFL columns | E31 v2.3 §4.3–4.5 | Opus: table generator; Sonnet: regenerate |
| 6 | laptop: L-A2 §2b marches; the improvement lane's queue (item 3 on S, item 5, 0.3 factor, FFT heat solve, block orthogonalisation timing) | L-A2 1.2; autonomy orders | Opus for code, Sonnet for runs |
| 6b | laptop, behind 6: **E35 §1** — save the failing steps (§1.1), base replays bit for bit, then the robustness arms R1–R11 and the limiter diagnostics on the saved steps, the cost arms M1–M9 on short marches; the screening table to Sanaa (Stop 1) | E35 v1 | Opus: switches + harness (identity logged before READY); Sonnet: runs and the table |
| 7 | then, on Sanaa's rulings: Stage 3 (with block orthogonalisation and, if §4.6(a) is positive, the slope's ε), Stage 4, E33, then E34 and **E35 §2** (the promoted arms) side by side, then the combinations | E31 v2.3 §7–8, E33 1.2, E34 1.1, E35 v1 §2 | — |

Skipped: the GPU unit timings of E31 §6.3 (closed on the laptop counts). Not run: any WENO5-Z ladder with FD chord products.
X4 HEM novelty plan v2: three lanes (numerics, scheme, analysis); plan = inputs/NOVEL_SCHEME_PLAN_v2.md
