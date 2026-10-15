# Overnight orders — Sanaa away 2026-10-14 night → 2026-10-15

Sanaa, verbatim: "check orcd consistently for the results (same with laptop), once pre stage 1 are done with their positive results immediately launch stage 1 on these cases (same for weno/ convergence fixes and cheks)> pre stage 1 then stage 1 immediately and keep checking orcd and adding the addons to make the scheme more accurate more stable and cheaper. ALl work done by bakcrgound agents, all fetching and launching done by sonnet agents, all judgment calls, autonomous fixes and decison by opus agents. Full autonomy till i am back tmr"

## Roles (binding)
- Sonnet: fetch, launch, monitor, regenerate tables. Never judges, never edits code.
- Opus: every judgment (pass/fail of a pre-Stage-1 item, lock decisions, Stage-1 launch decision per case, fixes, new add-ons), all code. Hands code to Sonnet only with unit + identity checks logged.
- Coordinator: dispatches on each heartbeat; screen stays clean (results, STOPs, decisions only).

## Pipeline per case (the night loop)
1. Pre-Stage-1, per case:
   a. Spatial convergence (CDX cloud; DXALL KHr, B2, H1, Q1a, HOT, TGVL). PASS = dx difference (fine restricted vs coarse, at the same t) is documented and the coarse grid resolves the window's physics; if dx error dominates and changes the scheme's ceiling/failure, the case's verdict states it and (for WENO cases) the fix is "resolution" rather than "WENO residual".
   b. Cheap wins (WINS: E1 factor 0.3 / 1, FFT heat PC): a win is LOCKED only if it wins on EVERY case (no ceiling lost, error not worse, lower FD-equivalent f and wall). Otherwise not added.
   c. WENO fix (WRES) for cloud, blast, slab, weak heater: APPROVED if the previously failing WENO5-Z rungs complete and accuracy vs the WENO5-Z references is no worse than live WENO5-Z where both run; Opus judges and logs the reasoning.
2. As soon as a case's pre-Stage-1 items are judged positive by Opus: Sonnet launches Stage 1 for that case IMMEDIATELY on the new base (exact products; locked wins; linear weights, or WENO5-Z + approved fix on the four WENO cases; ramp default start), per E31 v2.4 §5.0 trimmed design and ruling 18 candidates (ramp, Hermite + fallback, ts2, herm2; oracle comparator), reading rule §5.4.
3. Keep checking ORCD and the laptop; Opus proposes and builds add-ons toward more accurate / more stable / cheaper (one change each, against the current base, its own queue), Sonnet launches them.

## Standing constraints (unchanged)
- Accounting: E36 §3 FD-equivalent f and wall as headline, raw beside.
- AMENDMENT 2026-10-15 ~18:00 (Sanaa ruling, coordinator reading, pending her confirmation; see spec/E31_rulings.md): cost tables report f count per cell (FD-equivalent f as option beside it) plus plain measured experiment wall time, not re-priced; FD-equivalent re-priced wall is no longer the headline (experiments/GPU_DISCREPANCIES_20261015.md: magnifies wall noise ~1.2-1.8x, flips cheap-wins labels). Supersedes the 2026-10-14 FD-equivalent-headline ruling for wall time.
- ORCD only via E27/code/orcd_call.sh with ORCD_LANE set; 30 min per lane, 120 s global floor; exit 96 = wait; no login retries; on auth failure STOP all ORCD work.
- Never JAX on the login node. float64, no clipping. Specs never edited (rulings → E31_rulings.md).
- No deletions without Sanaa's yes on a written list. No kills by name. A permission-denied command is final.
- No co-author trailer on commits.
- Identity cell must reproduce 5.2186e-9 / 5.3447e-9 / 5.4845e-9 at the head of every new chain; mismatch = STOP that chain.
- Laptop: L-O1, E35 §1, E36 replays continue; X1 paused.
- Videos v3: render job on ORCD CPU; fetch and check when done.

## Report for Sanaa's return
One morning report: per-case pre-Stage-1 verdicts with numbers; locked wins; WENO fix verdict; Stage-1 results so far; add-ons launched; the full locked scheme reissued (report/LOCKED_SCHEME_*.md) with all approved additions.
