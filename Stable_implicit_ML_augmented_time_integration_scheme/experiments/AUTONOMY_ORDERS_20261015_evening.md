# Autonomy orders — Sanaa away from ~19:30, 15 Oct 2026

Sanaa, verbatim: "I am going to step away soon, so all lanes continue working and fixing and checking orcd autonomously and continusoumly to get a cheap accurate scheme with the theoretical guarantees we are trying to reach"

## Goal
A cheap, accurate scheme with the theoretical guarantees: E_deg3 (e = −1/32, Theorem D‴ sum-stable, A-stable in L, 3 solves) as the target denominator, HEM-S start, embedded estimator, multigrid heat preconditioner. Locked E as fallback.

## Roles (binding)
- Opus: all judgment, all numerics/method code, verdicts.
- Sonnet: fetch, launch, monitor, tables, plots, mechanical work.
- The coordinator dispatches on each heartbeat. Screen: results, STOPs, decisions only.

## Autonomy granted
- Fetch and judge every ORCD result as it lands: Stage 1 (25961011/12/15/16 plus successors), the WENO fix extension (25961017), the grid-check chain, multigrid 26002022, hot bump 26002023, tolerance ladder 26002024, split 26002025.
- FIXES AND THEIR TESTS may be launched without Sanaa, if an Opus verdict says they are needed and each launch is at most 3 GPU-h. Cumulative cap tonight: 15 GPU-h. Examples: the admissibility-guard add-on queue for the hot bump, the W-form residual check/switch queue if the E-form audit finds a problem, reruns of failed chains after a diagnosed bug fix.
- Laptop queues continue (E35 v3, L-O1 v2), with the RAM rule for lane checks.

## Still HELD (Sanaa's explicit holds; do NOT launch)
- the X4 strong-heater estimator ladders (embest/embnd) and the Taylor–Green P9/hpred queue ("I get back to u on the other two after i continue some derivations");
- the X3 spectrum job (held unless E_deg3 is rejected);
- the A-stable refit (shelved).

## Standing rules
- ORCD only via E27/code/orcd_call.sh with ORCD_LANE set, as one bare command with the payload on stdin. 30 min per lane, 120 s global floor. Exit 96 = wait. No new lane names to dodge limits. Auth failure = stop and write markers.
- Never run JAX on the login node. Deployed code is versioned (L017) and never swaps a file under running jobs.
- Identity cell 5.2186e-9 / 5.3447e-9 / 5.4845e-9 at each chain head; a mismatch STOPs that chain.
- Cost reporting: f count per cell (FD-equivalent f optional) plus plain measured wall.
- Deletions only from a written list with Sanaa's yes; no kills by name; a denied command is never re-issued in another form; no co-author trailer; stage explicit paths only.
- L003: a contradiction between numbers is a STOP and must be reconciled, never reported as physics.

## Morning report for Sanaa
Per-case results with numbers, including the hot-bump verdict on E_deg3, the multigrid per-step counts (for the solvability sentence), the tolerance-ladder order, the Stage-1 results, the WENO-fix extension verdict, the E-form/W-form audit, the admissibility guard, the GPU-h spent, and the open decisions.

- Amendment ~19:35: Sanaa, verbatim: "i mean since i am going to leave, this cna go after the currently running ones - the strong-heater estimator ladders and the Taylor–Green P9 queue". Both are APPROVED, to run AFTER the X3/X4 jobs 26002022 (multigrid), 26002023 (hot bump), 26002024 (tolerance ladder), 26002025 (split): e31_X4heat (strong-heater embnd/embest ladders, deduplicated against the already-submitted tolerance ladder) and e31_X4p9 (Taylor–Green P9 + hpred). The X3 spectrum job and the A-stable refit stay HELD. READY note: E31 LOG [X4heat/X4p9 READY 2026-10-15 ~19:50].

Amendment ~19:55 — Sanaa, verbatim: 'yep, all lanes have full autonomy'. In response to the coordinator's question about launching the adaptive-correction (+adaptcorr / +onecorr ablations) queue without her. Effect: every lane may launch its prepared queues (fixes, ablations, follow-ups toward the goal) once an Opus verdict supports it. Standing safety rules are unchanged (ORCD wrapper and lane limits, identity cells, versioned deploys, no deletions without a written list and Sanaa's yes, no kills by name, denied commands not reissued, L003 stops). Budget guidance: keep each launch ≤ 3 GPU-h unless an Opus verdict justifies more, and log the cumulative GPU-h in the morning report. Still held, as decided with Sanaa: the X3 spectrum job (only if E_deg3 is rejected) and the shelved refit.
