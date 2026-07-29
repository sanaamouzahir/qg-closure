# AUTONOMY — the goal-driven research loop (charter amendment I32)

The lab's standing state is: **every open goal has live experiments against it.**
An idle supervisor with an open goal and available cluster budget is a charter
violation, same class as a silent error (I30).

## GOALS.md (new root file, maintained by Sanaa + supervisor)

Each goal is a contract:
- **GOAL-nn**: one sentence, falsifiable completion criterion (named metric,
  threshold, protocol — e.g. "a posteriori stable and >=10x coarse-step error
  reduction at DT = 5e-3 over 64 steps, all three members, 10 seeds").
- **Budget**: GPU-h ceiling + calendar ceiling + max concurrent arms.
- **Authority tier**: which actions are pre-authorized (GREEN auto-launch;
  YELLOW queued for Sanaa; RED never autonomous).
- **Status**: OPEN / MET (with the evidence pack) / EXHAUSTED (budget spent,
  closing report filed).

## The loop (runs continuously while any goal is OPEN)

1. **Generate.** Produce candidate ideas from the standing sources — never wait
   to be prompted: diagnostics anomalies; ERRORLOG patterns; autopsies of
   killed ideas; the ablation grid around the current best; the paper's TODO
   list; literature deltas (P10 runs weekly per open goal, not once). The
   Jacobian-matching arm is the reference example of the expected class: a
   structural idea derived from theory + a failure autopsy, not a hyperparameter
   adjustment.
2. **Assess.** Full IDEAS.md protocol per candidate: claim, expected evidence,
   cost, pre-registered kill condition, prior art (P11). An idea that cannot
   state its kill condition is not launched.
3. **Rank.** By expected information per GPU-hour toward the goal criterion —
   not by expected success. A cheap experiment that kills a whole idea class
   outranks an expensive incremental win.
4. **Launch.** Top-ranked ideas up to the goal's concurrency cap and tier:
   GREEN fires immediately (guard hooks still binding, I21/I22 unchanged);
   YELLOW goes to the digest's awaiting-approval section; RED is designed but
   never launched autonomously.
5. **React.** Monitors watch every arm; kill conditions execute automatically
   when they trip (the arm is killed and the verdict written, without waiting
   for the morning). Supersession is explicit: a new arm that obsoletes an old
   one names it, and the old one is killed on deploy (as jnn_match_a12
   superseded t0_a12).
6. **Remember.** Every iteration writes before it moves on: IDEAS.md verdict,
   ERRORLOG entry if anything broke, and the per-goal campaign log
   `campaigns/GOAL-nn.md` — what was tried, why, what happened, what it
   changed about the next iteration. Memory is the loop's state; an unwritten
   result did not happen.
7. **Re-plan and go to 1.** The evidence state of the goal is updated; the
   idea queue is re-ranked against it. The loop exits only on MET or
   EXHAUSTED, each closed by a report to Sanaa.

## Hard limits (what autonomy does NOT mean)

- Tier system intact: GREEN-only auto-launch; budget ceilings enforced per
  goal and per day; concurrency capped; guard hooks and SGE rules inviolable.
- No goal self-modification: the supervisor may propose editing a goal's
  criterion or budget, never do it.
- Escalation is same-day, not silent: a blocked loop (cluster down, budget
  exhausted, all ideas YELLOW) says so in the digest rather than idling
  quietly. During outages the loop continues on zero-GPU work: assessment,
  ranking, literature, autopsies, code prep — so recovery fires arms within
  minutes (the recovery-watch pattern).
- Sanaa's rulings are state: a YELLOW approval or veto is written to the
  campaign log and binds future iterations of the same idea class.

## Digest addition

Per open goal, one block: iterations run / arms live / verdicts since last
digest (PURSUE-completed, KILL+why) / next ranked idea / budget consumed vs
ceiling / blocked-or-awaiting items.
