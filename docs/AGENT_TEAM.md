# The agent team — how it's wired and how to drive it

## Mental model
- **You** = the PI. Physics-reality authority.
- **Supervisors are sessions, not files.** The agent you talk to is the interactive Claude Code
  session running in a worktree. You set *which* supervisor it is by the model you launch with
  and the brief it reads — not by an agent file.
    * Global supervisor = a session in the **main** checkout, launched as **Fable 5**. Portfolio
      + merges. Reads `.claude/GLOBAL_SUPERVISOR.md`.
    * Branch supervisor = a session in a **worktree**, launched as **Opus 4.8**. Runs one idea.
      Reads its `SUPERVISOR_BRIEF.md`.
- **Subagents are the shared team** in `.claude/agents/` — committed once, inherited by every
  branch. Supervisors delegate to them; they report up, never to you directly.

## The seven subagents
| Agent | Model | You'd invoke it for |
|---|---|---|
| sge-runner | Sonnet | "submit the b25 ensemble and chain the post-pipeline + email" |
| sge-checker | Opus 4.7 | auto-runs before submitting a new/edited script |
| pipeline-runner | Sonnet | "rerender the videos and rebuild the pareto figure" |
| results-summarizer | Sonnet | "give me the verdict on last night's run" |
| closure-reviewer | Opus 4.8 | "review the diff I just made in training/" |
| physics-sanity | Opus 4.8 | "this val looks too low — is it real?" |
| liaison | Opus 4.8 | fast factual answers from ledgers/configs/logs, emailed to you via the relay while the main agent digs (hired 2026-07-14 under the hiring rule below) |

## Governance (permanent — set by the global supervisor)
**Model hierarchy (fixed, never improvised):** Global supervisor = Fable 5 (`claude-fable-5`), one,
in main — portfolio + merges + convention enforcement + **code authorship**. Branch supervisors =
Opus 4.8, one per worktree — run the idea, never write new code. sge-checker = Opus 4.7 (judgment).
closure-reviewer, physics-sanity = Opus 4.8 (judgment). sge-runner, pipeline-runner,
results-summarizer = Sonnet (mechanical). The agent `.md` `model:` fields encode this.

**Code authorship rule:** all NEW code (models, trainers, slicer changes, any idea-implementation)
is written by the GLOBAL supervisor (Fable 5), committed to the experiment branch with a
`[fable-authored]` message prefix, then handed to the branch supervisor, who runs closure-reviewer,
verifies correctness (init-reproduction), and runs/evaluates. Branch supervisors may fix trivial
breakage (imports, paths, <5 lines) but never author new functionality; if a branch needs code it
emails `[QG][BLOCKED][<branch>]` to request it from Fable.

**Diagnostics carve-out (2026-07-06):** branch supervisors MAY author new diagnostic scripts —
analysis-only (reads logs/ckpts/data; no model, trainer, or slicer changes) — in their branch's
`diagnostics/`. Promotion to main's `diagnostics/`: branch proposes with justification → Fable
reviews → Fable emails `[QG][FLAG][GLOBAL]` to Sanaa → merge only on her OK.

**qlogin rule (hard, 2026-07-06):** diagnostics and any compute never run on the login node —
qlogin or an SGE job first, always. The guard hook blocks `python .*diagnostics/` on the head node.

**Training monitor (2026-07-06; v3 reflex ladder 2026-07-15):** every training submission is a
THREE-job unit (charter I18a: trainer + LIVE + FINALIZE monitor via
`scripts/sge/monitor_training_job.sh`, `all.q`; sge-checker G5 refuses less). The monitor
carries the charter I24 reflex ladder and acts agent-free: X1 stop-on-explode / X2
stop-on-inversion / X3 stop-on-stall (qdel + digest verdict + `[QG][MONITOR]` email), X4
auto-diagnose bundle, X5 whitelist-only auto-resubmit, X6 heartbeat. Digests are pushed to
`reports/<run>/` (I23b). Healthy completion stays silent (`[QG][LANDED]` comes from the usual
chain); anything not X1–X6 waits for the next session.

**Email convention enforcement:** malformed subjects (not `[QG][<CATEGORY>][<BRANCH>] …` with a
verbatim category code) are flagged in the next weekly `DIGEST` under "Convention violations",
branch + subject quoted.

**Hiring (amendment 2026-07-23, Sanaa):** the global supervisor may CREATE new subagents in
`.claude/agents/` whenever a recurring need appears that the roster serves badly — especially
recurring mechanical/non-research work that would otherwise consume supervisor attention. Rules:
(a) hire first, notify Sanaa in the next report — no pre-approval needed for GREEN-zone agents;
(b) model per the hierarchy (mechanical = Sonnet, judgment = Opus 4.8); (c) research TRIAGE may
be delegated (liaison sweeps + shortlists papers into `docs/papers/`), research JUDGMENT may
not — the supervisor personally reads and selects the papers that matter, and remains the most
informed member of the team; (d) update the roster table above in the same change. Standing
principle: the supervisor's attention is the scarce resource — spend it on judgment, delegate
everything else, codify every lesson (LAB_DOCTRINE.md).

## How to direct a supervisor
Talk in goals, not commands. Examples:
- "Retrain with hidden=128 and a 4th time level. Have sge-checker audit the script, then submit
  with the completion-email chain. Summarize when it lands and flag anything that looks too good."
- "Compare this branch's floor to the beta-feature branch and tell me if they're converging."
The supervisor decomposes and delegates. You approve the yellow/red actions.

## Controlling autonomy — three layers (weakest to strongest)
1. **CLAUDE.md (advisory).** Physics rules, conventions. The agent *should* follow; not enforced.
2. **permissions (`.claude/settings.json`).** Per charter I13 (edit autonomy) the committed
   settings `allow` un-prompted: Edit/Write, `python`, `git add`/`git commit`, `git push` to
   `exp/*` branches, and the SGE verbs (`qsub`, `qdel`, `qstat`, `qlogin`) — the protections
   are the gates, ledgers, and hooks, not permission prompts. `deny` covers `git push` to
   `main` (also hook-blocked) and `rm -rf`. This is where you set "propose vs act."
3. **hooks (`.claude/hooks/guard_bash.sh`) — HARDCODED, cannot be talked around.** Blocks the
   forbidden SGE flags (`ibamd.q`, `h_vmem`), any push to `main`, float32 in closure commands,
   and `python .*diagnostics/` on the head node (qlogin rule).

Rule of thumb: **mechanical invariants → hooks** (enforced), **judgment → CLAUDE.md + the brief's
autonomy dial** (advisory). To loosen a branch you trust, relax its `ask` rules; to tighten, add
to `deny` or the hook. Nothing removes the hard SGE/float64/main-push guards without editing the hook.

## The autonomy dial (in every branch brief)
GREEN act freely (read, plot, review, draft) · YELLOW propose + wait (submit jobs, edit train/data
code) · RED never without explicit go (push main, merge, delete, touch legacy/snapshots).
Default is YELLOW. Tell your supervisor "you're green on X for this branch" to widen it.

## Continuity across check-ins
Each branch has a `BRANCH_LOG.md`. The supervisor reads it at session start and updates it at the
end — that's how "here's what I want to see next time" persists when you close your laptop.

## Notify email
sge-runner uses `$QG_NOTIFY_EMAIL`. Set it once on the cluster:
`echo 'export QG_NOTIFY_EMAIL=you@mit.edu' >> ~/.bashrc`. Then sims mail you on end/abort via
`-m ea -M`, and the post-pipeline auto-fires via `-hold_jid`. No agent babysitting a queue.

## The innovation loop

The supervisor is tasked with doing research, not only executing it. The loop,
run continuously and autonomously in NIGHT mode (charter v1.5):

1. **Propose.** From its own analyses — error decompositions, failure forensics,
   anomalies in reports — the global supervisor proposes ideas and files them in
   `IDEAS.md`, one falsifiable claim each.
2. **Self-assess.** Before any compute: expected evidence (named plot/metric),
   cost estimate, and a pre-registered kill condition. Ideas that cannot state
   their own kill condition are not pursued.
3. **Pursue.** PURSUE verdicts spawn an `exp/*` git worktree with an Opus branch
   supervisor; GREEN-tier work proceeds overnight without me, YELLOW/RED waits
   for the 07:00 handoff (I27).
4. **Verdict.** Every idea closes as PURSUE-completed, HOLD (with the blocking
   dependency named), or KILL (with the mechanism that killed it). A killed idea
   with a documented reason is a result, and stays in the ledger.
5. **Encode.** Recurring lessons from verdicts and operational failures are
   promoted to the LESSONS list in `IDEAS.md`, and from there to numbered
   charter invariants/amendments (I28–I31 all originated this way). The
   playbook is executable: the guard hooks and session protocol enforce what
   the lessons say.

Morning digest (I18/I27) reports the loop's overnight output under a fixed
structure: attempted / worked / killed-and-why / awaiting my ruling.
