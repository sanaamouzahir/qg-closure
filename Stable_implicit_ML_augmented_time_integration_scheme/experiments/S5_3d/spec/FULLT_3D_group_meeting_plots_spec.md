# 3-D full-T simulations + the 1-D group-meeting plot set, in 3-D — spec

**Version 1 — 2026-10-31.** Supervisor, at Sanaa's instruction. Binding. Agents do not edit it; questions and deviations go to the supervisor and a LOG note in the code folder.

## 0. Order (Sanaa, 31 Oct)
"Now that in-loop NN2 is done on ORCD for 3D, the background 3D lane must prepare the following: full-T simulations (exactly like we did for the 1D case) where we can 1. compare the plain Picard to the Picard + in-loop NN2, 2. compare plain Picard + ML to the available 3D comparator schemes. I basically want to be able to do these plots /gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/group_meeting_plots/ but for 3D."

## 1. Reference: the 1-D set
- The target plots are on mseas in /gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/group_meeting_plots/. mseas is READ-ONLY: ls / head / cat / grep only, every search bounded (maxdepth, that folder only). No copy onto mseas, no edit, no git pull, no qsub. Copying FROM mseas to the laptop (PNG, md, py, txt) is allowed. Check first whether a laptop copy already exists (search the HOI laptop root C:/Users/mouza/Downloads/qg-closure/HighOrderIntegration_18oct_v2/HighOrderIntegration/ for group_meeting_plots, bounded).
- Find the code that made them (the 1-D full-T run scripts and the plotting script), with file paths, and list every plot: its title, axes, which arms, which cases, which Δt / M. Name the 1-D full-T convention: T, cases, Δt ladder, arms, how the error is measured (reference, norm, at which times), cost columns.

## 2. 3-D runs to mirror it
- Cases: 3-D scope without slab — H1, Q1a, HOT, TGV, KHr at 64³, UPWIND5 (slab fully removed, Sanaa ruling 30 Oct). The training families are HOT, KH and TGV; say which cases are in-distribution for the net.
- Full T per case (the case's own end time, as the existing 3-D campaigns use; state it), on the Δt ladder the 1-D set uses in M terms, converted to absolute Δt (Δt everywhere, never M on canvases).
- Arms:
  1. Plain Picard (g7 rules + NaN guard), charged for its stop cost.
  2. Picard + in-loop NN2, NEW weights /orcd/pool/005/sanaamz/S5_3d/g7port/v4/models/n2_v3_3d_picard_loop1_noslab/weights.pkl, sha256 66884ca4ca914d2aad492d2f3e87594ad220c2d5e7d9d7f5b70ce8b571fc15ab (verify at job start, STOP on mismatch).
  3. Every available 3-D comparator: list the reference-schemes folder contents (RK3, Newton as the g7 scheme does it, others). ARK3: build if present but NOT run on ORCD (ruling), mark it.
- Same starting state, same steps, same rules across arms. Reference solution for errors: state which one and its own error level.
- Records per (case, Δt, arm): error vs time and at T, f count + plain measured wall (feature build excluded, net forward counted, excluded amount in its own column; rejected attempts and sub-step fallbacks paid), passes per step, rejections, fallbacks, q statistics, blow-ups (time of first non-finite; runtime finiteness guard, L018).
- Reuse, never re-implement (L004/L009/L011): the g7 3-D scheme (ml3d/g7/…), the existing 3-D full campaign code (experiments/S5_3d/full_campaign_* and the run_128 / run_64 drivers), the cost machinery of branch cost-3d-like-1d (commit 0d9076d3; an Opus coder is extending it now for a per-step high-q costing job — do NOT edit its worktree wt_cost3d / junction c3dj; build on its committed code), and the 1-D plotting script (port it, keep its look; adapt only what 3-D needs).

## 3. Plots
- The same plot set as the 1-D group-meeting folder, for 3-D, per case. PNG only, raw units, Δt not h, LaTeX titles with the equation, captions in CAPTIONS.md, no canvas annotations, imshow interpolation='gaussian', no internal code names on canvases. Folder convention <what>/<campaign>/<sub>, one folder per arm.
- Two comparisons, each its own folder: (1) plain Picard vs Picard + in-loop NN2; (2) Picard + in-loop NN2 (and plain Picard) vs the 3-D comparators.

## 4. Rules
- 3-D code: new git worktree in the scratchpad (new path, e.g. …/scratchpad/wt_fullT3d) off the right base commit, new branch. NEVER touch …/scratchpad/wt, the junctions g7p/g7pj, or wt_cost3d / c3dj. No destructive git, path-limited commits, no Claude co-author or "Generated with Claude Code" lines; push OK, no force-push.
- ORCD: existing WSL socket only (MSYS_NO_PATHCONV=1 timeout … wsl.exe -e bash -c "ssh -o ConnectTimeout=20 orcdw '…'"), never a fresh login, no compute on login nodes, --exclude=node3006 on every job, nothing submitted by agents. Account cap 5 jobs; NN1 job 27409146 running, a costing job may be queued.
- Plotting runs as a job (never on a login node or the laptop).
- Laptop tests: tiny toys, real modules, NaN safety; delete own test artefacts under %TEMP%/claude/ and list them.
- Payload code in .py files, never inline in job-script heredocs (L017); deployed tree /home/sanaamz/s5_trees/<commit>/ with sha stamp of every file.

## 5. Phase 1 deliverable (now): PLAN ONLY, no code
A PLAN.md in the new code folder, handed to the supervisor:
- the 1-D plot list (path of each PNG, title, what it shows) and the scripts that made them;
- the 3-D mirror of each plot (or why it cannot be made, with the option);
- case list with T, Δt ladder (absolute Δt and M), which are high-q;
- arms and how each is wired (file:line), comparators found, ARK3 status;
- exact output TREE on ORCD and the laptop fetch location;
- job: one job or the fewest possible (the account cap), queue, GPU, wall, GPU-h, memory estimates;
- open questions for Sanaa.
Phase 2 (code + tests + fresh-context reviewer + deploy + dry run) starts only after the supervisor relays Sanaa's approval.

**Version 2 — 2026-10-31 (Sanaa: "when it's done, it submits it as one job (no more)").** Phase 2 follows Phase 1 directly, no approval wait. The whole thing — all cases, all arms, all Δt, then the plots — is ONE Slurm job, no more. After code + tests + fresh-context reviewer + deploy + dry run, hand back; the supervisor has a Sonnet launcher submit that one job.
