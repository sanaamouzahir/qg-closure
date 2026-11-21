"""section9.py -- the column names of campaigns spec v2 Section 9 ("Records (both codes, same column names)"), one entry per
spec item, with the README text of every column.  Backend-free (no numpy, no jax): the 1-D driver can import or copy it
so both codes write the SAME names.  Columns marked ADDED are not in the spec's list; each says why it is needed.
Plan table columns (spec 3.3): case, rung, arm, output folder (+ condition: the 7.2 control arm is conditional)."""

RUNS = (
    ("run", "run id: <case_code>_N<N>_<arm>; joins every file"),
    ("dimension", "3d or 1d"),
    ("case_code", "the case code (3-D Part I case: TGC_64)"),
    ("case_words", "the case in words"),
    ("grid", "1-D: M; 3-D: the grid, e.g. 64^3"),
    ("N", "the rung: number of steps over the window (dt = window / N)"),
    ("dt", "the step"),
    ("t_start", "start of the time window"),
    ("t_end", "end of the time window (T)"),
    ("status", "completed | failed (a piece failed past dt/32 or the solver broke) | stopped (smoke / guard)"),
    ("status_reason", "the reason of a failed or stopped run (empty when completed)"),
    ("time_reached", "the time of the last accepted state"),
    ("counted_steps", "N - 3 (the first 3 levels are the start)"),
    ("short", "1 when counted_steps < 10"),
    ("full_steps_accepted", "steps accepted as full steps (step records)"),
    ("full_rejected_rate", "full steps rejected by the rate test q_k > 1 (from k = 2)"),
    ("full_rejected_exit_rule", "full steps rejected by the exit rule (k + j > 19)"),
    ("full_rejected_nonfinite", "full steps rejected on a non-finite |d_k|, q_k or iterate"),
    ("full_rejected_solver_failure", "full steps whose attempt raised a solver exception (e.g. LinAlgError)"),
    ("full_rejected_inadmissible", "full steps whose accepted state failed the accept guard (finite, bounded, admissible)"),
    ("full_rejected_pass_cap", "ADDED: full steps rejected at the 60-pass cap (unreachable under the lock: the exit rule "
                               "rejects by k = 19; reachable in the all-flags-off control arm)"),
    ("full_rejected_other", "ADDED: a fallback with no recorded attempt (none expected; makes the reasons sum to "
                            "steps_fell_back)"),
    ("steps_fell_back", "steps that went to the dt/2 + dt/2 fallback"),
    ("pieces_attempted_by_depth", "JSON {depth: count}; depth d has size dt / 2^(d+1) (depth 4 = dt/32)"),
    ("pieces_accepted_by_depth", "JSON {depth: count} of accepted pieces"),
    ("pieces_rejected_by_depth", "JSON {depth: count} of rejected pieces (each rejected piece is halved, below depth 4)"),
    ("deepest_level", "the largest piece depth reached (empty when no fallback)"),
    ("passes_total", "all passes after and including the start: full attempts + pieces + start"),
    ("passes_accepted_full", "passes in accepted full steps"),
    ("passes_rejected_attempts", "passes in rejected full-step attempts"),
    ("passes_pieces", "passes in fallback pieces (every depth)"),
    ("passes_start", "passes in the start sub-steps"),
    ("steps_ended_theta", "accepted full steps ended by the theta test"),
    ("steps_ended_threshold", "accepted full steps ended by the threshold |d_k| <= tau nu"),
    ("hist_passes_1", "accepted full steps with 1 pass"),
    ("hist_passes_2", "... with 2 passes"),
    ("hist_passes_3", "... with 3 passes"),
    ("hist_passes_4", "... with 4 passes"),
    ("hist_passes_5_9", "... with 5 to 9 passes"),
    ("hist_passes_10_20", "... with 10 to 20 passes"),
    ("hist_passes_gt20", "ADDED: ... with more than 20 passes (0 under the lock; possible in the control arm)"),
    ("max_passes_full_attempt", "the largest pass count of any full-step attempt (accepted or rejected)"),
    ("Nbar_k", "all passes after the start (full attempts, pieces) / counted_steps"),
    ("q_k", "median of the measured rates |d_k| / |d_(k-1)| over all full-step passes"),
    ("exit_tests", "exit tests made (full steps, k >= 2, no other test decided)"),
    ("exit_rejects", "exit tests that rejected the step"),
    ("guard_events", "steps whose predictor guard fired (the predictor was replaced)"),
    ("steps_no_eref", "full-step attempts made with no e_ref (only the threshold could accept)"),
    ("C", "cost in f-equivalents: ledger counts x the price table, start excluded (= sum over counted steps)"),
    ("C_start", "the cost of the start (not in C)"),
    ("C_predictor", "C part: predictor of accepted full steps (L formations excluded)"),
    ("C_passes", "C part: passes of accepted full steps (L formations excluded)"),
    ("C_L_formation", "C part: L formations of accepted full steps (predictor point and every pass)"),
    ("C_estimate", "C part: the estimate after the passes of accepted full steps (and the step's end work)"),
    ("C_rejected_attempts", "C part: every rejected full-step attempt (predictor, passes, estimate if reached)"),
    ("C_pieces", "C part: every fallback piece, every depth"),
    ("C_other", "ADDED: C part not inside an attempt or a piece (accept guard norms, the f and J.f after a fallback); "
                "makes the parts sum to C"),
    ("C_estimate_Einv_1d", "1-D only: the cost of the estimate's E^-1 action (booked as bookkeeping); empty in 3-D"),
    ("steps_stopped_pass0", "ADDED (ruling 6): accepted full steps that stopped at pass 0 (the threshold from pass 0)"),
    ("net_calls", "ADDED (ruling 7): net forward calls of the run after the start (ledger nn[...] keys); 0 for HERM"),
    ("net_fire_share", "ADDED (ruling 7): net_calls / passes after the start (full steps and pieces)"),
    ("C_net", "ADDED (ruling 7): net_calls x the case's own net price (net + projection norm + axpy); inside C"),
    ("ledger_counts", "JSON {component|key: count} of the whole run (start included)"),
    ("err_rel_l2", "relative l2 error at T against the reference"),
    ("err_rel_linf", "1-D: relative l-infinity error at T; empty in 3-D"),
    ("err_scheme_norm", "3-D: error at T in the scheme norm; empty in 1-D"),
    ("reference_floor", "the reference's own error floor"),
    ("branch", "git branch of the code"),
    ("commit", "git commit of the code"),
    ("sha256_hermlocked", "sha256 of hermlocked.py (3-D: integrators/scheme/hermlocked.py)"),
    ("sha256_scheme_files", "JSON {file: sha256} of the scheme files under it (3-D: rhem3.py, rhem2.py, hermlocked_rec.py, "
                            "march3.py)"),
    ("flags", "JSON {flag: bool}: all true (campaign) or all false (control arm)"),
    ("preset", "3-D: g10p"),
    ("backend", "1-D: the linear-solve back-end; empty in 3-D"),
    ("price_table_id", "the price table (path)"),
    ("price_table_sha256", "its sha256"),
    ("reference_id", "the reference record (path)"),
    ("reference_sha256", "its sha256"),
    ("node", "the compute node"),
    ("date", "the run date (UTC, ISO 8601)"),
)

STEPS = (
    ("run", "run id"),
    ("step", "counted step index, from 0"),
    ("t", "time at the end of the step (empty when the step failed)"),
    ("outcome", "full (accepted as a full step) | fallback | failed (the run stopped in this step)"),
    ("passes", "passes of the full-step attempt (0 if no attempt was made)"),
    ("stop_kind", "accepted full step: theta | floor (the threshold)"),
    ("stop_pass", "the pass k (from 0) at which it stopped"),
    ("reject_reason", "rejected attempt: rate | exit_rule | nonfinite | solver_failure | inadmissible | pass_cap | other"),
    ("reject_pass", "the pass k at which it was rejected (empty for solver_failure / inadmissible)"),
    ("d0_norm", "|d_0| of the full-step attempt"),
    ("d_stop", "|d_k| at the stop (or the reject)"),
    ("q_stop", "q_k at the stop (or the reject); empty at k = 0"),
    ("tau_nu", "tau nu of the attempt (threshold level)"),
    ("theta_eref", "theta e_ref of the attempt (empty without an e_ref)"),
    ("eref_exists", "1 if the attempt had an e_ref"),
    ("eref_before", "e_ref for this dt before the step"),
    ("eref_after", "e_ref for this dt after the step (unchanged by a fallback)"),
    ("est_bound", "accepted full step: the estimate used, (3/10) h |alpha|"),
    ("est_exact", "accepted full step: |h E(X)^-1 (3/10) alpha|, recorded, not used, not charged (empty with the flag off)"),
    ("carried_rate", "1-D: the carried rate c at the start of the step; empty in 3-D"),
    ("predictor", "the predictor branch that fired (quintic | rational | rational (fallback) | linear | u_n)"),
    ("guard_fired", "1 if the predictor guard replaced the predictor"),
    ("pieces", "fallback pieces of the step (every depth)"),
    ("deepest_level", "the deepest piece depth of the step"),
    ("passes_pieces", "passes in the step's pieces"),
)

PASSES = (
    ("run", "run id"),
    ("step", "counted step index (empty for start passes)"),
    ("kind", "full | piece | start"),
    ("piece_id", "piece id (run-wide) or start sub-step id; empty for full"),
    ("depth", "piece / start sub-step depth (halvings); empty for full"),
    ("h", "the step of the solve (dt for a full step)"),
    ("k", "pass index from 0"),
    ("d_norm", "|d_k| (the solver norm)"),
    ("q", "q_k = |d_k| / |d_(k-1)|; empty at k = 0"),
    ("Fq_d", "F(q_k) |d_k|, F(q) = q~/(1 - q~), q~ = min(0.98, q); empty at k = 0"),
    ("decision", "continue | stop:<floor|theta> | reject:<reason> (pieces / start: stop | reject:<reason>)"),
    ("exit_T", "exit test: T = max(tau nu, theta e_ref / F(q_k)); empty when no exit test on this pass"),
    ("exit_j", "exit test: j = ceil(ln(|d_k| / T) / ln(1 / q_k)); 'inf' when q_k = 1"),
    ("exit_k_plus_j", "exit test: k + j; reject when > 19"),
    ("L_reformed", "1 if L was formed for this pass (since the previous pass of the same solve)"),
    ("piece_reformations", "1-D pieces: re-formation count so far; empty in 3-D"),
    ("gmres_its_real", "3-D: GMRES iterations of the real solves of this pass"),
    ("gmres_its_complex", "3-D: GMRES iterations of the complex solves of this pass"),
    ("gmres_tol", "3-D: tolerance given to this pass's solves (min..max when they differ; 'default' = SOLVE_TOL)"),
    ("gmres_warm_used", "3-D: solves of this pass that used a warm guess / that tried one ('used/tried')"),
    ("gmres_at_cap", "ADDED (spec 3.2): solves of this pass that hit the GMRES iteration cap"),
)

PIECES = (
    ("run", "run id"),
    ("step", "counted step index"),
    ("piece_id", "piece id (run-wide)"),
    ("t0", "start time of the piece"),
    ("size", "the piece's step h (dt/2 at depth 0, halved per depth)"),
    ("depth", "halvings below dt/2"),
    ("passes", "passes of the piece"),
    ("outcome", "accepted | rejected"),
    ("reason", "why rejected (empty when accepted)"),
    ("cost", "f-equivalents of the piece's solve"),
)

START = (
    ("run", "run id"),
    ("sub_id", "start sub-step id, in order"),
    ("t0", "start time of the sub-step"),
    ("size", "the sub-step h (dt/16, dt/16, dt/8, dt/4, dt/2, then dt/2 x 4; halved on failure)"),
    ("depth", "halvings"),
    ("passes", "passes of the sub-step"),
    ("outcome", "accepted | rejected"),
    ("reason", "why rejected (empty when accepted)"),
    ("cost", "f-equivalents of the sub-step's solve"),
    ("tol", "ADDED: the sub-step accept tolerance used (Section 10 check: 3e-10 on every start sub-step)"),
)

PLAN = (
    ("case", "case code"),
    ("rung", "N"),
    ("arm", "locked (all flags on) | control (all flags off, today's g10p)"),
    ("output_folder", "the run folder (relative to the campaign output root)"),
    ("condition", "always, or the ruling that puts the row in the job (control arm: 7.2 triggered; PT5_64 rungs: included)"),
    ("source", "why this rung: stored HERM rung | spec 7.1 list | both"),
)

FILES = {"runs.csv": RUNS, "steps.csv": STEPS, "passes.csv": PASSES, "pieces.csv": PIECES, "start.csv": START}


def names(cols):
    return tuple(c for c, _ in cols)


def readme(title="Section 9 records"):
    out = ["# %s" % title, ""]
    for f, cols in list(FILES.items()) + [("plan.csv", PLAN)]:
        out += ["## %s" % f, "", "| column | meaning |", "|---|---|"]
        out += ["| %s | %s |" % (c, d.replace("|", "/")) for c, d in cols]
        out.append("")
    return "\n".join(out)
