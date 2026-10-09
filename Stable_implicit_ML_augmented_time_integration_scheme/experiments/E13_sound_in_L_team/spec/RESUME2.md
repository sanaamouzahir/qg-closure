# E13 RESUME #2 brief (2026-10-08 ~16:40, new coordinator). Every resumed agent reads this AFTER spec/COMMON.md.

The previous coordinator and the sub-agents A, B, C, E were stopped by accident around 16:30. Their background queue
runners were NOT stopped and are still running. You are the new owner of your part. Resume; do not duplicate.

## Read first (in this order)
1. `spec/COMMON.md` (all of it, including the USER RULING and RESTART sections) and `spec/digest.md` "Common definitions".
2. Your part spec `spec/PART_<X>.md` and your part file `report/parts/PART_<X>.md`.
3. Every `[PART_<X>]` line of `LOG.md`, and the last 30 lines of LOG.md (cross-part links).
4. Your queue scripts and queue/done files (listed below) and the newest files in `results/<X>/`.

## What is alive at 16:40 (do not kill, do not restart, do not rerun its items)
- PART_A: `code/A/runq.sh` (pid 1754) runs `code/A/queue.txt` minus `code/A/queue.done` in heavy3 batches (tag A_batch).
  Pending: pred root-distance items p_*, prod m_R4N-3_g1..4, order o_*. You may APPEND lines to queue.txt.
- PART_B: `code/B/order_batch_inner.sh` holds a heavy3 slot (B_order_batch, since 16:35): order problems wave/spot
  × 3 residual forms × 2 norms (skips finished).
- PART_C: `code/C/queue3.sh` (pid 1936) runs `results/C/queue.txt`; done lines in `results/C/queue_done.txt` keyed
  "<line number>:<line>". Running: line 3 eulerB_03 (since 16:13). APPEND ONLY to queue.txt (never reorder or edit
  existing lines: the done file is keyed by line number).
- PART_E: `code/E/jobs_resume.sh` (pid 1838; next E_r5 pulse S/Sx/SxB, then E_r6 heater reference, E_r7/E_r8 heater
  arms) and job E_q4 (wave Sxq0, wave Sq0, spot Sxq0 = PART_C's q≡0 weights on stiff heat; this is the direct test of
  question 1). Logs `results/E/resume.log`, `results/E/resume_q.log`.
- PART_D: blocked (JAX import blocked by a Windows Application Control policy since the restart). No JAX anywhere.
  Do not try to work around it.
Check liveness yourself with `ps -ef | grep -E "heavy|python|runq|queue"` before launching anything.

## Rulings and constraints in force (binding)
- Stop rule (USER RULING): floor over the passes only; accept on the floor only if floor ≤ 1e-3‖G0‖, otherwise the
  step FAILS and the march ends. 1e-6 clause and caps 10 passes / 100 inner unchanged. `code/tools/stop_rule.RulingRule`.
- κ′ is ALWAYS in the heat preconditioner (any new heat factor you build must include κ′).
- Costs are MEASURED and reported in two columns: f-calls (count every f evaluation, frozen or full, incl. FD products)
  and wall seconds (laptop). Say what else is counted (L applications, CG iterations) separately.
- CPU: at most 2 heavy python processes team-wide, one per part. Every run > ~10 s goes through
  `bash code/tools/heavy3.sh <PART>_<tag> <cmd...>` (tag starts with your part letter). Hold at most one slot.
  The laptop is memory-constrained (16 GB, ~3.6 GB free now). Per-cell wall limits; checkpoint JSON after every cell.
- No GPU / ORCD ("Permission denied" earlier; do not attempt). No full GPU pilot on real cases.
- Never delete data (move superseded files to `results/<X>/superseded/`). No commits, no pushes. Do not modify other
  experiment folders. Never edit `code/base*`, `code/tools/*`, or another part's code (copy into your folder).
- float64. No positivity clipping. Reuse f / L evaluations.
- Every resolved error → entry in `C:\Users\mouza\Downloads\qg-closure\docs\INCIDENT_LOG.md`
  (`## 2026-10-08 [E13 PART_X] title` / Symptom / Cause / Action / Rule, one `cat >> file <<'EOF'` append).
  A recurring mistake class gets a machine check (assert) in code, named in the entry.
- Numbers must cohere (with each other and one independent diagnostic) before any verdict. Contradictions go under
  "Unreconciled" in your part file. Never hide them.
- New methods: literature check first (start from `docs/papers/E13_shortlist.md`; WebSearch allowed for a quick check);
  state the closest prior art and exactly how our variant differs. No novelty claims without that.

## Records (binding; the user added fields)
Every run, in LOG.md (one line, `echo "[$(date +%FT%T)] [PART_X] ..." >> LOG.md`, never rewrite LOG.md) and in your
part file: (1) the case; the scheme and its solver steps; (2) Δt as y, acoustic CFL and M × h_RK3; Δx; t₀ → T and the
number of steps; (3) why it was run; (4) what it does; (5) what it checks (criterion); (6) the result.
Part file: keep it current (update at least every ~60 min of work). End it with "What works", "What did not",
"Rulings needed", "Unreconciled". Style: plain English, short sentences, formulas; never a case ID or code alone
(describe cases in words). New final files → one line each in `PROVENANCE.md` (`sha256  path  purpose`).

## Working mode
- The user wants NO updates. You report only to the coordinator, only at the end (final message: (1) part-file path,
  (2) 10–20 line summary with key numbers, (3) open issues / rulings needed / unreconciled).
- Run as many useful tests as the CPU budget allows. While runs go, write up results that already exist (several
  finished runs of your part have no write-up yet). Wait on long runs with background shells / Monitor, not foreground sleep.
- Stop when your questions are answered or no useful test remains, or by 2026-10-09 06:00 at the latest (then hand
  back what you have, with the queue state: what is still running/queued and how to read its outputs).
