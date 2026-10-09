# E13 sound-in-L team: common brief (every agent reads this first)

E13 = `C:\Users\mouza\Downloads\qg-closure\Stable_implicit_ML_augmented_time_integration_scheme\experiments\E13_sound_in_L_team`
(Git Bash: `/c/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E13_sound_in_L_team`).

The user (Sanaa, they/them) asked for an autonomous team on "sound in L": run as many tests and try as many things as
possible, and record everything. No updates to the user. You report to the coordinator only (your final message).

## Read first
1. `spec/digest.md` — the full state of sound in L (definitions, every test A1–C5, open rulings, U1–U11). Its
   "Common definitions" section is the vocabulary of this project. Use it.
2. Your part spec `spec/PART_<X>.md`.
3. The code you build on (below). Read it before changing anything.

## Code you build on (READ-ONLY for you; never edit these files)
- `code/base/` = copies of E9 parts BC, F, G (1D numpy prototype):
  - `euler1d.py` (1D WENO5-Z + HLLC f, `f_euler`, `rk3`), `lac1d.py` (L_ac, elimination factor solve, Jacobi-CG),
  - `c4_step.py` (`Step1D`: the sound-in-L step, predictor, chord, FGMRES, `S0Rule` = the production stop rule, `Norm`),
  - `stepF.py` (variants: `make_step_g('un'|'uP')` = G with WENO weights frozen at u_n / u^P; `make_step_glin()` =
    G linearised about u^P; `install_relaxed_weights()`; `f_frozen`, `weights_at`),
  - `gcommon.py` (tight-solve config `TIGHT`, `TightRule`, `use_tight`, predictor variants, `RESIDUALS`, `rk3_to`;
    importing gcommon INSTALLS THE RELAXED WEIGHTS into the in-memory production weights module),
  - `partC4.py` (`wave_state`, `symbols`, `companion` = linear prediction of the step on the 3x3 Fourier symbols),
  - `partF_run.py` (the 12 cells of the at-rest-blocker study and how they were run), `partG_pred.py`, `partG_order.py`.
  - Production weights/formulas are imported read-only from `../E8_implicit_slope_first_march/code` (e8_weights,
    e8_formulas: `F8`, `Lhs8`, `NNd`, `A8`, `scalar_roots`). Never edit them. Weight sets are switched in memory only.
- `code/baseE/` = copies of E9 part E (velocity-in-L operator `euler_lin.py`, weight-family library `ewlib.py`,
  weight searches `partE_b*.py`, scalar `partE_a_scalar.py`), and `code/baseE/partE_results_copy/` (their outputs).
- `code/base3d/` = copies of the E9 3D pilot (`e9_step.py`, `e9_ac.py`, `e9_toy.py`, `e9_toy_g.py`,
  `e9_frozen_primal*.py`, `e9_h.py`, `e9_pilot.py`). CPU JAX only on the laptop.
- If you need a modified version of a base file, COPY it into your own `code/<part>/` folder and edit the copy. Record
  the change in your part's PROVENANCE lines.
- Original sources (only to read, never write): `experiments/E9_sound_in_L/` (reports in `report/`),
  `experiments/E11_overnight_autonomy/report/FULL_REPORT.md`.

## Python
- `C:/Users/mouza/u1venv/Scripts/python.exe` (python 3.12, numpy, scipy, jax 0.11.2 CPU). Use it for everything.
- float64 throughout (numpy default; for JAX set `jax.config.update("jax_enable_x64", True)` and assert dtype).

## Laptop CPU budget (binding)
- Memory is tight (16 GB, often < 2 GB free). The whole team may run at most 2 heavy python processes at once.
- EVERY python run longer than ~10 s goes through the semaphore:
  `bash $E13/code/tools/heavy3.sh <PART>_<short tag> /c/Users/mouza/u1venv/Scripts/python.exe <script> <args>`
  JAX runs: prefix `MINFREE_MB=1200`. Hold at most ONE slot per agent at a time. Run long jobs in the background
  (Bash `run_in_background`) and keep working on analysis while they run. Short smoke tests (< 10 s) may run directly.
- Write scripts that checkpoint results to JSON after every cell, so a crash or wall limit loses nothing.
- Put a per-cell wall limit in every march (failing cells cap every pass and can take minutes).

## Folders (yours)
- code: `code/<PART>/`; results: `results/<PART>/`; your report section: `report/parts/PART_<X>.md`.
- Never delete data (not even your own smoke outputs: move superseded files to `results/<PART>/superseded/`).
- Do not modify files in other experiment folders. No commits, no pushes.

## Binding numerical rules
- float64. No positivity clipping. Reuse every f / L evaluation already made (count f and L evaluations honestly).
- Tolerances come from the scheme's own error estimates where a tolerance is a design choice; otherwise use the
  production values (tau_in 1e-3, caps 10 passes / 100 inner iterations, tau_cg 1e-3, tau_P 1e-3) and say so.
- Within ONE comparison, never change tolerances, caps or weights between marches. If an arm needs different
  settings, it is a different comparison, declared as such.
- One change at a time; if you bundle, declare it and run the ablation.
- Before any verdict: numbers must cohere with each other and with one independent diagnostic (e.g. the linear
  prediction from `partC4.companion`, the scalar `scalar_roots`, |R(iy)|, an RK3 reference, a mathematical identity).
  A contradiction among your own numbers is a STOP: reconcile it or list it under "Unreconciled". Never hide it.
- State the population of every metric (which cells / modes / steps; e.g. "steps 3–20", "all 64 cells").
- Report counts of capped steps and of steps accepted by the 10·floor clause separately from 1e-6 acceptances.

## Records (binding)
- Append every decision and result as you go to `$E13/LOG.md`, one line each, with a single shell append:
  `echo "[$(date +%FT%T)] [PART_X] <text>" >> $E13/LOG.md`. Never rewrite LOG.md.
- New files: append `sha256  path  (one-line purpose)` lines to `$E13/PROVENANCE.md` (single append) when final.
- Your report section `report/parts/PART_<X>.md`, kept current as you go. For EVERY test, these items in order:
  1. task name; 2. plain-English explanation; 3. goal; 4. scheme (full equations and solver steps, or "as digest
  'Solver steps' with these changes: ..."); 5. test problem; 6. Δt (y, acoustic CFL, M·h_RK3 where defined);
  7. comparison methods with their Δt; 8. measurement (what is measured, on what population); 9. full tables;
  10. verdict.
  End the section with "What works", "What did not", "Rulings needed", "Unreconciled".
- Style: plain English, short sentences, formulas. Never use case IDs or codes alone: describe a case in words
  ("sound wave at rest, 16 cells per wavelength, y = 2"). Tables are fine.
- Incidents: every error you hit and resolve (a bug, a wrong number, a crash with a cause) gets an entry appended to
  `C:\Users\mouza\Downloads\qg-closure\docs\INCIDENT_LOG.md` in the existing format
  (`## 2026-10-07 [E13 PART_X] title` / Symptom / Cause / Action / Rule), with ONE `cat >> file <<'EOF'` append.
  If a mistake class recurs, add a machine check (assert) in your code and say so in the entry.
- Literature: if you consider a method that is new to this project, say so in your part file and name it; the
  literature agent (PART_L) is shortlisting papers into `docs/papers/`. State how our variant differs from prior art.
  Never claim novelty without that.

## ORCD (only PART_D may touch ORCD, and only as its spec says)

## Final message
Your final message to the coordinator: (1) the path of your part file, (2) a 10–20 line summary of findings with the
key numbers, (3) open issues / rulings needed / unreconciled items.

## USER RULING 2026-10-07 (binding for every march from now on): the stop rule
- The floor is taken over the passes only (never including ‖G0‖).
- A step is accepted on the floor only if floor ≤ 1e-3‖G0‖. Otherwise the step FAILS and the march ends there.
- The 1e-6 clause and the caps are unchanged.
Shared implementation: `code/tools/stop_rule.py` (`RulingRule`, self-tested at import). Use it:
`import c4_step as CS; CS.S0Rule = stop_rule.RulingRule`. Note `Step1D.run` then returns status "ok" with
stop = "S0fix_FAIL_floor" on a failure: the march driver MUST treat that stop as a failed step and end the march.
Report steps failed by the rule as their own column. Results made earlier with the old S0 stay valid as recorded
but must be labelled "old stop rule (pre-ruling)"; rerun the ones your conclusions rest on with the ruled rule.

## Semaphore update 2026-10-07 16:2x
Use `code/tools/heavy3.sh` (FIFO queue, one slot per part enforced, same arguments; tag MUST start with your part
letter and "_", e.g. `C_lin_relaxed`). `heavy.sh` stays only for runs already started. Never edit either script.

## RESTART 2026-10-08 ~14:50 (laptop session restarted; every E13 process died ~2026-10-07 19:30)
- Resume from your LOG lines, part file and queue files. Before relaunching, check what finished (results JSON
  checkpoints) and what is alive (`ps -ef | grep -E "heavy|python"`); never run duplicates; skip finished cells.
- Stale slot dirs/tickets from dead PIDs are reclaimed by heavy3.sh automatically. Use heavy3.sh only.
- GPU priority: lower than E12 AND E14. ORCD socket was down at the last probe; no ORCD work unless the coordinator
  says the socket is back. No full GPU pilot on real cases.
- NEW RECORD REQUIREMENT (user, binding): every run in LOG.md and in your part file records: the case; the scheme and
  its solver steps; Δt as y, acoustic CFL and M × h_RK3; Δx; t₀ → T and the number of steps; why it was run; what it
  does; what it checks (the criterion); the result. Back-fill this for the runs already in your part file.
