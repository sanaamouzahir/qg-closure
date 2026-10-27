# Spec: weekend test summary (Sanaa's request, 2026-10-12)

Sanaa asked for "a detailed summary of every single test that has run". For EACH test:
1. Plain-English explanation of the test, and its goal (what question it answers).
2. All equations and formulas involved (scheme / operator / preconditioner / stop rule / starter / diagnostic formula as actually coded — read the code, do not paraphrase from memory).
3. Case (in words + formula for the initial condition / physics where relevant), grid N³ and Δx.
4. Every Δt at which it was run: as M × h_RK3 AND absolute value, plus acoustic CFL where known, and heat |x|max = Δt·|λ_heat|max where known.
5. Simulation time: t0 → T, number of steps (state whether the RK3 start interval or a starter is included, and how long it is).
6. If an error was computed — EXPLICITLY:
   - against WHAT reference (method, its step, its own error estimate if known; flag "reference not converged" where it applies);
   - over WHAT period (one Δt? M·Δt? the whole window t0→T? a checkpoint t = …?);
   - HOW it was computed (the exact norm: e.g. per-field RMS / max|u_ref| then RMS over the 5 fields; or ‖·‖₂ relative; or ‖E(x)Hv − v‖/‖v‖ etc.), and on what population (all cells? a region like the heat-front band?).
   - If an "order" is quoted: from which pair of errors, at which common time, formula p = ln(e2/e1)/ln(Δt2/Δt1); say whether it is the scheme order (tight solve) or the production order (solver error included).
7. Costs: raw f-calls and wall seconds as measured (machine/node; "loaded" laptop or void-sleep flags), start/scheme-steps/total split where applicable; cost-at-equal-error ratios with their accounting (start included/excluded) and how the comparator was interpolated.
8. Result (numbers in a table) and verdict, and any correction/withdrawal that later applied (e.g. invalid fixed-step orders, withdrawn blast errors, false-convergence re-solves, loaded/void wall times).

Rules:
- Source every number from the files (LOG.md, report/*.md, results/*.json, ALL_RUNS_TABLE.md, code). If a field is unknown or was never recorded, write "not recorded" — never guess.
- Plain English; describe schemes/cases/preconditioners by words + formula, never by bare IDs (an ID may follow in brackets for traceability).
- Consistency check: recompute every quoted order and ratio from the tabled numbers; flag any mismatch in a "Discrepancies" list at the end of your part.
- One test = one subsection, with the fixed headings: Goal · What it does · Equations · Case and grid · Time steps · Simulation time · Error (reference / period / norm) · Cost · Results · Verdict and later corrections.
- Group tests that are literally the same procedure on a ladder of Δt into ONE subsection with a table (not one subsection per Δt).
- Output: Markdown with LaTeX math ($...$ / $$...$$), written to experiments/E11_overnight_autonomy/report/test_summary/<your part file>. Do not edit any other file. Do not launch any cluster job. Read-only on ORCD except where your brief says to sync results.
- No Claude co-author trailer if you commit (commit only your part file, explicit path).

Common definitions (state once in your part only if you need to refer to them; the coordinator writes the shared section):
- Step equation (implicit-slope scheme): E u_{n+1} − Δt E W_{n+1} N(u_{n+1}) − Δt² E W_d Ṅ(u_{n+1}) = P u_n + Δt E W_n N_n + Δt E W_{n−1} N_{n−1}, x = Δt L, E = (1−γx)^5 etc. — but take the exact form, weights and constants from the code.
- h_RK3 = RK3 step at CFL 0.5 on the most restrictive of acoustic, viscous and heat limits.
