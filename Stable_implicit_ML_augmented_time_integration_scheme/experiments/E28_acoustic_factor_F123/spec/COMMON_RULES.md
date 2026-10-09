# E28 common rules for every helper stream (binding; from Sanaa and the coordinator)

Repo: C:\Users\mouza\Downloads\qg-closure\Stable_implicit_ML_augmented_time_integration_scheme (branch e1-land).
Study folder: experiments/E28_acoustic_factor_F123/ (spec/, code/, results/, report/, LOG.md). Spec: spec/E28_spec.md.

1. LAPTOP ONLY. Never ssh, never ORCD, never the cluster, never mseas. Windows 11, 14 cores, Git Bash + Python
   (numpy 2.5.1, scipy 1.18.0). Use absolute paths; cwd resets between bash calls.
2. Never delete data (anything, anywhere). Never edit files outside experiments/E28_acoustic_factor_F123/. Other studies
   (E13, E17, E18, E25, E27, ...) are imported READ-ONLY (sys.path append); E23/E25/E26/E27 are RUNNING: do not touch
   their folders, do not start their scripts.
3. float64 / complex128 everywhere. No positivity clipping anywhere (no floors on rho, p, T).
4. One change at a time. Every arm differs from its parent by one named change; a bundled change is declared as such in
   the LOG with the ablation that separates it.
5. Weight set is a SWAPPABLE input: always obtain weights via code/e28_weights.py (WeightSet.from_env(); env var
   E28_WEIGHTS=<json> selects another set; unset = option B). Never hard-code 29/48, 1/8, gamma or the EW
   coefficients; mu and its two shifts come from the WeightSet. Record ws.name in every result file.
6. mu^-1 is ALWAYS applied by the two complex-shifted eliminations (partial fractions, shifts r1,2 = ws.mu_roots), not
   by an LU of mu(B), except as an explicitly labelled verification reference. Krylov = GCRO(10) as in production
   (kept/recycled space; reuse item 2 OFF), never FGMRES for headline numbers. Production config otherwise: E15 arm c +
   E25 guard (kappa' preconditioner 6c; E1 stop + guard: E1 may accept only if ||G_k|| <= 1e-3 ||G0||; ruled
   fail-safe; caps 10 passes / 100 inner).
7. CFL convention: acoustic CFL = (c + |u|) dt / dx (max over cells). Always also state dt as M x dt_RK3 and absolute,
   dx, T and number of steps. Where a table uses another convention (e.g. c alone), say so in its header.
8. Costs MEASURED: raw f-calls AND wall seconds (time.perf_counter), per step and per run. Counted-cost weights (e.g.
   w_S = wall of one scalar/shifted-solve product / wall of one f) are stated separately, never folded in silently.
9. Every run described (result-file header or LOG): case, scheme + solver steps, dt (CFL, M x dt_RK3, absolute), dx,
   T and steps, why it was run, what it does, what it checks.
10. Consistency before verdict: numbers must agree with each other and with one independent diagnostic (Ritz values vs
   dense eigenvalues vs symbol prediction; iteration counts vs min Re eig). A contradiction among your own numbers is
   STOP-and-reconcile: write it in the LOG under "CONTRADICTION", resolve it, never report it as a finding.
11. Stalls / instabilities are results: classify (inner cap / guard / floor / non-finite), try cheaper or larger-dt
   options, record each try in the LOG.
12. LOG: append to experiments/E28_acoustic_factor_F123/LOG.md with a "[Tn]" prefix, date-time, plain English (no bare
   IDs). Results as JSON + a markdown table in results/<Tn>/, and a short report section in report/<Tn>.md.
13. Do NOT git commit or push (the coordinator commits). Never add any Claude co-author / "Generated with Claude" text.
14. Long sweeps run as background processes writing incremental JSON (resumable: skip cells already done); bounded wall
   per process; at most 4 cores per stream (14 cores shared by 4 streams + others). Set OMP_NUM_THREADS,
   OPENBLAS_NUM_THREADS, MKL_NUM_THREADS to 1 or 2 per process.
15. Final hand-back: concise plain English: what was built (absolute file paths), the headline tables, contradictions
   found and how resolved, what is still open.
