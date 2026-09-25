# Restructure spec (Sanaa order 2026-09-25)

"Rename all cases so it is explicit which case they are (parameter values in the name). Organize the rest into setup/codes/json etc. No random files anywhere; everything hierarchical." Plus the standing rule: any folder holding a .png holds only .png files.

Applies to BOTH copies: ORCD ~/Stable_implicit_ML_augmented_time_integration_scheme/ (all data) and the laptop repo folder C:\Users\mouza\Downloads\qg-closure\Stable_implicit_ML_augmented_time_integration_scheme\ (git-tracked code/setup/docs only; mirror every move with `git mv`).

## DO NOT MOVE (install paths are baked in; moving breaks them)
env/ (JAX venv), env_plots/ (plot venv), JAXFLUIDS/ (editable install), jax_fvm/ (.pth points at the root). The root .pth file in env/ points at the project root — leave the root path unchanged.

## Target tree
```
Stable_implicit_ML_augmented_time_integration_scheme/
  README.md                 (was README_SETUP.md; env/install notes + an index of the tree)
  RESTRUCTURE_SPEC.md, PATH_MAP.md (old path -> new path, every moved file/dir, both copies)
  env/ env_plots/ JAXFLUIDS/ jax_fvm/      (unchanged)
  tools/runplots/           (the runplots package; update PYTHONPATH/module invocation in its slurm scripts accordingly: `python -m runplots.make_plots` must still work — set PYTHONPATH to tools/)
  tools/smoke/              (was smoke/)
  logs/                     (root-level install/smoke logs, if any; subfolders by purpose)
  experiments/
    PATH_MAP.md is at the root, not here
    E1_ad_rung_cost/
      README.md  spec/ (E1_SPEC.md)  code/ (e1_*.py, run_E1.py, merge_E1.py, audit_jet.py, deploy.sh, *.slurm, configs*.txt, PROVENANCE.txt)
      setup/ (case_hit.json, num_weno.json, num_aldm.json)
      debug/jet_min_rule/ (was debug_jet/)
      results/<run_name>/{tables,logs,...} for results_rehearsal, results (production 23614136), results_rerun_l40s, results_h200, results_h200_preempt, audit (audit.json + audit_results), logs
    P1_hotspots_thermal_wave/        (was P1_thermal_wave_pilot)
      README.md (index: case name, old lane id, parameters, runs, headline numbers)
      spec/ (P1_SPEC.md)
      family_plots/{png,pdf,json}/
      cases/<case>/README.md + runs/<run>/{code,setup,output,snapshots,tables,logs,plots}
    P2_point_explosion/
      README.md (index as above)
      spec/ (P2_SPEC.md, P2_VARIANTS_SPEC.md)
      family_plots/{png,pdf,json}/
      cases/<case>/README.md + runs/<run>/{code,setup,output,snapshots,tables,logs,plots,preflight,triage}
```
Per run: code/ = every script, slurm file, deploy.sh, PROVENANCE.txt that the run used (that lane's copy); setup/ = case_*.json, numerical_setup.json, run.json, run_meta.json, conversion.json; output/ = the JAX-Fluids HDF5 tree (domain/data_*.h5, output.log); snapshots/ = snapshots_npy content; tables/ = step_log/steps/step_history/wall_steps/progress csvs, diagnostics.csv, fronts.csv, summary.json, radial profiles, timing.json, run_summary.json, preflight.json, compare_centre csvs, move manifests; logs/ = the Slurm logs of that run (split the lane's logs/ folder by which run each log belongs to; logs belonging to the case as a whole go to cases/<case>/logs/); plots/ = the runplots PNG-only layout (png, pdf, json, animation/{frames2d,frames3d,json,video}); the lane's own old diagnostic PNGs go to plots/lane_diagnostics_png/ (PNG only). preflight/ and triage/ subfolders for pre-flight and triage outputs (tables inside tables/, pngs inside a png-only subfolder). README.md per run: what it is, job ids, first dt, headline numbers (copy from the lane README), provenance sha.

## Case names (parameters explicit; no '=' in paths; γ to 3 decimals; old lane ids in each README and in PATH_MAP)
P1 (all: 3 Gaussian hot spots, Tmax 10, sigma 0.08, rho = 1/T, uniform p 0.6, gamma 5/3, R 0.6, periodic unit box):
- k0   -> hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-7T3_mu2.1e-7 ; runs N64_t2.0 (k0/results_64), N128_t2.0 (k0/results_128)
- 10k0 -> hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7 ; run N64_t2.0
P2 (all: blast, rho 1, tanh sphere Ts 1 r0 0.08 delta 1/128, periodic unit box; base name blast_g{gamma}_kappa{law}_mu{mu}_T0{T0}[_Qgauss_P{power}]):
- S, S_128            -> blast_g1.667_kappa0_mu1e-6_T01e-3 ; runs N64_t1.2, N128_t1.2
- C03                 -> blast_g1.667_kappa0.0216T3_mu1.008e-2_T01e-3 ; N64_t1.2
- C3                  -> blast_g1.667_kappa0.216T3_mu1.008e-1_T01e-3 ; N64_t1.2
- C03_mu1em6          -> blast_g1.667_kappa0.0216T3_mu1e-6_T01e-3 ; N64_t1.2
- C3_mu1em6, C3_128, C3_long -> blast_g1.667_kappa0.216T3_mu1e-6_T01e-3 ; N64_t1.2, N128_t1.2, N64_t2.5
- C30                 -> blast_g1.667_kappa2.16T3_mu1e-6_T01e-3 ; N64_t1.2
- K1                  -> blast_g1.667_kappa0.216T1_mu1e-6_T01e-3 ; N64_t1.2
- K1_30               -> blast_g1.667_kappa2.16T1_mu1e-6_T01e-3 ; N64_t1.2
- K0                  -> blast_g1.667_kappa0.216const_mu1e-6_T01e-3 ; N64_t1.2 (+ its 32^3 failed pre-flight and triage under preflight/ and triage/)
- C3_T0               -> blast_g1.667_kappa0.216T3_mu1e-6_T01e-4 ; N64_t1.2
- C3_g125             -> blast_g1.25_kappa0.216T3_mu1e-6_T01e-3 ; N64_t1.2
- C3_g125_b3          -> blast_g1.25_kappa0.768T3_mu1e-6_T01e-3 ; N64_t1.2
- C3_g140             -> blast_g1.4_kappa0.216T3_mu1e-6_T01e-3 ; N64_t1.2
- Q1, Q1_128          -> blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3 ; N64_t1.2, N128_t1.2
- Q10, Q10_128        -> blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-2 ; N64_t1.2, N128_t1.1
Every value in a name must be verified against that run's own case JSON before the move (a hard fail if any disagrees).

## Code paths
After the move, every script must still work from its new location: fix hard-coded relative/absolute paths (results dirs, ../E1 imports of e1_wrapper, deploy targets, slurm -o log paths, runplots invocations, make_runjson inputs). Verify by a CPU Slurm job that runs, for each run: build_case --check (IDENTICAL), and runplots tools/check_plots.py (PASS) on the new plots/ path; plus E1's merge_E1.py in its new place on one results dir. runplots' run.json keeps its "lane" key = the OLD lane id (colours are keyed on it) and gains "case" = the new case name and "run" = the run name; the family figures are regenerated into family_plots/ (legends may show the new case name if short enough; otherwise keep the lane id — do not overflow legends).

## Method (non-negotiable)
- Moves only (mv within the same filesystem / git mv locally). Never delete. Never touch file CONTENTS of simulation outputs.
- Dry run first: a plan file (old -> new for every file) + counts/bytes per type; apply; re-count; equality check; write PATH_MAP.md.
- Payloads are .py files run by a CPU Slurm job on ORCD (-p mit_normal -c 2 --mem=4G), never inline, never on the login node except `mv`-free listing.
- Bounded searches only.
- Commits on branch e1-land of repo C:\Users\mouza\Downloads\qg-closure; commit and push as SEPARATE plain commands; fast-forward only; message prefix "[fable-authored][green]"; trailer "Co-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>". Update docs/INCIDENT_LOG.md and any memory file that names an old path? NO — memory files are the coordinator's; list the old paths that appear in memory/INCIDENT_LOG in the report and the coordinator updates them. Do add a line at the top of PATH_MAP.md explaining that INCIDENT_LOG entries before 2026-09-25 use old paths.
