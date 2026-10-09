# PART_D: the at-rest blocker in 3D — frozen-at-u_n residual in the pilot (laptop CPU JAX; toy-scale GPU allowed)

Read `spec/COMMON.md` first. Folder tag: `D`.

## Background (digest C2, C5; E9 report partH)
The pilot step `code/base3d/e9_step.py` (Step9 = production Step8 + sound in L + elimination preconditioner + relaxed
weights) was tested on the 16³ toy with resid = 'Glin' (residual linearised about u^P: leaks 0.4–17% of the one-step
error through the predictor). The 1D study recommends the frozen-at-u_n residual (predictor-free, 8 of 9 cells).
Step9 already has resid = 'Gwn' (frozen primal via `e9_frozen_primal*.py`), checked only on the 64×2×2 1D-equivalent
toy (`e9_toy_g.py`) against the 1D step (agreement 5e-10 – 1.2e-9). Unexplained (U10): through the pilot 'Gwn' needs
10 passes at rest y = 2 against 3 in the 1D step, though the answers agree to 1e-9.

## Tasks
D1. Make 'Gwn' a first-class pilot arm (copy base3d files you change into code/D/; never edit base3d). Use the
    portable v2 frozen primal (`e9_frozen_primal_v2.py`: uses only attributes `s_`, `_dr`, `eps`, `_cr`).
D2. 16³ toy (`e9_toy.py` context: LF-split componentwise WENO5-Z + production heat term): repeat the toy marches
    (rest y = 1, 2, 3.5, 7; counter-flow Mach 0.3 y = 1, 2, 3.5; the M = 20 and M = 60 driver cells) for arms
    production / Step9 full / Step9 Glin / Step9 Gwn, each ± floored norm (declare comparisons separately). Record
    ratios vs |R(iy)| and vs the toy's linear prediction if you can build it (Fourier symbols of the toy f), passes,
    inner its, caps, stop clauses, grid-scale (checkerboard) energy, f/JVP counts, one-step error vs RK3.
D3. JAX-Fluids-faithful toys: (a) the 64×2×2 1D-equivalent toy of `e9_toy_g.py` (JAX port of the 1D flux) for the
    same cells; (b) if memory allows (use MINFREE_MB=1200; check before), the REAL JAX-Fluids residual on CPU at a small
    grid (16³ or 24³; same numerical setup as the lane: WENO5-Z char-primitive, HLLC, positivity limiter on) on a
    seeded sound wave at rest and against a flow, and a small smooth vortex/TGV-like state. Find the lane's numerical
    setup in the repo (`experiments/*/setup/*/numerical_setup.json` or the E8/E10 code); a JAX-Fluids install exists in
    the venv (e9_toy_g imports `jaxfluids`). If the real residual cannot be built on the laptop, say why and stop there.
D4. U10: explain the 10-vs-3 pass count (stop rule? norm? FD step in the chord? predictor?). Instrument both paths on
    identical states and find the first difference.
D5. Reduce the already-fetched GPU diagnostic `experiments/E9_sound_in_L/results/partH_fetched/` (H2 entries:
    frozen-at-u_n residual on Taylor–Green 128³ at 20×, scheme WITHOUT sound in L; `code/base3d/e9_h_tables.py`) into
    your report — it is the 3D evidence for "the blocker is in G". Read-only on E9; write outputs in results/D/.
D6. Optional toy-scale GPU (ORCD) only if the laptop cannot answer a question: synthetic states only (seeded sound wave,
    16³–64³ toys). NOT Taylor–Green, blast, heaters or any other real case: the full-scheme pilot on real cases must not
    run until the user says so.
    ORCD rules: only via `wsl.exe -e bash -c "ssh orcdw '...'"` (pattern: scratchpad `e11s_fetch.sh`, `e11s_wait.sh`).
    If any ssh call fails, stop all ORCD work (never retry logins) and continue on the laptop. No JAX on the login
    node: Slurm only, detached (`sbatch`), `--nice=1000`, never more than 2 E13 jobs queued, never cancel/touch other
    jobs, never `scontrol hold` / `scontrol show job`. The user's priority is experiments/E12_cheap_variant_decisive
    (another agent); ours is lower priority. Deploy: fail-loud, sha256-checked both sides, atomic (write .new then mv),
    LF line endings, PROVENANCE with sha256. ORCD repo root: `~/Stable_implicit_ML_augmented_time_integration_scheme`;
    put everything under `experiments/E13_sound_in_L_team/` there. At most one ORCD waiter, polling every 20–30 min.

## Deliverable
`report/parts/PART_D.md`: per-test format; a clear statement of whether the frozen-at-u_n residual removes the
at-rest blocker in 3D on the toys, what remains, and what the pilot (step 4) should use.
