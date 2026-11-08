# NN2 retraining on the smooth-flux scheme (high q): spec

**Version 1, 2026-11-08.** Sanaa's order: "the 3D lane builds the comparison and also builds the out and in loop training for high q". Binding.

## Why
In the lean high-q job (28251823, run_ltj2), the two NN2 arms (netA 66884ca4, netB 14ac168d) fell back to the halves far more often than plain Picard wherever plain could take full Δt steps. On Taylor–Green at N = 80/65 (Δt = 25/30.8 h_RK3), plain had 1 fallback and the nets 15–46, and the error at N = 80 was 1.4e-9 (plain) against 2.2–2.5e-8 (nets). Both nets were trained on data from the production flux (HLLC + on/off positivity limiters). The lean jobs use the smooth wave-speed flux (d = 0.1 × mean sound speed) and smooth positivity (σ = 0.5), which change f by 5–17%. Hypothesis: distribution shift.

## Part 1: comparison (read-only, from the records already written)
Done before any training. On the same cases and rungs, plain against netA against netB:
- per-pass rate q of the full-Δt attempt: pass 1 and later passes, net on and off;
- the net's own accept/reject outcomes (Φ-first test vs D = d + c) per pass;
- fallbacks, skipped attempts and NN2 calls (inside the attempt vs inside the pieces, if recorded);
- error at T in both norms.
The table goes per case × rung × arm; never pooled. The verdict states whether the evidence supports the distribution-shift hypothesis.

## Part 2: retraining, high q only
- Reuse the trainers that produced netA and netB: identify which is the out-of-loop (supervised on recorded pass data) and which the in-loop (trained through the unrolled Picard iteration). Build BOTH, out-of-loop and in-loop.
- ONE change only: training data generated under the smooth flux plus smooth positivity, with the same g10 rules (halves fallback, NN2 inside the pieces, no ramp). Architecture, features, losses, hyperparameters and epochs stay as for the nets being replaced. Any other difference must be declared.
- Data: high-q cases KHr_64 and TGVL_64 at the high-q rungs (Δt 20–100 h_RK3), from the full-Δt attempts AND the halves pieces. Splits are by whole time windows; no per-sample random split. One held-out window per case.
- Evaluation: rerun only the arm ladders with the new nets on both cases (the references and the comparator run caches are reused), then the equal-error search against RK3/RK4/ARK3/ARK4, both norms, start excluded, the locked L40S prices.
- Record everything: training curves, the validation per case and window, per-pass q, fallbacks, errors and costs.

## Rules
- At most 2 GPU jobs at a time, `--exclude=node3006,node4207`. Training and data generation wait for a free GPU slot (the two lean jobs run now).
- Pre-science checks are record-only. Only the memory preflight, the per-run finiteness guard and the GPU check may stop work.
- Every dry run exercises each task type's real entry point on CPU.
- Fresh-context review; path-limited commits with NO Claude co-author or "Generated with" lines; push without force; deploy into a new s5_trees/<sha> with the stamped tree first on sys.path.
- ORCD only through the wrapper; no compute on the login node.
- No physics changes.
