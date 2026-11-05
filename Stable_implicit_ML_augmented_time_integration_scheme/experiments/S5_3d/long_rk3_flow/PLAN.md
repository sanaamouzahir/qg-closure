# Long fine-step RK3 flow runs: Kelvin-Helmholtz and Taylor-Green 64³ (plan, 4 Nov)

Goal: one long reference-quality run per case, full fields saved, to see the whole flow evolution. Plots made in the same job.

## Number path (reused, not rewritten)
- Case: `s5_run.Case(name, refs=False)`. This is the E31 context (`e31_run_x4r2_v3.make_ctx31`, UPWIND5) with its u0, t0 and h_RK3.
- Step: `rk3.make_rk3(case.prob._f, jit=jax.jit)`, called as `step(u, case.h / 4)`. This is the same call as the hfa.py reference stage (job 27728303).
- Precision: float64, `--xla_gpu_deterministic_ops=true`.
- Identity check (record): our state at c = 0, 1, 100, c_base (400 for KH, 600 for TGV), 1000 and 2000 h_RK3 is compared with the stored h_RK3/4 reference files. We expect them bit-equal. A relative l2 difference above 1e-9 means a different number path, and that case STOPs.

## Δt
- Δt = h_RK3/4. That is the reference resolution.
  - KH: h_RK3 = 3.8346e-4, so Δt = 9.586e-5.
  - TGV: h_RK3 = 4.0802e-4, so Δt = 1.0200e-4.
- Stability: h_RK3 is 0.9 × 2.51/|λ_max(J(u0))|, so Δt carries a factor of about 4.4 margin at t0. We record the diffusion number Δt·max κ·Σ4/Δx² and the acoustic CFL along the run. The guard catches any loss of stability.

## T (physics from the case setup)
Both runs start at the case's own t0. That state comes from the P3 JAX-Fluids run. The earlier history (t = 0 to t0) is the P3 run's, not part of this job.

**Kelvin-Helmholtz** (ΔU = 1, two tanh shear layers at y = 1/4 and 3/4, thickness δ = 0.03, seeded wavelength λ = 0.5, density ratio 4, p = 0.6, μ = 1e-6, κ = 3e-3 T³)
- Growth rate σ ≈ 0.19·(ΔU/2)/δ ≈ 3, so roll-up happens at t ≈ 1–1.5. The start t0 = 1.600 sits just after roll-up.
- Turnover time λ/ΔU = 0.5.
- Pairing: two vortices per layer, so one pairing fits in the box. Expected after a few turnovers (t ≈ 3–6).
- 3-D breakdown is seeded by the 0.25 cos(2πz) factor. The layers then interact, followed by decay. μ = 1e-6, so the dissipation is the grid's (upwind-5).
- Conduction: the hot-band diffusivity is about 0.5, so the temperature contrast is already largely smoothed at t0 and keeps smoothing.
- **Window: 40,000 h_RK3 = 15.34 in t (t 1.600 → 16.94), ≈ 31 turnovers.**

**Taylor-Green** (V0 = 0.35, k = 2π, Mach 0.35, Re = V0/(kμ) ≈ 5.6e4, so effectively inviscid at 64³; κ = 0.05 T³)
- Time unit t* = t·k·V0 = 2.199 t. The start t0 = 1.200 is t* = 2.64.
- Expected phases: vortex-sheet stretching to t* ≈ 5, breakdown and dissipation peak at t* ≈ 8–9 (t ≈ 4), then decay to t* ≈ 20.
- The initial temperature mode decays with rate αk² ≈ 4 (e-fold time ≈ 0.26), so it is gone before t0.
- **Window: 25,000 h_RK3 = 10.20 in t (t 1.200 → 11.40, t* 2.64 → 25.1).**

## Save cadence and sizes
- Full state (ρ, ρu, ρv, ρw, E) every 200 steps = 50 h_RK3 (Δt_frame = 0.0192 for KH, 0.0204 for TGV).
- Frame size: 5 × 64³ × 8 B = 10.49 MB.

| case | steps | frames | fields on disk |
|---|---|---|---|
| KH | 160,000 | 801 | 8.40 GB |
| TGV | 100,000 | 501 | 5.25 GB |
| **total** | | | **13.65 GB** (pool) |

- Plots: about 0.3 GB, mostly the frame sequence, in the pool. The small figures are copied to home.
- Each frame is also the resume checkpoint. A frame is written to a temp name and then renamed, so a requeued job continues bit-exactly from its last frame.

## Scalars and guard
- Every 10 steps we record: kinetic energy ∫ρ|u|²/2, enstrophy ∫|ω|²/2, max|u|, min/max T, min/max ρ, min p, mass, total energy, max(|u|+c), and the acoustic CFL.
- At every frame we also record the canonical acoustic CFL (`jaxfluids_heat.acoustic_cfl`) and the diffusion number.
- Guard: any non-finite scalar, ρ ≤ 0 or p ≤ 0 stops the case within 10 steps. The last clean state is saved as `last_clean_<step>.npy` and `FAILED.json` is written. The other case and the plots still run.
- Independent checks:
  - mass and total energy are conserved to roundoff;
  - Σ_k E(k) of the spectrum equals the kinetic-energy scalar at the same step (Parseval, `checks.json`).

## Plots (same job, GPU node, no jax)
- Mid-plane z = 1/2 slices at 8 times of T, ρ, |ω| and ω_z. Also the plane y = 1/4 (|ω|, T).
- The 8-panel scalar time series.
- Spectra of √ρ·u at 8 times.
- One PNG per saved frame (T and |ω| side by side, fixed colour scales). There is no mp4 because ORCD has no ffmpeg.
- Rules: imshow interpolation 'gaussian', equal aspect, no canvas text beyond titles/labels/colour bars/legends, plain names, PNG only. Figure folders hold PNG only; the captions (.txt), checks.json and the run's scalars/meta go to a sibling `<case>_captions/` folder.

## Cost and queue
- Measured RK3 h/4 step on the L40S: 18.8 ms (job 27728303 ref stage).
- Simulation: 260,000 steps ≈ 82 min, plus scalars, frames and compile, ≈ 1.6 h.
- Plots ≈ 0.3 h. Total ≈ **2 GPU-h**.
- One job on `mit_preemptable` with `--time=06:00:00`, `--requeue` and a USR1 self-requeue. Both cases run in sequence, then the plots.

## Where things land
- Fields: `/orcd/pool/005/sanaamz/S5_3d/long_rk3_flow/run_lrf/<case>/frames/u_<step>.npy`, plus `scalars.jsonl`, `meta.json`, `DONE.json`.
- Plots: `/orcd/pool/005/sanaamz/S5_3d/long_rk3_flow/run_lrf/plots/<kelvin_helmholtz|taylor_green>/`.
- Small copy for fetching: `~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/long_rk3_flow/run_lrf/plots/`.
- Log: `.../long_rk3_flow/run_lrf/log/`.
