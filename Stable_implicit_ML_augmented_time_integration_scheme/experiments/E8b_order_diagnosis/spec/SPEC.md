# E8b: Why the order test gave a slope of about 1.8

The user approved this on 2026-10-06 ("yep agreed with these 3 steps").

## Background

The E8 gate order test (weak heater 128³, κ₀/100, Δt = M·h_RK3, M = 1, 2, 4, 8, end time t₀ + 64h_RK3) gave errors of 1.379e-10, 5.008e-10, 1.745e-9 and 5.714e-9. The slopes were 1.86, 1.80 and 1.71, where ≥ 3.8 was expected. The 1e-9 and 1e-6 solve settings gave identical results.

A code inspection found no defect:
- no stored-f offset;
- the κ patch is consistent everywhere;
- histories are recomputed every step with that step's L;
- f has no time dependence.

The exact-answer linear test passed at 5e-14.

The leading suspect is that f is not smooth in time (positivity limiters and the WENO weight switch). The counter-flag: the laptop toy run, whose f is smooth, also showed low order between M = 2 and M = 4. Its reference was loose, though.

The E8 marches keep running. Do NOT touch the E8 chains, the E8 STOP file or E8's results.

## Step 1: laptop, CPU only

Rerun the toy order test from the E8 dry run: the 8³ toy residual (real heat term plus the artificial advection term), on the production step code (e8_step.py, imported, not re-implemented).
- M = 1, 2, 4, 8, same end time for all M (at least 32 h_RK3 so M = 8 has ≥ 3 steps after the start step), solve to ‖G‖ ≤ 1e-9‖G0‖.
- Reference: RK3 at h/16, Richardson-extrapolated against h/8 with p = 3. Report the reference's own error estimate IN THE SAME NORM as the scheme errors (RMS over fields of RMS over cells / max|u_ref,field|). The reference error must be below 0.1 × the smallest scheme error; tighten to h/32 if it is not.
- Report max|x| = max |Δt λ(L)| for each M. If max|x| > 0.5 at any M, also run with the heat coefficient reduced so that max|x| ≤ 0.2 at M = 8 (non-stiff). Stiff order reduction must be excluded.
- Also run a ONE-STEP local-error test from a single state (u_{n−1}, u_n taken from the reference trajectory): one step at M = 1, 2, 4, 8 against the reference at t_n + Δt. Expected slope ≈ 5.
- Pass: global slopes ≥ 3.8 and local slopes ≥ 4.8.
- **If Step 1 fails, stop and report. Do not go to the GPU.** That would mean the defect is in the step, and the GPU steps would be pointless.

## Steps 2 and 3: GPU, one short detached job on ORCD, only if Step 1 passes

All of these are the E8 order-test procedure (run_G_ORDER logic, production step code, 1e-9 setting only, at most 50 passes):
- same end-time construction;
- reference: RK3 h/8 Richardson against h/4;
- the reference's own error reported in the scheme-error norm, which E8 did not do.

**Step 2:**
- (2a) Taylor–Green at 128³, its own h_RK3, M = 1, 2, 4, 8, end time t₀ + 64h_RK3. This case has no flat regions.
- (2b) The weak heater at 128³ with κ₀/100, as in E8, but with the positivity limiters switched off. State exactly which switches were changed (file:line). If the lane has no clean switch, say so and do not hack one in; report back instead.

**Step 3:**
- (3a, 3b) The weak heater at 128³ with κ₀/100, as in E8, with the slope's finite-difference size ε = 1e-6(1+‖u‖)/‖f‖ and then ε = 1e-8(1+‖u‖)/‖f‖. E8 used 1e-7.

**Log per run:** error at the end time per M; slopes; passes per step; capped, stalled and non-finite counts; the reference error in the same norm.

## Rules

- **Folder.** Everything goes in experiments/E8b_order_diagnosis (code/, results/, report/). Import E8 code read-only; do not edit E8's files.
- **ORCD access.**
  - ORCD only via `wsl ssh orcdw`. Probe once; never retry a failed login. If it fails, stop and report: the user resets the socket.
  - Never import JAX on the login node.
  - Deploy is sha-checked and atomic, with LF endings. Record PROVENANCE: the local git sha plus the byte hash of every deployed file.
  - Submit detached (sbatch), so the job survives agent death.
  - Do not touch PAUSE_J10, the E8 chains or other jobs.
- **Data and repo.**
  - Delete nothing. No commits, no pushes, nothing posted publicly.
  - No positivity clipping or floors, except the explicit limiter-off arm (2b), which REMOVES limiters.
- **Report** in plain English, with no case or experiment IDs: name each case and multiple in words with its formula. Tables state the reference explicitly. Write it to report/E8b_report.md. Hand back the tables and the job IDs.

---

## Addendum, 2026-10-06: the GPU job (user approved, with two additions)

The laptop result: the FD slope at fixed ε gives an Ṅ error that does not shrink with Δt, so each step carries an O(ε Δt²) error. The exact (JVP) slope restores order 4 on the toy. This replaces Steps 2–3 above. It is ONE detached GPU job on ORCD with four parts.

The slope variants are selected by a subclass or option that overrides ONLY the J f(u) line of Step8.Geval:
- (FD) production: c = 1e-7, one-sided;
- (EX) exact: ops._jC(u, f(u)), the JVP with the stable WENO tangent;
- (CD) central: [f(u + e f) − f(u − e f)]/(2e), e = 1e-5 (1 + ‖u‖)/‖f‖.

The chord-matrix products stay FD in every variant.

### Part A. Order on the weak heater with κ₀/100, at 128³, h = the original case's h_RK3

The solve setting is ‖G‖ ≤ 1e-9‖G0‖ with at most 50 passes. The reference is RK3 at h/8, Richardson-extrapolated (p = 3) against h/4, with COMPENSATED (Kahan) summation of the state. Report the reference's own error in the scheme norm.

Ladders, run with both FD and EX:
- (A1) M = 1, 2, 4, 8 with end time t₀ + 64 h (as in E8).
- (A2) M = 8, 16, 32, 64 with end time t₀ + 512 h (63/31/15/7 steps after the start step).

Report max|x| = max|Δt λ(L)| at each M. It is expected to be ≲ 0.7 at M = 64. If max|x| > 1, flag M = 64 as stiff.

Purpose: show where the FD version crosses over to order 4 and how big the slope-error floor is at our working multiples (10–30). Include the one-step error at each M from a single state, for FD and EX.

### Part B. Order on Taylor–Green at 128³, its own h_RK3

M = 1, 2, 4, 8 with end time t₀ + 64 h, run with EX and FD. The reference and solve setting are as in Part A.

### Part C. Practical effect at working multiples

The weak heater at 128³ with the ORIGINAL κ₀, starting from the stored state. One step at M = 10, 20 and 30, with each of FD, EX and CD, from the same u_{n−1} and u_n. Solve setting: S0 of the E8 instructions.

Reference: RK3 at h_RK3, from the same state, over the same Δt. This is a TRUE one-step error. State this explicitly in the report.

Report, per run:
- the error;
- passes;
- the measured wall cost of ONE residual evaluation, in t_f (t_f measured in the same job): FD = 2 f; EX = f + JVP; CD = 3 f;
- the total step cost in t_f, broken into predictor / residual evaluations / chord products / preconditioner CG / other.

### Part D. Redesigned FD gate

States: the weak heater 128³, the strong heater 128³, Taylor–Green 128³, the blast 64³ and the blast 128³.
- GATED: J_FD f vs J_AD f along the direction v = f(u)/‖f(u)‖, with c = 1e-7. Pass if the relative error is ≤ 1e-6.
- REPORTED, not gated: the same comparison for 5 random unit directions, plus J(Jv) and the additivity of A.

### Rules

All the rules above still apply. The E8 marches keep running; do not touch them.

---

## Addendum 2, 2026-10-06 (user decisions): one GPU job, four parts in this order

The fifth decision (the earlier scheme at τ_P = 1e-6 on the four comparison cells) is ALREADY DONE (E8 results/fair_control). Do not rerun it.

The slope is FD (c = 1e-7) everywhere unless stated. Lockstep and other conventions as in this study. Plain-English report, appended to report/E8b_report.md.

### Part 1. RK3's own order, then the limiter-off order test

Problem: the weak heater 128³ with κ₀/100 and the original case's h_RK3.

- **(1a) RK3 alone,** at Δt = h, 2h, 4h, 8h, end time t₀ + 64h (as in E8b A1).
  - Reference: plain RK3 at h/16 with Kahan summation, plus the E8b Richardson reference (h/8 vs h/4). Report both, and their difference in the scheme norm. The Richardson form assumes p = 3, which is what is being tested.
  - Also run the one-step RK3 error from the same state as E8b's one-step test.
  - Report the slopes. If RK3 is below 3, f is non-smooth in time on this problem.
- **(1b) Limiter-off.** The same order test (new scheme, 1e-9 stop, M = 1, 2, 4, 8; and RK3 as in 1a), with the positivity limiters switched off.
  - State exactly which switches were changed, with file:line. If there is no clean switch, do NOT hack one; report it and skip 1b.
  - If the lane also offers a clean switch from WENO-Z nonlinear weights to the linear (optimal) weights, report its existence, but do not run it unless asked.

### Part 2. Taylor–Green 128³ at M = 2: is the error growth real?

- The new scheme, E8 production configuration, but with the stop rule ‖G‖ ≤ 1e-9‖G0‖ (outer cap 50). Run 50 steps, TWICE, identically: same start state, same code, same node type. The two runs measure run-to-run noise.
- Reference: the accumulated RK3 march at h_RK3, as in E8.
- **RK3's own error growth:** RK3 at h_RK3 against a finer reference (RK3 at h_RK3/4 with Kahan, Richardson against h_RK3/2), over the same 100 RK3 steps. Report it at the same times as the scheme's steps.
- Report per step:
  - the scheme error for both runs, and their difference;
  - the error ratio;
  - RK3's own error;
  - the final ‖G‖/‖G0‖ and passes.
- Verdict:
  - If the growth (late ratio 1.67 under the 1e-6 stop) disappears at 1e-9, or matches RK3's own growth, it is not a scheme instability.
  - If it persists and exceeds RK3's growth, it is.

### Part 3. Exact-derivative arm for the sound-cap test

- Waves from the E9 sound-cap job (import its builder read-only): 16 and 4 cells per wavelength, κ₀ = 0, 64³, amplitude 1e-4.
- The new scheme at y = 0.35, 0.7, 1.5 and 3 (y = wave-mode frequency × Δt), 20 steps each. Both products in the chord matrix A are computed by forward-mode differentiation, J v = jvp(f, u_n, v) and J(J v) = jvp of that, instead of FD.
- Compare against the same cells with FD products. Take them from the E9 sound-cap job's entries if those exist at matching y; otherwise run them here.
- Report per step: inner iterations per pass, passes, capped, amplitude ratio, min p.
- Verdict: if the cap moves substantially with exact products, the FD non-additivity was capping the solver. If not, acoustics is.

### Part 4. The conduction bump on a hot background

- **Background:** gas at rest, uniform pressure equal to the weak heater's median p. Uniform temperature equal to the weak heater's CORE temperature (the max T of the stored weak-heater 64³ state; state the value).
- **Bump:** Gaussian in T, peak 4× the background, width 6 cells. 64³, κ = κ₀T³ with the heater's κ₀, no flow, no heater source.
- **Step sizes:** compute the RK3 conduction-limited step and the acoustic-limited step on this state, and report both. M is counted from the conduction-limited RK3 step. If the conduction step is NOT smaller than the acoustic step, report that and stop Part 4: the background must be hotter.
- **Runs:** M = 20, 30, 50, 100, 50 steps each, new scheme, E8 production configuration (S0).
- **Reference:** a tight RK3 march at the conduction-limited step. Report the accumulated error, the error ratio per step, capped/stalled, passes and inner iterations, and min ρ, p, T.
- Also report the heat eigenvalue z_L and the largest |z_N| at each M.

### Rules

- ONE detached self-resubmitting chain, parts in the order 1, 2, 3, 4.
- ORCD only via `wsl ssh orcdw`. Probe once; never retry a failed login.
- No JAX on the login node.
- sha-checked, atomic LF deploy with PROVENANCE.
- Do not touch the running jobs (strong heater 90×, the deciding runs, the E9 and E10 chains) or PAUSE_J10.
- No commits, delete nothing, no positivity clipping (Part 1b only REMOVES limiters).
