# R2: lever 3, a cheaper E⁻¹ (night campaign, 4 Nov 2026)

Read-only research for the plan. Code read at commit afd2d2dc with `git show`. Numbers come from the stored run records of the
halves job (`halves_fd_relstop/run_hfr/json/halves_fullT_vs_ark3_3d/runs/*` and `.../ark3/*`). Prices come from the L40S unit-price
table (`fullT_group_meeting_plots_3d/run_fullT3d/prices/.../prices3d_<case>_N64_gpu_NVIDIA_L40S.csv`). All costs are in f-eq,
where f = 7.35 ms (KH) or 7.31 ms (TGV). Unless a row says otherwise, the start ramp is EXCLUDED (headline convention).
Scripts are in the session scratchpad (`tools/einv.py`, `tools/scen.py`). Nothing was run on a GPU.

## Bottom line

1. **No FFT solve is possible.** L is not constant-coefficient. The conductivity is κ = κ₀T³, the mass D = ρc_v varies, and
   the exact Newton Jacobian adds a κ′(T)δT∇T term.
2. **An FFT preconditioner cannot reach 1–3 iterations.** The coefficient contrast is 27–256× and the low modes are not
   stiff. An earlier preconditioner study (X3) and the locked-scheme cheap-wins round (E31) both measured it, and it lost
   to multigrid.
3. **Under a fair comparison, solver speed-ups make the ARK3 ratio WORSE.** ARK3 spends 74–78 % of its cost in the same
   shifted solves. Arm 3 spends only 52–58 % (headline, start excluded). Any change that speeds up every solve therefore
   helps ARK3 more. In the limit of a free E⁻¹, the exact-match ratio goes from 2.75–2.90 to 5.1–5.2.
4. **Only one lever-3 item is asymmetric: fusing the real and complex solve of each action into one batched Krylov
   loop.** ARK3 has one real shift and sequential stages, so it cannot fuse. The estimate is about −23 % of arm-3 cost,
   which takes the exact-match ratio from 2.90/2.75 to about 2.2/2.1. This is an estimate, not a measurement: it needs a
   GPU timing probe first. Lever 3 alone does not close the gap.
5. **Fairness flag.** Arm 3 uses warm-started, inexact solves (tolerance 1e-10 to 1e-6). ARK3 uses cold solves at 1e-12
   (8–10 iterations each). "Same solver for both" arguably means giving ARK3 the warm start too. If that cut ARK3 from 8 to
   5 iterations (an assumption), the ratio would become 3.8–4.0. The supervisor must rule on this.

## 1. The operator (code facts)

- `L3D` (`integrators/rhs/jaxfluids_heat.py`) is the exact heat Jacobian J_G at the linearisation point.
- The shifted solve (I − gΔtL)w = v is reduced to the energy row (`e6_core.EnergyRow` 'exact_5field'):
  - right side: v_E − q(c0), with the coupling c0 = (L[v_ρ, v_m, 0])_E, which costs one J_G apply;
  - unknown: the energy row, B w = w − gΔt K(w/D), with D = ρc_v and K the 5-field heat-term JVP.
- The heat term (`e6_core.ScalarAny`) has three parts:
  - a 4th-order face interpolation of T;
  - face conductivity κ(T_face);
  - a 4th-order face gradient with a flux difference. Boundaries are periodic (asserted).
- Each action makes one real solve (g₁ = 0.27489) and one complex solve (g₂ = 0.16256 − 0.18495i). These are the poles of
  the Padé (2,3) denominator E(x) = 1 − 0.6x + 0.15x² − x³/60, recomputed here from `weights/rhem3_Q23.json`.
- Solver:
  - right-preconditioned GMRES (`_gmres_right_x0`, a Python loop);
  - maximum 80 iterations; stop on the true relative residual;
  - each iteration = 1 V-cycle + 1 B apply + Gram–Schmidt done twice, with one host sync per inner product.
- Preconditioner: `x3_heatpc.mg_apply`, a geometric V-cycle.
  - Levels 64→32→16→8. Damped Jacobi, ω = 0.8, 2 pre- and 2 post-smoothing sweeps. 20 Jacobi sweeps at 8³.
  - Coarse levels use a 2nd-order 7-point re-discretisation of the Picard operator (frozen κ). D and κ are averaged per cell.
  - One V-cycle ≈ 4.6 fine-operator equivalents (X3 multigrid report).
  - The level hierarchy is rebuilt inside every `mg_apply` call; it is not hoisted to the per-shift setup.
- Ledger: `gmres_it_<r|c>` = V-cycles plus one per warm-start residual (`warm_resid`), priced per iteration at
  - 0.597 f (real), 0.624 f (complex) for KH;
  - 0.594 / 0.621 f for TGV.

  The price table books `solve_r/c` and the per-solve overhead at 0 because they are folded into the per-iteration price.

### The coefficients are variable (cases: P3_physics_variety READMEs)

| case | κ law | T range at the initial condition | κ contrast | D = ρc_v contrast | diffusivity κ/D contrast |
|---|---|---|---|---|---|
| Kelvin–Helmholtz 64³ (lowest stiffness) | κ = 3e-3·T³ | 1 to 4 (cold and hot layers, p uniform) | 64× | 4× (ρ ∝ 1/T) | 256× |
| Taylor–Green 64³ | κ = 0.05·T³ | 0.5 to 1.5 (T = 1 + 0.5 cos cos cos) | 27× | about 3× | about 81× |

The ranges at the campaign start states (KH t0 = 1.60, TGV later) are NOT recorded here; diffusion may have narrowed them.
To check this, compute max/min of `kappa_faces(T)` and of ρc_v on both start states. It is a one-liner, and could run in
the campaign job's first minute.

## 2. Answers (a)–(e), with f-eq per E⁻¹ action

"Today" refers to arm 3: net 66884ca4, finite-difference J·f, relative piece stop, quintic predictor, inexact warm solves.

### (c) Current iterations per solve, and V-cycles per iteration (stored rows, main part, start ramp excluded)

One GMRES iteration = exactly one V-cycle. The priced count also includes one warm-start residual per solve (B apply only).

| case | N | Δt | Δt/h_RK3 | actions | V-cycles/solve real / complex | priced its/solve real / complex | E⁻¹ f-eq | E⁻¹ f-eq per action | E⁻¹ share of headline |
|---|---|---|---|---|---|---|---|---|---|
| KH | 20 | 0.03835 | 100 | 1587 | 2.99 / 3.05 | 3.99 / 4.05 | 6982 | 4.40 | 54 % |
| KH | 25 | 0.03068 | 80 | 1730 | 2.71 / 2.80 | 3.71 / 3.80 | 7112 | 4.11 | 53 % |
| KH | 33 | 0.02324 | 60.6 | 1316 | 2.78 / 2.83 | 3.77 / 3.82 | 5617 | 4.27 | 54 % |
| KH | 40 | 0.01917 | 50 | 1600 | 2.59 / 2.62 | 3.58 / 3.62 | 6683 | 4.18 | 53 % |
| KH | 50 | 0.01534 | 40 | 1671 | 2.33 / 2.38 | 3.33 / 3.37 | 6398 | 3.83 | 52 % |
| KH | 65 | 0.01180 | 30.8 | 1275 | 2.88 / 2.93 | 3.87 / 3.93 | 5892 | 4.62 | 56 % |
| KH | 80 | 0.00959 | 25 | 1494 | 2.89 / 2.97 | 3.88 / 3.96 | 7059 | 4.72 | 56 % |
| KH | 100 | 0.00767 | 20 | 2187 | 2.48 / 2.67 | 3.48 / 3.67 | 9464 | 4.33 | 54 % |
| TGV | 20 | 0.04080 | 100 | 1426 | 3.20 / 3.50 | 4.19 / 4.49 | 6500 | 4.56 | 56 % |
| TGV | 25 | 0.03264 | 80 | 1209 | 3.10 / 3.31 | 4.09 / 4.30 | 5728 | 4.74 | 57 % |
| TGV | 33 | 0.02473 | 60.6 | 1142 | 2.96 / 3.12 | 3.95 / 4.12 | 5327 | 4.66 | 56 % |
| TGV | 40 | 0.02040 | 50 | 1329 | 2.82 / 3.10 | 3.82 / 4.09 | 5919 | 4.45 | 56 % |
| TGV | 50 | 0.01632 | 40 | 1154 | 2.90 / 3.17 | 3.89 / 4.17 | 5493 | 4.76 | 57 % |
| TGV | 65 | 0.01255 | 30.8 | 1162 | 3.22 / 3.33 | 4.21 / 4.32 | 5957 | 5.13 | 58 % |
| TGV | 80 | 0.01020 | 25 | 1221 | 3.25 / 3.34 | 4.25 / 4.33 | 6319 | 5.18 | 58 % |

The V-cycles per solve in this table are run-level ratios (all main-part solves of a run together). Per-solve records are
not stored in the run JSONs.

Comparators on the same solver:
- Cold solves at 1e-12 (arms 1–2, earlier job): 8.0–8.9 its per real solve, about 10.5 f per action, E⁻¹ 66–71 % (start
  ramp included).
- ARK3: 3 real solves per step, cold, 1e-12, 8.0–10.1 its per solve. Its E⁻¹ share is 74–78 % on every stored run that
  completed: 0.741 at KH N 239, 0.741 at KH N 232, 0.742 at TGV N 220.

The spec's "E⁻¹ is 66–71 %" belongs to arms 1–2. Arm 3 is already at 52–58 %.

### (a) A constant-coefficient FFT exact solve

- **Not applicable to KH or TGV.**
  - The face conductivity κ₀T³ varies 27–64×. D varies 3–4×.
  - The Newton term κ′(T)δT∇T is first-order and not symmetric.
  - No diagonal Fourier symbol exists.
- Hypothetical price, for reference only:
  - One 64³ rfftn is 0.276 ms, i.e. 0.038 f.
  - Real shift: rfft + irfft ≈ 0.075 f.
  - Complex shift: about 0.11 f, because the inverse transform of the non-Hermitian spectrum is a full complex transform.
  - Add the two coupling J_G applies (0.057 f each) and the action's vector ops (0.03 f).
  - Total ≈ 0.35 f per action, against 3.8–5.2 f today, i.e. about 12× cheaper.
- ARK3 would get the same gain, at about 0.13 f per solve. Applied to both, the exact-match ratio worsens to 5.2–5.3×
  (section 3).

### (b) A constant-coefficient FFT as the preconditioner

- **No.** The preconditioned spectrum spreads over the coefficient contrast C (κ contrast 27–64×, i.e. κ/D contrast 81–256×),
  because the top modes are stiff (Δt/h_RK3 = 20–100).
- GMRES/CG estimate: ½√C·ln(2/tol) iterations.
  - KH: about 76 at 1e-8 and 113 at 1e-12.
  - TGV: about 50 at 1e-8 and 73 at 1e-12.
- Even at an optimistic 0.15 f per iteration (B apply 0.057 f + an FFT pair + Krylov work), a solve costs ≥ 7.5 f.
  Today's is about 2 f (2.3–3.3 V-cycles). The table estimates the result: arm 3 rises from 9.5–17.4 k to 21–41 k f-eq.
- Measured precedent:
  - The X3 preconditioner study: FFT preconditioner iteration counts grow 4–14× with Δt; multigrid stays flat.
  - The E31 cheap-wins round: the FFT preconditioner lost on the heaters, slab and weak heater, and failed Taylor–Green
    at 150×. It won only on the hot bump and late Taylor–Green, and only against a Jacobi baseline. Multigrid now
    supersedes it.
- A variant was considered: use the Kirchhoff unknown z = κδT, for which the continuum Newton operator is exactly ∇²(κδT).
  - FFT then handles the stiff Laplacian.
  - But the remaining mass term D/κ has a 256× (KH) or about 81× (TGV) contrast, and the low modes are mass-dominated
    (gΔt·(κ/D)·(2π)² ≈ 4e-4 to 0.1 on KH).
  - So the variant cannot reach 1–3 iterations either. It is not recommended tonight.

### (d) Complex-shift recycling

1. **Cross-shift guess** (start the complex solve from the real solution). Per-mode initial error over x = Δtλ ∈ [−1e4, 0):
   - w₂⁰ = w₁ gives 0.02 at x = −0.1, 0.17 at −1, 0.58 at −10, and 0.78 when stiff;
   - w₂⁰ = (g₁/g₂)w₁ gives 0.86 at −0.1, 0.69 at −1, 0.24 at −10, and 0.003 when stiff.

   No single combination is uniformly good. It saves under one V-cycle, and the same-shift warm start already in use is
   better. Upper bound: 1 complex iteration per action, i.e. −0.62 f. This is the "RC" column below. ARK3 is unaffected.
2. **One shared Krylov basis for both shifts** (shifted GMRES). The shift invariance of the Krylov space holds only without a
   shift-dependent preconditioner. Without multigrid, the counts grow like √(gΔtλ_max). Rejected.
3. **Lockstep batching of the two solves of one action ("FU").** Stack the real and complex right sides. B and the
   V-cycle are applied to both in one call (vmap over the shift coefficients), and the inner products of both are fetched
   in one host sync.
   - The iteration count is the larger of the two, which are nearly equal (table above).
   - Evidence that one iteration is latency-bound, not arithmetic-bound: the complex iteration costs only 1.045× the
     real one although it carries 2× the data. So a batched pair should cost about 1.1× one complex iteration. This is an
     assumption; the decision gate is a measured ≤ 1.3×.
   - Estimated E⁻¹ cost: × 0.55.
   - **ARK3 cannot use it**: it has one real shift and its 3 stage solves are sequential.
   - This is the only asymmetric item in lever 3.

### (e) float32 inner solves with float64 refinement

- **No measurable gain expected.**
  - The iteration is latency-bound, per the complex/real price ratio above.
  - At 64³ a field is 2 MB, so the working set fits in the 96 MB L2 cache.
  - The heat JVP is not compute-bound either: 0.42 ms measured, against about 0.05 ms of FP64 arithmetic.
- Model: iteration price × 0.9, plus one extra f64 refinement residual per solve (one B apply, 0.057 f).
- Result: arm 3 −4 %, ARK3 −7 %, so the ratio worsens slightly (2.90 → 2.98).
- Accuracy cost: with gΔtλ up to about 1e3, an f32 inner solve reaches only about 1e-4 per sweep. Tight tolerances would
  need 2–3 refinement sweeps.
- Revisit only if the solve ever becomes bandwidth-bound.

### (f) Extra item, not in the brief: device-resident GMRES and a hoisted multigrid hierarchy ("F1")

- The priced iteration is 4.4 ms, about 10× one B apply (0.42 ms). One V-cycle is about 4.6 fine-operator equivalents.
- The remainder is probably Python Arnoldi overhead: host syncs per inner product, a numpy least-squares call every
  iteration, eager vector ops, and the multigrid levels rebuilt on every preconditioner call.
- Moving the Arnoldi loop into one jitted loop (inner products batched as one reduction) and building the levels once per
  (shift, Δt) plausibly cuts the iteration price 2–3×. This is not measured.
- It applies to ARK3 identically (same `L3D.solve`). So it is good for absolute wall time but worsens the ratio
  (2.90 → 3.38 at × 0.5).

### f-eq per E⁻¹ action, summary (KH N 50 / TGV N 50 as examples; every cell is in section 3)

| option | arm 3 per action | ARK3 per solve | applies to ARK3? | effect on the ratio |
|---|---|---|---|---|
| today | 3.83 / 4.76 | 4.78 (8 its) | — | — |
| (a) FFT exact (hypothetical, not applicable) | about 0.35 | about 0.13 | yes, identically | worse (→ 5.2) |
| (b) FFT preconditioner | ≥ 15 | ≥ 11 | yes | worse |
| (d1) cross-shift guess | ≥ 3.2 / 4.1 (upper bound on saving) | — | no | at best 2.75 → 2.51 |
| (d3) fused real+complex (FU) | about 2.1 / 2.6 (estimated) | — | no (one real shift) | better (2.75 → 2.13) |
| (e) f32 + refinement | about 3.6 / 4.4 | about 4.4 | yes | slightly worse |
| (f) device GMRES, × 0.5 (estimated) | about 1.9 / 2.4 | about 2.4 | yes | worse (2.75 → 3.23) |

## 3. Arm-3 cost per cell under each option (headline f-eq, start ramp excluded)

Model:
- Every non-E⁻¹ part is unchanged.
- F1 × 0.5 / × 0.33 = iteration price halved / cut to a third (estimated).
- MP = (e). HX = hypothetical FFT exact. FP = FFT preconditioner at 50 its × 0.15 f.
- RC = (d1) upper bound. FU = (d3). FU+F1 = both.

| case | N | Δt/h_RK3 | today | F1 × 0.5 | F1 × 0.33 | MP | HX | FP | RC | FU | FU+F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KH | 20 | 100 | 12877 | 9386 | 8199 | 12360 | 6450 | 29700 | 11886 | 9849 | 7872 |
| KH | 25 | 80 | 13389 | 9833 | 8624 | 12876 | 6883 | 32227 | 12310 | 10322 | 8299 |
| KH | 33 | 60.6 | 10474 | 7665 | 6710 | 10062 | 5317 | 24596 | 9652 | 8034 | 6445 |
| KH | 40 | 50 | 12595 | 9254 | 8117 | 12110 | 6472 | 29912 | 11597 | 9686 | 7799 |
| KH | 50 | 40 | 12325 | 9126 | 8039 | 11876 | 6513 | 30993 | 11282 | 9548 | 7738 |
| KH | 65 | 30.8 | 10510 | 7564 | 6562 | 10066 | 5064 | 23743 | 9714 | 7952 | 6285 |
| KH | 80 | 25 | 12568 | 9039 | 7839 | 12033 | 6032 | 27919 | 11636 | 9517 | 7513 |
| KH | 100 | 20 | 17431 | 12699 | 11090 | 16735 | 8733 | 40772 | 16066 | 13423 | 10695 |
| TGV | 20 | 100 | 11596 | 8346 | 7241 | 11111 | 5595 | 26486 | 10710 | 8875 | 6986 |
| TGV | 25 | 80 | 10123 | 7259 | 6285 | 9690 | 4818 | 22530 | 9372 | 7695 | 6045 |
| TGV | 33 | 60.6 | 9501 | 6837 | 5931 | 9100 | 4573 | 21303 | 8791 | 7227 | 5700 |
| TGV | 40 | 50 | 10644 | 7684 | 6678 | 10205 | 5190 | 24660 | 9818 | 8167 | 6446 |
| TGV | 50 | 40 | 9618 | 6871 | 5938 | 9202 | 4529 | 21435 | 8901 | 7317 | 5721 |
| TGV | 65 | 30.8 | 10241 | 7263 | 6250 | 9780 | 4691 | 21714 | 9519 | 7675 | 5979 |
| TGV | 80 | 25 | 10830 | 7670 | 6596 | 10339 | 4937 | 22825 | 10071 | 8098 | 6304 |

### Ratio arm 3 ÷ ARK3: the two exact-match cells (KH; ARK3 N* from the stored bracket; ARK3 given the SAME option)

| cell | ARK3 N* (f-eq today) | today | F1 × 0.5 | F1 × 0.33 | MP | HX | FP | RC | FU | FU+F1 | today, ARK3 warm (assumed 8→5 its) | FU+F1, ARK3 warm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KH N 25 (8.87e-8) | 239 (4624) | 2.90 | 3.38 | 3.70 | 2.98 | 5.32 | 3.48 | 2.66 | **2.23** | 2.85 | 4.01 | 3.66 |
| KH N 50 (9.76e-8) | 232 (4489) | 2.75 | 3.23 | 3.56 | 2.83 | 5.19 | 3.45 | 2.51 | **2.13** | 2.74 | 3.80 | 3.51 |

- The today ratios (2.90 / 2.75) reproduce the spec's "2.75–3× with the start ramp excluded".
- Limit of a free E⁻¹ for both schemes: non-E⁻¹ ours ÷ non-E⁻¹ ARK3 = 6277/1198 = 5.24 (N 25) and 5927/1164 = 5.09 (N 50).

### Other cells: bounds only (no exact bracket exists; no interpolation)

- "meet" = the cheapest stored ARK3 run at least as accurate as the arm. It gives a lower bound on the ratio
  (N* ≤ meet).
- "miss" = the costliest stored run that is less accurate. It gives an upper bound (N* > miss).
- "?" = no stored meet. These cells need ARK3 runs past N = 257 (KH) or 224 (TGV).

| cell | today | F1 × 0.5 | FU | FU+F1 |
|---|---|---|---|---|
| KH N 20 | ? to < 2.62 | ? to < 3.02 | ? to < 2.00 | ? to < 2.53 |
| KH N 33 | ? to < 2.13 | ? to < 2.47 | ? to < 1.63 | ? to < 2.07 |
| KH N 40 | ? to < 2.56 | ? to < 2.98 | ? to < 1.97 | ? to < 2.51 |
| KH N 65 | ? to < 2.13 | ? to < 2.43 | ? to < 1.61 | ? to < 2.02 |
| KH N 80 | ? to < 2.55 | ? to < 2.91 | ? to < 1.93 | ? to < 2.42 |
| KH N 100 | ? to < 3.54 | ? to < 4.09 | ? to < 2.73 | ? to < 3.44 |
| TGV N 20 | 2.73 to 3.43 | 3.12 to 3.98 | 2.09 to 2.63 | 2.61 to 3.33 |
| TGV N 25 | ? to < 2.34 | ? to < 2.67 | ? to < 1.78 | ? to < 2.22 |
| TGV N 33 | 2.23 to 2.81 | 2.55 to 3.26 | 1.70 to 2.14 | 2.13 to 2.72 |
| TGV N 40 | 2.50 to 3.15 | 2.87 to 3.66 | 1.92 to 2.42 | 2.41 to 3.07 |
| TGV N 50 | ? to < 2.23 | ? to < 2.53 | ? to < 1.69 | ? to < 2.10 |
| TGV N 65 | ? to < 2.37 | ? to < 2.67 | ? to < 1.78 | ? to < 2.20 |
| TGV N 80 | ? to < 2.51 | ? to < 2.82 | ? to < 1.88 | ? to < 2.32 |

No option makes any cell's ratio provably < 1.

## 4. Consistency checks (done before any verdict)

- **Reconstructed totals vs the job's own f-eq.** I rebuilt each total from ledger × price, with features and κ excluded,
  f_fd priced as f, and fdnorm priced as norm.
  - Arm 3 KH N 20: 15390 vs 15403. KH N 50: 13525 vs 13552.
  - Within 0.1–0.2 % on every row.
- **Measured wall (cold, compile included) vs priced cost.**
  - Arm 3: 0.90–0.96 on 13 of 15 rows. KH N 100 and TGV N 80 are 1.14 and 1.23; this is unexplained and does not change
    the verdicts.
  - ARK3: 0.96–0.99 at the 4 bracket runs.
  - So the flat iteration price does not over-charge arm 3's short warm solves by more than about 5 % relative to ARK3.
    The warm-residual booking (priced as a full iteration) is not a hidden lever.
- **E⁻¹ shares cohere.** Arms 1–2 ran 8.7 its per solve, which gives 66–71 % in the earlier breakdown. Arm 3 runs 3.3–4.3
  priced its, which gives 52–58 %. ARK3 runs 8–10 cold its, which gives 74–78 %.

## 5. Recommendation for PLAN.md (lever 3)

1. **Arm "fused pair solve" (FU), one change.** Add a new `L3D.solve_pair(v, dt, tol, x0r, x0c)`, kept outside the
   verbatim classes like `solve_tx`. It runs the batched lockstep GMRES of the real and complex shift, and `RHEM3.einv`
   gets a branch for it. Expected cost −23 % (estimated).
   - Gate: a timing probe at the start of the campaign job, about 5 min of GPU, on the KH start state. Time one batched
     pair iteration against one real and one complex iteration.
   - Go only if pair ≤ 1.3 × complex.
   - Pre-registered acceptance: errors bit-close to arm 3 (relative change ≤ 1e-6 at T) and cost −15 % or better on
     ≥ 12 of 15 cells.
   - Risk: low. GPU-h: about 0.5 (probe + 15 runs).
2. **Do not pursue** the FFT solve or FFT preconditioner, the cross-shift guess, shared-basis shifted GMRES, or f32
   refinement for the ARK3 race.
3. **Device-resident GMRES / hoisted multigrid (F1).** Only for absolute wall time. If it is used, ARK3 must get it too.
   It moves the ratio the wrong way: do not put it in the headline arm.
4. **Fairness ruling needed before the headline:** does ARK3 get the warm start (and an inexact tolerance) that arm 3
   uses? If yes, budget ARK3 reruns with warm starts in the same job.
5. **Conclusion for the plan:** lever 3 can at best take the exact-match ratio to about 2.1. Closing the remaining 2×
   must come from the non-E⁻¹ part and the action count:
   - finite-difference J·f costs about 2000 f per run, i.e. about 15–20 % of headline;
   - fallback pieces (levers 2 and 4);
   - the low-error regime (lever 1).
