# X3 numerics lane — spec v1 (2026-10-15)

Version: **v1.2** (2026-10-15, Opus lead). Changelog: v1 first issue; v1.2 = coordinator notes (§8): item-4 combined queue, item-3 4-Taylor variant, item-5 direct test of the (1/96) h_r³ N̈ prediction, JAX re-check when laptop JAX works; v1.1 fills §1.2 (lead's constrained optimum, 1.134e-4: gain available under the Taylor constraints is ~1.3x, not 15x). No build instruction changed.
Builders: **Opus Builder A** = items 1 and 4. **Opus Builder B** = items 2, 3 and 5.
Each builder may use ONE Sonnet helper, for mechanical work only (running checks, fetching, plotting, file moves). Every
numerical method, every operator, every formula, every switch is written by the Opus builder (Sanaa, 2026-10-15).

Paths below are relative to `experiments/`. `E31/...` means `E31_lock_scheme/...`.
Line numbers are from the working copy of 2026-10-15 ~13:00; `e31_run.py` is 3190 lines and committed (no local diff).
Re-grep before editing: other lanes edit `e31_run.py`.

## 0. Binding rules (every item)

1. Lessons L003 (consistency check before any verdict; a contradiction among our own numbers is a STOP), L016 (NaN-safe
   reductions: `np.isfinite`, never `if x:`; never builtin `min/max/sorted` over values that can be NaN; "final" only at
   the actual final state), L017 (code that will run on ORCD is git-anchored; no python heredocs in job scripts; payload =
   `.py` files; sha stamp recorded with the run). Read `~/.claude/lessons.yaml` before building.
2. float64 everywhere. No clipping. No new tolerances hidden in code: every constant is named at module top and logged
   in the entry.
3. **Every new switch is OFF by default and bit-identical when off.** "Off" means: the token is absent from the entry id,
   the new module is NOT imported, and no existing function object is replaced. Install by wrapping at entry time (the
   WINS pattern: `E31/code/WINS/wins_arms.py`, imported only when its token is present, `e31_run.py:2644-2647`).
4. Edits to existing files are limited to: adding the token to the runner's allowed-option set and the install call.
   Nothing else in an existing file changes. Existing specs are never edited.
5. No ORCD calls, no sbatch, no launches, no deletions, no kills. No co-author / "Generated with" trailer in commits.
   This lane PREPARES code and ready-to-launch queues only.
6. Laptop: check free RAM first (`powershell -c "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB"` GB);
   start a check only if free RAM > 2.5 GB; each check < 2 GB peak. E35 and L-O1 own the laptop: never stop them.
7. **JAX does not run on this laptop today**: `u1venv` jaxlib is blocked by Windows Application Control
   (`ImportError: DLL load failed while importing _jax: An Application Control policy has blocked this file`, checked
   2026-10-15). Consequence for every item:
   - laptop checks are **numpy/scipy twins** of the math (system python 3.12, numpy 2.5.1, scipy 1.18.0);
   - every JAX code path that a queue will run gets a **GPU self-check entry at the head of its queue**: it runs the JAX
     path and the numpy twin on the same small input and asserts agreement (rel. diff ≤ 1e-12 for deterministic linear
     algebra, unless the spec below says otherwise). The queue must refuse to continue if it fails;
   - the identity cell `SMOKE|TGVm_64|x10|n23` (FRESH id) sits at the head of every queue and must read
     5.2186e-9 / 5.3447e-9 / 5.4845e-9 at units 10/20/30 (full digits: 5.218646823913908e-09 / 5.344722958653048e-09 /
     5.484508254404822e-09), else STOP.
   - The local equivalent of "off = bit-identical" is (i) a static check: with the token absent, the runner's
     option-parsing path, imported modules (`sys.modules` diff) and the function objects of `O.make_mheat_r2`,
     `F.E1Rule.shat`, `C.Kernels`, `Y19.make_cond_nl`, `O.install_set` are unchanged (`is` comparison) after
     `run_entry` reaches `setup_process` — test this with a stub that stops before jax is imported; (ii) `py_compile` of
     every touched file; (iii) `git diff` of existing files shows only the token lines.
8. Each item writes `code/<item>/DONE_<item>.md`: what was built, files + functions + line ranges, the checks with their
   commands and outputs, the off-identity evidence, the queue path, est. GPU-h. The lead answers APPROVED in `LOG.md` or
   `code/<item>/REVISE.md`. Builders watch for `REVISE.md`.
9. Each verdict line in a DONE file carries a `consistency check:` line naming the independent diagnostic (L003).

Item folders: `code/item1_heatpc/`, `code/item2a_spectrum/`, `code/item23_refit/`, `code/item4_e1sweep/`,
`code/item5_start/`. Queues go in the item folder; their final copies for launch go in `E31/code/` only via the
coordinator (not this lane).

## 1. Verified numbers (lead, L003) — see `checks/verify_numbers.py`, `checks/verify_best45*.py`

Computed from `E27_order4_recovery/results/O1/sets/pe_pfloor.json` (the production set, `e31_run.py:85`).

| quantity | Sanaa | lead | verdict |
|---|---|---|---|
| \|P/E(iy)\| > 1 interval | (0.575, 5.225) | **(0, 5.2258)** mathematically; the excess grows like y⁶: 1.7e-11 at 0.1, 1.3e-8 at 0.3, 6.4e-7 at 0.575, 1.9e-5 at 1, 1.5e-3 at 2 | upper edge and peak CONFIRMED; the lower edge 0.575 is a tolerance artifact (excess ≈ 6e-7 there). Use (0, 5.2258) |
| peak \|P/E(iy)\| | 1.127 | **1.127244 at y = 4.5812** | CONFIRMED |
| A(α) angle of P/E | — | **α = 88.83°** (\|R\| ≤ 1 on the wedge \|arg(−z)\| ≤ 88.83°; max\|R\| on the 80° ray 0.99983) | the 80° wedge is inside the stability region |
| sup_(−∞,0] \|P/E − eˣ\| | 1.47e-4 | **1.4694e-4** (attained twice: −1.4694e-4 at x = −5.034, +1.4694e-4 at x = −11.194) | CONFIRMED |
| extrema pattern | 2.5e-5 … 1.47e-4, not equioscillating | +2.38e-5 (−1.923), −1.469e-4 (−5.034), +1.469e-4 (−11.19), −6.85e-5 (−26.12), +1.297e-4 (−117.1); → 0 as x → −∞ | CONFIRMED (5 alternating extrema, uneven) |
| Taylor conditions at 0 | five | E·eˣ − P = 0 for powers 0..4 to 1.4e-16; power-5 coefficient 3.38e-5 | CONFIRMED (order 4 in P/E) |
| best (4,5) on (−∞,0] | 1.02e-5 | see §1.1 | see §1.1 |

### 1.1 The 1.02e-5 comparator

- Unconstrained best type-(4,5) on (−∞,0] (10 free coefficients) is bracketed by the Cody–Meinardus–Varga constants:
  λ₅,₅ ≈ 9.3e-6 ≤ λ₄,₅ ≤ λ₄,₄ ≈ 8.65e-5. 1.02e-5 is plausible for the **unconstrained** problem.
- With the **five Taylor conditions** (P = trunc₄(E·eˣ), only E₁..E₅ free = 5 parameters) the best is a different
  number. The lead's constrained search (pole-parameterised, poles in the right half plane) result is recorded in
  §1.2 when it finishes. The "15× from optimal" claim compares against the unconstrained optimum, which our constraint
  set cannot reach. Builder B's Remez (item 3) produces the true constrained optimum; that number, not 1.02e-5, is the
  comparator for the refit.

### 1.2 Constrained optimum (lead) — filled at v1.1 if it lands after READY

Lead's search (`checks/verify_best45_poles.py`, output `.out`): poles parameterised as 1 real + 2 RHP pairs, P = trunc₄(E·eˣ),
Nelder–Mead on log sup, 12 restarts, dense re-check to x = −1e7:
- **constrained best ≈ 1.134e-4** (pe_pfloor 1.4694e-4 ⇒ ratio **1.30**), poles 4.1635, 1.0853 ± 5.1291i, 3.4410 ± 2.4892i
  (a small move from pe_pfloor); extrema −1.134e-4 / +1.134e-4 / −1.134e-4 / +1.134e-4 at x ≈ −5.2, −10.9, −25.7, −127,
  plus +4.08e-5 at −2.17 (4 of the expected 6 alternation points equal ⇒ near, maybe not at, the optimum: local search only).
- its max |R(iy)| = 1.1425 (WORSE than pe_pfloor's 1.1272): accuracy and the C2 constraint pull in opposite directions.
- Consequence for item 3: **the "15× from optimal" is against the unconstrained (4,5) optimum, which the five Taylor
  conditions exclude. Under our constraint set the expected gain is ~1.3×, and adding C2 will cost some of it.** Builder B:
  confirm or beat 1.134e-4 by a proper Remez (also the other pole configurations), and report the C2 price. If (C) is not
  better than pe_pfloor by ≥ 1.2× the refit is not worth a locking change on accuracy grounds; it may still be worth it
  for A-stability alone — report both.

## 2. Item 1 — heat-factor preconditioner with Δt-independent iteration counts (Builder A). Type A: does not touch the scheme.

### 2.1 Math

Each heat factor solve is, on the energy row in the temperature unknown y (T-form, `o1_gpu.py:233-251`, `e6_core.py:370-427`):

S_c y = b,  S_c y = c₀·D∘y + c₁·Δt·K(D∘y)/… — exactly `_poly_B(K, Pm, c, Δt, D·y)` with `c = [1, −1/p_j]` (`e6_core.py:343-351`),
picard mode: `K(Pm, w) = L_κ(w/D)` with L_κ the frozen-κ operator `Lk(kf, ·)` (`e6_core.py:166-171`):
L_κ v = Σ_a δ⁻_a( κ_{a,i+½} G4_a v ) / dx_a, G4 = (v_{i−1} − 27 v_i + 27 v_{i+1} − v_{i+2})/(24 dx), κ faces from
4-point face T (`e6_core.py:151-164`).

So per factor: (I − (Δt/p_j) L_κ) in the energy variable, with p_j ∈ {4.1570, 1.1128 ± 5.1393i, 3.4495 ± 2.5054i};
complex pairs solved once in complex arithmetic by COCG (bilinear products, `e6_core.py:379-381`). Today's
preconditioner M = Jacobi `dS = jacobi_diag(er, c, Δt)` (`e6_core.py:430-437`). Iterations ∝ √cond ≈ √(Δt/Δt_par).

**Primary arm `+mgpc`: geometric multigrid V-cycle preconditioner inside the SAME CG/COCG** (FLASH/RAMSES practice):
- Hierarchy: periodic grids N, N/2, …, down to N_c = 8 (128³: 5 levels; 64³: 4). Coarsening by 2 per axis
  (N even required; assert).
- Level operator: re-discretised **2nd-order** 7-point flux form on each level,
  A_ℓ y = c₀ D_ℓ y + c₁ Δt Σ_a δ⁻_a(κ^ℓ_{a} δ⁺_a(D_ℓ y)/dx_ℓ)/dx_ℓ, written in the same y-unknown and scaling as S_c
  (so the fine-level preconditioner approximates S_c⁻¹, not a different operator). On the FINEST level the smoother
  acts on the true S_c (4th-order) — the 2nd-order operator is used only on coarse levels.
  Coefficient restriction: D_ℓ = 8-cell average of D_{ℓ−1}; face κ^ℓ_a = average of the 4 fine faces lying on the coarse
  face (harmonic-mean variant as a logged option, default arithmetic). Complex c₁ allowed.
- Transfers: full weighting restriction R (27-point, periodic) and trilinear prolongation P = 8 Rᵀ. Both real.
- Smoother: damped Jacobi, ω = 0.8 (named constant), ν₁ = ν₂ = 2 sweeps (pre and post, identical ⇒ the V-cycle is a
  fixed symmetric — complex-symmetric for complex c — linear operator, so CG/COCG theory holds). Jacobi diagonal of the
  fine level = the existing `jacobi_diag` value; coarse levels: their own 7-point diagonal.
- Coarsest level: 20 damped-Jacobi sweeps (fixed count, no tolerance ⇒ linear).
- The V-cycle has NO inner tolerance: it is a fixed linear map M⁻¹. CG/COCG stop rule, τ_CG = 1e-3, maxit 3000,
  the Richardson correction, the factor order and partial fractions are all unchanged.
- Cost accounting: report CG iterations AND fine-operator-equivalent applications (one V-cycle ≈ (ν₁+ν₂+1)·(8/7) fine
  applications + transfers; measure the wall ratio V-cycle / S_c application on the laptop twin and log it).

**Second arm `+chebpc`: Chebyshev–Jacobi polynomial preconditioner** of fixed degree d (default 4) on the
Jacobi-scaled operator dS⁻¹S_c over [λ_lo, λ_hi]: λ_hi from 10 power iterations ×1.05 at factor build, λ_lo = λ_hi/30 for
the smoother-style bound (named constants). Uses the existing `Kernels.cheb` kernel (`e6_core.py:409-427`) for the
recursion form. **State in DONE that a polynomial preconditioner cuts CG iterations ~d× but NOT the operator applications:
its matvec count still scales like √(Δt/Δt_par); only `+mgpc` can make the work Δt-independent.** Report both counts.
Real factors only for `+chebpc` if the complex spectrum makes the real-interval Chebyshev unsound; then say so and keep
Jacobi on the complex pairs (logged).

`+fftpc` (existing, X1 `x1_run.py:185-301`, constant-coefficient FFT at mean κ) is the comparator arm already wired; its
weakness is κ ∝ T³ varying by orders of magnitude across a heater front. Include it in the laptop table.

### 2.2 Files and functions

- New: `code/item1_heatpc/x3_heatpc.py` — numpy twin (`mg_vcycle_np`, `pcg_np`, `cocg_np`) and JAX implementation
  (`make_mg(er_like, c, dt)` → jit-able `M(r)`, a CG kernel with the same signature as `Kernels.cg`
  `(Pm, c, dt, b, y0, tol, maxit, dS, use_M)` → `(y, its, rel)`), and `install(R31, arm)`.
- Install points (wrapping only, at entry time, token present):
  1. Heat factors: wrap `O.make_mheat_r2` (`E27/code/o1_gpu.py:199`) exactly like `install_fftpc` does
     (`x1_run.py:262-301`): subclass `MHeatR2`, override `_solve` (`o1_gpu.py:233-251`) to call the MG-/Cheb-PCG.
     Counters `n_real/n_cplx/real_its/cplx_its` and `rec` keep their meaning; add `pc_apps`.
  2. Predictor preconditioner (Jacobi-CG of (I − ⅔ΔtL_κ), `E8/code/e8_step.py:133-146`, diag at `:140`): a SEPARATE
     token `+mgpcp` (one change per cell). Not in the first queue unless the heat-factor arm wins.
  3. Split comparator: `E19_split_order/code/e19_gpu.py:326-370` `make_cond_nl.solve` (`kp.cg` at `:337`, Jacobi diag at
     `:336`, SDIRK2 shift γ = 1 − 1/√2, τ = 1e-10 `E26/code/e26_gpu.py:56`). Wrap `make_cond_nl` from the DH runner
     (`E31/code/DH/e31_dh.py`, entries `SPL|<case>|x<M>`) with a new entry suffix `SPL|<case>|x<M>|mgpc` (and `|chebpc`).
     The split's tolerance stays 1e-10; only M changes. Fair comparison = same PC on both sides.
- Runner tokens: add `mgpc`, `chebpc`, `mgpcp` to the allowed set (`e31_run.py:2649-2651`) and an install call next to
  the WINS install. `+mgpc` and `+chebpc` and `+fftpc` are mutually exclusive (assert).

### 2.3 Checks

U1 (laptop, numpy twin). Operators from the real strong-heater state
`E35_robustness_cost_arms/data/exp/cost_step_count_run_stats/states/H1_128/output/state.npy` (128³, κ0 = 0.216, κ = κ0T³
from `setup/case.json`; read γ, R, dx from it). Δt_RK3 of H1_128 from the runner entries
(`E31/results/R/entries/OURS__H1_128__x10__base+e36.json` or the DH entries). For M ∈ {10, 50, 450, 1000, 2600} and each
of the 5 pole shifts (+ the predictor's ⅔ and the split's γ shift): iteration counts and matvec-equivalents of
Jacobi-CG, MG-PCG, Cheb-PCG, FFT-PCG to τ = 1e-3 (and 1e-10 for the split shift) from a random right side AND from a
realistic right side (the heat residual of the state). **Pass criterion for `+mgpc`: iterations grow by ≤ 2× over
M = 10 → 2600 for every shift, while Jacobi grows ≥ 10×.** If MG fails that, diagnose (κ contrast, face averaging,
complex shift) before changing anything; harmonic-mean faces is the first fallback. RAM: 128³ complex vector = 32 MB;
keep < 2 GB (if not, run 64³ by restricting the state and say so).
U2 (twin correctness): the numpy S_c application equals the formula of `_poly_B`/`Lk` (rewrite independently; compare on a
random field to 1e-14 rel); V-cycle symmetry ⟨x, M⁻¹y⟩ = ⟨M⁻¹x, y⟩ (bilinear for complex) to 1e-12.
U3 (GPU self-check entry, queue head): JAX `M(r)` vs numpy twin on a 32³ restriction of the state, rel ≤ 1e-12; JAX
MG-PCG solution vs numpy, rel ≤ 1e-10.
Identity: off = static check (§0.7) + identity cell at queue head. On-path sanity: `+mgpc` heat-factor solutions agree
with Jacobi-CG solutions to the CG tolerance (both reach τ = 1e-3; their difference ≤ ~2τ ‖y‖).

### 2.4 Queue (prepared, not launched)

`code/item1_heatpc/queue_R_x3_heatpc.txt`, lane R. Order: identity cell → GPU self-check → strong heater H1_128 cheap
rungs ×1000, ×2600 (ext) and ×50 (base): base+e36 (recorded, skipped) vs `+mgpc` vs `+chebpc` (`+fftpc` already in the
WINS queues: reuse, do not duplicate) → weak heater Q1a_128 (+lin per D3) and HOT_64 one rung each → the split
comparator `SPL|H1_128|x<M>|mgpc` at the same rungs. Est. GPU-h from the recorded base walls (show the arithmetic).
What it decides: whether the heater cost loss is the preconditioner (heat-block wall share and CG its/solve vs M).

## 3. Item 4 — E1 tolerance sweep on the strong-heater ladder (Builder A)

### 3.1 Math

E1 accepts when ŝ = ρ d_k/(1−ρ) ≤ F·e_est (production F = 0.1; `E15/code/e15_gpu.py:290-296, 302, 325`).
e_est = ‖(7/1440)·Δt·D₄‖ (`E8/code/e8_formulas.py:13, 51-67`); 7/1440 is the x = 0 constant. Factors to run:
**F ∈ {1, 0.3, 0.1, 0.01, 0.001}** on ONE ladder (strong heater H1_128). Mechanism already exists: X1
`install_variant('e1f<F>')` scales ŝ by 0.1/F (`X1/code/x1_run.py:163-177`), wired as WINS tokens `+e1f1`, `+e1f03`
(`E31/code/WINS/wins_arms.py:17,54`; runner `e31_run.py:2600`). The `rel` property (`e15_gpu.py:298-305`) reads the scaled
ŝ, so the item-2 threshold follows automatically.

**Merge, do not duplicate.** `E31/code/queue_R_wins_h1order.txt` (Opus judge, 2026-10-15) already holds F = 0.3 and 1 on
H1_128 at ×1000/1500/2250/2600 (ext) and ×10/20/50 (base); ×90, ×450 recorded at both; F = 0.1 recorded on every rung
(errors 1.58e-6 … 4.49e-4, pair orders ≈ 1.0). Item 4 adds ONLY F = 0.01 (`+e1f001`) and F = 0.001 (`+e1f0001`) on the
SAME rungs and window rules (ext / base), including ×90 and ×450.

Expected interplay that the analysis must separate (record it per step): at small F the other clauses can accept first:
fail-safe `S0_rel1e-6` (g ≤ 1e-6 g₀), `S0_floor_passes`, or `cap_hit` (10 passes ⇒ failure). Per cell report the clause
histogram, passes/step, and the fraction of steps accepted by E1. A rung where < 90 % of steps accept by E1 does not
measure F; say so.

Second piece (cheap, pure math, laptop): **e_est calibration vs x.** For the scalar test u′ = λu + N(t), N a quartic in t,
x = Δtλ: the true local error of one step of the locked step equation from exact history (weights from pe_pfloor,
`o1_design.weights`) divided by the e_est formula's value on the same data, as a function of x ∈ [−2000, 0]
(r(x) = 1 at x = 0 by construction, check that). Also report the homogeneous part P/E − eˣ that e_est cannot see. This
quantifies "mis-scaled on stiff modes".

### 3.2 Files

- `wins_arms.py:17` ARMS and `:54` E1_ARMS: add `"e1f001": "e1f0p01"`, `"e1f0001": "e1f0p001"`; `e31_run.py:2600` WINS_ARMS:
  add the two tokens. Nothing else (X1 already parses `e1f0p01` → 0.01, `x1_run.py:164`). Verify that parse.
- New: `code/item4_e1sweep/x3_eest_calib.py` (numpy), `code/item4_e1sweep/queue_R_x3_e1sweep.txt`,
  `code/item4_e1sweep/order_fit.py` (fits the observed order per F over the ladder from entries; NaN-safe, L016; fits
  pair orders and a least-squares slope; reads the recorded F = 0.1 / 0.3 / 1 cells and the new ones).

### 3.3 Checks

- Token parse unit test (no jax): `split_opts` accepts `+e1f001`, `+e1f0001`, refuses any two E1 tokens together, and
  `install_variant` computes fac 0.01 / 0.001 (call the parse logic on a stub E1Rule class with a fake `shat`).
- Off identity: static (§0.7); identity cell at queue head.
- Calibration script: r(0) = 1 to 1e-12; D₄ formula reproduces Δt⁴N⁽⁴⁾ for a quartic (both the 4-difference and the
  step-1 form, `LOCKED_SCHEME` §3).

### 3.4 Queue

`queue_R_x3_e1sweep.txt`: identity cell → OURS|H1_128|x<M>|{ext,base}+e36+e1f001 and +e1f0001 for the h1order rungs,
cheap first. Est. GPU-h from the recorded F = 0.1 walls × observed passes ratio (state the multiplier and why).
What it decides: whether the heater ladder's observed order (≈ 1 at F = 0.1) is set by the solve tolerance: if the order
rises toward 4 as F → 0.001, the tolerance, not the scheme, sets the order.

## 4. Item 2 — A-stability of P/E (Builder B). Inside the scheme: belongs to locking.

### 4.1 (a) Spectrum of ΔtL on the heater cases

L = exact Jacobian of the heat term at u_n, κ′ included (`e6_core.py:203,208`; `E8/code/e8_scheme.py:157-179`). Its only
nonzero rows are the energy row ⇒ spec(L) = spec(L_EE) ∪ {0}. In the T-form: L_EE w = K_exact(w/D),
K_exact δT = L_κ δT + Σ_a δ⁻_a( κ′(T_f)·(face-interp δT)·G4_a T )/dx_a (the jvp of `H(T) = Lk(kappa_faces(T), T)`,
`e6_core.py:173-174`; note the clamp branch at `:162`). The κ′ term is first-order (advection-like) ⇒ complex eigenvalues.
- Laptop numpy implementation of K_exact (independent rewrite of `H` and its jvp; verify jvp by complex-step or central
  FD to 1e-8 rel on the state).
- States: H1_128 (local, above). Weak heater / hot bump only if a local state exists; else list the gap.
- Δt = M·Δt_RK3 for the H1 ladder M ∈ {10, 50, 450, 1000, 2600}.
- Compute: (i) Ritz values of L_EE by ARPACK (`scipy.sparse.linalg.eigs`, LinearOperator): largest magnitude, largest real
  part, and largest |Im| (shift-free: eigs with which='LI'); ncv ≤ 60 at 128³ (RAM: 60 × 16 MB ≈ 1 GB; else 64³ restriction,
  stated). (ii) The local-symbol bound: per cell, frozen coefficients, angle(k) of −λ(k) = κ|k|²_eff vs κ′|∇T|·|k|; max
  over cells and over resolvable k ∈ [π/(N dx)·2, π/dx]. (iii) For each M: max |P/E(Δtλ)| over the Ritz set, the max angle
  |arg(−Δtλ)|, and whether any Δtλ lies in the region where |P/E| > 1 (the band near the imaginary axis with
  |Δtλ| ≲ 5.3 — see §1).
- Verdict per M: inside the 80° wedge or not, and the decisive number max|R(Δtλ)| (L003: cross-check the Ritz angle against
  the symbol bound).

### 4.2 (b) |P/E(iy)| ≤ 1 as a refit constraint → merged with item 3 (§5).

## 5. Item 3 + 2(b) — ONE constrained refit of E (Builder B)

### 5.1 Math

Family (unchanged): P = trunc₄(E·eˣ) (five Taylor conditions at 0), E(0) = 1, deg E = 5, deg P = 4, numerators by the
polynomial-exact family (E·D_J ≡ 0, J = 0..3) — `E27/code/o1_design.py:289` `poly_exact_set(e)`, poles → E by
`E_from_poles` (`:145`). Free parameters: the 5 poles (1 real + 2 conjugate pairs, as pe_pfloor; also try 5 real / 3 real
+ 1 pair and report).

Problem: min_E sup_{x ∈ (−∞,0]} |P/E(x) − eˣ| subject to
 (C1) poles in the open right half plane (E ≠ 0 on Re z ≤ 0);
 (C2) |P/E(iy)| ≤ 1 for all y ≥ 0 (with C1 and R(∞) = 0 this is A-stability by the maximum principle);
 (C3) the existing set checks of `o1_design` (`sup_summary`, `defects`), the weight values at x = 0
     (29/48, 5/12, −1/48, −1/8) and the runner's prechecks (`e31_run.py:2845-2860` loop over sets) pass.
Method: constrained Remez — exchange on the error alternation set for the 5-parameter problem (expect 6 alternation
points if C2 is inactive), with C2 enforced as a semi-infinite constraint (active-set: add the y of max |R(iy)| as a
constraint, re-solve, iterate; or SLSQP on the reference set with C2 sampled densely on y ∈ [0, 100] plus asymptotics).
Map x ∈ (−∞,0] by x = −s/(1−s) (or tan²), dense re-check on 10⁶ points incl. x down to −10⁷.
Deliverables: three numbers side by side: (A) pe_pfloor 1.4694e-4, (B) Remez without C2, (C) Remez with C2 = THE refit.
Report the alternation pattern of each, A(α) angle, peak |R(iy)|, poles, the D₄/R_m sup values of `sup_summary`, and the
heat-factor implications (pole moduli: smallest |p_j| sets the hardest factor solve).
Is it worth it: the scheme error at stiff x is bounded by sup|R_P| (and sup|R_m| ≤ β·sup|R_P| in this family). State the
predicted gain factor (A)/(C).

### 5.2 Files

- New: `code/item23_refit/x3_remez.py` (numpy/scipy/mpmath, imports `o1_design` read-only), output sets
  `code/item23_refit/sets/pe_x3r.json` (refit with C2) and `pe_x3r0.json` (without C2, diagnostic only), same json schema
  as pe_pfloor (E, P, Wnp1, Wn, Wnm1, Wd, poles, design, order).
- Runner: a token `+x3r` selecting set `pe_x3r` (one change; mirrors `perun`, `e31_run.py:2683`). Set loading reads
  `O.SETS` (`o1_gpu.py:41`): either place the json in `E27/results/O1/sets/` (preferred: one directory of sets; this is
  ADDING a file, not editing) or teach the install a second directory — builder's choice, justify. Add the set to the
  precheck loops (`e31_run.py:2852, 3010`) only behind the token.

### 5.3 Checks

Taylor conditions to 1e-15; weights at 0 exact; `poly_exact_set` residual ≤ 1e-14; C2 on 10⁶ y points (max |R(iy)| ≤ 1 + 1e-12);
the pe_pfloor values of §1 reproduced by the same script before the refit (pipeline check); identity cell + static off check.

### 5.4 Queue

`code/item23_refit/queue_R_x3_refit.txt`: identity cell → one-step and short-ladder cells with `+x3r` on the H1 ladder
(3 rungs) and TGVm_64 ×10 (smooth control). Locking item: prepared, NOT for launch until Sanaa rules (Stage-2 discipline:
one denominator change).

## 6. Item 5 — start defect of the ramp + Taylor start (Builder B)

### 6.1 Math and the hypothesis to test

Ramp (`e31_run.py:283-289`): sizes h_r, h_r, 2h_r, …, Δt/2, h_r = Δt/2^K, K = max(1, ⌈log₂(M/8)⌉) ⇒ h_r ∈ (4, 8]·Δt_RK3
for M > 16 (bounded, NOT ∝ Δt), and h_r = Δt/2 for M ≤ 16. First ramp step uses ts1 history (`e31_run.py:902-913`):
u₋₁ = u₀ − h_r f₀, f₋₁ = f₀ − h_r J f₀ ⇒ N₋₁ = N₀ − h_r Ṅ₀ exactly, so N₋₁ − N(t₀−h_r) = −(h_r²/2) N̈₀ + O(h_r³).
In the step equation this enters through Δt·EW_{n−1}·N_{n−1} ⇒ **predicted start defect after the first ramp step ≈
h_r·W_{n−1}(x)·(h_r²/2)·N̈₀ = (1/96)·h_r³·N̈₀ at x = 0** (W_{n−1}(0) = −1/48), damped by W_{n−1}(x)/W_{n−1}(0) on stiff
modes, then propagated by the later ramp steps. A start defect O(h³) introduced once is O(h³) in the global error ⇒ at fixed
K it would cap the observed order at 3; under the production K(M) rule it is O(Δt_RK3³), Δt-independent, and floors the
error at small M.
Check: measure δ_start(Δt) = ‖u_ramp(t₀+Δt) − u_ref(t₀+Δt)‖ and fit its order in two regimes: (a) fixed K = 1, 2, 3;
(b) the production rule. Compare to the prediction above and to the one-step local error of the regular step
(7/1440 Δt⁵ N⁽⁴⁾ scale). Also run the same with exact history (oracle) to isolate the ts1 contribution.

### 6.2 Problems (laptop, numpy)

(P1) Scalar Prothero–Robinson + nonlinear forcing: u′ = λ(u − g(t)) + g′(t) + εu², x = Δtλ ∈ {0, −1, −10, −100, −2000}.
(P2) 1D periodic nonlinear heat with κ = κ₀T³ and a smooth advective term (N), exact L = heat Jacobian at u_n, the locked step
equation solved to ‖G‖ ≤ 1e-13 (no E1; tight Newton, so only the start is measured), N_cell 64–256.
Reference: the same scheme at Δt/64 with oracle history, or RK4 at tiny h (state which and show it converged: L003).
The step equation must be implemented from `e8_formulas.py` Lhs8/F8 (Horner) with pe_pfloor coefficients — independent
numpy rewrite; check it reproduces the scalar amplification P/E and the cubic-exactness (D_J = 0, J = 0..3) to 1e-13.

### 6.3 Queue (optional, GPU)

If the laptop shows a start-limited regime in the heater's (M, h_r) range: prepare `queue_R_x3_start.txt` with
start-only comparisons using existing tokens (`+oracle` vs default ramp, one interval) at the H1 rungs where the
reference state exists; otherwise state "no GPU run needed" with the reason.

## 7. Lead's review protocol

For each DONE: read the diff and new files; re-run the laptop checks myself; confirm the off-path static identity;
confirm formulas against this spec; check RAM discipline and L016/L017. Then APPROVED (LOG.md) or REVISE.md.
Final: `report/X3_READY.md`, commit (no trailer).

## 8. v1.2 additions (coordinator, 2026-10-15) — binding

8.1 **Laptop JAX.** Sanaa is switching off Smart App Control. Until `u1venv` imports jax, numpy twins + GPU self-check
entries are acceptable. Once it imports, every JAX-dependent off-switch identity check (and the JAX-vs-numpy self-check
on CPU, small sizes, < 2 GB) is re-run locally BEFORE approval; builders record the result in DONE.

8.2 **Item 4: ONE combined queue.** `code/item4_e1sweep/queue_R_x3_e1sweep.txt` = the full content of
`E31/code/queue_R_wins_h1order.txt` (factors 0.3 and 1, same order, same header facts) PLUS the factor-0.01 and
factor-0.001 cells on exactly the same rungs (and ×90, ×450). Identity cell once at the head. Skip-if-done makes the
already-recorded ids harmless. The original judge file is not edited; the header says this queue supersedes it for launch.

8.3 **Item 3 deliverables (Builder B).** Report, each with sup error, alternation pattern, poles, peak |R(iy)|, A(α):
 (A) pe_pfloor; (B) constrained Remez, 5 Taylor conditions, no C2; (C) constrained Remez, 5 Taylor + |P/E(iy)| ≤ 1 = THE
 refit candidate; (D) diagnostic only: 4 Taylor conditions (P/E order 3 at 0), with and without C2 — this shows what the
 fifth Taylor condition costs. **The scheme order is not changed**: (D) is never written as a runner set or queued.
 Beat or confirm the lead's 1.134e-4 for (B).

8.4 **Item 5 direct test (Builder B).** The check measures δ_start (the defect contributed by the ts1 history, isolated as
ramp-with-ts1 minus ramp-with-exact-history at t₀+h_r and at t₀+Δt) against h_r, fits δ_start = C·h_rᵖ, and reports p (expected 3)
and C/N̈₀ against the prediction 1/96 (non-stiff, x → 0), plus the stiff damping factor W_{n−1}(x)/W_{n−1}(0) for x ≠ 0.
Pass = p within 0.1 of 3 and C within 10 % of (1/96)·N̈₀·W_{n−1}(x)/W_{n−1}(0) on the scalar problem; then the same fit on
the 1D heat problem, and the global-error consequence at t₀+Δt.
