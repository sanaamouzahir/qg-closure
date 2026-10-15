# DONE item 1: heat-factor preconditioner with Δt-independent iteration counts (Builder A, spec v1.2 §2)

## Verdict
- `+mgpc` makes the CG/COCG iteration count Δt-independent on the real strong-heater state (128³, κ contrast 2.6e9).
  - Heat factors and the predictor shift: 2 to 5 iterations from M = 10 to 2600, and still 4 to 5 at M = 10⁴ and 10⁵.
  - Split shift at τ = 1e-10: 5 to 13 iterations over the same range.
  - Jacobi on the same cells: 4 to 82 iterations (heat factors), 11 to 128 (split).
  - consistency check: the saturation runs at M = 10⁴ and 10⁵ (`out/u1_128_sat.log`) show the counts are flat
    (4 to 5, 12 to 13). The 2.5× "growth" comes from the floor of 2 iterations at M = 10, where the factor is nearly
    the mass matrix. It is not drift with Δt.
- The spec criterion, read literally, fails for MG: growth ≤ 2.5×, against "≤ 2×". The Jacobi side fails too: Jacobi
  grows 6× to 18×, not ≥ 10× on every shift.
  - The MG overshoot is 2 → 5 iterations (p1, heat rhs) and 5 → 12 (split, heat rhs). From M = 450 to 2600 the growth
    is 1.2× to 1.25×.
  - Diagnosis per §2.3, before any change (`out/u1_128_diag.log`, M = 10 and 2600 on the two worst cells):
    harmonic-mean faces gave identical counts (5 and 12), and so did an exact coarsest solve. Coarsening and the coarse
    solve are not the cause. Nothing was changed.
- Work actually saved, M = 2600, heat rhs: operator-equivalent applications MG/Jacobi = 0.34 to 0.61. Laptop wall
  MG/Jacobi = 0.23 to 0.50.
  - At M ≤ 450 MG costs about the same as Jacobi or more: op ratio 0.56 to 1.11. One V-cycle costs 4.6 S4
    applications (cost model). The measured laptop wall ratio V-cycle/S4 is 5.05.
  - So the expected heater gain is bounded by about 2× to 3× on the heat block, and only on the high rungs.
- `+chebpc` cuts iterations about 4× to 5× at M = 2600 (and less below) but not applications. At M = 2600 its op count is 0.98× to 1.20× of
  Jacobi's, so it is never cheaper. This is the spec's predicted outcome: a polynomial preconditioner's matvec count
  still scales like √(Δt/Δt_par).
- `+fftpc` (numpy twin of X1) still grows 4× to 14× on the heaters, as recorded on GPU.

## Deviations from spec v1.2 (each with evidence; the lead decides)
1. **Fine-level operator: MG_FINE_OP = "S2"** (the symmetric 2nd-order surrogate on every level), not the true S4.
   - The production K4 = Lk(kf,·) is NOT symmetric for variable κ: measured asymmetry 5.2e-3 at 128³ and 1.9e-3 at 32³.
   - A V-cycle that smooths with S4 is therefore not a symmetric operator: measured 2.3e-6 to 8.1e-4 at 128³ (U2), and
     up to 4.8e-3 as a dense matrix at 16³. That fails U2's 1e-12 and the "fixed symmetric" requirement.
   - With S2 the V-cycle is symmetric to ≤ 1.1e-15 and SPD: λ_min(M) = 0.435 > 0 at all 9 real cells, dense 16³.
   - Iteration counts are the same either way (`mg` vs `mgS4` columns of `out/u1_128.md`).
   - "S4" stays available as a named option.
2. **Chebyshev upper bound: CHEB_BOUND = "gershgorin"**, not 10 power iterations × 1.05.
   - Measured at 32³: 10 power iterations from a fixed start give λ_hi = 1.24, against 2.06 after 300 iterations
     (M = 2600).
   - The underestimate makes the polynomial preconditioner indefinite. Result: 3000 iterations with no convergence, and
     5× Jacobi's count on the real shifts (first 32³ run, before the fix).
   - The Gershgorin bound 1 + (29/27)·|c₁Δt dK|/|dS| is guaranteed and costs no matvecs. The power option remains.
3. **Chebyshev on complex pairs: Jacobi kept** (CHEB_COMPLEX = "jacobi", logged per solve). The spec allows this. At
   32³ the real-interval Chebyshev hit maxit 3000 on p₁ = 1.11 + 5.14i at M = 450, 1000 and 2600.
4. **Level operator formula.** Spec §2.1 writes K applied to (D_ℓ y). The code (`_poly_B` with w = D y, then
   K(acc/D)) applies K to y, so S y = c₀ D y + c₁ Δt K y. The levels follow the code. The twin equals `_poly_B`/`Lk` to
   1.5e-16 (U2).
5. **GPU self-check on the full grid, run in-process in EVERY X3 cell**, not one 32³ entry.
   - The production K closure captures the fine dx, so a restricted grid cannot use the production operator.
   - Each cell compares JAX against the numpy twin on its own state before its first step. Any failure raises, so no
     X3 cell runs past a failed check.
   - The two SMOKE cells at the queue head are the recorded self-check entries.

## What was built (all new code: `code/item1_heatpc/x3_heatpc.py`, 675 lines)
- Named constants at lines 38-51, logged into the entry through `constants()`.
- Operators: `K4` :66 (independent rewrite of Lk), `K4diag` :76, `K2` :84, `K2diag` :93, `S4_np` :100,
  `jacobi_diag_np` :106.
- Transfers: `restrict1` :119 (1,3,3,1)/8 per axis, which is the 27-point full weighting; `prolong1` :125
  (trilinear); P = 8 Rᵀ is verified.
- Levels: `coarsen_cell` :146 (8-cell mean), `coarsen_face` :151 (4 coincident fine faces, arith or harm),
  `build_levels` :162 (N → 8).
- V-cycle: `mg_setup` :197, `vcycle` :214 (damped Jacobi ω = 0.8, ν = 2 pre and 2 post, 20 coarsest sweeps, no
  inner products), `vcycle_cost` :238.
- Chebyshev: `cheb_hi` :257 (power iteration), `cheb_hi_gershgorin` :270, `cheb_apply` :280 (Saad Alg. 12.1 on
  dS⁻¹S).
- numpy twins: `pcg_np` / `cocg_np` :299 (the `Kernels.cg` loop with a general M), `mg_vcycle_np` :330, `fft_pc_np`
  :339 (the X1 fftpc).
- JAX: `jax_kernels` :370 gives jitted `mg_cg`, `cheb_cg` (signature of `Kernels.cg`), `mg_apply`, `cheb_bounds` and
  `cheb_cg_lh`. The fine operator is the production `_poly_B`. Levels are built from Pm = (kf, D) inside the kernel.
- `KernProxy` :448 and `_swap_kern` :467 give a scoped drop-in for `kern_picard`, used by the predictor and the split.
- `split_opts` :484 makes +mgpc, +chebpc and +fftpc mutually exclusive. `self_check` :503 is the U3 check.
- `install` :557 wraps `O.make_mheat_r2` (subclass, `_solve` override, same counters plus `pc_apps`) and
  `e8_step.pred_exactL_pc` (+mgpcp).
- `install_split` :647 wraps `Y19.make_cond_nl` for the DH runner.
- Runner edits (token lines only):
  - `E31/code/e31_run.py:2601` X3_ARMS; `:2649-2653` split-off, import only when the token is present; `:2777-2785`
    install after WINS and before install_set; `:2849-2850` row["x3"].
  - `E31/code/DH/e31_dh.py:871-875` (SPL|…|mgpc/chebpc install) and `:903-904` (row["x3"]).
  - These e31_run.py lines were committed with item 4 (9a891bb4). They are inert without a token.

## Checks (from `code/item1_heatpc/`; outputs in `out/`)
- **U2, twin correctness at 128³** (`python check_item1.py u2 --grid 128`, `out/u2_128.json`):
  - S4 twin vs production `_poly_B`+`Lk` (ast-extracted source): ≤ 1.5e-16 for the 5 shifts, real and complex.
  - jacobi_diag, Lk and diagK twins: 0.0.
  - R = Pᵀ/8: 0.0. P and R exact on constants.
  - V-cycle (S2) symmetry, bilinear for complex: ≤ 1.1e-15. S4 fine level: up to 8.1e-4 (deviation 1).
  - consistency check: K2 asymmetry is 6.5e-15 (round-off) where K4's is 5.2e-3. The symmetry results follow the
    operator, not the code path.
- **SPD** (`python check_item1.py spd --grid 16`, dense V-cycle, 3 levels, `out/spd_16.json`):
  - S2: symmetric ≤ 2.6e-17, λ_min = 0.43520 to 0.43520 > 0, λ_max 10.9 to 18.5 → SPD on all 9 real cells
    (M ∈ {10, 450, 2600}, shifts r, 2/3, γ).
  - S4: not symmetric (2.3e-5 to 4.8e-3).
  - consistency check: min Re eig(M) equals λ_min(sym part) to 1e-14.
- **U1 at 128³, real state** (`python check_item1.py u1 --grid 128`; tables `out/u1_128.md`, json `out/u1_128.json`):
  - Iterations and op-equivalents for Jacobi, mg, mgS4, cheb and fft. Shifts r, p₁, p₂, ⅔ and γ; M ∈ {10, 50, 450,
    1000, 2600}; random rhs and the state's heat term as rhs.
  - Plus the diagnosis run (`out/u1_128_diag.log`) and the saturation run (`out/u1_128_sat.log`).
  - Agreement with Jacobi-CG: rel diff ≤ 4.5e-3 at τ = 1e-3, i.e. within the cond × τ envelope of both solves. At the
    split's τ = 1e-10 it is ≤ 4.5e-10.
  - consistency check: true residuals ‖b − S y‖/‖b‖ ≤ τ on every converged row (the `true_rel` field), independent of
    the CG recursion.
- **JAX path, laptop CPU, spec 8.1** (`u1venv python test_jax_local.py 32` and `64`; `out/jax_local_{32,64}.json`):
  - Real jit/lax, production Lk/_poly_B text in jnp. mg_apply vs numpy ≤ 8.5e-17.
  - MG-PCG and Cheb-PCG solutions vs numpy ≤ 2.4e-16, with equal iteration counts, at M = 10, 450 and 2600, real and
    complex.
  - The KernProxy split-shift solve matches to 1.6e-16 and the swap leaves the dict unchanged.
  - **PASS.**
- **Mock structural test** (`python test_jaxpath_mock.py`): PASS. It covers token exclusivity and the proxy swap.
- **Off identity, static** (`python check_off_static.py`): PASS on 13 ids.
  - Without a token, x3_heatpc and jax are not imported, and `O.make_mheat_r2`, `O.install_set`, `F.E1Rule(.shat)`
    and `Y19.make_cond_nl` are unchanged (`is`).
  - With +mgpc, +chebpc or +mgpcp, x3_heatpc is imported and parsing reaches setup. +mgpc+chebpc and +mgpc+fftpc are
    refused. SPL without a token is unchanged.
  - All 13 item-1 queue ids reach the setup stub through the real run_entry parse path.
  - `py_compile` passes on every touched file.
  - The runner-level CPU identity (idS harness) is run by the lead after all runner edits land, per the lead's
    notice. The GPU identity cell n31 is at the queue head.

## Queues (prepared, NOT launched)
- `queue_R_x3_heatpc.txt` (lane R, 13 ids), in this order:
  - identity `SMOKE|TGVm_64|x10|n31`;
  - self-check smokes `SMOKE|H1_128|x1000|n2+e36+{mgpc,chebpc}`;
  - H1 ×1000/×2600 (ext) and ×50 (base) for both arms;
  - `Q1a_128|x400|ext+e36+lin` and `HOT_64|x1000|base+e36` for both arms.
  - Est. ~1.1 GPU-h: recorded base walls × 1.5, arithmetic in the header.
- `queue_DH_x3_split.txt`: 4 lines to append to `DH/extra_queue.txt`: `SPL|H1_128|x{1000,1500,50}|mgpc` and
  `x1000|chebpc`. ×2600 is not on the split ladder (×2250 nonphysical, ×3000 beyond the split maximum). Est. 0.17 GPU-h.
- `+mgpcp` (predictor) is wired and tested on the laptop but is not queued, per spec, unless the heat-factor arm wins.
