# E28 T6: one-page 128³ cost estimate for the acoustic factor (input to E20's spec)

No runs. Every number is either measured elsewhere (source named) or an assumption (marked **A**). Unit: t_f = wall of
one production f at 128³. Weight set: option B, shifts r₁,₂ = 2.416667 ± 1.469599 i.

## Inputs

| quantity | value | source |
|---|---|---|
| w_S = wall(one complex scalar S matvec) / wall(f) | **0.04** (bracket 0.025–0.10) | T4 LOG 2026-10-09. Measured with a JIT S against the real JAX-Fluids f at 32³; 0.025 at 16³; the 0.10 upper end comes from the numpy toy. Laptop CPU, not GPU. |
| elimination right side + back-substitution, per shifted solve | 3.5 × S | T4 LOG |
| S matvecs per shift, F1, tolerance 1e-3, step right side G0 (COCG + Jacobi) | at rest (wave, r_h 30), CFL 1 / 2 / 4 / 8 / 16: 1 / 2 / 2 / 6 / 8 | T4 results/T4/iters_*.jsonl (snapshot 16:10; T4 still running) |
| same, F1, Mach 0.3 spot, r_h 30 | 2 / 2 / 4 / 10 / 21 | T4, same snapshot |
| same, random right side | 3 / – / 8 / – / 26–29 | E18 §3 (COCG column; E18's GMRES column is void, see LOG) |
| S matvecs per shift, F2, Mach 0.3 spot (GMRES + nested P⁻¹) | CFL 1 / 2 / 4 / 8 / 16: 3 / 4 / 7 / 16 / 27, plus about one P⁻¹ per S | T4, same snapshot |
| heat-only preconditioner 6c, per vector | 1.5–2.2 t_f | E10 lever 6, 128³ ORCD (weak heater 20× / 40×, strong heater 90×) |
| one chord product (FD), per inner iteration | ≈ 2.75 t_f | E10 lever 6: 25.6 t_f for 3 passes × (2.1 + 1) products |
| one exact heat-Jacobian application X v | 0.10–0.20 t_f | **A** (energy-row stencil only; a fraction of f) |
| one B v = Δt L_ac v (3D) | ≈ 1 × S | **A** (same D6 count as S) |
| F2 in 3D: cost of one reduced-operator application | ≈ 1 S + 4 scalar advection-shift inverses (3 momentum components + energy) at ≈ 2 S each ⇒ ≈ 9 S | **A**: 1D structure from T6; the 3D derivation is OPEN |

## Per application of M⁻¹ (in t_f)

μ⁻¹ cost = Σ over the shifts of (n_S + 3.5) · w_S.

**Rule note.** For real B and real q, T6 verified μ(B)⁻¹q = Im[(B − r₁)⁻¹q] / (a₂ Im r₁) to 8.7e-17. That is ONE shifted
solve per application, and it halves the column below. It is a ruling item: COMMON_RULES 6 says "two eliminations".

| form | CFL 1 | CFL 4 | CFL 8 | CFL 16 |
|---|---|---|---|---|
| heat-only 6c | 1.5–2.2 | 1.5–2.2 | 1.5–2.2 | 1.5–2.2 |
| μ⁻¹ part of F1 at rest, two solves (w_S 0.04) | 0.36 | 0.44 | 0.76 | 0.92 |
| μ⁻¹ part of F1, Mach 0.3 | 0.44 | 0.60 | 1.08 | 1.96 |
| **F1 total** (6c + μ⁻¹) | 1.9–2.6 | 1.9–2.8 | 2.3–3.3 | 2.4–4.2 |
| μ⁻¹ part of F2, Mach 0.3 (≈ 9 S per reduced matvec, **A**) | 2.4 | 5.3 | 11.8 | 19.7 |
| **F2 total** | 3.9–4.6 | 6.8–7.5 | 13.3–14.0 | 21.2–21.9 |
| A_lin matvec (12 X + 2 B) | 1.3–2.5 | 1.3–2.5 | 1.3–2.5 | 1.3–2.5 |
| **F3(k), base F1** = k × (A_lin + F1) | k × 3.2–5.1 | k × 3.2–5.3 | k × 3.6–5.8 | k × 3.7–6.7 |
| **F3(k), base F2** = k × (A_lin + F2) | k × 5.2–7.1 | k × 8.1–10.0 | k × 14.6–16.5 | k × 22.5–24.4 |

For comparison, one f = 1 and one chord product ≈ 2.75. Ratios to heat-only:
- F1: ≈ 1.2–2.3× heat-only. The top of that range is Mach 0.3 at CFL 16; at rest it is ≤ 1.6×. T1's target is ≤ 2×.
  With the one-solve form it is ≈ 1.1–1.65×.
- F2 in 3D: ≈ 1.8× at CFL 1, rising to ≈ 10–14× at CFL 16. This is driven entirely by the placeholder 9 S per reduced
  matvec for the nested advection-shift inverses. If those inverses cost ≈ 1 S each, F2 ≈ 1.3–5×.
- F3(k = 2), base F1: ≈ 2.9–9×.

## Per production step

cost/step ≈ n_pass · [(n_in + 1) · c_A + n_in · c_M], with c_A ≈ 2.75 t_f per chord product (E10) and c_M from the table.

Illustration at CFL 8 at rest, F1, n_pass = 3 (E10 typical), n_in = 10 (**A**: T1's target "flat to CFL 8"):
- cost/step ≈ 3 · (11 · 2.75 + 10 · 2.8) ≈ 175 t_f.
- The same step with heat-only (n_in → cap 100, indefinite) does not converge.
- The ratio that matters is therefore n_in(F) · c_M(F), not c_M alone.
- Break-even of F3(k) against F1: F3(k) pays only if it divides n_in by more than (A_lin + F1)·k / F1.
  With A_lin = 1.3–2.5 and F1 = 2.3–3.3 at CFL 8, that factor is ≈ (1.4–2.1) k: k = 1 needs n_in ÷ ≈ 1.5–2, and
  k = 2 needs n_in ÷ ≈ 3–4. T1 measures n_in.

## Memory at 128³ (one 5-field float64 vector = 84 MB; one complex scalar field = 33.5 MB)

| item | storage |
|---|---|
| GCRO(10): 11 Arnoldi + 10 kept (U, C) pairs | ≈ 31 vectors ≈ 2.6 GB (E10 cap at 10 GB = 59 pairs) |
| F1 factor: α, β, η, w (+ the Jacobi diagonal per shift) | 4–6 scalar fields ≈ 0.1 GB |
| F1 shifted solve, COCG: x, r, p, q, z (complex), per shift; reused across shifts | ≈ 0.17 GB |
| F2 shifted solve, GMRES(30) complex scalar | ≈ 1.1 GB (or GMRES(10) ≈ 0.4 GB) + P workspace |
| F3(k ≤ 3): V and Z of the k-step GMRES (full vectors) | 2(k + 1) × 84 MB ≤ 0.7 GB |
| heat-only 6c (CG work vectors, energy row) | ≈ 0.1 GB |

Total extra over heat-only: F1 ≈ 0.3 GB, F2 ≈ 1.5 GB, F3 ≈ 1 GB, next to GCRO's 2.6 GB. Memory is not binding at 128³
on a 40–80 GB GPU.

## Assumptions and open items (for E20)

1. **w_S** is a laptop-CPU JIT ratio. A GPU ratio at 128³ has not been measured; stencil-only S tends to be relatively
   cheaper on a GPU than the WENO/HLLC f. 0.04 is used, with the 0.025–0.10 bracket propagated.
2. **F2 in 3D is not derived.** In 1D, F2 is a Schur complement with one nested scalar advection-shift inverse (T6,
   verified 5.5e-15). In 3D the momentum is a vector with its own advection terms. The 9-S figure is a placeholder.
   The F2 rows above are the least certain numbers on this page.
3. The X-application cost (0.1–0.2 t_f) is assumed. E10 counts exact-L applications but does not time them separately.
4. The iteration counts are from T4's 1D states, at tolerance 1e-3, on step right sides, snapshot 16:10. 3D counts
   (T5) can differ.
5. The one-solve form halves every μ⁻¹ entry. The ruling is needed before E20 fixes the cost line.
6. F3 is costed as ruled (spec amendment 2026-10-09): A_lin with the ADIABATIC B. Footnote: the heat-consistent B costs the same per matvec (same operator counts) but holds a lower min Re (T0 section 4), so it needs more iterations.
