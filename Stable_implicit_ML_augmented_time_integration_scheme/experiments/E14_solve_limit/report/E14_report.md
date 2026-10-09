# E14 report — the solve, not the scheme, limits the step

DRAFT (written before the GPU results; the result sections are filled from report/tables.md when the jobs finish).

## Common definitions (used by every entry)

**Scheme under test (the new scheme, implicit slope, no predictor in the answer).** One step solves for u_{n+1}:

E u_{n+1} − Δt EW_{n+1} N(u_{n+1}) − Δt² EW_d Ṅ(u_{n+1}) = P u_n + Δt EW_n N_n + Δt EW_{n−1} N_{n−1} ≡ F,

with x = Δt L, L = the exact heat-conduction Jacobian at u_n (κ = κ₀T³), E(x) = (1 − γx)⁵ (γ = 0.27805…),
P = the degree-4 Taylor polynomial of E eˣ, option-B numerators EW (E11 FULL_REPORT §0.1), N(u) = f(u) − L u and
Ṅ(u) = [f(u + e f(u)) − f(u)]/e − L f(u), e = 1e-7(1 + ‖u‖)/‖f(u)‖.
The residual is G(u) = −E u + Δt EW_{n+1} N(u) + Δt² EW_d Ṅ(u) + F (2 f per residual).

**Solver steps of the base configuration ("step C" for flow cases, the cheap variant with κ′).**
1. Predictor u^P: exact-L SBDF2, (3/2 I − Δt L) u^P = 2u_n − ½u_{n−1} + Δt(2N̄_n − N̄_{n−1}), FGMRES(10) to 1e-3.
2. Chord matrix frozen at u_n: A v = E v − Δt EW_{n+1}(J_n v − L v) − Δt² EW_d (J_n − L) J_n v, J_n v by finite
   differences of f at u_n (2 f per A·v).
3. Preconditioner "6c" (κ′ in the preconditioner, always on): M = five factors (I − γΔt L), each solved by the frozen-κ
   energy-row Jacobi-CG (τ_CG = 1e-3) plus one exact-L Richardson correction.
4. Krylov: GCRO(10) with the Krylov space kept across the passes of one step (reuse item 1), inner tolerance
   τ_in = 3e-3, at most 100 new vectors per pass. Update u^{k+1} = u^k + δ^k, A δ^k = G(u^k), u⁰ = u^P.
5. Stop rule (the user's ruling): accept when ‖G‖ ≤ 1e-6‖G0‖; the floor = min ‖G_k‖ over the passes only, registered
   at the first pass with ‖G_k‖ ≥ 0.9‖G_{k−1}‖; accept at ‖G‖ ≤ 10·floor only if floor ≤ 1e-3‖G0‖; a floor >
   1e-3‖G0‖ fails the step; 10 passes without acceptance fail the step.
Norm: per field RMS over every cell of the periodic box of (x / max|u_n,field|), then RMS over the 5 fields. No mask.

**Reference.** Fine RK3 from the same u_n, at h_RK3 (⌈M⌉ substeps) and at h_RK3/2; the one-step error is measured
against the h_RK3/2 march, and (8/7)‖u_RK3(h) − u_RK3(h/2)‖ is recorded as the reference's own error.

**Tight solve.** The same code (true G, step C) with target ‖G‖ ≤ 1e-9‖G0‖ and a 50-pass cap; it ends early after
8 passes without a 10 % gain ("unreachable"); its answer u_tight is the iterate with the smallest true ‖G‖. It is
run twice at steps 1 and 2 to measure its run-to-run spread.

**Lockstep.** Every arm starts each step from the same history, carried by the tight answer. A failed arm does not end
the cell (one-step diagnostic; declared deviation from "the march ends").

**Cost, two columns.** f-count = n_f + r_W n_fW + r_J n_JVP + r_C n_capture + 0.055 n_L + 0.012 n_Lκ (r = measured time
of one frozen-weight f, one frozen JVP, one weight capture, over t_f, in the same job); wall seconds = measured, warm-up
and diagnostics excluded. RK3 costs 3M f per scheme step.

(Result entries follow.)
