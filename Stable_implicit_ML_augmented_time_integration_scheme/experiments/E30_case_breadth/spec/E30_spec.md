# E30 — case breadth for the provisional base (weekend lane R1)

Written 2026-10-10 13:45 EDT by lane R1, before any run. Orders: `E11_overnight_autonomy/report/WEEKEND_ORDERS_20261009.md`
(PHASE 2). The goal is the cheapest, most stable (largest Δt) high-order scheme that runs on as many cases as possible.
This study takes the coordinator's provisional base onto cases it has not seen yet and records where it runs, how far
the step can grow, what it costs at equal error, and where it breaks and why.

## Scheme under test (the provisional base, no change)
- The step: E u_{n+1} − Δt (EW_{n+1}) N_{n+1} − Δt² (EW_d) Ṅ_{n+1} = P u_n + Δt (EW_n) N_n + Δt (EW_{n−1}) N_{n−1},
  with x = Δt L, L = the exact heat Jacobian at u_n (κ' included), N = f − L u.
- Weights: the polynomial-exact set with the P-floor denominator (E = 2 complex pole pairs + 1 real pole; the step is
  exact on every cubic-in-time solution; x → 0 values 29/48, 5/12, −1/48, −1/8). File `E27 results/O1/sets/pe_pfloor.json`.
- Heat preconditioner: the 6c factors in TEMPERATURE form (dE = M⁻¹(r_E − e_T) + e_T, e_T = u·δm − ½|u|²δρ + c_v T δρ at
  u_n). Real pole: one 6c factor solve. Complex pair: one complex 6c solve (partial fractions).
- Newton–Krylov: chord at u_n, FD slope (ε = 1e-7(1+|u|)/|f|), exact-L SBDF2 predictor, GCRO(10) reuse item 1,
  τ_in 3e-3, caps 10 passes / 100 inner iterations.
- Stop rule: E1 + guard ‖G_k‖ ≤ c‖G⁰‖ + ruled fail-safe (accept at 1e-6‖G0‖; at 10·floor only when floor ≤ 1e-3‖G0‖),
  WITH the floor band (one rescue pass at τ_in/10 for 1e-3 < floor ≤ 2e-3‖G0‖; it counts towards the pass cap).
  stall2 + divergence guard replaces this only after lane O2 marks it adopted in WEEKEND_ORDERS. It is not adopted at
  13:45 on 10-10.
- Start: RK3 at h_RK3 over the first interval (⌈M⌉ substeps), then the scheme's own steps.
- f: JAX-Fluids HLLC with LINEAR (upwind-5) reconstruction weights d = (1/10, 6/10, 3/10), positivity limiters ON, viscous
  and heat terms on. Every method below uses this same f.
- Code path: E27's gate driver functions (`o1_gate.run_new_gate`: install the weight set + T-form wrapper, then E26's cell
  code `e26_gpu.run_new`), imported read-only. E30 adds the case definitions only.

## Per-family configuration (declared choices)
- Smooth flows (Kelvin–Helmholtz, Taylor–Green-like, slab): the Taylor–Green configuration (E26 arm `gt`: chord frozen
  at u_n, guard c = 1e-3).
- Cases with shocks (the blast, the shocked cloud): the ruled blast configuration (E25 `gb` = E15 arm b: chord rebuilt
  at every pass, guard c = 1e-2, provisional per E25 ruling 2). On the shocked cloud this is a declared extension of the
  blast family to the second shock case.

## Cases (all 64³, unit periodic box, Δx = 1/64; stored, verified states; h_RK3 = JAX-Fluids' RK3 step at CFL 0.5 on the
## most restrictive of the acoustic, viscous and heat limits, read from the state file and asserted)
| case | state | t₀ | h_RK3 | binding limit (acoustic / viscous / heat step) | config |
|---|---|---|---|---|---|
| blast (E25), shocked, Mach 1.2 max | B2_64 | 0.502068 | 4.3337e-3 | heat (6.78e-3 / 3.10 / 4.33e-3) | blast |
| shocked cloud (Mach-2 shock through cold dense blobs, P3 BLOBS_SHOCK cold, κ0 2.5e-2), state at the largest Mach | BLOBcm_64 | 0.150037 | 1.4733e-4 | heat (1.48e-3 / 21.5 / 1.47e-4) | blast |
| Kelvin–Helmholtz (P3 KH, ΔU = 1, κ0 3e-3), state at the lowest stiffness ratio | KHr_64 | 1.600356 | 3.8346e-4 | heat (1.60e-3 / 11.0 / 3.83e-4) | smooth |
| (d) further P3 states, in order: Taylor–Green P3 at the largest Mach (TGVm_64), slab with pressure (SLABprm_64), KH at the largest Mach (KHm_64), cloud at the lowest stiffness ratio (BLOBcr_64) | | | | | per family |
Window: K = 400 h_RK3 for every case (E26 uses this window for Taylor–Green). Error checkpoints: every 10 h_RK3, the
start-interval ends, and the window end.

## Runs per case (one fresh python process per entry; restartable chain)
1. REF: RK3 at h_RK3/4 from u(t₀) over the window. The states at the checkpoints are saved (the reference).
2. NEW (ours) at Δt = M h_RK3, M ∈ {1, 2, 5, 10, 20, 50, 100}: error at every checkpoint, raw f and wall split into the
   start interval and the scheme steps, the clauses fired, guard refusals and band rescues. Failed steps and non-finite
   values are results.
3. RK3 at h_RK3 (the method's own step). Its error, raw f and wall come from the same checkpoints.
4. RK3 at h_RK3/2. This checks the reference: RK3's observed order on the case, and the reference error ≈ e(h/2)/(2^p − 1).
5. The corrected split (Strang: conduction Δt/2 by SDIRK2 with κ re-evaluated at every stage; RK3 on f − f_heat at
   acoustic CFL 0.9; conduction Δt/2) on the same ladder, plus its own largest stable step.

## What each run checks (criteria fixed now)
- Runs at M: the march completes the window with no failed guarded step and finite values. The largest passing M is
  the case's ceiling on this ladder. If a rung fails between two passing rungs, the ceiling is the lowest failing rung,
  and that failure gets the full diagnosis.
- Order: the pair order log(e_{M2}/e_{M1})/log(M2/M1) at the common window end, for consecutive passing rungs. It is
  "measurable" only where the error is above the reference error estimate by ≥ 10× and both cells completed. The shock
  cases are expected to be order ≈ 1 for every method (limiters, shock); this is recorded, not gated.
- Cost at equal error: E27's module `code/o1_cost_equal.py`, unmodified (imported; its paths point at E30's results).
  It uses the three accountings (as run / scheme steps only / start amortised over 10 windows), raw f and wall, versus
  RK3 at h_RK3 and the corrected split.
- Consistency checks before any verdict: the RK3-at-h error vs the h/2 error at RK3's observed order (reference quality);
  f totals = start + steps; ours at M = 1 vs RK3 at h_RK3 (same step: errors of the same magnitude); the split's
  subdivision counts vs its own maximum step.

## Breakage protocol
Numerics/artifact triage first: the step record (clause, passes, ‖G‖/‖G0‖ history, guard refusals, band, inner cap hits,
limiter-active faces where recorded), boundary values (min ρ, p, T), then non-finite → bug vs blow-up (does RK3 at the
same Δt survive? does the split?). One change per diagnostic arm. Local fixes (case setup, start, limiter interaction)
are made here. Stop-rule/solver issues go to O2, cost issues to C1, through `E27_order4_recovery/report/R1_findings.md`.
For the shock cases, "does not run / needs X" with evidence is a valid result.

## Infrastructure
- ORCD only through `E27 code/orcd_call.sh` (a deploy by sha-checked payload over the same socket; refuses on ORCD_DOWN).
- GPU: partition mit_preemptable, `--gres=gpu:l40s:1` (pinned for wall comparability), at most 2 chains at once
  (coordinator 2026-10-10 ~13:42). Preemption requeues the job: entries are atomic per process, skip-if-done, with an
  attempts counter (cap 4) and E15's in-march checkpoint at the time guard. Every chain job checks that JAX sees a GPU
  before any entry and refuses to record otherwise. The partition, node, job id and GPU name go into every record.
- float64 asserted; no positivity clipping; XLA deterministic ops on for every entry.
- Results: ORCD `experiments/E30_case_breadth/results` → `/orcd/pool/005/sanaamz/E30/results`. Our cells are in
  `results/OURS/entries`, the comparators in `results/GATE/e26_comparators/entries`; this is the layout `o1_cost_equal.py` reads.
  References are in `/orcd/pool/005/sanaamz/E30/ref`.
