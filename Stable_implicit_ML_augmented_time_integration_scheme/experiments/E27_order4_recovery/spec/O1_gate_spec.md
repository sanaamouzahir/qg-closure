# E27 lane O1 — gate addendum (written before the gate runs, 2026-10-09 ~21:00 EDT)

Adopted set: **pe_run** (results/O1/sets/pe_run.json) — the polynomial-exact numerators with the running denominator
E = (1 − γx)^5 and the running P; production preconditioner (5 real 6c factors) unchanged. Reason: order 3.64 on the
A4 cell (1.42e-10 / 1.78e-9 at 10× / 20×), within noise of pe_r2 (3.62), pe_pfloor and r2_4443 (3.60), at production
cost (coordinator rule 4: pick the cheaper of sets within noise).
Laptop checks before the gate (coordinator items 1–2): ρ ≤ 1 on the option-B map to z_L = −2000 and on the imaginary
z_N axis to |z_N| = 1000 (max over z_L < 0: 0.9901 at z_L = −0.01, z_N = 0.5i, the physical root; per-z_L maxima in
results/O1/design/stability_per_zL.json); scalar Prothero–Robinson ladders 2–600 (results/O1/design/pr_scalar_pe_run.md).

## Cells (code/o1_gate.py; E26 cell code unpaused, ONE change = the weight set; floor band ON via the E25 guard copy)
| case | cells | window | comparators (E26, existing) |
|---|---|---|---|
| Taylor–Green 128³ (1/128), arm gt | ladder 2, 5, 10, 20, 40, 80, 120, 150 × h_RK3 (h = 1.0200e-4); answer checks 10×, 40× | 400 h | E17 RK3 h/4 reference; RK3 at h; corrected split ladder + own max |
| Taylor–Green 64³ (1/64), arm gt | 20 × h_RK3 (h = 4.0802e-4) | 200 h | own reference |
| strong heater 128³ (1/128), arm g (items 1+3+5, τ_in 3e-2) | ladder 10, 20, 50, 90, 450, 1000 × h_RK3 (h = 2.8021e-6); answer checks 90×, 450× | 9000 h | own reference, RK3, split |
| weak heater 128³ (1/128), arm g | ladder 10, 20, 50, 90, 100, 300, 400 × h_RK3 (h = 2.3097e-5); answer checks 20×, 90× | 2700 h | own reference, RK3, split |
| hot bump 64³, arm ii5g (u0 = u_n, items 1+3+5, guard 1e-3) | 50, 100, 200, 500, 1000, 3000 Δt_cond, 30 steps | — | own reference |
Determinism: strong heater 1000 h, 2 steps, 4 fresh processes (2 with `--xla_gpu_deterministic_ops=true`, 2 without):
the flagged pair must agree bitwise in every step's G0, G/G0, passes, inner iterations and error. All answer checks and
ladder cells run with the flag on.

## Read-out → GATE_STATUS.md
PASS needs: order ≥ 3.5 from the ladders (pairs from 10× up on Taylor–Green; on the heaters from the lowest rungs above
the solver floor), no failed guarded step up to each case's ceiling (strong heater 450 h; weak heater 400 h; record
1000 h / 3000 Δt_cond as stretch), answer checks passing at both cells per case (deterministic flag verified), and the
cost-at-target-error table vs RK3 and the corrected split (E26 entries). Per cell: Δt, error, order, raw f calls,
wall s, stop clauses, band fires.
