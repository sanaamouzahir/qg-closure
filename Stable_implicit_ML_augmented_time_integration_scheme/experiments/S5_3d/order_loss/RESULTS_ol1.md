# Job 28022370 (order-loss diagnostics): results and the reconciled H3 reading (5 Nov 2026)

Data: run_ol1 on ORCD, fetched (md, json, log; 240 KB) to the laptop main tree experiments/S5_3d/order_loss/run_ol1/.
Pre-registered verdicts (md/ORDER_LOSS.md): H1 excluded, H2 excluded (f pure, limiters never active), H3 STOP,
H4 inconclusive (f(u(t)) has kinks), H5 inconclusive (KH not, TGV mixed).

## Per-Δt errors, scheme norm, window [c0+16, c0+48] (32 h_RK3), exact history, own RK3 h/32 reference

| case, flux | Δt/h 1 | 2 | 4 | 8 | pair orders 1→2, 2→4, 4→8 |
|---|---|---|---|---|---|
| KH stock, formula | 1.01e-9 | 4.01e-9 | 1.55e-8 | 6.58e-8 | 1.99, 1.95, 2.09 |
| KH stock, member | 7.46e-10 | 2.85e-9 | 1.06e-8 | 4.24e-8 | 1.94, 1.90, 1.99 |
| KH smooth, formula | 5.4e-12 | 1.39e-11 | 4.86e-10 | 2.00e-8 | (floor), 5.12, 5.36 |
| KH smooth, member | 5.9e-12 | 7.62e-11 | 1.17e-9 | 1.88e-8 | (floor), 3.94, 4.00 |
| TGV stock, formula | 1.29e-11 | 5.98e-11 | 3.39e-10 | 1.40e-9 | 2.21, 2.50, 2.04 |
| TGV stock, member | 1.38e-11 | 8.45e-11 | 4.31e-10 | 1.90e-9 | 2.61, 2.35, 2.14 |
| TGV smooth, formula | 2.0e-12 | 7.6e-13 | 3.00e-11 | 1.94e-9 | (floor), (floor), 6.01 |
| TGV smooth, member | 8.8e-12 | 5.7e-12 | 6.90e-11 | 1.11e-9 | (floor), 3.60, 4.01 |

RK3 control (Δt/h 0.5, 1, 2): KH stock 7.9e-11, 4.4e-10, 3.1e-9 (2.47, 2.84); KH smooth 3.5e-10, 2.9e-9, 2.4e-8 (3.03,
3.05); TGV stock 3.8e-12, 2.8e-11, 2.3e-10 (2.87, 3.04); TGV smooth 2.8e-11, 2.3e-10, 1.9e-9 (3.02, 3.03).
Harness: reference self-error ≤ 3e-14; in-job stock reference vs the stored h/4 files 3e-13 - 6e-12 (KH), ≤ 6e-13
(TGV); floor control at Δt/h 1 (1000× tighter stops) changes the error by 0.03 % (KH stock) - 4 % (KH smooth).

## The failed consistency checks, one by one
1. KH RK3 stock 2.65 vs smooth 3.04: REAL, but not a contradiction. The production flux bends RK3 too at its smallest
   Δt (pair 2.47 at 0.5→1); the check assumed RK3 is immune to the kinks. Too strict.
2. Local vs global slope gaps: NOT data errors. (a) The smooth-flux local steps start AT c0, where the flux was just
   switched on (f changes by 17 % KH, 31 % TGV): a switch-on transient, while the global window starts 16 h later.
   (b) Several local errors at Δt/h 1-2 sit at the ~1e-12 floor (TGV stock formula 5.6e-12, 4.4e-12: non-monotone).
   (c) With isolated kinks, one step from one state does not sample the kink events of a window. The check is
   misapplied, not violated.
3. The LS slopes in the verdict (smooth 4.07 KH, 3.10 TGV) include points at the error floor: TGV smooth Δt/h 1 and 2
   (2.0e-12, 7.6e-13, non-monotone) and KH smooth Δt/h 1 (5.4e-12). The ERR_MIN of 1e-12 was below the real floor of a
   ~5e-12 accumulated stop / solve / round-off level.

## Reconciled reading (not a pre-registered verdict: the rerun below makes it one)
- Production flux: formula AND member at p = 1.9-2.1 (KH) and 2.0-2.6 (TGV), errors 10-10^4 x the floor. Reproduced in a
  short window from exact states, so it is not the long march, start or fallbacks (H5 agrees: the same p ≈ 2 from c = 0
  and from c = 100).
- Smooth flux, resolved points only: formula 5.1-5.4 (KH), 6.0 (TGV, one pair); member 3.9-4.0 (KH), 3.6-4.0 (TGV).
  Design orders 5 and 4 are restored.
- H4 independently: on the production flux J f differs from the time derivative of f by a constant 1.2e-4 (KH) at
  every δ from h/32 to h (slope 0.01), and the central FD of J v stalls (slope 0.65-0.69); with the smooth flux both
  are clean (slope 2.00). So J f, the data the Hermite formula and the member rely on, is not the time derivative of
  f on the production flux: f is non-differentiable along the trajectory (HLLC / Einfeldt min-max switches).
- Hence: kinks in the production upwind (HLLC) flux cap the order at ≈ 2; a smooth flux restores ≈ 5 (formula) and
  ≈ 4 (member). TGV's 3.1 is the error floor: its smooth errors are 10× smaller than KH's, so only Δt/h 4→8 is
  resolved.
- A clean rerun (ol2.slurm, PLAN section 5) is ready, not submitted.
