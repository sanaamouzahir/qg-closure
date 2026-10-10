# E30 case breadth — log (lane R1)

## 2026-10-10 13:48 EDT
- Capacity check (step 0). mit_preemptable is open to our account: 4 GPUs per user on top of the mit_normal_gpu cap of 2. Wall limit 2 days. A preempted job is requeued and restarts from the top. The note is in WEEKEND_ORDERS (commit pushed) and main has been told. Coordinator ruling ~13:42: R1 and O2 get up to 2 GPUs each on mit_preemptable, L40S pinned, no nice.
- Spec written: spec/E30_spec.md. Cases at 64³: blast (B2), shocked cloud at its largest Mach (BLOBcm), Kelvin–Helmholtz at its lowest stiffness (KHr), then Taylor–Green P3 (TGVm) and the slab with pressure (SLABprm). Every state's h_RK3 is JAX-Fluids' RK3 step at CFL 0.5, heat-limited in all five cases. Ratio acoustic step / h_RK3: blast 1.57, shocked cloud 10.1, KH 4.17, Taylor–Green P3 8.2, slab 4.6.
- Driver code/e30_gpu.py. It imports E27's gate functions read-only (sha-equal laptop vs ORCD: o1_gate 7b46832b…, o1_gpu dcff9716…, e27_gpu 9f73e6f0…, e26_gpu 9b3b9a5c…, pe_pfloor 79139cbf…). Config results/OURS/config.json = pe_pfloor + T-form 6c. E1 + guard + band. stall2 is not adopted.
- Deployed by sha-checked payload (5 files). Chains submitted on mit_preemptable (L40S, requeue):
  - chain A (blast, then KH): job 25509942;
  - chain B (shocked cloud, Taylor–Green P3, slab): job 25509943.
  Both were pending (Priority) at submission.
