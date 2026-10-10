# E30 case breadth — log (lane R1)

## 2026-10-10 13:48 EDT
- Capacity check (step 0). mit_preemptable is open to our account: 4 GPUs per user on top of the mit_normal_gpu cap of 2. Wall limit 2 days. A preempted job is requeued and restarts from the top. The note is in WEEKEND_ORDERS (commit pushed) and main has been told. Coordinator ruling ~13:42: R1 and O2 get up to 2 GPUs each on mit_preemptable, L40S pinned, no nice.
- Spec written: spec/E30_spec.md. Cases at 64³: blast (B2), shocked cloud at its largest Mach (BLOBcm), Kelvin–Helmholtz at its lowest stiffness (KHr), then Taylor–Green P3 (TGVm) and the slab with pressure (SLABprm). Every state's h_RK3 is JAX-Fluids' RK3 step at CFL 0.5, heat-limited in all five cases. Ratio acoustic step / h_RK3: blast 1.57, shocked cloud 10.1, KH 4.17, Taylor–Green P3 8.2, slab 4.6.
- Driver code/e30_gpu.py. It imports E27's gate functions read-only (sha-equal laptop vs ORCD: o1_gate 7b46832b…, o1_gpu dcff9716…, e27_gpu 9f73e6f0…, e26_gpu 9b3b9a5c…, pe_pfloor 79139cbf…). Config results/OURS/config.json = pe_pfloor + T-form 6c. E1 + guard + band. stall2 is not adopted.
- Deployed by sha-checked payload (5 files). Chains submitted on mit_preemptable (L40S, requeue):
  - chain A (blast, then KH): job 25509942;
  - chain B (shocked cloud, Taylor–Green P3, slab): job 25509943.
  Both were pending (Priority) at submission.

## 2026-10-10 13:56 EDT
- Both chains started on mit_preemptable L40S: A on node4208, B on node4505. Each reference took about 30 s of march (2 min per entry including compile).
- First result, blast 64³: our scheme FAILS at 1× (step 12) and at 2× (step 6), both on the floor clause.
  - 1×, step 12: pass 1 brings ‖G‖ to 0.302‖G0‖. Pass 2 stalls (‖G‖ goes from 2.808e-5 to 2.825e-5), so the floor is 0.30‖G0‖, above the band's 2e-3, and the step fails.
  - Steps 2–11 had converged by E1 in 2 passes (‖G‖/‖G0‖ about 2e-6).
  - Error vs the reference: 2.2e-5 after the first scheme step (the RK3 start interval alone gives 2.5e-6); 9.2e-5 at 10 h_RK3.
  - The RK3-at-h comparison is still pending.
- Diagnosis queued, one change per arm vs the 1× cell (code/var_queue.txt, E30_MODE=var). It waits for a free GPU slot because R1 is capped at 2 GPUs.
  - base: reproducibility;
  - limlog: positivity-limiter counts of every f call. Is step 12 a limiter flip?
  - frozenlim: limiter decisions frozen within the step;
  - armgt: chord frozen at u_n;
  - floor2: register the floor only at the second stall. This is a stop-rule candidate, diagnostic only; the stop rule belongs to O2.
- The shocked cloud passes at 1×.
