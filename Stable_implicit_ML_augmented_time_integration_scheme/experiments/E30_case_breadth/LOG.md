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

## 2026-10-10 14:30 EDT — first verdicts: blast and shocked cloud
- **Blast 64³: does not run with the base.**
  - 1×, 2× and 5× fail on the floor clause at steps 12, 6 and 31.
  - 10× and above fail at the first scheme step, because f is non-finite at the SBDF2 predictor u^P.
  - Diagnosis (results/VAR):
    - the positivity interpolation limiter is active on 3000–3700 faces at every state, and the failing step 12 has a +48-face flip inside the Newton iteration;
    - freezing the limiter at the union (which allows new limiting), registering the floor at the second stall, and freezing the chord at u_n do not rescue it. The residual cycles at 0.30‖G0‖.
    - Starting from u0 = u_n fixes the non-finite value at 10×, but the march fails at step 24 (floor 2.5e-3) with a poor error (1.6e-3 vs RK3 9.1e-5 at 20 h).
  - Reference quality: RK3's observed order is 1.09 and the reference error is about 4.5e-5. Errors below ~5e-5 are not measurable here.
  - Handed to O2: E27 report/R1_findings.md.
- **Shocked cloud 64³: runs to 50× (ceiling on the ladder: 100× fails at the predictor; the u_n-start arm is queued).**
  - Error at 400 h: 1.25e-9 / 4.69e-9 / 5.01e-8 / 7.19e-7 / 1.11e-5 / 3.66e-4 at 1/2/5/10/20/50×.
  - Pair orders 3.84 (5→10), 3.94 (10→20), 3.82 (20→50). These are measurable, being far above the reference error estimate of 2.5e-10 (RK3 order 3.17).
  - Every step accepted by E1. No refusals, no band.
  - Cost at equal error (o1_cost_equal): at our 10× error 7.2e-7 the split costs 1156 f / 18.1 s, and ours costs 735 f / 14.3 s. Ratio 0.64 f / 0.79 wall (as run), 0.61 / 0.78 with the start excluded. **First case where the base beats the split at equal error.**
  - RK3 at h_RK3 (1.83e-8, 1200 f, 7.6 s) is cheaper than ours at its error: 1.56× f, 4.6× wall.
  - Consistency: f totals = start + steps; ours at 1× is more accurate than RK3 at h, as a fourth-order step should be; the orders agree with the error ratios.

## 2026-10-10 14:53 EDT
- Shocked cloud, floor-free (tight-solve) marches: 4.69e-9 / 5.01e-8 / 7.20e-7 at 2/5/10×, identical to production to 3 digits. So the solve adds nothing, and the low-M pair orders (1.91 for 1→2, 2.59 for 2→5) are neither solve floor nor reference (2.5e-10).
  - There is an extra error component of about 1–4e-9 at small M. Candidates are the FD-slope epsilon or the limiter non-smoothness.
  - Queued: every FD epsilon ×10 and ×0.1 at 2×.
- Shocked cloud at 100× with the u_n start: no longer non-finite, but step 2 fails on the floor. The ceiling stays at 50×.
- Blast at 20× with the u_n start: non-finite at step 2. At 10× it fails at step 24 (see above).
- Kelvin–Helmholtz runs to 50× (100× pending). Pair orders 2.17 / 1.79 / 2.19 / 2.90 / 3.34 (1→2 … 20→50), rising with M. At 50×: 7 guard refusals, 1480 inner iterations, 3169 f.
- Taylor–Green P3 runs to 20× so far.
  - Errors 2.0e-11 / 1.98e-10 / 2.13e-10 / 3.4e-9 / 5.3e-8 at 1/2/5/10/20×.
  - 1×–2× accept on S0 1e-6‖G0‖ only, and the 2× value looks floor-limited.
  - Pair orders: 5→10 4.01, 10→20 3.96.
- Tight marches queued for KH (2/5/10×) and Taylor–Green P3 (2/5×).
- Tables now label every pair and flag the reference-limited ones (coordinator request). Cost vs RK3 is reported for every case.

## 2026-10-10 15:21 EDT — verdicts: Kelvin–Helmholtz and Taylor–Green P3; scheduling change
- **Kelvin–Helmholtz 64³: runs to 50×.**
  - 100× fails at step 2: floor, 6 inner cap hits, 600 inner iterations in 6 passes.
  - Errors at 400 h: 1.54e-9 / 6.91e-9 / 3.56e-8 / 1.62e-7 / 1.21e-6 / 2.56e-5 at 1/2/5/10/20/50×.
  - Pair orders 2.17 / 1.79 / 2.19 / 2.90 / 3.34. None is reference-limited: the reference estimate is 3.4e-11, RK3 order 3.08.
  - Floor-free (tight) marches: 2× 5.13e-9 (production 6.91e-9, partly solve error from the S0 1e-6 acceptances), 5× 3.56e-8 (identical). So the 2→5 order with the solve removed is 2.11, which is genuine.
  - In this range x = Δt λ_heat is 2.5–12, the stiff range where the gate found order ≈ 2 for every weight set.
  - Cost: ours ÷ split at our 10× error (1.62e-7) is 1.04 f / 1.62 wall; it gets worse at larger M (20×: 2.3 / 3.9; 50×: 34 / 93, where 7 refusals and 1480 inner iterations make 50× expensive).
  - Ours ÷ RK3 at RK3's error (2.15e-9): 4.0× f, 11× wall. No win on this case.
- **Taylor–Green P3 64³: runs to 100×, the largest rung** (100× = start + 3 steps; the window allows no larger M with ≥ 2 scheme steps).
  - Errors at 400 h: 2.0e-11 / 1.98e-10 / 2.13e-10 / 3.43e-9 / 5.33e-8 / 1.87e-6 / 2.32e-5 at 1/2/5/10/20/50/100×.
  - Pair orders: 1→2 3.29 (reference-limited, estimate 3.9e-12), 2→5 0.08 (anomalous; tight marches queued), 5→10 4.01, 10→20 3.96, 20→50 3.88, 50→100 3.63.
  - Cost vs RK3 at its error (2.79e-10): 1.31× f, 4.05× wall (start excluded).
  - Cost vs the split at the split's 1× error (8.25e-8): ours 645 f / 15.3 s (start excluded) vs 1200 f / 16.6 s, i.e. 0.54 f, 0.93 wall. **Second case where the base beats the split at equal error.** At the split's 2× error: 0.94 f / 1.76 wall.
- FD epsilon ×10 and ×0.1 on the shocked cloud at 2× change the error by < 0.3%, so the FD slope is excluded as the low-M error source.
  - The RK3 start interval's own error (at M = 1–2: 2–3e-9 on the cloud, 8–10e-9 on KH) is of the size of our low-M end errors. This is a candidate for C1 (start accuracy, not only start cost); not proven yet.
- Scheduling (coordinator 15:10, preemptable starved for our fair share):
  - new cases (KH at its largest Mach, the late shocked cloud) now run as one-entry jobs on mit_normal_gpu at nice 800 (code/e30_one.slurm; chain e30_C1, job 25516130; case subsets disjoint from the preemptable chains);
  - the preemptable chains' future successors now carry nice 1100, behind O2's 1000. The two already-pending gen-2 links carry nice 0 (submitted before the change).

## 2026-10-10 15:56 EDT — corrections (coordinator heartbeat)
- The blast reference is NOT converged: corrected RK3 order log2(R − 1) = 0.17 (R = 2.12), reference error ≈ 4e-4. Every blast error is withdrawn. The blast stays "fails (limiter cycles)" on robustness grounds. The earlier "order 1.09, reference error 4.5e-5" used the uncorrected log2(R) and was wrong.
- The tables now use the corrected-reference check for every case: cloud p = 3.00, reference error 2.9e-10; KH 2.90, 3.9e-11; Taylor–Green P3 3.00, 4.4e-12.
- Preemptable: the pending nice-0 links were cancelled and replaced by one chain e30_P at nice 1000, at most 1 GPU there.
- Both are in INCIDENT_LOG.

## 2026-10-10 16:18 EDT — verdict: slab with pressure
- Reference NOT converged (corrected RK3 order −0.2): robustness only, no errors.
- Passes at 1×, 2×, 10× and 20× (10× and 20× with 2–3 guard refusals). Fails at 5× (step 2, pass 1 raises ‖G‖ to 2.28‖G0‖) and at 50× / 100× (non-finite at the predictor). Ceiling [2×, 5×) by the spec's rule; the failure is non-monotone in Δt, as on the weak heater.
- 5× diagnosis, one change per arm:
  - limiter counts jump 8192 ↔ 24 576 (whole planes) between f calls, already in the warm-up step;
  - the heater-family config, the union freeze and the u_n start (0.0027 then 0.052) do not rescue.
  - Same limiter-switching class as the blast and the weak heater. Handed to O2 (R1_findings).
- Queued: the u_n start at 50× and 100×.
- Throughput: the preemptable chain B ended; the remaining work goes to e30_P (nice 1000) and the normal-GPU one-entry chains (nice 800). Both are queued behind the higher lanes.
