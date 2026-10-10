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
