SOCKET STALE: user runs ssh -O exit orcdw; ssh orcdw

# Autonomy log — cluster supervisor, 2026-10-08 evening onward (times EDT, laptop clock)

Scope: E15 (final-config validation), E16 (positivity and heat limit), E17 (Taylor–Green, linear weights), their
successors, the WENO tangent redeploy, and the laptop watch. Every decision, launch, fix and result goes here.

- 2026-10-08 20:46 START (takeover). The three coordinating agents died at a usage limit. Read E15/E16/E17 SPEC.md,
  LOG.md, chain/final/deploy scripts, e15_tables.py; ALL_RUNS_TABLE sections 1–2 and 5–7; E12 and E14 reports.
- 20:47 ORCD probe (one batch, orcdw, login007, socket OK):
  - E15: weak heater (25323496), blast 128³ (25323498), blast 64³ (25323499) chains COMPLETED with ALL_DONE markers;
    strong heater 25323497 RUNNING 3h24 (ladder: 10h done, successor 25325267 pending afterany); Taylor–Green 25323500
    RUNNING 30 min (probe + 2h/5h/10h done, now on the split runs; successor 25325502). Backstops 25325266 (weak
    heater), 25325500/01 (blasts) pending on the GPU quota; they will find ALL_DONE and exit at once. 57 entries, no
    error entries. SMOKE_PASS.
  - E16: smoke 25329517 pending (QOSMaxGRESPerUser = 2 GPUs per user, both held by E15); chains 25329518/19 behind it.
  - E17: smoke 25333623 pending (same reason); chain 25333624 behind it.
  - Nothing failed. No action on the queue.
- Laptop: tasklist shows no python process of ours; many bash/wsl shells belong to the other agents (E18 study, E13
  queues). Not touched.
- Plan for this session: (1) fetch the finished E15 cases and start report/E15_report.md from the laptop copy
  (e15_tables.py runs without jax); (2) poll every 25–30 min; (3) E16/E17 take over the GPUs when the E15 strong-heater
  and Taylor–Green chains end; (4) WENO tangent redeploy after E15 and E16 finish; (5) successors per results.
- 20:48 Fetched all three studies' results/logs (scratchpad sup/f2; E15: 57 entries). Built E15 tables locally
  (e15_tables.py against the laptop E12 copy results_orcd_20261008): sup/f2/E15_tables.md, 4936 lines.
- 20:50 FOUND A HANG. E15 strong-heater chain 25323497 (node4204) started NEW|H1_128|x20|a at 17:56 EDT and wrote
  no step in 2h54 (x10 had done 899 steps in 21 min, 0.83 s/step). Node probe (srun --overlap, no JAX): python in
  state D (uninterruptible sleep), GPU 0 %, 1.4 % CPU; dmesg on node4204: "nfs: server hstor012-n2 not responding,
  still trying" at ≈18:02 EDT (hstor012-n2 serves /orcd/pool/005/sanaamz, where results/ and the E12 references live).
  The server answers again (reads from node4204 and the login node both fine; the Taylor–Green chain on node3501 kept
  running), but the process never came back. Root cause: NFS outage of the pool server, client stuck.
- 20:52 ACTION: scancel 25323497 (own hung job; logged cancel #1). Its successor 25325267 (afterany) is now pending
  without a dependency and will rerun x20 from scratch (no checkpoint had been written) on whatever node it gets. The
  lock LOCK_H1_128 is stale (holder not running) and the chain takes it over by design. Lost: ~3 GPU-h.
  Standing rule and machine check: my poll script now flags any RUNNING entry whose last progress line is older than
  30 min (stall detector); a flagged entry is probed on the node before any cancel. Incident logged.
- 20:55 Coordinator message received (priorities): (1) verify independently the E1 + reuse-item-2 conflict, then run
  the item-2-off configuration as the candidate on the strong heater incl. the answer check (already queued in the
  E15 strong-heater chain: NEW|H1_128|xM|c on the ladder incl. M_run and LOCK|H1_128|x450|c — SPEC Part E), explain
  the 9× error gap at 300h (3.5e-4 vs 3.83e-5), report as a PROPOSED change for the user's ruling, never silently
  replace the adopted config; (2) the tight-CG split curve on the weak heater is only ~first order (1.69e-6 at 10h,
  3.57e-6 at 20h, 1.08e-5 at 50h) — check the forcing-once-per-step cause with a short heater-on/off convergence test,
  state the handicap in the equal-error readouts if real; (3) strong heater / Taylor–Green: 1e-6 fires before E1
  (5 of 899; 141 of 199) — report what E1 would have needed; (4) blast: split 6–8× cheaper at equal error, keep as a
  recorded result; further blast work targets the solve (floor, positivity) only.
- 20:58 Delegated (background agents, briefs in scratchpad sup/briefs/): agent "e15-analysis" (priorities 1, 3, 4 on
  the fetched entries + draft report/E15_report.md for the finished cases); agent "split-order" (priority 2:
  local slopes of both split curves, read the split and forcing code paths, design + deploy + queue a short
  convergence study E19_split_order with heater on/off and κ frozen-vs-updated arms, nice 400, behind the GPU quota).
- ~21:03 OUTAGE: the agent fleet died (monthly spend limit, HTTP 429); both delegated agents stopped (the E15
  analysis agent left partial step tables in scratchpad sup/out; the split-order agent left nothing in the repo). The
  25-min waiter was killed by Claude Code for low laptop memory (not restarted on my own; polls now run in the
  foreground).
- 21:15 RESUMED (credits back). Poll: E15 strong-heater successor 25325267 RUNNING on node4105 since 20:54 (x20 and
  x50 recorded, x90 at step 61; next successor 25343325 queued afterany); Taylor–Green chain 25323500 COMPLETED
  (ALL_DONE_TGVr_128; its split runs incl. own max recorded); the backstops exited in 2 s as designed. E16 smoke
  25329517 RUNNING (node3506, 15 min); E17 smoke pending on the quota. 64 E15 entries, no error entries. Stall check:
  none. WENO wrapper on ORCD still the old sha 361e92e4… (redeploy after E15 and E16 end, script sup/deploy_weno.sh).
- 21:16 NEW BINDING USER ORDER (via the coordinator): every planned successor pre-queued NOW, detached, decision rules
  inside job scripts; every chain ends in a CPU job that builds tables/plots and writes results/STATUS.md; verify
  E15/E16/E17 are queued that way and add what is missing; take over E19 and queue it detached; never retry logins.
  Plan: (i) a detached CPU "gate + status" job per study (mit_normal, self-resubmitting, no Slurm dependency on
  unknown future chain ids): on every wake-up writes results/STATUS.md (queue state, entries, errors, markers,
  stall flag); when the study's ALL_DONE markers exist it (re)builds tables + plots and submits the encoded GPU
  successors; (ii) E19 split-order study written and queued (nice 400); (iii) successor rules encoded in the gate
  jobs (see entries below as they are written).
- 21:24 (clock-corrected; earlier entries below 21:16 were estimates) E20_supervisor_gates written (spec/SPEC.md: the watcher, the encoded rules R15/R16/R17), laptop tests PASS,
  deployed (12 files, sha equal), test_rules.sh PASS on ORCD. Submitted the three detached watchers (CPU, mit_normal,
  self-resubmitting, never cancel): w_E15 25346415, w_E16 25346416, w_E17 25346417. They write results/STATUS.md every
  10 min, resubmit missing chains/smokes, make sure the final tables job runs, and after FINAL_DONE run succ.sh once
  (R16: damped first pass → strong heater at the smallest Δt where arm i did not count; R17: linear-weight M_obs ≥ 2 ×
  WENO-Z's → E22 exact-JVP follow-up if its code exists, else the decision is recorded).
- 21:27 Queue snapshot after the submit: e16_smoke, e16_HOT_64, e16_H1_128 and e17_smoke are GONE from the queue;
  e17_TGVL_128 pending on the GPU quota (its afterok was satisfied → the E17 smoke ended with exit 0). Probing the
  E16 smoke outcome (a failed smoke removes its afterok chains).
- 2026-10-08 21:33 EDT E19 split-order study queued: GPU job 25347152 (e19_gpu, nice 400, L40S, 2 h; arms production / kappa per SDIRK2 stage / heater off on the weak heater 128^3, dt 1-100 h_RK3 over 200 h_RK3) and CPU job 25347153 (afterany, builds report/E19_tables.md + results/STATUS.md with the encoded verdict). Folder experiments/E19_split_order.
- 21:28 BOTH NEW SMOKES HAD FAILED (found by the watcher-submission queue snapshot): E16 smoke 25329517 — TypeError,
  march16() called without eid (every NEW cell; REF/ARN fine); E17 smoke 25333623 — SETUP gate
  impulse_equals_classical failed because the impulse test's index-layout assumption gave no nonzero output (all other
  SETUP checks passed: additivity/homogeneity 3e-16, f_lin ≠ f_WZ by 3.6e-2, WENO-Z contrast 0.17). Slurm had dropped
  the afterok chains. No E16/E17 job was running → code edits allowed.
- 21:32 FIXES: E16 run_entry passes eid (one line). E17: impulse test kept as a record; new layout-independent gate
  poly_tests (cell-average polynomial fields: degree 1 locates the faces, degrees 2–4 exact ≤ 1e-12, degree 5 equals
  the classical (2,−13,47,27,−3)/60 formula ≤ 1e-12, orientation auto-detected), validated on a numpy mock of upwind5
  with a 4th-order-central negative control; tables row added. py_compile + test_chain_rules PASS (laptop and ORCD).
  Deployed sha-checked: e16_gpu.py 500d3e19…, e17_gpu.py dbb767b4…, e17_tables.py edaaa9fa…. Incident-log entries
  written (two). Failed smoke artefacts moved aside (E16 results/smoke/entries_attempt1, E17 results/smoke_attempt1,
  SMOKE_FAIL → SMOKE_FAIL_attempt1); nothing deleted.
- 21:34 RESUBMITTED: E16 smoke 25347129 (--nice=200) + chains HOT_64 25347130, H1_128 25347131 (afterok); E17 smoke
  25347133 (--nice=300) + chain TGVL_128 25347134 (afterok). Watchers w_E15/E16/E17 RUNNING (25346415/16/17) with
  their successors queued (25346531/33/32). E15 strong heater 25325267 running (x90 done, on x450/arm c).
- 21:33 E15 analysis agent finished (files scratchpad sup/out/E15_analysis_findings.md, E15_report_draft.md, code/).
  Headlines (weak heater 128³): with reuse item 2 ON the E1 stop fires on a linear-residual pass (ρ ≈ 0.005 from the
  inner solve while the true contraction is 0.62–1.0); accepted at ‖G‖/‖G0‖ 2e-3–5e-2 (item 2 off: 1e-7–9e-5); ŝ is
  3e3–3e6× below the real solve error; answer check 0/20 vs 19/20 with item 2 off; march error 1.09–2.05× E12 vs
  0.985–1.001× (item 2 off) at 0.50–0.72× E12's f-count. The 300h gap (3.50e-4 vs 3.83e-5) is set at the first
  new-scheme step and persists. Strong heater 10h: ρ₃ = 3.1–3.3 on 894 steps (d₂ is the tiny linear-residual pass) so
  ŝ = ∞ by construction; E1 would need the true residual every pass. Taylor–Green: E1 saves nothing (f 0.993–1.00×
  E12) and twice stopped a stalled chord iteration early (error 1.75× E12 at 5h, 1.15× at 2h). Blasts: adopted
  config finishes every march (E12 failed 3 of 4 cells), error = E12's at 0.48–0.79× f; split 5.7–6.6× cheaper in f
  and 6.9–8.2× in wall at equal error vs the 1e-10 curve. Issues raised: tight answer-check reference uncertified
  (every tight solve stalls short of 1e-9; "judgeable" rests on a deterministic repeat); SPEC B1's "< 1 %" e_est
  stability claim is false (pass-0 estimate 98–2680× the iterate's on the strong heater); e15_tables.interp sorts by
  error and can join non-neighbouring Δt points (70.7 f printed vs 34.6 along the curve at 300h); arm-c answer-check
  captions print arm a's reuse items; the RK3 start interval is inside every new-scheme cost total (71 % at 300h).
- 21:36 E15 INTERIM VERDICT written (experiments/E15_final_config_validation/report/E15_report.md §10, with the
  analysis evidence files and scripts copied into report/): heaters — DO NOT ADOPT E1 with reuse item 2 (answer check
  0/20, error 1.09–2.05× E12); item 2 off = candidate for ruling (19/20, error = E12, 0.50–0.72× f); blasts — adopt
  (completes the marches E12 failed, error = E12, 0.48–0.79× f; split still 5.7–6.6× cheaper at equal error);
  Taylor–Green — do not adopt (no saving, 1.15–1.75× error from one early-accepted stalled step per march). Pending:
  strong heater (arm c + Run D decide the candidate). Consequences: no new study uses E1+item 2 on heaters; new
  flow-case studies use the ruled 1e-6 stop; E16 runs as the user specified it, an item-2-off counterpart of its cells
  is to be pre-queued as a successor (needs a small driver that imports e16_gpu read-only with items 1+3+5; brief to
  be written after the E19 agent finishes).
- 21:38 E19 agent finished: experiments/E19_split_order written, deployed (9 files, sha equal) and queued detached —
  GPU job 25347152 (nice 400, 2 h; arms: (i) production split control, (ii) κ and the energy-row diagonal
  re-evaluated at every SDIRK2 stage, (iii) heater off with its own h/4 reference; Δt 1, 2, 5, 10, 20 h_RK3 + 50, 100
  as declared extras; window 200 h_RK3; weak heater 128³) → CPU tables job 25347153 (afterany; verdict rule encoded:
  an arm with median pair slope ≥ 1.7 over 1–20 h identifies the cause; control must reproduce E15 to 1e-6 and have
  order 0.8–1.3). Code reading: candidate 2 (κ frozen at the substep start, e15_gpu.py:934-950 = e12_gpu.py:1152-1168)
  is the supported cause; the heater source is steady and exact once per step (candidate 1 ruled out); no cell was
  subdivided (candidate 3 out); the τ 1e-6 curve is tolerance-limited (candidate 4 explains only that curve).
  Existing-data slopes (weak heater, τ 1e-10): 0.94, 1.02, 1.03, 1.08, 1.21, 1.45, 1.59 from 1 h upward; blasts 2.2–3.0.
- 21:45 E21 written (E16's cells with reuse item 2 OFF: hot bump arms i/iii at 200/500/1000/3000 Δt_cond, strong
  heater arm i at 1000/1500/2000 (+ gate extras) Δt_RK3; driver patches E12's CONF["heater"] in memory to items
  (1,3,5)/V135 exactly as E15 arm c; records as labels i5/iii5 in E16's entries; own tables/STATUS). Encoded in E20
  succ.sh as rule R16b (unconditional after E16's FINAL_DONE). watch.slurm gains an E19 case (resubmits the GPU+tables
  pair if both vanish without a complete result, cap 2). Deployed E20 + E21 (sha equal).
