# Weekend orders — 2026-10-09 (Fri) to Sanaa's return

Sanaa is away. Goal on return: **a scheme that is 4th order, as stable as possible (largest Δt), as cheap as possible.**
Order first (E27), then the acoustic factor in 3D (E29, spec `experiments/E29_acoustic_factor_3D/spec/E29_spec.md`).
Agents work autonomously, fix problems as they appear, monitor ORCD, launch new tests and cost/stability fixes themselves.

## Rulings in force (2026-10-09)
- Order recovery, all "yes": (1) judge candidate weights only in 3D (Taylor–Green 128³ cell, 10 and 20 × h_RK3, window 400 h_RK3, vs E17 RK3 h/4 reference — the E27 A4 cell); 1D cannot separate weight sets. (2) Design objective = step defect R_m/E (the four joint moment residuals) small uniformly on x ∈ [−2000, 0], NOT per-weight error. Keep x→0 values (μ unchanged), 7/1440, ρ ≤ 1 on the option-B map to z_L = −2000. (3) Remaining-loss study (Part B′, draft `E27_order4_recovery/spec/E27_PartBprime_spec_DRAFT.md`) runs in parallel. (4) Put the two-pole-pair 4443 Route-2 weights into the 3D cell.
- μ(B_P)⁻¹ by ONE complex solve (partial fractions) is ruled; a lane verifies one vs two solves to round-off and measures cost.
- Floor band (rescue pass at τ_in/10) ON; hot bump starts from u_n (arm ii5g). Two band sub-choices are provisional defaults pending Sanaa: rescue pass counts towards the 10-pass cap; rescue acceptance tallied like a floor acceptance.
- E1 + guard ‖G_k‖ ≤ c‖G0‖ (c = 1e-3 heaters/TGV/hot bump, 1e-2 blasts provisional); item 2 off on heaters.
- Strong heater reproducible ceiling = 450 h (1000 h not reproducible).

## Gate (E29 §0) — written by the order lane to `experiments/E27_order4_recovery/GATE_STATUS.md`
Order ≥ 3.5 from error ladders on Taylor–Green 128³, weak heater, strong heater (linear weights); no failed guarded step up to each case's ceiling; answer checks passing at two cells per case (deterministic GPU reductions); cost-at-target-error tables vs RK3 and the corrected split. Until GATE_STATUS says PASS, nothing from E29 runs on the cluster (laptop / small-grid build and tests are fine).
If order ≥ 3.5 proves unreachable after an honest search, GATE_STATUS records the best achieved set and the evidence; the coordinator (main thread) decides whether E29 proceeds on it.

## Binding rules (every agent)
- NEVER add a Claude co-author trailer or "Generated with Claude" anywhere. Check `git log --format=%B` before every push. Push to origin/e1-land is allowed (no force-push, no history rewrite). Commit only your own files (`git add <paths>`), never `git add -A`.
- ORCD only via the WSL socket `orcdw` (see memory orcd-stable-implicit-lane-20260923.md). No login retries if the socket is down — wait and retry later. Never init JAX on the login node. Never `scontrol hold` / `scontrol show job`. Use sbatch/squeue/sacct/scancel on your OWN jobs only.
- Never delete data. float64. No positivity clipping. No name-based process kills (`pkill python`, `taskkill /IM python.exe` etc.) — kill only PIDs you started.
- Other laptop work is live (E28 streams T1, T2/T3, T4). Do not touch their processes or files.
- One change at a time; failures are results; every run described per the run-description standard (case, scheme + solver steps, Δt as M × h_RK3 and absolute, acoustic CFL where relevant, Δx, T and step count, why, what it does, what it checks; costs = measured raw f-calls AND wall seconds).
- Consistency check before any verdict (ratios vs table values, orders vs errors, identities). A contradiction among your own numbers is a STOP-and-reconcile, never a finding.
- Every resolved incident → `docs/INCIDENT_LOG.md` (symptom → cause → action → standing rule). Every run → row in `E11_overnight_autonomy/report/ALL_RUNS_TABLE.md`. Progress → the study LOG.md.
- Plain English in reports; describe schemes and cases by formula, not bare IDs.
- Report back to main ONLY at: a decision point that genuinely needs Sanaa, a gate change, a lane result, or a stuck state. Keep reports short; details go in files.

## Lanes
- **O1 — new weights (cluster + laptop):** step-defect design → 3D cell tests → iterate → gate ladders/answer checks/cost tables → unpause our scheme in E26 with the new weights (hot-bump arm ii5g) → BAND_VALIDATION_TODO.
- **O2 — remaining loss (cluster + laptop):** Part B′: why exact weights give 3.34 not ≥3.8 in 3D (stiff start component hypothesis, start-up procedure, solve/FD floors). Feeds O1 any fix that is not a weight change.
- **A1 — acoustic 3D build (laptop until gate):** E29 §1 operators in 3D, one-vs-two complex solve check, draft the rest of the spec, small-grid tests; cluster runs only after gate PASS.
- **Main thread:** judgment, consistency, heartbeat every ~3 h, relaunch of finished/stuck lanes.

## PHASE 2 — Sanaa, Sat 10 Oct ~13:35 EDT (verbatim intent)
"all background agents continue working, fixing, coming up with new things to test and try, all to reduce cost as much as possible, increase stability as much as possible (biggest possible dt), and maintain order. All lanes work autonomously all weekend. I want to come back to the cheapest possible scheme, most stable and high order that can run on as many cases as possible. You have permission (and the background agents as well) to do and launch anything you want."

### Coordinator's provisional base (main thread, under that permission; every item reversible and listed for Sanaa's review)
- Weights: pe_pfloor (polynomial-exact, 2 complex pole pairs + 1 real pole); pe_run kept as the cheaper-per-step alternative.
- Heat preconditioner: 6c in TEMPERATURE form (block-triangular exact inverse of the ρ/m→E coupling).
- Order judged on Taylor–Green (heaters/hot bump are order-1-limited by the case for every method).
- Stop rule: stall2 + divergence guard (fail if ‖G_k‖ > 10‖G0‖ or non-finite) becomes the provisional default ONLY once its guarded cells pass with no regression (bit-identical where no stall); until then gate rule.
- Floor band ON (rescue counts towards the pass cap; rescue acceptance tallied like a floor acceptance).
- Cost accounting: always report start / scheme steps / total separately; cost at equal error via ONE module (E27 code/o1_cost_equal.py).
- Laptop sleep on AC disabled by the coordinator (powercfg standby/hibernate AC = 0) after the 04:03–13:04 sleep.

### Still binding (unchanged)
No Claude co-author trailer anywhere; never delete data (quarantine/ instead); no name-based kills; ORCD only via E27 code/orcd_call.sh (stops on auth failure, honours ORCD_DOWN markers); float64; no positivity clipping; one change per arm; consistency check before any verdict; every run per the run-description standard with measured raw f AND wall s; incidents logged.

### GPU priority (2-GPU per-user limit unless a lane finds more capacity, e.g. a preemptable partition)
1. A1 acoustic factor 3D (Taylor–Green cost lever)  2. C1 cost (cheap starter, per-step)  3. O2 stop-rule/robustness  4. R1 case breadth. Lower-priority lanes submit with --nice.

### Lanes, phase 2
- A1: acoustic factor in 3D on the provisional base; drive Taylor–Green cost at equal error below RK3 and the split.
- C1: cheap starter (TS1/TS2), then per-step passes/residuals, wall overhead (half our wall is non-f work).
- O2: stall2+guard, limiter 2-cycle fix (freeze at union after detection), heat-CG tolerance per family; adopt into the provisional base when proven.
- E28: laptop 1D support for A1 (P+TH arm, heated limits).
- R1 (new): breadth — run the provisional base on more cases (blasts, shocks, Kelvin–Helmholtz, cloud interaction, TGV 64³) and fix what breaks.

### Extra GPU capacity (lane R1, Sat 2026-10-10 13:38 EDT, checked with sinfo / sacctmgr / sbatch --test-only)
- Partition `mit_preemptable` is open to our account (mit_general, QOS normal; partition QOS mit_preemptable): **up to 4 GPUs per user, separate from the 2-GPU cap of mit_normal_gpu**, wall limit 2 days, ~80 L40S nodes (4 GPUs each) plus H100/H200/A100. PreemptMode = REQUEUE: a preempted job is killed and restarted from the top, so only restartable chains (entry-per-process with checkpoints, attempts counter) belong there. Pin the GPU type (`--gres=gpu:l40s:1`) so wall times stay comparable with the L40S tables. `sbatch --test-only` predicted a start ~3 h out at 13:37 (lower priority tier than mit_normal_gpu). Use: `-p mit_preemptable --gres=gpu:l40s:1`. R1 itself will use at most 1 GPU there with --nice=1000.

- 2026-10-10 13:43 EDT — O2: stop rule **stall2g ADOPTED into the provisional base** (floor registered only after TWO consecutive passes without a 10 % decrease of the true ‖G‖; divergence guard: fail at once if ‖G_k‖ > 10‖G0‖ or non-finite). Evidence (gate configuration, deterministic ops; E27 report/PartBprime_findings.md items 9, 11, 12, report/O2_cost_split.md): guarded steps — weak heater 20× step 19 (pe_run) fails cleanly by the guard at pass 1 (‖G‖ = 138‖G0‖; floor2 had gone non-finite), steps 122 / 198 (limiter 2-cycles) fail as before with one extra pass; ceilings — strong heater 1000 h and 1500 h, weak heater 400 h and 540 h complete (gate fails at 1000 h / 400 h); bit-identical where no stall (TG 20×, 120×, strong heater 450 h); replicas bit-identical; the guard would not have fired in any stall2 cell (max ‖G_k‖/‖G0‖ 0.92). Costs: at most one extra pass per genuinely stalled step; heater cost at equal error stays 3.5–9× the split (start excluded). Confirmation on the provisional base (pe_pfloor + T-form 6c) running (O2 chain B, entries P2|…); a regression there reverts this line. Reversible; for Sanaa.
- 2026-10-10 14:17 EDT — C1: starter **ts1 ADOPTED for the HEATER family** (coordinator under the phase-2 autonomy). The multistep history at t0 is built from u0 alone: u_{−1} = u0 − Δt f0, f_{−1} = f0 − Δt J f0 (so N_{−1} = N0 − Δt Ṅ0 for any L; 2 f), instead of RK3 at h_RK3 over the first interval (3M f). The scheme then starts at t0 (one more scheme step, same window end). Evidence (pe_pfloor + T-form 6c vs GATE_TP; E27 report/C1_starter_tables.md, code/c1_gate.py): strong heater 450 h 216 f / 51.1 s vs 1562 f / 122.1 s, end error 7.20e-5 vs 7.05e-5 (+2.1 %); 90 h 713 / 110.7 vs 977 / 124.6, error unchanged; weak heater 300 h 172 / 40.8 vs 1049 / 82.0 (+2.4 %); 90 h 267 / 45.0 vs 524 / 57.0 (+0.7 %); ceilings unchanged (strong heater 1000 h fails with both starts without stall2g). Cost at equal error vs the split (o1_cost_equal, start included): strong heater 2.34× f / 4.37× wall (450 h), weak heater 4.76× / 7.20× (90 h). Registry: E25 code/e25_guard.py FAMILY_DEFAULTS[...]["history_start"] (heater "ts1"; Taylor–Green, blast, hot bump "rk3"). Hot bump keeps the RK3 start (every history at full Δt fails its t0 = 0 start layer; the ramp "tsr" is under test); Taylor–Green keeps RK3 until ts2 / tsr pass an order-4 check. Reversible; for Sanaa.
- 2026-10-10 14:32 EDT — C1 (coordinator decision, provisional, for Sanaa): **per-family weights ADOPTED.** Heaters (order-1 heat-front cases): **pe_run + ts1 starter + T-form 6c** — same error as pe_pfloor at less wall (strong heater 450 h 228 f / 38.1 s vs 216 f / 51.1 s, both 7.20e-5; 3.3× vs 4.4× the split's wall at equal error, start included (ts1 start = 2 f)) and it completes 1000 h (9/9 steps, 164 f / 33.8 s, 1.51e-4; the RK3-start cell fails at step 2). Hot bump: **pe_pfloor** (needed for 1000 Δt_cond) + RK3 start until the ramp starter is proven. Taylor–Green: **pe_pfloor** for A1's current ladder (one change); A1 adds a pe_run arm, the cheaper at equal error wins. Registry: E25 code/e25_guard.py FAMILY_DEFAULTS[...]["weights", "heat_form", "history_start"]. Reversible.
- 2026-10-10 14:56 EDT — C1: starter **tsr (geometric ramp) ADOPTED for the HOT-BUMP family** (coordinator's condition "once proven" met). Over the first interval the scheme's own step is taken at sizes hr, hr, 2hr, 4hr, …, Δt/2 (hr ≤ 8 Δt_cond; every ramp step after the first has N_{n−1} = N(t0) exactly, the first uses the Taylor history), then the march continues from t0 + Δt with history (u0, f0). Evidence (pe_pfloor + T-form 6c vs GATE_TP, E27 report/C1_starter_tables.md): hot bump 200 / 500 / 1000 Δt_cond complete with 403 / 455 / 519 raw f and 10.4 / 12.9 / 16.7 s (RK3 start 915 / 1833 / 3368 f, 12.4 / 18.7 / 31.2 s); end error +15 / +21 / +28 % (start-layer error 2–5e-4 after the first interval, damped by the conduction). The plain Taylor history fails here (first Newton solve from u0 across the t0 = 0 layer). Registry: E25 FAMILY_DEFAULTS["hot_bump"]["history_start"] = "tsr", "h_ramp" = 8. Follow-up arm h_ramp 2 (smaller start error) queued. Reversible; for Sanaa.
