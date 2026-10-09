# E8 stability confirmation: STATUS (2026-10-06)

**Deployed and running (see Live).** Nothing deployed or submitted so far. I sent no `orcdw` commands after the stale fetch at about 11:20, and the coordinator has said to wait.
- The hung fetch client exited on its own. The interactive `ssh orcdw` (pid 557) and the mux (570) were not started by this agent and were not touched.
- No commits, no deletions. E7 and PAUSE_J10 untouched.

Authoritative plan: `spec/E8_stability_confirmation_instructions.md`, with `spec/USER_RULING_2026-10-05_2105.md` saying how it relates to SPEC.md.

## Done (2026-10-06 18:15 EDT)
- All 38 march entries are recorded; 52 entries in total, counting the 14 gate entries.
- e8_A and e8_B completed. e8_C started at 16:24, found nothing left to run, and exited after 6 s. The chain cancelled the queued successors itself because every group was done; it was not the STOP file.
- report/E8_report_tables.md was regenerated on ORCD at 18:15. A local copy of the tables is in the agent scratchpad.

## Live (2026-10-06 14:02 EDT)
- Deployed at 13:25 EDT: 22 files, sha256 equal on both sides; shas recorded in code/PROVENANCE.txt.
- Smoke: job 25065616, PASS.
- Gate chain: job 25066357, finished at 14:00 EDT; every gate entry is recorded.
- Marches were submitted automatically when the gate finished: e8_A 25068616, e8_B 25068617, e8_C 25068618; successors 25068645 and 25068646.
- Gate items that FAILED (recorded, not interpreted):
  - order: slopes 1.86 / 1.80 / 1.71, the same in both solve settings (1e-9 and 1e-6);
  - FD vs AD on the weak heater: J differs by 0.50, J(J) by 2.3e-3, additivity error 2.9e-3;
  - FD vs AD on Taylor-Green 128^3: 6e-5;
  - predictor out of the answer: the 1e-9 target was not reached in 50 passes, though the three answers agree to 6e-14.
- Flag: the conduction state is acoustic-limited. Its RK3 conduction step is 767 against an acoustic step of 0.22. See the handback.
- Check progress: wsl ssh orcdw 'squeue -u $USER'.  Stop everything: touch results/STOP on ORCD.

## Code (code/; PROVENANCE.txt has the shas)
- **New scheme.** `e8_step.py` holds `Step8`, the scheme with the slope at u_{n+1}:
  - no top rung, option-B W_d;
  - chord matrix frozen at u_n, with two FD products and f'' dropped;
  - heat-only preconditioner;
  - stopping arms S0 (tight), S1, S2, and T9 (gate only).
- **Predictor.** `e8_step.py` also holds the exact-L SBDF2 predictor: FGMRES(10), preconditioned by the energy-row CG of (I − (2/3)dt L_κ), to τ_P = 1e-3.
- **Controls.** `e8_scheme.Step6` is today's scheme with the same predictor and the S0 stop rule.
- **Worker** (`e8_worker.py`):
  - marches log every item of instructions 0.6, and the history carries u_{n−2}, f_{n−2} and Ṅ_n;
  - gate entries: order (κ₀/100, S0 and T9), FD vs AD with additivity, predictor out of the answer, Arnoldi with Ritz residuals, 3-step march;
  - synthetic wave and conduction states;
  - split baseline.
- **Plan** (`e8_paths.py`): smoke, then the gate, then 38 march entries covering Sections 2.1–2.6, the cost arms and Section 4.
- **Report** (`e8_report.py`): the Section-5 tables plus per-step logs, with the E7 reference columns. All E7 and E7Z inputs are read on ORCD at run time.
- **Chain** (`e8_chain.slurm`): the smoke job submits the gate chain only if the smoke passes. The gate chain submits the three march chains once every gate entry is recorded. Each chain resubmits its own successor.
- **Local checks:** the weight gate PASSES, the formula check PASSES, and all code paths ran end to end on a CPU mock (a toy problem, not physics).

## When the socket is reset
1. Probe once.
2. Run `bash code/deploy.sh` (LF payload with sha256 check).
3. `cd code; sbatch --export=ALL,E8_STAGE=smoke,E8_RESULTS_SUB=smoke -J e8_smoke e8_chain.slurm`
4. Watch the smoke and the gate, then report the gate table, job IDs and ETA.

## Arm-S2 error estimate
e_est2 = ||(7/1440) dt^5 N^(4)||, in the same norm as the step error.
- Steps >= 2: dt^4 N^(4) = 4 dt Ndot_{n+1} − (22/3) N_{n+1} + 12 N_n − 6 N_{n−1} + (4/3) N_{n−2}
- Step 1: dt^4 N^(4) = 12 dt Ndot_{n+1} − 30 N_{n+1} + 24 N_n + 24 dt Ndot_n + 6 N_{n−1}

The floor is 10 eps (||F|| + ||left side||) + (dt²/8) · 2 eps ||f|| / e.

## Deviations
Listed in `e8_report.py` (DEVIATIONS) and printed in Section 8 of the report.
