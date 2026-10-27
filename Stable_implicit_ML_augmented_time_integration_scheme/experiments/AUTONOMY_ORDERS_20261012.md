# Autonomy orders — Sanaa away from 2026-10-12 evening

Sanaa: "you have all the specs and they need to happen in the order i requested. Throughout the runs and completion of tasks, i want the agents to autonomously launch fixes, tests, checks, tricks, anything to make the scheme more stable, cheaper and higher accuracy."

## Order of work (binding; specs in the folders, index experiments/SPEC_INDEX.md)
1. E31 Stage 0 to completion (Tables A, B, C on every case and reconstruction arm), then **STOP for Sanaa** — the coordinator does not approve stages on her behalf.
2. While Stage 0 waits for her: Stage 1 (start candidates) and Stage 2 (denominators) may be PRE-RUN as one change against Stage 0 each, labelled "provisional — Stage 0 not yet signed off". They are independent of each other and of her Stage-0 reading; nothing from them is adopted.
3. Stage 3 and Stage 4, E33, E34: NOT launched until Sanaa approves the start and the set (Stage 3 needs them). Their code is prepared (E33 code lane).
4. Laptop: L1 → L-A1 (after L1's 128³ replays) → L-A2. Cleanup per memory laptop-study-cleanup-policy after results are relayed.

## Autonomous improvement work (Sanaa's mandate)
- Allowed: fixes of defects found in any lane; checks; new diagnostic tests; candidate "tricks" toward stability (largest Δt), cost (f and wall at equal error) and accuracy — each as ONE change against the current base, in its own study folder (`experiments/X1_autonomous_improvements/`), with its ledger.
- Not allowed without Sanaa: anything in a spec's "withdrawn" list (E31 §0 Later items: one-pass clause, floor-band arms, stall2g on breadth by run, chord rebuilt every pass on TGV at its ceiling, heat-CG tolerance arms, limiter freeze, acoustic factor) — those belong to E33/E34/L-A at their scheduled time; changing any locked Table-1 element in E31 cells; changing f in any E31/E33 cell; adopting anything into the scheme.
- Resources: E31 lanes have priority on every GPU. X1 uses the laptop when L1/L-A are idle, and at most one mit_preemptable L40S job at nice ≥ 1000 when E31 queues are drained.
- Every result: consistency-checked, described (case, M×Δt_RK3 and value, Δx, window, f and wall), logged.

## Update 2026-10-13 afternoon (Sanaa; supersedes the order of work above)
- Order: E36 (exact-product base; spec v1.3) → E31 Stage 1 → Stage 2 → Stage 3 → Stage 4 → E33 (minus arms E36's §5.4 verdict drops) → E34 → E35 §2 → acoustics / ML. The FD variant stays as the record and comparison column.
- While Sanaa is away, E36's stops are READ-POINTS: batch 2 starts when batch 1 is in; the exact-base Stage-1/Stage-2 relaunch starts when batch 2 is in; the §5.4 verdict table is applied provisionally (held arms stay held, nothing deleted). An identity-check mismatch is a STOP. Deletions: list → her yes.
- Roles: Sonnet launches/fetches/monitors; Opus writes code. ORCD ≤ 1 call per lane per 30 min, no pollers.

## Binding (unchanged)
ORCD only via orcd_call.sh (no login retries); never JAX on the login node; float64; no clipping; never delete data except the laptop cleanup policy; no name-based kills; one change per cell; consistency check before any verdict; no co-author trailer; clean screen (only results, questions, decisions reach Sanaa); specs never edited.
