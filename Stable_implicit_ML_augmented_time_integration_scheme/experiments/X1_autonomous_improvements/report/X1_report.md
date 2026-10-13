# X1 — autonomous improvements: report (for Sanaa; nothing adopted)

Status: in progress (2026-10-12). The ledger is `IDEAS.md`; the chronology is `LOG.md`.
Every laptop cell is one change against Table 1 of E31 v2.2. Each runs through E31's own runner (`e31_run.py`, imported
read-only) on the laptop CPU. It is compared with a laptop base cell of the same case and M.

## 1. Where the step's wall goes (Stage-0 cells, GPU, read from the per-step phase timers)

Shares of the scheme-step wall, summed over each cell's steps (`E31 results/{R,S}/entries`):
- f = counted f × the cell's measured $t_f$;
- A = chord applications (FD products + Horner);
- M⁻¹ = heat block;
- orth = GCRO time outside A and M⁻¹ (orthogonalisation, least squares, appends).

| cell (Δt = M Δt_RK3) | f | A | M⁻¹ | orth | ms per M⁻¹ | ms orth per inner it | kept pairs (max) |
|---|---|---|---|---|---|---|---|
| strong heater 128³, 90× | 39 % | 16 % | 34 % | 1 % | — | 8 | 4 |
| strong heater 128³, 1500× | 14 % | 14 % | 72 % | 7 % | 433 | 42 | 57 |
| weak heater 128³, 540× | 21 % | 18 % | 63 % | 6 % | 300 | 29 | 25 |
| Taylor–Green 128³, 20× | 47 % | 44 % | 34 % | 5 % | 121 | 18 | 12 |
| Taylor–Green 128³, 120× | 30 % | 37 % | 48 % | 14 % | 200 | 56 | 59 |
| Taylor–Green 64³, 40× | 24 % | 28 % | 55 % | 13 % | — | 8 | 37 |
| Taylor–Green 64³, 80× | 15 % | 19 % | 41 % | 40 % | 39 | 39 | 200 |
| Taylor–Green P3 64³, 150× | 15 % | 18 % | 48 % | 34 % | 46 | 33 | 200 |
| Kelvin–Helmholtz 64³ (low stiffness), 50× | 15 % | 19 % | 38 % | 42 % | — | 41 | 200 |

The A share contains f, so the columns do not sum to 100 %.

Reading:
- (i) From 10–20× up, the heat block is the largest single cost: 34–77 % of the step wall in every cell at or above 10×.
- (ii) Inside it, the frozen-κ operator itself is a small part. Taylor–Green 128³ 20×: 0.33 s of 1.44 s per step. The rest is CG vector work, mostly on complex arrays (~1.3 of ~2.3 ms per CG iteration).
- (iii) On 64³, orthogonalisation reaches 33–42 % once the kept space fills its 200-pair cap (cells at or near the ceilings).
- (iv) Below 10×, f is 40–59 %, and the S family's chord products are 60–75 % of its f.

These numbers set the targets of ideas 2–6.

## 2. Ideas and verdicts

| idea | verdict | evidence |
|---|---|---|
| 1. E1 factor 0.1 → 0.3 | offline what-if positive; run pending | §3 |
| 2. item 3 on S | pending (laptop queue) | — |
| 3. item 5 on S | pending | — |
| 4. block orthogonalisation in GCRO | code written (`code/x1_gcro_block.py`); unit test and step A/B pending | — |
| 5. CG vector-pass fusion | deferred (GPU only) | §1 (ii) |
| 6. FFT-preconditioned heat CG | pending (laptop: iteration counts) | — |
| 7. kept-space cap at 128³ | deferred (GPU memory) | — |

## 3. Idea 1 — E1 factor: exact offline what-if (`code/x1_e1_whatif.py` → `results/e1_whatif.json`)

Method:
- For every accepted step of the 62 Stage-0 base cells (GPU), take the earliest pass j < k at which E1 with $\hat s\le F\,e_{\rm raw}$ would have accepted. The guard $\lVert G_j\rVert\le c\lVert G^0\rVert$ must also hold there.
- Up to pass j the iterates are identical, so this step's saving is exact: $2(k-j)+c_v\sum_{i>j}n_{K,i}$ f.
- The changed $u_{n+1}$ alters later steps. Only a run shows that, and its error.

Largest whole-cell f savings (start included):

| cell | F = 0.3 | F = 1 | skipped update / $e_{\rm est}$ (median), F = 0.3 / 1 |
|---|---|---|---|
| Taylor–Green P3 64³, 10× (2.73e-3) | −22.1 % (29 of 39 steps) | −28.3 % | 0.11 / 0.12 |
| Taylor–Green P3 64³, 20× (5.46e-3) | −19.7 % | −29.6 % | 0.25 / 0.34 |
| Kelvin–Helmholtz max Mach 64³, 5× (5.63e-4) | −18.3 % | −18.3 % | 0.29 / 0.29 |
| strong heater 128³, 450× (1.26e-3) | −3.1 % | −17.2 % | 0.008 / 0.014 |
| weak heater 128³, 300× (6.93e-3) | 0 | −19.3 % | — / 0.46 |
| weak heater 128³, 90× (2.08e-3) | −2.6 % | −12.5 % | 0.06 / 0.12 |
| Taylor–Green 128³, 40× (4.08e-3) | −5.4 % | −19.0 % | 4.1 / 3.6 (skipped update larger than $e_{\rm est}$) |

- No change at 1–2× on any case (S0 accepts first).
- No change on Taylor–Green 128³ / 64³ at 10–20×: there $\hat s/e$ on the pass before acceptance is median 12–25. That pass is real work.

## 4. Laptop cells

- Harness check: X1|TGVL_64|x10|base, two intervals. It reproduces the GPU Stage-0 cell exactly: passes, inner its, n_f and heat CG per M⁻¹ on every step; G⁰ to 1e-10 relative.
- X1|TGVm_64|x10|base, full 400-unit window: f_total 1122, equal to the GPU cell's 1122; error 6.913e-9 against the E31 lane-DS RK3 h/4 reference at 400 units.

Laptop walls are a loaded CPU: they are not compared with GPU walls.

(Arm results are added here as they complete.)

## 5. Deletion list (not executed — coordinator order 2026-10-13)

Nothing is deleted until Sanaa rules. Candidates for the laptop cleanup after results are reported: data/ref (14 reference states, ~147 MB), data/exp (two state folders, 30 MB), data/steps and data/states (per-step JSONs and end states written by the cells), data/smoke. Kept regardless: code, logs, results/entries, report, LOG, IDEAS.
