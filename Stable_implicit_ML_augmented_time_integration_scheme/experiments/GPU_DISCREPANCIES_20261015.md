# GPU discrepancies in cost, wall time and reproducibility — inventory, 2026-10-15

Question (Sanaa): "explain all of the GPU related discrepancies related to cost, wall time and reproducibility".

Scope. Everything is read from the repository: the lock-scheme campaign log, rulings and reports, the exact-product
study (its spec section 3 and its tables), the laptop robustness study, the cheap-wins screen, the late-September
cost inventory, the order-recovery, acoustic-factor and case-breadth studies, the numerics lane, the incident log and the
memory notes. Numbers I recomputed are marked "recomputed" and come from the local copies of the recorded entries
(`E31_lock_scheme/results/*/entries`, 1491 files) and `E31_lock_scheme/report/wins_cells.json` (124 cells). No run
was made, nothing on the cluster was touched.

Each section gives (a) what was seen, (b) the cause, marked established or suspected, (c) the impact on reported
results, (d) how it is handled now and whether that is enough. File references are at the end of each section.

Notation. $f$ = one evaluation of the discrete right-hand side; $t_f$ its wall; $t_{\rm tan}$ the wall of one exact
forward-mode tangent (a Jacobian-vector product); $n_p$ Newton passes; $n_K$ Krylov vectors; $W$ wall in seconds.
"Raw" = what the run did; "FD-equivalent" = the run re-priced as if its products had been finite differences.

---

## Summary table

| # | discrepancy | cause | impact | handling adequate? |
|---|---|---|---|---|
| 1 | tangent price: "3 f" (ruling text) vs 2.31–2.36 f (in-run) vs 2.11–2.90 f (standalone inventory) | established: different f code paths and limiter settings | none on verdicts; the superseded "÷3" reading would have changed heat-family f counts by 42–61 % | yes, after ruling 28 |
| 2 | FD-equivalent cost is a counterfactual, not a measurement | established (by definition) | FD-eq wall is 0–11 % below the real FD twin's wall at equal f | partly: label it, report raw beside it |
| 3 | FD-eq wall magnifies wall noise by $W_{\rm true}/W_{\rm eq}$ = 1.2–1.8 | established (algebra, verified) | 8 per-cell verdict labels flip between raw and FD-eq; one genuine reversal | no: the 2 % threshold sits inside the magnified noise |
| 4 | f counts omit the heat block, Krylov algebra and dispatch | established | same f, wall +20–26 %; f ratios vs RK3 understate wall ratios ~2.5× | partly: walls are reported, but some claims are f-only |
| 5 | multigrid fine-operator equivalents weight coarse levels by point count | suspected on GPU | multigrid savings may be overstated in counts | not yet: GPU cells pending |
| 6 | the only wall wins vs a comparator exist only under FD-eq | established | three cells vs the split at 1× | must be stated in the paper |
| 7 | GPU type: all L40S for the campaign, one H200 study elsewhere | established | absolute walls are L40S-specific; ratios transfer ~2 % (one study) | yes, with a stated hardware line |
| 8 | node / partition wall variation 1–8 % for identical work | established (size), suspected (split noise vs systematic) | small per-cell wall labels are unreliable | partly: lock verdicts safe, per-cell labels not |
| 9 | compile and warm-up | established | excluded from walls by design; dominates process time on short cells; one past 10× inflation (fixed) | yes, plus one unaudited risk |
| 10 | timing method and in-wall host overhead | established | Python dispatch and syncs are 15–35 % of our step wall, absent from the jitted comparators | yes as measured, but it is a structural handicap to state |
| 11 | preemption, restarts, bad nodes | established | recorded walls are from complete attempts, two exceptions | yes |
| 12 | per-user GPU cap and partition mixing | established | base and switch cells of one comparison ran on different partitions | partly |
| 13 | laptop / WSL walls | established | never reported | yes |
| 14 | logging and instrument overhead | partly measured | inert on results; wall overhead of the new per-step logging unmeasured | pending |
| 15 | GPU non-determinism without the deterministic flag | established | one heater cell converged in 1 of 4 runs | yes: flag on every entry |
| 16 | identity cell across GPU jobs | established within L40S | bit-equal printed scalars across 7 jobs, 2 partitions | yes within L40S; untested across GPU types |
| 17 | CPU vs GPU | established | round-off level differences; identical control flow on the tested steps | yes for mechanism replays |
| 18 | Windows vs Linux CPU | established; the record mislabels which residual differs by 1.6e-4 (resolved in item 18) | differ from step 3 at 4e-11 (G0) to 1.6e-4 (last-pass residual); platform-specific fingerprints | yes, with the corrected label |
| 19 | GPU norm vs offline numpy rescoring | established | 1e-16 relative | yes |
| 20 | GPU memory limits shaping the design | established | grid checks at 64³→128³ only; route changes in the inventory | yes, if stated |
| 21 | silent CPU fallback | established | none recorded (guarded) | yes |

---

## A. Cost accounting

### 1. The price of one exact tangent: "3 f", 2.34 f or 2.9 f?

(a) Observed.
- Ruling 25 (14 Oct) says "jvp costs 3 f instead of 1 [for] fd" and asks for "wall time and f calls /3".
- The runner measures the ratio in every cell: $t_{\rm tan}/t_f$ = median of 11 interleaved timings at the cell's
  initial state, same GPU. Recomputed over all 124 cheap-wins cells: **2.31 to 2.36**, median 2.34, per case
  within ±1 %. 64³: $t_f$ = 7.01–7.09 ms, $t_{\rm tan}$ = 16.3–16.6 ms. 128³: $t_f$ = 61.0–61.3 ms,
  $t_{\rm tan}$ = 143.6–144.0 ms. The slab table in the exact-product study shows 2.32–2.34 on every row.
- The late-September cost inventory measured the stock JAX-Fluids tangent on the strong-heater state at 128³:
  2.90 f with positivity limiters on, 2.11 f with them off; its $f$ was 43.2 ms against the runner's 61 ms on the
  same grid and GPU type.

(b) Cause: established in kind. The two measurements time different functions: the inventory times the stock
JAX-Fluids residual (its own term sets, WENO5-Z); the runner times the lane residual (linear upwind-5 wrapper,
heat flux, the stable tangent). "3 f" is the round figure from the earlier inventory. Why the runner's $f$ is 1.42×
the inventory's $f$ on the same grid is not explained in the repo (suspected: the wrapper's extra terms and the
different jit boundary).

(c) Impact. None on any verdict: every table uses the cell's own measured ratio. It matters only for the superseded
reading of ruling 25 (next item).

(d) Handling. Ruling 28 replaced the "÷3" reading by the spec's FD-equivalent rule (item 2). The two readings, written
out:

$$\text{÷3 reading:}\quad f_{\rm eq3}=f+n_{\rm tan},\qquad W_{\rm eq3}=W-\tfrac23\,n_{\rm tan}t_{\rm tan}$$
$$\text{FD-equivalent rule:}\quad f_{\rm eq}=2(n_p+1)-\delta+c_v n_K,\qquad W_{\rm eq}=W-n_{\rm tan}t_{\rm tan}+(f_{\rm eq}-f)\,t_f$$

with $c_v=2,\ \delta=0$ on the shock and Taylor–Green families and $c_v=1,\ \delta=1$ on the heat families. Since an
exact-product step does $n_f=n_p+1$ evaluations and $n_{\rm tan}=(n_p+1)+2n_K$ tangents, $f+n_{\rm tan}=2(n_p+1)+2n_K$:
**the two readings give the same f on the shock and Taylor–Green families and differ on the heat families.**
Recomputed (f only): $f_{\rm eq3}/f_{\rm eq}$ = 1.000 on the 93 non-heat cells and 1.42–1.61 on the 31 cells of the
strong heater, weak heater and hot bump. Walls: $W_{\rm eq3}/W_{\rm eq}$ = 0.90–0.97 (non-heat) and 1.05–1.10 (heat). One per-cell
label would flip (Kelvin–Helmholtz lowest stiffness 20× with E1 factor 1.0 plus the FFT preconditioner: 1.019
NEUTRAL vs 1.021 LOSS). Adequate: the withdrawn reading was removed from the tables before any verdict used it.

Sources: `E31_lock_scheme/spec/E31_rulings.md:104-119`; `E31_lock_scheme/LOG.md:1253`;
`E31_lock_scheme/code/e31_run.py:1275-1296, 1404-1414, 2183-2205`; `cost_step_count_run_stats/report/E2_report.md:28-40, 71-80`;
`E36_exact_product_variant/report/tables_e36.md:1042-1058`.

### 2. The FD-equivalent cost is a price, not a measurement

(a) Observed. The rule charges the exact-product run's own $n_p$ and $n_K$ at FD prices. Where a real FD twin exists
(same case, rung, reconstruction), the comparison is in the exact-product tables:
- Equal f, FD-eq wall below the real FD wall: slab 1× 95.7 vs 98.1 s (0.98), Taylor–Green P3 1× 94.3 vs 98.0 s (0.96),
  Taylor–Green 64³ 2× 35.5 vs 36.7 s (0.97), Kelvin–Helmholtz largest Mach 2× 49.0 vs 50.5 s (0.97),
  **strong heater 20× / 50× / 90×: 389.8 vs 437.6 s, 171.9 vs 188.4 s, 103.6 vs 115.5 s (0.89–0.91)**.
- A few rows go the other way by 1–2 % (Kelvin–Helmholtz largest Mach 20×: 10.3 vs 10.1 s).
- Weak heater: the real FD run did fewer f than the exact run is charged (466 vs 488 at 50×, 305 vs 323 at 90×,
  228 vs 245 at 300×, 4.5–7 %), because the exact products changed the iteration counts.

(b) Cause. Established for the f part (by definition the rule keeps the exact run's iterations; an FD run would have
its own). Suspected for the wall part: the FD product costs more than one $t_f$ in practice (the vector update
$u+\epsilon v$, the norm for $\epsilon$, a device sync), and the twins ran days apart on other nodes and runner
versions. The heater gap of ~10 % at identical f (about 15 ms per f on top of $t_f$ = 61 ms) is too large for node
noise alone (item 8).

(c) Impact. FD-eq wall flatters the exact-product variant against real FD runs by 0–4 % on most cases and ~10 % on
the strong heater. It does not affect comparisons where both sides are FD-eq (the cheap-wins screen). It does enter
the "gain at FD prices" columns against the FD variant.

(d) Handling. Rulings 26 and 28 make FD-eq the headline and print raw beside it. Adequate for "what the learned product
must beat", provided the text says that the column is a re-pricing, not a timed FD run. Not adequate for any claim
"exact products are N % cheaper than FD in wall" at the few-% level.

Sources: `E36_exact_product_variant/spec/E36_spec.md:57-67` (section 3);
`E36_exact_product_variant/report/tables_e36.md:50-54, 162, 541-545, 656-660, 964-968, 1081-1085, 1912-1929`;
`E36_exact_product_variant/LOG.md:28-33`.

### 3. The FD-equivalent wall magnifies wall noise

(a) Observed. When two cells do identical work (same f, tangents, passes) the FD-eq wall ratio departs from 1 more than
the raw wall ratio. With $W_{\rm true,arm}=W_{\rm true,base}(1+\varepsilon)$ and identical counts,

$$\frac{W_{\rm eq,arm}}{W_{\rm eq,base}}-1\;\approx\;\varepsilon\,\frac{W_{\rm true,base}}{W_{\rm eq,base}},$$

because the subtracted tangent time is computed from counts and does not carry the noise. Recomputed:
$W_{\rm true}/W_{\rm eq}$ = 1.19–1.44 on the 64³ non-heat cases, 1.40–1.82 on the heat cases and Taylor–Green 128³.
Check on three cells (the E1-factor arms, which changed nothing on those rungs): Taylor–Green late 10× raw +1.65 %
→ predicted +2.29 %, recorded +2.62 %; Kelvin–Helmholtz lowest stiffness 5× +1.52 % → +2.13 %, recorded +2.28 %;
hot bump 500× +1.42 % → +2.13 %, recorded +2.55 %. The remainder is the per-cell $t_{\rm tan}/t_f$ difference
(0.2–0.7 %).

(b) Cause: established (the algebra above; the residual is accounted for).

(c) Impact. Recomputed over the cheap-wins cells with the declared thresholds (LOSS above 1.02, WIN at or below 0.98):
**9 cells change label between raw and FD-eq wall.** Eight are noise at the threshold (e.g. Taylor–Green late 10×, E1
factor 1.0: raw 1.016 NEUTRAL, FD-eq 1.026 LOSS, with identical f, tangents and error). One is a real ranking reversal:
weak heater 90× with E1 factor 1.0 plus the FFT preconditioner, raw 0.979 (WIN) vs FD-eq 1.066 (LOSS). The E1 change
saved tangents (worth less after re-pricing) while the FFT preconditioner added heat-block time (kept in full), so the
two accountings rank it oppositely. No lock verdict changes: every switch also has losses far outside the band
(150× ceiling lost, error ×1.13–1.18, heater wall ×1.20–1.26).

(d) Handling. The report says "wall ratios of ±3 % are noise level" and rests the verdicts on the large losses; the
judge's thresholds stayed at ±2 %. Not adequate for per-cell labels: a FD-eq wall threshold should be at least the raw
noise times $W_{\rm true}/W_{\rm eq}$, i.e. about ±4–5 % on these cells, or the base should be re-timed in the same job.

Sources: `E31_lock_scheme/report/PRES1_LANDED_20261015.md:505-600`; `E31_lock_scheme/report/wins_cells.json`;
`E31_lock_scheme/LOG.md:1317-1323`.

### 4. f does not measure the whole step

(a) Observed.
- The f-count law excludes the heat block by design ("heat-CG iterations per $M^{-1}$ are reported as wall, not f").
  Measured wall split of a heater step: f 37–47 %, heat block 45–60 %, Krylov linear algebra 2–6 %, "other" (vector
  operations, Horner sums, Python dispatch, device syncs) 15–35 %. Near the 64³ ceilings GCRO orthogonalisation is
  34–42 % of the step wall.
- The FFT heat preconditioner leaves f, tangents and error unchanged and costs +20–26 % FD-eq wall on both heaters
  (e.g. strong heater 90×: FD-eq wall ratio 1.195 at identical counts).
- Comparators: RK3 and the split at 1× on the slab both do 1200 f; walls 7.6 s and 17.1 s. Our scheme spends about
  17 ms of wall per FD-eq f on the slab (95.7 s / 5634) against RK3's 6.3–6.5 ms per f, so at equal error our f ratio
  against RK3 understates the wall ratio by ~2.5× (slab, RK3 2×: f ratio 8.57, wall ratio 22.75).

(b) Cause: established (decomposition measured in the order-recovery study; the law's definition).

(c) Impact. Any cost claim stated in f alone understates our wall against RK3 by a factor of about 2–3, and cannot see
heat-block arms at all.

(d) Handling. Every table prints wall beside f. Adequate in the tables; the paper must not quote f ratios as cost
ratios against explicit comparators.

Sources: `E27_order4_recovery/report/C1_cost_decomposition.md:108-137`; `E31_lock_scheme/spec/E31_spec.md:76, 198`;
`E36_exact_product_variant/report/tables_e36.md:1073-1090`; `E31_lock_scheme/report/PRES1_LANDED_20261015.md:533-538`.

### 5. Multigrid preconditioner applications counted in fine-operator equivalents

(a) Observed. The new per-step logging counts each V-cycle level and converts to fine-grid operator equivalents by point
count, $\text{fine\_eq}=\sum_l n_l/8^l$ (exact in binary); one V-cycle is 4.6–5.1 fine applications; the 8³ coarse
level does 19 sweeps. The count was checked by an independent run-time callback count (18/18 equal).

(b) Cause of the concern: suspected, untested on GPU. Point-count weighting assumes a coarse application costs
$1/8^l$ of a fine one. On a GPU a 16³ or 8³ grid does not fill the device; its sweeps cost roughly a fixed launch and
sync time, not a fraction of the fine one. The counts are right; their conversion to wall is the open part.

(c) Impact. The lane's own estimate ("at most ~25–40 % off the step wall at the ceiling rungs") rests on operator
counts. If coarse sweeps are launch-bound, the real saving is smaller. Not in f, so it touches no f table.

(d) Handling. GPU cells with per-step records are deployed-ready; their walls will decide. Adequate if the verdict is
read from wall, not from fine_eq.

Sources: `X3_numerics_lane/code/item1_heatpc/PERSTEP_LOGGING_OK` (sections 2-3); `X3_numerics_lane/LOG.md` (review of item 1).

### 6. The accounting decides the only wall wins against a comparator

(a) Observed. In the exact-product tables, the cells where our FD-eq wall is below a comparator's at equal error are
three, all against the split at 1×: Taylor–Green P3 0.99, Kelvin–Helmholtz largest Mach 0.79, shocked cloud 0.78.
With the raw wall ($W_{\rm true}/W_{\rm eq}$ ≈ 1.19–1.42 on those cases) these become about 1.2–1.4, 0.94–1.1 and
1.04–1.1.

(b) Cause: established (re-pricing removes 15–45 % of our wall).

(c) Impact. "Our scheme beats the split in wall" holds only at FD prices and only at 1× on three cases; P3's 0.99 is
inside the noise of item 8.

(d) Handling. Consistent with the spec's own finding that exact products "save no wall". Adequate only if the paper says
which accounting a wall win uses.

Sources: `E36_exact_product_variant/report/tables_e36.md` (Table C1 of each case); `E31_lock_scheme/spec/E31_spec.md:132`.

---

## B. Wall time on the GPU

### 7. GPU type and partitions

(a) Observed. Every campaign job script pins `--gres=gpu:l40s:1` (mit_normal_gpu; mit_preemptable chains add
`-p mit_preemptable` and keep the pin). Recomputed: 1471 of 1491 recorded entries carry "NVIDIA L40S"; the other 20 carry
no GPU field (none carries another type); all 1491 carry the deterministic flag. The cost inventory recorded L40S on
five nodes (node3203, 3207, 3402, 3506, 3511), driver 590.48.01, 46 068 MiB. The only other card used is an H200 in the
higher-derivative cost study (one preemptable run): $t_f$ 11.4 ms on the H200 against 25.9 ms on the L40S for the same
configuration, 2.3× faster, while the derivative ratios transferred (2.55 vs 2.50, 7.66 vs 7.67).

(b) Cause: established (pinning decision: "mixing cards breaks the ratios"). The L40S has weak float64 throughput;
an H200 does not, so absolute float64 walls are strongly card-specific.

(c) Impact. All campaign walls are L40S walls. Ratio transfer across cards is shown for one kernel study only, not for
our full step (which carries Python dispatch and syncs, item 10).

(d) Handling. Pinned type; no cross-card mixing. Adequate. The paper should give the card, driver and JAX version and
not quote absolute seconds as general.

Sources: `E31_lock_scheme/code/e31_job.slurm:1-6`; `cost_step_count_run_stats/report/E2_report.md:2097-2122`;
`cost_step_count_run_stats/spec/COORDINATOR_DECISIONS.md:6`; `reports/campaign_summary_20260930.md:315-326`;
`E11_overnight_autonomy/report/WEEKEND_ORDERS_20261009.md:61`.

### 8. Node-to-node and partition variation for identical work

(a) Observed.
- The switch-off identity cell (Taylor–Green 64³ largest-Mach window, 10×, ramp plus steps) ran in 7 GPU jobs with
  bit-equal results (item 16). Its timed walls were not equal. Ramp (start) wall: 0.902–0.932 s in the mit_normal_gpu
  jobs, 0.970 s in the preemptable job that ran the residual-trial queue (+5 %). First three step walls:
  0.369–0.379 / 0.418–0.430 / 0.584–0.603 s on mit_normal_gpu, 0.393 / 0.445 / 0.633 s in that preemptable job
  (+5 to +8 %), 0.380 / 0.424 / 0.598 s in the other preemptable job.
- Cheap-wins cells whose switch did nothing (E1 factor on rungs where E1 never binds: identical f, tangents and error):
  raw wall ratio 0.984–1.017, mean about 1.004; FD-eq 0.979–1.027.
- Per-kernel timings ($t_f$, $t_{\rm tan}$) vary by less than 1 % across the same cells.

(b) Cause. Established: different nodes and partitions (base cells ran earlier on mit_normal_gpu; the switch cells
later, partly on mit_preemptable). Suspected: the variation lives outside the timed kernels (host dispatch, syncs,
CPU load on a shared node), since the kernels themselves are stable to <1 %. The skew of the inert-switch ratios
towards >1 suggests a systematic part (later runner version with more hooks, or node class), not only noise; this is
not established.

(c) Impact. Per-cell wall differences under ~3 % raw (~4–5 % FD-eq) are not interpretable. The 0.686× headline
(Taylor–Green P3 10×, E1 factor 1.0) is far outside this band and is carried by a 0.695× f ratio. The small labels
(1.020–1.027 LOSS, 0.979 WIN) are not.

(d) Handling. The report flags ±3 % as noise and does not let any lock verdict rest on it. Adequate for the locks; not
for per-cell labels. A cheap fix: re-time the base cell in the same job as its switches (interleaved replicas), or
record the node name in each entry (it is written only to the transient claim file today) so that walls can be
compared node-matched.

Sources: `E31_lock_scheme/results/R/entries/SMOKE__TGVm_64__x10__n{3,4,4+allst,7,8,9,21}.json` (recomputed);
`E31_lock_scheme/report/wins_cells.json` (recomputed); `E31_lock_scheme/code/e31_run.py:439`.

### 9. Compile time and warm-up

(a) Observed.
- Rule: walls are device-synced with compile and warm-up excluded. Implementation: one untimed, discarded step per step
  size (ramp sizes included; the ramp's warm-up time is recorded apart as `ramp_warm_s`), and one untimed call of $f$
  and of the tangent before the 11 timed pairs.
- Size of what is excluded, identity cell: ramp warm-ups 3.2–3.5 s and the step warm-up 0.42–0.45 s, against timed
  steps of 0.8–4.4 s; process time per entry 22–38 s. The case-breadth study: "2 min per entry including compile"
  for 30 s of march. The inventory records compile times of 8–58 s per kernel at 128³.
- Past failure: in the acoustic-factor study the step built new jitted closures every step, i.e. 25–30 s of XLA
  compile per step inside the timed region; the cell ran at 32 s per step against 2.8 s for the base. Found from the
  unit costs and fixed (jit-once kernels).
- The tight-solve mode includes compile in its walls; the code says its walls are not used (errors only).

(b) Cause: established.

(c) Impact. Reported walls are steady-state step walls. They understate time-to-solution for short runs (compile is
most of a short cell's process time) and they treat our scheme and the comparators alike (both exclude compile).
Remaining risk: a recompile inside a timed step (a new array shape, e.g. a growing Krylov basis) would inflate the
wall silently. No audit of per-step wall flatness exists for the main runner; the acoustic incident shows the class
is real.

(d) Handling. Adequate in design. Add one machine check: flag any cell whose per-step wall jumps by more than, say,
3× its median at constant counts (that is how the acoustic incident was found, by hand).

Sources: `E31_lock_scheme/code/e31_run.py:24-25, 900-911, 1275-1296, 2234-2263, 2399, 2524-2527`;
`E29_acoustic_factor_3D/LOG.md:353-360`; `E30_case_breadth/LOG.md:13`; `cost_step_count_run_stats/report/E2_report.md:28-100`.

### 10. Timing method and host overhead inside the wall

(a) Observed. Every timed region is `time.perf_counter()` around a call whose result passes through
`jax.block_until_ready` (`sync`). The step wall therefore includes the host side of the Newton loop: Python dispatch of
each kernel, the scalar norms that end each pass (a device-to-host transfer per norm), the Horner sums. Measured:
"other" = 15–35 % of a heater step. Diagnostic work (instruments, live-residual checks) is timed apart as `t_diag` and
subtracted. The RK3 and split comparators are single jitted steps with the same synced timing.

(b) Cause: established.

(c) Impact. Fair as a measurement of the code as it is, but a structural handicap of the Python-driven implicit loop
against a fused explicit step. The order-recovery study ranks "heat CG as one jitted loop" at up to −15–20 % wall with
no numerical change. Part of our wall disadvantage against RK3 is implementation, not method.

(d) Handling. Not addressed beyond the decomposition. Adequate if the paper states it; otherwise the wall comparison
with RK3 conflates method and implementation.

Sources: `E6_scheme_ml_free/code/e6_core.py:88-90`; `E15_final_config_validation/code/e15_gpu.py:487-546`;
`E27_order4_recovery/report/C1_cost_decomposition.md:108-137`; `E31_lock_scheme/code/DH/e31_dh.py:439-521, 705-735`.

### 11. Preemption, requeue, restarts and bad nodes

(a) Observed.
- One fresh process per entry; an entry is written only when complete; a preempted entry restarts from the top
  (attempt cap 3). So a recorded wall belongs to one complete attempt.
- Exceptions where segments are stitched: references and comparators that resume from a checkpoint (e.g. the weak
  heater's half-step RK3 resumed at 990); in the cost inventory the 128³ heater simulation's total wall
  (3.475e4 s) includes recomputed steps after a restart, against 3.221e4 s summed over stitched steps (+7.9 %).
- Successor jobs do not carry `--requeue` (sbatch rejected the environment form).
- Node faults: a node whose GPU failed `cuInit` let JAX fall back to CPU; the chain's GPU assertion refused to run
  (nothing recorded). Earlier, ten entries on a GPU-less node were recorded as errors and later moved to a superseded
  folder. A preemptable node ran out of GPU memory at context creation for a 128³ cell that runs on mit_normal nodes
  (shared or occupied GPU suspected).
- A preempted-and-requeued job and a rerun queued elsewhere could have written the same folder (caught, cancelled).

(b) Cause: established.

(c) Impact. No campaign wall is contaminated by a partial attempt. The comparator walls of resumed references and
the inventory's stitched simulation wall are the exceptions; the inventory reports both numbers.

(d) Handling. GPU-visibility assertion before any entry; live-job claims and skip-if-done prevent double runs; 128³
cells kept off preemptable nodes. Adequate.

Sources: `../../docs/INCIDENT_LOG.md` (qg-closure root), 2026-10-10 entries at lines 1705-1722, 1742-1749;
`E31_lock_scheme/LOG.md:402, 413, 430, 1375`; `cost_step_count_run_stats/report/E2_report.md:1048-1061`;
`E27_order4_recovery/LOG.md:405-418`.

### 12. Per-user GPU cap, partition mixing, priority

(a) Observed. mit_normal_gpu allows 2 GPUs per user (jobs held as `QOSMaxGRESPerUser`); mit_preemptable allows 4 more,
at lower priority (about 47k against 257k), with preemption by requeue. Work moved between partitions to get through
the cap. In the cheap-wins screen the base cells and the switch cells ran on different partitions and days. 23 of 113
switch cells (the ceilings) never ran because the successor job vanished from the scheduler. `nice` changes queue order
only.

(b) Cause: established.

(c) Impact. Adds the partition component of item 8 to every cross-job wall ratio; missing ceiling cells left three
switches judged without their ceilings (no verdict depends on them, as each switch already had final losses).

(d) Handling. Logged; no wall is compared across partitions knowingly except in the cheap-wins screen. Partly adequate
(see item 8's fix).

Sources: `E31_lock_scheme/LOG.md:377-413, 1225`; `E31_lock_scheme/report/PRES1_LANDED_20261015.md:540-552`;
`E11_overnight_autonomy/report/WEEKEND_ORDERS_20261009.md:61`.

### 13. Laptop and WSL walls

(a) Observed. Laptop runs are CPU, loaded, below-normal priority or `nice -n 10`, and under WSL since jaxlib was blocked
on Windows; laptop $t_f$ was 1.12 s (4 cores, loaded) against 7 ms on the GPU; the WSL identity cell took 211 s against
356 s on Windows.

(b) Cause: established.

(c) Impact: none. The laptop robustness study reports f and counted f-equivalents only ("wall is not compared across
machines"); the slope-origin study reports no costs.

(d) Handling. Adequate, and it is why queue-runner contention on the laptop (killed or paused saves) never touched a
reported number.

Sources: `E35_robustness_cost_arms/spec/E35_spec.md:50`; `E35_robustness_cost_arms/LOG.md` (15:49 entry);
`X1_autonomous_improvements/LOG.md:17-22`; `E35_robustness_cost_arms/WSL_RUNNER_READY.md:16`.

### 14. Logging and instrument overhead

(a) Observed. Per-pass instruments on the WENO cells (weight moves, beta sign flips, HLLC branch changes) and the
live-residual checks are timed apart and subtracted, and they leave $f$ and the tangent bitwise unchanged (asserted per
cell). The new per-step operator logging was shown inert on results (bitwise on 5 steps, CPU), and its GPU check is
"errors equal to all digits"; its wall overhead has not been measured.

(b) Cause: n/a (open measurement).

(c) Impact. None on results; possible small wall bias in the logged cells.

(d) Handling. Pending: compare the step walls of the logged Jacobi cells with their recorded unlogged twins when they land
(same counts expected).

Sources: `E31_lock_scheme/code/e31_run.py:748-760, 1862-1891`; `X3_numerics_lane/code/item1_heatpc/PERSTEP_LOGGING_OK` (section 3).

---

## C. Reproducibility

### 15. Without the deterministic flag, GPU runs are not reproducible

(a) Observed. Before the flag: the strong heater's predictor residual at step 2 took two values between processes on
the same node, 226.680910395 and 226.680906808 (relative 1.6e-8), and the 1000 h_RK3 cell, which sits on the 1e-3
floor, converged in 1 of 4 runs. The determinism test then gave: flag on, two runs bitwise equal
(G0 404.6852414600889, G/G0 0.02025451079335811); flag off, they differ (0.020223496736 vs 0.020223421739).

(b) Cause: established — XLA's default GPU reductions are order-dependent; `--xla_gpu_deterministic_ops=true`, set in the
environment before JAX is imported, removes that.

(c) Impact. Any pre-flag pass/fail verdict near a threshold could flip between runs (the incident log's standing rule:
replicate threshold verdicts).

(d) Handling. Every campaign driver asserts the flag before the first entry; 1491 of 1491 recorded entries carry it.
References without the flag were rerun. Adequate. Not tested: whether arms that call cuFFT (the FFT preconditioner, the
acoustic FFT conditioner) are bit-reproducible under the flag; no replica pair of those exists.

Sources: `../../docs/INCIDENT_LOG.md:1505-1525` (qg-closure root); `E27_order4_recovery/LOG.md:86, 243-244`; `E27_order4_recovery/GATE_STATUS.md:170-172`;
`E31_lock_scheme/code/e31_run.py:58, 2659`; `E31_lock_scheme/LOG.md:10, 23`.

### 16. The switch-off identity cell across GPU jobs

(a) Observed. The cell must read 5.2186e-9 / 5.3447e-9 / 5.4845e-9 at units 10 / 20 / 30 before a chain may continue.
Recorded values, recomputed from the entries: **5.218646823913908e-09 / 5.344722958653048e-09 / 5.484508254404822e-09
in all 7 GPU jobs** (12 to 15 Oct; job ids 25665810, 25741503, 25844035, 25873105, 25879404 on mit_normal_gpu,
25890346 and 25890347 on mit_preemptable), and unit 40 = 5.608360123377856e-09 wherever recorded. The per-step G0 and
post-pass residual norms are equal to the last printed digit as well (e.g. G0 1.1529908995657093e-05,
‖G_1‖ 5.656410879591188e-08). Runner versions changed between the jobs (every addition off by default).
Configuration variants differ as they should: the exact-chord smoke reads 5.218646870e-09 / 5.344722711e-09 (a
different product, not a reproducibility failure).

(b) Cause: established within L40S: deterministic reductions plus unchanged default code paths.

(c) Impact. Strong evidence that recorded errors are reproducible across jobs, nodes and the two partitions on L40S.

(d) Handling and limits. Adequate as a gate. What it does not prove: (i) it compares printed float64 scalars, not a
hash of the state (hashes are compared only in the CPU fingerprints); (ii) the node name is not in the entry, so
"different nodes" is inferred from different jobs; (iii) no identity run on another GPU type or driver; (iv) it covers
the shock/Taylor–Green default path only, not the heat block's FFT or multigrid arms. Bitwise equality across GPU
types is not expected (different reduction trees), so a cross-card run should be read with a tolerance.

Sources: `E31_lock_scheme/results/R/entries/SMOKE__TGVm_64__x10__n*.json` (recomputed); `E31_lock_scheme/LOG.md:745, 901, 1363, 1462`;
`E31_lock_scheme/spec/E31_rulings.md:125`.

### 17. CPU against GPU

(a) Observed.
- Blast 64³ 1× (linear), laptop CPU rerun to its failing step against the GPU record: all 13 steps have the same
  passes, closing clause and inner iterations, including the failing step 12; G0 differs by at most 1.85e-11 relative,
  residual norms by at most 1.0e-5 relative (median 2.3e-6).
- Identity cell on the laptop CPU: error at unit 20 = 5.344723190e-9 against 5.344722959e-9 on the GPU (4.3e-8 relative).
- Taylor–Green check in the autonomous lane: G0 agrees to 1e-10 relative, same passes, inner, f, heat-CG per $M^{-1}$.
- Blast WENO5-Z 1×: the laptop save trajectory fails at step 201 with the same clause as the GPU cell.

(b) Cause: established — different reduction order and libraries, round-off amplified by the Newton solve (residual norms
after a pass are 1e-3 to 1e-6 of G0, so their relative difference is larger).

(c) Impact. CPU replays reproduce the control flow and the failure; they do not reproduce GPU bits.

(d) Handling. Mechanism studies replay saved CPU steps (the base replay must equal the saved CPU step bitwise); verdict
quantities come from the GPU records. Adequate.

Sources: `E35_robustness_cost_arms/results/save/B264_x1.json` (recomputed); `E35_robustness_cost_arms/code/e35_save.py:1-14`;
`E36_exact_product_variant/LOG.md:46, 150`; `X1_autonomous_improvements/LOG.md:17`.

### 18. Windows against Linux (WSL) CPU

(a) Observed. Same code, same pinned versions (jax / jaxlib 0.11.2, numpy 2.5.3), identity item on the laptop: steps 1 and
2 bit-identical (state, $f$ and slope hashes, G0, all norms); step 3 (after the step-size switch) differs, same clause,
passes, inner and f. The numerics lane's combined runner showed the same pattern (steps 1–2 bitwise, step 3 differs).
**Label error in the record, resolved (amended 2026-10-15).** The record says "max relative diff 1.6e-4 on
G_norms_true[1] (5.65643e-08 vs 5.65643e-08, 6th digit)". Recomputed from the two stored step-3 records
(Windows: `E35_robustness_cost_arms/results/checks/id/TGVm_64_x10_a.json`, fingerprint 3, written 14 Oct 20:57;
WSL: `E35_robustness_cost_arms/data/e31/steps/E35ID__TGVm_64__x10__base/step_00002.json`, written 15 Oct 12:58 while
Windows jaxlib was blocked, hence by the WSL run; its log is `E35_robustness_cost_arms/logs/idrun_TGVm_64_x10_base_1877.log`):

| quantity (step 3) | Windows | WSL | relative difference |
|---|---|---|---|
| G0 = G_norms_true[0] | 1.1529914441541007e-05 | 1.152991444201201e-05 | 4.1e-11 |
| G_norms_true[1] (after pass 1) | 5.6564272532375385e-08 | 5.6564305714649815e-08 | 5.9e-7 |
| G_norms_true[2] (after pass 2) | 4.154266636808967e-10 | 4.1535994594819927e-10 | 1.6e-4 |
| e_raw_final | 8.031039658319402e-10 | 8.031038817095329e-10 | 1.0e-7 |
| error at unit 20 (run logs) | 5.344723189821372e-09 | 5.344723040989869e-09 | 2.8e-8 |

Verdict: the "6-digit agreement" description of G_norms_true[1] is right (5.9e-7). The 1.6e-4 is real but belongs to
G_norms_true[2], the last-pass residual (3.6e-5 of G0, where round-off is amplified most); the record attached it to
the wrong index. G0 and e_raw_final match the record's "1e-10" and "1e-7".

(b) Cause: established in class (different BLAS/FFT summation order between the Windows and Linux CPU builds), not a code
difference. Magnitudes: table above.

(c) Impact. Laptop fingerprints are platform-specific: a Windows-made fingerprint cannot serve as the identity reference
for a WSL run from step 3 on. No reported number is affected (laptop results are mechanism only).

(d) Handling. A platform sidecar marker is written per result folder; a same-platform switch-off identity is pending.
Adequate, with the record's index label corrected as above (the record file itself is not edited here).

Sources: `E35_robustness_cost_arms/WSL_RUNNER_READY.md:10-15`; `X3_numerics_lane/code/item1_heatpc/PERSTEP_LOGGING_OK` (section 3);
`E35_robustness_cost_arms/LOG.md` (15:03 entry).

### 19. GPU in-run errors against offline rescoring

(a) Observed. Offline rescoring (numpy, CPU) of saved states against the references matches in-run GPU errors to 1e-16
relative (e.g. 6.924331316630904e-9 vs 6.924331316630903e-9); on CPU-made errors it is bitwise.

(b) Cause: established — reduction order of the norm.

(c) Impact: none.

(d) Handling. The tables stop on any in-run vs rescored difference above 1e-12. Adequate.

Sources: `E31_lock_scheme/LOG.md:158`; `E36_exact_product_variant/LOG.md:63-65`.

---

## D. Memory and other GPU-related constraints

### 20. GPU memory limits that shaped choices

(a) Observed.
- XLA's default 75 % memory fraction made the 128³ linearization plus its apply run out of memory on the 46 GB L40S;
  every job sets the fraction to 0.95 (and preallocation off).
- A 256³ grid does not fit (about 200 GB estimated; one state 671 MB, 200 Krylov vectors 134 GB), so the grid checks of
  the heaters use the coarser pair 64³ → 128³.
- In the cost inventory the Arnoldi runs at 128³ fell back from the linearized operator to plain tangents on memory
  exhaustion (16 rows), which changes the timed code path; each row records its operator mode.
- Higher-derivative ladders ran out of memory at order 3–4 on the L40S (17–125 GB requested); the H200 run reached
  order 3 and still failed at order 4 (57–84 GiB).
- The frozen-weight WENO arms hold 192 MB of weights per set at 64³ and about 1.5 GB at 128³.

(b) Cause: established.

(c) Impact. Grid-convergence statements for the heaters rest on one refinement pair; inventory timings of fallback rows are
of a different route (labelled).

(d) Handling. Recorded per row; OOM recorded rather than moved to another card. Adequate if the paper states the grid
pair.

Sources: `cost_step_count_run_stats/report/E2_deviations.md:4-5`; `E31_lock_scheme/LOG.md:989, 1042`;
`reports/campaign_summary_20260930.md:303-322`; `E36_exact_product_variant/LOG.md:111, 126`.

### 21. Silent CPU fallback

(a) Observed. JAX falls back to the CPU without error when the GPU fails to initialise (seen once, `cuInit` failure).
On the laptop, Windows Smart App Control blocked jaxlib after a restart and every JAX item failed in about 65 s.

(b) Cause: established.

(c) Impact: none on recorded results (the guard refused to run; the laptop items produced nothing).

(d) Handling. Every GPU chain asserts `jax.devices()[0].platform == "gpu"` before any entry and records the device kind;
the laptop runner checks that the jaxlib native module loads before each item; laptop work moved to WSL. Adequate.

Sources: `E31_lock_scheme/code/e31_job.slurm:31`; `E31_lock_scheme/LOG.md:430`;
`E35_robustness_cost_arms/LOG.md` (12:55 entry).

---

## Consistency check (lesson L003)

- The FD-eq noise magnification (item 3) was checked against the independent per-cell data: predicted from the raw ratio and
  $W_{\rm true}/W_{\rm eq}$, recorded within 0.2–0.4 % (explained by the per-cell $t_{\rm tan}/t_f$).
- Correction (amended 2026-10-15, after a coordinator L003 stop). My hand-back summary said the ÷3 vs FD-equivalent
  equality "holds exactly (ratio 1.000) on all 124 cells", which contradicts item 1. The correct statement, with its
  population: the compared quantity is **f only** ($f_{\rm eq3}=f+n_{\rm tan}$, each tangent priced at 1 f, against the
  FD law $f_{\rm eq}$; the tangent price 2.34 vs 3 enters only the walls). $f_{\rm eq3}/f_{\rm eq}$ = 1.000 exactly on the
  **93 non-heat cells** (Taylor–Green 64³ late window, 64³ largest Mach and 128³; both Kelvin–Helmholtz states; slab;
  cloud; blast), as the step laws require, and **1.42–1.61 on the 31 heat-family cells** (strong heater, weak heater,
  hot bump), where $c_v=1$ and $\delta=1$ make the FD law cheaper than $f+n_{\rm tan}$. The walls differ on all 124 cells
  ($W_{\rm eq3}/W_{\rm eq}$ 0.90–0.97 non-heat, 1.05–1.10 heat). Item 1 already said this; the hand-back line was wrong.
- The FD-eq accounting identity itself holds where it must: a linear-plus-exact slab cell with the FD cell's passes and inner
  gives FD-eq f equal to the FD cell's recorded f (5634 = 5634; 958 = 958).
- The node-variation estimate (item 8) uses two independent sources (identical-result identity cells; inert-switch cells);
  both give a few-% band, and the stable kernel timings (<1 %) are consistent with the variation lying outside the kernels.
- The record contradiction in item 18 (1.6e-4 vs a 6-digit match) is resolved from the stored values: the 1.6e-4 is on
  G_norms_true[2], not [1] (table in item 18).

---

## What this means for the paper's cost and timing claims

1. **State the accounting with every cost number.** The headline cost is the exact-product run re-priced at FD prices
   (rulings 26, 28). Say so, give the formula, and print the raw (timed) cost beside it. The re-priced wall sits 0–4 %
   (strong heater ~10 %) below a timed FD run at equal f.
2. **Do not quote f ratios as cost ratios against RK3 or the split.** At equal error our wall ratio is roughly 2–3× our
   f ratio, because the heat block, Krylov algebra and host dispatch are outside f.
3. **Wall wins against a comparator are thin.** The only cells where our wall beats a comparator at equal error are three
   cells against the split at 1×, under FD-eq accounting; under timed wall they disappear or become ties.
4. **Treat wall differences below ~3 % (raw) or ~5 % (FD-eq) as noise** unless both cells were timed in the same job. The
   0.686× Taylor–Green P3 result is well outside that band and is also visible in f (0.695×).
5. **Give the hardware line:** NVIDIA L40S (46 GB), driver 590.48.01, JAX / jaxlib 0.11.2 with the CUDA-13 plugin,
   float64, deterministic GPU reductions, walls device-synced, compile and warm-up excluded, Python-driven Newton loop.
   Absolute seconds are card-specific (an H200 ran 2.3× faster on $f$).
6. **Reproducibility claim that the data support:** with deterministic reductions, results are bit-reproducible across
   jobs, nodes and partitions on L40S (the identity cell, 7 jobs); CPU replays reproduce the control flow and failures to
   round-off; nothing is claimed across GPU types.
7. **Before the paper:** re-time the cheap-wins base cells in the same jobs as their switches (or record node names);
   add a per-step wall-jump check for recompiles; measure the multigrid arm's wall rather than its fine-operator count;
   correct the Windows/Linux record's index label (the 1.6e-4 is on the last-pass residual, item 18).
