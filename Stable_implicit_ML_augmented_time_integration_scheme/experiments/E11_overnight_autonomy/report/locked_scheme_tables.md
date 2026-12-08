# Locked scheme ("Table 1"): which runs match, ceilings, f-count law, comparisons

Written 2026-10-12 from the synced local records only. No job launched. Nothing committed.

**Path shorthand.**
- `E27/` = `experiments/E27_order4_recovery/`, `E29/` = `experiments/E29_acoustic_factor_3D/`, `E30/` = `experiments/E30_case_breadth/`.
- "entry" = one cell JSON under `<lane>/results/<folder>/entries/`.
- Every number below is read from an entry, a lane code file, or a test-summary part (`E11_overnight_autonomy/report/test_summary/part_{A..E}_*.md`, cited as "Part X §n").
- Numbers I computed are marked "(derived)", with the formula.

**How the audit was done.**
- I read 266 cell entries: every `NEW`, `P2`, `PC`, `TL`, `ALT`, `TFORM`, `C1_*`, E29 `base` and E30 `OURS` cell.
- For each entry, the configuration was read from the entry's own fields (`set_info.set` / `base`, `heat_form`, `cfg`, `conf`, `guard`, `band`, `start`, `c1`, `recon`, `x64`, `clipping`, `xla_flags`). Where an entry does not store a field, it was read from the code that wrote the entry (cited).
- Every step was checked from its own record: `G_norms_true`, `e1_log` (`floor`, `band_armed`, `band_rescue_pass`, `o2_stall_deferred`), `stop_fired`, `passes`, `inner_its_per_pass`, `n_f`, `f_by_purpose`, `item5_applied`.

---

## 0. Verdict in one table

"Match" means every locked element agrees, or a mismatch is proven a no-op from the records (equivalences (a) and (b), §1.2).

| case | run matching Table 1? | denominator | why / why not |
|---|---|---|---|
| strong heater 128³ | **YES**: `E27/results/C1_hb` 90/450/1000/1500× (and C1_ts1 90/450/1000×) | pe_run | Band ON but never fired. stall2g, ts1, T-form 6c, items 1/3/5, τ_in 3e-2, c 1e-3, deterministic: all as locked. pe_pfloor + ts1: `C1_pf_ts1` 90/450× are equivalent; 1000× is not. **Errors are withheld:** the locked reference check fails on this case (§4.2, STOP 1). |
| weak heater 128³ | **YES**: `C1_hb` 90/300/540× | pe_run | As above. **No pe_pfloor + ts1 cell is equivalent:** `C1_pf_ts1` 90× and 300× have floor-clause acceptances, where stall2g could differ. |
| hot bump 64³ | **CONDITIONAL**: `C1_pf_tsr` 200/500/1000× | pe_pfloor | The 30 scheme steps are proven equivalent. The 7–8 ramp steps of the start record no ‖G‖ history, so stall2g's divergence guard cannot be excluded there. **No pe_run + tsr cell exists.** |
| Taylor–Green 128³ | **YES**: GATE_TP 10–200× and P2 150/200× (pe_pfloor); GATE_T 2–200× (pe_run); E29 `base` 10–200× on the 1200-h window (pe_pfloor); TL 300–800× (pe_pfloor, failures) | both | Gate-rule cells have no non-monotone pass, so they are bit-identical under stall2g. The band never fired anywhere. |
| Taylor–Green 64³ | **YES, one cell**: `GATE_T` 20× | pe_run | No pe_pfloor cell exists. The O2 "S64" cells use production 6c, which is a mismatch. |
| Taylor–Green P3 64³ | **YES**: E30 `OURS` 1–100× | pe_pfloor | E30 ran the gate rule, not stall2g. No step had a non-monotone pass, and the band never fired. |
| Kelvin–Helmholtz 64³, lowest stiffness (KHr) | **YES**: 1–50× | pe_pfloor | The 100× failure is a floor failure, so it is NOT equivalent: stall2g might pass it. |
| Kelvin–Helmholtz 64³, largest Mach (KHm) | **YES**: 1–100× | pe_pfloor | At 5×, step 68 stalls only on the pass that E1 accepts. That pass is identical under stall2g (§1.2 (b)). |
| slab with pressure 64³ | **YES (robustness only)**: completions 1/2/10/20×, failures 50/100× (both before the solve) | pe_pfloor | The 5× failure is a floor failure, so it is NOT equivalent. **Reference not converged: no errors.** |
| shocked cloud 64³ (BLOBcm) | **YES on every locked element**: 1–50× completions, 100× failure (before the solve) | pe_pfloor | The reconstruction for family K is still "pending" in Table 1. These cells used linear upwind-5. The late-state cloud (BLOBcr) ran only its reference. |
| blast 64³ | **NO completed run**. Equivalent failures only at 10/20/50/100× (non-finite before the solve). | pe_pfloor | The 1/2/5× failures are floor failures, so they are not equivalent. **Reference not converged: no errors.** Reconstruction for K is pending. |

**No case has a run on the pe_run denominator outside the heaters and Taylor–Green (128³ and 64³). No case except Taylor–Green 128³ has runs on both denominators.**

---

## 1. Table 1 element by element: where each was checked

### 1.1 Element checklist (the same for all cases unless stated)

| Table 1 element | record field / code checked | result |
|---|---|---|
| step equation, L exact heat Jacobian with κ′ at u_n, N = f − Lu, float64, no clipping | `arm_desc`, `x64: true`, `clipping: "none"`, `unit.kappa_patch: null`, `unit.variant: null` (all 266 entries) | as locked, every cell |
| FD slope ε = 1e-7(1+‖u‖)/‖f‖ | `arm_desc` ("FD slope eps = 1e-7(1+\|u\|)/\|f\|"); `E10_step_reuse/code/e10_reuse.py` `jfd` (`S8.EPS_C`) | as locked; the ε arms (E30 `VAR …eps01/eps10`) are excluded |
| weights polynomial-exact; pe_run vs pe_pfloor | `set_info.set`, or `base[0]` (O2 entries), or `e29_set` (E29) | GATE_T, C1_hb, C1_ts1: pe_run. GATE_TP, C1_pf_ts1, C1_pf_tsr, P2, TL, E29, E30: pe_pfloor |
| heat block: 6c in **temperature** form | `heat_form: "T"`; O2 `base: ["pe_pfloor","T"]` (asserted in `E27/code/o2_cg.py` l.~283); E29 `install_heat_wrapper(tform=True)` (`E29/code/e29_gpu.py` l.241/266) | T form in every cell listed in §0. `results/GATE` (and the O2 `CELL…TGVL_64` cells) are **production** 6c: excluded |
| one factor per pole (pe_pfloor: complex pairs + real) | `mheat_counts.n_cplx_solves` > 0 for pe_pfloor cells (e.g. P2 H1 1000×: 314 real / 628 complex solves); pe_run: real only | as locked |
| frozen-κ Jacobi-CG τ_CG = 1e-3 | `cfg.tau_cg` / `tau_cg` | 1e-3 in every cell of §0. C1_hb_cg4 (1e-4), C1_ts1_cg5 (1e-5), C1_pf_ts1_cg2 (1e-2), PC (1e-5) are excluded |
| one exact-L Richardson correction per factor | `c1.heat_rich` (default True, `E27/code/c1_gate.py` l.378) | on, except C1_pf_ts1_norich (excluded) |
| Jacobi (not FFT) heat CG | `c1.heat_pc` | Jacobi, except C1_hot_fft (excluded) |
| SBDF2 predictor, exact L, FGMRES 1e-3; hot bump u⁰ = u_n | `cfg.pred = "exactL_pc"`, `cfg.tau_P = 0.001`; FGMRES(10) per `E8_implicit_slope_first_march/code/e8_step.py` `pred_exactL_pc` docstring; hot bump arm `ii5g` ("u0 = u_n") | as locked |
| true residual G (2 f) | `f_by_purpose.res_base` + `res_slope` (§3) | as locked |
| chord frozen at u_n; H 1 f/vector (item 3); S 2 f/vector; K rebuilt every pass, 2 f/vector | `conf.items`; `f_by_purpose.prod2` (0 for H, = prod1 for S/K); K arm `b`: `n_refresh` = passes (e.g. cloud 20× steps: n_refresh 2 = passes 2) | as locked. Arm b also **clears the kept space at each rebuild** (`E12_cheap_variant_decisive/code/e12_gpu.py` l.71). That follows from the rebuild; Table 1 does not mention it |
| GCRO(10), kept space (item 1), item 2 off, caps 10/100 | `cfg.restart = 10`, `outer_cap = 10`, `inner_cap = 100`; `conf.items` ∌ 2 | as locked |
| H: item 5, τ_in 3e-2; S, K: τ_in 3e-3 | `conf.items` [1,3,5] / [1]; `conf.tau_in` 0.03 / 0.003 | as locked (H = arms `g`, `ii5g`; S = `gt`; K = `b`) |
| guard c = 1e-3 (H, S), 1e-2 (K) | `guard.c` | as locked |
| stop rule E1 + fail-safe + **stall2g** | `c1.stall2g` (C1_hb), entry id `…stall2g` (P2, TL; `o2_cg.make_stall2(guard=True)`) | stall2g: C1_hb, P2, TL. **All others ran the old gate rule** (GATE_T, GATE_TP, C1_ts1, C1_pf_ts1, C1_pf_tsr, E29, E30). Equivalence (b) needed |
| floor band OUT | `band.on` / `e1_log[0].band_on` | **ON in every cell** (`E30/results/OURS/config.json`; `o2_cg.py` asserts `GB.BAND["on"]`). Equivalence (a) needed |
| reconstruction linear upwind-5, d = (1/10, 6/10, 3/10) (H, S); K pending | `recon.class = "UPWIND5"`, `recon.dr = [0.1,0.6,0.3]` | UPWIND5 in all 266 entries |
| no acoustic factor | E29 `e29_arm = "base"` | only E29 `base` cells used; the ac / ack1 / ac_* arms are excluded |
| deterministic GPU reductions | `xla_flags = "--xla_gpu_deterministic_ops=true"` (GATE_T/TP, C1, E30). O2 and E29 entries do not store it; their code sets it before jax import (`o2_cg.py` `run_entry` l.~259, `e29_gpu.py` l.294) | on in every cell of §0 |
| starter: ts1 (heaters), tsr (hot bump), RK3 (S, K) | `start.starter` / `start.f_calls_rk3` | C1_hb, C1_ts1, C1_pf_ts1: ts1. C1_pf_tsr: tsr (h_ramp 8). GATE_T/TP, P2, TL, E29, E30: RK3. **P2/GATE_TP heater and hot-bump cells use the RK3 start, which is a mismatch** |

### 1.2 The two equivalences, as applied

**(a) Band ON, but it never fired.**
- From the code (`E27/code/e25_guard_band_copy.py` `_band`, l.~232–260): the band arms only when the step would otherwise end in `FAIL_floor_gt_1e-3` with 1e-3 < floor ≤ 2e-3 ‖G0‖. It then logs `band_armed` and runs one rescue pass (`band_rescue_pass`), and `BAND["rescue_solves"]` increments.
- Proof used: no `band_armed` / `band_rescue_pass` in any step's `e1_log`, plus `band.rescue_solves = 0` where the entry stores it. That counter is process-global, so it also covers the tsr ramp steps.
- Result: the band fired in **one** cell of the whole audit, P2 strong heater 2250× (step 4, rescue failed).
- There, band OUT gives a failure at pass 4 (floor 1.33e-3‖G0‖ > 1e-3) instead of pass 5. The verdict (FAIL) is the same; only the step's f count changes.

**(b) Old gate rule instead of stall2g.**
- From the code (`E15_final_config_validation/code/e15_gpu.py` `E1Rule.update` l.307–337; `E27/code/o2_cg.py` `make_stall2` l.88–132), stall2g differs from the gate rule in two ways:
  - (i) the floor is registered only at the second of two consecutive passes with ‖G_k‖ ≥ 0.9‖G_{k−1}‖, not at the first;
  - (ii) the step fails at once if ‖G_k‖ > 10‖G0‖ or ‖G_k‖ is non-finite.
- The clauses are tried in the order E1, S0 (1e-6), then floor. The E1 test uses the update norms d_k, not ‖G‖. The threshold `thr` that the floor changes is read only by reuse item 2 (`e10_reuse.py` l.473–479), which is off.
- Hence a step whose gate-rule outcome is **E1 or S0_rel1e-6** is bit-identical under stall2g, unless (ii) fires.
- A step whose outcome came from a **floor clause** (`S0_floor_passes`, `FAIL_floor_gt_1e-3`) is NOT shown equivalent.
- Applied per step from `stop_fired` and `G_norms_true`.
- Note on the strict check: in the equivalent gate-rule cells, the only stall of any kind before acceptance is KHm 5× step 68. There ‖G_3‖/‖G_2‖ = 0.91 on pass 3, which is the pass E1 accepts (`e1_log` pass 3: clause E1, floor 1.39e-11). Every other equivalent gate-rule cell has **no** non-monotone pass at all.
- This is consistent with O2-33 (Part B): stall2g reproduces GATE_TP bit for bit where no stall occurs. Rechecked here: P2 TGV 150/200× and hot bump 200/1000× equal GATE_TP in error, f and passes.

### 1.3 Per-case table: best cells, mismatches, equivalence

| case | best matching cells (entries) | mismatching element(s) | equivalent? evidence |
|---|---|---|---|
| strong heater H1_128 | `E27/results/C1_hb/entries/NEW__H1_128__x{90,450,1000,1500}__g.json` | band ON | **yes (a)**: 0 band markers in 135 steps; `band.rescue_solves` 0 in all 4 |
| ″ (other denominator) | `E27/results/C1_pf_ts1/entries/NEW__H1_128__x{90,450}__g.json` | band ON; gate rule | **yes (a)+(b)**: no band markers; no non-monotone pass in 120 steps; all steps decided by E1/S0. 1000×: FAIL step 1 by floor (‖G2‖/‖G1‖ = 0.935), so **not equivalent** |
| ″ nearest | `E27/results/C1_ts1/entries/NEW__H1_128__x{90,450,1000}__g.json` (pe_run, gate rule) | band, gate rule | yes (a)+(b): nm = 0; same numbers as C1_hb (bit-identical, Part B C1-14) |
| ″ nearest | `E27/results/O2/CG/entries/P2__H1_128__x{1000,1500,2250}__stall2g.json` | **starter RK3** (not ts1) | no (starter differs). They are the only stall2g cells above 1500× |
| weak heater Q1a_128 | `C1_hb/entries/NEW__Q1a_128__x{90,300,540}__g.json` | band ON | **yes (a)**: 0 band markers in 44 steps |
| ″ (other denominator) | `C1_pf_ts1/entries/NEW__Q1a_128__x{90,300}__g.json` | band; gate rule | **no**: 90× step 3 and 300× step 7 accepted by `S0_floor_passes` on a single stall |
| ″ nearest | `P2__Q1a_128__x{300,400,540,675,900}__stall2g.json` | starter RK3 | no (starter) |
| hot bump HOT_64 | `E27/results/C1_pf_tsr/entries/NEW__HOT_64__x{200,500,1000}__ii5g.json` | band ON; gate rule | **conditional**: (a) holds (`band.rescue_solves` 0, which covers the ramp). (b) holds for all 90 scheme steps (nm = 0, all E1/S0). The 6/7/8 ramp steps all ended `E1` (`start.ramp_steps[*].stop_fired`), but their ‖G‖ histories are not stored. By §1.2 (b), only stall2g's divergence guard could differ, and it cannot be excluded from the record |
| ″ excluded | `C1_pf_tsr2` (h_ramp = 2, not the adopted 8), `C1_hot_fft` (FFT heat CG), `C1_pf_ts1/ts0/tsl` hot bump (wrong starter, all FAIL step 1) | — | — |
| ″ nearest | `GATE_TP/…HOT_64…`, `P2__HOT_64__x{200,1000,3000}` | starter RK3 | no (starter) |
| Taylor–Green 128³ | `E27/results/GATE_TP/entries/NEW__TGVL_128__x{10,20,40,80,120,150,200}__gt.json`; `P2__TGVL_128__x{150,200}__stall2g.json` | GATE_TP: band, gate rule. P2: band | **yes**: nm = 0 in all 75 GATE_TP steps; no band markers |
| ″ pe_run | `E27/results/GATE_T/entries/NEW__TGVL_128__x{2,5,10,20,40,80,120,150,200}__gt.json` | band, gate rule | **yes**: nm = 0 in 362 steps; no band markers |
| ″ 1200-h window | `E29/results/GPU/entries/E29__E29_TGV128__x{10,20,40,80,120,200}__base.json` | band, gate rule | **yes**: nm = 0 |
| ″ 2400-h window | `E29__E29_TGV128L__x200__base.json` (FAIL step 10, pass cap) | band, gate rule | **yes**: nm = 0 through the failed step, so a cap failure is identical. 300/400/600×: floor failures, NOT equivalent (but see TL) |
| ″ 1600-h window | `E27/results/O2/CG/entries/TL__TGVL_128L__x{300,400,600,800}__stall2g.json` | band | **yes (a)**: no band markers (all FAIL step 1 by floor under stall2g itself) |
| Taylor–Green 64³ | `GATE_T/entries/NEW__TGVL_64__x20__gt.json` | band, gate rule | **yes**: nm = 0 in 9 steps |
| Taylor–Green P3 64³ (TGVm) | `E30/results/OURS/entries/NEW__TGVm_64__x{1,2,5,10,20,50,100}__gt.json` | band, gate rule | **yes**: nm = 0 in 716 steps; `band.rescue_solves` 0 |
| KHr | `OURS/…KHr_64__x{1,2,5,10,20,50}__gt.json` | band, gate rule | **yes**: nm = 0. 100×: FAIL step 2 by floor (‖G6‖/‖G5‖ = 0.928), NOT equivalent |
| KHm | `OURS/…KHm_64__x{1,2,5,10,20,50,100}__gt.json` | band, gate rule | **yes**: nm = 0 except 5× step 68, where the stall is on the E1-accepting pass (§1.2 (b)) |
| slab SLABprm | `OURS/…SLABprm_64__x{1,2,10,20,50,100}__gt.json` | band, gate rule | **yes**: 1/2/10/20× nm = 0. 50/100× FAIL `nonfinite_before_solve` (at the predictor), which is rule-independent. 5×: FAIL step 2 by floor after pass 1 raised ‖G‖ to 2.28‖G0‖, NOT equivalent |
| shocked cloud BLOBcm | `OURS/…BLOBcm_64__x{1,2,5,10,20,50,100}__b.json` | band, gate rule; **reconstruction not yet locked for K** | **yes** on every locked element: nm = 0 (1–50×); 100× fails before the solve |
| blast B2 | `OURS/…B2_64__x{10,20,50,100}__b.json` (all FAIL before the solve) | as cloud | failures equivalent. 1×/2× (FAIL step 12 / 6 by floor) and 5× (FAIL step 31 by floor) are NOT equivalent. **No completed cell.** The O2 freeze cell `O2/E30/entries/O2V__B2_64__x1__s2gfz.json` completes but adds the limiter freeze (mismatch) |

---

## 2. Task 2: largest admissible Δt per case

- **M** = Δt/h_RK3. **T** = the window over which the ceiling was measured.
- Acoustic CFL: "rec." if recorded; otherwise "(derived)" = 0.5·Δt/(acoustic CFL-0.5 step of the state), using the step from the E30 spec table (`E30/spec/E30_spec.md`) or Part D §D23.
- Heat |x|max = Δt·|λ_heat|max, where recorded.

### 2.1 Matching / equivalent cells

| case | denominator | largest completed: M, Δt, steps | smallest failed: M, Δt, where/why | h_RK3 | Δx | window T | acoustic CFL at the ceiling | heat \|x\|max |
|---|---|---|---|---|---|---|---|---|
| strong heater | pe_run (C1_hb) | **1500×**, 4.2031e-3, 6/6 steps | **none recorded** with ts1 + stall2g | 2.80206e-6 | 1/128 | 1.1000020 → 1.1252205 (9000 h) | not recorded (Part A §A.24 derives ≈ 3.1e-4·M, i.e. 0.47) | ≈ 1.1·M per Part A §A.24 (spec value ≈ 1100 at 1000×); not recorded per cell |
| ″ | pe_pfloor (C1_pf_ts1) | 450×, 1.2609e-3, 20/20 | none equivalent (the 1000× failure is a single-stall floor failure) | ″ | ″ | ″ | ″ | ″ |
| weak heater | pe_run (C1_hb) | **540×**, 1.2472e-2, 5/5 | **none recorded** | 2.30968e-5 | 1/128 | 0.6000004 → 0.6623616 (2700 h) | not recorded (Part A §A.25 derives ≈ 1.91e-3·M, i.e. 1.03) | not recorded |
| hot bump | pe_pfloor (C1_pf_tsr, conditional) | **1000 Δt_cond**, 3.2305e-5, 30/30 + ramp | **none recorded** with tsr | Δt_cond = 3.23048e-8 | 1/64 | 0 → 31·M·Δt_cond = 1.00145e-3 (derived) | Δt/h_ac ≤ 8.6e-3 (Part B §B.0; h_ac = 1.13e-2) | 2.258·M = 2258 (Part B §B.0) |
| Taylor–Green 128³ | pe_pfloor | **200×**, 2.0400e-2: 1 step on 400 h (GATE_TP, P2); **5/5 steps on 1200 h** (E29 base; every pass hit the 100-inner cap) | 200× on **2400 h**: FAIL at step 10 (8 accepted, pass cap) (`E29__E29_TGV128L__x200__base`); **300×**, 3.0600e-2, on 1600 h: FAIL step 1 by floor 0.103‖G0‖ (TL, stall2g) | 1.01999e-4 | 1/128 | 400 h → 1.2408247; 1200 h → 1.3224241; 2400 h → 1.4448233; 1600 h → 1.3632238 | rec. 0.017803·M (E29 PREP entry): 3.56 at 200×, 5.34 at 300× | ≈ 0.996·M (Part A §A.22): ≈ 199 at 200× |
| ″ | pe_run (GATE_T) | 200×, 1 step on 400 h | none recorded | ″ | ″ | 400 h | 3.56 | ≈ 199 |
| Taylor–Green 64³ | pe_run (GATE_T) | 20×, 8.1603e-3, 9/9 (the only rung) | none recorded | 4.08015e-4 | 1/64 | 1.2000025 → 1.2816055 (200 h) | ≈ 0.71 (Part A §A.23, derived there) | not recorded |
| Taylor–Green P3 64³ | pe_pfloor | **100×** (largest rung), 2.7306e-2, 3/3 | none recorded | 2.73056e-4 | 1/64 | 0.3001465 → 0.4093691 (400 h) | (derived) 0.5·100/8.2 = 6.1 (acoustic limit 8.2 h, Part D §D23) | not recorded |
| KHr | pe_pfloor | **50×**, 1.9173e-2, 7/7 (7 guard refusals) | none equivalent (100× floor failure) | 3.8346e-4 | 1/64 | 1.600356 → 1.75374 (400 h) | (derived) 0.5·1.9173e-2/1.60e-3 = 6.0 | x = 2.5–12 at 2–5× (E30 LOG via Part D §D29); not recorded at 50× |
| KHm | pe_pfloor | **100×** (largest rung), 1.1267e-2, 3/3 | none recorded | 1.12668e-4 | 1/64 | 0.3000022 → 0.3450695 (400 h) | not recorded | not recorded |
| slab | pe_pfloor | **20×**, 2.4592e-2, 19/19 | **50×**, 6.1479e-2: FAIL step 2, f non-finite at the predictor | 1.22958e-3 | 1/64 | 0.7204286 → 1.2122603 (400 h) | (derived) 0.5·20/4.6 = 2.2 (limit 4.6 h, Part D §D23) | not recorded |
| shocked cloud | pe_pfloor | **50×**, 7.3667e-3, 7/7 | **100×**, 1.4733e-2: FAIL step 2, non-finite at the predictor | 1.47333e-4 | 1/64 | 0.150037 → 0.20897 (400 h) | (derived) 0.5·7.367e-3/1.48e-3 = 2.5 | not recorded |
| blast | pe_pfloor | **none** | **10×**, 4.3337e-2: FAIL step 2, non-finite at the predictor | 4.33369e-3 | 1/64 | 0.5020681 → 2.2355432 (400 h) | (derived) 0.5·4.3337e-2/6.78e-3 = 3.2 at 10× | not recorded |

Notes:
- **Slab and blast ceilings are non-monotone in Δt.** Slab: 5× fails (floor, not equivalent) between passing 2× and 10×. Blast: 1/2/5× fail later in the march by floor (not equivalent). Under the E30 spec rule, the slab ceiling is "the lowest failing rung" = 5×. But that failure is not equivalent under Table 1, so the ceiling **under Table 1** is not established below 50×.
- **Taylor–Green 128³ ceiling depends on the window.** 200× completes 5 steps on 1200 h but fails at step 10 on 2400 h. The sustained ceiling over 2400 h is therefore < 200×.

### 2.2 Nearest-config cells (labelled: starter or weights differ)

| case | config | completed | failed | source |
|---|---|---|---|---|
| strong heater | pe_pfloor + **RK3 start** + stall2g (P2) | 1500×, 5/5 steps | 2250×, 6.3046e-3: FAIL step 3 by floor 1.33e-3‖G0‖ (band fired; with band OUT it also fails, one pass earlier) | `P2__H1_128__x{1500,2250}` |
| weak heater | ″ | 540×, 4/4 | 675×, 1.5590e-2: FAIL step 1, pass cap 10 (no stall) | `P2__Q1a_128__x{540,675}` |
| hot bump | pe_pfloor + **RK3 start** + stall2g | 1000, 30/30 | 3000, 9.6914e-5: FAIL step 2, pass cap | `P2__HOT_64__x{1000,3000}` |

---

## 3. Task 3: raw f per scheme step as a function of passes and inner iterations

### 3.1 Derivation from the code

Source: `E10_step_reuse/code/e10_reuse.py` `StepR` (categories `res_base, res_slope, prod1, prod2, refresh`, l.44, 298–338).

- **True residual** `geval_cat`: G(u) needs f(u) (`res_base`) and the FD slope f(u + εf(u)) (`res_slope`). That is 2 f per evaluation.
  - There are n_p + 1 evaluations per step: G0 at the start iterate plus one after each pass. Records: `n_true_G = passes + 1` in all 15,238 non-slim steps.
- **Item 5** replaces the pass-0 slope by an extrapolation from stored quotients. It saves **1 f** (`res_slope` = n_p instead of n_p + 1).
  - It applies only when stored quotients exist, so it is **not applied on the first scheme step of a march**: j = 1 after ts1, j = 2 after the RK3 start or tsr. In all 179 C1_hb steps, `item5_applied = False` only at j = 1.
  - It is also not applied in any tsr ramp step.
- **Chord product** `Aparts`: one FD product J·v = (f(u_n + e v) − f_n)/e per Krylov vector (`prod1`).
  - Without item 3, a second product J(Jv) (`prod2`) is taken for the Ṅ term. With item 3 (H) it is dropped from the chord.
  - So c_v = 1 (H) and c_v = 2 (S, K).
- **Chord rebuild (K, arm b)** costs **0 f**, because the base f(u_k) is the residual's `res_base` (records: `refresh` = 0, `n_refresh` = passes).
- **Predictor**: `pred_exactL_pc` uses exact-L heat JVPs and CG only, with no f call. Records: no predictor category, and `n_f` = Σ categories in every non-slim step. So the predictor costs **0 f** (verified).

$$\boxed{f_{\rm step}=2(n_p+1)-\delta_5+c_v\,n_K},\qquad \delta_5=\begin{cases}1&\text{H, item 5 applied (every step but the first)}\\0&\text{H first scheme step; every tsr ramp step; S, K}\end{cases},\quad c_v=\begin{cases}1&\text{H}\\2&\text{S, K}\end{cases}$$

Here n_K = Σ over passes of `inner_its_per_pass`, and n_p counts the band rescue pass (if any) and every pass of a failed step.

**Your candidate f = 2(n_p+1) − δ_H + c_v n_K is right, with one correction:** δ_H = 1 holds on every heater step **except the first scheme step of each march** (and all ramp steps), where δ = 0.

**Exceptions** (all in failed steps, where f stops early):
- `nonfinite_before_solve`: 1 f, namely f(u^P) non-finite (7 cells).
- A non-finite residual inside the solve skips that pass's slope f, giving −1 (3 cells: `C1_pf_ts1_norich …H1_128__x450` j = 8; `C1_ts1 …HOT_64__x1000` j = 1; `PC__H1_128__x450` j = 7).

### 3.2 Verification against the per-step logs

The identity was checked on **every** non-slim step of the audit: 15,238 steps in 266 entries. It holds exactly in every step except the 10 failed-step exceptions above.

Sample rows, copied from the entries:

| cell (entry) | family | j | n_p | n_K | item 5 | predicted 2(n_p+1) − δ + c_v n_K | recorded `n_f` (res_base + res_slope + prod1 + prod2) |
|---|---|---|---|---|---|---|---|
| `C1_hb/…H1_128__x450__g` | H | 1 | 3 | 4 | no | 8 − 0 + 4 = 12 | 12 (4+4+4+0) |
| ″ | H | 2 | 3 | 6 | yes | 8 − 1 + 6 = 13 | 13 (4+3+6+0) |
| ″ | H | 3 | 2 | 4 | yes | 6 − 1 + 4 = 9 | 9 (3+2+4+0) |
| `C1_hb/…Q1a_128__x540__g` | H | 2 | 7 | 25 | yes | 16 − 1 + 25 = 40 | 40 (8+7+25+0) |
| `C1_pf_tsr/…HOT_64__x500__ii5g` | H | 3 | 4 | 11 | yes | 10 − 1 + 11 = 20 | 20 (5+4+11+0) |
| `GATE_TP/…TGVL_128__x20__gt` | S | 2 | 3 | 12 | — | 8 + 24 = 32 | 32 (4+4+12+12) |
| `OURS/…TGVm_64__x50__gt` | S | 2 | 3 | 34 | — | 8 + 68 = 76 | 76 (4+4+34+34) |
| `OURS/…BLOBcm_64__x20__b` | K | 2 | 2 | 9 | — | 6 + 18 = 24 | 24 (3+3+9+9; refresh 0, n_refresh 2) |
| `O2/CG/P2__H1_128__x1000__stall2g` | H | 3 | 5 | 29 | yes | 12 − 1 + 29 = 40 | 40 (6+5+29+0) |

**Cell totals.** `totals.f_raw_total = f_raw_start + Σ n_f` holds in every audited entry. The only exception is `C1_prof` (cProfile run, no totals block).

### 3.3 Start cost per starter (from the records)

| starter | f | source |
|---|---|---|
| ts1 | **2 f** (`start.f_calls_hist = 2`, `f_calls_rk3 = 0`) | every C1_hb / C1_ts1 / C1_pf_ts1 entry |
| RK3 start | **3M + 3 f**: `f_calls_rk3 = 3M` (M RK3 substeps at 3 f) **plus `f_calls_hist = 3`** | e.g. GATE_TP TGV 20×: 60 + 3 = 63; P2 H1 1000×: 3000 + 3 = 3003. **The Table-1 brief says "3M f"; the records say 3M + 3** |
| tsr (h_ramp 8) | **2 + Σ ramp-step f**. Each ramp step obeys f = 2(n_p+1) + n_K (δ = 0, c_v = 1) | 200: 2 + (11+15+15+14+14+18) = 89. 500: 2 + 115 = 117. 1000: 2 + 152 = 154 (`C1_pf_tsr/…__x{200,500,1000}`: `start.ramp_steps`, `f_calls_hist`) |

### 3.4 Wall cost that is not f (measured; flag on; L40S)

- Unit times are from each entry's `unit`: t_f, t_L,exact, t_L,frozen.
- Per-step means are derived as Σ(count × unit time)/steps from the step records `n_f`, `n_L`, `n_Lk`, `wall_s`, `Minv_s`.

| cell | wall/step s | f/step | f wall/step s | exact-L apps/step → s | frozen-κ L apps/step → s | heat-preconditioner time `Minv_s`/step s | t_f / t_Lx / t_Lκ ms |
|---|---|---|---|---|---|---|---|
| C1_hb strong 450× | 1.913 | 11.3 | 0.694 | 85 → 0.199 | 1291 → 0.594 | 0.743 | 61.42 / 2.32 / 0.46 |
| C1_hb strong 1500× | 5.603 | 22.3 | 1.372 | 201 → 0.468 | 5621 → 2.569 | 3.155 | 61.45 / 2.32 / 0.46 |
| C1_hb weak 300× | 3.473 | 20.2 | 1.240 | 160 → 0.374 | 2240 → 1.021 | 1.409 | 61.32 / 2.32 / 0.46 |
| C1_pf_tsr hot 500× | 0.315 | 11.3 | 0.080 | 81 → 0.027 | 420 → 0.041 | 0.171 | 7.08 / 0.33 / 0.10 |
| GATE_TP TGV128 20× | 4.206 | 31.7 | 1.942 | 177 → 0.412 | 703 → 0.317 | 1.454 | 61.28 / 2.33 / 0.45 |
| GATE_TP TGV128 200× (1 step) | 281.6 | 1416 | 86.8 | 8463 → 19.7 | 73049 → 33.1 | 141.1 | 61.31 / 2.32 / 0.45 |
| E30 TGVm 20× | 0.814 | 35.3 | 0.248 | 198 → 0.066 | 810 → 0.082 | 0.411 | 7.03 / 0.33 / 0.10 |
| E30 KHr 20× | 1.212 | 47.5 | 0.335 | 276 → 0.092 | 1279 → 0.121 | 0.642 | 7.05 / 0.33 / 0.09 |
| E30 cloud 20× | 0.494 | 22.5 | 0.159 | 127 → 0.042 | 497 → 0.047 | 0.246 | 7.04 / 0.33 / 0.09 |

- f is 24–46 % of the step wall on 128³ and 25–32 % on 64³ (derived: f wall/step ÷ wall/step).
- The heat preconditioner (`Minv_s`) is 35–56 % of the step wall in these cells.
- `Minv_s` and the f/L columns overlap (the preconditioner applies frozen-κ L), so the columns do not sum to the step wall.

---

## 4. Task 4: comparisons with RK3 at h_RK3 and the corrected split

### 4.1 Conventions

- **Equal error** follows `E27/code/o1_cost_equal.py` (reimplemented read-only, same rules):
  - Our cost uses only cells that completed the window at the common end checkpoint.
  - ln(cost) is interpolated linearly in ln(error) between the bracketing cells, with no extrapolation.
  - (a) = start included (start + steps); (b) = scheme steps only, with the error still at the window end.
  - RK3 and the split use their complete costs.
  - Ratio = ours ÷ comparator.
- **Comparators.**
  - Taylor–Green 128³ (400 h), Taylor–Green 64³, heaters, hot bump: `E27/results/GATE/e26_comparators/entries` (E26 runs).
  - Taylor–Green 128³ (1200 h): `E29/results/GPU/entries/{RK3,SPLIT}__E29_TGV128*`.
  - E30 cases: `E30/results/GATE/e26_comparators/entries`.
- **The split's raw f** counts the f calls of its RK3 substeps. It excludes its equal number of f_heat calls (`fheat_calls`) and the conduction CG work. The split's `fcount_equiv` is listed in its entries (e.g. TGV P3 own maximum: 33 f, fcount_equiv 59.8).
- **Deterministic-flag wall bias.** Every cell of ours ran with `--xla_gpu_deterministic_ops=true`: t_f = 61.3–61.5 ms (128³), 7.0–7.1 ms (64³).
  - **E26 comparators ran without it:** t_f = 36.6–37.1 ms (128³), 4.2 ms (64³) (entries `t_f_ms`).
  - The f share of our wall is therefore inflated by 61.4/36.8 ≈ **1.67×** (128³) and 7.08/4.2 ≈ 1.69× (64³) (derived; Part A D1) against TGV128-400h, TGV64, heater and hot-bump comparators.
  - **E29 and E30 comparators ran with the flag** (t_f 61.1–61.5 and 7.0–7.1 ms): no bias there.
  - Raw-f ratios are unaffected.

### 4.2 Reference check (locked rule: p = log₂(R − 1), R = e_RK3(h)/e_RK3(h/2), p ≤ 0.5 → no error quoted)

| case | e(h) | e(h/2) | R | p | verdict | source |
|---|---|---|---|---|---|---|
| Taylor–Green P3 | 2.7879e-10 | 3.0964e-11 | 9.003 | 3.00 | converged; e_ref ≈ e(h/2)/(2^p − 1) = 4.42e-12 | `E30/…/RK3__TGVm_64`, `RK3H__TGVm_64` |
| KHr | 2.1475e-9 | 2.5386e-10 | 8.459 | 2.90 | converged; e_ref 3.93e-11 | `RK3__/RK3H__KHr_64` |
| KHm | 4.3169e-9 | 8.7591e-10 | 4.928 | 1.97 | passes the rule; e_ref 2.99e-10. RK3's low order here is unexplained (Part E D4) | `RK3__/RK3H__KHm_64` |
| shocked cloud | 1.8297e-8 | 2.0341e-9 | 8.995 | 3.00 | converged; e_ref 2.91e-10 | `RK3__/RK3H__BLOBcm_64` |
| slab | 1.4689e-5 | 7.8531e-6 | 1.870 | −0.20 | **NOT converged: no errors** | `RK3__/RK3H__SLABprm_64` |
| blast | 1.0761e-4 | 5.0716e-5 | 2.122 | 0.17 | **NOT converged: no errors** | `RK3__/RK3H__B2_64` |
| **strong heater** | 2.660e-8 (1000 h) | 1.468e-8 (1000 h) | 1.812 | **−0.30** | **NOT converged by the locked rule** at every checkpoint where h/2 exists (90 h: −0.62; 450 h: −1.06; 900 h: −0.26; 1000 h: −0.30; R ≤ 1 at 10–50 h). No h/2 run reaches 9000 h. **STOP 1** | `E27/results/GATE/entries/RK3H__H1_128__regions.json` (`err_h`, `err`) |
| weak heater | 6.3597e-7 (2700 h) | not run | — | — | **check not run** (only the order-3-assumed e_RK3/63 = 1.01e-8, Part A §A.5). Errors below are flagged "unchecked" | `RK3__Q1a_128` |
| hot bump | per cell (§4.3.6) | not run | — | — | **check not run** | `RK3__HOT_64` |
| Taylor–Green 128³, 400 h | 4.0633e-12 | (E17 h/2 march; O2 h/8 vs h/4 = 8.51e-14 at 400 h) | — | — | reference error ≈ 1e-13 (Part B O2-2): converged | `RK3__TGVL_128`; Part B O2-2 |
| Taylor–Green 128³, 1200 h | 3.339e-12 | — | — | — | reference-error estimate 5.3e-14 recorded (Part E §E.1) | `E29/…/RK3__E29_TGV128` |
| Taylor–Green 64³ | 1.7530e-10 | not run | — | — | check not run (e_RK3/63 = 2.8e-12 assumed, Part A §A.5) | `RK3__TGVL_64` |

### 4.3 Per case: (i) equal error, (ii) equal Δt

#### 4.3.1 Taylor–Green 128³, 400-h window (end 1.2408247); comparators E26, flag OFF

Ours, pe_pfloor (`GATE_TP`). Start + steps = total.

| M | Δt | error at 400 h | f | wall s |
|---|---|---|---|---|
| 10 | 1.0200e-3 | 1.296e-10 | 33 + 1004 = 1037 | 1.8 + 121.6 = 123.5 |
| 20 | 2.0400e-3 | 1.598e-9 | 63 + 602 = 665 | 3.4 + 79.9 = 83.3 |
| 40 | 4.0800e-3 | 4.261e-8 | 123 + 488 = 611 | 6.6 + 73.6 = 80.2 |
| 80 | 8.1599e-3 | 2.536e-7 | 243 + 334 = 577 | 13.0 + 60.4 = 73.4 |
| 120 | 1.2240e-2 | 6.938e-7 (at 360 h) | 363 + 430 = 793 | 19.3 + 85.8 = 105.1 |
| 150 | 1.5300e-2 | 8.774e-7 (at 300 h) | 453 + 600 = 1053 | 24.1 + 119.1 = 143.2 |
| 200 | 2.0400e-2 | 1.479e-6 | 603 + 1416 = 2019 | 32.1 + 281.6 = 313.7 |

Ours, pe_run (`GATE_T`), at 400 h:

| M | 2 | 5 | 10 | 20 | 40 | 80 | 200 |
|---|---|---|---|---|---|---|---|
| error | 1.570e-10 | 3.105e-11 | 1.426e-10 | 1.638e-9 | 4.102e-8 | 2.538e-7 | 1.479e-6 |
| f | 2795 | 1686 | 989 | 663 | 611 | 577 | 2019 |

The pe_run errors are **non-monotone** in M (2× > 5× < 10×). Explained by the recorded solve floor at 2× and 5× (Part A §A.22; the converged-solve dconv cells give 1.929e-11 at 5×, Part B O2-5). Order is not read from those cells.

Comparators (E26, flag off):
- RK3 at h: 4.0633e-12, 1200 f, 34.12 s.
- split 2/5/10/20/40×: 1.477e-8 / 7.887e-8 / 3.078e-7 / 1.177e-6 / 4.462e-6, at 600 / 240 / 120 / 60 / 30 f and 27.20 / 11.61 / 6.27 / 3.38 / 1.97 s.
- split own maximum (50 h, 8 steps): 6.786e-6, 24 f, 1.53 s.

(i) Equal error, pe_pfloor:

| comparator | its error, f, wall | ours (a) f / wall → ratio | ours (b) f / wall → ratio |
|---|---|---|---|
| RK3 at h | 4.063e-12, 1200, 34.1 | **outside our curve** (our best is 1.296e-10); equal error needs extrapolation | — |
| split 2× | 1.477e-8, 600, 27.2 | 628 / 81.2 → **1.05 / 2.99** | 522 / 75.6 → 0.87 / 2.78 |
| split 5× | 7.887e-8, 240, 11.6 | 599 / 77.8 → 2.50 / 6.70 | 428 / 68.8 → 1.78 / 5.92 |
| split 10× | 3.078e-7, 120, 6.27 | 662 / 86.1 → 5.52 / 13.74 | 391 / 71.6 → 3.26 / 11.42 |
| split 20× | 1.177e-6, 60, 3.38 | 1717 / 259.9 → 28.6 / 76.8 | 1174 / 230.7 → 19.6 / 68.2 |
| split at our 40× error (4.26e-8) | split 336 f / 15.88 s | ours 611 / 80.2 → 1.82 / 5.05 | 1.45 / 4.63 |

- Wall ratios are biased against us by up to 1.67× on the f share (flag).
- pe_run gives the same f ratios to within 0.01 (split 2×: 1.05 / 2.60; 5×: 2.49 / 5.78; 10×: 5.51 / 11.75).

(ii) Equal Δt, error at 400 h, ours ÷ split = 1/ratio:

| M | 10 | 20 | 40 | ≥ 80 |
|---|---|---|---|---|
| pe_pfloor | 1.296e-10 vs 3.078e-7 (split 2375× larger) | 1.598e-9 vs 1.177e-6 (737×) | 4.261e-8 vs 4.462e-6 (105×) | split not run (step > its maximum 50.6 h) |

#### 4.3.2 Taylor–Green 128³, 1200-h window (end 1.3224241); comparators E29, flag ON (same clock)

Ours (E29 `base`, pe_pfloor):

| M | 10 | 20 | 40 | 80 | 120 | 200 |
|---|---|---|---|---|---|---|
| error | 1.078e-9 | 1.134e-9 | 2.696e-8 | 2.025e-7 | 6.00e-7 | 1.287e-6 |
| f (start + steps) | 33 + 2824 | 63 + 1882 | 123 + 1582 | 243 + 1400 | 363 + 2136 | 603 + 8090 |
| wall s total | 337.9 | 251.7 | 247.3 | 277.1 | 448.5 | 1706.4 |

The 10× ≈ 20× flatness is labelled "solve floor" by Part E §E.2; the floor-free arm failed, so it is neither confirmed nor removed.

Comparators:
- RK3 at h: 3.339e-12, 3600 f, 190.94 s.
- split 10/20/40×: 2.830e-7 / 1.096e-6 / 4.194e-6, at 360 / 180 / 90 f and 27.21 / 14.28 / 7.82 s.

(i) Equal error:
- RK3 is outside our curve (extrapolation needed).
- split 10×: ours (a) 1870 f / 321.4 s → **5.19 / 11.81**; (b) 4.43 / 11.27.
- split 20×: (a) 37.1 / 90.2.
- Split at our 120× error: 245 f / 19.0 s → ours 10.2 / 23.6 (a).

(ii) Equal Δt:
- 10×: split/ours error = 263.
- 20×: 966.
- 40×: 156.

#### 4.3.3 Taylor–Green 64³ (200 h); comparators E26, flag OFF

- Ours: pe_run 20×, 1.110e-7, 63 + 336 = 399 f, 0.4 + 8.0 = 8.4 s.
- Only one cell exists, so no curve: equal error is possible only by reading the split's curve at our error.
- Split at 1.11e-7: 381 f / 4.05 s, so ours ÷ split = **1.05 / 2.08** (a), 0.88 / 1.98 (b). The wall ratio is flag-biased.
- RK3 at h: 1.753e-10, 600 f, 2.14 s. RK3 is more accurate than ours; equal error would need extrapolation.
- (ii) 20×: split error 1.662e-5 = 150× ours. Reference check not run.

#### 4.3.4 E30 cases (window 400 h; comparators flag ON, same clock)

Ours, start + steps = total f, error at 400 h:

| M | TGV P3: error, f, wall | KHr | KHm | cloud |
|---|---|---|---|---|
| 1 | 2.034e-11, 6 + 5586 = 5592, 98.9 | 1.537e-9, 5592, 99.4 | 1.083e-8, 5592, 99.4 | 1.250e-9, 5592, 99.3 |
| 2 | 1.984e-10, 9 + 2786 = 2795, 50.5 | 6.914e-9, 2915, 52.7 | 4.449e-8, 2795, 50.6 | 4.686e-9, 2795, 50.0 |
| 5 | 2.127e-10, 18 + 1640 = 1658, 32.1 | 3.557e-8, 1832, 36.8 | 1.963e-7, 1388, 25.8 | 5.011e-8, 1416, 26.9 |
| 10 | 3.430e-9, 33 + 1080 = 1113, 22.9 | 1.620e-7, 1111, 24.1 | 6.125e-7, 783, 15.5 | 7.193e-7, 735, 14.3 |
| 20 | 5.325e-8, 63 + 670 = 733, 15.9 | 1.206e-6, 965, 23.5 | 1.537e-6, 481, 9.7 | 1.106e-5, 491, 9.8 |
| 50 | 1.870e-6, 153 + 490 = 643, 15.3 | 2.564e-5, 3169, 145.4 | 2.931e-5, 475, 9.5 | 3.662e-4, 563, 11.9 |
| 100 | 2.315e-5, 303 + 1290 = 1593, 68.8 | FAIL (not equivalent) | 3.505e-4, 735, 18.7 | FAIL before the solve |

- All four columns are monotone in M.
- TGV P3 2→5 is flat (1.984e-10 vs 2.127e-10). Explained by solve error at 2×: every 2× step was accepted on the 1e-6 clause, and the tight 2× error is 6.608e-12 (`E30/results/VAR/entries/VAR__TGVm_64__x2__tight.json`; Part D §D30).

(i) Equal error (o1_cost_equal accounting; ratios = ours ÷ comparator, f / wall):

| case | vs RK3 at h | vs split 1× | vs split 2× | vs split 5× | vs split 10× | split at our errors |
|---|---|---|---|---|---|---|
| TGV P3 | (a) 1.33 / 4.07 (RK3 2.788e-10, 1200 f, 7.63 s; ours 1595 f / 31.0 s) | **0.60 / 0.96** (a); 0.54 / 0.93 (b) | 1.14 / 1.85 | 2.90 / 4.70 | 9.61 / 19.53 | 50×: 2.40 / 3.73; 100×: 20.6 / 48.4 |
| KHr | (a) 4.03 / 11.32 (RK3 2.148e-9) | 1.01 / 1.56 | 1.70 / 2.75 | 6.21 / 12.89 | 21.7 / 54.2 | 10×: 1.04 / 1.62; 20×: 2.32 / 3.90; 50×: 33.6 / 92.6 |
| KHm | RK3 (4.317e-9) is **outside our curve** (our best 1.083e-8): extrapolation needed | **0.53 / 0.73** (a); 0.49 / 0.71 (b) | 0.80 / 1.03 | 1.98 / 2.37 | 4.82 / 6.00 | 20×: **0.53 / 0.71**; 50×: 2.26 / 2.67; 100×: 12.2 / 15.2 |
| cloud | (a) 1.58 / 4.60 (RK3 1.830e-8) | **0.62 / 0.77** (a); 0.60 / 0.76 (b) | 1.00 / 1.26 | 2.09 / 2.51 | 4.44 / 4.91 | 10×: **0.64 / 0.79**; 20×: 1.58 / 1.91; 50×: 8.74 / 8.92 |

Comparator values (error, f, wall s), from the E30 `SPL__*` and `RK3__*` entries:

| case | split 1× | split 2× | split 5× | split 10× | split 20× | split 50× |
|---|---|---|---|---|---|---|
| TGV P3 | 8.247e-8, 1200, 16.55 | 3.694e-7, 600, 8.42 | 2.333e-6, 240, 3.72 | 9.450e-6, 120, 2.06 | 3.878e-5, 60, 1.15 | not run (> 36.2 h) |
| KHr | 1.259e-7, 1200, 16.54 | 5.688e-7, 600, 8.60 | 3.683e-6, 240, 3.54 | 1.552e-5, 120, 1.99 | not run (> 18.4 h) | not run |
| KHm | 8.943e-7, 1200, 17.46 | 3.577e-6, 600, 9.32 | 2.249e-5, 240, 4.00 | 9.020e-5, 120, 2.15 | 3.555e-4, 60, 1.22 | 1.980e-3, 24, 0.63 |
| cloud | 6.667e-7, 1200, 18.83 | 2.767e-6, 600, 9.43 | 1.912e-5, 240, 4.03 | 8.816e-5, 120, 2.24 | 4.311e-4, 60, 1.25 | not run (> 38.3 h) |

(ii) Equal Δt, split error ÷ our error (RK3 only at M = 1):

| M | TGV P3 | KHr | KHm | cloud |
|---|---|---|---|---|
| 1 | 4055; RK3/ours = 13.7 | 81.9; RK3/ours = 1.40 | 82.6; RK3/ours = 0.40 (RK3 2.5× more accurate) | 533; RK3/ours = 14.6 |
| 2 | 1862 | 82.3 | 80.4 | 590 |
| 5 | 10969 | 103.5 | 114.6 | 381.6 |
| 10 | 2755 | 95.8 | 147.3 | 122.6 |
| 20 | 728 | split not run | 231.3 | 39.0 |
| 50 | split not run | split not run | 67.5 | split not run |

Slab and blast: no errors (reference not converged).

#### 4.3.5 Heaters (ts1 start; comparators E26, flag OFF)

**Strong heater (C1_hb, pe_run), cost only; errors withheld (§4.2, STOP 1).**

| M | Δt | f (start + steps) | wall s (start + steps) |
|---|---|---|---|
| 90 | 2.5219e-4 | 2 + 716 = 718 | 0.3 + 95.0 = 95.3 |
| 450 | 1.2609e-3 | 2 + 226 = 228 | 0.3 + 38.3 = 38.5 |
| 1000 | 2.8021e-3 | 2 + 162 = 164 | 0.3 + 33.9 = 34.2 |
| 1500 | 4.2031e-3 | 2 + 134 = 136 | 0.3 + 33.6 = 33.9 |

- RK3 at h costs 27000 f / 773.08 s.
- The split at the same M costs 300 f / 25.07 s (90×), 60 / 8.85 (450×), 27 / 5.52 (1000×).
- Equal-error comparisons are **not computable under the locked rule** (appendix A gives them, quarantined).

**Weak heater (C1_hb, pe_run); reference check not run, errors flagged "unchecked".**

| M | Δt | error at 2700 h (unchecked) | f | wall s |
|---|---|---|---|---|
| 90 | 2.0787e-3 | 1.012e-4 | 2 + 272 = 274 | 0.3 + 37.7 = 38.0 |
| 300 | 6.9290e-3 | 3.455e-4 | 2 + 182 = 184 | 0.3 + 31.3 = 31.5 |
| 540 | 1.2472e-2 | 5.999e-4 | 2 + 180 = 182 | 0.3 + 36.7 = 36.9 |

(i) Equal error:
- RK3 at h (6.360e-7, 8100 f, 232.27 s) and splits 10–100× are all **outside our curve**: they are more accurate than our best cell.
- split 300× (2.784e-4, 27 f, 3.91 s): ours (a) 197 / 32.6 → **7.31 / 8.34**.
- split own maximum (450 h, 4.980e-4, 18 f, 2.91 s): 10.15 / 12.01.
- Split at our 90× error: 56 f / 6.25 s → 4.89 / 6.08. At our 300× error: 23 / 3.50 → 7.92 / 8.99.
- Wall flag-biased.

(ii) Equal Δt: **the split is MORE accurate than ours on the weak heater.**
- 90×: split 5.572e-5 vs ours 1.012e-4 (split/ours = 0.55).
- 300×: 2.784e-4 vs 3.455e-4 (0.81).
- 540×: split not run (> its maximum 471.9 h).

**Strong heater with pe_pfloor (C1_pf_ts1 90/450×, equivalent).**
- f: 2 + 711 = 713 and 2 + 214 = 216; wall 110.7 and 51.1 s.
- That is 16 % (90×) and 33 % (450×) *more* wall than C1_hb at the same M, for 0.7 % / 5.3 % fewer f (derived: 110.7/95.3 = 1.16, 51.1/38.5 = 1.33, 713/718, 216/228). Errors withheld.

#### 4.3.6 Hot bump (C1_pf_tsr, pe_pfloor, conditional match); equal TIME per cell

Comparators are E26, flag OFF. Reference check not run. End time = 31·M·Δt_cond.

| M | Δt | ours error | ours f (start + steps) | ours wall s | split error, f, wall | RK3 at h: error, f, wall | ours ÷ split f / wall | split error ÷ ours |
|---|---|---|---|---|---|---|---|---|
| 200 | 6.4610e-6 | 1.691e-5 | 89 + 314 = 403 | 2.33 + 8.04 = 10.37 | 1.699e-4, 93, 1.52 | 1.355e-10, 18600, 64.47 | 4.33 / 6.81 | 10.0 |
| 500 | 1.6152e-5 | 3.594e-5 | 117 + 338 = 455 | 3.47 + 9.45 = 12.92 | 2.935e-4, 93, 1.58 | 5.253e-11, 46500, 160.97 | 4.89 / 8.16 | 8.17 |
| 1000 | 3.2305e-5 | 5.784e-5 | 154 + 365 = 519 | 5.21 + 11.50 = 16.71 | 4.235e-4, 93, 1.66 | 2.658e-11, 93000, 321.79 | 5.58 / 10.05 | 7.32 |

- Ours is the most accurate method that is cheaper than RK3, but it is 4–6× the split's f at 7–10× better error.
- RK3 is 5–6 decades more accurate, so equal error with RK3 needs extrapolation.
- These numbers match Part B C1-7.

### 4.4 One-step errors recorded

- Source: the lockstep answer checks `E27/results/GATE_T/entries/LOCK__*` (pe_run, T form).
- Each step starts from a tight-solve history. `one_step_err` = ‖u_tight − u_RK3(h/2)‖ over one Δt (scheme norm).
- These checks ran from the RK3-start march, so for the heaters they are nearest-config.

| cell | Δt | one-step error, min–max over 10 steps | RK3 self-error estimate (max) |
|---|---|---|---|
| TGV128 10× | 1.0200e-3 | 1.11e-11 – 4.18e-10 | 7.9e-13 |
| TGV128 40× | 4.0800e-3 | 2.39e-9 – 9.17e-9 | 1.4e-12 |
| strong heater 90× | 2.5219e-4 | 7.62e-7 – 1.92e-6 | 1.3e-8 |
| strong heater 450× | 1.2609e-3 | 1.26e-5 – 1.69e-5 | 2.5e-8 |
| weak heater 20× | 4.6194e-4 | 4.96e-7 – 2.49e-6 | 8.3e-8 |
| weak heater 90× | 2.0787e-3 | 1.25e-5 – 1.98e-5 | 1.4e-7 |

- No one-step error is recorded for the E30 cases, the hot bump, or Taylor–Green 64³.
- No one-step error is recorded for the split anywhere.

---

## 5. Consistency checks and STOP items

**Recomputed (all match).**
- f totals = start + steps in every audited entry (except C1_prof, which has no totals).
- Spot ratios:
  - TGV P3 (b) vs split 1×: 645/1200 = 0.54.
  - KHm vs split 1×: 641/1200 = 0.53.
  - Cloud at our 10× error: 735/1156 = 0.64.
  - Weak heater 300× vs split at our error: 184/23.23 = 7.92 (the split cost interpolated at 3.455e-4 is 23.23 f).
  - Hot bump 200×: 403/93 = 4.33.
  - E29 10× split: 1870/360 = 5.19.
- These reproduce Part D §D33, Part E §E.3/§E.8/§E.18 and Part B C1-7 exactly.

**Error ordering vs M.**
- Monotone in: every C1_hb ladder, GATE_TP TGV128, E29 1200 h, TGV P3, KHr, KHm, cloud, hot-bump tsr.
- Not monotone: GATE_T TGV128 at 2×/5× (explained: recorded solve floor, Part A §A.22 / Part B O2-5).
- Near-flat: E29 10×/20× (labelled solve floor, unconfirmed, Part E §E.2) and TGV P3 2×/5× (explained by the tight arm, §4.3.4).

**STOP items (contradictions or rule violations found).**

1. **The strong heater fails the locked reference check.**
   - p = log₂(R − 1) is negative or undefined at every checkpoint where RK3 h/2 exists (10–1000 h). The h/2 run does not reach the 9000-h window end.
   - Under Table 1's procedure, **no strong-heater error can be quoted**. Every ledger that quotes them (Part B C1-3/C1-4/C1-14, Part E §E.7/§E.8, the GATE tables) predates the corrected rule; the E30 rule was introduced at 15:56 on 10-10.
   - Context (not a verdict): e_RK3(h) and e_RK3(h/2) are 2.7e-8 and 1.5e-8 at 1000 h, against our end errors of 1.4e-5 – 2.4e-4 (appendix A).
   - Ruling needed: waive the rule for the heaters, or run RK3 at h/2 (and h/8) to 9000 h.
2. **RK3-start cost.** The brief says 3M f; every record says **3M + 3** (`f_calls_rk3` = 3M plus `f_calls_hist` = 3). All tabled totals use the recorded 3M + 3.
3. **Weak heater, hot bump and Taylor–Green 64³ references were never checked by the locked rule** (no RK3 h/2 run). Their errors are quoted above as "unchecked".
   - The weak heater is the same physics family as the strong heater, whose check fails.
4. **No case has both denominators except Taylor–Green 128³.**
   - Table 2 (pe_run vs pe_pfloor) cannot be decided on the heaters with matching runs: pe_pfloor + ts1 has only strong 90/450× equivalent, and its errors are withheld.
   - It cannot be decided on the hot bump (no pe_run + tsr run) or on any E30 case (pe_pfloor only).
   - On Taylor–Green 128³ the two denominators agree to within 10 % in error: 10× 1.296e-10 vs 1.426e-10; 20× 1.598e-9 vs 1.638e-9; 40× 4.261e-8 vs 4.102e-8; 80× 2.536e-7 vs 2.538e-7; 200× identical.
   - Their f is equal to within 2 f at 20–200×. pe_pfloor costs 14–20 % more wall (derived: 83.3/72.9 = 1.14, 80.2/69.6 = 1.15, 73.4/63.1 = 1.16, 313.7/260.5 = 1.20).
   - Both are on the same flag-on clock.
5. **Family K reconstruction is "pending" in Table 1.** So no K run can be called a full match: the cloud cells match every locked element, and the blast has no completed run.

**Not STOP, but material.**
- The deterministic-flag bias inflates the f share of our wall by ≈ 1.67× against every E26 comparator (TGV128 400 h, TGV64, heaters, hot bump). E29 and E30 comparisons are on the same clock.
- The band fired once in the whole audit (P2 strong heater 2250×, a failure either way).

---

## Appendix A: strong-heater numbers WITHHELD under the locked rule (traceability only; do not quote)

| cell | error at 9000 h | split at that error (f / wall) | ours ÷ split (a) f / wall |
|---|---|---|---|
| C1_hb 90× | 1.418e-5 | 239 / 21.66 | 3.00 / 4.40 |
| C1_hb 450× | 7.200e-5 | 92 / 11.69 | 2.47 / 3.29 |
| C1_hb 1000× | 1.514e-4 | 60 / 8.82 | 2.75 / 3.87 |
| C1_hb 1500× | 2.352e-4 | 46 / 7.56 | 2.96 / 4.48 |
| C1_pf_ts1 90× | 1.418e-5 | 239 / 21.66 | 2.98 / 5.11 |
| C1_pf_ts1 450× | 7.202e-5 | 92 / 11.69 | 2.34 / 4.37 |

- Equal Δt: the split errors at 90 / 450 / 1000× are 9.642e-6 / 1.499e-4 / 5.751e-4, against ours 1.418e-5 / 7.200e-5 / 1.514e-4.
- RK3 at h is 8.424e-8 (27000 f, 773.08 s): outside our curve.
- Sources: `C1_hb`, `C1_pf_ts1` entries; `E27/results/GATE/e26_comparators/entries/{SPL__H1_128__x*,RK3__H1_128}.json`.
