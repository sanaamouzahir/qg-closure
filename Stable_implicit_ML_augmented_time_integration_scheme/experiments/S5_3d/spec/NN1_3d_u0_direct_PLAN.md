# 3-D NN1: u⁰ predicted directly — PLAN (plan only, no code)

Ruling (Sanaa, 30 Oct 2026): "For both 3-D and 1-D I want u⁰ = NN1. I want the NN1 to predict the starting point, not a correction (from u_Q / u_R). If that also needs to be fixed in 3-D, it gets fixed."

- Status: plan only. Nothing edited, nothing committed, nothing submitted. This is not a spec edit; the spec `NN1_NN3_3d_g7port_spec.md` v1 is unchanged.
- Code read on branch `g7port-3d` HEAD 3f9ffb32 (with `git show`). The NN1/NN3 code is the same there as at c619620a; only the two nn13 slurms differ, by 2 lines each. All line numbers below are at 3f9ffb32.
- 1-D counterpart: `HOI/HighOrderIntegration/ml/nn1_1d_hparam_online/PLAN.md` (as of 30 Oct 12:33), §1.3–1.4 and §10. This plan uses the same form. Differences are listed in §8.
- **Revision 2 (30 Oct, Sanaa's clarification): the goal is COST, not only accuracy.** "The point is not only to beat u_R in accuracy, it's also to get to something similar in a much cheaper way. Additionally, especially at high q, u_R might not be the best thing to start from." §9 is binding. Where §2.3, §2.7, §2.9, §2.10, §5 or §7 differ from it, §9 wins.

---------------------------------------------------------------------------------------------------------------------------
## 1. Today: the correction form, site by site

Today u⁰ = u_R + s·g, with s = per-field RMS(u_n − u_{n−1}) (with floors), target y = (u* − u_R)/s, loss mean log ρ², ρ = ‖u⁰ − u*‖_w / ‖u_R − u*‖_w. When g = 0, ρ = 1.

| # | site | file:line | what encodes the correction form |
|---|---|---|---|
| 1 | Docs + version | `ml3d/nn12.py:7-19`, `:41` (VERSION 'nn1-37c4-20261026') | defines u⁰ = u_R + s·g and y = (u* − u_R)/s |
| 2 | Output scale | `ml3d/nn12.py:83-88` `nn1_scale` | s is an increment scale (RMS of u_n − u_{n−1}), the right unit for a correction only |
| 3 | Channels | `ml3d/nn12.py:91-116` `nn1_raw` / `nn1_channels` | 37 channels, all differences or increments. There is no absolute-state channel, so the net cannot know the level of u. |
| 4 | Target | `ml3d/nn12.py:119-121` `nn1_target` | (u* − u_R)/s |
| 5 | Net head | `ml3d/models3d.py` (P1 'nn1d7' sep, cout 5, last layer linear); `ml3d/nn12_train.py:66-68` KINDS['nn1'] (cin 37) | head shape is fine. cin 37 → 42 (§2). Parameters are float32 (`models3d.py:22, 138-160`). |
| 6 | Init (ρ = 1 at start) | `ml3d/nn12_train.py:293-321` `init_net`; called by `ml3d/g7/nn13_train.py:334-342` `fresh_net` | last conv kernel ×0.01, bias 0, last FiLM columns ×0.01, so the start is u_R |
| 7 | Loss | `ml3d/nn12_train.py:5-8, 324-335` `_per_record_fn('nn1')`; used by `ml3d/g7/nn13_train.py:191-200` | r² = Σ SW²‖g − Y‖² / DEN. The code is form-neutral, but SW = s·w, DEN = ‖s y w‖² = ‖u_R − u*‖², and the cast is `.astype(float32)` (`:331`). |
| 8 | Record → trainer | `ml3d/g7/nn13_train.py:69-93` `n1_record` (y at :78, den at :89); `:115-167` `build` (X, Y, SW, DEN in float32 at :151-166); docs `:19-21`; manifest target string `:497-502` | y = (u* − u_R)/s; float32 X/Y; den from y |
| 9 | Zero-net reference + model gate | `ml3d/g7/nn13_train.py:208-215` `zero_net_val` (= 0 means the u_R start); `:583-612` `check_model` (best val < zero-net val) | in the new form the zero net is the flat mean field, so "beats zero net" is meaningless |
| 10 | A-priori validation | `ml3d/g7/nn13_validate.py:5-8` (docs), `:42-54` (ρ from ‖sw·y‖ at :49), `:112`, `:121` (gate median ρ < 1), `:135` (md text "1 = the rational start") | ρ's denominator is ‖s w y‖. That equals ‖u_R − u*‖ only in the correction form. |
| 11 | Old trainer/apriori (26 Oct job) | `ml3d/nn12_train.py:596-670` `apriori`, ρ at `:632-635` (ny = ‖sw y‖); `experiments/S5_3d/nn12_job/code/nnj.py:348` (writes y) | legacy. Do not use with a direct-form net (§3.6). |
| 12 | Scheme inference | `integrators/scheme/rhem3.py:1422-1435` `_nn1_start`; the return line is `:1435` `return uR + _bcast(xp, sc, y) * y` | the correction itself |
| 13 | Scheme predictor block | `rhem3.py:1201-1207` (u_R computed, then `_nn1_start`), `:228-229` (comment) | u_R is computed every step: it is an input AND the fallback |
| 14 | Fallbacks to u_R | `rhem3.py:1237-1241` (guard fallback); `:1311` (u_R handed to `_solve_g7`); `:1532-1534` (first-attempt rate > max(0.98, 2 crate_p) → restart from u_R); `:424-426` (nn1 only under g7) | these are safety exits, not part of u⁰. They are kept (§2.7). |
| 15 | Scheme wrapper | `ml3d/g7/nn13_scheme.py:9-11, 24-27` (GuardedNet 'n1': a non-finite output is counted, and admissible() falls back to u_R); `:64-90` RHEM3NN; `:110-111` lane kwargs | no change of meaning. This is where the new `_nn1_start` goes (§3.2). |
| 16 | Data records | `ml3d/g7/nn13_data.py:22-24, 60` (N1_ARRAYS), `:277-287` (u_R, u_Q stored in float64; u* = `data.ustar_of` started from u_R, `ml3d/g7/data.py:962-980`, NK_TOL) | form-neutral: the records hold u*, u_R, u_n and the history in float64 |
| 17 | Tests | `ml3d/tests/test_nn12_train.py:176-177` (asserts \|l0\| < 0.1, i.e. ρ ≈ 1 at init); `:196-203`; `ml3d/g7/tests/test_nn13.py:132-160` (record = fed value, 37 channels), `:251-318` (warm gate vs zero net), `:370-415` (validate cells) | need new asserts for the new form |
| 18 | Job scripts | `experiments/S5_3d/g7port/job/nn13_stamp.py:17-19` (GATED: nn12.py, nn12_train.py, models3d.py, nn13_*.py); `nn13_stages.sh:69-76, 86-87` (train / check / validate stages); `nn13_job3_oof.slurm`, `nn13_job4_inloop.slurm` (`--mem=192G`, L40S, 24 h requeue) | restamp after the edits. RAM and GPU type are affected (§5). |

Not affected: NN3 (all of it), NN2 / Job 2, the data lanes' march, the draw (`NN1_PER_RUN` 12), the FiLM constants and their normaliser, the warm/fresh gate machinery (`nn13_train.py:529-575`).

---------------------------------------------------------------------------------------------------------------------------
## 2. The proposed u⁰-direct form (same as the 1-D plan, per field)

### 2.1 Output
    u⁰_f = m_f + σ_f · g_f(x, c)        f = ρ, ρu, ρv, ρw, E
- g = the net output, O(1).
- m_f = mean over cells of u_n[f]. This is a scalar per field.
- σ_f = max( RMS_cells(u_n[f] − m_f), 1e-3·|m_f|, 1e-3·max_f′(w_f′ σ_f′)/w_f, 1e-30 ). This is a scalar per field.
- m and σ only change the units of the output. No field of u_R, u_Q or u_n is added to the net output. Every cell of u⁰ is a value the net emits.
- The cross-field floor (3rd term) is 3-D only. A field at rest (momentum of a heater: m = 0, RMS = 0) would otherwise get σ = 1e-30, and its target would blow up. This is the same floor the current s uses (`nn12.py:86-88`).

### 2.2 Target
    Y_f = (u*_f − m_f) / σ_f
This is u* itself, in those units. u* is the tight NK root (`data.ustar_of`, started from u_R; the root does not depend on the start when it converges, and §2.8 checks that).

### 2.3 Loss
Keep mean log(ρ² + 1e-30), with ρ = ‖u⁰ − u*‖_w / ‖u_R − u*‖_w.
- ρ is scale-free, and it is the same val metric as today and as 1-D.
- u_R enters only as the yardstick in the denominator, never in u⁰.
- ρ < 1 means "a better start than the rational predictor".
- Per record, log ρ² = log‖u⁰ − u*‖² − (a constant), so the gradient is that of the relative error. Records at every Δt get the same weight in log terms.
- In code: SW = σ·w (normalised by its max, as today), DEN = Σ_f (σ_f w_f)² ‖(u*_f − u_{R,f})/σ_f‖², computed in float64. `_per_record_fn` keeps its formula, but its float32 cast must go (§2.6).

### 2.4 Inputs
- The 37 current channels, unchanged.
- PLUS 5 new channels (u_n[f] − m_f)/σ_f, for 42 in all. Without an absolute-state input the net cannot emit an absolute state (this is the 1-D Q2).
- The 4 FiLM constants are unchanged.
- Net: P1 'nn1d7' sep with cin 42. That is ≈ 4,866 parameters (+360) and ≈ 4,536 MAC per cell (+360).
- New VERSION, e.g. 'nn1-42c4-u0direct-20261030', so an old 37-channel net cannot be fed to the new path, or the reverse. The first conv's shape mismatch makes this fail loudly.

### 2.5 Init
- Flax default (LeCun-normal kernels, zero biases), seeds as the recipe. Drop the ×0.01 last-layer rule.
- With the ×0.01 rule, g ≈ 0, so u⁰ = m, a flat field. That is not a good start either.
- ρ = 1 at init is LOST. At init ρ ≫ 1 (it starts near ‖m − u*‖/‖u_R − u*‖). This is the same as the 1-D plan.

### 2.6 Precision: float64 is mandatory
The net must resolve u* to well below ‖u_R − u*‖ / ‖u* − m‖. On fine-Δt steps that ratio is far below float32 round-off (≈ 6e-8).

Numbers from the 26 Oct data, the median absolute ‖u_R − u*‖ (w-norm, `nn12_job/run_20261026/md/tables/RESULTS.md` §6):

| case | finest Δt | coarsest Δt |
|---|---|---|
| Taylor–Green variant | 5.6e-10 | 1.6e-5 |
| Taylor–Green | 2.9e-9 | 1.1e-5 |
| Kelvin–Helmholtz | 3.8e-8 | 7.5e-5 |
| hot bump | 4.4e-9 | 1.7e-6 |
| slab with pressure | 1.9e-5 | 8.7e-2 |

Dividing by ‖u* − m‖_w (O(1) per cell, summed over 5·64³ cells) gives a needed relative accuracy of roughly 1e-13 to 1e-4.

So, in float64 end to end:
- the records (already float64 on disk),
- X, Y, SW and DEN in the trainer (`nn13_train.py:80, 151-166`),
- jax x64 enabled, with the parameters and forward pass in float64 (a dtype option in `models3d.py`, default float32 so NN2/NN3 stay bit-identical),
- `Net3D.infer` in float64 for this net (it casts to float32 today, `models3d.py:22`).

### 2.7 Safety fallback (unchanged; it is not part of u⁰)
- guard failure or non-finite u⁰ → u_R (`rhem3.py:1237-1241`, admissible has isfinite inside);
- first-attempt rate > max(0.98, 2 crate_p) → restart from u_R (`:1532-1534`);
- all counted per (case, Δt).

u_R therefore stays computed every step: one E⁻¹ action, also needed by 2 of the input channel groups and 1 constant. The cost per step is unchanged versus today's NN1 (§5). Q1 asks whether this is allowed.

### 2.8 Truth checks
- In the in-loop lanes (n1loop, joint), solve u* from BOTH u_R and the fed u⁰. A disagreement beyond the same-root bound counts as "learned start in another basin", per (case, Δt). This is 1-D plan §5. Out of loop, u⁰ does not exist yet, so u* comes from u_R only, as today.
- Truth floor: flag records with ‖u_R − u*‖ ≲ the NK tolerance floor 1e-12(1 + ‖u‖). Their ρ denominator is solver noise. The fine-Δt TGV records may be there. They are counted and shown, not silently ranked. This applies to both forms.

### 2.9 A-priori gate (SUPERSEDED by §9.4; kept for the record)
- Model gate (`check_model`): best val mean log ρ² < 0 (beats the u_R start). This replaces "< zero-net val". The zero-net value is still written to the manifest as a reference.
- A-priori gate (`nn13_validate`): median val ρ < 1 in EVERY val case. Today the gate is the pooled val median (`:112`); 1-D uses every (family, M). Every row of the full table per (split, lane, case, rung = Δt, third) is listed.
- If the gate fails, STOP after the out-of-loop stage (no n1loop / joint NN1 lane) and report the per-cell table (Q4).

### 2.10 Feasibility table before any training (EXTENDED by §9.5)
On the base records, per (case, Δt), report:
- ρ_n = ‖u_n − u*‖/‖u_R − u*‖
- ρ_Q = ‖u_Q − u*‖/‖u_R − u*‖
- ρ_m = ‖m − u*‖/‖u_R − u*‖ (the init level)
- the needed relative accuracy r = ‖u_R − u*‖_w / ‖u* − m‖_w

This uses records already written, so no solve is needed; it is a CPU job, a few minutes. It says where a direct net can beat u_R at all, before GPU hours are spent.

---------------------------------------------------------------------------------------------------------------------------
## 3. Code changes (when approved; tests first, then two fresh reviewers)

1. `ml3d/nn12.py` (additive): `nn1u_units(un, w) → (m, σ)`, `nn1u_raw` / `nn1u_channels` (the 37 channels + 5 absolute), `nn1u_target(ustar, m, σ)`, `nn1u_den(ustar, uR, σ, w)`, new VERSION / channel names. The old `nn1_*` functions stay: the 26 Oct job and `test_nnj16` use them.
2. Scheme: override `_nn1_start` in `ml3d/g7/nn13_scheme.RHEM3NN`. It returns `_b(m) + _b(σ)·g`, through the same `self._feat` / `self._nn` / MAC / axpy ledger calls as `rhem3.py:1422-1435`.
   - `rhem3.py` is NOT edited now: it is in Job 2's gates (`g7_stamp.py:20`).
   - It is folded into `rhem3.py` only after Job 2 finishes. It dispatches on `net.meta['nn1_form']`, with a bit-identity test for every other pred value and a restamp of all gates.
   - Until then a direct-form net only runs through RHEM3NN. Plain `rhem3` pred 'nn1' fails loudly on it (cin 37 ≠ 42).
3. `ml3d/models3d.py`: a float64 option (param and compute dtype, infer without the float32 cast). The default stays float32.
4. `ml3d/g7/nn13_train.py`:
   - `n1_record`: Y, SW = σw, DEN in float64, no `_cast32` for n1.
   - `build`: float64 arrays.
   - `per_record_fn` / `_per_record_fn`: a dtype argument.
   - `fresh_net`: default init, no ×0.01.
   - `zero_net_val`: keep as a reference, and add `urstart_val = 0`.
   - `check_model`: best val < 0.
   - manifest: target '(u* − m)/σ', nn1_form 'u0_direct'.
   - recipe: unchanged (lr 2e-3, 60 epochs, batch 4, patience 40) unless the pilot says otherwise.
5. `ml3d/g7/nn13_validate.py`:
   - ρ from DEN (‖u_R − u*‖), not from ‖sw y‖;
   - the per-case gate;
   - md text "ρ = 1 is the rational start";
   - the feasibility table of §2.10 as a `--reference` mode.
6. `ml3d/g7/nn13_data.py`:
   - in-loop lanes: store the fed u⁰ and solve u* also from u⁰ (the basin check, §2.8);
   - out-of-loop: unchanged.
7. `ml3d/nn12_train.py`: `apriori` ρ (`:632-635`) refuses an nn1_form 'u0_direct' manifest (or computes ρ from DEN). The legacy CLI is otherwise untouched.
8. Tests (laptop, 4³ toys):
   - record = fed value = trainer input, bit-for-bit, in float64 (42 channels);
   - u⁰ = m + σg reproduces the scheme's start exactly;
   - ρ formula equals ‖u⁰ − u*‖_w/‖u_R − u*‖_w computed directly;
   - σ floors (a field at rest);
   - non-finite u⁰ → u_R, counted;
   - plain rhem3 refuses a direct-form net;
   - NN2/NN3 paths bit-identical (float32 default);
   - the warm gate, resume and fallback tests rerun for n1;
   - replace the "|l0| < 0.1" init assert with "init val is finite and > 0".
9. `nn13_stamp.py`: rerun after the edits (the nn13 slurms only; Job 2 gates untouched).

---------------------------------------------------------------------------------------------------------------------------
## 4. What must be regenerated
- **Data: nothing.** The NN1 records (`n1_<j>.npz`) store u*, u_R, u_Q, u_n, u_{n−1}, u_{n−2}, f history, κ, speed and w in float64 (`nn13_data.py:279-283`). m, σ and the new channels are computed from u_n at load. In any case, no nn13 data exists yet: Job 3 has never run.
- In-loop lanes (Job 4) gain one extra NK solve per drawn NN1 record (u* from u⁰).
- Models: none exist in the new form. The 26 Oct NN1 (correction form, failed: best val 8.25, i.e. geometric-mean ρ ≈ 62; ρ 1e3–1e4 on fine-Δt TGV) is not a parent.
- Stamps: the nn13 slurm gate lines only.

---------------------------------------------------------------------------------------------------------------------------
## 5. Cost and time (UNVERIFIED until a pilot)
- **Code:** about 1 day for the coder, plus the two fresh-context reviewers.
- **Feasibility table (§2.10):** CPU, under 1 h, inside Job 3 after data_base.
- **NN1 training out of loop:** 1–3 GPU-h in float32 today (design §3). In float64 on an L40S (FP64 throughput ≈ 1/64 of FP32; the net is small and partly memory-bound), expect ×2 to ×20, i.e. about **2–60 GPU-h**. On an H100/H200 (FP64 ≈ 1/2 of FP32) it is ≈ ×2. A 2-epoch pilot measures it.
- **RAM:** a float64 record is (42 + 5)·64³·8 B ≈ 98.6 MB, against ≈ 44 MB today.
  - Out of loop: ≤ 1,152 records → ≤ 114 GB, which fits `--mem=192G`.
  - In loop / joint (base + lane): ≤ 227 GB, which does NOT fit. Fix: a memmap / streaming loader, or a record cap. This must be built.
- **Job 4 lanes:** + one NK solve per drawn NN1 record, about +1–4 GPU-h per NN1 lane.
- **Run-time cost per step:** the same as today's NN1. u_R (one E⁻¹ action) is kept; the net forward is slightly larger (≈ +9 % MAC) and in float64, so its wall time is larger on L40S. If Q1 drops u_R (inputs and fallback), one E⁻¹ action per step is saved, but that is a different net (32 channels, 3 constants) and the fallback becomes a fresh action when it fires.

---------------------------------------------------------------------------------------------------------------------------
## 6. Risks
1. **Expected outcome: ρ ≫ 1 on most fine-Δt cells.** A 4.9k-parameter conv net would have to emit the full 64³ × 5 state to a relative 1e-13 to 1e-4 (§2.6). Expect ρ < 1, if anywhere, only on coarse-Δt / high-q steps, where u_R is poor (slab, KH at the largest Δt). The pre-registered gate and the §2.10 table decide this per cell. This is stated before any run.
2. **The correction form also failed** on 26 Oct (ρ ≫ 1 at fine Δt, best val 8.25). So a bad result here is not proof that the form is wrong. The scale problem (the target magnitude against the net's resolution) exists in both forms; it is worse in the direct one.
3. **Silent cost:** a start that is worse than u_R but still contracts is not caught by the guard or by the rate fallback (`rhem3.py:1532` fires only above max(0.98, 2 crate_p)). It just costs extra passes. Only the a-priori gate and the online passes-saved table catch it.
4. **float64:** GPU time on L40S (above). Also, float64 must never leak into NN2/NN3 (float32 default plus a bit-identity test).
5. **RAM** for the in-loop stages (above).
6. **Truth floor** on fine-Δt TGV (§2.8).
7. **rhem3 fold-in** is deferred. Until then, only RHEM3NN runs the new form. The 3-D costing lane (another agent) must not cost NN1 through plain rhem3 pred 'nn1' with a new-form net; it fails loudly.

---------------------------------------------------------------------------------------------------------------------------
## 7. Open questions for Sanaa
- **Q1. The u_R fallback.** Keep u_R computed every step: one E⁻¹ action, used by 2 input groups + 1 constant and as the guard/rate fallback. Is that allowed under "u⁰ = NN1"? This is the same as the 1-D Q1. The alternative is to drop all u_R/u_Q inputs: that saves the action, gives a different net (32 channels, 3 constants), and the fallback then costs an action when it fires.
- **Q2. The 5 absolute-state channels** (u_n − m)/σ. They are needed to emit an absolute state. This is the same as the 1-D Q2.
- **Q3. Output units** m_f, σ_f (per-field scalars of u_n, with the 3-D cross-field floor). This is the same as the 1-D Q3. Is the extra floor accepted?
- **Q4. Gate fails** (expected at fine Δt): stop after out of loop and report the table, or continue with NN1 restricted to the cells where median ρ < 1? This is the same as the 1-D Q4.
- **Q5. Feasibility table first** (§2.10, CPU, minutes). May it gate the NN1 GPU training (no training if no cell has r above, say, 1e-3)?
- **Q6. float64 on L40S** (×2–20 time, unverified), or request H100/H200 for the NN1 training stages only?
- **Q7. In-loop RAM:** a streaming loader (more code), or a cap on in-loop NN1 records per run (for example 6 instead of 12)?
- **Q8. rhem3 fold-in timing:** RHEM3NN override now, fold into rhem3 after Job 2 (proposed). Or edit rhem3 now and restamp Job 2's gates (not recommended while Job 2 runs)?

---------------------------------------------------------------------------------------------------------------------------
## 8. 1-D vs 3-D: identical in form, with these declared differences

| item | 1-D plan | this plan | why |
|---|---|---|---|
| output | u⁰ = m + σ·g, scalars | u⁰_f = m_f + σ_f·g_f, per field | 5 fields |
| σ floor | max(RMS, 1e-3·\|m\|, 1e-30) | + 1e-3·max_f′(w σ)/w_f | a field at rest (m = 0) only exists in 3-D |
| target | (u* − m)/σ | the same, per field | — |
| loss | mean log ρ², plain L2 | mean log ρ², w-norm | existing norm difference |
| inputs | 9 + 1 absolute = 10 channels, 4 consts | 37 + 5 absolute = 42 channels, 4 consts | per field |
| init | PyTorch default | Flax default (LeCun-normal) | library default; neither ×0.01 |
| precision | float64 | float64 | — |
| fallback | u_R (guard, non-finite, rate) | the same | — |
| gate | best val < 0, median ρ < 1 per (family, M) | best val < 0, median ρ < 1 per val case | 3-D val split has no M axis (64³) |
| truth | u* from u_R, same-root test, basin check from u⁰ | the same (basin check in-loop only) | — |

---------------------------------------------------------------------------------------------------------------------------
## 9. Revision 2 (30 Oct): the cost goal (binding; supersedes the sections named in the header)

Sanaa: "The point is not only to beat u_R in accuracy, it's also to get to something similar in a much cheaper way. Additionally, especially at high q, u_R might not be the best thing to start from."

### 9.1 Success metric: cost to converge per step
For each start X (NN1 arm, u_R, u_n, u_Q), per step:

    C_conv(X) = C_start(X) + n_pass(X) · C_pass

- n_pass(X) = the passes the g7 loop needs from X to its own accepted stop (the scheme's stop rule, caps and rejects).
- Two units, both reported:
  - f count (f, jvp, f_t and E⁻¹ actions, from the ledger);
  - plain measured wall time.
- The net forward is COUNTED in C_start. The feature build is EXCLUDED and has its own column (`self._feat`).
- Rejects, restarts and fallbacks are paid inside C_conv.
- Tables are per (case, Δt) AND per q band: q < 0.4, 0.4 ≤ q < 1, q ≥ 1.
  - q = the stored per-step q_geo (`nn13_data.py:182-186`), RULED 30 Oct (§9.10).
  - The band is fixed from the base run BEFORE any NN1 number is seen.
- Beside the costs: ρ = ‖X − u*‖_w / ‖u_R − u*‖_w, the accepted-state error ‖u_acc − u*‖_w, and the reject / fallback counts.
- A cheaper start with ρ somewhat > 1 can win. What counts is C_conv(NN1) < C_conv(u_R) at an equal or better accepted-state error.

Out of loop, n_pass is measured by REPLAY: the scheme's own g7 pass loop (`rhem3._passes_g7`, `rhem3.py:1546`) is run from each start on the record's step context. This needs the data-writer change in §9.6.

### 9.2 What each start costs (from the code)
- **One E⁻¹ action** = 2 shifted solves (poles G1, G2) + a pole combination (`rhem3.py:655-670`). In 3-D each solve is GMRES + multigrid to relative residual 1e-12. This is the dominant cost.
- **One pass** (`G`, `rhem3.py:1166-1175`) = f(u) + J f + f_t (`jvp`, `ft`) + 1 E⁻¹ action + vector ops.
- **u_R** (`rational_pred`, `rhem3.py:1178-1189`) = 1 E⁻¹ action + combinations of the stored history (N_q, N_m, N_n, N_dn, `rhem3.py:1146-1155`).
  - setup(u_n) is shared with the passes, so it is not a u_R cost.
  - So u_R ≈ one pass minus its f/jvp/f_t.
- **u_Q** (quintic, `rhem3.py:1198-1200`) = vector ops only. No E⁻¹.
- **u_n** = free.
- **NN1 today** = u_R (1 action, its inputs need it) + forward (4,176 MAC/cell, float32) + feature build (excluded). It is never cheaper to start than u_R; it can only save passes.

### 9.3 Inputs that need u_R / an E⁻¹ action, and an E⁻¹-free set
Builder: `nn12.py:91-109`. Call site: `rhem3.py:1428-1430`.

| inputs | needs u_R? | file:line |
|---|---|---|
| (u_R − u_n)/s, 5 channels | YES | `nn12.py:99` |
| (u_Q − u_R)/s, 5 channels | YES | `nn12.py:99` |
| constant log10(‖u_Q − u_R‖_w / ‖u_n − u_{n−1}‖_w) | YES | `nn12.py:106-107` |
| (u_n − u_{n−1})/s and (u_{n−1} − u_{n−2})/s, 10 channels | no (history) | `nn12.py:99-100` |
| h f_n, h(f_n − f_{n−1}), h(f_{n−1} − f_{n−2}), 15 channels | no (stored f history) | `nn12.py:99-100` |
| conduction and acoustic numbers, 2 channels | no (κ(u_n) and speed(u_n), pointwise) | `nn12.py:101-102`; `rhem3.py:1427` |
| constants log10 CFL, log10 x_max, crate_p | no | `nn12.py:104-108` |

u_R is the only E⁻¹ input. No channel needs any other action.

- **R-inputs (comparison arm):** the current 37 channels + 4 constants. It pays u_R every step.
- **Free-inputs (new arm):**
  - drop the 10 u_R channels and the u_R constant;
  - add (u_Q − u_n)/s (5 channels: the free quintic as the extrapolation cue) and the constant log10(‖u_Q − u_n‖_w / ‖u_n − u_{n−1}‖_w);
  - that gives 32 channels + 4 constants (+5 absolute channels in the absolute form);
  - the start costs the forward + vector ops, saving 1 E⁻¹ action per step whenever no fallback fires.

### 9.4 Fallback without a precomputed u_R
Today the guard (`rhem3.py:1238`) and the rate restart (`:1311`, `:1532-1534`) use the precomputed `uR_g7`.

**RULED (Sanaa, 30 Oct): the fallback is the rational predictor u_R, computed lazily.**
- u_R is computed only when the guard, a non-finite output or the rate test fires.
- Each time it costs 1 E⁻¹ action, charged to that step, and counted per (case, Δt, q band).
- In code, `_solve_g7` gets a thunk instead of an array (in the RHEM3NN override).
- The u_n fallback option is dropped.

This applies to the free-input arms. The R-input arms already have u_R, at no extra cost. Every arm reports the fallback rate × 1 action.

### 9.5 Selection and verdict (replaces §2.9; RULED 30 Oct)
- **Selection** (within each arm, and among sweep runs): by best LOSS, the val mean log ρ², not by cost.
- `check_model`: the model is complete, its best val is finite, and it is below its own init val.
- There is no "median ρ < 1 everywhere" gate.
- **Cost is a reported VERDICT, not a selection rule.** For each selected net, write the full per-(case, Δt, q band) table:
  - C_conv, C_start, n_pass, ρ, accepted-state error, rejects, fallbacks (lazy-u_R actions included);
  - for NN1 and the three reference starts u_R, u_n, u_Q.
- The verdict line per arm: is NN1 cheaper to converge than u_R in the high-q band (q ≥ 1; 0.4–1 also shown), without more rejects or fallbacks and without a worse accepted-state error?
- Never pooled-only; an aggregate only as a footnote.

### 9.6 Feasibility table first (CPU; replaces §2.10)
On the base records, before any training, per (case, Δt, q band):
- ρ of u_R (= 1), u_n and u_Q against u*.
- Each start's C_start, and its replayed n_pass and C_conv (u_R, u_n, u_Q).
- The needed relative accuracy for BOTH output forms:
  - absolute u⁰ = m + σ·g: r_abs = ‖u_R − u*‖_w / ‖u* − m‖_w;
  - increment u⁰ = u_n + s·g: r_inc = ‖u_R − u*‖_w / ‖u* − u_n‖_w.
- r_inc ≫ r_abs. At high q, r_inc may be ≳ 1e-5, in which case the increment form can run in float32 there, with a cheaper forward.

Cost: 3 starts × the replayed passes on each drawn record. CPU, about the base march's pass cost on 12 steps per run: hours, not minutes, at 64³. UNVERIFIED; the pilot measures it.

Data-writer change, made before Job 3 runs. Nothing exists yet, so nothing is regenerated. A replay needs the full step context, which the NN1 records lack today:
- add `Jf` (in HIST_KEYS, `ml3d/g7/data.py:146`) to N1_ARRAYS (`nn13_data.py:60`), +10.5 MB per record;
- add e_prev, q_meas and the g7 step state to the record scalars. Today the candidate scalars carry only crate_p, npass and q_geo (`nn13_data.py:239-242`).

### 9.7 Arms (RULED 30 Oct: the 4-arm bundle is accepted until the feasibility table, then cut; both output forms count as "predicting the starting point")

| arm | output | inputs | fallback | precision |
|---|---|---|---|---|
| A-R | absolute m + σ·g | R-inputs + 5 absolute (42) | precomputed u_R | float64 |
| A-free | absolute m + σ·g | free-inputs + 5 absolute (37) | lazy u_R | float64 |
| I-R | increment u_n + s·g | R-inputs (37) | precomputed u_R | float32 if §9.6 allows, else float64 |
| I-free | increment u_n + s·g | free-inputs (32) | lazy u_R | as I-R |

- References in the same tables: u_R, u_n, u_Q.
- The increment form is NOT a correction from u_Q / u_R: its base is the last accepted state, and the net emits the whole step. Sanaa to confirm (Q9).
- Training: 4 arms × the out-of-loop recipe. The float64 arms run ×2–20 slower on L40S (§5). Cut to 2 arms if Sanaa picks a form or an input set.
- Loss: unchanged (mean log ρ²). Selection is by best val loss; cost is the reported verdict (§9.5).

### 9.8 Questions: resolved and open
- Q9, ruled: the increment form counts. Both forms are kept as arms.
- Q10, ruled: selection by best val loss. Cost is a reported verdict.
- Q11, ruled: lazy u_R fallback. No u_n fallback.
- Q12, ruled: 4 arms until the feasibility table, then cut.
- q band, ruled: the stored q_geo, with no new logging (§9.10).
- Still open: whether the replay fields of §9.6 count as "new logging" (§9.10, last paragraph).

### 9.10 The q band for NN1: what the records would hold (from the code), and the switch
**Which data.** The 3-D NN1 out-of-loop records would come from the nn13 **base lane** (`nn13_data.py:5-7`, `nn13_scheme.py:105-106`):
- the scheme is `rhem3.RHEM3` exactly, rules 'g7' plus the 28 Oct NaN guard, with NO nets (the Job 1 scheme);
- one whole run from t = 0 (ramp start) per (point, rung) of Job 1's case / design / rung plan (`ml3d/g7/families.py`, `data.labels`), train and val splits;
- candidates are every stored macro step (n_dt) that has an e_prev; 12 are drawn per run, 4 per time third (`nn13_data.py:18-24, 234-242`).

The in-loop lanes (n1loop, joint) add steps run with NN1 (and NN2/NN3 in joint) in the loop.

**Which q fields a record holds today.** Only per-STEP scalars (`nn13_data.py:239-242`):
- `q_geo` = the geometric mean of the step's pass rates as the scheme logged them (`srec['rates']`, `_q_geo`, `nn13_data.py:182-186`);
- `npass`;
- `crate_p`, the carried pass-1 rate fed to the net.

It holds NO per-pass qφ, qφ_unc, q_D, rate_tested or q_exact:
- those live in the per-PASS log (`ENT_KEYS`, `data.py:147`), which only the NN2 pass recorder writes;
- q_exact = ‖u_k + d_k − u*‖/‖u_k − u*‖ needs u* per pass.

Out of loop, no net runs, so q_D = qφ_unc at k ≥ 1 (`data.py:357`).

**The 3-D NN2 q band** (`data.py:344-371`, spec v3, Sanaa 29 Oct):
- **Definition:** q_band = max(qφ_unc, q_D) of ONE pass, all known at draw time. q_exact is never used.
- **qφ_unc** = the uncapped Φ secant of pass k, for k ≥ 1:
  - after a plain pass: ‖d_k‖/‖d_{k−1}‖;
  - after a net pass: ‖d_k − d_{k−1} + D_{k−1}‖/‖D_{k−1}‖.
- **q_D** = ‖D_k‖/‖D_{k−1}‖ (with the net):
  - when q_D was not stored (a rate-test reject), the rate_tested value is used instead;
  - at pass 0: the carried min(1, p), and none for a placeholder.
- **Edge cases:** a non-finite value → ∞ (the q ≥ 1 band); none present → the lowest band, counted.
- **Bands:** [0, 0.4), [0.4, 1), [1, ∞) (`data.py:104`).

The supervisor's shorthand "max(qφ_unc, q_D, rate_tested)" matches: rate_tested stands in for a missing q_D.

**NN1 needs a STEP q** (it acts before pass 0). Switch `--n1-qband`:

| value | definition | data needed |
|---|---|---|
| `geo` (default proposal) | q_geo, as stored | none new |
| `max_pass` | max over the step's passes of the NN2 q_band, i.e. max_k max(qφ_unc, q_D or rate_tested) | a per-pass scalar log in the base lane (rhem3's `record_passes` sink, `rhem3.py:411`; scalars only, ≈ KB per step) |
| `pass1` | the pass-1 rate q_D,1, the value that becomes crate_p | the same per-pass log |
| `exact` | max_k q_exact | u* per step (already solved for the drawn steps) + the per-pass iterates. Report only, not known at run time. |

- The band is fixed from the base run before any NN1 number is seen.
- The tables can be written under every switch value at no extra solve cost, once the per-pass scalars are logged.
- ~~Recommendation: log the per-pass scalars in the base lane now (cheap), and let Sanaa pick the band.~~

**RULED (Sanaa, 30 Oct):**
- No data regeneration and no new logging. Use only what the records already hold.
- For 3-D NN1, the q band is the stored per-step **q_geo**, with bands [0, 0.4), [0.4, 1), [1, ∞).
- The per-pass log proposal and the `max_pass` / `pass1` / `exact` switch values are DROPPED. There is no switch.
- Steps with q_geo = None (no finite positive rate) go in the lowest band and are counted.

**Open point for the supervisor (not decided here).** The §9.6 replay of the pass loop from each start (the cost-to-converge numbers out of loop) needs `Jf`, e_prev and the g7 step state stored in the NN1 records. Those are new stored fields. Under this ruling they look excluded too. If so:
- the out-of-loop cost verdict is limited to what the records give (ρ, and the base run's npass, q_geo and crate_p);
- cost to converge is measured only in the in-loop lanes, where the scheme runs from the NN1 start itself.

Sanaa to confirm.

The 3-D NN1 code change is NOT ordered. This file stays a plan.

### 9.9 Alignment with 1-D
The 1-D plan is being updated with the same message. As read at 30 Oct 12:33 it does not yet have the cost metric, the free-input arm or the increment arm.

The intended 1-D mirror:
- R-inputs = 9 channels + 4 constants (u_R in 2 channels + 1 constant);
- free-inputs = 8 channels + 4 constants, with (u_Q − u_n)/s;
- the same q bands, C_conv, gate and arms.

Divergence to note: the 1-D E⁻¹ is a cheap banded solve, so the saving from skipping u_R is relatively smaller in 1-D than in 3-D (GMRES + MG).

---------------------------------------------------------------------------------------------------------------------------
## 10. Rulings of 30 Oct (afternoon/evening) and the build (binding; supersede 9.6 replay and 9.10 "no regeneration")

**Why NN1 at all (Sanaa, 30 Oct):** at q > 1 there is no reason u_R is a good start; that regime is the point of NN1. So every
result is reported per q band, and the high-q band (q ≥ 1) is shown FIRST.

**Data.** No existing record holds NN1's inputs (Job 1 r_*.npz: u, un, dup, dup_prev, kappa, ustar, xN only; the history
spool is deleted, data.py:144, :1270; the 26 Oct NN1 records hold float32 correction channels only). Sanaa approved the
out-of-loop NN1 base-lane data stage and the full chain incl. the in-loop data runs.

**Cells (ruled).** Only (case, Δt) cells with q > 1 OR CFL > 1:
- q > 1: rate > 1 rejections (rate > 1, non-finite rate, learned-start rate fallback) in ≥ 10 % of the cell's steps,
  measured on Job 1's base lane (the stored q_geo never exceeds 1: the rejected attempt's rate is not in it);
- CFL: the design rung value (the middle rung counts as 1.0), so CFL > 1 = the 1.4 rungs, plus hot-bump cells whose
  acoustic CFL (Δt max(|v| + c) / min dx at t = 0, families.py:291) is > 1 by the formula (> 1.01: the 1.4 cap active);
- cells with few NN1 candidates are kept and their counts reported. Switch NN1_SELECT q_or_cfl (default) | q_and_cfl | q |
  cfl | all. Count from Job 1 data: 49 cells (38 train / 11 val).

**Record candidates (ruled).** Stored steps with e_prev, PLUS the steps right after a sub-step fallback (e_prev reset by
rhem3.py:898-900; the Δt-spaced history and u* exist), tagged after_fallback = 1: ≈ 585 records (453 train / 132 val).

**First-step override (ruled, ON for the in-loop data and validation runs).** On the step after a sub-step fallback NN1
sets the start, the first-step estimate is taken at u⁰, and the step gets the normal u_R / u_Q / u_H retries. Recorded per
step: (a) NN1 start, (b) retry fired. rhem3.py is not edited (RHEM3U override, ml3d/g7/nn1u_scheme.py); the scheme's own
first-step rule may change later (out of scope).

**Free input set.** The 1-D launched 'C' set per field: (u_Q − u_n), (u_Q − u_H) + the 25 history + 2 coefficient
channels (37), constant log10(|u_Q − u_H|_w / |u_n − u_{n−1}|_w); replaces the 32-channel proposal of 9.3 (the brief
binds the form to the launched 1-D definition). Form I init ×0.01 on the last layer (1-D); form A Flax default.

**Gate / selection.** check_model = complete, finite, best val below its own init val (9.5); the zero net's val (form A:
u⁰ = m; form I: u⁰ = u_n) is reported beside it (beats_zero_net), not a gate. Winner = the lowest mean log ρ² on the
common val records. Cost to converge is a reported verdict (online tables): cheaper (E⁻¹ actions per step) without more
sub-step fallbacks, more retries or a worse accepted-state error (median, ≤ 1.1 × base), per cell and q band.
Note: an accepted attempt has every pass rate ≤ 1, so the q ≥ 1 band (stored q_geo) holds the sub-step fallback steps.

**Code (branch nn1u-3d-20261030).** ml3d/nn1u.py, ml3d/g7/nn1u_{scheme,data,train,validate}.py, models3d float64 option
(default float32 path byte-identical), job experiments/S5_3d/g7port/job/nn1u_{job.slurm,stages.sh,stamp.py}.
