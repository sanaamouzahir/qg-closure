# PRE-REGISTRATION — 512-grid coarse arms with 128-mode content (A, B, twin)

Registered **2026-08-07**, before any 512 arm produced a frame. Written and
committed BEFORE submission; job ids appended in §6 at submit time, nothing
else edited. Live jobs (mseas `twf_cape` 1843199, `twf_sub` 1843200) were not
touched.

Payload `ml_closure/nr512_arm.py`, job `ml_closure/nr512_arm_job.sh`,
step-1 probe `ml_closure/nr512_probe.py` (mseas job **1843417**, artifact
`<DNS root>/FPC-const/NR512_probe/nr512_probe.json`). `code_sha` is the
sha256 of the deployed payload, never a job name.

---

## 1. What is being run, and what it actually is

The coarse solver runs on **512²** with its resolved content projected every
step onto **P₁₂₇ = {|kx| ≤ 127 and |ky| ≤ 127}** — the same mode set the 256²
arm carries. The extra grid is spectral headroom, not new physics.

| arm | grid | BC+Brinkman treatment | what it isolates |
|---|---|---|---|
| **A** `NR512_A_unmasked` | 512, P₁₂₇ | the 512 grid's own coarse dealias only — radial 240.4, **inert** on the box (corner 179.6) | Sanaa's spec literally; carries the L007 repeal |
| **B** `NR512_B_mask256` | 512, P₁₂₇ | additionally the 256 arm's **own** coarse dealias mask, ported mode-for-mode | the 3.6% of genuine alias-freedom, L007 preserved |
| **C** `NR_ref_none_jacdealias` | 256 | existing, ruled **primary** reference | baseline |
| **twin** `NR512_twin_*` | 512, P₁₂₇ | as A | the σ_coarse analogue |

**A − B is the experiment.** Everything else is control.

**This is a penalization-discretization decomposition, not an
aliasing-vs-chaos one.** Step-1 measured, at t = 45.09 on the real state:

* **J32 is grid-invariant to 2.2e-15.** `jacobian32.py` already pads to
  `M = 3N/2 = 384` at N = 256, so |k| ≤ 127 products are **already exactly
  alias-free at 256**. The 512 grid changes **no turbulence term whatsoever**.
* The Brinkman penalization **dominates the RHS by ~60×** (full-frame rms:
  Brinkman 277.1, U-advection 5.77, J32 4.40, sponge 3.19, total 276.9).
  That is the only knob 512 touches.
* Its change is **14.1%** of the total RHS, decomposing with identity
  residual **2.4e-18** into **7.1%** true aliasing of the `chi·u` product
  (**3.6%** of it inside the modes the coarse dealias keeps, i.e. the part
  that reaches the state) and **13.4%** the coarse dealias no longer being
  applied to that term.

## 2. Two corrections to the record

Both are the coordinator's, stated at their request so the correction is on
the record and not only in a head.

**(i) The stated rationale for 512 does not survive.** "512 exceeds the 3/2
rule's 384, so products become exactly alias-free" was accepted as a benefit
without checking whether 256 already had the property. It did — the coarse
Jacobian has been exactly alias-free since `jacobian32.py` was written, and
gate G3 above settles it at 2.2e-15.

**(ii) A chaos rate was quoted to explain a model-error divergence.** The
claim "~82% of the arm's decorrelation is intrinsic chaos" was reasoned from
`sigma_intrinsic = 0.575` against `sigma_coarse = 0.705`. **Those are
twin-pair perturbation-growth slopes** — two runs of the *same* system
diverging from *each other*, fitted on `E(t)` over `[2.5, t(E>0.1)]`. The
arm-vs-truth decorrelation is a different object and never enters that
window (corr is already 0.578 at t+1.35). `PAPER_NUMBERS.md` says so
explicitly: *"the no-model arm's fast divergence from truth is NOT chaos …
it is the O(1) magnitude of the omitted SGS term."* The two numbers are not
commensurable and no fraction-of-intrinsic may be formed from them. This is
why the twin pair is run **as its own arm** rather than read off A.

## 3. The prediction (registered; supersedes the coordinator's)

**Superseded prediction (coordinator's, withdrawn):** *the 512 no-closure arm
decorrelates at a rate between 0.575 and 0.705 per t, closer to 0.575 —
materially slower than the 256 baseline.* **Reason for withdrawal:** it
requires aliasing to be a dominant term in the arm's divergence; G3 shows the
Jacobian has none at 256, and §4 shows the metric is insensitive to precisely
what 512 changes. It also mixes the two quantities of §2(ii).

**P1 — arm-vs-truth (the primary).** Arms A and B track the 256 primary
reference `NR_ref_none_jacdealias` to **within ±0.05 in `corr` at every
truth-paired rung out to 3 T_shed** (rungs t−t₀ = 0.27 … 3.24).
**Falsified if** either arm improves `corr` by **> 0.05 at ≥ 3 consecutive
rungs**.

**P2 — decorrelation rate.** The 512 twin σ lands **inside the existing
coarse rung scatter, 0.633–0.769** (`PAPER_NUMBERS.md` §1), fitted the same
way (`nr_decorr_analysis.fit_slope`: log-linear on `E(t)` over
`[2.5, t(E>0.1)]`, per rung, saturated rungs excluded).
**Falsified if** σ_512 **< 0.63**.

**P3 — attribution (the sharp one).** Any difference that does appear is
carried by **A − B**, i.e. by the **13.4% L007 repeal**, not by the 3.6% of
real alias-freedom. Concretely: `|corr_A − corr_B|` exceeds
`|corr_B − corr_C|` at the majority of rungs out to 3 T_shed.
**Falsified if** B departs from C by more than A departs from B — which
would mean alias-freedom in the penalization matters more than the mask
convention, and would be a finding about our discretization worth writing up
on its own.

**Stated in advance so it cannot be claimed as a surprise:** A and B *may*
differ from each other and from C by more than round-off. A 14.1% change to
the term that is 60× the rest of the RHS is not obviously negligible. P1/P2
predict it does not move the *decorrelation*; they do not predict the arms
are identical.

## 4. Prior evidence the predictions rest on

Three existing no-closure arms differ **only** in grid-scale numerics — one
of them (`NR_ref_none`, unmasked J32) diverges to `om_rms` 323 against
truth's 1.4, so the span of treatments is far wider than 256→512:

| t−t₀ | `NR_ref_none` | `+Hou-Li` | `+jac-dealias` (**C**) | Smagorinsky 0.15 |
|---|---|---|---|---|
| 0.27 | 0.767 | 0.769 | 0.766 | 0.796 |
| 0.81 | 0.679 | 0.714 | 0.686 | 0.755 |
| 1.35 | 0.578 | 0.612 | 0.584 | 0.684 |
| 2.70 | 0.440 | 0.491 | 0.440 | 0.566 |

Spread across grid-scale treatments **≤ 0.05**; a real SGS term moves it
**0.10**. The metric is not insensitive in general — it is insensitive to
exactly what the 512 grid changes.

## 5. Conventions and guards fixed in advance

* **Population (§2).** `progress.csv` is scored on **m_rig, 58,433 px**, on
  the **256 representation** against the **original 256 truth product** — the
  same population, metric module (`metrics.metric_row`, metric_version 4) and
  truth object as C, so the comparison is like-for-like. `m_rig_512`
  (234,216 px) is carried as companion columns, never as the headline.
  m_train (34,136 px) is named where used.
* **Round-trip (§1 of the probe).** truncate 512→256 for anything the NN or a
  metric sees, zero-pad 256→512 for anything injected; both through
  `jacobian32._trunc_rfft2/_pad_rfft2`. Lossless to **1.1e-9**, floored by
  the DNS product's f32 disk storage (which leaves 1.4e-11 relative junk on
  the coarse Nyquist lines that the pad zeroes), not by the operation.
* **Masks rebuilt for 512**, not reused: production
  `refilter_specg.build_valid_mask` on the spectrally padded chi fields;
  m_rig_512 = 234,216 px = 1.0021 × 4 × 58,433 and restricts to m_rig_256 on
  the shared collocation points with **0 disagreeing pixels**.
* **D5 guard (mandatory).** P₁₂₇ is applied to the **source** (so the AB2
  history is in-box) and to the state after every step; the state's
  out-of-box amplitude is measured **pre-cut** every 25 steps, asserted zero
  post-cut every step, and `out_of_box_absmax_over_run` is written to meta.
  Without it 1.48% of J32₅₁₂'s energy per step leaves the box and the arm
  becomes a different LES.
* **L008 startup gate.** The re-assembled source is asserted **bitwise equal**
  to production `nr_common.CoarseRollout._base_source` on the live IC before
  any mask or projection is added — the two sides are genuinely independent
  code paths, one of them the production one.
* **L007.** The coarse dealias is applied to the (BC + Brinkman) sum and never
  to J32. Nothing filtered is re-dealiased. Arm A's inertness of the 512
  dealias on the box is **measured** at startup and recorded, not assumed.
* **§10.** No closure is injected in any of these arms, and nothing stored is
  injected anywhere: every term is computed at time t from the live state.
* Preflight (`preflight.py`) clean on `nr512_arm.py` and `nr512_probe.py`
  before any qsub; `&&` throughout; twin σ fitted with the campaign's own
  `nr_decorr_analysis.fit_slope`, never by eye off a correlation.

## 6. Job ids (appended at submit time, nothing above edited)

| arm | job id | out dir |
|---|---|---|
| step-1 probe | **1843417** (`nr512probe2`, ib.q) | `NR512_probe/` |
| product build | **1843428** (`n512prod`, ib.q, exit 0, 36 s) | `NR512_pad/` |
| A unmasked | **1843429** (`n512A`, ibgpu.q) | `NR512_A_unmasked/` |
| B mask256 | **1843430** (`n512B`, ibgpu.q) | `NR512_B_mask256/` |
| twin (as A) | **1843431** (`n512tw`, ibgpu.q) | `NR512_twin_unmasked/` |

## 8. OUTCOME (2026-08-07, all four arms complete; `NR512_VERDICT.json`)

**The premise did not hold.** `oob_max = 0.000e+00` on every arm.

| prediction | verdict |
|---|---|
| **P1** | **HELD.** A vs `NR_ref_none`: median \|Δcorr\| 0.013, max 0.036. B′ vs `NR_ref_none_jacdealias`: median 0.015, max 0.020. Zero rungs with > 0.05 improvement, let alone 3 consecutive. |
| **P2** | **literal falsifier FIRED, on a criterion I mis-specified — see below.** |
| **P3** | **FALSIFIED, and it is the interesting result.** |

**P2, stated honestly.** My falsifier was "σ_512 < 0.63", applied to the
**minimum over rungs**. The eps = 1e-4 rung came in at 0.575, so by the
letter it fired. That criterion was badly chosen: the 256 reference's own
rung scatter has its lower edge *at* 0.633, `PAPER_NUMBERS.md` records ±9.6%
scatter with **one seed per rung** and names direction sampling as the
dominant uncertainty. The controlled comparison is **rung-matched**:

| eps | σ_512 | σ_256 (PAPER_NUMBERS) | Δ | fit window / R² |
|---|---|---|---|---|
| 1e-8 | 0.660 ± 0.003 | 0.714 | −7.6% | [2.5, 15.0], 0.990 |
| 1e-4 | 0.575 ± 0.004 | 0.633 | −9.2% | [2.5, 15.0], 0.978 |
| 1e-2 | 0.828 ± 0.008 | 0.769 | +7.7% | [2.5, 6.35], 0.986 |
| mean | **0.688** | **0.705** | **−2.4%** | |

Two rungs down ~8%, one up ~8%: a wash, inside the documented single-seed
scatter, and **not claimable**. t_double 1.008 vs 0.983 — 2.5%. I am
recording the fired falsifier rather than quietly restating the criterion;
the criterion was mine and it was wrong, the conclusion it was meant to test
(no material change in the chaos rate) is unchanged.
**Caveat stated, not buried:** P₁₂₇ removes ~75% of white-noise variance, so
the realized perturbations are 4.97e-9 / 4.96e-5 / 4.96e-3 — about **half**
the 256 twin's at the same nominal eps. Rates are amplitude-independent in
the linear regime, so the two clean rungs are comparable; the 1e-2 rung
saturates later and has the shortest window.

**P3 falsified, and this is the finding.** The alias-freedom gap (512 vs its
matched 256 arm) **exceeds** the mask-convention spread:

| quantity | median \|Δcorr\| |
|---|---|
| aliasing, unmasked pair (A vs `NR_ref_none`) | 0.0134 |
| aliasing, masked pair (B′ vs `NR_ref_none_jacdealias`) | 0.0148 |
| convention spread on 512 (A vs B′) | 0.0103 |
| convention spread on 256 (`none` vs `jacdealias`) | 0.0068 |

So **3.6% of the RHS in true aliasing moves the solution more than 13.4% in
the L007 repeal.** Mechanism, measured in the step-1 probe rather than
assumed: the aliasing error folds penalization content **down into the
resolved band**, where it corrupts the wake directly; the band-restoration
sits entirely in the **corners** (radial 119.7 → 179.6), where truncating a
body-localised source barely changes the far field. Low-k contamination
beats high-k truncation. Every one of these numbers is ~0.01, an order of
magnitude below the 0.05 tolerance and below the 0.10 a real SGS term moves.

**Direction.** The 512 arms are consistently *slightly better*, not worse:
`rel` is lower at every rung from t+0.81 on (at 3 T_shed, A 1.3345 vs C
1.3821; B′ 1.3470 vs Cp 1.3803) and B′−Cp is positive at 11 of 12 rungs.
Real, small, and useless for the stated purpose: `corr` still falls below
0.5 by ~2.7 t in all four arms. **No longer assessment window.**

**Arm B (mask on BC+Brinkman only, J32 unmasked) DIVERGES** — `rel` 1.49 at
t+0.81, 13.6 at t+3.24, plateauing ~300. The penalization mask and the
Jacobian mask must be applied together, or the corner band gets a Jacobian
source with no sink at the body.

**Step 3 (NN on 512) is NOT run.** The gate was "only if step 2 shows a
materially slower rate". It does not.

---

## 7. AMENDMENT — the A↔C pairing in §1/§3 was WRONG (2026-08-07, after A/B started, before B′ produced a frame)

**Defect, mine.** §1 and §3 compare *both* 512 arms against
`NR_ref_none_jacdealias`. That arm masks **J32** (`jacobian_dealiased: true`);
arm A masks nothing. So "A vs C" differs by the **Jacobian mask** — the
`NR_ref_none` ↔ `NR_ref_none_jacdealias` axis, which is a far larger effect
than the Brinkman aliasing this experiment exists to measure. A comparison
that mixes them cannot attribute anything.

**How it surfaced.** Arm B (`mask256`: mask on BC+Brinkman, J32 left
unmasked) **diverges** — `rel` 36.5 at t+5.4, 188 at t+10.8, 268 at t+16.2,
`corr` ≈ 0 throughout. That configuration matches no 256 reference: the
corner band (radial 119.7 → 179.6) receives a Jacobian source and has no
penalization sink at the body. Reading why B is unlike any 256 arm is what
exposed that A is unlike C for the same reason.

**Pairing rule, adopted.** Each 512 arm is compared with the 256 arm carrying
the **same mask convention**; the residual is then the Brinkman aliasing and
nothing else.

| 512 arm | mask convention | matched 256 arm |
|---|---|---|
| **A** `NR512_A_unmasked` | nothing masked | **`NR_ref_none`** |
| **B′** `NR512_Bp_mask256_all` (job **1843434**) | 256 coarse mask on BC+Brinkman **and** J32 | **`NR_ref_none_jacdealias`** |
| B `NR512_B_mask256` | mask on BC+Brinkman only | *none* — reported as a finding, not used as a control |

**Predictions are unchanged in substance; only the comparator is corrected.**
P1 now reads: A tracks `NR_ref_none` and B′ tracks `NR_ref_none_jacdealias`
to within ±0.05 corr at every rung out to 3 T_shed, falsified by > 0.05
improvement at ≥ 3 consecutive rungs. P3 now reads: the difference between a
512 arm and its matched 256 arm (pure aliasing) is smaller than the
difference between the two mask conventions (`NR_ref_none` vs
`NR_ref_none_jacdealias`, and A vs B′) — i.e. the mask convention dominates
the alias-freedom. P2 is untouched.

**Not amended after the fact to fit a result:** at the time of writing, A's
rungs to 3 T_shed and B's full divergence are known, B′ has not produced a
frame, and no twin σ has been fitted.

---

Deployed payload `nr512_arm.py` sha256
`eb05eba539815ae3dc0e71e8f4836a0661655999c601b6ec4703f4eee6b0d2b7`,
`NR512_SHA = eb4d7db888feac71820ce04658513d5b609207a0` (this file's commit).
Padded 512 product round-trip **1.119e-09** over 444 frames.
All three arms were PENDING when §1–§5 were committed; §6 is the only text
added after submission.
