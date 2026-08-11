# Uncertainty quantification for the OOD cases — diagnosis and plan

**Status:** 2026-08-10. The residual-GP head as configured cannot produce a
useful uncertainty for the OOD members. This document states why, in measured
terms, and gives a ladder to fix it that starts with a free test.

---

## 1. What is wrong, mechanically

The GP is a residual head on a **frozen** CNN:
`r(p) = (Π*(p) − Π̂_CNN(p)) / σ_loc(p)`, a 36-dim RBF-ARD SVGP, with
`Var = σ_loc²·(v_GP + noise)`.

Because the mean is frozen, **the ELBO has no way to reduce the residual**. Its
only remaining lever on the likelihood is the noise term, so it migrates the
variance out of the kernel and into the homoscedastic noise. Measured at the
ELBO fixed point:

| geometry | outputscale | noise | **noise share of variance** |
|---|---|---|---|
| FPSub-sail (v4NR) | 0.00230 | 0.0815 | **97.3%** |
| FPC (v3p) | 0.00221 | 0.1261 | **98.3%** |
| FPCape (converged) | 0.0104 | 0.1856 | **91–97%** |

**Measured update, 2026-08-10.** Those shares use `outputscale` as the kernel's
contribution, i.e. they assume the kernel sits at its RBF ceiling. It does not.
Measured at the actual operating point on `m_train`, using the median `v_GP` (see
R2 below), the noise share is **99.81%** on the submarine, and 92.1–97.3% on cape
and FPC depending on member. The real situation is therefore slightly worse than
this table, not better: `v_GP` is 0.6–29% of `outputscale`, so the kernel is not
even spending the variance budget it has.

The cape run makes the mechanism visible in isolation: outputscale falls
0.0563 → 0.0104 while noise rises 0.0107 → 0.1856, pushing predictive σ from
0.14 to 0.43, while the GP mean improves validation by **0.16%**
(`val_loss` 0.116505 → 0.116315). With no mean skill to pay for the σ cost, val
NLL rises monotonically from epoch 0 and "select lowest val NLL" returns the
**untrained** state — which is why `piff_cape_gpres_v3p` sat at epoch 0 with all
36 ARD lengthscales still at their 0.693 initialisation. FPC escaped only
because its σ started *below* its NLL optimum and rose through it.

Four arms (init-noise 0.01 / 0.9 / 0.98, lr 1e-4) **all converge to the same
fixed point**. This is not a hyperparameter problem and tuning will not fix it.

### 1.1 Consequences that follow directly

- **σ cannot respond to its inputs.** With `k(x,x) ≤ 1` for an RBF kernel, σ is
  trapped in `[√noise, √(noise+outputscale)]` — a span of **±1.4%** on the
  submarine and **±0.9%** on the cylinder. Any experiment whose readout is a
  ratio of two σ evaluations returns 1.00 by construction.
- **Calibration cannot repair it.** Calibration is a scale factor,
  `σ_cal = λ·σ_raw`. The noise *share* is invariant under it, and in a ratio of
  two evaluations at the same pixel λ cancels exactly. Per-region λ does not help
  either — both evaluations sit in the same region.
- **The shape is wrong, not just the scale.** mean(z²) ≈ 1 (λ_global 0.982
  submarine, 1.069 cape) while 1σ coverage is **0.898 against 0.683 nominal**
  (2σ is nearly right at 0.964 vs 0.955). z is sharply peaked with heavy tails;
  a scalar cannot fix a shape.
- **σ mis-ranks risk where it would be deployed.** Spearman(σ, |err|) is 0.124
  globally and **−0.42 in the far field** on the submarine. A negative rank
  correlation is worse than an uninformative one.

---

## 2. The distinction that unlocks the OOD case

`Var = σ_loc²·(v_GP + noise)` mixes two different quantities:

- **`noise` — aleatoric.** Irreducible spread of the residual. Global, constant,
  says nothing about whether an input is familiar.
- **`v_GP` — epistemic.** The kernel's own posterior variance. It **grows away
  from the inducing points**, which is exactly the "have I seen inputs like this
  before?" signal that an OOD case needs.

Reporting total σ blends a 91–98% aleatoric constant with a 2–9% epistemic
signal — so total σ is useless for OOD detection **even though the component
that matters may be perfectly informative underneath it.**

This reframes the problem. The OOD question is not "how large is the residual"
(a magnitude model) but "is this input outside the training distribution" (a
novelty model). `v_GP` is already the second thing. It has simply never been
looked at on its own.

---

## 3. Ladder

### Stage 0 — free, decisive, do this first

**Evaluate `v_GP` alone — kernel variance with the noise term excluded — on
in-distribution versus OOD members**, using the checkpoints that already exist.
No training, no runs.

- in-distribution: FPC-const, FPCape-const, FPSub-sail_3900
- OOD: FPC-telS-A (forcing), FPCape-const_short (geometry), FPSub-sail_6000 (Re)

**Pre-registered outcome.** If `v_GP` is systematically larger on the OOD
members, the epistemic signal exists and is merely drowned by the noise term —
and Stages 1–2 are worth doing. If `v_GP` is flat across in-distribution and OOD
alike, the kernel carries no novelty information and a residual GP is the wrong
instrument entirely; go to §4.

Report as a ratio of median `v_GP` (OOD / in-distribution) per geometry, on a
stated pixel population, with the ARD lengthscales alongside — an axis with a
very long lengthscale is one the kernel ignores, and cannot contribute novelty.

### Stage 0 findings, 2026-08-10 — not yet measured, but the design changed

The measurement did not run (mseas became unreachable). Three things were
established first, and two of them invalidate the test as originally specified.

**1. The GP is 36-dimensional with 32 CNN features, not 20-dim with 16.**
`train_gp_residual.py`'s docstring says "16 frozen CNN features … 20-dim
RBF-ARD SVGP". Every checkpoint in the campaign is **32 features / 36-dim**
(`channels: [64,64,32]`). The docstring has been stale for the whole gpres
campaign; `eval_residual_gp.py` already works around it by reading the dimension
from the saved inducing points rather than the recorded scalar. The 20-dim
figure was repeated in reports and is wrong.

**2. `FPC-telS-A` is not OOD for this GP — it is a training member.**
`piff_fpc_gpres_v3p` has a five-member run list with `lomo_holdout: null`, and
telS-A is in it. Any "OOD forcing" claim against that checkpoint is void. This
mirrors the same trap on the a-priori side, where telS-A's A1–A6 panels are held
out in *time* rather than by member.

**3. Two geometries' checkpoints do not match the campaign's data convention.**
Every FPC and cape gpres checkpoint is **scale-4 `gaussian_jonly_ylp75`**, while
the rollout products are **scale-8 `specg_jac32_dl15`**. `RunData` hard-fails on
the mismatch, so those checkpoints cannot be evaluated on the current products at
all. `FPCape-const_short` exists only in the scale-8 convention, so it is
doubly unavailable. **Only the submarine checkpoint (`piff_sub_gpres_v4nr`)
shares tree, variant and scale with the current data.**

**Replacement design**, requiring no new data and no training: use
**cross-geometry** as the OOD axis, since it is the only OOD available for FPC
and cape — submarine checkpoint against {3900 = in-distribution, 6000 = OOD-Re,
FPC-const and FPCape-const = OOD-geometry}; FPC checkpoint against cape members;
cape checkpoint against FPC members. For the cape use `v3pn001`, which has the
lowest val NLL of the retrains (−0.644, against −0.226 / +0.328 / +0.341) —
`v3p` itself remains the untrained epoch-0 checkpoint.

**The instrument is built and validated**: `ml_closure/stage0_vgp_ood.py`
reports `gp(z).variance` with the likelihood never applied, on a stated
population, with pixel counts per row. It was checked two ways — the likelihood
identity closes to 7.4e-9, and a **positive control separates median
`v_GP/outputscale` 0.116 near the inducing points from 1.043 far from them, a
9× spread.** So a flat result would be a real null rather than a broken probe.

**Pre-registration sharpened.** For an RBF kernel `v_GP ≤ outputscale`, so the
run must report **`v_GP / outputscale`**, not `v_GP`. If that ratio is already
≈1 in-distribution, the kernel sits at its ceiling and **no OOD member can raise
it** — that is a *structural* null and must be reported as such, never as "the
members look alike".

**ARD, cape `v3pn09` last epoch:** `pred_std` 9.80 and `zeta_dot` 4.61 are
effectively ignored; `sdf_D` 0.356 is the most active axis and `zeta` 2.88
intermediate; of the 32 CNN features, spanning 0.41–13.03, **eight exceed 5 and
contribute no novelty**.

### Stage 1 — make the kernel carry the variance

Constrain the homoscedastic noise (fix it, or fit it on held-out data outside
the ELBO) so the ELBO cannot park the variance there. The kernel is then obliged
to explain local structure.

**Acceptance:** noise share below ~50%, and Spearman(σ, |err|) positive in the
far field. Cheap — a refit, not a redesign.

### Stage 2 — heteroscedastic noise

Replace the single global noise scalar with an input-dependent `σ_n(x)` (a
second GP, or a small head on the same 36 features). This is the structural fix:
it lets the model explain *local* variance locally instead of inflating one
global constant, and it separates aleatoric from epistemic instead of summing
them.

**Acceptance:** mean(z²) ≈ 1 **and** reliability holding per region and per |Π|
bin, not just globally.

### Stage 3 — quantile / conformal calibration

The residual is leptokurtic, so no variance model will give correct coverage
through a Gaussian assumption. Calibrate predictive **quantiles** directly. This
was already identified as the endpoint in the 2026-08-03 calibration work.

**Acceptance:** empirical coverage tracking nominal across the full range, per
region and per |Π| bin.

### Stage 4 — optional, only if Stages 1–3 are insufficient

Give the GP a mean it can actually improve — unfreeze the CNN head, or target a
residual that still carries learnable structure. This changes what the model
*is*, so it is last.

---

## 4. If Stage 0 comes back flat

Then the residual GP is the wrong instrument for OOD and the alternatives are
cheaper than fixing it:

- **Feature-space distance.** Mahalanobis or k-NN distance in the frozen CNN's
  16-dim feature space against the training set. Directly measures novelty,
  needs no retraining, and is trivially interpretable.
- **Deep ensemble disagreement.** Spread across independently trained CNNs.
  Expensive to train but the strongest general-purpose epistemic signal.
- **Input-space physics checks.** Re, U(t), body geometry and local shear
  compared against training ranges. Crude, but it would have caught all three of
  our OOD cases by construction, and it never lies about what it measures.

---

## 5. What must not be reported in the meantime

- **σ₂/σ₁ from the input-swap experiment.** It returns 1.00 by construction on
  every geometry and would be misread as a physical null.
- **Total σ as an OOD indicator**, until the noise share is fixed — it is
  91–98% a constant.
- **Any ranking of members by σ**, given the far-field anti-correlation.

## 6. What can be reported now

- The **calibration** numbers are honest as scale statements: mean(z²) ≈ 1 after
  a global λ, with the per-region λ recorded.
- The **failure itself is a result.** That a frozen-mean residual GP degenerates
  to a homoscedastic noise model — reproducibly, across three geometries and four
  initialisations, converging to the same ELBO fixed point — is a finding worth
  stating. It also corrects a claim in the trainer's own docstring, which asserts
  that freezing the CNN structurally closes this failure mode: freezing prevents
  the *trade*, but the noise channel dominates regardless.

---

# Stage 0 RESULTS — measured 2026-08-10 (autonomous overnight run)

Everything below ran on ORCD. Population for every row is
`m_train = RunData.valid = (~strip) & (sdf >= 0)`, conf-derived from the
checkpoint being probed, 8 frames per member, window t in [102, 120]; pixel
counts are in each table. Deployed payload shas are stamped in every job log
(`stage0_vgp_ood.py` 2d3efb97, `stage0_feature_mahalanobis.py` b3100270,
`train_gp_residual.py` e57f9620).

**The short version.** Stage 0 is a null, and it is an *empirical* null, not the
structural one §3 warned about — `v_GP/outputscale` is 0.006–0.29 everywhere, so
the kernel had 3x–170x of headroom it did not use. Stage 1 does not rescue it:
pinning the noise makes the *kernel* abdicate instead. The §4 feature-distance
alternative also fails, and the axis split explains why in mechanical terms.
Separately, the submarine Re-OOD test turns out to have been void from the start
because of a data defect.

## R0. Two failures that must not be read as results

**Both v4NR gpres retrains selected epoch 0 of 100** (cape 20128056, FPC
20128150): val NLL was lowest after the very first epoch and rose monotonically
for 99 more, so `best.pt` is one epoch from initialisation. Their ARD
lengthscales are 0.87–1.00 against the 0.693 init; the trained submarine head
(epoch 94) spans 0.11–9.55 for comparison. This is the `piff_cape_gpres_v3p`
scale-4 failure mode recurring on both geometries, now with the v4NR data
convention. **Only the submarine was a valid Stage 0 test of a trained kernel.**

The `--noise-fix` Stage 1 refits below select epoch 0 as well, for the same
reason, so the whole ladder shares this pathology.

## R1. Consistency reconciliation (L003) — done before any number was reported

The cape probe tripped its own gate: rebuilt `mean sqrt(v_GP + noise)` = 0.774x
the checkpoint's recorded val `mean_sigma_std`, printed as `MISMATCH -- STOP`.
Stopped and reconciled rather than reporting.

Cause: the gate compared a **one-member** probe mean against a statistic the
trainer averaged over **all** training members' val splits. Pooling over every ID
member present:

| checkpoint | ID members | single-member ratio | pooled ratio |
|---|---|---|---|
| cape v4NR | 6 | 0.774 (const alone) | **0.873** |
| FPC v4NR holdTelSA | 4 | 0.801 (const alone) | **0.882** |
| submarine v4NR | 1 | **0.999** | 0.999 (identical) |

The submarine is the control that settles it: its checkpoint has exactly one
training member, so probe and recorded populations coincide exactly, and the
ratio closes to 0.999. The `Var = v_GP + noise` decomposition is therefore sound
and the Stage 0 rows are reportable. The residual ~12% is expected and is not
slack in the decomposition: the trainer's statistic is over random crops inside
each member's own val time-window weighted by that member's val pixel count,
while the probe uses whole frames in one shared window with equal frames per
member. Gate fixed to pool over all ID members and to print them.

## R2. v_GP by member — the epistemic component alone

**Submarine** (`piff_sub_gpres_v4nr`, epoch 94/100 — the only trained head).
43,028 px/frame, outputscale 2.2957e-03, noise 8.1491e-02.

| member | label | v_GP med | v_GP/outputscale | IQR/med |
|---|---|---|---|---|
| FPSub-sail_3900 | ID | 1.5328e-04 | 0.067 | 0.415 |
| FPSub-sail_6000 | OOD (Re) | 1.5398e-04 | 0.067 | 0.416 |

OOD/ID ratio of medians **1.005**, against within-member IQR/median **0.42** —
the shift is ~80x smaller than the scatter it must beat. **But see R5: this test
was void.**

**Cape** (`piff_cape_gpres_v4nr`, epoch 0 — see R0). 39,199 px/frame ID, 40,833
for const_short; outputscale 5.8862e-02, noise 1.2771e-02.

| member | label | v_GP med | v_GP/outputscale | IQR/med |
|---|---|---|---|---|
| FPCape-const | ID | 1.1024e-03 | 0.019 | 1.04 |
| FPCape-sine | ID | 6.5802e-03 | 0.112 | 1.16 |
| FPCape-sine_Phalf | ID | 1.0238e-02 | 0.174 | 1.56 |
| FPCape-ramp | ID | 2.3480e-03 | 0.040 | 0.84 |
| FPCape-ou | ID | 1.7908e-03 | 0.030 | 0.76 |
| FPCape-tel | ID | 4.1554e-03 | 0.071 | 8.11 |
| **FPCape-const_short** | **OOD (geometry)** | **7.8139e-04** | **0.013** | 0.93 |

**FPC** (`piff_fpc_gpres_v4nr_holdTelSA`, epoch 0). 34,136 px/frame, outputscale
4.6282e-02, noise 9.4036e-03. telS-A is a genuine GP-head holdout here
(`--holdout-run FPC-telS-A`), which repairs the void test recorded in the
2026-08-10 findings above — though the standing caveat remains that the frozen
CNN did see telS-A.

| member | label | v_GP med | v_GP/outputscale | IQR/med |
|---|---|---|---|---|
| FPC-const | ID | 2.6320e-04 | 0.006 | 2.52 |
| FPC-sine | ID | 1.3541e-02 | 0.293 | 1.27 |
| FPC-ramp | ID | 7.7279e-04 | 0.017 | 1.18 |
| FPC-ou | ID | 5.2095e-04 | 0.011 | 1.69 |
| **FPC-telS-A** | **OOD (forcing)** | **7.7180e-04** | **0.017** | 1.19 |

**Verdict on §3 Stage 0's pre-registration.**

- **Not a structural null.** `v_GP/outputscale` never exceeds 0.29 and is
  typically 0.01–0.07. The kernel sits far below its ceiling everywhere, so an
  OOD member *could* have raised it.
- **No epistemic signal.** The quantity any OOD ratio must beat is the
  between-ID-member scatter, and that scatter is **9.3x on cape** (1.10e-3 to
  1.02e-2) and **51x on FPC** (2.63e-4 to 1.35e-2). Every OOD member lands inside
  it. On cape the true geometry-OOD member has the **lowest v_GP of all seven** —
  every OOD/ID ratio is below 1 (0.076–0.709), i.e. v_GP ranks the novel geometry
  as the *most familiar* member in the set.
- `v_GP` is tracking a per-member property — forcing schedule / flow vigour — not
  novelty.

**Window caveat.** FPCape-{ramp, ou, tel} end at t = 60.75 / 90.0 / 50.4 and
FPC-ramp at 85.5, so those four rows used the probe's stated fallback (their own
last 20% of frames, which is also their val window) and are measured at a
different physical time than the others. `t_first`/`t_last` are in every CSV row.
The feature-distance runs below exclude those members instead, keeping the
comparison like-for-like.

## R3. Stage 1 — noise fixed and frozen: the kernel abdicates instead

Implemented in `train_gp_residual.py`: `--noise-fix` (absolute) and
`--noise-fix-frac` (fraction of `Var(r)` estimated on the **held-out val split
before training**, i.e. outside the ELBO, which never sees val data — L008), with
`raw_noise.requires_grad_(False)` and the frozen tensor filtered out of the
optimizer and counted, so a silently-unfrozen noise cannot pass as fixed
(verified: 6 trainable, 1 frozen). Per-epoch `noise_share` and `outputscale` are
now logged.

The job's own rationale predicted that pinning the noise would drive the
variational covariance toward 0 and leave the clean Nystrom novelty gap
`k(x,x) - k_xu K_uu^-1 k_ux`. **That prediction was half wrong and the run
refuted it.** The ELBO's `-v(x)/(2*noise)` term does penalise kernel variance —
but `outputscale` is also free, and it collapses:

| arm | noise fixed at | outputscale ep0 -> late | noise share ep0 -> late | selected |
|---|---|---|---|---|
| sub, frac 0.25 | 3.7306e-02 | 5.024e-02 -> **2.493e-03** (20x, ep99) | 0.780 -> 0.991 | ep 0 |
| cape, frac 0.25 | 4.5492e-02 | 5.725e-02 -> **8.276e-04** (69x, ep99) | 0.716 -> 0.996 | ep 0 |
| FPC, frac 0.25 | 1.5844e-02 | 4.513e-02 -> **3.688e-03** (12x, ep50) | 0.582 -> 0.983 | ep 0 |
| sub, frac 0.05 | 7.4611e-03 | 5.024e-02 -> **1.586e-03** (32x, ep50) | 0.414 -> 0.968 | ep 0 |

The 0.05 arm is the bracket and it settles the question: pinning the noise **5x
harder** (0.00746 against 0.03731) still ends with the kernel collapsed and the
noise share at 96.8%. The failure is not sensitive to the strength of the
constraint, so it is structural rather than a matter of choosing a better value.
Note also that both frac-0.25 arms *start* inside the plan's acceptance band
(noise share 0.58–0.78 at epoch 0, and 0.41 for frac 0.05) and leave it during
training — which is why "noise share < 50%" was never going to be the informative
criterion: it is a property of the initialisation, not of the fitted model.

So the noise share still ends at ~99%, now because `v_GP` collapsed rather than
because the noise grew. **Stage 1 fails, and it fails informatively:** the
degeneracy is not about which channel the ELBO prefers. With the mean frozen and
the residual unpredictable from these features (val R2 -0.88 cape, +0.08 FPC),
*every* noise contract drives the kernel to switch itself off. The acceptance
criterion "noise share < 50%" was never reached from either direction.

Held-out `Var(r)` came out ~2x the train-sampled value on sub (0.1492 vs 0.0771)
and cape (0.1820 vs 0.0909) and slightly below it on FPC (0.0634 vs 0.0702) — a
generalisation gap worth its own look, recorded here because the noise contract
is built on it.

## R4. §4 alternative — feature-space Mahalanobis, and where the distance lives

`stage0_feature_mahalanobis.py`, CPU. It reads **only the frozen CNN state**
carried in each gpres checkpoint and never the GP, so it is **immune to the
epoch-0 failure of R0** and is the only measurement valid on all three
geometries. Sigma is fitted on t in [30, 96] (train) and every member scored on
t in [102, 120] (val), so the ID reference is out-of-sample.

**Instrument certified.** The positive control returns
`E[d2(z + k*sigma*v_top)] = r_eff + k^2` to five decimals at k = 0, 3, 10, and
the displacement term recovers 9.0000 and 100.0000 against 3^2 and 10^2 exactly.

**A defect the control caught.** `cond(Sigma)` is **infinite** before the ridge on
all three geometries: the 36 GP input axes are linearly dependent. The
expectation of a Mahalanobis distance is then the *effective rank*
`r_eff = tr(Sigma_sample . Sigma_ridged^-1)`, not the nominal dimension —
measured **30.84 (sub), 24.20 (FPC), 30.01 (cape)** against d = 36. FPC's inputs
span only ~24 of their 36 directions. The first run's control "failed" at 14–33%
purely because it compared against d; with r_eff it is exact. Directions inside
the ridge floor are damped, not measured, and that is stated in the output.

**All 36 axes** — the distance separates everything from everything:

| geometry | ID-vs-ID null band AUROC | ID-vs-OOD AUROC |
|---|---|---|
| cape | [0.749, 0.999] | [0.000, 0.436] |
| FPC | [0.000, 1.000] | [0.001, 1.000] |
| submarine | (no 2nd ID member) | **0.504** |

The FPC row is degenerate and unreadable: FPC-telS-A's d2 was 63434.80 with
**IQR/median 0.000** — constant to six figures across 160,000 pixels. A pixelwise
novelty measure cannot be constant over 160,000 pixels; that is the signature of
a per-member *constant* axis setting the distance. So the axes were split.

**32 learned CNN features only** — the separation vanishes:

| geometry | ID-vs-ID null band AUROC | ID-vs-OOD AUROC | verdict |
|---|---|---|---|
| cape | [0.497, 0.534] | [0.390, 0.434] | ID members mutually indistinguishable; the geometry-OOD member is *more* typical than in-distribution data |
| FPC | [0.312, 0.700] | [0.367, 0.637] | OOD range strictly inside the null band |
| submarine | (none) | 0.504 -> (cnn) see R5 | unchanged |

FPCape-sine's d2 median falls from **14647.01 to 0.47** when the 4 conditioning
axes are dropped; FPCape-const_short from 0.34 to 0.32 against const's 0.39.

**4 conditioning axes only** — and here is the mechanism:

| member | d2 med (extras only) | IQR/med |
|---|---|---|
| FPCape-const (ID) | 0.04 | 0.011 |
| FPCape-sine (ID) | 138574.00 | 0.390 |
| FPCape-sine_Phalf (ID) | 309767.59 | 0.913 |
| FPCape-const_short (OOD) | **0.04** | 0.010 |
| FPC-const (ID) | 0.06 | 0.030 |
| FPC-sine (ID) | 373086.99 | 0.800 |
| FPC-ou (ID) | 16466.70 | 0.674 |
| FPC-telS-A (OOD) | 190943.97 | **0.000** |
| FPSub-sail_3900 (ID) | 0.14 | 0.041 |
| FPSub-sail_6000 (OOD) | 0.14 | 0.043 |

The 4 extras have **effective rank 2.00 of 4**. `zeta` and `zeta_dot` are one
value per frame, and on a constant-inflow fit member they have *zero* within-member
variance, so they land in the ridge null space. A member with a different constant
`zeta` therefore scores `d2 ~ (delta zeta)^2 / (ridge floor)` — a **division by the
regularisation constant, not a measurement** (CONVENTIONS §12, no small-over-small).
That is the entire source of the five-order-of-magnitude "separation" in the
all-axes run, and it is an artifact.

Where the two members share `zeta` — cape const vs const_short, both constant
inflow, and the two submarine members (both `zeta = 0`, see R5) — the extras give
**identical** d2 (0.04 vs 0.04; 0.14 vs 0.14) and AUROC 0.459 / 0.508. The +50%
body-size change does not register on `sdf/D` either, which is unsurprising:
`sdf` is normalised by `D`, so the body is unit-sized in both geometries by
construction.

**Consistency check (L003).** Two independent instruments agree, member by
member: FPC-sine has both the largest v_GP (1.354e-2) and the largest all-axis d2
(134516); FPCape-const_short has both the lowest v_GP (7.81e-4) and the lowest d2
(0.34 vs const's 0.43). Independent methods ranking the true geometry-OOD member
as the most familiar in the set is why this null is reportable rather than
suspicious.

## R5. DATA DEFECT — the submarine Re-OOD test was void (L010)

`FPSub-sail_6000`'s shipped inlet table `U_of_t.npz` carries **Re = 3900 for all
2,480,001 entries**, and the product's `Re_snap` carries 3900 for all 688 frames.
Its solver `config.yaml` has `nu = 4.1887e-04`.

Cross-check, both members: `nu * Re = U * D = 2.5133` with U = 2.0 and
D = 1.256637. So `nu = 6.4443e-04 -> Re 3900` and `nu = 4.1887e-04 -> Re 6000`,
and the two nu differ by exactly 6000/3900 = 1.5385. **The run really is at
Re 6000; the metadata shipped with it says 3900.**

This matters because `dataset_piff` builds `zeta = (Re_snap - 3900)/1700` from
that field, and `zeta` is both the FiLM conditioning variable and GP input axis
F+1. So **zeta = 0 for both members**: the OOD member was presented to the
network, and to the GP, as identically in-distribution on the one axis that
encodes Re.

Consequences:

- The submarine "Re-OOD" result (v_GP ratio 1.005, feature AUROC 0.504) **is not
  evidence that the GP cannot detect a Re shift.** The Re label never reached the
  model. That row must be withdrawn as an OOD test.
- The physics did differ: the boxcut lines record the Pi target rms in the same
  window as **1.0479 (3900) vs 1.4783 (6000), +41%**. A member whose closure
  target is 41% larger in rms is invisible on the conditioning axis and produces
  AUROC 0.504 in feature space.
- `nr_sub_v4` (the frozen CNN) and `piff_sub_gpres_v4nr` both trained on
  `FPSub-sail_3900` only, so no training run was corrupted by this. The exposure
  is to any evaluation or rollout that used sail_6000 believing it was
  Re-conditioned — those are to be audited.
- **A live job is affected.** `closure_forcing.py:231` sets
  `zeta_tab = r.zeta_snap` and interpolates it per step (line 430), so the
  mseas LES-CNN rollout on `FPSub-sail_6000` (SGE 1850877, running) conditions
  the CNN at **zeta = 0 for all t**. This is not a reason to kill it: the CNN
  trained only on sail_3900, where zeta is identically 0, so zeta = 0 is the
  only in-range value there is and the "correct" 1.235 would be extrapolation
  on an axis with zero training variance. But the run **must not be described as
  a Re-conditioned rollout**. What it actually is — and is still a legitimate
  test — is the Re-3900-trained closure applied blind to a Re-6000 flow.
- **Action:** rebuild `FPSub-sail_6000`'s inlet table / `Re_snap` from its own
  `nu`, or rename the field per L010 so no consumer can read a known-wrong Re
  under an authoritative key. Until then sail_6000 is not a usable Re-OOD member.

## R6. Verdict and pivot

Against §3 Stage 0's pre-registration: **the epistemic signal does not exist in
this instrument, and the kernel is not the (only) thing at fault.**

1. `v_GP` carries no novelty information, and not because it is at its ceiling.
2. Stage 1 (constrained noise) does not recover it — the kernel switches off.
   Stage 2 (heteroscedastic noise) inherits the same problem: it is a better
   *aleatoric* model, and nothing here is limited by the aleatoric model.
3. The frozen CNN's 32-dim feature space does not separate a +50% obstacle
   change, so **no** uncertainty head built on those features — GP, deep ensemble,
   or heteroscedastic — can detect it. This is the finding that generalises beyond
   the GP.
4. What *did* separate members was the conditioning input `zeta`, restating which
   member this is — and it did so through a division by the ridge floor, so even
   that was not a measurement.

**Recommendation (§4, third bullet).** Pivot to **input-space physics checks** —
Re, U(t), body geometry (D, x_c, y_c from the certified manifest) and local shear
compared against training ranges. §4 called them crude but honest about what they
measure; R5 upgrades that argument, because an input-space check is also the only
thing in this ladder that would have **caught the sail_6000 metadata defect**
rather than silently absorbing it. Stages 1–3 should not be pursued on the
current frozen-mean / frozen-feature design.

Stage 4 (give the GP a mean it can actually improve) is now the only *learned*
route left that addresses the cause, and it should be weighed against simply
reporting calibrated aleatoric uncertainty plus an input-space in-range flag.

## R7. Jobs, in order

| job | what | outcome |
|---|---|---|
| 20134419 | v_GP, all ID members, cape + FPC | between-member scatter 9.3x / 51x |
| 20134997 | v_GP, cape + true geometry-OOD `FPCape-const_short` | OOD lowest of 7 |
| 20134998 / 20134999 / 20135000 / 20135001 | Stage 1 refits (sub/cape/FPC n25, sub n05) | kernel abdicates; ep-0 selection |
| 20135389 | Mahalanobis, all 36 axes | separates every member from every other |
| 20135559 | Mahalanobis, axis split (cnn / extras) | separation is entirely in 2 zero-variance conditioning axes, via the ridge floor |

`FPCape-const_short` was relayed mseas -> ORCD (449 MB, md5 verified on both
sides) and manifested with `nr_make_manifest.py` (geometry checks 2/2 PASS):
**D 1.0 -> 1.5, y_c 4.000 -> 2.667**, 489 frames to t = 220.05, so the cape OOD
axis is a genuinely different body and the [102, 120] window is real frames, not
a fallback.
