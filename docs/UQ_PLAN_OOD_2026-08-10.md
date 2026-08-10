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
