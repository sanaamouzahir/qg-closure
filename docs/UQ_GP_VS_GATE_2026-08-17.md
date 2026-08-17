# The GP-uncertainty finding: why `v_GP` sees nothing and the input-space gate sees everything

**Date:** 2026-08-17. Self-contained. Every number below was re-read from the
artifact named beside it; nothing is quoted from a summary. Where a stated
number was wrong it is corrected inline and marked **CORRECTION**.

Sources read: `docs/UQ_PLAN_OOD_2026-08-10.md` (R2, R5, R8, R9),
`ml_closure/stage0_vgp_ood.py`, `ml_closure/train_gp_residual.py`,
`ml_closure/ood_gate.py`, `ml_closure/ood_summaries.py`,
`ml_closure/diagnose_piff.py`, `analysis/paper_plots/pp_uq_gate.py`,
`analysis/paper_plots/pp_uq_calibration.py`,
`analysis/paper_plots/gate_stage/*.npz` + `recut_*.csv`,
`analysis/paper_plots/rec_uq_calibration.json`.

---

## 1. The GP limitation — what was measured

**Quantity.** `v_GP = gp(z).variance`, the SVGP latent posterior variance with
the likelihood noise never applied. Reported as `v_GP / outputscale` because
for an RBF kernel `v_GP <= outputscale`, so the raw number cannot be read
without its ceiling.

**Population, identical for every row.** `m_train = RunData.valid =
(~strip) & (sdf >= 0)` — obstacle interior, sponge and the upstream cut
excluded — conf-derived from the checkpoint being probed. 8 frames per member,
window `t in [102, 120]`. Pixels per frame: 43,028 submarine; 39,199 cape ID
(40,833 for `const_short`); 34,136 island. Probe `stage0_vgp_ood.py`, sha
2d3efb97, run on ORCD.

**Instrument certified before use.** Decomposition identity
`lik(gp(z)).variance - (gp(z).variance + noise)` closes to 7.4e-9. Positive
control separates median `v_GP/outputscale` 0.116 near the inducing points from
1.043 far from them — a 9x spread — so a flat result is a real null, not a dead
probe. Degenerate control (whitened `S = I`) returns `v_GP == outputscale`
exactly, which is how a structural null would announce itself.

### Island — `piff_fpc_gpres_v4nr_holdTelSA`, selected checkpoint (epoch 0 of 100)

`outputscale` 4.6282e-02, `noise` 9.4036e-03.

| member | label | `v_GP` med | `v_GP/outputscale` | IQR/med |
|---|---|---|---|---|
| FPC-const | ID | 2.6320e-04 | 0.006 | 2.52 |
| FPC-sine | ID | 1.3541e-02 | **0.293** | 1.27 |
| FPC-ramp | ID | 7.7279e-04 | 0.017 | 1.18 |
| FPC-ou | ID | 5.2095e-04 | 0.011 | 1.69 |
| **FPC-telS-A** | **OOD (forcing)** | **7.7180e-04** | **0.017** | 1.19 |

`telS-A` is a genuine GP-head holdout here (`--holdout-run FPC-telS-A`). The
frozen CNN underneath did see it — standing caveat.

### Cape — `piff_cape_gpres_v4nr`, selected checkpoint (epoch 0 of 100)

`outputscale` 5.8862e-02, `noise` 1.2771e-02.

| member | label | `v_GP` med | `v_GP/outputscale` | IQR/med |
|---|---|---|---|---|
| FPCape-const | ID | 1.1024e-03 | 0.019 | 1.04 |
| FPCape-sine | ID | 6.5802e-03 | 0.112 | 1.16 |
| FPCape-sine_Phalf | ID | 1.0238e-02 | **0.174** | 1.56 |
| FPCape-ramp | ID | 2.3480e-03 | 0.040 | 0.84 |
| FPCape-ou | ID | 1.7908e-03 | 0.030 | 0.76 |
| FPCape-tel | ID | 4.1554e-03 | 0.071 | 8.11 |
| **FPCape-const_short** | **OOD (geometry)** | **7.8139e-04** | **0.013** | 0.93 |

`const_short` is a genuinely different body: D 1.0 -> 1.5, y_c 4.000 -> 2.667,
manifest geometry checks 2/2 PASS, 489 real frames to t = 220.05, so the
[102, 120] window is real frames and not a fallback.

### The verdict on the pre-registration

- **Not a structural null.** `v_GP/outputscale` never exceeds 0.293 and is
  typically 0.006–0.07. The kernel sits 3x–170x below its ceiling everywhere,
  so an OOD member *could* have raised it and did not.
- **No epistemic signal.** The quantity an OOD ratio must beat is the
  between-ID-member scatter: **51x on the island** (2.632e-4 -> 1.354e-2) and
  **9.3x on the cape** (1.102e-3 -> 1.024e-2).
- Island: `telS-A` at 7.718e-4 lands **strictly inside** the ID range.
- **CORRECTION.** Cape: `const_short` at 7.814e-4 does **not** land inside the
  ID range — it lands *below* its floor, and is the **lowest of all seven
  members**. Every OOD/ID ratio is < 1 (0.076–0.709). That is worse than
  "inside the scatter": `v_GP` ranks the novel geometry as the **most familiar**
  member in the set. State it that way; "inside the scatter" understates it.
- `v_GP` is tracking a per-member property — forcing schedule, flow vigour —
  not novelty. The largest `v_GP` on both geometries belongs to the *sinusoidal*
  ID member.

### The spread collapse with kernel training (R8, job 20136582)

`best.pt` is epoch 0 on both cape and island, because val NLL is a *sigma*
criterion and sigma got worse from the first epoch. `last.pt` from the same runs
is the trained kernel — cape ARD `pred_std` 1.249, `zeta` 2.993, `zeta_dot`
8.228, features 0.204–9.147; island `pred_std` 4.008, `zeta` 2.198, features
0.386–8.350, against the 0.693 initialisation.

| geometry | ID range of `v_GP` med | OOD member | OOD/ID ratios | within-member IQR/med |
|---|---|---|---|---|
| cape (7 members) | 1.0363e-04 – 1.0676e-04 | `const_short` 1.0365e-04 | 0.971 – 1.000 | 0.007 – 0.057 |
| island (5 members) | 1.0319e-04 – 1.1352e-04 | `telS-A` 1.0481e-04 | 0.923 – 1.016 | 0.008 – 0.051 |

Between-member spread, selected checkpoint -> trained kernel:

- island **51x -> 1.10x** (1.1352e-4 / 1.0319e-4 = 1.100)
- cape **9.3x -> 1.03x** (1.0676e-4 / 1.0363e-4 = 1.030)

Noise share rises to **0.9987** (island) / **0.9994** (cape).

- **CORRECTION.** The trained end of that collapse is **epoch 99**, the last of
  100 (`last.pt`), not "epoch 100". And the *other* end is the **selected**
  checkpoint, which is **epoch 0** — one epoch from initialisation, not a
  converged state. The honest reading: the epoch-0 kernel still sat near its
  prior, where `v_GP` tracks the Nystrom gap and therefore varies; training
  drives `outputscale` down and `v_GP` converges to a near-uniform constant.
  Both admissible checkpoint selections give a null, from opposite ends.

**R1 consistency gate, closed.** On matched populations the rebuilt
`mean sqrt(v_GP + noise)` reproduces the checkpoint's recorded `mean_sigma_std`
to 3–4 significant figures: cape 4.3229e-01 vs 4.3233e-01 (ratio 1.000,
1,881,552 px over 6 members), island 2.8202e-01 vs 2.8222e-01 (0.999,
1,092,352 px over 4), submarine 2.7963e-01 vs 2.7981e-01 (0.999). The earlier
0.774/0.801 mismatch was a one-member-vs-all-members population error and
nothing else.

### Why the submarine row is excluded

- `FPSub-sail_6000`'s shipped inlet table `U_of_t.npz` carries **Re = 3900 for
  all 2,480,001 entries**, and the product's `Re_snap` carries 3900 for all 688
  frames. Its solver `config.yaml` has `nu = 4.18867e-04`.
- Closure check with no assumed reference length: `nu * Re = U * D = 2.5133`
  with U = 2.0, D = 1.256637. So `nu = 6.4443e-04 -> Re 3900` and
  `nu = 4.18867e-04 -> Re 6000.2`; the two `nu` differ by exactly
  6000/3900 = 1.5385. **The run is at Re 6000; its metadata says 3900.**
- `dataset_piff` builds `zeta = (Re_snap - 3900)/1700`, and `zeta` is both the
  FiLM conditioning variable and GP input axis F+1. So **`zeta = 0` for both
  submarine members**: the Re shift never reached the model or the GP. The
  physics the conditioning should have carried is 1.2354.
- Consequence: the submarine `v_GP` ratio 1.005 (1.5328e-04 ID vs 1.5398e-04
  OOD) and the feature-space AUROC 0.504 are **not evidence that the GP cannot
  detect a Re shift**. The test was void before it ran. Row withdrawn (R5).
- The physics did differ — Pi target rms 1.0479 (3900) vs 1.4783 (6000),
  **+41%** — which is what makes AUROC 0.504 in CNN feature space a separate,
  real finding rather than a tautology.
- **The defect is wider than one member (R9).** `check_re_consistency.py` over
  all 16 noreflection members: `D_implied = Re_snap * nu / U` must be identical
  within a geometry family. FPC 5 members and FPCape 7 members both return
  1.256638 with relative spread 0.0000 — **clean**. FPSub returns spread 7.11 —
  **two** of four members wrong: `sail_6000` (true Re 6000.2, ships 3900) and
  `sail` (true Re 502.7, ships 3900). Every FPSub member ships 3900 regardless
  of the viscosity its solver ran with.
- **Scoping that matters:** the cape geometry-OOD result, the centrepiece
  negative finding, is on a **clean** family and is unaffected.

---

## 2. Why it fails — the mechanism

**The SVGP predictive variance does not depend on the residual targets.**
Read off `train_gp_residual.py`: `ResidualSVGP` is a
`gpytorch.models.ApproximateGP` with `VariationalStrategy(self,
inducing_points, CholeskyVariationalDistribution(m),
learn_inducing_locations=True)`, `ConstantMean`, `ScaleKernel(RBFKernel(ard))`.
For that strategy the latent marginal at a test point `phi` is

```
mu_i  = k_i^T K_ZZ^{-1} m
s_i^2 = k_ii - k_i^T K_ZZ^{-1} (K_ZZ - S) K_ZZ^{-1} k_i
```

with `k_i = k(phi, Z)`, `k_ii = k(phi, phi) = outputscale`, and `(m, S)` the
variational mean and covariance. **The targets `r` appear in `mu_i` through `m`
and nowhere in `s_i^2`.** `r` influences `s_i^2` only indirectly, through the
hyperparameters and `S` the ELBO happens to select — never through the value of
`r` at `phi`. `stage0_vgp_ood.py` reports exactly this object
(`gp(z).variance`, likelihood never applied).

**Therefore `v_GP` is an input-space novelty measure and nothing else.** It can
only detect what is far *in its own input space*. This is the crux; everything
after it is a question about that space.

**The input space is 36-dimensional and almost entirely CNN.** `GP_EXTRA = 4`;
the input is `z = [F frozen CNN features, pred_std, zeta, zeta_dot/zdot_sd,
sdf/D]` with **F = 32** on the v4-NR line (read from the checkpoint, not
assumed — the docstring's old "16 features / 20-dim" was stale for the whole
gpres campaign). So 32 axes are raw CNN features and a 33rd, `pred_std =
cnn.head(f)`, is a function of those same features — **33 of 36 axes route
through the encoder**. Only `zeta`, `zeta_dot`, `sdf/D` do not.

**Measured answer to "are OOD inputs far in CNN feature space?" — no.**
`stage0_feature_mahalanobis.py`, reading only the frozen CNN state carried in
each gpres checkpoint and never the GP, so it is immune to the epoch-0
selection failure. Sigma fitted on `t in [30, 96]` (train), every member scored
on `t in [102, 120]` (val), so the ID reference is out of sample. Instrument
certified: `E[d2(z + k*sigma*v_top)] = r_eff + k^2` to five decimals at
k = 0, 3, 10.

On the **32 learned CNN features alone**:

| geometry | ID-vs-ID null band AUROC | ID-vs-OOD AUROC |
|---|---|---|
| cape | [0.497, 0.534] | [0.390, 0.434] |
| island | [0.312, 0.700] | [0.367, 0.637] |
| submarine | (no 2nd ID member) | 0.504 (void, see R5) |

Cape ID members are mutually indistinguishable and the geometry-OOD member is
*more typical* than in-distribution data. Island's OOD range sits strictly
inside its own null band. A +50% obstacle change does not register.

**One artifact that must not be mistaken for a signal.** On all 36 axes the
distance appears to separate everything from everything (island OOD AUROC up to
1.000). It does not. `cond(Sigma)` is **infinite** before the ridge on all three
geometries — the 36 axes are linearly dependent, `r_eff = tr(Sigma_s
Sigma_r^{-1})` is 30.84 / 24.20 / 30.01 against d = 36. The 4 conditioning extras
have effective rank **2.00 of 4**: `zeta` and `zeta_dot` are one value per frame
and have *zero* within-member variance on a constant-inflow member, so they land
in the ridge null space and a member with a different constant `zeta` scores
`d2 ~ (delta zeta)^2 / ridge_floor` — a division by the regularisation constant,
not a measurement. Signature: `FPC-telS-A` had d2 = 63434.80 with **IQR/median
0.000** — constant to six figures across 160,000 pixels. `FPCape-sine`'s d2
median falls from **14647.01 to 0.47** when the 4 extras are dropped. Where two
members share `zeta` (cape `const` vs `const_short`; both submarine members) the
extras give **identical** d2 (0.04 vs 0.04; 0.14 vs 0.14), AUROC 0.459 / 0.508.

**Name the mechanism: feature collapse.** A discriminatively trained encoder
becomes invariant to every input direction that does not move its target. "This
body has corners I have never seen" is exactly such a direction — the closure
target `Pi*` is normalised by `sigma_loc` and the body by `D` (`sdf` is `sdf/D`,
so the obstacle is unit-sized in both geometries **by construction**), so
nothing in the loss rewards keeping obstacle shape in the representation. Once
the encoder has discarded it, no head built on those features — GP, deep
ensemble, or heteroscedastic — can recover it. That is the finding that
generalises past the GP.

**Corroborating direction (R8).** More kernel training makes `v_GP` *less*
discriminative, not more: spread 51x -> 1.10x and 9.3x -> 1.03x while noise
share goes to 0.999. There is no "train it longer" escape.

**And Stage 1 does not rescue it.** Pinning the noise
(`raw_noise.requires_grad_(False)`, filtered out of the optimizer, 6 trainable /
1 frozen verified) makes the *kernel* abdicate instead: `outputscale` collapses
12x–69x and the noise share still ends at 96.8–99.6%. The 0.05 arm brackets it —
pinning 5x harder (0.00746 vs 0.03731) changes nothing. The failure is
structural, not a hyperparameter.

---

## 3. What "the gate worked" means — concretely

**What the gate is.** `ml_closure/ood_gate.py`. A Gaussian mixture fitted to
per-window **summary features of the coarse state**, scoring each new window by
`s = -log p(x)`. It is a density model in **input space**. It does not touch CNN
feature space and it does not consult the model's own confidence at any point.
That is the whole design intent: the signal must not route through frozen CNN
features (the Stage-0 null) nor through quantities a rollout cannot provide.

**Features — 17, all computable from coarse state + static geometry + manifest
schedules alone** (`ml_closure/ood_summaries.py`):

`slope_closure`, `logZ_total`, `frac_closure`, `frac_lowk`,
`om_{mean,std,skew,kurt}_near`, `om_{mean,std,skew,kurt}_far`, `u_std`, `v_std`,
`zeta`, `zeta_dot`, `U`.

Populations, stated once and inherited by every consumer: pixel statistics on
`RunData.valid` intersected with the `sdf` split (`near = sdf <= eval_split_D*D`,
`far` otherwise); spectra on the full-frame FFT of the valid-zeroed normalised
vorticity, same convention at fit and score so the mask leakage is common mode;
schedule features are frame scalars from the manifest tables.

**Windows and populations.** `window_frames = 4`. Fit population = every
training member's **train** time-window frames. Calibration population = the
**val** time-window frames — held out, disjoint **by time** (rule 7). Component
count by BIC.

| gate | training members | fit windows | calibration windows | kept axes | GMM k |
|---|---|---|---|---|---|
| island | FPC-{const, sine, ramp, ou} | 172 | **44** | 17 / 17 | 8 |
| cape | FPCape-{const, sine, sine_Phalf, ramp, ou, tel} | 170 | **44** | 17 / 17 | 8 |
| submarine | FPSub-sail_3900 | 40 | **10** | **14 / 17** | 2 |

Zero-variance axes are excluded from the density by construction (the R4
ridge-floor rule, enforced in `cmd_fit`). On the submarine that drops **`zeta`,
`zeta_dot` and `U`** — so the submarine gate never sees a Reynolds label at all.

**Results.** AUROC recomputed by `pp_uq_gate.py` as the Mann-Whitney statistic
`P(s_ood > s_ind)` with ties at one half, from the two stored score vectors, and
checked against `recut_*.csv` (agreement to 1e-6 is the check, not the source):

| gate | OOD member, axis moved | n_ind | n_ood | AUROC | median s, ID | median s, OOD |
|---|---|---|---|---|---|---|
| island | `FPC-telS-A`, unseen forcing | 44 | 67 | **0.822252** | 0.326 | 20.020 |
| cape | `FPCape-const_short`, unseen shape | 44 | 123 | **0.978012** | 6.267 | 67.910 |
| submarine | `FPSub-sail_6000`, viscosity changed | 10 | 172 | **1.000000** | 8.215 | 82.315 |

Verified against `recut_cape.csv`, `recut_fpc.csv`, `recut_sub.csv`. Sanaa's
0.82 / 0.98 / 1.00 are exact.

**The submarine row is the one that settles the obvious objection.** Its gate
dropped `zeta`, `zeta_dot`, `U` as zero-variance, so it separated Re 3900 from
Re 6000 **perfectly without ever reading a Reynolds number** — on vorticity
moments and spectral shape alone. That is the same shift the conditioning axis
mislabelled as `zeta = 0` (R5) and the same shift CNN feature space scored at
AUROC 0.504. An input-space check would have caught the metadata defect that
every learned instrument silently absorbed.

**The contrast in one line.** The model's own epistemic variance detects
nothing; a cheap density check on its inputs detects everything.

### The conformal caveat — two separate defects, both real

**(a) `alpha_min = 1/(n+1)`.** Split conformal needs the
`ceil((n+1)(1-alpha))`-th smallest calibration score. With n = 10 and
alpha = 0.05 that index is 11 of 10 — unaffordable, so the rule has nothing to
return but the maximum and the finite-sample guarantee lapses. The artifact
records this itself: `alpha_min = 0.090909 = 1/11`, `guarantee_valid = False`.
For n = 44, `alpha_min = 0.022222 = 1/45` and index 43 of 44 **is** affordable.

**(b) Off-by-one order statistic, `ood_gate.py:102-103`.**

```python
q = min(1.0, np.ceil((n + 1) * (1.0 - args.alpha)) / n)
thr = float(np.quantile(s_cal, q, method='higher'))
```

`np.quantile` interpolates on `(n-1)`, so at `q = 43/44` the position is
`0.97727 * 43 = 42.02` and `'higher'` rounds to 0-based index 43 — the **44th**
order statistic. The intended cut is 0-based index 42, the **43rd**. One too
high, on every gate. Confirmed empirically: the stored threshold equals
`max(cal_scores)` on all three gates (`pp_uq_gate.main` asserts this).

Measured cost, on the same scores and mixture with only the cut moved:

| gate | implemented thr (= cal max) | correct 43/44 order stat | p95 re-cut | flag rate: implemented / correct / re-cut |
|---|---|---|---|---|
| island | 20.8716 | 14.2430 | 13.2845 | 0.4925 / 0.5075 / 0.5224 |
| cape | 116.3812 | **25.9268** | 22.1188 | **0.0325 / 1.0000 / 1.0000** |
| submarine | 17.2092 | n/a (index 11 of 10) | 15.2530 | 1.0000 / — / 1.0000 |

- **On the cape the off-by-one alone is the difference between flagging 3.25%
  and 100% of the OOD windows.** Sanaa's "3% and 100%" is right, and the cause
  is precisely (b): the *correct* conformal order statistic 25.93 already flags
  100%. The p95 re-cut is not what buys it.
- The direction is conservative — coverage is still >= 1 - alpha — but the cut
  is not tight, and on a heavy-tailed calibration set "not tight" is a factor of
  4.5 in threshold and a factor of 31 in flag rate.
- The paper's text describes the re-cut (empirical p95) level; the figure draws
  it solid and the stored conformal level dashed, and `main` records both.

---

## 4. The solution space, ranked, with cost

The organising distinction: **epistemic novelty and error magnitude are
different quantities and need different instruments.** The gate already supplies
the first. Nothing below should be bought in the belief that one instrument does
both.

**1. Distance-constrained encoder — the only family that targets the measured
mechanism.**

- The failure is feature collapse: `s_i^2` is a function of `phi` only, and the
  encoder producing `phi` has thrown away the direction the OOD case moves. A
  GP/RBF head can only see distance if the map to `phi` preserves distance.
- **DUE** — van Amersfoort, Smith, Jesson, Key & Gal (2021), *On Feature Collapse
  and Deep Kernel Learning for Single Forward Pass Uncertainty*, arXiv:2102.11409
  — enforces bi-Lipschitz constraints (residual connections + spectral
  normalisation) so input-space distance lower- and upper-bounds feature-space
  distance, then puts an SVGP on top. This is the same architecture we already
  have, plus the constraint that makes its variance mean something.
- **SNGP** — Liu, Lin, Padhy, Tran, Bedrax-Weiss & Lakshminarayanan (2020),
  *Simple and Principled Uncertainty Estimation with Deterministic Deep Learning
  via Distance Awareness*, NeurIPS — spectral normalisation on the hidden layers
  plus a Laplace-approximated random-feature GP output layer; one forward pass.
- **Cost: retrain the CNN.** Spectral normalisation changes the mean model, so
  every a-priori and rollout number on the affected geometry has to be re-earned.
  This is the expensive option and it is the only one that addresses the cause.
- **Honest risk:** the constraint is on *input-space* distance. Our OOD axis is
  obstacle shape, which enters through `sdf/D` — normalised so that the body is
  unit-sized in both geometries. A bi-Lipschitz encoder preserves distance in the
  space it is given; if the geometry change is already erased by the `D`
  normalisation *before* the encoder, no Lipschitz constraint recovers it. Check
  the input-space separability of `const` vs `const_short` before spending the
  retrain.

**2. Joint CNN + GP training = deep kernel learning.**

- What it **fixes**: the GP mean is currently fitted only to the residuals of a
  *converged* CNN, which is why the ELBO has no lever on the likelihood except
  the noise (val `R2` of the residual head is **-0.88** on cape, **+0.08** on
  island — the residual is essentially unpredictable from these features). Joint
  training gives the objective a mean it can actually improve and removes the
  degenerate fixed point that puts 91–99.9% of the variance in `noise`.
- What it **does not fix**: `s_i^2 = k_ii - k_i^T K_ZZ^{-1}(K_ZZ - S) K_ZZ^{-1}
  k_i` still contains no residual. And training the encoder *through* the
  marginal likelihood is exactly the setting where the documented pathology
  bites: **Ober, Rasmussen & van der Wilk (2021), *The Promises and Pitfalls of
  Deep Kernel Learning*, UAI (arXiv:2102.12108)** — the marginal likelihood
  overfits through the feature map, correlating the data more strongly than
  warranted, and the result is **over**confident predictive variances. We would
  be trading an uninformative sigma for a confidently wrong one. Their own
  mitigation is fully Bayesian treatment of the deep kernel, which costs again.
- **Cost:** retrain, plus a real risk of a worse UQ than we have. Do not do this
  as the OOD fix.

**3. Heteroscedastic likelihood noise `sigma_n^2(phi)` — cheaper, and aimed at a
different, separately measured failure.**

- This does **not** target OOD. It targets the *magnitude* instrument, which is
  independently broken.
- Measured on the final jacobian-only structural-sigma checkpoints
  `piff_fpc_gjs` (island, member `FPC-const`) and `piff_cape_gjs` (cape,
  5 members), abscissa `|grad omega_bar|`:
  - **Dynamic range across `|grad omega|` deciles** (`diagnose_piff.py`,
    `max(median)/min(median)` over deciles, per member, on that member's full
    validation window): sigma **2.733** island, **3.147–4.236** cape; the
    `|error|` it must forecast **8.775** island, **22.513–30.558** cape. Sanaa's
    "2.7–4.2 vs 8.8–30.6" is correct.
  - **Spearman against the same abscissa**, pixelwise, 200,000-pixel subsample:
    sigma **0.752** island / **0.889** cape mean (per member 0.839–0.921);
    `|error|` **0.248** island / **0.372** cape mean (0.351–0.385). Sanaa's
    "0.75/0.89 vs 0.25/0.37" is correct.
  - **Population note (two artifacts, not a contradiction):** the dynamic ranges
    and Spearman values above come from `deep_diagnostics_*.yaml` on each
    member's full validation window; the decile *medians* plotted in
    `uq_spread_error.png` come from `recalibration_structural.yaml` on the
    held-out half `t in [110, 120]`. On the island the two give 2.73 and 2.79
    for the same sigma ratio — a 2% population difference, not a disagreement.
    Quote the deep-diagnostics numbers, and say which window.
  - Direction of the error: sigma/|err| runs **26.3 -> 7.6** across island
    deciles raw (**14.1 -> 2.6** recalibrated) and **57.8 -> 9.6** across cape
    deciles raw (**30.9 -> 3.4** recalibrated). Sigma is uniformly too large and
    too flat; a scalar recalibration cannot fix a shape.
  - Mechanism, already recorded: the structural sigma is **floor-dominated** —
    the `softplus(a)` term carries the level and the `b*|grad|` term
    under-responds ~3x in the top gradient decile.
- **Cost:** a refit of the sigma head, no new data, no CNN retrain. Highest
  value per GPU-hour of anything on this list. But note R6: **nothing in the OOD
  story is limited by the aleatoric model**, so do not let this item be sold as
  the OOD fix.

**4. Keep the gate, and treat it as the epistemic instrument.**

- It already works (AUROC 0.82 / 0.98 / 1.00), costs nothing to run, is
  deployable on a rollout where no truth `Pi` exists, and — uniquely — would have
  caught the `sail_6000` metadata defect rather than absorbing it.
- Two cheap fixes owed: (i) fix the `np.quantile` off-by-one at
  `ood_gate.py:102-103` so the threshold is the intended order statistic;
  (ii) enlarge the submarine calibration set past n = 19 so `alpha = 0.05` is
  affordable at all (`alpha_min = 1/(n+1) <= 0.05` needs `n >= 19`).
- Standing recommendation from R6, unchanged: report **calibrated aleatoric
  uncertainty + an input-space in-range flag**, and stop asking the GP's own
  variance to be the OOD detector.
