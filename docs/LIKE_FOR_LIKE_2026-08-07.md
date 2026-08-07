# ONE LIKE-FOR-LIKE TABLE — all seven rollout cases

Built 2026-08-07 for the `Rollout_final_version` rebuild. Replaces the
"tracking score" column, which mixed `err_rel` (spectral max-norm),
`rel` (physical L2) and `corr` across two rigs.

---

## 0. What makes a comparison legitimate — four axes, checked not assumed

| axis | status | evidence |
|---|---|---|
| **metric function** | ✅ IDENTICAL | `metrics.py` sha256 `b4ea1ea43c7256f02788e3fa7999a337cf6c4cea58410604d5986876062eca7b` **byte-identical on mseas and ORCD**. Both rigs call `metric_row`; every run writes `metric_version 4`. |
| **population** | ✅ IDENTICAL | both rigs take `valid` from `nr_common.valid_mask_from_chi` (`nr_common.py` sha `c933937a…`, identical on both hosts). FPC-const: 58,433 px. |
| **horizon** | ⚠️ MUST BE FIXED PER COLUMN | cases run 3 T or 20 T. Reported separately; never mixed. |
| **truth trajectory** | ❌ **NOT SHARED BEYOND ~6 T_shed** | measured — see §1. This is the finding that governs the table. |

---

## 1. THE FINDING: the two rigs do not share a truth at long horizon

The mseas rig scores against the **stored DNS product** (`omega_bar` frames).
The ORCD lockstep scores against **its own live fine twin**, integrated from
`fine_ic_t45p09.npz`. Those are the same object only while the twin stays on
the archived DNS trajectory — and this is a chaotic flow, so that is an
empirical question. **I measured it** (correlating `NR_SGSBRINK_20P`'s stored
`omega_truth` against the DNS product at the same physical time, rig valid
mask):

| periods since t_start | corr(twin, DNS) | rel(twin, DNS) | frame registration |
|---|---|---|---|
| 1.00 | **0.999958** | 0.0092 | exact (off 2.5e-3) |
| 2.00 | **0.999780** | 0.0210 | exact (off 4.7e-3) |
| 3.00 | **0.999406** | 0.0345 | off 7.3e-3 |
| 4.00 | 0.998974 | 0.0453 | off 9.5e-3 |
| 4.63 | 0.996676 | 0.0815 | off 0.020 |
| 6.31 | 0.722 | 0.756 | off 0.120 |
| 7.57 | **0.143** | 1.304 | off 0.090 |
| 7.99 | **0.089** | 1.425 | off 0.010 |
| 11.35 | 0.376 | 1.139 | **exact (off 0.000)** |
| 20.00 | **−0.050** | 1.428 | off 0.048 |

Low-`corr` rows are not registration artefacts: the row at 7.99 periods is
registered to 0.010 and scores 0.089, while the row at 0.42 periods with a
**ten times worse** offset (0.100) scores 0.962. And the 11.35-period row sits
on an **exactly** matching DNS frame and still scores 0.376.

**The fine twin decorrelates from the archived DNS at roughly 6–8 shedding
periods and is uncorrelated (corr ≈ 0) by 20.**

*Consistency check (L003).* This is not a bug — it is the campaign's own
measured error growth. `docs/PAPER_NUMBERS.md` gives
`sigma_intrinsic = 0.575/t`. Starting from a stored IC at float32 (~1e-7
relative), saturation is reached in `ln(1e7)/0.575 ≈ 28` time units
`= 9.4 T_shed`. Observed: 6–8. Same order, same direction — the twin behaves
exactly as the measured intrinsic divergence rate says it must.

### Three consequences, all load-bearing

1. **No cross-rig comparison is valid beyond ~4 T_shed.** Cases 01/04/05
   (mseas, DNS truth) and cases 02/03/06/07 (ORCD, twin truth) are scored
   against different reference trajectories at 20 T. The 3 T column is the
   only one where all seven share a truth (twin-vs-DNS corr 0.9994 there).
2. **Case 07's headline sentence is wrong as written.** *"reproduces twenty
   shedding periods of filtered DNS to seven decimal places"* — it reproduces
   **its own fine twin**, which by 20 periods has corr −0.05 with the DNS. The
   correct claim is: *given the true sub-grid + Brinkman commutator, the
   coarse rig reproduces the fine-grid solution it is coupled to, for twenty
   periods.* That is still a strong and valid twin-experiment result. It is
   not a statement about the archived DNS.
3. **The README's lockstep note is too strong.** It says the lockstep arms are
   *"re-anchored to truth every step, so they never leave the manifold"*. Case
   02 drifts to `rel` 1.55 and case 03 to 5.83 — they are not re-anchored.
   The real distinction is **deployability**: cases 02/03/06/07 receive a term
   computed from a live fine twin, an oracle input unavailable in deployment;
   cases 01/04/05 receive no truth information at all.

---

## 2. THE TABLE — at 3.0 T_shed, the only shared-truth horizon

> **READ SECTION 7 FIRST.** `rel` alone cannot rank any arm whose correlation
> is near zero: at rho = 0 the minimum achievable `rel` is **1**, attained by
> predicting **nothing**. Every table below therefore carries the amplitude
> ratio `a` and a rankability marker. Added 2026-08-07 after the cape/sub
> Smagorinsky arms landed.
>
> **AND: at long horizon, `a` is the ONLY one of `rho`/`eps`/`a` that is
> comparable across truth legs.** The fDNS extraction measured it directly on
> `LES-M0` at 20 T_shed: `rho` = **0.480 against the twin** but **-0.096
> against fDNS**, while `a` = **1.76 vs twin** and **1.71 vs fDNS**.
> Correlation at long horizon is a *realisation* artefact -- it reports which
> trajectory of the chaotic attractor you happened to compare against, not
> model skill. Amplitude is not. So section 1's rule ("no cross-rig comparison
> beyond ~4 T_shed") applies to `rho` and `eps`; **`a` survives it** and is
> the one long-horizon number that may be carried across truth legs. At 3
> T_shed the two truth legs agree to 3 decimals on every case, so the 3 T
> column is unaffected either way.

All numbers `metrics.metric_row`, metric_version 4, rig valid mask
(58,433 px), from each run's own `progress.csv`. `rel` = relative L2 (lower
better); `corr` = correlation (higher better). **Both are reported: the norm
alone buries the correlation result.**

| case | arm | rig | oracle? | filter | `rel` @3T | `corr` @3T |
|---|---|---|---|---|---|---|
| `05_coarse_houli` **baseline** | none | mseas | no | ON | **1.3584** | 0.1307 |
| `01_smagorinsky` | Smagorinsky C_s 0.15 | mseas | no | ON | **1.2328** | 0.1260 |
| `01` no-filter twin | Smagorinsky C_s 0.15 | mseas | no | off | 1.5752 | 0.1124 |
| `04_nn_houli` | LES-CNN | mseas | no | ON | **2.7000** † | 0.0381 † |
| `02_jonly_true_subgrid` | true sub-grid `Pi_jac` | ORCD | **yes** | off | 1.5480 | **0.4932** |
| `02` filter-on sibling (`NR_HL_SGSONLY`) | true sub-grid | ORCD | **yes** | ON | 1.5962 | **0.4796** |
| lockstep no-closure, filter ON (`NR_HL_NOSOURCE`) | none | ORCD | n/a | ON | 1.3570 | 0.1326 |
| lockstep no-closure, filter off (`NR_E_NOSOURCE`) | none | ORCD | n/a | off | 1.9493 | 0.1017 |
| `03_nn_brinkman_houli_sponge` | LES-CNN + full commutator | ORCD | **yes** | ON | **5.8299** | 0.0712 |
| `06_commut` | full commutator | ORCD | **yes** | off | **0.0000** | **1.0000** |
| `07_subgrid_plus_brinkman` | sub-grid + Brinkman | ORCD | **yes** | off | **0.0033** | **1.0000** |

† case 04's last stored frame is t = 54.000 against a 3 T_shed target of
54.0072 — 0.0072 short, 2.7% of one frame interval. Reported as-is, not
extrapolated.

**Cross-rig validity at this horizon:** twin-vs-DNS corr = 0.9994, rel =
0.0345. The two truths agree to 3.5% in L2, against inter-case differences of
100–500%. Comparable.

### 20 T_shed — reported, but NOT cross-rig comparable

| case | rig | `rel` last | `corr` last | `rel` median (post-transient) | `corr` median |
|---|---|---|---|---|---|
| `05_coarse_houli` | mseas | 1.4031 | 0.0454 | 1.4551 | 0.0560 |
| `01_smagorinsky` (filter ON) | mseas | 1.4023 | **−0.1967** | 1.3297 | 0.0145 |
| `01` no-filter twin | mseas | 4.0199 | 0.0245 | 3.9480 | 0.0085 |
| `02_jonly_true_subgrid` | ORCD | 1.5501 | **0.4795** | 1.6426 | 0.4307 |
| `07_subgrid_plus_brinkman` | ORCD | 0.0030 | 1.0000 | 0.0046 | 1.0000 |

> mseas rows and ORCD rows in this block are measured against **different
> truth trajectories** (§1) and must not be read against each other. Within a
> rig they are comparable.

---

## 3. Three headline claims the current README makes that this table contradicts

**(a) "the true sub-grid term alone is worse than doing nothing" — FALSE as
stated.** It is true on one norm, with the filter on, and the correlation says
the opposite:

| comparison (same rig, same horizon) | `rel` | `corr` |
|---|---|---|
| sub-grid vs no-closure, **filter OFF** | 1.5480 vs 1.9493 → **21% BETTER** | 0.4932 vs 0.1017 → **4.8× better** |
| sub-grid vs no-closure, **filter ON** | 1.5962 vs 1.3570 → 18% worse | 0.4796 vs 0.1326 → **3.6× better** |

So: with the filter off the sub-grid term is better on **both** axes. With the
filter on it loses on the norm and still wins 3.6× on correlation. The honest
statement is *the true sub-grid term substantially improves pattern agreement
in every configuration, and degrades the amplitude only when a grid-scale
filter is already present.*

**(b) "Smagorinsky is indistinguishable from doing nothing" — only at 20 T,
and only on `rel`.** At 3 T it is **9% better** than no-closure (1.2328 vs
1.3584). At 20 T the norms match (1.4023 vs 1.4031) but the correlations do
not: Smagorinsky **−0.1967** against no-closure **+0.0454**. Smagorinsky ends
anti-correlated. "Indistinguishable" is a `rel`-only artefact.

**(c) The "partial correction is worse than none" reading is created by the
filter, not by the closure.** The filter improves the no-closure baseline by
30% (1.9493 → 1.3570) and makes the sub-grid arm slightly worse
(1.5480 → 1.5962). The two treatments are not additive; whichever is applied
second gets blamed.

---

## 4. Cells that genuinely cannot be put on the same footing

Stated, never substituted with a different metric:

| gap | why |
|---|---|
| cases 03, 04, 06 at 20 T | **no run exists.** Case 03's 20 T attempt went non-finite at 1.82 T (`NR_HYBRID_20P`, job 19815388). Case 04 was never launched long. Case 06's 20 T version is job **19828746**, submitted, pending. |
| any cross-rig 20 T comparison | different truth trajectories (§1). Not a missing number — a meaningless one. |
| cases 02/03/06/07 vs 01/04/05 at any horizon | **oracle asymmetry**: the first group receives a term built from a live fine twin. Comparable as *upper bounds*, never as peer models. |
| cape and sub | different members; their own tables. `NR_HL_SGSONLY_11P`/`_8P` submitted (19829194/19829195) to give them the filter arm FPC has. |

---

## 5. Runs submitted to close the gaps this table exposes

| job | host | what | why |
|---|---|---|---|
| 19828745 `hlsgs20` | ORCD | sgsonly + Hou-Li, 20 T | filter arm of case 02 at full horizon — RUNNING |
| 19828746 `commut20` | ORCD | commut, 20 T | case 06 at the horizon of 02 and 07 |
| 19828949 `hlnone20` | ORCD | nosource + Hou-Li, 20 T | **the missing baseline** — without it no 20 T lockstep claim is interpretable |
| 19829194 `capesgs11` | ORCD | cape sgsonly + Hou-Li, 11 T | cape had no filter arm |
| 19829195 `subsgs8` | ORCD | sub sgsonly + Hou-Li, 8 T | sub had no filter arm |
| 1843421 `capesmagHL` | mseas | cape Smagorinsky + Hou-Li, 11 T | cape's only smag run had `houli: null` |
| 1843422 `subsmagHL` | mseas | sub Smagorinsky + Hou-Li, 8 T | sub had no Smagorinsky at all |
| 1843423 `subsmagNF` | mseas | sub Smagorinsky, no filter, 8 T | the twin that makes the filter separable |
| 1843424 `subnoneHL` | mseas | sub no-closure + Hou-Li, 8 T | sub had no baseline at t_start 45 |

---

## 6. Reproduction

Every number here comes from a run's own `progress.csv` via
`likeforlike_probe.py`, and the twin-vs-DNS test from
`truth_agreement_probe.py` (both read-only, in the session scratchpad).
No quantity is re-derived and none is substituted across metrics.


---

## 7. THE NORM IS NOT A RANKING WHEN CORRELATION IS LOST

### The identity, and the fact that follows from it

`metrics.corr_rel` is **uncentred** (verified in source, `metrics.py:164-176`):

```
rho = <arm,truth> / (||arm|| ||truth||)      eps = ||arm - truth|| / ||truth||
a   = ||arm|| / ||truth||
```

so CONVENTIONS section 6's identity holds **exactly**:

```
eps^2 = 1 + a^2 - 2*a*rho
```

Minimising over amplitude: `d(eps^2)/da = 2a - 2*rho = 0` gives `a = rho`, and
the minimum is `eps_min = sqrt(1 - rho^2)`.

**At rho = 0 the best achievable `eps` is 1, and it is attained by `a = 0` —
a DEAD FIELD.** So once correlation is lost, `eps` ranks arms by *how much
energy they removed*, not by how right they are. An arm nearer 1 is not
nearer the truth.

### Verification (nothing in the repo had taken this check until today)

The identity was asserted **per cell** on all 20 table cells that carry a
directly measured amplitude (`om_arm_rms/om_truth_rms`): **0 failures, worst
residual 4.4e-16.** Where a run did not record the amplitude, `a` is recovered
by inverting the identity, `a = rho + sqrt(rho^2 - 1 + eps^2)`. The root
choice was **validated empirically**, not assumed: on all 20 cells with a
direct measurement the `+` root matches to <= 1.8e-15 while the `-` root is
wrong by O(1) to O(25), and it is negative (unphysical) in every low-`rho`
cell.

### What it does to the Smagorinsky verdict

Matched, filtered, at each geometry's own horizon. `!` marks
`|rho| < 0.2` = **norm not rankable**.

| geometry | arm | rho | eps (`rel`) | **a** | \|a-1\| |
|---|---|---|---|---|---|
| FPC 20 T | no closure | +0.0454 ! | 1.4031 | 1.0306 | 0.031 |
| FPC 20 T | **Smagorinsky** | **-0.1967** ! | 1.4023 | **0.8059** | 0.194 |
| cape 11 T | no closure | -0.0174 ! | 1.4585 | 1.0444 | 0.044 |
| cape 11 T | **Smagorinsky** | +0.0091 ! | **1.2477** | **0.7553** | 0.245 |
| sub 8 T | no closure | +0.1388 ! | 1.5138 | 1.2838 | 0.284 |
| sub 8 T | **Smagorinsky** | +0.1372 ! | **1.2558** | **0.9092** | 0.091 |

**All six cells are unrankable on the norm.** The apparent 14.5% (cape) and
17.0% (sub) "improvements" are amplitude reductions:

* **cape** — Smagorinsky pulls the amplitude from 1.044 to **0.755**, i.e.
  **24.5% below truth**. `eps` falls because the field is quieter, not
  because it is righter. Correlation is unchanged at ~0 (-0.017 -> +0.009).
* **FPC** — same mechanism, 1.031 -> **0.806** (19.4% below truth), and the
  correlation goes *negative*, -0.1967 against no-closure +0.0454.
* **sub — and this one differs, so it must not be lumped in.** Amplitude
  moves 1.284 -> **0.909**, i.e. from +28% to -9%; `|a-1|` **improves**
  0.284 -> 0.091. Smagorinsky genuinely fixes the amplitude here. But
  correlation is flat (0.1388 -> 0.1372), so it fixes the energy of a field
  that remains uncorrelated with truth. That is not skill either — it is a
  correct amplitude on a wrong field.

### The defensible statement

> On FPC, Smagorinsky with the grid-scale filter is indistinguishable from no
> closure on the norm and *worse* on correlation (-0.197 vs +0.045). On cape
> it lowers `eps` by damping the field 24.5% below truth amplitude, which is
> not skill. On the submarine it moves the amplitude from +28% to -9%, which
> is a real amplitude correction, but leaves correlation unchanged at 0.137 —
> so it corrects the energy of a field that is still uncorrelated with truth.
> In no geometry does it add correlated structure.

Not "it helps on cape and sub".

### Without the filter, Smagorinsky is catastrophic on cape and sub

| geometry | arm | rho | eps | a |
|---|---|---|---|---|
| FPC 20 T | Smagorinsky, no filter | +0.0245 ! | 4.0199 | 3.918 |
| cape 11 T | Smagorinsky, no filter | +0.0004 ! | 12.0693 | 12.028 |
| sub 8 T | Smagorinsky, no filter | +0.0100 ! | 12.6417 | 12.612 |

`a ~ 12` is a twelve-fold over-energised field. The grid-scale filter is not
a refinement of this arm; it is the only thing keeping it bounded.

### Rankability marker — the rule for every future table

| `|rho|` | status |
|---|---|
| < 0.2 | **norm not rankable** — report `rho` and `a`; never rank on `eps` |
| >= 0.2 | `eps` is meaningful, but still report `a` beside it |

The number is never deleted, only marked. Applying this to the 3 T table in
section 2: cases 01, 04, 05 and the two no-closure lockstep arms are all
`!`-marked; cases 02 (rho 0.49), 06 and 07 (rho 1.000) are rankable, and the
brink-only arm 19830626 is predicted at rho >= 0.49, i.e. comfortably
rankable.

### Amplitude column for the lockstep arms (`a` by validated inversion)

| case | rho | eps | **a** |
|---|---|---|---|
| `02` sgsonly, no filter, 20 T | 0.4795 | 1.5501 | **1.757** |
| `02` sgsonly, state filter, 3 T | 0.4796 | 1.5962 | **1.813** |
| lockstep no-closure, filter ON | 0.1326 ! | 1.3570 | 1.060 |
| lockstep no-closure, filter off | 0.1017 ! | 1.9493 | 1.778 |
| `03` NN + commutators | 0.0712 ! | 5.8299 | 5.815 |
| `06` commut | 1.0000 | 0.0000 | **1.000** |
| `07` sub-grid + Brinkman | 1.0000 | 0.0030 | **1.000** |

The sub-grid arm is **76-81% over-amplitude** at rho ~ 0.48 — it is the only
non-trivial arm in the set with real correlation, and its failure mode is
amplitude, not structure. That is the opposite diagnosis from Smagorinsky's,
and only the `a` column separates them.
