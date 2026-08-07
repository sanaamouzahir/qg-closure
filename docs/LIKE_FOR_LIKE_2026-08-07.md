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
