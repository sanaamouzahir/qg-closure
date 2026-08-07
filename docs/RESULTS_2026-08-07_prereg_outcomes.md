# PRE-REGISTERED PREDICTIONS — OUTCOMES

All runs completed 2026-08-07; nothing failed. Metrics are
`metrics.metric_row` (metric_version 4, uncentred, rig valid mask) from each
run's own `progress.csv`; `a` recovered from the section-6 identity by the
validated `+` root (`pp_amplitude`).

---

## 1. Cape `LES-M2` (`NR_COMMUT_11P`, 19833855) — BOTH PREDICTIONS CONFIRMED

| | value |
|---|---|
| `err_rel` median | **7.52e-14** (max 1.17e-13) |
| `rel` / `corr` / `a` | 0.0000 / 1.0000 / 1.0000 |

**P1 (coordinator's): CONFIRMED.** Predicted `eps` < 1e-10, falsified above
1e-6. Measured 7.52e-14.

**P2 (mine): CONFIRMED, including the trend.** I predicted `commut`'s `eps` is
set by float64 round-off accumulating over *step count*, not physics, so cape
should land 1e-14–1e-12 and **grow** with steps rather than plateau:

| run | steps | `err_rel` median |
|---|---|---|
| FPC `commut` 3 T | 35,669 | 2.58e-14 |
| FPC `commut` 20 T | 237,792 | 4.73e-14 |
| **cape `commut` 11 T** | **554,634** | **7.52e-14** |

Monotone and sub-linear in step count — the round-off signature, not a
physical floor.

**The cape question is settled.** The residual decomposition **spans** the
residual on cape. `LES-M1`'s `eps` = 0.185 is entirely the pieces it
withholds (sponge/BC commutator + mean-advection + Jacobian-ordering), not
something structurally wrong with that geometry. **P3 — my pre-registered
failure-branch hypothesis about cape's boundary-proximate body — is not
needed and is withdrawn.**

**Prediction B (FPC `commut` 20 T, 19828746): CONFIRMED.** `rel` 0.0000,
`corr` 1.0000, `err_rel` 4.73e-14.

---

## 2. Run A — sub-grid + state filter, 20 T (`NR_HL_SGSONLY_20P`, 19828745)

The matched 20-period baseline (`NR_HL_NOSOURCE_20P`, 19828949) now exists,
so A1/A3 are testable at their stated horizon for the first time.

| arm (FPC, 20 T) | `rho` | `eps` | `a` |
|---|---|---|---|
| no closure + filter | **−0.0559 !** | 1.4992 | 1.0624 |
| sub-grid, no filter | 0.4795 | 1.5501 | 1.7574 |
| sub-grid + state filter | 0.4675 | 1.5957 | 1.7960 |
| sub-grid + **brink-only** | 0.4733 | 1.5729 | 1.7764 |

**A1 (coordinator's): CONFIRMED.** Sub-grid + filter stays worse than no
closure on the norm at both points — 1.5956 vs 1.3555 at 3 T, 1.5957 vs
1.4992 at 20 T.

**A2 (mine): CONFIRMED, more strongly than predicted.** I predicted `corr`
> 0.40 while `rel` stayed above the baseline. Measured `corr` 0.4675 — and
the baseline's correlation has gone **negative** (−0.0559) by 20 T. So the
norm ranks the sub-grid arm *below* an arm that is anti-correlated with
truth. This is the pathology in its sharpest form yet, and it is the reason
the `!` marker and the `a` column exist.

**A3 (mine): CONFIRMED.** Falsifier was Run A's `rel` median dropping below
`NR_SGSONLY_20P`'s. It did not: 1.82 vs 1.72 (`err_rel` medians). The state
filter costs the closure arm **2.9% on `rel` and 2.5% on `corr`** and helps
only the baseline — matching the coordinator's independent "1–3%, wrong
direction" measurement on `LES-M0-HL`.

---

## 3. Brink-only filter (19830626 / 19830667 / 19830668) — MIXED, and one
## severe failure

**FPC: the instrument works as intended.** Brink-only sits between no-filter
and state-filter on all three columns, nearer no-filter — i.e. it is the less
damaging of the two filters.

**My P3: PARTIALLY FALSIFIED, and my threshold was mis-set.** I predicted
`rel` 1.50–1.60 (measured 1.5729 ✓) and `corr` ≥ 0.49 (measured 0.4733 ✗).
I wrote the falsifier as "`corr` < 0.4796", quoting the state filter's **3 T**
value against a **20 T** outcome — my error. At the matched 20 T point the
comparison is 0.4733 (brink-only) vs 0.4675 (state filter) vs 0.4795 (no
filter). **Honest verdict: brink-only is less harmful than the state filter
but still slightly harmful relative to no filter. Neither filter helps this
arm.**

**My P4 (no-slip softening): NOT triggered on FPC — but REALISED on the
submarine.** FPC `corr` drift 3 T → 20 T is −2.4% for brink-only against
−2.8% for no filter, so no excess drift. But:

| submarine, 8 T | `rho` | `eps` | `a` |
|---|---|---|---|
| sub-grid + state filter | 0.1825 ! | 3.5219 | 3.5644 |
| sub-grid + **brink-only** | **0.0179 !** | **72.07** | **72.08** |
| sub-grid, no filter (earlier) | — | — | ~5063 (blew up) |

**On the submarine the brink-only filter leaves the arm 72× over-amplitude
with correlation destroyed (0.018).** This is exactly the mechanism P4
registered — the Brinkman term is what enforces no-slip, and rolling off its
top band lets the body leak. It did not show on FPC (D/dx ≈ 12.7 cells) or
cape (27.0), but the submarine has the largest body in the set (D = 3.9197,
1252 obstacle px, D/dx ≈ 39.9).

**Read together with the no-filter number, the correct framing is
stabilisation, not accuracy.** On the submarine the sub-grid-only arm is
*unstable* (no filter: a ~ 5063). A **state** filter damps all grid-scale
growth and tames it to a = 3.56; the **brink-only** filter damps only the
Brinkman term's contribution and gets only to a = 72.1. So brink-only is the
sharper instrument where the arm is already stable (FPC, cape) and a much
weaker stabiliser where it is not (sub).

Cape is unaffected: brink-only 1.5567 / 0.4970 / 1.7894 against state-filter
1.5037 / 0.5101 / 1.7434 — both fine, state filter marginally better.

---

## 4. What this changes

* Cape needs no special explanation; `withheld_abs × steps` is complete.
* The sub-grid arm's failure remains **amplitude** (a ≈ 1.76–1.79 at
  `rho` ≈ 0.47–0.51 on FPC and cape), not structure.
* **No filter variant improves any arm.** The state filter is 1–3% harmful,
  brink-only ~1% harmful, on FPC. Their only value is stabilising an arm that
  would otherwise diverge — which is a stability result, not a closure result,
  and must be reported as such.
* The 20 T baseline's **negative correlation** (−0.0559) is the strongest
  single argument for the `!` marker: a norm that ranks a correlated arm below
  an anti-correlated one is not measuring skill.
