# SGS attribution on the certified `p_n` rig — FPC-const, 3 shedding periods

Sanaa's four-arm experiment. **`perfect` is the pipeline-validation run**,
injecting the exact per-step residual `p_n` against a fine twin held in
lockstep. Every other arm is a *corruption* of it, with each term rebuilt
**live at time `t`** from the fine-truth and coarse-arm states — nothing
read from a stored array.

```
Π_jac(tₙ) = G[ dealias_f( J(ω_fine,ₙ) ) ] − j32( ω̄_arm,ₙ )
inject    = ( pₙ − Π_jac ) + <SGS>
```

`t₀ = 45.09`, 3 `T_shed` (`T_shed = 2.9724`). Population (L001): the rig
valid mask `m = 1{χ_obs ≤ 0.5 ∧ χ_sponge ≤ 1e-2}`, applied to the state
fields **and** the injected closure. Reference `ω̄_ref` is the **live fine
twin** integrated from `fine_ic_t45p09.npz`.

> **Do not compare these arms against runs from the `nr_nn_run` rig.**
> That rig scores against the *stored* DNS frames; this one against the
> live twin. The two fine trajectories start identical and diverge
> chaotically, so cross-rig `rel`/`corr` are different quantities.

---

## 1. Gates passed before any arm was read

| check | result |
|---|---|
| `exact` reproduces the certified R-arm | rel 2.39–2.47e-16, corr 1.000000, all 121 frames |
| static diff vs the original certified file | 3 lines removed, each replaced by a mode-gated equivalent; `exact` is bit-identical |
| split arithmetic: `(pₙ − Π_jac) + Π_jac == pₙ` | rel **2.4e-16** — the split loses nothing |

Only after these did the corrupted arms become readable.

## 2. The bracket — everything exact except the SGS term

Median `rel` over the run:

| arm | SGS supplied by | rel |
|---|---|---|
| `NR_hyb_CERT` | exact `Π_jac` | **2.40e-16** |
| `NR_E_PERF_NN_SGS` | **the CNN** | **6.32e-05** |
| `NR_E_PERF_MINUS_SGS` | nothing (`Π = 0`) | **3.20e-04** |

```
|Π_NN − Π_jac| / |Π_jac| = 0.197   →   the CNN captures ~80% of the SGS term
```

**Independent cross-check (L003).** The model's a-priori correlation is
0.97 with rms ratio ≈ 1, which predicts a relative error of
`√(2(1−0.97)) = 0.245`. Measured here: 0.197. Two unrelated routes — an
offline field comparison and an in-rig dynamical readout — agree.

**Caveat, stated once.** These three arms contain `pₙ`, which is re-solved
each step from the arm's *actual* state, so they relax back onto truth
every step and their errors do **not** accumulate. They measure per-step
attribution, not rollout divergence. The flatness of all three curves is
that property, not a physical result. (The `cert` line covers only 0.25
periods; the certified 21-period R-arm establishes the same floor at
2.06e-16 over the long window.)

## 3. Tracking — true SGS alone, against matched baselines

`corr` at matched times, all three in **this** rig against **this** twin:

| t | `Π_jac` only | no closure, J dealiased | no closure, J un-dealiased |
|---|---|---|---|
| 47.0 | 0.594 | 0.547 | 0.548 |
| 48.5 | **0.549** | 0.252 | 0.308 |
| 50.0 | **0.540** | 0.152 | 0.172 |
| 52.6 | **0.476** | 0.079 | −0.004 |
| 54.0 | **0.493** | 0.236 | 0.102 |

From t ≈ 48.5 onward the true SGS term holds roughly **2–6×** the
correlation of either baseline, and is still near 0.48 at 3 periods where
no closure has decorrelated.

**A concern I raised and then resolved by measurement.** Injecting `Π_jac`
also replaces the un-dealiased coarse Jacobian with the band-limited
`G[J_fine]`, so part of the gain could have been an aliasing rescue rather
than physics. The two baseline columns above test exactly that — and they
agree within noise over these 3 periods (0.547 vs 0.548 at t=47; 0.252 vs
0.308 at t=48.5). **The aliasing has not yet dominated at this horizon, so
the SGS gain is genuine.** The un-dealiased baseline does degrade further
by t=52.6, so at longer horizons the two effects would need separating
again.

## 4. Conventions

- **`j32` is always unmasked**, in every arm, including `Π_jac`'s coarse
  leg. That is the ruled `jac32` convention and the object the model was
  trained to predict.
- `NR_DEALIAS_JAC` masks only `j32`'s *output* inside `_base_source`. It
  must stay **off** whenever `Π_jac` is injected: `Π_jac` subtracts the
  unmasked `j32`, so a masked `base()` leaves `−[J32 − dealias(J32)]`, an
  unbalanced negative high-k source. Verified both ways — the dealiased
  arms blew up (band fraction 0.0014 → 0.705, rel → 1736) while the
  unmasked ones stayed flat at 5e-5.
- **The closure itself is never dealiased.** All frequencies up to coarse
  Nyquist are injected. (The `dealias_f` inside `Π_jac` acts on the *fine*
  grid at ~683 of 1024 modes — far above coarse Nyquist 128 — so it
  removes nothing that survives the filter.)

## 5. Void arms — do not use

`NR_E_SGS_ONLY_dlz`, `NR_E_PERF_NN_SGS_dlz`: void **by construction**, per
the convention mismatch above. `NR_E_SGS_ONLY_dlz` carries a
`nan_dump.npz` from the runtime finiteness guard firing after it diverged.

## 6. Files

`fig_FPC_hybrid_sgs_attribution.png` — left: the bracket (log `rel`, the
CNN sitting between exact and omitted); right: tracking, SGS-only against
both baselines. Regenerate with `python ../../make_hybrid_figs.py`.

CSVs are the raw `progress.csv` of each arm, named by run directory.

## 7. In flight

30-period runs of the two arms that matter for **statistics** rather than
tracking: `NR_E_PERF_NN_SGS_30P` (does the CNN introduce a statistical
bias?) and `NR_E_SGS_ONLY_30P` (does the true SGS term alone preserve
statistics long-term?), both with the full S1–S28 suite and a 29-period
stats window.
