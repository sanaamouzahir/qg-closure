# BRANCH — exp/sgs-closure

## Purpose

Spatial sub-grid-scale (SGS) closure for **non-stationary** flow past obstacles in the 2D penalized pseudo-spectral solver. Research question: whether a learned model can predict the a priori SGS forcing Π_FF on the coarse (LES) grid from filtered fields, across a *time-varying* inlet Reynolds number and across geometries (cylinder, cape, and a submarine hull), while quantifying its own predictive uncertainty out of distribution. "Truth" is always the fine-grid penalized-obstacle 2D solution (2D framing is a standing charter rule; literature Cd/St values are context, never validation targets).

## Formulation / variant vs main

Main holds only the stationary Π_FF utilities (`spatial_closure/compute_pi_ff.py`). This branch builds the full non-stationary pipeline:

**Physical setup.** Reynolds modulation through the inlet velocity ONLY, viscosity fixed: ν = U_mid·D/Re_mid, U(t) = ν·Re(t)/D. Five inlet signals (const, sine, ramp, Ornstein-Uhlenbeck, random telegraph), parameters set by the mid-shedding timescale T_shed = D/(St·U_mid); ensemble = 5 modulations × 2 geometries (FPC fine grid 2048², cape 1024²), later extended by a DARPA SUBOFF AFF-1 2D hull silhouette and an ellipse-hull "submarine" scenario at cylinder-commons Re_D. Solver hook: an inlet-table BC (`bc.inlet_table: U_of_t.npz`, direct index lookup at step n; bit-identical when absent).

**Target (a priori SGS forcing), Eq. 8 of arXiv 2508.06678:**

```
Π_FF = filter[ J(ψ_FR, ω_FR) + Brinkman(χ_FR, u_FR, v_FR) + Sponge(ω_FR) ]
     −        [ J(ψ̄, ω̄)      + Brinkman(χ̄, ū, v̄)          + Sponge(ω̄) ]
```

with the composite LES filter (Gaussian × sharp cutoff × average-pool) and integer coarsening scales s ∈ {2, 4, 8}. Nondimensionalization: ω̄* = ω̄·D/U(t), (ū*, v̄*) = (ū, v̄)/U(t), Π* = Π_FF·D²/U(t)²; conditioning scalar ζ = (Re(t) − Re_mid)/Re_amp.

**Model ladder** (each stage warm-grown from the previous, function-preserving):

1. **FiLM-CNN + SVGP head** (ML_SPEC_01): 3-layer periodic-padded CNN (kernel 5, swish, receptive field matched to the measured Π–ω̄ locality), FiLM conditioning on ζ after every block (identity-init), feeding a pointwise sparse-variational-GP head — RBF-ARD kernel over the CNN features plus ζ as an extra kernel dimension (its learned ARD lengthscale measures regime dependence not absorbed by FiLM), inducing points k-means-initialized, ELBO objective, NLL model selection, calibration/spread–skill/OOD-σ evaluation. Stochastic-closure framing: predictive σ should grow with filter scale Δ and increase on held-out modulation classes.
2. **CNN-first pivot**: after the coregionalized multi-task-GP gate, the track moved to a CNN-only Π_FF model (FiLM-CNN + 1×1 head), with a frozen σ_loc(sdf) weighting (train-set rms of Π* per signed-distance bin, piecewise linear, recorded buffers) and plain standardized MSE; an amplitude-importance loss variant w = ε + |truth_std|^α is available (α = 0 is exact legacy).
3. **Residual-GP head**: SVGP (RBF-ARD) fit on the σ_loc-normalized CNN residual (Π − Π_CNN)/σ_loc with the CNN frozen — uncertainty restored on top of the deterministic backbone.
4. **v2**: capacity increase + |∇²ω̄| as an extra input channel (log1p-scaled, recorded buffer).
5. **v3**: ψ̄ as a *nonlocal* input channel (spectral inverse-Laplacian at load, ψ* = ψ/(U·D)) + the **EnsCon loss** — physics-constrained objective

```
L = (1 − b)·MSE + b·(global enstrophy-transfer error vs a frozen physics target)      (Guan et al. 2022 lineage)
```

6. **v3r** (current): 3-region streamwise partition (body / formation / rest, after Kim, Park & Choi JFM 2024), region-resolved σ_loc (rms per region × sdf-bin, train statistics only, loss-side only) + two region-indicator input channels (zero-pad warm-grow of conv0).

**Evaluation discipline** (Sanaa rulings, DECISIONS.md): error maps only on signal pixels above a member-relative wake-rms floor; same-filter-both-sides spectra (truth tapered with the identical filter the prediction gets); dead-pixel-masked spectra with the unmasked curve kept; isotropic last-shell prediction taper; net-transfer ⟨pred⟩−⟨truth⟩ per member; Murphy bias/amplitude/shape MSE decomposition; PIV-style local-shift registration diagnostics (off-location vs wrong-content). A pre-registered GO/HOLD ladder (`ladder_check_v3e.py`) plus an SGE state machine (`sgs_ladder_autofire.sh`) advances v3r → v3e → suite → verdict without manual intervention.

## Status

**Active** (last substantive commit 2026-07-27). The branch is far ahead of main (≈330 commits) and self-contained: charter, ML spec, decisions ledger, two generations of pipeline code (`ml_closure/` current, `ml_closure/codes/` earlier wave), diagnostics, and SGE machinery. Lineage inside the branch: a priori ensemble → GP-first (SVGP / multi-task GP) → CNN-first + residual GP → v2 → v3 (ψ̄ + EnsCon) → v3r (regions), each supersession recorded.

## Relation to main

- Consumes main's solver submodule and the stationary Π_FF operator code; extends both (inlet-table BC, mask registry entries for cape/submarine deployed additively to the package tree).
- Governance flows both ways: the tri-objective + trust-anchor law and the innovation-ledger protocol were ratified on main partly from this branch's practice; the branch periodically merges main's charter.
- Intended flow back: the non-stationary Π_FF dataset recipe, the v3-family model, and the evaluation conventions become the spatial-closure chapter of the paper; code promotion to main's `spatial_closure/` on Sanaa's acceptance. Kept as a long-lived track branch until then.
