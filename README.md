# qg-closure

**Machine-learned temporal and spatial closures for coarse simulations of two-dimensional quasi-geostrophic turbulence — with uncertainty.**

Coarse simulations are cheap and wrong; fine simulations are right and unaffordable. This repository develops data-driven **closure models** that make coarse simulations of under-resolved quasi-geostrophic and β-plane flows behave like fine ones: a *temporal* closure that lets a coarse time-stepper take large steps with fine-step accuracy and stability, and a *spatial* closure that supplies the subgrid-scale forcing a coarse grid cannot resolve — the latter with calibrated, Gaussian-process-based uncertainty on every prediction. It is PhD research (MIT MSEAS, Mechanical Engineering + CCSE; advisor Prof. Pierre F. J. Lermusiaux), developed end-to-end by an autonomous multi-agent research lab documented in this repo.

## The mathematics

**Governing system.** Barotropic quasi-geostrophic vorticity on a doubly periodic β-plane, solved pseudo-spectrally with an AB2–CN2 IMEX scheme:

$$
\partial_t \omega \;=\; L\,\omega \;+\; N(\omega),
\qquad
N(\omega) \;=\; -J(\psi,\omega) \;+\; F,
\qquad
\psi \;=\; \nabla^{-2}\omega ,
$$

with the Fourier-diagonal linear operator and the advective Jacobian

$$
\hat L(\mathbf{k}) \;=\; -\nu\,|\mathbf{k}|^2 \;-\; \mu \;+\; i\,\beta\,\frac{k_x}{|\mathbf{k}|^2},
\qquad
J(\psi,\omega) \;=\; \partial_x\psi\,\partial_y\omega \;-\; \partial_y\psi\,\partial_x\omega .
$$

Flow scenarios: forced and decaying β-plane turbulence, and penalized-obstacle flows past a cylinder, a coastal cape, and a submarine hull, with steady and non-stationary inflow.

### Track 1 — temporal closure (δR): step-size resolution

A linear-multistep step at coarse ΔT differs from the fine-step reference by a defect whose leading structure is the scheme's local truncation error. For AB2–CN2,

$$
\tau \;=\; -\frac{h^{3}}{12} R_3 \;-\; \frac{h^{4}}{24} R_4 \;-\; \cdots,
\qquad
R_3 \;=\; L^{3}\omega + L^{2}N + L\dot N - 5\ddot N ,
$$

so the closure needs the **time-derivatives of the nonlinear term**, $\dot N, \ddot N, \dddot N$, which obey an exact chain rule through the flow map (e.g. $\dot N = -J(\dot\psi,\omega) - J(\psi,\dot\omega)$). The model is a *learned discretization*: frozen high-order time-finite-difference stencils over a short state history, learnable spatial-derivative stencils, and a physics-initialized bilinear mixing layer — everything that is exactly known (the powers of $\hat L$, including the nonlocal β term) is applied analytically at inference and never learned. An exact error analysis of this estimator reduces training to a Wiener filtering problem and *derives* how the learned stencils should be conditioned on a measurable per-shell decorrelation rate.

**Stability is trained, not hoped for.** Writing one closed step as a map on the state history $H_n$, linear stability is governed by the spectral radius of the companion Jacobian $A = \partial \Phi/\partial H$ — a generalized von Neumann amplification factor, evaluated matrix-free by power iteration through the *network's own* Jacobian. Because a zero-error network reproduces the truncation-error correction exactly, its augmented-step Jacobian must equal that of the analytically-closed scheme — which is provably stable at the target step sizes. This yields a Jacobian-matching training term,

$$
\mathcal{L}_{\text{match}}
\;=\;
\lambda\;
\frac{\lVert J_{\mathrm{NN}}\,u \;-\; J_{\mathrm{anal}}\,u \rVert^{2}}
     {\lVert J_{\mathrm{anal}}\,u \rVert^{2}},
$$

along power-iterated probe directions $u$, evaluated at both true and self-generated states, alongside a supervised rollout loss and an accuracy anchor on the derivative targets.

### Track 2 — spatial closure (Π): subgrid-scale forcing with uncertainty

Filtering the vorticity equation to a coarse grid leaves an unclosed subgrid forcing $\Pi$ (written $\Pi_{FF}$ in the branch documentation) — the residual of the filtered advection. The model learns the nondimensionalized forcing $\Pi^{*} = \Pi\, D^{2}/U(t)^{2}$ from filtered fields:

$$
\hat\Pi^{*}
=\;
\sigma_{\text{loc}}\;
f_{\theta}\!\big(\bar\omega^{*},\,\bar u^{*},\,\bar v^{*},\,\mathrm{sdf}^{*},\,|\nabla^{2}\bar\omega|^{*},\,\bar\psi^{*};\;\zeta,\dot\zeta\big),
$$

a compact convolutional network (receptive field sized to the measured locality of the $\Pi$–$\bar\omega$ relation) FiLM-conditioned on the instantaneous Reynolds state $\zeta$ and its rate $\dot\zeta$, with a frozen physically-structured standardization $\sigma_{\text{loc}}$ — the training-set r.m.s. of $\Pi^{*}$ resolved by wall distance and by streamwise flow region (body / formation / rest of the domain), so that near-wall, transitional and wake physics each carry their own scale in the loss.

**Where the uncertainty lives.** The irreducible part of $\Pi$ is modeled by a sparse variational Gaussian process on the standardized residual,

$$
r \;=\; \frac{\Pi^{*} - \hat\Pi^{*}_{\mathrm{CNN}}}{\sigma_{\text{loc}}}
\;\sim\; \mathcal{GP},
$$

with an RBF-ARD kernel over the CNN's per-pixel features augmented by $(\zeta, \dot\zeta, \mathrm{sdf})$ and an inducing-point variational posterior. Pointwise predictive intervals are then made *calibrated* by construction: a light variance recalibration fit by likelihood, followed by split-conformal quantile correction stratified by the local gradient magnitude — so the reported interval widths carry frequentist coverage guarantees rather than raw posterior widths.

<p align="center">
  <img src="docs/figures/pi_truth_snapshot.png" width="420" alt="True subgrid-scale forcing past a circular cylinder (filtered DNS)."/>
  <br/>
  <em>The quantity being learned: true subgrid-scale forcing Π* past a circular cylinder (filtered DNS snapshot; red/blue = forcing sign).</em>
</p>

**Publication pointers.** Spatial track: *“Regime-conditioned CNN subgrid-scale closures with uncertainty for turbulent flows past obstacles”* — abstract submitted to the APS Division of Fluid Dynamics Annual Meeting (Mouzahir & Lermusiaux). Temporal track: manuscript in preparation (`paper/`, branch `exp/wiener-conditioning`).

## How this research runs

The project operates as an **autonomous agent lab** — this is its standing method, not tooling trivia:

- **Goals are contracts.** [`GOALS.md`](GOALS.md) states each open research goal with a falsifiable completion criterion, a compute budget, and an authority tier; [`AUTONOMY.md`](AUTONOMY.md) is the charter amendment under which a supervisor agent keeps live experiments running against every open goal — generating candidate ideas, pre-registering kill conditions, ranking by information per compute-hour, launching within its authority, and killing arms whose kill conditions trip.
- **A supervised hierarchy executes.** A supervisor plans; specialist subagents submit and monitor cluster jobs, review code with fresh eyes, audit submissions against hard queue rules, and post-process results ([`docs/AGENT_TEAM.md`](docs/AGENT_TEAM.md)). Risk tiers gate what may launch autonomously ([`OPERATING_CHARTER.md`](OPERATING_CHARTER.md)).
- **Everything is logged; lessons become law.** Every run writes a digest; every campaign keeps a log ([`campaigns/`](campaigns/)); every resolved failure gets an incident entry, and recurring failure classes are promoted into binding rules in the operating playbook ([`CLAUDE.md`](CLAUDE.md), [`docs/LAB_DOCTRINE.md`](docs/LAB_DOCTRINE.md)). Decisions and their rationale live in [`DECISIONS.md`](DECISIONS.md).

A cold reader can trace the loop end-to-end: objective in → supervisor plans → subagents execute → runs logged → lessons codified.

## Repository map

| Path | Contents |
|---|---|
| `paper/` | Manuscript source (temporal track; current version on `exp/wiener-conditioning`) |
| `Theoretical_guarantees/` | Derivations + verification scripts: truncation-error operators, convergence radius, stability certificates |
| `training/` | Temporal-closure estimator, offline + rollout fine-tune training, evaluation |
| `analysis/` | A posteriori rollouts, stability regions, truncation validation |
| `diagnostics/` | Blow-up forensics, amplification-factor probes, error decompositions |
| `spatial_closure/` | Π-closure data pipeline (subgrid-forcing extraction) |
| `scripts/sge/` | Cluster submission chains (simulations, training, evaluation ladders) |
| `campaigns/`, `GOALS.md`, `AUTONOMY.md` | The autonomous-lab layer: goal contracts and campaign logs |
| `docs/` | Lab doctrine, agent-team design, incident log, reading notes |
| `legacy/`, `staging/`, `solver_patches/`, `vendor_patches/` | Archived iterations; WIP; solver port queue + vendored solver deltas |
| `external/` | `qg-simple` pseudo-spectral solver (fork, as submodule) |

## Quick start

```bash
git clone --recurse-submodules https://github.com/sanaamouzahir/qg-closure.git
```

Pipelines are documented in [`CLAUDE.md`](CLAUDE.md); each experiment line lives on its own `exp/*` branch with a `BRANCH.md` stating its purpose and formulation. Compute: SGE GPU cluster, float64 throughout the closure pipeline (the temporal-closure target is $O(\Delta T^{3})$ — below float32 machine epsilon).

---
*Sanaa Mouzahir · MIT MSEAS ([mseas.mit.edu](https://mseas.mit.edu)) · advisor: Prof. Pierre F. J. Lermusiaux*
