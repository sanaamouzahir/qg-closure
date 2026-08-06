# Evaluation Protocol & Literature Traceability — ML-SGS Closure for Flow Past Obstacles
*(Working doc. Every metric carries its source paper for citation traceability. Conventions copied from the papers, not invented. Adaptations for the time-varying inlet marked [MOD-INLET].)*

**The four fully-read reference papers:**
- **[KPC24]** Kim, Park & Choi, *LES of flow over a circular cylinder with a NN-based SGS model*, JFM 984:A6 (2024). doi:10.1017/jfm.2024.154
- **[SM23]** Sirignano & MacArt, *Deep learning closure models for LES of flows around bluff bodies*, JFM 966:A26 (2023). arXiv:2208.03498
- **[KSVM24]** Kim, Shankar, Viswanathan & Maulik, *Generalizable data-driven turbulence closure modeling on unstructured grids with differentiable physics*, arXiv:2307.13533v2
- **[PC21]** Park & Choi, *Toward neural-network-based LES: application to turbulent channel flow*, JFM 914:A16 (2021). doi:10.1017/jfm.2020.931

---

## 1. Paper tables (verbatim from our reading)

### 1.1 [KPC24] — NN-SGS, circular cylinder (our exact benchmark: Re_d = 3900)

| Item | Content |
|---|---|
| Method | Offline (a priori-trained) FCNNs, pointwise: input = strain-rate (SR) or velocity-gradient (VG) tensor at a single grid point; output = 6 components of tau_ij. Six variants: G-SR/G-VG (grid-filtered inputs only), T-SR/T-VG-nFU (grid+test-filtered inputs, one network), T-SR/T-VG-FU (grid+test-filtered inputs through two separate subnetworks fused by subtraction — mimicking the Germano identity). 2 hidden layers x128 nodes (nFU) or 2+1 layers x64 (FU). MSE loss on tau_ij. Normalization by U, d only (no wall units). Solver: 2nd-order central FD, staggered, fractional-step RK3/CN, immersed boundary. |
| Re | Trained at Re_d = 3900; deployed at 3900, 5000, 10 000. |
| Geometry | Circular cylinder, domain 30d x 50d x 3.14d, spanwise periodic. |
| Grid & dt | DNS 3900: 1025x501x128 (dx_min 0.004d). LES3900: 449x271x64, dt.U/d = 0.004; LES5000: 0.003; LES10000: 0.0025. Plus LES3900c (coarser), LES3900f (finer). Box filter = grid size; test filter spanwise x2. Training: 25 snapshots over ~20 shedding cycles x 4 spanwise planes, near-wake box (-1<=x/d<=6, |y|<=1.5d) -> 4.08M points. |
| Quantity predicted | SGS stress tensor tau_ij (6 components), pointwise. |
| A priori / a posteriori | Both. |
| A priori shown | Time+spanwise-averaged PROFILES (not series) at x/d = 1.06, 1.54, 2.02: <tau_xy>, <eps_SGS>, <eps-_SGS> (backscatter) vs fDNS and DSM, at Re 3900 & 5000. Robustness test: same profiles with Gaussian input noise. NO correlation coefficients, NO R2, NO scatter. Key finding: nFU variants give WRONG-SIGNED tau_xy/dissipation in the shear layers with spurious backscatter peaks. |
| A posteriori shown | (i) Table: L_r, <C_pb>, U_min, <C_D> vs DNS/DSM/no-model/experiments, averaged T.U/d=200 (~40 cycles). (ii) Time-avg profiles <u>, u_rms at x/d = 1.06/1.54/2.02. (iii) Instantaneous vorticity contours (|w|d/U 0..30 step 3). (iv) Untrained grids, then untrained Re 5000 (vs fDNS) and 10000 (vs experiment, Dong et al. 2006). (v) Appendices: grid-convergence, training-size ablations, discretization-error table, CPU-cost table. NO C_D(t)/C_L(t) traces vs truth, NO corr(t), NO spectra of the LES runs. |
| Conclusions | G-* and FU beat DSM at trained resolution; nFU fails (a priori shear-layer sign flip -> a posteriori early transition). Fusion buys generalization across resolution AND Re. Very coarse grids need backscatter clipping or diverge. A priori quality != a posteriori quality, but the shear-layer sign diagnostic DID predict the failure. NN cost 2-2.5x DSM/step, recouped by coarser grids. |

### 1.2 [SM23] — adjoint-trained DL-LES, rectangular prisms

| Item | Content |
|---|---|
| Method | Adjoint / a-posteriori-trained DNN replacing the ENTIRE unclosed residual (SGS stress divergence + boundary commutation terms Gamma_i) inside the LES PDE; theta optimized so the LES SOLUTION matches filtered DNS over short intervals (tau ~ 0.1), forward+adjoint PDEs, RMSprop, multi-GPU. Box filter. Trained on one config, deployed on all. |
| Re | Re_0 = 1000 and 2000 (blockage-height based). |
| Geometry | Rectangular prisms, AR = 1, 2, 4; domain 20x12x4; spanwise periodic; slip lateral walls; convective outflow. |
| Grid & dt | DNS 512x256x64 (1024x512x128 @ Re2000), nonuniform near-wall; fixed dt @ CFL~0.4. LES: DNS grid coarsened x4 (x8) per direction -> 64x/512x fewer points. |
| Quantity predicted | Full unclosed forcing -d(tau_ij^r)/dx_j + Gamma_i (vector field), not the stress tensor. |
| A priori / a posteriori | A posteriori ONLY (dataset-shift argument: NN trained on DNS inputs would receive LES inputs at deployment). |
| A priori shown | None. |
| A posteriori shown | Long-run steady-state statistics (thousands of time units; DNS windows 77-427 units): (i) C_D table, 4 configs x {fDNS, NM, DS, DL-AR1, DL-AR2}. (ii) SCATTER plots: time-averaged <u1>,<u2>,tauR_11/22/33/12 at EVERY grid point, LES vs fDNS, black 1:1 line. (iii) l1-error contour maps of the same fields (DL wins near walls). (iv) Transverse profiles at fixed x1 stations: mean u1,u2; rms u1,u2,u3; tauR_12 — every configuration. Out-of-sample = new AR and Re (+ triangle, cylinder, new solver in the JFM version). NO forces-in-time, NO St, NO L_r, NO spectra, NO correlation metrics. |
| Conclusions | DL >= dyn. Smagorinsky everywhere (C_D e.g. AR1: fDNS 2.45, DL 2.43-2.51, DS 2.15, NM 1.88); gains concentrate near walls -> explains drag accuracy; stable over effectively infinite horizons (central claim); generalizes out-of-sample. Open issue: broken symmetry in some profiles. |

### 1.3 [KSVM24] — GNN closure, unstructured FEM, backward-facing step

| Item | Content |
|---|---|
| Method | A-posteriori (differentiable/adjoint) trained GNN in a FEniCS FEM LES solver (IPCS, discrete adjoint). Mixed output: spatially/temporally varying Smagorinsky coefficient C_s PLUS nonlinear stress tau_NL (basis coeffs k, alpha, beta, gamma). Inputs/node: grad(u), p, position, wall flag, local mesh scale; Encode-Process-Decode, 3 MP layers. Loss = 0.9 instantaneous L2 + 0.1 time-mean L2 over 32-step rollouts. |
| Re | 26 051 (step-height based). |
| Geometry | Backward-facing step (training); generalization: ramp, wall-mounted cube. 2D, unstructured triangles. |
| Grid & dt | Truth = LES-80k (~80k Taylor-Hood elements, Smag C_s=0.16, dt=5e-6). ML mesh 5 253 elements, dt=1e-4 (20x larger). Baselines NM-5k, LES-5k (C_s=0.06 tuned), LES-20k (C_s=0.07, dt=5e-5). Truth is itself an LES; filter = Galerkin projection (implicit; hence no DSM baseline). |
| Quantity predicted | C_s field + tau_NL tensor (structural correction on an eddy-viscosity backbone). |
| A priori / a posteriori | A posteriori only. |
| A priori shown | None. |
| A posteriori shown | Per geometry: (i) normalized L2(t) error time series vs truth, 1024 steps (4x training horizon), training extent MARKED on the axis; (ii) single-probe u(t)/U time series at the worst-baseline location, all models overlaid; (iii) time-averaged Ux contours + spatial error maps + ONE integrated error number per model; (iv) interpretability fields C_s(x,t), tau_NL maps; (v) data-sparsity ablation with same battery; (vi) grid-convergence appendix (fails on 2x denser mesh); (vii) cost table (core-GPU-s per unit time; ML-5k ~7x cheaper than LES-20k). |
| Conclusions | Beats tuned Smagorinsky on same mesh, rivals finer-mesh LES on BFS/ramp; on WMC only recovers baseline but stays stable past training horizon. Sparse (wake-only) training IMPROVES generalization. Mesh-density generalization = admitted failure mode. Adaptive C_s near walls/vortices is the interpretable mechanism. |

### 1.4 [PC21] — NN-SGS, turbulent channel (wall-LES reference)

| Item | Content |
|---|---|
| Method | Offline FCNN (2x128, ReLU, batch norm, wall-unit normalization). Variants NN1 (S_ij @ 1pt), NN2 (grad u @ 1pt), NN3/NN4 (3x3 stencil), NN5 (u + du/dy stencil). Output tau_ij (6). Baselines: DSM, SSM, no-model. |
| Re | Trained Re_tau=178 (Re_b 5600); deployed 178 and 723 (Re_b 27 600). |
| Geometry | Plane channel 2·pi·delta x 2·delta x pi·delta. |
| Grid & dt | DNS dealiased Fourier-Chebyshev, RK3/CN. 200 fDNS fields -> 1.24M samples. LES grids matched-in-wall-units + coarser/finer variants. |
| Quantity predicted | tau_ij (6 components). |
| A priori / a posteriori | Both; the most thorough a priori of the four. |
| A priori shown | Wall-normal PROFILES: <tau_xy>, <eps_SGS>, <T_SGS> (SGS transport), backscatter vs fDNS/DSM/SSM, both Re. PLUS a correlation-coefficient TABLE rho(tau_xy), rho(eps_SGS) per model (only paper of the four with a priori correlations; NNs 0.5-0.9, DSM/SSM ~0). Overfitting check via train/test-rho curves. |
| A posteriori shown | (i) Re_tau % error (the channel force scalar); (ii) mean velocity profiles, with/without backscatter clipping (NN3-5 and SSM diverge unclipped); (iii) rms fluctuations, Reynolds shear stress, AND the SGS-term profiles a posteriori (<tau_xy>, <eps_SGS>, <T_SGS>, backscatter) LES-vs-fDNS; (iv) 1-D energy spectra at y+=30 (streamwise + spanwise); (v) instantaneous lambda2 structures; (vi) untrained Re 723 at matched grid+ (excellent); (vii) untrained grids (fails) and the two-filter-dataset remedy. |
| Conclusions | THE a priori/a posteriori inversion: stencil NNs win every a priori metric yet are unstable in LES; single-point NN1 with mediocre a priori rho is the best a posteriori model. Good <T_SGS> is the necessary condition; good <eps_SGS> is not. Wall-unit normalization -> free Re transfer at matched grid+; grid transfer needs two bracketing filter widths. Explicitly notes wall units will NOT scale to a cylinder — the gap [KPC24] fills with U,d normalization + fusion. |

---

## 2. Cross-paper metric census

| Metric | KPC24 cylinder | SM23 prisms | KSVM24 BFS | PC21 channel | Form |
|---|---|---|---|---|---|
| Force scalar (<C_D> / Re_tau) | table | table | — | % err | number |
| L_r, C_pb, U_min | table | — | — | n/a | numbers |
| Mean-velocity profiles at stations | yes | yes (+scatter+maps) | contour+error map | yes | time-avg curves |
| rms / Reynolds-stress profiles | u_rms | all tauR_ij | — | incl. <u'v'> | time-avg curves |
| Energy spectra | — | — | — | 1-D @ y+=30 | time-avg curves |
| SGS-term profiles (a priori and/or a post.) | tau_xy, eps, backscatter | — | C_s/tau_NL maps | + T_SGS | time-avg curves |
| A priori correlation coefficients | no | no a priori | no a priori | TABLE | numbers |
| L2(t) tracking vs truth | no | no | HEADLINE (short) | no | time series |
| Probe u(t) | no | no | yes | no | time series |
| Instantaneous structures | vorticity contours | no | fields | lambda2 | qualitative |
| Cost table | CPU/step | — | core-GPU-s/unit-t | — | table |
| Grid-resolution study | App C | — | appendix | c/f variants | curves |
| Robustness / stability analysis | input-noise | infinite-horizon claim | past-training-horizon | clipping study | varies |

---

## 3. Full metric specification (bullets = what we implement; citation per item; conventions copied from the papers)

### 3.0 Global plotting/table conventions (shared across all four papers — adopt verbatim)
- Truth (fDNS) = **black filled circles** (symbols, not line) in profile plots [KPC24, PC21]; models = colored solid/dashed lines; DSM = **plus markers (+)**; no-model = **open circles (o)** [KPC24, PC21]. Our mapping: filtered truth = black bullets; none = open circles; Smagorinsky arm = +; raw/ylp75/NN = colored lines (keep the existing gray/blue/red, add NN color).
- Profile axes: quantity on x, transverse coordinate on y for wake profiles [KPC24: y/d]; our convention (y - y_c)/D already matches. Stations annotated as titles "x/D = ...".
- Every panel title carries the population ("VALID-masked", "full coarse field") and the averaging window ("time-avg over N periods") — our existing rule, consistent with the papers stating averaging windows in captions [KPC24: T.U/d=200; SM23: t_f - t_s per case].
- Tables: rows = models (truth/DNS row first, then experiment rows if any, then models), columns = quantities [KPC24 Table 3; SM23 Table 2]. Cite prior experimental/DNS values as extra rows with footnote markers [KPC24].
- 1:1 scatter panels: black 1:1 line, one panel per quantity, all grid points, model distinguished by color [SM23 Figs 2-3].
- Instantaneous vorticity contours: state levels explicitly in caption ("|w|d/U = 0 to 30 by 3") [KPC24 Fig 9].
- [MOD-INLET] Every averaged quantity states the averaging convention: plain time-avg for const-U members; **window/phase/U-bin averaged** for modulated members, with the window definition in the caption. Forces always normalized by instantaneous 0.5·U(t)^2·D (already our convention; note it explicitly since no reference paper has U(t)).

### 3.1 A PRIORI battery
- **SGS/closure-term mean profiles at wake stations** — <tau_xy>-analog for us: mean Pi and the transfer densities omega·Pi, -psi·Pi profiles at x/D = 1.06, 1.54, 2.02 (adopt KPC24's exact stations for the cylinder member; they descend from Parnaudeau et al. 2008 — keep them for citability) [KPC24; PC21]. Symbols/lines per 3.0. [MOD-INLET] const member: plain avg; modulated: U-binned.
- **SGS dissipation + backscatter profiles**: <eps_SGS> and <eps-_SGS> = 0.5<eps - |eps|> at the same stations [KPC24 Fig 6; PC21]. Our analog: enstrophy-transfer density and its negative part (backscatter) — same splitting convention.
- **Shear-layer SIGN diagnostic**: check the sign of the closure's shear-layer stress/dissipation vs truth in the formation region — the [KPC24] predictor of a posteriori failure (their nFU models flipped sign there and later blew the shear layer). We implement as: sign(<omega·Pi>) per region (formation lobes) predicted-vs-true.
- **A priori correlation-coefficient table**: rho(Pi_pred, Pi_true) per region and per member, tabulated (not just plotted) [PC21 — the only paper tabulating a priori rho; our existing R2/coherence panels feed this table].
- **Predicted-vs-true 1:1 scatter** for Pi (our existing panel; convention = black 1:1 line, per SM23's a posteriori usage adapted a priori).
- **Transfer spectra** T_Z(k), T_E(k) predicted vs true, valid-masked, per-lobe regional ratios — OUR addition beyond all four papers (cite as extension of the a priori dissipation analysis of [KPC24, PC21] to spectral space).
- **Robustness-to-noise test**: add N(0, sigma_input^2) to inputs, replot the profile battery, report the shift [KPC24 Fig 7 + eq 4.1 conventions]. Cheap; run for the final NN candidates.
- **Overfitting check**: train/validation rho or loss curves [PC21].

### 3.2 A POSTERIORI battery — statistics (the headline results; unlimited horizon)
- **Master statistics table** (one per member family): columns = L_r/D, <C_pb>, U_min/U, <C_D>, St, C_L_rms; rows = truth, (experiment/benchmark values as cited rows where they exist for FPC-const), none, Smagorinsky, raw, ylp75, NN [KPC24 Table 3 layout; SM23 Table 2 for C_D; St + C_L_rms from the classical benchmark canon]. L_r measured from the base point of the cylinder along the centerline (zero-crossing of <u>) [KPC24 definition]. U_min = max negative centerline <u> [KPC24]. C_pb deferred until pressure-Poisson lands — keep the column with "(deferred)" note rather than dropping it. [MOD-INLET] one table per const member; per-U-bin tables (or table-vs-U(t) figure) for modulated members.
- **Mean streamwise-velocity profiles** at x/D = 1.06, 1.54, 2.02 (+ our existing 3, 5, 8 as far-wake extension) vs truth/none/Smag/arms [KPC24 Fig 8; SM23 App 5.2; PC21]. Conventions per 3.0.
- **rms velocity fluctuation profiles**, same stations [KPC24 Fig 8b].
- **Resolved Reynolds-stress profiles**: <u'u'>, <v'v'>, <u'v'> at the stations [SM23 (all tauR components); PC21 (<u'v'>)]. NOTE 2D: no w component; state that explicitly rather than silently omitting.
- **1:1 scatter panels of time-averaged fields**: <u>, <v>, tauR_11, tauR_22, tauR_12, LES vs truth, all valid pixels, black 1:1 line, one panel per quantity [SM23 Figs 2-3 verbatim convention].
- **l1-error maps + one integrated error number per model** for <u> (and optionally tauR_12): spatial |LES - truth| contour + domain-integrated scalar in the corner/caption [SM23 Figs 4-9; KSVM24]. Colorbar: sequential (their maps are magnitude-of-error), stated range.
- **Energy & enstrophy spectra** E(k), Z(k) valid-masked, time-avg, ratio-to-truth companion panels — our existing figures; literature anchor = [PC21]'s 1-D spectra at y+=30 (station-conditioned spectra; our valid-masked domain spectra are the obstacle-flow analog; can add probe-station 1-D temporal spectra to match their form exactly).
- **A posteriori SGS-term consistency**: the closure terms as realized in the run vs their fDNS values — <omega·Pi>, <psi·Pi> budget panels (our existing Pi-diagnostics figure) [PC21's a posteriori <tau_xy>/<eps_SGS>/<T_SGS> profiles are the precedent; their T_SGS lesson = our transfer-budget verification].
- **Instantaneous vorticity contour comparison** (truth / none / Smag / arms / NN at matched time or matched phase), stated levels [KPC24 Fig 9]. [MOD-INLET] matched phase within a U-window.
- **Grid-resolution study**: the 1024^2 (scale-2) convergence run doubles as the paper's resolution appendix [KPC24 App C; KSVM24 appendix].
- **Stability/clipping report**: whether any arm needed clipping or diverged, on which grids [PC21 clipping figure; KPC24 App C divergence notes]. For us: the band-budget/stability verdict slots here.

### 3.3 A POSTERIORI battery — pointwise/time-resolved (bounded horizon; OUR twin-normalized framing)
- **Normalized L2(t) error time series** vs truth, all arms + NN + Smagorinsky, over ~1-2 periods, with (a) the twin curve overlaid as the intrinsic-predictability yardstick (OUR addition) and (b) training extent marked if/when a posteriori-trained models exist [KSVM24 Fig-series convention: normalized L2, training extent marked].
- **Single-probe u(t) time series** at 2-3 fixed probes (wake centerline x/D~2; shear layer; far wake), all models overlaid vs truth, ~1-2 periods [KSVM24]. Cheap, visually honest, and we don't currently produce it.
- **corr(t) full-band + band-resolved + anomaly(centered) companion**, twin-normalized — OUR metric (no reference paper reports corr(t); frame as verification/predictability, not model quality).
- **C_D(t), C_L(t) traces**: appendix/diagnostic only; statistics of them (mean, rms, St via C_L spectrum) go in the master table [no reference paper overlays force traces vs truth — cite the absence itself when justifying the demotion]. [MOD-INLET] instantaneous normalization by 0.5·U(t)^2·D stated on the axis label.
- **Expectation register (pre-registered)**: C_L phase-lock 1-2 cycles; C_D mean-level immediate; statistics unlimited; tracking graded vs twin. (Grounded in: [KSVM24] short-horizon L2; twin ladder; Pi-share + discretization-defect analysis.)

### 3.4 Cost & practicality
- **Cost table**: wall-time (and node-hours) per t-unit for: fine DNS 2048^2, coarse none, coarse+Smag, coarse+NN (with NN-inference share separately) [KPC24 App E convention: per-SGS-evaluation and per-timestep rows; KSVM24: cost per unit physical time + accuracy pairing]. Include the [KPC24]-style punchline row: NN on coarse grid vs Smag on finer grid at matched accuracy.
- **Normalization/transfer statement**: inputs/outputs normalized by U(t), D (NOT wall units) — cite [KPC24] for the choice and its Re-transfer evidence (3900 -> 5000/10000), and [PC21] for why wall units are the channel-only alternative. This is the citation pair for our Re/geometry-transfer claims.
- **Generalization protocol**: train on subset of members/geometries, deploy on held-out (FPSub = our wall-mounted-cube analog) [SM23 out-of-sample AR/Re/geometry; KSVM24 leave-geometry-out; KPC24 untrained Re].

### 3.5 Averaging conventions [MOD-INLET] (no literature template exists — state as novelty, anchored to their stationary conventions)
- Const-U members: plain time average over >= 20 shedding cycles (target; matches [KPC24]'s 40-cycle window order) after transient exclusion (t < t0 + 0.1 stated).
- Modulated members: (a) U-bin-conditioned statistics (profiles/tables per bin); (b) sliding-window statistics vs t plotted against U(t); (c) phase averaging where U(t) periodic (sine members). State window length in convective units in every caption.
- Force normalization: instantaneous 0.5·U(t)^2·D throughout; St from C_L spectrum computed per constant-U window or via instantaneous-frequency methods for modulated members (annotate reliability).
- 2D note: no spanwise homogeneous direction -> error bars need more periods than the 3D papers' spanwise-averaged equivalents; report cycle-count + member-ensemble spread as the uncertainty.

### 3.6 Baselines (non-negotiable set, per census)
- none (no-model) [all four], **Smagorinsky/DSM** [KPC24, SM23, PC21 — mandatory in all three that have a defined filter], true-closure raw + ylp75 (OUR verification arms, no literature analog — frame as "closure ceiling"), NN arm(s). SSM optional [PC21].

---

## 4. Open implementation items feeding this protocol
- L_r/D + U_min extractors from stored mean profiles (trivial).
- <u'v'> and normal-stress accumulators.
- Probe time-series recorder (2-3 probes).
- 1:1 scatter + l1-map + integrated-error script for time-averaged fields.
- Smagorinsky arm in the tandem/rollout harness.
- Cost instrumentation (wall-time per t-unit + NN share).
- C_pb / C_p(theta): pressure-Poisson from omega-psi — deferred, tracked.
- Windowed-averaging module for modulated members.
- Shear-layer sign diagnostic (formation-region <omega·Pi> sign check).
- Twin overlay in every time-resolved figure.
