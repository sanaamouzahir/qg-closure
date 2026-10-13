# X1 — ranked idea ledger (autonomous improvements; nothing here is adopted)

Mandate: `experiments/AUTONOMY_ORDERS_20261012.md` (stability = larger admissible Δt; cost = f and wall at equal error;
accuracy). Every idea is ONE change against Table 1 of E31 v2.2. Ideas in a spec's withdrawn list, or already scheduled
in E31 Stages 1–4, E33, E34, L1, L-A1/L-A5, L-A2, are dropped (bottom table). Numbers cite the E31 Stage-0 entries
(`E31_lock_scheme/results/{R,S}/entries`, read 2026-10-12 ~20:00 EDT) and the weekend ledger
(`E11_overnight_autonomy/report/test_summary/part_*.md`).

## Measured bottlenecks that the ideas target

| bottleneck | where it shows (numbers) |
|---|---|
| Chord products dominate S-family f | f-law on S: $f=2(n_p+1)+2n_K$. Taylor–Green 128³ 20×: 31.7 f/step, of which $2n_K$ = 23.7 (75 %); 10×: 17.8 of 25.7; 5×: 12.7 of 20.7. |
| One extra Newton pass on many steps | Stage-0 per-pass E1 logs: on the pass before acceptance, $\hat s/e_{\rm est}$ has median 0.13 (KH largest Mach), 0.36 (strong heater), 0.49 (TG P3), 0.65 (weak heater); the update that the last pass then makes is median 0.01–0.35 $e_{\rm est}$. |
| Non-f wall ("rest" = wall − f − exact-L − frozen-κ-L applications) | 26–37 % of wall at small M on Taylor–Green 128³ (2–20×), 50–74 % wherever inner iterations are ≥ 50 per pass (TG 128³ 120×: 51 %; TG 64³ 80×/120×: 71 %; KH 50–100×: 63–72 %; heater ceilings 59–66 %). |
| Heat block (M⁻¹) wall | TG 128³ 20× step: M⁻¹ 1.44 s of 4.18 s (34 %) for 12 applications, 52.5 CG its each; frozen-κ L applications are only 0.33 s of it, so ~1.3 ms of every 2.3 ms CG iteration is vector work outside the operator. Heat CG per M⁻¹: 35–90 at small M, 150–310 at heater ceilings. |
| 7-f floor per H step | 2 passes (E1 needs a contraction) × (true residual 2 f) − 1 (item 5) + 2 chord products (item 3): strong heater 10–90× run at 7.0–7.1 f/step. |
| TG ceiling = inner cap | 128³ 150× / 200×: every pass at 100 inner (acoustic spectrum not in $L$) — L-A / L-A2 territory, not X1. |

## Ranked ideas (to test)

| rank | idea (one change) | mechanism | bottleneck targeted | expected gain | cost to test | risk | status |
|---|---|---|---|---|---|---|---|
| 1 | **E1 factor 0.1 → 0.3** (and 1.0 as a bracket) | E1 accepts when the geometric estimate of all remaining updates $\hat s=\rho d_k/(1-\rho)\le F\,e_{\rm est}$. At F = 0.1 the scheme pays a full pass to make an update that is a fraction of the local truncation error. Guard $\lVert G_k\rVert\le c\lVert G^0\rVert$, fail-safe, stall2g unchanged. | one extra pass | exact offline what-if (X1 `x1_e1_whatif.py`, all 62 Stage-0 cells): F = 0.3 saves 18–22 % of whole-cell f on KH-max-Mach 5×, TG-P3 10× and 20×; F = 1 also strong heater 450× (17 %), weak heater 300× (19 %) and 90× (12.5 %). Zero effect at 1–2× (S0 accepts first). | laptop: 64³ cells, base vs arm (error vs the E31 DS reference) | error growth (skipped updates are 0.1–0.35 $e_{\rm est}$ median at F = 0.3; up to 3.6 on TG 128³ 40× at F = 1) — changes what an accepted step is → Sanaa's ruling regardless | testing |
| 2 | **Item 3 on the S family** (lagged second chord product) | chord $A_1v=Ev-\Delta t\,EW_{n+1}(Jv-Lv)$: 1 FD product per Krylov vector instead of 2; the dropped $\Delta t^2EW_d(J-L)Jv$ is carried by the true residual. Extra chord contraction ≈ $\lvert W_d/W_{n+1}\rvert\cdot\lVert\Delta t(J-L)\rVert$ on the dropped part. | chord products = 60–75 % of S f | −20 to −37 % f per step on TG at 2–40× if passes stay; never measured on S without item 2 (E10 tested only 1+2+3 on TG 64³ 2×: the lag added +1.3e-3 to the contraction) | laptop: TG 64³ ladder base vs arm | at large acoustic CFL the dropped term is O(0.2·CFL) → more passes; a per-CFL rule may come out | testing |
| 3 | **Item 5 on the S family** (pass-0 slope extrapolated) | $\dot N^{(0)}=(2q_n-q_{n-1})-L(2f_n-f_{n-1})$ from the stored FD quotients: −1 f per step from the second step at Δt | f per step | −1 f/step (3–7 % at 2–20×) | laptop, same cells | E10: passes moved −0.3…+1.1 on other cells; G⁰ extrapolation error 1.5e-6 on TG (vs 4e-3 heaters) | testing |
| 4 | **Block orthogonalisation in GCRO** (implementation only) | each inner iteration does $n_{kept}+j+1$ separate dot / axpy launches, each dot converted to a host float (one device→host sync per dot); classical Gram–Schmidt with re-orthogonalisation on a stacked basis does the same projections in 2–4 launches and one transfer | non-f wall at ≥ 50 inner/pass (50–74 % of wall) | GPU-dependent, unmeasured; arithmetic identical up to round-off (CGS2 is as stable as MGS) | laptop: equivalence (same inner counts, residual histories to round-off) + CPU wall; GPU A/B only after the E31 queues drain | none numerically; engineering effort | after 1–3 |
| 5 | **Heat-factor CG: fewer vector passes per iteration** (merge the $r^Tz$ and $r^Tr$ reductions; Jacobi folded into the fused update) | the CG body does ~10 full-array passes on complex arrays per iteration besides the operator | M⁻¹ wall (~1.3 of 2.3 ms per CG iteration outside $L$) | GPU-dependent; iteration counts unchanged | GPU timing only | none numerically | deferred (GPU) |
| 6 | **Heat-factor CG preconditioner: geometric multigrid V-cycle** (or the coded FFT/diagonal-scaling PC on the heaters) | Jacobi-CG iterations grow like $\sqrt{\gamma\lvert x\rvert_{\max}}$; an MG preconditioner keeps them O(5–10) | heat CG 150–310 its per M⁻¹ at the heater ceilings | potentially large wall cut on H; FFT-PC prior: hot bump 64³ CG −33 %, wall +3.9 % (C1-17) | high (new MG code), GPU timing | none for the step (same tolerance) | deferred |
| 7 | **Kept-space cap at 128³** (10 GB budget = 59 pairs) | at TG 128³ 120× a step makes ~116 inner vectors (2.2 passes × ~52); beyond 59 pairs new vectors are used but not kept, so pass 2 projects on an incomplete space | inner its at 120× | unknown; GPU memory-bound | GPU only (64³ cap is 200 pairs, does not bind at the same CFL) | OOM | deferred |

## Dropped (duplicate, withdrawn, or already measured with no gain)

| idea | why dropped |
|---|---|
| one-pass acceptance; stall2g off | E33 T2a–T2d (scheduled); one-pass clause withdrawn in E31 §0 |
| heat-CG tolerance $\tau_{CG}$ | E34 Arm 1 (scheduled); withdrawn in E31 §0 |
| guard referenced to $G(u_n)$ | E34 Arm 2 (scheduled) |
| chord rebuilt every pass; item 3 off on H | E33 T3a/T3b (scheduled); rebuild at the TG ceiling withdrawn |
| $u^0=u_n$; predictor fallback | E33 T4a/T4b (scheduled) |
| ramp parameter | E33 T7 (scheduled) |
| starts (ts1, ts2, ramp, Hermite); denominators; quartic blend | E31 Stages 1, 2, 4 |
| continuous limiter; limiter freeze | L1 (running); freeze withdrawn |
| acoustic factor, per-mode inverse, boosted product, inner cap 400 control | L-A1 / L-A2 (§4 has the cap-400 control) |
| tighter E1 (0.03) or tighter S0 (1e-7) | measured, no effect on TG 128³ / P3 (weekend E.5, E.6) |
| better predictor (higher-order extrapolation) | predictor is 0.3 % of step wall at TG 128³ 20× (0.013 of 4.18 s) and the guard would tighten with a smaller $G^0$ (E34 Arm 2's point) |
| Krylov recycling across steps (4a), warm start (4b), kept-space reset / continue | E10: 4a never pays, 4b saves no work; O2-20: reset/continue change nothing and cost more |
| $\tau_{in}$ on heaters; FD ε | O2-23 (no cure, +19–53 % f); O2-7 (ε×0.1 identical) |
