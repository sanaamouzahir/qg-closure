2026-07-14 | GREEN | Upstream-reflection force recheck LANDED (1833450/51, upstream_effect_on_forces.py): CYLINDER St 0.174 (inlet-norm) -> 0.203 with the body-local velocity (U_cyl/U_in = 0.859) ~ the 0.21 reference => SANAA CORRECT, the St deficit was the contaminated reference velocity; CAPE 0.076 -> 0.251 (U_local/U_in 0.30, mostly geometric blockage). Cd NOT explained by upstream (local norm moves 1.69 -> 2.29 vs ref 0.99; the excess is the standard 2D-at-Re-3900 artifact, charter "context never targets"). ubar/vbar single-frame in ALL DNS_LES_s4* variants of const members (445 expected) — field-based profile needs DNS_FR, on request | yamls+txt in upstream_reflection_effect_on_forces/ | this commit

## 2026-07-15 | GREEN (diagnostics) + Sanaa ruling | mean-prediction diagnostic suite:
diagnose_mean_prediction.py (per-member R2/RMSE/signed extrema, Re-error, error-location,
masked-FFT spatial ACFs of error/truth/pred + cross, temporal ACF, hexbin; filtered ylp75
targets, val split; summaries pushed to reports/mean_prediction_diag_*). G4 PASS (5 LOW
fixed), G5 PASS. RULING RECORDED: diagnostics NEVER on the GPU queue -> jobs run on all.q
(--device cpu, thread caps); sge-checker brief updated on main. Submitter:
scripts/sge/submit_mean_prediction_diag.sh; QG_DIGEST_RUN start/fail hook in piff_tool_job.sh.

## 2026-07-15 | GREEN (diagnostics) | error-tails suite: diagnose_error_tails.py (exceedance
maps + top-K extreme events [WHERE], k*RMSE + percentile counts + tail SS-shares [HOW MANY],
activity split quiet/mid/active/near-zero [zero-padding check], Re-constant nan explanation).
G4: 1 blocker (log hexbin on zeros) fixed + 2 LOW hardened. digest_writer autostash fix.

## 2026-07-29 | Sanaa ruling | REGION-RELATIVE sigma_loc binning (supersedes the sdf-binned v3r rows):
each region row of the (3 x 24) profile is binned on its OWN normalized coordinate — body
KEEPS wall-normal clip(sdf,0,2D)/2D (its physical coordinate, per ruling); formation =
(x_rel-1.5)/4.5 streamwise; rest = periodic streamwise arc 6D -> -1.5D. Bin width =
region_length/24, so pixels always aggregate with a region_length/24 neighborhood of their
own regime — consistent normalization under the non-stationary ensemble (formation length
moves with Re(t)). Cross-region aggregation remains impossible; per-row fill/floor kept.
Partition CONFIRMED [-1.5, 1.5, 6.0]. One sigma field per geometry (pooled across modulation
members + train times; per-frame U(t)^2 nondim precedes pooling). Implementation: static sigc
plane in dataset_piff; sigma_loc(x, reg, sigc) — ONE path for loss/eval/GP; sig_coord_ver
buffer refuses pre-2026-07-29 region ckpts; v3->v3r warm-grow carries fresh edges (review F1).
SUPERSEDES the queued sdf-binned v3r arms: on recovery they are killed and v3r restarts from
the v3 champions with the new profile. Commits c6252fb + b8f3761.

## 2026-07-29 | Sanaa order 2026-07-28 | REGION-SEAM GUARD: sigma_loc is continuous along each
row's coordinate but discontinuous across region borders (O(1) jump multiplying the physical
prediction; soft risk — the indicators let the net pre-cancel). (1) MANDATORY first v3r eval:
border overlays on all field panels + centerline/off-body transects (seam_transects_*.png,
in eval_cnn). (2) IF a seam shows: partition-of-unity cosine blending, width ~ bin width.
(3) HARD consistency rule: the SAME (possibly blended) field in training loss, eval
un-standardization, online — hard-in-loss + blended-at-application = bias ring, refuse.
(4) blend width/weights recorded in ckpt manifest (sigma_blend_px, currently 0 = hard).

## 2026-07-29 | ORDER H (Sanaa 2026-07-28) | HAZE HANDLING (supersedes "low-k projection stays
OFF"): the loss-invisible ~1e-2 smooth background (sigma_loc makes it ~free in standardized
space) is removed by POST-PROCESSING, never a training change. H1 = A1 (dead-px-masked
spectra, unmasked companion kept). H2 per-member gates BEFORE H3 goes live: |<Pi_truth>|/
wake_rms (decides whether k=0 joins the kill band, threshold 1e-3) + truth-energy fraction
k<=k2 (bounds the cost; both printed + in filter_provenance_<member>.json). H3 lowk_taper:
gain 0 for k<=6, cosine to 12, composable --pred-filter stage; removed truth- AND
pred-energy fractions printed (pred ~O(1%) = the haze). H4 hard rules: full chain before ANY
physical-space diagnostic and before the solver online; training filter-free; A3 net
transfer on RAW and FILTERED (delta = measured haze injection, paper number); chain + params
in every eval dir. Ladder suite + ladder_check adopt ylp75+iso+lowk. Commit c6252fb.

## 2026-07-29 | ORDER R (Sanaa 2026-07-28) | A-POSTERIORI ROLLOUT PIPELINE built + parked:
spatial closure only. Coupling: RHS forcing via operator.source WRAPPER — post-dealias
(bypass, R0 rule; advection dealiasing untouched), inside the AB2 cache's function (rides
1.5/-0.5 exactly; proven by unit test). CNN every step; per-step order per R0; gain chain
ylp75+iso+lowk precomputed on the rfft grid (== eval filters to 8e-16); H2 gate per member
decides k0. true_closure = stored series, linear-in-t, no extra chain (variant filter baked
in). IC = fDNS frame nearest t0=100. NaN 2-strike abort. Metrics masked to r.valid. Phasing
ENFORCED by submit script: R2 (none+true, truth-injection gate, FPC-const first) fires by
default; NN arms + metrics locked behind R3=1 pending the R2 verdict. R2 needs only the
ckpt's CONF (planes/variant) — it can fire on recovery in PARALLEL with the v3r retrain;
the nn arm waits for the v3r champion. Deviations D1-D6 + both R0 audits (dealias: source()
dealiases the patch SUM in both solver generations; Fdot=0: no consumer on the spatial
rollout path) in ml_closure/ROLLOUT_R0_AUDITS.md. Commits a6139d8 + e1f6fa7.

## 2026-07-29 | ORDER F (Sanaa 2026-07-28) | FORCE EXTRACTION implemented (force_extraction.py):
F1 volume-penalization route, eta = penalty*dt of the producing run (== obstacle.py's
coefficient; arm manifest dt wins on override), chi = filtered obstacle weight — ONE body
definition + ONE code path for fDNS and rollout arms (per-step body integrals logged by the
runner). Term2 computed always, --term2-check on FPC-ou for the 1% ruling. F2: C=2F/(rho
U(t)^2 D), instantaneous U(t); dimensional F(t) always stored. F3 2:1 spectral certificate
gates cross-arm reads (fDNS extraction fires on every rollout submit). F4: windows in
CYCLES (2x40 + Lehmkuhl lengthen-warning + UNQUALIFIED short-record warning), Cl' rms,
St from C_L peak; modulated members: time series primary. F5 impulse behind a flag, no
Noca corrections v1 (stated). LAP CONSISTENCY: rollout lap = FD 5-pt stencil + ckpt
lap_scale/log1p (never spectral); one-off FD-vs-spectral correlation recorded in the run
manifest. RECONCILIATION on recovery: converge cluster-side scalars.npz producer with this
module. Commit 5101013.

## 2026-07-30 | Sanaa ruling | DEALIAS CONSISTENCY of the Pi targets ("I do not accept" the
mismatch): VERIFIED FACT (3 ways + numeric): jacobian_pq has NO internal dealias in either
solver generation (the mask lives ONLY in Operator.source); the builder called it raw and
documented "no 2/3 dealiasing"; the LES cutoff is at the FULL coarse Nyquist (Gaussian 0.79
there) so coarse fields are full-band and their Jacobian aliases (~16% of J energy in the
solver's kill band on a synthetic k^-3 field; solver's cut is radial sqrt(2)*(2/3)*kmax ~ 121
modes, milder than a classic 2/3 circle). FIX (implemented): (a) builder _sources_on_grid now
dealiases both legs on their own grids (future builds); (b) LOAD-TIME correction for existing
stored targets, data.dealias_correct_pi (ON in both v3r confs): Pi' = Pi + kill_band(J(omega_
bar)), J rebuilt exactly as the builder's coarse leg (puv of omega_bar, NOT stored ubar/vbar),
ylp75 y-taper applied to the correction on ylp75 variants (variant contract), f64 compute,
cached PI_DLZCORR_s{scale}_{variant}.npy, magnitude printed per member at first load.
Identity test: dealias(J) + Pi' == filter(J_fine) to 4e-16; correction confined to the kill
band to 2e-16. Consequence: v3r trains on corrected targets; sigma_loc recomputed at train
start; true-injection arm closes the exact solver equation on retained modes. Real-data
correction magnitude = the [dlz-corr] print at first cluster load.

## 2026-07-30 | Sanaa ruling | POST-RETRAIN SPECTRAL-BAND VERDICT (pre-registered) + rollout
target override: (1) ROLLOUT always uses the corrected Pi' (dealias_correct_pi forced ON in
closure_forcing + the none-arm RunData — the v3 ckpt conf predates the flag; without the
override R2's true arm would inject the OLD Pi). (2) The v3r retrain on Pi' is ALSO the
experiment deciding the prediction's high-k policy. Pre-registered rule, read from
diagnose_shape_amplitude's UNMASKED coherence(k) on the retrained champion:
  - IF coherence is good up to the coarse grid's representable band (~120-181 radial, the
    band whose Pi' content is now clean filtered truth): DROP the A2 iso taper (no 0.85 kN
    removal needed) — ylp75 + lowk only.
  - IF the network aliases like the raw Jacobian (coherence collapses above the solver cut):
    REPLACE iso (0.85-0.95 kN) with the solver's EXACT alias mask 'soldlz' (sharp radial cut
    at sqrt(2)*(2/3)*min(kN) = 120.7 @256) for consistency everywhere; ylp75 + lowk stay.
    Paper note (mandated): past the grid's sqrt(2)*(2/3) cut the network cannot accurately
    represent the frequencies even though the filtered truth is clean there.
'soldlz' stage implemented in PRED_FILTERS + build_gain_rfft (eval==online to 5e-16, kill
radius 120.7, retained band bit-exact). Ladder chain keeps ylp75+iso+lowk UNTIL the verdict.
