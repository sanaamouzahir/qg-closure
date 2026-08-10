# CONVENTION SWEEP — 2026-08-07

Audit of every diagnostic / plotting / metric code path that produces a
number or a figure Sanaa sees, against `CONVENTIONS.md` (sections 3a, 11,
12, 13 added the night of 2026-08-06/07) and `~/.claude/lessons.yaml`.

Code + doc audit only. **No physics was changed and nothing was re-run.**
Where a fix changes a published number the row says so and section 6 below
lists the affected artifacts.

---

## 1. READ THIS FIRST — three findings that invalidate something already told to Sanaa

### 1.1 The 2026-08-04 band-convention conclusion rests on two numbers that are wrong by 256×

`ml_closure/d1_band_equilibrium.py` and `ml_closure/d4_band_ode.py` both
computed the viscous damping rate as `nu * k_index**2`. `nu` is physical
and the solver's operator is `L(k) = -nu|k_phys|**2`, so at `L = 8π`,
where `k_phys = k_index/4`, the damping rate was **16× too large**. It
enters the predicted band equilibrium **squared**, so:

| script | quantity | error | verdict biased toward |
|---|---|---|---|
| `d1_band_equilibrium.py` | `zb_pred` | **256× too small** | `MISMATCH` |
| `d4_band_ode.py` | `zb_pred`, hence `ratio = zb_meas/zb_pred` | **256× too small / too large** | `BUG` |

D4 is the *decisive* band bug-or-real test and D1 half-answers item (b).
Both are biased in the same direction, toward "there is a bug". The
standing conclusion recorded in the ledger is the opposite — *"bypass
standing, band damped + legitimate"* (memory: `tandem-audit-20260804`) —
so correcting the defect moves both verdicts **toward** that conclusion
rather than away from it. It does not follow that the conclusion is safe:
**it currently has no valid supporting calculation.** Neither script
stored a JSON, so the numbers cannot be re-derived from the record.

D1's docstring also claimed the band damping e-folds in "~0.02–0.03 t.u.";
the true figure is ~0.3–0.5 t.u. The qualitative point (`<< T_shed ≈ 3`)
survives, the number did not.

**Both files are fixed and carry a VOID-RESULT notice. Re-run both before
the band conclusion is cited again.**

### 1.2 `⟨u'v'⟩` from the tandem rig has been sign-wrong, and no stored array reveals it

`ml_closure/tandem_true_closure.py` accumulated

```python
a['s_u']  += u2d                      # TOTAL   (u_rot + U_inf)
a['s_uv'] += (u2d - U_inf) * v2d      # ROTATIONAL
```

The consumer's central moment is then

```
s_uv/n - <u><v>  =  <u'v'> - U <v>
```

with `U ≈ 2`. The spurious term changes sign across the centreline and in
the wake is comparable to the quantity itself — it can and does flip the
sign. This is the exact incident CONVENTIONS section 13 was written after.

The nr rigs (`nr_perfect_run`, `nr_nn_run`) are **not** affected: both
legs are rotational there, and `⟨u'v'⟩` is invariant to adding a constant
to `u`. Only a *mismatched pair* is wrong.

Fixed at the producer (both accumulators now TOTAL) and gated at the
consumer: `pp_data.Case.reynolds_stress` now requires the run to declare
`meta['uv_convention']` and returns `None` — a visible data gap — rather
than serve a possibly sign-wrong number. **Every tandem `stats.npz`
written before today is in that category**, so B4 / B5 panel 5 /
`wake_deficit_indicator` will now show a declared gap instead of a
number. That is the correct outcome; the previous numbers were not
trustworthy.

### 1.3 `L_r/D` in the B1 table was inflated by exactly +0.5 for every arm

`pp_posteriori.recirculation_length` measured from `i0 = ix_at(0.5)` —
which *is* the base point — and then added `0.5 * D` again, re-measuring
from the body centre. `[KPC24]` and the function's own docstring both
define `L_r` from the base point. Fixed. **Every `L_r/D` cell already
shown is 0.5 too large.**

---

## 2. Findings table

Severity: **SW** = SHIPPED-WRONG-NUMBER (a number/figure Sanaa has seen is
wrong) · **WSW** = WOULD-SHIP-WRONG (defect on a path not yet run or not
yet shown) · **C** = COSMETIC.

Defect classes: 1 population · 2 means · 3 time base · 4 time averaging ·
5 axes · 6 small denominators · 7 wavenumber · 8 non-dimensionalisation ·
9 companion docs (L014).

### 2a. `analysis/paper_plots/`

| file | function | defect | class | sev | fixed |
|---|---|---|---|---|---|
| pp_posteriori.py | `recirculation_length` | `0.5*D` added to a distance already measured from the base point | 9 | **SW** | **y** |
| pp_posteriori.py | `fig_B7` | band stripes from ring-index literals `(100,240),(240,kmax)`; band 5 silently dropped on a 256² run (`240<128`), band 4 drawn 2 k_phys past the run's cut (119.71) | 7 | **SW** |**y** |
| pp_posteriori.py | `fig_B9` | `vmax = nanpercentile(|ω|,99)` — free vorticity scaling, banned by s3a | 8/5 | **SW** |**y** |
| pp_posteriori.py | `fig_B9` | `sqrt(<ω*²>)` used as "rms" in every panel subtitle and in the model/truth ratio | 2 | **SW** |**y** |
| pp_posteriori.py | `_snapshot_time` | comment claims the t0 matches the τ axis; on the R-arm rig `t0_stats = t_start + T_shed`, so B9's "T = 3.00 T_shed" and the τ axis are one period apart | 3/9 | **SW** | n |
| pp_posteriori.py | `free_stream` | on a rotational rig returns `(U, U, 0, True)` — the B1 caption's "independent estimate, rel diff 0.00e+00" is a cross-check never performed | 9 | **SW** |**y** |
| pp_posteriori.py | `fig_B5` | axis limits from the reference only; the model tail (−0.25…1.61 vs −0.04…1.38) is silently off-canvas | 9 | **SW** |**y** |
| pp_posteriori.py | `fig_B8` | `cumsum * dt` with the SOLVER dt on a series whose sample times are in `sc[:,0]`, while the caption appends `TIME_INTEGRAL` ("trapezoid on the actual metric time grid") | 3/9 | WSW |**y** |
| pp_posteriori.py | `fig_B8` | model-side Π drawn with no s9 integrity gate and no `PI_CONVENTION_NOTE` (measured model/reference mismatch 3.27e+04) | 9 | WSW |**y** |
| pp_posteriori.py | `fig_B11` | `zb` drawn with no denominator guard; the `bandfrac` "guard" bounds the NUMERATOR, and the comment calls it the L005 guard | 6/9 | WSW |**y** |
| pp_posteriori.py | module docstring | "population rule applied throughout" false for `recirculation_length`/`u_min`/`free_stream` — none applies `case.valid` | 1/9 | WSW |**y** |
| pp_posteriori.py | B5/B7/B9/B11 captions | run-specific measured numbers hardcoded, rendered for any member; B9's "correlation is 0.48" is never computed anywhere | 9 | WSW |**y** |
| pp_posteriori.py | `fig_B5`, `fig_B6` | assume every arm is on the case grid; `'dns'` lives on its own grid (`case.arm_grids`) → mis-broadcast or crash | 1 | WSW | n |
| pp_posteriori.py | `wake_deficit_indicator` | Reynolds term normalised by the passed `U_inf`, mean-flow term by `S.U_ref` — two U's in one indicator | 8 | WSW | n |
| pp_posteriori.py | `fig_B1` caption | "two INDEPENDENT C_D estimates" contradicts THE C_D RULING above it | 9 | C | n |
| pp_data.py | `Case.reynolds_stress` | served `s_uv - <u><v>` without knowing the producers' pairing | 2 | **SW** | **y** |
| pp_data.py | `Case.extent` | returns cell CENTRES; `imshow` reads them as outer edges → mask/obstacle contour half a cell off the field | 9 | C | n |
| pp_rarm.py | `_provenance` | `code_sha='unset'` is truthy → every perfect-run classified `real`; the whole L017 marking chain bypassed | 9 | **SW** | **y** |
| pp_rarm.py | `_field_frame` | `t0_stats` → `t_start` fallback = one shedding period wrong, and `pp_data.load_case` never copies `t0_stats`, so the tandem path always took it | 3 | **SW** | **y** |
| pp_rarm.py | `_field_frame` | two branches returned `frames[-1]`, which s8 forbids categorically, and the panel then states that frame's time as if the convention held | 3/4 | WSW | **y** |
| pp_rarm.py | `_field_frame` | nearest-frame search had no tolerance | 3 | WSW | **y** |
| pp_rarm.py | `load_rarm` | `chi = ~valid` = obstacle ∪ sponge, so `draw_obstacle` outlines the sponge boundary as if it were the body | 9 | WSW | n |
| pp_rarm.py | `_arm_pi_integrity` | gate keyed on `arm_s_Pi2` but the bundle is gated on `arm_s_Pi`; a missing key returns `ok=True` (fail-open) | 9 | WSW | n |
| pp_rarm.py | `_arm_pi_integrity` | `sqrt(<Π²>)` called "rms" in the failure message | 2/9 | C | n |
| pp_rarm.py | `_stations_from` | default `(1,2,3,5)` vs `pp_posteriori.STATIONS_NEAR (1.06,1.54,2.02)`; `--stations` applied after the loader, so A- and B-figures cut at different x while the docstring claims they match | 9 | WSW | n |
| pp_rarm.py | `_apriori_bundle` | population string says "valid mask" but the station profiles are full columns and `pi_true_field` is a full frame | 1/9 | WSW | n |
| pp_rarm.py | `_scatter_from_joint` | docstring promises the clipped fraction "is reported"; neither key is ever read | 9 | WSW | n |
| pp_rarm.py | `_cost_bundle` | `np.nansum([nan,nan]) == 0.0` → a run with no timers reports the baseline as n/a and the model as a real number | 9 | WSW | n |
| pp_timeresolved.py | `fig_C1` caption | says the red rules are the PINNED reference rates; `mark_decorrelation` draws the run's MEASURED 1/e crossing in red and the pinned ones dotted grey — inverted, and this text becomes the LaTeX caption | 9 | **SW** | n |
| pp_timeresolved.py | `_fig_C2_velocity`, `fig_C2` | non-dim by `U_mean`, not `U(t)`; s3 specifies `U(t)` and these are instantaneous series | 8 | WSW | n |
| pp_timeresolved.py | `fig_C2` | region nicknames `formation / near-wake / far field`, which G4 bans by name | 9 | WSW | n |
| pp_timeresolved.py | `fig_C2` | x from `scal[:,0]`, y from `probes` — two arrays, no length or cadence assertion | 3 | WSW | n |
| pp_timeresolved.py | `fig_C1` | band share formatted `.1f` → the grid-scale band prints "0.0%"; C3 fixed exactly this and C1 was missed | 6 | WSW | n |
| pp_timeresolved.py | `fig_C3` | band enstrophy share read from `arms[0]` (typically the worst arm) and labelled as *the* band share | 6 | WSW | n |
| pp_timeresolved.py | `fig_C5` | `C_D` rel error between the fine-χ and coarse-χ integrals — different populations, ~1.71× level bias by construction — graded against a pre-registered expectation with no caveat | 1 | **SW** | n |
| pp_timeresolved.py | `fig_C4` | `strouhal` strips non-finite samples then keeps the full record's `dt` → frequency axis wrong by the drop fraction | 3 | WSW | n |
| make_paper_plots.py | `source_record` | only `--rarm` contributes digests; a tandem or dns-fdns render writes `input_digests = {}` and says nothing | 9 | WSW | n |
| make_paper_plots.py | `main` | `--skip` counts as failure and exits non-zero | 9 | C | n |
| pp_apriori.py | `fig_A7` | no `_require_arm_pi` gate — the only Π-model figure in the battery without one (s9) | 9 | WSW | n |
| pp_apriori.py | `fig_A7`, `fig_A3` reduced | no `_source_note`, i.e. no units caveat on model-vs-truth Π | 9 | WSW | n |
| pp_apriori.py | `fig_A3` | sign table prints DIMENSIONAL `⟨ω,Π⟩` (~4.1× the plotted curve) under the non-dimensional label, same figure | 8 | WSW | n |
| pp_apriori.py | `fig_A3` | `tsig == 0` ⇒ every arm scored `FLIP`, with the reference magnitude nowhere on the figure | 6 | WSW | n |
| pp_apriori.py | `fig_A5` | caption hardcodes "6000-pixel subsample"; the scatter is `n_frames × n_sub` points | 9 | WSW | n |
| pp_apriori.py | `fig_A8` | dotted line labelled "the checkpoint actually deployed" is drawn at `argmin(val_loss)`; the deployed epoch is recorded and not consulted | 9 | WSW | n |
| pp_apriori.py | `fig_A6` gap panel | asserts `T_E = T_Z/k²`, which the same file measures as false on the masked field, with `k` a bare mode index | 7/9 | C | n |
| pp_apbundle.py | `_consistency` | `sqrt(<Π²>)` labelled rms and fed to the s9 integrity gate | 2 | WSW | n |
| pp_apbundle.py | `_bundle` | `u_rotational` defaulted `False` while the comment says it is read; a missing key drops the `+1` and makes `edir` a coin flip | 8/9 | WSW | n |
| pp_apbundle.py | `_T_shed` | `St = 0.21` for every geometry, under a docstring claiming nothing is looked up | 8/9 | WSW | n |
| pp_apbundle.py | `_bundle` | `k_dealias = None` → the cut is never drawn on any bundle spectrum | 7 | C | n |
| pp_spectral_ratio.py | `build` | the headline median and slope are fitted on `fitsel`, which carries NO share floor; only the drawn curve is gated | 6 | WSW | n |
| pp_spectral_ratio.py | caption | quotes a ratio without the denominator's magnitude (s12 bullet 1) | 6 | WSW | n |
| pp_spectral_ratio.py | `BANDS` | ring-index literals; the sixth band `(128,182)` is empty on every rollout case and silently never draws | 7 | C | n |
| pp_dnsfdns.py | `_free_stream` | fine leg unmasked, coarse leg masked — one-leg masking in a like-for-like check | 1 | WSW | n |
| pp_dnsfdns.py | `_free_stream` | reports `⟨u⟩/U` alone, which s3 forbids by name; after the `+U` conversion it is ~1 by construction and cannot fail | 8 | WSW | n |
| dns_fdns_staging/accum_fine.py | module | `D = 1.256637` (nominal L/20) sets the fine station columns → 5.4 fine cells of misregistration at x/D = 8 | 8 | **SW** | **y** |
| dns_fdns_staging/combine.py | module | same nominal `D` written into `geom` → every `case.D` consumer; `x_c`,`y_c` hardcoded | 8 | **SW** | **y** |
| dns_fdns_staging/combine.py | module | `U = 2.0` hardcoded while the member's measured `UMEAN` is computed and discarded (the named L011 "C3 hardcoded U=2.0" incident, recurring) | 8 | WSW | **y** |
| dns_fdns_staging/combine.py | `checks` | `fine_u_rot_domain_mean_frame0: -2.5e-18` is a TYPED-IN literal, and it is the sole stated evidence for the whole rotational→total conversion | 9 | WSW | **y** |
| dns_fdns_staging/combine.py | module | only the frame COUNT was asserted between the two legs; no time-base check | 3 | WSW | **y** |
| dns_fdns_staging/accum_fine.py | module | channel identity `(u,v)` asserted only as a prose number in the docstring | 9 | WSW | **y** |
| pixdiff_figures.py | `main` | "caption/footer only" zone rule assumes an on-canvas caption strip that H4/H7 removed → plot changes reported as caption changes | 9 | WSW | n |
| recover_e4_mask.py | `main` | a pixel-COUNT match is sold as reproducing the mask; a translated/mirrored mask with the same count passes | 9 | WSW | n |
| pp_practicality.py | `fig_D1` | "speed-up vs fine DNS" baseline is `rows[0]` by position, and the fine-DNS row is only appended when its timer is finite | 9 | WSW | n |

### 2b. `ml_closure/`

| file | function | defect | class | sev | fixed |
|---|---|---|---|---|---|
| d1_band_equilibrium.py | `main` | `nu * k_index²` → `zb_pred` 256× low, verdict biased to MISMATCH | 7 | **SW** | **y** |
| d4_band_ode.py | `main` | same, → `ratio` 256× high, verdict biased to BUG | 7 | **SW** | **y** |
| tandem_true_closure.py | `stats_step` | `s_u` TOTAL vs `s_uv` ROTATIONAL → `⟨u'v'⟩ − U⟨v⟩` | 2 | **SW** | **y** |
| metrics.py | `k_dealias_of` | `ctype=torch.complex128` default arg evaluates at import → the numpy-only contract was broken | 9 | WSW | **y** |
| metrics.py | `valid_mask` | named "THE training valid mask"; the formula is the RIG mask, and `dataset_piff.RunData.valid` (the training population) is strictly smaller | 1/9 | WSW | **y** |
| metrics.py | `masked_spectrum` | claimed byte-compatibility with "every stored s_Z/s_E"; the nr rigs use `rfft2(norm='forward')`, a factor `(N²)²` apart | 9 | WSW | **y** |
| rollout_piff.py | `radial_spectra` | `E(k) = Z/k_index²` — 16× low at every shell; shells `astype(int64)` = floor while everything else uses `rint` | 7 | **SW** | **y** |
| rollout_metrics.py | `main` | `ross` undefined (NameError) — `metrics.csv` is never written | 9 | **SW** | n |
| rollout_metrics.py | `main` | `radial_spectra` called with no mask → now a hard `ValueError`; comment "spec leg = full domain" is stale and was a s2 violation | 1/9 | **SW** | n |
| nr_nn_figs.py | `_zratios` | `za[128:int(kd)]` with `kd ≈ 120.7` is an EMPTY slice → every `*_Zratio_k128_kd` is exactly `0.0` regardless of physics | 7 | **SW** | n |
| nr_nn_figs.py | `fig_fields` | free per-panel 99.5-percentile scaling on dimensional ω, full-frame including the Brinkman sheet; `frames[:6]` drops the 3 T_shed frame; masked pixels drawn as data | 8/3/1 | WSW | n |
| nr_perfect_run.py | stats loop | ~~under any `NR_SGS != exact`, `pi_arm = p_n`~~ — **CORRECTED 2026-08-07: already fixed in this worktree.** Line 463 records `to_physical(pih['v'])`, the INJECTED field; the provenance string was corrected in the same pass. Runs from **before 2026-08-06 ~23:00 EDT remain corrupt** for any `NR_SGS != exact/cert`, and their meta now lacks the post-fix clause that identifies them. | 9 | n/a (fixed upstream) | **y** |
| nr_nn_run.py | stats loop | `pi_arm` is training-mask-zeroed, `pi_tru` is not; both then windowed with the rig mask → one-leg masking in `truth_s_TZ/TE` and the joint PDF | 1 | WSW | n |
| nr_apriori_diag.py | `BAND_EDGES` | the legacy ring-index scheme `0-10/10-25/25-50/50-85/85-128` copied verbatim into a new `band_table.csv`; s1 forbids it by name | 7 | WSW | n |
| nr_apriori_diag.py | plots | the corner-dump shell (128) is plotted; every spectrum's last point is a corner dump | 7 | WSW | n |
| nr_apriori_diag.py, nr_nn_figs.py, nr_pi_spectrum.py, nr_decorr_analysis.py, rollout_metrics.py | axis labels | transfers/spectra plotted against bare shell index | 7 | WSW | n |
| nr_decorr_analysis.py | spectra fig | log-y with linear x; s11 requires log-log for spectra | 5 | WSW | n |
| nr_ref_compare.py | table | `zb_k240_nyq` printed with no `bandfrac` guard; "240" reads as physical in the header | 6/7 | WSW | n |
| nr_apriori_bundle.py | `_meta` | two different correlations (`corr_rel` uncentred cosine, and a local Pearson) under one name in one file; the headline uses the centred one | 9 | WSW | n |
| render_plots_specg.py | `fields` | per-frame 99.5-percentile vorticity scaling (s3a ban); `L_DOM` comment claims an assert that does not exist | 8/9 | **SW** | n |
| diagnose_shape_amplitude.py | `spectra` | `amp(k)`/`coh(k)` — the shape-vs-amplitude headline — from UNMASKED full-frame transforms under a false L001 waiver; floor-binned shells; one-leg masking into `murphy()` | 1/7/6 | **SW** | n |
| diagnose_registration.py | `bandpass` | full-frame band-pass of truth and prediction; wake box contains the obstacle body; results are emailed | 1 | **SW** | n |
| diag_order_t_reconcile.py | `main` | the T2 PASS/FAIL-ESCALATE gate's `b(k)` from unmasked transforms, under a waiver naming a different line | 1 | **SW** | n |
| diag_order_t2b.py | `main` | `'deadm': (pit, pip*live)` zeroes only the prediction, contradicting its own docstring | 1/9 | **SW** | n |
| plot_fields_assess.py | `main` | `r2 = 1 - var(e)/var(t)` is blind to bias; `relmag` on `seismic` puts white at 0.5 while the docstring says it saturates white at ≥1 | 2/5/9 | **SW** | n |
| tandem_stats_figs.py | `spectra` | dealias band edge as the literal `240` (the sibling `tandem_twin.py` resolves it from the solver); `s_E` plotted as E(k) with no identity residual, though the run stores one | 7/9 | WSW | n |
| tandem_twin.py | `main` | `U_mid = 2.0` hardcoded into `T_shed`/`n_steps`, and the twin is the DENOMINATOR of the fraction-of-intrinsic verdict | 8 | WSW | n |
| diag_consolidate_specg.py | README writer | ~12 measured numbers transcribed as literals, directly contradicting the docstring's "no transcription of logged numbers"; three of them are also recomputed nearby | 9 | WSW | n |
| diag_pi_jacobian_split.py, diag_pi_target_structure.py | mask | `chi_o <= 1e-3`, not the s2 `<= 0.5`; hardcoded val window contradicts `t_val_lo: 102.0` | 1 | WSW | n |
| eval_cnn.py | `main` | per-pixel `|err|/|truth|` unfloored feeding the mailed `rel_median`/`rel_p90`; `sqrt(<y²>)` as rms while the centred variance is computed 8 lines away | 6/2 | WSW | n |
| eval_residual_gp.py | `main` | `zsc` initialised to zero and filled only where `sig > 0`, so zero-σ pixels count as covered → `cov68`/`cov95` can only be inflated | 1 | WSW | n |
| eval_residual_gp.py | `main` | "spectral ratio to truth" = independently-summed shell energies, no `eps(k)`, no `coh(k)`, no s6 identity | 6 | WSW | n |
| triage_mask_audit.py | `main` | reported fractions are raw overlapping sums while the painted categories are exclusive — figure and caption disagree; also asserts on every current config | 1 | WSW/dead | n |
| certify_dl15.py | gate | a MEAN normalised by a product of MAXIMA, making the `< 1e-12` conservation gate easier to pass than intended | 6 | WSW | n |
| nr_plot_training_fields.py | `fields` | free 99.5-pct scaling on `omega*` (s3a); title claims the k<5 box cut unconditionally, even when it is off | 8/9 | WSW | n |
| nr_apriori_diag.py, nr_nn_figs.py | `_TRAPZ` | *(checked — the version-agnostic `getattr` alias is present and correct; the earlier L021 flag was a false positive)* | — | — | n/a |

### 2c. `C:\Users\mouza\Downloads\fields_check\` (the scratchpad that made tonight's figures)

| file | function | defect | class | sev | fixed |
|---|---|---|---|---|---|
| plot_fixed3.py | `panel` | only the LONG-horizon ±3 scale existed, so every 3-T_shed panel used it; measured on the valid population, s3a's ~1% criterion picks ±1.5 there (0.963% at ±3 vs 1.319% at ±1.5) | 8 | **SW** | **y** |
| plot_fixed3.py | module | `D = 1.2484` truncated (7e-7 relative) | 8 | C | **y** |
| plot_fixed3.py | `panel` | the saturating fraction on an UNMASKED panel is full-frame and includes the Brinkman sheet; the docstring implied a population statistic | 1/9 | C | **y** (stated) |
| plot_zerowhite.py | `panel` | full-range `TwoSlopeNorm` — the construct s3b names by name; ~99% of pixels in a sliver of the bar, and the docstring claimed it fixed visibility | 8/9 | **SW** | **y** |
| plot_origupper.py | `panel` | same `TwoSlopeNorm`, **and** `origin='lower'` dropped → the panels are vertically flipped, undocumented (the file's whole reason for existing) | 8/9 | **SW** | n |
| plot_fields.py | `panel` | free per-panel 99.5-percentile vorticity scaling, no saturating fraction; docstring argues *for* it | 8/9 | **SW** | n |
| plot_fields.py, plot_zerowhite.py, plot_origupper.py | `arms_fig` | one suptitle time for panels at different physical times (cape: 112.875 vs 113.125, both labelled 10.77 T_shed) | 3 | **SW** | n |
| plot_fields.py, plot_zerowhite.py | `arms_fig` | one "filtered truth" panel shown while each arm's ratio uses its own truth; measured correlation between the two stored truths at the same stamped t: **−0.147** | 3/9 | **SW** | n |
| plot_fields.py, plot_zerowhite.py, plot_origupper.py | `__main__` | read the 19.8 / 10.8 T_shed files while the `*_T3.npz` files sit unused in the same folder (s3b/s8) | 4 | **SW** | n (flagged in docstring) |
| sgs_suite.py | `deliverable_3` | `REF_RATIO` (the single-frame row, 257× at x/D 8) printed inside the TIME-AVERAGED table, against the function's own docstring; true time-averaged value is 1.28× | 4/9 | **SW** | n |
| sgs_suite.py | `sidecar` | "the closure is worse than doing nothing" rests on a no-closure run whose own meta says *"aliasing-unstable … NOT the baseline for closure comparisons"*, on 5 field dumps rather than moment maps, with the pairing offset misstated (0.130 vs 0.160) | 4/9 | **SW** | n |
| sgs_suite.py | `case_nnhouli` | all arms paired with `truth_omega_t54`; `none_arm_t = 53.840`, and the correctly-paired `truth_omega_t5373` is in the same npz, unused. corr(truth@54.00, truth@53.73) = **0.5616** | 3 | **SW** | n |
| sgs_suite.py | population | headline attribution uses the 58,433-px rig mask; Π_NN is identically zero on the 23,912 valid pixels at x/D < −1.5, and `*_valid_injection` (34,136 px) is in the npz and never read | 1 | **SW** | n |
| sgs_suite.py | `fingerprint` | band probes at k_phys 10/20/30/40 while the run stores `k_dealias_idx = 119.708` (k_phys 29.927); the quoted "2.84e-03 at 30" sits on the edge of an aliasing spike — one shell over it is 0.169, a factor 60 | 7/6 | **SW** | n |
| sgs_suite.py | `colrms_ta` | column rms is `sqrt(<ω*²>)`; `*_s_om` is stored and unused. Uncentred overstates by up to 13%, which cancels in the ratio but not in the absolute-excess panel that is now the headline | 2 | WSW | n |
| sgs_suite.py | `deliverable_3` | `D3_spatial_diagnostic.csv` ships unfloored ratios (92.8, 213.5 against a denominator of 1.56e-4) with no quotable/denominator column | 6 | WSW | n |
| sgs_suite.py | `fingerprint` | suptitle asserts a collapse the numbers contradict (103×/79×/4.97×/9.13×, crosses below 1 "never") | 9 | WSW | n |
| sgs_suite.py | `fingerprint` | claims "valid-zeroed before the transform" while all five run metas record a **Hann taper** (`taper_w2 = 0.846`) | 9 | WSW | n |
| sgs_suite.py | `sidecar` | writes the nnhouli-specific narrative verbatim into the HLNN folder, including a baseline section for an arm that case does not have | 9 | WSW | n |
| sgs_suite.py | `_moments` etc. | *(checked — divides by `n_stats` first then centres; `u_rms` and `⟨u'v'⟩` are correct central moments; the reported `⟨u'v'⟩` sign flip is REAL)* | — | — | n/a |

---

## 3. Unified helpers (deliverable B)

Everything went into **`ml_closure/metrics.py`**, which is already the
L009 single source, rather than a new module. Its `import torch` is now
optional so the plotting suite and the scratchpad can import the same
implementation the rigs use.

**The design principle: the wrong form is not expressible.** `mask`,
`n_stats`, `floor`, `tol` and `rotational` are keyword-only with **no
default**, so a caller who has not thought about the population, the
divisor, the floor, the pairing tolerance or the velocity convention gets
a `TypeError` — not a plausible number. That is the machine check; the
docstrings are only its provenance.

| helper | replaces | section |
|---|---|---|
| `rig_valid_mask` | ad-hoc `(chi<=0.5)&(sponge<=1e-2)` | 2 |
| `assert_same_population(a, b)` | nothing — this is the one-leg-masking check that did not exist | 2 |
| `apply_population(f, mask=)` | `f * valid` scattered everywhere | 2 |
| `masked_spectrum(f, mask=, norm=)` | 5+ copies of the ring binner | 2/L013 |
| `shell_index_np` | `astype(int64)` (floor) vs `rint` divergence | — |
| `mean_map`, `variance_map`, `rms_map`, `covariance_map` | `sqrt(<x²>)`, `<uv>` | 13 |
| `reynolds_stresses(..., rotational=, U=)` | the whole u_rms/⟨u'v'⟩ family, with a divisor test | 13/3 |
| `u_star`, `centred` | scattered `+1` logic | 3/13 |
| `scale_floor`, `safe_ratio(..., floor=)`, `absolute_excess` | unguarded `/`, `1e-30` "floors" | 12 |
| `assert_time_pairing`, `nearest_frame(..., tol=)`, `assert_time_averaged` | untoleranced `argmin`, `frames[-1]`, single-frame diagnostics | 3/4 |
| `band_edges_index`, `band_edges_phys`, `assert_physical_k` | ring-index literals and edges parsed from column names | 1/L019 |
| `D_of_member`, `D_FROM_CHI`, `D_NOMINAL_BANNED` | the nominal 1.256637 | 3 |
| `omega_star_vlim`, `saturating_fraction` | free vorticity scaling | 3a |
| `eps_amp_coh_residual`, `assert_eps_identity` | the s6 free consistency check, which nothing in the repo ever took | 6 |

In `analysis/paper_plots/pp_style.py`:

- `metrics()` / `require_metrics()` — one accessor, replacing the
  `sys.path` dance repeated in four modules.
- `vorticity_norm`, `vorticity_saturation`, `show_vorticity` — the s3a
  panel; `show_field`'s docstring now says free scaling is legitimate for
  Π/error maps and banned for vorticity.
- `assert_no_signed_on_log` — called from `save()`.

In `fields_check/plot_fixed3.py`: `panel(..., horizon=)` is now the single
ruled plotter and `plot_zerowhite` delegates to it.

**Wiring status, stated plainly:** the helpers exist and are unit-tested,
but only `rollout_piff.radial_spectra` and the `fields_check` plotters
have been converted so far. Converting the live diagnostics listed in
section 2b is the mechanical work that closes most of the remaining rows,
and it is not done.

---

## 4. Machine checks (deliverable C)

**Runtime.** The keyword-only, no-default signatures above are the primary
guard. Plus explicit gates: `assert_same_population`, `assert_time_pairing`,
`nearest_frame` (raises instead of substituting), `assert_time_averaged`,
`assert_eps_identity`, `reynolds_stresses`' negative-variance divisor test,
`omega_star_vlim` refusing non-FPC members, `band_edges_index` refusing to
guess a dealias cut, and `pp_style.assert_no_signed_on_log` in `save()`.

**Static.** `tools/lesson_rules/check_lessons.py` extended from 2 rules to
11, with an inline `# convention-ok: <reason>` waiver (a waiver with no
reason is itself reported — L014):

`L001` unmasked transform · `L002` units · `L019` index-k meeting a
physical constant · `L021` numpy-2 removals · `S1a` the legacy ring-index
band scheme · `S1b` band edges from a name or a dealias literal · `S3` the
nominal D · `S11` signed-on-log / `abs()`-wrapped transfer · `S12`
unguarded ratio · `S13a` `sqrt(<x²>)` · `S13b` `s_uv` with no `<u><v>`.

```
$ python tools/lesson_rules/check_lessons.py
[check_lessons] by rule: L001=60, S11=47, S12=23, S13a=2, S13b=1, S1a=3, S3=4
```

It is a triage tool, not a gate: the L001/S11/S12 counts include
legitimate single-arm spectra, filter responses and positive-definite log
axes. The classes with few hits (S13a/S13b/S1a/S3) are the high-signal
ones and were the entry point to several findings above.

---

## 5. Scope — what was audited, what was not

**Audited in full:** `analysis/paper_plots/` (all 13 modules + the three
`dns_fdns_staging` accumulators); `ml_closure/` `metrics.py`, `labguard.py`,
all `nr_*.py`, all `diag_*.py`, all `diagnose_*.py`, all `eval_*.py`, all
`tandem_*.py`, `rollout_piff.py`, `rollout_metrics.py`, `render_plots_specg.py`,
`plot_fields_assess.py`, `nr_plot_training_fields.py`, `certify_dl15.py`,
`d1_band_equilibrium.py`, `d4_band_ode.py`, `smagorinsky.py`, `houli.py`;
`C:\Users\mouza\Downloads\fields_check\` (`sgs_suite.py` and all five
`plot_*.py`).

**Deliberately excluded, with reason:**

- Solver internals (`external/qg-simple`) and the training loops
  (`train_*.py`, `model_*.py`, `dataset_piff.py` beyond its mask/target
  definitions) — they do not produce a number Sanaa reads directly, and
  the brief is diagnostics.
- `legacy/snapshots/` — read-only locks (hard rule 8).
- `training/` (the δR temporal-closure track) — a different campaign with
  its own conventions; `CONVENTIONS.md` is the SGS track's.
- `conf_*.yaml`, `*.sbatch`, `*_job.sh` — configuration and submission,
  no numbers.
- Files the audit found **dead** and therefore not worth fixing:
  `replot_eval_fields.py` (unpacks 7 from a 10-tuple — hard crash),
  `compare_band_metrics.py`, `make_band_table.py`, `diag_ring_side_by_side.py`
  (all import a loader whose signature changed), `triage_mask_audit.py`
  (asserts on every current config), `diag_lap_probe.py`,
  `diag_pi_target_structure.py`, `diag_pi_jacobian_split.py` (2026-07-13
  one-shots whose decision is taken). **Exception:** `d1_band_equilibrium.py`
  has no caller either, but its number appears to have shipped — it was
  fixed, not archived.
- `compare_band_metrics.py` / `make_band_table.py` were flagged in the
  brief as prime suspects for band edges from column-name literals. They
  are **not**: their "bands" are the spatial NEAR/FAR/ALL sdf partition,
  not wavenumber. Hypothesis negative.

---

## 6. Artifacts affected by the fixes applied (deliverable D)

**Nothing was regenerated.** These change on the next render/run:

| fix | artifacts that change |
|---|---|
| `L_r/D` +0.5 | the B1 table, every member |
| `⟨u'v'⟩` convention gate | B4, B5 panel 5, `wake_deficit_indicator` on **tandem** runs — these now show a declared gap, not a number. R-arm/nr runs are unaffected. |
| tandem `s_uv` producer | future tandem `stats.npz` only; existing files keep the mismatched pair and are correctly withheld by the gate |
| `rollout_piff.radial_spectra` | every `spectra.npz` `Ek` (was 16× low and floor-binned); `Zk` changes only by the floor→rint rebinning |
| D1/D4 physical k | both scripts' verdicts — **see section 1.1** |
| staging `D`/`U`/`x_c` | **RE-RUN AND RE-STAGED 2026-08-07 — see section 6c.** |
| `pp_rarm._provenance` | R-arm figures that were rendering clean will now carry the UNVERIFIED banner unless `NR_CODE_SHA` is actually set. This is the intended behaviour. |
| `pp_rarm._field_frame` | field panels on runs that do not record `t0_stats`, or whose saves miss 3 T_shed by >0.25 T_shed, are now **withheld** rather than drawn at the wrong time |
| `plot_fixed3` short horizon | `truth_FPC_fixed3_T3.png/pdf` and every 3-T_shed panel drawn through it |
| `plot_zerowhite` fixed scale | `truth_FPC_zerowhite.*`, `truth_FPCape_zerowhite.*`, `arms_FPC_zerowhite.*`, `arms_FPCape_zerowhite.*` |

---

## 6a. RULING 1 APPLIED — what moved when model assessment went to the training mask

Coordinator ruling 2026-08-07: **model-vs-truth** assessment uses
`RunData.valid` (TRAINING, 34,136 px); **arm-state-vs-truth-state**
comparison may use the rig mask (58,433 px) but must name it.
`CONVENTIONS.md` section 2 is amended accordingly, and
`metrics.select_population(kind, rig=, training=)` now makes the choice
explicit and un-defaultable.

Recomputed on `nnhouli/pull_FPC_nnhouli.npz` + `pull_om_mseas.npz`
(`NR_ref_nn_houli`, n_stats = 22), column r.m.s. of ω*, both masks:

| quantity | rig mask (58,433) | training mask (34,136) | moved |
|---|---|---|---|
| peak absolute excess | **+3.693** at x/D +0.72 | **+3.700** at x/D +0.72 | **+0.19 %**, same column |
| ratio at x/D +0.72 | 3.227 | 3.227 | **0.00 %** |
| ratio at x/D +1.98 | **4.022** | **4.022** | **0.00 %** |
| usable columns | 240 | 141 | −99 |
| upstream x/D < −1.5 | 98 columns, **max ratio 143.7** | **no columns in the population** | category gone |

**The coordinator's prediction is confirmed on both halves, and it was
falsifiable.**

1. **Upstream "contamination" disappears as a category.** The training
   mask contains *zero* pixels at x/D < −1.5 — its column range is
   x/D ∈ [−1.48, +9.53] against the rig's [−9.19, +9.61]. Of the 24,297
   pixels in the rig mask but not the training mask, **23,912 are exactly
   those upstream pixels** (the remaining 385 are 289 at x/D ≥ 6 and 96
   at edges). The 143.7× upstream ratio was computed entirely on pixels
   the model never saw, against a truth ω* r.m.s. of order 1e-3 — it was
   both a population error *and* a section-12 small-denominator artifact.

2. **Near-wake numbers do not move materially** — the largest change is
   +0.19 % on the peak excess, from the 3,000-odd extra sponge/edge pixels
   that leave the near-wake columns. Both headline ratios are unchanged to
   four significant figures. **Nothing to flag.**

**Bonus, and it retires an open row:** recomputing the same table with
*central* column r.m.s. (`sqrt(<ω²> − <ω>²)`, using the stored `s_om`)
instead of the uncentred `sqrt(<ω²>)` changes the peak excess by
0.03 % (+3.700 → +3.700) and the ratios not at all. The uncentred-r.m.s.
row for `sgs_suite.colrms_ta` in section 2c is therefore **immaterial for
this quantity** — still worth fixing for correctness, but it is not
holding up any number.

## 6b. RULING 2 APPLIED — provisional cape/sub vorticity limits

`omega_star_vlim` no longer raises for cape/sub. FPC keeps Sanaa's ruled
pair; cape and sub are derived by section 3a's own criterion (~1%
saturation of |ω*| on the valid population, i.e. the 99th percentile),
with the ruled FPC 2:1 long:short ratio carried over, and are tagged
`PROVISIONAL-PENDING-RATIFICATION` by `omega_star_vlim_note()`, which
`show_vorticity` now returns for the panel and sidecar.

| family | frame used | p99(&#124;ω*&#124;) | LONG | sat @ LONG | SHORT | sat @ SHORT | status |
|---|---|---|---|---|---|---|---|
| FPC | t = 103.95 (long) | 2.13 | **3.0** | <1 % | **1.5** | 1.32 % | ruled (Sanaa) |
| FPCape | t = 112.95 (long) | 11.19 | **11.0** | 1.02 % | **5.5** | 2.66 % | provisional |
| FPSub | t = 72.90 (**short**) | 12.94 | **12.0** | n/a | **6.0** | 2.15 % | provisional, weakest |

The derivation reproduces FPC's ruled pair as the conservative choice
(its ruled 3.0 sits *above* its own p99 of 2.13), which is what validates
the method. Cape and sub have far heavier tails — p99 of 11–13 against
FPC's 2.1 — so ~1 % saturation is simply unreachable at FPC-like limits.
That is precisely why section 3a forbids transferring 3.

**Caveat recorded in the code:** no long-horizon sub frame was available
locally, so FPSub's LONG was taken from its short frame's p99. It must be
re-derived when one exists.

## 6c. DNS/fDNS STAGING RE-RUN — done, and the figures built on it are now stale

The nominal-`D` defect could not be repaired downstream: the fine station
columns had been *accumulated* at the wrong x, so the moments were the
wrong pixels. Re-run on mseas (night mode, load 0.02, 0 users — veto
passes), job array **1843291.1-3**, all three chunks `rc=0`, plus a fresh
`accum_coarse` so both legs come from one code generation.

Station misregistration that has now been removed (`x_c` moved −1.32 fine
cells and `D` −0.655 %):

| x/D | old col | new col | shift (fine cells) | shift (coarse cells) |
|---|---|---|---|---|
| −5.00 | 511 | 514 | +3 | +0.38 |
| 1.06 | 1132 | 1130 | −2 | −0.25 |
| 2.02 | 1230 | 1228 | −2 | −0.25 |
| 5.00 | 1536 | 1531 | −5 | −0.62 |
| 8.00 | 1843 | 1836 | **−7** | **−0.88** |

Two things the re-run also fixed that were *not* in the original audit,
both found only because the numbers are now measured instead of typed in:

- `fine_chi_obs.npz`, which the first fix read, **does not exist** in the
  member directory — PATHS.md lists it and is stale. `chi_obs_bar` is
  read from `DNS_LES_s8_specg_jac32_dl15.npz`, the same array
  `accum_coarse.py` uses, so the two legs cannot drift.
- the docstring's channel-identity residual "2.0e-8" is really
  **1.8e-15**, seven orders tighter. Safe direction, but it was a number
  nobody could check; it is now emitted per chunk.

New guards, all of which passed on this run: per-chunk station-column
equality (chunks staged at different geometry can no longer be summed
into one accumulator), `fine_staging_D` vs the derived `D`, and a
frame-range check between the two legs (previously only the frame COUNT
was asserted, so an offset would have paired different physical times).

Measured after re-staging: DNS and fDNS free-stream `⟨u⟩/U` now agree to
1e-4 at every station (1.0288/1.0288, 1.0309/1.0309, 1.0358/1.0357) —
they are on matching columns for the first time. (The 3 % excess over 1
is physical blockage. Note this check is still the weak one flagged as
D-2 in section 2a: after the `+U` conversion it is ~1 by construction.)

> **STALE ARTIFACTS.** `C:\Users\mouza\Downloads\Plots_mean_statistics\`
> `B2_mean_streamwise_velocity_profiles`, `B3_rms_velocity_profiles`,
> `B4_reynolds_stress_profiles` and `MEAN_STATISTICS_SIDECAR.md` were
> rendered at 01:22–01:33, i.e. from the OLD misregistered product. They
> were **not** regenerated: `pp_dnsfdns.py` still carries the one-leg
> masking and `⟨u⟩/U`-alone defects (section 2a), so regenerating now
> would ship a figure that is right about D and still wrong about
> population. Fix those two rows first, then re-render.

## 6d. Helper wiring — `ml_closure` diagnostics converted

`rollout_metrics.py`, `nr_nn_figs.py`, `render_plots_specg.py`,
`nr_plot_training_fields.py` and `nr_apriori_diag.py` now call the shared
primitives. All five parse, import and pass pyflakes; the substantive
claims were re-verified independently rather than taken on trust.

Two results worth stating precisely, because they are not what the fix
was expected to do:

**The `nr_nn_figs` empty-band zero is worse than "a wrong number".**
`za[128:int(kd)]` with `kd ≈ 120.7` is an empty slice, so every
`*_Zratio_k128_kd` in every `summary_*.json` written before today is
**exactly 0.0** — a measured zero that was never measured. It now emits
`NaN` with a stated reason, and a band the grid can actually resolve
(above the run's own cut) is reported beside it. Verified byte-identical
on the three unaffected bands (`[1:20] [20:60] [60:128]`). No module
outside `nr_nn_figs` reads these keys, and the rename from
`k128_kd` to `ring128_to_dealias` means an old file is identifiable by
its key name alone — the cleanest possible pre/post discriminator, so
L009 needs no separate version bump here (band definitions and
`metric_version` are written into the output regardless).

**The `nr_apriori_diag` dealias fix is inert on today's data, and that is
correct behaviour.** It reads `meta['coarse_dealias_info']
['solver_max_radial_index']`. `refilter_specg.py` genuinely writes that
key (line 725), so the reader path is real — but the **deployed
`DNS_LES_s8_specg_jac32_dl15.npz` for FPC-const does not contain it**
(checked directly on mseas: `coarse_dealias_info present: False`; the
product predates the key). The top band edge therefore falls back to the
last ring `nsh-1 = 128`, and `band_table.csv` records which source was
used per member in a `band_edge_source` column. So: honest visible
degradation today, correct automatically for every product rebuilt from
here. Nobody should be surprised to see the fallback fire on current
data.

## 6e. Helper wiring — `pp_posteriori` B-suite converted

All ten open `pp_posteriori` rows closed. The file parses, imports, passes
pyflakes, and the **whole B suite renders 11/11 on a mock case**. Three
points verified independently rather than accepted:

- **The `n_stats=1` argument is correct.** Every central moment in the new
  `_omega_amplitude()` depends on it. Both loaders hand the `Case` time
  MEANS, not sums: `pp_rarm.py:113` divides by `n` explicitly, and the
  tandem producer divides at write time
  (`tandem_true_closure.py:1358`, `sv[...] = (a[key] / n)`). So
  `n_stats=1` at the `Case` level is right. (The agent cited the mock
  generator for the second one; the substance holds, the citation did
  not.)
- **B9 fails closed.** On the mock, whose member has no ruled or
  provisional limit, B9 emits a GAP CARD rather than falling back to a
  per-panel derived scale — the behaviour section 3a requires, confirmed
  by rendering it.
- **The B11 denominator guard does not fabricate.** `progress.csv` stores
  the ratio and the numerator share but no denominator, so no per-step
  denominator exists to gate on. The helper builds an order-of-magnitude
  magnitude from the run's own time-mean truth `Z` shells and its
  docstring states plainly that this is a DIFFERENT reduction from the one
  `zb` is formed with, used only to decide whether a band has a
  denominator at all — never as a value, never to rescale `zb`. Values
  are unchanged where the floor clears and masked where it does not.

Also closed while there: B1's "two INDEPENDENT C_D estimates" clause,
which contradicted THE C_D RULING in the same caption, and B9's
"the correlation is 0.48", which was never computed anywhere.

## 6f. DNS/fDNS mean statistics — fixed and REGENERATED

`Plots_mean_statistics/` was stale and known-defective, and it is the
folder Sanaa was actively reading against KPC24. `pp_dnsfdns.py` is fixed
and B2/B3/B4 are re-rendered from the corrected staging (2026-08-07 04:40).
`MEAN_STATISTICS_SIDECAR.md` rewritten; the superseded 01:22 render is
marked by timestamp, since the filenames are unchanged.

| defect | severity | state |
|---|---|---|
| nominal `D` → fine station columns accumulated at the wrong x (−7 fine cells at x/D 8) | SW | fixed + re-staged (6c) |
| `<u>/U` reported alone (section 3 forbids) | SW | B2 now two rows + wake-core box |
| free-stream check: fine leg unmasked, coarse leg masked | SW | one physical annulus, both legs |
| `<u'v'>` never shown (B4 row 3 was a gap box) | SW | `uv_convention='total'` declared; row renders |
| population never named | WSW | **see 6g — the first fix recorded it but did not draw it** |
| `u_rms` peak ~2x 3D reference, unexplained on the figure | WSW | 2D note drawn on B3 + sidecar |
| docstring asserted a typed-in `-2.5e-18` | C | now the measured per-chunk value |

**Two things caught by verifying rather than trusting:**

- **I introduced a defect and the instrumentation caught it.** My first
  version of the "same population" fix took `min`/`max` of the *signed*
  `y` to define the common free-stream band. That band is a symmetric
  **annulus** in `|y|`, so min/max collapsed it to `[-7.99, +7.99]` and
  swallowed the entire wake. The printed fine-cell count gave it away —
  1624 where the annulus holds ~610. Fixed; the two legs now agree to
  four decimals (`DNS 1.0288` / `fDNS 1.0288`, 608 vs 77 cells).
- **Row 2 of B2 is a rigid shift and is captioned as such.** Subtracting
  the free stream moves both curves by the same 1: it changes the axis
  units and nothing about the shapes, so it cannot on its own expose a
  wrong rotational field. The discriminating number is the curve-to-curve
  wake-core difference, which is now printed in every panel.

**The forbidden form measured on this very figure**, since B3's curves
were already central (via `Case.var_field`) and the fix was preventive
there:

| station | `u_rms/U` central (plotted) | `sqrt(<u²>)/U` (forbidden) | ratio |
|---|---|---|---|
| 1.06 fDNS | 0.6739 | 0.7917 | **1.18** |
| 1.54 fDNS | 0.4847 | 0.7659 | **1.58** |
| 2.02 fDNS | 0.4613 | 0.8118 | **1.76** |

1.2–1.8×, growing downstream — independently reproducing the "1.3–2.1×
`u_rms` error" that section 13 was written after.

**`<u'v'>` sanity check on the new render:** at x/D 1.06 the fDNS shear
stress averages **+0.560** below the centreline and **−0.340** above —
antisymmetric, the correct wake signature, and precisely what an
unsubtracted `<u><v>` destroys.

**Not a defect, recorded so it is not re-investigated:** the 2D-vs-3D
discrepancy against KPC24 (no recirculation bubble, `U_min/U` +0.0004 vs
−0.24…−0.34, `u_rms` peak 0.70 vs ~0.4, `St` 0.1547 vs 0.21) follows from
dimensionality — KPC24 is 3D, ours is 2D, and without vortex stretching
there is no forward enstrophy cascade. Those numbers came from a direct
computation on the run's own `stats.npz`, independent of this code path,
and are unaffected by every correction above.

## 6g. A claim in THIS document that did not match the artifact

Section 6f originally recorded the population defect as fixed "on every
panel". **It was not.** The population went into the PNG metadata,
`README_POPULATIONS.md` and `_manifest.csv`, and was drawn nowhere —
`pp_style` G2 had deliberately moved it off the canvas in 2026-08-05, and
CONVENTIONS section 2 was only amended to require naming on 2026-08-07.
The two rules were in conflict and I reported the newer one as satisfied
without rendering the figure to check.

This is precisely the defect class the sweep exists to remove: a report
asserting something the artifact does not show. It is a defect even though
every number behind it was correct (L014). It was caught by reading the
rendered PNG, which is the only method that could have caught it —
grepping the source for the population string finds it, because it *is*
there, in the metadata path.

**Resolution.** The population is now DRAWN on every figure in the suite,
from one place (`pp_style.save` → `draw_population_strip`), built from the
counts rather than echoing the stored prose:

```
population: 58,433 of 65,536 grid cells (89.2%); obstacle interior and outflow damping region excluded
```

Two secondary defects surfaced while doing it, both caught by
`report_text_collisions` rather than by eye: inside the figure box the
strip collided with A4's and A5's bottom tick labels (it now sits below
the box, positioned from the measured extent of existing content, as the
provenance banner sits above it), and on B3 the new 2D note landed on the
legend (bottom margin now scales with the number of rows). Full 24-figure
mock suite re-rendered: 24/24, zero collisions involving the strip.

**Rule this establishes.** A conflict between two conventions is not
resolved by picking one silently. Section 2 (2026-08-07) is newer than G2
(2026-08-05) and wins on the population question; G2 still governs
descriptive captions, which stay off the canvas. Both are now stated in
`pp_style.population_strip_text`.

## 7. Things that need a Sanaa ruling, not a fix

**7.1 ~~Population~~ — RULED, see section 6a.** Model assessment →
training mask; arm-state comparison → rig mask, named. `CONVENTIONS.md`
section 2 amended; `metrics.select_population` enforces it.

**7.2 ~~Non-FPC vorticity limits~~ — RULED, see section 6b.** Provisional
derived limits are in force so cape/sub panels can be drawn;
ratification still outstanding.

**7.3 D1/D4 re-run — DEFERRED BY THE COORDINATOR, still outstanding.**
Both scripts are fixed and carry VOID-RESULT notices, and they were
**not** re-run tonight: whether the band conclusion survives is a
separate scientific question Sanaa has not asked for. **Re-run required
before the 2026-08-04 band conclusion is cited again.**

**7.4 FPSub long-horizon vorticity limit** is derived from a short-horizon
frame (section 6b) and should be re-derived when a long frame exists.
