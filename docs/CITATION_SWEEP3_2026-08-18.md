# Citation sweep 3 — `main.tex` revision saved 2026-08-16 (Downloads copy)

Swept: `C:\Users\mouza\Downloads\main.tex` (689 lines, ends with `\end{document}` — NOT
truncated; every section swept) against `paper/sgs_ieee/refs.bib` (74 entries, worktree ==
HEAD). Neither file edited. 34 unique keys cited. Builds on the full 2026-08-16 audit
(`docs/CITATION_AUDIT_2026-08-16.md`); keys already verdicted SUPPORTS there were
spot-checked against the reworded sentences, not re-verified from scratch.

`\bibliography{refs}` + `\bibliographystyle{IEEEtran}` — `refs.bib` exists in
`paper/sgs_ieee/`; the Downloads copy has no adjacent refs.bib, so it must be compiled from
`paper/sgs_ieee/`.

---

## MISSING-FROM-BIB (3) — build-breakers, every one prints [?]

| key | site | the claim itself | entry to add |
|---|---|---|---|
| `bhatnagar_aerodynamic_2019` | L480 SDF-input sentence | SUPPORTS (verified, below) | Bhatnagar, Afshar, Pan, Duraisamy, Kaushik, "Prediction of aerodynamic flow fields using convolutional neural networks", *Comput. Mech.* **64**(2), 525-545 (2019), doi `10.1007/s00466-019-01740-0` |
| `wu_fast_2022` | L480 SDF-input sentence | SUPPORTS (verified, below) | Wu, Ming-Yu; Wu, Yan; Yuan, Xin-Yi; Chen, Zhi-Hua; Wu, Wei-Tao; Aubry, Nadine, "Fast Prediction of Flow Field around Airfoils Based on Deep Convolutional Neural Network", *Applied Sciences* **12**(23), 12075 (2022), doi `10.3390/app122312075` |
| `patterson_orszag_1971` | L190 (3/2 zero-padding) | SUPPORTS — exactly the citation the last audit recommended | Patterson, G. S., Jr. & Orszag, S. A., "Spectral calculations of isotropic turbulence: Efficient removal of aliasing interactions", *Phys. Fluids* **14**(11), 2538-2541 (1971), doi `10.1063/1.1693365` |

Fix: add the three entries to `refs.bib` with keys exactly as cited. No text change needed.

## NEW KEYS — content verified against the real papers

**`bhatnagar_aerodynamic_2019` — SUPPORTS.** "This representation [clipped SDF input] is
commonly used in obstacle flow predictions" (L480). Verified: the airfoil shape enters the
network AS a signed distance function input (with Re and angle of attack); outputs are
velocity and pressure fields. Encoder-decoder CNN, aerodynamic flows. Exactly the claimed
usage.

**`wu_fast_2022` — SUPPORTS.** Identified: Wu et al., *Appl. Sci.* **12**(23), 12075 (2022);
first author Ming-Yu Wu, Crossref-confirmed. "Using the Signed Distance Function (SDF) to
parameterize the geometric and flow condition setups", CNN+DCNN core, incompressible flow
around NACA-0012-series airfoils, fast prediction. SDF is a CNN input for flow prediction —
fits the sentence. Note: MDPI *Applied Sciences* is a modest venue; Guo, Li & Iorio (KDD
2016) is the more canonical second SDF-as-input source if she wants to swap.

**"Commonly used" fairness: fair.** Bhatnagar (highly cited) + Wu are both genuine
SDF-as-CNN-input flow-prediction papers and the practice is widespread (Guo et al. 2016
lineage). No overreach.

**`saini_convolutional_2025`** (last audit's WRONG on this sentence): now **cleanly
absent** — zero cites in the text. Still in refs.bib uncited; harmless.

## WEAK (3)

| site | key | why | one-line fix |
|---|---|---|---|
| L609 | `titsias_variational_2009` | Cited for "q(u) = N(m,S) parameterized by a full-rank Cholesky factor". Titsias 2009 introduced variational inducing variables but with a closed-form optimal (collapsed) q(u); the explicitly parameterized q trained by Adam on minibatches (what Table V describes) is Hensman et al. 2013 (SVGP). | Add `hensman_gaussian_2013` (already in refs.bib, uncited) alongside Titsias. |
| L140-141 | `clark_evaluation_1979` | "Clark et al. report weak point-wise correlations" — Clark's own wording is "only moderately well modelled"; their numbers (rho = 0.28-0.35 tensor-level) do justify "weak", but the attributed word is stronger than the source's. Carried over. | Quote a number ("correlations of ~0.3") or soften to "modest". |
| L149-150 | `kim_generalizable_2025` | Content fine (GNN closure, transfer across geometries). Still an unpublished arXiv preprint whose bib year (2025) tracks v3; conventionally cited as 2023 (v1). Carried over. | Sanaa's call: keep, or re-date to 2023 and rename key. |

## SUPPORTS — everything else (31 sites), spot-checked against the reworded sentences

- **`guan_stable_2022` (L141, backscatter) — SUPPORTS, newly verified in full text.**
  "Strictly dissipative eddy-viscosity closures cannot represent local backscatter": Guan
  states backscattering "is missing from purely diffusive SGS models", documents the
  nu_e >= 0 clipping tradeoff, and shows "DSMAG only captures the forward transfer
  (diffusion)". This is the substitution the last audit recommended (Zang is gone). Clean.
- **`srinivasan_turbulence_2024` (L534, "compact local FiLM-CNN ... following related
  two-dimensional turbulence closures") — SUPPORTS.** Srinivasan is genuinely compact and
  local (2-layer CNN, O(1000) params) — the legitimate precedent the last audit demanded;
  the wrong `guan_stable_2022` companion was removed from this sentence. "Related" (not
  "identical") absorbs the FiLM difference. Note only: her CNN is 170k params / 13x13 RF —
  "compact" is self-description, not Srinivasan-scale. Second use (L143, 2D-turbulence
  survey slot): SUPPORTS.
- **`smagorinsky_general_1963`** (L140 prescribed Cs; L642 baseline) — SUPPORTS, unchanged.
- **`germano_dynamic_1991`** (L140, coefficient from resolved flow via the Germano
  identity) — SUPPORTS (audited verbatim; `lilly_modification_1992` dropped along with the
  least-squares detail — consistent).
- **`ghosal_dynamic_1995`** (L141, averaging/clipping for stable a posteriori LES) —
  SUPPORTS (audited verbatim).
- **`patterson_orszag_1971`** (L190) — the right paper for 3/2 zero-padding
  (`orszag_elimination_1971`/`canuto` correctly retired). Only problem: missing from
  refs.bib (top of report).
- **`hou_computing_2007`** (L190) — SUPPORTS. exp[-36(|k|/k_max)^36] verified verbatim last
  audit (a = m = 36, normalized by k_max); **k_max is now defined in the text** — previous
  undefined-symbol flag fixed. Residual prose nit: "Near the largest resolved wavenumbers,
  we apply..." — the filter is applied to ALL modes every step; it merely only bites near
  k_max.
- **`bashforth_adams_1883` / `crank_nicolson_1947`** (L192) — SUPPORTS (both genuine
  primary sources, audited).
- **`mseas_qg_coastal_closures`** (L193 explicit advection/penalization/sponge with
  implicit viscosity "as performed in"; L199 penalized sponge) — SUPPORTS both (split-step
  confirmed verbatim last audit). Standing nuance on L199: the reference applies its sponge
  on ALL FOUR boundaries, not streamwise-only; "following the penalized-sponge approach
  of [ref]" is the safer phrasing.
- **`angot_penalization_1999`** (L218, Brinkman volume penalization) — SUPPORTS (the
  rigorous-convergence reference; `arquis_sur_1984` dropped — acceptable, Angot alone is a
  standard methods cite).
- **`kolomenskiy_fourier_2009`** (L241, force = penalization integral) — SUPPORTS; Eq. (5)
  now integrates **dA** (last audit's dV defect is fixed), matching Kolomenskiy's Eq. (6)
  specialized to stationary bodies. The wrong-DOI `schneider_numerical_2005-1` is no longer
  cited anywhere — that WRONG is moot (the bib entry still carries the bad DOI; fix only if
  ever re-cited).
- **`leonard_energy_1974`** (L258, Gaussian filtering of DNS) — SUPPORTS (introduced the
  convolution-filter formalism and the Gaussian filter). Standing nit: publisher-of-record
  year is 1975 (ADS says 1974).
- **`groves_suboff_1989`** (L338, DARPA SUBOFF with fairwater) — SUPPORTS (it defines the
  fairwater; report number DTRC/SHD-1298-01 still absent from the entry — cosmetic).
- **`young_comparative_nodate`** (L135, averaging limits URANS on strongly unsteady
  separated flows) — SUPPORTS (LES beat URANS at Re 3900, audited). Key still literally
  says `nodate` while `year = {2007}` exists — rename `young_comparative_2007`.
  `de_stefano_wavelet-based_2018` (last audit: inverted polarity) was correctly dropped
  from this sentence.
- **`duraisamy_age_data_2019`, `beck_deep_2019`, `park_toward_2021`,
  `frezat_posteriori_2022`** (L143 survey, each now the single representative of its
  category) — SUPPORTS (all audited; trimming the grouped cites lost nothing).
- **`kim_large_2024`** (3 uses) — SUPPORTS all three: L146 circular cylinder; L150 train at
  Re_D = 3900 -> a posteriori 5000 and 10,000 (all three numbers verified verbatim last
  audit; sentence unchanged); L160 one-sided box filter + solid points excluded (verified).
- **`park_large_2025`** (L146, backward-facing step) — SUPPORTS.
- **`sirignano_deep_2023`** (3 uses) — SUPPORTS all three: L147 rectangular bluff bodies;
  L150 "similarly **evaluate** ... at unseen Reynolds numbers and bluff-body geometries"
  (softer verb than the audited "demonstrate", which adequately hedges the last audit's
  2x-Re-span caveat); L160-161 retain boundary/filter-commutation terms and back-propagate
  through the LES solver (verified verbatim). **The old WRONG use (DNS cost ~ Re and
  ensemble size) is gone** — that sentence (L131) now carries no citation, which is honest.
- **`kim_generalizable_2025`** (L147, graph-based transfer across geometries) — content
  SUPPORTS (year issue in WEAK).
- **`badr_accelerated_1996` / `puthan_tidally_modulated_2022` / `chevillard_ou_2017`**
  (L155-157 non-stationarity trio) — SUPPORTS, each backs its own clause (audited).
- **`boffetta_predictability_2002` / `mohan_lyapunov_2017`** (L163, decorrelation framing)
  — SUPPORTS (audited; `boffetta_chaos_2017` dropped, fine).
- **`pope_turbulent_2000`** (L643, Cs = 0.15 "following Pope") — SUPPORTS. 0.15 is one of
  Pope's own quoted values (p. 590 Pao-filter variant; p. 619 high-Re free shear). **The
  previously-WRONG "conventional 0.1-0.2 range" sentence is gone**, as is the Lilly-0.17
  pairing (`lilly_representation_1967` no longer cited). Minor: Pope quotes 0.15 among
  several values rather than recommending it — "within the range quoted by Pope" would be
  bulletproof.
- **`gardner_gpytorch_2018`** (Table V, implementation) — SUPPORTS (correct software
  citation; NeurIPS 2018 entry fields fine).
- **`titsias_variational_2009`** — see WEAK.

## Previous audit's 6 WRONGs — all resolved in this revision

1. sirignano DNS-cost/ensemble-size — cite removed. 2. Zang backscatter — replaced by
`guan_stable_2022` (verified). 3. saini SDF — replaced by bhatnagar+wu (verified, but both
missing from bib). 4. guan as "small-network" precedent — removed from that sentence.
5. `schneider_numerical_2005-1` wrong DOI — no longer cited. 6. `orszag_elimination_1971`
for 3/2 padding — replaced by `patterson_orszag_1971` (missing from bib).
No previously-clean key has been re-attached to a claim it does not support.

## Non-citation nits noticed in passing

- L480: sentence ends "...obstacle flow predictions~\cite{bhatnagar_aerodynamic_2019,wu_fast_2022}" with **no period**.
- L647 caption: "AposterioriLES-CNN" — missing spaces.
- L236: C_eta named "porosity coefficient" — Angot/Kolomenskiy call eta the penalization/permeability parameter; porosity is a different quantity in Brinkman's model (no cite attached, so terminology only, not a mis-citation).
- The draft still ends at the a posteriori figures with the TODO comment "% Draft continues: uncertainty analysis and cross-geometry evaluation." — the abstract's promised uncertainty results remain undelivered; no Conclusions section. (Figs. 10-12 are now `\ref`'d at L643 — last audit's biggest structural gap is fixed.)
- Title still says "Sparse **and Deep** Gaussian Process" while the method is CNN + sparse variational GP only; `damianou_deep_2013`/`salimbeni_doubly_2017` remain uncited.

## Coverage

All 34 cited keys checked against refs.bib (3 missing, listed at top; the other 31
resolve). Every `\cite` site in the file was read against its sentence. Nothing skipped;
the file is complete (`\end{document}` at L689).

Web sources used for the new verifications: Springer (Bhatnagar, doi
10.1007/s00466-019-01740-0), Crossref + MDPI (Wu, doi 10.3390/app122312075), arXiv
2102.11400 full text (Guan), Crossref (Patterson & Orszag doi 10.1063/1.1693365).
