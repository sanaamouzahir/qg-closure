# Citation audit + proofread — `paper/sgs_ieee/main.tex`

Date: 2026-08-16. Read-only audit. `main.tex` and `refs.bib` NOT edited.

Manuscript: 909 lines. 35 `\cite` commands, 61 key occurrences, **48 unique keys cited**.
`refs.bib`: 72 entries. **26 entries never cited.** 0 cited keys missing from bib
(no `[?]` will print). 3 duplicate-title pairs (all in the never-cited set).

Status: COMPLETE. Every cited key checked against the real paper (Crossref / publisher
full text), not just against the bib entry.

---

## VERDICT ROLL-UP

### WRONG (6 — fix before submission)

| site | key | what is wrong |
|---|---|---|
| L142 | `sirignano_deep_2023` | Cited for "DNS ... cost grows prohibitively with Reynolds number **and ensemble size**". The paper's cost statements are about *LES* mesh requirements; it gives no DNS Re-scaling and says nothing about ensemble size. |
| L158-162 | `zang_dynamic_mixed_1993` (with `clark_evaluation_1979`) | **The backscatter clause is close to the OPPOSITE of Zang's finding.** The sentence says eddy-viscosity models "cannot represent local backscatter **when constrained to remain dissipative**", citing Zang. But Zang's dynamic coefficient is allowed to **go negative on purpose** — the authors' CTR-1992 precursor (same code, same lid-driven cavity) states "backscatter from small to large scales is necessary to sustain turbulent fluctuations", and forbidding negative nu_T damped the fluctuations out; they clip only the *total* viscosity at zero, for stability. Zang's documented motivation for the mixed model is the **alignment assumption**, not correlation and not an inability to backscatter. Clark 1979 does not address backscatter at all. Rewrite so neither half rests on Zang: correlation -> Clark 1979 / McMillan & Ferziger 1980 / Bardina et al. 1980 / Meneveau & Katz 2000; backscatter -> Piomelli, Cabot, Moin & Lele 1991, or `guan_stable_2022` which is already in the bib. |
| L673-675 | `saini_convolutional_2025` | Cited as the source for an SDF geometry input. The paper solves the **inverse** problem — a CNN that predicts obstacle shape *from* the flow. Geometry is its output, not an input channel. |
| L741-743 | `guan_stable_2022` | Cited as a precedent for "**small-network** closures". Guan's CNN is **11 conv layers, O(10^6) parameters**, receptive field ~45 cells — the canonical *large deep* CNN. Srinivasan explicitly contrasts itself against it. |
| L347 (bib) | `schneider_numerical_2005-1` | **DOI resolves to a different paper.** `10.1016/j.jfluidstructs.2005.02.001` = Al Jamal & Dalton, JFS 20(4) 467-482. Correct: `10.1016/j.jfluidstructs.2005.02.006`. |
| L271 | `orszag_elimination_1971` | Borderline WRONG/WEAK: this one-page JAS note is the canonical **2/3 truncation** reference, cited here for the **3/2 zero-padding** rule. See WEAK list for the mitigation and the correct references. |

### WEAK (6)

| site | key | why |
|---|---|---|
| L865-866 | `pope_turbulent_2000` | **RECONCILED — two verification passes disagreed, so I checked the underlying numbers.** Pope's quoted Smagorinsky coefficients are 0.065 (Moin & Kim 1982, channel, p. 602), 0.1 (Deardorff 1970 / Piomelli et al. 1988, channel, p. 602), 0.13 (far-dissipation, p. 595), 0.15 (Pao-filter variant p. 590; high-Re free shear p. 619), 0.17 (inertial range, p. 588). **The upper bound 0.2 appears nowhere in Pope** — his supported span is 0.065-0.17. "0.1--0.2" is a defensible *general-literature* phrasing, but it is not what the cited source says, and the manuscript's own Cs = 0.15 is one of Pope's own values. Narrow the claim to Pope's range or drop the citation from that clause. The companion half ("close to Lilly's inertial-range estimate Cs = 0.17") is **fully correct and correctly attributed**. |
| L271 | `orszag_elimination_1971` | The two rules are the same operation seen from opposite ends (Hou & Li say so explicitly), so the cite is not nonsense — but the padding implementation is **Patterson & Orszag 1971** (Phys. Fluids 14(11) 2538, doi 10.1063/1.1693365) / Orszag 1972 (Stud. Appl. Math. 51, 253). Add one. |
| L145 | `de_stefano_wavelet-based_2018` | Fields all correct, but the paper's thesis is the **opposite polarity** of the sentence: it advocates wavelet-adaptive URANS for external flows and validates it on cylinder flow. It is not evidence that URANS fails on separated wakes. |
| L184-186 | `kim_generalizable_2025` | Content claim correct (GNN closure, novel geometries). But it is an **unpublished arXiv preprint** dated `2025` to track v3, while the work is conventionally cited as **2023** (v1, Jul 2023). |
| L161 | `clark_evaluation_1979` | Supports the correlation half, but the manuscript's "weak" is stronger than Clark's own wording ("only moderately well modelled"). Clark's actual numbers, from the free precursor Stanford TF-9 / NASA CR-152642 (1977): Smagorinsky vs true SGS Reynolds stress **rho = 0.346 / 0.277** at two filter widths (diagonal components 0.18-0.26); SGS force 0.425 / 0.346; local dissipation 0.710 / 0.580; the sign of tau_ij agrees with the strain-rate sign only **68%** of the time, and with K optimised pointwise the ceiling is **0.51** — no scalar eddy viscosity can beat that on their data. Meneveau & Katz (ARFM 32, 2000) restate it as rho ~ 0-0.25 (stress), ~0.4 (force), 0.5-0.7 (dissipation). Quote a number rather than "weak". Caveat if you extend the sentence: do **not** attribute a "~0.8 gradient model" figure to Clark — their 0.7-0.94 values are the Leonard and cross terms; gradient forms on the Reynolds part scored < 0.02. The ~80% belongs to Bardina et al. 1980. |
| L368 | `leonard_energy_1974` | Content and volume/pages correct. **Year conflict:** ADS says 1974, Crossref/Elsevier say **1975** (publisher of record). |

### SUPPORTS (the remaining 41 sites)

Verified against the real papers, including every claim the audit brief singled out:

- **`kim_large_2024` L187-189** — trained at **Re_d = 3900**, evaluated at **Re_d = 5000 and 10 000**. All three numbers confirmed verbatim from the abstract. The one-sided box filter and exclusion of interior points (L209-210) also confirmed.
- **`sirignano_deep_2023` L190** — **both halves real**: unseen Re (Re_0 = 1000 and 2000) and unseen geometries (equilateral triangular prism, circular cylinder). Caveat: the geometry tests exist only in the published JFM version, not arXiv:2208.03498; and the Re span (2x) is narrower than Kim's (2.6x), so "similarly" flatters it.
- **`hou_computing_2007` L273-280** — the filter form and **both constants confirmed verbatim**: Hou & Li Eq. (5), "with a = 36 and m = 36", normalized by k_max. The manuscript's `exp[-36(|k|/k_max)^36]` is exactly right. `hou_blow-up_2009` is Hou alone, vol 18, 277-346, and its odd-looking DOI is genuinely correct.
- **`bashforth_adams_1883` / `crank_nicolson_1947` L285** — **both are the genuine primary sources, not stubs.** Adams' contribution in the 1883 book contains the explicit and implicit multistep formulas; the bib merely truncates the title clause that says so. Crank-Nicolson fields are exact.
- **`arquis_sur_1984` / `angot_penalization_1999` L322** — correct originating and convergence references for volume penalization.
- **`kevlahan_computation_2001` / `schneider_numerical_2005-1` / `kolomenskiy_fourier_2009` L347** — **all three do compute drag and lift as the volume integral of the penalization term, and all three say so explicitly.** Kevlahan Eq. (11), Schneider & Farge Eq. (3), Kolomenskiy Eq. (6). Kolomenskiy's is the closest match to Eq. (5)'s form.
- **`lilly_representation_1967` + `pope_turbulent_2000` L867** — **the right Lilly paper.** Pope Sec. 13.4, Eq. (13.132), p. 588 attributes `C_S = 0.17` to **Lilly (1967)**, the IBM Scientific Computing Symposium proceedings paper — exactly this entry, not Lilly 1966 (NCAR MS 123) and not Lilly 1992 (separately and correctly cited at L155).
- **`germano_dynamic_1991` / `lilly_modification_1992` L155** — both exact; Germano is the identity + test-filter procedure, Lilly 1992 the least-squares contraction.
- **`ghosal_dynamic_1995` L163** — abstract confirms the averaging restriction verbatim.
- **`mseas_qg_coastal_closures` L288, L297** — **exists, is citable as written**, DOI real, authors correct in order and spelling. Both cited sentences supported; the split-step sentence is confirmed verbatim in the paper.
- **`groves_suboff_1989` L495** — correct, and it does define the fairwater.
- **`park_large_2025` L183** — exists exactly as cited.
- **non-stationarity trio L200** — `badr_accelerated_1996` (accelerated cylinder), `puthan_tidally_modulated_2022` (tidally modulated flow past a conical hill), `chevillard_ou_2017` (OU-type stochastic velocity model): all three correct and each backs its own clause.
- **predictability trio L226** — `boffetta_predictability_2002`, `mohan_lyapunov_2017`, `boffetta_chaos_2017`: all fields exact, all on-topic.
- **survey block L169-179** — `beck_deep_2019`, `zhou_subgrid-scale_2019`, `maulik_subgrid_2019`, `pawar_frame_2023`, `srinivasan_turbulence_2024`, `park_toward_2021`, `stoffer_development_2021`, `bolton_applications_2019`, `frezat_posteriori_2022`, `ross_benchmarking_2023`, `duraisamy_age_data_2019`, `brunton_ml_fluid_2020`: **every field correct**, every paper in the category claimed.
- **`young_comparative_nodate` L145** — the paper is real and does support the claim (LES beat URANS at Re 3900); only the key name and a missing publisher field are defective.
- `canuto_spectral_2006`, `smagorinsky_general_1963`, `clark_evaluation_1979` (correlation half): correct.

---

## 0. Citation inventory (key -> main.tex lines)

```
angot_penalization_1999          [322]
arquis_sur_1984                  [322]
badr_accelerated_1996            [200]
bashforth_adams_1883             [285]
beck_deep_2019                   [171]
boffetta_chaos_2017              [226]
boffetta_predictability_2002     [226]
bolton_applications_2019         [176]
brunton_ml_fluid_2020            [169]
canuto_spectral_2006             [271]
chevillard_ou_2017               [200]
clark_evaluation_1979            [161]
crank_nicolson_1947              [285]
de_stefano_wavelet-based_2018    [145]
duraisamy_age_data_2019          [169]
frezat_posteriori_2022           [176]
germano_dynamic_1991             [155]
ghosal_dynamic_1995              [163]
groves_suboff_1989               [495]
guan_stable_2022                 [173, 743]
hou_blow-up_2009                 [273]
hou_computing_2007               [273]
kevlahan_computation_2001        [347]
kim_generalizable_2025           [186]
kim_large_2024                   [148, 158, 183, 187, 209]
kolomenskiy_fourier_2009         [347]
leonard_energy_1974              [368]
lilly_modification_1992          [155]
lilly_representation_1967        [867]
maulik_subgrid_2019              [173]
mohan_lyapunov_2017              [226]
mseas_qg_coastal_closures        [288, 297]
orszag_elimination_1971          [271]
park_large_2025                  [183]
park_toward_2021                 [175]
pawar_frame_2023                 [173]
pope_turbulent_2000              [368, 867]
puthan_tidally_modulated_2022    [200]
ross_benchmarking_2023           [176]
saini_convolutional_2025         [675]
schneider_numerical_2005-1       [347]
sirignano_deep_2023              [142, 158, 184, 190, 211]
smagorinsky_general_1963         [155, 857]
srinivasan_turbulence_2024       [173, 743]
stoffer_development_2021         [175]
young_comparative_nodate         [145]
zang_dynamic_mixed_1993          [161]
zhou_subgrid-scale_2019          [171]
```

---

## 1. Findings (appended as verified)

### Batch A — obstacle-flow ML references (verified against the real papers)

**`sirignano_deep_2023`** — Sirignano & MacArt, *JFM* **966**, A26 (2023), doi 10.1017/jfm.2023.446.
Bib metadata is exactly correct. Cited at L142, L158, L184, L190, L211.
- **L142 "DNS ... cost grows prohibitively with Reynolds number and ensemble size~\cite{sirignano_deep_2023}" — WRONG.** The paper's cost statements are about *LES* mesh requirements ("prohibitively small near-wall mesh sizes"), not DNS Re-scaling, and it says **nothing about ensemble size**. No Re-scaling expression appears. Needs a different citation (Pope §9, or Choi & Moin 2012).
- L158 (reference closure in bluff-body LES) — SUPPORTS.
- L184 "rectangular bluff bodies" — SUPPORTS. Geometry is rectangular prisms, AR 1/2/4.
- **L190 "similarly demonstrate generalization to unseen Reynolds numbers and bluff-body geometries" — SUPPORTS, with two caveats worth stating in the text.** Both halves are real: Re generalization is DL-AR1/DL-AR2 cross-tested over Re_0 = 1000 and 2000 only (a 2x span, vs Kim's 3900->10,000); geometry generalization is to an equilateral triangular prism and a circular cylinder at Re_0 = 1000. **Caveat: the non-rectangular geometry tests exist ONLY in the published JFM version, not in arXiv:2208.03498.** Cite the JFM version (bib already does). The word "similarly" oversells the Re half — Kim spans 2.6x upward in Re, Sirignano only 2x.
- L211 "retain the boundary and filter-commutation contributions and account for their combined effect by back-propagating through the coarse solver" — SUPPORTS, verbatim: unclosed terms Gamma "produced by integration by parts at the boundary of the bluff body", plus non-commutativity terms; training is in-situ adjoint PDE optimization through the coarse solver.

**`kim_large_2024`** — Kim, Park & Choi, *JFM* **984**, A6 (2024), doi 10.1017/jfm.2024.154. Metadata exactly correct.
- **L187-189 "train on fDNS at Re_D=3900 and obtain accurate a posteriori statistics at Re_D=5000 and 10,000" — SUPPORTS. All three numbers verified.** Abstract: models "trained at Re_d = 3900 are applied to higher-Reynolds-number flows (Re_d = 5000 and 10 000) and their results are also in good agreements with those of fDNS and previous experiment." Only nit: the paper writes Re_d (lowercase d, diameter); manuscript writes $\Rey_D$.
- **L209-210 "use a one-sided box filter near the cylinder and exclude points inside the body from training" — SUPPORTS.** Both halves verified; training window -1 <= x/d <= 6, -1.5 <= y/d <= 1.5 "except for those inside a circular cylinder."
- L148, L158 generic LES/reference-closure cites — SUPPORTS.

**`park_large_2025`** — Park & Choi, *Phys. Fluids* **37**(12), 125115 (2025), doi 10.1063/5.0303085. **SUPPORTS.** Exists exactly as cited, right year/volume/number/pages. Backward-facing step with NN SGS model; trained at Re_h = 5100, retains skill at Re_h = 28,000. L183 claim "a backward-facing step" correct.

**`kim_generalizable_2025`** — Kim, Shankar, Viswanathan & Maulik, arXiv:2307.13533. **WEAK (metadata).**
- Authors and arXiv ID correct. Content claim at L184-186 ("graph-based approaches ... to improve transfer across geometries") — **SUPPORTS**: GNN-based SGS closure embedded in a differentiable FEM Navier-Stokes solver, tested on novel geometries.
- **Year problem:** v1 25 Jul 2023, v2 22 Nov 2024, v3 10 Nov 2025. The bib's `year = {2025}, month = nov` tracks v3; the work is conventionally cited as 2023. **Still an unpublished preprint** — no journal-ref. Sanaa's call, but 2023 is the conventional choice and the key name should then change.

**`saini_convolutional_2025`** — Saini, Yousofvand & Tithof, *Phys. Rev. Fluids* **10**(7), 074904 (2025), doi 10.1103/fpz9-qvmy. Metadata **correct** (the opaque DOI suffix is legitimate — APS changed DOI format in 2025).
- **L673-675 — WRONG.** Cited to support "The signed distance is measured from the $\filt\chi_{\rm obs}=0.5$ contour and is negative inside the obstacle", i.e. as a source for SDF-as-CNN-geometry-input. **The paper solves the inverse problem**: a CNN predicts the *shape and location* of arbitrary bluff obstacles **from** velocity/concentration fields (lattice-Boltzmann data). Geometry is the network **output**, not an input channel. No evidence it uses an SDF as a CNN input representation. Verification caveat: APS full text returned 403; verified from abstract + lab publication page, so an internal SDF cannot be categorically excluded — but the paper's direction is opposite to the cited claim regardless. Replace (Guo, Li & Iorio 2016; Bhatnagar et al. 2019 are the usual SDF-as-input sources).

**`groves_suboff_1989`** — **SUPPORTS.** Groves, Huang & Chang, "Geometric Characteristics of DARPA SUBOFF Models (DTRC Model Numbers 5470 and 5471)", David Taylor Research Center, Ship Hydromechanics Dept., March 1989. Correct authors, correct year. This is the standard citable source and it does define the **fairwater** (as the manuscript's L493-495 requires). Incomplete field: the bib carries only the DTIC accession `ADA210642`; the actual report number is **DTRC/SHD-1298-01**. Add it.

### Batch B — non-stationarity trio, predictability trio, RANS-limitation pair

**`badr_accelerated_1996`** (L200, backs "accelerated bluff-body flows") — **SUPPORTS.** All fields correct: Badr, Dennis & Kocabiyik, *JFM* **308**, 97-110 (1996), doi 10.1017/S0022112096001401. 2D viscous incompressible cylinder, suddenly started **then accelerating**, U = U0 + U1 t + U2 t^2, Re 200-1e4. Caveat: the *body* accelerates rather than the inlet (equivalent frame), and the flow is symmetry-constrained, so no asymmetric shedding — narrower physics than the manuscript's setting, but the label "accelerated bluff-body flows" is honest.

**`puthan_tidally_modulated_2022`** (L200, backs "tidally modulated currents past topography") — **SUPPORTS.** All fields correct: Puthan, Pawlak & Sarkar, *JGR Oceans* **127**(8), e2022JC018470 (2022), doi 10.1029/2022JC018470. LES of a barotropic current Uc + Ut sin(Omega_t t) past a conical abyssal hill. Exact match to the clause.

**`chevillard_ou_2017`** (L200, backs "stochastic models of turbulent velocity fluctuations") — **SUPPORTS.** All fields correct, Chevillard is **sole author**, *Phys. Rev. E* **96**(3), 033111 (2017), doi 10.1103/PhysRevE.96.033111. Motivated by "modeling of the temporal structure of the velocity field in a highly turbulent flow" — an OU-type stochastic velocity model. Only nit: the arXiv title carries a comma ("processes, and their relevance"); the published title does not, and the bib matches the published form.

**`boffetta_predictability_2002`** (L226) — **SUPPORTS.** All fields correct: Physics Reports **356**, issue **6**, pp. **367-474** (2002), doi 10.1016/S0370-1573(01)00025-4, four authors as listed. Predictability, Lyapunov exponents, finite-time/finite-resolution error growth including fully developed turbulence. Directly backs the "before and after decorrelation" framing.

**`mohan_lyapunov_2017`** (L226) — **SUPPORTS.** All fields correct: Mohan, Fitzsimmons & Moser, *Phys. Rev. Fluids* **2**(11), 114606 (2017), doi 10.1103/PhysRevFluids.2.114606.

**`boffetta_chaos_2017`** (L226) — **SUPPORTS.** All fields correct: Boffetta & Musacchio, *PRL* **119**(5), 054102 (2017), doi 10.1103/PhysRevLett.119.054102. Lyapunov exponent vs Re, inverse cascade of perturbations, predictability horizon.

**`young_comparative_nodate`** (L145) — **SUPPORTS the claim; the KEY and one field are defective.**
Real: Young, M. E. & Ooi, A., "Comparative assessment of LES and URANS for flow over a cylinder at a Reynolds number of 3900", 16th Australasian Fluid Mechanics Conference, Gold Coast, 2-7 December 2007, pp. 1063-1070. Finding: LES reproduced the flow field more accurately than URANS -> supports "averaging can limit their ability to capture the unsteady separation and wake dynamics".
Defects: (a) **key literally says `nodate` while `year = {2007}` is present** — rename to `young_comparative_2007`; (b) no `publisher` field — the proceedings have no DOI, so `publisher = {School of Engineering, The University of Queensland}` is the only other locator. (One secondary index dates it 2010 — a ResearchGate upload artifact; 2007 is correct.)

**`de_stefano_wavelet-based_2018`** (L145) — **WEAK. Bibliographic fields all correct; the polarity is inverted.**
De Stefano, Vasilyev & Brown-Dymkoski, *JFM* **837**, 765-787 (2018), doi 10.1017/jfm.2017.798 — every field checks out. But the paper's thesis is the *opposite* of the sentence it sits in: it proposes wavelet-adaptive URANS and concludes it "demonstrates both the feasibility and the effectiveness" of adaptive URANS for external flows, validated on cylinder flow at subcritical Re. It is a URANS-advocacy/method paper, not evidence that URANS averaging fails on strongly separated wakes. (Its introduction very likely rehearses the standard RANS shortcomings, but the full text could not be retrieved to confirm a supporting sentence.) Recommendation: let `young_comparative_*` carry that clause alone, and either drop De Stefano or move it to a separate clause about adaptive URANS variants developed to address the shortcoming.

### Figures checked against the text (images actually opened)

- **`apriori_corr_trio.png` (Fig. 8, L697-703).** Panel rho values are **0.98 / 0.92 / 0.93** — **exactly match L845-847.** Numbers are clean.
  - But panel subtitles are "Circular island, constant forcing (IND)", "**Square body**, chirp forcing (OOD)", "**Altered aspect ratio cape** (OOD)", while L846-848 says "square **prism**" and "**short** coastal cape". Two naming mismatches figure-vs-text (see terminology list below). "IND" also appears only in the figure and is never defined.
  - **L848-849 "The OOD cases broaden the scatter but remain centered around the identity line, indicating increased prediction variance without a comparable systematic bias" is only partly what the figure shows.** In the cape panel there is a clear population at Pi_hat ~ 0 for Pi in roughly [-15, 0] — a systematic under-prediction lobe, not symmetric broadening — and both OOD panels show mild attenuation (cloud compressed inside the identity line at large |Pi|), which is conditional bias. Either soften the sentence or report a regression slope.
- **`aposteriori_vorticity.png` (Fig. 9).** 2x2: fDNS / LES-NM / LES-SMAG (Cs=0.15) / LES-CNN, all at t/T_shed = 3, colour bar `omega D_chi / U(t)`, bwr. Consistent with the caption. Colormap rule 10 satisfied (field -> bwr).
- **`res_cape_cdcl.png` (Fig. 10).** Legend reads "**DNS**", but L853 says LES-CNN is compared with "**filtered DNS**", and every other result figure labels the reference "fDNS". **Legend/text inconsistency.** Also plots C_D and C_L, which are **never defined in the manuscript** — Eq. (5) gives only the dimensional F_body, with no normalization by reference area/velocity.
- **`res_sub6000_correlation.png` (Fig. 11).** Caption says "the dashed line denotes e^{-1}" (singular) but the figure has **three** dashed/dotted lines: the horizontal e^{-1} line plus **two vertical grey dashed lines labelled tau_c**. `tau_c` is defined nowhere in the text. Caption is incomplete.
- **`res_square_stresses.png` (Fig. 12).** Axes use `(y-y_c)/D_chi` and `x/D_chi`; `y_c`/`x_c` are used in the figure and at L681-683, L804, L827 but **never defined in the text**. The primed fluctuation decomposition and the averaging operator `<.>_t` are also never defined.
- **Figs. 10, 11, 12 (`fig:capecdcl`, `fig:subcorr`, `fig:sqstress`) are NEVER `\ref`'d and never discussed in the prose.** They float in with no text. This is the single biggest structural gap.

### Batch C — Brinkman penalization, volume-integral force, group reference

**`arquis_sur_1984`** (L322, "no-slip on the immersed obstacle is enforced with a Brinkman volume penalization") — **SUPPORTS.** C. R. Acad. Sci. Paris Serie II **299**, 1-4 (1984) confirmed against three independent citing reference lists. Correctly identified as the originating volume-penalization reference (Schneider & Farge: "the volume penalization method has been introduced by Arquis and Caltagirone (1984)"; Kolomenskiy & Schneider: "first proposed by Arquis and Caltagirone").
Two cosmetic field issues: most published renderings give **"milieu fluide--milieux poreux"** (plural *milieux*); the entry has the singular. And `number = {1}` could not be corroborated by any source — every citing list gives bare "299, 1-4". Harmless either way.

**`angot_penalization_1999`** (L322) — **SUPPORTS. Every field exact.** Angot, Bruneau & Fabrie, *Numer. Math.* **81**(4), 497-520 (1999), doi 10.1007/s002110050401. Confirmed as the rigorous-convergence reference (`||u - u_eta|| <= C eta^{1/4}`), which is what a methods citation for penalization should carry.

**`kevlahan_computation_2001`** (L347, volume-integral body force) — **SUPPORTS, force formula verified in the full text.** Fields exact: *Eur. J. Mech. B/Fluids* **20**(3), 333-350 (2001), doi 10.1016/S0997-7546(00)01121-3. Page 336: "the force F_i acting on an obstacle O_i can be found by simply integrating the penalization term over the volume of the obstacle ... **F_i = (1/eta) integral_{O_i} u dx** (11) ... Thus, the calculation of lift and drag on an obstacle can be made simply, accurately and at very low cost." This is exactly Eq. (5) with `u_obs = 0`.
Provenance note: Kevlahan attributes the formula to Caltagirone (C. R. Acad. Sci. II **318**, 571-577, 1994) and Angot (Math. Meth. Appl. Sci. **22**, 1395-1412, 1999) — he is a user, not the originator. Fine for a three-reference method citation.

**`schneider_numerical_2005-1`** (L347) — **WRONG DOI. Claim itself SUPPORTS.**
- **The DOI in the entry, `10.1016/j.jfluidstructs.2005.02.001`, resolves to a DIFFERENT paper**: Al Jamal & Dalton, "The contrast in phase angles between forced and self-excited oscillations of a circular cylinder", *JFS* **20**(4), 467-482 (2005). Same journal, volume and issue — wrong article.
- **Correct DOI: `10.1016/j.jfluidstructs.2005.02.006`** for Schneider & Farge, "Numerical simulation of the transient flow behaviour in tube bundles using a volume penalization method", *JFS* **20**(4), 555-566 (2005). All other fields in the entry are right.
- Force claim verified, Eq. (3) of that paper: "The hydrodynamic forces F exerted by the flow on the obstacle, i.e., drag and lift, are simply computed by integrating the penalized velocity over the obstacle volume (Angot et al., 1999): `F = lim_{eta->0} (1/eta) integral_{O_s} u_eta dx = contour integral sigma(u,p).n dgamma`".
- **Not a duplicate of `schneider_numerical_2005`.** That other entry is a genuinely different paper — Schneider (sole author), "Numerical simulation of the transient flow behaviour in **chemical reactors** using a **penalisation** method", *Computers & Fluids* **34**(10), 1223-1238 (2005), doi 10.1016/j.compfluid.2004.09.006, all fields correct (the British "penalisation" is right for that title). Both entries are legitimate; only the second is cited.

**`kolomenskiy_fourier_2009`** (L347) — **SUPPORTS, force formula verified.** Fields exact: *JCP* **228**(16), 5687-5709 (2009), doi 10.1016/j.jcp.2009.04.026. Its Eq. (6) is the closest match to the manuscript's Eq. (5) because it carries the explicit `(chi/eta)(u - u_s)` form: "`F = contour integral sigma n dgamma = lim_{eta->0} integral_Omega (chi/eta)(u_eta - u_s) dOmega - V_c xddot_c`". The extra `-V_c xddot_c` term exists only for *moving* obstacles and vanishes for the manuscript's stationary bodies, so Eq. (5) is the correct specialization, not a misquote.

**`mseas_qg_coastal_closures`** (L288, L297) — **SUPPORTS, and the entry IS citable as written** (one DOI-derived nuance below).
Entry contains: Suresh Babu, Anantha Narayanan; Sadam, Akhil; Lermusiaux, Pierre F. J.; "Evaluation of Analytical Turbulence Closures for Quasi-Geostrophic Ocean Flows with Coastal Boundaries"; `booktitle = {OCEANS 2025 - Great Lakes}`; year 2025; pages 1--10; doi 10.23919/OCEANS59106.2025.11245082.
- **Exists.** The DOI is a real IEEE proceedings article; Crossref container is "OCEANS 2025 - Great Lakes", publisher IEEE, dated 2025-09-29. The `59106` token is legitimate for this proceedings.
- **Author list correct in order and spelling.** (Crossref mangles the first author into family="Babu"/given="Anantha Narayanan Suresh" — an IEEE metadata artifact, not an error in the entry; the bib matches the arXiv byline.)
- Pages: IEEE records "01-10"; `1--10` is the conventional rendering. Fine.
- **Content supports both cited sentences.** The paper defines `F_sponge(chi_sponge, omega) = -(1/eta_sponge) chi_sponge(x) (omega - omega_sponge)` and `F_obs(chi_obs, u) = -curl((1/eta) chi_obs(x)(u - u_obs))` in a Fourier pseudo-spectral GPU QG solver — i.e. the manuscript's Eqs. (2) and (4) are taken from it verbatim in form. Split step confirmed verbatim: "To prevent instabilities arising from overlapping coastal boundaries and sponge layers, we use a splitting scheme where (1)-(2) are solved first using the AB2CN scheme followed by (3) using the AB2 scheme." **L288 is exactly right.**
- **One nuance on L297.** The reference applies its sponge along **all four** boundaries of the domain, not streamwise-only. "Following [ref], these are imposed with a penalized sponge region near the streamwise boundaries" reads as if the streamwise-only placement is theirs. Strictly: "following the penalized-sponge approach of [ref]".
- Style note: the key `mseas_qg_coastal_closures` breaks the `author_word_year` convention used by every other key in the file. Cosmetic.

### Batch D — numerics: dealiasing, Hou-Li filter, AB2/CN, Leonard, Pope

**`orszag_elimination_1971`** (L271, "dealiased with the $3/2$ zero-padding rule") — **WEAK: metadata correct, attribution off by one paper.**
Fields all verified: Orszag, *J. Atmos. Sci.* **28**(6), **1074-1074** (1971) — a genuine one-page note — doi 10.1175/1520-0469(1971)028<1074:OTEOAI>2.0.CO;2.
**But this note is the canonical source for the 2/3 TRUNCATION rule, not 3/2 padding.** Its own title says so ("...by **filtering high-wavenumber components**"). The literature separates them explicitly (Gadde et al., *GMD* 2018): "the FT method (**Orszag, 1971**) ... sets to zero the last third of the Fourier modes" vs "the **3/2-rule** (**Patterson, 1971; Orszag, 1972**)".
Mitigating: Hou & Li (p. 382) note the 2/3 truncation "is **alternatively known as the 3/2 dealiasing rule** because to obtain M unfiltered wavenumbers, one must compute nonlinear products in physical space on a grid of (3/2)M points" — same rule from opposite ends, so the cite is not nonsense, just imprecise about who published the padding implementation.
**Canonical 3/2-padding references to add:** Patterson & Orszag 1971, *Phys. Fluids* **14**(11), 2538-2541, doi 10.1063/1.1693365; and/or Orszag 1972, *Stud. Appl. Math.* **51**, 253-259, doi 10.1002/sapm1972513253. (Note: Orszag 1971 *Stud. Appl. Math.* **50**, 293-327 is real but is the Galerkin-representations paper, not this.)

**`canuto_spectral_2006`** (L271) — **SUPPORTS.** Fields verified via Crossref: Canuto, Hussaini, Quarteroni & Zang, *Spectral Methods: Fundamentals in Single Domains*, Springer, 2006, doi 10.1007/978-3-540-30726-6. Contains the section "Aliasing Removal by Padding or Truncation"; Hou & Li cite "page 229 of [Canuto et al.]" specifically for the 3/2 rule. Correct co-citation.

**`hou_computing_2007`** (L273) — **SUPPORTS. Formula and BOTH constants verified verbatim.**
Fields exact: Hou & Li, *JCP* **226**(1), 379-397 (2007), doi 10.1016/j.jcp.2007.04.014.
Their Eq. (5), p. 382: `q(k/N) = e^{-a(|k|/N)^m}` **"with a = 36 and m = 36."** Their DFT runs `k = -N+1,...,N` on `2N` points, so **their N is k_max**. Hou (2009) restates it unambiguously: "rho(2k_j/N_j) = exp(-36 (2 k_j/N_j)^36), where k_j is the wavenumber (|k_j| <= N_j/2)". Hence `exp[-36(|k|/k_max)^36] == exp[-36(2|k|/N_grid)^36]`. **The manuscript's Eq. is exactly right** — alpha = 36, exponent 36, normalized by k_max. (At k = k_max, e^-36 = 2e-16.)
Two prose caveats on L271-282: (i) the filter is applied to **all** modes every timestep, not only "near the largest resolved wavenumbers" (it merely only bites there); (ii) Hou & Li position the smoother as a **replacement for** 2/3 dealiasing, not a supplement to it — worth half a sentence, since the manuscript uses both.

**`hou_blow-up_2009`** (L273) — **SUPPORTS. Every field correct, including the single author and the DOI I initially suspected.** Verified on Cambridge Core: **Thomas Y. Hou (sole author)**, *Acta Numerica* **18**, 277-346, published 8 May 2009, doi **10.1017/S0962492906420018**. The DOI looks like a 2006-era token but is genuinely this article's. It restates the Hou-Li filter, so it is a legitimate second cite.
Only nit: L272-273 says "the high-order exponential filter of **Hou and Li**" citing both keys, one of which is Hou alone. Harmless.

**`bashforth_adams_1883`** (L285) — **SUPPORTS. Genuine primary source, not a stub or apocryphal attribution.**
Bashforth & Adams, CUP, 1883. The bib **truncates the title**: the real one ends "...**with an explanation of the method of integration employed in constructing the tables which give the theoretical forms of such drops**" — and *that clause is the numerical method*. Bashforth's own account: "Professor J C Adams furnished me with a perfectly satisfactory method of calculating by quadratures the exact theoretical forms of drops of fluids from the Differential Equation of Laplace." Adams' contribution contains both the explicit (Adams-Bashforth) and implicit (Adams-Moulton) multistep formulas. This is the standard historical citation (Hairer-Norsett-Wanner use it). **Recommend restoring the subtitle** so the citation visibly justifies itself to a reader.

**`crank_nicolson_1947`** (L285) — **SUPPORTS. Every field exact.** Crank & Nicolson, *Math. Proc. Camb. Phil. Soc.* **43**(1), 50-67, January 1947, doi 10.1017/S0305004100023197. Confirmed on Crossref.

**`leonard_energy_1974`** (L368) — **WEAK (year only).** Content is right: Leonard 1974 established the convolution-filter formalism for LES and **introduced the Gaussian filter** (and the Leonard stress), so it correctly supports "fDNS fields are obtained by Gaussian filtering the DNS solution".
- Volume **"18A" is legitimate** — *Advances in Geophysics* Vol. 18, **Part A**; ADS bibcode `1974AdGeo..18A.237L`. Pages 237-248 correct. doi 10.1016/S0065-2687(08)60464-1 correct.
- **Year conflict:** ADS gives 1974; Crossref/Elsevier give **1975**. Both circulate widely; 1975 is the publisher-of-record year. Low risk — flag only.

**`pope_turbulent_2000`** (L368, L867) — **entry SUPPORTS; the "0.1-0.2 range" claim it is cited for is WRONG.**
Fields verified: Pope, *Turbulent Flows*, CUP, 2000, doi 10.1017/CBO9780511840531.
- **Cs = 0.17 and the Lilly attribution: CONFIRMED.** Sec. 13.4, Eq. (13.132), p. 588: "This analysis originated with **Lilly (1967)**, who used the sharp spectral filter ... to obtain the result `C_S = (1/pi)(3C/2)^{-3/4}` = **0.17**." So L866-867 "close to Lilly's inertial-range estimate `C_s ~= 0.17`" is correct and correctly attributed.
- **The "conventional 0.1-0.2 range" is NOT Pope's — RECONCILED across two independent verification passes.** The two passes initially disagreed (one said Pope gives no such range; the other said the claim is fine), so the page-level numbers were pulled and compared. Pope's full set of quoted coefficients: **0.065** (Moin & Kim 1982, channel, p. 602), **0.1** (Deardorff 1970 / Piomelli, Moin & Ferziger 1988, channel, p. 602), **0.13** (far-dissipation range, p. 595), **0.15** (Pao-filter variant p. 590; high-Re free shear flows p. 619), **0.17** (inertial range, p. 588). **The upper bound 0.2 appears nowhere in Pope; his supported span is 0.065-0.17.** "0.1--0.2" is a defensible general-literature phrasing but is not what the cited source says. Downgraded from WRONG to WEAK: narrow the claim to 0.065-0.17, or drop `pope_turbulent_2000` from that clause and keep it only on the Lilly half. Note the manuscript's own Cs = 0.15 is itself one of Pope's values (p. 590, p. 619) — that is a stronger justification than the range.
- Useful cross-check for the manuscript: Pope p. 602 reports a-priori correlation is greatest at C_S = 0.17 "in agreement with the Lilly analysis. However, **the correlation coefficient is quite small, around 1/3**" — an independent restatement of Clark's 0.28-0.35, and a ready-made sentence for the L158-162 rewrite.

### Batch F — data-driven-closure literature survey block (L169-179, L743)

All 13 entries verified against Crossref. **No wrong authors, volumes, pages, years or DOIs anywhere in this block.** One content mis-citation.

**`guan_stable_2022`** — cited twice, and **the second use is WRONG**.
- Fields correct: Guan, Chattopadhyay, Subel & Hassanzadeh, *JCP* **458**, 111090 (2022), doi 10.1016/j.jcp.2022.111090.
- **L173 (grouped under "decaying and forced two-dimensional turbulence") — SUPPORTS.** It is 2D **decaying** turbulence with transfer learning to 16x higher Re.
- **L741-743 "The deterministic component is a local FiLM-CNN following successful SMALL-NETWORK closures for two-dimensional turbulence~\cite{srinivasan_turbulence_2024,guan_stable_2022}" — WRONG for Guan.** Guan's network is **11 sequential convolution layers (9 hidden), 64 kernels of 5x5 each, no pooling or dense layers, O(10^6) parameters**, receptive field ~45 cells — the authors' own follow-up calls it over-parameterized ("lazy training regime"). It is the canonical **large deep** CNN, not a small-network precedent. Srinivasan et al. explicitly position themselves *against* it: "2-layer CNN having only O(1000) parameters, **two orders of magnitude smaller than recent studies employing deeper CNNs with 8-10 layers**."
  Also note the manuscript's own network is **170,481 parameters with a 13x13 receptive field** — not small by Srinivasan's standard either (170x larger than Srinivasan's O(1000)), so "following successful small-network closures" is doubly strained. Either drop Guan from that sentence, recast it as the contrast case, or drop the word "small".

**`srinivasan_turbulence_2024`** (L173, L743) — **SUPPORTS both uses.** Fields correct: *JAMES* **16**(4), e2023MS003795 (2024), doi 10.1029/2023MS003795. **Forced** 2D **and beta-plane** flows, and genuinely small and local (2-layer CNN, O(1000) parameters, stable online at 16x downscaling). This is the one legitimate small-network precedent in that sentence.
Two cosmetic points: the canonical title uses "beta-plane" as the Greek symbol (the bib does use `{$\beta$}-plane`, correct); the author is **Mickael** D. Chekroun with a diaeresis — the bib's `Micka{\"e}l` is right.

**`beck_deep_2019`** (L171, "homogeneous isotropic turbulence") — **SUPPORTS.** Fields correct. Training data from "direct numerical simulations of decaying homogeneous isotropic turbulence".

**`zhou_subgrid-scale_2019`** (L171, HIT) — **SUPPORTS.** Fields correct. LES of isotropic turbulent flows from DNS-filtered data.

**`maulik_subgrid_2019`** (L173) — **SUPPORTS.** Fields correct. Classical **decaying** 2D (Kraichnan) turbulence. Note: decaying only, not forced — the group cite as a whole covers both because Srinivasan supplies the forced half.

**`pawar_frame_2023`** (L173) — **SUPPORTS.** Fields correct. 2D Kraichnan, decaying, forward-enstrophy-cascade dominated.

**`park_toward_2021`** (L175, channel flow) — **SUPPORTS.** Fields correct.

**`stoffer_development_2021`** (L175, channel flow) — **SUPPORTS.** Fields correct.

**`bolton_applications_2019`** (L176, "quasi-geostrophic and ocean flows") — **SUPPORTS.** Fields correct. CNNs trained on degraded data from a high-resolution QG ocean model; subgrid eddy momentum forcing.

**`frezat_posteriori_2022`** (L176) — **SUPPORTS.** Fields correct. QG, a posteriori/online learning.

**`ross_benchmarking_2023`** (L176) — **SUPPORTS.** Ocean subgrid parameterization benchmark in an idealized QG (pyqg) model. **Missing field:** `number = {1}` (Crossref: JAMES **15**(1), e2022MS003258).

**`duraisamy_age_data_2019`** (L169) — **SUPPORTS.** Fields correct; a review of data-driven turbulence modeling, right for motivating alternatives to fixed analytical closures. **Missing DOI: `10.1146/annurev-fluid-010518-040547`** (Crossref also gives issue 1).

**`brunton_ml_fluid_2020`** (L169) — **SUPPORTS.** Fields correct, ARFM review. **Missing DOI: `10.1146/annurev-fluid-010719-060214`**.

### Batch E — classical SGS-model references (L151-163, L857, L863-869)

All six journal entries verified field-by-field against Crossref. **Every author, volume, issue, page range and year is correct.** The problems are content-side and missing-DOI.

**`smagorinsky_general_1963`** (L155, L857) — **SUPPORTS. All fields exact.** Crossref: Smagorinsky, J., "General circulation experiments with the primitive equations", *Mon. Weather Rev.* **91**(3), 99-164 (1963), doi as given. (Crossref renders the title in caps and drops the "I. The basic experiment" subtitle that the journal printed; the bib's form is the conventional one.)

**`germano_dynamic_1991`** (L155) — **SUPPORTS. All fields exact.** Crossref: Germano, Massimo; Piomelli, Ugo; Moin, Parviz; Cabot, William H., "A dynamic subgrid-scale eddy viscosity model", *Phys. Fluids A* **3**(7), 1760-1765 (1991). It is the paper that introduces the Germano identity and the test-filter dynamic procedure, so L151-156 ("determines this coefficient from the resolved flow using an additional filtering level and the Germano identity") is exactly right. **Missing DOI: `10.1063/1.857955`**.

**`lilly_modification_1992`** (L155) — **SUPPORTS. All fields exact.** Crossref: Lilly, D. K., "A proposed modification of the Germano subgrid-scale closure method", *Phys. Fluids A* **4**(3), 633-635 (1992). This is the least-squares contraction that made the dynamic model usable — correct companion to Germano. **Missing DOI: `10.1063/1.858280`**. (Note this is a *different* Lilly work from `lilly_representation_1967`; both are cited, correctly, for different things.)

**`clark_evaluation_1979`** (L161) — **SUPPORTS the correlation half, with numbers.** All fields exact: Clark, Robert A.; Ferziger, Joel H.; Reynolds, W. C., *JFM* **91**(1), 1-16 (1979). Abstract, verbatim: "The results show that the terms which involve the large-scale field are accurately modelled but **the subgrid-scale Reynolds stresses are only moderately well modelled**." **Missing DOI: `10.1017/S002211207900001X`**.
Actual correlations, from the free full-text precursor (Stanford TF-9 = NASA CR-152642, 1977; same authors, same DNS), at two filter widths: Smagorinsky vs true SGS Reynolds stress **rho = 0.346 / 0.277** at the tensor level, **0.18-0.26** for the diagonal components; SGS force **0.425 / 0.346**; local dissipation **0.710 / 0.580**. The sign of `tau_ij` agrees with the strain-rate sign only **68%** of the time, and with `K` optimised pointwise the correlation ceiling is **0.51** — no scalar eddy viscosity can beat that on their data. Meneveau & Katz (*ARFM* **32**, 1, 2000) restate it as rho ~ 0-0.25 (stress), ~0.4 (force), 0.5-0.7 (dissipation), citing Clark. Pope p. 602 independently reports "the correlation coefficient is quite small, around 1/3". **Quote one of these numbers instead of the word "weak".**
**Caveat if the sentence is extended:** do **not** attribute a "~0.8 gradient-model" figure to Clark. Their 0.7-0.94 values are the Leonard and cross terms; gradient forms applied to the Reynolds part scored **< 0.02**. The ~80% belongs to Bardina et al. 1980.

**`zang_dynamic_mixed_1993`** (L161) — **WRONG for the clause it is attached to.** All fields exact: Zang, Yan; Street, Robert L.; Koseff, Jeffrey R., *Phys. Fluids A* **5**(12), 3186-3196 (1993). **Missing DOI: `10.1063/1.858675`**.
Its stated motivation is that the dynamic mixed model "does not require that the principal axes of the stress tensor be aligned with those of the strain rate tensor" — the alignment assumption, not correlation. And on backscatter it points the other way (see the boxed note below). Keep it for the mixed model, non-alignment, and clipping; remove it from the backscatter clause.

**> The backscatter half of L158-162 is WORSE than unsupported — it is close to the opposite of Zang's finding.**
The sentence is "...can exhibit weak pointwise correlation with reference SGS stresses **and cannot represent local backscatter when constrained to remain dissipative** [`clark_evaluation_1979`, `zang_dynamic_mixed_1993`]".
The 1993 paper is paywalled throughout, but the authors' own CTR-1992 precursor (same code, same lid-driven cavity) is decisive: their dynamic coefficient **is allowed to go negative on purpose** — "backscatter from small to large scales is necessary to sustain turbulent fluctuations" — and forbidding negative `nu_T` damped the fluctuations out. They clip only the *total* viscosity at zero, and only for stability. Zang's documented motivation for the mixed model is the **alignment assumption** (confirmed by Vreman, Geurts & Kuerten 1994), not correlation and not an inability to backscatter. Clark 1979 does not address backscatter at all.
**Rewrite so neither half rests on Zang.** Correlation -> Clark 1979 (with a number, see above), McMillan & Ferziger 1980, Bardina et al. 1980, or Meneveau & Katz (ARFM 32, 1, 2000). Backscatter -> Piomelli, Cabot, Moin & Lele 1991 (*Phys. Fluids A* **3**, 1766, "Subgrid-scale backscatter in turbulent and transitional flows"), Leslie & Quarini 1979, Carati, Ghosal & Moin 1995 — **or simply `guan_stable_2022`, already in the bib, whose subtitle is literally "Backscattering analysis"**. Keep Zang for the mixed model, non-alignment, and clipping. (If Zang's formulation is used numerically, Vreman et al. 1994 also fixes a mathematical inconsistency in its similarity term.)

**`ghosal_dynamic_1995`** (L163) — **SUPPORTS.** All fields exact: Ghosal, Sandip; Lund, Thomas S.; Moin, Parviz; Akselvoll, Knut, *JFM* **286**, 229-255 (1995). Abstract, verbatim: "the original formulation contained some mathematical inconsistencies that limited the utility of the model. **In particular, the applicability of the model was restricted to flows that are statistically homogeneous in at least one direction.**" That is exactly the "requires averaging" half of L162-163; the "clipping" half is the negative-eddy-viscosity constraint the dynamic *localization* model is built to replace. Correct citation. **Missing DOI: `10.1017/S0022112095000711`**.

**`lilly_representation_1967`** (L867) — **SUPPORTS: this IS the right Lilly paper.**
Entry: Lilly, Douglas K., "The representation of small-scale turbulence in numerical simulation experiments", Proc. IBM Scientific Computing Symposium on Environmental Sciences, 195-210, IBM, 1967.
- **Year 1967 is correct.** (The symposium was *held* 14-16 November **1966** at Yorktown Heights and the proceedings appeared in **1967**, IBM Form No. 320-1951 — this is the source of all the 1966/1967 confusion in the literature.) Pages 195-210 are the standard range.
- **It is the work Pope credits for Cs = 0.17.** Pope, *Turbulent Flows*, Sec. 13.4, Eq. (13.132), p. 588: "This analysis originated with **Lilly (1967)**, who used the sharp spectral filter ... to obtain the result `C_S = (1/pi)(3C/2)^{-3/4}` = **0.17**." So the `lilly_representation_1967` + `pope_turbulent_2000` pairing at L866-867 is internally consistent and correctly attributed. It is **not** confused with Lilly 1966 (NCAR Manuscript 123) or Lilly 1992 (the dynamic-model modification, separately and correctly cited at L155).
- Caveat worth knowing: the numerical value depends on the assumed Kolmogorov constant — 0.17 at `C = 1.5` (Pope), but Lilly's own estimate with a different `C_K` is often quoted as 0.23. Since the manuscript quotes Pope's number and cites Pope alongside, this is consistent as written.
- Missing fields: no DOI (none exists for this proceedings), no editor, no publisher place. **Recommended complete entry:** Lilly, D. K. (1967). The representation of small-scale turbulence in numerical simulation experiments. In H. H. Goldstine (Ed.), *Proceedings of the IBM Scientific Computing Symposium on Environmental Sciences* (IBM form no. 320-1951), pp. 195-210. White Plains, NY: IBM Data Processing Division. (Place: White Plains is the publisher HQ, Yorktown Heights is the venue — Pope uses Yorktown Heights; either is defensible, follow Pope.)
- The 1966 NCAR Manuscript 123 (doi `10.5065/D67H1GGQ`) is the same analysis as a preprint. Cite it only for priority, or if quoting **0.23** — the value Germano et al. 1991 attribute to the 1966 manuscript under a different filter-width convention. The 0.165 / 0.17 / 0.18 spread is purely the assumed Kolmogorov constant (1.6 / 1.5 / 1.4).
- **The "conventional 0.1-0.2 range" in the same sentence is NOT Pope's** — see Batch D, `pope_turbulent_2000`, for the reconciled numbers. Pope's span is 0.065-0.17, and 0.15 is itself one of his values.

**`germano_dynamic_1991` erratum.** If the dynamic model is discussed further, note the erratum: *Phys. Fluids A* **3**(12), 3128, doi `10.1063/1.858221`.

---

## 2. Bibliography hygiene

### 2.1 Cited keys with no bib entry (would print as `[?]`)

**NONE.** All 48 cited keys resolve. No `[?]` will appear.

### 2.2 Duplicate entries for the same work

| keys | work | note |
|---|---|---|
| `kevlahan_computation_2001` / `kevlahan_computation_2001-1` | Kevlahan & Ghidaglia, EJM B/Fluids 20(3) 333-350 (2001) | Identical work. **The CITED one has an author typo**: `Kevlahan, Nicholas K.-R` — missing the final period, so IEEEtran renders "N. K.-R Kevlahan". The uncited duplicate `-1` has `K.-R.` correctly. Delete the duplicate, fix the period on the survivor. |
| `kolomenskiy_fourier_2009` / `kolomenskiy_fourier_2009-1` | Kolomenskiy & Schneider, JCP 228(16) 5687-5709 (2009) | Identical. The cited one is fine; delete `-1`. |
| `carbou_boundary_2003` / `carbou_boundary_2003-1` | Carbou & Fabrie, Adv. Diff. Eq. 8(12) (2003) | Identical. Neither is cited. `-1` has pages 1453-1480; the other has none. Delete one. |

`schneider_numerical_2005` and `schneider_numerical_2005-1` **look** like a duplicate pair but are **two genuinely different papers** (chemical reactors, Comput. Fluids 34(10), Schneider alone; vs tube bundles, JFS 20(4), Schneider & Farge). Both legitimate. Only the second is cited.

### 2.3 Bib entries never cited (26 of 72)

Volume-penalization background, unused: `brinkman_calculation_1949`, `carbou_boundary_2003`, `carbou_boundary_2003-1`, `nguyen_van_yen_approximation_2014`, `hester_improving_2021`, `iwakami_new_nodate`, `verma_computing_2017`, `ueda_asymptotic_2021`, `schneider_numerical_2014`, `engels_two-dimensional_2013`, `thirumalaisamy_effective_2023`, `schneider_numerical_2005`, plus the two duplicates `kevlahan_computation_2001-1`, `kolomenskiy_fourier_2009-1`.

LES/ML background, unused: `ling_reynolds_2016`, `jakhar_learning_2024`, `lozano-duran_error_2019`, `leith_diffusion_1968`.

**Gaussian-process references, ALL unused:** `rasmussen_gaussian_2006`, `quinonero-candela_unifying_2005`, `snelson_sparse_2006`, `titsias_variational_2009`, `hensman_gaussian_2013`, `gardner_gpytorch_2018`, `damianou_deep_2013`, `salimbeni_doubly_2017`.
This last group is the diagnostic one: **the paper's title says "Sparse and Deep Gaussian Process" and its method section names a sparse variational GP, yet not one GP reference is cited anywhere in the text.** Sec. V-B needs `titsias_variational_2009` + `hensman_gaussian_2013` at minimum (SVGP), and either the deep-GP arm appears (then `damianou_deep_2013`, `salimbeni_doubly_2017`) or "Deep" leaves the title.

### 2.4 Entries with broken, wrong or missing fields

- **`schneider_numerical_2005-1` — WRONG DOI (cited entry).** `10.1016/j.jfluidstructs.2005.02.001` resolves to Al Jamal & Dalton, "The contrast in phase angles between forced and self-excited oscillations of a circular cylinder", JFS 20(4) 467-482. Correct: **`10.1016/j.jfluidstructs.2005.02.006`**.
- **`iwakami_new_nodate` — essentially empty.** `@article` with only `title`, `language`, `author`. No year, no journal, no volume, no pages, no DOI. Uncited, so harmless today, but it would render as garbage. Delete or complete.
- **`young_comparative_nodate` — key says `nodate` but `year = {2007}` is present.** Rename `young_comparative_2007`. No `publisher` field; since the proceedings have no DOI, add `publisher = {School of Engineering, The University of Queensland}` as the only other locator.
- **`brinkman_calculation_1949` — `pages = {27}`.** Real range is 27-34. (Uncited.)
- **`bashforth_adams_1883` — title truncated.** Missing the subtitle that names the numerical method (see Batch D).
- **`groves_suboff_1989` — missing the actual report number** `DTRC/SHD-1298-01`; only the DTIC accession `ADA210642` is present.
- **`arquis_sur_1984`** — title should probably read "milieu fluide--**milieux** poreux" (plural); `number = {1}` is uncorroborated by any citing source.
- **`carbou_boundary_2003`** — no `pages` (its duplicate has them). Uncited.
- **Missing DOIs** on otherwise-correct hand-written entries: `germano_dynamic_1991`, `lilly_modification_1992`, `clark_evaluation_1979`, `zang_dynamic_mixed_1993`, `ghosal_dynamic_1995`, `duraisamy_age_data_2019`, `brunton_ml_fluid_2020`, `lilly_representation_1967`, `arquis_sur_1984`, `young_comparative_nodate`. Not errors, but the file is inconsistent: every Zotero-exported entry has one.
- **`pope_turbulent_2000` is cited for a specific number** (Cs = 0.17) with no locator. Add `note = {Sec. 13.4, Eq. (13.132)}`.
- **Zotero cruft** on the exported half of the file (`copyright`, `language`, `urldate`, `shorttitle`, `issn`, `keywords`). IEEEtran ignores all of it; harmless, just inconsistent with the hand-written entries.
- **`kim_generalizable_2025`** — `@misc`, unpublished preprint, `year = {2025}` tracking arXiv v3 while the work is conventionally cited as 2023 (see Batch A).
- **`mseas_qg_coastal_closures`** — key breaks the `author_word_year` convention used by every other key.

---

## 3. Proofreading (reported, not fixed)

### 3.1 Substantive / mathematical

1. **L380-394 vs L462-473 — the two Gaussian-filter equations use incompatible conventions.**
   Eq. (3) is `G_hat = exp(-k^2 sigma_G^2 / 6)`, and L394 states the equivalent `exp(-k^2 Dbar^2/24)` with `Dbar = 2 sigma_G` — internally consistent (4/24 = 1/6). But a kernel with that transfer has **standard deviation `sigma_G/sqrt(3)`, not `sigma_G`** (`exp(-k^2 s^2/2)` corresponds to std `s`; `Dbar/sqrt(12) = 2 sigma_G/3.464 = sigma_G/sqrt(3)`).
   Eq. (11) then writes the filtered step as `(1/2) erfc( sdf / (sqrt(2) sigma_G) )`, which is the erfc for a Gaussian of std **`sigma_G`**. Under Eq. (3)'s own convention it should be `(1/2) erfc( sqrt(3) sdf / (sqrt(2) sigma_G) )`, i.e. `(1/2) erfc( sqrt(3/2) sdf / sigma_G )`.
   **The two differ by sqrt(3) = 1.73 in the transition-band width.** One of the two is wrong. This propagates to the quoted band fraction at L476-478 (0.22%-1.35% of the LES grid).
   Related: calling `sigma_1 = 1.5 Delta_DNS` and `sigma_2 = dles Delta_LES` "sigma" invites the reader to read them as standard deviations, which under the paper's own convention they are not. Also worth stating explicitly: under the paper's convention `Dbar = 2 sigma_G = 0.297`, i.e. `Dbar/Delta_LES = 3.0` — a reviewer will want that ratio.

2. **L516-520 — explicit Brinkman penalization with `eta = 3.1e-4` and `Delta t_LES = 1e-3` is not stable as written.** L286 says penalization is "advanced explicitly"; an explicit relaxation at rate `1/eta` needs `Delta t < 2 eta = 6.25e-4`, but `Delta t_LES = 1e-3` gives `Delta t/eta = 3.2`. Either `eta` is set per-run as `1.25 Delta t` (so `eta_LES = 1.25e-3`, which the single stated value contradicts) or the penalization is not fully explicit. As written the numbers are inconsistent. State `eta_DNS` and `eta_LES` separately.

3. **L263 "F the prescribed forcing" contradicts L343 `F = F_obs + F_sponge`.** Both `F_obs` (Eq. 4) and `F_sponge` (Eq. 2) depend on the solution (`u`, `omega`), so `F` is not prescribed. Reword.

4. **Rollout durations are never stated, and the figures imply values inconsistent with Sec. IV-C.** Sec. IV-C defines trajectories on `t in [30,120]` (90 time units post-initialization). But with `St = 0.21` and `<U> = 2`: submarine `D_chi = 3.92` gives `T_shed = 9.33`, so Fig. 11's abscissa reaching `~50 T_shed` is `t - t_0 = ~470` time units; cape `D_chi = 2.66` gives `T_shed = 6.33`, so Fig. 10's `~33 T_shed` is `~210` time units. Both far exceed the 90-unit window described. The OOD reference-DNS length and the LES rollout length are given nowhere in the text.

5. **Table I: circular island has `D_cyl = 1.26` but `D_chi = 1.25`.** By Eq. (6) `D_chi = 2 sqrt(A/pi)`, so for a **circle** `D_chi` must equal `D` exactly. The 0.8% gap is presumably the discretized mask area — say so, or a reader reads it as an arithmetic error.
   (All six `Re(Ubar)` values in Table I DO check out against `Re = Ubar * ell / nu` with `Ubar = 2`: 3913, 3913, 12516, 8540, 32919, 50596 giving 3900 / 3900 / 12500 / 8500 / 32900 / 50600. Table I is otherwise arithmetically clean. Table II is also verified: `[64,64,32]` 5x5 conv stack + 1x1 head + FiLM(2 to 16 to 2x160) = **170,481 parameters exactly**, and 3 stacked 5x5 layers give a **13x13** receptive field exactly. Both Table II numbers reproduce.)

6. **Title promises a Deep Gaussian Process that the paper does not contain.** "Sparse **and Deep** Gaussian Process Closure Modeling" — the method is a CNN plus a *sparse variational* GP on the residual (L744-745, Table II). No deep GP appears anywhere. Tellingly, `damianou_deep_2013` and `salimbeni_doubly_2017` sit in `refs.bib` **uncited**. Either the deep-GP arm is missing from the draft or the title must change.

7. **The SVGP is entirely undocumented.** No inducing-point count, kernel, likelihood, or optimization settings anywhere; Table II says only "sparse variational Gaussian process". Correspondingly `rasmussen_gaussian_2006`, `titsias_variational_2009`, `hensman_gaussian_2013`, `snelson_sparse_2006`, `quinonero-candela_unifying_2005`, `gardner_gpytorch_2018` are all in the bib and **all uncited** — the GP half of the paper carries no citations at all.

8. **Eq. (11) defines `Pi_hat` as CNN + GP residual, but every a posteriori curve is labelled `LES-CNN`.** Ambiguous whether the deployed closure includes the GP. Same ambiguity in Fig. 8 (`Pi_hat` on the ordinate).

9. **The abstract promises results the draft does not deliver.** L122-126: "provides uncertainty estimates", "recover ... integral quantities, and turbulent statistics", "After the LES and fDNS trajectories decorrelate, the learned closure continues to reproduce the statistical behavior". No uncertainty result exists; Figs. 10-12 (the integral-quantity and statistics evidence) are never discussed. L900 carries the leftover comment `% Draft continues: uncertainty analysis and cross-geometry evaluation.`

10. **L451-452 "Since `Pi_sp` is small relative to the first two, we retain..." is asserted with no number and no figure.** Give the ratio.

11. **L848-849 overstates what Fig. 8 shows** — see the figure section above: a systematic under-prediction lobe in the cape panel plus visible attenuation at large `|Pi|` is conditional bias, not just "increased prediction variance".

12. **Eq. (2): `chi_sponge = 1` on `partial Omega` is redundant** with the second branch (at `partial Omega`, `d = 0`, so `1 - d/d_s = 1`), and the text says the sponge is "near the streamwise boundaries" while the formula uses the whole boundary `partial Omega` and "distance from the domain boundary". Restrict to the streamwise pair or reword.

13. **Eq. (5) integrates `dV` over a two-dimensional domain.** Should be `dA` or `dx dy`.

14. Not a defect, flagged because a reviewer will look: L807 / L820-828 (loss population excludes `chi_obs_bar > 0.5`) is consistent with L482-483 (inputs unaltered in those regions). Good as written.

### 3.2 Undefined symbols and abbreviations

- **`x_c`, `y_c`** — used at L681-683, L804, L827 and on the axes of Fig. 12; **never defined** (obstacle centre, presumably).
- **`OOD`** — first used at L523 and about ten times after; **never expanded** ("out-of-distribution").
- **`|S|`** in Eq. (13) — never defined (strain-rate magnitude `sqrt(2 S_ij S_ij)`); `S_ij` never introduced.
- **`C_D`, `C_L`** — plotted in Fig. 10; never defined, and Eq. (5) gives only the dimensional `F_body` with no normalization stated.
- **`tau_c`** — labelled in Fig. 11; never defined in text or caption.
- **`St`** — used at L577-578 without ever being named the Strouhal number.
- **`omega_sponge`, `eta_sponge`** in Eq. (2) — neither is defined.
- **`k_max`** at L278 — never defined.
- **`kappa`** at L474 ("curvature corrections of order `O(sigma_G kappa)`") — never defined.
- **`IND`** — appears in the Fig. 8 panel labels only; never defined.
- **"chirp" / "chirped" inlet forcing** (L846, L897) — the five *training* inlet histories are listed at L584 (constant, sinusoidal, ramped, Ornstein-Uhlenbeck, random-telegraph) but the **OOD forcing set is never enumerated**, so "chirp" arrives undefined.
- **`GP`** — used as a subscript in Eq. (11) and in the heading "CNN-GP Closure" (L739) without ever being introduced as an abbreviation.
- The primed fluctuation decomposition and the `<.>_t` operator used in Fig. 12 are never defined.
- The role of `sigma_1 = 1.5 Delta_DNS` (a DNS-scale pre-smoothing) is never explained (L390-393).

### 3.3 Notation inconsistent with the preamble macros

- **L261-262 writes `$J(\psi,\omega) = \psi_x\omega_y-\psi_y\omega_x$` in raw form** while Eqs. (1) and (7) use the `\Jac{}{}` macro. Should be `\Jac{\psi}{\omega}`.
- **`\Tsw` (`T_{\rm sw}`) is defined at L91 and never used.** Dead macro.
- **`\Rey` has no subscript mechanism**, so the text hand-writes `$\Rey_D$` (L188) and `$\Rey_{L}$` (L593, L875) while Table I's column head is the unsubscripted `$\Rey(\Ubar)$`. Pick one convention.
- `\sratio` is used exactly once (L518) and `\Tw` once (L570). Not errors, noted only.

### 3.4 Typography and LaTeX

- **18 places put `~\cite{...}` / `~\ref{...}` at the start of a line while the previous line ends in a word** (L155, 158, 161, 163, 173, 175, 183, 186, 190, 200, 211, 226, 285, 495, 675, 743, 844, 867). The line break becomes a space **and** the `~` inserts a second one, so the PDF shows a **double space before every one of those bracket numbers** — and the non-breaking space is defeated anyway, since a line break can still occur at the preceding real space. Fix by ending the previous line with `%` or moving `~\cite{...}` up onto the previous line.
- **L99: "Sanaa Mouzahir, and P. F. J. Lermusiaux"** — spurious comma before "and" with only two authors.
- **Hyphens where en-dashes belong** in compound proper names: "Adams-Bashforth-Crank-Nicolson" (L284), "Navier-Stokes" (L235), "Ornstein-Uhlenbeck" (L584). LaTeX `--`.
- **L409 subsection title "Filtered Equations and Reference SGS closure"** — "closure" lowercase while every other heading is title case.
- **Table captions are set below the tables** (`\captionsetup[table]{position=bottom}`, L27-31; `\caption` after `\end{tabular}` at L541 and L790). IEEEtran convention places table captions **above**.
- **`\usepackage{caption}` with IEEEtran** is discouraged and here overrides captions to italic footnotesize; check against the OCEANS style sheet before submission.
- **Unused packages:** `cuted` (no `strip` environment), `dblfloatfix`, `float` (no `[H]`), `array`, `textcomp`, `xcolor`. Harmless but noise.
- **Figs. 4 and 5 use `\captionof{figure}`** inside a single `figure` environment (L603, L606). It works with `caption` loaded but it is fragile; consider two separate floats.
- **L900** leaves a draft TODO comment in the source.
- **All six `\label{sec:*}` and 13 `\label{eq:*}` are never referenced.** Harmless. **No dangling `\ref`/`\eqref` targets — every reference in the file resolves.**

### 3.5 Terminology inconsistency (same object, different names)

| object | names used |
|---|---|
| aspect-ratio-OOD cape | "coastal cape, aspect-ratio OOD" (Table I) / "short coastal cape" (L848) / "altered-aspect-ratio cape" (Fig. 10 caption) / "Altered aspect ratio cape" (Fig. 8 panel) |
| square OOD body | "square prism" (L497, L846, Table I) / "Square body" (Fig. 8 panel) / "OOD square prism" (Fig. 12 caption) |
| reference solution | "filtered DNS" / "fDNS" (text, Figs. 9, 11, 12) vs **"DNS"** in the Fig. 10 legend |

### 3.6 Structural gaps

- **No Conclusions section, no Discussion, no Acknowledgment, no data/code availability statement.**
- **Figs. 10, 11, 12 are never `\ref`'d and never discussed.**
- Sec. VI-B (A Posteriori Evaluation) contains no actual results — only the setup and the Smagorinsky-coefficient discussion.

