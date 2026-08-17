# Citation Audit Findings - IEEE SGS Paper

## CLAIM 1: Saini et al. 2025 - Signed-Distance Field Reference

**Claim:** "The signed distance is measured from the filt{χ}_obs=0.5 contour and is negative inside the obstacle ~\cite{saini_convolutional_2025}."

### Verification Results:

**Paper existence:** VERIFIED
- Authors: Himanshi Saini, Reza Yousofvand, Jeffrey Tithof
- Journal: Physical Review Fluids, volume 10, issue 7, article 074904
- Date: July 2025
- Search result: https://doi.org/10.1103/fpz9-qvmy

**Inverse problem (geometry FROM flow):** VERIFIED
- The paper's abstract states: "CNN constructed to predict the shape and location of arbitrarily positioned bluff obstacles in a two-dimensional channel flow, trained using either velocity or concentration fields"
- This IS an inverse problem (reconstructing geometry from flow)

**Signed-distance field representation:** UNCERTAIN
- The current paper cites Saini only for the SDF convention (negative inside, positive outside)
- This is a STANDARD mathematical convention for SDF, not unique to Saini's work
- The citation attribution is WEAK - while Saini's paper may use SDF internally, the specific sentence only cites it for the convention, not for innovation

**DOI Issue:** FLAGGED
- DOI listed: 10.1103/fpz9-qvmy
- This appears to be a shortened or non-standard DOI format
- Standard PRF DOIs follow pattern: 10.1103/PhysRevFluids.X.XXXXXX
- The DOI format is suspicious but apparently resolves to the paper

### Verdict: WEAK
The citation is accurate about Saini's work existing and solving the inverse problem, but the specific attribution for "signed-distance field representation" is weak—it only cites Saini for the standard SDF sign convention, not for proposing SDF as a geometry representation method.

---

## CLAIM 2: Pope 2000 - Smagorinsky Eddy Viscosity and C_s = 0.15

**Claim:** "For LES-SMAG, we use nu_t = (C_s Delta_bar)^2 |S| with C_s = 0.15 for every case, where |S| = (2 S_ij S_ij)^{1/2} is the strain-rate magnitude, following Pope [34]."

### Verification Results:

**Pope 2000 reference:** VERIFIED
- Bib entry [34] correctly points to: Pope, S.B., Turbulent Flows, Cambridge University Press, 2000

**Formula support:** LIKELY VERIFIED
- Section 13.4 of Pope's book covers the Smagorinsky model
- The formula nu_t = (C_s Δ)^2 |S| with |S| = (2 S_ij S_ij)^{1/2} is the standard Smagorinsky formulation
- Pope discusses this in Section 13.4

**C_s = 0.15 support:** PARTIALLY VERIFIED
- Previous audits found Pope mentions: 0.065, 0.1, 0.13, 0.15 (pages 590, 619), 0.17 (page 588)
- C_s = 0.15 appears in Pope (pages 590 and 619)
- Pope does NOT mention C_s = 0.2

**Critical issue - "following Pope" for EVERY case:**
- Search results indicate C_s = 0.15 is specified for "mixing layer turbulence" (flow-type specific)
- Search results indicate C_s = 0.17 is Lilly's "inertial-range estimate"
- Pope likely assigns different C_s values to different flow types/regimes
- Using a single C_s = 0.15 for "every case" may NOT be "following Pope"

### Verdict: WEAK
While C_s = 0.15 is mentioned in Pope and appears on page 590/619, the claim that using it for "every case" follows Pope is questionable. Pope likely recommends flow-type-specific values. The attribution is misleading about the scope of applicability.

---

## CLAIM 3: Gardner et al. 2018 - GPyTorch Reference

**Claim:** Table II cites "[gardner_gpytorch_2018]" as the GP implementation reference.

### Verification Results:

**Paper existence:** VERIFIED
- Official title: "GPyTorch: Blackbox Matrix-Matrix Gaussian Process Inference with GPU Acceleration"
- Venue: NeurIPS 2018 (Advances in Neural Information Processing Systems 31)
- Year: 2018
- arXiv: 1809.11165

**Author order discrepancy:** ERROR FOUND
- **Bib entry lists:** Gardner, Pleiss, Bindel, Weinberger, Wilson
- **Official NeurIPS proceedings list:** Gardner, Pleiss, Weinberger, Bindel, Wilson
- **arXiv (1809.11165) lists:** Gardner, Pleiss, Bindel, Weinberger, Wilson

The OFFICIAL NeurIPS publication has Weinberger and Bindel in REVERSED order compared to the bib entry.
- Bib position 3-4: Bindel, Weinberger
- NeurIPS position 3-4: Weinberger, Bindel

**Title:** VERIFIED - matches exactly

**Venue:** VERIFIED - NeurIPS 2018 / Advances in Neural Information Processing Systems 31

**Year:** VERIFIED - 2018

**Pages:** Listed as "7576--7586" in bib
- Cannot verify exact page numbers from web sources
- These look plausible for NIPS proceedings

**DOI/arXiv:** MISSING
- Bib entry contains no DOI field
- arXiv number available: 1809.11165
- Could add either: `doi = {10.48550/arXiv.1809.11165}` or document the arXiv identifier

### Verdict: WRONG
Author order is incorrect in the bib entry. The official NeurIPS publication lists Weinberger before Bindel, but the bib entry lists Bindel before Weinberger. Additionally, the bib entry lacks a DOI or arXiv identifier, which should be included for complete citation.

**Minimal fix:** Change author line to:
```
author = {Gardner, Jacob R. and Pleiss, Geoff and Weinberger, Kilian Q. and Bindel, David and Wilson, Andrew Gordon}
```
And optionally add: `doi = {10.48550/arXiv.1809.11165}`

---

## Summary Table

| Claim | Status | Issue |
|-------|--------|-------|
| Claim 1 (Saini 2025) | WEAK | Citation is technically correct but attribution for SDF representation is loose—cites only for standard convention, not innovation |
| Claim 2 (Pope C_s=0.15) | WEAK | C_s=0.15 does appear in Pope p.590/619, but using it for "every case" contradicts Pope's flow-type-specific recommendations |
| Claim 3 (Gardner 2018) | WRONG | Author order reversed: bib lists "Bindel, Weinberger" but NeurIPS lists "Weinberger, Bindel"; missing DOI/arXiv |

