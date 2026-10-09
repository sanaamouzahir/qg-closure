# PART_L: literature shortlist for the E13 methods (read-only research)

Read `spec/COMMON.md` first (records, style). Folder tag: `L`. No laptop compute needed beyond downloads.

An existing shortlist covers pressure-based semi-implicit acoustics: `docs/papers/sound_in_L_shortlist.md` (repo root
`C:\Users\mouza\Downloads\qg-closure\Stable_implicit_ML_augmented_time_integration_scheme\docs\papers\`). Follow its
protocol exactly: every record checked against the Crossref API (`api.crossref.org/works/<DOI>`), status VERIFIED only
when every field matches; abstracts from OpenAlex / publisher / PDF first page; save only legal open copies (arXiv,
author pages, institutional repositories); never subscription copies. Do not duplicate entries already there.

## Topics (the methods E13 is testing)
1. Frozen / lagged nonlinear WENO weights inside implicit time stepping, Newton or JFNK solves; linearised WENO for
   implicit schemes; the order loss from lagged weights; recapture / defect-correction with the true residual.
2. Preconditioners for implicit advection in compressible flow: approximate factorisation / ADI (Beam–Warming,
   Briley–McDonald), LU-SGS (Yoon–Jameson), line-implicit / line Gauss–Seidel, physics-based preconditioning for JFNK
   (Knoll–Keyes review; Reisner, Mousseau, Knoll), low-Mach / all-speed preconditioning (Turkel is already listed).
3. Stopping criteria for (simplified) Newton inside implicit integrators: Hairer–Wanner IV.8 (θ-based), Shampine,
   Eisenstat–Walker forcing terms, step failure / rejection handling in multistep codes (e.g. CVODE / DASSL docs).
4. IMEX linear multistep stability when advection is explicit and acoustics implicit (Doppler / counter-flow
   instability): e.g. Durran & Blossey 2012, Giraldo et al. 2013 (HEVI/IMEX for NWP), Frank–Hundsdorfer–Verwer 1997,
   Ascher–Ruuth–Wetton 1995, Weller–Lock–Wood 2013; and IMEX stability regions with complex eigenvalues of both parts.

## Deliverable
`docs/papers/E13_shortlist.md` (+ saved PDFs in `docs/papers/`): per paper: VERIFIED status, citation, DOI, URL,
"What it does" (3–6 sentences), "Relation to our scheme" with explicit differences from: (a) frozen-at-u_n WENO weights
inside the residual G of a 4th-order implicit multistep step with chord iteration; (b) at-rest acoustic operator in L,
elimination preconditioner, relaxed weights; (c) the proposed stop rule. Also copy a short pointer into
`report/parts/PART_L.md` (list of papers per topic and the one-line "how we differ"). Log progress in LOG.md.
