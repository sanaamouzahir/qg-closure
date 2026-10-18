# CHANGELOG — scheme versions

Each merged add-on gets one entry with five parts:
- what it changes;
- why;
- the evidence: the study and its full per-case table, covering cost, stability and accuracy together;
- the date;
- Sanaa's agreement, quoted, with where it is recorded.

No entry is written without that agreement (`tools/promote_addon.md`).

## 1.0.0 — 2026-10-18 — initial package (no add-on merged)

- **What.** The base is rHEM₂(E₃) W-form in the production form of E31 ruling 35, as it stands in the production code:
  - the step is `x4_rhem2_v2.py` (11526ba5), the code of the round-1 and ceiling results, plus the attempt records of `x4_rhem2_v3.py` (f206955a), which carry no numerics change;
  - the 3-D adapter is `x4_re31_v2/v3.py`.
  - Every element and its source are listed in `scheme/SCHEME.md`, and OPEN-0 to OPEN-6 there wait for Sanaa.
- **Ablations.** The ablations of the production code (nohess, nopred, embnd, gstop, newtonk, polewise, tcyc) are registered as switches, OFF by default. They are not merged as defaults.
- **Evidence of identity.** Laptop: `tests/test_scheme_identity_1d.py` and `tests/test_addons.py`. GPU: `tests/gpu/identity_3d.slurm` (results in `LOG.md` once it has run).
- **Agreement.** None needed: no add-on is merged and no number changes. The package is a refactor of the production code (integrator spec §1–§3).
