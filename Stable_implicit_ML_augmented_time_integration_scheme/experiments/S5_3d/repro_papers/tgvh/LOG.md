# High-Re compressible TGV (DFGY2007 / Goffrey 2017) with JAX-Fluids: LOG

Spec: `experiments/spec/REPRO_3D_TGV_highRe_DFGY2007_spec.md` (v1, 16 Nov 2026, sha256 167b11ee...). Sanaa's order
16 Nov ~00:15: "exactly the same as the reference-paper job ... one job for 64^3 and 128^3 and one for 256^3".
Code: `experiments/S5_3d/repro_papers/tgvh/` (new subfolder; the 15 Nov code is imported, not edited).

## Papers read
- **Goffrey et al. 2017 (A&A 600, A7; arXiv:1610.10053) section 5** read in full (PDF, pages 8-9).
- **DFGY2007 (J. Turbulence 8, N20): NOT AVAILABLE.** The spec says Sanaa downloads it into `experiments/spec/refs/`;
  that folder does not exist (16 Nov 00:30). The DFGY figure list (spec 5, last row) is deferred until the PDF exists.
  No run parameter needs it: the spec fixes gamma, Ms and the end time.

## Values (spec 1 "before coding" list)
| item | Goffrey section 5 | spec | used |
|---|---|---|---|
| gamma | not stated for the TGV (gamma = 1.4 is stated for their RT test only) | 1.4 | 1.4 (spec value, not stated in the paper) |
| rho0, u0 | rho0 = 1.0, u0 = 1.0 (Eqs. 18-21, text) | 1, 1 | 1, 1 |
| p | p0 + (1/16) rho0 u0^2 (2 + cos 2z)(cos 2x + cos 2y) (Eq. 21) | same | same |
| p0 | "adjusted so that the initial peak Mach number is Ms = 0.28, as in DFGY2007" (no formula, no value) | rho0 u0^2/(gamma Ms^2) = 9.110787172 | spec value |
| Ms definition | "initial peak Mach number" (local c not specified) | u0/c0, c0 from p0 | spec (max\|u\|/c with the local c is 1.4 % lower: checked at t = 0) |
| domain | cube of edge 2 pi, periodic | same | same |
| end time | grid study (Fig. 9) to t = 20; time-step study (Fig. 8) to t ~ 100 | 20 | 20 (see conflict 1) |
| time step | MUSIC implicit: CFL_hydro 0.05, <= 10, <= 50 (Fig. 8); <= 10 for the grid study | CFL 0.5 / 0.25 | spec (explicit RK3 cannot run at CFL >= 1) |

## Figures (quantity, normalisation, axes)
- **Goffrey Fig. 8:** K/K(t=0), volume averaged, normalised kinetic energy, 256^3, three time-step limits, black dashed
  t^-2 line. Axes: x "Time" LOG scale with ticks 12.5, 25, 50, 75, 100; y K/K(0) LOG scale 0.01-1.0. Ours: `K_norm`
  of TH1 and TH5 (t <= 20, i.e. only the left part of their axis).
- **Goffrey Fig. 9:** "Decay rate of the Taylor-Green vortex, for different grid sizes" 64^3-512^3, x Time 0-20
  linear, y labelled "dK/dt" from -0.002 to 0.016, i.e. **plotted positive for decay: the quantity is -dK/dt**
  (sign convention). Ours: `eps_num = -dKdt` of TH1-TH3. K = (1/2) rho u^2 volume averaged ("kinetic energy
  density").
- **Goffrey Table 1:** power-law decay constants of K for the three 256^3 runs, windows 8.4 <= t <= 10 and t > 10,
  errors +-sigma. Ours: `post/TGVH_decay_fits.csv`.
- Text facts: peak dissipation near t = 9 at every grid; the initial dissipation near t = 5 drops with grid size;
  the t = 9 maximum grows with grid size; a double peak at 128^3 and 256^3. Ours: `post/TGVH_peaks.csv`.

## Conflicts (none changes the physics of the runs)
1. **End time of the time-step study / Table 1 second window.** Goffrey's Fig. 8 runs to t ~ 100 and their "t > 10"
   exponents (1.828-1.92) are fitted over t > 10 to their end time. The spec ends at t = 20 and fits 10 < t <= 20.
   Our second exponent is over a shorter window, so it is NOT directly comparable; REPORT says so. Option for Sanaa:
   extend TH1 and TH5 to t = 100. Every run writes a FINAL restart state at t = 20 (scratch only), so an extension
   resumes bit for bit without rerunning 0-20. Cost estimate after the dry run.
2. **DFGY2007 PDF missing** (above). Its t_max (spec: "extend if larger") cannot be checked yet.
3. **gamma** not stated by Goffrey for the TGV: spec value 1.4.
4. **Their time-step limits** (implicit, CFL up to 50) cannot be reproduced by an explicit RK3; the spec's CFL 0.5 /
   0.25 pair is our time-step check. Not the same study as their Fig. 8 (which is a time-step study at 256^3).

## Implementation (additive)
- `tgvh_cases.py` run table (TH1-TH6), case files (Goffrey Eq. 18-21 with the spec's p0), schedules (scalars every
  0.01 to t = 20; spectra t = 0..20; planes TH1-TH4 at 0, 2, 4, 6, 8, 9, 10, 12, 15, 20; 64^3 snapshots t = 0, 2, .., 20).
- `tgvh_diag.py` spec-4.1 scalars and the spec-4.3 planes (x = pi, z = pi/2: two-cell means across the face; z = 0:
  the periodic face, mean of layers N-1 and 0); spectra and gradients from repro_diag (unchanged).
- `tgvh_run.py` imports repro_run's plumbing (unchanged) with three lessons-learned additions: probe discards 3
  warm-up steps (two compiles); a guard abort writes the clean rows to `_scalars_partial.csv`; a final restart state
  at t_end. `tgvh_campaign.py`, `tgvh_bundle.py`: copies of the 15 Nov ones with the run table and paths changed.
- `tgvh_post.py`: errors, apparent order, decay fits (least squares on ln K vs ln t, formal standard error), peaks
  (raw max + local maxima of a 0.2-time running mean, to show a double peak), time-step error, REPORT.

## Entries (newest last)
