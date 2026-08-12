# FPC3-const — LANDED (2026-08-12)

Chain 1852902→07 (+ guard v2 1852913) complete on mseas, all gates clean.
Run dir: `$N/FPC3-const` (SGS_closure_ensemble_noreflection).

## Timeline
- 11:40 chain fired (commit ab6d762). Sim 55 it/s sustained (vs 8.3 it/s
  FPC-telS-A estimate — faster node), wall time 4 h 56 m.
- 12:35 incident: original NaN guard 1852903 stood down at 23% on ONE
  transient qstat failure (exit 0, sim healthy). Hardened v2 guard
  (3× qstat confirm) re-armed 12:49 as 1852913; launcher patched at
  04e87e4, deployed copy byte-matched. ~14 min unguarded; post-sim gate
  unaffected (holds on the sim job).
- 16:36 sim complete: 267 stored frames [1, 267, 4, 2048, 2048].
- 16:38–16:55 post-chain: NaN gate CLEAN (exit 0) → refilter 3.2 min →
  manifest + reflection probe → render (DNS.mp4 + DNS_seismic.mp4).

## Products (all verified on disk)
- `DNS_FR.npz` 4.20 GB (267 frames, 2048², f64)
- `DNS_LES_s8_specg_jac32_dl15.npz` 256 MB — the training payload
- `DATASET_MANIFEST.md` — **geometry certification 9/9 PASS on the STORED
  chi_obs_bar** (266 frames t[0.45, 119.70], D=1.25664,
  x_c=y_c=12.5664): union centroid x/y, D_equiv=√3·D, x/y extents,
  chi≈1 at all three configured centres, chi≈0 in the open corridor.
  This is the independent post-run L008 cross-check of the pre-launch
  local build.
- `reflection_probe.json` (L024 probe, frame 265, t=119.7)
- `NAN_STATUS.txt`: clean, exit 0 (L018 layer 2)
- `DEPLOY_STAMP_FPC3-const.txt` (L017: all sha256 + guard-v2 addendum)

## Reflection probe vs the FPC-const lrs pass anchors
| metric | FPC3-const | FPC-const (pass) | old rtd (fail) |
|---|---|---|---|
| wall rms(omega) | 0.0090 | 0.00247 | 0.0400 |
| upstream large-scale k_x share | 0.0031 | 0.0013 | 0.844 |
| LES attenuation (wall band) | 14.2 | 55.9 | 1.42 |
| LES attenuation (post/far band) | 51.6 / 46.0 | — | — |

Consistency (L003): all three indicators move the SAME direction —
modestly above the single-cylinder baseline (three bodies shed ~3× the
vorticity), decisively on the clean side of every fail anchor (wall rms
16% of fail level, k_x share 270× below fail). Left optical depth 1022
e-folds. NOTE for readers: the probe's own "D": 2.1725 is its
circle-equivalent of the three-disc UNION area (2√(3A_disc/π) = 2.177
expected) — its *_over_D ratios use that, not charter D; the manifest's
D = 1.25664 (middle cylinder) is the modulation length scale.

## Standing items
- Geometry freeze: Δx = 4D, y_off = Ly/4 adjustable before LES/closure
  stages if Sanaa objects (case-setup figure in Downloads).
- `launch_fpsq_chirp.sh` still carries the fragile guard loop — adopt the
  v2 loop on its next reuse (flagged in 04e87e4, not retro-edited).
- Fleet survey table: FPC3-const's measured |U|_max from scalars can now
  replace the blockage-projected 6.68 stability estimate.
