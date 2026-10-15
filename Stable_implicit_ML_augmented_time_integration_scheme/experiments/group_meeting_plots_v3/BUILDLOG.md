# group_meeting_plots_v3 — BUILDLOG

Remake of the nine v2 group-meeting animations (cloud, Kelvin–Helmholtz, Taylor–Green; N = 128) after the
presentation review of 2026-10. Code: `code/gm3_run.py` (driver), `code/gmv3/` (package), `code/gm3.slurm` (CPU job).

## Where it ran
- Rendered on ORCD in one CPU Slurm job: partition mit_normal, no GPU, no JAX. Job 25867466 was submitted 2026-10-14 at 19:20 EDT; it was the one submission of this task. While it was still pending it was resized with `scontrol update` to 6 cores, 32 GB and 4 h. It ran 21:59–22:07 EDT, exit 0, and no product failed (`*/data/*_errors.json` are empty).
- Laptop post-processing (no snapshots needed):
  1. The TG slices video was re-rendered from the stored slices with `code/rerender_slices.py`. This fixed an overlap of the panel titles, and the |omega| colour limit is now the time-max of the 99.5th percentile (35.2); the single-cell maximum of 74 made the maps nearly black.
  2. The four TG Q-surface videos had a typo, "10%%" / "50%%". It was overwritten with a strip rendered by matplotlib at the identical position (checked: mean pixel difference 0.4/255 against the original line).
  3. The cloud density-structure video was trimmed to end 0.15 time units after every density level has emptied (t = 0.65).
  The job's original mp4s are kept in `*/data/job_25867466/` and `taylor_green/data/unpatched_percent_typo/`. `code/gmv3/tg.py` is fixed, so a rerun needs no patch.
- Only the mp4s, the stills and the small `data/` records were copied back to the laptop. The PNG frames stay on ORCD
  (`frames_<video>/`, PNG only).
- Before the submission, the full code path was tested on the laptop on the runplots toy P3 runs (N = 32), and
  imports were checked on the ORCD login node.

## Data used (the saved snapshots, read-only)
| case | run | outputs |
|---|---|---|
| shock–cloud | `experiments/P3_physics_variety/cases/BLOBS_SHOCK_Ms2_Tb0.2_rhob5_rb0.08_g1.667_kappa2.5e-2T3_mu1e-6/runs/N128_t1.0` | 41, t = 0 … 1 |
| Kelvin–Helmholtz | `experiments/P3_physics_variety/cases/KH_dU1_Th4_Tc1_a0.03_g1.667_kappa3e-3T3_mu1e-6/runs/N128_t2.0` | 41, t = 0 … 2 |
| Taylor–Green | `experiments/group_meeting_plots_v2/reruns/cases/TGV_M0.35_dT0.5_g1.667_kappa0.05T3_mu1e-6/runs/N128_t4.5` | 61, t = 0 … 4.5 |

Reused code (no physics re-derived): the v2 `animplots.loaders` / `animplots.fields` (h5 reading, 4th-order differences,
Mach number, Q-criterion, vorticity magnitude, |grad rho|), and the run's own `tables/diagnostics.csv` via runplots
(momentum and thermal thickness, rms cross-stream velocity, E_kin/E_kin0, enstrophy, cold-gas mass, coldest temperature,
shock position, stiffness ratio), plus the pipeline's `tables/profiles_t*.csv` (KH temperature profiles).
New, because the pipeline does not compute them: TG kinetic-energy spectra of sqrt(rho) v (Parseval check written to
`taylor_green/data/tg_record.json`), dense-gas mass above rho = 2.5 / 3.5 / 4.5, and the cold-gas centroid displacement of
each cloud.

## Videos (fixed colour limits; frame time 0.10–0.55 s per output, weighted by how much the field changed)
| file | shows |
|---|---|
| `shock_cloud_interaction/shock_cloud_interaction_main.mp4` | Phone, 1080x1920. Three synchronized XY slices through the three cloud centres (z/L = 0.652, 0.496, 0.348; rows ordered top to bottom as in space). Temperature (main) and numerical schlieren (supporting), zoomed on the cloud region (side 0.69 L). Shock arrow on the opening frames. Orientation cube with the three planes, the cloud positions and the shock direction. 14.7 s. |
| `shock_cloud_interaction/shock_cloud_interaction_density3d.mp4` | Phone. Nested constant-density surfaces rho = 2.5 / 3.5 / 4.5 ("density structures"), side camera so the shock travels left to right, zoomed on the clouds. Shock arrow on the opening frames. Levels that have emptied read "(none left)". Curve: dense-gas mass M(rho > 2.5)/M(0). Trimmed to t = 0.65, 10.7 s. |
| `kelvin_helmholtz/kelvin_helmholtz_main.mp4` | Phone. Signed vorticity omega_z (main, diverging, centred at 0) and temperature (supporting) on the XY slice z/L = 0.496. Velocity arrows on the opening frame (held 2.5 s). Orientation cube. Curve: momentum (shear-layer) thickness from diagnostics.csv. 16.3 s. |
| `kelvin_helmholtz/kelvin_helmholtz_slices.mp4` | Landscape. omega_z on three orthogonal flat slices: XY z/L = 0.496, XZ y/L = 0.246 (the initial lower layer), YZ x/L = 0.496. Orientation view: the slices inside a transparent domain outline. |
| `taylor_green/taylor_green_main.mp4` | Phone. Q = Q0 surface (Q0 = 0.483 = 10% of the initial maximum of Q, fixed), coloured by Mach number, with both encodings stated. Curve: enstrophy Omega/Omega(0) from diagnostics.csv. 23.3 s. |
| `taylor_green/taylor_green_Q_vorticity.mp4` | The same surface coloured by vorticity magnitude. |
| `taylor_green/taylor_green_Q_high.mp4` | Higher fixed threshold Q_hi = 2.41 (50% of the initial maximum): the intense cores, Mach colour. |
| `taylor_green/taylor_green_Q_clipped.mp4` | Q = Q0 surface drawn only for x/L <= 0.5, so the interior is visible, Mach colour. |
| `taylor_green/taylor_green_slices.mp4` | Landscape. |omega| on XY z/L = 0.496 (near the symmetry plane), XY z/L = 0.371 (away from the symmetry planes), XZ y/L = 0.371 and YZ x/L = 0.371, with the orientation view. The symmetry-plane slice stays nearly empty while the off-plane slices fill with small vortices: the out-of-plane dynamics the review warned about. |

Stills (`*/stills/`, PNG only): `*_technical.png` (equations, parameters, initial condition, stiffness ratio
lambda_diff/lambda_ac, visualization definitions), `*_diagnostics.png`, and `*_slice_planes.png` / `*_orientation.png`
(orientation cube).

## Checks and observations (from the saved data)
- TG spectra: the shell sum of E(k) equals (1/2)<rho|v|^2> to 7e-16 (Parseval) at all six times. sum E(0.9)/sum E(0) = 1.030
  matches E_kin/E_kin0 = 1.03 from diagnostics.csv at t = 0.9: an independent check of the reused history.
- Clouds: the shock position x_s goes from 0.30 to 0.90 in t = 0.32, a speed of 1.88, close to M_s c_1 = 2. The cold gas
  (T < 0.6) and all dense gas (rho > 2.5) are gone by t ≈ 0.5, and the coldest temperature jumps to ~1 at t ≈ 0.5: the
  clouds are heated and mixed away (kappa0 = 0.025). That is why the density view empties; the curve and the legend say so.
  The dense mass first rises to 1.3x (shock compression), then falls. Clouds 2 and 3 are mirror images, so their
  displacement curves coincide.
- KH: the hot band cools by conduction (<T>_xz peak 4 -> 2 by t = 1) and the layers drift inward (y ≈ 0.35 / 0.63 at
  t = 1.6). So the fixed XZ slice at y/L = 0.246 shows the layer only early on. The cross-stream kinetic energy jumps at
  t < 0.05 (adjustment flow, not KH growth), and the visible evolution is wave growth and deformation of the layers.


## Review items: done
- Slices labelled on the panel ("XY slice · z/L = 0.496") with a large field title ("Temperature", "Vorticity", ...).
- Wireframe orientation cube showing the slice planes (and, for the clouds, the cloud positions and the shock direction).
- Clouds: three parallel XY slices, one through each cloud centre (z/L = 0.348, 0.496, 0.652), synchronized.
- Three orthogonal flat slices (KH, TG) with an orientation view: a transparent domain outline with the slice planes in place.
  The solid cutaway cubes were dropped, so no removed corner needs explaining.
- TG: a second slice away from the symmetry plane (z/L = 0.371), plus XZ and YZ slices.
- Equations, parameters, the initial condition and the diffusion/acoustic stiffness ratio moved to a technical slide per
  case. The videos keep the case name, the field and the time only.
- Main videos: one main field, one supporting field, at most one curve, with a moving dot.
- Single large surface per video. No more three identical surfaces with different colourings.
- KH: signed vorticity (diverging, centred at zero) instead of divergence. Velocity arrows on the opening frame.
- Few clean ticks, with "log scale" written on every log axis.
- Variable frame timing: each output is shown for 0.10–0.55 s in proportion to how much the field changed, so quiet
  stretches are short and the key events are slow. The opening frame is held 2.5 s and the last 1.5 s. The same timing
  is used for every video of a case.
- Fixed colour limits through time, sequential maps for T / rho / Mach / |omega|, gaussian interpolation, equal aspect,
  raw nondimensional units with "(nondimensional)" on every colour bar, time written as t c0/L.
- Grayscale field named "Numerical schlieren" with "density-gradient visualization" on its colour bar. It is now
  normalised by the run-wide maximum of |grad rho|, so it can be compared across time (v2 normalised each frame).
- Clouds: a shock arrow on the opening frames; zoom on the cloud region (2D window and 3D camera); several labelled density
  surfaces described as density structures, with emptied levels shown as "(none left)"; dense-gas mass kept separate
  from cold-gas mass.
- TG: Q surfaces lead. The fixed threshold is readable (Q0 = 10% of the initial maximum of Q). The two encodings are stated
  ("Surface shape: Q = Q0", "Surface colour: Mach number"). There are versions coloured by vorticity magnitude, with a
  higher fixed threshold (Q_hi = 50% of the initial maximum), and clipped to the half x/L ≤ 0.5.
- Physical diagnostics: KH thickness, perturbation energy, enstrophy and temperature profiles; TG energy, enstrophy and
  spectra at six times; clouds cold-gas mass, dense-gas mass, coldest temperature, displacement and shock position.
- No provenance text in any video.

## Review items: not done, and why
- Passive-tracer views (KH folding and entrainment, cloud-material surface, tracer mixing fraction, "cloud material
  remaining"): the runs have no tracer. They are single ideal gas runs, the h5 primitives are density, pressure,
  temperature and velocity only, and levelset_model is false. Temperature (KH) and cold gas / density structures
  (clouds) stand in, and they are labelled as such.
- Density volume rendering: nested constant-density surfaces were used instead (the alternative the review offered).
- Shear-layer thickness from the vorticity or the tracer: the pipeline's momentum thickness is shown instead.
- Claims about turbulence, vortex pairing or a resolved cascade: none are made. The spectra are shown without
  reference slopes.
- Known weakness, not fixed (fixing it needs a second ORCD job): in `taylor_green_Q_vorticity.mp4` the colour limit is
  the full surface range (1.0–54.5), so most of the surface looks dark. A percentile limit would brighten it.
- Known weakness, not fixed: the XZ slice of `kelvin_helmholtz_slices.mp4` is at a fixed y/L = 0.246 and loses the
  inward-drifting layer after t ≈ 0.5.


## Video fixes 2026-10-15 (new files; the v3 originals are kept)
Code: `code/gm3_fix.py` (cases `tg`, `kh`, `selftest`), `code/gm3_fix.slurm` (ONE CPU job, mit_normal, 8 cores, 48 GB, 1.5 h, both cases in parallel, no JAX), `code/deploy_gm3fix.sh`, `code/submit_gm3fix.sh` (ORCD only through `orcd_call.sh`, ORCD_LANE=VID; deploy and submit are separate calls).
1. `taylor_green/taylor_green_Q_vorticity_pct.mp4`: same Q = Q0 surface, colour limit = 2nd..98th percentile of |omega| over the surface vertices of all 61 frames pooled (pass 1 over every frame first), fixed for the video. The v3 limit was 1.0..54.5. Limit, per-frame percentiles and the Q0 consistency check (against `tg_record.json`) go to `data/taylor_green_Q_vorticity_pct.json`; caption file `taylor_green_Q_vorticity_pct_caption.txt`. Frame timing is read from `tg_record.json`.
2. `kelvin_helmholtz/kelvin_helmholtz_slices_tracking.mp4`: XZ slice at y*(t) = argmax over y in (0.05, 0.5) of the plane-averaged |du/dy| (the lower layer, parabolic refinement), median-3 then Gaussian (sigma 1.5 outputs) in time, slice linearly interpolated between planes. Panel title says "follows the shear layer"; no y value on the canvas. y(t) (raw and smoothed) is in `kelvin_helmholtz_slices_tracking_caption.txt` and `data/kelvin_helmholtz_slices_tracking.json`. XY, YZ, colour limit (+-22.69) and timing are the v3 ones. The log prints y*(0), which must be near 0.246-0.25 (check).
Local test (no ORCD state on the laptop; pyvista + imageio-ffmpeg installed): (a) `gm3_fix.py selftest`: a drifting synthetic layer with a 0.05 spike is tracked to 0.003 after smoothing (raw 0.050), interpolation exact, pooled percentile limit correct; (b) the real `tg.surfaces / render_surface / compose_surface` and `panels.compose` (with the title override) run on a synthetic N = 32 Taylor-Green-like field for 2 frames, PNGs and mp4 assembly written. Not tested locally: the h5 loaders and the real fields (they only exist on ORCD).
Hashes (sha256, local, before deploy): gm3_fix.py e2c329aa6a733cc96ae87e4f6ab3812a1d39dd7408eff6d8ffcb3c88b31a555d; gm3_fix.slurm 7fda22687db62357d5cedd3f62fe8ef6a78e2ee2f886d815bbc741c806da99a3. The deploy compares remote and local sha256; the job prints the gmv3/*.py hashes into its log (local: tg.py 680056df..., data.py f904b5d2..., panels.py d6ad3893..., style.py 9035ae22...).

Submitted 2026-10-15 ~13:17 EDT (after the 30-min lane gap): job 25949081 (gm3fix, mit_normal CPU). Expected ~10-15 min (v3 job took 8 min for three cases in parallel). Outputs not yet fetched.
