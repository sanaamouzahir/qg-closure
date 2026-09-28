# runplots — figures and animation frames for the P1/P2/P3 JAX-Fluids runs

Approved conventions (2026-09-24) implemented as code. Since the project restructure of 2026-09-25 the package lives in `tools/runplots/` (the package files directly there; `tools/` goes on `PYTHONPATH`) and a run directory is a run root `experiments/<family>/cases/<case>/runs/<run>/` (old paths: root `PATH_MAP.md`). Tested end to end here on a synthetic run written in the JAX-Fluids HDF5 layout; the only site-specific parts are the two adapters in Section 3.

## 1. What it produces, per run

Layout v2 (2026-09-25): every folder that holds images holds ONLY .png files. The folder names are defined once, in `tools/runplots/paths.py` (`plot_paths`, `run_plots`, `family_plots`, `figure_file`, and the run-input locations `run_file`, `h5_files`, `experiment_dir`); every writer and `tools/check_plots.py` use it.

Run inputs (run root `R = experiments/<family>/cases/<case>/runs/<run>/`): `R/setup/run.json`, `R/tables/diagnostics.csv` (+ `R/tables/fronts.csv`), `R/output/**/domain/data_*.h5` (h5 searched under `output/` only, so the `preflight/` runs inside R are never picked up). Old-layout `results_<N>/` dirs (run.json, `diagnostics/diagnostics.csv`, h5 tree directly inside) still resolve through the fallbacks in `paths.RUN_FILES` / `paths.h5_files`.
```
<run_dir>/plots/
    png/  pdf/  json/                           one file per figure stem in each (json = sidecar with exactly the arrays plotted;
                                                json/ also holds make_plots_options.json). Figure stems:
        slice_<field>_z<planes>_t<val>          horizontal slices, field in {T, rho, p, mach}, at t = 0, early, middle, end, one
                                                panel per plane of run.json slice_planes_z: P2 z0.5 (blast centre), P1
                                                z0.3_0.4_0.7 (the three hot-spot centres, each panel labelled $z=0.30$ ...);
                                                linear interpolation in z between the two bracketing cell-centre planes
        slices_<field>_sequence                 the four times in columns (one row per plane), shared colourbar
        profiles_<field>                        shell-averaged radial profiles (rho, p, T, vr) at the same four times
        history_<key>                           maxT, minrho, minp, maxmach, ratio (= lambda_diff/lambda_ac), r_shock, r_front,
                                                ekin_frac, mass_drift, energy_drift, limiter, shock_mach (blast runs:
                                                M_s = (dR_s/dt)/c_0, R_s = pressure-jump radius, c_0 = sqrt(gamma R T0))
        history_dt_limits                       dt used with the acoustic, heat and viscous explicit limits
    animation/
        frames2d/frame2d_<iii>.png              one per saved output: T slice(s) | rho slice(s) (the run's slice planes) | traces
                                                ratio, max Mach and (blast runs) M_s with a moving marker
        frames3d/frame3d_<iii>.png              one per saved output: cutaway iso-surfaces (rho at the shock, T at the thermal front, T at the core)
        json/frame2d_<iii>.json                 colour limits, planes, M_s note (drawn or why not), symbol record of each 2D frame
        json/frame3d_<iii>.json                 iso-levels, azimuth, symbol record of each 3D frame
        video/animation2d.mp4, animation3d.mp4  ffmpeg, 2 fps, H.264 (the PNG frames stay for Blender)
```
Family figures (lanes overlaid, lane S overlaid on each conduction lane's profiles):
```
<experiment_dir>/family_plots/{png,pdf,json}/history_<key>.*, profiles_<field>_<lane>_vs_S.*
```
Grid comparison of one P1/P2 case (2026-09-28; the P2 analogue of the P3 `profiles_<field>_<lane>_grids` family figures):
```
python -m runplots.make_plots --grids <exp_dir>/cases/<case>/grid_comparison <run_dir_N64> <run_dir_N128> [--times 0.25 0.5 ...]
    -> grid_comparison/{png,pdf,json}/profiles_<field>_<base lane>_grids.*   field in {T, rho, p, vr}; json/grids_options.json
```
Shell-averaged radial profiles, all grids overlaid at matched output times (every run must have an output within 1e-4 of each requested time; default: five of the common output times), colour fixed per grid (`conventions.GRID_COLORS`: 64 blue, 128 vermillion) plus the grid line style, alpha per time, axis limits fixed per figure over all drawn curves (recorded in the sidecar). Runs must be of one case with identical physics (run.json gamma, R, kappa, mu, T0, ic, heater, domain, Q_power); P3 runs are refused (their grid overlays come from `--family`). Written outside the runs' `plots/`, so the per-run and family checks are unchanged. Checked by `tools/check_plots.py --grids <root>` (definitions block incl. the heater, times matched, one colour per grid, drawn limits = recorded limits and containing every value, layout). `tools/check_all.slurm [<grids root> ...]` runs check_plots on every P1/P2 run with plots, the P1/P2 family roots and the given grids roots.
(`family_plots/` was `plots_family/` before the restructure.) File stems and colours use the OLD lane id (run.json `lane`): the case names are too long for file stems. Legends are math-only (parameters, never a lane or case name), so they do not change.
Plots made before layout v2 (everything flat in plots/ and plots/animation/) were moved, not regenerated, by `tools/move_to_layout_v2.py` (dry run by default; `--apply` moves; per-type count and byte totals checked before/after; manifest `json/moves.tsv` = old path, new path, sha256). The restructure then moved each run's manifest to `R/tables/plots_moves.tsv` and the lanes' own diagnostics PNGs to `R/plots/lane_diagnostics_png/` (PNG only; their old `png_move_manifest.tsv` is in `R/tables/`). `family_plots/json/moves.tsv` stayed; `check_plots.py` tolerates a `moves.tsv` in any `json/` folder but requires none. The mover never enters `output/ snapshots/ setup/ tables/ logs/`.
Every figure: three-line header (the governing equations, +Q in the energy equation for heat-source runs, then the run parameters gamma, kappa law, mu, T0, N, t); every figure and frame carries a definitions block at the bottom right (user order 2026-09-25) defining every symbol on it -- gamma, R = 1/gamma (c_s = 1 in the P2 spot / the P1 background), c_v, E, tau, I, kappa(T) = kappa_0 T^b, mu, the initial condition (P2 ball T(r,0), T_s, T_0, r_0, delta, x_c; P1 spots T(x,0), A, sigma, x_k), the heater (Q(r), Q_0, s, P = sum Q dV) on forced runs, and each figure-specific symbol (M_s, R_s, c_0, r_s, r_T, E_kin, E_0, n_lim, ...), then the approved c, v, lambda_ac, lambda_diff line last; math only; values from run.json; the symbols (read back from the drawn texts by `runplots/symbols.py`), the texts and the block are recorded in the sidecar and checked by `tools/check_plots.py`; math-only labels; fixed lane colours; grids by line style; one colormap per field with colour limits fixed over the whole run; a JSON sidecar with exactly the arrays plotted.

**Field interpolation (standing rule, user order 2026-09-25):** every field heat-map (the slices, the sequence panels, the T and rho panels of the 2D frames) is drawn with `imshow(..., interpolation='gaussian')`. The value is defined once, `FIELD_INTERPOLATION` in `tools/runplots/conventions.py`, and imported by `figures.py` and `frames.py`; there is no pcolormesh/contourf field canvas. It changes the display only: the sidecar arrays, the colour norm and its limits are untouched. Each field sidecar records the interpolation read back from the drawn image (`im.get_interpolation()`): `interpolation` = a string in `slice_*.json`, a list per panel in `slices_*_sequence.json`, a dict per field in `animation/json/frame2d_<iii>.json`. `tools/check_plots.py` FAILs a run if any of those sidecars lacks the key or records anything other than `gaussian` (summary column `interp gaussian n/n`); plots made before 2026-09-25 therefore FAIL until regenerated. The 3D frame's `ax.imshow(img)` shows an already-rendered PyVista screenshot, not a field, and stays at matplotlib's default.

## 2. Install and run

```
pip install matplotlib h5py pandas scikit-image          # pyvista optional, for the 3D frames (see 5.)
# ffmpeg on PATH for the mp4 assembly (frames are written regardless)
cd ~/Stable_implicit_ML_augmented_time_integration_scheme           # project root
export PYTHONPATH=$PWD/tools                              # or: source tools/runplots/tools/plotenv.sh (ORCD plot venv)
python -m runplots.make_plots <run_dir>                   # one run: everything above
python -m runplots.make_plots <run_dir> --sedov           # kappa0 = 0 runs: overlay r_s = xi0 (E0 t^2/rho0)^(1/5) label (needs E0 in run.json)
python -m runplots.make_plots <run_dir> --no-3d           # skip the 3D frames
python -m runplots.make_plots --family <experiment_dir> <run_dir_1> <run_dir_2> ...   # -> <experiment_dir>/family_plots/
python tools/runplots/tools/check_plots.py [--sedov] <run_dir> ...                   # layout + content checks (PASS/FAIL)
```
On ORCD as a job: `sbatch tools/runplots/tools/plot_run.slurm <run_dir> [options]` or `... plot_run.slurm --family <experiment_dir> <run_dirs>` (log in `logs/runplots/slurm/`, which must exist). Toy test: `python tools/runplots/tests/make_toy_run.py <base>` writes two toy runs `<base>/cases/toy_{C3,S}/runs/N32/` in the new layout (`--old-layout` for the flat pre-restructure layout).
Options: `--fields T rho p mach`, `--fps 2`. Runtime at 64^3: about one minute per run for the 2D set; the 3D frames are the slow part.

**Video frame rate (user order 2026-09-26):** 2 fps (was 6), defined once as `VIDEO_FPS` in `tools/runplots/conventions.py` and used by `frames.assemble` and the `--fps` default; a video lasts n_frames / 2 s. Videos made before 2026-09-26 were re-encoded at 2 fps from their existing frames (no re-plotting).

## 3. The two adapters (the only things to check against the real lanes)

**run.json** in each run's `setup/` (`R/setup/run.json`), written by `tools/make_runjson.py` from the run's own case JSON, run_meta and diagnostics (or by hand once), keys:
```
{"name": "P2_C3_mu1em6_64", "lane": "C3", "gamma": 1.6666667, "R": 0.6, "kappa0": 0.216, "kappa_exponent": 3,
 "mu": 1e-6, "N": 64, "T0": 1e-3, "E0": 1.93e-3, "rho0": 1.0, "xi0": 1.1517}
```
`lane` picks the colour (see **Lane colours** below). `kappa_exponent` is the power b in kappa = kappa0 T^b (0 for constant). `E0`, `rho0`, `xi0` are only needed for `--sedov`. Setup keys (user orders 2026-09-25; `python tools/runplots/tools/make_runjson.py --add-setup-keys <run_dir> ...`, parsed from the run's own case JSON and verified numerically against its lambdas; make_plots refuses a run.json without them): `case_file`, `domain`, `bulk_viscosity`, `ic` (P2 `{"kind": "ball", Ts, T0, r0, delta, centre, rho}`; P1 `{"kind": "blobs", A, sigma, centres, p}`), `heater` (forced runs: `{Q0, s, centre}`), `slice_planes_z` (P1 the spot-centre z values, P2 the ball-centre z). Optional `Q_power` = discrete heat-source power sum(Q dV) (heat-source lanes Q1, Q10; `tools/make_runjson.py` evaluates the case file's own `forcings.custom_forcing.p` lambda on the run's grid); absent or 0 = unforced; printed in the header and added to family legends when it differs between runs. For P1 use `T0: 1.0` (then it is not printed) and `lane` k0 / 10k0. Since the restructure run.json also carries `"case"` (the new case name) and `"run"` (e.g. `N64_t1.2`); `lane` keeps the OLD lane id. Full write: `python tools/runplots/tools/make_runjson.py <run_dir> --experiment P2 [--lane C3_mu1em6]`; to add only case/run to existing files (every other value unchanged, verified by re-reading): `python tools/runplots/tools/make_runjson.py --add-keys <run_dir> ...`.

**Lane colours** (`runplots/conventions.py`: `LANE_COLORS`, 24 slots; `LANE_SLOT`, the fixed lane -> slot table). Every known lane has an explicit slot, so a colour never depends on which runs are passed to `--family`. Grid-resolution variants share the colour of their physics and differ by line style (`GRID_LS`: 32 dotted, 64 solid, 128 dashed, 256 dash-dot): `base_lane()` strips a `_32/_64/_128/_256` suffix, and when the stripped name also exists as a `<X>_mu1em6` lane (the variants ran at the mu = 1e-6 default) it maps there. So S_128 -> S, C3_128 -> C3_mu1em6, Q1_128 -> Q1, Q10_128 -> Q10. Unknown lanes take the spare slots 17-23 in the order met (a warning when the palette is exhausted); give a new lane a permanent entry in `LANE_SLOT`. `--family` refuses to plot if two different base lanes would share a colour.

| slot | colour | lane | slot | colour | lane |
|---|---|---|---|---|---|
| 0 | #0072B2 | S (+ S_128) | 9 | #8C6D31 | C3_g125_b3 |
| 1 | #D55E00 | C03 | 10 | #EE6677 | C03_mu1em6 |
| 2 | #009E73 | C3 | 11 | #393B79 | C3_mu1em6 (+ C3_128) |
| 3 | #E69F00 | G125 | 12 | #C5B0D5 | C3_long |
| 4 | #CC79A7 | K1; P1 k0 | 13 | #882255 | C3_g125 |
| 5 | #56B4E9 | K0; P1 10k0 | 14 | #BD9E39 | C3_g140 |
| 6 | #B5CF6B | C30 | 15 | #D62728 | Q1 (+ Q1_128) |
| 7 | #843C39 | K1_30 | 16 | #FFAABB | Q10 (+ Q10_128) |
| 8 | #1A85FF | C3_T0 | 17-23 | #D41159 #5D3A9B #EE8866 #7B4173 #6B6ECF #CE6DBD #994F00 | spare |

Slots 0-5 are the original six (unchanged, so earlier figures stay comparable); P1's k0 / 10k0 keep their earlier colours (P1 and P2 are never co-plotted). Slots 6-23: greedy max-min CIELAB selection from Okabe-Ito / Tol / tab20 colours (no near-white, near-black or grey), weighted for deutan/protan simulation. Minimum pairwise dE76 over all 24 slots: 18.1 (normal vision), 7.7 (deutan/protan); over the 17 P2 colours in use: 23.2 and 11.9 (recomputed by `python tools/runplots/tools/check_palette.py`, which reads the palette from `conventions.py`; pass `18.1 7.7 23.2 11.9` to make it exit 1 on a mismatch after a palette change).

**diagnostics.csv** (`R/tables/diagnostics.csv`): one row per saved output; `runplots/loaders.py::HIST_COLUMNS` maps canonical names to the column names the lanes used (first match wins). If a lane's column is not in the candidate list, add it there — one line. `LANE_HIST_COLUMNS` holds per-lane candidates tried first, for a lane whose default column mixes two definitions (K1_30: `r_shock` = the p = 2 p0 radius `shock_r_pjump_axis_mean`, the radius its README reports; the neg-grad column jumps 0.039 -> 0.367 at t = 0.25 and falls to the first cell at t = 1.2). **Undefined front radii** (`r_shock`, `r_front`) are NaN in the history, gaps in every plot (an isolated defined point gets a marker) and `null` in the sidecars, never 0 or forward-filled: csv NaN/empty/non-numeric; for the C3-family axis-mean columns, per-ray flags from `tables/fronts.csv` (read next to diagnostics.csv) (crossing radii: any axis ray 'none' or 'edge'; argmax radii: any axis ray on the first cell r = dx/2 or the last cell); `r_shock` at t = 0 (no shock yet). The history sidecars carry `source` (csv column) and `flags` per output; `tools/check_plots.py` re-derives the flags independently and fails on a number plotted where the source is undefined. `--history-only` rewrites just the history figures after such an adapter change. The `ratio` is taken from the c_v-based columns; if absent it is computed as lam_diff/lam_ac. Output times in the csv may lag the h5 times by one step (JAX-Fluids does not clip dt): the moving marker interpolates in t, so this is harmless.

**HDF5**: `data_<t>.h5` files are found recursively under `R/output/` (`.../domain/data_*.h5`; the whole run dir only when it has no `output/`, i.e. old layout); datasets `primitives/density`, `primitives/pressure`, `primitives/temperature`, `primitives/velocity` (3,nx,ny,nz) and `domain/gridX,Y,Z`. If temperature was not written it is recomputed from p/(rho R). Other names: add to `H5_KEYS`.

## 4. Runs to process

P1: k0 64^3, k0 128^3, 10k0 64^3.  P2: S 64^3, S 128^3 (`--sedov`), C03 and C3 (original mu), C03_mu1em6, C3_mu1em6, and every variant lane as it completes (C30, K1, K1_30, K0, C3_128, C3_long, C3_g125_b3, C3_T0, the gamma lanes). Family figures: P1 (k0_64, k0_128, 10k0_64); P2 (S_64, C03_mu1em6, C3_mu1em6, then the variants). Lane id -> case/run directory: `experiments/P{1,2}_*/README.md` and the root `PATH_MAP.md`.

## 5. Frames for Blender

Frames are PNG, 150 dpi, identical size within a run, one per saved output (P1: 21 at dt_save = 0.1; P2: 25 at 0.05). For smoother videos of future runs, set the save interval to 0.02 (about 60 frames per unit time); the pipeline does not change. The 3D frames use PyVista off-screen when it imports (`pip install pyvista`; on the GPU node it needs an EGL/OSMesa-capable VTK, e.g. `pip install vtk-osmesa` from the VTK wheel index if the default wheel cannot open a display); without it a matplotlib placeholder is written as `frames3d/frame3d_mplplaceholder_<iii>.png` and flagged, so the run still completes.

## 6. Checks before reporting

Run `tools/check_plots.py` (includes the gaussian-interpolation check, the definitions-block check on every figure and frame, the slice-plane check and the M_s gap check; `--family <exp_dir>` checks a family root). Open three figures per run and confirm: the header parameters equal run.json; colour limits are the same across the four slice times and across the animation frames; the ratio history reproduces the lane's reported numbers at t = 0 and t = end; the Sedov overlay appears only on kappa0 = 0 runs; no English words on any axis, legend or title (only symbols, numbers and formulae). Report the list of files written and any adapter changes made.

## 7. P3 geometries (run.json "geometry", 2026-09-26)

P3 runs (`experiments/P3_physics_variety`, `spec/P3_DESIGN.md` sec. 1, 4, 5) carry `"geometry"` in run.json; runs without it (P1/P2) keep the radial behaviour unchanged (legacy toy regression: identical sidecars and PNGs, old vs new package).

| geometry | ic kind | profiles (`profiles_<field>`) | extra histories (`history_<key>`) | 3D iso-surfaces |
|---|---|---|---|---|
| `periodic_3d` | `tgv` | T, rho, \|v\| along the cell-centre x-line nearest (y,z) = (0.5,0.5) (`(y_c,z_c)` in the footer) | `ekin_ratio` (E_kin/E_kin,0), `enstrophy` (Omega), `T_rms` | \|omega\| = 0.5 max\|omega\|(t=0); T = Tbar(1 +- dT/4) |
| `planar_x` | `slab` | plane averages <rho>, <p>, <T>, <u> over (y,z) vs x | `x_T`, `x_s`, `shock_mach` (M_s = (dx_s/dt)/c_0, c_0 = sqrt(gamma R T0)), `planarity` | p = 2 p_bg; T = 100 T0; T = 0.3 Ts |
| `planar_x` | `shock_blobs` | as slab | `x_s`, `shock_mach` (c_0 = c_1 = sqrt(gamma p_1/rho_1)); hot blobs (T_b > T_1, sec. 1.4) `V_hot`; cold dense clouds (T_b < T_1, sec. 7, lanes BLOBc) `V_cold`, `M_cold` (T < 0.6) | rho = (rho_1+rho_2)/2; hot T = (T_1+T_b)/2 (= 3), cold T = 0.6 |
| `shear_y` | `kh` | averages <rho>, <T>, <u>, <v^2>^(1/2) over (x,z) vs y (stem `profiles_vrms`) | `theta`, `theta_T`, `v_rms` | T = (T_h+T_c)/2 |

All P3 runs also get `enstrophy`/`ekin_ratio` when the columns exist, and the generic histories (maxT, minrho, minp, maxmach, ratio, dt_limits, mass/energy drift, limiter). Columns: `loaders.GEO_HIST_COLUMNS` (read only for geometry runs). Front gaps (NaN/gap/null, as for r_shock): csv NaN; SLAB x_s at t = 0 (no shock in the IC); SLAB half-width on the last cell centre (the fronts collide); BLOBS x_s null after the wrap (from the csv). The 2D frames add one trace: KH theta, TGV E_kin/E_kin,0, planar M_s.

**ic kinds** (run.json `ic`, written by `make_runjson.py --add-setup-keys`, which also writes `geometry`): `tgv` {V0, p0, rho0, Tbar, dT}; `slab` {variant isobaric|pressurized, Ts, T0, xc, w, delta, p0|rho}; `kh` {dU, Th, Tc, a, y1, y2, p0, A, sigma, kx, kz_amp}; `shock_blobs` {Ms, rho1, p1, rho2, p2, u2, x_slab, ds, Tb, rhob = p1/(R Tb), rb, db, centres}. The P3 case lambdas are not pattern-matched: the kind is recognised from which primitives vary along which axis, the parameters are recovered numerically from the case file's own lambdas (probe points + least-squares polish on dense lines; scipy) and the design formula is then verified on every cell centre (TOL 1e-9; BLOBS also the Rankine-Hugoniot relations). run.json `T0` = the case reference temperature (TGV Tbar, SLAB T0, KH Tc, BLOBS T_1). The definitions footer carries every IC formula of P3_DESIGN sec. 1 with its values; `check_plots.py` requires each IC parameter with a value (`P3_REQUIRED`), re-derives the x_T/x_s gaps and M_s (c_0 per kind), and checks every profile sidecar records the run's geometry.

**Lanes**: `TGV_k<i>`, `SLABi_k<i>`, `SLABp_k<i>`, `KH_k<i>`, `BLOB_k<i>`, `BLOBc_k<i>` (i = kappa0 try) have fixed slots in `LANE_SLOT` (18 colours, min dE76 22.9 normal / 11.3 CVD, `check_palette.py`); grid variants `_32/_128` share the colour (base_lane).

**Family** (`--family experiments/P3_physics_variety <runs>`): `history_<key>_<group>` per group TGV / SLABi / SLABp / KH / BLOB / BLOBc (one IC formula set per figure), `history_<key>_all` overlaying all cases for the case-independent keys (maxT, minrho, minp, maxmach, ratio, mass/energy drift, limiter, E_kin/E_kin,0, Omega; the footer then carries every drawn case's IC formulas), and `profiles_<field>_<lane>_grids` overlaying the grid variants of one case (finest grid first). A profile figure never mixes geometries (ValueError; `check_plots --family` verifies the runs listed in each profile sidecar); a family mixing P3 and P1/P2 runs is refused.

**Tests**: `tests/make_toy_run_p3.py <base>` writes toy TGV, SLABp, KH (N32 + N16), BLOB (hot) and BLOBc (cold clouds) runs with case JSON lambdas, run_meta and a P3-contract diagnostics.csv; then `make_runjson.py <run> --experiment P3 --lane <lane>`, `--add-setup-keys`, `make_plots`, `--family`, `check_plots`. `tests/p3_guards.py <base>` checks that the guards fire (mixed-geometry profile, mixed family, tampered x_s / definitions / geometry sidecars). **Deploy**: `bash tools/runplots/tools/deploy_runplots.sh [<remote dir>]` (LF-normalized base64 payload, sha256 compared file by file; nothing deleted remotely).
