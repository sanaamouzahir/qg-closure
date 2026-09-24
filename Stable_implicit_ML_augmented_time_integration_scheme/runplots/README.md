# runplots — figures and animation frames for the P1/P2 JAX-Fluids runs

Approved conventions (2026-09-24) implemented as code. Tested end to end here on a synthetic run written in the JAX-Fluids HDF5 layout; the only site-specific parts are the two adapters in Section 3.

## 1. What it produces, per run

```
<run_dir>/plots/
    slice_<field>_z0.5_t<val>.png/.pdf/.json   mid-plane slices, field in {T, rho, p, mach}, at t = 0, early, middle, end
    slices_<field>_sequence.png/.pdf/.json      the four slices in one row, shared colourbar
    profiles_<field>.png/.pdf/.json             shell-averaged radial profiles (rho, p, T, vr) at the same four times
    history_<key>.png/.pdf/.json                maxT, minrho, minp, maxmach, ratio (= lambda_diff/lambda_ac), r_shock, r_front,
                                                ekin_frac, mass_drift, energy_drift, limiter
    history_dt_limits.png/.pdf/.json            dt used with the acoustic, heat and viscous explicit limits
    animation/
        frame2d_<iii>.png                       one per saved output: T slice | rho slice | ratio and max Mach traces with a moving marker
        frame3d_<iii>.png                       one per saved output: cutaway iso-surfaces (rho at the shock, T at the thermal front, T at the core)
        animation2d.mp4, animation3d.mp4        ffmpeg, 6 fps, H.264 (the PNG frames stay for Blender)
```
Family figures (lanes overlaid, lane S overlaid on each conduction lane's profiles):
```
<experiment_dir>/plots_family/history_<key>.png, profiles_<field>_<lane>_vs_S.png
```
Every figure: three-line header (the governing equations, then the run parameters gamma, kappa law, mu, T0, N, t); figures that use c, v, lambda_ac, lambda_diff carry the definitions footer; math-only labels; fixed lane colours; grids by line style; one colormap per field with colour limits fixed over the whole run; a JSON sidecar with exactly the arrays plotted.

## 2. Install and run

```
pip install matplotlib h5py pandas scikit-image          # pyvista optional, for the 3D frames (see 5.)
# ffmpeg on PATH for the mp4 assembly (frames are written regardless)
cd <where runplots/ lives>
python -m runplots.make_plots <run_dir>                   # one run: everything above
python -m runplots.make_plots <run_dir> --sedov           # kappa0 = 0 runs: overlay r_s = xi0 (E0 t^2/rho0)^(1/5) label (needs E0 in run.json)
python -m runplots.make_plots <run_dir> --no-3d           # skip the 3D frames
python -m runplots.make_plots --family <experiment_dir> <run_dir_1> <run_dir_2> ...
```
Options: `--fields T rho p mach`, `--fps 6`. Runtime at 64^3: about one minute per run for the 2D set; the 3D frames are the slow part.

## 3. The two adapters (the only things to check against the real lanes)

**run.json** in each run directory, written by the lane (or by hand once), keys:
```
{"name": "P2_C3_mu1em6_64", "lane": "C3", "gamma": 1.6666667, "R": 0.6, "kappa0": 0.216, "kappa_exponent": 3,
 "mu": 1e-6, "N": 64, "T0": 1e-3, "E0": 1.93e-3, "rho0": 1.0, "xi0": 1.1517}
```
`lane` picks the colour (order S, C03, C3, G125, K1, K0, C30, K1_30, C3_T0, C3_g125_b3, k0, 10k0; unknown lanes are appended). `kappa_exponent` is the power b in kappa = kappa0 T^b (0 for constant). `E0`, `rho0`, `xi0` are only needed for `--sedov`. Optional `Q_power` = discrete heat-source power sum(Q dV) (heat-source lanes Q1, Q10; `tools/make_runjson.py` evaluates the case file's own `forcings.custom_forcing.p` lambda on the run's grid); absent or 0 = unforced; printed in the header and added to family legends when it differs between runs. For P1 use `T0: 1.0` (then it is not printed) and `lane` k0 / 10k0.

**diagnostics.csv**: one row per saved output; `runplots/loaders.py::HIST_COLUMNS` maps canonical names to the column names the lanes used (first match wins). If a lane's column is not in the candidate list, add it there — one line. The `ratio` is taken from the c_v-based columns; if absent it is computed as lam_diff/lam_ac. Output times in the csv may lag the h5 times by one step (JAX-Fluids does not clip dt): the moving marker interpolates in t, so this is harmless.

**HDF5**: `data_<t>.h5` files are found recursively under the run directory (`.../domain/data_*.h5`); datasets `primitives/density`, `primitives/pressure`, `primitives/temperature`, `primitives/velocity` (3,nx,ny,nz) and `domain/gridX,Y,Z`. If temperature was not written it is recomputed from p/(rho R). Other names: add to `H5_KEYS`.

## 4. Runs to process

P1: k0 64^3, k0 128^3, 10k0 64^3.  P2: S 64^3, S 128^3 (`--sedov`), C03 and C3 (original mu), C03_mu1em6, C3_mu1em6, and every variant lane as it completes (C30, K1, K1_30, K0, C3_128, C3_long, C3_g125_b3, C3_T0, the gamma lanes). Family figures: P1 (k0_64, k0_128, 10k0_64); P2 (S_64, C03_mu1em6, C3_mu1em6, then the variants).

## 5. Frames for Blender

Frames are PNG, 150 dpi, identical size within a run, one per saved output (P1: 21 at dt_save = 0.1; P2: 25 at 0.05). For smoother videos of future runs, set the save interval to 0.02 (about 60 frames per unit time); the pipeline does not change. The 3D frames use PyVista off-screen when it imports (`pip install pyvista`; on the GPU node it needs an EGL/OSMesa-capable VTK, e.g. `pip install vtk-osmesa` from the VTK wheel index if the default wheel cannot open a display); without it a matplotlib placeholder is written as `frame3d_mplplaceholder_<iii>.png` and flagged, so the run still completes.

## 6. Checks before reporting

Open three figures per run and confirm: the header parameters equal run.json; colour limits are the same across the four slice times and across the animation frames; the ratio history reproduces the lane's reported numbers at t = 0 and t = end; the Sedov overlay appears only on kappa0 = 0 runs; no English words on any axis, legend or title (only symbols, numbers and formulae). Report the list of files written and any adapter changes made.
