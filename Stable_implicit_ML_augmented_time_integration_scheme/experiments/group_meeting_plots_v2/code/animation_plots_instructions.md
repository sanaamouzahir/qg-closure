# Animations and the step-size convergence figure — instructions for the agent team

Self-contained. Read all of it before starting. The code is provided (package `animplots`, nine files listed in §2); it was run end to end on synthetic runs written in the same layout as the real ones, so the only work is to point it at the real runs, check the three adapter blocks, and run the commands of §5. Everything else in the figures (equation header, definitions footer, colormaps, fixed limits, camera, frame rate) is already in the code and must not be changed without saying so in the report.

## 1. What to produce

For every run (every case, lane and grid that has saved outputs):

| deliverable | script | one PNG per saved output, then an mp4 |
|---|---|---|
| 3D cut-away animation: three octant cut-aways side by side, $T$ (log), $M=\lvert\mathbf{v}\rvert/c$, $\rho$ | `anim3d` | `frame3d_<iiii>.png`, `animation3d.mp4` |
| 3D surface animation: one structure surface coloured by $T$, $\rho$, $M$ side by side | `anim3d_surface` | `frame3ds_<iiii>.png`, `animation3d_surface_<surface>.mp4` |
| 2D animation, layout A: $T,\rho,p$ / $M,\theta,S$ mid-plane slices with the three traces | `anim2d` | `frame2d_<iiii>.png`, `animation2d.mp4` |
| collapse animation: similarity profiles against the exact Sedov solution | `anim_collapse` | `frame_collapse_<iiii>.png`, `animation_collapse.mp4` |

and, once per case of the step-size study, the convergence figure error against $\Delta t$ with slope triangles (`convergence`).

The collapse animation is mandatory on the Sedov lane ($\kappa_0=0$) and is also run on every conduction lane and heater lane of the blast family (there the departure from the Sedov profile is the conduction effect). The surface animation uses the $Q$-criterion surface on the vortex and shear-layer cases and the shock surface (a density level) or the thermal front (a temperature level) on the blast family, slab and clouds; §5 lists the choice per case.

## 2. The code

Place the files in one folder named `animplots` and run every command from the folder that contains it (`python -m animplots.<script> ...`).

| file | role |
|---|---|
| `__init__.py` | package doc |
| `plotstyle.py` | fonts, equation header, definitions footer, colour registry (one colormap per field), moving-marker traces, mp4 assembly |
| `loaders.py` | `run.json`, the HDF5 outputs, `diagnostics.csv` — **the three adapter blocks are at the top of this file** |
| `fields.py` | sound speed, Mach, dilatation, Schlieren, $Q$-criterion, vorticity, shell means, radial velocity |
| `sedov.py` | exact Sedov similarity solution with a self-test (`python -m animplots.sedov` must print `ok`) |
| `anim3d.py` | cut-away animation |
| `anim3d_surface.py` | surface animation |
| `anim2d.py` | layout-A animation |
| `anim_collapse.py` | collapse animation |
| `convergence.py` | convergence figure |
| `make_synthetic_run.py` | writes a synthetic run in the expected layout (Sedov blast or Taylor–Green-like) to test the whole chain |
| `errors_example.csv` | example input of `convergence.py` |

Requirements: Python 3.10+, `numpy scipy h5py pandas matplotlib pyvista`, and `ffmpeg` on the PATH (frames are written even without it; only the mp4 step is skipped). PyVista renders off-screen; on a node without a display VTK needs an OSMesa- or EGL-capable build (the same requirement as the existing 3D frames of the current pipeline). If `python -c "import pyvista as pv; pv.OFF_SCREEN=True; pv.Plotter(off_screen=True).screenshot(return_img=True)"` fails, install the off-screen VTK wheel as done for the current pipeline and rerun; do not fall back to another renderer.

Before the real runs, run the two self-tests and keep their console output for the report:

```
python -m animplots.sedov                                   # prints xi0 = 1.1517 (gamma 5/3) and 1.0328 (gamma 1.4) -> ok
python -m animplots.make_synthetic_run synthetic_sedov --N 48 --nout 12
python -m animplots.anim3d synthetic_sedov --every 3
python -m animplots.anim2d synthetic_sedov --every 3
python -m animplots.anim_collapse synthetic_sedov --every 3     # symbols must lie on the black curve
python -m animplots.make_synthetic_run synthetic_tgv --case tgv --N 48 --nout 6 --t_end 3
python -m animplots.anim3d_surface synthetic_tgv --every 2
python -m animplots.convergence animplots/errors_example.csv --orders 3 4 --out convergence_example.png --run-json synthetic_sedov/run.json
```

## 3. The adapters (the only site-specific part)

At the top of `loaders.py`:

- `H5_KEYS`: dataset names in the output files, first match wins. Expected: `primitives/density`, `primitives/pressure`, `primitives/temperature`, `primitives/velocity` (shape `(3, nx, ny, nz)`), `domain/gridX`, `domain/gridY`, `domain/gridZ`. If temperature was not written it is recomputed as $p/(\rho R)$. Output files are found recursively by the pattern `data_*.h5`; the time is parsed from the file name (`data_<t>.h5`) or, failing that, from an attribute `time`.
- `HIST_COLUMNS`: column names of `diagnostics.csv`. Needed by the 2D animation: the time, the stiffness ratio ($c_v$ version), the maximum Mach number, and either the shock Mach number or the shock radius (then $M_s=\dot r_s/c_0$ is computed by finite differences). If a lane used another column name, add it to the candidate list — one line — and say so in the report.
- `RUN_KEYS`: keys of `run.json`: `gamma`, `R`, `kappa0`, `kappa_exponent`, `mu`, `N`, `T0`, `E0`, `rho0`, `xi0`, and `Q0` for heater lanes (printed in the header when present). The collapse animation needs `E0` and `rho0`.

## 4. What is on the figures and how it is defined

Every figure carries the governing equations and the run parameters in the header and the definition of every derived symbol in the footer; labels, legends and annotations are symbols and formulas only. One colormap per field: $T$ inferno, $\rho$ viridis, $p$ cividis, $M$ plasma, $\theta$ RdBu (symmetric about zero), $S$ gray. Colour limits are computed once over the whole run (first pass) and written to `limits.json` next to the frames, so every frame and every figure of a field share them; $T$ and $p$ use a log scale when they span more than one decade in the run and a linear scale otherwise. 2D fields are drawn with `interpolation="gaussian"`. The 3D renders are made off-screen and composed in matplotlib with the colourbar outside the renderer, so its label is a formula. Camera: fixed for every field and frame, azimuth $\approx45^\circ$, elevation $\approx30^\circ$, perspective, aimed at the box centre; in the cut-away the octant nearest the camera is removed.

Definitions used (all in the footers):

- $c=\sqrt{\gamma p/\rho}$, $M=|\mathbf{v}|/c$, $\mathbf{v}=(\rho\mathbf{v})/\rho$.
- $\theta=\nabla\!\cdot\mathbf{v}$ and $\boldsymbol{\omega}=\nabla\times\mathbf{v}$ from fourth-order central differences on the periodic grid, $f'_j\approx(-f_{j+2}+8f_{j+1}-8f_{j-1}+f_{j-2})/(12\Delta x)$ (error $\Delta x^4f^{(5)}/30$).
- Numerical Schlieren $S=\exp(-\beta\,|\nabla\rho|/\max_\Omega|\nabla\rho|)\in(0,1]$: a monotone map of the density-gradient magnitude, dark where the gradient is strong, so shocks and contact surfaces appear as dark lines on a light field, as in a schlieren photograph (which records the refractive-index gradient, proportional to $\nabla\rho$); $\beta$ sets the contrast, default $15$ (`--beta`).
- $Q=\tfrac12(\|\boldsymbol{\Omega}\|^2-\|\mathbf{S}\|^2)$ with $\mathbf{S},\boldsymbol{\Omega}$ the symmetric and antisymmetric parts of $\nabla\mathbf{v}$; $Q>0$ where rotation exceeds strain. The surface level is fixed for the run: $Q_0=0.1\max_\Omega Q$ at the first output (printed in the footer), or a value given with `--level`.
- Colour field `dr` (surface animation): $r-\bar r$, the radius of each surface point from the box centre minus its mean over the surface at that time, on a diverging map with symmetric limits fixed over the run; a sphere is one colour, so grid imprinting shows as a pattern. A surface coloured by its own field is uniform, hence `--fields T M dr` on a density surface.
- Traces (2D animation): $\lambda_{\rm diff}/\lambda_{\rm ac}$, $\max|\mathbf{v}|/c$ and $M_s$ from `diagnostics.csv`, the past in dark blue, the future in light grey, an open marker at the current time.
- Similarity variables (collapse): $r_s^{\rm Sedov}=\xi_0(E_0t^2/\rho_0)^{1/5}$, $D=\dot r_s$, $\rho_1=\frac{\gamma+1}{\gamma-1}\rho_0$, $v_1=\frac{2D}{\gamma+1}$, $p_1=\frac{2\rho_0D^2}{\gamma+1}$, $T_1=p_1/(\rho_1R)$ (strong-shock Rankine–Hugoniot), $\xi=r/r_s^{\rm Sedov}(t)$; shell means $\langle f\rangle(r)$ over the cells with $|r_i-r|\le\Delta x/2$. The exact profile is integrated in `sedov.py` from the similarity ODEs (the docstring gives the equations); $\xi_0$ comes out of the energy integral and is checked against $1.1517$. An ExactPack profile can be substituted with `--reference` (npz with `xi, rho, v, p, T` normalised by the post-shock values).
- Convergence figure: one line per scheme, error against $\Delta t$ on log–log, slope triangles at the orders given with `--orders`; the ordinate is the error the study defines (default label: relative $\ell_2$ error at $t_{\rm end}$ against a reference solution; change it with `--ylabel` and `--footer` if the study's error is defined differently).

## 5. Commands per case

Common options: `--fps 10` (default), `--every k` to use every $k$-th output (use `1` for the deliverables), `--out` to choose the output folder (default `plots/<animation>` inside the run folder). Each script writes `limits.json` with the limits it used.

| case | cut-away | surface animation | 2D layout A | collapse |
|---|---|---|---|---|
| Sedov lane ($\kappa_0=0$) | `anim3d <run>` | `anim3d_surface <run> --surface rho --level 2.0 --fields T M dr` | `anim2d <run>` | `anim_collapse <run>` |
| conduction lanes, heater | `anim3d <run>` | `anim3d_surface <run> --surface rho --level 2.0 --fields T M dr` and `anim3d_surface <run> --surface T --level <100 T0> --fields rho M dr` | `anim2d <run>` | `anim_collapse <run>` |
| hot spots (thermal wave) | `anim3d <run>` | `anim3d_surface <run> --surface T --level 2.0 --fields rho M dr` | `anim2d <run>` | – |
| Taylor–Green + conduction | `anim3d <run>` | `anim3d_surface <run>` ($Q$, level auto) | `anim2d <run>` | – |
| hot/cold shear layer | `anim3d <run>` | `anim3d_surface <run>` ($Q$, level auto) | `anim2d <run> --plane y` | – |
| pressurised hot slab | `anim3d <run>` | `anim3d_surface <run> --surface p --level <2 p0> --fields T rho M` | `anim2d <run> --plane y` | – |
| shock into cold clouds | `anim3d <run>` | `anim3d_surface <run> --surface rho --level <cloud threshold> --fields T M p` | `anim2d <run>` | – |

For the shock surface, $\rho=2\rho_0$ is the mid-jump of the strong-shock density ratio $4\rho_0$; if a run never reaches it (coarse grid, late time), use $1.5\rho_0$ and record the level (it is printed in the footer anyway). Where the surface is empty at an output, the frame shows the box only and the console says so; report the outputs concerned.

Future runs: save outputs every $0.02$ time units (about 60 frames per unit time at 10 fps); the pipeline does not change.

Convergence figure: prepare `errors.csv` with the columns `scheme, dt, error` (and `case` if several cases go into one file — then one figure per case is written), one row per run of the step-size study, and run `python -m animplots.convergence errors.csv --orders 3 4 --out convergence_<case>.png --run-json <run.json of the case>`. Scheme names are printed as given, in roman inside math mode.

## 6. Checks before reporting

- `python -m animplots.sedov` prints `ok`; the synthetic collapse animation shows the symbols on the black curve.
- For every animation: the number of frames equals the number of saved outputs used; the header parameters equal `run.json`; `limits.json` limits are the ones on the colourbars of the first and the last frame; the camera does not move between frames; the mp4 plays.
- The 2D traces reproduce the lane's reported stiffness ratio at the first and the last output.
- No English words on any axis, legend, title or footer (scheme names in the convergence legend are the only roman text).
- Report: the list of files written per run, the console output of the self-tests, every adapter line added, every level used for the surface animations, and every deviation from these instructions and why. Numbers only; no interpretation.

## 7. Do not

Change colormaps, limits, camera, fonts, header or footer without recording it; run the checks in float32; overwrite the frames of an earlier run of the same case (use a new output folder); skip a case silently.
